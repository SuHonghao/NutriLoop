#!/usr/bin/env bash
set -euo pipefail
umask 077

WORK_DIR="$(cd "$(dirname "$0")" && pwd -P)"
cd "$WORK_DIR"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
unset NUTRILOOP_ALLOW_TRAIN PYTHONPATH PYTHONHOME

mkdir -p "$WORK_DIR/nl-assets"
for part in R3 locked_test; do
  if [[ -f "$WORK_DIR/NL-$part.zip" && ! -f "$WORK_DIR/nl-assets/NL-$part.zip" ]]; then
    mv "$WORK_DIR/NL-$part.zip" "$WORK_DIR/nl-assets/NL-$part.zip"
  fi
done

R3_UP=""
if [[ -f "$WORK_DIR/R3-up.zip" ]]; then
  R3_UP="$WORK_DIR/R3-up.zip"
elif [[ -f "$WORK_DIR/nl-assets/R3-up.zip" ]]; then
  R3_UP="$WORK_DIR/nl-assets/R3-up.zip"
else
  echo "缺少 R3-up.zip" >&2
  exit 1
fi

MAIN="$WORK_DIR/NutriLoop"
APP="$WORK_DIR/nl-app"
if [[ -d "$MAIN/code" ]]; then
  export PYTHONPATH="$MAIN/code${PYTHONPATH:+:$PYTHONPATH}"
  TOOLS_DIR="code/tools"
else
  TOOLS_DIR="tools"
fi

echo "=== [1/5] 导入本机已签收的 R3 双分支快照增量 ==="
cd "$MAIN"
R3_UP_SHA="60a271ee184d5e2dbb8e6b64ea69d691c29199a744d8db7b0650218b4ea1f577"
.venv/bin/python "$TOOLS_DIR/"transfer_round.py apply --root "$APP" --round R3 --direction up --file "$R3_UP" --sha256 "$R3_UP_SHA"

echo "=== [2/5] 训练 R3_feedback 与 R3_random (各 84 张 / 252 行，双模型各 300 步) ==="
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  for ARM in R3_feedback R3_random; do
    if python -c "import json,sys; sys.exit(0 if '$ARM' in json.load(open('registry/model_registry.json')) else 1)"; then
      echo "[跳过] $ARM 已完成训练登记"
    else
      python -m scripts.train_baseline_and_round --round "$ARM" --check-only
      NUTRILOOP_ALLOW_TRAIN=cloudstudio python -u -m scripts.train_baseline_and_round --round "$ARM"
    fi
  done
)

echo "=== [3/5] 固定验证集门禁校验与线上版本切换判定 ==="
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  python -m scripts.gatekeeper --version R3_random
  python -m scripts.gatekeeper --version R3_feedback || test "$?" -eq 2
  python - <<'PY'
from pathlib import Path
from scripts.eval_io import read, run_identity
from scripts.train_baseline_and_round import verify_run
history = read(Path("registry/gate_history.json"))
for arm in ("random", "feedback"):
    name = "R3_" + arm
    record = verify_run(Path.cwd(), name)
    latest = next(row for row in reversed(history) if row["version"] == name)
    result = latest.get("validation", {})
    print(name, "passed=", latest["passed"], "reasons=", latest["reasons"], "summary=", result)
    if result.get("total") != 18 or result.get("identity") != run_identity(record):
        raise SystemExit(f"{name} 未形成完整的固定验证记录")
PY
)

if [[ -f "$APP/registry/approvals/R3_feedback.json" ]]; then
  echo "R3_feedback 已通过门禁，正在执行线上服务热切换校验..."
  (
    set -e
    cd "$APP"
    source scripts/activate_cloud.sh
    cd "$MAIN"
    unset LS_URL LS_PROJECT_ID LS_TOKEN LS_AUTH
    python - "$APP" "R3_feedback" <<'PY'
import os, secrets, socket, subprocess, sys, time
from pathlib import Path
import requests
from scripts.eval_io import read
root, version = Path(sys.argv[1]), sys.argv[2]
state = root / "registry/deployment_state.json"
if read(state)["current"] == version:
    print("R3_feedback 已是当前线上生效版本，跳过重复切换")
    raise SystemExit(0)
key = secrets.token_urlsafe(36)
session = requests.Session()
session.trust_env = False
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = str(sock.getsockname()[1])
url = f"http://127.0.0.1:{port}/api/"
with subprocess.Popen([sys.executable, "-m", "frontend.app", "--root", str(root),
                       "--host", "127.0.0.1", "--port", port],
                      env=dict(os.environ, NUTRILOOP_ADMIN_KEY=key)) as server:
    try:
        for _ in range(120):
            if server.poll() is not None:
                raise SystemExit("服务启动失败")
            try:
                status = session.get(url + "status", timeout=3).json()
                break
            except requests.ConnectionError:
                time.sleep(1)
        else:
            raise SystemExit("等待服务超时")
        response = session.post(url + "models/switch", json={"version": version},
                                headers={"X-Admin-Key": key}, timeout=180)
        response.raise_for_status()
        assert session.get(url + "status", timeout=10).json()["version"] == version
        print("已切换线上部署至:", version)
    finally:
        server.terminate()
PY
  )
else
  echo "R3_feedback 未触发门禁替换，保留上一稳定版本在线。"
fi

echo "=== [4/5] 打包 R3-down.zip（必须在 ONNX 导出登记前打包） ==="
cd "$MAIN"
rm -f "$WORK_DIR/R3-down.zip" "$WORK_DIR/R3-down.zip.sha256"
.venv/bin/python "$TOOLS_DIR/"transfer_round.py pack --root "$APP" --round R3 --direction down --file "$WORK_DIR/R3-down.zip" | tee "$WORK_DIR/R3-down.sha256.log"
sha256sum "$WORK_DIR/R3-down.zip" | tee "$WORK_DIR/R3-down.zip.sha256"

echo "=== [5/5] 导出稳定版 ONNX (FP32/FP16) 并恢复云端 locked_test 分区 ==="
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  ONNX_REPORT="$(python -m scripts.export_and_bench_onnx | tail -n 1)"
  echo "ONNX_REPORT=$ONNX_REPORT"
  cat "$ONNX_REPORT"
)
cd "$MAIN"
.venv/bin/python "$TOOLS_DIR/"handoff.py restore --root "$APP" --assets "$WORK_DIR/nl-assets" --part locked_test
echo "=========================================================="
echo "R3 双分支训练、门禁、R3-down.zip、ONNX 导出及云端 locked_test 恢复已全部完成！"
echo "=========================================================="
