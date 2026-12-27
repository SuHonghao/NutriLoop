#!/usr/bin/env bash
set -euo pipefail
umask 077

WORK_DIR="$(cd "$(dirname "$0")" && pwd -P)"
cd "$WORK_DIR"

export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
unset NUTRILOOP_ALLOW_TRAIN PYTHONPATH PYTHONHOME

mkdir -p "$WORK_DIR/nl-assets"
for part in initial baseline R0 R1 R2 R3 locked_test; do
  if [[ -f "$WORK_DIR/NL-$part.zip" && ! -f "$WORK_DIR/nl-assets/NL-$part.zip" ]]; then
    mv "$WORK_DIR/NL-$part.zip" "$WORK_DIR/nl-assets/NL-$part.zip"
  fi
done

for req in initial baseline R0 R1 R2; do
  if [[ ! -f "$WORK_DIR/nl-assets/NL-$req.zip" ]]; then
    echo "缺少 $WORK_DIR/nl-assets/NL-$req.zip，请先上传该文件。" >&2
    exit 1
  fi
done

R1_UP=""
if [[ -f "$WORK_DIR/R1-up.zip" ]]; then
  R1_UP="$WORK_DIR/R1-up.zip"
elif [[ -f "$WORK_DIR/nl-assets/R1-up.zip" ]]; then
  R1_UP="$WORK_DIR/nl-assets/R1-up.zip"
else
  echo "缺少 R1-up.zip，请先将 R1-up.zip 放到 $WORK_DIR/" >&2
  exit 1
fi

if [[ ! -d "$WORK_DIR/NutriLoop/.git" ]]; then
  if [[ -f "$WORK_DIR/NutriLoop-latest.bundle" ]]; then
    git clone --branch main "$WORK_DIR/NutriLoop-latest.bundle" "$WORK_DIR/NutriLoop"
  elif [[ -f "$WORK_DIR/nl-assets/NutriLoop-main.bundle" ]]; then
    git clone --branch main "$WORK_DIR/nl-assets/NutriLoop-main.bundle" "$WORK_DIR/NutriLoop"
  else
    git clone --branch main https://github.com/SuHonghao/NutriLoop.git "$WORK_DIR/NutriLoop"
  fi
fi

MAIN="$WORK_DIR/NutriLoop"
APP="$WORK_DIR/nl-app"
if [[ -d "$MAIN/code" ]]; then
  export PYTHONPATH="$MAIN/code${PYTHONPATH:+:$PYTHONPATH}"
  TOOLS_DIR="code/tools"
else
  TOOLS_DIR="tools"
fi

echo "=== [1/6] 初始化云端交接目录与基线校验 ==="
cd "$MAIN"
bash "$TOOLS_DIR/start_handoff.sh" cloud

echo "=== [2/6] 导入本机已签收的 R1 双分支快照增量 ==="
R1_UP_SHA="faa3276321551356c8b5cc5b52d8e605c4997bb93d2b4bb6ac8933eb1019f50a"
.venv/bin/python "$TOOLS_DIR/"transfer_round.py apply --root "$APP" --round R1 --direction up --file "$R1_UP" --sha256 "$R1_UP_SHA"

echo "=== [3/6] 准备并核验 CloudStudio T4 GPU 训练环境 ==="
(
  set -e
  cd "$APP"
  if [[ ! -x runtime/cloud310/bin/python ]] || ! ls reports/cloud/prepared_*.json >/dev/null 2>&1; then
    python3.10 -m scripts.cloud_bootstrap
    python3.10 -m scripts.cloud_bootstrap --prepare
  fi
  source scripts/activate_cloud.sh
  python -m pip check
  python -m scripts.cloud_prepare check
  python -m scripts.cloud_prepare probe
)

echo "=== [4/6] 训练 R1_feedback 与 R1_random (各 44 张 / 132 行，双模型各 300 步) ==="
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  for ARM in R1_feedback R1_random; do
    if python -c "import json,sys; sys.exit(0 if '$ARM' in json.load(open('registry/model_registry.json')) else 1)"; then
      echo "[跳过] $ARM 已完成训练登记"
    else
      python -m scripts.train_baseline_and_round --round "$ARM" --check-only
      NUTRILOOP_ALLOW_TRAIN=cloudstudio python -u -m scripts.train_baseline_and_round --round "$ARM"
    fi
  done
)

echo "=== [5/6] 固定验证集门禁校验与线上版本切换判定 ==="
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  python -m scripts.gatekeeper --version R1_random
  python -m scripts.gatekeeper --version R1_feedback || test "$?" -eq 2
  python - <<'PY'
from pathlib import Path
from scripts.eval_io import read, run_identity
from scripts.train_baseline_and_round import verify_run
history = read(Path("registry/gate_history.json"))
for arm in ("random", "feedback"):
    name = "R1_" + arm
    record = verify_run(Path.cwd(), name)
    latest = next(row for row in reversed(history) if row["version"] == name)
    result = latest.get("validation", {})
    print(name, "passed=", latest["passed"], "reasons=", latest["reasons"], "summary=", result)
    if result.get("total") != 18 or result.get("identity") != run_identity(record):
        raise SystemExit(f"{name} 未形成完整的固定验证记录")
PY
)

if [[ -f "$APP/registry/approvals/R1_feedback.json" ]]; then
  echo "R1_feedback 已通过门禁，正在执行线上服务热切换校验..."
  (
    set -e
    cd "$APP"
    source scripts/activate_cloud.sh
    cd "$MAIN"
    unset LS_URL LS_PROJECT_ID LS_TOKEN LS_AUTH
    python - "$APP" "R1_feedback" <<'PY'
import os, secrets, socket, subprocess, sys, time
from pathlib import Path
import requests
from scripts.eval_io import read
root, version = Path(sys.argv[1]), sys.argv[2]
state = root / "registry/deployment_state.json"
if read(state)["current"] == version:
    print("R1_feedback 已是当前线上生效版本，跳过重复切换")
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
  echo "R1_feedback 未触发门禁替换，保留上一稳定版本在线并继续下一轮。"
fi

echo "=== [6/6] 恢复 R2 候选池、执行 R2 随机抽签封存与 40 张推理，并打包 R1-down.zip ==="
cd "$MAIN"
.venv/bin/python "$TOOLS_DIR/"handoff.py restore --root "$APP" --assets "$WORK_DIR/nl-assets" --part R2
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  python -m scripts.select_round --round R2 --mode prepare
)
rm -f "$WORK_DIR/R1-down.zip" "$WORK_DIR/R1-down.zip.sha256"
.venv/bin/python "$TOOLS_DIR/"transfer_round.py pack --root "$APP" --round R1 --direction down --file "$WORK_DIR/R1-down.zip" | tee "$WORK_DIR/R1-down.sha256.log"
sha256sum "$WORK_DIR/R1-down.zip" | tee "$WORK_DIR/R1-down.zip.sha256"
echo "=========================================================="
echo "R1 双分支训练、门禁与 R2 候选推理已全部完成！"
echo "请右键下载: $WORK_DIR/R1-down.zip (连同上面的 64 位 SHA-256 发回本机继续 R2)"
echo "=========================================================="
