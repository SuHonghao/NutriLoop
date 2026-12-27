#!/usr/bin/env bash
set -euo pipefail
umask 077

WORK_DIR="$(cd "$(dirname "$0")" && pwd -P)"
cd "$WORK_DIR"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
unset NUTRILOOP_ALLOW_TRAIN PYTHONPATH PYTHONHOME

if [[ -x /workspace/py310_base/bin/python3.10 ]]; then
  ln -sf /workspace/py310_base/bin/python3.10 /usr/local/bin/python3.10
fi

MAIN="$WORK_DIR/NutriLoop"
APP="$WORK_DIR/nl-app"
if [[ -d "$MAIN/code" ]]; then
  export PYTHONPATH="$MAIN/code${PYTHONPATH:+:$PYTHONPATH}"
  TOOLS_DIR="code/tools"
else
  TOOLS_DIR="tools"
fi

echo "=== [1/5] 恢复云端 locked_test 分区 ==="
cd "$MAIN"
.venv/bin/python "$TOOLS_DIR/"handoff.py restore --root "$APP" --assets "$WORK_DIR/nl-assets" --part locked_test

echo "=== [2/5] 导入本机已封存的 48 张 / 144 行测试真值并冻结终局 (freeze) ==="
TEST_SHA="63d19d48ef0c9711159b31c20df56e88765372c701cb0f16470d3d0e5c63e7ba"
.venv/bin/python "$TOOLS_DIR/"transfer_round.py apply --root "$APP" --round locked_test --direction up --file "$WORK_DIR/test-up.zip" --sha256 "$TEST_SHA"
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  if [[ ! -f registry/final_freeze.json ]]; then
    python -m scripts.final_eval_and_reproduce --mode freeze
  fi
)

echo "=== [3/5] 统一终局评测全部 9 套模型 (final_eval, 48 图 / 144 行) ==="
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  if [[ ! -f reports/final/ledger.json ]]; then
    if [[ -f reports/final/started.json ]]; then
      python -u -m scripts.final_eval_and_reproduce --mode final_eval --resume
    else
      python -u -m scripts.final_eval_and_reproduce --mode final_eval
    fi
  fi
)

echo "=== [4/5] 历史重放核验 (R2_feedback & R3_feedback replay_eval) 与补充图表/来源审计 ==="
(
  set -e
  cd "$APP"
  source scripts/activate_cloud.sh
  python -u -m scripts.final_eval_and_reproduce --version R2_feedback --mode replay_eval
  python -u -m scripts.final_eval_and_reproduce --version R3_feedback --mode replay_eval
)
cd "$MAIN"
.venv/bin/python -m scripts.eval_report --root "$APP"

echo "=== [5/5] 打包终局全套账本、图表、重放回执与 ONNX 权重 (final-down.tar.gz) ==="
rm -f "$WORK_DIR/final-down.tar.gz" "$WORK_DIR/final-down.tar.gz.sha256"
tar -czf "$WORK_DIR/final-down.tar.gz" -C "$APP" \
  registry/final_freeze.json \
  registry/final_freeze.json.sha256 \
  registry/model_registry.json \
  registry/gate_history.json \
  registry/deployment_state.json \
  reports/final \
  reports/final_supplement \
  reports/onnx \
  reports/reproduction \
  reports/cloud \
  artifacts/models/R0__fp32 \
  artifacts/models/R0__fp16
sha256sum "$WORK_DIR/final-down.tar.gz" | tee "$WORK_DIR/final-down.tar.gz.sha256"
echo "=========================================================="
echo "NutriLoop R1-R3 全部 9 套模型终局评测、历史重放与归档打包已 100% 完成！"
echo "=========================================================="
