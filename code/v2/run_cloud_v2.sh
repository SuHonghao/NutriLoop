#!/usr/bin/env bash
# CloudStudio Tesla T4 GPU 一键训练与评测脚本（NutriLoop V2 两阶段 95%+ 冲刺版）
# 用法：
#   bash code/v2/run_cloud_v2.sh <DATASET_V2_DIR> <OUT_V2_DIR> [LOCKED_TEST_IMG_DIR]
set -euo pipefail

DATASET_DIR="${1:?请提供 dataset_v2 目录}"
OUT_DIR="${2:?请提供 V2 训练输出目录}"
LOCKED_IMG_DIR="${3:-}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

echo "=== [1/4] 检查 GPU 与 Python 环境 ==="
nvidia-smi
python -c "import torch, paddle, ultralytics; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'paddle:', paddle.__version__, 'paddle_cuda:', paddle.is_compiled_with_cuda(), 'ultralytics:', ultralytics.__version__)"

echo "=== [2/4] 启动 V2 三阶段高精度训练 (Stage1 YOLOv8s + Stage2 YOLOv8m 960px + Stage3 PP-OCRv4) ==="
PYTHONPATH="$REPO_ROOT/code" python -u code/v2/train_v2.py \
  --repo "$REPO_ROOT" \
  --dataset "$DATASET_DIR" \
  --out "$OUT_DIR" \
  --stages 1,2,3 \
  --s1-epochs 60 \
  --s2-epochs 100 \
  --s3-epochs 35 \
  --device 0

echo "=== [3/4] 在 val_fixed (6 图 18 行) 上验证 V2 端到端效果 ==="
if [ -n "$LOCKED_IMG_DIR" ] && [ -d "$LOCKED_IMG_DIR" ]; then
  PYTHONPATH="$REPO_ROOT/code" python -u code/v2/infer_v2.py \
    --repo "$REPO_ROOT" \
    --weights "$OUT_DIR/weights" \
    --split val_fixed \
    --img-root "$LOCKED_IMG_DIR" \
    --out "$OUT_DIR/eval_val_fixed.json" \
    --device 0 || true
fi

echo "=== [4/4] 在 locked_test (48 张实拍图 144 行) 上执行公平终局评测 ==="
if [ -n "$LOCKED_IMG_DIR" ] && [ -d "$LOCKED_IMG_DIR" ]; then
  PYTHONPATH="$REPO_ROOT/code" python -u code/v2/infer_v2.py \
    --repo "$REPO_ROOT" \
    --weights "$OUT_DIR/weights" \
    --split locked_test \
    --img-root "$LOCKED_IMG_DIR" \
    --out "$OUT_DIR/eval_locked_test.json" \
    --device 0
else
  echo "未提供 LOCKED_IMG_DIR，跳过 locked_test 评测。"
fi
