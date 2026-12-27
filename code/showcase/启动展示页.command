#!/bin/zsh
set -euo pipefail
cd "$(dirname "$0")/../.."
PORT=8788

# 优先选用已安装 rapidocr-onnxruntime 通用 OCR 的虚拟环境，避免上传照片后回退为纯手工补录
PY_BIN=""
for candidate in \
  ".venv-trial/bin/python" \
  ".venv/bin/python" \
  "$HOME/.local/bin/python3.12" \
  "python3.12" "python3.11" "python3.10" "python3"; do
  if command -v "$candidate" >/dev/null 2>&1 || [ -x "$candidate" ]; then
    if "$candidate" -c 'import rapidocr_onnxruntime, PIL' >/dev/null 2>&1; then
      PY_BIN="$candidate"
      break
    fi
  fi
done

if [ -z "$PY_BIN" ]; then
  echo "⚠️  未检测到已安装 rapidocr-onnxruntime 的环境，将先以基础模式启动（上传照片需手工补录）。"
  echo "   如需自动识别，请运行：.venv-trial/bin/python -m pip install -r requirements-trial.txt"
  PY_BIN="python3"
else
  echo "✓ 已检测到通用 OCR 推理环境：$PY_BIN"
fi

echo "正在启动 NutriLoop 本地应用工作台：http://127.0.0.1:${PORT}/showcase/"
(sleep 0.8 && open "http://127.0.0.1:${PORT}/showcase/") &
exec "$PY_BIN" code/showcase/server.py --host 127.0.0.1 --port "${PORT}"
