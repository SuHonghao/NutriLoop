#!/bin/bash
# 双击启动独立的 PP-OCRv4 试读服务。启动器不导入任何训练框架。
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}"
unset NUTRILOOP_ALLOW_TRAIN
for cmd in python3.12 python3.11 python3.10 python3 "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"; do
  if "$cmd" -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12)' >/dev/null 2>&1; then
    python_bin=$cmd
    break
  fi
done
if [ -z "${python_bin:-}" ]; then
  echo '需要安装 Python 3.10 至 3.12。采集助手（code/tools/采集助手.html）可直接双击打开，无需 Python。'
  exit 1
fi
# 已启动的本项目试读服务可直接复用。
if "$python_bin" - <<'PY'
from urllib.request import urlopen
import json
try:
    with urlopen("http://127.0.0.1:8765/api/status",timeout=2) as r:
        body=json.load(r)
        assert body.get("demo") and body.get("version")=="通用 OCR"
except Exception:
    raise SystemExit(1)
PY
then
  echo '已有 NutriLoop 试用服务运行中，打开 http://127.0.0.1:8765/'
  open http://127.0.0.1:8765/
  exit 0
fi
if [ ! -x .venv-trial/bin/python ]; then
  "$python_bin" -m venv .venv-trial
fi
if ! .venv-trial/bin/python -c 'import rapidocr_onnxruntime,fastapi,httpx,uvicorn,multipart; import backend.main' >/dev/null 2>&1; then
  echo '首次启动需联网安装应用和通用 OCR 推理依赖。'
  .venv-trial/bin/python -m pip install -r requirements-trial.txt
fi
echo '载入试读模型后，请打开 http://127.0.0.1:8765/ 。按 Control + C 关闭。'
exec .venv-trial/bin/python -m frontend.app --demo --trial-ocr --port 8765 --open
