#!/bin/zsh
set -euo pipefail
cd "$(dirname "$0")/../.."
PORT=8788
echo "正在启动 NutriLoop 本地应用工作台：http://127.0.0.1:${PORT}/showcase/"
(sleep 0.6 && open "http://127.0.0.1:${PORT}/showcase/") &
python3 code/showcase/server.py --host 127.0.0.1 --port "${PORT}"
