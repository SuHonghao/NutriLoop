#!/bin/zsh
set -euo pipefail
cd "$(dirname "$0")/../.."

BASE_PORT=8788
MAX_PORT=$((BASE_PORT + 20))

CANDIDATES=(
  ".venv-trial/bin/python"
  ".venv/bin/python"
  "../nl-app/.venv-trial/bin/python"
  "../nl-app/.venv/bin/python"
  "$HOME/.local/bin/python3.12"
  "python3.12"
  "python3.11"
  "python3.10"
  "python3"
)

has_cmd() {
  [ -x "$1" ] || command -v "$1" >/dev/null 2>&1
}

# 1. 优先选用已安装 rapidocr-onnxruntime + PIL 的通用 OCR 环境
PY_BIN=""
HAS_OCR=0
for candidate in "${CANDIDATES[@]}"; do
  if has_cmd "$candidate"; then
    if "$candidate" -c 'import rapidocr_onnxruntime, PIL' >/dev/null 2>&1; then
      PY_BIN="$candidate"
      HAS_OCR=1
      break
    fi
  fi
done

# 2. 若未装 rapidocr-onnxruntime，回退到含 PIL 的环境（优先项目 .venv 而非系统/Anaconda python3）
if [ -z "$PY_BIN" ]; then
  for candidate in "${CANDIDATES[@]}"; do
    if has_cmd "$candidate"; then
      if "$candidate" -c 'import PIL' >/dev/null 2>&1; then
        PY_BIN="$candidate"
        break
      fi
    fi
  done
fi

if [ -z "$PY_BIN" ]; then
  echo "❌ 未找到可用的 Python（需安装 Pillow / PIL）。请先激活或创建项目虚拟环境 .venv。"
  exit 1
fi

if [ "$HAS_OCR" -eq 1 ]; then
  echo "✓ 已检测到通用 OCR 推理环境：$PY_BIN"
else
  echo "⚠️  未检测到已安装 rapidocr-onnxruntime 的环境，将使用 $PY_BIN 以基础模式启动（AI 营养顾问/进化对比完整可用，上传照片需手工补录）。"
  echo "   如需自动识别，请运行：.venv-trial/bin/python -m pip install -r requirements-trial.txt"
fi

get_listen_pids() {
  lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null || true
}

is_nutriloop_showcase_pid() {
  local cmd
  cmd="$(ps -p "$1" -o command= 2>/dev/null || true)"
  case "$cmd" in
    *code/showcase/server.py*|*NutriLoop*showcase/server.py*) return 0 ;;
    *) return 1 ;;
  esac
}

# 3. 检测默认端口 8788：若是旧版 NutriLoop 展示页则平滑重启刷新；若是其他应用则保留并顺延端口
PORT="$BASE_PORT"
EXISTING_PIDS=($(get_listen_pids "$PORT"))
if [ "${#EXISTING_PIDS[@]}" -gt 0 ]; then
  ALL_NUTRILOOP=1
  for pid in "${EXISTING_PIDS[@]}"; do
    if ! is_nutriloop_showcase_pid "$pid"; then
      ALL_NUTRILOOP=0
      break
    fi
  done

  if [ "$ALL_NUTRILOOP" -eq 1 ]; then
    echo "↻ 检测到旧版 NutriLoop 展示页占用端口 ${PORT}（PID: ${EXISTING_PIDS[*]}），正在平滑停止以加载最新版本…"
    for pid in "${EXISTING_PIDS[@]}"; do
      kill "$pid" 2>/dev/null || true
    done
    for _ in {1..20}; do
      if [ -z "$(get_listen_pids "$PORT")" ]; then
        break
      fi
      sleep 0.1
    done
  else
    echo "ℹ️  端口 ${PORT} 已被其他程序占用，不终止原程序，自动寻找下一个空闲端口…"
  fi
fi

while [ "$PORT" -le "$MAX_PORT" ]; do
  if [ -z "$(get_listen_pids "$PORT")" ]; then
    break
  fi
  PORT=$((PORT + 1))
done

if [ "$PORT" -gt "$MAX_PORT" ]; then
  echo "❌ 端口 ${BASE_PORT}–${MAX_PORT} 均已被占用，请先释放任一端口后重试。"
  exit 1
fi

echo "正在启动 NutriLoop 本地应用工作台（目标端口 ${PORT}）…"
"$PY_BIN" code/showcase/server.py --host 127.0.0.1 --port "${PORT}" --auto-port &
SERVER_PID=$!

cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
}
trap cleanup INT TERM

# 4. 等待服务健康检查通过后再打开浏览器，避免弹出失效或旧版本页面
ACTUAL_PORT="$PORT"
READY=0
for _ in {1..50}; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    break
  fi
  BOUND_PORT="$(lsof -Pan -p "$SERVER_PID" -iTCP -sTCP:LISTEN -Fn 2>/dev/null | sed -n 's/^n.*:\([0-9][0-9]*\)$/\1/p' | head -n 1 || true)"
  if [ -n "$BOUND_PORT" ]; then
    ACTUAL_PORT="$BOUND_PORT"
  fi
  if curl -sf --max-time 0.5 "http://127.0.0.1:${ACTUAL_PORT}/api/status" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.1
done

if [ "$READY" -eq 1 ]; then
  URL="http://127.0.0.1:${ACTUAL_PORT}/showcase/"
  echo "✓ 服务已就绪，正在浏览器打开：${URL}"
  open "${URL}" >/dev/null 2>&1 || true
  wait "$SERVER_PID"
else
  echo "❌ NutriLoop 展示页启动失败，请查看上方报错信息。"
  wait "$SERVER_PID" || true
  exit 1
fi
