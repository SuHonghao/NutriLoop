#!/usr/bin/env bash
# NutriLoop CloudStudio 一键启动脚本（兼容腾讯云 CloudStudio HTTPS 反向代理与本地验证）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

HOST="0.0.0.0"
PORT="8788"
AUTO_PORT=1
INSTALL_OCR=0
DRY_RUN=0

COURSE_URL="https://cloudstudio.net/courses/36835559150264320"
LEARN_URL="https://cloudstudio.net/a/39421925908107264/learn"

usage() {
  cat <<'EOF'
用法:
  bash code/showcase/start_cloudstudio.sh [选项]

选项:
  --port <PORT>       监听端口（默认 8788）
  --host <HOST>       绑定地址（默认 0.0.0.0，供 CloudStudio 反向代理转发）
  --auto-port         端口被占用时自动顺延最多 20 个端口（默认开启）
  --no-auto-port      禁用端口自动顺延，端口被占用时直接退出
  --install-ocr       若当前 Python 缺少 rapidocr-onnxruntime 或 Pillow，自动安装
  --dry-run, --check  仅检查环境并打印预览地址与启动命令，不启动服务
  -h, --help          显示本帮助信息

环境变量透传（绝不硬编码密钥）:
  DASHSCOPE_API_KEY   可选，阿里云百炼通义千问 Key（启用 Qwen-VL 复核与 4-Agent 增强）
  X_IDE_SPACE_KEY     CloudStudio 自动注入的工作空间标识
  X_IDE_SPACE_REGION  CloudStudio 自动注入的空间地域
  X_IDE_SPACE_HOST    CloudStudio 自动注入的平台主域名（如 cloudstudio.club / cloudstudio.net）
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --port)
      if [ "$#" -lt 2 ]; then
        echo "错误: --port 缺少端口号参数" >&2
        exit 2
      fi
      PORT="$2"
      shift 2
      ;;
    --port=*)
      PORT="${1#*=}"
      shift
      ;;
    --host)
      if [ "$#" -lt 2 ]; then
        echo "错误: --host 缺少地址参数" >&2
        exit 2
      fi
      HOST="$2"
      shift 2
      ;;
    --host=*)
      HOST="${1#*=}"
      shift
      ;;
    --auto-port)
      AUTO_PORT=1
      shift
      ;;
    --no-auto-port)
      AUTO_PORT=0
      shift
      ;;
    --install-ocr)
      INSTALL_OCR=1
      shift
      ;;
    --dry-run|--check)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "错误: 未知参数 '$1'（运行 --help 查看用法）" >&2
      exit 2
      ;;
  esac
done

case "${PORT}" in
  ''|*[!0-9]*)
    echo "错误: 端口号必须为整数（收到 '${PORT}'）" >&2
    exit 2
    ;;
esac
if [ "${PORT}" -lt 1 ] || [ "${PORT}" -gt 65535 ]; then
  echo "错误: 端口号超出有效范围 1..65535（收到 '${PORT}'）" >&2
  exit 2
fi

if [ ! -f "${REPO_ROOT}/code/showcase/server.py" ]; then
  echo "错误: 未在仓库根目录 ${REPO_ROOT} 找到 code/showcase/server.py" >&2
  exit 1
fi

has_cmd() {
  [ -x "$1" ] || command -v "$1" >/dev/null 2>&1
}

CANDIDATES=(
  "${REPO_ROOT}/.venv-trial/bin/python"
  "${REPO_ROOT}/off20/runtime310/bin/python"
  "${REPO_ROOT}/../runtime310/bin/python"
  "${REPO_ROOT}/runtime/cloud310/bin/python"
  "${REPO_ROOT}/.venv/bin/python"
  "python3.12"
  "python3.11"
  "python3.10"
  "python3"
)

PY_BIN=""
HAS_OCR=0
HAS_PIL=0

# 1. 优先选择同时具备 rapidocr_onnxruntime + PIL 的解释器
for cand in "${CANDIDATES[@]}"; do
  if has_cmd "${cand}"; then
    if "${cand}" -c "import rapidocr_onnxruntime, PIL" >/dev/null 2>&1; then
      PY_BIN="${cand}"
      HAS_OCR=1
      HAS_PIL=1
      break
    fi
  fi
done

# 2. 次选已安装 Pillow 的解释器
if [ -z "${PY_BIN}" ]; then
  for cand in "${CANDIDATES[@]}"; do
    if has_cmd "${cand}"; then
      if "${cand}" -c "import PIL" >/dev/null 2>&1; then
        PY_BIN="${cand}"
        HAS_PIL=1
        break
      fi
    fi
  done
fi

# 3. 兜底选择任意可用 Python（便于 --install-ocr 安装依赖）
if [ -z "${PY_BIN}" ]; then
  for cand in "${CANDIDATES[@]}"; do
    if has_cmd "${cand}"; then
      PY_BIN="${cand}"
      break
    fi
  done
fi

if [ -z "${PY_BIN}" ]; then
  echo "错误: 未找到可用 Python 解释器。请先激活或安装 Python 3.10+。" >&2
  exit 1
fi

if [ "${INSTALL_OCR}" -eq 1 ]; then
  if [ "${HAS_OCR}" -eq 1 ] && [ "${HAS_PIL}" -eq 1 ]; then
    echo "[依赖检查] 当前解释器已具备 rapidocr-onnxruntime 与 Pillow，无需重复安装。"
  elif [ "${DRY_RUN}" -eq 1 ]; then
    echo "[dry-run] 将执行: ${PY_BIN} -m pip install Pillow rapidocr-onnxruntime"
  else
    echo "[依赖安装] 正在使用 ${PY_BIN} 安装 Pillow 与 rapidocr-onnxruntime…"
    "${PY_BIN}" -m pip install "Pillow>=10,<13" "rapidocr-onnxruntime"
    if "${PY_BIN}" -c "import rapidocr_onnxruntime, PIL" >/dev/null 2>&1; then
      HAS_OCR=1
      HAS_PIL=1
    fi
  fi
fi

if [ "${HAS_PIL}" -eq 0 ] && [ "${DRY_RUN}" -eq 0 ]; then
  echo "错误: 选中的解释器 ${PY_BIN} 缺少 Pillow (PIL)。请附加 --install-ocr 或运行 pip install Pillow。" >&2
  exit 1
fi

SPACE_KEY="${X_IDE_SPACE_KEY:-}"
SPACE_REGION="${X_IDE_SPACE_REGION:-}"
SPACE_HOST="${X_IDE_SPACE_HOST:-}"
PREVIEW_TEMPLATE="https://<X_IDE_SPACE_KEY>--${PORT}.<X_IDE_SPACE_REGION>.<X_IDE_SPACE_HOST>/showcase/"
PREVIEW_URL=""

if [ -n "${SPACE_KEY}" ]; then
  EFF_HOST="${SPACE_HOST:-cloudstudio.club}"
  if [ -n "${SPACE_REGION}" ]; then
    PREVIEW_URL="https://${SPACE_KEY}--${PORT}.${SPACE_REGION}.${EFF_HOST}/showcase/"
  else
    PREVIEW_URL="https://${SPACE_KEY}--${PORT}.${EFF_HOST}/showcase/"
  fi
fi

LOCAL_URL="http://127.0.0.1:${PORT}/showcase/"

if [ "${HAS_OCR}" -eq 1 ]; then
  OCR_LABEL="完整模式（RapidOCR + Pillow 已就绪，支持拍照自动识图与检测框）"
elif [ "${HAS_PIL}" -eq 1 ]; then
  OCR_LABEL="基础降级模式（缺 rapidocr-onnxruntime；可加 --install-ocr 补装）"
else
  OCR_LABEL="待补装依赖（缺少 Pillow 与 rapidocr-onnxruntime，请加 --install-ocr）"
fi

if [ -n "${DASHSCOPE_API_KEY:-}" ]; then
  KEY_LABEL="已检测环境变量 DASHSCOPE_API_KEY（安全透传，已脱敏）"
else
  KEY_LABEL="未设置（默认本地离线模式；可 export DASHSCOPE_API_KEY=sk-... 或在页面「API 设置」填写）"
fi

CMD=("${PY_BIN}" "code/showcase/server.py" "--cloudstudio" "--host" "${HOST}" "--port" "${PORT}")
if [ "${AUTO_PORT}" -eq 0 ]; then
  CMD=("${PY_BIN}" "code/showcase/server.py" "--host" "${HOST}" "--port" "${PORT}")
fi

echo "======================================================================"
echo "  NutriLoop · CloudStudio Web 演示服务启动器"
echo "======================================================================"
echo "  仓库目录   : ${REPO_ROOT}"
echo "  Python 路径: ${PY_BIN}"
echo "  推理能力   : ${OCR_LABEL}"
echo "  百炼密钥   : ${KEY_LABEL}"
echo "  监听绑定   : ${HOST}:${PORT} (auto-port=${AUTO_PORT})"
echo "  本地访问   : ${LOCAL_URL}"
if [ -n "${PREVIEW_URL}" ]; then
  echo "  环境检测   : 已识别腾讯云 CloudStudio 工作空间"
  echo "  CloudStudio 预览地址 : ${PREVIEW_URL}"
  echo "  备选打开   : 点击 CloudStudio 侧边栏「预览 / Preview」或「端口 (Ports)」打开 ${PORT} 端口"
else
  echo "  环境检测   : 本地终端模式（未检测到 X_IDE_SPACE_KEY）"
  echo "  CloudStudio 预览模板 : ${PREVIEW_TEMPLATE}"
  echo "  备选打开   : 在 CloudStudio 内点击侧边栏「预览 / Preview」或「端口 (Ports)」查看 ${PORT} 端口"
fi
echo "  课程空间   : ${COURSE_URL}"
echo "  学习工作区 : ${LEARN_URL}"
echo "======================================================================"

if [ "${DRY_RUN}" -eq 1 ]; then
  echo "[dry-run] 检查通过，未实际启动服务。将执行命令："
  printf ' '
  printf ' %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi

exec "${CMD[@]}"
