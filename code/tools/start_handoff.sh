#!/usr/bin/env bash
# No browser authentication, credential copy, training, or automatic submission.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}"
mode="${1:-}"
case "$mode" in
  local|cloud) ;;
  *) echo '请用 bash code/tools/start_handoff.sh local 或 bash code/tools/start_handoff.sh cloud' >&2; exit 2 ;;
esac
pin=35597ee727a8d4f9c8b42d99889b2c9c5bce4f83
git cat-file -e "$pin^{commit}" || { echo '代码历史不全。请用完整的 main 克隆或交接 bundle。' >&2; exit 1; }
for part in initial baseline R0 R1; do
  test -f "../nl-assets/NL-$part.zip" || { echo "缺少 ../nl-assets/NL-$part.zip" >&2; exit 1; }
done
if [[ ! -e ../nl-app ]]; then
  git worktree add --detach ../nl-app "$pin"
fi
test -f ../nl-app/configs/training.json || { echo '请保留原目录，在空的父目录中重新开始。' >&2; exit 1; }

pick_py310_312() {
  for cand in \
    "$(command -v python3.12 2>/dev/null || true)" \
    "$(command -v python3.11 2>/dev/null || true)" \
    "$(command -v python3.10 2>/dev/null || true)" \
    /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3.10 \
    /usr/local/bin/python3.12 /usr/local/bin/python3.11 /usr/local/bin/python3.10 \
    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
    /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 \
    /Library/Frameworks/Python.framework/Versions/3.10/bin/python3 \
    "$(command -v python3 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]] && "$cand" -c 'import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)' 2>/dev/null; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

if [[ ! -x .venv/bin/python ]]; then
  interpreter="$(pick_py310_312 || command -v python3)"
  "$interpreter" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,13), "需要 Python 3.10 至 3.13"'
  "$interpreter" -m venv .venv
fi
py=.venv/bin/python
if ! "$py" -c 'import PIL,numpy,yaml,requests,fastapi,uvicorn,httpx,pytest,multipart' 2>/dev/null; then
  "$py" -m pip install -r requirements.txt
fi
if [[ -f ../nl-app/registry/model_registry.json ]] && "$py" -B code/tools/handoff.py verify --root ../nl-app; then
  echo '沿用已有正式目录。'
else
  "$py" -B code/tools/handoff.py restore --root ../nl-app --assets ../nl-assets
  "$py" -B code/tools/handoff.py verify --root ../nl-app
fi
if [[ "$mode" = local ]]; then
  if [[ ! -x ../nl-ls/bin/python ]] || ! ../nl-ls/bin/python -c 'import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)' 2>/dev/null; then
    ls_py="$(pick_py310_312)" || { echo 'Label Studio 1.23.2 需要本机安装 Python 3.10–3.12' >&2; exit 1; }
    rm -rf ../nl-ls
    "$ls_py" -m venv ../nl-ls
  fi
  if ! ../nl-ls/bin/python -c 'import importlib.metadata as m; assert m.version("label-studio")=="1.23.2"' 2>/dev/null; then
    ../nl-ls/bin/python -m pip install label-studio==1.23.2
  fi
  if [[ ! -f ../nl-app/data_assets/selections/R1_labor.json ]]; then
    "$py" -B code/tools/review_round.py --root ../nl-app --round R1 --review-dir ../nl-review-R1 --label-studio ../nl-ls/bin/label-studio --check
    echo '核验结束。请按 docs/archive/handoff.md 启动或继续精标，同一目录保留进度。'
  fi
else
  echo '资料已恢复。GPU 环境准备与分支训练见 docs/archive/continue.md。'
fi
