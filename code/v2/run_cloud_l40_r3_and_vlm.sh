#!/usr/bin/env bash
# CloudStudio L40 (48G) 一键极速实测脚本（约 4-6 分钟 / <0.8 机时）
# 对 /workspace/nl-team/nl-app 全程只读，所有结果输出至 NutriLoop/results/v2_upgrade/：
#   1. R3_feedback Native vs ONNX FP32 vs ONNX FP16 (48 图 locked_test) -> v2_onnx_benchmark.{json,csv}
#   2. 单次加载本地 Qwen2.5-VL-7B-Instruct（ModelScope 加速，bfloat16）：
#      - R3_feedback (52.08%) + Qwen2.5-VL-7B 48 图全量级联 -> r3_vlm_cascade_report.json
#      - V2 (95.14%) 5 张难例图 / 7 个失败行定向救场 -> v2_vlm_cascade_report.json
#      - 4-Agent + 68 条营养知识库 RAG 4 组实测 -> cloud_agent_smoke.json
# 用法：
#   bash code/v2/run_cloud_l40_r3_and_vlm.sh [APP_ROOT] [ONNX_OUT_DIR]
set -euo pipefail

APP_ROOT="${1:-/workspace/nl-team/nl-app}"
ONNX_OUT_DIR="${2:-/tmp/r3_onnx}"
VLM_MODEL="${VLM_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

if [ -f "$APP_ROOT/scripts/activate_cloud.sh" ]; then
  echo "=== [0/3] 激活 CloudStudio 运行环境: $APP_ROOT/scripts/activate_cloud.sh ==="
  # shellcheck disable=SC1091
  pushd "$APP_ROOT" >/dev/null && source scripts/activate_cloud.sh && popd >/dev/null
else
  echo "=== [0/3] 未找到 activate_cloud.sh，沿用当前 Python 环境: $(which python) ==="
fi

export PYTHONPATH="$REPO_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export NUTRILOOP_USE_MODELSCOPE="${NUTRILOOP_USE_MODELSCOPE:-1}"
export TOKENIZERS_PARALLELISM=false
export FLAGS_allocator_strategy=auto_growth

echo "=== [1/3] 检查 L40 GPU 并按需补齐轻量依赖（严格锁定既有 torch/paddle/numpy 版本） ==="
nvidia-smi || true

python - <<'PY'
import importlib.metadata as md
import importlib.util
from pathlib import Path
import subprocess
import sys

def _pkg_ver(name: str):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None

# 严格锁定已有核心 CUDA 轮子与 numpy，防止 pip 破坏 torch 2.3.1+cu118 / paddlepaddle-gpu 2.6.2
constraints = []
for pinned in ("torch", "torchvision", "torchaudio", "paddlepaddle-gpu", "paddlepaddle", "numpy", "onnxruntime-gpu"):
    v = _pkg_ver(pinned)
    if v:
        constraints.append(f"{pinned}=={v}")
cfile = Path("/tmp/nutriloop_l40_constraints.txt")
cfile.write_text("\n".join(constraints) + "\n", encoding="utf-8")
print("[env] Pinned constraints:", constraints, flush=True)

# 兼容 Python 3.10 + torch 2.3.1 的 transformers 区间（支持 Qwen2_5_VLForConditionalGeneration）
required = [
    ("onnx", "onnx>=1.16,<1.18", None),
    ("onnxruntime", "onnxruntime-gpu", None),
    ("onnxconverter_common", "onnxconverter-common", None),
    ("paddle2onnx", "paddle2onnx", None),
    ("transformers", "transformers>=4.49.0,<4.52.0", "4.49.0"),
    ("accelerate", "accelerate>=0.34.0,<1.7.0", None),
    ("qwen_vl_utils", "qwen-vl-utils", None),
    ("modelscope", "modelscope", None),
]

def _ver_tuple(s: str):
    parts = []
    for tok in s.split(".")[:3]:
        num = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(num) if num else 0)
    return tuple(parts)

to_install = []
for mod_name, pip_spec, min_ver in required:
    if importlib.util.find_spec(mod_name) is None:
        to_install.append(pip_spec)
        continue
    if min_ver is not None:
        cur = _pkg_ver(mod_name)
        if cur is None or _ver_tuple(cur) < _ver_tuple(min_ver):
            to_install.append(pip_spec)

if to_install:
    print("[env] Installing missing deps:", to_install, flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-cache-dir", "-c", str(cfile), *to_install],
        check=True,
    )
else:
    print("[env] All required deps already satisfied.", flush=True)

import torch
import paddle
import onnxruntime as ort
import transformers
print(
    f"[env] torch={torch.__version__} (cuda={torch.cuda.is_available()}, gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}) | "
    f"paddle={paddle.__version__} (cuda={paddle.is_compiled_with_cuda()}) | "
    f"ort={ort.__version__} (providers={ort.get_available_providers()}) | "
    f"transformers={transformers.__version__}",
    flush=True,
)
PY

echo "=== [2/3] 运行 NutriLoop L40 一体化实测套件 (ONNX + R3级联 + V2难例5图 + 4-Agent本地Qwen) ==="
mkdir -p "$REPO_ROOT/results/v2_upgrade" "$ONNX_OUT_DIR"

python -u -m v2.l40_bench_suite \
  --repo "$REPO_ROOT" \
  --app-root "$APP_ROOT" \
  --img-root "$APP_ROOT/data_assets/desensitized" \
  --onnx-out-dir "$ONNX_OUT_DIR" \
  --results-dir "$REPO_ROOT/results/v2_upgrade" \
  --vlm-model "$VLM_MODEL"

echo "=== [3/3] 校验产物并打印精简摘要（供浏览器端直接核验） ==="
ls -lh "$REPO_ROOT/results/v2_upgrade"
python - <<'PY'
import json
from pathlib import Path

d = Path("results/v2_upgrade")
out = {}
for name in ("v2_onnx_benchmark.json", "r3_vlm_cascade_report.json", "v2_vlm_cascade_report.json", "cloud_agent_smoke.json"):
    p = d / name
    if not p.is_file():
        out[name] = "MISSING"
        continue
    data = json.loads(p.read_text(encoding="utf-8"))
    if name == "v2_onnx_benchmark.json":
        out[name] = {
            "model_family": data.get("model_family"),
            "results": {
                k: {
                    "size_mb": v.get("size_mb"),
                    "size_reduction_pct": v.get("size_reduction_pct"),
                    "median_ms": v.get("median_ms"),
                    "p95_ms": v.get("p95_ms"),
                    "end_to_end": (v.get("end_to_end") or {}).get("display"),
                    "map_50": v.get("map_50"),
                }
                for k, v in (data.get("results") or {}).items()
            },
            "errors": data.get("errors"),
        }
    elif name == "r3_vlm_cascade_report.json":
        out[name] = {
            "r3_only": (data.get("r3_only") or {}).get("end_to_end", {}).get("display"),
            "r3_plus_vlm": (data.get("r3_plus_vlm") or {}).get("end_to_end", {}).get("display"),
            "delta": data.get("delta"),
            "cascade_stats": data.get("cascade_stats"),
        }
    elif name == "v2_vlm_cascade_report.json":
        out[name] = {
            "v2_only": (data.get("v2_only") or {}).get("end_to_end", {}).get("display"),
            "v2_plus_vlm_strict": (data.get("v2_plus_vlm") or {}).get("end_to_end", {}).get("display"),
            "v2_plus_vlm_text_exact": (data.get("v2_plus_vlm") or {}).get("text_nrv_exact_projected", {}).get("display"),
            "delta": data.get("delta"),
        }
    elif name == "cloud_agent_smoke.json":
        out[name] = {
            "ok": data.get("ok"),
            "llm_mode": data.get("llm_mode"),
            "assertions": data.get("assertions"),
            "cases": [
                {"case_id": c["case_id"], "light": c["traffic_light"], "score": c["score"], "llm_used": c["llm_used"], "headline": c["headline"]}
                for c in (data.get("cases") or [])
            ],
            "pk_winner": (data.get("pk_case") or {}).get("winner_name"),
        }
print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
PY
