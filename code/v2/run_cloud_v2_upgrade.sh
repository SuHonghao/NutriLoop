#!/usr/bin/env bash
# CloudStudio L40 GPU 一键升级评测脚本（Lab 4 ONNX 压缩加速 + VLM 难例级联救场 + 4-Agent 本地 Qwen 冒烟验证）
# 用法：
#   bash code/v2/run_cloud_v2_upgrade.sh [WEIGHTS_DIR] [IMG_DIR] [ONNX_OUT_DIR]
# 可选环境变量：
#   SPLIT=locked_test                      # 评测集 (locked_test | val_fixed)
#   VLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct  # 本地多模态外援模型（默认自动优先 ModelScope 镜像）
#   NUTRILOOP_USE_MODELSCOPE=1             # 国内环境加速下载（设为 0 则直连 HuggingFace）
#   V2_EVAL_JSON=/path/to/eval_v2.json     # 若已有 V2 评测 JSON，可复用跳过重复 V2 推理
#   NUTRILOOP_LLM_BASE_URL=...             # 若已另起 vLLM/Ollama 服务，Agent 冒烟直连该地址
set -euo pipefail

WEIGHTS_DIR="${1:-/workspace/v2_work/out/weights}"
IMG_DIR="${2:-data_assets/desensitized}"
ONNX_OUT_DIR="${3:-/workspace/v2_work/out/onnx}"

SPLIT="${SPLIT:-locked_test}"
VLM_MODEL="${VLM_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
V2_EVAL_JSON="${V2_EVAL_JSON:-}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

RESULTS_DIR="$REPO_ROOT/results/v2_upgrade"
mkdir -p "$RESULTS_DIR" "$ONNX_OUT_DIR"

export PYTHONPATH="$REPO_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export NUTRILOOP_USE_MODELSCOPE="${NUTRILOOP_USE_MODELSCOPE:-1}"
export TOKENIZERS_PARALLELISM=false

echo "=== [1/4] 检查 GPU 环境并按需安装轻量依赖（锁定既有 Torch/Paddle CUDA 版本） ==="
nvidia-smi || true

python - <<'PY'
import importlib.metadata as md
import importlib.util
from pathlib import Path
from packaging.version import Version
import subprocess
import sys

def _pkg_ver(name: str):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None

# 1. 锁定既有 torch / paddle 版本，防止 pip 安装依赖时误覆盖 CUDA 轮子
constraints = []
for pinned in ("torch", "torchvision", "torchaudio", "paddlepaddle-gpu", "paddlepaddle", "numpy"):
    v = _pkg_ver(pinned)
    if v:
        constraints.append(f"{pinned}=={v}")
cfile = Path("/tmp/nutriloop_cuda_constraints.txt")
cfile.write_text("\n".join(constraints) + "\n", encoding="utf-8")
print("[env] Pinned constraints:", constraints, flush=True)

# 2. 检查缺失依赖
required = [
    ("onnx", "onnx", None),
    ("onnxruntime", "onnxruntime-gpu", None),
    ("onnxconverter_common", "onnxconverter-common", None),
    ("paddle2onnx", "paddle2onnx", None),
    ("transformers", "transformers>=4.49", "4.49.0"),
    ("accelerate", "accelerate", None),
    ("qwen_vl_utils", "qwen-vl-utils", None),
    ("modelscope", "modelscope", None),
]
to_install = []
for mod_name, pip_spec, min_ver in required:
    spec_ok = importlib.util.find_spec(mod_name) is not None
    if not spec_ok:
        to_install.append(pip_spec)
        continue
    if min_ver is not None:
        cur = _pkg_ver(mod_name)
        if cur is None or Version(cur) < Version(min_ver):
            to_install.append(pip_spec)

if to_install:
    print("[env] Installing missing deps:", to_install, flush=True)
    cmd = [sys.executable, "-m", "pip", "install", "--no-cache-dir", "-c", str(cfile), *to_install]
    subprocess.run(cmd, check=True)
else:
    print("[env] All required upgrade dependencies already installed.", flush=True)

import torch
import paddle
import onnxruntime as ort
import transformers
print(
    f"[env] torch={torch.__version__} (cuda={torch.cuda.is_available()}), "
    f"paddle={paddle.__version__} (cuda={paddle.is_compiled_with_cuda()}), "
    f"ort={ort.__version__} (providers={ort.get_available_providers()}), "
    f"transformers={transformers.__version__}",
    flush=True,
)
PY

echo "=== [2/4] Lab 4: V2 三阶段 ONNX (FP32/FP16) 导出与同机公平对测 ($SPLIT) ==="
python -u -m v2.export_v2_onnx \
  --repo "$REPO_ROOT" \
  --weights "$WEIGHTS_DIR" \
  --out-dir "$ONNX_OUT_DIR" \
  --split "$SPLIT" \
  --img-root "$IMG_DIR" \
  --report-out "$RESULTS_DIR/v2_onnx_benchmark.json" \
  --csv-out "$RESULTS_DIR/v2_onnx_benchmark.csv" \
  --precisions fp32,fp16 \
  --device 0

echo "=== [3/4] V2 + 本地 Qwen2.5-VL-7B-Instruct 难例级联救场评测 ($SPLIT) ==="
VLM_ARGS=(
  --repo "$REPO_ROOT"
  --split "$SPLIT"
  --img-root "$IMG_DIR"
  --backend local_hf
  --model "$VLM_MODEL"
  --out "$RESULTS_DIR/v2_vlm_cascade_report.json"
  --device 0
)
if [ -n "$V2_EVAL_JSON" ] && [ -f "$V2_EVAL_JSON" ]; then
  echo "[vlm] Reusing existing V2 eval JSON: $V2_EVAL_JSON"
  VLM_ARGS+=(--v2-eval-json "$V2_EVAL_JSON")
else
  VLM_ARGS+=(--weights "$WEIGHTS_DIR")
fi
python -u -m v2.vlm_cascade "${VLM_ARGS[@]}"

echo "=== [4/4] 4-Agent + 营养知识库 RAG 流水线本地 Qwen 冒烟测试 ==="
VLM_MODEL="$VLM_MODEL" RESULTS_DIR="$RESULTS_DIR" python -u - <<'PY'
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from time import perf_counter

from core.multi_agent import LLMConfig, NutriAgentOrchestrator
from v2.vlm_cascade import VLMRescuer

results_dir = Path(os.environ["RESULTS_DIR"])
vlm_model_name = os.environ["VLM_MODEL"]
external_base = (os.getenv("NUTRILOOP_LLM_BASE_URL") or "").strip()

server = None
bridge_thread = None
llm_mode = "offline_fallback"

def _start_local_qwen_openai_bridge(model_name: str):
    """基于已缓存的本地 Qwen2.5-VL 模型启动临时 localhost OpenAI /v1/chat/completions 桥接。"""
    import torch

    rescuer = VLMRescuer(backend="local_hf", model=model_name)
    rescuer._ensure_local_hf()
    model = rescuer._hf_model
    processor = rescuer._hf_processor
    target_device = next(model.parameters()).device
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req_body = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = req_body.get("messages") or []
            norm_msgs = []
            for m in msgs:
                content = m.get("content", "")
                if isinstance(content, str):
                    norm_msgs.append({"role": m.get("role", "user"), "content": [{"type": "text", "text": content}]})
                else:
                    norm_msgs.append(m)
            max_tok = int(req_body.get("max_tokens") or 384)
            with lock:
                prompt = processor.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[prompt], padding=True, return_tensors="pt")
                inputs = {k: v.to(target_device) if hasattr(v, "to") else v for k, v in inputs.items()}
                with torch.inference_mode():
                    gen = model.generate(**inputs, max_new_tokens=max_tok, do_sample=False)
                trimmed = gen[:, inputs["input_ids"].shape[1]:]
                text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]

            resp = {
                "id": "chatcmpl-local-qwen-smoke",
                "object": "chat.completion",
                "model": model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            }
            raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, t, f"http://127.0.0.1:{port}/v1"

t_start = perf_counter()
try:
    if external_base:
        llm_cfg = LLMConfig(
            provider="openai",
            base_url=external_base,
            api_key=os.getenv("NUTRILOOP_LLM_API_KEY", ""),
            model=os.getenv("NUTRILOOP_LLM_MODEL", vlm_model_name),
            timeout_s=45.0,
        )
        llm_mode = "external_openai_compatible"
    else:
        try:
            server, bridge_thread, local_url = _start_local_qwen_openai_bridge(vlm_model_name)
            llm_cfg = LLMConfig(
                provider="openai",
                base_url=local_url,
                api_key="local-qwen",
                model=vlm_model_name,
                timeout_s=60.0,
            )
            llm_mode = "local_qwen_hf_bridge"
        except Exception as exc:
            print(f"[agent-smoke] Local Qwen bridge unavailable, falling back to offline KB: {exc}", flush=True)
            llm_cfg = LLMConfig(provider="offline")
            llm_mode = f"offline_fallback ({type(exc).__name__})"

    with TemporaryDirectory() as tmp_db:
        orch = NutriAgentOrchestrator(llm_config=llm_cfg, db_root=Path(tmp_db))
        presets = orch.presets()
        kb_hits = orch.kb_search("GB 28050 钠 控盐", top_k=4)

        advisory_normal = orch.run_advisory({
            "snack_name": "麻辣面筋辣条",
            "basis": "100g",
            "portion": 50,
            "solid": True,
            "readings": {
                "energy_row": "能量 1680千焦 20%",
                "protein_row": "蛋白质 8.5克 14%",
                "sodium_row": "钠 2450毫克 123%",
            },
            "ingredients_text": "小麦粉、植物油、饮用水、食用盐、白砂糖、辣椒、谷氨酸钠、特丁基对苯二酚",
            "user_profile": {
                "goal": "low_sodium",
                "age_group": "adult",
                "conditions": ["hypertension"],
                "allergens": [],
                "custom_note": "近期血压偏高，想控制钠摄入",
            },
        })

        advisory_allergen = orch.run_advisory({
            "snack_name": "坚果巧克力能量棒",
            "basis": "100g",
            "portion": 40,
            "solid": True,
            "readings": {
                "energy_row": "能量 2120千焦 25%",
                "protein_row": "蛋白质 14.0克 23%",
                "sodium_row": "钠 180毫克 9%",
            },
            "ingredients_text": "花生仁、巴旦木、乳清蛋白粉、可可脂、白砂糖、大豆磷脂",
            "user_profile": {
                "goal": "allergy_sensitive",
                "age_group": "adult",
                "conditions": [],
                "allergens": ["花生", "坚果"],
                "custom_note": "对花生坚果严重过敏",
            },
        })

        pk_result = orch.compare_snacks(
            {
                "snack_name": "麻辣面筋辣条",
                "basis": "100g",
                "portion": 50,
                "readings": {
                    "energy_row": "能量 1680千焦 20%",
                    "protein_row": "蛋白质 8.5克 14%",
                    "sodium_row": "钠 2450毫克 123%",
                },
                "ingredients_text": "小麦粉、植物油、食用盐、谷氨酸钠",
            },
            {
                "snack_name": "即食低脂鸡胸肉",
                "basis": "100g",
                "portion": 100,
                "readings": {
                    "energy_row": "能量 540千焦 6%",
                    "protein_row": "蛋白质 24.5克 41%",
                    "sodium_row": "钠 420毫克 21%",
                },
                "ingredients_text": "鸡胸肉、饮用水、食用盐、香辛料",
            },
            {"goal": "fat_loss", "allergens": []},
        )

        orch.ledger_add({
            "snack_name": "即食低脂鸡胸肉",
            "energy_kj": 540.0,
            "protein_g": 24.5,
            "sodium_mg": 420.0,
        })
        ledger_state = orch.ledger_today({"goal": "fat_loss"})

    smoke_report = {
        "ok": bool(
            advisory_normal.get("ok")
            and advisory_allergen.get("ok")
            and advisory_allergen.get("traffic_light") == "RED"
            and (advisory_allergen.get("safety_audit") or {}).get("allergen_redline") is True
            and pk_result.get("winner") in ("A", "B", "TIE")
            and len(kb_hits) > 0
        ),
        "llm_mode": llm_mode,
        "model": vlm_model_name,
        "elapsed_s": round(perf_counter() - t_start, 2),
        "kb_stats": presets.get("kb_stats"),
        "kb_search_hits": len(kb_hits),
        "advisory_normal": {
            "snack_name": advisory_normal.get("snack_name"),
            "traffic_light": advisory_normal.get("traffic_light"),
            "score": advisory_normal.get("score"),
            "headline": advisory_normal.get("headline"),
            "llm_used": advisory_normal.get("llm_used"),
            "llm_source": advisory_normal.get("llm_source"),
            "citations_count": len(advisory_normal.get("kb_citations") or []),
            "trace_agents": [t.get("agent_id") for t in (advisory_normal.get("trace") or [])],
            "safety_passed": (advisory_normal.get("safety_audit") or {}).get("passed"),
        },
        "advisory_allergen": {
            "snack_name": advisory_allergen.get("snack_name"),
            "traffic_light": advisory_allergen.get("traffic_light"),
            "allergen_redline": (advisory_allergen.get("safety_audit") or {}).get("allergen_redline"),
            "headline": advisory_allergen.get("headline"),
        },
        "pk_smoke": {
            "winner": pk_result.get("winner"),
            "winner_name": pk_result.get("winner_name"),
            "reason": pk_result.get("reason"),
        },
        "ledger_smoke": {
            "entries": len(ledger_state.get("entries") or []),
            "totals": ledger_state.get("totals"),
        },
    }
    out_path = results_dir / "cloud_agent_smoke.json"
    out_path.write_text(json.dumps(smoke_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[agent-smoke] Done (ok={smoke_report['ok']}, llm_mode={llm_mode}) -> {out_path}", flush=True)
    if not smoke_report["ok"]:
        raise SystemExit(1)
finally:
    if server is not None:
        server.shutdown()
        server.server_close()
PY

echo "=== 全部 CloudStudio V2 升级评测完成！输出位于 $RESULTS_DIR ==="
ls -lh "$RESULTS_DIR"
