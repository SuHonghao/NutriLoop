"""食品包装图一站式「营养成分表 + 配料表」视觉提取与 Qwen/DashScope 连通性测试模块。

支持三种工作模式并自动择优融合：
  1. **阿里云通义千问（Qwen-VL / DashScope OpenAI 兼容）** 或任意 OpenAI 兼容 / Ollama VLM：
     一张图同时识别食品名称、计量基准、能量/蛋白质/钠三行（含单位与 NRV%）以及完整配料表原文；
  2. **本地免 GPU RapidOCR（`TrialOCR`）**：
     无 API Key 或云端 VLM 失败/漏字段时，自动执行 `TrialOCR.rectify_and_predict` 获取三行营养读数，
     并通过 RapidOCR 全图文本行抽取配料表与计量基准；
  3. **混合模式（`hybrid`）**：
     VLM 与本地 OCR 均参与时，对三行营养数据严格按 GB 28050 NRV% 数学闭环择优合并，绝不以冲突读数覆盖合法读数。
"""
from __future__ import annotations

import base64
from io import BytesIO
import json
import os
import re
from time import perf_counter
from typing import Any
from urllib import error as url_error
from urllib import request as url_request

import numpy as np
from PIL import Image

from core.desensitizer import sanitize
from core.inference import rgb
from core.nrv_validator import BASES, LABELS, NAMES, validate

QWEN_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_QWEN_LLM_MODEL = "qwen-plus"
DEFAULT_QWEN_VLM_MODEL = "qwen-vl-max"

QWEN_VL_FALLBACK_MODELS: tuple[str, ...] = (
    "qwen-vl-max-latest",
    "qwen-vl-plus-latest",
    "qwen3-vl-plus",
    "qwen-vl-max",
    "qwen-vl-plus",
    "qwen2.5-vl-72b-instruct",
    "qwen2.5-vl-7b-instruct",
    "qwen3-vl-flash",
)
QWEN_TEXT_FALLBACK_MODELS: tuple[str, ...] = (
    "qwen-plus-latest",
    "qwen-plus",
    "qwen-turbo-latest",
    "qwen-turbo",
    "qwen-max",
    "qwen3-max",
)

# 进程级工作模型缓存：(normalized_base_url, "vl" | "text") -> working_model_id
_WORKING_MODEL_CACHE: dict[tuple[str, str], str] = {}
_MAX_404_RETRIES = 6

_ING_HEADER_RE = re.compile(
    r"(?:配\s*料\s*表|主\s*要\s*配\s*料|配\s*料|主\s*要\s*原\s*料|原\s*料|(?<!营养)成\s*分\s*表|(?<!营养)成\s*分)\s*[:：]?\s*",
    re.I,
)
_ING_STOP_RE = re.compile(
    r"(?:营养成分表|营养成分|营养素参考值|NRV\s*%|保质期|贮存条件|贮存方式|储存条件|储存方式|储藏方式|存放条件|"
    r"生产日期|产品标准号|产品标准代号|执行标准|食品生产许可证|生产许可证|SC\d{10,}|致敏物质|过敏原|过敏提示|"
    r"净含量|净重|规格|产地|制造商|生产商|委托方|受委托方|地址|联系电话|服务热线|食用方法|温馨提示|"
    r"条形码|产品类型|产品类别)",
    re.I,
)
_ING_SEP_RE = re.compile(r"[、,，;；\n\r]+")
_ING_ITEM_NOISE_RE = re.compile(r"^[\s:：·•\-—|/]+|[\s。.;；:：·•\-—|/]+$")

_BASIS_100ML_RE = re.compile(r"每\s*100\s*(?:ml|毫升)", re.I)
_BASIS_100G_RE = re.compile(r"每\s*100\s*(?:g|克)(?!\s*ml)", re.I)
_BASIS_SERVING_RE = re.compile(
    r"每\s*(?:份|袋|包|瓶|罐|听|杯|支|条|块|片|粒|盒)\s*(?:[\(（]\s*(\d+(?:\.\d+)?)\s*(ml|毫升|g|克)\s*[\)）])?",
    re.I,
)
_BASIS_NUM_UNIT_RE = re.compile(
    r"每\s*(\d+(?:\.\d+)?)\s*(ml|毫升|g|克)",
    re.I,
)

_UNIT_FIXES = [
    (re.compile(r"干焦|千集|千售|干集"), "千焦"),
    (re.compile(r"高元|毫元|毫免|毫亮"), "毫克"),
    (re.compile(r"蛋自质|蛋日质"), "蛋白质"),
    (re.compile(r"(?<=[0-9])\s*[kK][jJ]"), "kJ"),
    (re.compile(r"(?<=[0-9])\s*[mM][gG]"), "mg"),
]


def _normalize_row_text(label: str, text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    for pat, repl in _UNIT_FIXES:
        t = pat.sub(repl, t)
    t = re.sub(r"(千焦|kJ|克|g|毫克|mg)[.,，。·:：;；]+(?=\d{1,3}%)", r"\1 ", t)
    t = re.sub(r"\s+", " ", t)
    name = NAMES.get(label, "")
    if name:
        if t.startswith(name) and len(t) > len(name) and t[len(name)] != " ":
            t = name + " " + t[len(name):]
        elif not t.startswith(name) and re.match(r"^\d", t):
            t = f"{name} {t}"
    return t


def _split_top_level_ingredients(text: str) -> list[str]:
    """按中文顿号/逗号切分配料项，保留括号内复合配料（如 植脂末（葡萄糖浆、氢化植物油））整体性。"""
    s = (text or "").strip()
    if not s:
        return []
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in s:
        if ch in "（(":
            depth += 1
            buf.append(ch)
        elif ch in "）)":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif depth == 0 and ch in "、,，;；\n\r":
            token = _ING_ITEM_NOISE_RE.sub("", "".join(buf)).strip()
            if token:
                parts.append(token)
            buf = []
        else:
            buf.append(ch)
    tail = _ING_ITEM_NOISE_RE.sub("", "".join(buf)).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_ingredients_from_ocr_lines(lines: list[str]) -> str:
    """从全图 OCR 文本行中抽取干净的中文配料表文本（以「、」连接）。

    匹配 `配料表`/`配料`/`主要原料`/`成分` 之后的连续内容，
    并在遇到 `营养成分表`/`保质期`/`贮存`/`生产日期`/`产品标准`/`致敏`/`净含量`/`产地` 等段落前干净截断。
    """
    clean_lines = [re.sub(r"\s+", " ", str(ln or "")).strip() for ln in (lines or [])]
    clean_lines = [ln for ln in clean_lines if ln]
    if not clean_lines:
        return ""

    collecting = False
    chunks: list[str] = []

    for line in clean_lines:
        if not collecting:
            m = _ING_HEADER_RE.search(line)
            if not m:
                continue
            collecting = True
            rest = line[m.end():].strip()
            if rest:
                stop_m = _ING_STOP_RE.search(rest)
                if stop_m:
                    before = rest[: stop_m.start()].strip()
                    if before:
                        chunks.append(before)
                    break
                chunks.append(rest)
            continue

        # 正在收集配料续行
        stop_m = _ING_STOP_RE.search(line)
        if stop_m:
            before = line[: stop_m.start()].strip()
            if before:
                chunks.append(before)
            break
        # 若出现明显的营养表数字行（如 能量 1527千焦 18%），也及时停止
        if re.match(r"^(?:能量|蛋白质|脂肪|碳水化合物|钠)\s+\d", line):
            break
        chunks.append(line)

    if not chunks:
        return ""

    # 拼接跨行断裂：若前一段以分隔符或左括号结尾直接连，否则检查是否自然拼接
    joined = ""
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        if not joined:
            joined = chunk
            continue
        # 计算当前未闭合括号数
        open_parens = joined.count("（") + joined.count("(") - joined.count("）") - joined.count(")")
        if joined[-1] in "、,，;；（(" or chunk[0] in "、,，;；）)" or open_parens > 0:
            joined += chunk
        elif re.search(r"[\u4e00-\u9fff]$", joined) and re.match(r"^[\u4e00-\u9fff]", chunk):
            # 判断是词内折行还是新配料项：若两段均不含顿号且短，可能为换行省略顿号
            if "、" not in chunk and "，" not in chunk and "," not in chunk and len(joined) >= 2 and len(chunk) >= 2:
                joined += "、" + chunk
            else:
                joined += chunk
        else:
            joined += "、" + chunk

    joined = re.sub(r"。\s*$", "", joined).strip()
    items = _split_top_level_ingredients(joined)
    if not items:
        return _ING_ITEM_NOISE_RE.sub("", joined).strip()

    # 去重保序（避免同一行被 OCR 重复检出）
    deduped: list[str] = []
    seen: set[str] = set()
    for it in items:
        key = re.sub(r"\s+", "", it)
        if key and key not in seen:
            seen.add(key)
            deduped.append(it)
    return "、".join(deduped)


def infer_basis_from_ocr_lines(lines: list[str]) -> tuple[str, float | None, str]:
    """从 OCR 文本行推断计量基准 `("100g"|"100mL"|"serving", serving_size, serving_unit)`。"""
    clean_lines = [str(ln or "").strip() for ln in (lines or []) if str(ln or "").strip()]
    if not clean_lines:
        return "100g", None, "g"

    joined = " ".join(clean_lines)

    # 优先检查明确的每 100mL / 每 100g
    if _BASIS_100ML_RE.search(joined):
        return "100mL", None, "mL"
    if _BASIS_100G_RE.search(joined):
        return "100g", None, "g"

    # 检查「每份(30g)」「每瓶(250mL)」等按份标识
    m_srv = _BASIS_SERVING_RE.search(joined)
    if m_srv:
        size_val = float(m_srv.group(1)) if m_srv.group(1) else None
        raw_u = (m_srv.group(2) or "").lower()
        unit = "mL" if raw_u in ("ml", "毫升") else "g"
        return "serving", size_val, unit

    # 检查「每30g」「每250mL」等非 100 计量基准
    for m_num in _BASIS_NUM_UNIT_RE.finditer(joined):
        val = float(m_num.group(1))
        raw_u = m_num.group(2).lower()
        unit = "mL" if raw_u in ("ml", "毫升") else "g"
        if abs(val - 100.0) < 1e-6:
            return ("100mL" if unit == "mL" else "100g"), None, unit
        if 1.0 <= val <= 2000.0:
            return "serving", val, unit

    return "100g", None, "g"


def _extract_cfg_dict(llm_config: Any) -> dict[str, Any]:
    if llm_config is None:
        return {}
    if isinstance(llm_config, dict):
        return dict(llm_config)
    # 支持 dataclass / LLMConfig 对象
    out: dict[str, Any] = {}
    for field in ("provider", "base_url", "api_key", "model", "vlm_base_url", "vlm_api_key", "vlm_model", "timeout_s"):
        if hasattr(llm_config, field):
            out[field] = getattr(llm_config, field)
    return out


def _resolve_endpoints(llm_config: Any) -> dict[str, Any]:
    """解析 LLM 与 VLM 端点配置（一等公民支持阿里云 DashScope Qwen + Qwen-VL 单 Key 驱动）。"""
    cfg = _extract_cfg_dict(llm_config)
    dashscope_env_key = (os.getenv("DASHSCOPE_API_KEY") or "").strip()
    env_provider = (os.getenv("NUTRILOOP_LLM_PROVIDER") or "").strip().lower()
    env_llm_base = (os.getenv("NUTRILOOP_LLM_BASE_URL") or "").strip()
    env_llm_key = (os.getenv("NUTRILOOP_LLM_API_KEY") or "").strip()
    env_llm_model = (os.getenv("NUTRILOOP_LLM_MODEL") or "").strip()
    env_vlm_base = (os.getenv("NUTRILOOP_VLM_BASE_URL") or "").strip()
    env_vlm_key = (os.getenv("NUTRILOOP_VLM_API_KEY") or "").strip()
    env_vlm_model = (os.getenv("NUTRILOOP_VLM_MODEL") or "").strip()

    provider = str(cfg.get("provider") or "").strip().lower()
    base_url = str(cfg.get("base_url") or "").strip()
    api_key = str(cfg.get("api_key") or "").strip()
    model = str(cfg.get("model") or "").strip()
    vlm_base_url = str(cfg.get("vlm_base_url") or "").strip()
    vlm_api_key = str(cfg.get("vlm_api_key") or "").strip()
    vlm_model = str(cfg.get("vlm_model") or "").strip()
    timeout_s = float(cfg.get("timeout_s") or 30.0)

    # 若未传 cfg 或 cfg 为空，读取环境变量
    if not cfg:
        if env_provider:
            provider = env_provider
        elif dashscope_env_key:
            provider = "qwen"
        elif env_llm_base:
            provider = "openai"
        else:
            provider = "offline"
        base_url = env_llm_base
        api_key = env_llm_key or (dashscope_env_key if provider == "qwen" else "")
        model = env_llm_model
        vlm_base_url = env_vlm_base
        vlm_api_key = env_vlm_key
        vlm_model = env_vlm_model
    else:
        if not provider:
            if api_key and ("dashscope" in base_url.lower() or "qwen" in model.lower() or "qwen" in vlm_model.lower()):
                provider = "qwen"
            elif dashscope_env_key and not base_url:
                provider = "qwen"
            elif base_url or vlm_base_url:
                provider = "openai"
            else:
                provider = "offline"

    # 若显式为 offline 且未配置专门的 VLM 覆盖，不误用环境变量；
    # 若为 qwen 则允许从 DASHSCOPE_API_KEY 兜底，单 Key 同时驱动 LLM + VLM
    is_qwen = provider == "qwen" or ("dashscope" in (vlm_base_url or base_url).lower())
    if is_qwen:
        effective_key = api_key or vlm_api_key or dashscope_env_key
        llm_base = base_url or QWEN_DASHSCOPE_BASE_URL
        llm_model = model or env_llm_model or DEFAULT_QWEN_LLM_MODEL
        v_base = vlm_base_url or base_url or QWEN_DASHSCOPE_BASE_URL
        v_key = vlm_api_key or effective_key
        v_model = vlm_model or env_vlm_model or DEFAULT_QWEN_VLM_MODEL
        return {
            "provider": "qwen",
            "llm_base_url": llm_base,
            "llm_api_key": effective_key,
            "llm_model": llm_model,
            "llm_configured": bool(llm_base and effective_key and llm_model),
            "vlm_base_url": v_base,
            "vlm_api_key": v_key,
            "vlm_model": v_model,
            "vlm_configured": bool(v_base and v_key and v_model),
            "timeout_s": timeout_s,
        }

    # 非 qwen（openai / ollama / deepseek / offline）
    llm_base = base_url or (env_llm_base if provider != "offline" else "")
    llm_key = api_key or (env_llm_key if provider != "offline" else "")
    llm_model = model or (env_llm_model if provider != "offline" else "")

    v_base = vlm_base_url or (base_url if provider in ("ollama", "openai") and vlm_model else "") or (
        env_vlm_base if provider != "offline" else ""
    )
    v_key = vlm_api_key or api_key or (env_vlm_key if provider != "offline" else "")
    v_model = vlm_model or (env_vlm_model if provider != "offline" else "")

    # 若显式传了 provider="offline" 但同时显式在 cfg 中给出了 vlm_base_url + vlm_model，仍允许单独启用 VLM
    if provider == "offline" and cfg.get("vlm_base_url"):
        v_base = str(cfg.get("vlm_base_url")).strip()
        v_key = str(cfg.get("vlm_api_key") or cfg.get("api_key") or "").strip()
        v_model = str(cfg.get("vlm_model") or DEFAULT_QWEN_VLM_MODEL).strip()

    # 若未配置任何 VLM 但环境存在 DASHSCOPE_API_KEY 且用户未强制 offline，则启用 DashScope VLM
    if not v_base and provider != "offline" and dashscope_env_key:
        v_base = QWEN_DASHSCOPE_BASE_URL
        v_key = dashscope_env_key
        v_model = v_model or DEFAULT_QWEN_VLM_MODEL

    vlm_is_local = any(h in v_base.lower() for h in ("127.0.0.1", "localhost", ":11434"))
    llm_is_local = provider == "ollama" or any(h in llm_base.lower() for h in ("127.0.0.1", "localhost", ":11434"))

    return {
        "provider": provider,
        "llm_base_url": llm_base,
        "llm_api_key": llm_key,
        "llm_model": llm_model,
        "llm_configured": bool(provider != "offline" and llm_base and llm_model and (llm_key or llm_is_local)),
        "vlm_base_url": v_base,
        "vlm_api_key": v_key,
        "vlm_model": v_model,
        "vlm_configured": bool(v_base and v_model and (v_key or vlm_is_local)),
        "timeout_s": timeout_s,
    }


def _chat_completions_url(base_url: str) -> str:
    u = base_url.rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    return f"{u}/chat/completions"


def _models_list_url(base_url: str) -> str:
    u = base_url.rstrip("/")
    if u.endswith("/chat/completions"):
        u = u[: -len("/chat/completions")]
    return f"{u}/models"


def _cache_base_key(base_url: str) -> str:
    u = (base_url or "").strip().rstrip("/")
    if u.endswith("/chat/completions"):
        u = u[: -len("/chat/completions")]
    return u.lower()


def _is_model_not_found(status_code: int | None, body_text: str) -> bool:
    """判断 OpenAI / DashScope 错误是否属于模型不存在（HTTP 404 或 model_not_found / Model not exist）。"""
    low = (body_text or "").lower()
    if status_code == 404:
        return True
    if "model_not_found" in low or "model not exist" in low or "does not exist" in low:
        return True
    return False


def _discover_endpoint_models(base_url: str, api_key: str = "", timeout_s: float = 5.0) -> list[str]:
    """安全探测 `GET {base_url}/models` 获取当前账号可用模型 ID 列表，任何异常静默返回空列表。"""
    if not base_url:
        return []
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = url_request.Request(_models_list_url(base_url), headers=headers, method="GET")
    try:
        with url_request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return []
    items = body.get("data") if isinstance(body, dict) else None
    if not isinstance(items, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        mid = str(it.get("id") if isinstance(it, dict) else it or "").strip()
        if mid and mid not in seen:
            seen.add(mid)
            out.append(mid)
    return out


def _filter_vl_models(model_ids: list[str]) -> list[str]:
    """筛选视觉/多模态模型 ID（包含 vl 或 omni），并优先排列常见 Qwen-VL 系列。"""
    vl = [m for m in model_ids if any(k in m.lower() for k in ("vl", "omni"))]
    priority = {m: i for i, m in enumerate(QWEN_VL_FALLBACK_MODELS)}
    vl.sort(key=lambda m: (priority.get(m, 100), 0 if "max" in m.lower() or "plus" in m.lower() else 1, m))
    return vl


def _filter_text_models(model_ids: list[str]) -> list[str]:
    """筛选对话文本模型 ID（排除纯 vl / embedding / audio / image-gen 模型）。"""
    skip = ("vl", "embed", "tts", "asr", "audio", "wanx", "image", "flux", "rerank")
    text = [m for m in model_ids if not any(k in m.lower() for k in skip)]
    priority = {m: i for i, m in enumerate(QWEN_TEXT_FALLBACK_MODELS)}
    text.sort(key=lambda m: (priority.get(m, 100), m))
    return text


def _build_404_fallback_candidates(
    base_url: str,
    api_key: str,
    failed_model: str,
    kind: str,
    *,
    max_retries: int = _MAX_404_RETRIES,
) -> tuple[list[str], list[str]]:
    """按「/models 探测结果 → 内置回退表」去重构造 404 候选列表，返回 (candidates, discovered_filtered)。"""
    discovered_all = _discover_endpoint_models(base_url, api_key, timeout_s=5.0)
    discovered = _filter_vl_models(discovered_all) if kind == "vl" else _filter_text_models(discovered_all)
    defaults = QWEN_VL_FALLBACK_MODELS if kind == "vl" else QWEN_TEXT_FALLBACK_MODELS

    cands: list[str] = []
    seen: set[str] = {failed_model} if failed_model else set()
    for m in (*discovered, *defaults):
        if m and m not in seen:
            seen.add(m)
            cands.append(m)
        if len(cands) >= max_retries:
            break
    return cands, discovered


def _format_all_404_message(kind: str, tried_models: list[str], base_url: str) -> str:
    tried_str = "、".join(tried_models) if tried_models else "无"
    if kind == "vl":
        return (
            f"VLM 视觉模型均返回 404（已尝试：{tried_str}；当前地址：{base_url}）。"
            "请检查：① 阿里云百炼控制台是否已开通对应视觉模型（如 qwen-vl-plus / qwen-vl-max-latest / qwen3-vl-plus）；"
            "② API Key 所属地域是否为中国北京（dashscope.aliyuncs.com）或新加坡国际站（dashscope-intl.aliyuncs.com）；"
            "③ 或在顶部「⚙ API 设置」中手动填写账号已开通的视觉模型名。"
        )
    return (
        f"文本对话模型均返回 404（已尝试：{tried_str}；当前地址：{base_url}）。"
        "请检查阿里云百炼控制台是否已开通 qwen-plus / qwen-turbo 及 Key 所属地域（北京或新加坡国际站），"
        "或在「⚙ API 设置」中手填已开通的模型名。"
    )


def clear_working_model_cache() -> None:
    """清空进程级工作模型缓存（主要用于单元测试隔离）。"""
    _WORKING_MODEL_CACHE.clear()


def _resolve_cached_model(base_url: str, requested_model: str, kind: str) -> str:
    """若上次已为该端点缓存了可用的替代模型（且本次请求是默认回退集内模型），直接优先使用以省去 404 往返。"""
    key = (_cache_base_key(base_url), kind)
    cached = _WORKING_MODEL_CACHE.get(key)
    if not cached:
        return requested_model
    defaults = QWEN_VL_FALLBACK_MODELS if kind == "vl" else QWEN_TEXT_FALLBACK_MODELS
    if requested_model in defaults or not requested_model:
        return cached
    return requested_model


def _resize_max_side(im: Image.Image, max_side: int = 1280) -> Image.Image:
    w, h = im.size
    longest = max(w, h)
    if longest <= max_side:
        return im
    scale = max_side / float(longest)
    return im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    if not raw_text or not isinstance(raw_text, str):
        return {}
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S | re.I).strip()
    candidates: list[str] = []
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S | re.I):
        candidates.append(m.group(1))
    s_idx = cleaned.find("{")
    e_idx = cleaned.rfind("}")
    if s_idx != -1 and e_idx > s_idx:
        candidates.append(cleaned[s_idx : e_idx + 1])
    candidates.append(cleaned)

    for cand in candidates:
        c = cand.strip()
        if not c:
            continue
        for attempt in (c, re.sub(r",\s*([}\]])", r"\1", c)):
            try:
                obj = json.loads(attempt)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return {}


def _call_vlm_extract(
    im: Image.Image,
    *,
    base_url: str,
    api_key: str,
    model: str,
    basis_hint: str = "auto",
    timeout_s: float = 35.0,
) -> tuple[dict[str, Any], str]:
    resized = _resize_max_side(im, max_side=1280)
    buf = BytesIO()
    resized.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    basis_note = (
        f"用户提示计量基准可能为 {basis_hint}，请仍以图片实拍印制为准。"
        if basis_hint and basis_hint != "auto"
        else "请根据营养成分表表头自动判断计量基准（100g / 100mL / serving）。"
    )
    system_prompt = (
        "你是严谨的中国预包装食品包装标签视觉提取专家（遵循 GB 28050 与 GB 7718）。"
        "请严格依据图片中实际印制的文字提取营养成分表和配料表，严禁猜测或编造未出现的数值或配料。"
        "只输出一个合法 JSON 对象，不要输出多余解释。"
    )
    user_prompt = (
        f"请读取这张食品/零食包装图中的营养成分表与配料表。{basis_note}\n"
        "严格按以下 JSON 格式返回（缺项留空字符串或 null）：\n"
        "{\n"
        '  "snack_name": "包装上的食品名称（未拍到则留空字符串）",\n'
        '  "basis": "100g 或 100mL 或 serving",\n'
        '  "serving_size": null 或数字（仅当 basis 为 serving 时填写每份克数/毫升数）,\n'
        '  "serving_unit": "g 或 mL",\n'
        '  "solid": true 或 false（液体饮品为 false，固体零食为 true）,\n'
        '  "energy_row": "能量 ...千焦 ...%（未拍到则留空字符串）",\n'
        '  "protein_row": "蛋白质 ...克 ...%（未拍到则留空字符串）",\n'
        '  "sodium_row": "钠 ...毫克 ...%（未拍到则留空字符串）",\n'
        '  "ingredients_text": "完整配料表原文（按原包装顺序用、分隔；若图中未拍到配料表则留空字符串）"\n'
        "}"
    )
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    endpoint = _chat_completions_url(base_url)

    def _send_once(target_model: str) -> dict[str, Any]:
        payload = {
            "model": target_model,
            "temperature": 0.0,
            "max_tokens": 700,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": user_prompt},
                    ],
                },
            ],
        }
        req = url_request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with url_request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    first_model = _resolve_cached_model(base_url, model, "vl")
    tried: list[str] = []
    body: dict[str, Any] | None = None
    used_model = first_model

    # 1) 首次尝试（优先使用缓存或用户请求模型）
    try:
        tried.append(first_model)
        body = _send_once(first_model)
    except url_error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        if api_key:
            detail = detail.replace(api_key, "***")
        if not _is_model_not_found(exc.code, detail):
            raise RuntimeError(f"VLM HTTP {exc.code}: {detail}") from exc
        # 缓存若失效先清除，再触发自动探测与回退
        _WORKING_MODEL_CACHE.pop((_cache_base_key(base_url), "vl"), None)
        fallback_cands, _ = _build_404_fallback_candidates(base_url, api_key, first_model, "vl")
        # 若用户显式传了非默认模型但缓存覆盖了它，也补回用户原模型
        if model and model not in tried and model not in fallback_cands:
            fallback_cands.insert(0, model)
            fallback_cands = fallback_cands[:_MAX_404_RETRIES]

        for cand in fallback_cands:
            tried.append(cand)
            try:
                body = _send_once(cand)
                used_model = cand
                break
            except url_error.HTTPError as exc2:
                detail2 = exc2.read().decode("utf-8", errors="replace")[:300]
                if api_key:
                    detail2 = detail2.replace(api_key, "***")
                if _is_model_not_found(exc2.code, detail2):
                    continue
                raise RuntimeError(f"VLM HTTP {exc2.code} ({cand}): {detail2}") from exc2
            except Exception as exc2:
                err_s = str(exc2).replace(api_key, "***") if api_key else str(exc2)
                raise RuntimeError(f"VLM 请求失败 ({cand}): {err_s}") from exc2

        if body is None:
            raise RuntimeError(_format_all_404_message("vl", tried, base_url)) from exc
    except Exception as exc:
        err_s = str(exc).replace(api_key, "***") if api_key else str(exc)
        raise RuntimeError(f"VLM 请求失败: {err_s}") from exc

    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError("VLM 返回空的 choices")
    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, list):
        content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    parsed = _parse_json_object(str(content or ""))
    if not parsed:
        raise RuntimeError("VLM 返回内容无法解析为合法 JSON")

    # 缓存该端点实际可用的 VL 模型 ID
    _WORKING_MODEL_CACHE[(_cache_base_key(base_url), "vl")] = used_model
    return parsed, used_model


def _row_nrv_quality(label: str, text: str, basis: str) -> tuple[int, int, int]:
    """评估单行营养文本的 GB 28050 质量：(严格NRV闭环, 单位+百分比完整, 非空)。"""
    t = (text or "").strip()
    if not t:
        return (0, 0, 0)
    chk = validate(
        [{"row_label": label, "text": t, "bbox": [0, 0, 100, 20], "det_conf": 0.99, "rec_conf": 0.99}],
        basis if basis in BASES else "100g",
        {"det": 0.0, "rec": 0.0},
        use_delta=True,
    )[label]
    nrv_ok = int(bool(chk.get("unit_ok") and chk.get("delta") is not None and abs(chk["delta"]) <= 2 and "zero" not in (chk.get("codes") or [])))
    complete = int(bool(chk.get("unit_ok") and chk.get("value") is not None and chk.get("percent") is not None))
    return (nrv_ok, complete, 1)


def _extract_raw_ocr_lines(trial_ocr: Any, im: Image.Image) -> list[str]:
    """从 TrialOCR 内部 RapidOCR 引擎抽取按阅读顺序排列的全图文本行（兼容 mock 与真实实例）。"""
    if trial_ocr is None:
        return []
    engine = getattr(trial_ocr, "engine", None)
    if engine is None:
        return []
    bgr = np.ascontiguousarray(np.asarray(im.convert("RGB"))[:, :, ::-1])
    try:
        res = engine(bgr, use_cls=False)
    except TypeError:
        res = engine(bgr)
    raw_blocks = res[0] if isinstance(res, tuple) else res
    if not raw_blocks:
        return []

    # 按 y 中心（行聚类容差）+ x 排序，保证多行阅读顺序稳定
    sortable = []
    for item in raw_blocks:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        quad = item[0]
        txt = str(item[1] or "").strip()
        if not txt:
            continue
        try:
            ys = [float(p[1]) for p in quad]
            xs = [float(p[0]) for p in quad]
            cy = sum(ys) / len(ys)
            x0 = min(xs)
            h = max(ys) - min(ys)
        except Exception:
            cy, x0, h = 0.0, 0.0, 20.0
        sortable.append((cy, x0, h, txt))

    if not sortable:
        return []
    sortable.sort(key=lambda t: (round(t[0] / max(12.0, t[2] * 0.7)), t[1]))
    return [t[3] for t in sortable]


def _normalize_image_input(image_input: bytes | Image.Image) -> Image.Image:
    if isinstance(image_input, (bytes, bytearray)):
        clean_png = sanitize(bytes(image_input))
        with Image.open(BytesIO(clean_png)) as im:
            return im.convert("RGB")
    if isinstance(image_input, Image.Image):
        return rgb(image_input)
    raise ValueError("image_input 必须为 bytes 或 PIL.Image.Image")


def _compute_vlm_check_hint(
    readings: dict[str, str],
    checks: dict[str, dict],
    ingredients_text: str,
) -> tuple[bool, list[str]]:
    """评估当前识别结果是否建议触发 VLM Check（任一营养行缺失/非 GREEN 或配料表为空）。"""
    reasons: list[str] = []
    for lbl in LABELS:
        name = NAMES[lbl]
        txt = (readings.get(lbl) or "").strip()
        status = (checks.get(lbl) or {}).get("status")
        if not txt:
            reasons.append(f"缺少{name}行")
        elif status != "GREEN":
            reasons.append(f"{name}行待核对（GB 28050 状态 {status or 'RED'}）")
    if not (ingredients_text or "").strip():
        reasons.append("未识别到配料表")
    return bool(reasons), reasons


def _normalize_existing_readings(existing_readings: dict | None) -> dict[str, str]:
    out = {lbl: "" for lbl in LABELS}
    if not isinstance(existing_readings, dict):
        return out
    for lbl in LABELS:
        short = lbl.replace("_row", "")
        raw = existing_readings.get(lbl) or existing_readings.get(short) or existing_readings.get(NAMES[lbl]) or ""
        out[lbl] = _normalize_row_text(lbl, str(raw))
    return out


def extract_label_and_ingredients(
    image_input: bytes | Image.Image,
    *,
    llm_config: Any = None,
    trial_ocr: Any = None,
    basis_hint: str = "auto",
    mode: str = "auto",
    existing_readings: dict | None = None,
    existing_ingredients: str | None = None,
) -> dict[str, Any]:
    """从包装图中一站式提取营养成分表三行 + 配料表 + 计量基准。

    `mode`:
      - `"auto"`（默认）：若配置了 VLM 则调用 VLM，并按需用本地 RapidOCR 兜底/混合；
      - `"local_only"`：严格只运行本地代码 OCR（`trial_ocr`），绝不请求任何 VLM 接口，
        并输出 `needs_vlm_check` 与 `vlm_check_reasons` 提示前端是否建议点击 VLM Check；
      - `"vlm_check"`：显式调用已配置的 VLM 对当前图片复核，与 `existing_readings`/`existing_ingredients`
        按 GB 28050 仲裁融合（不降级既有 GREEN 行，优先补全缺失/冲突行及配料表），并输出 `vlm_changes`。
    """
    t0 = perf_counter()
    norm_mode = str(mode or "auto").strip().lower()
    if norm_mode not in ("auto", "local_only", "vlm_check"):
        raise ValueError(f"不支持的提取模式: {mode!r}，可选 'auto' / 'local_only' / 'vlm_check'")

    im = _normalize_image_input(image_input)
    ep = _resolve_endpoints(llm_config)

    exist_readings = _normalize_existing_readings(existing_readings)
    exist_ing = str(existing_ingredients or "").strip()
    if exist_ing:
        m_eh = _ING_HEADER_RE.match(exist_ing)
        if m_eh:
            exist_ing = exist_ing[m_eh.end():].strip()

    # mode="vlm_check" 若未配置 VLM 密钥，立即返回清晰中文报错且不破坏既有识别结果
    if norm_mode == "vlm_check" and not ep["vlm_configured"]:
        basis_fallback = basis_hint if basis_hint in BASES else "100g"
        fallback_rows = [
            {"row_label": lbl, "text": exist_readings[lbl], "det_conf": 0.90, "rec_conf": 0.90, "source": "local_ocr"}
            for lbl in LABELS
            if exist_readings[lbl]
        ]
        fallback_checks = validate(fallback_rows, basis_fallback, {"det": 0.0, "rec": 0.0}, use_delta=True)
        needs_vlm, vlm_reasons = _compute_vlm_check_hint(exist_readings, fallback_checks, exist_ing)
        err_msg = "请先配置阿里云通义千问 API Key 或环境变量 DASHSCOPE_API_KEY"
        return {
            "ok": False,
            "source": "manual",
            "snack_name": "",
            "basis": basis_fallback,
            "serving_size": None,
            "serving_unit": "mL" if basis_fallback == "100mL" else "g",
            "solid": basis_fallback != "100mL",
            "readings": exist_readings,
            "rows": fallback_rows,
            "ingredients_text": exist_ing,
            "raw_ocr_lines": [],
            "checks": fallback_checks,
            "vlm_used": False,
            "vlm_model": None,
            "vlm_error": err_msg,
            "needs_vlm_check": needs_vlm,
            "vlm_check_reasons": vlm_reasons,
            "vlm_changes": [],
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 2),
            "notice": err_msg,
        }

    vlm_used = False
    vlm_model_used: str | None = None
    vlm_error: str | None = None
    vlm_readings: dict[str, str] = {lbl: "" for lbl in LABELS}
    vlm_ingredients = ""
    vlm_snack_name = ""
    vlm_basis: str | None = None
    vlm_serving_size: float | None = None
    vlm_serving_unit: str | None = None
    vlm_solid: bool | None = None

    should_call_vlm = (norm_mode == "vlm_check") or (norm_mode == "auto" and ep["vlm_configured"])
    if should_call_vlm:
        vlm_model_used = ep["vlm_model"]
        try:
            vlm_obj, vlm_model_used = _call_vlm_extract(
                im,
                base_url=ep["vlm_base_url"],
                api_key=ep["vlm_api_key"],
                model=ep["vlm_model"],
                basis_hint=basis_hint,
                timeout_s=ep["timeout_s"],
            )
            vlm_used = True
            vlm_snack_name = str(vlm_obj.get("snack_name") or "").strip()
            raw_b = str(vlm_obj.get("basis") or "").strip()
            if raw_b in BASES:
                vlm_basis = raw_b
            elif raw_b.lower() == "100ml":
                vlm_basis = "100mL"
            if vlm_obj.get("serving_size") is not None:
                try:
                    ss = float(vlm_obj["serving_size"])
                    if ss > 0:
                        vlm_serving_size = ss
                except (TypeError, ValueError):
                    pass
            su = str(vlm_obj.get("serving_unit") or "").strip()
            if su in ("g", "mL"):
                vlm_serving_unit = su
            elif su.lower() == "ml":
                vlm_serving_unit = "mL"
            if isinstance(vlm_obj.get("solid"), bool):
                vlm_solid = vlm_obj["solid"]

            for lbl in LABELS:
                short = lbl.replace("_row", "")
                raw_txt = vlm_obj.get(lbl) or vlm_obj.get(short) or vlm_obj.get(NAMES[lbl]) or ""
                if isinstance(raw_txt, dict):
                    raw_txt = raw_txt.get("text") or ""
                vlm_readings[lbl] = _normalize_row_text(lbl, str(raw_txt))

            raw_ing = str(vlm_obj.get("ingredients_text") or vlm_obj.get("ingredients") or "").strip()
            if raw_ing:
                m_hdr = _ING_HEADER_RE.match(raw_ing)
                if m_hdr:
                    raw_ing = raw_ing[m_hdr.end():].strip()
                vlm_ingredients = raw_ing
        except Exception as exc:
            vlm_error = str(exc)

    # mode="vlm_check" 若调用 VLM 自身失败，返回 ok=False 但保留既有读数与清晰报错
    if norm_mode == "vlm_check" and not vlm_used:
        basis_fallback = basis_hint if basis_hint in BASES else "100g"
        fallback_rows = [
            {"row_label": lbl, "text": exist_readings[lbl], "det_conf": 0.90, "rec_conf": 0.90, "source": "local_ocr"}
            for lbl in LABELS
            if exist_readings[lbl]
        ]
        fallback_checks = validate(fallback_rows, basis_fallback, {"det": 0.0, "rec": 0.0}, use_delta=True)
        needs_vlm, vlm_reasons = _compute_vlm_check_hint(exist_readings, fallback_checks, exist_ing)
        return {
            "ok": False,
            "source": "manual",
            "snack_name": "",
            "basis": basis_fallback,
            "serving_size": None,
            "serving_unit": "mL" if basis_fallback == "100mL" else "g",
            "solid": basis_fallback != "100mL",
            "readings": exist_readings,
            "rows": fallback_rows,
            "ingredients_text": exist_ing,
            "raw_ocr_lines": [],
            "checks": fallback_checks,
            "vlm_used": False,
            "vlm_model": vlm_model_used,
            "vlm_error": vlm_error,
            "needs_vlm_check": needs_vlm,
            "vlm_check_reasons": vlm_reasons,
            "vlm_changes": [],
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 2),
            "notice": f"VLM Check 调用失败：{vlm_error}",
        }

    # 判断是否需要调用本地 TrialOCR
    tmp_basis = vlm_basis or (basis_hint if basis_hint in BASES else "100g")
    vlm_all_rows_ok = vlm_used and all(_row_nrv_quality(lbl, vlm_readings[lbl], tmp_basis)[0] == 1 for lbl in LABELS)
    if norm_mode == "local_only":
        need_local_ocr = trial_ocr is not None
    elif norm_mode == "vlm_check":
        need_local_ocr = False
    else:
        need_local_ocr = trial_ocr is not None and ((not vlm_used) or (not vlm_all_rows_ok) or (not vlm_ingredients))

    ocr_rows_by_lbl: dict[str, dict] = {}
    ocr_readings: dict[str, str] = {lbl: "" for lbl in LABELS}
    raw_ocr_lines: list[str] = []
    ocr_ingredients = ""
    ocr_basis_tuple: tuple[str, float | None, str] | None = None
    image_size = [int(im.width), int(im.height)]
    rectified = False
    display_image_data_url: str | None = None

    if need_local_ocr:
        try:
            raw_ocr_lines = _extract_raw_ocr_lines(trial_ocr, im)
            if raw_ocr_lines:
                ocr_ingredients = parse_ingredients_from_ocr_lines(raw_ocr_lines)
                ocr_basis_tuple = infer_basis_from_ocr_lines(raw_ocr_lines)
            if hasattr(trial_ocr, "rectify_and_predict"):
                rect_im, ocr_rows, rectify_meta = trial_ocr.rectify_and_predict(im)
                if isinstance(rectify_meta, dict) and rectify_meta.get("rectified") and rect_im is not None:
                    rectified = True
                    image_size = [int(rect_im.width), int(rect_im.height)]
                    buf = BytesIO()
                    rect_im.convert("RGB").save(buf, format="JPEG", quality=90)
                    display_image_data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            else:
                ocr_rows = trial_ocr.predict(im)
            for r in ocr_rows or []:
                lbl = r.get("row_label")
                if lbl in LABELS:
                    norm_t = _normalize_row_text(lbl, str(r.get("text") or ""))
                    ocr_rows_by_lbl[lbl] = {**r, "text": norm_t}
                    ocr_readings[lbl] = norm_t
        except Exception as exc:
            if not vlm_error:
                vlm_error = f"本地 OCR 异常: {exc}"

    # 决定最终计量基准
    if basis_hint in BASES:
        basis = basis_hint
        serving_size = vlm_serving_size if vlm_serving_size is not None else (ocr_basis_tuple[1] if ocr_basis_tuple else None)
        serving_unit = "mL" if basis == "100mL" else (vlm_serving_unit or (ocr_basis_tuple[2] if ocr_basis_tuple else "g"))
    elif vlm_basis in BASES:
        basis = vlm_basis
        serving_size = vlm_serving_size if vlm_serving_size is not None else (ocr_basis_tuple[1] if ocr_basis_tuple else None)
        serving_unit = vlm_serving_unit or ("mL" if basis == "100mL" else (ocr_basis_tuple[2] if ocr_basis_tuple else "g"))
    elif ocr_basis_tuple is not None:
        basis, serving_size, serving_unit = ocr_basis_tuple
    else:
        basis, serving_size, serving_unit = "100g", None, "g"

    solid = vlm_solid if vlm_solid is not None else (basis != "100mL" and serving_unit != "mL")

    # 基准侧候选：vlm_check 时对比 existing_readings/existing_ingredients；否则对比本地 OCR
    base_readings = exist_readings if norm_mode == "vlm_check" else ocr_readings
    base_ingredients = exist_ing if norm_mode == "vlm_check" else ocr_ingredients

    final_readings: dict[str, str] = {}
    final_rows: list[dict] = []
    used_vlm_any = False
    used_base_any = False
    vlm_changes: list[str] = []

    for lbl in LABELS:
        vt = vlm_readings[lbl]
        bt = base_readings[lbl]
        vq = _row_nrv_quality(lbl, vt, basis)
        bq = _row_nrv_quality(lbl, bt, basis)

        if norm_mode == "vlm_check":
            # 严格 GB 28050 仲裁：绝不降级既有 GREEN 行；若 VLM 也通过 GREEN 或既有行缺失/非 GREEN 且 VLM 质量不低于既有行，则采纳 VLM
            old_green = bq[0] == 1
            vlm_green = vq[0] == 1
            adopt_vlm = bool(vt) and (
                (not old_green and vq >= bq)
                or (old_green and vlm_green)
            )
            if adopt_vlm:
                chosen_txt = vt
                used_vlm_any = True
                if re.sub(r"\s+", "", vt) != re.sub(r"\s+", "", bt):
                    old_disp = bt if bt else "待核对"
                    vlm_changes.append(f"{NAMES[lbl]}行由「{old_disp}」修正为「{vt}」")
                final_rows.append({
                    "row_label": lbl,
                    "text": chosen_txt,
                    "det_conf": 0.90,
                    "rec_conf": 0.95,
                    "source": "qwen_vl",
                })
            elif bt:
                chosen_txt = bt
                used_base_any = True
                final_rows.append({
                    "row_label": lbl,
                    "text": chosen_txt,
                    "det_conf": 0.90,
                    "rec_conf": 0.90,
                    "source": "local_ocr",
                })
            else:
                chosen_txt = ""
            final_readings[lbl] = chosen_txt
            continue

        # auto / local_only
        if vq >= bq and vt:
            chosen_txt = vt
            used_vlm_any = True
            ocr_ref = ocr_rows_by_lbl.get(lbl) or {}
            row_entry: dict[str, Any] = {
                "row_label": lbl,
                "text": chosen_txt,
                "det_conf": ocr_ref.get("det_conf", 0.90),
                "rec_conf": 0.95,
                "source": "qwen_vl",
            }
            if ocr_ref.get("bbox"):
                row_entry["bbox"] = ocr_ref["bbox"]
            final_rows.append(row_entry)
        elif bt:
            chosen_txt = bt
            used_base_any = True
            ocr_ref = dict(ocr_rows_by_lbl.get(lbl) or {"row_label": lbl, "text": chosen_txt})
            ocr_ref["text"] = chosen_txt
            ocr_ref["source"] = "local_ocr"
            final_rows.append(ocr_ref)
        else:
            chosen_txt = ""
        final_readings[lbl] = chosen_txt

    # 融合配料表
    if norm_mode == "vlm_check":
        if vlm_ingredients and (not base_ingredients or len(vlm_ingredients) >= len(base_ingredients) * 0.7):
            ingredients_text = vlm_ingredients
            used_vlm_any = True
            if re.sub(r"\s+", "", vlm_ingredients) != re.sub(r"\s+", "", base_ingredients):
                n_items = len(_split_top_level_ingredients(vlm_ingredients))
                if not base_ingredients:
                    vlm_changes.append(f"补全配料表（{n_items} 项）")
                else:
                    vlm_changes.append(f"优化配料表（{n_items} 项）")
        elif base_ingredients:
            ingredients_text = base_ingredients
            used_base_any = True
        else:
            ingredients_text = ""
    else:
        if vlm_ingredients and base_ingredients:
            if len(vlm_ingredients) >= len(base_ingredients) * 0.7:
                ingredients_text = vlm_ingredients
                used_vlm_any = True
            else:
                ingredients_text = base_ingredients
                used_base_any = True
        elif vlm_ingredients:
            ingredients_text = vlm_ingredients
            used_vlm_any = True
        elif base_ingredients:
            ingredients_text = base_ingredients
            used_base_any = True
        else:
            ingredients_text = ""

    # 对本地试读（det_conf=None）仅在核验副本中补足置信度以便展示真实 GB 28050 状态（GREEN/YELLOW/RED），
    # 同时保留 final_rows 中原始 det_conf 字段不变。
    val_rows = [
        {**r, "det_conf": r["det_conf"] if r.get("det_conf") is not None else 0.90}
        for r in final_rows
    ]
    checks = validate(val_rows, basis, {"det": 0.0, "rec": 0.0}, use_delta=True)
    needs_vlm_check, vlm_check_reasons = _compute_vlm_check_hint(final_readings, checks, ingredients_text)

    # 归类来源
    if used_vlm_any and used_base_any:
        source = "hybrid"
    elif used_vlm_any:
        source = "qwen_vl"
    elif used_base_any:
        source = "local_ocr"
    else:
        source = "manual"

    has_any_data = any(bool(v) for v in final_readings.values()) or bool(ingredients_text)
    elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)

    if norm_mode == "vlm_check":
        if vlm_changes:
            notice = f"VLM Check 完成（{vlm_model_used or 'VLM'}）：已更新 {len(vlm_changes)} 项（{'；'.join(vlm_changes[:3])}）。"
        else:
            notice = f"VLM Check 完成（{vlm_model_used or 'VLM'}）：与原读数及 GB 28050 校验一致。"
    elif source == "qwen_vl":
        notice = f"已通过 {vlm_model_used or 'VLM'} 完成包装营养成分表与配料表视觉提取，请对照原包装核对关键数值。"
    elif source == "hybrid":
        notice = f"已融合 {vlm_model_used or 'VLM'} 与本地 RapidOCR 提取结果并按 GB 28050 择优校验。"
    elif source == "local_ocr":
        if needs_vlm_check:
            notice = f"已完成本地代码识图；检测到 {'、'.join(vlm_check_reasons)}，建议点击「VLM Check」进一步核验补全。"
        else:
            notice = "已通过本地代码 RapidOCR 完成免 API 识图且三行均通过 GB 28050 核验；如需进一步核对配料可点击「VLM Check」。"
    else:
        if norm_mode == "local_only" and trial_ocr is None:
            notice = "当前环境未启用本地 RapidOCR，请手动填写或点击「VLM Check」调用通义千问识图。"
        elif not ep["vlm_configured"] and trial_ocr is None:
            notice = "当前未启用本地 RapidOCR 且未配置通义千问 API Key，请配置 Qwen API Key 或手动填写营养表与配料表。"
        elif vlm_error:
            notice = f"视觉提取未获取到有效营养行或配料（{vlm_error}），请重新清晰拍摄或手动补录。"
        else:
            notice = "未在图片中检测到清晰的营养成分表或配料表，请正对包装清晰重拍或手动填写。"

    return {
        "ok": has_any_data,
        "source": source,
        "snack_name": vlm_snack_name,
        "basis": basis,
        "serving_size": serving_size,
        "serving_unit": serving_unit,
        "solid": solid,
        "readings": final_readings,
        "rows": final_rows,
        "ingredients_text": ingredients_text,
        "raw_ocr_lines": raw_ocr_lines,
        "checks": checks,
        "vlm_used": vlm_used,
        "vlm_model": vlm_model_used if should_call_vlm else None,
        "vlm_error": vlm_error,
        "needs_vlm_check": needs_vlm_check,
        "vlm_check_reasons": vlm_check_reasons,
        "vlm_changes": vlm_changes,
        "image_size": image_size,
        "rectified": rectified,
        "display_image_data_url": display_image_data_url,
        "elapsed_ms": elapsed_ms,
        "notice": notice,
    }


def test_qwen_connection(llm_config: Any = None) -> dict[str, Any]:
    """同时探测文本 LLM 与视觉 VLM 可用性（带 404 自动发现与回退），绝不记录或返回原始 API Key。"""
    t0 = perf_counter()
    ep = _resolve_endpoints(llm_config)
    provider = ep["provider"]
    base_url = ep["llm_base_url"] or ep["vlm_base_url"]
    vlm_base_url = ep["vlm_base_url"] or base_url
    api_key = ep["llm_api_key"] or ep["vlm_api_key"]
    vlm_api_key = ep["vlm_api_key"] or api_key
    model = ep["llm_model"] or DEFAULT_QWEN_LLM_MODEL
    vlm_model = ep["vlm_model"] or DEFAULT_QWEN_VLM_MODEL

    if provider == "offline" or not base_url:
        return {
            "ok": False,
            "provider": provider,
            "base_url": base_url,
            "model": model,
            "vlm_model": vlm_model,
            "available_vl_models": [],
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 2),
            "message": "当前处于离线模式或未配置接口地址，请选择通义千问 / 自定义模式并填写 API Key。",
        }

    is_local = provider == "ollama" or any(h in base_url.lower() for h in ("127.0.0.1", "localhost", ":11434"))
    if not api_key and not is_local:
        return {
            "ok": False,
            "provider": provider,
            "base_url": base_url,
            "model": model,
            "vlm_model": vlm_model,
            "available_vl_models": [],
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 2),
            "message": "请先填写阿里云百炼 DashScope API Key（sk-...）后再测试连通性。",
        }

    timeout_ping = min(ep["timeout_s"], 12.0)

    def _ping_text_model(target_url: str, target_key: str, target_model: str) -> str:
        payload = {
            "model": target_model,
            "temperature": 0.0,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "请回复 OK"}],
        }
        headers = {"Content-Type": "application/json"}
        if target_key:
            headers["Authorization"] = f"Bearer {target_key}"
        req = url_request.Request(
            _chat_completions_url(target_url),
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with url_request.urlopen(req, timeout=timeout_ping) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choices = body.get("choices") or []
        if not choices:
            return "OK"
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return str(content or "").strip()[:40] or "OK"

    # 1) 测试文本 LLM 连通性（404 自动回退）
    working_llm = _resolve_cached_model(base_url, model, "text")
    tried_llm: list[str] = []
    reply = ""
    try:
        tried_llm.append(working_llm)
        reply = _ping_text_model(base_url, api_key, working_llm)
    except url_error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:180]
        if api_key:
            detail = detail.replace(api_key, "***")
        if not _is_model_not_found(exc.code, detail):
            return {
                "ok": False,
                "provider": provider,
                "base_url": base_url,
                "model": working_llm,
                "vlm_model": vlm_model,
                "available_vl_models": [],
                "elapsed_ms": round((perf_counter() - t0) * 1000.0, 2),
                "message": f"接口鉴权或调用失败（HTTP {exc.code}）：{detail}",
            }
        _WORKING_MODEL_CACHE.pop((_cache_base_key(base_url), "text"), None)
        cands, _ = _build_404_fallback_candidates(base_url, api_key, working_llm, "text")
        found_llm = False
        for cand in cands:
            tried_llm.append(cand)
            try:
                reply = _ping_text_model(base_url, api_key, cand)
                working_llm = cand
                found_llm = True
                break
            except url_error.HTTPError as exc2:
                d2 = exc2.read().decode("utf-8", errors="replace")[:180]
                if api_key:
                    d2 = d2.replace(api_key, "***")
                if _is_model_not_found(exc2.code, d2):
                    continue
                return {
                    "ok": False,
                    "provider": provider,
                    "base_url": base_url,
                    "model": cand,
                    "vlm_model": vlm_model,
                    "available_vl_models": [],
                    "elapsed_ms": round((perf_counter() - t0) * 1000.0, 2),
                    "message": f"接口鉴权或调用失败（HTTP {exc2.code}）：{d2}",
                }
            except Exception as exc2:
                err_msg = str(exc2).replace(api_key, "***") if api_key else str(exc2)
                return {
                    "ok": False,
                    "provider": provider,
                    "base_url": base_url,
                    "model": cand,
                    "vlm_model": vlm_model,
                    "available_vl_models": [],
                    "elapsed_ms": round((perf_counter() - t0) * 1000.0, 2),
                    "message": f"连接失败：{err_msg}",
                }
        if not found_llm:
            return {
                "ok": False,
                "provider": provider,
                "base_url": base_url,
                "model": working_llm,
                "vlm_model": vlm_model,
                "available_vl_models": [],
                "elapsed_ms": round((perf_counter() - t0) * 1000.0, 2),
                "message": _format_all_404_message("text", tried_llm, base_url),
            }
    except Exception as exc:
        err_msg = str(exc)
        if api_key:
            err_msg = err_msg.replace(api_key, "***")
        return {
            "ok": False,
            "provider": provider,
            "base_url": base_url,
            "model": working_llm,
            "vlm_model": vlm_model,
            "available_vl_models": [],
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 2),
            "message": f"连接失败：{err_msg}",
        }

    _WORKING_MODEL_CACHE[(_cache_base_key(base_url), "text")] = working_llm

    # 2) 探测视觉 VLM 可用性（先查 GET /models，再按需轻量探针确认）
    discovered_all = _discover_endpoint_models(vlm_base_url, vlm_api_key, timeout_s=4.0)
    available_vl = _filter_vl_models(discovered_all)
    working_vlm = _resolve_cached_model(vlm_base_url, vlm_model, "vl")
    vlm_status_note = ""

    if available_vl:
        if working_vlm in available_vl:
            _WORKING_MODEL_CACHE[(_cache_base_key(vlm_base_url), "vl")] = working_vlm
        else:
            # 请求模型不在当前账号列表内，自动选中首个可用视觉模型并缓存
            working_vlm = available_vl[0]
            _WORKING_MODEL_CACHE[(_cache_base_key(vlm_base_url), "vl")] = working_vlm
            vlm_status_note = f"（已自动切换为账号可用视觉模型 {working_vlm}）"
    else:
        # /models 接口不可用或未返回视觉列表时，发一次极轻探针核验当前 VLM 模型是否 404
        vlm_probe_cands = [working_vlm] + [m for m in QWEN_VL_FALLBACK_MODELS if m != working_vlm][: _MAX_404_RETRIES]
        vlm_ok = False
        for vc in vlm_probe_cands:
            try:
                _ping_text_model(vlm_base_url, vlm_api_key, vc)
                if vc != working_vlm:
                    vlm_status_note = f"（原 {working_vlm} 不可用，已自动匹配 {vc}）"
                working_vlm = vc
                _WORKING_MODEL_CACHE[(_cache_base_key(vlm_base_url), "vl")] = working_vlm
                available_vl = [vc]
                vlm_ok = True
                break
            except url_error.HTTPError as exc_v:
                dv = exc_v.read().decode("utf-8", errors="replace")[:180]
                if _is_model_not_found(exc_v.code, dv):
                    continue
                # 400 多为纯文本请求发给仅接受图片的 VL 模型，恰恰证明该模型 ID 存在！
                if exc_v.code == 400:
                    working_vlm = vc
                    _WORKING_MODEL_CACHE[(_cache_base_key(vlm_base_url), "vl")] = working_vlm
                    available_vl = [vc]
                    vlm_ok = True
                    break
                break
            except Exception:
                break
        if not vlm_ok:
            vlm_status_note = "（警告：视觉模型未在当前账号/地域命中，VLM Check 可能需在百炼控制台开通 qwen-vl-plus / qwen3-vl-plus 或核对地域）"

    elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": True,
        "provider": provider,
        "base_url": base_url,
        "model": working_llm,
        "vlm_model": working_vlm,
        "available_vl_models": available_vl[:10],
        "elapsed_ms": elapsed_ms,
        "message": f"连通成功（文本 {working_llm} + 识图 {working_vlm}{vlm_status_note}，耗时 {elapsed_ms} ms，回复：{reply}）",
    }


test_qwen_connection.__test__ = False
