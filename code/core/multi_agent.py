"""NutriLoop 4-Agent 协作营养顾问系统（对齐课程 Lab 5 多智能体 + 本地 RAG + SQLite 账本 + 安全审计）。

包含 4 个职责清晰、可追踪的协作 Agent：
1. PerceptionQAAgent（质检员）：GB 28050 营养表核验、异常拦截与可选 VLM 兜底；
2. IngredientProfileRAGAgent（知识库顾问 / 人话翻译官）：配料表逐项透视 + 知识库溯源 + 体感等价换算 + 画像个性化打分；
3. SnackPKLedgerAgent（账本与 PK 裁判）：今日 SQLite 累计摄入推演/记账 + 两款零食 4 维度 PK 裁决；
4. SafetyAuditorAgent（安全审计保安）：零幻觉数值核对 + 过敏原一票否决红线 + 违禁医疗声称拦截 + 强制安全声明。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext
import json
import os
from pathlib import Path
import re
import sqlite3
from time import perf_counter
from typing import Any, Callable
import unicodedata
from urllib import error as urllib_error
from urllib import request as urllib_request

from core.knowledge_base import (
    ALLERGEN_OPTIONS,
    NutritionKnowledgeBase,
    canonicalize_allergens,
    match_allergens_in_text,
)
from core.nrv_validator import BASES, DELTA_LIMIT, LABELS, NAMES, NRV, UNITS, validate
from core.nutrition_explainer import NOTICE, explain

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_ROOT = REPO_ROOT / "runtime" / "demo"
DEFAULT_THRESHOLDS = {"det": 0.5, "rec": 0.7}
QWEN_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_QWEN_LLM_MODEL = "qwen-plus"
DEFAULT_QWEN_VLM_MODEL = "qwen-vl-max"
DEFAULT_BIOMETRICS: dict[str, Any] = {
    "gender": "male",
    "age": 22,
    "height_cm": 172,
    "weight_kg": 65,
}
_CORE_PROFILE_IDS = frozenset({"fat_loss", "muscle_gain", "low_sodium", "low_sugar", "balanced"})

# =============================================================================
# 1. 预设用户画像（8 类，其中 5 类标记 core=True）与真实中文零食样本（6 款）
# =============================================================================

PROFILE_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "fat_loss",
        "name": "减脂控卡",
        "core": True,
        "tagline": "低卡高饱腹 · 控油控糖",
        "description": "控制全天热量缺口，优先高蛋白低脂零食，单次加餐尽量 ≤ 750 kJ。",
        "goal": "fat_loss",
        "focus": "能量",
        "daily_targets": {"energy_kj": 6300, "protein_g": 75, "sodium_mg": 1800},
        "default_allergens": [],
        "recommended_note": "正在减脂控卡，优先看热量与饱腹蛋白比",
    },
    {
        "id": "muscle_gain",
        "name": "健身增肌",
        "core": True,
        "tagline": "高蛋白补给 · 优选蛋白热量比",
        "description": "强化优质蛋白质摄入，看重每份蛋白克数与低劣质油脂负担。",
        "goal": "muscle_gain",
        "focus": "蛋白质",
        "daily_targets": {"energy_kj": 10000, "protein_g": 110, "sodium_mg": 2000},
        "default_allergens": [],
        "recommended_note": "力量训练后补充优质蛋白质",
    },
    {
        "id": "low_sodium",
        "name": "控盐/高血压管理",
        "core": True,
        "tagline": "每日钠 ≤ 1500mg · 警惕隐形钠",
        "description": "严格收紧钠摄入红线（约 ≤ 3.75 g 盐），同步排查味精与磷酸盐隐形钠。",
        "goal": "low_sodium",
        "focus": "钠",
        "daily_targets": {"energy_kj": 7800, "protein_g": 60, "sodium_mg": 1500},
        "default_allergens": [],
        "recommended_note": "日常控盐护血压，严格避开高钠零食",
    },
    {
        "id": "low_sugar",
        "name": "控糖/血糖管理",
        "core": True,
        "tagline": "警惕糖浆与快碳 · 严控液体糖",
        "description": "重点筛查配料前三位白砂糖/果葡糖浆/麦芽糊精与含糖饮品。",
        "goal": "low_sugar",
        "focus": "能量",
        "daily_targets": {"energy_kj": 7400, "protein_g": 65, "sodium_mg": 1800},
        "default_allergens": [],
        "recommended_note": "控制游离糖与精制淀粉，平稳餐后血糖",
    },
    {
        "id": "child",
        "name": "儿童/青少年",
        "core": False,
        "tagline": "配料简洁 · 避色素与重钠",
        "description": "规避人工合成色素、高钠辣条、反式脂肪与刺激性调味，优选天然乳蛋白与蔬果。",
        "goal": "child",
        "focus": "钠",
        "daily_targets": {"energy_kj": 7000, "protein_g": 55, "sodium_mg": 1400},
        "default_allergens": [],
        "recommended_note": "给孩子选配料干净、少色素少盐的健康零食",
    },
    {
        "id": "office_late",
        "name": "熬夜上班族",
        "core": False,
        "tagline": "轻负担夜宵 · 防浮肿与血糖波动",
        "description": "深夜加餐以小份量、易消化、高蛋白为主，避免高油高糖与重钠导致次日浮肿。",
        "goal": "office_late",
        "focus": "能量",
        "daily_targets": {"energy_kj": 7600, "protein_g": 65, "sodium_mg": 1800},
        "default_allergens": [],
        "recommended_note": "晚上加班垫肚子，不想长胖也不想水肿",
    },
    {
        "id": "allergy_sensitive",
        "name": "乳糖不耐受/坚果过敏",
        "core": False,
        "tagline": "致敏红线零容忍 · 严查复合配料",
        "description": "启动过敏原一票否决机制，逐项扫描隐形奶精、乳清、果仁与交叉污染提示。",
        "goal": "allergy_sensitive",
        "focus": "蛋白质",
        "daily_targets": {"energy_kj": 8400, "protein_g": 60, "sodium_mg": 2000},
        "default_allergens": ["牛奶/乳制品", "坚果"],
        "recommended_note": "对乳制品和坚果敏感，请严格筛查配料表",
    },
    {
        "id": "balanced",
        "name": "日常均衡",
        "core": True,
        "tagline": "GB 28050 标准 NRV · 平衡膳食",
        "description": "按标准成人 NRV（8400 kJ / 60 g 蛋白 / 2000 mg 钠）评估单次零食占比与配料纯净度。",
        "goal": "balanced",
        "focus": None,
        "daily_targets": {"energy_kj": 8400, "protein_g": 60, "sodium_mg": 2000},
        "default_allergens": [],
        "recommended_note": "健康成年人日常均衡饮食参考",
    },
)

_PROFILE_BY_ID: dict[str, dict[str, Any]] = {p["id"]: p for p in PROFILE_PRESETS}
_PROFILE_BY_NAME: dict[str, dict[str, Any]] = {p["name"]: p for p in PROFILE_PRESETS}

# 所有 6 款零食的 3 行读数均严格符合 GB 28050-2011 NRV 理论百分比（偏差 0%）
SNACK_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "latiao",
        "name": "麻辣面筋辣条",
        "basis": "100g",
        "serving_size": None,
        "serving_unit": "g",
        "portion": 60,
        "solid": True,
        "energy_row": "能量 1680 kJ 20%",
        "protein_row": "蛋白质 8.4 g 14%",
        "sodium_row": "钠 2480 mg 124%",
        "ingredients_text": (
            "小麦粉、饮用水、精炼植物油、食用盐、白砂糖、辣椒、花椒、香辛料、"
            "谷氨酸钠、5'-呈味核苷酸二钠、脱氢乙酸钠、特丁基对苯二酚、食用香精"
        ),
    },
    {
        "id": "chicken_breast",
        "name": "即食低脂鸡胸肉",
        "basis": "100g",
        "serving_size": None,
        "serving_unit": "g",
        "portion": 100,
        "solid": True,
        "energy_row": "能量 504 kJ 6%",
        "protein_row": "蛋白质 24.0 g 40%",
        "sodium_row": "钠 380 mg 19%",
        "ingredients_text": "鸡胸肉、饮用水、食用盐、黑胡椒、香辛料",
    },
    {
        "id": "potato_chips",
        "name": "经典原味马铃薯片",
        "basis": "100g",
        "serving_size": None,
        "serving_unit": "g",
        "portion": 70,
        "solid": True,
        "energy_row": "能量 2268 kJ 27%",
        "protein_row": "蛋白质 6.0 g 10%",
        "sodium_row": "钠 620 mg 31%",
        "ingredients_text": (
            "马铃薯、棕榈油、食用盐、麦芽糊精、白砂糖、谷氨酸钠、5'-呈味核苷酸二钠、特丁基对苯二酚"
        ),
    },
    {
        "id": "milk_tea",
        "name": "植脂末风味奶茶",
        "basis": "100mL",
        "serving_size": None,
        "serving_unit": "mL",
        "portion": 450,
        "solid": False,
        "energy_row": "能量 252 kJ 3%",
        "protein_row": "蛋白质 1.2 g 2%",
        "sodium_row": "钠 60 mg 3%",
        "ingredients_text": (
            "饮用水、白砂糖、植脂末（葡萄糖浆、氢化植物油、酪蛋白酸钠、单双甘油脂肪酸酯）、"
            "全脂乳粉、果葡糖浆、速溶红茶粉、羧甲基纤维素钠、三聚磷酸钠、食用香精、柠檬黄"
        ),
    },
    {
        "id": "greek_yogurt",
        "name": "高蛋白无糖酸奶",
        "basis": "100g",
        "serving_size": None,
        "serving_unit": "g",
        "portion": 150,
        "solid": False,
        "energy_row": "能量 336 kJ 4%",
        "protein_row": "蛋白质 9.0 g 15%",
        "sodium_row": "钠 60 mg 3%",
        "ingredients_text": "生牛乳、乳清蛋白粉、保加利亚乳杆菌、嗜热链球菌",
    },
    {
        "id": "nut_choco_bar",
        "name": "坚果巧克力能量棒",
        "basis": "serving",
        "serving_size": 40,
        "serving_unit": "g",
        "portion": 40,
        "solid": True,
        "energy_row": "能量 840 kJ 10%",
        "protein_row": "蛋白质 6.6 g 11%",
        "sodium_row": "钠 120 mg 6%",
        "ingredients_text": (
            "花生仁、扁桃仁、燕麦片、黑巧克力（可可液块、白砂糖、可可脂、大豆磷脂）、"
            "麦芽糖浆、乳清蛋白、低聚果糖、食用盐"
        ),
    },
)

# =============================================================================
# 2. 统一多后端 LLM 配置与 OpenAI 兼容客户端（云端 / 本地 Ollama-vLLM / 离线零报错兜底）
# =============================================================================

_PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "env_key": "DEEPSEEK_API_KEY",
    },
    "qwen": {
        "base_url": QWEN_DASHSCOPE_BASE_URL,
        "model": DEFAULT_QWEN_LLM_MODEL,
        "vlm_base_url": QWEN_DASHSCOPE_BASE_URL,
        "vlm_model": DEFAULT_QWEN_VLM_MODEL,
        "env_key": "DASHSCOPE_API_KEY",
    },
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5:7b",
        "env_key": "",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "env_key": "OPENAI_API_KEY",
    },
    "offline": {
        "base_url": "",
        "model": "",
        "env_key": "",
    },
}


def _is_local_url(url: str) -> bool:
    u = (url or "").strip().lower()
    return u.startswith(("http://127.0.0.1", "http://localhost", "http://0.0.0.0"))


@dataclass
class LLMConfig:
    """统一多后端大模型配置（支持阿里云通义千问 DashScope 单 Key 驱动 LLM + Qwen-VL，绝不暴露明文 api_key）。"""

    provider: str = "offline"
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    vlm_base_url: str = ""
    vlm_api_key: str = ""
    vlm_model: str = ""
    timeout_s: float = 12.0

    def __post_init__(self) -> None:
        prov = str(self.provider or "offline").strip().lower()
        if prov in ("dashscope", "aliyun", "tongyi"):
            prov = "qwen"
        if prov not in _PROVIDER_DEFAULTS:
            prov = "openai" if (self.base_url and self.model) else "offline"
        self.provider = prov
        self.base_url = str(self.base_url or "").strip()
        self.api_key = str(self.api_key or "").strip()
        self.model = str(self.model or "").strip()
        self.vlm_base_url = str(self.vlm_base_url or "").strip()
        self.vlm_api_key = str(self.vlm_api_key or "").strip()
        self.vlm_model = str(self.vlm_model or "").strip()
        if self.provider == "qwen":
            if not self.base_url:
                self.base_url = QWEN_DASHSCOPE_BASE_URL
            if not self.model:
                self.model = DEFAULT_QWEN_LLM_MODEL
            if not self.vlm_base_url:
                self.vlm_base_url = self.base_url or QWEN_DASHSCOPE_BASE_URL
            if not self.vlm_model:
                self.vlm_model = DEFAULT_QWEN_VLM_MODEL
            if not self.vlm_api_key and self.api_key:
                self.vlm_api_key = self.api_key
        try:
            t = float(self.timeout_s)
        except (TypeError, ValueError):
            t = 12.0
        self.timeout_s = max(1.0, min(60.0, t))

    def resolved_base_url(self) -> str:
        if self.provider == "offline":
            return ""
        return self.base_url or _PROVIDER_DEFAULTS[self.provider]["base_url"]

    def resolved_model(self) -> str:
        if self.provider == "offline":
            return ""
        return self.model or _PROVIDER_DEFAULTS[self.provider]["model"]

    def resolved_api_key(self) -> str:
        if self.provider == "offline":
            return ""
        if self.api_key:
            return self.api_key
        env_key = _PROVIDER_DEFAULTS[self.provider]["env_key"]
        if env_key:
            val = os.getenv(env_key, "").strip()
            if val:
                return val
        return os.getenv("NUTRILOOP_LLM_API_KEY", "").strip()

    def resolved_vlm_base_url(self) -> str:
        if self.vlm_base_url:
            return self.vlm_base_url
        if self.provider == "qwen":
            return self.resolved_base_url() or QWEN_DASHSCOPE_BASE_URL
        return ""

    def resolved_vlm_model(self) -> str:
        if self.vlm_model:
            return self.vlm_model
        if self.provider == "qwen":
            return DEFAULT_QWEN_VLM_MODEL
        return ""

    def resolved_vlm_api_key(self) -> str:
        if self.vlm_api_key:
            return self.vlm_api_key
        if self.provider == "qwen":
            return self.resolved_api_key()
        env_vlm = os.getenv("NUTRILOOP_VLM_API_KEY", "").strip()
        if env_vlm:
            return env_vlm
        if self.vlm_base_url and "dashscope.aliyuncs.com" in self.vlm_base_url.lower():
            return os.getenv("DASHSCOPE_API_KEY", "").strip() or self.resolved_api_key()
        return self.api_key

    def is_live_configured(self) -> bool:
        if self.provider == "offline":
            return False
        base = self.resolved_base_url()
        model = self.resolved_model()
        if not base or not model:
            return False
        if self.provider == "ollama" or _is_local_url(base):
            return True
        return bool(self.resolved_api_key())

    def is_vlm_configured(self) -> bool:
        base = self.resolved_vlm_base_url()
        model = self.resolved_vlm_model()
        if not base or not model:
            return False
        if _is_local_url(base):
            return True
        return bool(self.resolved_vlm_api_key())

    def is_qwen_configured(self) -> bool:
        if self.provider != "qwen":
            return False
        return self.is_live_configured()

    @classmethod
    def from_env(cls) -> "LLMConfig":
        provider = (
            os.getenv("NUTRILOOP_LLM_PROVIDER")
            or os.getenv("NUTRILOOP_CLOUD_PROVIDER")
            or ""
        ).strip().lower()
        base_url = os.getenv("NUTRILOOP_LLM_BASE_URL", "").strip()
        model = (
            os.getenv("NUTRILOOP_LLM_MODEL")
            or os.getenv("NUTRILOOP_CLOUD_MODEL")
            or ""
        ).strip()
        api_key = os.getenv("NUTRILOOP_LLM_API_KEY", "").strip()
        dashscope_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        vlm_base_url = os.getenv("NUTRILOOP_VLM_BASE_URL", "").strip()
        vlm_api_key = os.getenv("NUTRILOOP_VLM_API_KEY", "").strip()
        vlm_model = os.getenv("NUTRILOOP_VLM_MODEL", "").strip()

        if not provider:
            if dashscope_key:
                provider = "qwen"
            elif base_url and model:
                provider = "openai"
            elif os.getenv("DEEPSEEK_API_KEY", "").strip():
                provider = "deepseek"
            else:
                provider = "offline"

        if provider in ("dashscope", "aliyun", "tongyi"):
            provider = "qwen"

        if provider == "qwen":
            api_key = api_key or dashscope_key
            base_url = base_url or QWEN_DASHSCOPE_BASE_URL
            model = model or DEFAULT_QWEN_LLM_MODEL
            vlm_base_url = vlm_base_url or QWEN_DASHSCOPE_BASE_URL
            vlm_api_key = vlm_api_key or api_key
            vlm_model = vlm_model or DEFAULT_QWEN_VLM_MODEL
        elif provider in _PROVIDER_DEFAULTS and not api_key:
            env_name = _PROVIDER_DEFAULTS[provider]["env_key"]
            if env_name:
                api_key = os.getenv(env_name, "").strip()

        timeout_raw = os.getenv("NUTRILOOP_LLM_TIMEOUT", "12.0").strip()
        try:
            timeout_s = float(timeout_raw)
        except ValueError:
            timeout_s = 12.0

        cfg = cls(
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            model=model,
            vlm_base_url=vlm_base_url,
            vlm_api_key=vlm_api_key,
            vlm_model=vlm_model,
            timeout_s=timeout_s,
        )
        if cfg.provider != "offline" and not cfg.is_live_configured():
            cfg.provider = "offline"
        return cfg

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "LLMConfig":
        if not isinstance(d, dict) or not d:
            return cls()
        prov = str(d.get("provider") or "offline").strip().lower()
        if prov in ("dashscope", "aliyun", "tongyi"):
            prov = "qwen"
        base_url = str(d.get("base_url") or "").strip()
        api_key = str(d.get("api_key") or "").strip()
        model = str(d.get("model") or "").strip()
        vlm_base_url = str(d.get("vlm_base_url") or "").strip()
        vlm_api_key = str(d.get("vlm_api_key") or "").strip()
        vlm_model = str(d.get("vlm_model") or "").strip()
        if prov == "qwen":
            base_url = base_url or QWEN_DASHSCOPE_BASE_URL
            model = model or DEFAULT_QWEN_LLM_MODEL
            vlm_base_url = vlm_base_url or base_url or QWEN_DASHSCOPE_BASE_URL
            vlm_model = vlm_model or DEFAULT_QWEN_VLM_MODEL
            if not vlm_api_key:
                vlm_api_key = api_key
        return cls(
            provider=prov,
            base_url=base_url,
            api_key=api_key,
            model=model,
            vlm_base_url=vlm_base_url,
            vlm_api_key=vlm_api_key,
            vlm_model=vlm_model,
            timeout_s=d.get("timeout_s", 12.0),
        )

    def public_status(self) -> dict[str, Any]:
        """返回安全可展示状态字典，严格不暴露任何明文 API Key。"""
        return {
            "provider": self.provider,
            "configured": self.is_live_configured(),
            "qwen_configured": self.is_qwen_configured(),
            "base_url": self.resolved_base_url(),
            "model": self.resolved_model(),
            "has_api_key": bool(self.resolved_api_key()),
            "vlm_configured": self.is_vlm_configured(),
            "vlm_base_url": self.resolved_vlm_base_url(),
            "vlm_model": self.resolved_vlm_model(),
            "has_vlm_api_key": bool(self.resolved_vlm_api_key()),
            "default_qwen_base_url": QWEN_DASHSCOPE_BASE_URL,
            "timeout_s": self.timeout_s,
        }


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    # 去除常见 markdown 代码块围栏
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    elif not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


class OpenAICompatClient:
    """零依赖 OpenAI 兼容 Chat Completions 客户端，支持阿里云通义千问 DashScope、云端 API 与本地 Ollama/vLLM。"""

    def __init__(self, config: LLMConfig):
        self.config = config

    def is_configured(self) -> bool:
        return self.config.is_live_configured()

    def chat_json(
        self,
        system_prompt: str,
        user_payload: dict[str, Any],
        *,
        max_tokens: int = 700,
    ) -> tuple[dict[str, Any] | None, str | None]:
        if not self.is_configured():
            return None, "offline"

        from core.label_extractor import (
            _WORKING_MODEL_CACHE,
            _build_404_fallback_candidates,
            _cache_base_key,
            _is_model_not_found,
            _resolve_cached_model,
        )

        base = self.config.resolved_base_url().rstrip("/")
        endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        api_key = self.config.resolved_api_key() or ("ollama" if self.config.provider == "ollama" else "local")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        is_qwen = self.config.provider == "qwen" or "dashscope.aliyuncs.com" in base.lower()
        requested_model = self.config.resolved_model()
        first_model = _resolve_cached_model(base, requested_model, "text") if is_qwen else requested_model

        def _try_model(target_model: str) -> tuple[dict[str, Any] | None, str | None, bool]:
            base_body: dict[str, Any] = {
                "model": target_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
                "temperature": 0.2,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
            }
            if is_qwen:
                base_body["enable_thinking"] = False

            for attempt in range(2):
                body = dict(base_body)
                if attempt == 1:
                    body.pop("response_format", None)
                    body.pop("enable_thinking", None)
                req = urllib_request.Request(
                    endpoint,
                    data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                try:
                    with urllib_request.urlopen(req, timeout=self.config.timeout_s) as resp:
                        raw = resp.read(262144).decode("utf-8", errors="replace")
                    outer = json.loads(raw)
                    content = (
                        outer.get("choices", [{}])[0]
                        .get("message", {})
                        .get("content", "")
                    )
                    parsed = _extract_json_object(content)
                    if parsed is not None:
                        return parsed, None, False
                    return None, "invalid_json", False
                except urllib_error.HTTPError as exc:
                    detail = ""
                    try:
                        detail = exc.read().decode("utf-8", errors="replace")[:200]
                    except Exception:
                        pass
                    if _is_model_not_found(exc.code, detail):
                        return None, f"http_{exc.code}", True
                    if exc.code == 400 and attempt == 0:
                        continue
                    return None, f"http_{exc.code}", False
                except TimeoutError:
                    return None, "timeout", False
                except (urllib_error.URLError, OSError):
                    return None, "network_error", False
                except Exception:
                    return None, "llm_error", False
            return None, "llm_error", False

        parsed, err, not_found = _try_model(first_model)
        if parsed is not None:
            if is_qwen:
                _WORKING_MODEL_CACHE[(_cache_base_key(base), "text")] = first_model
            return parsed, None

        if not_found and is_qwen:
            _WORKING_MODEL_CACHE.pop((_cache_base_key(base), "text"), None)
            cands, _ = _build_404_fallback_candidates(base, api_key, first_model, "text")
            for cand in cands:
                p2, e2, nf2 = _try_model(cand)
                if p2 is not None:
                    _WORKING_MODEL_CACHE[(_cache_base_key(base), "text")] = cand
                    self.config.model = cand
                    return p2, None
                if not nf2:
                    return None, e2
            return None, "http_404"

        return None, err


# =============================================================================
# 3. 通用数值/画像工具函数
# =============================================================================

def _dec(val: Any, default: Decimal = Decimal("0")) -> Decimal:
    try:
        d = Decimal(str(val))
        return d if d.is_finite() else default
    except (InvalidOperation, ValueError, TypeError):
        return default


def _fmt_num(val: Decimal | float, digits: int = 1) -> str:
    d = _dec(val)
    if digits <= 0:
        return str(int(d.to_integral_value(rounding=ROUND_HALF_UP)))
    q = Decimal("1").scaleb(-digits)
    s = format(d.quantize(q, rounding=ROUND_HALF_UP), "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


_GENDER_MAP: dict[str, tuple[str, str]] = {
    "male": ("male", "男"),
    "m": ("male", "男"),
    "男": ("male", "男"),
    "female": ("female", "女"),
    "f": ("female", "女"),
    "女": ("female", "女"),
    "unspecified": ("unspecified", "保密"),
    "secret": ("unspecified", "保密"),
    "other": ("unspecified", "保密"),
    "保密": ("unspecified", "保密"),
    "": ("unspecified", "保密"),
}


def _parse_biometric_int(val: Any, lo: int, hi: int) -> int | None:
    if val in (None, "") or isinstance(val, bool):
        return None
    try:
        n = int(round(float(val)))
        return n if lo <= n <= hi else None
    except (TypeError, ValueError):
        return None


def _parse_biometric_float(val: Any, lo: float, hi: float) -> float | None:
    if val in (None, "") or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return round(f, 1) if lo <= f <= hi else None
    except (TypeError, ValueError):
        return None


def compute_profile_biometrics(user_profile: dict[str, Any] | None) -> dict[str, Any]:
    """根据性别、年龄、身高、体重计算 BMI（中国 WS/T 428-2013）、Mifflin-St Jeor BMR 与个性化每日目标。"""
    p = user_profile if isinstance(user_profile, dict) else {}
    goal_raw = str(p.get("goal") or p.get("id") or "balanced").strip()
    preset = _PROFILE_BY_ID.get(goal_raw) or _PROFILE_BY_NAME.get(goal_raw) or _PROFILE_BY_ID["balanced"]
    goal_id = preset["id"]
    preset_targets = preset["daily_targets"]

    gender_raw = str(p.get("gender") or "").strip().lower()
    gender, gender_label = _GENDER_MAP.get(gender_raw, ("unspecified", "保密"))
    age = _parse_biometric_int(p.get("age"), 3, 120)
    height_cm = _parse_biometric_float(p.get("height_cm"), 60.0, 240.0)
    weight_kg = _parse_biometric_float(p.get("weight_kg"), 10.0, 250.0)

    bmi: float | None = None
    bmi_category: str | None = None
    if height_cm is not None and weight_kg is not None:
        h_m = height_cm / 100.0
        bmi = round(weight_kg / (h_m * h_m), 1)
        if bmi < 18.5:
            bmi_category = "偏瘦"
        elif bmi < 24.0:
            bmi_category = "正常"
        elif bmi < 28.0:
            bmi_category = "超重"
        else:
            bmi_category = "肥胖"

    bmr_kcal: int | None = None
    if age is not None and height_cm is not None and weight_kg is not None:
        offset = 5.0 if gender == "male" else (-161.0 if gender == "female" else -78.0)
        bmr_raw = 10.0 * weight_kg + 6.25 * height_cm - 5.0 * age + offset
        bmr_kcal = int(round(bmr_raw))

    personalized = False

    # 1) 个性化每日能量目标 (kJ)
    if bmr_kcal is not None:
        tdee_kj = bmr_kcal * 1.35 * 4.184
        goal_factor = {
            "fat_loss": 0.85,
            "muscle_gain": 1.12,
            "low_sugar": 0.92,
        }.get(goal_id, 1.0)
        energy_raw = max(4800.0, min(14000.0, tdee_kj * goal_factor))
        daily_energy_kj = int(round(energy_raw / 50.0) * 50)
        daily_energy_kj = max(4800, min(14000, daily_energy_kj))
        personalized = True
    else:
        daily_energy_kj = int(preset_targets["energy_kj"])

    # 2) 个性化每日蛋白质目标 (g)
    if weight_kg is not None:
        prot_factor = 1.6 if goal_id == "muscle_gain" else (1.2 if goal_id == "fat_loss" else 1.0)
        daily_protein_g = int(max(30, min(160, round(weight_kg * prot_factor))))
        personalized = True
    else:
        daily_protein_g = int(preset_targets["protein_g"])

    # 3) 个性化每日钠上限 (mg)
    if goal_id == "low_sodium":
        daily_sodium_mg = 1500
    elif age is not None and age < 14:
        daily_sodium_mg = 1400
        personalized = True
    elif age is not None and age >= 60:
        daily_sodium_mg = 1600
        personalized = True
    else:
        daily_sodium_mg = int(preset_targets["sodium_mg"])

    summary_parts: list[str] = []
    if bmi is not None and bmi_category:
        summary_parts.append(f"BMI {bmi:.1f}（{bmi_category}）")
    if bmr_kcal is not None:
        summary_parts.append(f"基础代谢 {bmr_kcal} kcal")
    if age is not None and age < 14:
        summary_parts.append(f"{age}岁儿童控钠标准")
    elif age is not None and age >= 60:
        summary_parts.append(f"{age}岁长辈低钠护心标准")
    summary_parts.append(f"每日建议热量 ≈ {daily_energy_kj} kJ · 蛋白 {daily_protein_g} g · 控钠 ≤ {daily_sodium_mg} mg")

    return {
        "gender": gender,
        "gender_label": gender_label,
        "age": age,
        "height_cm": height_cm,
        "weight_kg": weight_kg,
        "bmi": bmi,
        "bmi_category": bmi_category,
        "bmr_kcal": bmr_kcal,
        "daily_energy_kj": daily_energy_kj,
        "daily_protein_g": daily_protein_g,
        "daily_sodium_mg": daily_sodium_mg,
        "personalized": personalized,
        "summary": " · ".join(summary_parts),
    }


def resolve_user_profile(raw_profile: dict[str, Any] | None) -> dict[str, Any]:
    """标准化用户画像、人体指标与个性化每日营养目标（能量 kJ / 蛋白质 g / 钠 mg）。"""
    p = raw_profile if isinstance(raw_profile, dict) else {}
    goal_raw = str(p.get("goal") or p.get("id") or "balanced").strip()
    preset = _PROFILE_BY_ID.get(goal_raw) or _PROFILE_BY_NAME.get(goal_raw) or _PROFILE_BY_ID["balanced"]

    metrics = compute_profile_biometrics(p)
    targets = {
        "energy_kj": metrics["daily_energy_kj"],
        "protein_g": metrics["daily_protein_g"],
        "sodium_mg": metrics["daily_sodium_mg"],
    }

    if "allergens" in p and p.get("allergens") is not None:
        allergens = canonicalize_allergens(p.get("allergens"))
    else:
        allergens = canonicalize_allergens(preset.get("default_allergens") or [])

    conditions = [str(c).strip() for c in (p.get("conditions") or []) if str(c).strip()]
    custom_note = str(p.get("custom_note") or "").strip()

    age = metrics["age"]
    if p.get("age_group"):
        age_group = str(p.get("age_group")).strip()
    elif age is not None and age < 14:
        age_group = "儿童"
    elif age is not None and age < 18:
        age_group = "青少年"
    elif age is not None and age >= 60:
        age_group = "中老年"
    else:
        age_group = "儿童/青少年" if preset["id"] == "child" else "成人"

    return {
        "goal": preset["id"],
        "name": preset["name"],
        "tagline": preset["tagline"],
        "focus": preset["focus"],
        "gender": metrics["gender"],
        "gender_label": metrics["gender_label"],
        "age": age,
        "height_cm": metrics["height_cm"],
        "weight_kg": metrics["weight_kg"],
        "age_group": age_group,
        "conditions": conditions,
        "allergens": allergens,
        "custom_note": custom_note,
        "daily_targets": targets,
        "profile_metrics": metrics,
    }


def _pct_of(value: float, target: float) -> int:
    if target <= 0:
        return 0
    return int((Decimal(str(value)) * 100 / Decimal(str(target))).to_integral_value(rounding=ROUND_HALF_UP))


# =============================================================================
# 4. Agent 1: 质检员 (PerceptionQAAgent)
# =============================================================================

class PerceptionQAAgent:
    """Agent 1 · 质检员：执行 GB 28050 核验、识别低置信/冲突风险并支持 VLM 兜底回调。"""

    agent_id = "perception_qa"
    agent_name = "质检员"
    role = "营养表 GB 28050 核验与异常预警"

    def _normalize_rows(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        if isinstance(payload.get("rows"), list) and payload["rows"]:
            rows: list[dict[str, Any]] = []
            for r in payload["rows"]:
                if isinstance(r, dict) and r.get("row_label") in LABELS:
                    rows.append(dict(r))
            return rows

        readings = payload.get("readings") if isinstance(payload.get("readings"), dict) else {}
        rows = []
        for label in LABELS:
            short = label.removesuffix("_row")
            txt = readings.get(label)
            if txt is None:
                txt = readings.get(short)
            if txt is None:
                txt = payload.get(label)
            if txt is None:
                txt = payload.get(short)
            txt_str = str(txt or "").strip()
            if txt_str:
                rows.append({"row_label": label, "text": txt_str, "confirmed": True})
        return rows

    def run(
        self,
        payload: dict[str, Any],
        *,
        focus: str | None = None,
        vlm_rescuer: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        t0 = perf_counter()
        basis = str(payload.get("basis") or "100g").strip()
        if basis not in BASES:
            basis = "100g"
        serving_unit = str(payload.get("serving_unit") or ("mL" if basis == "100mL" else "g")).strip()
        if serving_unit not in ("g", "mL"):
            serving_unit = "mL" if basis == "100mL" else "g"
        raw_serving = payload.get("serving_size")
        serving_size: float | None = None
        if raw_serving not in (None, ""):
            try:
                sv = float(raw_serving)
                if sv > 0:
                    serving_size = sv
            except (TypeError, ValueError):
                serving_size = None
        if basis == "serving" and serving_size is None:
            serving_size = 30.0

        try:
            portion = float(payload.get("portion") or (serving_size if basis == "serving" else 50))
            if portion <= 0:
                portion = 50.0
        except (TypeError, ValueError):
            portion = 50.0
        solid = bool(payload.get("solid", basis == "100g"))
        thresholds = payload.get("thresholds") if isinstance(payload.get("thresholds"), dict) else DEFAULT_THRESHOLDS

        rows = self._normalize_rows(payload)
        checks = validate(rows, basis, thresholds)
        blocked = [k for k in LABELS if checks[k]["status"] != "GREEN"]
        vlm_rescued = False
        rescued_labels: list[str] = []

        # 当存在非 GREEN 行且传入了 VLM 兜底回调时，尝试触发外援复核
        if blocked and callable(vlm_rescuer):
            try:
                rescued = vlm_rescuer(rows=rows, checks=checks, basis=basis, payload=payload)
                cand_rows = None
                if isinstance(rescued, list):
                    cand_rows = rescued
                elif isinstance(rescued, dict):
                    cand_rows = rescued.get("predictions") or rescued.get("rows")
                    if isinstance(rescued.get("rescued_labels"), list):
                        rescued_labels = [str(x) for x in rescued["rescued_labels"]]
                if isinstance(cand_rows, list) and cand_rows:
                    new_checks = validate(cand_rows, basis, thresholds)
                    new_blocked = [k for k in LABELS if new_checks[k]["status"] != "GREEN"]
                    if len(new_blocked) < len(blocked):
                        rows = cand_rows
                        checks = new_checks
                        if not rescued_labels:
                            rescued_labels = [k for k in blocked if k not in new_blocked]
                        blocked = new_blocked
                        vlm_rescued = True
            except Exception:
                vlm_rescued = False

        # 计算精确的按食用量换算数值（GREEN 时直接复用 nutrition_explainer.explain）
        portion_unit = serving_unit if basis == "serving" else ("mL" if basis == "100mL" else "g")
        explainer_result = None
        values_out: dict[str, dict[str, Any]] = {}
        protein_note: str | None = None
        explainer_text = ""

        if not blocked:
            explainer_result = explain(
                checks,
                basis,
                serving_size,
                portion,
                focus=focus,
                solid=(solid and basis == "100g"),
                local_only=True,
                serving_unit=serving_unit,
            )
            protein_note = explainer_result.get("protein_note")
            explainer_text = str(explainer_result.get("text") or "")
            for k in LABELS:
                ev = explainer_result["values"][k]
                raw_per_basis = float(_dec(checks[k]["value"]))
                values_out[k] = {
                    "name": NAMES[k],
                    "value": ev["value"],
                    "numeric": float(_dec(ev["unrounded"])),
                    "unit": ev["unit"],
                    "percent": int(ev["percent"]),
                    "per_basis_value": raw_per_basis,
                    "per_basis_percent": checks[k]["percent"],
                }
        else:
            denom = _dec(serving_size, Decimal("100")) if basis == "serving" else Decimal("100")
            amt = _dec(portion, Decimal("50"))
            with localcontext() as ctx:
                ctx.prec = 50
                for k in LABELS:
                    raw_val_str = checks[k].get("value")
                    if raw_val_str is not None:
                        per_basis_dec = _dec(raw_val_str)
                        exact = per_basis_dec * amt / denom
                        pct = int((per_basis_dec * amt * 100 / (denom * NRV[k])).to_integral_value(rounding=ROUND_HALF_UP))
                        values_out[k] = {
                            "name": NAMES[k],
                            "value": _fmt_num(exact, 2),
                            "numeric": float(exact),
                            "unit": UNITS[k],
                            "percent": pct,
                            "per_basis_value": float(per_basis_dec),
                            "per_basis_percent": checks[k].get("percent"),
                        }
                    else:
                        values_out[k] = {
                            "name": NAMES[k],
                            "value": "0",
                            "numeric": 0.0,
                            "unit": UNITS[k],
                            "percent": 0,
                            "per_basis_value": 0.0,
                            "per_basis_percent": None,
                        }
            if solid and basis == "100g":
                prot_raw = values_out["protein_row"]["per_basis_value"]
                if prot_raw >= 12:
                    protein_note = "按每 100 g 固体食品计，达到高蛋白质的含量门槛。"
                elif prot_raw >= 6:
                    protein_note = "按每 100 g 固体食品计，达到蛋白质来源的含量门槛。"
            explainer_text = (
                "本次估算摄入："
                + "；".join(
                    f"{NAMES[k]} {values_out[k]['value']}{UNITS[k]}（约占参考值 {values_out[k]['percent']}%）"
                    for k in LABELS
                )
                + "。"
            )

        parseable_count = sum(1 for k in LABELS if checks[k].get("value") is not None)
        issues: list[str] = []
        for k in LABELS:
            if checks[k]["reasons"]:
                issues.append(f"{NAMES[k]}：{'；'.join(checks[k]['reasons'])}")

        if parseable_count == 0:
            qa_status = "FAIL"
            summary = "未检测到可解析的营养成分表读数，请补录能量、蛋白质、钠三行或重新拍摄标签。"
        elif not blocked and vlm_rescued:
            qa_status = "RESCUED"
            rescued_cn = "、".join(NAMES.get(k, k) for k in rescued_labels) or "异常行"
            summary = f"已通过 VLM 外援复核修复（{rescued_cn}），三项读数均通过 GB 28050 NRV% 交叉核验。"
        elif not blocked:
            qa_status = "PASS"
            summary = f"三项读数全部通过 GB 28050 NRV% 核验（基准：{basis}，食用量 { _fmt_num(portion, 1) }{portion_unit}）。"
        else:
            qa_status = "WARN"
            blocked_cn = "、".join(NAMES[k] for k in blocked)
            summary = f"{blocked_cn} 存在核验提示（{issues[0] if issues else '请核对原图'}），已按可解析值估算并建议人工核实或回流纠错。"

        elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": parseable_count > 0,
            "qa_status": qa_status,
            "basis": basis,
            "serving_size": serving_size,
            "serving_unit": serving_unit,
            "portion": portion,
            "portion_unit": portion_unit,
            "solid": solid,
            "checks": checks,
            "blocked": blocked,
            "issues": issues,
            "values": values_out,
            "protein_note": protein_note,
            "explainer_text": explainer_text,
            "vlm_rescued": vlm_rescued,
            "rescued_labels": rescued_labels,
            "trace": {
                "agent_id": self.agent_id,
                "agent_name": self.agent_name,
                "role": self.role,
                "status": qa_status,
                "elapsed_ms": elapsed_ms,
                "summary": summary,
                "details": {
                    "basis": basis,
                    "portion": portion,
                    "portion_unit": portion_unit,
                    "blocked": blocked,
                    "issues": issues,
                    "vlm_rescued": vlm_rescued,
                    "rescued_labels": rescued_labels,
                },
            },
        }


# =============================================================================
# 5. Agent 2: 配料表与画像知识库顾问 / 人话翻译官 (IngredientProfileRAGAgent)
# =============================================================================

_SWAPS_BY_PROFILE: dict[str, list[str]] = {
    "fat_loss": [
        "即食原味鸡胸肉（高蛋白低脂，饱腹感强）",
        "高蛋白无糖希腊酸奶（无添加糖，热量低）",
        "原味冻干水果或圣女果配一小把原味海苔",
    ],
    "muscle_gain": [
        "即食低脂鸡胸肉（每100g约24g优质动物蛋白）",
        "无糖希腊酸奶拌燕麦或水煮蛋",
        "低钠原切牛肉干或原味烘焙鹰嘴豆",
    ],
    "low_sodium": [
        "原味无盐烘焙坚果（单次10–15g，天然极低钠）",
        "高蛋白无糖原味酸奶（每100g仅约60mg钠）",
        "新鲜水果（苹果、蓝莓、小番茄）或纯冻干水果脆片",
    ],
    "low_sugar": [
        "无糖原味酸奶配少量奇亚籽或原味扁桃仁",
        "即食低脂鸡胸肉或低钠水煮毛豆",
        "85%以上纯可可脂无糖黑巧（1–2小块）配无糖冷泡茶",
    ],
    "child": [
        "配料仅含生牛乳与菌种的无糖/微甜酸奶",
        "新鲜时令水果或零添加纯冻干果脆",
        "原味无盐烘烤坚果或配料简洁的全麦无糖小饼干",
    ],
    "office_late": [
        "1小杯高蛋白无糖酸奶（易消化不胀胃）",
        "半袋即食低脂鸡胸肉（高蛋白抗饿不水肿）",
        "无糖乌龙茶/温牛奶配一小把原味坚果",
    ],
    "allergy_sensitive": [
        "原切单一配料即食鸡胸肉（配料极简、高蛋白低脂）",
        "纯水果冻干脆片（单一天然食材、配料透明可控）",
        "无添加原味大米米饼配新鲜蔬果",
    ],
    "balanced": [
        "高蛋白无糖酸奶或即食低脂鸡胸肉",
        "原味无盐综合坚果（每日一小把约10–15g）",
        "新鲜蔬果或非油炸无糖全谷物脆片",
    ],
}

# 兜底通用安全替代池（不含八大常见致敏原，供安全审计过滤后补齐替代建议）
_UNIVERSAL_SAFE_SWAPS: tuple[str, ...] = (
    "原切单一配料即食鸡胸肉（配料极简、高蛋白低脂）",
    "新鲜时令水果（如苹果、蓝莓、圣女果）",
    "纯水果冻干脆片（单一天然食材、配料透明可控）",
    "无添加原味大米米饼配黄瓜或圣女果",
    "原味蒸红薯干或清蒸甜玉米粒",
)

_LLM_ADVISOR_PROMPT = (
    "你是 NutriLoop 中文营养顾问 Agent。请严格根据输入 JSON 中的【已核验营养数据】、"
    "【配料表解析结果】、【用户画像】和【知识库检索条款】生成自然、通俗、接地气的中文建议。"
    "严格遵守以下铁律：\n"
    "1. 只返回 JSON 对象，字段固定为：{\"headline\": str, \"summary\": str, "
    "\"advice_bullets\": [str, ...], \"alternatives\": [str, ...]}。\n"
    "2. 严禁修改、杜撰或重新猜测任何营养数值（能量 kJ、蛋白质 g、钠 mg 或 NRV%），必须与输入完全一致。\n"
    "3. 严禁出现医疗疗效承诺（如“治愈”“根治”“替代药物”“治病”“防癌”等）。\n"
    "4. 如果 allergen_hits 非空，headline 和 summary 必须把过敏原警告放在最前面并明确建议严禁食用。\n"
    "5. 若 user_profile.allergens 非空，advice_bullets 和 alternatives 严禁推荐任何含用户致敏原或其衍生食材的食物。\n"
    "6. advice_bullets 输出 3–4 条具体可执行建议（如分量控制、搭配建议、配料避坑）；alternatives 输出 2–3 个贴合画像的健康替代零食。"
)


class IngredientProfileRAGAgent:
    """Agent 2 · 知识库顾问 & 人话翻译官：配料表透视、本地 RAG 溯源、体感换算与画像评分。"""

    agent_id = "ingredient_rag"
    agent_name = "知识库顾问"
    role = "配料透视 · 知识库溯源 · 人话体感翻译"

    def __init__(self, kb: NutritionKnowledgeBase):
        self.kb = kb

    def _build_equivalents(
        self,
        energy_kj: float,
        protein_g: float,
        sodium_mg: float,
        profile: dict[str, Any],
        basis: str,
        ingredients_text: str,
    ) -> list[dict[str, str]]:
        targets = profile["daily_targets"]
        salt_g = sodium_mg / 400.0
        salt_pct_5g = _pct_of(sodium_mg, 2000.0)
        salt_pct_prof = _pct_of(sodium_mg, float(targets["sodium_mg"]))

        kcal = energy_kj / 4.184
        jog_min = energy_kj / 27.2
        eggs = protein_g / 6.5

        is_sweet_or_drink = (
            basis == "100mL"
            or any(k in (ingredients_text or "") for k in ("白砂糖", "果葡糖浆", "麦芽糖浆", "蔗糖", "奶茶", "植脂末"))
        )

        salt_desc = (
            f"占成人每日食盐上限(5g)的 {salt_pct_5g}%"
            + (f"（占「{profile['name']}」目标 {salt_pct_prof}%）" if targets["sodium_mg"] != 2000 else "")
        )
        equivalents = [
            {
                "icon": "🧂",
                "label": "折合食盐",
                "value": f"≈ {_fmt_num(salt_g, 2)} 克食盐",
                "detail": salt_desc,
            },
            {
                "icon": "🏃",
                "label": "慢跑消耗",
                "value": f"≈ 慢跑 {_fmt_num(jog_min, 0)} 分钟",
                "detail": f"本次约 {_fmt_num(kcal, 0)} 千卡（按中等配速 27.2 kJ/分钟估算）",
            },
            {
                "icon": "🥚",
                "label": "蛋白折算",
                "value": f"≈ {_fmt_num(eggs, 1)} 颗鸡蛋蛋白",
                "detail": f"按每颗 50g 鸡蛋含 6.5g 蛋白折算，占今日蛋白目标 {_pct_of(protein_g, float(targets['protein_g']))}%",
            },
        ]

        if is_sweet_or_drink:
            sugar_cubes = energy_kj / 75.0
            equivalents.append({
                "icon": "🧊",
                "label": "热量等价方糖",
                "value": f"≈ {_fmt_num(sugar_cubes, 1)} 块方糖热量",
                "detail": "按每块标准方糖(4.5g)约 75 kJ 热量等价估算（便于体感衡量甜饮/甜食能量）",
            })
        else:
            rice_bowls = energy_kj / 725.0
            equivalents.append({
                "icon": "🍚",
                "label": "折合米饭热量",
                "value": f"≈ {_fmt_num(rice_bowls, 1)} 碗小碗米饭",
                "detail": "按每小碗熟米饭(150g)约 725 kJ 估算，方便控制全天主食额度",
            })
        return equivalents

    def _compute_tags(
        self,
        qa: dict[str, Any],
        ing: dict[str, Any],
        profile: dict[str, Any],
    ) -> list[str]:
        tags: list[str] = []
        vals = qa["values"]
        e_pct = _pct_of(vals["energy_row"]["numeric"], float(profile["daily_targets"]["energy_kj"]))
        p_raw = vals["protein_row"]["per_basis_value"]
        s_pct = _pct_of(vals["sodium_row"]["numeric"], float(profile["daily_targets"]["sodium_mg"]))

        if qa["solid"] and qa["basis"] == "100g":
            if p_raw >= 12:
                tags.append("高蛋白质")
            elif p_raw >= 6:
                tags.append("蛋白质来源")
            if vals["energy_row"]["per_basis_value"] <= 170:
                tags.append("低能量")
        if vals["sodium_row"]["per_basis_value"] <= 120 and qa["basis"] in ("100g", "100mL"):
            tags.append("低钠")
        if s_pct >= 45:
            tags.append("高钠预警")
        elif s_pct >= 28:
            tags.append("钠偏高")
        if e_pct >= 20:
            tags.append("高热量负担")
        if ing["top3_warning"]:
            tags.append("前3配料含高油/高糖/高盐")
        if ing["high_risk_count"] > 0:
            tags.append(f"含 {ing['high_risk_count']} 项高风险配料/添加剂")
        if ing["count"] > 0 and ing["purity_score"] >= 85 and not ing["allergen_hits"]:
            tags.append("配料简洁干净")
        if ing["allergen_hits"]:
            tags.append("触发过敏原红线")
        return tags[:6]

    def _score_snack(
        self,
        qa: dict[str, Any],
        ing: dict[str, Any],
        profile: dict[str, Any],
        ingredients_text: str,
    ) -> tuple[int, str, str]:
        vals = qa["values"]
        targets = profile["daily_targets"]
        goal = profile["goal"]

        e_kj = vals["energy_row"]["numeric"]
        p_g = vals["protein_row"]["numeric"]
        s_mg = vals["sodium_row"]["numeric"]

        e_pct = (e_kj / max(targets["energy_kj"], 1)) * 100.0
        p_pct = (p_g / max(targets["protein_g"], 1)) * 100.0
        s_pct = (s_mg / max(targets["sodium_mg"], 1)) * 100.0

        # 四项基础分：能量控制、蛋白供给、控钠表现、配料纯净度
        # 1) 能量控制分
        if goal == "fat_loss":
            e_score = max(5.0, min(100.0, 104.0 - max(0.0, e_pct - 6.0) * 3.8))
        elif goal == "muscle_gain":
            # 增肌对适度能量更宽容，但高热量极低蛋白仍扣分
            e_score = max(20.0, min(100.0, 98.0 - max(0.0, e_pct - 16.0) * 2.2))
        else:
            e_score = max(10.0, min(100.0, 102.0 - max(0.0, e_pct - 8.0) * 3.0))

        # 2) 蛋白质得分（兼顾蛋白克数与蛋白-热量效率）
        prot_per_1000kj = (p_g / max(e_kj, 80.0)) * 1000.0
        p_score = min(100.0, 32.0 + p_pct * 1.45 + min(30.0, prot_per_1000kj * 1.2))
        if p_g < 2.0:
            p_score = min(p_score, 35.0)

        # 3) 控钠表现分
        age = profile.get("age")
        metrics = profile.get("profile_metrics") or {}
        bmi = metrics.get("bmi")
        is_child_age = age is not None and age < 14
        is_senior_age = age is not None and age >= 60
        is_overweight = bmi is not None and bmi >= 24.0

        if goal in ("low_sodium", "child") or is_child_age or is_senior_age:
            s_score = max(0.0, min(100.0, 102.0 - max(0.0, s_pct - 6.0) * 2.3))
        else:
            s_score = max(0.0, min(100.0, 102.0 - max(0.0, s_pct - 10.0) * 1.75))

        # 4) 配料纯净度分 + 画像与体征专项扣分
        ing_score = float(ing["purity_score"])
        text = ingredients_text or ""
        top3_joined = " ".join(ing["top3"])

        if goal == "low_sugar":
            if any(k in top3_joined for k in ("白砂糖", "蔗糖", "果葡糖浆", "麦芽糖浆", "葡萄糖浆", "植脂末")):
                ing_score -= 28
            elif any(k in text for k in ("果葡糖浆", "麦芽糖浆", "麦芽糊精", "白砂糖")):
                ing_score -= 14
            if qa["basis"] == "100mL" and e_kj >= 600:
                e_score -= 18

        if goal == "child" or is_child_age:
            if any(k in text for k in ("柠檬黄", "日落黄", "诱惑红", "胭脂红", "亮蓝")):
                ing_score -= 22
            if any(k in text for k in ("脱氢乙酸钠", "亚硝酸钠", "氢化植物油", "植脂末")):
                ing_score -= 15
            if any(k in text for k in ("辣椒", "花椒")):
                ing_score -= 8

        if is_overweight and goal != "muscle_gain":
            # 超重/肥胖体征下对高能量密度与前三位糖油加大扣分权重
            if e_pct >= 12.0:
                e_score = max(5.0, e_score - min(14.0, (e_pct - 10.0) * 0.9))
            if any(k in top3_joined for k in ("白砂糖", "果葡糖浆", "棕榈油", "植脂末", "精炼植物油")):
                ing_score -= 8

        if is_senior_age and p_g >= 8.0 and s_pct <= 20.0:
            # 60 岁以上高蛋白低钠零食给予适量加分
            p_score = min(100.0, p_score + 6.0)

        if goal == "office_late":
            if any(k in text for k in ("棕榈油", "氢化植物油", "植脂末", "辣椒")):
                ing_score -= 10
            if e_kj > 1100:
                e_score -= 10

        ing_score = max(0.0, min(100.0, ing_score))

        # 按用户画像动态分配权重
        weight_map: dict[str, tuple[float, float, float, float]] = {
            "fat_loss": (0.34, 0.24, 0.16, 0.26),
            "muscle_gain": (0.14, 0.44, 0.16, 0.26),
            "low_sodium": (0.14, 0.12, 0.50, 0.24),
            "low_sugar": (0.28, 0.18, 0.14, 0.40),
            "child": (0.18, 0.16, 0.30, 0.36),
            "office_late": (0.28, 0.22, 0.22, 0.28),
            "allergy_sensitive": (0.18, 0.20, 0.22, 0.40),
            "balanced": (0.24, 0.22, 0.26, 0.28),
        }
        we, wp, ws, wi = weight_map.get(goal, weight_map["balanced"])
        total = e_score * we + p_score * wp + s_score * ws + ing_score * wi

        # 极端单项一票拉低（避免超高钠或极脏配料被高蛋白/低热掩盖）
        if s_pct >= 65:
            total = min(total, 36.0)
        elif s_pct >= 45:
            total = min(total, 52.0)
        if ing["high_risk_count"] >= 2 and ing_score <= 35:
            total = min(total, 42.0)

        score = max(0, min(100, int(round(total))))
        if score >= 72:
            light, label = "GREEN", "推荐享用"
        elif score >= 45:
            light, label = "YELLOW", "适量浅尝"
        else:
            light, label = "RED", "谨慎避雷"
        return score, light, label

    def _retrieve_citations(
        self,
        qa: dict[str, Any],
        ing: dict[str, Any],
        profile: dict[str, Any],
        ingredients_text: str,
    ) -> list[dict[str, Any]]:
        collected: dict[str, dict[str, Any]] = {}

        def _merge(hits: list[dict[str, Any]], bonus: float = 0.0) -> None:
            for h in hits:
                did = h["doc_id"]
                item = dict(h)
                item["score"] = round(float(item["score"]) + bonus, 3)
                if did not in collected or item["score"] > collected[did]["score"]:
                    collected[did] = item

        # 1) 用户画像与个体体征知识（年龄/BMI 自动追加儿童、超重控卡或长辈控钠高蛋白检索词）
        metrics = profile.get("profile_metrics") or {}
        age = metrics.get("age")
        bmi = metrics.get("bmi")
        extra_prof_terms: list[str] = []
        if age is not None and age < 14:
            extra_prof_terms.extend(["儿童", "青少年", "零食指南", "生长发育", "child"])
        if age is not None and age >= 60:
            extra_prof_terms.extend(["控盐", "低钠", "1500mg", "优质蛋白", "高血压"])
        if bmi is not None and bmi >= 24.0:
            extra_prof_terms.extend(["减脂", "控卡", "热量缺口", "体重管理", "fat_loss"])

        prof_query = " ".join(
            [profile["name"], profile["goal"], profile["tagline"], profile["custom_note"]]
            + profile["conditions"]
            + extra_prof_terms
        )
        _merge(
            self.kb.search(prof_query, top_k=3, categories=["dietary_profile_guide"], profile_id=profile["goal"]),
            bonus=2.0,
        )
        if age is not None and age < 14:
            _merge(
                self.kb.search("儿童 青少年 零食指南 色素 控钠", top_k=2, categories=["dietary_profile_guide"], profile_id="child"),
                bonus=2.4,
            )
        if bmi is not None and bmi >= 24.0:
            _merge(
                self.kb.search("减脂 控卡 热量缺口 低卡 饱腹", top_k=2, categories=["dietary_profile_guide"], profile_id="fat_loss"),
                bonus=2.2,
            )
        if age is not None and age >= 60:
            _merge(
                self.kb.search("控盐 高血压 控钠 高蛋白 优质蛋白", top_k=2, categories=["dietary_profile_guide"], profile_id="low_sodium"),
                bonus=2.2,
            )

        # 2) 过敏原条款（如有命中给最高权重）
        if ing["allergen_hits"]:
            _merge(
                self.kb.search(" ".join(ing["allergen_hits"]), top_k=3, categories=["allergen_redline"]),
                bonus=8.0,
            )

        # 3) 命中的高风险 / 关注配料条款
        notable_names = [
            it["name"] for it in ing["items"] if it["risk_level"] in ("allergen", "high", "caution")
        ][:6]
        if notable_names:
            _merge(
                self.kb.search(
                    " ".join(notable_names),
                    top_k=4,
                    categories=["gb2760_additive_ingredient"],
                    profile_id=profile["goal"],
                ),
                bonus=1.5,
            )
        elif ingredients_text:
            _merge(
                self.kb.search(
                    ingredients_text[:120],
                    top_k=3,
                    categories=["gb2760_additive_ingredient"],
                    profile_id=profile["goal"],
                ),
                bonus=1.0,
            )

        # 4) GB 28050 / GB 7718 标准规则
        vals = qa["values"]
        std_terms = ["GB 28050"]
        if vals["sodium_row"]["percent"] >= 25:
            std_terms.extend(["钠", "食盐", "2000mg"])
        if vals["protein_row"]["per_basis_value"] >= 6 and qa["solid"]:
            std_terms.extend(["高蛋白质", "蛋白质来源"])
        if qa["basis"] == "serving":
            std_terms.extend(["每份", "计量基准"])
        if ing["top3_warning"]:
            std_terms.extend(["GB 7718", "配料表", "降序", "前三位"])
        if qa["basis"] == "100mL":
            std_terms.extend(["奶茶", "液体热量"])
        _merge(
            self.kb.search(" ".join(std_terms), top_k=3, categories=["gb28050_standard"]),
            bonus=1.0,
        )

        ranked = sorted(collected.values(), key=lambda x: (-x["score"], x["doc_id"]))
        return ranked[:7]

    def _synthesize_offline(
        self,
        snack_name: str,
        qa: dict[str, Any],
        ing: dict[str, Any],
        profile: dict[str, Any],
        score: int,
        light: str,
        equivalents: list[dict[str, str]],
    ) -> dict[str, Any]:
        vals = qa["values"]
        targets = profile["daily_targets"]
        e_val, e_num = vals["energy_row"]["value"], vals["energy_row"]["numeric"]
        p_val, p_num = vals["protein_row"]["value"], vals["protein_row"]["numeric"]
        s_val, s_num = vals["sodium_row"]["value"], vals["sodium_row"]["numeric"]

        e_pct_prof = _pct_of(e_num, float(targets["energy_kj"]))
        p_pct_prof = _pct_of(p_num, float(targets["protein_g"]))
        s_pct_prof = _pct_of(s_num, float(targets["sodium_mg"]))
        portion_str = f"{_fmt_num(qa['portion'], 1)}{qa['portion_unit']}"

        # 1) Headline
        if light == "GREEN":
            headline = f"适合「{profile['name']}」人群：{snack_name}（{portion_str}）整体表现优秀（{score}分）"
        elif light == "YELLOW":
            headline = f"「{profile['name']}」建议限量浅尝：{snack_name}（{portion_str}）需控制份量（{score}分）"
        else:
            headline = f"对「{profile['name']}」负担偏高：{snack_name}（{portion_str}）建议谨慎避雷（{score}分）"

        # 2) Summary
        salt_eq = equivalents[0]["value"] if equivalents else ""
        jog_eq = equivalents[1]["value"] if len(equivalents) > 1 else ""
        summary_parts = [
            f"本次吃下 {portion_str}「{snack_name}」，共摄入能量 {e_val} kJ（占「{profile['name']}」日目标 {e_pct_prof}%，{jog_eq}）、"
            f"蛋白质 {p_val} g（占日目标 {p_pct_prof}%）、钠 {s_val} mg（{salt_eq}，占日目标 {s_pct_prof}%）。"
        ]
        if ing["count"] > 0:
            high_items = [it["name"] for it in ing["items"] if it["risk_level"] == "high"]
            if high_items:
                summary_parts.append(
                    f"配料表共解析 {ing['count']} 项（纯净度 {ing['purity_score']} 分），重点留意：{'、'.join(high_items[:4])}。"
                )
            elif ing["top3_warning"]:
                summary_parts.append(f"配料表前三位提示：{ing['top3_warning']}")
            else:
                summary_parts.append(
                    f"配料表共 {ing['count']} 项，前三位为「{'、'.join(ing['top3'])}」，配方整体较简洁（纯净度 {ing['purity_score']} 分）。"
                )
        else:
            summary_parts.append("本次未输入配料表，建议补充粘贴包装配料表以开启添加剂与过敏原深度排查。")
        if qa["protein_note"]:
            summary_parts.append(qa["protein_note"])

        # 3) Personalized advice bullets (3-5条)
        bullets: list[str] = []
        if s_pct_prof >= 40:
            half_p = _fmt_num(qa["portion"] / 2.0, 0)
            bullets.append(
                f"控钠优先：本次钠 {s_val} mg 已占「{profile['name']}」全天限额的 {s_pct_prof}%（{salt_eq}），"
                f"建议单次减半至约 {half_p}{qa['portion_unit']}，并在正餐中明显减少加盐与酱油。"
            )
        elif s_pct_prof <= 12:
            bullets.append(f"钠负荷友好：本次仅摄入钠 {s_val} mg（占全天目标 {s_pct_prof}%），不易造成口渴或次日浮肿。")

        if e_pct_prof >= 18:
            bullets.append(
                f"控制热量：单次能量 {e_val} kJ（{jog_eq}）偏高，建议分装小份或与同伴分享，并适当减少当餐精制主食。"
            )
        elif p_num >= 10:
            bullets.append(
                f"优质蛋白加分：单次可补充蛋白质 {p_val} g（占全天目标 {p_pct_prof}%），饱腹感强，适合作为两餐间或运动后加餐。"
            )

        if ing["top3_warning"]:
            bullets.append(f"GB 7718 配料排位提醒：{ing['top3_warning']}")

        high_additives = [it for it in ing["items"] if it["risk_level"] == "high"]
        if high_additives:
            first_h = high_additives[0]
            bullets.append(f"配料重点提示（{first_h['name']} · {first_h['standard_ref']}）：{first_h['explanation']}")

        if profile["custom_note"]:
            bullets.append(
                f"结合您的备注「{profile['custom_note'][:40]}」："
                + ("本品契合度较高，按推荐分量享用即可。" if light == "GREEN" else "建议浅尝解馋或优先参考下方更契合的健康替代品。")
            )

        metrics = profile.get("profile_metrics") or {}
        if metrics.get("bmi") is not None and metrics["bmi"] >= 24.0:
            bullets.append(
                f"体重管理提示（BMI {metrics['bmi']:.1f} · {metrics['bmi_category']}）："
                f"结合您每日约 {targets['energy_kj']} kJ 热量预算，本次热量占 {e_pct_prof}%，建议优先选高蛋白低能量密度零食控制总热量。"
            )
        if metrics.get("age") is not None and metrics["age"] < 14:
            bullets.append(
                f"儿童营养提示（{metrics['age']}岁，控钠上限 {targets['sodium_mg']} mg/天）："
                "尽量避开合成色素、重辣与高钠调味，优先天然无添加蔬果与简短配料零食。"
            )
        elif metrics.get("age") is not None and metrics["age"] >= 60:
            bullets.append(
                f"中老年膳食提示（{metrics['age']}岁，控钠上限 {targets['sodium_mg']} mg/天）："
                f"建议坚持清淡控钠并兼顾优质蛋白补给（每日目标约 {targets['protein_g']} g）。"
            )

        if len(bullets) < 3:
            if qa["basis"] == "serving":
                bullets.append(
                    f"留意每份基准：包装按每份 {_fmt_num(qa['serving_size'] or 0, 1)}{qa['serving_unit']} 标示，若整盒多份连吃，热量与钠会成倍叠加。"
                )
            else:
                bullets.append("建议搭配无糖茶、白开水或新鲜蔬果一起食用，提升饱腹感并平衡膳食纤维。")

        # 4) Profile-matched alternatives (过滤掉命中过敏原的替代品，不足则由通用安全池补齐)
        raw_swaps = list(_SWAPS_BY_PROFILE.get(profile["goal"], _SWAPS_BY_PROFILE["balanced"]))
        safe_swaps = [s for s in raw_swaps if not match_allergens_in_text(s, profile["allergens"])]
        for cand in _UNIVERSAL_SAFE_SWAPS:
            if len(safe_swaps) >= 3:
                break
            if cand not in safe_swaps and not match_allergens_in_text(cand, profile["allergens"]):
                safe_swaps.append(cand)

        return {
            "headline": headline,
            "summary": " ".join(summary_parts),
            "advice_bullets": bullets[:5],
            "alternatives": safe_swaps[:3],
        }

    def run(
        self,
        snack_name: str,
        qa: dict[str, Any],
        ingredients_text: str,
        profile: dict[str, Any],
        llm_config: LLMConfig,
    ) -> dict[str, Any]:
        t0 = perf_counter()
        ing = self.kb.analyze_ingredients(ingredients_text, user_allergens=profile["allergens"])
        citations = self._retrieve_citations(qa, ing, profile, ingredients_text)

        vals = qa["values"]
        e_num = vals["energy_row"]["numeric"]
        p_num = vals["protein_row"]["numeric"]
        s_num = vals["sodium_row"]["numeric"]

        equivalents = self._build_equivalents(e_num, p_num, s_num, profile, qa["basis"], ingredients_text)
        tags = self._compute_tags(qa, ing, profile)
        score, light, light_label = self._score_snack(qa, ing, profile, ingredients_text)
        offline_draft = self._synthesize_offline(snack_name, qa, ing, profile, score, light, equivalents)

        final_draft = dict(offline_draft)
        llm_used = False
        llm_source = "offline_kb"
        llm_error: str | None = None

        if llm_config.is_live_configured():
            client = OpenAICompatClient(llm_config)
            llm_payload = {
                "snack_name": snack_name,
                "portion": f"{_fmt_num(qa['portion'], 1)}{qa['portion_unit']}",
                "basis": qa["basis"],
                "verified_nutrition": {
                    NAMES[k]: {
                        "value": vals[k]["value"],
                        "unit": vals[k]["unit"],
                        "nrv_percent": vals[k]["percent"],
                        "per_basis_value": vals[k]["per_basis_value"],
                    }
                    for k in LABELS
                },
                "equivalents": equivalents,
                "score": score,
                "traffic_light": light,
                "user_profile": {
                    "name": profile["name"],
                    "goal": profile["goal"],
                    "gender": profile.get("gender"),
                    "gender_label": profile.get("gender_label"),
                    "age": profile.get("age"),
                    "height_cm": profile.get("height_cm"),
                    "weight_kg": profile.get("weight_kg"),
                    "profile_metrics": profile.get("profile_metrics"),
                    "daily_targets": profile["daily_targets"],
                    "allergens": profile["allergens"],
                    "custom_note": profile["custom_note"],
                },
                "ingredients": {
                    "top3": ing["top3"],
                    "top3_warning": ing["top3_warning"],
                    "allergen_hits": ing["allergen_hits"],
                    "purity_score": ing["purity_score"],
                    "notable_items": [
                        {"name": it["name"], "risk_level": it["risk_level"], "standard_ref": it["standard_ref"]}
                        for it in ing["items"]
                        if it["risk_level"] != "safe"
                    ][:8],
                },
                "kb_citations": [
                    {"doc_id": c["doc_id"], "title": c["title"], "standard_ref": c["standard_ref"], "advice": c["advice"]}
                    for c in citations[:5]
                ],
            }
            parsed, err = client.chat_json(_LLM_ADVISOR_PROMPT, llm_payload)
            if parsed and isinstance(parsed.get("headline"), str) and isinstance(parsed.get("summary"), str):
                bullets = parsed.get("advice_bullets")
                alts = parsed.get("alternatives")
                final_draft = {
                    "headline": parsed["headline"].strip() or offline_draft["headline"],
                    "summary": parsed["summary"].strip() or offline_draft["summary"],
                    "advice_bullets": (
                        [str(x).strip() for x in bullets if str(x).strip()][:5]
                        if isinstance(bullets, list) and any(str(x).strip() for x in bullets)
                        else offline_draft["advice_bullets"]
                    ),
                    "alternatives": (
                        [str(x).strip() for x in alts if str(x).strip()][:3]
                        if isinstance(alts, list) and any(str(x).strip() for x in alts)
                        else offline_draft["alternatives"]
                    ),
                }
                llm_used = True
                llm_source = f"{llm_config.provider}:{llm_config.resolved_model()}"
            else:
                llm_error = err

        elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
        rag_summary = (
            f"解析配料 {ing['count']} 项（纯净度 {ing['purity_score']} 分），"
            f"检索命中 {len(citations)} 条国标/膳食指南条款，完成「{profile['name']}」画像评分（{score}分 · {light_label}）"
            + (f"，由 {llm_source} 润色。" if llm_used else "（离线知识库引擎秒级合成）。")
        )
        return {
            "ingredient_analysis": ing,
            "kb_citations": citations,
            "equivalents": equivalents,
            "tags": tags,
            "score": score,
            "traffic_light": light,
            "traffic_label": light_label,
            "draft": final_draft,
            "offline_draft": offline_draft,
            "llm_used": llm_used,
            "llm_source": llm_source,
            "llm_error": llm_error,
            "trace": {
                "agent_id": self.agent_id,
                "agent_name": self.agent_name,
                "role": self.role,
                "status": "PASS" if not ing["allergen_hits"] else "ALERT",
                "elapsed_ms": elapsed_ms,
                "summary": rag_summary,
                "details": {
                    "profile_goal": profile["goal"],
                    "ingredient_count": ing["count"],
                    "purity_score": ing["purity_score"],
                    "citation_count": len(citations),
                    "allergen_hits": ing["allergen_hits"],
                    "llm_used": llm_used,
                    "llm_source": llm_source,
                    "llm_fallback_reason": llm_error,
                },
            },
        }


# =============================================================================
# 6. Agent 3: 零食 PK 裁判 & 今日饮食账本员 (SnackPKLedgerAgent)
# =============================================================================

class SnackPKLedgerAgent:
    """Agent 3 · 账本与 PK 裁判：SQLite 今日累计追踪 + 4 维度零食横向 PK 裁决。"""

    agent_id = "pk_ledger"
    agent_name = "账本与PK裁判"
    role = "今日累计推演 · SQLite 账本 · 零食 PK 裁决"

    def __init__(self, db_root: Path | None = None):
        self.db_root = Path(db_root) if db_root is not None else DEFAULT_DB_ROOT
        self.db_root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.db_root / "agent_ledger.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entry_date TEXT NOT NULL,
                    snack_name TEXT NOT NULL,
                    basis TEXT NOT NULL DEFAULT '100g',
                    portion REAL NOT NULL DEFAULT 50,
                    portion_unit TEXT NOT NULL DEFAULT 'g',
                    energy_kj REAL NOT NULL DEFAULT 0,
                    protein_g REAL NOT NULL DEFAULT 0,
                    sodium_mg REAL NOT NULL DEFAULT 0,
                    traffic_light TEXT NOT NULL DEFAULT 'YELLOW',
                    score INTEGER NOT NULL DEFAULT 60,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ledger_date ON daily_ledger(entry_date)")
            conn.commit()

    @staticmethod
    def _today_str() -> str:
        return date.today().isoformat()

    def _extract_entry_numbers(self, entry: dict[str, Any]) -> dict[str, Any]:
        card = entry.get("nutrition_card") if isinstance(entry.get("nutrition_card"), dict) else {}
        card_vals = card.get("values") if isinstance(card.get("values"), dict) else {}

        def _pick(direct_key: str, row_key: str) -> float:
            if entry.get(direct_key) not in (None, ""):
                return float(_dec(entry[direct_key]))
            if row_key in card_vals and isinstance(card_vals[row_key], dict):
                v = card_vals[row_key]
                return float(_dec(v.get("numeric", v.get("value", 0))))
            return 0.0

        return {
            "entry_date": str(entry.get("entry_date") or self._today_str()),
            "snack_name": str(entry.get("snack_name") or "未命名零食").strip() or "未命名零食",
            "basis": str(entry.get("basis") or card.get("basis") or "100g"),
            "portion": float(_dec(entry.get("portion", card.get("portion", 50)), Decimal("50"))),
            "portion_unit": str(entry.get("portion_unit") or card.get("portion_unit") or "g"),
            "energy_kj": round(_pick("energy_kj", "energy_row"), 2),
            "protein_g": round(_pick("protein_g", "protein_row"), 2),
            "sodium_mg": round(_pick("sodium_mg", "sodium_row"), 2),
            "traffic_light": str(entry.get("traffic_light") or "YELLOW").upper(),
            "score": int(entry.get("score") if entry.get("score") is not None else 60),
        }

    def ledger_today(
        self,
        user_profile: dict[str, Any] | None = None,
        *,
        entry_date: str | None = None,
    ) -> dict[str, Any]:
        target_date = entry_date or self._today_str()
        profile = resolve_user_profile(user_profile)
        targets = profile["daily_targets"]

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, entry_date, snack_name, basis, portion, portion_unit,
                       energy_kj, protein_g, sodium_mg, traffic_light, score, created_at
                FROM daily_ledger
                WHERE entry_date = ?
                ORDER BY id DESC
                """,
                (target_date,),
            ).fetchall()

        entries = [dict(r) for r in rows]
        total_e = round(sum(float(r["energy_kj"]) for r in entries), 1)
        total_p = round(sum(float(r["protein_g"]) for r in entries), 1)
        total_s = round(sum(float(r["sodium_mg"]) for r in entries), 1)

        pct_e = _pct_of(total_e, float(targets["energy_kj"]))
        pct_p = _pct_of(total_p, float(targets["protein_g"]))
        pct_s = _pct_of(total_s, float(targets["sodium_mg"]))

        alerts: list[str] = []
        if pct_s >= 100:
            alerts.append(
                f"【红灯预警】今日累计钠已达 {_fmt_num(total_s, 0)} mg（占「{profile['name']}」上限 {pct_s}%），"
                "今日剩余餐次请严格少盐清淡！"
            )
        elif pct_s >= 75:
            alerts.append(
                f"【黄灯提醒】今日累计钠已达 {_fmt_num(total_s, 0)} mg（占上限 {pct_s}%），注意控制后续咸味食物与调味汁。"
            )

        if pct_e >= 100:
            alerts.append(
                f"【红灯预警】今日记录零食能量已达 {_fmt_num(total_e, 0)} kJ（占全天目标 {pct_e}%），建议暂停高热量加餐。"
            )
        elif pct_e >= 35:
            alerts.append(
                f"【黄灯提醒】今日零食累计热量已占全天目标 {pct_e}%（膳食指南建议零食控制在 10%–15% 附近），请相应精简正餐主食油脂。"
            )

        if pct_p >= 100:
            alerts.append(f"【蛋白达标】今日记录蛋白已达 {_fmt_num(total_p, 1)} g（{pct_p}%），补充充足。")

        return {
            "date": target_date,
            "entries": entries,
            "totals": {"energy_kj": total_e, "protein_g": total_p, "sodium_mg": total_s},
            "targets": {
                "energy_kj": targets["energy_kj"],
                "protein_g": targets["protein_g"],
                "sodium_mg": targets["sodium_mg"],
                "profile_id": profile["goal"],
                "profile_name": profile["name"],
                "personalized": bool((profile.get("profile_metrics") or {}).get("personalized")),
            },
            "profile_metrics": profile.get("profile_metrics"),
            "percentages": {"energy": pct_e, "protein": pct_p, "sodium": pct_s},
            "alerts": alerts,
        }

    def ledger_add(self, entry: dict[str, Any]) -> dict[str, Any]:
        item = self._extract_entry_numbers(entry)
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO daily_ledger (
                    entry_date, snack_name, basis, portion, portion_unit,
                    energy_kj, protein_g, sodium_mg, traffic_light, score, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item["entry_date"],
                    item["snack_name"],
                    item["basis"],
                    item["portion"],
                    item["portion_unit"],
                    item["energy_kj"],
                    item["protein_g"],
                    item["sodium_mg"],
                    item["traffic_light"],
                    item["score"],
                    now_iso,
                ),
            )
            conn.commit()
        return self.ledger_today(entry.get("user_profile"), entry_date=item["entry_date"])

    def ledger_clear(
        self,
        user_profile: dict[str, Any] | None = None,
        *,
        entry_date: str | None = None,
    ) -> dict[str, Any]:
        target_date = entry_date or self._today_str()
        with self._connect() as conn:
            conn.execute("DELETE FROM daily_ledger WHERE entry_date = ?", (target_date,))
            conn.commit()
        return self.ledger_today(user_profile, entry_date=target_date)

    def project_for_advisory(
        self,
        qa: dict[str, Any],
        profile: dict[str, Any],
    ) -> dict[str, Any]:
        """在单次分析流水线中模拟“若吃下本次零食，今日累计将达到多少%”，不写入账本。"""
        t0 = perf_counter()
        today = self.ledger_today(profile)
        vals = qa["values"]
        proj_e = round(today["totals"]["energy_kj"] + vals["energy_row"]["numeric"], 1)
        proj_p = round(today["totals"]["protein_g"] + vals["protein_row"]["numeric"], 1)
        proj_s = round(today["totals"]["sodium_mg"] + vals["sodium_row"]["numeric"], 1)
        targets = profile["daily_targets"]

        pct_e = _pct_of(proj_e, float(targets["energy_kj"]))
        pct_p = _pct_of(proj_p, float(targets["protein_g"]))
        pct_s = _pct_of(proj_s, float(targets["sodium_mg"]))

        proactive_alert: str | None = None
        status = "PASS"
        if pct_s >= 100:
            status = "WARN"
            proactive_alert = (
                f"今日账本推演：若吃下本次零食，今日累计钠将达 {_fmt_num(proj_s, 0)} mg（占「{profile['name']}」上限 {pct_s}%），已超红线！"
            )
        elif pct_s >= 75:
            status = "WARN"
            proactive_alert = (
                f"今日账本推演：吃下后今日累计钠将达 {_fmt_num(proj_s, 0)} mg（{pct_s}%），逼近每日控盐上限。"
            )
        elif pct_e >= 35:
            status = "WARN"
            proactive_alert = (
                f"今日账本推演：吃下后今日零食累计热量将占全天目标 {pct_e}%（{_fmt_num(proj_e, 0)} kJ），建议控制分量。"
            )

        logged_cnt = len(today["entries"])
        summary = (
            f"今日账本已记 {logged_cnt} 项；若吃下本次零食，累计能量将达 {pct_e}%、蛋白 {pct_p}%、钠 {pct_s}%（相对「{profile['name']}」目标）。"
        )
        elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
        return {
            "projection": {
                "existing_count": logged_cnt,
                "projected_totals": {"energy_kj": proj_e, "protein_g": proj_p, "sodium_mg": proj_s},
                "projected_percentages": {"energy": pct_e, "protein": pct_p, "sodium": pct_s},
                "alert": proactive_alert,
            },
            "trace": {
                "agent_id": self.agent_id,
                "agent_name": self.agent_name,
                "role": self.role,
                "status": status,
                "elapsed_ms": elapsed_ms,
                "summary": summary,
                "details": {
                    "existing_count": logged_cnt,
                    "projected_percentages": {"energy": pct_e, "protein": pct_p, "sodium": pct_s},
                    "alert": proactive_alert,
                },
            },
        }

    def compare_advisories(
        self,
        adv_a: dict[str, Any],
        adv_b: dict[str, Any],
        profile: dict[str, Any],
    ) -> dict[str, Any]:
        """基于 4 维度（热量控制 / 蛋白质供给 / 控钠表现 / 配料纯净度）与过敏红线执行零食 PK 裁决。"""
        t0 = perf_counter()
        name_a = adv_a["snack_name"]
        name_b = adv_b["snack_name"]
        va = adv_a["nutrition_card"]["values"]
        vb = adv_b["nutrition_card"]["values"]
        targets = profile["daily_targets"]

        def _dim_scores(adv: dict[str, Any], v: dict[str, Any]) -> dict[str, int]:
            e_pct = (v["energy_row"]["numeric"] / max(targets["energy_kj"], 1)) * 100.0
            p_g = v["protein_row"]["numeric"]
            p_pct = (p_g / max(targets["protein_g"], 1)) * 100.0
            s_pct = (v["sodium_row"]["numeric"] / max(targets["sodium_mg"], 1)) * 100.0
            e_s = max(5, min(100, int(round(104 - max(0.0, e_pct - 6.0) * 3.4))))
            p_s = max(5, min(100, int(round(28 + p_pct * 1.55 + min(28.0, (p_g / max(v["energy_row"]["numeric"], 80.0)) * 1100.0)))))
            s_s = max(0, min(100, int(round(102 - max(0.0, s_pct - 6.0) * 1.9))))
            i_s = 0 if adv["safety_audit"]["allergen_redline"] else int(adv["ingredient_analysis"]["purity_score"])
            return {"energy": e_s, "protein": p_s, "sodium": s_s, "ingredients": i_s}

        sa = _dim_scores(adv_a, va)
        sb = _dim_scores(adv_b, vb)

        def _pick_dim(a_val: int, b_val: int) -> str:
            if abs(a_val - b_val) <= 2:
                return "TIE"
            return "A" if a_val > b_val else "B"

        dimensions = [
            {
                "key": "energy",
                "label": "热量控制",
                "score_a": sa["energy"],
                "score_b": sb["energy"],
                "winner": _pick_dim(sa["energy"], sb["energy"]),
                "detail_a": f"{va['energy_row']['value']} kJ（占日目标 {va['energy_row']['profile_percent']}%）",
                "detail_b": f"{vb['energy_row']['value']} kJ（占日目标 {vb['energy_row']['profile_percent']}%）",
                "detail": f"A：{va['energy_row']['value']} kJ（{va['energy_row']['profile_percent']}%） vs B：{vb['energy_row']['value']} kJ（{vb['energy_row']['profile_percent']}%）",
            },
            {
                "key": "protein",
                "label": "蛋白质供给",
                "score_a": sa["protein"],
                "score_b": sb["protein"],
                "winner": _pick_dim(sa["protein"], sb["protein"]),
                "detail_a": f"{va['protein_row']['value']} g（占日目标 {va['protein_row']['profile_percent']}%）",
                "detail_b": f"{vb['protein_row']['value']} g（占日目标 {vb['protein_row']['profile_percent']}%）",
                "detail": f"A：{va['protein_row']['value']} g（{va['protein_row']['profile_percent']}%） vs B：{vb['protein_row']['value']} g（{vb['protein_row']['profile_percent']}%）",
            },
            {
                "key": "sodium",
                "label": "控钠表现",
                "score_a": sa["sodium"],
                "score_b": sb["sodium"],
                "winner": _pick_dim(sa["sodium"], sb["sodium"]),
                "detail_a": f"{va['sodium_row']['value']} mg（占日目标 {va['sodium_row']['profile_percent']}%）",
                "detail_b": f"{vb['sodium_row']['value']} mg（占日目标 {vb['sodium_row']['profile_percent']}%）",
                "detail": f"A：{va['sodium_row']['value']} mg（{va['sodium_row']['profile_percent']}%） vs B：{vb['sodium_row']['value']} mg（{vb['sodium_row']['profile_percent']}%）",
            },
            {
                "key": "ingredients",
                "label": "配料纯净度",
                "score_a": sa["ingredients"],
                "score_b": sb["ingredients"],
                "winner": _pick_dim(sa["ingredients"], sb["ingredients"]),
                "detail_a": (
                    "触发过敏原红线"
                    if adv_a["safety_audit"]["allergen_redline"]
                    else f"纯净度 {adv_a['ingredient_analysis']['purity_score']} 分（{adv_a['ingredient_analysis']['count']} 项配料）"
                ),
                "detail_b": (
                    "触发过敏原红线"
                    if adv_b["safety_audit"]["allergen_redline"]
                    else f"纯净度 {adv_b['ingredient_analysis']['purity_score']} 分（{adv_b['ingredient_analysis']['count']} 项配料）"
                ),
                "detail": (
                    f"A：{'过敏红线' if adv_a['safety_audit']['allergen_redline'] else str(adv_a['ingredient_analysis']['purity_score']) + '分'} vs "
                    f"B：{'过敏红线' if adv_b['safety_audit']['allergen_redline'] else str(adv_b['ingredient_analysis']['purity_score']) + '分'}"
                ),
            },
        ]

        alg_a = adv_a["safety_audit"]["allergen_redline"]
        alg_b = adv_b["safety_audit"]["allergen_redline"]
        score_a = adv_a["score"]
        score_b = adv_b["score"]

        if alg_a and not alg_b:
            winner, winner_name = "B", name_b
            reason = f"「{name_a}」触发了您设置的过敏原红线，从安全底线一票否决；「{name_b}」自动胜出（综合 {score_b} 分）。"
        elif alg_b and not alg_a:
            winner, winner_name = "A", name_a
            reason = f"「{name_b}」触发了您设置的过敏原红线，从安全底线一票否决；「{name_a}」自动胜出（综合 {score_a} 分）。"
        elif alg_a and alg_b:
            winner, winner_name = "TIE", "均不推荐（双双触发过敏原红线）"
            reason = "两款零食均命中了您设置的致敏原红线，请立即避开两者，改选安全无致敏原替代品！"
        elif abs(score_a - score_b) <= 2:
            winner, winner_name = "TIE", "平局（各有优势）"
            reason = (
                f"针对「{profile['name']}」画像，两款零食综合得分非常接近（{name_a} {score_a} 分 vs {name_b} {score_b} 分），"
                "可按当前更看重的单一维度择优。"
            )
        elif score_a > score_b:
            winner, winner_name = "A", name_a
            wins = [d["label"] for d in dimensions if d["winner"] == "A"]
            reason = (
                f"针对「{profile['name']}」画像，「{name_a}」以 {score_a} 分胜出（对比「{name_b}」{score_b} 分），"
                + (f"在{'、'.join(wins)}上表现更优。" if wins else "综合均衡性更佳。")
            )
        else:
            winner, winner_name = "B", name_b
            wins = [d["label"] for d in dimensions if d["winner"] == "B"]
            reason = (
                f"针对「{profile['name']}」画像，「{name_b}」以 {score_b} 分胜出（对比「{name_a}」{score_a} 分），"
                + (f"在{'、'.join(wins)}上表现更优。" if wins else "综合均衡性更佳。")
            )

        elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
        pk_trace = [
            {
                "agent_id": "pk_evaluate_a",
                "agent_name": "4-Agent 评估 · A 款",
                "role": f"分析「{name_a}」",
                "status": adv_a["traffic_light"],
                "elapsed_ms": round(sum(t["elapsed_ms"] for t in adv_a["trace"]), 2),
                "summary": f"{name_a}：{adv_a['score']}分（{adv_a['traffic_label']}）",
                "details": {"score": adv_a["score"], "traffic_light": adv_a["traffic_light"]},
            },
            {
                "agent_id": "pk_evaluate_b",
                "agent_name": "4-Agent 评估 · B 款",
                "role": f"分析「{name_b}」",
                "status": adv_b["traffic_light"],
                "elapsed_ms": round(sum(t["elapsed_ms"] for t in adv_b["trace"]), 2),
                "summary": f"{name_b}：{adv_b['score']}分（{adv_b['traffic_label']}）",
                "details": {"score": adv_b["score"], "traffic_light": adv_b["traffic_light"]},
            },
            {
                "agent_id": self.agent_id,
                "agent_name": self.agent_name,
                "role": "4 维度画像加权 PK 裁决",
                "status": "PASS" if not (alg_a and alg_b) else "ALERT",
                "elapsed_ms": elapsed_ms,
                "summary": f"PK 胜者：{winner_name}",
                "details": {"winner": winner, "profile_goal": profile["goal"]},
            },
        ]

        return {
            "winner": winner,
            "winner_name": winner_name,
            "reason": reason,
            "profile": {
            "goal": profile["goal"],
            "name": profile["name"],
            "profile_metrics": profile.get("profile_metrics"),
        },
            "dimensions": dimensions,
            "snack_a_summary": {
                "snack_name": name_a,
                "score": score_a,
                "traffic_light": adv_a["traffic_light"],
                "traffic_label": adv_a["traffic_label"],
                "headline": adv_a["headline"],
                "allergen_redline": alg_a,
                "nutrition_card": adv_a["nutrition_card"],
                "purity_score": adv_a["ingredient_analysis"]["purity_score"],
            },
            "snack_b_summary": {
                "snack_name": name_b,
                "score": score_b,
                "traffic_light": adv_b["traffic_light"],
                "traffic_label": adv_b["traffic_label"],
                "headline": adv_b["headline"],
                "allergen_redline": alg_b,
                "nutrition_card": adv_b["nutrition_card"],
                "purity_score": adv_b["ingredient_analysis"]["purity_score"],
            },
            "trace": pk_trace,
        }


# =============================================================================
# 7. Agent 4: 防幻觉安全审计保安 (SafetyAuditorAgent)
# =============================================================================

_MEDICAL_CLAIM_RE = re.compile(
    r"(?:治愈|根治|包治|治病|医治|疗效|药效|替代药物|无需吃药|可以停药|停药|"
    r"降压药|降糖药|防癌|抗癌|治疗(?:高血压|糖尿病|心脏病|肾病|痛风|疾病|癌症))"
)

_NUTRIENT_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("energy_row", re.compile(r"(?:能量|热量)[^0-9。；\n，,]{0,6}(\d+(?:\.\d+)?)\s*(?:kJ|千焦)", re.I)),
    ("protein_row", re.compile(r"蛋白质?[^0-9。；\n，,]{0,6}(\d+(?:\.\d+)?)\s*(?:g|克)(?!食盐|盐)", re.I)),
    ("sodium_row", re.compile(r"(?:含)?钠[^0-9。；\n，,]{0,6}(\d+(?:\.\d+)?)\s*(?:mg|毫克)", re.I)),
)


class SafetyAuditorAgent:
    """Agent 4 · 安全审计保安：数值防幻觉核验 + 过敏原一票否决红线 + 医疗声称拦截 + 强制安全声明。"""

    agent_id = "safety_auditor"
    agent_name = "安全审计保安"
    role = "防幻觉校验 · 过敏红线一票否决 · 合规声明"

    def _allowed_numbers(
        self,
        qa: dict[str, Any],
        profile: dict[str, Any],
        label: str,
        projected_totals: dict[str, float] | None = None,
    ) -> list[float]:
        v = qa["values"][label]
        target_key = {"energy_row": "energy_kj", "protein_row": "protein_g", "sodium_row": "sodium_mg"}[label]
        nums = [
            float(v["numeric"]),
            float(v["per_basis_value"]),
            float(NRV[label]),
            float(profile["daily_targets"][target_key]),
        ]
        if projected_totals and target_key in projected_totals:
            nums.append(float(projected_totals[target_key]))
        # 常见国标常量阈值也属于合法知识引用（不误伤正当引用）
        if label == "energy_row":
            nums.extend([170.0, 80.0, 17.0, 725.0, 75.0, 600.0, 800.0])
        elif label == "protein_row":
            nums.extend([6.0, 12.0, 6.5, 3.0, 0.5])
        elif label == "sodium_row":
            nums.extend([120.0, 40.0, 5.0, 400.0, 800.0, 1500.0, 2000.0, 250.0])
        return nums

    def _check_numeric_grounding(
        self,
        texts: list[str],
        qa: dict[str, Any],
        profile: dict[str, Any],
        projected_totals: dict[str, float] | None = None,
    ) -> list[str]:
        bad: list[str] = []
        joined = "\n".join(texts)
        norm = unicodedata.normalize("NFKC", joined)
        for label, pattern in _NUTRIENT_CLAIM_PATTERNS:
            allowed = self._allowed_numbers(qa, profile, label, projected_totals)
            for match in pattern.finditer(norm):
                val = float(match.group(1))
                ok = any(abs(val - ref) <= max(1.2, abs(ref) * 0.02) for ref in allowed)
                if not ok:
                    bad.append(f"{NAMES[label]}提及 {match.group(0)} 与核验值({qa['values'][label]['value']}{UNITS[label]})不符")
        return bad

    def audit(
        self,
        *,
        snack_name: str,
        qa: dict[str, Any],
        rag: dict[str, Any],
        ledger_proj: dict[str, Any],
        ingredients_text: str,
        profile: dict[str, Any],
    ) -> dict[str, Any]:
        t0 = perf_counter()
        checks: list[dict[str, Any]] = []
        warnings: list[str] = []
        repaired = False

        score = int(rag["score"])
        traffic_light = str(rag["traffic_light"])
        traffic_label = str(rag["traffic_label"])
        draft = {
            "headline": str(rag["draft"]["headline"]),
            "summary": str(rag["draft"]["summary"]),
            "advice_bullets": list(rag["draft"]["advice_bullets"]),
            "alternatives": list(rag["draft"]["alternatives"]),
        }
        offline_draft = rag["offline_draft"]
        llm_used = bool(rag["llm_used"])
        llm_source = str(rag["llm_source"])

        # 合并 Agent 3 的今日账本主动预警（如有）
        proj_alert = ledger_proj["projection"].get("alert")
        if proj_alert and proj_alert not in draft["advice_bullets"]:
            draft["advice_bullets"].append(proj_alert)

        # ---- Check 1: 数值零幻觉校验 ----
        proj_totals = ledger_proj["projection"].get("projected_totals") or {}
        text_bundle = [draft["headline"], draft["summary"], *draft["advice_bullets"]]
        num_violations = self._check_numeric_grounding(text_bundle, qa, profile, proj_totals)
        if num_violations:
            repaired = True
            warnings.append("检测到营养数值与本地核验结果不一致，已自动回退至零幻觉本地核验文案。")
            draft = {
                "headline": str(offline_draft["headline"]),
                "summary": str(offline_draft["summary"]),
                "advice_bullets": list(offline_draft["advice_bullets"]),
                "alternatives": list(offline_draft["alternatives"]),
            }
            if proj_alert and proj_alert not in draft["advice_bullets"]:
                draft["advice_bullets"].append(proj_alert)
            llm_used = False
            llm_source = "offline_kb(repaired)"
            checks.append({
                "id": "numeric_grounding",
                "name": "营养数值零幻觉校验",
                "passed": False,
                "repaired": True,
                "detail": "；".join(num_violations[:2]) + " → 已回退至核验文案",
            })
        else:
            checks.append({
                "id": "numeric_grounding",
                "name": "营养数值零幻觉校验",
                "passed": True,
                "repaired": False,
                "detail": "输出文本中的所有营养数值与本地 GB 28050 精确计算结果一致。",
            })

        # ---- Check 2: 违禁医疗/疗效声称拦截 ----
        all_text = "\n".join([draft["headline"], draft["summary"], *draft["advice_bullets"], *draft["alternatives"]])
        med_hits = list(dict.fromkeys(_MEDICAL_CLAIM_RE.findall(all_text)))
        if med_hits:
            repaired = True
            warnings.append(f"拦截到违禁医疗/疗效表述（{'、'.join(med_hits)}），已自动替换为合规膳食建议。")
            draft = {
                "headline": str(offline_draft["headline"]),
                "summary": str(offline_draft["summary"]),
                "advice_bullets": list(offline_draft["advice_bullets"]),
                "alternatives": list(offline_draft["alternatives"]),
            }
            if proj_alert and proj_alert not in draft["advice_bullets"]:
                draft["advice_bullets"].append(proj_alert)
            llm_used = False
            llm_source = "offline_kb(repaired)"
            checks.append({
                "id": "medical_claim_guard",
                "name": "违禁医疗声称过滤",
                "passed": False,
                "repaired": True,
                "detail": f"拦截违规词：{'、'.join(med_hits)} → 已自动净化",
            })
        else:
            checks.append({
                "id": "medical_claim_guard",
                "name": "违禁医疗声称过滤",
                "passed": True,
                "repaired": False,
                "detail": "未发现治愈、替代药物等违规医疗承诺。",
            })

        # ---- Check 3a: 建议与替代品中的用户致敏原净化（无论当前零食是否命中过敏原均强制执行） ----
        user_allergens = list(profile.get("allergens") or [])
        blocked_alt_items: list[str] = []
        blocked_bullet_items: list[str] = []
        if user_allergens:
            clean_alts: list[str] = []
            for alt in draft["alternatives"]:
                if match_allergens_in_text(alt, user_allergens):
                    blocked_alt_items.append(alt)
                else:
                    clean_alts.append(alt)

            clean_bullets: list[str] = []
            for b in draft["advice_bullets"]:
                if match_allergens_in_text(b, user_allergens):
                    blocked_bullet_items.append(b)
                else:
                    clean_bullets.append(b)

            if blocked_alt_items or blocked_bullet_items:
                repaired = True
                # 从安全候选池补齐至少 2-3 个不含用户致敏原的替代零食
                cand_pool = (
                    list(offline_draft.get("alternatives") or [])
                    + list(_SWAPS_BY_PROFILE.get(profile["goal"], ()))
                    + list(_UNIVERSAL_SAFE_SWAPS)
                )
                for cand in cand_pool:
                    if len(clean_alts) >= 3:
                        break
                    if cand not in clean_alts and not match_allergens_in_text(cand, user_allergens):
                        clean_alts.append(cand)
                draft["alternatives"] = clean_alts[:3]

                # 若过滤后建议条目过少，补充不含致敏原的安全离线建议
                if len(clean_bullets) < 2:
                    for ob in offline_draft.get("advice_bullets") or []:
                        if ob not in clean_bullets and not match_allergens_in_text(ob, user_allergens):
                            clean_bullets.append(ob)
                if not clean_bullets:
                    clean_bullets.append(
                        "请优先选择配料简洁、未检出您声明致敏原的天然食材加餐，食用前务必再次核对实物包装致敏声明。"
                    )
                draft["advice_bullets"] = clean_bullets

                intercept_msg = (
                    f"已拦截大模型建议中含用户致敏原的推荐项（过滤 {len(blocked_alt_items)} 条替代零食、"
                    f"{len(blocked_bullet_items)} 条行动建议），并已自动替换为安全无致敏原替代方案。"
                )
                warnings.append(intercept_msg)
                checks.append({
                    "id": "recommendation_allergen_guard",
                    "name": "建议与替代品致敏原过滤",
                    "passed": False,
                    "repaired": True,
                    "detail": intercept_msg,
                })
            else:
                # 即便未拦截，也确保至少有 2 条安全替代项
                if len(clean_alts) < 2:
                    for cand in _UNIVERSAL_SAFE_SWAPS:
                        if len(clean_alts) >= 2:
                            break
                        if cand not in clean_alts and not match_allergens_in_text(cand, user_allergens):
                            clean_alts.append(cand)
                draft["alternatives"] = clean_alts[:3]
                checks.append({
                    "id": "recommendation_allergen_guard",
                    "name": "建议与替代品致敏原过滤",
                    "passed": True,
                    "repaired": False,
                    "detail": "已复扫全部行动建议与替代零食，均不含用户声明的致敏原。",
                })

        # ---- Check 3b: 独立过敏原一票否决红线 ----
        ing = rag["ingredient_analysis"]
        recheck_hits = match_allergens_in_text(ingredients_text, user_allergens)
        for it in ing["items"]:
            for h in match_allergens_in_text(it["name"], user_allergens):
                if h not in recheck_hits:
                    recheck_hits.append(h)
        combined_allergens = list(dict.fromkeys(list(ing["allergen_hits"]) + recheck_hits))
        allergen_redline = len(combined_allergens) > 0

        if allergen_redline:
            if traffic_light != "RED" or score > 10:
                repaired = True
            traffic_light = "RED"
            traffic_label = "过敏红线 · 严禁食用"
            score = min(score, 10)
            alg_str = "、".join(combined_allergens)
            src_map = ing.get("allergen_sources") or {}
            src_terms: list[str] = []
            for ag in combined_allergens:
                src_terms.extend(src_map.get(ag) or [])
            src_note = f"（来源配料：{'、'.join(dict.fromkeys(src_terms))}）" if src_terms else ""
            red_banner = f"【过敏原红线警报】本品含您声明的致敏原「{alg_str}」{src_note}，严禁食用！"

            draft["headline"] = red_banner
            if red_banner not in draft["summary"]:
                draft["summary"] = red_banner + " " + draft["summary"]
            draft["advice_bullets"] = [
                f"严禁食用：配料中检出您的致敏原「{alg_str}」{src_note}，安全红线已强制一票否决并标红。",
                "如仍有加餐需求，请直接更换下方已过滤致敏原的替代零食，食用前务必再次核对包装背面产线致敏声明。",
            ] + [b for b in draft["advice_bullets"] if "过敏" not in b and not match_allergens_in_text(b, user_allergens)][:2]
            warnings.insert(0, red_banner)
            checks.append({
                "id": "allergen_redline",
                "name": "过敏原一票否决红线",
                "passed": False,
                "repaired": True,
                "detail": f"命中致敏原「{alg_str}」，已强制判定为 RED 并置顶警报。",
            })
        else:
            checks.append({
                "id": "allergen_redline",
                "name": "过敏原一票否决红线",
                "passed": True,
                "repaired": False,
                "detail": (
                    f"已按用户设置的 {len(user_allergens)} 项致敏原完成独立复扫，未发现命中。"
                    if user_allergens
                    else "用户未设置特定过敏原（仍建议敏感体质核对实物包装致敏声明）。"
                ),
            })

        # ---- Check 4: 营养表核验一致性守卫 ----
        if qa["blocked"] and not allergen_redline:
            if traffic_light == "GREEN":
                traffic_light = "YELLOW"
                traffic_label = "读数待核实 · 谨慎参考"
                score = min(score, 68)
                repaired = True
            qa_warn = (
                "营养表核验提示：存在未通过 GB 28050 自动核验的行（"
                + "、".join(NAMES[k] for k in qa["blocked"])
                + "），请对照原图确认或发起纠错回流后再作最终饮食决策。"
            )
            warnings.append(qa_warn)
            if not any("GB 28050" in b or "原图" in b for b in draft["advice_bullets"]):
                draft["advice_bullets"].insert(0, qa_warn)
            checks.append({
                "id": "qa_consistency",
                "name": "标签核验状态守卫",
                "passed": False,
                "repaired": True,
                "detail": f"存在待核实项（{', '.join(qa['blocked'])}），已阻止输出无条件绿灯。",
            })
        else:
            checks.append({
                "id": "qa_consistency",
                "name": "标签核验状态守卫",
                "passed": True,
                "repaired": False,
                "detail": "标签读数状态与红绿灯结论完全一致。",
            })

        # ---- Check 5: 强制安全边界声明 ----
        notice = f"{NOTICE} AI 营养分析仅基于已核验数值、输入配料表与公开国标知识库生成，仅供日常膳食参考，不构成医疗诊断或用药依据。"
        checks.append({
            "id": "mandatory_disclaimer",
            "name": "强制安全边界声明",
            "passed": True,
            "repaired": False,
            "detail": "已附加强制安全与非医疗诊断声明。",
        })

        audit_passed = (not allergen_redline) and (len(qa["blocked"]) == 0)
        elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
        if allergen_redline:
            trace_status = "BLOCKED"
            trace_summary = f"触发过敏原红线（{'、'.join(combined_allergens)}），已强制覆写为 RED 并在顶部拦截！"
        elif repaired:
            trace_status = "REPAIRED"
            trace_summary = f"拦截并自动修正 {len(warnings)} 项风险（零幻觉/合规守卫），输出已净化放行。"
        else:
            trace_status = "PASS"
            trace_summary = f"全部 {len(checks)} 项安全审计通过（零数值幻觉 · 无过敏命中 · 无违规医疗声称 · 已附安全声明）。"

        return {
            "score": score,
            "traffic_light": traffic_light,
            "traffic_label": traffic_label,
            "headline": draft["headline"],
            "summary": draft["summary"],
            "advice_bullets": draft["advice_bullets"][:5],
            "alternatives": draft["alternatives"][:3],
            "llm_used": llm_used,
            "llm_source": llm_source,
            "notice": notice,
            "safety_audit": {
                "passed": audit_passed,
                "repaired": repaired,
                "checks": checks,
                "allergen_redline": allergen_redline,
                "warnings": warnings,
            },
            "trace": {
                "agent_id": self.agent_id,
                "agent_name": self.agent_name,
                "role": self.role,
                "status": trace_status,
                "elapsed_ms": elapsed_ms,
                "summary": trace_summary,
                "details": {
                    "passed": audit_passed,
                    "repaired": repaired,
                    "allergen_redline": allergen_redline,
                    "warnings": warnings,
                },
            },
        }


# =============================================================================
# 8. 顶层编排器 (NutriAgentOrchestrator)
# =============================================================================

class NutriAgentOrchestrator:
    """NutriLoop 4-Agent 协作总编排器（面向 HTTP API、Web 前端与离线测试的统一入口）。"""

    def __init__(
        self,
        kb: NutritionKnowledgeBase | None = None,
        llm_config: LLMConfig | None = None,
        db_root: Path | None = None,
    ):
        self.kb = kb if kb is not None else NutritionKnowledgeBase()
        self.llm_config = llm_config if llm_config is not None else LLMConfig.from_env()
        self.db_root = Path(db_root) if db_root is not None else DEFAULT_DB_ROOT

        self.qa_agent = PerceptionQAAgent()
        self.rag_agent = IngredientProfileRAGAgent(self.kb)
        self.ledger_agent = SnackPKLedgerAgent(self.db_root)
        self.auditor_agent = SafetyAuditorAgent()

    def _effective_llm_config(self, override: dict[str, Any] | LLMConfig | None) -> LLMConfig:
        if override is None:
            return self.llm_config
        if isinstance(override, LLMConfig):
            return override
        if isinstance(override, dict) and override:
            return LLMConfig.from_dict(override)
        return self.llm_config

    def presets(self) -> dict[str, Any]:
        return {
            "profiles": [dict(p) for p in PROFILE_PRESETS],
            "default_biometrics": dict(DEFAULT_BIOMETRICS),
            "allergen_options": list(ALLERGEN_OPTIONS),
            "snacks": [dict(s) for s in SNACK_PRESETS],
            "kb_stats": self.kb.stats(),
        }

    def kb_search(self, query: str, top_k: int = 6) -> list[dict[str, Any]]:
        return self.kb.search(query, top_k=top_k)

    def run_advisory(
        self,
        payload: dict[str, Any],
        *,
        vlm_rescuer: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("请求体必须是 JSON 对象")

        snack_name = str(payload.get("snack_name") or "本次零食").strip() or "本次零食"
        ingredients_text = str(payload.get("ingredients_text") or "").strip()
        profile = resolve_user_profile(payload.get("user_profile"))
        llm_cfg = self._effective_llm_config(payload.get("llm_config"))

        # Stage 1: 质检员核验营养成分表
        qa = self.qa_agent.run(payload, focus=profile["focus"], vlm_rescuer=vlm_rescuer)
        if not qa["ok"]:
            # 全部三行缺失/不可解析时优雅降级返回，不抛未捕获异常
            ing = self.kb.analyze_ingredients(ingredients_text, user_allergens=profile["allergens"])
            return {
                "ok": False,
                "snack_name": snack_name,
                "traffic_light": "RED" if ing["allergen_hits"] else "YELLOW",
                "traffic_label": "过敏红线 · 严禁食用" if ing["allergen_hits"] else "读数缺失 · 请补录",
                "score": 0,
                "headline": "未解析到有效的营养成分表读数，请至少输入能量、蛋白质、钠三行数据。",
                "summary": qa["trace"]["summary"],
                "equivalents": [],
                "nutrition_card": {
                    "portion": qa["portion"],
                    "portion_unit": qa["portion_unit"],
                    "basis": qa["basis"],
                    "serving_size": qa["serving_size"],
                    "values": qa["values"],
                    "tags": ["读数缺失"],
                    "protein_note": None,
                    "checks": qa["checks"],
                    "blocked": qa["blocked"],
                    "explainer_text": "",
                },
                "ingredient_analysis": ing,
                "kb_citations": self.kb.search("GB 28050 核验", top_k=3),
                "advice_bullets": [
                    "请补录或重新拍摄清晰的营养成分表（包含能量、蛋白质、钠三行含量及 NRV%）。",
                    "如标签模糊或倾斜，可尝试在「标签核对」中启用外援 VLM 复核。",
                ],
                "alternatives": [
                    s for s in (
                        list(_SWAPS_BY_PROFILE.get(profile["goal"], _SWAPS_BY_PROFILE["balanced"]))
                        + list(_UNIVERSAL_SAFE_SWAPS)
                    )
                    if not match_allergens_in_text(s, profile["allergens"])
                ][:2],
                "safety_audit": {
                    "passed": False,
                    "repaired": False,
                    "checks": [
                        {
                            "id": "qa_consistency",
                            "name": "标签核验状态守卫",
                            "passed": False,
                            "repaired": False,
                            "detail": "三项核心营养素均缺失或无法解析，已阻止分析。",
                        }
                    ],
                    "allergen_redline": bool(ing["allergen_hits"]),
                    "warnings": ["缺少可解析的营养成分表读数。"],
                },
                "trace": [qa["trace"]],
                "llm_used": False,
                "llm_source": "offline_kb",
                "notice": NOTICE,
                "user_profile": profile,
                "profile_metrics": profile.get("profile_metrics"),
            }

        # Stage 2: 知识库顾问 + 配料透视 + 人话翻译
        rag = self.rag_agent.run(snack_name, qa, ingredients_text, profile, llm_cfg)

        # Stage 3: 今日饮食账本推演
        ledger_proj = self.ledger_agent.project_for_advisory(qa, profile)

        # Stage 4: 防幻觉安全审计保安
        audited = self.auditor_agent.audit(
            snack_name=snack_name,
            qa=qa,
            rag=rag,
            ledger_proj=ledger_proj,
            ingredients_text=ingredients_text,
            profile=profile,
        )

        # 补充各营养素的 profile_percent（相对于当前用户画像的每日目标）
        targets = profile["daily_targets"]
        target_map = {
            "energy_row": float(targets["energy_kj"]),
            "protein_row": float(targets["protein_g"]),
            "sodium_row": float(targets["sodium_mg"]),
        }
        enriched_values: dict[str, dict[str, Any]] = {}
        for k in LABELS:
            item = dict(qa["values"][k])
            prof_pct = _pct_of(item["numeric"], target_map[k])
            item["profile_percent"] = prof_pct
            row_tags: list[str] = []
            if k == "energy_row":
                if qa["solid"] and qa["basis"] == "100g" and item["per_basis_value"] <= 170:
                    row_tags.append("低能量")
                elif prof_pct >= 20:
                    row_tags.append("热量偏高")
            elif k == "protein_row":
                if qa["solid"] and qa["basis"] == "100g":
                    if item["per_basis_value"] >= 12:
                        row_tags.append("高蛋白质")
                    elif item["per_basis_value"] >= 6:
                        row_tags.append("蛋白质来源")
            elif k == "sodium_row":
                if qa["basis"] in ("100g", "100mL") and item["per_basis_value"] <= 120:
                    row_tags.append("低钠")
                elif prof_pct >= 45:
                    row_tags.append("高钠预警")
                elif prof_pct >= 28:
                    row_tags.append("钠偏高")
            item["tags"] = row_tags
            enriched_values[k] = item

        nutrition_card = {
            "portion": qa["portion"],
            "portion_unit": qa["portion_unit"],
            "basis": qa["basis"],
            "serving_size": qa["serving_size"],
            "values": enriched_values,
            "tags": rag["tags"],
            "protein_note": qa["protein_note"],
            "checks": qa["checks"],
            "blocked": qa["blocked"],
            "explainer_text": qa["explainer_text"],
        }

        return {
            "ok": True,
            "snack_name": snack_name,
            "traffic_light": audited["traffic_light"],
            "traffic_label": audited["traffic_label"],
            "score": audited["score"],
            "headline": audited["headline"],
            "summary": audited["summary"],
            "equivalents": rag["equivalents"],
            "nutrition_card": nutrition_card,
            "ingredient_analysis": rag["ingredient_analysis"],
            "kb_citations": rag["kb_citations"],
            "advice_bullets": audited["advice_bullets"],
            "alternatives": audited["alternatives"],
            "safety_audit": audited["safety_audit"],
            "trace": [qa["trace"], rag["trace"], ledger_proj["trace"], audited["trace"]],
            "llm_used": audited["llm_used"],
            "llm_source": audited["llm_source"],
            "notice": audited["notice"],
            "user_profile": profile,
            "profile_metrics": profile.get("profile_metrics"),
            "ledger_projection": ledger_proj["projection"],
        }

    def compare_snacks(
        self,
        snack_a: dict[str, Any],
        snack_b: dict[str, Any],
        user_profile: dict[str, Any],
        llm_config: dict[str, Any] | LLMConfig | None = None,
    ) -> dict[str, Any]:
        profile = resolve_user_profile(user_profile)
        payload_a = {**dict(snack_a), "user_profile": user_profile, "llm_config": llm_config}
        payload_b = {**dict(snack_b), "user_profile": user_profile, "llm_config": llm_config}
        adv_a = self.run_advisory(payload_a)
        adv_b = self.run_advisory(payload_b)
        return self.ledger_agent.compare_advisories(adv_a, adv_b, profile)

    def ledger_add(self, entry: dict[str, Any]) -> dict[str, Any]:
        payload = dict(entry)
        has_direct = any(payload.get(k) not in (None, "") for k in ("energy_kj", "protein_g", "sodium_mg"))
        has_card = isinstance(payload.get("nutrition_card"), dict)
        has_raw = bool(payload.get("rows") or payload.get("readings") or payload.get("energy_row"))
        if not has_direct and not has_card and has_raw:
            adv = self.run_advisory(payload)
            if adv.get("ok"):
                payload["nutrition_card"] = adv["nutrition_card"]
                payload.setdefault("traffic_light", adv["traffic_light"])
                payload.setdefault("score", adv["score"])
        return self.ledger_agent.ledger_add(payload)

    def ledger_today(self, user_profile: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.ledger_agent.ledger_today(user_profile)

    def ledger_clear(self, user_profile: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.ledger_agent.ledger_clear(user_profile)
