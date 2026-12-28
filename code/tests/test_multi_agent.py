"""NutriLoop 知识库与 4-Agent 协作系统离线单元测试（零 GPU、零外网依赖）。"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from core.knowledge_base import (
    ALLERGEN_OPTIONS,
    NutritionKnowledgeBase,
    match_allergens_in_text,
    parse_ingredients,
)
from core.multi_agent import (
    DEFAULT_BIOMETRICS,
    LLMConfig,
    NutriAgentOrchestrator,
    OpenAICompatClient,
    QWEN_DASHSCOPE_BASE_URL,
    SNACK_PRESETS,
    compute_profile_biometrics,
)
from core.nrv_validator import LABELS, validate
from core.nutrition_explainer import NOTICE


@pytest.fixture()
def kb() -> NutritionKnowledgeBase:
    return NutritionKnowledgeBase()


@pytest.fixture()
def orch(tmp_path: Path, kb: NutritionKnowledgeBase) -> NutriAgentOrchestrator:
    return NutriAgentOrchestrator(kb=kb, llm_config=LLMConfig(), db_root=tmp_path)


def _preset(snack_id: str) -> dict:
    return next(dict(s) for s in SNACK_PRESETS if s["id"] == snack_id)


def _preset_to_payload(snack: dict, user_profile: dict | None = None, llm_config: dict | None = None) -> dict:
    return {
        "snack_name": snack["name"],
        "basis": snack["basis"],
        "serving_size": snack["serving_size"],
        "serving_unit": snack["serving_unit"],
        "portion": snack["portion"],
        "solid": snack["solid"],
        "readings": {
            "energy_row": snack["energy_row"],
            "protein_row": snack["protein_row"],
            "sodium_row": snack["sodium_row"],
        },
        "ingredients_text": snack["ingredients_text"],
        "user_profile": user_profile or {"goal": "balanced"},
        "llm_config": llm_config,
    }


# =============================================================================
# 1. 知识库与配料解析测试
# =============================================================================

def test_kb_volume_and_categories(kb: NutritionKnowledgeBase):
    stats = kb.stats()
    assert stats["total_docs"] >= 55
    for cat in (
        "gb28050_standard",
        "gb2760_additive_ingredient",
        "allergen_redline",
        "dietary_profile_guide",
    ):
        assert stats["categories"].get(cat, 0) >= 8


@pytest.mark.parametrize(
    ("query", "expected_keyword"),
    [
        ("脱氢乙酸钠 防腐剂", "脱氢乙酸钠"),
        ("植脂末 氢化植物油 反式脂肪", "植脂末"),
        ("高血压 控盐 钠 1500mg", "控盐"),
        ("GB 28050 高蛋白质 12g", "蛋白质"),
        ("花生 过敏 致敏原", "花生"),
        ("配料表 降序 前三位 GB 7718", "GB 7718"),
    ],
)
def test_kb_hybrid_search_relevance(kb: NutritionKnowledgeBase, query: str, expected_keyword: str):
    hits = kb.search(query, top_k=5)
    assert len(hits) >= 1
    top = hits[0]
    for field in ("doc_id", "title", "category", "standard_ref", "risk_level", "score", "matched_terms", "snippet", "advice"):
        assert field in top
    combined = " ".join([h["title"] + " " + h["snippet"] + " " + h["standard_ref"] for h in hits[:2]])
    assert expected_keyword in combined


def test_parse_ingredients_top3_and_nested_subitems(kb: NutritionKnowledgeBase):
    text = (
        "配料表：饮用水、白砂糖、植脂末（葡萄糖浆、氢化植物油、酪蛋白酸钠）、"
        "食品添加剂（脱氢乙酸钠、柠檬黄）。致敏物质提示：含乳制品。"
    )
    parsed = parse_ingredients(text)
    assert "植脂末" in parsed
    assert "酪蛋白酸钠" in parsed
    assert "脱氢乙酸钠" in parsed
    assert "柠檬黄" in parsed

    analysis = kb.analyze_ingredients(text, user_allergens=["牛奶/乳制品"])
    assert analysis["top3"] == ["饮用水", "白砂糖", "植脂末"]
    assert analysis["top3_warning"] is not None
    assert "牛奶/乳制品" in analysis["allergen_hits"]
    assert analysis["purity_score"] < 40


def test_allergen_matching_precision_no_false_positives():
    # 花生 vs 坚果严格区分
    assert match_allergens_in_text("花生仁、燕麦片", ["花生"]) == ["花生"]
    assert match_allergens_in_text("花生仁、燕麦片", ["坚果"]) == []
    assert match_allergens_in_text("扁桃仁、腰果", ["坚果"]) == ["坚果"]
    assert match_allergens_in_text("扁桃仁、腰果", ["花生"]) == []

    # 玉米淀粉不误报小麦，白砂糖不误报乳糖，乳清蛋白不误报鸡蛋，豌豆蛋白不误报大豆
    assert match_allergens_in_text("玉米淀粉、马铃薯、白砂糖", ["小麦/麸质", "牛奶/乳制品"]) == []
    assert match_allergens_in_text("生牛乳、乳清蛋白粉", ["鸡蛋"]) == []
    assert match_allergens_in_text("大豆分离蛋白", ["鸡蛋"]) == []
    assert match_allergens_in_text("豌豆蛋白、单双甘油脂肪酸酯", ["大豆"]) == []

    # 真实命中 + 用户自定义过敏原
    assert match_allergens_in_text("小麦粉、面筋", ["小麦/麸质"]) == ["小麦/麸质"]
    assert match_allergens_in_text("全蛋液、蛋黄粉", ["鸡蛋"]) == ["鸡蛋"]
    assert match_allergens_in_text("冻干芒果干、白砂糖", ["芒果"]) == ["芒果"]


# =============================================================================
# 2. 预设完整性与 GB 28050 合规校验
# =============================================================================

def test_presets_contract_and_all_snacks_pass_nrv(orch: NutriAgentOrchestrator):
    p = orch.presets()
    assert len(p["profiles"]) == 8
    assert p["allergen_options"] == list(ALLERGEN_OPTIONS)
    assert len(p["snacks"]) == 6
    assert p["kb_stats"]["total_docs"] >= 55

    for snack in p["snacks"]:
        rows = [
            {"row_label": k, "text": snack[k], "confirmed": True}
            for k in LABELS
        ]
        checks = validate(rows, snack["basis"], {"det": 0.5, "rec": 0.7})
        for k in LABELS:
            assert checks[k]["status"] == "GREEN", f"{snack['name']} {k} failed NRV: {checks[k]}"
            assert checks[k]["delta"] == 0

        res = orch.run_advisory(_preset_to_payload(snack))
        assert res["ok"] is True
        assert len(res["trace"]) == 4
        assert NOTICE in res["notice"]


# =============================================================================
# 3. LLMConfig 多后端与密钥安全测试
# =============================================================================

def test_llm_config_never_exposes_api_key(monkeypatch: pytest.MonkeyPatch):
    cfg = LLMConfig.from_dict({
        "provider": "deepseek",
        "api_key": "sk-super-secret-123456",
        "model": "deepseek-chat",
        "vlm_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "vlm_api_key": "sk-vlm-secret-999",
        "vlm_model": "qwen2.5-vl-7b-instruct",
    })
    assert cfg.is_live_configured() is True
    status = cfg.public_status()
    dumped = json.dumps(status, ensure_ascii=False)
    assert "sk-super-secret-123456" not in dumped
    assert "sk-vlm-secret-999" not in dumped
    assert status["has_api_key"] is True
    assert status["has_vlm_api_key"] is True
    assert status["configured"] is True
    assert status["vlm_configured"] is True

    # Ollama 本地小模型无需 api_key 即可启用
    ollama_cfg = LLMConfig.from_dict({"provider": "ollama", "model": "qwen2.5:7b"})
    assert ollama_cfg.is_live_configured() is True
    assert "11434" in ollama_cfg.resolved_base_url()

    # 环境变量缺失密钥时自动回落 offline
    for k in ("NUTRILOOP_LLM_PROVIDER", "NUTRILOOP_CLOUD_PROVIDER", "DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY", "NUTRILOOP_LLM_API_KEY", "NUTRILOOP_LLM_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    env_cfg = LLMConfig.from_env()
    assert env_cfg.provider == "offline"
    assert env_cfg.is_live_configured() is False


def test_llm_network_failure_falls_back_gracefully(orch: NutriAgentOrchestrator):
    snack = _preset("chicken_breast")
    payload = _preset_to_payload(
        snack,
        user_profile={"goal": "fat_loss"},
        llm_config={"provider": "deepseek", "api_key": "sk-test", "model": "deepseek-chat", "timeout_s": 2.0},
    )
    with patch.object(OpenAICompatClient, "chat_json", return_value=(None, "timeout")):
        res = orch.run_advisory(payload)
    assert res["ok"] is True
    assert res["llm_used"] is False
    assert res["llm_source"] == "offline_kb"
    assert res["traffic_light"] == "GREEN"
    assert len(res["trace"]) == 4


# =============================================================================
# 4. 4-Agent 核心分析：画像差异、QA 警告与 VLM 兜底
# =============================================================================

def test_advisory_discriminates_healthy_vs_high_sodium_snack(orch: NutriAgentOrchestrator):
    chicken = orch.run_advisory(_preset_to_payload(_preset("chicken_breast"), {"goal": "muscle_gain"}))
    latiao = orch.run_advisory(_preset_to_payload(_preset("latiao"), {"goal": "low_sodium"}))

    assert chicken["traffic_light"] == "GREEN"
    assert chicken["score"] >= 80
    assert "高蛋白质" in chicken["nutrition_card"]["tags"]
    assert len(chicken["equivalents"]) == 4
    assert any("克食盐" in eq["value"] for eq in chicken["equivalents"])
    assert any("慢跑" in eq["value"] for eq in chicken["equivalents"])
    assert any("鸡蛋" in eq["value"] for eq in chicken["equivalents"])

    assert latiao["traffic_light"] == "RED"
    assert latiao["score"] < 45
    assert latiao["ingredient_analysis"]["top3_warning"] is not None
    assert any(it["name"] == "脱氢乙酸钠" and it["risk_level"] == "high" for it in latiao["ingredient_analysis"]["items"])
    assert len(latiao["kb_citations"]) >= 3
    assert [t["agent_id"] for t in latiao["trace"]] == [
        "perception_qa",
        "ingredient_rag",
        "pk_ledger",
        "safety_auditor",
    ]


def test_advisory_short_keys_and_serving_basis(orch: NutriAgentOrchestrator):
    bar = _preset("nut_choco_bar")
    res = orch.run_advisory({
        "snack_name": bar["name"],
        "basis": "serving",
        "serving_size": 40,
        "serving_unit": "g",
        "portion": 80,  # 吃两份！
        "solid": True,
        "readings": {
            "energy": bar["energy_row"],
            "protein": bar["protein_row"],
            "sodium": bar["sodium_row"],
        },
        "ingredients_text": bar["ingredients_text"],
        "user_profile": {"goal": "balanced"},
    })
    assert res["ok"] is True
    vals = res["nutrition_card"]["values"]
    assert vals["energy_row"]["numeric"] == pytest.approx(1680.0, rel=1e-3)
    assert vals["protein_row"]["numeric"] == pytest.approx(13.2, rel=1e-3)
    assert vals["sodium_row"]["numeric"] == pytest.approx(240.0, rel=1e-3)


def test_qa_nrv_conflict_blocks_green_and_vlm_rescuer_fixes_it(orch: NutriAgentOrchestrator):
    # 故意构造钠行百分比错误（60 mg 理论为 3%，错读为 33%）
    broken_payload = {
        "snack_name": "高蛋白无糖酸奶",
        "basis": "100g",
        "portion": 150,
        "solid": False,
        "rows": [
            {"row_label": "energy_row", "text": "能量 336 kJ 4%", "det_conf": 0.95, "rec_conf": 0.96},
            {"row_label": "protein_row", "text": "蛋白质 9.0 g 15%", "det_conf": 0.95, "rec_conf": 0.96},
            {"row_label": "sodium_row", "text": "钠 60 mg 33%", "det_conf": 0.92, "rec_conf": 0.62},
        ],
        "ingredients_text": "生牛乳、乳清蛋白粉、保加利亚乳杆菌、嗜热链球菌",
        "user_profile": {"goal": "balanced"},
    }
    warn_res = orch.run_advisory(broken_payload)
    assert warn_res["ok"] is True
    assert warn_res["trace"][0]["status"] == "WARN"
    assert warn_res["traffic_light"] != "GREEN"
    assert "sodium_row" in warn_res["nutrition_card"]["blocked"]

    def fake_vlm_rescuer(**kwargs):
        return {
            "predictions": [
                {"row_label": "energy_row", "text": "能量 336 kJ 4%", "det_conf": 0.95, "rec_conf": 0.96},
                {"row_label": "protein_row", "text": "蛋白质 9.0 g 15%", "det_conf": 0.95, "rec_conf": 0.96},
                {"row_label": "sodium_row", "text": "钠 60 mg 3%", "det_conf": 0.95, "rec_conf": 0.95},
            ],
            "rescued_labels": ["sodium_row"],
        }

    rescued_res = orch.run_advisory(broken_payload, vlm_rescuer=fake_vlm_rescuer)
    assert rescued_res["ok"] is True
    assert rescued_res["trace"][0]["status"] == "RESCUED"
    assert rescued_res["nutrition_card"]["blocked"] == []
    assert rescued_res["traffic_light"] == "GREEN"


def test_missing_all_rows_graceful_degradation(orch: NutriAgentOrchestrator):
    res = orch.run_advisory({"snack_name": "空输入", "readings": {}, "ingredients_text": ""})
    assert res["ok"] is False
    assert res["traffic_light"] == "YELLOW"
    assert NOTICE in res["notice"]


# =============================================================================
# 5. Agent 4 安全审计保安：过敏红线、零幻觉校验、违禁医疗声称拦截
# =============================================================================

def test_safety_auditor_allergen_redline_overrides_everything(orch: NutriAgentOrchestrator):
    # 高蛋白无糖酸奶正常情况下是 90+ 分 GREEN，但用户勾选牛奶/乳制品过敏必须强制 RED！
    yogurt = _preset("greek_yogurt")
    normal = orch.run_advisory(_preset_to_payload(yogurt, {"goal": "balanced", "allergens": []}))
    assert normal["traffic_light"] == "GREEN"
    assert normal["safety_audit"]["allergen_redline"] is False

    # 即使活体 LLM 盲目夸赞，也必须被安全审计保安强制覆写为 RED
    fake_llm_reply = {
        "headline": "非常健康，强烈推荐每天喝两杯",
        "summary": "蛋白质丰富，适合所有人放心饮用。",
        "advice_bullets": ["放心喝"],
        "alternatives": ["纯牛奶"],
    }
    payload = _preset_to_payload(
        yogurt,
        user_profile={"goal": "balanced", "allergens": ["牛奶/乳制品"]},
        llm_config={"provider": "deepseek", "api_key": "sk-test", "model": "deepseek-chat"},
    )
    with patch.object(OpenAICompatClient, "chat_json", return_value=(fake_llm_reply, None)):
        blocked = orch.run_advisory(payload)

    assert blocked["traffic_light"] == "RED"
    assert blocked["score"] <= 10
    assert blocked["safety_audit"]["allergen_redline"] is True
    assert blocked["safety_audit"]["passed"] is False
    assert "牛奶/乳制品" in blocked["headline"]
    assert "严禁食用" in blocked["headline"]


def test_safety_auditor_blocks_hallucinated_numbers_and_medical_claims(orch: NutriAgentOrchestrator):
    latiao = _preset("latiao")
    llm_cfg = {"provider": "deepseek", "api_key": "sk-test", "model": "deepseek-chat"}

    # 1) 编造错误钠含量（实际 1488 mg，LLM 谎称钠 25 mg）
    hallucinated_reply = {
        "headline": "这款辣条非常低钠",
        "summary": "本次仅含钠 25 mg，热量很低可以随便吃。",
        "advice_bullets": ["含钠 25 mg 非常清淡"],
        "alternatives": ["原味坚果"],
    }
    with patch.object(OpenAICompatClient, "chat_json", return_value=(hallucinated_reply, None)):
        res_num = orch.run_advisory(_preset_to_payload(latiao, {"goal": "low_sodium"}, llm_cfg))
    assert res_num["safety_audit"]["repaired"] is True
    assert "25 mg" not in res_num["summary"]
    assert res_num["llm_used"] is False
    assert any(c["id"] == "numeric_grounding" and c["repaired"] for c in res_num["safety_audit"]["checks"])

    # 2) 违禁医疗疗效声称
    medical_reply = {
        "headline": "常吃可以治愈高血压",
        "summary": "这款鸡胸肉有显著药效，可以替代药物、直接停药防癌抗癌。",
        "advice_bullets": ["可治疗高血压"],
        "alternatives": ["无糖酸奶"],
    }
    chicken = _preset("chicken_breast")
    with patch.object(OpenAICompatClient, "chat_json", return_value=(medical_reply, None)):
        res_med = orch.run_advisory(_preset_to_payload(chicken, {"goal": "low_sodium"}, llm_cfg))
    assert res_med["safety_audit"]["repaired"] is True
    for forbidden in ("治愈", "替代药物", "停药", "防癌", "治疗高血压"):
        assert forbidden not in res_med["headline"]
        assert forbidden not in res_med["summary"]
    assert any(c["id"] == "medical_claim_guard" and c["repaired"] for c in res_med["safety_audit"]["checks"])


# =============================================================================
# 6. Agent 3：零食 PK 裁判 & SQLite 今日饮食账本
# =============================================================================

def test_snack_pk_normal_and_allergen_veto(orch: NutriAgentOrchestrator):
    latiao = _preset_to_payload(_preset("latiao"))
    chicken = _preset_to_payload(_preset("chicken_breast"))
    pk = orch.compare_snacks(latiao, chicken, {"goal": "fat_loss"})
    assert pk["winner"] == "B"
    assert pk["winner_name"] == "即食低脂鸡胸肉"
    assert [d["key"] for d in pk["dimensions"]] == ["energy", "protein", "sodium", "ingredients"]
    assert len(pk["trace"]) == 3

    # 过敏原一票否决：酸奶 vs 薯片，在乳制品过敏下薯片必须自动胜出！
    yogurt = _preset_to_payload(_preset("greek_yogurt"))
    chips = _preset_to_payload(_preset("potato_chips"))
    pk_alg = orch.compare_snacks(yogurt, chips, {"goal": "balanced", "allergens": ["牛奶/乳制品"]})
    assert pk_alg["winner"] == "B"
    assert pk_alg["snack_a_summary"]["allergen_redline"] is True
    assert pk_alg["snack_b_summary"]["allergen_redline"] is False

    # 双双触发过敏原 → 平局且均不推荐
    milktea = _preset_to_payload(_preset("milk_tea"))
    pk_both = orch.compare_snacks(yogurt, milktea, {"goal": "balanced", "allergens": ["牛奶/乳制品"]})
    assert pk_both["winner"] == "TIE"
    assert "均不推荐" in pk_both["winner_name"]


def test_sqlite_daily_ledger_persistence_alerts_and_clear(tmp_path: Path, kb: NutritionKnowledgeBase):
    orch1 = NutriAgentOrchestrator(kb=kb, llm_config=LLMConfig(), db_root=tmp_path)
    empty = orch1.ledger_today({"goal": "low_sodium"})
    assert empty["entries"] == []
    assert empty["totals"] == {"energy_kj": 0.0, "protein_g": 0.0, "sodium_mg": 0.0}
    assert empty["targets"]["sodium_mg"] == 1500

    # 记入鸡胸肉（380mg 钠）与辣条（1488mg 钠）→ 累计 1868mg，突破控盐 1500mg 上限！
    adv1 = orch1.run_advisory(_preset_to_payload(_preset("chicken_breast"), {"goal": "low_sodium"}))
    after1 = orch1.ledger_add({
        "snack_name": adv1["snack_name"],
        "nutrition_card": adv1["nutrition_card"],
        "traffic_light": adv1["traffic_light"],
        "score": adv1["score"],
        "user_profile": {"goal": "low_sodium"},
    })
    assert len(after1["entries"]) == 1
    assert after1["totals"]["sodium_mg"] == pytest.approx(380.0, rel=1e-2)

    # 模拟在新实例中读取，验证 SQLite 持久化 + 在已有账本时 run_advisory 推演无误报！
    orch2 = NutriAgentOrchestrator(kb=kb, llm_config=LLMConfig(), db_root=tmp_path)
    adv2 = orch2.run_advisory(_preset_to_payload(_preset("latiao"), {"goal": "low_sodium"}))
    assert adv2["ledger_projection"]["existing_count"] == 1
    assert adv2["ledger_projection"]["projected_percentages"]["sodium"] >= 100
    assert adv2["safety_audit"]["repaired"] is False  # 不得因账本推演数字误报幻觉！

    after2 = orch2.ledger_add({
        "snack_name": adv2["snack_name"],
        "energy_kj": 1008,
        "protein_g": 5.04,
        "sodium_mg": 1488,
        "traffic_light": "RED",
        "score": 25,
        "user_profile": {"goal": "low_sodium"},
    })
    assert len(after2["entries"]) == 2
    assert after2["percentages"]["sodium"] >= 100
    assert any("红灯预警" in a and "钠" in a for a in after2["alerts"])

    cleared = orch2.ledger_clear({"goal": "low_sodium"})
    assert cleared["entries"] == []
    assert cleared["totals"]["sodium_mg"] == 0.0

    # 直接传入原始 readings 记账（未预先点击联合分析也能自动精确换算！）
    raw_added = orch2.ledger_add(_preset_to_payload(_preset("chicken_breast"), {"goal": "fat_loss"}))
    assert len(raw_added["entries"]) == 1
    assert raw_added["totals"]["energy_kj"] == pytest.approx(504.0, rel=1e-2)
    assert raw_added["totals"]["protein_g"] == pytest.approx(24.0, rel=1e-2)
    assert raw_added["totals"]["sodium_mg"] == pytest.approx(380.0, rel=1e-2)


def test_undeclared_allergen_ingredient_is_not_flagged_as_redline_chip(orch: NutriAgentOrchestrator):
    # 用户未设置牛奶过敏时，奶茶里的酪蛋白酸钠不应触发过敏原红线或 allergen 红标签
    res = orch.run_advisory(_preset_to_payload(_preset("milk_tea"), {"goal": "balanced", "allergens": []}))
    assert res["safety_audit"]["allergen_redline"] is False
    assert res["ingredient_analysis"]["allergen_hits"] == []
    assert all(it["risk_level"] != "allergen" for it in res["ingredient_analysis"]["items"])


def test_safety_auditor_filters_allergens_from_llm_recommendations_on_redline_and_safe_snacks(
    orch: NutriAgentOrchestrator,
):
    llm_cfg = {"provider": "openai", "base_url": "http://127.0.0.1:8000/v1", "model": "Qwen/Qwen2.5-VL-7B-Instruct"}

    # 场景 A：复现 L40 实测 case2（坚果能量棒 + 花生/坚果过敏），LLM 仍错误推荐原味杏仁/核桃
    nut_bar = _preset("nut_choco_bar")
    leaky_llm_case2 = {
        "headline": "不适合坚果过敏者",
        "summary": "含花生仁和扁桃仁，请注意。",
        "advice_bullets": [
            "选择低糖、低钠的坚果零食，如原味烘烤的杏仁或核桃。",
            "多喝温水并注意查看食品包装背面致敏说明。",
        ],
        "alternatives": ["原味杏仁", "每日核桃仁", "新鲜苹果"],
    }
    with patch.object(OpenAICompatClient, "chat_json", return_value=(leaky_llm_case2, None)):
        res_red = orch.run_advisory(
            _preset_to_payload(nut_bar, {"goal": "allergy_sensitive", "allergens": ["花生", "坚果"]}, llm_cfg)
        )

    assert res_red["traffic_light"] == "RED"
    assert res_red["score"] <= 10
    assert res_red["safety_audit"]["allergen_redline"] is True
    assert res_red["safety_audit"]["repaired"] is True
    assert len(res_red["alternatives"]) >= 2
    for alt in res_red["alternatives"]:
        assert match_allergens_in_text(alt, ["花生", "坚果"]) == [], f"unsafe alternative leaked: {alt}"
    # 除首条系统红线警报外，所有建议均不得推荐含花生/坚果的食物
    for bullet in res_red["advice_bullets"][1:]:
        assert "杏仁" not in bullet and "核桃" not in bullet
        assert match_allergens_in_text(bullet, ["花生", "坚果"]) == [], f"unsafe bullet leaked: {bullet}"
    guard_chk = next(c for c in res_red["safety_audit"]["checks"] if c["id"] == "recommendation_allergen_guard")
    assert guard_chk["repaired"] is True
    assert "已拦截大模型建议中含用户致敏原的推荐项" in guard_chk["detail"]

    # 场景 B：当前零食本身未命中过敏原（辣条不含坚果/奶制品），但用户声明了坚果 + 牛奶/乳制品过敏；
    # LLM 建议吃原味坚果、奶酪、无糖酸奶 → 必须同样被安全审计保安拦截并替换为安全替代项！
    latiao = _preset("latiao")
    leaky_llm_safe_snack = {
        "headline": "辣条高钠建议慎选",
        "summary": "本次钠摄入偏高，建议减少频次。",
        "advice_bullets": [
            "选择低钠零食，如原味坚果、无糖酸奶、奶酪棒等。",
            "每次减半食用以控制钠摄入。",
        ],
        "alternatives": ["原味无盐坚果", "低脂奶酪棒", "无糖希腊酸奶"],
    }
    with patch.object(OpenAICompatClient, "chat_json", return_value=(leaky_llm_safe_snack, None)):
        res_non_hit = orch.run_advisory(
            _preset_to_payload(latiao, {"goal": "low_sodium", "allergens": ["坚果", "牛奶/乳制品"]}, llm_cfg)
        )

    assert res_non_hit["safety_audit"]["allergen_redline"] is False
    assert res_non_hit["safety_audit"]["repaired"] is True
    assert len(res_non_hit["alternatives"]) >= 2
    for alt in res_non_hit["alternatives"]:
        assert match_allergens_in_text(alt, ["坚果", "牛奶/乳制品"]) == [], f"unsafe alternative leaked: {alt}"
    for bullet in res_non_hit["advice_bullets"]:
        assert match_allergens_in_text(bullet, ["坚果", "牛奶/乳制品"]) == [], f"unsafe bullet leaked: {bullet}"
    guard_chk_b = next(c for c in res_non_hit["safety_audit"]["checks"] if c["id"] == "recommendation_allergen_guard")
    assert guard_chk_b["repaired"] is True
    assert "已拦截大模型建议中含用户致敏原的推荐项" in guard_chk_b["detail"]


# =============================================================================
# 7. V2.6：人体体征画像（BMI / BMR / 个性化每日目标）与阿里云通义千问 DashScope 配置
# =============================================================================

def test_presets_core_flags_and_default_biometrics(orch: NutriAgentOrchestrator):
    p = orch.presets()
    assert len(p["profiles"]) == 8
    core_ids = {prof["id"] for prof in p["profiles"] if prof.get("core") is True}
    assert core_ids == {"fat_loss", "muscle_gain", "low_sodium", "low_sugar", "balanced"}
    assert p["default_biometrics"] == {
        "gender": "male",
        "age": 22,
        "height_cm": 172,
        "weight_kg": 65,
    }


def test_compute_profile_biometrics_bmi_bmr_and_targets():
    # 默认 22 岁男性 172cm 65kg 日常均衡：
    # BMI = 65 / 1.72^2 = 22.0（正常）
    # BMR = 10*65 + 6.25*172 - 5*22 + 5 = 1620 kcal
    # TDEE = 1620 * 1.35 * 4.184 = 9150.408 -> 四舍五入到 50 kJ = 9150 kJ
    m_male = compute_profile_biometrics({
        "goal": "balanced",
        "gender": "male",
        "age": 22,
        "height_cm": 172,
        "weight_kg": 65,
    })
    assert m_male["gender"] == "male"
    assert m_male["gender_label"] == "男"
    assert m_male["bmi"] == 22.0
    assert m_male["bmi_category"] == "正常"
    assert m_male["bmr_kcal"] == 1620
    assert m_male["daily_energy_kj"] == 9150
    assert m_male["daily_protein_g"] == 65
    assert m_male["daily_sodium_mg"] == 2000
    assert m_male["personalized"] is True
    assert "BMI 22.0" in m_male["summary"]

    # 女性减脂控卡 + 超重体征：28岁 160cm 68kg (BMI=26.6 超重)
    # BMR = 10*68 + 6.25*160 - 5*28 - 161 = 1379 kcal
    # TDEE * 0.85 = 1379 * 1.35 * 4.184 * 0.85 = 6620.9 -> 6600 kJ
    # Protein = round(68 * 1.2) = 82 g
    m_female = compute_profile_biometrics({
        "goal": "fat_loss",
        "gender": "female",
        "age": 28,
        "height_cm": 160,
        "weight_kg": 68,
    })
    assert m_female["gender_label"] == "女"
    assert m_female["bmi"] == 26.6
    assert m_female["bmi_category"] == "超重"
    assert m_female["bmr_kcal"] == 1379
    assert m_female["daily_energy_kj"] == 6600
    assert m_female["daily_protein_g"] == 82
    assert m_female["daily_sodium_mg"] == 1800

    # 保密性别 + 偏瘦 & 肥胖分类边界检查
    m_thin = compute_profile_biometrics({"gender": "unspecified", "age": 25, "height_cm": 175, "weight_kg": 52})
    assert m_thin["gender_label"] == "保密"
    assert m_thin["bmi"] == 17.0
    assert m_thin["bmi_category"] == "偏瘦"
    assert m_thin["bmr_kcal"] == int(round(10 * 52 + 6.25 * 175 - 5 * 25 - 78))

    m_obese = compute_profile_biometrics({"gender": "male", "age": 35, "height_cm": 170, "weight_kg": 86, "goal": "muscle_gain"})
    assert m_obese["bmi"] == 29.8
    assert m_obese["bmi_category"] == "肥胖"
    assert m_obese["daily_protein_g"] == int(round(86 * 1.6))

    # 无身高体重时平稳回退至预设默认值
    m_default = compute_profile_biometrics({"goal": "low_sodium"})
    assert m_default["bmi"] is None
    assert m_default["bmr_kcal"] is None
    assert m_default["personalized"] is False
    assert m_default["daily_energy_kj"] == 7800
    assert m_default["daily_protein_g"] == 60
    assert m_default["daily_sodium_mg"] == 1500


def test_biometric_age_child_senior_and_overweight_advisory_and_ledger(orch: NutriAgentOrchestrator):
    # 1) 儿童（age < 14）：钠上限自动降至 1400 mg，KB 检索自动纳入儿童/青少年零食指南
    child_profile = {"goal": "balanced", "gender": "male", "age": 10, "height_cm": 140, "weight_kg": 35}
    res_child = orch.run_advisory(_preset_to_payload(_preset("milk_tea"), child_profile))
    assert res_child["profile_metrics"]["daily_sodium_mg"] == 1400
    assert res_child["profile_metrics"]["personalized"] is True
    assert any(c["doc_id"] == "PROF-005" for c in res_child["kb_citations"])

    # 2) 中老年（age >= 60）：钠上限自动降至 1600 mg，账本目标同步生效
    senior_profile = {"goal": "balanced", "gender": "female", "age": 65, "height_cm": 160, "weight_kg": 58}
    res_senior = orch.run_advisory(_preset_to_payload(_preset("chicken_breast"), senior_profile))
    assert res_senior["profile_metrics"]["daily_sodium_mg"] == 1600
    assert any(c["doc_id"] in ("PROF-003", "PROF-009") for c in res_senior["kb_citations"])

    ledger_senior = orch.ledger_today(senior_profile)
    assert ledger_senior["targets"]["sodium_mg"] == 1600
    assert ledger_senior["targets"]["protein_g"] == 58
    assert ledger_senior["targets"]["personalized"] is True

    # 3) 超重体征（BMI >= 24.0）在 balanced 目标下也自动检索控卡减脂指南并压低高油薯片得分
    normal_prof = {"goal": "balanced", "gender": "male", "age": 25, "height_cm": 175, "weight_kg": 65}
    overweight_prof = {"goal": "balanced", "gender": "male", "age": 25, "height_cm": 170, "weight_kg": 80}
    res_norm = orch.run_advisory(_preset_to_payload(_preset("potato_chips"), normal_prof))
    res_over = orch.run_advisory(_preset_to_payload(_preset("potato_chips"), overweight_prof))
    assert res_over["profile_metrics"]["bmi"] >= 24.0
    assert res_over["profile_metrics"]["bmi_category"] == "超重"
    assert any(c["doc_id"] == "PROF-001" for c in res_over["kb_citations"])
    assert res_over["score"] <= res_norm["score"]


def test_qwen_dashscope_single_key_from_dict_and_from_env(monkeypatch: pytest.MonkeyPatch):
    # 1) from_dict：粘贴单把 DashScope Key 同时驱动 Qwen LLM + Qwen-VL
    cfg = LLMConfig.from_dict({"provider": "qwen", "api_key": "sk-dashscope-single-key"})
    assert cfg.provider == "qwen"
    assert cfg.resolved_base_url() == QWEN_DASHSCOPE_BASE_URL
    assert cfg.resolved_model() == "qwen-plus"
    assert cfg.resolved_vlm_base_url() == QWEN_DASHSCOPE_BASE_URL
    assert cfg.resolved_vlm_model() == "qwen-vl-max"
    assert cfg.resolved_vlm_api_key() == "sk-dashscope-single-key"
    assert cfg.is_live_configured() is True
    assert cfg.is_qwen_configured() is True
    assert cfg.is_vlm_configured() is True
    assert OpenAICompatClient(cfg).is_configured() is True

    st = cfg.public_status()
    dumped = json.dumps(st, ensure_ascii=False)
    assert "sk-dashscope-single-key" not in dumped
    assert st["qwen_configured"] is True
    assert st["vlm_configured"] is True
    assert st["vlm_model"] == "qwen-vl-max"
    assert st["default_qwen_base_url"] == QWEN_DASHSCOPE_BASE_URL

    # 2) from_env：仅设置 DASHSCOPE_API_KEY 自动启用 Qwen LLM + Qwen-VL
    for k in (
        "NUTRILOOP_LLM_PROVIDER",
        "NUTRILOOP_CLOUD_PROVIDER",
        "NUTRILOOP_LLM_BASE_URL",
        "NUTRILOOP_LLM_MODEL",
        "NUTRILOOP_CLOUD_MODEL",
        "NUTRILOOP_LLM_API_KEY",
        "NUTRILOOP_VLM_BASE_URL",
        "NUTRILOOP_VLM_API_KEY",
        "NUTRILOOP_VLM_MODEL",
        "DEEPSEEK_API_KEY",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-env-dashscope-999")
    env_cfg = LLMConfig.from_env()
    assert env_cfg.provider == "qwen"
    assert env_cfg.resolved_base_url() == QWEN_DASHSCOPE_BASE_URL
    assert env_cfg.resolved_model() == "qwen-plus"
    assert env_cfg.resolved_vlm_base_url() == QWEN_DASHSCOPE_BASE_URL
    assert env_cfg.resolved_vlm_model() == "qwen-vl-max"
    assert env_cfg.resolved_vlm_api_key() == "sk-env-dashscope-999"
    env_st = env_cfg.public_status()
    assert "sk-env-dashscope-999" not in json.dumps(env_st, ensure_ascii=False)
    assert env_st["qwen_configured"] is True
    assert env_st["vlm_configured"] is True



