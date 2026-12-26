"""读数、份量、解读和云端边界。仅使用内存中的合成输入，不发起网络请求。"""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
import json
import time

import pytest

from core.nrv_validator import LABELS, validate
from core.nutrition_explainer import explain

THRESHOLDS = {"det": .7, "rec": .8}


def rows(energy="能量 840 千焦 10%", protein="蛋白质 6.0 克 10%", sodium="钠 680 mg, 34%"):
    return [dict(row_label=k, text=t, det_conf=.92, rec_conf=.87)
            for k, t in zip(LABELS, (energy, protein, sodium))]


def check(items, basis="100g", use_delta=True):
    return validate(items, basis, THRESHOLDS, use_delta)


def sodium(text, **more):
    items = rows(sodium=text)
    items[2].update(more)
    return check(items)["sodium_row"]


@pytest.fixture(autouse=True)
def no_provider(monkeypatch):
    monkeypatch.delenv("NUTRILOOP_CLOUD_PROVIDER", raising=False)


def test_boundary_zero_and_rounding():
    assert sodium("钠 680mg 32%")["status"] == "GREEN"
    assert sodium("钠 680mg 31%")["codes"] == ["delta"]
    assert sodium("680 mg + 32%")["status"] == "GREEN"
    assert sodium("钠 0 mg 2%")["codes"] == ["zero"]
    assert sodium("钠 10mg 1%")["calculated"] == 1
    assert sodium("钠 30mg 2%")["calculated"] == 2
    assert sodium("钠 ６８０毫克｜３４％")["status"] == "GREEN"
    assert sodium("钠 880mg 34%")["delta"] == 10
    assert sodium("钠 880mg 44%")["status"] == "GREEN"
    assert sodium("钠 880mg 44%", user_verdict="wrong")["codes"] == ["user_error"]
    assert check(rows(sodium="钠 0 mg 8%"), use_delta=False)["sodium_row"]["codes"] == ["zero"]


def test_unit_normalization():
    item = check(rows(energy="能量100 千卡 5%"))["energy_row"]
    assert item["is_converted_from_kcal"] and Decimal(item["value"]) == Decimal("418.4")
    for text in ("能量 840kJ（200千卡） 10%", "能量200 kcal / 840千焦 10%"):
        item = check(rows(energy=text))["energy_row"]
        assert not item["is_converted_from_kcal"] and item["value"] == "840"
    assert check(rows())["protein_row"]["raw_value"] == "6.0"
    assert sodium("钠 0.680 克 34%")["codes"] == ["sodium_g"]
    human = sodium("钠 0.680 g 34%", confirmed=True, rec_conf=None, det_conf=None)
    assert human["status"] == "GREEN" and human["is_converted_from_g"]
    assert Decimal(human["value"]) == 680 and human["unit"] == "mg"
    assert "delta" in sodium("钠 680 g 34%", confirmed=True)["codes"]
    assert "name_mismatch" in sodium("钙 680 mg 34%")["codes"]
    assert "unit_mismatch" in sodium("钠 680 kcal 34%")["codes"]


def test_ambiguous_and_incomplete():
    for text in ("钠 680 mg", "钠 680 34%", "钠 mg 34%", "钠 -680mg 34%",
                 "钠680mg 34% 1360mg 68%", "钠 680mg 340mg 17%", "钠 680 mg 3.4%", "钠 680. mg 34%"):
        assert sodium(text, confirmed=True)["status"] == "RED", text
    r = rows()
    r[2] = deepcopy(r[1])
    result = check(r)
    assert result["protein_row"]["codes"] == ["duplicate"]
    assert result["sodium_row"]["codes"] == ["missing"]
    assert all(v["status"] == "RED" for v in check(rows(), None).values())
    assert sodium("钠 680毫克 34%", det_conf=.7, rec_conf=.8)["status"] == "GREEN"
    assert sodium("钠 680毫克 34%", det_conf=float("nan"), rec_conf=None)["codes"] == ["low_det", "low_rec"]


def test_controlled_gate_and_independent_confirmation():
    readings = rows(sodium="钠 880mg 34%", protein="蛋白质 12g 10%")
    readings[1].update(confirmed=True, text="蛋白质 6g 10%")
    calls = []
    with pytest.raises(ValueError):
        explain(check(readings), "100g", None, 100, cloud=calls.append)
    with pytest.raises(ValueError):
        explain(check(readings, use_delta=False), "100g", None, 100, cloud=calls.append)
    readings[2].update(confirmed=True, text="钠 680mg 34%", label_suspect=True)
    with pytest.raises(ValueError):
        explain(check(readings), "100g", None, 100, cloud=calls.append)
    assert not calls
    readings[2].pop("label_suspect")
    card = explain(check(readings), "100g", None, 50, "钠")
    assert card["source"] == "local" and not card["attempted"]
    assert card["values"]["sodium_row"]["value"] == "340"
    assert card["values"]["sodium_row"]["percent"] == 17
    assert "过敏" in card["notice"] and "疾病" in card["notice"]


def test_bases_and_claims():
    verified = check(rows(protein="蛋白质 12g 20%", sodium="钠 600mg 30%"))
    card = explain(verified, "100g", None, 100, "sodium_row", True)
    assert "高蛋白质" in card["protein_note"]
    assert "高钠" not in str(card) and "30%" in card["text"]
    assert explain(check(rows()), "100g", None, 200, solid=True)["protein_note"].endswith("蛋白质来源的含量门槛。")
    assert not explain(verified, "100g", None, 100, solid=False)["protein_note"]
    for basis, size in (("100mL", None), ("serving", 50)):
        data = check(rows(), basis)
        card = explain(data, basis, size, 25, solid=True, serving_unit="mL")
        assert not card["protein_note"] and card["portion_unit"] == "mL"
        assert card["values"]["sodium_row"]["value"] == ("170" if size is None else "340")
    with pytest.raises(ValueError):
        explain(check(rows(), "serving"), "serving", None, 25)
    for v in (0, float("nan"), -1, float("inf")):
        with pytest.raises(ValueError):
            explain(verified, "100g", None, v)
    with pytest.raises(ValueError):
        explain(verified, "100mL", None, 25)


def test_minimal_cloud_payload_and_strict_guard():
    captured = []
    def provider(payload):
        captured.append(payload)
        return json.dumps({"text": "本次摄入钠340mg，占参考值17%。"})
    verified = check(rows())
    result = explain(verified, "100g", None, 50, "钠", cloud=provider)
    assert result["source"] == "cloud" and not result["fallback"]
    assert set(captured[0]) == {"basis", "portion", "portion_unit", "values", "focus"}
    assert set(captured[0]["values"]["钠"]) == {"unit", "value", "percent"}
    for text in ("钠3 40mg。", "钠341mg，占参考值17%。", "钠340mg，占参考值5%。", "钠3mg，占参考值17%。",
                 "钠340mg。低盐适合高血压患者。", "可放心食用，无过敏风险。", "推荐食用。", "字"*121):
        result = explain(verified, "100g", None, 50, cloud=lambda _: {"text": text})
        assert result["source"] == "local" and result["reason"] == "unsafe_response"
    assert explain(verified, "100g", None, 50, cloud=lambda _: "n/a")["reason"] == "invalid_json"


def test_timeout_and_disconnection(monkeypatch):
    verified = check(rows())
    def broken(payload):
        raise ConnectionError("模拟断网")
    def slow(payload):
        time.sleep(.3)
        return {"text": "钠340mg。"}
    assert explain(verified, "100g", None, 50, cloud=broken)["reason"] == "cloud_error"
    monkeypatch.setattr("core.nutrition_explainer.TIMEOUT", .02)
    card = explain(verified, "100g", None, 50, cloud=slow)
    assert card["source"] == "local" and card["timed_out"] and card["attempted"]
    assert card["values"]["sodium_row"]["percent"] == 17


@pytest.mark.parametrize("samples,expected", [
    (("能量 2124千焦(kJ) 25%", "蛋白质 6.2克（g） 10%", "钠 376毫克(mg) 19%"), ("2124", "6.2", "376")),
    (("能量 2217千焦（kJ）26%", "蛋白质 11.8克(g)20%", "钠 9毫克 (mg) 0%"), ("2217", "11.8", "9")),
    (("能量 840 kJ (千焦) 10%", "蛋白质 6 g（克）10%", "钠 680 mg (毫克) 34%"), ("840", "6", "680")),
])
def test_same_unit_bilingual_labels(samples, expected):
    result = check(rows(*samples))
    for label, text, value in zip(LABELS, samples, expected):
        assert result[label]["status"] == "GREEN"
        assert result[label]["text"] == text
        assert result[label]["value"] == value


def test_conflicting_repetitions_are_not_aliases():
    for text in ("钠 680 毫克(g) 34%", "钠 680 mg (680 mg) 34%", "钠 680 毫克(毫升) 34%"):
        assert sodium(text, confirmed=True)["status"] == "RED"
    assert "sodium_g" in sodium("钠 0.680 克(g) 34%")["codes"]


def test_bilingual_row_names_keep_the_printed_text_and_values():
    texts = ("能量/energy 419千焦(kJ) 5%", "蛋白质 / Protein 6.0克(g) 10%", "钠／SODIUM131毫克(mg) 7%")
    parsed = check(rows(*texts))
    for label, text, value, percent in zip(LABELS, texts, ("419", "6.0", "131"), (5, 10, 7)):
        item = parsed[label]
        assert (item["text"], item["value"], item["percent"], item["status"]) == (text, value, percent, "GREEN")


@pytest.mark.parametrize("other", ["protein", "sodiumX", "sodium -", "sodium 1g", "sodium 2%"])
def test_bilingual_prefix_does_not_hide_conflicts(other):
    assert sodium(f"钠/{other} 131毫克(mg) 7%")["status"] == "RED"
