"""NutriLoop V2.6 食品包装视觉提取器 (`code/core/label_extractor.py`) 单元测试。

覆盖：
  1. `parse_ingredients_from_ocr_lines`（配料表多行拼接、复合括号保留、在营养成分表/保质期/致敏原/生产日期处干净截断）；
  2. `infer_basis_from_ocr_lines`（`100g`、`100mL`、`serving` 及份量提取）；
  3. `extract_label_and_ingredients`：
     - 阿里云通义千问 DashScope (`provider="qwen"` 与 `DASHSCOPE_API_KEY` 环境变量) 模拟提取；
     - 本地 `TrialOCR` 离线提取（无 VLM 配置）；
     - `hybrid` 混合择优（GB 28050 NRV 闭环仲裁：保留通过校验的读数并合并配料表）；
     - VLM 失败自动回退本地 `TrialOCR`；
     - bytes 输入自动经 `core.desensitizer.sanitize` 归正处理；
  4. `test_qwen_connection`（成功、HTTP 401 密钥脱敏、未配置提示）。
"""
from __future__ import annotations

from io import BytesIO
import json
from urllib import error as url_error

from PIL import Image
import pytest

from core.label_extractor import (
    QWEN_DASHSCOPE_BASE_URL,
    clear_working_model_cache,
    extract_label_and_ingredients,
    infer_basis_from_ocr_lines,
    parse_ingredients_from_ocr_lines,
    test_qwen_connection as check_qwen_connection,
)


@pytest.fixture(autouse=True)
def _reset_working_model_cache():
    clear_working_model_cache()
    yield
    clear_working_model_cache()


def _sample_png_bytes(size=(640, 480)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, (250, 250, 250)).save(buf, format="PNG")
    return buf.getvalue()


class _MockHTTPResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self, n: int | None = None):
        return self._raw if n is None else self._raw[:n]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeTrialOCR:
    def __init__(self, rows: list[dict], raw_lines: list[str]):
        self._rows = rows
        self._raw_lines = raw_lines
        self.calls = 0

    def engine(self, img_bgr, use_cls=False):
        blocks = []
        y = 20
        for line in self._raw_lines:
            quad = [[10, y], [300, y], [300, y + 20], [10, y + 20]]
            blocks.append((quad, line, 0.96))
            y += 30
        return blocks, None

    def rectify_and_predict(self, im):
        self.calls += 1
        return im, list(self._rows), {"rectified": False}


# ---------------------------------------------------------------------------
# 1. parse_ingredients_from_ocr_lines & infer_basis_from_ocr_lines
# ---------------------------------------------------------------------------

def test_parse_ingredients_from_ocr_lines_clean_stop_and_brackets():
    lines = [
        "经典香辣面筋零食",
        "配料表：小麦粉、植物油（棕榈油、大豆油）、饮用水、",
        "食用盐、白砂糖、辣椒、谷氨酸钠、特丁基对苯二酚。",
        "致敏物质提示：本产品含有小麦、大豆制品。",
        "营养成分表",
        "项目 每100g NRV%",
        "保质期：180天",
        "贮存条件：阴凉干燥处保存",
    ]
    out = parse_ingredients_from_ocr_lines(lines)
    assert out == "小麦粉、植物油（棕榈油、大豆油）、饮用水、食用盐、白砂糖、辣椒、谷氨酸钠、特丁基对苯二酚"
    assert "保质期" not in out
    assert "致敏" not in out
    assert "营养成分" not in out


def test_parse_ingredients_handles_inline_stop_and_no_header():
    lines = [
        "主要原料: 鸡胸肉, 饮用水, 食用盐, 香辛料 净含量: 100g",
        "生产日期: 见封口",
    ]
    assert parse_ingredients_from_ocr_lines(lines) == "鸡胸肉、饮用水、食用盐、香辛料"
    assert parse_ingredients_from_ocr_lines(["营养成分表", "能量 1500千焦 18%"]) == ""


@pytest.mark.parametrize(
    "lines,expected",
    [
        (["营养成分表", "项目 每100g NRV%"], ("100g", None, "g")),
        (["营养成分表", "每100毫升", "能量 310kJ 4%"], ("100mL", None, "mL")),
        (["营养成分表", "每份(30g) NRV%"], ("serving", 30.0, "g")),
        (["营养成分表", "每瓶（250mL） NRV%"], ("serving", 250.0, "mL")),
        (["营养成分表", "每40克 NRV%"], ("serving", 40.0, "g")),
        ([], ("100g", None, "g")),
    ],
)
def test_infer_basis_from_ocr_lines(lines, expected):
    assert infer_basis_from_ocr_lines(lines) == expected


# ---------------------------------------------------------------------------
# 2. extract_label_and_ingredients: Qwen-VL / Local OCR / Hybrid / Fallback
# ---------------------------------------------------------------------------

def test_extract_label_qwen_dashscope_single_key(monkeypatch):
    captured = {}

    def _fake_urlopen(req, timeout=30):
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _MockHTTPResponse({
            "choices": [{
                "message": {
                    "content": """```json
{
  "snack_name": "植脂末风味奶茶",
  "basis": "100mL",
  "serving_size": null,
  "serving_unit": "mL",
  "solid": false,
  "energy_row": "能量 310千焦 4%",
  "protein_row": "蛋白质 0.8克 1%",
  "sodium_row": "钠 65毫克 3%",
  "ingredients_text": "配料表：饮用水、白砂糖、植脂末（葡萄糖浆、氢化植物油）、速溶红茶粉"
}
```"""
                }
            }]
        })

    monkeypatch.setattr("core.label_extractor.url_request.urlopen", _fake_urlopen)
    res = extract_label_and_ingredients(
        _sample_png_bytes(),
        llm_config={"provider": "qwen", "api_key": "sk-dashscope-demo"},
    )
    assert captured["url"] == f"{QWEN_DASHSCOPE_BASE_URL}/chat/completions"
    assert captured["auth"] == "Bearer sk-dashscope-demo"
    assert captured["body"]["model"] == "qwen-vl-max"
    assert res["ok"] is True
    assert res["source"] == "qwen_vl"
    assert res["snack_name"] == "植脂末风味奶茶"
    assert res["basis"] == "100mL"
    assert res["serving_unit"] == "mL"
    assert res["solid"] is False
    assert res["readings"]["energy_row"] == "能量 310千焦 4%"
    assert res["readings"]["protein_row"] == "蛋白质 0.8克 1%"
    assert res["readings"]["sodium_row"] == "钠 65毫克 3%"
    assert res["ingredients_text"] == "饮用水、白砂糖、植脂末（葡萄糖浆、氢化植物油）、速溶红茶粉"
    assert res["vlm_used"] is True
    assert res["vlm_model"] == "qwen-vl-max"
    assert res["vlm_error"] is None
    assert all(res["checks"][k]["status"] == "GREEN" for k in ("energy_row", "protein_row", "sodium_row"))


def test_extract_label_local_ocr_only_offline(monkeypatch):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("NUTRILOOP_VLM_BASE_URL", raising=False)
    fake_ocr = _FakeTrialOCR(
        rows=[
            {"row_label": "energy_row", "text": "能量 1527千焦 18%", "bbox": [10, 100, 300, 130], "det_conf": None, "rec_conf": 0.96},
            {"row_label": "protein_row", "text": "蛋白质 19.9克 33%", "bbox": [10, 140, 300, 170], "det_conf": None, "rec_conf": 0.95},
            {"row_label": "sodium_row", "text": "钠 461毫克 23%", "bbox": [10, 180, 300, 210], "det_conf": None, "rec_conf": 0.94},
        ],
        raw_lines=[
            "配料：小麦粉、植物油、食用盐",
            "营养成分表",
            "项目 每100g NRV%",
        ],
    )
    res = extract_label_and_ingredients(
        Image.new("RGB", (640, 480), (255, 255, 255)),
        llm_config={"provider": "offline"},
        trial_ocr=fake_ocr,
    )
    assert res["ok"] is True
    assert res["source"] == "local_ocr"
    assert res["vlm_used"] is False
    assert res["basis"] == "100g"
    assert res["ingredients_text"] == "小麦粉、植物油、食用盐"
    assert res["readings"]["sodium_row"] == "钠 461毫克 23%"
    assert len(res["raw_ocr_lines"]) == 3
    assert all(res["checks"][k]["status"] == "GREEN" for k in ("energy_row", "protein_row", "sodium_row"))


def test_extract_label_hybrid_prefers_nrv_valid_row_and_merges_ingredients(monkeypatch):
    # VLM returns broken sodium_row (NRV delta fails) + good ingredients; TrialOCR returns valid sodium_row
    def _fake_urlopen(req, timeout=30):
        return _MockHTTPResponse({
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "snack_name": "海苔脆片",
                        "basis": "100g",
                        "energy_row": "能量 1527千焦 18%",
                        "protein_row": "蛋白质 19.9克 33%",
                        "sodium_row": "钠 9999毫克 23%",  # NRV mismatch!
                        "ingredients_text": "紫菜、植物油、白砂糖、食用盐",
                    })
                }
            }]
        })

    monkeypatch.setattr("core.label_extractor.url_request.urlopen", _fake_urlopen)
    fake_ocr = _FakeTrialOCR(
        rows=[
            {"row_label": "energy_row", "text": "能量 1527千焦 18%", "bbox": [10, 100, 300, 130], "det_conf": 0.9, "rec_conf": 0.96},
            {"row_label": "protein_row", "text": "蛋白质 19.9克 33%", "bbox": [10, 140, 300, 170], "det_conf": 0.9, "rec_conf": 0.95},
            {"row_label": "sodium_row", "text": "钠 461毫克 23%", "bbox": [10, 180, 300, 210], "det_conf": 0.9, "rec_conf": 0.94},
        ],
        raw_lines=["营养成分表", "每100g NRV%"],
    )
    res = extract_label_and_ingredients(
        _sample_png_bytes(),
        llm_config={"provider": "qwen", "api_key": "sk-test"},
        trial_ocr=fake_ocr,
    )
    assert res["ok"] is True
    assert res["source"] == "hybrid"
    assert res["readings"]["sodium_row"] == "钠 461毫克 23%"  # OCR rescued broken VLM row via GB 28050!
    assert res["ingredients_text"] == "紫菜、植物油、白砂糖、食用盐"  # kept VLM ingredients


def test_extract_label_vlm_failure_falls_back_to_local_ocr(monkeypatch):
    def _boom(req, timeout=30):
        raise RuntimeError("connection timeout")

    monkeypatch.setattr("core.label_extractor.url_request.urlopen", _boom)
    fake_ocr = _FakeTrialOCR(
        rows=[
            {"row_label": "energy_row", "text": "能量 1527千焦 18%", "bbox": [10, 100, 300, 130], "det_conf": None, "rec_conf": 0.95},
        ],
        raw_lines=["配料表：燕麦片、葡萄干"],
    )
    res = extract_label_and_ingredients(
        _sample_png_bytes(),
        llm_config={"provider": "qwen", "api_key": "sk-test"},
        trial_ocr=fake_ocr,
    )
    assert res["ok"] is True
    assert res["source"] == "local_ocr"
    assert res["vlm_used"] is False
    assert "timeout" in (res["vlm_error"] or "")
    assert res["ingredients_text"] == "燕麦片、葡萄干"


# ---------------------------------------------------------------------------
# 3. test_qwen_connection
# ---------------------------------------------------------------------------

def test_qwen_connection_success_and_error_redacts_api_key(monkeypatch):
    secret = "sk-super-secret-do-not-leak"

    def _ok_urlopen(req, timeout=15):
        if req.full_url.endswith("/models"):
            return _MockHTTPResponse({"data": [{"id": "qwen-plus"}, {"id": "qwen-vl-max"}]})
        body = json.loads(req.data.decode("utf-8"))
        assert body["max_tokens"] == 16
        assert req.full_url == f"{QWEN_DASHSCOPE_BASE_URL}/chat/completions"
        return _MockHTTPResponse({"choices": [{"message": {"content": "OK"}}]})

    monkeypatch.setattr("core.label_extractor.url_request.urlopen", _ok_urlopen)
    ok_res = check_qwen_connection({"provider": "qwen", "api_key": secret})
    assert ok_res["ok"] is True
    assert ok_res["provider"] == "qwen"
    assert ok_res["model"] == "qwen-plus"
    assert ok_res["vlm_model"] == "qwen-vl-max"
    assert "qwen-vl-max" in ok_res["available_vl_models"]
    assert secret not in json.dumps(ok_res)

    def _err_urlopen(req, timeout=15):
        raise url_error.HTTPError(req.full_url, 401, "Unauthorized", {}, BytesIO(f"Invalid key {secret}".encode()))

    monkeypatch.setattr("core.label_extractor.url_request.urlopen", _err_urlopen)
    err_res = check_qwen_connection({"provider": "qwen", "api_key": secret})
    assert err_res["ok"] is False
    assert "401" in err_res["message"]
    assert secret not in err_res["message"]

    # Missing key -> clean failure without network
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    no_key = check_qwen_connection({"provider": "qwen", "api_key": ""})
    assert no_key["ok"] is False
    assert "API Key" in no_key["message"]


# ---------------------------------------------------------------------------
# 4. V2.7 mode="local_only" and mode="vlm_check"
# ---------------------------------------------------------------------------

def test_extract_local_only_never_calls_vlm_even_when_dashscope_key_set(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-live-should-not-be-called")
    vlm_called = {"count": 0}

    def _forbid_urlopen(*args, **kwargs):
        vlm_called["count"] += 1
        raise AssertionError("VLM must NOT be called in mode='local_only'")

    monkeypatch.setattr("core.label_extractor.url_request.urlopen", _forbid_urlopen)

    # Case A: missing sodium_row (with empty ingredients) -> needs_vlm_check=True ONLY for missing sodium_row
    fake_partial = _FakeTrialOCR(
        rows=[
            {"row_label": "energy_row", "text": "能量 1680千焦 20%", "bbox": [10, 100, 300, 130], "det_conf": None, "rec_conf": 0.96},
            {"row_label": "protein_row", "text": "蛋白质 7.2克 12%", "bbox": [10, 140, 300, 170], "det_conf": None, "rec_conf": 0.95},
        ],
        raw_lines=["营养成分表", "每100g NRV%"],
    )
    res_partial = extract_label_and_ingredients(
        _sample_png_bytes(),
        llm_config={"provider": "qwen", "api_key": "sk-explicit-key"},
        trial_ocr=fake_partial,
        mode="local_only",
    )
    assert vlm_called["count"] == 0
    assert res_partial["ok"] is True
    assert res_partial["source"] == "local_ocr"
    assert res_partial["vlm_used"] is False
    assert res_partial["needs_vlm_check"] is True
    assert any("钠" in r for r in res_partial["vlm_check_reasons"])
    assert not any("配料表" in r for r in res_partial["vlm_check_reasons"])
    assert res_partial["vlm_changes"] == []

    # Case B: all 3 rows GREEN + empty ingredients (optional!) -> needs_vlm_check=False & clean notice
    fake_green_no_ing = _FakeTrialOCR(
        rows=[
            {"row_label": "energy_row", "text": "能量 1680千焦 20%", "bbox": [10, 100, 300, 130], "det_conf": None, "rec_conf": 0.96},
            {"row_label": "protein_row", "text": "蛋白质 7.2克 12%", "bbox": [10, 140, 300, 170], "det_conf": None, "rec_conf": 0.95},
            {"row_label": "sodium_row", "text": "钠 680毫克 34%", "bbox": [10, 180, 300, 210], "det_conf": None, "rec_conf": 0.94},
        ],
        raw_lines=["营养成分表", "每100g NRV%"],
    )
    res_green_no_ing = extract_label_and_ingredients(
        _sample_png_bytes(),
        llm_config={"provider": "qwen", "api_key": "sk-explicit-key"},
        trial_ocr=fake_green_no_ing,
        mode="local_only",
    )
    assert vlm_called["count"] == 0
    assert res_green_no_ing["ingredients_text"] == ""
    assert res_green_no_ing["needs_vlm_check"] is False
    assert res_green_no_ing["vlm_check_reasons"] == []
    assert "配料表为可选项" in res_green_no_ing["notice"]
    assert res_green_no_ing["vlm_changes"] == []

    # Case C: all 3 rows GREEN + ingredients present -> needs_vlm_check=False
    fake_full = _FakeTrialOCR(
        rows=[
            {"row_label": "energy_row", "text": "能量 1680千焦 20%", "bbox": [10, 100, 300, 130], "det_conf": None, "rec_conf": 0.96},
            {"row_label": "protein_row", "text": "蛋白质 7.2克 12%", "bbox": [10, 140, 300, 170], "det_conf": None, "rec_conf": 0.95},
            {"row_label": "sodium_row", "text": "钠 680毫克 34%", "bbox": [10, 180, 300, 210], "det_conf": None, "rec_conf": 0.94},
        ],
        raw_lines=["配料表：小麦粉、植物油、食用盐", "营养成分表", "每100g NRV%"],
    )
    res_full = extract_label_and_ingredients(
        _sample_png_bytes(),
        llm_config={"provider": "qwen", "api_key": "sk-explicit-key"},
        trial_ocr=fake_full,
        mode="local_only",
    )
    assert vlm_called["count"] == 0
    assert res_full["needs_vlm_check"] is False
    assert res_full["vlm_check_reasons"] == []
    assert res_full["vlm_changes"] == []

    # Case D: conflicting nutrition row (even with ingredients present) -> still triggers needs_vlm_check=True
    fake_conflict = _FakeTrialOCR(
        rows=[
            {"row_label": "energy_row", "text": "能量 1680千焦 20%", "bbox": [10, 100, 300, 130], "det_conf": None, "rec_conf": 0.96},
            {"row_label": "protein_row", "text": "蛋白质 7.2克 12%", "bbox": [10, 140, 300, 170], "det_conf": None, "rec_conf": 0.95},
            {"row_label": "sodium_row", "text": "钠 680毫克 99%", "bbox": [10, 180, 300, 210], "det_conf": None, "rec_conf": 0.94},
        ],
        raw_lines=["配料表：小麦粉、植物油、食用盐", "营养成分表", "每100g NRV%"],
    )
    res_conflict = extract_label_and_ingredients(
        _sample_png_bytes(),
        llm_config={"provider": "qwen", "api_key": "sk-explicit-key"},
        trial_ocr=fake_conflict,
        mode="local_only",
    )
    assert vlm_called["count"] == 0
    assert res_conflict["needs_vlm_check"] is True
    assert any("钠" in r for r in res_conflict["vlm_check_reasons"])


def test_extract_vlm_check_upgrades_broken_rows_protects_green_and_handles_unconfigured(monkeypatch):
    # 1. Unconfigured VLM -> ok=False with explicit Chinese message & preserves existing readings
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("NUTRILOOP_VLM_BASE_URL", raising=False)
    unconf = extract_label_and_ingredients(
        _sample_png_bytes(),
        llm_config={"provider": "offline"},
        mode="vlm_check",
        existing_readings={"energy_row": "能量 1680千焦 20%"},
        existing_ingredients="小麦粉、食用盐",
    )
    assert unconf["ok"] is False
    assert "请先配置阿里云通义千问 API Key 或环境变量 DASHSCOPE_API_KEY" in (unconf["vlm_error"] or "")
    assert unconf["readings"]["energy_row"] == "能量 1680千焦 20%"
    assert unconf["ingredients_text"] == "小麦粉、食用盐"
    assert unconf["vlm_changes"] == []

    # 2. Configured VLM: rescues missing sodium_row + adds ingredients, but CANNOT degrade existing GREEN energy_row!
    def _fake_urlopen(req, timeout=30):
        return _MockHTTPResponse({
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "snack_name": "香脆苏打饼干",
                        "basis": "100g",
                        "energy_row": "能量 1680千焦 99%",  # invalid NRV delta -> MUST NOT overwrite existing GREEN!
                        "protein_row": "蛋白质 7.2克 12%",
                        "sodium_row": "钠 680毫克 34%",    # rescues missing row!
                        "ingredients_text": "小麦粉、植物油、白砂糖、食用盐、碳酸氢钠、酵母",
                    })
                }
            }]
        })

    monkeypatch.setattr("core.label_extractor.url_request.urlopen", _fake_urlopen)
    res = extract_label_and_ingredients(
        _sample_png_bytes(),
        llm_config={"provider": "qwen", "api_key": "sk-vlm-check"},
        mode="vlm_check",
        existing_readings={
            "energy_row": "能量 1680千焦 20%",   # GREEN -> protected!
            "protein_row": "蛋白质 7.2克 12%",  # GREEN -> unchanged
            "sodium_row": "",                   # missing -> rescued!
        },
        existing_ingredients="",
    )
    assert res["ok"] is True
    assert res["vlm_used"] is True
    assert res["source"] == "hybrid"  # energy_row kept from local_ocr, sodium_row + ingredients from qwen_vl
    assert res["readings"]["energy_row"] == "能量 1680千焦 20%"
    assert res["readings"]["sodium_row"] == "钠 680毫克 34%"
    assert res["ingredients_text"] == "小麦粉、植物油、白砂糖、食用盐、碳酸氢钠、酵母"
    assert res["needs_vlm_check"] is False
    assert res["vlm_check_reasons"] == []
    assert any("钠行" in c and "钠 680毫克 34%" in c for c in res["vlm_changes"])
    assert any("补全配料表" in c and "6 项" in c for c in res["vlm_changes"])


# ---------------------------------------------------------------------------
# 5. DashScope 404 model_not_found Auto-Discovery, Fallback & Caching
# ---------------------------------------------------------------------------

def test_dashscope_404_auto_discovery_fallback_and_cache(monkeypatch):
    calls: list[tuple[str, str | None]] = []

    def _fake_urlopen(req, timeout=30):
        if req.full_url.endswith("/models"):
            calls.append(("GET /models", None))
            return _MockHTTPResponse({
                "data": [
                    {"id": "qwen-plus"},
                    {"id": "qwen3-vl-plus"},
                    {"id": "qwen-vl-plus"},
                ]
            })
        body = json.loads(req.data.decode("utf-8"))
        model = body["model"]
        calls.append(("POST /chat/completions", model))
        if model == "qwen-vl-max":
            err_body = json.dumps({
                "error": {"message": "Model not exist.", "type": "invalid_request_error", "code": "model_not_found"}
            }).encode("utf-8")
            raise url_error.HTTPError(req.full_url, 404, "Not Found", {}, BytesIO(err_body))
        if model == "qwen3-vl-plus":
            return _MockHTTPResponse({
                "choices": [{
                    "message": {
                        "content": json.dumps({
                            "snack_name": "苏打饼干",
                            "basis": "100g",
                            "energy_row": "能量 1680千焦 20%",
                            "protein_row": "蛋白质 7.2克 12%",
                            "sodium_row": "钠 680毫克 34%",
                            "ingredients_text": "小麦粉、植物油、食用盐",
                        })
                    }
                }]
            })
        raise AssertionError(f"Unexpected model tried: {model}")

    monkeypatch.setattr("core.label_extractor.url_request.urlopen", _fake_urlopen)

    # First call: qwen-vl-max -> 404 -> GET /models -> qwen3-vl-plus succeeds & caches!
    res1 = extract_label_and_ingredients(
        _sample_png_bytes(),
        llm_config={"provider": "qwen", "api_key": "sk-test-404"},
        mode="vlm_check",
    )
    assert res1["ok"] is True
    assert res1["vlm_used"] is True
    assert res1["vlm_model"] == "qwen3-vl-plus"
    assert calls == [
        ("POST /chat/completions", "qwen-vl-max"),
        ("GET /models", None),
        ("POST /chat/completions", "qwen3-vl-plus"),
    ]

    # Second call: immediately uses cached qwen3-vl-plus with ZERO extra 404 roundtrips!
    calls.clear()
    res2 = extract_label_and_ingredients(
        _sample_png_bytes(),
        llm_config={"provider": "qwen", "api_key": "sk-test-404"},
        mode="vlm_check",
    )
    assert res2["ok"] is True
    assert res2["vlm_model"] == "qwen3-vl-plus"
    assert calls == [("POST /chat/completions", "qwen3-vl-plus")]


def test_dashscope_all_404_returns_actionable_chinese_message(monkeypatch):
    def _all_404(req, timeout=30):
        if req.full_url.endswith("/models"):
            raise url_error.HTTPError(req.full_url, 404, "Not Found", {}, BytesIO(b"{}"))
        err_body = json.dumps({
            "error": {"message": "Model not exist.", "type": "invalid_request_error", "code": "model_not_found"}
        }).encode("utf-8")
        raise url_error.HTTPError(req.full_url, 404, "Not Found", {}, BytesIO(err_body))

    monkeypatch.setattr("core.label_extractor.url_request.urlopen", _all_404)
    res = extract_label_and_ingredients(
        _sample_png_bytes(),
        llm_config={"provider": "qwen", "api_key": "sk-all-404"},
        mode="vlm_check",
    )
    assert res["ok"] is False
    assert res["vlm_used"] is False
    msg = res["vlm_error"] or ""
    assert "404" in msg
    assert "阿里云百炼控制台" in msg
    assert "dashscope-intl.aliyuncs.com" in msg
    assert "sk-all-404" not in msg


def test_vlm_cascade_and_multi_agent_404_fallback(monkeypatch):
    from core.multi_agent import LLMConfig, OpenAICompatClient
    from v2.vlm_cascade import VLMRescuer

    # 1) VLMRescuer 404 fallback
    def _vlm_fallback_urlopen(req, timeout=30):
        if req.full_url.endswith("/models"):
            return _MockHTTPResponse({"data": [{"id": "qwen-vl-plus"}]})
        body = json.loads(req.data.decode("utf-8"))
        if body["model"] == "qwen-vl-max":
            err_body = json.dumps({"error": {"code": "model_not_found", "message": "Model not exist."}}).encode()
            raise url_error.HTTPError(req.full_url, 404, "Not Found", {}, BytesIO(err_body))
        return _MockHTTPResponse({
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "energy_row": {"text": "能量 1527千焦 18%", "bbox_norm_1000": [500, 495, 772, 520]},
                    })
                }
            }]
        })

    monkeypatch.setattr("core.label_extractor.url_request.urlopen", _vlm_fallback_urlopen)
    monkeypatch.setattr("v2.vlm_cascade.url_request.urlopen", _vlm_fallback_urlopen)
    rescuer = VLMRescuer(
        backend="openai",
        base_url=QWEN_DASHSCOPE_BASE_URL,
        api_key="sk-rescuer",
        model="qwen-vl-max",
    )
    out = rescuer.rescue(Image.new("RGB", (640, 800), (255, 255, 255)))
    assert out["energy_row"]["text"] == "能量 1527千焦 18%"
    assert rescuer.model == "qwen-vl-plus"

    # 2) OpenAICompatClient text LLM 404 fallback
    def _text_fallback_urlopen(req, timeout=12):
        if req.full_url.endswith("/models"):
            return _MockHTTPResponse({"data": [{"id": "qwen-turbo-latest"}]})
        body = json.loads(req.data.decode("utf-8"))
        if body["model"] == "qwen-plus":
            err_body = json.dumps({"error": {"code": "model_not_found", "message": "Model not exist."}}).encode()
            raise url_error.HTTPError(req.full_url, 404, "Not Found", {}, BytesIO(err_body))
        return _MockHTTPResponse({
            "choices": [{"message": {"content": json.dumps({"headline": "测试通过", "summary": "OK"})}}]
        })

    monkeypatch.setattr("core.label_extractor.url_request.urlopen", _text_fallback_urlopen)
    monkeypatch.setattr("core.multi_agent.urllib_request.urlopen", _text_fallback_urlopen)
    client = OpenAICompatClient(LLMConfig.from_dict({"provider": "qwen", "api_key": "sk-text"}))
    parsed, err = client.chat_json("system", {"hello": "world"})
    assert err is None
    assert parsed == {"headline": "测试通过", "summary": "OK"}
    assert client.config.model == "qwen-turbo-latest"


# ---------------------------------------------------------------------------
# 6. image_size / rectified / display_image_data_url, VLM Review, CloudStudio & Feedback API
# ---------------------------------------------------------------------------

def test_extract_label_returns_image_size_rectified_and_display_url(monkeypatch):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("NUTRILOOP_VLM_BASE_URL", raising=False)
    base_rows = [
        {"row_label": "energy_row", "text": "能量 1527千焦 18%", "bbox": [10, 100, 300, 130], "det_conf": None, "rec_conf": 0.96},
        {"row_label": "protein_row", "text": "蛋白质 19.9克 33%", "bbox": [10, 140, 300, 170], "det_conf": None, "rec_conf": 0.95},
        {"row_label": "sodium_row", "text": "钠 461毫克 23%", "bbox": [10, 180, 300, 210], "det_conf": None, "rec_conf": 0.94},
    ]

    # Case 1: unrectified image -> image_size matches input, rectified=False, display_image_data_url=None
    fake_plain = _FakeTrialOCR(rows=base_rows, raw_lines=["配料表：小麦粉、食用盐", "每100g NRV%"])
    res_plain = extract_label_and_ingredients(
        Image.new("RGB", (640, 480), (255, 255, 255)),
        llm_config={"provider": "offline"},
        trial_ocr=fake_plain,
        mode="local_only",
    )
    assert res_plain["image_size"] == [640, 480]
    assert res_plain["rectified"] is False
    assert res_plain["display_image_data_url"] is None

    # Case 2: rectified image -> updated image_size, rectified=True, valid JPEG data URL
    class _RectifyingTrialOCR(_FakeTrialOCR):
        def rectify_and_predict(self, im):
            self.calls += 1
            rect_im = Image.new("RGB", (480, 640), (240, 248, 240))
            return rect_im, list(self._rows), {"rectified": True, "total_deg": 90.0}

    fake_rect = _RectifyingTrialOCR(rows=base_rows, raw_lines=["配料表：小麦粉、食用盐", "每100g NRV%"])
    res_rect = extract_label_and_ingredients(
        Image.new("RGB", (640, 480), (255, 255, 255)),
        llm_config={"provider": "offline"},
        trial_ocr=fake_rect,
        mode="local_only",
    )
    assert res_rect["image_size"] == [480, 640]
    assert res_rect["rectified"] is True
    assert isinstance(res_rect["display_image_data_url"], str)
    assert res_rect["display_image_data_url"].startswith("data:image/jpeg;base64,")
    import base64
    raw_jpg = base64.b64decode(res_rect["display_image_data_url"].split(",", 1)[1])
    with Image.open(BytesIO(raw_jpg)) as decoded:
        assert decoded.size == (480, 640)


def test_build_vlm_review_classifies_rows_and_infers_error_reasons():
    from core.nrv_validator import validate
    from showcase import server as showcase_srv

    th = {"det": 0.5, "rec": 0.7}
    before_rows = [
        {"row_label": "energy_row", "text": "能量 1527千焦 18%", "det_conf": 0.95, "rec_conf": 0.96},
        # protein_row intentionally omitted -> 漏框
        {"row_label": "sodium_row", "text": "钠 46克 99%", "det_conf": 0.92, "rec_conf": 0.91},
    ]
    after_rows = [
        {"row_label": "energy_row", "text": "能量 1527千焦 18%", "det_conf": 0.95, "rec_conf": 0.96},
        {"row_label": "protein_row", "text": "蛋白质 19.9克 33%", "det_conf": 0.90, "rec_conf": 0.95},
        {"row_label": "sodium_row", "text": "钠 461毫克 23%", "det_conf": 0.92, "rec_conf": 0.95},
    ]
    before_checks = validate(before_rows, "100g", th)
    after_checks = validate(after_rows, "100g", th)
    vlm_raw = {
        "energy_row": "能量 1527千焦 18%",
        "protein_row": "蛋白质 19.9克 33%",
        "sodium_row": "钠 461毫克 23%",
    }

    review = showcase_srv._build_vlm_review(before_rows, after_rows, before_checks, after_checks, vlm_raw)

    assert review["energy_row"]["verdict"] == "correct"
    assert review["energy_row"]["reasons"] == []
    assert review["energy_row"]["suggested_correction"] == ""
    assert review["energy_row"]["nrv_ok"] is True

    assert review["protein_row"]["verdict"] == "wrong"
    assert review["protein_row"]["reasons"] == ["漏框"]
    assert review["protein_row"]["suggested_correction"] == "蛋白质 19.9克 33%"
    assert review["protein_row"]["nrv_ok"] is True

    assert review["sodium_row"]["verdict"] == "wrong"
    assert set(review["sodium_row"]["reasons"]) == {"数字错", "单位错", "百分比错"}
    assert review["sodium_row"]["suggested_correction"] == "钠 461毫克 23%"
    assert review["sodium_row"]["nrv_ok"] is True

    # Isolated error inference checks: 数字错 / 单位错 / 百分比错 individually
    iso_before = [
        {"row_label": "energy_row", "text": "能量 1500千焦 18%", "det_conf": 0.95, "rec_conf": 0.96},
        {"row_label": "protein_row", "text": "蛋白质 19.9毫克 33%", "det_conf": 0.95, "rec_conf": 0.96},
        {"row_label": "sodium_row", "text": "钠 461毫克 88%", "det_conf": 0.95, "rec_conf": 0.96},
    ]
    iso_review = showcase_srv._build_vlm_review(
        iso_before,
        after_rows,
        validate(iso_before, "100g", th),
        after_checks,
        vlm_raw,
    )
    assert iso_review["energy_row"]["reasons"] == ["数字错"]
    assert iso_review["protein_row"]["reasons"] == ["单位错"]
    assert iso_review["sodium_row"]["reasons"] == ["百分比错"]


def test_build_vlm_review_semantic_unit_aliases_no_false_mismatch():
    """回归测试：双语括号单位（千焦(kJ)/克(g)/毫克(mg)）与英文简称（kJ/g/mg）语义一致时零误报。"""
    from core.nrv_validator import validate
    from showcase import server as showcase_srv

    th = {"det": 0.5, "rec": 0.7}
    before_rows = [
        {"row_label": "energy_row", "text": "能量 528千焦(kJ) 6%", "det_conf": 0.96, "rec_conf": 0.98},
        {"row_label": "protein_row", "text": "蛋白质 0克(g) 0%", "det_conf": 0.96, "rec_conf": 0.98},
        {"row_label": "sodium_row", "text": "钠 60毫克(mg) 3%", "det_conf": 0.96, "rec_conf": 0.98},
    ]
    before_checks = validate(before_rows, "100mL", th)
    assert all(before_checks[k]["status"] == "GREEN" for k in ("energy_row", "protein_row", "sodium_row"))

    # Case 1: vlm_raw contains plain string values with concise English units
    vlm_raw_str = {
        "energy_row": "能量 528 kJ 6%",
        "protein_row": "蛋白质 0 g 0%",
        "sodium_row": "钠 60 mg 3%",
    }
    review_str = showcase_srv._build_vlm_review(
        before_rows, before_rows, before_checks, before_checks, vlm_raw_str, basis="100mL"
    )
    for lbl in ("energy_row", "protein_row", "sodium_row"):
        assert review_str[lbl]["verdict"] == "correct", review_str[lbl]
        assert review_str[lbl]["reasons"] == [], review_str[lbl]
        assert review_str[lbl]["suggested_correction"] == "", review_str[lbl]
        assert review_str[lbl]["nrv_ok"] is True

    # Case 2: vlm_raw contains structured dicts from VLMRescuer + TrialOCR rows (det_conf=None)
    trial_rows = [
        {"row_label": "energy_row", "text": "能量 528千焦(kJ) 6%", "det_conf": None, "rec_conf": 0.98},
        {"row_label": "protein_row", "text": "蛋白质 0克(g) 0%", "det_conf": None, "rec_conf": 0.98},
        {"row_label": "sodium_row", "text": "钠 60毫克(mg) 3%", "det_conf": None, "rec_conf": 0.98},
    ]
    trial_checks = validate(trial_rows, "100mL", {"det": 0.0, "rec": 0.7})
    vlm_raw_dict = {
        "energy_row": {"text": "能量 528 kJ 6%", "bbox_norm_1000": [100, 100, 900, 180]},
        "protein_row": {"text": "蛋白质 0.0 g 0%", "bbox_norm_1000": [100, 200, 900, 280]},
        "sodium_row": {"text": "钠 60 mg 3%", "bbox_norm_1000": [100, 300, 900, 380]},
    }
    review_dict = showcase_srv._build_vlm_review(
        trial_rows, trial_rows, trial_checks, trial_checks, vlm_raw_dict, basis="100mL"
    )
    for lbl in ("energy_row", "protein_row", "sodium_row"):
        assert review_dict[lbl]["verdict"] == "correct", review_dict[lbl]
        assert review_dict[lbl]["reasons"] == [], review_dict[lbl]
        assert review_dict[lbl]["suggested_correction"] == "", review_dict[lbl]
        assert review_dict[lbl]["nrv_ok"] is True

    # Case 3: Genuine wrong value where after_rows kept before_rows -> suggests v_txt, never identical b_txt
    bad_rows = [
        {"row_label": "energy_row", "text": "能量 582千焦(kJ) 6%", "det_conf": 0.96, "rec_conf": 0.98},
    ]
    bad_checks = validate(bad_rows, "100mL", th)
    review_fix = showcase_srv._build_vlm_review(
        bad_rows, bad_rows, bad_checks, bad_checks, {"energy_row": {"text": "能量 528 kJ 6%"}}, basis="100mL"
    )
    assert review_fix["energy_row"]["verdict"] == "wrong"
    assert review_fix["energy_row"]["reasons"] == ["数字错"]
    assert review_fix["energy_row"]["suggested_correction"] == "能量 528 kJ 6%"
    assert review_fix["energy_row"]["nrv_ok"] is True


def test_cloudstudio_demo_info_env_and_fallback(monkeypatch):
    from showcase import server as showcase_srv

    monkeypatch.setenv("X_IDE_SPACE_KEY", "cs-space-987654")
    monkeypatch.setenv("X_IDE_SPACE_REGION", "ap-shanghai2")
    monkeypatch.setenv("X_IDE_SPACE_HOST", "cloudstudio.club")
    info_cs = showcase_srv._cloudstudio_demo_info("0.0.0.0", 8788)
    assert info_cs["is_cloudstudio"] is True
    assert info_cs["space_key"] == "cs-space-987654"
    assert info_cs["region"] == "ap-shanghai2"
    assert info_cs["space_host"] == "cloudstudio.club"
    assert info_cs["preview_url"] == "https://cs-space-987654--8788.ap-shanghai2.cloudstudio.club/showcase/"
    assert info_cs["course_url"] == "https://cloudstudio.net/courses/36835559150264320"
    assert info_cs["launch_cmd"] == "bash code/showcase/start_cloudstudio.sh --port 8788"
    assert info_cs["listen_url"] == "http://127.0.0.1:8788/showcase/"

    monkeypatch.delenv("X_IDE_SPACE_KEY", raising=False)
    monkeypatch.delenv("X_IDE_SPACE_REGION", raising=False)
    monkeypatch.delenv("X_IDE_SPACE_HOST", raising=False)
    info_local = showcase_srv._cloudstudio_demo_info("127.0.0.1", 8788)
    assert info_local["is_cloudstudio"] is False
    assert info_local["space_key"] is None
    assert info_local["region"] is None
    assert info_local["space_host"] is None
    assert info_local["preview_url"] is None
    assert info_local["course_url"] == "https://cloudstudio.net/courses/36835559150264320"
    assert info_local["launch_cmd"] == "bash code/showcase/start_cloudstudio.sh --port 8788"
    assert info_local["listen_url"] == "http://127.0.0.1:8788/showcase/"


def test_api_feedback_optional_correction_reviewer_source_and_status(monkeypatch, tmp_path):
    import threading
    from urllib import request as url_req
    from backend import store
    from showcase import server as showcase_srv

    store.init_db(tmp_path)
    monkeypatch.setattr(showcase_srv, "DEMO_ROOT", tmp_path)
    monkeypatch.setenv("X_IDE_SPACE_KEY", "cs-test-key01")
    monkeypatch.setenv("X_IDE_SPACE_REGION", "ap-guangzhou")
    monkeypatch.setenv("X_IDE_SPACE_HOST", "cloudstudio.net")

    srv, port = showcase_srv._bind_server("127.0.0.1", 0, auto_port=False)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    def _req_json(method: str, path: str, payload: dict | None = None, origin: str | None = None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        if origin:
            headers["Origin"] = origin
        req = url_req.Request(f"{base}{path}", data=data, headers=headers, method=method)
        with url_req.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), json.loads(resp.read().decode("utf-8"))

    try:
        # 1) GET /api/status includes live CloudStudio metadata + safe CORS check
        cs_origin = f"https://cs-test-key01--{port}.ap-guangzhou.cloudstudio.net"
        st, hdrs, status_body = _req_json("GET", "/api/status", origin=cs_origin)
        assert st == 200
        assert hdrs.get("Access-Control-Allow-Origin") == cs_origin
        assert status_body["cloudstudio"]["is_cloudstudio"] is True
        assert status_body["cloudstudio"]["preview_url"] == f"{cs_origin}/showcase/"

        _, evil_hdrs, _ = _req_json("GET", "/api/status", origin="https://evil.example.com")
        assert "Access-Control-Allow-Origin" not in evil_hdrs

        # 2) Create prediction snapshot via /api/example
        st, _, pred = _req_json("POST", "/api/example", {"mode": "misread"})
        assert st == 200
        pid = pred["prediction_id"]

        # 3) Human feedback with optional blank correction=None, confirmed=False -> enqueues into ls_tasks
        st, _, fb_human = _req_json("POST", "/api/feedback", {
            "feedback_event_id": "evt-human-blank-1",
            "prediction_id": pid,
            "row_label": "energy_row",
            "user_verdict": "wrong",
            "reasons": ["数字错"],
            "correction": None,
            "confirmed": False,
            "reviewer_source": "human",
        })
        assert st == 200
        assert fb_human["duplicate"] is False
        last_fb = fb_human["prediction"]["feedback"][-1]
        assert last_fb["correction"] is None
        assert last_fb["confirmed"] is False
        assert last_fb["reviewer_source"] == "human"
        assert store.counts(tmp_path)["pending_sync"] == 1

        # 4) VLM feedback with reviewer_source="vlm" -> persists & increments report_count in ls_tasks
        st, _, fb_vlm = _req_json("POST", "/api/feedback", {
            "feedback_event_id": "evt-vlm-check-2",
            "prediction_id": pid,
            "row_label": "sodium_row",
            "user_verdict": "wrong",
            "reasons": ["单位错"],
            "correction": "钠 461毫克 23%",
            "confirmed": True,
            "reviewer_source": "vlm",
        })
        assert st == 200
        assert fb_vlm["duplicate"] is False
        vlm_entry = fb_vlm["prediction"]["feedback"][-1]
        assert vlm_entry["reviewer_source"] == "vlm"
        assert vlm_entry["correction"] == "钠 461毫克 23%"
        assert vlm_entry["confirmed"] is True

        with store.database(tmp_path) as db:
            rows = db.execute("SELECT sync_status, report_count FROM ls_tasks").fetchall()
        assert len(rows) == 1
        assert rows[0]["sync_status"] == "pending_sync"
        assert rows[0]["report_count"] == 2
    finally:
        srv.shutdown()
        srv.server_close()

