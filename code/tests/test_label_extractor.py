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

    # Case A: missing sodium_row + empty ingredients -> needs_vlm_check=True with reasons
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
    assert any("配料表" in r for r in res_partial["vlm_check_reasons"])
    assert res_partial["vlm_changes"] == []

    # Case B: all 3 rows GREEN + ingredients present -> needs_vlm_check=False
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

