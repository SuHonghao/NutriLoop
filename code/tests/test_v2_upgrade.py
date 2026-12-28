"""NutriLoop V2 升级模块（VLM 级联救场 + Lab 4 ONNX 压缩加速）离线单元测试。

全量离线零 GPU、零网络运行，覆盖：
  1. `detect_hard_case`（缺行、重复框、GB 28050 NRV 失配/零值冲突/非法单位、低置信度、行序倒置、严重重叠、异常宽高比）；
  2. `project_norm1000_bbox` 与 `validate_bbox_sanity`（全图/ROI 映射、越界与畸形框过滤）；
  3. `parse_vlm_json_response`（纯 JSON、代码块、think 标签、别名容错）；
  4. `arbitrate_v2_and_vlm`（绝不破坏洁净 V2 行、单行数字错保框改字、缺行/斜拍错框改字改框、拒收 VLM 幻觉）；
  5. `rescue_single_image`（洁净跳过、难例触发、未配置端点优雅报错、网络异常回退、OpenAI 后端模拟）；
  6. `evaluate_vlm_cascade`（`--v2-eval-json` 路径下 `core.metrics.evaluate` 严格端到端提分）；
  7. `export_v2_onnx` 工具链（`letterbox_yolo`、`nms_boxes`、`decode_yolo_onnx`、模拟 ORT `V2OnnxPredictor`、CSV 报告）。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from core.metrics import evaluate
from v2.export_v2_onnx import (
    V2OnnxPredictor,
    decode_yolo_onnx,
    letterbox_yolo,
    nms_boxes,
    summarize_onnx_benchmark,
    write_benchmark_csv,
)
from v2.l40_bench_suite import (
    build_r3_onnx_report,
    evaluate_v2_hard5_rescue,
    run_part_b1_r3_cascade,
    run_part_b3_agent_benchmark,
    write_r3_onnx_csv,
)
from v2.vlm_cascade import (
    VLMRescuer,
    arbitrate_v2_and_vlm,
    compute_table_roi,
    detect_hard_case,
    evaluate_vlm_cascade,
    parse_vlm_json_response,
    project_norm1000_bbox,
    rescue_single_image,
    validate_bbox_sanity,
)


def _clean_preds() -> list[dict]:
    """构造 100% 满足 GB 28050 与几何规范的三行干净预测（参考 P39_1 1280x1706）。"""
    return [
        {
            "row_label": "energy_row",
            "bbox": [642, 845, 988, 888],
            "det_conf": 0.92,
            "text": "能量 1527千焦 18%",
            "rec_conf": 0.97,
        },
        {
            "row_label": "protein_row",
            "bbox": [642, 885, 988, 928],
            "det_conf": 0.91,
            "text": "蛋白质 19.9克 33%",
            "rec_conf": 0.96,
        },
        {
            "row_label": "sodium_row",
            "bbox": [645, 1018, 995, 1064],
            "det_conf": 0.90,
            "text": "钠 461毫克 23%",
            "rec_conf": 0.95,
        },
    ]


class _FakeRescuer:
    def __init__(self, result=None, *, configured: bool = True, error: Exception | None = None, backend="openai", model="mock-vlm"):
        self.result = result if result is not None else {}
        self._configured = configured
        self._error = error
        self.backend = backend
        self.model = model
        self.calls = 0
        self.last_image_size = None

    def is_configured(self) -> bool:
        return self._configured

    def rescue(self, image_pil, *, basis="100g", problem_labels=None):
        self.calls += 1
        self.last_image_size = image_pil.size
        if self._error is not None:
            raise self._error
        return self.result


# ---------------------------------------------------------------------------
# 1. detect_hard_case tests
# ---------------------------------------------------------------------------

def test_detect_hard_case_clean_passes():
    res = detect_hard_case(_clean_preds(), basis="100g")
    assert res["needs_rescue"] is False
    assert res["reasons"] == []
    assert res["problem_labels"] == []
    assert res["geom_anomaly_labels"] == []


@pytest.mark.parametrize("drop_label", ["energy_row", "protein_row", "sodium_row"])
def test_detect_hard_case_missing_row(drop_label):
    preds = [r for r in _clean_preds() if r["row_label"] != drop_label]
    res = detect_hard_case(preds, basis="100g")
    assert res["needs_rescue"] is True
    assert drop_label in res["problem_labels"]
    assert any(r.startswith(f"missing:{drop_label}") for r in res["reasons"])


def test_detect_hard_case_nrv_failures():
    # (1) abs(delta) > 1 (e.g. P43_2 protein_row digit error: 8.5g -> 3.5g while printed 14%)
    preds = _clean_preds()
    preds[1]["text"] = "蛋白质 3.5克 14%"
    res = detect_hard_case(preds, basis="100g")
    assert res["needs_rescue"] is True
    assert "protein_row" in res["problem_labels"]
    assert any("nrv_delta_fail:protein_row" in r for r in res["reasons"])

    # (2) unit_ok=False (sodium in g -> flagged sodium_g / unit_ok=False)
    preds2 = _clean_preds()
    preds2[2]["text"] = "钠 461克 23%"
    res2 = detect_hard_case(preds2, basis="100g")
    assert res2["needs_rescue"] is True
    assert "sodium_row" in res2["problem_labels"]
    assert any("nrv_unit_fail:sodium_row" in r for r in res2["reasons"])

    # (3) parse failure
    preds3 = _clean_preds()
    preds3[0]["text"] = "能量 模糊不清"
    res3 = detect_hard_case(preds3, basis="100g")
    assert res3["needs_rescue"] is True
    assert "energy_row" in res3["problem_labels"]

    # (4) zero-amount with nonzero percent
    preds4 = _clean_preds()
    preds4[2]["text"] = "钠 0毫克 5%"
    res4 = detect_hard_case(preds4, basis="100g")
    assert res4["needs_rescue"] is True
    assert "sodium_row" in res4["problem_labels"]
    assert any("nrv_zero_conflict:sodium_row" in r for r in res4["reasons"])


def test_detect_hard_case_low_confidence():
    preds_det = _clean_preds()
    preds_det[0]["det_conf"] = 0.42
    r1 = detect_hard_case(preds_det, basis="100g")
    assert r1["needs_rescue"] is True
    assert "energy_row" in r1["problem_labels"]
    assert any("low_det_conf:energy_row" in r for r in r1["reasons"])

    preds_rec = _clean_preds()
    preds_rec[2]["rec_conf"] = 0.78
    r2 = detect_hard_case(preds_rec, basis="100g")
    assert r2["needs_rescue"] is True
    assert "sodium_row" in r2["problem_labels"]
    assert any("low_rec_conf:sodium_row" in r for r in r2["reasons"])


def test_detect_hard_case_geometric_anomalies():
    # (1) y-order inversion: energy below protein
    preds_inv = _clean_preds()
    preds_inv[0]["bbox"], preds_inv[1]["bbox"] = preds_inv[1]["bbox"], preds_inv[0]["bbox"]
    r_inv = detect_hard_case(preds_inv, basis="100g")
    assert r_inv["needs_rescue"] is True
    assert "energy_row" in r_inv["geom_anomaly_labels"]
    assert "protein_row" in r_inv["geom_anomaly_labels"]
    assert any("geom_y_order_inversion:energy_below_protein" in r for r in r_inv["reasons"])

    # (2) y-order inversion: sodium above energy
    preds_na_top = _clean_preds()
    preds_na_top[2]["bbox"] = [642, 700, 988, 743]
    r_na = detect_hard_case(preds_na_top, basis="100g")
    assert r_na["needs_rescue"] is True
    assert "sodium_row" in r_na["geom_anomaly_labels"]
    assert any("geom_y_order_inversion:sodium_above_energy" in r for r in r_na["reasons"])

    # (3) severe overlap (IoU > 0.35)
    preds_ov = _clean_preds()
    preds_ov[1]["bbox"] = [642, 855, 988, 898]  # high IoU with energy [642, 845, 988, 888]
    r_ov = detect_hard_case(preds_ov, basis="100g")
    assert r_ov["needs_rescue"] is True
    assert any("geom_overlap:" in r for r in r_ov["reasons"])

    # (4) abnormally huge box height / aspect ratio mismatch
    preds_huge = _clean_preds()
    preds_huge[2]["bbox"] = [645, 960, 995, 1260]  # h=300, ar=1.17, way taller than siblings
    r_huge = detect_hard_case(preds_huge, basis="100g")
    assert r_huge["needs_rescue"] is True
    assert "sodium_row" in r_huge["geom_anomaly_labels"]


# ---------------------------------------------------------------------------
# 2. BBox 0-1000 projection, sanity validation & JSON parsing tests
# ---------------------------------------------------------------------------

def test_project_norm1000_bbox_full_and_roi():
    # Full image 1000x2000
    full_px = project_norm1000_bbox([200, 400, 800, 440], [0, 0, 1000, 2000], (1000, 2000))
    assert full_px == [200, 800, 800, 880]

    # Cropped ROI [200, 500, 1000, 1000] (800x500) inside 1280x1706 image
    roi_px = project_norm1000_bbox([100, 200, 900, 300], [200, 500, 1000, 1000], (1280, 1706))
    assert roi_px == [280, 600, 920, 650]

    # Invalid / out-of-range / inverted / square giant boxes rejected
    assert project_norm1000_bbox([500, 400, 400, 440], None, (1280, 1706)) is None
    assert project_norm1000_bbox([-100, 0, 500, 50], None, (1280, 1706)) is None
    assert project_norm1000_bbox([100, 100, 200, 900], None, (1280, 1706)) is None  # vertical ar < 1.2
    assert validate_bbox_sanity([0, 0, 1280, 1706], (1280, 1706)) is False  # full-image height


def test_parse_vlm_json_response_variants():
    fenced = """<think>检查营养成分表...</think>
```json
{
  "energy_row": {"text": "能量 1875千焦 22%", "bbox_norm_1000": [525, 410, 780, 443]},
  "protein_row": {"text": "蛋白质 6.9克 12%", "bbox_2d": [525, 425, 783, 458]},
  "钠": {"text": "钠 1750毫克 88%", "bbox_norm_1000": [527, 495, 792, 532]},
}
```"""
    parsed = parse_vlm_json_response(fenced)
    assert set(parsed.keys()) == {"energy_row", "protein_row", "sodium_row"}
    assert parsed["protein_row"]["bbox_norm_1000"] == [525, 425, 783, 458]
    assert parsed["sodium_row"]["text"] == "钠 1750毫克 88%"
    assert parse_vlm_json_response("not json at all") == {}


# ---------------------------------------------------------------------------
# 3. Strict GB 28050 arbitration tests
# ---------------------------------------------------------------------------

def test_arbitration_never_overwrites_clean_v2_row():
    v2 = _clean_preds()
    # Break only protein_row text (digit error)
    v2[1]["text"] = "蛋白质 9.9克 33%"
    # VLM tries to overwrite ALL 3 rows (including clean energy & sodium with different valid values!)
    vlm_raw = {
        "energy_row": {"text": "能量 2100千焦 25%", "bbox_norm_1000": [100, 100, 900, 140]},
        "protein_row": {"text": "蛋白质 19.9克 33%", "bbox_norm_1000": [100, 200, 900, 240]},
        "sodium_row": {"text": "钠 800毫克 40%", "bbox_norm_1000": [100, 300, 900, 340]},
    }
    merged, rescued, decisions = arbitrate_v2_and_vlm(
        v2, vlm_raw, basis="100g", image_size=(1280, 1706), crop_box=[0, 0, 1280, 1706]
    )
    by_lbl = {r["row_label"]: r for r in merged}
    # Clean energy_row and sodium_row MUST be 100% untouched!
    assert by_lbl["energy_row"]["text"] == "能量 1527千焦 18%"
    assert by_lbl["energy_row"]["bbox"] == [642, 845, 988, 888]
    assert by_lbl["sodium_row"]["text"] == "钠 461毫克 23%"
    assert by_lbl["sodium_row"]["bbox"] == [645, 1018, 995, 1064]
    assert decisions["energy_row"]["action"] == "keep_protected_v2"
    assert decisions["sodium_row"]["action"] == "keep_protected_v2"

    # Broken protein_row rescued text while KEEPING V2's accurate bbox!
    assert rescued == ["protein_row"]
    assert by_lbl["protein_row"]["text"] == "蛋白质 19.9克 33%"
    assert by_lbl["protein_row"]["bbox"] == [642, 885, 988, 928]
    assert decisions["protein_row"]["action"] == "adopt_vlm_text_keep_v2_bbox"


def test_arbitration_rescues_missing_and_tilted_rows_with_vlm_bbox():
    # Simulate P40_2 (1280x1706): energy misplaced + low det_conf, protein geom overlap, sodium missing
    v2 = [
        {
            "row_label": "energy_row",
            "bbox": [100, 200, 420, 250],
            "det_conf": 0.35,
            "text": "能量 1875千焦 99%",  # delta fail + low det_conf
            "rec_conf": 0.72,
        },
        {
            "row_label": "protein_row",
            "bbox": [100, 205, 420, 255],  # severe overlap with energy_row
            "det_conf": 0.40,
            "text": "蛋白质 6.9克 12%",
            "rec_conf": 0.90,
        },
    ]
    # VLM returns exact 0-1000 grounded coordinates for all 3 rows on full 1280x1706 image
    vlm_raw = {
        "energy_row": {"text": "能量 1875千焦 22%", "bbox_norm_1000": [525, 410, 780, 443]},
        "protein_row": {"text": "蛋白质 6.9克 12%", "bbox_norm_1000": [525, 426, 783, 458]},
        "sodium_row": {"text": "钠 1750毫克 88%", "bbox_norm_1000": [527, 495, 792, 532]},
    }
    merged, rescued, decisions = arbitrate_v2_and_vlm(
        v2, vlm_raw, basis="100g", image_size=(1280, 1706), crop_box=[0, 0, 1280, 1706]
    )
    assert set(rescued) == {"energy_row", "protein_row", "sodium_row"}
    assert len(merged) == 3
    for lbl in ("energy_row", "protein_row", "sodium_row"):
        assert decisions[lbl]["action"] == "adopt_vlm_text_and_bbox"

    # Verify strict core.metrics.evaluate jumps from 0/3 to 3/3!
    gt_rows = [
        {"row_label": "energy_row", "bbox": [672, 700, 998, 756], "text": "能量 1875千焦 22%"},
        {"row_label": "protein_row", "bbox": [672, 726, 1002, 782], "text": "蛋白质 6.9克 12%"},
        {"row_label": "sodium_row", "bbox": [675, 845, 1014, 908], "text": "钠 1750毫克 88%"},
    ]
    thresholds = {"det": 0.05, "rec": 0.90}
    m_before = evaluate([{"image_id": "P40_2", "product_id": "P40", "condition": "tilt", "basis": "100g", "rows": gt_rows, "predictions": v2}], thresholds)
    m_after = evaluate([{"image_id": "P40_2", "product_id": "P40", "condition": "tilt", "basis": "100g", "rows": gt_rows, "predictions": merged}], thresholds)
    assert m_before["correct"] == 0
    assert m_after["correct"] == 3


def test_arbitration_rejects_hallucinated_vlm_text():
    v2 = _clean_preds()
    v2[1]["text"] = "蛋白质 19.9克 80%"  # broken delta
    # VLM also hallucinates invalid NRV% (5g != 50%)
    vlm_raw = {
        "protein_row": {"text": "蛋白质 5.0克 50%", "bbox_norm_1000": [500, 518, 772, 544]},
    }
    merged, rescued, decisions = arbitrate_v2_and_vlm(
        v2, vlm_raw, basis="100g", image_size=(1280, 1706)
    )
    assert rescued == []
    assert decisions["protein_row"]["action"] == "reject_vlm_nrv_fail"
    by_lbl = {r["row_label"]: r for r in merged}
    assert by_lbl["protein_row"]["text"] == "蛋白质 19.9克 80%"


def test_arbitration_adopts_vlm_bbox_on_misplaced_wrong_row_name_mismatch():
    # Simulate P44_1: V2 boxed 脂肪 row as sodium_row (high det_conf, normal y-order, wrong row name/unit)
    v2 = _clean_preds()
    v2[2] = {
        "row_label": "sodium_row",
        "bbox": [645, 945, 995, 990],  # wrong row (fat row, IoU=0 with real sodium row [645,1018,995,1064])
        "det_conf": 0.78,
        "text": "脂肪 12.0克 20%",
        "rec_conf": 0.94,
    }
    vlm_raw = {
        "sodium_row": {"text": "钠 461毫克 23%", "bbox_norm_1000": [504, 597, 777, 624]},
    }
    merged, rescued, decisions = arbitrate_v2_and_vlm(
        v2, vlm_raw, basis="100g", image_size=(1280, 1706), crop_box=[0, 0, 1280, 1706]
    )
    assert rescued == ["sodium_row"]
    assert decisions["sodium_row"]["action"] == "adopt_vlm_text_and_bbox"
    by_lbl = {r["row_label"]: r for r in merged}
    assert by_lbl["sodium_row"]["text"] == "钠 461毫克 23%"
    assert by_lbl["sodium_row"]["bbox"][1] >= 1010  # jumped from wrong y=945 to real sodium row y~1018!


def test_compute_table_roi_behavior():
    # 2 clean rows -> zoomed ROI around table
    v2 = _clean_preds()
    v2[2]["text"] = "钠 9999毫克 1%"
    hard = detect_hard_case(v2, "100g")
    roi = compute_table_roi(v2, (1280, 1706), hard_case=hard)
    assert roi != [0, 0, 1280, 1706]
    assert roi[0] < 642 and roi[2] > 988

    # Fewer than 2 clean rows -> full image (never crop away tilted table)
    v2_bad = [v2[0]]
    hard_bad = detect_hard_case(v2_bad, "100g")
    assert compute_table_roi(v2_bad, (1280, 1706), hard_case=hard_bad) == [0, 0, 1280, 1706]


# ---------------------------------------------------------------------------
# 4. rescue_single_image & OpenAI backend mock tests
# ---------------------------------------------------------------------------

def test_rescue_single_image_skips_clean_and_rescues_hard(monkeypatch):
    im = Image.new("RGB", (1280, 1706), (255, 255, 255))
    fake = _FakeRescuer({"protein_row": {"text": "蛋白质 19.9克 33%", "bbox_norm_1000": [500, 520, 770, 545]}})

    # Clean image -> NOT triggered, rescuer never called
    r_clean = rescue_single_image(im, _clean_preds(), basis="100g", rescuer=fake)
    assert r_clean["triggered"] is False
    assert r_clean["rescued_labels"] == []
    assert r_clean["vlm_raw"] is None
    assert r_clean["vlm_ms"] == 0.0
    assert fake.calls == 0

    # Hard case -> triggered, rescuer called once, protein_row rescued
    broken = _clean_preds()
    broken[1]["text"] = "蛋白质 1.9克 33%"
    r_hard = rescue_single_image(im, broken, basis="100g", rescuer=fake)
    assert r_hard["triggered"] is True
    assert fake.calls == 1
    assert r_hard["rescued_labels"] == ["protein_row"]
    assert r_hard["error"] is None
    assert r_hard["vlm_raw"] is not None
    by_lbl = {r["row_label"]: r for r in r_hard["predictions"]}
    assert by_lbl["protein_row"]["text"] == "蛋白质 19.9克 33%"

    # Unconfigured rescuer -> graceful error, predictions intact
    monkeypatch.delenv("NUTRILOOP_VLM_BASE_URL", raising=False)
    monkeypatch.delenv("NUTRILOOP_VLM_BACKEND", raising=False)
    r_nocfg = rescue_single_image(im, broken, basis="100g", rescuer=None)
    assert r_nocfg["triggered"] is True
    assert r_nocfg["rescued_labels"] == []
    assert r_nocfg["error"] is not None
    assert len(r_nocfg["predictions"]) == 3

    # Failing rescuer -> graceful fallback
    r_err = rescue_single_image(im, broken, basis="100g", rescuer=_FakeRescuer(error=RuntimeError("timeout")))
    assert r_err["triggered"] is True
    assert r_err["rescued_labels"] == []
    assert "timeout" in r_err["error"]


def test_vlm_rescuer_openai_backend_mock(monkeypatch):
    captured = {}

    class _MockHTTPResponse:
        def __init__(self, payload_dict):
            self._data = json.dumps(payload_dict).encode("utf-8")

        def read(self):
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=30):
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _MockHTTPResponse({
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "energy_row": {"text": "能量 1527千焦 18%", "bbox_norm_1000": [501, 495, 772, 520]},
                        "protein_row": {"text": "蛋白质 19.9克 33%", "bbox_norm_1000": [501, 519, 772, 544]},
                        "sodium_row": {"text": "钠 461毫克 23%", "bbox_norm_1000": [504, 597, 777, 624]},
                    })
                }
            }]
        })

    monkeypatch.setattr("v2.vlm_cascade.url_request.urlopen", _fake_urlopen)
    rescuer = VLMRescuer(backend="openai", base_url="http://127.0.0.1:8000/v1", api_key="sk-test", model="qwen2.5-vl")
    im = Image.new("RGB", (640, 800), (240, 240, 240))
    out = rescuer.rescue(im, basis="100g", problem_labels=["protein_row"])
    assert captured["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-test"
    assert captured["body"]["model"] == "qwen2.5-vl"
    assert out["protein_row"]["text"] == "蛋白质 19.9克 33%"


def test_evaluate_vlm_cascade_from_v2_eval_json(tmp_path: Path):
    # Prepare minimal fake repo structure with 2 synthetic images
    (tmp_path / "registry").mkdir(parents=True)
    (tmp_path / "registry/thresholds.json").write_text(json.dumps({"det": 0.05, "rec": 0.90}), encoding="utf-8")
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for name in ("IMG_1.png", "IMG_2.png"):
        Image.new("RGB", (1280, 1706), (255, 255, 255)).save(img_dir / name)

    gt_rows = [
        {"row_label": "energy_row", "bbox": [642, 845, 988, 888], "text": "能量 1527千焦 18%"},
        {"row_label": "protein_row", "bbox": [642, 885, 988, 928], "text": "蛋白质 19.9克 33%"},
        {"row_label": "sodium_row", "bbox": [645, 1018, 995, 1064], "text": "钠 461毫克 23%"},
    ]
    broken_preds = _clean_preds()
    broken_preds[1]["text"] = "蛋白质 1.9克 33%"  # 1 failed row out of 6

    v2_eval_path = tmp_path / "v2_eval.json"
    v2_eval_path.write_text(
        json.dumps({
            "median_ms": 200.0,
            "records": [
                {
                    "image_id": "IMG_1",
                    "product_id": "P1",
                    "condition": "clear",
                    "basis": "100g",
                    "path": "imgs/IMG_1.png",
                    "rows": gt_rows,
                    "predictions": _clean_preds(),
                },
                {
                    "image_id": "IMG_2",
                    "product_id": "P2",
                    "condition": "tilt",
                    "basis": "100g",
                    "path": "imgs/IMG_2.png",
                    "rows": gt_rows,
                    "predictions": broken_preds,
                },
            ],
        }),
        encoding="utf-8",
    )

    fake = _FakeRescuer({"protein_row": {"text": "蛋白质 19.9克 33%", "bbox_norm_1000": [500, 520, 772, 544]}})
    out_json = tmp_path / "cascade_report.json"
    report = evaluate_vlm_cascade(
        repo_root=tmp_path,
        split="locked_test",
        rescuer=fake,
        out_json=out_json,
        img_root=img_dir,
        v2_eval_json=v2_eval_path,
    )
    assert out_json.is_file()
    assert report["v2_only"]["correct"] == 5
    assert report["v2_plus_vlm"]["correct"] == 6
    assert report["delta"]["correct_rows"] == 1
    assert report["triggered_count"] == 1
    assert report["trigger_rate_pct"] == 50.0
    assert report["cascade_stats"]["triggered_images"] == 1
    assert report["cascade_stats"]["rescued_rows"] == 1
    assert fake.calls == 1


# ---------------------------------------------------------------------------
# 5. export_v2_onnx helper & mocked V2OnnxPredictor tests
# ---------------------------------------------------------------------------

def test_letterbox_yolo_and_decode_onnx():
    img = np.full((800, 400, 3), 200, dtype=np.uint8)
    tensor, transform = letterbox_yolo(img, 640)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0
    sx, sy, dx, dy = transform
    assert dx == 160 and dy == 0  # 400x800 scaled to 320x640, pad_x=160

    # Construct a synthetic [1, 4+3, 3] YOLOv8 ONNX output with 2 overlapping energy boxes + 1 sodium box
    pred = np.zeros((1, 7, 3), dtype=np.float32)
    # Box 0: center (320, 320), size (200, 40), cls 0 score=0.90
    pred[0, :, 0] = [320, 320, 200, 40, 0.90, 0.05, 0.02]
    # Box 1: heavily overlapping Box 0, cls 0 score=0.70 (should be suppressed by NMS)
    pred[0, :, 1] = [322, 321, 200, 40, 0.70, 0.02, 0.01]
    # Box 2: sodium box at y=480, cls 2 score=0.85
    pred[0, :, 2] = [320, 480, 200, 40, 0.01, 0.02, 0.85]

    dets = decode_yolo_onnx(pred, transform, (400, 800), num_classes=3, conf_thresh=0.20, iou_thresh=0.50)
    assert len(dets) == 2
    assert dets[0]["cls"] == 0 and pytest.approx(dets[0]["det_conf"], rel=1e-4) == 0.90
    assert dets[1]["cls"] == 2 and pytest.approx(dets[1]["det_conf"], rel=1e-4) == 0.85

    # Transposed [1, N, 4+C] shape should decode identically
    dets_t = decode_yolo_onnx(np.transpose(pred, (0, 2, 1)), transform, (400, 800), num_classes=3, conf_thresh=0.20, iou_thresh=0.50)
    assert len(dets_t) == 2

    # Non-finite output raises ValueError
    bad = pred.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        decode_yolo_onnx(bad, transform, (400, 800), num_classes=3)


def test_nms_boxes_suppression():
    boxes = np.array([
        [10, 10, 110, 50],
        [12, 11, 112, 51],
        [10, 100, 110, 140],
    ], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.85], dtype=np.float32)
    assert nms_boxes(boxes, scores, iou_thresh=0.5) == [0, 2]


def test_v2_onnx_predictor_mock_sessions():
    # Minimal custom alphabet for CTC decoding
    chars = ["", "能", "量", "蛋", "白", "质", "钠", "1", "5", "2", "7", "千", "焦", "8", "%", "9", ".", "克", "3", "4", "6", "毫", " "]
    c2i = {c: i for i, c in enumerate(chars)}

    def _encode_ctc(text: str) -> np.ndarray:
        seq = [c2i[ch] for ch in text]
        T = max(20, len(seq) * 2 + 2)
        probs = np.full((1, T, len(chars)), 0.0001, dtype=np.float32)
        probs[:, :, 0] = 0.95  # blank default
        t = 1
        for idx in seq:
            probs[0, t, :] = 0.0001
            probs[0, t, idx] = 0.99
            t += 2
        return probs

    class _MockSession:
        def __init__(self, fn):
            self._fn = fn

        def get_inputs(self):
            return [SimpleNamespace(name="image")]

        def run(self, _out, feed):
            return [self._fn(next(iter(feed.values())))]

    # Stage 1 detects table in center of 640x640 image
    def _s1_fn(_x):
        out = np.zeros((1, 5, 1), dtype=np.float32)
        out[0, :, 0] = [320, 320, 500, 500, 0.95]
        return out

    # Stage 2 detects all 3 rows cleanly in 960x960 letterboxed ROI
    def _s2_fn(_x):
        out = np.zeros((1, 7, 3), dtype=np.float32)
        out[0, :, 0] = [480, 200, 700, 70, 0.94, 0.01, 0.01]  # energy
        out[0, :, 1] = [480, 300, 700, 70, 0.01, 0.93, 0.01]  # protein
        out[0, :, 2] = [480, 500, 700, 70, 0.01, 0.01, 0.92]  # sodium
        return out

    rec_texts = ["能量 1527千焦 18%", "蛋白质 19.9克 33%", "钠 461毫克 23%"]
    rec_call = {"idx": 0}

    def _s3_fn(_x):
        txt = rec_texts[rec_call["idx"] % len(rec_texts)]
        rec_call["idx"] += 1
        return _encode_ctc(txt)

    pred = V2OnnxPredictor(
        repo_root=Path("."),
        sessions={"stage1": _MockSession(_s1_fn), "stage2": _MockSession(_s2_fn), "stage3": _MockSession(_s3_fn)},
        chars=chars,
    )
    im = Image.new("RGB", (640, 640), (255, 255, 255))
    rows = pred.predict(im, basis="100g")
    assert len(rows) == 3
    by_lbl = {r["row_label"]: r for r in rows}
    assert by_lbl["energy_row"]["text"] == "能量 1527千焦 18%"
    assert by_lbl["protein_row"]["text"] == "蛋白质 19.9克 33%"
    assert by_lbl["sodium_row"]["text"] == "钠 461毫克 23%"
    assert by_lbl["energy_row"]["bbox"][1] < by_lbl["protein_row"]["bbox"][1] < by_lbl["sodium_row"]["bbox"][1]


def test_summarize_onnx_benchmark_and_csv(tmp_path: Path):
    variants = {
        "V2_native": {
            "size_mb": 138.0,
            "median_ms": 200.0,
            "p95_ms": 1000.0,
            "end_to_end": {"numerator": 137, "denominator": 144, "percent": 95.14, "display": "95.14% (137/144)"},
            "recognition": {"numerator": 118, "denominator": 144, "percent": 81.94, "display": "81.94% (118/144)"},
            "map_50": 0.9526,
            "missed": 6,
            "false_positives": 6,
        },
        "V2_onnx_fp16": {
            "size_mb": 69.0,
            "median_ms": 100.0,
            "p95_ms": 500.0,
            "end_to_end": {"numerator": 137, "denominator": 144, "percent": 95.14, "display": "95.14% (137/144)"},
            "recognition": {"numerator": 118, "denominator": 144, "percent": 81.94, "display": "81.94% (118/144)"},
            "map_50": 0.9526,
            "missed": 6,
            "false_positives": 6,
        },
    }
    summarized = summarize_onnx_benchmark(variants)
    fp16 = summarized["V2_onnx_fp16"]
    assert fp16["size_reduction_pct"] == 50.0
    assert fp16["median_speedup_pct"] == 50.0
    assert fp16["median_speedup_x"] == 2.0
    assert fp16["delta_e2e_pp"] == 0.0

    csv_path = tmp_path / "bench.csv"
    write_benchmark_csv({"variants": summarized}, csv_path)
    assert csv_path.is_file()
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert len(rows) == 2
    assert rows[1]["variant"] == "V2_onnx_fp16"
    assert float(rows[1]["size_reduction_pct"]) == 50.0


# ---------------------------------------------------------------------------
# 6. l40_bench_suite offline helper & dry-run tests
# ---------------------------------------------------------------------------

def test_l40_r3_onnx_report_showcase_compatibility_and_csv(tmp_path: Path):
    results_map = {
        "R3_feedback_native": {
            "version": "R3_feedback_native",
            "model_family": "R3_feedback",
            "size_mb": 42.0,
            "median_ms": 120.0,
            "p95_ms": 200.0,
            "end_to_end": {"numerator": 75, "denominator": 144, "percent": 52.08, "display": "52.08% (75/144)"},
            "recognition": {"numerator": 105, "denominator": 144, "percent": 72.92, "display": "72.92% (105/144)"},
            "map_50": 0.5903,
            "missed": 43,
            "false_positives": 115,
        },
        "R3_feedback_onnx_fp16": {
            "version": "R3_feedback_onnx_fp16",
            "model_family": "R3_feedback",
            "size_mb": 21.0,
            "median_ms": 60.0,
            "p95_ms": 100.0,
            "end_to_end": {"numerator": 75, "denominator": 144, "percent": 52.08, "display": "52.08% (75/144)"},
            "recognition": {"numerator": 105, "denominator": 144, "percent": 72.92, "display": "72.92% (105/144)"},
            "map_50": 0.5903,
            "missed": 43,
            "false_positives": 115,
        },
    }
    report = build_r3_onnx_report(
        results_map,
        split="locked_test",
        images_count=48,
        gpu="NVIDIA L40",
        onnx_out_dir="/tmp/r3_onnx",
        errors={},
    )
    assert report["model_family"] == "R3_feedback"
    # Showcase UI (app.js) expects variants.fp16 with size_reduction_pct & end_to_end.display
    assert report["variants"]["fp16"]["version"] == "R3_feedback_onnx_fp16"
    assert report["variants"]["fp16"]["size_reduction_pct"] == 50.0
    assert report["variants"]["fp16"]["median_speedup_x"] == 2.0

    csv_path = tmp_path / "r3_onnx.csv"
    write_r3_onnx_csv(report, csv_path)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert [r["variant"] for r in rows] == ["R3_feedback_native", "R3_feedback_onnx_fp16"]
    assert all(r["model_family"] == "R3_feedback" for r in rows)


def test_l40_v2_hard5_rescue_and_agent_benchmark_offline(tmp_path: Path):
    # Create synthetic images for the 5 real failed image IDs in results/v2_scale/v2_final_report.json
    repo_root = Path(__file__).resolve().parents[2]
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for iid in ("P40_2", "P43_2", "P44_1", "P44_4", "P49_3"):
        Image.new("RGB", (1280, 1706), (255, 255, 255)).save(img_dir / f"{iid}.png")

    gt_by_id = {
        r["image_id"]: r
        for r in json.loads((repo_root / "data_assets/ground_truth_eval/locked_test.json").read_text(encoding="utf-8"))
    }

    class _ExactMockRescuer:
        backend = "local_hf"
        model = "Qwen/Qwen2.5-VL-7B-Instruct-mock"

        def __init__(self):
            self.order = ["P40_2", "P43_2", "P44_1", "P44_4", "P49_3"]
            self.seen = 0

        def rescue(self, image_pil, *, basis="100g", problem_labels=None):
            # Return exact GT text & normalized bbox on full-image pass (size 1280x1706)
            if image_pil.size == (1280, 1706):
                iid = self.order[self.seen]
                self.seen += 1
                self._cur_iid = iid
            rec = gt_by_id[self._cur_iid]
            # For pass1_full return exact 0-1000 coords; for zoomed pass2 return empty so pass1 wins cleanly
            if image_pil.size != (1280, 1706):
                return {}
            out = {}
            for row in rec["rows"]:
                x1, y1, x2, y2 = row["bbox"]
                out[row["row_label"]] = {
                    "text": row["text"],
                    "bbox_norm_1000": [
                        round(x1 * 1000.0 / 1280.0, 1),
                        round(y1 * 1000.0 / 1706.0, 1),
                        round(x2 * 1000.0 / 1280.0, 1),
                        round(y2 * 1000.0 / 1706.0, 1),
                    ],
                }
            return out

    res_dir = tmp_path / "results"
    v2_cas = evaluate_v2_hard5_rescue(
        repo_root=repo_root,
        app_root=None,
        img_root=img_dir,
        rescuer=_ExactMockRescuer(),
        r3_cascade_report=None,
        results_dir=res_dir,
    )
    assert (res_dir / "v2_vlm_cascade_report.json").is_file()
    assert v2_cas["triggered_count"] == 5
    assert v2_cas["delta"]["strict_rescued_rows"] == 7
    assert v2_cas["delta"]["text_nrv_exact_rescued_rows"] == 7
    assert v2_cas["v2_plus_vlm"]["end_to_end"]["numerator"] == 144

    # Part B3 offline dry-run with LLMConfig(provider="offline")
    from core.multi_agent import LLMConfig
    agent_rep = run_part_b3_agent_benchmark(
        llm_config=LLMConfig(provider="offline"),
        llm_mode="offline_test",
        model_name="offline-kb",
        results_dir=res_dir,
    )
    assert (res_dir / "cloud_agent_smoke.json").is_file()
    assert agent_rep["ok"] is True
    assert agent_rep["assertions"]["allergen_redline_forced_red"] is True
    assert agent_rep["assertions"]["pk_chicken_beats_latiao"] is True
    assert len(agent_rep["cases"]) == 3


def test_l40_r3_cascade_noop_rescuer_zero_regression(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[2]
    gt = json.loads((repo_root / "data_assets/ground_truth_eval/locked_test.json").read_text(encoding="utf-8"))
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for rec in gt:
        Image.new("RGB", (rec["width"], rec["height"]), (255, 255, 255)).save(img_dir / f"{rec['image_id']}.png")

    rep = run_part_b1_r3_cascade(
        repo_root=repo_root,
        app_root=None,
        img_root=img_dir,
        rescuer=_FakeRescuer({}),
        results_dir=tmp_path / "out",
    )
    assert (tmp_path / "out/r3_vlm_cascade_report.json").is_file()
    assert rep["r3_only"]["correct"] == 75
    assert rep["r3_plus_vlm"]["correct"] == 75
    assert rep["delta"]["correct_rows"] == 0
