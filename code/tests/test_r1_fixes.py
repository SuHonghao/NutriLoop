"""针对 R1 交接、图表补齐、来源构成审计、无显卡 ONNX 回退及演示真回流的回归测试。"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

from fastapi.testclient import TestClient

from backend import store
from backend.main import create_app
from backend.runtime import Runtime, lossless_onnx
from core.metrics import compare_rounds, evaluate
from scripts import eval_report
from scripts.eval_io import run_identity, write
from showcase import server as showcase_srv
from tests.test_acceptance_suite import FIX, LostReply, report
from tests.test_eval import TH, sample


def test_tradeoff_svg_and_source_audit(tmp_path):
    snaps = tmp_path / "data_assets/snapshots"
    (snaps / "R0").mkdir(parents=True)
    (snaps / "R1_feedback").mkdir(parents=True)
    r0_imgs = [{"image_id": f"F{i}", "source": "public", "reason": "cold_start", "main_error": "无错误"} for i in range(24)]
    r1_imgs = r0_imgs + [
        {"image_id": f"C{i}", "source": "public", "reason": "user_report" if i < 18 else "low_confidence", "main_error": "框错行"}
        for i in range(20)
    ]
    (snaps / "R0/manifest.json").write_text(json.dumps({"images": r0_imgs, "row_count": 72}), encoding="utf-8")
    (snaps / "R1_feedback/manifest.json").write_text(json.dumps({"images": r1_imgs, "row_count": 132}), encoding="utf-8")
    parts = tmp_path / "data_assets/partitions"
    parts.mkdir(parents=True)
    (parts / "locked_test.json").write_text(json.dumps([{"image_id": f"P{i}", "source": "self"} for i in range(48)]), encoding="utf-8")

    audit = eval_report.source_audit_rows(tmp_path)
    by_ver = {r["version"]: r for r in audit}
    assert by_ver["R0"]["public_off_images"] == 24 and by_ver["R0"]["feedback_reflow_images"] == 0
    assert by_ver["R1_feedback"]["feedback_reflow_images"] == 20 and by_ver["R1_feedback"]["user_report"] == 18
    assert by_ver["locked_test"]["self_shot_images"] == 48

    versions = ["R0", *(f"R{i}_{b}" for i in (1, 2, 3) for b in ("feedback", "random")), "R3_feedback__fp32"]
    reports = {}
    for idx, v in enumerate(versions):
        rec = sample()
        if "random" in v:
            rec["predictions"].pop()
        m = evaluate([rec], TH)
        reports[v] = dict(version=v, metrics=m, median_ms=15.0 + idx, p95_ms=20.0 + idx * 2, size_mb=22.0 if "__" in v else 37.6, correct=m["correct"])

    out = tmp_path / "reports/final"
    ledger = {"increment": 20, "paired": compare_rounds(reports, increment=20), "lightweight": []}
    eval_report.export_tables(out, reports, ledger, root=tmp_path)
    ElementTree.parse(out / "tradeoff.svg")
    assert (out / "source_audit.csv").is_file()
    assert "R3_feedback__fp32" in (out / "tradeoff.svg").read_text(encoding="utf-8")


def test_runtime_cpu_onnx_fallback(tmp_path, monkeypatch):
    (tmp_path / "data_assets/snapshots/R0/yolo/images").mkdir(parents=True)
    (tmp_path / "data_assets/snapshots/R0/yolo/images/F012.png").write_bytes((FIX / "example.png").read_bytes())

    base_entry = dict(
        model_version="R0", dataset_version="R0", manifest_sha256="m",
        train_config_path="c.json", config_sha256="c", git_commit="g",
        backend="native", weights={"det": "d", "rec": "r"}, thresholds=TH,
    )
    onnx_entry = {**base_entry, "model_version": "R0__fp32", "backend": "onnx_fp32", "converted_from": "R0"}
    write(tmp_path / "registry/model_registry.json", {"R0": base_entry, "R0__fp32": onnx_entry})
    write(tmp_path / "registry/approvals/R0.json", {"version": "R0", "passed": True, "validation": {"correct": 12, "missed": 5}})
    write(tmp_path / "registry/gate_history.json", [{
        "version": "R0__fp32",
        "passed": False,
        "validation": {"identity": run_identity(onnx_entry), "healthy": True, "correct": 12, "missed": 5},
    }])
    write(tmp_path / "registry/deployment_state.json", {"current": "R0"})

    monkeypatch.setattr("scripts.gatekeeper.is_approved", lambda root, v: v == "R0")

    class FakeONNXPredictor:
        def predict(self, im):
            return json.loads((FIX / "example.json").read_text(encoding="utf-8"))

    def fake_load(root, ver):
        if ver == "R0":
            raise RuntimeError("原生版本需要 CUDA。可在支持的设备上使用导出的 ONNX FP32 版。")
        assert ver == "R0__fp32"
        return FakeONNXPredictor()

    monkeypatch.setattr("core.inference.load_model", fake_load)
    assert lossless_onnx(tmp_path, "R0__fp32")
    rt = Runtime(tmp_path)
    assert rt.current.version == "R0__fp32"


def test_demo_connect_ls_creates_live_task(tmp_path, monkeypatch):
    ls = LostReply()
    monkeypatch.setattr("backend.main.LSClient.from_env", lambda: ls)
    c = TestClient(create_app(tmp_path, demo=True, connect_ls=True))
    assert c.get("/api/status").json()["ls_connected"] is True
    p = c.post("/api/example").json()
    assert c.post("/api/feedback", json=report(p["prediction_id"], "live1", "sodium_row", "钠 680毫克 34%")).is_success
    c.app.state.sync.retry()
    assert len(ls.created) == 1
    assert store.counts(tmp_path) == {"pending_sync": 0, "pending_review": 1}


def test_cold_predict_falls_back_to_trial_ocr(monkeypatch):
    from core import inference

    inference._cold_ocr.cache_clear()
    called = []

    class DummyTrial:
        def predict(self, im):
            called.append(im.size)
            return [{"row_label": "sodium_row", "text": "钠 680毫克 34%", "bbox": [1, 1, 20, 10]}]

    monkeypatch.setattr("importlib.util.find_spec", lambda name: None if name == "paddleocr" else object())
    with patch("core.trial_ocr.TrialOCR", DummyTrial):
        out = inference.cold_predict(FIX / "example.png")
    inference._cold_ocr.cache_clear()
    assert len(called) == 1 and out[0]["row_label"] == "sodium_row"


def test_showcase_checks_and_off_csv():
    from scripts import gatekeeper as gate

    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "registry/eval_policy.json").is_file():
        assert gate._policy(repo_root)["thresholds"] == {"det": 0.05, "rec": 0.9}
    inv = showcase_srv._repo_inventory()
    assert inv["checks"]["r0"]["验证"]["检测mAP50百分比"] == 71.3
    assert inv["checks"]["r1"]["union"] == 27
    csv_text = (Path(__file__).resolve().parents[1] / "configs/off_matched/photos.csv").read_text(encoding="utf-8-sig")
    res = showcase_srv._check_csv_content(csv_text)
    assert res["total_slots"] == 198 and res["ok"] is True
