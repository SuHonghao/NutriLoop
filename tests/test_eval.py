"""固定的合成真值、预测和推理替身。无需训练、下载模型或访问正式数据。"""
from __future__ import annotations

from unittest.mock import patch
from xml.etree import ElementTree

from unittest import TestCase

from core.metrics import LABELS, _field_errors, compare_rounds, evaluate, iou, ratio
from scripts import final_eval_and_reproduce as final
from scripts import gatekeeper as gate
from scripts.eval_io import digest, file_sha, frozen, read, run_identity, write

TH = {"det": .65, "rec": .75}


def sample(image_id="demo"):
    names = ("能量 840千焦 10%", "蛋白质 6克 10%", "钠 680毫克 34%")
    rows = [dict(row_label=k, bbox=[0, 30*i, 100, 30*i+24], text=names[i])
            for i, k in enumerate(LABELS)]
    preds = [dict(**r, det_conf=.9, rec_conf=.95) for r in rows]
    return dict(image_id=image_id, product_id="prodA", condition="tilt", rows=rows,
                predictions=preds, ocr=dict(zip(LABELS, names)))


def test_tc02_and_ablation():
    items = [sample(str(i)) for i in range(5)]
    items[0]["predictions"][2]["text"] = "钠 880毫克 44%"
    items[1]["predictions"][2]["text"] = "钠 880毫克 34%"
    items[2]["predictions"][2].update(text="钠 880毫克 34%", rec_conf=.25)
    # 真实包装文字本身不自洽，按原文读对亦会被提醒，是规则误报。
    items[3]["predictions"][2]["text"] = items[3]["rows"][2]["text"] = "钠 880毫克 34%"
    items[4]["predictions"][2]["text"] = "钠 0毫克 2%"
    metrics = evaluate(items, TH)
    assert metrics["ablation"] == {"extra_true": 1, "extra_false": 1, "missed": 1,
                                   "review_off": 2, "review_on": 4}
    assert metrics["correct"] == 11
    assert metrics["details"][2]["errors"] == ["数字错", "百分比错"]
    assert metrics["details"][2]["primary"] == "数字错"
    assert metrics["recognition"]["denominator"] == 15


def test_overlap_matching_and_partial_ap():
    a = sample()
    a["ocr"]["protein_row"] = "蛋白质　６ 克 １０％"
    a["ocr"]["energy_row"] = "能量 840 千焦 11%"
    a["predictions"].insert(0, dict(a["predictions"][2], bbox=[0, 0, 30, 8], det_conf=.99))
    a["predictions"].append(dict(a["predictions"][3], det_conf=.8))
    m = evaluate([a], TH)
    assert m["correct"] == 3 and m["recognition"]["numerator"] == 2
    assert m["ap_50"]["sodium_row"] == .5 and m["duplicates"] == 1
    assert m["false_positives"] == 2 and m["other_false_positives"] == 1
    assert m["detection"]["sodium_row"]["precision"] == ratio(1, 3)
    assert iou([0, 0, 60, 10], [20, 0, 80, 10]) == .5
    truth = dict(value="680", percent=34, unit="mg", unit_ok=True)
    broken = dict(truth, value="680000", unit_ok=False)
    assert _field_errors(truth, broken, "钠 680mg 34%", "钠 680g 34%") == ["单位错"]
    b = sample("other")
    b["predictions"].pop()
    b["predictions"][1]["bbox"] = [0, 0, 100, 24]
    bad = evaluate([b], TH)
    assert bad["missed"] == 2 and bad["primary"]["框错行"] == bad["primary"]["漏框"] == 1
    assert bad["detection"]["sodium_row"]["precision"]["display"] == "无可评估样本"
    assert ratio(0, 0)["display"] == "无可评估样本"
    with TestCase().assertRaises(ValueError):
        evaluate([a, a], TH)


def test_gate_pure():
    current = dict(split="val_fixed", healthy=True, total=18, correct=14, missed=2,
                   p95_ms=80., size_mb=15.)
    def passes(**updates):
        return gate.decide("R1_feedback", {**current, **updates}, current, 100)["passed"]
    assert passes(correct=15) and passes(missed=1) and passes(size_mb=13)
    assert not any([passes(), passes(correct=13), passes(missed=3), passes(healthy=False),
                    passes(correct=15, p95_ms=101), passes(p95_ms=float("nan")),
                    passes(correct=15, split="locked_test")])
    assert not gate.decide("R1_random", dict(current, correct=16), current, 100)["passed"]
    assert not gate.decide("R1_feedback", current, None, 100)["passed"]
    assert gate.decide("R0", current, None, 100)["passed"]
    lows, method = gate.pick_thresholds([dict(errors=["数字错"], det_conf=.3, rec_conf=.7),
                                        dict(errors=[], det_conf=.4, rec_conf=.7)])
    assert .3 < lows["det"] <= .4 and method["tp"] == 1 and method["fp"] == 0


def test_gate_history_preserves_current(tmp_path):
    reg = tmp_path / "registry"
    policy = {"p95_limit_ms": 100}
    current = dict(split="val_fixed", total=18, correct=12, missed=3, p95_ms=75, size_mb=5)
    env = {"test": True}
    state = {"current": "R0", "validation": current, "environment": env}
    write(reg / "deployment_state.json", state)
    write(tmp_path / "data_assets/ground_truth_eval/val_fixed.json", [])
    with patch.object(gate, "_policy", return_value=policy), patch.object(gate, "environment", return_value=env):
        with patch.object(gate, "validate_version", return_value=dict(current, correct=11, healthy=True)):
            assert not gate.review(tmp_path, "R1_feedback")["passed"]
        with patch.object(gate, "validate_version", side_effect=OSError("权重加载失败")):
            assert not gate.review(tmp_path, "R2_feedback")["passed"]
    history = read(reg / "gate_history.json")
    assert history[0]["result"]["correct"] == 11
    assert "权重加载失败" in history[1]["reasons"][0]
    assert read(reg / "deployment_state.json") == state
    assert not gate.is_approved(tmp_path, "R1_feedback")


def test_paired_chart_and_lock(tmp_path):
    reports = {}
    for v in final.NATIVE:
        rec = sample()
        if "random" in v:
            rec["predictions"].pop()
        metrics = evaluate([rec], TH)
        reports[v] = dict(version=v, metrics=metrics, median_ms=2., p95_ms=3.,
                          size_mb=7., correct=metrics["correct"])
    comparisons = compare_rounds(reports)
    assert len(comparisons) == 9 and comparisons[0]["delta_rows"] == 1
    assert comparisons[0]["groups_pp"]["condition"]["tilt"] > 33
    ledger = {"paired": comparisons, "lightweight": final._compare(reports, "R0")}
    final.export_tables(tmp_path, reports, ledger)
    from scripts.eval_report import product_sensitivity
    assert (tmp_path / "product_sensitivity.csv").is_file()
    single = product_sensitivity(reports, comparisons)
    assert len(single) == 3 and single[0]["wins"] == 1 and single[0]["omit_one_min_pp"] is None
    example = {v: {"metrics": {"groups": {"product_id": {
        str(i): {"numerator": n, "denominator": 12} for i, n in enumerate(hits)
    }}}} for v, hits in [("R1_feedback", [11, 8, 6]), ("R1_random", [8, 8, 7])]}
    row = product_sensitivity(example, comparisons[:1])[0]
    assert [row[k] for k in ("wins", "ties", "losses", "delta_rows")] == [1, 1, 1, 2]
    assert row["omit_one_min_pp"] == -100/24 and row["omit_one_max_pp"] == 300/24
    del example["R1_random"]["metrics"]["groups"]["product_id"]["0"]
    with TestCase().assertRaises(ValueError):
        product_sensitivity(example, comparisons[:1])
    for name in ("paired", "errors", "accuracy"):
        ElementTree.parse(tmp_path / (name + ".svg"))
    path = tmp_path / "synthetic.json"
    write(path, ledger, freeze=True)
    assert frozen(path) == ledger
    with TestCase().assertRaises(FileExistsError):
        write(path, ledger, freeze=True)
    path.chmod(0o600)
    path.write_text("{}")
    with TestCase().assertRaises(ValueError):
        frozen(path)


def test_final_and_replay_isolated(tmp_path):
    """完整测试计时、锁定、归档、重放。只给合成真值和无模型的固定推理替身。"""
    root = tmp_path
    from scripts.export_snapshot import load_truth, roster
    from scripts.ingest_and_split import ingest
    from tests.test_data import _inputs
    ingest(root, _inputs(root))
    generated = [dict(r, rows=sample()["rows"]) for r in roster(root, "locked_test").values()]
    with TestCase().assertRaises(ValueError):
        load_truth(root, "locked_test")

    class Reader:
        device = "synthetic"
        counter = 0
        def predict(self, image):
            return sample()["predictions"]
        def recognize(self, crop):
            k = LABELS[self.counter % 3]
            self.counter += 1
            return sample()["ocr"][k], .9

    versions = final.NATIVE + ["R0__fp32"]
    write(root / "data_assets/ground_truth_eval/locked_test.json", generated, freeze=True)
    write(root / "config.json", {"det": {"size": 640}, "rec": {"height": 48, "width": 320}})
    policy = {"thresholds": TH, "warmup": 1}
    artefact = {"path": "config.json", "sha256": file_sha(root / "config.json")}
    entries = {v: dict(model_version=v, dataset_version=v.split("__")[0], manifest_sha256="fixture",
                       train_config_path="config.json", config_sha256=artefact["sha256"], backend="fixture",
                       git_commit="fixture", weights={"det": artefact, "rec": artefact}, thresholds=TH)
               for v in versions}
    write(root / "registry/deployment_state.json", {"current": "R0"})
    write(root / "registry/model_registry.json", entries)
    write(root / "registry/gate_history.json",
          [{"version": v, "policy": digest(policy), "validation": {"identity": run_identity(entries[v])}}
           for v in versions])
    with patch.object(final, "_verified", side_effect=lambda _, v: entries[v]), \
            patch.object(final, "is_approved", return_value=True), \
            patch.object(final, "_policy", return_value=policy), \
            patch("core.inference.load_model", side_effect=lambda *_: Reader()), \
            patch("scripts.export_snapshot.load_truth", wraps=load_truth) as loader:
        with TestCase().assertRaises(FileNotFoundError):
            final.final_eval(root)
        final.freeze(root)
        loader.assert_not_called()
        ledger = final.final_eval(root)
        assert len(ledger["paired"]) == 9 and len(ledger["reports"]) == 8
        loader.assert_called_once_with(root, "locked_test")
        with TestCase().assertRaises(FileExistsError):
            final.final_eval(root, resume=True)
        replay = final.reproduce(root, "R2_feedback", "replay_eval")
        assert replay["comparison"]["metrics_identical"]
        assert replay["comparison"]["records_identical"]
        entries["R2_feedback"]["git_commit"] = "tampered"
        with TestCase().assertRaises(ValueError):
            final.reproduce(root, "R2_feedback", "replay_eval")


def test_calibration_and_switch_guards(tmp_path):
    """验证命令链，mock 的只有权重加载和推理，不运行模型或优化器。"""
    reg = tmp_path / "registry"
    registry_file = reg / "model_registry.json"
    entry = dict(model_version="R0", dataset_version="R0", manifest_sha256="fixture",
                 train_config_path="config.json", config_sha256="fixture", backend="fixture",
                 git_commit="fixture", weights={}, thresholds=None)
    write(registry_file, {"R0": entry})
    write(tmp_path / "data_assets/ground_truth_eval/val_fixed.json", [])
    def fetch(root, version):
        return read(registry_file)[version]
    def predict(root, version, model, truth, split, warmup, thresholds, **kwargs):
        if split == "R0_train":
            return {"metrics": {"details": [
                dict(errors=["数字错"], det_conf=.95, rec_conf=.3),
                dict(errors=[], det_conf=.95, rec_conf=.9)]}}
        return {"healthy": True, "size_mb": 1., "p95_ms": 2., "correct": 12,
                "missed": 3, "identity": run_identity(model), "total": 18, "split": split}
    with patch("scripts.train_baseline_and_round.verify_run", side_effect=fetch), \
            patch("scripts.export_snapshot.verify_snapshot", return_value={"images": [None]*24}), \
            patch("scripts.export_snapshot.load_truth", return_value=[None]*6) as loader, \
            patch.object(gate, "measure", side_effect=predict):
        policy = gate.calibrate(tmp_path, 100)
        loader.assert_not_called()
        with TestCase().assertRaises(ValueError):
            gate.calibrate(tmp_path, 100)
        assert frozen(reg / "thresholds.json") == policy["thresholds"]
        assert gate.review(tmp_path, "R0")["passed"]
        loader.assert_called_once_with(tmp_path, "val_fixed")
        assert gate.is_approved(tmp_path, "R0")
        state = gate.record_switch(tmp_path, "R0", None)
        assert state["current"] == "R0" and state["previous_stable_deployment"] is None
        with TestCase().assertRaises(ValueError):
            gate.record_switch(tmp_path, "R0", None)
        write(registry_file, {"R0": dict(fetch(tmp_path, "R0"), weights={"det": "tampered"})})
        assert not gate.is_approved(tmp_path, "R0")
