"""合成图、固定预测替身。验证盲审、优先级、入选并集和 Stage 4 导出衔接。"""
from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from core.nrv_validator import validate
from frontend.blind import create_app
from scripts import select_round as sel
from scripts.export_snapshot import approve, publish, roster
from scripts.ingest_and_split import dump_locked, ingest, load_locked
from tests.test_data import _inputs, _mock_ls

OK = {k: "无误" for k in sel.LABELS}
TH = {"det": .86, "rec": .9}
STATE = {"model_version": "R0", "thresholds": TH, "rule_sha256": "test-only"}


def rows(sodium="钠 680 mg 34%", confidence=.94):
    return [dict(row_label=k, text=text, bbox=[0, y, 90, y+14], det_conf=confidence, rec_conf=.99)
            for k, y, text in zip(sel.LABELS, [5, 30, 60], ["能量 840千焦 10%", "蛋白质 6克 10%", sodium])]


def test_priority_and_threshold():
    def priority(r, reported=False):
        rules = validate(r, "100g", TH)
        return sel.score(r, dict(OK, energy_row="数字错") if reported else OK, rules)["priority"]
    assert priority(rows("钠 880mg 34%")[1:], True) == 1
    assert priority(rows("钠 880mg 34%")[1:]) == 2
    assert priority(rows("钠 0mg 2%")) == 2
    assert priority(rows("钠 680mg 32%")) == 4
    assert priority(rows("钠 680mg 31%")) == 2
    assert priority(rows("钠 880mg 44%")) == 4
    assert priority(rows()[:2]) == 3
    a = rows(confidence=.67)[:2]
    a[1]["rec_conf"] = .5
    assert sel.score(a, OK, validate(a, "100g", TH))["confidence"] == pytest.approx((.67+.5)/3)


def test_gate_and_lock(tmp_path):
    with pytest.raises(ValueError, match="联调"):
        sel.prepare(tmp_path, "R1")
    reg = tmp_path / "registry"
    reg.mkdir()
    dump_locked(reg / "loop_check.json", {"passed": True})
    (reg / "deployment_state.json").write_text('{"current":"R1_random"}')
    with pytest.raises(ValueError, match="线上"):
        sel.prepare(tmp_path, "R2")
    with pytest.raises(ValueError, match="轮次"):
        sel.prepare(tmp_path, "../R1")


def _predictor(root, rd):
    def fake_load(path, version):
        assert path == root and version == "R0"
        assert len(load_locked(sel.target(root, rd, "random"))["selected"]) == 8

        class Stub:
            def predict(self, image):
                return rows("钠 880mg 34%")
        return Stub()
    return fake_load


def test_two_pass_and_export(tmp_path, monkeypatch):
    root = tmp_path
    records = ingest(root, _inputs(root))
    monkeypatch.setattr(sel, "_gate", lambda *_: STATE)
    monkeypatch.setattr(sel, "load_model", _predictor(root, "R1"))
    log = sel.prepare(root, "R1")
    assert len(log["rows"]) == 24 and sel.prepare(root, "R1") == log
    with pytest.raises(ValueError, match="24"):
        sel.freeze(root, "R1")
    monkeypatch.setenv("NUTRILOOP_BLIND_PASSWORD", "test-only")
    with TestClient(create_app(root, "R1")) as private:
        assert private.get("/api/current").status_code == 401
        assert private.get("/api/current", auth=("review", "test-only")).status_code == 200
    monkeypatch.delenv("NUTRILOOP_BLIND_PASSWORD")
    with TestClient(create_app(root, "R1")) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/image/2").status_code == 409
        assert client.get("/api/image/1").content.startswith(b"\x89PNG")
        assert client.post("/api/submit", json={"number": 1, "phase": "observe"}).status_code == 403
        client.headers.update({"X-Nutri-Review": "1"})
        assert client.post("/api/ready", json={"number": 1, "phase": "rules"}).status_code == 409
        for n, i in enumerate(log["order"], 1):
            current = client.get("/api/current").json()
            assert current["phase"] == "observe" and current["number"] == n
            assert set(current) == {"round", "phase", "number", "total", "rows"}
            assert all(set(r) == {"row_label", "text", "bbox"} for r in current["rows"])
            action = dict(number=n, phase="observe")
            assert client.post("/api/ready", json=action).status_code == 200
            if n == 1:
                assert client.post("/api/submit", json=action).status_code == 409
            votes = dict(OK, sodium_row="数字错") if i.endswith("_1") else OK
            response = client.post("/api/submit", json=dict(action, basis="100g", verdicts=votes))
            assert response.status_code == 200
            assert ("rules" in response.json()) == (n == 24)
            assert client.post("/api/submit", json=action).status_code == 409
        for n in range(1, 25):
            current = client.get("/api/current").json()
            assert current["phase"] == "rules" and current["rules"]["sodium_row"]["delta"] == 10
            action = dict(number=n, phase="rules")
            assert client.post("/api/ready", json=action).status_code == 200
            response = client.post("/api/submit", json=action)
            assert response.status_code == 200
        assert response.json()["phase"] == "done"
    with patch.object(sel, "_gate", return_value=dict(STATE, model_version="stale")):
        with pytest.raises(ValueError, match="部署"):
            sel.freeze(root, "R1")
    selected = sel.freeze(root, "R1")
    assert sel.load_union(root, "R1") == selected == sel.freeze(root, "R1")
    assert len({v["image_id"] for v in selected}) == len(selected)
    feedback = load_locked(sel.target(root, "R1", "feedback"))
    assert len(feedback["scores"]) == 24 and feedback["screening_s"] > 0
    assert all(i.endswith("_1") for i in feedback["selected"])
    assert len(selected) == 16 - len(feedback["intersection"])
    assert all(v["model_version"] == "R0" and v["rows"] == log["rows"][v["image_id"]] for v in selected)

    from backend import store
    from scripts.queue_ops import stage_union
    store.init_db(root)
    (root / "registry/model_registry.json").write_text(json.dumps({"R0": {"thresholds": TH}}))
    assert stage_union(root, "R1") == stage_union(root, "R1") == len(selected)
    with store.database(root) as db:
        assert db.execute("SELECT COUNT(*) FROM ls_tasks").fetchone()[0] == len(selected)
        assert all(r["model_version"] == "R0" for r in db.execute("SELECT * FROM predictions"))

    tasks, approvals = _mock_ls(records)
    remote = {}

    class SimulatedLS:
        def lookup(self, ext):
            return remote.get(ext)

        def import_task(self, task):
            item = tasks[task["data"]["image_id"]]
            item.update(task)
            remote[task["data"]["external_id"]] = item

    store.Synchronizer(root, SimulatedLS(), "http://test.invalid").retry()
    assert len(remote) == len(selected)
    assert store.counts(root) == {"pending_review": len(selected), "pending_sync": 0}
    assert all(t["predictions"][0]["model_version"] == "R0" for t in remote.values())
    union_ids = {a["image_id"] for a in selected} | set(roster(root, "R0"))
    for t in tasks.values():
        t["annotations"][0]["lead_time"] = 3.0
    chosen = [tasks[i] for i in sorted(union_ids)]
    approve(root, chosen, [approvals[i] for i in sorted(union_ids)])
    cold = [tasks[i] for i in roster(root, "R0")]
    publish(root, "R0", cold)
    for version in ("R1_feedback", "R1_random"):
        assert len(roster(root, version)) == 32
        assert publish(root, version, chosen, filter_union=True)["image_count"] == 32
    path = root / "ls.json"
    path.write_text(json.dumps(chosen))
    timing = sel.labor(root, "R1", path)
    assert timing["union_s"] == len(selected)*3 and timing["branches"]["feedback"]["seconds"] == 24

    plan = sel.target(root, "R1", "random")
    plan.chmod(0o644)
    plan.write_bytes(plan.read_bytes() + b" ")
    with pytest.raises(ValueError, match="摘要锁"):
        sel.load_union(root, "R1")


def test_three_round_inheritance(tmp_path, monkeypatch):
    ingest(tmp_path, _inputs(tmp_path))
    monkeypatch.setattr(sel, "_gate", lambda *_: STATE)
    previous = {k: set(roster(tmp_path, "R0")) for k in ("feedback", "random")}
    for n, rd in enumerate(sel.ROUNDS, 1):
        monkeypatch.setattr(sel, "load_model", _predictor(tmp_path, rd))
        sel.prepare(tmp_path, rd)
        page = sel.BlindReview(tmp_path, rd)
        for phase in ("observe", "rules"):
            for i in range(1, 25):
                page.ready(i, phase)
                page.submit(i, phase, "100g", OK)
        sel.freeze(tmp_path, rd)
        for branch in previous:
            selected = roster(tmp_path, f"{rd}_{branch}")
            assert len(selected) == 24 + 8*n
            assert previous[branch].issubset(selected)
            assert len({selected[i]["product_id"] for i in set(selected)-previous[branch]}) == 8
            previous[branch] = set(selected)


def test_rejected_feedback_still_uses_live_r0(tmp_path, monkeypatch):
    reg = tmp_path / "registry"
    dump_locked(reg / "loop_check.json", {"passed": True})
    state = dict(STATE, current="R0", deployment_version="R0", effective_at="fixture")
    (reg / "deployment_state.json").write_text(json.dumps(state))
    entries = {v: dict(model_version=v, dataset_version=v, manifest_sha256="fixture",
                       train_config_path="config.json", config_sha256="test", backend="native",
                       git_commit="fixture", weights={}, thresholds=TH)
               for v in ("R0", "R1_feedback", "R1_random")}
    (reg / "model_registry.json").write_text(json.dumps(entries))
    history = [{"version": v, "passed": False, "validation": {"identity": sel.run_identity(entries[v])}}
               for v in ("R1_feedback", "R1_random")]
    path = reg / "gate_history.json"
    path.write_text(json.dumps(history))
    monkeypatch.setattr(sel, "is_approved", lambda root, version: version == "R0")
    with patch("scripts.train_baseline_and_round.verify_run", side_effect=lambda root, v: entries[v]):
        assert sel._gate(tmp_path, "R2")["model_version"] == "R0"
        path.write_text(json.dumps(history[:1]))
        with pytest.raises(ValueError, match="R1_random"):
            sel._gate(tmp_path, "R2")
