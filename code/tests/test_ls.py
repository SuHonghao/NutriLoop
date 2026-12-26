"""全程使用临时合成图片和 HTTP 替身。不得接触真实 Label Studio 或训练模型。"""
from __future__ import annotations

import json
import os
from copy import deepcopy
from io import BytesIO
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from xml.etree.ElementTree import fromstring

import pytest

from backend.store import (Synchronizer, counts, database, enqueue, init_db, prediction, snapshot)
from ml_backend.server import Assets, dispatch
from scripts.annotation_study import plan
from scripts.export_snapshot import LABELS, approve, parse_rows, publish
from scripts.ingest_and_split import ingest, load_locked
from scripts.ls_api_client import LSClient, build_task, matches, prepare, send_once
from tests.test_data import _inputs

BASE = "http://127.0.0.1:9091"
URL = "http://127.0.0.1:8085"
TEST_ENV = {"LS_ASSET_BASE": BASE, "LS_ASSET_KEY": "fixture-" * 5,
            "LS_URL": URL, "LS_TOKEN": "fixture", "LS_PROJECT_ID": "21"}


def _rows():
    return [dict(row_label=k, text=t, bbox=[12, 5 + j * 30, 108, 25 + j * 30],
                 det_conf=None, rec_conf=0.85)
            for j, (k, t) in enumerate(zip(LABELS, ("能量 840千焦 10%", "蛋白质 6克 10%", "钠 680毫克 34%")))]


def test_prediction_geometry_and_empty():
    task = build_task(BASE + "/a", "a", "hash_v0", "v0", _rows(), 120, 100)
    result = task["predictions"][0]["result"]
    rows = parse_rows(result[::-1], 120, 100)
    assert [(r["bbox"], r["text"]) for r in rows] == [(r["bbox"], r["text"]) for r in _rows()]
    remote = deepcopy(task)
    remote["id"] = 8
    remote["predictions"][0]["result"].reverse()
    assert matches(remote, task)
    remote["predictions"][0]["result"][0]["value"]["text"] = ["抄错"]
    assert not matches(remote, task)
    empty = build_task(BASE + "/b", "b", "hash_v0", "v0", [], 120, 100)
    assert matches({"id": 42, **empty}, empty)
    assert not matches({"id": 42, "data": empty["data"]}, empty)
    with pytest.raises(ValueError):
        build_task(BASE, "a", "hash_v0", "v0", [{"row_label": "energy_row", "bbox": [-1, 2, 3, 4]}], 120, 100)


class SimulatedLS:
    """公开 API 的 JSON 往返。分页返回 7 条，以检验短页与总数。"""
    def __init__(self):
        self.jobs = []
        self.posts = 0
        self.lose_response = False

    def open(self, request, timeout):
        assert request.headers["Authorization"] == "Token fixture"
        u = urlsplit(request.full_url)
        assert u.netloc == "127.0.0.1:8085" and timeout > 0
        if request.method == "POST":
            payload = json.loads(request.data)
            if u.path == "/api/projects/":
                config = fromstring(payload["label_config"])
                assert config.find("RectangleLabels").attrib["canRotate"] == "false"
                assert config.find("Image").attrib["rotateControl"] == "false"
                assert config.find("TextArea").attrib["perRegion"] == "true"
                return BytesIO(b'{"id":21}')
            if u.path == "/api/ml/":
                assert payload["project"] == 21 and payload["url"].endswith(":9090")
                return BytesIO(b'{"id":15}')
            assert u.path == "/api/projects/21/import"
            self.posts += 1
            for task in payload:
                self.jobs.append(dict(task, id=len(self.jobs) + 1, project=21, annotations=[]))
            if self.lose_response:
                self.lose_response = False
                raise TimeoutError
            return BytesIO(b'{"import_id":100}')
        assert u.path == "/api/tasks/"
        params = parse_qs(u.query)
        assert params["project"] == ["21"] and params["fields"] == ["all"]
        start = (int(params["page"][0]) - 1) * 7
        data = {"total": len(self.jobs), "tasks": self.jobs[start:start + 7]}
        return BytesIO(json.dumps(data).encode())


def test_import_export_review_and_masks(tmp_path):
    root = tmp_path
    ingest(root, _inputs(root))
    remote = SimulatedLS()
    with patch.dict(os.environ, TEST_ENV, clear=True), patch(
            "ml_backend.server.cold_predict", side_effect=lambda _: _rows()) as predictor:
        client = LSClient.from_env()
        client._opener = remote
        assert client.create_project("合成测试")["id"] == 21
        assert client.attach_ml("http://127.0.0.1:9090")["id"] == 15
        assets = Assets(root, "R0_train")
        assert dispatch(assets, "ml", "GET", "/health", {})["status"] == "UP"
        assert dispatch(assets, "ml", "POST", "/setup", {})["model_version"] == "cold"
        req = assets.task("P01_1")
        result = dispatch(assets, "ml", "POST", "/predict", {"tasks": [req]})
        assert result["results"] == req["predictions"]
        stale = deepcopy(req)
        stale["data"]["image"] = "http://invalid.example/a.png"
        with pytest.raises(ValueError):
            dispatch(assets, "ml", "POST", "/predict", {"tasks": [stale]})
        with pytest.raises(KeyError):
            dispatch(assets, "assets", "GET", "/assets/../../registry/feedback_queue.db", {})
        assert dispatch(assets, "assets", "GET", assets.paths["P01_1"], {}).startswith(b"\x89PNG")
        with pytest.raises(ValueError):
            Assets(root, "candidates_R1_R3")
        test_vault = Assets(root, "locked_test")
        with pytest.raises(KeyError):
            test_vault.image(assets.paths["P01_1"])
        with pytest.raises(ValueError):
            test_vault.predict([req])
        wait_count = predictor.call_count
        assert prepare(root, "val_fixed", root / "val.json") == 6
        assert predictor.call_count == wait_count
        assert all("predictions" not in t for t in load_locked(root / "val.json"))
        plan(root, root / "study", 42)
        assert prepare(root, "R0_train", root / "manual.json", root / "study", "1", "manual") == 10
        assert predictor.call_count == wait_count
        assert prepare(root, "R0_train", root / "assisted.json", root / "study", "2", "assisted") == 10
        assert predictor.call_count == wait_count + 10
        elapsed = load_locked(root / "assisted.timing.json")
        assert len(elapsed) == 10 and all(r["ocr_wall_seconds"] >= 0 for r in elapsed)
        assert not (root / "manual.timing.json").exists()
        assert prepare(root, "R0_train", root / "r0.json") == 24
        pending = load_locked(root / "r0.json")
        remote.lose_response = True
        assert send_once(client, root, pending, timeout=0) == 24
        assert send_once(client, root, pending, timeout=0) == 24
        assert remote.posts == 1
        last = client.lookup(pending[-1]["data"]["external_id"])
        assert last["id"] == 24 and matches(last, pending[-1])
        assert client.lookup("不存在") is None
        decisions = []
        for job in remote.jobs:
            aid = job["id"] + 220
            job["annotations"] = [dict(id=aid, was_cancelled=False, completed_by=4,
                                       result=deepcopy(job["predictions"][0]["result"]))]
            decisions.append(dict(image_id=job["data"]["image_id"], task_id=job["id"],
                                  annotation_id=aid, reviewer="合成复核"))
        assert client.export(root / "adjudicated.json") == 24
        exports = load_locked(root / "adjudicated.json")
        assert approve(root, exports, decisions) == 24
        assert publish(root, "R0", exports)["row_count"] == 72
        assert counts(root)["pending_review"] == 0
        closed = root / "data_assets/ground_truth_eval/locked_test.json"
        closed.parent.mkdir(parents=True, exist_ok=True)
        closed.write_text("[]")
        with pytest.raises(PermissionError):
            test_vault.image(next(iter(test_vault.index)))
        remote.jobs.append(deepcopy(remote.jobs[-1]) | {"id": 99})
        with pytest.raises(RuntimeError, match="重复"):
            client.lookup(last["data"]["external_id"])


def test_sync_recovers_lost_response(tmp_path):
    raw = (_inputs(tmp_path).parent / "P01_1.png").read_bytes()
    init_db(tmp_path)
    pid = snapshot(tmp_path, raw, [], "R0", {"det": .5, "rec": .5}, "100g")
    with database(tmp_path, True) as db:
        ext = enqueue(db, prediction(db, pid))
    remote = SimulatedLS()
    remote.lose_response = True
    client = LSClient(URL, 21, "fixture")
    client._opener = remote
    sync = Synchronizer(tmp_path, client, "http://127.0.0.1:8080")
    sync.sync(ext)
    assert counts(tmp_path) == {"pending_sync": 1, "pending_review": 0}
    sync.retry()
    assert counts(tmp_path) == {"pending_sync": 0, "pending_review": 1}
    assert remote.posts == 1 and remote.jobs[0]["predictions"][0]["result"] == []
    assert client.export(tmp_path / "loop.json", external_id=ext) == 1
    record = dict(image_id=ext.split("_")[0], image_sha256=ext.split("_")[0], model_version="R0",
                  rows=[], width=120, height=100)
    with patch("scripts.select_round.load_union", return_value=[record]):
        remote.jobs.append({"data": {"external_id": "unrelated"}, "id": 2, "project": 21})
        assert client.export(tmp_path / "union.json", root=tmp_path, round_id="R1") == 1
        remote.jobs[0]["predictions"][0]["model_version"] = "R3_feedback"
        with pytest.raises(ValueError, match="快照不同"):
            client.export(tmp_path / "wrong.json", root=tmp_path, round_id="R1")


def test_no_credentials_and_unknown_delivery(tmp_path):
    with patch.dict(os.environ, {}, clear=True):
        assert LSClient.from_env() is None
    with patch.dict(os.environ, {"LS_URL": URL}, clear=True):
        with pytest.raises(ValueError):
            LSClient.from_env()
    remote = SimulatedLS()
    client = LSClient(URL, 21, "fixture")
    client._opener = remote
    tasks = [build_task(BASE + "/one.png", "a", "example", "v1", _rows(), 120, 100)]
    with patch.object(client, "import_batch", side_effect=TimeoutError) as upload:
        for _ in range(2):
            with pytest.raises(RuntimeError, match="未重复投递"):
                send_once(client, tmp_path, tasks, timeout=0)
        assert upload.call_count == 1


def test_pat_exchange_and_cache():
    client = LSClient(URL, 21, "refresh-test", auth="PAT")
    with patch.object(client._opener, "open", side_effect=[
            BytesIO(b'{"access":"short-test"}'), BytesIO(b'{"tasks":[]}'),
            BytesIO(b'{"tasks":[]}')]) as opener:
        assert client.lookup("id-1") is None
        assert client.lookup("id-2") is None
        first, second, third = [call.args[0] for call in opener.call_args_list]
        assert first.full_url == URL + "/api/token/refresh"
        assert "Authorization" not in first.headers
        assert second.headers["Authorization"] == third.headers["Authorization"] == "Bearer short-test"
