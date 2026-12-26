"""离线发布交接测试。仅生成合成图、伪预测和模拟裁定，不使用项目数据、服务或训练。"""
import shutil
from unittest.mock import patch

import pytest
from PIL import Image

from scripts import select_round as sel
from scripts.export_snapshot import approve, publish, roster, verify_snapshot
from scripts.ingest_and_split import ingest, dump_locked, load_locked, sha
from scripts.ls_api_client import build_task
from tests.test_data import _mock_ls
from tests.test_off_rounds import fixture, _sheet
from tests.test_selection import OK, STATE, rows
from tools import publish_round as tool


def synthetic(tmp_path):
    data = fixture(20)
    for n, r in enumerate(data):
        if r["round"] == "R0":
            code = str(6800000000000 + n)
            r.update(product_id="fake" + code, source="public", barcode=code, pre_read="no",
                     license="test", source_url=f"https://images.openfoodfacts.org/images/products/{code}/1.jpg")
        Image.new("RGB", (120, 100), (n, 25, 40)).save(tmp_path / r["file"])
    src = tmp_path / "synthetic"
    records = ingest(src, _sheet(tmp_path, data))
    for r in records:
        if r["round"] not in ("R0", "R1", "R2", "R3"):
            (src / r["path"]).unlink()
    tasks, decisions = _mock_ls(records)
    for i, d in decisions.items():
        d["main_error"] = "未判定"
        tasks[i]["annotations"][0]["lead_time"] = 1.25
    old = sorted(roster(src, "R0"))
    batch = [[d[i] for i in old] for d in (tasks, decisions)]
    approve(src, *batch)
    publish(src, "R0", batch[0])
    for name, values in zip(tool.EXPORTS, batch):
        dump_locked(src / "scratch/R0" / name, values)
    return src


def fake_review(tmp_path, src, rd="R1", model="R0", shared=13):
    fake = type("Fake", (), {"predict": lambda self, img: rows()})()
    with patch.object(sel, "_gate", return_value=dict(STATE, model_version=model)), \
            patch.object(sel, "load_model", return_value=fake):
        sel.prepare(src, rd)
        review = sel.BlindReview(src, rd)
        draw = load_locked(sel.target(src, rd, "random"))["selected"]
        _, groups = sel.pool(src, rd)
        chosen = set(draw[:shared]) | {i for g in list(groups.values())[shared:] for i in g if i not in draw}
        while True:
            n, i, phase = review.active()
            if not i:
                break
            review.ready(n, phase)
            review.submit(n, phase, "100g", dict(OK, energy_row="数字错") if i in chosen else OK)
        union = sel.freeze(src, rd)
        assert len(union) == 40 - shared
    # 各轮均从 1 编号，模拟多个独立 LS 项目。
    tasks, decisions = _mock_ls(union)
    for entry in union:
        i = entry["image_id"]
        tasks[i].update(build_task("http://127.0.0.1/?signature=private-example", i,
                                  entry["image_sha256"] + "_" + model, model, entry["rows"], 120, 100))
        tasks[i]["annotations"][0].update(lead_time=1.5, completed_by=dict(id=1, email="private-example"))
        decisions[i].update(main_error="数字错", reviewer="private-example")
    out = tmp_path / (rd + "-review")
    files = {}
    for name, mapping in zip(tool.EXPORTS, (tasks, decisions)):
        files[name] = dump_locked(out / "exports" / name, list(mapping.values()))
    dump_locked(out / "receipt.json", dict(confirmed=True, round=rd, images=len(union),
                                           rows=3*len(union), files=files))
    return out


def test_three_rounds_and_rollback(tmp_path):
    src = synthetic(tmp_path)
    for r in roster(src, "R0").values():
        (src / r["path"]).unlink()  # 与去重复的 R0 交接包一致
    for rd, model, shared, count in [("R1", "R0", 13, 44), ("R2", "R1_feedback", 20, 64),
                                     ("R3", "R0", 0, 84)]:
        review = fake_review(tmp_path, src, rd, model, shared)
        dest = tmp_path / ("delta-" + rd)
        before = {f: sha(f.read_bytes()) for f in src.rglob("*") if f.is_file()}
        assert tool.run(src, tmp_path / "pending", dest, rd) == 2 and not dest.exists()
        assert tool.run(src, review, rd=rd) == 0 and not dest.exists()
        assert tool.run(src, review, dest, rd) == 0
        with pytest.raises(ValueError, match="尚不存在"):
            tool.run(src, review, dest, rd)
        assert {f: sha(f.read_bytes()) for f in src.rglob("*") if f.is_file()} == before
        assert not (dest / "registry").exists()
        assert all(b"private-example" not in f.read_bytes() for f in dest.rglob("*") if f.is_file())
        report = load_locked(dest / "publish.json")
        for name in tool.EXPORTS:
            path = dest / "scratch" / rd / name
            assert report[f"scratch/{rd}/{name}"] == sha(path.read_bytes())
        tasks = load_locked(dest / "scratch" / rd / "review.json")
        assert tasks[0]["id"] == 1 and tasks[0]["annotations"][0]["completed_by"] == 1
        assert tasks[0]["predictions"][0]["model_version"] == model
        assert "image" not in tasks[0]["data"]
        times = load_locked(sel.target(dest, rd, "labor"))
        assert times["union_count"] == 40-shared and times["union_s"] == 1.5*(40-shared)
        for name in ("data_assets", "scratch"):
            shutil.copytree(dest / name, src / name, dirs_exist_ok=True)
        for version in tool.branches(rd):
            snap = verify_snapshot(src, version)
            assert (snap["image_count"], snap["row_count"]) == (count, 3*count)


@pytest.mark.parametrize("error", ["wrong_hash", "bad_time", "bad_pred", "nonhuman", "no_approval",
                                    "missing_job", "bad_old", "metadata", "same_task_id", "other_round"])
def test_fail_closed(tmp_path, error):
    src = synthetic(tmp_path)
    review = fake_review(tmp_path, src)
    dest = tmp_path / "reject"
    receipt = load_locked(review / "receipt.json")
    path = review / "exports/review.json"
    if error == "bad_old":
        path = src / "scratch/R0/review.json"
    values = load_locked(path)
    if error == "wrong_hash":
        receipt["files"][path.name] = "0"*64
    elif error == "no_approval":
        receipt["confirmed"] = False
    elif error == "other_round":
        receipt["round"] = "R3"
    else:
        first = values[0]["annotations"][0]
        if error == "bad_time":
            first["lead_time"] = 0
        if error == "bad_pred":
            values[0]["predictions"][0]["result"][1]["value"]["text"] = ["wrong"]
        if error == "nonhuman":
            first["completed_by"] = None
        if error == "missing_job":
            values.pop()
        if error == "bad_old":
            first["result"][1]["value"]["text"] = ["wrong"]
        if error == "metadata":
            first["result"][1]["author"] = "private-example"
        if error == "same_task_id":
            values[0]["id"] = values[1]["id"]
        path.unlink()
        path.with_suffix(".json.sha256").unlink()
        receipt["files"][path.name] = dump_locked(path, values)
    (review / "receipt.json").unlink()
    (review / "receipt.json.sha256").unlink()
    dump_locked(review / "receipt.json", receipt)
    with pytest.raises(ValueError):
        tool.run(src, review, dest)
    assert not dest.exists()
