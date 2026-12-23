"""只用合成图与虚构标注测试参考材料隔离，不连接外部服务。"""
from collections import defaultdict
import csv
import json
import secrets

import pytest
from PIL import Image

from scripts.annotation_study import plan
from scripts.compare_val import compare
from scripts.export_snapshot import parse_rows
from scripts.ingest_and_split import R0_PRELABEL, dump_locked, ingest, load_locked, sha
from scripts.prefill_r0 import VERSION, prepare
from scripts.reference_tools import csv_rows, member, new_output, private_dir
from tests.test_data import _mock_ls, _results
from tests.test_off_rounds import public_val
from tests.test_r0_prelabel import sheet


@pytest.fixture
def materials(tmp_path, monkeypatch):
    monkeypatch.setenv("LS_ASSET_BASE", "http://127.0.0.1:8888")
    monkeypatch.setenv("LS_ASSET_KEY", secrets.token_hex(32))
    root, refs = tmp_path / "app", tmp_path / "refs"
    root.mkdir()
    refs.mkdir()
    records, _ = public_val()
    records[0]["masks"] = "[[20,9,22,11]]"
    source, items, evaluation = [], {}, []
    for n, record in enumerate(records):
        key, name = record["image_id"], record["file"]
        Image.new("RGB", (120, 100), (n, 43, 9)).save(root / name)
        if record["round"] not in ("R0", "val_fixed"):
            continue
        raw = (root / name).read_bytes()
        (refs / name).write_bytes(raw)
        ref = dict(image_id=key, sha256=sha(raw), barcode=record["barcode"], width=120, height=100)
        if record["round"] == "R0":
            record.update(pre_read="yes", r0_prelabel=R0_PRELABEL + sha(raw))
            source.append(dict(ref, draft_file=name, source_id=record["product_id"], source_url=record["source_url"]))
            items[key] = dict(image_id=key, source_sha256=sha(raw), ai_review_prediction={"result": _results()})
        else:
            evaluation.append(dict(ref, file=name, rows=parse_rows(_results(), 120, 100), basis=record["basis"]))
    with (refs / "source.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(source[0]))
        writer.writeheader()
        writer.writerows(source)
    (refs / "draft").mkdir()
    bundle = dict(status="draft_not_ground_truth", version=VERSION, items=items)
    (refs / "draft" / "items.json").write_text(json.dumps(bundle))
    (refs / "index.html").write_text('<script type="application/json" id="seed">' + json.dumps(evaluation) + '</script>')
    photos = sheet(root, records)
    return root, refs, photos, ingest(root, photos)


def test_r0_after_all_first_drafts(materials):
    root, refs, _, parts = materials
    scratch = root / "scratch"
    study, output = scratch / "study", scratch / "R0-prefill.json"
    grouped = defaultdict(list)
    for identity in plan(root, study, 42):
        key = identity["image_id"]
        group = identity["batch"] + identity["worker"]
        task = _mock_ls([next(r for r in parts if r["image_id"] == key)])[0][key]
        task["data"].update(identity, study=True)
        grouped[group].append(task)
    files = [scratch / (g + "-first.json") for g in grouped]
    for path, jobs in zip(files, grouped.values(), strict=True):
        dump_locked(path, jobs)
    # 计时未完成或手工项目含预测时，不允许读取私有材料。
    with pytest.raises(ValueError, match="不齐"):
        prepare(root, refs / "absent", study, files[:-1], output)
    bad = scratch / "bad.json"
    grouped["A1"][0]["predictions"] = [{}]
    dump_locked(bad, grouped["A1"])
    with pytest.raises(ValueError, match="纯手工"):
        prepare(root, refs / "absent", study, [bad, *files[1:]], output)
    count, skipped = prepare(root, refs, study, files, output)
    assert count == 71 and len(skipped) == 1 and "行内像素" in skipped[0]
    jobs = load_locked(output)
    assert len(jobs) == 24 and all("annotations" not in t for t in jobs)
    assert all("study" not in t["data"] and "/assets/" in t["data"]["image"] for t in jobs)
    with pytest.raises(FileExistsError):
        prepare(root, refs, study, files, output)
    (root / "data_assets/snapshots/R0").mkdir(parents=True)
    with pytest.raises(ValueError, match="快照"):
        prepare(root, refs, study, files, scratch / "another.json")


def test_val_after_independent_submission_only(materials):
    root, refs, photos, parts = materials
    scratch = root / "scratch"
    first, out = scratch / "first.json", scratch / "diff.csv"
    tasks = list(_mock_ls([r for r in parts if r["split"] == "val_fixed"])[0].values())
    dump_locked(first, tasks)
    tasks[0]["annotations"][0]["was_cancelled"] = True
    dump_locked(scratch / "cancelled.json", tasks)
    with pytest.raises(ValueError, match="缺少"):
        compare(root, refs / "absent", scratch / "cancelled.json", photos, out)
    tasks[0]["predictions"] = [{}]
    dump_locked(scratch / "predicted.json", tasks)
    with pytest.raises(ValueError, match="无预标注"):
        compare(root, refs / "absent", scratch / "predicted.json", photos, out)
    assert compare(root, refs, first, photos, out) == 18
    assert all(r["same_text"] == "yes" and float(r["overlap_iou"]) == 1 for r in csv_rows(out))
    frozen = root / "data_assets/ground_truth_eval/val_fixed.json"
    frozen.parent.mkdir(parents=True, exist_ok=True)
    frozen.touch()
    with pytest.raises(ValueError, match="冻结"):
        compare(root, refs, first, photos, scratch / "again.csv")


def test_material_boundaries(tmp_path):
    (tmp_path / "public").mkdir()
    (tmp_path / "outside").touch()
    with pytest.raises(ValueError):
        private_dir(tmp_path, tmp_path / "public")
    with pytest.raises(ValueError):
        new_output(tmp_path, tmp_path / "public/file.csv", ".csv")
    with pytest.raises(ValueError):
        member(tmp_path / "public", "../outside")
