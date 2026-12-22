"""只使用 tmp_path 下的像素合成图与虚构任务，禁止读写正式照片。"""
from __future__ import annotations

import csv
import json
import sqlite3
from copy import deepcopy
from io import BytesIO
from unittest.mock import patch

import pytest
from PIL import Image

from core.desensitizer import sanitize
from scripts.annotation_study import plan, summarize
from scripts.export_snapshot import (LABELS, approve, load_truth, parse_rows, preview, publish,
                                     roster, verify_snapshot)
from scripts.fetch_openfoodfacts_cn import candidate, collect
from scripts.ingest_and_split import FIELDS, dump_locked, ingest, load_partitions, template_rows


def _inputs(root):
    source = root / "incoming"
    source.mkdir()
    sheet = source / "photos.csv"
    with sheet.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for idx, r in enumerate(template_rows()):
            r.update(basis="100g",material=("纸盒", "曲面瓶", "软袋")[idx % 3],
                     lighting=("室内", "自然光")[idx % 2],
                     angle_deg=20 if r["condition"] == "tilt" else 0, verified="yes")
            r["file"] = r["image_id"] + ".png"
            Image.new("RGB", (120, 100), (idx, 60, 90)).save(source / r["file"])
            writer.writerow(r)
    return sheet


def _results():
    results = []
    for idx, (label, text) in enumerate(zip(LABELS, ("能量 840千焦 10%", "蛋白质 6克 10%", "钠 680毫克 34%"))):
        results += [dict(type="rectanglelabels", id=label, original_width=120, original_height=100,
                         value=dict(x=10, y=5 + idx * 30, width=80, height=20,
                                    rotation=0, rectanglelabels=[label])),
                    dict(type="textarea", id=label, value={"text": [text]})]
    return results


def _mock_ls(records):
    tasks, decisions = {}, {}
    for idx, r in enumerate(records, 1):
        i = r["image_id"]
        data = dict(image_id=i, product_id=r["product_id"], image_sha256=r["image_sha256"],
                    external_id=r["image_sha256"] + "_cold")
        ann = dict(id=idx + 300, was_cancelled=False, result=_results(), completed_by=1)
        tasks[i] = dict(id=idx, data=data, annotations=[ann], predictions=[])
        decisions[i] = dict(image_id=i, task_id=idx, annotation_id=ann["id"], reviewer="test-only")
    return tasks, decisions


def _freeze_mock_selections(root, records):
    for branch, which in (("feedback", "_1"), ("random", "_2")):
        cumulative = [r["image_id"] for r in records if r["round"] == "R0"]
        for rd in ("R1", "R2", "R3"):
            selected = [r["image_id"] for r in records
                        if r["round"] == rd and r["image_id"].endswith(which)]
            cumulative += selected
            name = f"{rd}_{branch}"
            dump_locked(root / f"data_assets/selections/{name}.json",
                        dict(version=name, selected=selected, cumulative=cumulative,
                             reasons={i: branch for i in selected}, created_at="test-only"))


def test_tc07(tmp_path):
    """双分支、外部分区、取消、旋转、同商品衍生图、复核后篡改及四轮计数。"""
    root = tmp_path
    records = ingest(root, _inputs(root))
    tasks, decisions = _mock_ls(records)
    _freeze_mock_selections(root, records)
    f1 = set(roster(root, "R1_feedback"))
    r1 = set(roster(root, "R1_random"))
    r0 = set(roster(root, "R0"))
    jobs = [tasks[i] for i in sorted(f1)]
    for outside in (sorted(r1 - f1)[0], next(iter(roster(root, "val_fixed"))),
                    next(iter(roster(root, "locked_test")))):
        with pytest.raises(ValueError, match=outside):
            publish(root, "R1_feedback", jobs + [tasks[outside]])
    with pytest.raises(ValueError, match="无唯一已同步"):
        publish(root, "R1_feedback", jobs)
    all_training = set(roster(root, "R3_feedback")) | set(roster(root, "R3_random"))
    approve(root, [tasks[i] for i in all_training], [decisions[i] for i in all_training])
    unselected = sorted(set(r["image_id"] for r in records if r["round"] == "R1")
                        - (r1 | f1))[0]
    with pytest.raises(ValueError, match="未入选并集"):
        approve(root, [tasks[unselected]], [decisions[unselected]])
    sample = sorted(f1 - r0)[0]
    bad = tasks[sample]
    original = deepcopy(bad)
    ann_id = str(original["annotations"][0]["id"])
    test_product = next(iter(roster(root, "locked_test").values()))["product_id"]
    for key in ("was_cancelled", "rotation", "product_id", "text", "draft"):
        bad.clear()
        bad.update(deepcopy(original))
        entry = bad["annotations"][0]
        if key == "was_cancelled":
            entry["was_cancelled"] = True
        elif key == "rotation":
            entry["result"][0]["value"]["rotation"] = 7
        elif key == "product_id":
            bad["data"]["product_id"] = test_product
        elif key == "draft":
            bad["data"]["study"] = True
        else:
            entry["result"][1]["value"]["text"] = ["能量 999千焦 10%"]
        with pytest.raises(ValueError, match=sample + ".*" + ann_id):
            publish(root, "R1_feedback", jobs)
    bad.clear()
    bad.update(original)
    with sqlite3.connect(root / "registry/feedback_queue.db") as db:
        db.execute("UPDATE ls_tasks SET sync_status='pending_sync' WHERE ls_task_id=?",
                   (str(bad["id"]),))
        db.commit()
        with pytest.raises(ValueError, match=sample):
            publish(root, "R1_feedback", jobs)
        db.execute("UPDATE ls_tasks SET sync_status='synced' WHERE ls_task_id=?",
                   (str(bad["id"]),))
    assert not (root / "data_assets/snapshots/R1_feedback").exists()
    assert publish(root, "R0", [tasks[i] for i in sorted(r0)])["row_count"] == 72
    for name in ("feedback", "random"):
        counts = [len(verify_snapshot(root, "R0")["images"])]
        for n in range(1, 4):
            version = f"R{n}_{name}"
            ids = set(roster(root, version))
            if name == "random":
                union = ids | set(roster(root, f"R{n}_feedback"))
                result = publish(root, version, [tasks[i] for i in union], filter_union=True)
            else:
                result = publish(root, version, [tasks[i] for i in ids])
            assert {r["image_id"] for r in result["images"]} == ids
            assert result["row_count"] == 3 * len(ids)
            counts.append(len(result["images"]))
        assert counts == [24, 32, 40, 48]
    target = root / "data_assets/snapshots/R0"
    yolo = (target / "yolo/labels/P01_1.txt").read_text().splitlines()
    assert len(yolo) == 3 and list(map(float, yolo[0].split())) == [0, .5, .15, .8, .2]
    crop = target / "paddle_rec/images/P01_1_energy_row.png"
    with Image.open(crop) as im:
        assert im.size == (96, 20) and im.getpixel((0, 0)) == (0, 60, 90)
    preview(root, "R0", root / "inspect", 1)
    assert "能量" in (root / "inspect/index.html").read_text()
    with pytest.raises(FileExistsError):
        publish(root, "R0", [tasks[i] for i in r0])
    (target / "yolo/images/extra.png").write_bytes(b"x")
    with pytest.raises(ValueError, match="摘要不符"):
        verify_snapshot(root, "R0")
    selection = root / "data_assets/selections/R2_feedback.json"
    selection.chmod(0o644)
    selection.write_text("{}")
    with pytest.raises(ValueError, match="摘要锁"):
        verify_snapshot(root, "R3_feedback")


def test_eval_freeze_and_abba(tmp_path):
    root = tmp_path
    records = ingest(root, _inputs(root))
    assert len(load_partitions(root)) == 150
    tasks, decisions = _mock_ls(records)
    for split, count in (("R0", 24), ("val_fixed", 6), ("locked_test", 48)):
        ids = list(roster(root, split))
        jobs = [tasks[i] for i in ids]
        approve(root, jobs, [decisions[i] for i in ids])
        publish(root, split, jobs)
        if split == "locked_test":
            with pytest.raises(ValueError, match="终局尚未冻结"):
                load_truth(root, split)
            # 只在本测试的临时目录内模拟终局冻结后存在的两份摘要。
            dump_locked(root / "registry/final_freeze.json", {"locks": {
                "truth": (root / "data_assets/ground_truth_eval/locked_test.json.sha256").read_text().strip(),
                "partition": (root / "registry/locked_test_lock.json.sha256").read_text().strip()}})
        if split != "R0":
            assert len(load_truth(root, split)) == count
    study = root / "study"
    assignments = plan(root, study, 77)
    assert len(assignments) == 40
    assert len({r["image_id"] for r in assignments}) == 20
    a, b = [{r["product_id"] for r in assignments if r["batch"] == batch} for batch in "AB"]
    assert len(a) == len(b) == 4 and not a & b
    drafts = []
    for w in ("1", "2"):
        file = study / f"worker_{w}.csv"
        with file.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        with file.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            for ix, r in enumerate(rows):
                draft = deepcopy(tasks[r["image_id"]])
                draft["id"] = 700 + len(drafts)
                ann = draft["annotations"][0]
                ann["id"] += 1000
                if ix == 0:
                    ann["result"] = ann["result"][2:]
                drafts.append(draft)
                r.update(task_id=draft["id"], annotation_id=ann["id"],
                         elapsed_seconds=1 + ix, wait_seconds=0)
                writer.writerow(r)
    result = summarize(root, study, drafts)
    for row in result["summary"].values():
        assert row["rows"] == 60 and row["missing"] == 1 and row["exact"] == 59
    path = root / "data_assets/ground_truth_eval/locked_test.json"
    path.chmod(0o644)
    path.write_text("[]")
    with pytest.raises(ValueError, match="摘要锁"):
        load_truth(root, "locked_test")


def test_sanitize_and_invalid_labels():
    image = Image.new("RGB", (90, 20), "white")
    exif = image.getexif()
    exif[274] = 6
    stream = BytesIO()
    image.save(stream, format="JPEG", exif=exif)
    image = Image.open(BytesIO(sanitize(stream.getvalue(), [(1, 2, 4, 8)])))
    assert not image.getexif() and image.size == (20, 90)
    assert image.getpixel((2, 2)) == (0, 0, 0) and image.getpixel((4, 8)) == (255, 255, 255)
    with pytest.raises(ValueError):
        sanitize(stream.getvalue(), [(-1, 1, 5, 4)])
    for idx, key, val in [(0, "x", -2), (2, "height", 90), (1, "text", [" "]),
                          (5, "text", ["a", "b"]), (4, "rectanglelabels", ["energy_row"])]:
        rows = _results()
        rows[idx]["value"][key] = val
        with pytest.raises(ValueError):
            parse_rows(rows, 120, 100)


def test_reject_repeated_and_off_candidate(tmp_path):
    sheet = _inputs(tmp_path)
    (sheet.parent / "P50_1.png").write_bytes((sheet.parent / "P01_1.png").read_bytes())
    with pytest.raises(ValueError, match="完全重复"):
        ingest(tmp_path, sheet)
    assert not (tmp_path / "registry/locked_test_lock.json").exists()
    assert candidate(dict(code=1234, lang="en"))["status"] == "no_chinese_hint"
    off = dict(code="1234", selected_images={"nutrition": {"display": {
        "zh": "https://images.openfoodfacts.org/images/products/1234/nutrition_zh.1.400.jpg"}}})
    assert candidate(off)["status"] == "needs_manual_review"


def test_partial_preview(tmp_path):
    sheet = _inputs(tmp_path)
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with sheet.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows[:2])
    shots = ingest(tmp_path, sheet, preview_dir=tmp_path / "preview")
    assert len(shots) == 2 and (tmp_path / "preview/P01_1.png").exists()
    assert not (tmp_path / "registry").exists() and not (tmp_path / "data_assets").exists()
    with pytest.raises(ValueError, match="应有"):
        ingest(tmp_path, sheet)


def test_off_pages_synthetic_only(tmp_path):
    """所有 API 调用拦截在进程内。无外网请求。"""
    stream = BytesIO()
    Image.new("RGB", (50, 50), "white").save(stream, format="JPEG")
    product = {"code": "1234", "lang": "zh", "product_name": "=1+1",
               "image_nutrition_url": "https://images.openfoodfacts.org/images/products/1234/photo.jpg"}
    products = [product, product, dict(product, code="1235"), dict(product, code="1236")]
    with patch("scripts.fetch_openfoodfacts_cn.time.sleep"), patch(
            "scripts.fetch_openfoodfacts_cn.fetch",
            side_effect=[json.dumps({"products": products}).encode(),
                         stream.getvalue(), stream.getvalue(), b"broken", b'{"products":[]}']) as get:
        collect(tmp_path / "candidates", "test@example.com", 2, 3)
    assert "page=2" in get.call_args.args[1]
    with (tmp_path / "candidates/candidates.csv").open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    assert [r["status"] for r in records[:3]] == [
        "needs_manual_review", "duplicate_product", "duplicate_image"]
    assert records[3]["status"].startswith("fetch_failed")
    assert records[0]["name"] == "'=1+1"
    assert len(list((tmp_path / "candidates").glob("*.jpg"))) == 1

def test_basis_identity(tmp_path):
    from scripts.ingest_and_split import check_records
    sample=[dict(r,split="R0_train",material="硬纸盒",lighting="室内",angle_deg="20",
                 basis="serving",serving_size="25",serving_unit="g") for r in list(template_rows())[:3]]
    check_records(sample,partial=True)
    sample[0].update(serving_size="")
    with pytest.raises(ValueError,match="每份"):
        check_records(sample,partial=True)
    sample[0].update(serving_size="80")
    with pytest.raises(ValueError,match="同款"):
        check_records(sample,partial=True)
