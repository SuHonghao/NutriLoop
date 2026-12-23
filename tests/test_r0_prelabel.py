"""预标注轨迹的隔离和摘要回归。只用虚构的 OFF 来源与合成图片。"""
import csv

from PIL import Image
import pytest

from scripts.ingest_and_split import (MATCHED_FIELDS, R0_PRELABEL, check_records, ingest,
                                       load_partitions, sha)
from scripts.export_snapshot import _check_images, approve, publish, roster, verify_snapshot
from tests.test_data import _mock_ls
from tests.test_off_rounds import fixture, public_cold


def sheet(tmp_path, rows):
    target = tmp_path / "trail.csv"
    with target.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=(*MATCHED_FIELDS, "r0_prelabel"), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return target


def test_prelabel_roundtrip(tmp_path):
    records = public_cold(20)
    for n, r in enumerate(records):
        path = tmp_path / r["file"]
        Image.new("RGB", (120, 100), (n, 27, 91)).save(path)
        if r["round"] == "R0" and n < 23:
            r.update(pre_read="yes", r0_prelabel=R0_PRELABEL + sha(path.read_bytes()))
    # 23 张有预标注，一张未试读的替换图。遮罩不应改变预标注保存的原图摘要。
    first = records[0]
    first["masks"] = "[[5,6,9,10]]"
    preview = ingest(tmp_path, sheet(tmp_path, [first]), preview_dir=tmp_path/"preview")
    assert preview[0]["r0_prelabel"] == first["r0_prelabel"]
    assert not (tmp_path / "registry").exists()
    parts = ingest(tmp_path, sheet(tmp_path, records))
    stored = load_partitions(tmp_path)
    assert sum(bool(r.get("r0_prelabel")) for r in stored) == 23
    assert all(not r.get("r0_prelabel") for r in stored if r["round"] != "R0")
    tasks, decisions = _mock_ls(parts)
    cold = roster(tmp_path, "R0")
    approve(tmp_path, [tasks[i] for i in cold], [decisions[i] for i in cold])
    publish(tmp_path, "R0", [tasks[i] for i in cold])
    images = verify_snapshot(tmp_path, "R0")["images"]
    saved = next(r for r in images if r["image_id"] == first["image_id"])
    assert saved["r0_prelabel"] == first["r0_prelabel"]
    assert saved["r0_prelabel"] != R0_PRELABEL + saved["image_sha256"]
    saved["r0_prelabel"] = ""
    with pytest.raises(ValueError, match="核验失败"):
        _check_images(tmp_path, images, cold)


@pytest.mark.parametrize("value", ["", "yes", "isolated", R0_PRELABEL + "abc", "other:" + "1"*64])
def test_unmarked_r0_refused(value):
    rows = public_cold()
    rows[0].update(pre_read="yes", r0_prelabel=value)
    with pytest.raises(ValueError, match="r0_prelabel"):
        check_records(rows)
    with pytest.raises(ValueError, match="r0_prelabel"):
        check_records(rows[:1], partial=True)


@pytest.mark.parametrize("rd", ["R0", "val_fixed", "R1", "R2", "R3", "locked_test"])
def test_prelabel_not_transferable(rd):
    records = public_cold()
    row = next(r for r in records if r["round"] == rd)
    row["r0_prelabel"] = R0_PRELABEL + "a"*64
    for flag in (["no"] if rd == "R0" else ["no", "yes"]):
        row["pre_read"] = flag
        with pytest.raises(ValueError, match="r0_prelabel|未试读"):
            check_records(records)


def test_no_prelabel_on_legacy_or_self():
    rows = fixture(12)
    rows[0].update(pre_read="yes", r0_prelabel=R0_PRELABEL + "a"*64)
    with pytest.raises(ValueError, match="r0_prelabel"):
        check_records(rows)
    rows[0]["r0_prelabel"] = ""
    with pytest.raises(ValueError, match="未试读"):
        check_records(rows)


def test_prelabel_must_match_photo(tmp_path):
    r = public_cold()[0]
    Image.new("RGB", (120, 100), "white").save(tmp_path/r["file"])
    r.update(pre_read="yes", r0_prelabel=R0_PRELABEL + "a"*64)
    with pytest.raises(ValueError, match="SHA-256"):
        ingest(tmp_path, sheet(tmp_path, [r]), preview_dir=tmp_path/"preview")
    assert not (tmp_path / "preview").exists()
    assert not (tmp_path / "registry").exists()
