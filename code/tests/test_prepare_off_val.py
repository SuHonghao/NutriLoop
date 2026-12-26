"""仅在临时目录验证候选文件的来源、复制及草稿。图片字节只用于摘要测试。"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.prepare_off_val import TEMPLATE, prepare_off_val


def _metadata(folder, entries):
    with (folder / "off_metadata.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(entries[0]))
        w.writeheader()
        w.writerows(entries)


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def candidates(tmp_path):
    folder = tmp_path / "公开图 候选"
    folder.mkdir()
    entries = []
    for i, code in enumerate(["6922255451427", "00123456", "0123456789012",
                               "2100000000011", "2100000000028", "2100000000035"]):
        padded = code.zfill(13)
        path = "/".join((padded[:3], padded[3:6], padded[6:9], padded[9:]))
        url = (f"https://images.openfoodfacts.org/images/products/{path}/nutrition_zh.8.full.jpg"
               if i >= 2 else f"https://openfoodfacts-images.s3.eu-west-3.amazonaws.com/data/{path}/2.jpg")
        # 绝不向候选网址发请求。
        data = b"\xff\xd8\xff" + bytes([i]) + b"\xff\xd9"
        filename = f"OFF_{code}.jpg"
        (folder / filename).write_bytes(data)
        entries.append(dict(product_id=f"OFF_{code}", barcode=code, product_name="未核对",
                            lang_key="zh", source_url=url,
                            product_url=f"https://world.openfoodfacts.org/product/{code}",
                            license="CC BY-SA 3.0", file=filename, width="1", height="1",
                            sha256=hashlib.sha256(data).hexdigest(),
                            attribution="Open Food Facts contributors"))
    _metadata(folder, entries)
    return folder, entries


def test_cli_preserves_order_and_template(tmp_path, candidates):
    folder, rows = candidates
    dest = tmp_path / "新草稿"
    picked = [rows[2], rows[1]]
    # 未选图片缺失，仍可只对指定的条码建草稿。
    (folder / rows[0]["file"]).unlink()
    cmd = [sys.executable, "-B", "-m", "scripts.prepare_off_val", str(folder),
           "--out", str(dest), "--barcodes", *(r["barcode"] for r in picked)]
    completed = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], check=True,
                               capture_output=True, text=True, timeout=10)
    assert "150" in completed.stdout
    assert {f.name for f in dest.iterdir()} == {"P09_1.jpg", "P10_1.jpg", "photos.csv"}
    assert (dest / "photos.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    original, draft = _read(TEMPLATE), _read(dest / "photos.csv")
    assert len(original) == len(draft) == 150
    assert original[:24] == draft[:24] and original[26:] == draft[26:]
    assert all(r["verified"] == "no" for r in draft)
    for n, item in enumerate(picked, start=9):
        row = draft[n+15]
        assert row["product_id"] == f"P{n:02d}" and row["image_id"] == f"P{n:02d}_1"
        assert row["round"] == "val_fixed" and row["source"] == "public"
        assert row["file"] == f"P{n:02d}_1.jpg"
        assert all(row[k] == item[k] for k in ("source_url", "barcode", "license"))
        assert all(row[k] == "" for k in ("condition", "material", "lighting", "angle_deg",
                                          "basis", "serving_size", "serving_unit"))
        assert item["product_id"] in row["note"] and item["attribution"] in row["note"]
        assert (dest / row["file"]).read_bytes() == (folder / item["file"]).read_bytes()


def test_six_and_refuse_overwrite(tmp_path, candidates):
    folder, entries = candidates
    codes = [r["barcode"] for r in entries]
    dest = tmp_path / "nested" / "draft"
    sheet = prepare_off_val(folder, dest, codes)
    assert sheet == dest / "photos.csv"
    draft = _read(sheet)
    assert [r["barcode"] for r in draft if r["source"] == "public"] == codes
    assert [r["product_id"] for r in draft if r["source"] == "public"] == [
        "P09", "P10", "P11", "P12", "P13", "P14"]
    before = {p: p.read_bytes() for p in dest.iterdir()}
    with pytest.raises(FileExistsError):
        prepare_off_val(folder, dest, codes[::-1])
    assert {p: p.read_bytes() for p in dest.iterdir()} == before
    with pytest.raises(ValueError):
        prepare_off_val(folder, tmp_path / "data_assets/partitions/draft", codes)
    assert not (tmp_path / "data_assets").exists()


def test_bad_selection_and_duplicates(tmp_path, candidates):
    folder, rows = candidates
    dest = tmp_path / "draft"
    first, second = rows[0]["barcode"], rows[1]["barcode"]
    for codes in ([], ["1"]*7, ["１２３"], ["1.0"], ["not-found"], ["99999"], [first, first]):
        with pytest.raises(ValueError):
            prepare_off_val(folder, dest, codes)
    _metadata(folder, [*rows, rows[0]])
    with pytest.raises(ValueError, match="重复"):
        prepare_off_val(folder, dest, [first])
    rows[1]["sha256"] = rows[0]["sha256"]
    _metadata(folder, rows)
    with pytest.raises(ValueError, match="重复"):
        prepare_off_val(folder, dest, [first, second])
    assert not dest.exists()


@pytest.mark.parametrize(("key", "bad"), [
    ("product_id", "OFF_1"), ("file", "../OFF_00123456.jpg"),
    ("license", "=secret()"), ("attribution", ""), ("sha256", "not-a-hash"),
    ("sha256", "a" * 64),
    ("source_url", "https://images.openfoodfacts.org.evil.invalid/images/products/00123456/2.jpg"),
    ("source_url", "https://user@images.openfoodfacts.org/images/products/00123456/2.jpg"),
    ("source_url", "https://images.openfoodfacts.org/images/products/999/999/999/9999/2.jpg"),
    ("source_url", "https://images.openfoodfacts.org/images/products/00123456/2.jpg?s=42"),
    ("source_url", "https://world.openfoodfacts.org/product/00123456"),
    ("source_url", "http://images.openfoodfacts.org/images/products/00123456/2.jpg"),
])
def test_malformed_second_record_leaves_no_draft(tmp_path, candidates, key, bad):
    folder, rows = candidates
    dest = tmp_path / "draft"
    rows[1][key] = bad
    _metadata(folder, rows)
    original = {p: p.read_bytes() for p in folder.iterdir()}
    with pytest.raises(ValueError):
        prepare_off_val(folder, dest, [r["barcode"] for r in rows[:2]])
    assert not dest.exists()
    assert {p: p.read_bytes() for p in folder.iterdir()} == original


def test_symlink_is_not_an_image_candidate(tmp_path, candidates):
    folder, rows = candidates
    path = folder / rows[0]["file"]
    other = tmp_path / "other.jpg"
    path.rename(other)
    path.symlink_to(other)
    with pytest.raises(ValueError, match="符号链接"):
        prepare_off_val(folder, tmp_path / "draft", [rows[0]["barcode"]])
    assert not (tmp_path / "draft").exists()
