"""仓库内无答案的 OFF 人审批次。全部检查使用本地清单或临时模拟文件。"""
import csv
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import re
import sys

import pytest

from scripts import restore_off_matched as restore
from scripts.ingest_and_split import MATCHED_FIELDS, R0_PRELABEL


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def write(path, data):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)


def test_off_release_manifest():
    files = restore.manifest()
    assert len(files) == 186
    assert sum(name.startswith("images/") for name in files) == 180
    assert len({digest for _, digest in files.values()}) == 186
    main, backup, a, b = [read(restore.TEMPLATES / name) for name in restore.FORMS]
    assert [len(table) for table in (main, backup, a, b)] == [198, 36, 24, 24]
    assert {r["image_id"] for r in main if r["source"] == "self"} == {r["image_id"] for r in a+b}
    for r in main + backup + a + b:
        assert tuple(r) == (*MATCHED_FIELDS, "r0_prelabel")
        assert r["verified"] == "no"
        assert r["pre_read"] == ("yes" if r["round"] in ("R0", "val_fixed") else "no")
        marker = R0_PRELABEL + files[r["file"]][1] if r["round"] == "R0" else ""
        assert r["r0_prelabel"] == marker
    for data, images, boxes in ((main, 31, 39), (backup, 16, 24)):
        masks = [json.loads(r["masks"]) for r in data if r["masks"] != "[]"]
        assert len(masks) == images
        assert sum(map(len, masks)) == boxes


def test_review_pages_match_forms():
    html = (restore.TEMPLATES / restore.REVIEW_PAGE).read_text(encoding="utf-8")
    cards = json.loads(re.search(r'id="rows">(.+?)</script>', html).group(1))
    public = {r["image_id"]: r for name in restore.FORMS[:2]
              for r in read(restore.TEMPLATES / name) if r["source"] == "public"}
    assert len(cards) == len(public) == 186
    assert {card["image_id"] for card in cards} == public.keys()
    assert sum(r["status"] == "主选" and r["risk"] in ("P", "I", "D") for r in cards) == 9
    files = restore.manifest()
    for card in cards:
        row = public[card["image_id"]]
        assert card["boxes"] == json.loads(row["masks"])
        assert card["file"] == row["file"]
        assert card["sha256"] == files[row["file"]][1]
    test = (restore.TEMPLATES / "02_测试实拍.html").read_text(encoding="utf-8")
    codes = json.loads(re.search(r'id="codes">(.+?)</script>', test).group(1))
    assert {"0140141789706", "6907992515212"} <= {c["barcode"] for c in codes}


@pytest.fixture
def sample(monkeypatch):
    data = b"sample"
    fake = {"images/sample.jpg": ("mock", sha256(data).hexdigest())}
    monkeypatch.setattr(restore, "manifest", lambda: fake)
    monkeypatch.setattr(restore, "fetch", lambda *_: pytest.fail("不应下载"))
    return data


def test_resume_without_overwriting(tmp_path, monkeypatch, sample):
    with monkeypatch.context() as m:
        m.setattr(restore, "fetch", lambda *_: sample)
        restore.restore(tmp_path)
    sheet = tmp_path / "photos.csv"
    rows = read(sheet)
    rows[0]["note"] = "my edits"
    write(sheet, rows)
    opinions = tmp_path / "review.csv"
    opinions.write_text("my opinions")
    restore.restore(tmp_path)
    assert read(sheet) == rows
    assert opinions.read_text() == "my opinions"
    image = tmp_path / "images/sample.jpg"
    image.write_bytes(b"other")
    with pytest.raises(SystemExit, match="文件摘要不符"):
        restore.restore(tmp_path)
    assert image.read_bytes() == b"other"


@pytest.mark.parametrize("name", ["01_公开图复核.html", "整理登记表.py", *restore.FORMS])
def test_reject_legacy_before_writing(tmp_path, sample, name):
    old = tmp_path / name
    if name in restore.FORMS:
        data = read(restore.TEMPLATES / name)
        for row in data:
            del row["r0_prelabel"]
        write(old, data)
    else:
        old.write_text("legacy")
    before = old.read_bytes()
    with pytest.raises(ValueError, match="新目录"):
        restore.restore(tmp_path)
    assert old.read_bytes() == before
    assert list(tmp_path.iterdir()) == [old]


def test_reuse_only_original_images(tmp_path, sample):
    old, new = tmp_path / "old", tmp_path / "new"
    (old / "images").mkdir(parents=True)
    (old / "photos.csv").write_text("legacy")
    (old / "review.csv").write_text("old opinions")
    photo = old / "images/sample.jpg"
    photo.write_bytes(b"stale")
    with pytest.raises(SystemExit, match="文件摘要不符"):
        restore.restore(new, from_images=old)
    assert not (new / "images/sample.jpg").exists()
    photo.write_bytes(sample)
    restore.restore(new, from_images=old)
    assert (new / "images/sample.jpg").read_bytes() == sample
    assert not (new / "review.csv").exists()
    assert (old / "review.csv").read_text() == "old opinions"
    for name in (*restore.TOOLS, *restore.FORMS):
        assert (new / name).read_bytes() == (restore.TEMPLATES / name).read_bytes()


def test_merge_human_decisions(tmp_path, monkeypatch):
    # 用清单中的摘要代替磁盘图片，单独检查两人意见、候补继承和明确验收开关。
    files = restore.manifest()
    monkeypatch.setattr(restore, "manifest", lambda: {})
    restore.restore(tmp_path)
    for name in files:
        (tmp_path / name).touch()
    spec = spec_from_file_location("review", tmp_path / "整理登记表.py")
    tool = module_from_spec(spec)
    spec.loader.exec_module(tool)
    monkeypatch.setattr(tool, "digest", lambda p: files[p.relative_to(tmp_path).as_posix()][1])

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["整理登记表.py", *args])
        tool.main()

    run("--check-only")
    public = read(tmp_path / "01_逐图复核186.csv")
    for file, decisions in (("a.csv", {"F213": "reject"}), ("b.csv", {"F184": "pass", "F002": "pass"}),
                            ("conflict.csv", {"F213": "pass"})):
        write(tmp_path / file, [dict(image_id=i, decision=decisions.get(i, "pending"), note="")
                                for i in (r["image_id"] for r in public)])
    with pytest.raises(SystemExit, match="双人意见不同"):
        run("--review", "a.csv", "conflict.csv")
    args = ("--review", "a.csv", "b.csv", "--use-suggested")
    run(*args, "--out", "draft.csv")
    draft = read(tmp_path / "draft.csv")
    assert all(r["verified"] == "no" for r in draft)
    assert not any(r["image_id"] == "F213" for r in draft)
    donor = next(r for r in read(tmp_path / "候补登记表.csv") if r["image_id"] == "F184")
    new = next(r for r in draft if r["image_id"] == "F184")
    assert new["selection_group"] == "R2_G06" and new["masks"] == donor["masks"] != "[]"
    run("--input", "draft.csv", *args, "--accept-reviewed")
    assert {r["image_id"] for r in read(tmp_path / "ready.csv") if r["verified"] == "yes"} == {"F002", "F184"}
    with pytest.raises(SystemExit, match="已存在"):
        run(*args, "--out", "draft.csv")
    assert read(tmp_path / "draft.csv") == draft
    shots = read(tmp_path / restore.FORMS[2])
    shots[0]["barcode"] = "6907992515212"
    write(tmp_path / "self.csv", shots)
    with pytest.raises(SystemExit, match="F002"):
        run(*args, "--self", "self.csv")
