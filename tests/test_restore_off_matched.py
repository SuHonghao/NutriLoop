from hashlib import sha256

import pytest

from scripts import restore_off_matched as restore


def test_off_release_manifest():
    files = restore.manifest()
    assert len(files) == 186
    assert sum(name.startswith("images/") for name in files) == 180
    assert len({digest for _, digest in files.values()}) == 186


def test_resume_without_overwriting(tmp_path, monkeypatch):
    sample = b"sample"
    fake = {"images/sample.jpg": ("mock", sha256(sample).hexdigest())}
    monkeypatch.setattr(restore, "manifest", lambda: fake)
    monkeypatch.setattr(restore, "fetch", lambda *_: sample)
    restore.restore(tmp_path)
    sheet = tmp_path / "photos.csv"
    sheet.write_text("my edits")
    monkeypatch.setattr(restore, "fetch", lambda *_: pytest.fail("重复下载"))
    restore.restore(tmp_path)
    assert sheet.read_text() == "my edits"
    image = tmp_path / "images/sample.jpg"
    image.write_bytes(b"other")
    with pytest.raises(SystemExit, match="文件摘要不符"):
        restore.restore(tmp_path)
    assert image.read_bytes() == b"other"
