"""只使用临时目录中的合成数据检查接力边界。"""
import json
from pathlib import Path
import stat
import zipfile

import pytest

from scripts.ingest_and_split import dump_locked, sha
from tests.test_publish_round import synthetic, fake_review
from tools import handoff as ho, publish_round


def package(tmp_path, monkeypatch, name, *, symlink=False):
    path = tmp_path / "NL-R2.zip"
    with zipfile.ZipFile(path, "w") as z:
        item = zipfile.ZipInfo(name)
        if symlink:
            item.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(item, b"synthetic")
    checks = tmp_path / "checks.json"
    checks.write_text(json.dumps({"R2": dict(file=path.name, sha256=sha(path.read_bytes()),
                                             bytes=path.stat().st_size, count=1)}))
    monkeypatch.setattr(ho, "ASSETS", checks)
    return path


@pytest.mark.parametrize("name", ["../outside", "/absolute", "x/../outside", "C:/drive",
                                  ".git/config", "x\\test"])
def test_bad_archive_names(tmp_path, monkeypatch, name):
    package(tmp_path, monkeypatch, name)
    with pytest.raises(ValueError, match="非法"):
        ho.unpack(tmp_path, tmp_path / "stage", "R2")
    assert not (tmp_path / "outside").exists()


def test_zip_link_and_integrity(tmp_path, monkeypatch):
    path = package(tmp_path, monkeypatch, "link", symlink=True)
    with pytest.raises(ValueError, match="非法"):
        ho.unpack(tmp_path, tmp_path / "stage", "R2")
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="摘要"):
        ho.unpack(tmp_path, tmp_path / "stage", "R2")


def test_existing_files_and_symlink(tmp_path):
    target, stage = tmp_path / "root", tmp_path / "stage"
    target.mkdir()
    stage.mkdir()
    (stage / "add").write_text("test")
    (stage / "exists").write_text("known")
    (target / "exists").write_text("keep")
    with pytest.raises(ValueError, match="未覆盖"):
        ho.install(stage, target)
    assert (target / "exists").read_text() == "keep" and not (target / "add").exists()
    (target / "exists").write_text("known")
    (target / "add").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="软链接"):
        ho.install(stage, target)
    assert not (tmp_path / "outside").exists()
    (target / "add").unlink()
    ho.install(stage, target)
    ho.install(stage, target)
    assert (target / "add").read_text() == "test"


@pytest.mark.parametrize("part", ["R2", "R3", "locked_test"])
def test_gate_before_any_unpack(tmp_path, monkeypatch, part):
    monkeypatch.setattr(ho, "verify", lambda *_: None)
    monkeypatch.setattr(ho, "unpack", lambda *_: pytest.fail("提前访问后续包"))
    reg = tmp_path / "registry"
    dump_locked(reg / "eval_policy.json", {"thresholds": {}})
    (reg / "gate_history.json").write_text("[]")
    monkeypatch.setattr(ho, "file_sha", lambda _: "test-only")
    monkeypatch.setattr(ho, "verify_run", lambda *_: dict(git_commit=ho.PIN, thresholds={}))
    with pytest.raises(ValueError, match="尚未完成"):
        ho.restore(tmp_path, tmp_path, part)


def test_gate_requires_both_branches(tmp_path, monkeypatch):
    reg = tmp_path / "registry"
    policy = dict(thresholds={})
    dump_locked(reg / "eval_policy.json", policy)
    monkeypatch.setattr(ho, "file_sha", lambda _: "test-only")
    monkeypatch.setattr(ho, "verify_run", lambda _, v: dict(git_commit=ho.PIN, thresholds={}, version=v))
    monkeypatch.setattr(ho, "run_identity", lambda r: r["version"])
    history = [dict(version=v, policy=ho.digest(policy), val_sha256="test-only", passed=False,
                    validation=dict(identity=v, split="val_fixed", total=18)) for v in ho.branches("R1")]
    (reg / "gate_history.json").write_text(json.dumps(history[:1]))
    with pytest.raises(ValueError, match="R1_random"):
        ho.gate(tmp_path, 1)
    (reg / "gate_history.json").write_text(json.dumps(history))
    ho.gate(tmp_path, 1)


def test_merge(tmp_path, monkeypatch):
    # 只替换真模型与固定提交核验。实际运行全部数据、父版本、工时与白名单检查。
    monkeypatch.setattr(ho, "verify", lambda *_: None)
    root = synthetic(tmp_path)
    review = fake_review(tmp_path, root)
    source = tmp_path / "delta"
    assert publish_round.run(root, review, source) == 0
    original = {p: sha(p.read_bytes()) for p in root.rglob("*") if p.is_file()}
    (source / "extra").write_bytes(b"no")
    with pytest.raises(ValueError, match="白名单"):
        ho.merge(root, source)
    assert {p: sha(p.read_bytes()) for p in root.rglob("*") if p.is_file()} == original
    (source / "extra").unlink()
    label = source / "data_assets/snapshots/R1_feedback/paddle_rec/rec_gt.txt"
    raw = label.read_bytes()
    label.chmod(0o600)
    label.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="摘要"):
        ho.merge(root, source)
    assert not (root / "scratch/R1/publish.json").exists()
    label.write_bytes(raw)
    ho.merge(root, source)
    ho.merge(root, source)
    assert (root / "scratch/R1/publish.json").read_bytes() == (source / "publish.json").read_bytes()
    assert all(sha(p.read_bytes()) == h for p, h in original.items())
    for version in ho.branches("R1"):
        assert ho.verify_snapshot(root, version)["image_count"] == 44
