"""增量包往返只使用合成图片和模型替身。"""
import json
from pathlib import Path
import shutil
import zipfile

import pytest

from scripts.eval_io import file_sha
from scripts.export_snapshot import verify_snapshot
from scripts.ingest_and_split import dump_locked
from tests.test_publish_round import fake_review, synthetic
from tools import publish_round as publish
from tools import transfer_round as move


def prepared(tmp_path):
    src = synthetic(tmp_path)
    confirmed = fake_review(tmp_path, src)
    dst = tmp_path / "cloud"
    shutil.copytree(src, dst)
    new = tmp_path / "published"
    assert publish.run(src, confirmed, new) == 0
    for n in ("data_assets", "scratch"):
        shutil.copytree(new / n, src / n, dirs_exist_ok=True)
    for p in new.glob("publish.json*"):
        shutil.copy2(p, src / "scratch/R1" / p.name)
    return src, dst


def test_roundtrip_up(tmp_path):
    src, dst = prepared(tmp_path)
    bundle = tmp_path / "up.zip"
    digest = move.pack(src, "R1", "up", bundle)
    with zipfile.ZipFile(bundle) as z:
        assert not any("yolo/images" in n or ".db" in n or "desensitized" in n for n in z.namelist())
        for name in z.namelist():
            assert b"private-example" not in z.read(name)
    with pytest.raises(ValueError, match="SHA-256"):
        move.apply(dst, "R1", "up", bundle, "a"*64)
    assert move.apply(dst, "R1", "up", bundle, digest)[0] > 0
    assert move.apply(dst, "R1", "up", bundle, digest) == (0, None)
    for version in publish.branches("R1"):
        assert verify_snapshot(dst, version) == verify_snapshot(src, version)
    with zipfile.ZipFile(bundle, "a") as z:
        z.writestr("../../other", b"bad")
    with pytest.raises(ValueError, match="额外"):
        move.apply(dst, "R1", "up", bundle, file_sha(bundle))
    assert not (tmp_path / "other").exists()


def test_conflict_rejects_before_write(tmp_path):
    src, dst = prepared(tmp_path)
    f = tmp_path / "up.zip"
    sha = move.pack(src, "R1", "up", f)
    dump_locked(dst / "scratch/R1/review.json", {"existing": 1})
    with pytest.raises(ValueError, match="冲突"):
        move.apply(dst, "R1", "up", f, sha)
    assert not (dst / "data_assets/snapshots/R1_feedback").exists()


def test_backup_and_rollback(tmp_path):
    src, stage = tmp_path / "existing", tmp_path / "stage"
    for base in [src, stage]:
        (base / "registry").mkdir(parents=True)
        new = base == stage
        (base / move.REGISTRY).write_text(json.dumps({"R0": {}, "R1_feedback": {}} if new else {"R0": {}}))
        (base / move.LEDGER).write_text(json.dumps([{"version": "R1_feedback"}] if new else []))
        (base / move.DEPLOY).write_text(json.dumps({"current": "R0"}))
    copy = tmp_path / "second"
    shutil.copytree(stage, copy)
    with pytest.raises(ValueError, match="intentional"):
        with move.install(src, stage, "R1", "down"):
            raise ValueError("intentional")
    assert json.loads((src / move.LEDGER).read_text()) == []
    with move.install(src, copy, "R1", "down") as (count, backup):
        assert count == 2
    assert json.loads((backup / move.LEDGER).read_text()) == []
    shutil.copy2(src / move.DEPLOY, backup / move.DEPLOY)
    with pytest.raises(ValueError, match="回退"):
        with move.install(src, backup, "R1", "down"):
            pytest.fail("overwrote ledger")


def test_locked_identity_is_never_parsed(tmp_path):
    src = synthetic(tmp_path)
    for rd in move.sel.ROUNDS:
        for v in publish.branches(rd):
            dump_locked(src / f"data_assets/snapshots/{v}/manifest.json", {"synthetic": v})
    dst = tmp_path / "target"
    shutil.copytree(src, dst)
    truth = src / move.TRUTH
    truth.parent.mkdir()
    truth.write_bytes(b"synthetic opaque content, not json")
    Path(str(truth)+".sha256").write_text(file_sha(truth))
    archive = tmp_path / "locked.zip"
    digest = move.pack(src, move.TEST, "up", archive)
    assert move.apply(dst, move.TEST, "up", archive, digest) == (2, None)
    assert file_sha(dst / move.TRUTH) == file_sha(truth)

def test_download_reaches_following_blind_review(tmp_path, monkeypatch):
    # 只替换模型计算和准入。保留文件打包、登记状态、预测封存与收件逻辑。
    from tests.test_selection import STATE, rows
    src, _ = prepared(tmp_path)
    for path, value in [(move.REGISTRY, {"R0": {}}), (move.LEDGER, []), (move.DEPLOY, {"current": "R0"})]:
        (src / path).write_text(json.dumps(value))
    dst = tmp_path / "laptop"
    shutil.copytree(src, dst)
    history = []
    entries = {"R0": {}}
    monkeypatch.setattr(move, "is_approved", lambda *_: True)
    monkeypatch.setattr(move, "verify_run", lambda root, v: move.read(root / move.REGISTRY)[v])
    monkeypatch.setattr(move, "run_identity", lambda entry: entry["model_version"])
    monkeypatch.setattr(move.sel, "_gate", lambda *_: STATE)
    monkeypatch.setattr(move.sel, "load_model", lambda *_: type("Model", (), {"predict": lambda *_: rows()})())
    for v in publish.branches("R1"):
        entry = {"model_version": v}
        history.append(dict(version=v, validation={"identity": v}))
        for f in move.MODEL_FILES:
            path = src / "artifacts/models" / v / f
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("synthetic")
            if f in {"environment.json", "loss.jsonl"}:
                entry["environment" if f == "environment.json" else "log"] = {
                    "sha256": file_sha(path), "path": str(path.relative_to(src))}
        entries[v] = entry
    (src / move.LEDGER).write_text(json.dumps(history))
    (src / move.REGISTRY).write_text(json.dumps(entries))
    move.sel.prepare(src, "R2")
    archive = tmp_path / "down.zip"
    digest = move.pack(src, "R1", "down", archive)
    count, backup = move.apply(dst, "R1", "down", archive, digest)
    assert count > 0 and json.loads((backup / move.LEDGER).read_text()) == []
    assert move.apply(dst, "R1", "down", archive, digest) == (0, None)
    assert move.sel.BlindReview(dst, "R2").info()["total"] == 40
