"""离线校验准备工具，禁止测试进程打开网络或调用任何深度学习框架。"""
import hashlib
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import zipfile

import pytest
from scripts import cloud_assets, cloud_bootstrap, cloud_prepare, cloud_runtime


def fake_bundle(tmp_path):
    bundle = tmp_path/"mock.zip"
    content = {"vendor/PaddleOCR/ppocr/mock.py": b"# example\n",
               "pretrained/det.bin": b"dummy detector", "pretrained/rec.bin": b"dummy ocr"}
    with zipfile.ZipFile(bundle, "w") as out:
        for key,data in content.items():
            out.writestr(key,data)
    def sha(k):
        return hashlib.sha256(content[k]).hexdigest()
    return bundle, {"archive_sha256": cloud_assets.digest(bundle), "commit": "a"*40,
                    "source_files":{"ppocr/mock.py":sha("vendor/PaddleOCR/ppocr/mock.py")},
                    "weights":{p:sha(p) for p in content if p.startswith("pretrained/")}}


def test_bootstrap_requires_cloud_before_everything():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable,"-S","-m","scripts.cloud_bootstrap","--prepare"],
                            cwd=root, env={"PYTHONDONTWRITEBYTECODE":"1"}, capture_output=True)
    assert result.returncode != 0 and "CloudStudio" in result.stderr.decode()
    with patch.object(cloud_bootstrap, "require_cloud", side_effect=RuntimeError("blocked")), \
         patch.object(cloud_bootstrap.subprocess, "check_output") as get:
        with pytest.raises(RuntimeError, match="blocked"):
            cloud_bootstrap.inspect_host(root)
        get.assert_not_called()


def test_recover_and_validate_again(tmp_path):
    bundle, trusted = fake_bundle(tmp_path)
    root = tmp_path.resolve()
    with patch.object(cloud_assets, "pins", return_value=trusted):
        assert cloud_assets.restore(root,bundle)==3
        assert cloud_assets.restore(root,bundle)==0
        assert cloud_assets.verified_source(root/"vendor/PaddleOCR")==trusted["commit"]
        (root/"vendor/PaddleOCR/ppocr/mock.py").write_text("changed")
        with pytest.raises(ValueError, match="不符"):
            cloud_assets.verified_source(root/"vendor/PaddleOCR")
        with pytest.raises(ValueError, match="未覆盖"):
            cloud_assets.restore(root,bundle)
        assert (root/"vendor/PaddleOCR/ppocr/mock.py").read_text()=="changed"


def test_tampering_and_link_are_rejected(tmp_path):
    bundle, trusted = fake_bundle(tmp_path)
    root = tmp_path.resolve()
    with patch.object(cloud_assets,"pins",return_value=trusted):
        (root/"pretrained").symlink_to(root)
        with pytest.raises(ValueError,match="软链接"):
            cloud_assets.restore(root,bundle)
        bundle.write_bytes(b"corrupt")
        with pytest.raises(ValueError,match="错误"):
            cloud_assets.restore(root,bundle)
        assert not (root/"vendor").exists()


def test_lock_is_idempotent_but_never_overwritten(tmp_path):
    cfg={"initial":{}}
    with patch.object(cloud_prepare,"require_cloud"), \
         patch.object(cloud_prepare,"initial_files",return_value=cfg), \
         patch.object(sys,"argv",["cloud_prepare","lock","--root",str(tmp_path)]):
        cloud_runtime.save(tmp_path/"configs/training.json",{})
        cloud_prepare.main()
        lock=tmp_path/"registry/initial_lock.json"
        stamp=lock.stat().st_mtime_ns
        cloud_prepare.main()
        assert lock.stat().st_mtime_ns==stamp
        cfg["initial"]["det"]="changed"
        with pytest.raises(ValueError,match="冲突"):
            cloud_prepare.main()
        assert cloud_runtime.read(lock)=={"initial":{}}


def test_single_head_keeps_gradient_path():
    from types import SimpleNamespace
    from scripts.train_baseline_and_round import _enable_ctc_backbone
    encoder = SimpleNamespace(use_guide=True)
    model = SimpleNamespace(ctc_encoder=SimpleNamespace(encoder=encoder))
    _enable_ctc_backbone(model)
    assert encoder.use_guide is False
    del encoder.use_guide
    with pytest.raises(RuntimeError):
        _enable_ctc_backbone(model)


def test_gpu_lib_aliases_are_local_and_idempotent(tmp_path, monkeypatch):
    import os
    root = tmp_path.resolve()
    monkeypatch.setattr(cloud_bootstrap, "ROOT", root)
    venv = root / "runtime/cloud310"
    site = venv / "lib/python3.10/site-packages"
    lib = site / "nvidia/cudnn/lib"
    lib.mkdir(parents=True)
    src = lib / "libcudnn.so.8"
    src.write_bytes(b"placeholder")
    paths = cloud_bootstrap.gpu_library_path(venv, "/system/lib")
    links = root / "runtime/gpu-libs"
    assert paths.split(os.pathsep) == [str(links), str(lib), str(site / "torch/lib"), "/system/lib"]
    assert (links / "libcudnn.so").resolve() == src
    assert not (lib / "libcudnn.so").exists()
    assert cloud_bootstrap.gpu_library_path(venv, paths) == paths
    (lib / "libcudnn.so.9").write_bytes(b"other")
    with pytest.raises(ValueError, match="不兼容"):
        cloud_bootstrap.gpu_library_path(venv)


def test_gpu_lib_aliases_refuse_overwrite_or_escape(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setattr(cloud_bootstrap, "ROOT", root)
    venv = root / "runtime/cloud310"
    lib = venv / "lib/python3.10/site-packages/nvidia/cudnn/lib"
    lib.mkdir(parents=True)
    (lib / "libcudnn.so.8").write_bytes(b"placeholder")
    links = root / "runtime/gpu-libs"
    links.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match="软链接"):
        cloud_bootstrap.gpu_library_path(venv)
    links.unlink()
    links.mkdir()
    old = links / "libcudnn.so"
    old.write_bytes(b"existing")
    with pytest.raises(ValueError, match="未覆盖"):
        cloud_bootstrap.gpu_library_path(venv)
    assert old.read_bytes() == b"existing"
