"""只校验与还原已登记的初始材料，不解析模型内容。"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

PIN = Path(__file__).resolve().parents[1] / "configs/cloud_assets.json"


def pins():
    return json.loads(PIN.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_source(folder):
    manifest = pins()
    expected = manifest["source_files"]
    if not expected:
        raise RuntimeError("源码材料未登记，请使用官方 Git 源")
    actual = set()
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise ValueError("源码目录包含未知链接")
        if not path.is_file():
            continue
        name = path.relative_to(folder).as_posix()
        if "__pycache__" in path.parts and path.suffix == ".pyc":
            continue
        actual.add(name)
        if expected.get(name) != digest(path):
            raise ValueError(f"上游源码摘要不符 {name}")
    if actual != set(expected):
        raise ValueError("上游源码不完整")
    return manifest["commit"]


def restore(root, bundle):
    """从与代码版本匹配的资料包恢复。已存在的文件只比较，不替换。"""
    root = root.resolve()
    metadata = pins()
    if not metadata.get("archive_sha256") or digest(bundle) != metadata["archive_sha256"]:
        raise ValueError("离线材料包错误，未写入任何文件")
    dest = root / "vendor/PaddleOCR"
    records = {**metadata["weights"], **{"vendor/PaddleOCR/" + path: sha
                                        for path, sha in metadata["source_files"].items()}}
    with zipfile.ZipFile(bundle) as z, tempfile.TemporaryDirectory(dir=root) as scratch:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("材料包文件名重复")
        staged = []
        for name, expected in records.items():
            rel = PurePosixPath(name)
            target = root / name
            if (rel.is_absolute() or ".." in rel.parts or "\\" in name
                    or target.resolve() != target):
                raise ValueError(f"不允许的路径或软链接 {name}")
            if target.exists():
                if not target.is_file() or digest(target) != expected:
                    raise ValueError(f"已有文件内容不同，未覆盖 {name}")
                continue
            tmp = Path(scratch) / name
            tmp.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, tmp.open("xb") as f:
                shutil.copyfileobj(src, f)
            if digest(tmp) != expected:
                raise ValueError(f"材料校验失败 {name}")
            staged.append((tmp, target))
        for tmp, target in staged:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(tmp, target)
    if not (dest / ".git").exists():
        verified_source(dest)
    return len(staged)
