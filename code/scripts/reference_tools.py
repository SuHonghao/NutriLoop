"""私有复核材料的路径和完整性检查。仅操作本地文件。"""
from __future__ import annotations

import csv
from pathlib import Path


def private_dir(root: Path, folder: Path) -> Path:
    """拒绝将含参考答案的材料放入源码或公开静态目录。"""
    root, folder = root.resolve(), folder.resolve()
    if not folder.is_dir() or (folder.is_relative_to(root) and not folder.is_relative_to(root / "scratch")):
        raise ValueError("参考目录须为项目外或 scratch 下的独立私有目录")
    return folder


def member(folder: Path, relative: str | Path) -> Path:
    path = (folder / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(folder) or not path.is_file():
        raise ValueError("材料文件缺失或路径越出参考目录")
    return path


def unique_file(folder: Path, pattern: str) -> Path:
    paths = list(folder.glob(pattern))
    if len(paths) != 1:
        raise ValueError(f"参考目录须有唯一的 {pattern} 文件，请单独解压本批材料")
    return member(folder, paths[0].relative_to(folder))


def new_output(root: Path, out: Path, suffix: str):
    if out.suffix.lower() != suffix or not out.resolve().is_relative_to(root.resolve() / "scratch"):
        raise ValueError(f"请将私有输出保存到本项目的 scratch 目录，扩展名为 {suffix}")
    if out.exists() or out.with_suffix(out.suffix + ".sha256").exists():
        raise FileExistsError("输出文件或摘要已存在，请核对历史记录后使用新文件名")


def csv_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def indexed(rows, count: int):
    entries = {r["image_id"]: r for r in rows}
    if len(rows) != count or len(entries) != count:
        raise ValueError(f"材料须有 {count} 个不重复的图片编号")
    return entries
