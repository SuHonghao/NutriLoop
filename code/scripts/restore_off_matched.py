"""按 URL 和 SHA-256 还原 OFF 人审目录，或只从旧目录离线复用原图。"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re
import shutil

from scripts.fetch_openfoodfacts_cn import AGENT, AWS, barcode_to_path, fetch

TEMPLATES = Path(__file__).resolve().parents[1] / "configs/off_matched"
REVIEW_PAGE = "01_按风险复核.html"
FORMS = ("photos.csv", "候补登记表.csv", "甲_奇数_实拍24张.csv", "乙_偶数_实拍24张.csv")
# 白名单之外的文件可能包含个人意见、预标注答案或尚未脱敏的照片，不能随模板复制。
TOOLS = (
    "00_从这里开始.md", REVIEW_PAGE, "02_测试实拍.html", "整理登记表.py",
    "新增413张来源与筛查.csv", "验证集来源.csv", "R0_预标注轨迹_无答案.csv",
    "01_逐图复核186.csv", "02_尺寸核对47.csv", "03_遮罩建议47.csv", "04_等基准换图备选.csv",
)


def manifest():
    files = {}
    for name in ("新增413张来源与筛查.csv", "验证集来源.csv"):
        with (TEMPLATES / name).open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("package", "主包") != "主包":
                    continue
                code = row["barcode"]
                link = f"{AWS}{barcode_to_path(code)}/{row['imgid']}.jpg"
                path = row.get("draft_file", row["file"])
                if (not row["imgid"].isdigit() or row["source_url"] != link
                        or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
                        or path in files or not (path == f"images/OFF_{code}.jpg"
                        or re.fullmatch(r"P(?:09|1[0-4])_1\.jpg", path))):
                    raise ValueError(f"原图清单不匹配 {code}")
                files[path] = (link, row["sha256"])
    if len(files) != 186:
        raise ValueError("本批应有 180 张新图和 6 张固定验证图")
    return files


def _roster(path: Path):
    # 允许人工补充遮罩、意见、实拍参数和验收结果，不能在续传时混用旧表或更换名单。
    keys = ("image_id", "product_id", "round", "source", "selection_group", "pre_read", "r0_prelabel")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames
        entries = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("列数与表头不符")
            entries.append(tuple(row[k] for k in keys))
        return fields, sorted(entries)


def _check_workspace(dest: Path):
    """任何写入或下载前先检查整套工具。用户自己命名的意见、进度与导出表不参与复制。"""
    old = dest / "01_公开图复核.html"
    hint = "请用新目录，可加 --from-images 旧目录 离线复用原图。旧表和意见请另行保留。"
    if old.exists() or old.is_symlink():
        raise ValueError(f"发现旧版复核页 {old.name}。{hint}")
    for name in (*TOOLS, *FORMS):
        src, dst = TEMPLATES / name, dest / name
        if not src.is_file() or src.is_symlink():
            raise ValueError(f"仓库模板缺失或异常 {name}")
        if dst.is_symlink():
            raise ValueError(f"{name} 不得为符号链接")
        if not dst.exists():
            continue
        try:
            if name in FORMS:
                matches = _roster(src) == _roster(dst)
            else:
                matches = src.read_text(encoding="utf-8-sig") == dst.read_text(encoding="utf-8-sig")
        except (csv.Error, KeyError, OSError, ValueError) as exc:
            raise ValueError(f"{name} 与新版模板不兼容。{hint}") from exc
        if not matches:
            raise ValueError(f"{name} 与新版模板不兼容。{hint}")


def restore(dest: Path, *, from_images: Path | None = None):
    files = manifest()
    dest = dest.resolve()
    if dest.is_relative_to(TEMPLATES.parent.parent):
        raise ValueError("请把照片保存在仓库之外，例如 ../dataset")
    if from_images is not None:
        from_images = from_images.resolve()
        if not from_images.is_dir() or (from_images / "images").is_symlink():
            raise ValueError("请指定含 images 和固定验证图的本地原图目录，勿使用图片软链接")
        if dest.is_relative_to(from_images) or from_images.is_relative_to(dest):
            raise ValueError("旧目录与目标目录必须独立")
    _check_workspace(dest)
    folder = dest / "images"
    if folder.is_symlink():
        raise ValueError("images 不得为符号链接")
    folder.mkdir(parents=True, exist_ok=True)
    # 续传时保留已填写的登记表、复核记录与原图。
    for name in (*TOOLS, *FORMS):
        if not (dest / name).exists():
            with (dest / name).open("xb") as out, (TEMPLATES / name).open("rb") as src:
                shutil.copyfileobj(src, out)
    saved = 0
    errors = []
    for name, (url, expected) in files.items():
        path = dest / name
        try:
            if path.is_symlink():
                raise ValueError("不接受图片软链接")
            present = path.exists()
            if present:
                data = path.read_bytes()
            elif from_images is not None:
                source = from_images / name
                if source.is_symlink() or not source.is_file():
                    raise ValueError("离线目录缺图或图片为软链接")
                data = source.read_bytes()
            else:
                data = fetch(AGENT, url)
            if sha256(data).hexdigest() != expected:
                raise ValueError("文件摘要不符，请核对原始来源和已有文件")
            if not present:
                with path.open("xb") as out:
                    out.write(data)
                saved += 1
        except (OSError, ValueError) as exc:
            errors.append(f"{name}  {exc}")
    if errors:
        raise SystemExit(f"{len(errors)} 张未通过，修正后可重跑\n" + "\n".join(errors))
    print(f"已核对 {len(files)} 张公开原图，新增 {saved} 张。请打开 {dest / REVIEW_PAGE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("../dataset"))
    parser.add_argument("--from-images", type=Path, help="离线复用旧数据目录的原图，不读取旧表、意见或答案")
    args = parser.parse_args()
    restore(args.out, from_images=args.from_images)
