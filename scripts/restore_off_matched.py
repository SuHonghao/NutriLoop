"""按随仓库发布的原图地址和 SHA-256 还原 OFF 配套数据目录，不运行模型。"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re
import shutil

from scripts.fetch_openfoodfacts_cn import AGENT, AWS, barcode_to_path, fetch

TEMPLATES = Path(__file__).resolve().parents[1] / "configs/off_matched"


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


def restore(dest: Path):
    files = manifest()
    dest = dest.resolve()
    if dest.is_relative_to(TEMPLATES.parent.parent):
        raise ValueError("请把照片保存在仓库之外，例如 ../dataset")
    dest.mkdir(parents=True, exist_ok=True)
    folder = dest / "images"
    if folder.is_symlink():
        raise ValueError("images 不得为符号链接")
    folder.mkdir(exist_ok=True)
    # 续传时保留已填写的登记表、复核记录与原图。
    for source in TEMPLATES.iterdir():
        if source.suffix in (".csv", ".html", ".py") and not (dest / source.name).exists():
            with (dest / source.name).open("xb") as out, source.open("rb") as src:
                shutil.copyfileobj(src, out)
    saved = 0
    errors = []
    for name, (url, expected) in files.items():
        path = dest / name
        try:
            if path.is_symlink():
                raise ValueError("不接受图片软链接")
            present = path.exists()
            data = path.read_bytes() if present else fetch(AGENT, url)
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
    print(f"已核对 {len(files)} 张公开原图，新增 {saved} 张。请打开 {dest / '01_公开图复核.html'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("../dataset"))
    restore(parser.parse_args().out)
