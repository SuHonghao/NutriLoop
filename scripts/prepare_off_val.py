"""从本地 OFF 候选中按条码顺序建立验证集登记草稿。全程离线，不进行验收或入组。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlsplit

TEMPLATE = Path(__file__).resolve().parents[1] / "configs/collection_template.csv"
IMAGE_PREFIXES = {
    "images.openfoodfacts.org": "/images/products/",
    "openfoodfacts-images.s3.eu-west-3.amazonaws.com": "/data/",
}
REQUIRED = {"product_id", "barcode", "source_url", "license", "file", "sha256", "attribution"}
TO_CHECK = ("condition", "material", "lighting", "angle_deg", "basis", "serving_size", "serving_unit")


def _check_url(url, code):
    if not url or re.search(r"[\s?#\\\x00-\x1f\x7f]", url):
        raise ValueError(f"{code} 来源网址含无效字符")
    parsed = urlsplit(url)
    prefix = IMAGE_PREFIXES.get(parsed.netloc)
    if parsed.scheme != "https" or not prefix or not parsed.path.startswith(prefix):
        raise ValueError(f"{code} 来源须为受支持的 OFF 图片网址")
    parts = parsed.path[len(prefix):].split("/")
    name = parts[-1]
    digits = "".join(parts[:-1])
    # S3 按至少 13 位存放。短码也可能在 OFF 域名下保留原条码。
    if (not parts[:-1] or not all(re.fullmatch("[0-9]+", part) for part in parts[:-1])
            or digits not in {code, code.zfill(13)}
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*\.jpg", name) or ".." in name):
        raise ValueError(f"{code} 图片网址与条码或文件类型不符")


def _selection(folder, codes):
    if not 1 <= len(codes) <= 6 or any(not re.fullmatch("[0-9]{1,24}", c) for c in codes):
        raise ValueError("请选择 1 至 6 个数字条码，按登记顺序传入并保留前导零")
    if len({c.zfill(13) for c in codes}) != len(codes):
        raise ValueError("条码重复，同一商品只能占一个验证位置")
    metadata = folder / "off_metadata.csv"
    if metadata.is_symlink() or not metadata.is_file():
        raise ValueError("图片目录内缺少普通文件 off_metadata.csv")
    selected = {}
    urls, hashes = set(), set()
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if not REQUIRED.issubset(fields) or len(fields) != len(set(fields)):
            raise ValueError("off_metadata.csv 缺少必要字段或表头重复")
        for row in reader:
            code = row["barcode"]
            if code not in codes:
                continue
            if code in selected:
                raise ValueError(f"{code} 在来源清单中重复，无法确认唯一图片")
            if None in row or any(not row[k] or not row[k].strip() for k in REQUIRED):
                raise ValueError(f"{code} 的图片来源、许可、署名或校验信息不完整")
            if row["product_id"] != f"OFF_{code}" or row["file"] != f"OFF_{code}.jpg":
                raise ValueError(f"{code} 对应的 OFF 编号或文件名不一致")
            if (row["license"].lstrip().startswith(("=", "+", "-", "@"))
                    or re.search(r"[\x00-\x1f\x7f]", row["license"] + row["attribution"])):
                raise ValueError(f"{code} 的许可或署名格式无效")
            _check_url(row["source_url"], code)
            digest = row["sha256"].lower()
            if not re.fullmatch("[a-f0-9]{64}", digest):
                raise ValueError(f"{code} SHA-256 格式无效")
            if digest in hashes or row["source_url"] in urls:
                raise ValueError(f"{code} 重复使用图片或来源地址")
            path = folder / row["file"]
            if path.is_symlink() or not path.is_file() or not path.stat().st_size:
                raise ValueError(f"{code} 图片缺失、为空或为符号链接")
            hashes.add(digest)
            urls.add(row["source_url"])
            selected[code] = row
    missing = [code for code in codes if code not in selected]
    if missing:
        raise ValueError(f"来源清单未找到条码 {', '.join(missing)}")
    return [selected[code] for code in codes]


def prepare_off_val(image_dir: Path, out: Path, barcodes) -> Path:
    """保留模板所有行，选中图只写 P09 到 P14 的连续位置。返回 photos.csv 路径。"""
    folder, out = Path(image_dir), Path(out)
    if out.is_symlink() or out.exists():
        raise FileExistsError(f"请指定尚不存在的草稿目录 {out}")
    if any(p.casefold() in ("data_assets", "registry") for p in out.resolve().parts):
        raise ValueError("草稿目录须位于正式数据区和注册目录之外")
    selected = _selection(folder, list(barcodes))
    with TEMPLATE.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows, fields = list(reader), reader.fieldnames
    slots = [row for row in rows if row["round"] == "val_fixed"]
    expected = [(f"P{i:02}", f"P{i:02}_1", f"P{i:02}_1.jpg") for i in range(9, 15)]
    if len(rows) != 150 or [(r["product_id"], r["image_id"], r["file"]) for r in slots] != expected:
        raise ValueError("采集模板配额或验证集编号已改变，停止生成")
    sheet = out / "photos.csv"
    # 独占创建。任一校验失败只撤回本次新建的目标文件，不覆盖原图或旧草稿。
    with ExitStack() as rollback:
        out.mkdir(parents=True, exist_ok=False)
        rollback.callback(out.rmdir)
        for row, item in zip(slots, selected):
            path = out / row["file"]
            digest = hashlib.sha256()
            with (folder / item["file"]).open("rb") as src, path.open("xb") as dst:
                rollback.callback(path.unlink)
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    digest.update(chunk)
                    dst.write(chunk)
            if digest.hexdigest() != item["sha256"].lower():
                raise ValueError(f'{item["barcode"]} 图片 SHA-256 不符')
            row.update(dict.fromkeys(TO_CHECK, ""))
            row.update(source="public", barcode=item["barcode"], source_url=item["source_url"],
                       license=item["license"], verified="no",
                       note=f'{item["product_id"]}，署名 {item["attribution"]}')
        with sheet.open("x", encoding="utf-8-sig", newline="") as f:
            rollback.callback(sheet.unlink)
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        rollback.pop_all()
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_dir", type=Path, help="含 off_metadata.csv 及候选图片的目录")
    parser.add_argument("--out", required=True, type=Path, help="尚不存在的草稿目录")
    parser.add_argument("--barcodes", nargs="+", required=True, help="按 P09 至 P14 顺序选择 1 到 6 个条码")
    args = parser.parse_args()
    try:
        sheet = prepare_off_val(args.image_dir, args.out, args.barcodes)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"已复制 {len(args.barcodes)} 张图片并生成 150 行草稿 {sheet}")
    print("所有图片均待人工核验。请补齐拍摄条件、表头基准、材质、光照及角度，再确认是否入组。")


if __name__ == "__main__":
    main()
