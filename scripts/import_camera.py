"""生成手机照片映射表，核对后另存待验收副本。不会按相册顺序推断分区，不训练。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unicodedata

from PIL import Image, ImageOps

from core.desensitizer import MAX_BYTES, MAX_PIXELS
from scripts.ingest_and_split import FIELDS, template_rows

FORMAT = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP",
          ".heic": "HEIC", ".heif": "HEIC"}
MAP = ("image_id", "condition", "source_path", "sha256", "bytes", "suggested_id")
SLOTS = {r["image_id"]: r for r in template_rows()}
METHODS = ("clear", "tilt", "glare", "shadow", "low_light")


def files(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("请指定真实照片目录，不使用符号链接")
    found = {}
    names = set()

    def walk(path):
        for p in sorted(path.iterdir(), key=lambda x: x.name.casefold()):
            if p.name.startswith(".") or p.is_symlink() or getattr(p, "is_junction", lambda: False)():
                continue
            if p.is_dir():
                walk(p)
            elif p.is_file() and p.suffix.lower() in FORMAT:
                relative = "./" + p.relative_to(root).as_posix()
                if re.search(r"[\x00-\x1f\\]", relative):
                    raise ValueError(f"文件名含控制字符或反斜杠，请先改名 {relative!r}")
                key = unicodedata.normalize("NFC", relative).casefold()
                if key in names:
                    raise ValueError(f"相对路径存在大小写或 Unicode 冲突 {relative}")
                names.add(key)
                found[relative] = p
    walk(root)
    if not found:
        raise ValueError("未找到 JPEG、PNG、WebP、HEIC 或 HEIF 照片")
    return found


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def target(root, directory):
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f"目标已存在，请指定新目录 {directory}")
    dest = directory.resolve()
    if dest.is_relative_to(root.resolve()):
        raise ValueError("输出目录必须位于照片目录之外")
    if {"registry", "data_assets", "pretrained", "artifacts"} & {x.casefold() for x in dest.parts}:
        raise ValueError("请在 scratch 等独立目录中准备草稿")
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def publish(stage, dest):
    # 排他创建，绝不复用旧目录。只有本次新建的文件才会在异常时撤回。
    dest.mkdir()
    created = []
    try:
        for p in stage.iterdir():
            out = dest / p.name
            p.rename(out)
            created.append(out)
    except BaseException:
        for out in created:
            out.unlink(missing_ok=True)
        dest.rmdir()
        raise


def scan(root, directory):
    dest = target(root, directory)
    rows = []
    for rel, path in files(root).items():
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                size += len(chunk)
                digest.update(chunk)
        stem = path.stem.upper()
        rows.append(dict(image_id="", condition="", source_path=rel, sha256=digest.hexdigest(),
                         bytes=size, suggested_id=stem if stem in SLOTS else ""))
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp)
        write_csv(stage / "mapping.csv", MAP, rows)
        write_csv(stage / "slots.csv", ("image_id", "product_id", "round", "condition"),
                  ({k: r[k] for k in ("image_id", "product_id", "round", "condition")}
                   for r in SLOTS.values()))
        publish(stage, dest)
    return len(rows)


def selection(mapping, inventory):
    seen, paths, conditions = set(), set(), set()
    with mapping.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if tuple(reader.fieldnames or ()) != MAP:
            raise ValueError("映射表列名或顺序与 scan 结果不一致")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"映射表第 {reader.line_num} 行列数错误")
            key, cond = row["image_id"].strip().upper(), row["condition"].strip().lower()
            if not key and not cond:
                continue
            if key not in SLOTS or cond not in METHODS:
                raise ValueError(f"第 {reader.line_num} 行须同时填写有效 image_id 和 condition")
            rel = row["source_path"]
            if rel not in inventory:
                raise ValueError(f"源文件已变动、越界或不存在 {rel}")
            if key in seen or rel in paths:
                raise ValueError(f"重复位置或重复源路径 {key} {rel}")
            slot = SLOTS[key]
            rd = slot["round"]
            if (rd == "R0" and cond == "low_light") or (rd == "locked_test" and cond == "shadow"):
                raise ValueError(f"{key} 拍摄条件不符合分区要求")
            kind = "glare" if rd == "R0" and cond == "shadow" else cond
            group = (slot["product_id"], kind)
            if group in conditions:
                raise ValueError(f"{key} 同款条件重复")
            seen.add(key)
            paths.add(rel)
            conditions.add(group)
            yield inventory[rel], row, key, cond


def effective_size(width, height, orientation):
    if orientation not in range(1, 9):
        raise ValueError("照片方向字段异常")
    if min(width, height) <= 0 or width * height > MAX_PIXELS:
        raise ValueError("照片超出项目 3200 万像素限制，请选用合适的原始拍摄分辨率")
    return (height, width) if orientation >= 5 else (width, height)


def sips(*args):
    proc = subprocess.run(["/usr/bin/sips", *map(str, args)], capture_output=True,
                          text=True, timeout=60, check=False)
    if proc.returncode:
        raise ValueError("sips 处理失败，请用系统导出原尺寸 JPEG 并重新扫描")
    return proc.stdout


def heic(raw, stage, suffix):
    if sys.platform != "darwin":
        raise ValueError("HEIC/HEIF 需在 Mac 转换，或先从手机导出兼容 JPEG")
    with TemporaryDirectory(dir=stage) as tmp:
        temp = Path(tmp)
        src, dst = temp / ("source" + suffix), temp / "out.jpg"
        src.write_bytes(raw)
        report = sips("-g", "format", "-g", "pixelWidth", "-g", "pixelHeight", "-g", "orientation", src)
        info = dict(re.findall(r"^\s*(\w+):\s*(\S+)\s*$", report, re.M))
        if info.get("format", "").lower() not in ("heic", "heif"):
            raise ValueError("源文件不是有效的 HEIC/HEIF 照片")
        ori = info.get("orientation", "<nil>")
        expected = effective_size(int(info.get("pixelWidth", "0")), int(info.get("pixelHeight", "0")),
                                  1 if ori == "<nil>" else int(ori))
        sips("-s", "format", "jpeg", "-s", "formatOptions", "best", src, "--out", dst)
        if not dst.is_file() or dst.stat().st_size > MAX_BYTES:
            raise ValueError("sips 输出缺失或超过项目限制")
        return dst.read_bytes(), expected


def inspect(raw, fmt):
    # 仅在内存中按 EXIF 方向读取像素用于去重，常规图片输出保持原始字节。
    if not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("照片为空或超过 40 MiB")
    with Image.open(io.BytesIO(raw)) as im:
        if im.format != fmt or getattr(im, "n_frames", 1) != 1:
            raise ValueError("扩展名与实际格式不匹配，或包含多帧")
        effective_size(im.width, im.height, 1)
        im.load()
        exif = im.getexif()
        ori = exif.get(274, 1)
        w, h = effective_size(im.width, im.height, ori)
        image = ImageOps.exif_transpose(im)
        if image.size != (w, h):
            raise ValueError("EXIF 方向归正尺寸不一致")
        digest = hashlib.sha256(f"{w}x{h}:".encode())
        digest.update(image.convert("RGBA").tobytes())
        return dict(width=w, height=h, exif_orientation=ori, has_gps="yes" if 34853 in exif else "no",
                    pixel_sha256=digest.hexdigest())


def apply_mapping(root, mapping, directory):
    dest = target(root, directory)
    chosen = list(selection(mapping, files(root)))
    if not chosen:
        raise ValueError("尚未指定映射。先核对并填写 image_id 和 condition")
    photos = {key: dict(r) for key, r in SLOTS.items()}
    audit, digests, pixels = [], {}, {}
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        for path, row, key, cond in chosen:
            if path.stat().st_size > MAX_BYTES:
                raise ValueError(f"{key} 源文件超过 40 MiB")
            raw = path.read_bytes()
            source = hashlib.sha256(raw).hexdigest()
            if row["sha256"] != source or row["bytes"] != str(len(raw)):
                raise ValueError(f"{key} 相册文件或摘要已变化，请重新 scan")
            if source in digests:
                raise ValueError(f"{key} 与 {digests[source]} 源文件重复")
            digests[source] = key
            fmt = FORMAT[path.suffix.lower()]
            convert = fmt == "HEIC"
            ext = ".jpg" if fmt in ("JPEG", "HEIC") else path.suffix.lower()
            name = key + ext
            try:
                data, expected = heic(raw, stage, path.suffix.lower()) if convert else (raw, None)
                details = inspect(data, "JPEG" if convert else fmt)
                if expected and expected != (details["width"], details["height"]):
                    raise ValueError("转换前后显示尺寸或方向不符")
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, subprocess.TimeoutExpired) as exc:
                hint = "请在 Mac 导出原尺寸 JPEG 后重新扫描。" if convert else "请核实格式、尺寸和文件完整性。"
                raise ValueError(f"{key} 读取或校验失败。{hint} {exc}") from exc
            signature = details["pixel_sha256"]
            if signature in pixels:
                raise ValueError(f"{key} 与 {pixels[signature]} 归正后像素重复")
            pixels[signature] = key
            with (stage / name).open("xb") as out:
                out.write(data)
            sha = hashlib.sha256(data).hexdigest()
            photos[key].update(condition=cond, file=name, source="self", verified="no",
                               note=f"实拍导入 {source[:16]}，待核对商品与拍摄信息")
            audit.append(dict(image_id=key, condition=cond, source_path=row["source_path"], source_sha256=source,
                              file=name, file_sha256=sha, method="sips_jpeg" if convert else "copy", **details))
        write_csv(stage / "photos.csv", FIELDS, photos.values())
        write_csv(stage / "camera_audit.csv", list(audit[0]), audit)
        publish(stage, dest)
    return len(audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for verb, desc in [("scan", "生成空白映射表和位置表"), ("apply", "导入手工指定的位置")]:
        p = commands.add_parser(verb, help=desc, description=desc)
        p.add_argument("--src", type=Path, required=True, help="相册副本目录，含子文件夹")
        p.add_argument("--out", type=Path, required=True, help="相册之外尚不存在的输出目录")
        if verb == "apply":
            p.add_argument("--mapping", type=Path, required=True, help="核对过的 mapping.csv")
    args = parser.parse_args()
    try:
        if args.action == "scan":
            count = scan(args.src, args.out)
            print(f"已登记 {count} 个文件。对照 slots.csv，在 mapping.csv 填 image_id 与 condition。")
        else:
            count = apply_mapping(args.src, args.mapping, args.out)
            print(f"已另存 {count} 张待核实照片和 photos.csv。请核对商品、方向、隐私和拍摄信息。")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
