"""按商品身份人工归并后分区，归正图是所有训练、评测和复核的唯一来源。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from core.desensitizer import MAX_BYTES, sanitize

SPLITS = ("R0_train", "val_fixed", "candidates_R1_R3", "locked_test")
TARGETS = {"R0": (8, 3), "val_fixed": (6, 1), **{f"R{i}": (8, 3) for i in range(1, 4)},
           "locked_test": (12, 4)}
MAPPING = {"R0": SPLITS[0], **{f"R{i}": SPLITS[2] for i in range(1, 4)},
           "val_fixed": SPLITS[1], "locked_test": SPLITS[3]}
FIELDS = ("image_id", "product_id", "round", "condition", "file", "material", "lighting",
          "angle_deg", "basis", "serving_size", "serving_unit", "barcode", "source", "source_url", "license", "masks", "verified", "note")
MATCHED_FIELDS = FIELDS + ("selection_group", "pre_read")
# 可选列不改变旧版 18 列与 OFF 20 列的必填项。仅记录名单拟定后的独立 R0 预标注。
R0_PRELABEL = "rapidocr_1.4.4_ai_review_r0_v1:"
CANDIDATE_ROUNDS = ("R1", "R2", "R3")
VALID_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump_locked(path, obj):
    """正文、独立摘要与只读标志。拒绝覆盖既有批次。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
           + "\n").encode()
    for p, data in ((path, raw), (path.with_suffix(path.suffix + ".sha256"),
                                  (sha(raw) + "\n").encode())):
        with p.open("xb") as f:
            f.write(data)
        p.chmod(0o444)
    return sha(raw)


def load_locked(path):
    path = Path(path)
    raw = path.read_bytes()
    digest = path.with_suffix(path.suffix + ".sha256").read_text().strip()
    if sha(raw) != digest:
        raise ValueError(f"摘要锁不匹配 {path.name}")
    return json.loads(raw)


def template_rows():
    """生成配额表。预填 ID、轮次与建议拍摄条件，验收项由采集者填写。"""
    n = 0
    for rd, (count, views) in TARGETS.items():
        for j in range(count):
            n += 1
            conditions = ("clear", "tilt", "glare", "low_light")
            kinds = conditions[:views] if views > 1 else (conditions[j % 4],)
            for i, c in enumerate(kinds):
                key = f"P{n:02d}_{i + 1}"
                yield dict(image_id=key, product_id=f"P{n:02d}", round=rd, condition=c,
                           file=key + ".jpg", source="self", masks="[]", verified="no")


def template(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(template_rows())


def selection_key(row):
    """旧协议按同一商品三张选一，OFF 协议按同表头的两款独立商品选一。"""
    return row.get("selection_group") or row["product_id"]


def round_budget(parts):
    """只从已验证的分区清单读预算，不接受命令行随轮改变样本量。"""
    return len({selection_key(r) for r in parts if r["round"] == "R1"})


def _check_off(row):
    from scripts.prepare_off_val import _check_url
    i = row["image_id"]
    if row["round"] == "val_fixed":
        if row.get("source") != "public" or row.get("pre_read") not in ("yes", "no"):
            raise ValueError(f"{i} OFF 验证图须登记 source=public、pre_read=yes/no")
    elif row["round"] == "R0" and row.get("pre_read") == "yes":
        marker = row.get("r0_prelabel") or ""
        if (row.get("source") != "public" or row.get("selection_group") != ""
                or not re.fullmatch(re.escape(R0_PRELABEL) + r"[0-9a-f]{64}", marker)):
            raise ValueError(f"{i} 仅允许未试读图或已登记独立预标注的 OFF 单图，核对 r0_prelabel")
    elif row.get("source") != "public" or row.get("pre_read") != "no":
        raise ValueError(f"{i} 仅允许未试读的公开候选，须登记 source=public、pre_read=no")
    code = row.get("barcode", "")
    if not re.fullmatch("[0-9]{1,24}", code):
        raise ValueError(f"{i} 请填写 OFF 数字条码")
    _check_url(row.get("source_url"), code)


def _check_matches(rows, partial):
    groups = {rd: defaultdict(list) for rd in CANDIDATE_ROUNDS}
    for r in rows:
        rd, key, i = r["round"], r.get("selection_group", ""), r["image_id"]
        if rd not in groups:
            if key:
                raise ValueError(f"{i} 非候选区不得设置 selection_group")
            continue
        if not re.fullmatch(rd + r"_G(?:0[1-9]|[12][0-9]|30)", key):
            raise ValueError(f"{i} 匹配组应从 {rd}_G01 连续编号至本轮最后一组")
        _check_off(r)
        groups[rd][key].append(r)
    sizes = {len(pairs) for pairs in groups.values()}
    if not partial and (len(sizes) != 1 or not 12 <= next(iter(sizes)) <= 30):
        raise ValueError("OFF 三轮匹配组数须相同，每轮 12 至 30 组")
    for rd, pairs in groups.items():
        if not partial and set(pairs) != {f"{rd}_G{j:02d}" for j in range(1, len(pairs)+1)}:
            raise ValueError(f"{rd} 匹配组编号不连续")
        for key, members in pairs.items():
            if len(members) > 2 or (not partial and len(members) != 2):
                raise ValueError(f"{key} 须恰好两款独立商品")
            if len({r["basis"] for r in members}) != 1:
                raise ValueError(f"{key} 两款商品的计量基准须相同")


def check_records(rows, *, partial=False):
    if not rows:
        raise ValueError("没有已通过人工验收的照片。先在登记表中填写资料及 verified=yes")
    matched = any(r.get("selection_group") for r in rows)
    if matched:
        _check_matches(rows, partial)
    # 仅配合 OFF 三轮协议使用单图冷启动。允许单独预览前几张已核实的公开图。
    cold = [r for r in rows if r["round"] == "R0"]
    n_cold = len({r["product_id"] for r in cold})
    off_cold = matched and n_cold > 8
    if (partial and cold and n_cold == len(cold) and
            all(r.get("pre_read") in ("no", "yes") and r.get("source") == "public" for r in cold)):
        off_cold = True
    if off_cold:
        if n_cold != len(cold) or n_cold > 24 or (not partial and n_cold != 24):
            raise ValueError("单图冷启动须为 24 款独立商品，每款一张")
        for r in cold:
            _check_off(r)
    grouped = defaultdict(lambda: defaultdict(list))
    owner, seen, ids, barcodes, urls = {}, {}, set(), {}, set()
    headers = {}
    for r in rows:
        i, p, rd, c = (r[k] for k in ("image_id", "product_id", "round", "condition"))
        if not VALID_ID.fullmatch(i) or not VALID_ID.fullmatch(p) or i.lower() in ids:
            raise ValueError(f"重复或非法 image_id / product_id {i} / {p}")
        ids.add(i.lower())
        if rd not in TARGETS or MAPPING[rd] != r["split"]:
            raise ValueError(f"{i} 分区轮次无效 {rd}")
        if owner.setdefault(p.casefold(), (rd, p)) != (rd, p):
            raise ValueError(f"{i} 商品 {p} 跨区、跨轮或大小写不一致")
        if r.get("r0_prelabel") and not (rd == "R0" and off_cold and r.get("pre_read") == "yes"):
            raise ValueError(f"{i} r0_prelabel 仅适用于有独立预标注的 OFF 单图 R0")
        if rd == "R0" and not off_cold and r.get("pre_read") == "yes":
            raise ValueError(f"{i} 普通 R0 仅允许未试读图")
        # 仅预览验证图时没有已核实的候选组，按新版登记表的两列识别。
        off_val = (rd == "val_fixed" and r["source"] == "public" and
                   (matched or (partial and "selection_group" in r and "pre_read" in r)))
        if off_val:
            _check_off(r)
        off_single = off_val or (matched and rd in CANDIDATE_ROUNDS) or (off_cold and rd == "R0")
        if r.get("pre_read", "") not in ("", "no", "yes") or (
                r.get("pre_read") == "yes" and rd in (*CANDIDATE_ROUNDS, "locked_test")):
            raise ValueError(f"{i} 试读标记无效或该图不能用于盲审、锁定测试")
        barcode = r.get("barcode", "")
        normalized = barcode.zfill(13) if barcode.isdigit() else barcode
        if barcode and barcodes.setdefault(normalized, p) != p:
            raise ValueError(f"{i} 同条码商品须先合并 product_id")
        basis, size, unit = r.get("basis"), r.get("serving_size"), r.get("serving_unit")
        if basis not in ("100g", "100mL", "serving"):
            raise ValueError(f"{i} 请核对每 100 g、每 100 mL 或每份的表头基准")
        if basis == "serving":
            if not re.fullmatch(r"[0-9]{1,6}(?:[.][0-9]+)?", size or "") or not 0 < float(size) <= 100000 or unit not in ("g","mL"):
                raise ValueError(f"{i} 请填写每份大小与单位")
        elif size or unit:
            raise ValueError(f"{i} 仅按份标示时填写每份大小及单位")
        header = (basis,float(size) if size else None,unit)
        if headers.setdefault(p,header) != header:
            raise ValueError(f"{i} 同款商品的计量基准不一致")
        if r["source"] not in ("self", "public"):
            raise ValueError(f"{i} 来源须为 self 或 public")
        if r["source"] == "public":
            if (not r.get("source_url") or not r.get("license")
                    or r["source_url"] in urls):
                raise ValueError(f"{i} 公开图须注明独立来源网址和许可，不得复用")
            urls.add(r["source_url"])
        if c not in ("clear", "tilt", "glare", "shadow", "low_light") and not (
                off_single and c == "unknown"):
            raise ValueError(f"{i} 拍摄条件无效")
        try:
            angle = None if off_single and r["angle_deg"] == "unknown" else float(r["angle_deg"])
        except ValueError as exc:
            raise ValueError(f"{i} 请填写角度数值") from exc
        if (not r["material"] or not r["lighting"] or (angle is not None and not 0 <= angle <= 90)
                or (not off_single and "unknown" in (r["material"], r["lighting"]))):
            raise ValueError(f"{i} 请登记材质、光照和角度")
        if c == "tilt" and rd == "R0" and not off_cold and not 15 <= angle <= 30:
            raise ValueError(f"{i} 冷启动斜拍角度须为 15°–30°")
        if "image_sha256" in r:
            h = r["image_sha256"]
            if (not re.fullmatch("[0-9a-f]{64}", h) or r["sha256"] != h
                    or r["path"] != f"data_assets/desensitized/{i}.png"):
                raise ValueError(f"{i} 图像路径或摘要异常")
            if h in seen:
                raise ValueError(f"{i} 与 {seen[h]} 完全重复，请替换")
            seen[h] = i
        grouped[rd][p].append(c)
    for rd, (count, views) in TARGETS.items():
        batch = grouped[rd]
        if rd == "R0" and off_cold:
            continue
        if matched and rd in CANDIDATE_ROUNDS:
            if any(len(v) != 1 for v in batch.values()):
                raise ValueError(f"{rd} OFF 候选须每款只出现一张")
            continue
        if len(batch) > count or (not partial and len(batch) != count):
            raise ValueError(f"{rd} 应有 {count} 款商品，实际 {len(batch)}")
        for p, photos in batch.items():
            if (len(photos) > views or len(set(photos)) != len(photos)
                    or (not partial and len(photos) != views)):
                raise ValueError(f"{rd} {p} 须有 {views} 种不同实拍条件")
            if partial and len(photos) < views:
                continue
            if rd == "R0" and not ({"clear", "tilt"} <= set(photos)
                                   and {"glare", "shadow"}.intersection(photos)):
                raise ValueError(f"{rd} {p} 须有清晰、斜拍及反光或阴影")
            if rd == "locked_test" and set(photos) != {"clear", "tilt", "glare", "low_light"}:
                raise ValueError(f"{rd} {p} 缺少规定实拍条件")
    if partial:
        return
    validation = [r for r in rows if r["round"] == "val_fixed"]
    n_self = sum(r["source"] == "self" for r in validation)
    for key in ("material", "lighting", "angle_deg"):
        values = {r[key] for r in validation}
        # OFF 缺失项无法作为第二种拍摄条件。自采图片足够时仍要求有实际差异。
        if matched and "unknown" in values and n_self < 2:
            continue
        if len(values - {"unknown"}) < 2:
            raise ValueError(f"验证集应覆盖多种 {key}")


def make_lock(rows, digests):
    locked = [r for r in rows if r["split"] == "locked_test"]
    details = {}
    if any(r.get("selection_group") for r in rows):
        details = dict(protocol="off_matched_pairs", groups_per_round=round_budget(rows))
        if len({r["product_id"] for r in rows if r["round"] == "R0"}) == 24:
            details["r0_protocol"] = "off_single"
    return dict(**details, product_ids=sorted({r["product_id"] for r in locked}),
                image_ids=sorted(r["image_id"] for r in locked),
                sha256_by_image_id={r["image_id"]: r["image_sha256"] for r in locked},
                partition_sha256=digests)


def load_partitions(root: Path):
    lock = load_locked(root / "registry/locked_test_lock.json")
    rows, digests = [], {}
    for split in SPLITS:
        file = root / "data_assets/partitions" / (split + ".json")
        group = load_locked(file)
        if any(r["split"] != split for r in group):
            raise ValueError(f"{split} 混入其他分区")
        rows.extend(group)
        digests[file.name] = sha(file.read_bytes())
    check_records(rows)
    if lock != make_lock(rows, digests):
        raise ValueError("分区或锁定测试集清单摘要不一致")
    return rows


def ingest(root: Path, csv_path: Path, *, dry_run=False, preview_dir: Path | None = None):
    """先核对商品身份、配额及人工验收，再处理图片。任何一张不合格均不发布本批。"""
    root = root.resolve()
    assets = root / "data_assets"
    base = csv_path.parent.resolve()
    retained, rejected = [], []
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError("登记表列名重复")
        paired_csv = "selection_group" in fields
        if paired_csv != ("pre_read" in fields):
            raise ValueError("OFF 匹配表须同时包含 selection_group 和 pre_read 列")
        if paired_csv and not set(MATCHED_FIELDS).issubset(fields):
            raise ValueError("OFF 登记表缺少列 " + ", ".join(sorted(set(MATCHED_FIELDS)-set(fields))))
        for r in reader:
            if None in r:
                raise ValueError("登记表列数与标题不符")
            r = {k: (v or "").strip() for k, v in r.items() if k in MATCHED_FIELDS or k == "r0_prelabel"}
            if paired_csv and r["round"] in CANDIDATE_ROUNDS and not r["selection_group"]:
                raise ValueError("OFF 公开候选缺少 selection_group，不得混用旧版登记表")
            if r.get("verified") != "yes":
                rejected.append((r.get("image_id"), r.get("note")))
                continue
            r["split"] = MAPPING.get(r["round"])
            retained.append(r)
    partial = preview_dir is not None
    if partial:
        dry_run = True
        if preview_dir.exists() or preview_dir.resolve().is_relative_to(assets):
            raise ValueError("预览请使用正式数据区之外的新目录")
    if rejected and paired_csv and not partial:
        raise ValueError(f"OFF 匹配表还有 {len(rejected)} 张未完成 verified=yes 核实，不得缩减配额")
    if rejected:
        print(f"未入组 {len(rejected)} 张。", rejected if not partial else "")
    check_records(retained, partial=partial)
    root.mkdir(exist_ok=True, parents=True)
    lock = root / "registry/locked_test_lock.json"
    if not dry_run and (lock.exists() or (assets / "partitions").exists()
                        or (assets / "desensitized").exists()):
        raise FileExistsError("已有分区、脱敏图或测试锁，请使用独立空目录")
    if partial:
        preview_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=preview_dir.parent if partial else root) as tmp:
        tmp = Path(tmp)
        output = tmp / "desensitized"
        output.mkdir()
        originals = {}
        for r in retained:
            i = r["image_id"]
            file = (base / r.pop("file")).resolve()
            if not file.is_relative_to(base) or not file.is_file():
                raise ValueError(f"{i} 缺图或路径超出登记目录")
            try:
                if file.stat().st_size > MAX_BYTES:
                    raise ValueError("单张图片不能超过 40 MiB")
                source_bytes = file.read_bytes()
                original_hash = sha(source_bytes)
                if r.get("r0_prelabel") and r["r0_prelabel"] != R0_PRELABEL + original_hash:
                    raise ValueError("r0_prelabel 与原始图片 SHA-256 不符")
                raw = sanitize(source_bytes, json.loads(r.pop("masks") or "[]"))
            except Exception as exc:
                raise ValueError(f"{i} 脱敏失败 {exc}") from exc
            r.pop("note", None)
            r.pop("verified", None)
            r["sha256"] = r["image_sha256"] = sha(raw)
            if original_hash in originals:
                raise ValueError(f"{i} 与 {originals[original_hash]} 原图完全重复，请替换")
            originals[original_hash] = i
            r["path"] = f"data_assets/desensitized/{i}.png"
            with Image.open(BytesIO(raw)) as img:
                r["width"], r["height"] = img.size
            image = output / (i + ".png")
            image.write_bytes(raw)
            image.chmod(0o444)
        check_records(retained, partial=partial)
        if partial:
            output.rename(preview_dir)
        if not dry_run:
            digests = {}
            for s in SPLITS:
                dest = tmp / "partitions" / (s + ".json")
                group = sorted((r for r in retained if r["split"] == s),
                               key=lambda r: r["image_id"])
                digests[dest.name] = dump_locked(dest, group)
            assets.mkdir(exist_ok=True, parents=True)
            output.rename(assets / "desensitized")
            (tmp / "partitions").rename(assets / "partitions")
            dump_locked(lock, make_lock(retained, digests))
    return retained


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--csv", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--init", action="store_true", help="生成旧协议 150 个采集位置。OFF 扩充版直接用匹配表")
    mode.add_argument("--freeze", action="store_true", help="校验并发布分区，默认只校验")
    mode.add_argument("--preview", type=Path, help="把已登记的小样输出到独立目录，无须凑齐全部配额")
    args = parser.parse_args()
    if args.init:
        template(args.csv)
    else:
        data = ingest(args.root, args.csv, dry_run=not args.freeze, preview_dir=args.preview)
        print("已冻结" if args.freeze else ("小样预览已生成" if args.preview else "预检通过"),
              len(data), "张")
