"""整合提纯后的全量真实 OFF 图 + R1–R3 人工精标难例真图 + 真背景难例合成图，导出 V2 三阶段可直接训练的标准数据集包。

输出目录结构（<out>/）：
  - stage1_table/   (YOLOv8s 1 类营养表 ROI 检测数据集 + data.yaml)
  - stage2_rows/    (YOLOv8m 3 类矫正表内行检测数据集 + data.yaml)
  - stage3_rec/     (PP-OCRv4 单行高清文本识别数据集：train.txt / val.txt / images/)
  - dataset_summary.json  (完整数量、来源构成、防泄漏校验报告)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil

from PIL import Image

LABELS = ("energy_row", "protein_row", "sodium_row")
LABEL_ID = {k: i for i, k in enumerate(LABELS)}


def _yolo_line(cls_id: int, bbox: list[int], w: int, h: int) -> str | None:
    x0, y0, x1, y1 = bbox
    x0, y0 = max(0.0, min(float(w), float(x0))), max(0.0, min(float(h), float(y0)))
    x1, y1 = max(0.0, min(float(w), float(x1))), max(0.0, min(float(h), float(y1)))
    bw, bh = x1 - x0, y1 - y0
    if bw < 2 or bh < 2:
        return None
    cx = (x0 + x1) / 2.0 / w
    cy = (y0 + y1) / 2.0 / h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}"


def _link_or_copy(src: Path, dst: Path, copy_files: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if copy_files:
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def _load_excluded_barcodes(repo_root: Path) -> set[str]:
    excluded: set[str] = set()
    for rel in (
        "data_assets/ground_truth_eval/locked_test.json",
        "data_assets/ground_truth_eval/val_fixed.json",
    ):
        p = repo_root / rel
        if p.is_file():
            for row in json.loads(p.read_text(encoding="utf-8")):
                bc = str(row.get("barcode") or "").strip()
                if bc:
                    excluded.add(bc)
                    excluded.add(bc.lstrip("0"))
    return excluded


def _extract_human_reviewed_real(repo_root: Path, data_dir: Path, existing_bcs: set[str], excluded_bcs: set[str]) -> list[dict]:
    """从 results/reviews/R1-R3 人工精标记录中提取尚未被自动提纯收录的难例真图。"""
    cand_path = repo_root / "data_assets/partitions/candidates_R1_R3.json"
    if not cand_path.is_file():
        return []
    id2bc = {x["image_id"]: str(x.get("barcode") or "").strip() for x in json.loads(cand_path.read_text(encoding="utf-8"))}
    raw_dir = data_dir / "raw_images"
    rect_dir = data_dir / "purified/rect_tables"
    crop_dir = data_dir / "purified/row_crops"
    rect_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)

    added: list[dict] = []
    seen = set(existing_bcs)
    for rd in ("R1", "R2", "R3"):
        rev_file = repo_root / "results/reviews" / rd / "exports/review.json"
        if not rev_file.is_file():
            continue
        for task in json.loads(rev_file.read_text(encoding="utf-8")):
            iid = (task.get("data") or {}).get("image_id")
            bc = id2bc.get(iid, "")
            if not bc or bc in seen or bc in excluded_bcs or bc.lstrip("0") in excluded_bcs:
                continue
            src = raw_dir / f"OFF_{bc}.jpg"
            if not src.is_file():
                continue
            anns = task.get("annotations") or []
            if not anns:
                continue
            res = anns[-1].get("result") or []
            boxes_by_id, texts_by_id = {}, {}
            for item in res:
                rid = item.get("id")
                val = item.get("value") or {}
                if item.get("type") == "rectanglelabels" and val.get("rectanglelabels"):
                    boxes_by_id[rid] = (val["rectanglelabels"][0], val)
                elif item.get("type") == "textarea" and val.get("text"):
                    texts_by_id[rid] = str(val["text"][0]).strip()
            with Image.open(src) as im:
                im = im.convert("RGB")
                W, H = im.size
                parsed_rows = {}
                for rid, (lbl, val) in boxes_by_id.items():
                    if lbl not in LABEL_ID or rid not in texts_by_id:
                        continue
                    x0 = int(round(val["x"] / 100.0 * W))
                    y0 = int(round(val["y"] / 100.0 * H))
                    x1 = int(round((val["x"] + val["width"]) / 100.0 * W))
                    y1 = int(round((val["y"] + val["height"]) / 100.0 * H))
                    if x1 - x0 < 20 or y1 - y0 < 8:
                        continue
                    parsed_rows[lbl] = {"row_label": lbl, "bbox": [x0, y0, x1, y1], "text": texts_by_id[rid]}
                if len(parsed_rows) != 3:
                    continue
                rx0 = min(r["bbox"][0] for r in parsed_rows.values())
                ry0 = min(r["bbox"][1] for r in parsed_rows.values())
                rx1 = max(r["bbox"][2] for r in parsed_rows.values())
                ry1 = max(r["bbox"][3] for r in parsed_rows.values())
                tw, th = max(rx1 - rx0, 80), max(ry1 - ry0, 80)
                # 估算整表框（上扩表头区域，四周留白）
                tx0 = max(0, int(round(rx0 - tw * 0.14)))
                ty0 = max(0, int(round(ry0 - th * 0.35)))
                tx1 = min(W, int(round(rx1 + tw * 0.14)))
                ty1 = min(H, int(round(ry1 + th * 0.22)))
                table_im = im.crop((tx0, ty0, tx1, ty1))
                rect_name = f"HUMAN_{bc}_rect.jpg"
                table_im.save(rect_dir / rect_name, format="JPEG", quality=94)

                row_entries = []
                for lbl in LABELS:
                    r = parsed_rows[lbl]
                    bx0, by0, bx1, by1 = r["bbox"]
                    lx0, ly0 = max(0, bx0 - tx0), max(0, by0 - ty0)
                    lx1, ly1 = min(table_im.width, bx1 - tx0), min(table_im.height, by1 - ty0)
                    crop_name = f"HUMAN_{bc}_{lbl}.jpg"
                    table_im.crop((max(0, lx0 - 2), max(0, ly0 - 2), min(table_im.width, lx1 + 2), min(table_im.height, ly1 + 2))).save(
                        crop_dir / crop_name, format="JPEG", quality=95
                    )
                    row_entries.append({
                        "row_label": lbl,
                        "bbox": [lx0, ly0, lx1, ly1],
                        "text": r["text"],
                        "crop_file": crop_name,
                    })
                seen.add(bc)
                added.append({
                    "barcode": bc,
                    "source_tag": f"human_{rd}",
                    "raw_file": src.name,
                    "orig_width": W,
                    "orig_height": H,
                    "table_bbox": [tx0, ty0, tx1, ty1],
                    "rect_file": rect_name,
                    "rect_width": table_im.width,
                    "rect_height": table_im.height,
                    "rows": row_entries,
                })
    return added


def build_dataset(
    repo_root: Path,
    data_dir: Path,
    synth_dir: Path | None,
    out_dir: Path,
    *,
    val_ratio: float = 0.08,
    real_repeat: int = 3,
    seed: int = 20261227,
    copy_files: bool = True,
):
    rng = random.Random(seed)
    excluded = _load_excluded_barcodes(repo_root)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 加载自动提纯后的真实 OFF 样本（并再次强校验零泄漏）
    real_records = []
    seen_bcs: set[str] = set()
    auto_jsonl = data_dir / "autolabel_results.jsonl"
    if auto_jsonl.is_file():
        for line in auto_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            bc = str(rec.get("barcode") or "")
            if rec.get("accepted") and bc and bc not in seen_bcs and bc not in excluded and bc.lstrip("0") not in excluded:
                seen_bcs.add(bc)
                real_records.append(rec)

    # 2. 补充 R1-R3 人工精标难例真图
    human_extra = _extract_human_reviewed_real(repo_root, data_dir, seen_bcs, excluded)
    real_records.extend(human_extra)

    # 3. 加载真背景难例合成样本
    synth_records = []
    if synth_dir and (synth_dir / "synth_manifest.jsonl").is_file():
        for line in (synth_dir / "synth_manifest.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                synth_records.append(json.loads(line))

    rng.shuffle(real_records)
    rng.shuffle(synth_records)

    n_val_real = max(24, int(round(len(real_records) * val_ratio))) if real_records else 0
    n_val_synth = max(40, int(round(len(synth_records) * val_ratio))) if synth_records else 0

    real_val = real_records[:n_val_real]
    real_train = real_records[n_val_real:]
    synth_val = synth_records[:n_val_synth]
    synth_train = synth_records[n_val_synth:]

    s1_root = out_dir / "stage1_table"
    s2_root = out_dir / "stage2_rows"
    s3_root = out_dir / "stage3_rec"
    for split in ("train", "val"):
        (s1_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (s1_root / "labels" / split).mkdir(parents=True, exist_ok=True)
        (s2_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (s2_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    (s3_root / "images").mkdir(parents=True, exist_ok=True)

    counts = {
        "real_auto_purified": len(real_records) - len(human_extra),
        "real_human_r1_r3_extra": len(human_extra),
        "real_total_unique": len(real_records),
        "real_train_unique": len(real_train),
        "real_val_unique": len(real_val),
        "real_train_repeat": real_repeat,
        "synth_train": len(synth_train),
        "synth_val": len(synth_val),
        "s1_train": 0,
        "s1_val": 0,
        "s2_train": 0,
        "s2_val": 0,
        "s3_train_rows": 0,
        "s3_val_rows": 0,
    }

    s3_lines = {"train": [], "val": []}

    # 写入真实样本（train 重复 real_repeat 次以均衡真实/合成比例，val 保持 1× 不重复）
    for split, bucket, reps in (("train", real_train, real_repeat), ("val", real_val, 1)):
        for rec in bucket:
            bc = rec["barcode"]
            for rep_i in range(reps):
                suf = f"_r{rep_i}" if rep_i > 0 else ""
                # Stage 1
                if rec.get("table_bbox"):
                    src_raw = data_dir / "raw_images" / rec["raw_file"]
                    yl = _yolo_line(0, rec["table_bbox"], rec["orig_width"], rec["orig_height"])
                    if src_raw.is_file() and yl:
                        stem = f"real_OFF_{bc}{suf}"
                        _link_or_copy(src_raw, s1_root / "images" / split / f"{stem}.jpg", copy_files)
                        (s1_root / "labels" / split / f"{stem}.txt").write_text(yl + "\n", encoding="utf-8")
                        counts[f"s1_{split}"] += 1

                # Stage 2
                src_rect = data_dir / "purified/rect_tables" / rec["rect_file"]
                yls = []
                for r in rec["rows"]:
                    line = _yolo_line(LABEL_ID[r["row_label"]], r["bbox"], rec["rect_width"], rec["rect_height"])
                    if line:
                        yls.append(line)
                if src_rect.is_file() and len(yls) == 3:
                    stem = f"real_OFF_{bc}{suf}"
                    _link_or_copy(src_rect, s2_root / "images" / split / f"{stem}.jpg", copy_files)
                    (s2_root / "labels" / split / f"{stem}.txt").write_text("\n".join(yls) + "\n", encoding="utf-8")
                    counts[f"s2_{split}"] += 1

                # Stage 3（图像只复制 1 份，train.txt 按 reps 引用，避免冗余占体积）
                for r in rec["rows"]:
                    src_crop = data_dir / "purified/row_crops" / r["crop_file"]
                    if src_crop.is_file() and r.get("text"):
                        dst_name = f"real_{r['crop_file']}"
                        if rep_i == 0:
                            _link_or_copy(src_crop, s3_root / "images" / dst_name, copy_files)
                        s3_lines[split].append(f"images/{dst_name}\t{r['text']}")
                        counts[f"s3_{split}_rows"] += 1

    # 写入高仿真难例合成样本
    for split, bucket in (("train", synth_train), ("val", synth_val)):
        for rec in bucket:
            sid = rec["id"]
            src_full = synth_dir / "full_images" / rec["full_file"]
            yl = _yolo_line(0, rec["table_bbox"], rec["full_width"], rec["full_height"])
            if src_full.is_file() and yl:
                _link_or_copy(src_full, s1_root / "images" / split / f"{sid}.jpg", copy_files)
                (s1_root / "labels" / split / f"{sid}.txt").write_text(yl + "\n", encoding="utf-8")
                counts[f"s1_{split}"] += 1

            src_rect = synth_dir / "rect_tables" / rec["rect_file"]
            yls = []
            for r in rec["rows"]:
                line = _yolo_line(LABEL_ID[r["row_label"]], r["bbox"], rec["rect_width"], rec["rect_height"])
                if line:
                    yls.append(line)
            if src_rect.is_file() and len(yls) == 3:
                _link_or_copy(src_rect, s2_root / "images" / split / f"{sid}.jpg", copy_files)
                (s2_root / "labels" / split / f"{sid}.txt").write_text("\n".join(yls) + "\n", encoding="utf-8")
                counts[f"s2_{split}"] += 1

            for r in rec["rows"]:
                src_crop = synth_dir / "row_crops" / r["crop_file"]
                if src_crop.is_file() and r.get("text"):
                    dst_name = f"synth_{r['crop_file']}"
                    _link_or_copy(src_crop, s3_root / "images" / dst_name, copy_files)
                    s3_lines[split].append(f"images/{dst_name}\t{r['text']}")
                    counts[f"s3_{split}_rows"] += 1

    (s1_root / "data.yaml").write_text(
        f"path: {s1_root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: nutrition_table\n",
        encoding="utf-8",
    )
    (s2_root / "data.yaml").write_text(
        f"path: {s2_root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        "  0: energy_row\n  1: protein_row\n  2: sodium_row\n",
        encoding="utf-8",
    )
    for split in ("train", "val"):
        (s3_root / f"{split}.txt").write_text("\n".join(s3_lines[split]) + "\n", encoding="utf-8")

    (out_dir / "dataset_summary.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[build_v2_dataset] DONE:", json.dumps(counts, ensure_ascii=False, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("/Users/lyh/.gemini/antigravity/scratch/NutriLoop"))
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--synth-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--val-ratio", type=float, default=0.08)
    p.add_argument("--real-repeat", type=int, default=3)
    p.add_argument("--symlink", action="store_true")
    args = p.parse_args()
    build_dataset(
        args.repo,
        args.data_dir,
        args.synth_dir,
        args.out,
        val_ratio=args.val_ratio,
        real_repeat=args.real_repeat,
        copy_files=not args.symlink,
    )


if __name__ == "__main__":
    main()
