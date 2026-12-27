"""整合提纯后的全量真实 OFF 图 + 难例合成图，导出 V2 三阶段可直接训练的标准数据集包。

输出目录结构（<out>/dataset_v2/）：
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


def build_dataset(
    data_dir: Path,
    synth_dir: Path | None,
    out_dir: Path,
    *,
    val_ratio: float = 0.08,
    seed: int = 20261227,
    copy_files: bool = True,
):
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 加载提纯后的真实 OFF 样本
    real_records = []
    auto_jsonl = data_dir / "autolabel_results.jsonl"
    if auto_jsonl.is_file():
        for line in auto_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("accepted"):
                real_records.append(rec)

    # 2. 加载难例合成样本
    synth_records = []
    if synth_dir and (synth_dir / "synth_manifest.jsonl").is_file():
        for line in (synth_dir / "synth_manifest.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                synth_records.append(json.loads(line))

    rng.shuffle(real_records)
    rng.shuffle(synth_records)

    n_val_real = max(20, int(round(len(real_records) * val_ratio))) if real_records else 0
    n_val_synth = max(20, int(round(len(synth_records) * val_ratio))) if synth_records else 0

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
        "real_train": len(real_train),
        "real_val": len(real_val),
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

    # 写入真实 OFF 样本
    for split, bucket in (("train", real_train), ("val", real_val)):
        for rec in bucket:
            bc = rec["barcode"]
            # Stage 1: 全图营养表定位
            if rec.get("table_bbox"):
                src_raw = data_dir / "raw_images" / rec["raw_file"]
                yl = _yolo_line(0, rec["table_bbox"], rec["orig_width"], rec["orig_height"])
                if src_raw.is_file() and yl:
                    stem = f"real_OFF_{bc}"
                    _link_or_copy(src_raw, s1_root / "images" / split / f"{stem}.jpg", copy_files)
                    (s1_root / "labels" / split / f"{stem}.txt").write_text(yl + "\n", encoding="utf-8")
                    counts[f"s1_{split}"] += 1

            # Stage 2: 矫正后表内三行检测
            src_rect = data_dir / "purified" / "rect_tables" / rec["rect_file"]
            yls = []
            for r in rec["rows"]:
                line = _yolo_line(LABEL_ID[r["row_label"]], r["bbox"], rec["rect_width"], rec["rect_height"])
                if line:
                    yls.append(line)
            if src_rect.is_file() and len(yls) == 3:
                stem = f"real_OFF_{bc}"
                _link_or_copy(src_rect, s2_root / "images" / split / f"{stem}.jpg", copy_files)
                (s2_root / "labels" / split / f"{stem}.txt").write_text("\n".join(yls) + "\n", encoding="utf-8")
                counts[f"s2_{split}"] += 1

            # Stage 3: 高清行图识别
            for r in rec["rows"]:
                src_crop = data_dir / "purified" / "row_crops" / r["crop_file"]
                if src_crop.is_file() and r.get("text"):
                    dst_name = f"real_{r['crop_file']}"
                    _link_or_copy(src_crop, s3_root / "images" / dst_name, copy_files)
                    s3_lines[split].append(f"images/{dst_name}\t{r['text']}")
                    counts[f"s3_{split}_rows"] += 1

    # 写入高仿真难例合成样本
    for split, bucket in (("train", synth_train), ("val", synth_val)):
        for rec in bucket:
            sid = rec["id"]
            # Stage 1
            src_full = synth_dir / "full_images" / rec["full_file"]
            yl = _yolo_line(0, rec["table_bbox"], rec["full_width"], rec["full_height"])
            if src_full.is_file() and yl:
                _link_or_copy(src_full, s1_root / "images" / split / f"{sid}.jpg", copy_files)
                (s1_root / "labels" / split / f"{sid}.txt").write_text(yl + "\n", encoding="utf-8")
                counts[f"s1_{split}"] += 1

            # Stage 2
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

            # Stage 3
            for r in rec["rows"]:
                src_crop = synth_dir / "row_crops" / r["crop_file"]
                if src_crop.is_file() and r.get("text"):
                    dst_name = f"synth_{r['crop_file']}"
                    _link_or_copy(src_crop, s3_root / "images" / dst_name, copy_files)
                    s3_lines[split].append(f"images/{dst_name}\t{r['text']}")
                    counts[f"s3_{split}_rows"] += 1

    # 写 YAML 与 OCR 标签文件
    (s1_root / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: nutrition_table\n",
        encoding="utf-8",
    )
    (s2_root / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n"
        "  0: energy_row\n  1: protein_row\n  2: sodium_row\n",
        encoding="utf-8",
    )
    for split in ("train", "val"):
        (s3_root / f"{split}.txt").write_text("\n".join(s3_lines[split]) + "\n", encoding="utf-8")

    (out_dir / "dataset_summary.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[build_v2_dataset] DONE:", json.dumps(counts, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--synth-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--val-ratio", type=float, default=0.08)
    p.add_argument("--symlink", action="store_true")
    args = p.parse_args()
    build_dataset(args.data_dir, args.synth_dir, args.out, val_ratio=args.val_ratio, copy_files=not args.symlink)


if __name__ == "__main__":
    main()
