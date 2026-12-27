"""V2 全自动预标与 GB 28050 NRV% 数学零冲突严格提纯管线（支持多进程与断点续跑）。

对全量下载的 Open Food Facts 中文图片逐张执行：
  1. 360° 全向粗旋 + ±50° 精纠偏 + 3D 透视拉正 + 营养表裁剪（复用 TrialOCR.rectify_and_predict）；
  2. 几何合法性校验（能量/蛋白质/钠三行齐全、严格自上而下顺序、列对齐、去左侧配料串入）；
  3. GB 28050 NRV% 数学闭环零冲突校验（|印制 NRV% - 计算 NRV%| <= 1，单位合规，无 OCR 错字）；
  4. 同步反算原图上的整表 ROI 框（用于 Stage 1 营养表检测器训练）、保存矫正后正视表图与精确三行框
     （用于 Stage 2 960px 行检测器训练）、保存单行高清裁图与净文本（用于 Stage 3 PP-OCRv4 精调）。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "code") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "code"))

from core.nrv_validator import validate

LABELS = ("energy_row", "protein_row", "sodium_row")
LABEL_ID = {k: i for i, k in enumerate(LABELS)}
GARBLE_PAT = re.compile(r"千集|蛋日")
NON_GB_FAST_PAT = re.compile(r"營養標示|熱量|大卡|Nutrition\s*Facts|Total\s*Fat|Serving\s*Size", re.I)
UNIT_NORM = [
    (re.compile(r"干焦|千售|干集"), "千焦"),
    (re.compile(r"高元|毫元|毫免"), "毫克"),
    (re.compile(r"蛋自质"), "蛋白质"),
]

_WORKER_OCR = None


def _get_worker_ocr():
    global _WORKER_OCR
    if _WORKER_OCR is None:
        from core.trial_ocr import TrialOCR
        _WORKER_OCR = TrialOCR()
    return _WORKER_OCR


def _clean_text(label: str, text: str) -> str:
    """规范化行文本前导边框符号、常见 OCR 单位字形与空格，保留原始国标单位写法。"""
    t = re.sub(r"\s+", " ", (text or "").strip())
    # 清理行首误带入的表格线/标点/破折号（不触碰左侧配料中文文字）
    t = re.sub(r"^[\|\[\](){}<>·•\-—_.:;,，。/\\]+", "", t).strip()
    for pat, repl in UNIT_NORM:
        t = pat.sub(repl, t)
    if label == "sodium_row" and re.match(r"^纳(?=\s*\d)", t):
        t = "钠" + t[1:]
    for kw in ("能量", "蛋白质", "钠"):
        if t.startswith(kw) and len(t) > len(kw) and t[len(kw)] != " ":
            t = kw + " " + t[len(kw):]
    t = re.sub(r"(千焦|kJ|KJ|kj|克|g|G|毫克|mg|MG)([0-9]+%)", r"\1 \2", t)
    return t


def _strict_verify(rows: list[dict], rect_w: int, rect_h: int) -> tuple[bool, str, dict]:
    """严格筛选：三行齐全 + 顺序合理 + 列对齐 + NRV% 数学零冲突 + 无明显错字。"""
    by_lbl = {r["row_label"]: r for r in rows if r.get("row_label") in LABEL_ID}
    if len(by_lbl) != 3:
        return False, f"missing_rows:{sorted(set(LABELS) - set(by_lbl))}", {}

    e, p, s = by_lbl["energy_row"], by_lbl["protein_row"], by_lbl["sodium_row"]
    # 1. 严格自上而下顺序
    y_e = 0.5 * (e["bbox"][1] + e["bbox"][3])
    y_p = 0.5 * (p["bbox"][1] + p["bbox"][3])
    y_s = 0.5 * (s["bbox"][1] + s["bbox"][3])
    if not (y_e < y_p < y_s):
        return False, "bad_vertical_order", {}

    # 2. 行框形状与尺寸校验
    for lbl, r in by_lbl.items():
        x0, y0, x1, y1 = r["bbox"]
        bw, bh = x1 - x0, y1 - y0
        if bw < 60 or bh < 14 or bw / max(bh, 1) < 2.2:
            return False, f"bad_box_shape:{lbl}", {}
        if x0 < 0 or y0 < 0 or x1 > rect_w + 2 or y1 > rect_h + 2:
            return False, f"oob_box:{lbl}", {}

    # 3. 文本洁净度校验
    cleaned_rows = []
    for lbl in LABELS:
        r = dict(by_lbl[lbl])
        txt = _clean_text(lbl, r.get("text", ""))
        if GARBLE_PAT.search(txt):
            return False, f"garble_text:{lbl}", {}
        # 必须以精确中文项目名开头，防止左列串入配料文字
        expected_prefix = {"energy_row": "能量", "protein_row": "蛋白质", "sodium_row": "钠"}[lbl]
        if not txt.startswith(expected_prefix):
            return False, f"bad_prefix:{lbl}:{txt[:12]}", {}
        if len(txt) > 36:
            return False, f"too_long_text:{lbl}:{len(txt)}", {}
        r["text"] = txt
        r["det_conf"] = 0.99
        r["rec_conf"] = float(r.get("rec_conf") or 0.95)
        cleaned_rows.append(r)

    # 4. GB 28050 NRV% 数学公式严格闭环校验
    val_out = validate(cleaned_rows, basis="100g", thresholds={"det": 0.0, "rec": 0.0}, use_delta=True)
    vals = {}
    for lbl in LABELS:
        v = val_out[lbl]
        if not v.get("unit_ok"):
            return False, f"unit_bad:{lbl}", {}
        if v.get("value") is None or v.get("percent") is None:
            return False, f"missing_val_or_pct:{lbl}", {}
        if v.get("delta") is None or abs(v["delta"]) > 1:
            return False, f"nrv_conflict:{lbl}:delta={v.get('delta')}", {}
        if not (0 <= v["percent"] <= 200):
            return False, f"pct_range:{lbl}:{v['percent']}", {}
        vals[lbl] = (v["value"], v["unit"], v["percent"])

    # 5. 检查是否为纯水全 0 表（标记，下游按比例限量保留，避免纯水泛滥）
    is_all_zero = all(vals[lbl][0] == 0 for lbl in LABELS)

    # 6. 检查识别置信度下限（已过三行 NRV 数学闭环校验，放宽至 0.62 以保留暗光/小字正样本）
    min_rec_conf = min(r["rec_conf"] for r in cleaned_rows)
    if min_rec_conf < 0.62:
        return False, f"low_rec_conf:{min_rec_conf:.2f}", {}

    return True, "ok", {
        "rows": cleaned_rows,
        "vals": vals,
        "is_all_zero": is_all_zero,
        "min_rec_conf": round(min_rec_conf, 4),
    }


def _estimate_full_table_bbox(ocr, im: Image.Image) -> list[int] | None:
    """在原图上定位营养成分表整体外包框（用于 Stage 1 整表检测器训练）。"""
    w, h = im.size
    scale = 1.0
    work = im
    if max(w, h) > 1600:
        scale = 1600.0 / max(w, h)
        work = im.resize((round(w * scale), round(h * scale)), Image.Resampling.BILINEAR)
    pixels = np.ascontiguousarray(np.asarray(work)[:, :, ::-1])
    raw_blocks, _ = ocr.engine(pixels, use_cls=False)
    anchors = []
    kw_pat = re.compile(r"营养成分|能量|蛋白质|脂肪|碳水|钠|NRV|参考值|千焦|毫克|每100")
    for r in raw_blocks or []:
        quad, text = r[0], str(r[1] or "")
        if len(quad) == 4 and kw_pat.search(text):
            anchors.append(quad)
    if len(anchors) < 3:
        return None
    xs = [p[0] for q in anchors for p in q]
    ys = [p[1] for q in anchors for p in q]
    x0, y0, x1, y1 = min(xs) / scale, min(ys) / scale, max(xs) / scale, max(ys) / scale
    tw, th = x1 - x0, y1 - y0
    if tw < 40 or th < 40:
        return None
    pad_x, pad_y = tw * 0.12, th * 0.12
    return [
        max(0, int(round(x0 - pad_x))),
        max(0, int(round(y0 - pad_y))),
        min(w, int(round(x1 + pad_x))),
        min(h, int(round(y1 + pad_y))),
    ]


def _process_one(task: tuple[dict, str, str]) -> dict:
    item, raw_dir_s, out_dir_s = task
    raw_dir = Path(raw_dir_s)
    out_dir = Path(out_dir_s)
    bc = item["barcode"]
    src = raw_dir / item["file"]
    if not src.is_file():
        return {"barcode": bc, "accepted": False, "reason": "file_missing"}
    try:
        ocr = _get_worker_ocr()
        im = Image.open(src).convert("RGB")
        orig_w, orig_h = im.size
        # 限制超高分辨率原图至 1500px，兼顾清晰度与 3x+ CPU OCR 吞吐
        if max(orig_w, orig_h) > 1500:
            s = 1500.0 / max(orig_w, orig_h)
            im_work = im.resize((round(orig_w * s), round(orig_h * s)), Image.Resampling.LANCZOS)
        else:
            im_work = im

        # 0.25s 快速过滤：若 0° 识别已读出 >=4 个清晰文本块但完全不含简体国标营养词（如台湾繁体大卡或纯欧美英文表），直接跳过 4 向旋转
        fast_s = min(1.0, 960.0 / max(im_work.width, im_work.height))
        fast_im = im_work.resize((max(1, round(im_work.width * fast_s)), max(1, round(im_work.height * fast_s)))) if fast_s < 1.0 else im_work
        fast_raw, _ = ocr.engine(np.ascontiguousarray(np.asarray(fast_im)[:, :, ::-1]), use_cls=False)
        fast_blocks = [str(r[1] or "") for r in (fast_raw or []) if len(str(r[1] or "").strip()) >= 2]
        fast_txt = " ".join(fast_blocks)
        has_gb_hint = any(k in fast_txt for k in ("能量", "营养", "蛋白", "千焦", "毫克", "参考值", "NRV"))
        if not has_gb_hint and (NON_GB_FAST_PAT.search(fast_txt) or len(fast_blocks) >= 5):
            return {"barcode": bc, "accepted": False, "reason": "fast_non_gb28050"}

        rect_im, raw_rows, meta = ocr.rectify_and_predict(im_work)
        rect_w, rect_h = rect_im.size
        ok, reason, info = _strict_verify(raw_rows, rect_w, rect_h)
        if not ok:
            return {"barcode": bc, "accepted": False, "reason": reason}

        # 计算原图整表 ROI 框（Stage 1）
        table_bbox = _estimate_full_table_bbox(ocr, im_work)
        # 映射回原始图像尺寸
        if table_bbox is not None and im_work.size != (orig_w, orig_h):
            sx = orig_w / im_work.width
            sy = orig_h / im_work.height
            table_bbox = [
                max(0, int(round(table_bbox[0] * sx))),
                max(0, int(round(table_bbox[1] * sy))),
                min(orig_w, int(round(table_bbox[2] * sx))),
                min(orig_h, int(round(table_bbox[3] * sy))),
            ]

        # 保存矫正后的高清营养表图（Stage 2）与 3 张单行高清裁图（Stage 3）
        rect_dir = out_dir / "purified" / "rect_tables"
        crop_dir = out_dir / "purified" / "row_crops"
        rect_dir.mkdir(parents=True, exist_ok=True)
        crop_dir.mkdir(parents=True, exist_ok=True)

        rect_name = f"OFF_{bc}_rect.jpg"
        rect_im.save(rect_dir / rect_name, format="JPEG", quality=94)

        row_entries = []
        for r in info["rows"]:
            x0, y0, x1, y1 = [int(round(v)) for v in r["bbox"]]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(rect_w, x1), min(rect_h, y1)
            # 适当留 2px 边缘避免裁断字笔画
            cx0, cy0 = max(0, x0 - 2), max(0, y0 - 2)
            cx1, cy1 = min(rect_w, x1 + 2), min(rect_h, y1 + 2)
            crop_name = f"OFF_{bc}_{r['row_label']}.jpg"
            rect_im.crop((cx0, cy0, cx1, cy1)).save(crop_dir / crop_name, format="JPEG", quality=95)
            row_entries.append({
                "row_label": r["row_label"],
                "bbox": [x0, y0, x1, y1],
                "text": r["text"],
                "rec_conf": r["rec_conf"],
                "crop_file": crop_name,
            })

        return {
            "barcode": bc,
            "accepted": True,
            "reason": "ok",
            "raw_file": item["file"],
            "orig_width": orig_w,
            "orig_height": orig_h,
            "table_bbox": table_bbox,
            "rect_file": rect_name,
            "rect_width": rect_w,
            "rect_height": rect_h,
            "angle": float(meta.get("total_deg") or 0.0),
            "perspective": bool(meta.get("perspective")),
            "is_all_zero": info["is_all_zero"],
            "min_rec_conf": info["min_rec_conf"],
            "rows": row_entries,
        }
    except Exception as exc:
        return {"barcode": bc, "accepted": False, "reason": f"exc:{type(exc).__name__}:{exc}"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True, help="collect_off_scale 输出目录")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-zero-samples", type=int, default=40, help="纯水全 0 营养表最多保留条数")
    p.add_argument("--only-cn69", action="store_true", help="仅处理中国大陆 690-699 条码或 china 销售商品")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    manifest = args.data_dir / "manifest_raw.jsonl"
    raw_dir = args.data_dir / "raw_images"
    out_jsonl = args.data_dir / "autolabel_results.jsonl"

    # 加载已完成记录实现断点续跑
    done_barcodes: set[str] = set()
    existing_records: list[dict] = []
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            done_barcodes.add(rec["barcode"])
            existing_records.append(rec)

    items = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("status", "").startswith("ok") or r["barcode"] in done_barcodes:
            continue
        if args.only_cn69 and not (r.get("is_gs1_cn") or r.get("is_china")):
            continue
        items.append(r)
    if args.limit > 0:
        items = items[:args.limit]

    print(
        f"[autolabel] existing_done={len(done_barcodes)}, pending={len(items)}, workers={args.workers}",
        flush=True,
    )

    acc_cnt = sum(1 for r in existing_records if r.get("accepted"))
    rej_cnt = len(existing_records) - acc_cnt
    zero_cnt = sum(1 for r in existing_records if r.get("accepted") and r.get("is_all_zero"))

    tasks = [(it, str(raw_dir), str(args.data_dir)) for it in items]
    with out_jsonl.open("a", encoding="utf-8") as fp:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_process_one, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                if res.get("accepted"):
                    if res.get("is_all_zero"):
                        if zero_cnt >= args.max_zero_samples:
                            res["accepted"] = False
                            res["reason"] = "zero_water_cap"
                            rej_cnt += 1
                        else:
                            zero_cnt += 1
                            acc_cnt += 1
                    else:
                        acc_cnt += 1
                else:
                    rej_cnt += 1
                fp.write(json.dumps(res, ensure_ascii=False) + "\n")
                if idx % 25 == 0 or idx == len(tasks):
                    fp.flush()
                if idx % 50 == 0 or idx == len(tasks):
                    print(
                        f"[autolabel] {idx}/{len(tasks)} | accepted={acc_cnt} (zero={zero_cnt}) | rejected={rej_cnt}",
                        flush=True,
                    )

    print(f"[autolabel] DONE. total_accepted={acc_cnt}, total_rejected={rej_cnt}", flush=True)


if __name__ == "__main__":
    main()
