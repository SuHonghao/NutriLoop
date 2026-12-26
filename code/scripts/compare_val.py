"""核对固定验证集的独立人工首稿与隔离参考，仅输出本地差异表。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

from core.desensitizer import sanitize
from core.metrics import iou
from scripts.export_snapshot import _task, parse_rows
from scripts.ingest_and_split import load_locked, load_partitions, sha
from scripts.ls_api_client import build_task
from scripts.reference_tools import csv_rows, indexed, member, new_output, private_dir, unique_file


def _basis(row):
    return " ".join(str(row.get(k) or "") for k in ("basis", "serving_size", "serving_unit")).strip()


def _independent(root, tasks, photos):
    """先核对六张均独立提交。任一张含预测或缺少人工结果，均不得打开参考。"""
    val = indexed([r for r in load_partitions(root) if r["split"] == "val_fixed"], 6)
    sheet = indexed([r for r in csv_rows(photos) if r["round"] == "val_fixed"], 6)
    jobs = load_locked(tasks)
    by_id = {t["data"]["image_id"]: t for t in jobs}
    if len(jobs) != 6 or set(by_id) != set(val) or set(sheet) != set(val):
        raise ValueError("独立验证导出与分区、登记表中的图片不一致")
    drafts = {}
    for key, task in by_id.items():
        v, photo = val[key], sheet[key]
        if (not task.get("id") or task.get("predictions") or photo["verified"] != "yes"
                or photo["product_id"] != v["product_id"] or _basis(photo) != _basis(v)):
            raise ValueError(f"{key} 须为同批已登记且无预标注的独立验证任务")
        drafts[key] = [
            (a["id"], _task(task, v, a["id"])[3]) for a in task.get("annotations", [])
            if a.get("id") and a.get("completed_by") is not None and a.get("was_cancelled") is False
            and not a.get("skipped") and not a.get("is_draft")
        ]
        if not drafts[key]:
            raise ValueError(f"{key} 缺少已提交的独立人工标注")
    return val, sheet, drafts


def compare(root, reference_dir, tasks, photos, out):
    if (root / "data_assets/ground_truth_eval/val_fixed.json").exists():
        raise ValueError("验证真值已冻结，停止核对")
    new_output(root, out, ".csv")
    val, sheet, drafts = _independent(root, tasks, photos)
    base = private_dir(root, reference_dir)
    # 只解析页面内嵌的结构化参考，不执行任何页面脚本。
    html = unique_file(base, "*.html").read_text(encoding="utf-8")
    seed = re.search(r'<script type="application/json" id="seed">(.*?)</script>', html, re.S)
    if not seed:
        raise ValueError("未找到验证参考记录")
    references = indexed(json.loads(seed[1]), 6)
    output = []
    for key, submissions in drafts.items():
        v, photo, ref = val[key], sheet[key], references.get(key)
        if not ref or v["source"] != "public" or v["barcode"] != ref["barcode"]:
            print(f"跳过 {key}，已换图或非本批商品")
            continue
        raw = member(base, ref["file"]).read_bytes()
        w, h = v["width"], v["height"]
        if (sha(raw) != ref["sha256"] or (w, h) != (ref["width"], ref["height"])
                or sha(sanitize(raw, json.loads(photo["masks"] or "[]"))) != v["image_sha256"]):
            raise ValueError(f"{key} 图片或遮罩与分区摘要不一致")
        # 复用项目的框、类别、转录校验。仅在内存转换，不导出或提交标注任务。
        regions = build_task(v["source_url"], key, key, "reference", ref["rows"], w, h)
        expected = parse_rows(regions["predictions"][0]["result"], w, h)
        for ann_id, actual in submissions:
            for x, y in zip(actual, expected, strict=True):
                output.append(dict(image_id=key, annotation_id=ann_id, row_label=x["row_label"],
                                   registered_basis=_basis(v), reference_basis=_basis(ref),
                                   independent_text=x["text"], reference_text=y["text"],
                                   same_text="yes" if x["text"] == y["text"] else "no",
                                   independent_xyxy=json.dumps(x["bbox"]), reference_xyxy=json.dumps(y["bbox"]),
                                   overlap_iou=round(iou(x["bbox"], y["bbox"]), 4)))
    if not output:
        raise ValueError("本批验证图已替换，没有可对照的记录")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        for row in output:
            writer.writerow({k: "'" + str(v) if str(v).lstrip().startswith(("=", "+", "-", "@")) else v
                             for k, v in row.items()})
    return len(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-dir", type=Path, required=True, help="独立解压的私有验证参考目录")
    p.add_argument("--tasks", type=Path, required=True, help="验证项目导出的 JSON，保留同目录 .sha256")
    p.add_argument("--photos", type=Path, required=True, help="正式登记表")
    p.add_argument("--out", type=Path, required=True, help="scratch 下新建的差异清单 CSV")
    args = p.parse_args()
    try:
        count = compare(Path.cwd(), args.reference_dir, args.tasks, args.photos, args.out)
    except (ValueError, KeyError, OSError, TypeError) as error:
        p.error(str(error))
    print(f"已生成 {count} 行独立验证对照。框重叠程度仅供复核，不计入模型成绩。")


if __name__ == "__main__":
    main()
