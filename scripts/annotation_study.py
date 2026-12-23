"""交叉计时。首稿只用于效率与准确率分析，永远不自动用作训练标签。"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from core.metrics import normalized
from scripts.export_snapshot import LABELS, verify_snapshot
from scripts.ingest_and_split import dump_locked, load_locked, load_partitions


def plan(root: Path, out: Path, seed: int):
    grouped = defaultdict(list)
    for rec in load_partitions(root):
        if rec["split"] == "R0_train":
            grouped[rec["product_id"]].append(rec["image_id"])
    rng = random.Random(seed)
    products = sorted(grouped)
    rng.shuffle(products)
    if len(products) == 24 and all(len(ids) == 1 for ids in grouped.values()):
        # 按同一种子从 24 款单图中取 20 款，剩余 4 款仅参加正式标注。
        sample_counts = (1,) * 10
    elif len(products) == 8 and all(len(ids) == 3 for ids in grouped.values()):
        sample_counts = (3, 3, 2, 2)
    else:
        raise ValueError("冷启动计时要求 24 款单图或 8 款各三张")
    half = len(sample_counts)
    assignments = []
    for batch, keys in (("A", products[:half]), ("B", products[half:2*half])):
        images = []
        for key, count in zip(keys, sample_counts):
            images.extend((key, i) for i in rng.sample(sorted(grouped[key]), count))
        rng.shuffle(images)
        for worker in ("1", "2"):
            manual = (worker == "1") == (batch == "A")
            for key, image_id in images:
                assignments.append(dict(batch=batch, worker=worker, product_id=key,
                                        mode="manual" if manual else "assisted", image_id=image_id))
    out.mkdir(exist_ok=False, parents=True)
    dump_locked(out / "plan.json", dict(seed=seed, assignments=assignments))
    for worker in ("1", "2"):
        with (out / f"worker_{worker}.csv").open("x", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=[*assignments[0], "elapsed_seconds", "wait_seconds",
                                                  "task_id", "annotation_id"])
            writer.writeheader()
            writer.writerows(r for r in assignments if r["worker"] == worker)
    return assignments


def _draft_scores(result, truth):
    boxes, texts = defaultdict(list), defaultdict(list)
    for item in result:
        if item["type"] == "rectanglelabels":
            for k in item["value"]["rectanglelabels"]:
                if k in LABELS:
                    boxes[k].append(item["id"])
        elif item["type"] == "textarea":
            texts[item["id"]].extend(item["value"]["text"])
    missed = correct = 0
    for row in truth:
        ids = boxes[row["row_label"]]
        missed += not ids
        correct += (len(ids) == 1 and len(texts[ids[0]]) == 1
                    and normalized(texts[ids[0]][0]) == normalized(row["text"]))
    return missed, correct


def summarize(root: Path, study: Path, draft_tasks: list):
    """按首稿人工指定的任务与标注 ID 查找，剔除最终裁定稿及同一份首稿重复计入。"""
    gold = {r["image_id"]: r for r in verify_snapshot(root, "R0")["images"]}
    scheduled = load_locked(study / "plan.json")["assignments"]
    lookup = {(str(t["id"]), str(a["id"])): (t, a)
              for t in draft_tasks for a in t.get("annotations", [])}
    taken, details = set(), []
    for worker in ("1", "2"):
        plan_rows = [r for r in scheduled if r["worker"] == worker]
        with (study / f"worker_{worker}.csv").open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
        if len(records) != 20 or len(plan_rows) != 20:
            raise ValueError(f"标注员 {worker} 必须有 20 条记录")
        for required, actual in zip(plan_rows, records):
            i = required["image_id"]
            if any(actual[k] != v for k, v in required.items()):
                raise ValueError(f"{i} 分组或顺序被修改")
            secs, wait = float(actual["elapsed_seconds"]), float(actual["wait_seconds"])
            if not (math.isfinite(secs) and math.isfinite(wait) and secs > 0 and wait >= 0):
                raise ValueError(f"{i} 耗时必须为有效实测值")
            if required["mode"] == "manual" and wait != 0:
                raise ValueError(f"{i} 纯手工模式的预标注等待时间须为零")
            key = (actual["task_id"], actual["annotation_id"])
            if (key not in lookup or key in taken
                    or key == (gold[i]["task_id"], gold[i]["annotation_id"])):
                raise ValueError(f"{i} 首稿丢失、重复或混入裁定稿")
            taken.add(key)
            task, ann = lookup[key]
            if (task["data"]["image_id"] != i or ann.get("was_cancelled") is not False
                    or task["data"].get("mode", required["mode"]) != required["mode"]
                    or str(task["data"].get("worker", worker)) != worker):
                raise ValueError(f"{i} 首稿与计划不符")
            missed, correct = _draft_scores(ann["result"], gold[i]["rows"])
            details.append({**actual, "elapsed_seconds": secs, "wait_seconds": wait,
                            "missing": missed, "exact": correct})
    summary = {}
    for mode in ("manual", "assisted"):
        part = [r for r in details if r["mode"] == mode]
        if len(part) != 20 or len({r["image_id"] for r in part}) != 20:
            raise ValueError(f"{mode} 未覆盖全部 20 张图片")
        summary[mode] = dict(median_seconds=statistics.median(r["elapsed_seconds"] for r in part),
                             median_wait_seconds=statistics.median(r["wait_seconds"] for r in part),
                             rows=len(part) * 3, missing=sum(r["missing"] for r in part),
                             exact=sum(r["exact"] for r in part))
    return {"summary": summary, "details": details}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261222)
    p.add_argument("--drafts", type=Path, nargs="+", help="提供首稿 JSON 时读取计时表并统计")
    args = p.parse_args()
    if not args.drafts:
        plan(args.root, args.study, args.seed)
    else:
        records = [t for path in args.drafts for t in json.loads(path.read_text(encoding="utf-8-sig"))]
        report = summarize(args.root, args.study, records)
        dump_locked(args.study / "report.json", report)
        print(json.dumps(report["summary"], ensure_ascii=False))
