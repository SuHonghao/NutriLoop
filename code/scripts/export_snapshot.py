"""把独立人工复核登记、Label Studio 最终导出和冻结入选名单联结为不可变快照。"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from scripts.ingest_and_split import dump_locked, load_locked, load_partitions, round_budget, selection_key, sha

LABELS = ("energy_row", "protein_row", "sodium_row")
EVAL = {"val_fixed": 6, "locked_test": 48}
VERSION = re.compile(r"R([1-3])_(feedback|random)")
CAUSES = ("漏框", "框错行", "数字错", "单位错", "百分比错", "无错误", "未判定")


def annotation_digest(result: list) -> str:
    return sha(json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode())


def parse_rows(result, width, height):
    """LS 的两个区域字段通过 id 关联，不能依赖导出数组中的顺序。"""
    boxes, texts, rows = {}, {}, {}
    if not isinstance(result, list) or len(result) != 6:
        raise ValueError("须有三个行框和三条对应转录")
    for entry in result:
        rid, v = entry["id"], entry["value"]
        if not rid or entry.get("to_name", "image") != "image":
            raise ValueError("区域 id 或目标控件不存在")
        if (entry.get("image_rotation", 0) != 0 or v.get("rotation", 0) != 0
                or entry.get("rotation", 0) != 0):
            # 拦截带旋转角度的标注框（TC-07），确保检测与裁剪坐标严格水平对齐
            raise ValueError(f"{rid} 图像或区域存在旋转")
        if (entry.get("original_width", width), entry.get("original_height", height)) != (width, height):
            raise ValueError(f"{rid} 图像尺寸不匹配")
        if entry["type"] == "rectanglelabels" and entry.get("from_name", "row_label") == "row_label":
            labels = v["rectanglelabels"]
            if rid in boxes or len(labels) != 1 or labels[0] not in LABELS:
                raise ValueError(f"{rid} 重复区域或类别无效")
            boxes[rid] = v
        elif entry["type"] == "textarea" and entry.get("from_name", "transcription") == "transcription":
            text = v["text"]
            if (rid in texts or not isinstance(text, list) or len(text) != 1
                    or not isinstance(text[0], str) or not text[0].strip()
                    or any(s in text[0] for s in "\r\n\t")):
                raise ValueError(f"{rid} 须有一条非空单行转录")
            texts[rid] = text[0].strip()
        else:
            raise ValueError(f"{rid} 非目标控件")
    if set(boxes) != set(texts):
        raise ValueError("区域 id 无法对应")
    for rid, v in boxes.items():
        label = v["rectanglelabels"][0]
        if label in rows:
            raise ValueError(f"{label} 重复行框")
        x, y, w, h = (v[k] for k in ("x", "y", "width", "height"))
        if (not all(type(n) in (float, int) and math.isfinite(n) for n in (x, y, w, h))
                or not 0 <= x < x + w <= 100 or not 0 <= y < y + h <= 100):
            raise ValueError(f"{label} 非正框或百分比越界")
        box = [round(x / 100 * width), round(y / 100 * height),
               round((x + w) / 100 * width), round((y + h) / 100 * height)]
        if box[0] == box[2] or box[1] == box[3]:
            raise ValueError(f"{label} 像素框为空")
        rows[label] = dict(row_label=label, text=texts[rid], bbox=box,
                           yolo=[(x + w / 2) / 100, (y + h / 2) / 100, w / 100, h / 100])
    if set(rows) != set(LABELS):
        raise ValueError("缺行")
    return [rows[k] for k in LABELS]


def roster(root, version):
    """逐轮重新构建累计名单。未被当前分支选中的候选图永远不进入训练。"""
    parts = load_partitions(root)
    if version in EVAL:
        return {r["image_id"]: {**r, "reason": "evaluation"} for r in parts if r["split"] == version}
    records = {r["image_id"]: {**r, "reason": "cold_start"} for r in parts if r["split"] == "R0_train"}
    if version == "R0":
        return records
    m = VERSION.fullmatch(version)
    if not m:
        raise ValueError(f"未知版本 {version}")
    k = round_budget(parts)
    for n in range(1, int(m[1]) + 1):
        rd = f"R{n}"
        name = f"{rd}_{m[2]}"
        s = load_locked(root / "data_assets/selections" / (name + ".json"))
        pool = {r["image_id"]: r for r in parts if r["round"] == rd}
        if s["version"] != name or len(s["selected"]) != k or not s.get("created_at"):
            raise ValueError(f"{name} 清单不完整")
        products, groups = set(), {}
        for i in s["selected"]:
            if i not in pool or pool[i]["product_id"] in products:
                raise ValueError(f"{i} 不在 {rd} 候选池或同商品重复入选")
            products.add(pool[i]["product_id"])
            group = selection_key(pool[i])
            if group in groups:
                raise ValueError(f"{name} 匹配组 {group} 重复入选")
            groups[group] = {"image_id": i, "product_id": pool[i]["product_id"]}
            reason = s.get("reasons", {}).get(i, "random" if m[2] == "random" else None)
            if not isinstance(reason, str) or not reason:
                raise ValueError(f"{i} 缺少选样依据")
            records[i] = {**pool[i], "reason": reason}
        if k != 8 and s.get("chosen_groups") != groups:
            raise ValueError(f"{name} 匹配组与入选商品不符")
        changed = set(s["cumulative"]) ^ set(records)
        if changed or len(s["cumulative"]) != 24 + k * n:
            raise ValueError(f"{name} 累计名单与历史冲突 {sorted(changed)}")
    return records


def _task(task, record, aid):
    """复核时与发布时分别核对同一份人工标注。"""
    i, h = record["image_id"], record["image_sha256"]
    try:
        data = task["data"]
        external = data.get("external_id", "")
        if not (data.get("image_id") == i and external.startswith(h + "_")
                and len(external) > len(h) + 1):
            raise ValueError("任务外部编号与归正图不匹配")
        if data.get("study") or data.get("draft") or data.get("mode") in ("manual", "assisted"):
            raise ValueError("计时首稿不得入训")
        for k in ("product_id", "image_sha256", "split"):
            if data.get(k, record[k]) != record[k]:
                raise ValueError(f"{k} 与分区锁不符")
        anns = [a for a in task.get("annotations", []) if str(a.get("id")) == str(aid)]
        if len(anns) != 1 or anns[0].get("was_cancelled") is not False:
            raise ValueError("需唯一、未取消的人工标注")
        if (anns[0].get("skipped") or anns[0].get("is_draft")
                or anns[0].get("completed_by", 1) is None):
            raise ValueError("非人工正式提交")
        result = anns[0]["result"]
        rows = parse_rows(result, record["width"], record["height"])
        return external, external[len(h) + 1:], annotation_digest(result), rows
    except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f"image_id={i} annotation_id={aid} {exc}") from exc


def _db(root):
    from backend.store import init_db
    init_db(root)
    db = sqlite3.connect(root / "registry/feedback_queue.db")
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS adjudications(
        image_id TEXT NOT NULL, task_id TEXT NOT NULL, annotation_id TEXT NOT NULL,
        reviewer TEXT NOT NULL, main_error TEXT NOT NULL, reviewed_at TEXT NOT NULL,
        digest TEXT NOT NULL, external_id TEXT PRIMARY KEY)""")
    return db


def _index(tasks):
    index = {}
    for task in tasks:
        i = task["data"]["image_id"]
        if not task.get("id") or i in index:
            raise ValueError(f"{i} 重复任务或缺少任务编号")
        index[i] = task
    return index


def approve(root, tasks, decisions):
    """由复核人明确指定最终 annotation_id。绝不默认取最新、首个结果或预测。"""
    parts = {r["image_id"]: r for r in load_partitions(root)}
    jobs = _index(tasks)
    allowed = {}
    seen = set()
    with closing(_db(root)) as db, db:
        for d in decisions:
            i, tid, aid = d["image_id"], str(d["task_id"]), str(d["annotation_id"])
            reviewer = d["reviewer"].strip()
            cause = d.get("main_error") or "未判定"
            if (not reviewer or not aid or i in seen or i not in parts or i not in jobs
                    or tid != str(jobs[i]["id"]) or cause not in CAUSES):
                raise ValueError(f"image_id={i} annotation_id={aid} 复核登记不完整、重复或不一致")
            seen.add(i)
            r = parts[i]
            if r["split"] == "candidates_R1_R3":
                rd = r["round"]
                if rd not in allowed:
                    allowed[rd] = set(roster(root, rd + "_feedback")) | set(roster(root, rd + "_random"))
                if i not in allowed[rd]:
                    raise ValueError(f"image_id={i} annotation_id={aid} 未入选并集")
            external, version, digest, _ = _task(jobs[i], r, aid)
            if (root / f"data_assets/ground_truth_eval/{r['split']}.json").exists():
                raise ValueError(f"{i} 评测真值已冻结")
            prior = db.execute("SELECT ls_task_id, sync_status FROM ls_tasks WHERE external_id=?",
                               (external,)).fetchone()
            if prior and (str(prior["ls_task_id"]) != tid or prior["sync_status"] != "synced"):
                raise ValueError(f"{i} 历史 Label Studio 任务编号不匹配或尚未同步")
            db.execute("""INSERT INTO ls_tasks
                (image_sha256,model_version,external_id,ls_task_id,sync_status,
                 review_status,reviewer,approved_annotation_id,annotation_sha256)
                VALUES(?,?,?,?,'synced','approved',?,?,?)
                ON CONFLICT(image_sha256,model_version) DO UPDATE SET
                    review_status='approved',reviewer=excluded.reviewer,
                    approved_annotation_id=excluded.approved_annotation_id,
                    annotation_sha256=excluded.annotation_sha256
                """, (r["image_sha256"], version, external, tid, reviewer, aid, digest))
            db.execute("INSERT OR REPLACE INTO adjudications VALUES(?,?,?,?,?,?,?,?)",
                       (i, tid, aid, reviewer, cause, datetime.now(timezone.utc).isoformat(), digest, external))
    if not seen:
        raise ValueError("未登记任何人工复核结果")
    return len(seen)


def _reviewed(root, db, r, task):
    i, h = r["image_id"], r["image_sha256"]
    rec = db.execute("""SELECT t.*, a.main_error, a.reviewed_at
        FROM ls_tasks t JOIN adjudications a ON a.external_id=t.external_id
        AND a.task_id=t.ls_task_id AND a.annotation_id=t.approved_annotation_id
        AND a.digest=t.annotation_sha256 AND a.reviewer=t.reviewer
        WHERE a.image_id=? AND t.image_sha256=? AND t.ls_task_id=?
        AND t.sync_status='synced' AND t.review_status='approved'
        AND t.reviewer<>''""", (i, h, str(task["id"]))).fetchall()
    if len(rec) != 1:
        raise ValueError(f"image_id={i} task_id={task['id']} 无唯一已同步并复核记录")
    approved = rec[0]
    aid = approved["approved_annotation_id"]
    external, _, digest, rows = _task(task, r, aid)
    if (approved["external_id"] != external or approved["annotation_sha256"] != digest
            or sha((root / r["path"]).read_bytes()) != h):
        raise ValueError(f"image_id={i} annotation_id={aid} 复核后的图像或标注发生变化")
    return dict(r, rows=rows, annotation_sha256=digest, task_id=str(task["id"]),
                annotation_id=aid, reviewer=approved["reviewer"], reviewed_at=approved["reviewed_at"],
                main_error=approved["main_error"])


def _paths(root, version):
    m = VERSION.fullmatch(version)
    if not m:
        if version != "R0":
            raise ValueError("训练版本无效")
        return None, "baseline", 24
    parent = "R0" if m[1] == "1" else f"R{int(m[1]) - 1}_{m[2]}"
    return parent, m[2], 24 + round_budget(load_partitions(root)) * int(m[1])


def _check_images(root, images, expected):
    if len(images) != len(expected) or {r["image_id"] for r in images} != set(expected):
        raise ValueError("冻结名单与实际图数不符")
    for r in images:
        i = r["image_id"]
        if (any(r[k] != expected[i][k] for k in ("product_id", "image_sha256", "sha256", "reason"))
                or any(r.get(k) != expected[i].get(k) for k in
                       ("selection_group", "pre_read", "r0_prelabel", "basis", "source", "barcode", "source_url", "license"))
                or [p["row_label"] for p in r["rows"]] != list(LABELS)
                or sha((root / r["path"]).read_bytes()) != r["image_sha256"]):
            raise ValueError(f"image_id={i} 标注、身份或图像摘要核验失败")


def load_truth(root: Path, split: str):
    """仅在门禁校验或终局评测时调用。禁止用于确定训练集内容。"""
    if split not in EVAL:
        raise ValueError("仅允许读取固定验证集或锁定测试集")
    path = root / f"data_assets/ground_truth_eval/{split}.json"
    if split == "locked_test":
        # 先验终局封条与摘要文件，任何失败都发生在读取测试真值及图片之前。
        seal = root / "registry/final_freeze.json"
        if not seal.is_file():
            raise ValueError("终局尚未冻结，禁止解锁测试集")
        locks = load_locked(seal)["locks"]
        if (locks["truth"] != path.with_suffix(".json.sha256").read_text().strip()
                or locks["partition"] != sha((root / "registry/locked_test_lock.json").read_bytes())):
            raise ValueError("终局封条与测试摘要锁不一致")
    expected = roster(root, split)
    images = load_locked(path)
    if any(r["path"] != expected[r["image_id"]]["path"] for r in images):
        raise ValueError("评测图路径异常")
    _check_images(root, images, expected)
    return images


def _file_hashes(folder, names):
    return {n: sha((folder / n).read_bytes()) for n in sorted(names)}


def _payload_names(ids):
    return ({"yolo/data.yaml", "paddle_rec/rec_gt.txt"}
            | {f"yolo/images/{i}.png" for i in ids}
            | {f"yolo/labels/{i}.txt" for i in ids}
            | {f"paddle_rec/images/{i}_{k}.png" for i in ids for k in LABELS})


def verify_snapshot(root: Path, version: str):
    """训练前复验分区、分支继承、裁图和标签。拒绝未经登记的额外训练图。"""
    parent, branch, count = _paths(root, version)
    expected = roster(root, version)
    folder = root / "data_assets/snapshots" / version
    manifest = load_locked(folder / "manifest.json")
    if (manifest["dataset_version"], manifest["parent_version"], manifest["branch"],
            len(manifest["images"])) != (version, parent, branch, count):
        raise ValueError("版本或配额不符")
    for r in manifest["images"]:
        if r["path"] != f"data_assets/snapshots/{version}/yolo/images/{r['image_id']}.png":
            raise ValueError(f"{r['image_id']} 训练图路径异常")
    _check_images(root, manifest["images"], expected)
    names = _payload_names(expected)
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    if (actual != names | {"manifest.json", "manifest.json.sha256"}
            or manifest["files"] != _file_hashes(folder, names)):
        raise ValueError("训练数据文件集合或摘要不符")
    return manifest


def _write_train(root, dest, version, images):
    parent, branch, count = _paths(root, version)
    if len(images) != count or sum(len(r["rows"]) for r in images) != 3 * count:
        raise ValueError(f"{version} 未达到 {count} 图 / {3 * count} 行")
    if parent:
        # 校验分支历史继承一致性：父版本已入训样本的标注摘要不得在后续轮次被篡改
        prior = verify_snapshot(root, parent)
        by_id = {r["image_id"]: r for r in images}
        for old in prior["images"]:
            if old["annotation_sha256"] != by_id[old["image_id"]]["annotation_sha256"]:
                raise ValueError(f"{old['image_id']} 未沿用父版本复核结果")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(f"{dest} 不得覆盖")
    # 先在同盘临时目录原子构建 YOLO 检测集与 PaddleOCR 裁剪行图识别集，全部校验无误后再设为只读并重命名落盘
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / version
        for d in ("yolo/images", "yolo/labels", "paddle_rec/images"):
            (stage / d).mkdir(parents=True)
        rec = []
        for r in images:
            i = r["image_id"]
            raw = (root / r["path"]).read_bytes()
            if sha(raw) != r["image_sha256"]:
                raise ValueError(f"{i} 图像内容已变更")
            r["path"] = f"data_assets/snapshots/{version}/yolo/images/{i}.png"
            path = stage / f"yolo/images/{i}.png"
            path.write_bytes(raw)
            detector = []
            with Image.open(path) as img:
                for idx, row in enumerate(r["rows"]):
                    detector.append(f"{idx} " + " ".join(f"{v:.10f}" for v in row["yolo"]))
                    rel = f"images/{i}_{row['row_label']}.png"
                    img.crop(row["bbox"]).save(stage / "paddle_rec" / rel)
                    rec.append(rel + "\t" + row["text"])
            (stage / f"yolo/labels/{i}.txt").write_text("\n".join(detector) + "\n", encoding="utf-8")
        (stage / "paddle_rec/rec_gt.txt").write_text("\n".join(rec) + "\n", encoding="utf-8")
        # 训练配置不得引用锁定测试集；评测独立由 gatekeeper 读取。
        (stage / "yolo/data.yaml").write_text("train: images\nval: null\nnames:\n" +
            "".join(f"  {idx}: {k}\n" for idx, k in enumerate(LABELS)), encoding="utf-8")
        files = _file_hashes(stage, _payload_names([r["image_id"] for r in images]))
        distribution = {k: dict(Counter(r[k] for r in images))
                        for k in ("source", "condition", "reason", "main_error")}
        manifest = dict(dataset_version=version, parent_version=parent, branch=branch,
                        images=images, image_count=len(images), row_count=len(rec),
                        files=files, distributions=distribution,
                        created_at=datetime.now(timezone.utc).isoformat())
        for name in files:
            (stage / name).chmod(0o444)
        dump_locked(stage / "manifest.json", manifest)
        stage.rename(dest)
    return verify_snapshot(root, version)


def publish(root: Path, version: str, tasks: list, *, filter_union=False):
    """严格模式要求传入的任务集合精确等于累计名单。并集导出须显式开启过滤。"""
    expected = roster(root, version)
    index = _index(tasks)
    if filter_union and VERSION.fullmatch(version):
        other = "random" if version.endswith("feedback") else "feedback"
        allowed = set(expected) | set(roster(root, version[:3] + other))
        if set(index) - allowed:
            raise ValueError(f"并集外 image_id={sorted(set(index) - allowed)}")
        index = {k: v for k, v in index.items() if k in expected}
    if set(index) != set(expected):
        raise ValueError(f"{version} 名单冲突，多余 image_id={sorted(set(index) - set(expected))}，"
                         f"缺少 image_id={sorted(set(expected) - set(index))}")
    with closing(_db(root)) as db:
        images = [_reviewed(root, db, expected[i], index[i]) for i in sorted(expected)]
    if version in EVAL:
        _check_images(root, images, expected)
        dump_locked(root / f"data_assets/ground_truth_eval/{version}.json", images)
        return images
    return _write_train(root, root / "data_assets/snapshots" / version, version, images)


def preview(root, version, out: Path, limit=6):
    """输出本地 HTML 抽检页，原图重绘框与原分辨率行图并排，无外部资源。"""
    manifest = verify_snapshot(root, version)
    if out.resolve().is_relative_to((root / "data_assets/snapshots").resolve()):
        raise ValueError("抽检结果不可写入已冻结快照")
    out.mkdir(parents=True, exist_ok=False)
    page = ['<!doctype html><meta charset="utf-8"><title>导出抽检</title>',
            '<style>img{max-width:44vw}td{padding:8px}body{font:18px system-ui}</style><table>']
    for r in manifest["images"][:limit]:
        key = r["image_id"]
        with Image.open(root / r["path"]) as img:
            draw = ImageDraw.Draw(img)
            page.append(f'<tr><td>{key}<br><img src="{key}.png"></td><td>')
            for row, color in zip(r["rows"], ("#E53935", "#1E88E5", "#43A047")):
                x, y, xx, yy = row["bbox"]
                draw.rectangle((x, y, xx - 1, yy - 1), outline=color, width=max(img.width // 400, 1))
                name = key + "_" + row["row_label"] + ".png"
                src = root / f"data_assets/snapshots/{version}/paddle_rec/images" / name
                (out / name).write_bytes(src.read_bytes())
                page.append(f'<img src="{name}"><br>{html.escape(row["text"])}<br>')
            img.save(out / f"{key}.png")
            page.append("</td></tr>")
    (out / "index.html").write_text("".join(page) + "</table>", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("approve", "publish", "preview"):
        child = sub.add_parser(name)
        if name != "preview":
            child.add_argument("--tasks", type=Path, nargs="+", required=True)
        if name == "approve":
            child.add_argument("--decisions", type=Path, required=True)
        else:
            child.add_argument("--version", required=True)
        if name == "publish":
            child.add_argument("--filter-union", action="store_true")
        if name == "preview":
            child.add_argument("--out", type=Path, required=True)
            child.add_argument("--limit", type=int, default=6)
    args = p.parse_args()
    if args.command == "preview":
        preview(args.root, args.version, args.out, args.limit)
        return
    tasks = [task for path in args.tasks for task in json.loads(path.read_text(encoding="utf-8-sig"))]
    if args.command == "approve":
        with args.decisions.open(encoding="utf-8-sig", newline="") as f:
            count = approve(args.root, tasks, csv.DictReader(f))
        print(f"登记复核 {count} 张")
    else:
        result = publish(args.root, args.version, tasks, filter_union=args.filter_union)
        count = len(result) if isinstance(result, list) else result["image_count"]
        print(args.version, count, "张")


if __name__ == "__main__":
    main()
