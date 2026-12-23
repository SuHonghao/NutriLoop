"""离线核验 R1–R3 的分支继承和人工签收。仅显式指定全新目录时导出本轮增量。"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.export_snapshot import (CAUSES, _payload_names, _task, approve, publish,
                                     roster, verify_snapshot)
from scripts.ingest_and_split import SPLITS, dump_locked, load_locked, load_partitions, sha
from scripts.ls_api_client import build_task, matches
from scripts.select_round import ROUNDS, labor, load_union, target

EXPORTS = ("review.json", "review-decisions.json")


def branches(rd):
    return (rd + "_feedback", rd + "_random")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def copy_file(src, dst, name, *, as_name=None):
    """仅复制白名单中的常规文件。解压后的只读位可能已丢失，原目录权限保持原状。"""
    source, dest = src / name, dst / (as_name or name)
    require(source.is_relative_to(src) and source.resolve() == source and source.is_file(),
            f"资料缺失或路径异常 {name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    dest.chmod(0o400)


def copy_locked(src, dst, name):
    copy_file(src, dst, name)
    copy_file(src, dst, str(name) + ".sha256")
    return load_locked(dst / name)


def load_round(src, tmp, records, rd):
    # 仅取本轮的训练来源，测试集和验证集只核分区元数据，不遍历原图目录。
    pool = {r["image_id"]: r for r in records if r["round"] == rd}
    require(len(pool) == (24 if rd == "R0" else 40), f"{rd} 图片配额异常")
    for i, r in pool.items():
        name = f"data_assets/desensitized/{i}.png"
        require(r["path"] == name, f"{i} 脱敏图路径异常")
        if rd == "R0" and not (src / name).exists() and not (src / name).is_symlink():
            # 离线包避免重复传输 24 张。复用 R0 快照里的同一份整图，仅在隔离区补齐路径。
            frozen = f"data_assets/snapshots/R0/yolo/images/{i}.png"
            copy_file(src, tmp, frozen, as_name=name)
        else:
            copy_file(src, tmp, name)
        require(sha((tmp / name).read_bytes()) == r["image_sha256"], f"{i} 图片摘要异常")
    if rd == "R0":
        return pool
    sel = Path("data_assets/selections")
    for kind in ("random", "predictions", "feedback", "union"):
        copy_locked(src, tmp, sel / f"{rd}_{kind}.json")
    for i in pool:
        for kind in ("vote", "ack"):
            copy_locked(src, tmp, sel / f"{rd}_blind" / f"{i}.{kind}.json")
    # 反馈版未获准入时可以保留较早的线上版本。随机版不提供线上预测。
    online = {"R0", *(n + "_feedback" for n in ROUNDS[:ROUNDS.index(rd)])}
    union = {r["image_id"]: pool[r["image_id"]] | r for r in load_union(tmp, rd)}
    require(20 <= len(union) <= 40 and all(r["model_version"] in online for r in union.values()),
            f"{rd} 并集或原始预测版本异常")
    if rd == "R1":
        require(len(union) == 27, "与交接时 R1 的 27 张并集不一致")
    return union


def check_parent(src, tmp, version, history):
    base = Path("data_assets/snapshots") / version
    copy_locked(src, tmp, base / "manifest.json")
    for name in _payload_names(roster(tmp, version)):
        copy_file(src, tmp, base / name)
    for frozen in verify_snapshot(tmp, version)["images"]:
        i = frozen["image_id"]
        decision, rows = history[i]
        require(rows == frozen["rows"] and all(str(decision[k]) == str(frozen[k]) for k in
                ("task_id", "annotation_id", "main_error", "annotation_sha256")),
                f"{i} 与冻结的 {version} 标注不一致")


def clean_annotation(ann, i):
    user = ann.get("completed_by")
    if isinstance(user, dict):
        user = user.get("id")
    require(type(user) is int and user > 0, f"{i} 缺少人工提交者编号")
    seconds = ann.get("lead_time")
    require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0,
            f"{i} 工时缺失或无效")
    # result 必须逐字保留供父版本摘要核对。遇到额外元数据时停下，避免将其带入交接包。
    fields = {"from_name", "to_name", "type", "id", "original_height", "original_width",
              "image_rotation", "rotation", "value"}
    for item in ann["result"]:
        values = ({"text"} if item["type"] == "textarea" else
                  {"x", "y", "width", "height", "rotation", "rectanglelabels"})
        require(set(item) <= fields and set(item["value"]) <= values
                and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", item["id"]),
                f"{i} 标注内含意外的区域元数据")
    return dict(id=ann["id"], result=ann["result"], completed_by=user,
                was_cancelled=False, lead_time=seconds)


def checked_batch(rd, tasks, decisions, expected):
    """核对原件后只带走必要字段。不同轮的 LS 实例可能从相同的任务编号开始。"""
    require(len(tasks) == len(decisions) == len(expected)
            and {t["data"]["image_id"] for t in tasks} == set(expected)
            and {d["image_id"] for d in decisions} == set(expected)
            and len({str(t["id"]) for t in tasks}) == len(tasks),
            f"{rd} 任务、裁定与名单未一一对应")
    by_image = {d["image_id"]: d for d in decisions}
    jobs, approved, operators, audit = [], [], {}, {}
    for task in tasks:
        i = task["data"]["image_id"]
        d, rec = by_image[i], expected[i]
        require(str(d["task_id"]) == str(task["id"]) and d["reviewer"].strip()
                and d["main_error"] in CAUSES and len(task["annotations"]) == 1,
                f"{i} 缺少唯一的人工签收记录")
        ann = task["annotations"][0]
        require(all(type(x) is int and x > 0 for x in (task["id"], ann["id"])), f"{i} 任务编号异常")
        external, _, digest, rows = _task(task, rec, d["annotation_id"])
        require(d.get("annotation_sha256", digest) == digest, f"{i} 审核记录与转录不符")
        clean = dict(id=task["id"], data=dict(image_id=i, external_id=external),
                     annotations=[clean_annotation(ann, i)])
        if rd != "R0":
            model = rec["model_version"]
            # 用封存读数重建预测，比较时忽略只在原机有效的图片 URL。这里没有网络请求。
            ref = build_task("http://127.0.0.1/", i, rec["image_sha256"] + "_" + model, model,
                             rec["rows"], rec["width"], rec["height"])
            del ref["data"]["image"]
            require(len(task["predictions"]) == 1 and matches(task, ref),
                    f"{i} 原始预测与封存记录不一致")
            clean["predictions"] = ref["predictions"]
        alias = operators.setdefault(d["reviewer"], f"{rd}-reviewer-{len(operators)+1}")
        decision = dict(image_id=i, task_id=task["id"], annotation_id=ann["id"],
                        reviewer=alias, main_error=d["main_error"], annotation_sha256=digest)
        jobs.append(clean)
        approved.append(decision)
        audit[i] = (decision, rows)
    return (jobs, approved), audit


def prepare(src, tmp, rd):
    copy_locked(src, tmp, "registry/locked_test_lock.json")
    for split in SPLITS:
        copy_locked(src, tmp, f"data_assets/partitions/{split}.json")
    records = load_partitions(tmp)
    old, history = [], {}
    for prev in ("R0", *ROUNDS[:ROUNDS.index(rd)]):
        expected = load_round(src, tmp, records, prev)
        values = [copy_locked(src, tmp, Path("scratch") / prev / name) for name in EXPORTS]
        batch, audit = checked_batch(prev, *values, expected)
        old.append(batch)
        history.update(audit)
        for version in (("R0",) if prev == "R0" else branches(prev)):
            check_parent(src, tmp, version, history)
    return old, load_round(src, tmp, records, rd)


def read_review(rd, review, tmp, union):
    local = tmp / "received"
    receipt = copy_locked(review, local, "receipt.json")
    require(receipt["confirmed"] is True and receipt["images"] == len(union)
            and receipt["rows"] == 3 * len(union) and set(receipt["files"]) == set(EXPORTS)
            and receipt.get("round", rd) == rd, f"{rd} 人工签收回执不完整")
    values = []
    for name in EXPORTS:
        values.append(copy_locked(review / "exports", local, name))
        require(sha((local / name).read_bytes()) == receipt["files"][name],
                f"{name} 与签收回执不符")
    batch, _ = checked_batch(rd, *values, union)
    return batch


def build(tmp, rd, old, new, dest):
    # 每轮单独登记。累计发布按 image_id 关联，工时只传本轮导出。数据库仅存在于隔离工作区。
    all_tasks = []
    for tasks, decisions in [*old, new]:
        require(approve(tmp, tasks, decisions) == len(tasks), "裁定登记数量不符")
        all_tasks.extend(tasks)
    count = 24 + 20 * int(rd[1])
    report = dict(round=rd, images_per_branch=count, rows_per_branch=3 * count)
    delta = tmp / "delta"
    for name, values in zip(EXPORTS, new):
        rel = Path("scratch") / rd / name
        report[rel.as_posix()] = dump_locked(delta / rel, values)
    for version in branches(rd):
        info = publish(tmp, version, all_tasks, filter_union=True)
        require((info["image_count"], info["row_count"]) == (count, 3 * count), "分支配额异常")
        path = tmp / "data_assets/snapshots" / version / "manifest.json"
        report[version] = sha(path.read_bytes())
    times = labor(tmp, rd, delta / "scratch" / rd / "review.json")
    require(times["union_count"] == len(times["per_image_s"]) == len(new[0])
            and len(times["intersection"]) == 40 - len(new[0]), "工时范围与冻结并集不符")
    # 两支与工时全部核验后才交付增量。原始凭据、实例、数据库和未脱敏导出不并入结果。
    for version in branches(rd):
        rel = Path("data_assets/snapshots") / version
        (delta / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp / rel).rename(delta / rel)
    times_path = target(tmp, rd, "labor")
    copy_locked(tmp, delta, times_path.relative_to(tmp))
    report[rd + "_labor"] = sha(times_path.read_bytes())
    report["review_receipt"] = sha((tmp / "received/receipt.json").read_bytes())
    dump_locked(delta / "publish.json", report)
    require(not dest.exists() and not dest.is_symlink(), "输出目录已存在")
    delta.rename(dest)


def run(src, review, dest=None, rd="R1"):
    require(rd in ROUNDS, "轮次必须为 R1、R2 或 R3")
    src, review = src.resolve(), review.resolve()
    if dest is not None:
        require(not dest.exists() and not dest.is_symlink(), "请指定尚不存在的输出目录")
        dest = dest.resolve()
        require(dest.parent.is_dir() and not any(dest.is_relative_to(p) for p in (src, review)),
                "请在资料和复核目录之外，已有的父目录下指定新目录")
    with TemporaryDirectory(dir=dest.parent if dest else None, prefix="nutriloop-") as folder:
        tmp = Path(folder).resolve()
        old, union = prepare(src, tmp, rd)
        print(f"已核验全部父版本、{rd} 筛查 40 张及入选并集 {len(union)} 张。")
        if not (review / "receipt.json").exists():
            print(f"等待 {len(union)} 张人工精标复核的完整回执。尚未发布，未启动训练。")
            return 2
        new = read_review(rd, review, tmp, union)
        if dest is None:
            print(f"已通过 {len(union)} 张、{3*len(union)} 行人工导出检查。指定 --publish-to 才会生成快照。")
        else:
            build(tmp, rd, old, new, dest)
            print(f"两支各 {24+20*int(rd[1])} 张，工时按并集去重。增量保存在 {dest}，未启动训练。")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", choices=ROUNDS, default="R1", help="待核验的轮次，默认 R1")
    parser.add_argument("--root", required=True, type=Path, help="组内离线资料根目录")
    parser.add_argument("--review-dir", required=True, type=Path, help="含 receipt.json 和 exports 的复核目录")
    parser.add_argument("--publish-to", type=Path, help="明确发布至全新目录，省略时只检查")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        return run(args.root, args.review_dir, args.publish_to, args.round)
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        print(f"核验失败，已停止。{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
