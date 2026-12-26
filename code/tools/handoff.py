"""在固定的训练工作树内恢复或核验组内材料。全程离线，不训练、不展示图片。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

CODE = Path(__file__).resolve().parents[1]
REPO = CODE.parent
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(CODE))

from scripts.cloud_runtime import git_commit, initial_files
from scripts.eval_io import digest, file_sha, read, run_identity
from scripts.export_snapshot import LABELS, _payload_names, _task, load_truth, roster, verify_snapshot
from scripts.gatekeeper import is_approved
from scripts.ingest_and_split import load_locked, load_partitions
from scripts.select_round import ROUNDS, labor, load_union, target
from scripts.train_baseline_and_round import verify_run
from tools.publish_round import EXPORTS, branches, checked_batch, copy_file, prepare, require

PIN = "35597ee727a8d4f9c8b42d99889b2c9c5bce4f83"
ASSETS = REPO / "results/checks/handoff_assets.json"
LATER = {"R2": 1, "R3": 2, "locked_test": 3}
BASE = ("initial", "baseline", "R0", "R1")


def worktree(path):
    root = path.resolve(strict=True)
    top = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--show-toplevel"], text=True)
    require(Path(top.strip()).resolve() == root and git_commit(root) == PIN,
            f"请使用干净的训练工作树，提交应为 {PIN}")
    return root


def unpack(folder, stage, part):
    spec = read(ASSETS)[part]
    require(spec["file"] == "NL-" + part + ".zip", "交接清单文件名异常")
    archive = folder / spec["file"]
    require(archive.resolve() == archive and archive.is_file() and archive.stat().st_size == spec["bytes"]
            and file_sha(archive) == spec["sha256"], f"{part} 材料包缺失或摘要异常")
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) == spec["count"], f"{part} 文件数或唯一性异常")
        for entry in z.infolist():
            name = entry.filename
            rel = PurePosixPath(name)
            kind = stat.S_IFMT(entry.external_attr >> 16)
            require(rel.as_posix() == name and not rel.is_absolute() and ".." not in rel.parts
                    and "\\" not in name and ":" not in name and ".git" not in rel.parts
                    and not entry.is_dir() and kind in (0, stat.S_IFREG), "材料包含非法路径或链接")
            path = stage / rel
            require(path.resolve() == path and path.is_relative_to(stage), "材料路径不安全")
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(entry) as source, path.open("xb") as output:
                shutil.copyfileobj(source, output)
            path.chmod(0o400)


def install(stage, root):
    """先对整批查冲突，再用同文件系统的独占链接安装，已有文件不修改。"""
    pending = []
    for path in stage.rglob("*"):
        require(not path.is_symlink(), "暂存目录出现链接")
        if path.is_dir():
            continue
        dest = root / path.relative_to(stage)
        require(dest.resolve() == dest and not dest.is_symlink(), "目标位置存在软链接")
        if dest.exists():
            require(dest.is_file() and file_sha(path) == file_sha(dest), "目标存在内容不同的文件，未覆盖")
        else:
            pending.append((path, dest))
    for path, dest in pending:
        dest.parent.mkdir(parents=True, exist_ok=True)
        require(dest.resolve() == dest, "目标路径变化")
        os.link(path, dest)
    print(f"新增 {len(pending)} 个文件。已有同内容文件保持原样。")


def verify(root, config_root=None):
    policy = load_locked(root / "registry/eval_policy.json")
    require(policy["p95_limit_ms"] == 500, "冻结时延目标不符")
    initial = initial_files(root, read((config_root or root) / "configs/training.json"))
    require(initial == read(root / "registry/initial_lock.json"), "官方预训练材料不一致")
    entry = verify_run(root, "R0")
    require(entry["git_commit"] == PIN and entry["completed_steps"] == {"det": 300, "rec": 300}
            and entry["initial"] == initial["initial"] and is_approved(root, "R0"), "R0 训练或准入记录异常")
    state = read(root / "registry/deployment_state.json")
    require(is_approved(root, state["current"]) and state["thresholds"] == policy["thresholds"]
            and load_locked(root / "registry/loop_check.json")["passed"] is True, "线上指针或回流未通过")
    require(len(load_truth(root, "val_fixed")) == 6, "固定验证集异常")
    cold = roster(root, "R0")
    for r in cold.values():
        require(file_sha(root / r["path"]) == r["image_sha256"], "冷启动整图不符")
    old = [load_locked(root / "scratch/R0" / name) for name in EXPORTS]
    _, history = checked_batch("R0", *old, cold)
    for r in verify_snapshot(root, "R0")["images"]:
        d, rows = history[r["image_id"]]
        require(d["annotation_sha256"] == r["annotation_sha256"] and rows == r["rows"], "R0 回执不符")
    for item in load_partitions(root):
        if item["round"] == "R1":
            require(file_sha(root / item["path"]) == item["image_sha256"], "R1 候选图摘要不符")
    union = {r["image_id"]: r for r in load_union(root, "R1")}
    path = root / "scratch/R1/ai_drafts.json"
    drafts = load_locked(path)
    receipt = load_locked(path.with_name("draft_check.json"))
    require(set(drafts) == set(union) and len(union) == receipt["images"] == 27
            and receipt["rows"] == 81 and receipt["sha256"] == file_sha(path), "R1 草稿与并集不一致")
    for i, rows in drafts.items():
        require([r["row_label"] for r in rows] == list(LABELS), "R1 草稿缺行")
        for row in rows:
            x, y, right, bottom = row["bbox"]
            require(0 <= x < right <= union[i]["width"] and 0 <= y < bottom <= union[i]["height"]
                    and row["text"].strip(), "R1 草稿框或转录异常")
    print("R0 官方初始材料、训练、准入与回流通过。固定验证 6 张，R1 并集 27 张，AI 草稿 81 行。")


def gate(root, rounds):
    if not rounds:
        return
    history = read(root / "registry/gate_history.json")
    policy = load_locked(root / "registry/eval_policy.json")
    val = file_sha(root / "data_assets/ground_truth_eval/val_fixed.json")
    for rd in ROUNDS[:rounds]:
        for version in branches(rd):
            record = verify_run(root, version)
            require(record["git_commit"] == PIN and record["thresholds"] == policy["thresholds"],
                    f"{version} 训练协议不一致")
            # 随机分支只做离线对照，反馈分支允许未获上线批准，均须验证记录完整。
            require(any(h["version"] == version and h.get("policy") == digest(policy)
                        and h.get("val_sha256") == val
                        and h.get("validation", {}).get("identity") == run_identity(record)
                        and h["validation"].get("split") == "val_fixed" and h["validation"].get("total") == 18
                        for h in history), f"尚未完成 {version} 的固定验证")


def restore(root, assets, part=None):
    assets = assets.resolve(strict=True)
    if part:
        verify(root)
        gate(root, LATER[part])
    with TemporaryDirectory(dir=root, prefix=".handoff-") as temp:
        stage = Path(temp)
        if part:
            unpack(assets, stage, part)
            expected = {r["path"]: r["image_sha256"] for r in load_partitions(root) if r["round"] == part}
            require({p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()} == set(expected),
                    "分区文件范围异常")
            # 仅流式核对文件摘要，不解码、推理或输出测试内容。
            require(all(file_sha(stage / name) == h for name, h in expected.items()), "分区摘要异常")
        else:
            for key in BASE:
                unpack(assets, stage, key)
            for i, r in roster(stage, "R0").items():
                copy_file(stage, stage, f"data_assets/snapshots/R0/yolo/images/{i}.png", as_name=r["path"])
            verify(stage, root)
        install(stage, root)


def check_delta(source, tmp, rd, expected, old, stage):
    """只复制本轮两套快照、工时、最小人工导出和发布登记。"""
    report = load_locked(source / "publish.json")
    count = 24 + 20 * int(rd[1])
    require(report["round"] == rd and report["images_per_branch"] == count
            and report["rows_per_branch"] == count*3 and re.fullmatch("[0-9a-f]{64}", report["review_receipt"]),
            "发布登记异常")
    names = {"publish.json", "publish.json.sha256"}
    hashes = {f"scratch/{rd}/{name}": f"scratch/{rd}/{name}" for name in EXPORTS}
    hashes[rd + "_labor"] = f"data_assets/selections/{rd}_labor.json"
    for arm in branches(rd):
        base = f"data_assets/snapshots/{arm}/"
        hashes[arm] = base + "manifest.json"
        names.update(base + f for f in _payload_names(roster(tmp, arm)))
    require(set(report) == set(hashes) | {"round", "images_per_branch", "rows_per_branch", "review_receipt"},
            "发布登记含未知字段")
    for path in hashes.values():
        names.update([path, path + ".sha256"])
    actual = set()
    for p in source.rglob("*"):
        require(not p.is_symlink(), "发布包不能包含软链接")
        if not p.is_dir():
            actual.add(p.relative_to(source).as_posix())
    require(actual == names, "发布包文件白名单不匹配")
    for name in names:
        dest = f"scratch/{rd}/{name}" if name.startswith("publish.json") else name
        copy_file(source, stage, name, as_name=dest)
    require(load_locked(stage / "scratch" / rd / "publish.json") == report, "登记文件已变化")
    for key, path in hashes.items():
        require(report[key] == file_sha(stage / path), "发布摘要不符")
        load_locked(stage / path)
    batch = [load_locked(stage / "scratch" / rd / name) for name in EXPORTS]
    clean, audit = checked_batch(rd, *batch, expected)
    require(batch == list(clean), "人工导出含多余字段或未按轮次去敏")
    parts = {r["image_id"]: r for r in load_partitions(tmp)}
    for tasks, decisions in old:
        for t, d in zip(tasks, decisions):
            i = d["image_id"]
            audit[i] = d, _task(t, parts[i], d["annotation_id"])[3]
    for arm in branches(rd):
        rel = Path("data_assets/snapshots") / arm
        (stage / rel).rename(tmp / rel)
        frozen = verify_snapshot(tmp, arm)
        for item in frozen["images"]:
            d, rows = audit[item["image_id"]]
            require(rows == item["rows"] and d["annotation_sha256"] == item["annotation_sha256"]
                    and d["reviewer"] == item["reviewer"] and d["main_error"] == item["main_error"]
                    and str(d["annotation_id"]) == str(item["annotation_id"])
                    and str(d["task_id"]) == str(item["task_id"]), "分支人工标注记录不匹配")
    times = labor(tmp, rd, stage / "scratch" / rd / "review.json")
    require(times == load_locked(target(stage, rd, "labor")), "本轮重复样本或工时不一致")
    for arm in branches(rd):
        rel = Path("data_assets/snapshots") / arm
        (tmp / rel).rename(stage / rel)


def merge(root, source):
    source = source.resolve(strict=True)
    require(all(not (source / name).is_symlink() for name in ("publish.json", "publish.json.sha256")),
            "发布登记不能为链接")
    rd = load_locked(source / "publish.json")["round"]
    require(rd in ROUNDS, "未知发布轮次")
    verify(root)
    gate(root, ROUNDS.index(rd))
    with TemporaryDirectory(dir=root, prefix=".handoff-") as temp:
        tmp = Path(temp)
        old, expected = prepare(root, tmp, rd)
        stage = tmp / "delta"
        check_delta(source, tmp, rd, expected, old, stage)
        install(stage, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("restore", "verify", "merge"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--root", type=Path, required=True, help="固定提交的独立训练工作树")
        if action == "restore":
            cmd.add_argument("--assets", type=Path, required=True)
            cmd.add_argument("--part", choices=LATER, help="默认只装初始材料、基线、R0 和 R1")
        if action == "merge":
            cmd.add_argument("--source", type=Path, required=True, help="publish_round.py 生成的全新目录")
    args = parser.parse_args()
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    os.umask(0o077)
    try:
        root = worktree(args.root)
        if args.action == "restore":
            restore(root, args.assets, args.part)
        elif args.action == "merge":
            merge(root, args.source)
        else:
            verify(root)
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError, AttributeError,
            zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        print(f"核验未通过。{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
