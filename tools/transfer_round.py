"""组内按轮次搬运已核准的增量。默认不联网，不加载任何权重，不运行训练。"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import uuid
import zipfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import select_round as sel
from scripts.eval_io import file_sha, read, run_identity
from scripts.export_snapshot import _payload_names, verify_snapshot
from scripts.gatekeeper import is_approved
from scripts.ingest_and_split import load_locked, load_partitions
from scripts.train_baseline_and_round import verify_run
from tools.publish_round import EXPORTS, branches, checked_batch, require

TEST = "locked_test"
TRUTH = f"data_assets/ground_truth_eval/{TEST}.json"
DATA = "data_assets"
REGISTRY = "registry/model_registry.json"
LEDGER = "registry/gate_history.json"
DEPLOY = "registry/deployment_state.json"
MUTABLE = (REGISTRY, LEDGER, DEPLOY)
MODEL_FILES = ("training.json", "environment.json", "det.pt", "rec.pdparams", "loss.jsonl")
NEXT = {"R1": "R2", "R2": "R3"}
DIGEST = re.compile("[0-9a-f]{64}")


def checked(root, name):
    path = root / name
    require(path.resolve() == path and path.is_relative_to(root), f"目录越界或有符号链接 {name}")
    return path


def regular(root, name):
    path = checked(root, name)
    require(path.is_file(), f"缺少材料 {name}")
    return path


def bind(root, rd, direction):
    # 目标机须含完全相同的分区、历史基线及各轮抽签和预测。清单并不泄漏图片。
    records = load_partitions(root)
    names = ["registry/locked_test_lock.json", f"{DATA}/snapshots/R0/manifest.json"]
    for turn in sel.ROUNDS:
        if turn == rd and direction == "up":
            names.extend(f"{DATA}/selections/{turn}_{k}.json" for k in ("random", "predictions"))
            break
        names.extend(f"{DATA}/snapshots/{v}/manifest.json" for v in branches(turn))
        if turn == rd:
            break
    return {name: file_sha(regular(root, name)) for name in names}, records


def protected(names):
    return set(names) | {name + ".sha256" for name in names}


def paths(rd, direction, records, *, approval=False, ids=None):
    """白名单。允许写入的目标只由轮次、冻结分区及双方已核准的文件名决定。"""
    if rd == TEST:
        require(direction == "up", "测试真值只允许上传至授权的课程空间")
        return protected({TRUTH})
    if direction == "down":
        names = set(MUTABLE)
        for version in branches(rd):
            names.update(f"artifacts/models/{version}/{file}" for file in MODEL_FILES)
        if approval:
            names.update(protected({f"registry/approvals/{rd}_feedback.json"}))
        if rd in NEXT:
            names.update(protected({f"{DATA}/selections/{NEXT[rd]}_{k}.json"
                                    for k in ("random", "predictions")}))
        return names
    names = {f"{DATA}/selections/{rd}_{k}.json" for k in ("random", "predictions", "feedback", "union", "labor")}
    names.update(f"scratch/{rd}/{file}" for file in (*EXPORTS, "publish.json"))
    pool = set()
    for rec in records:
        i = rec["image_id"]
        if rec["round"] == "R0" or rec["round"] in sel.ROUNDS[:sel.ROUNDS.index(rd)+1]:
            pool.add(i)
        if rec["round"] == rd:
            for phase in ("vote", "ack", "observe_start", "rules_start"):
                names.add(f"{DATA}/selections/{rd}_blind/{i}.{phase}.json")
    result = protected(names)
    for v in branches(rd):
        base = f"{DATA}/snapshots/{v}/"
        result.update(protected({base + "manifest.json"}))
        chosen = pool if ids is None else ids[v]
        require(set(chosen) <= pool, "快照含非本轮的图片")
        result.update(base + n for n in _payload_names(chosen) if not n.startswith("yolo/images/"))
    return result


def verified_files(root, rd, direction, records):
    """除文件摘要还验证分支继承关系、人工来源以及下一轮候选推理所用的稳定版本。"""
    if rd == TEST:
        # 开封前只核对传输字节摘要，不解析测试真值或读取测试图片。
        require(file_sha(regular(root, TRUTH)) == regular(root, TRUTH + ".sha256").read_text().strip(),
                "测试真值摘要异常")
        return paths(rd, direction, records)
    if direction == "up":
        pool = {r["image_id"]: r for r in records if r["round"] == rd}
        union = {r["image_id"]: pool[r["image_id"]] | r for r in sel.load_union(root, rd)}
        report = load_locked(root / "scratch" / rd / "publish.json")
        hashes = {f"scratch/{rd}/{f}": f"scratch/{rd}/{f}" for f in EXPORTS}
        hashes.update({v: f"{DATA}/snapshots/{v}/manifest.json" for v in branches(rd)})
        hashes[rd + "_labor"] = f"{DATA}/selections/{rd}_labor.json"
        require(report["round"] == rd and DIGEST.fullmatch(report["review_receipt"])
                and all(report[k] == file_sha(regular(root, n)) for k, n in hashes.items()), "发布回执摘要不符")
        jobs = [load_locked(root / "scratch" / rd / f) for f in EXPORTS]
        clean, audit = checked_batch(rd, *jobs, union)
        require(list(clean) == jobs, "只能传输发布工具生成的精简裁定")
        labor = load_locked(sel.target(root, rd, "labor"))
        require(set(labor["per_image_s"]) == set(union) and labor["union_count"] == len(union),
                "并集工时不符")
        ids = {}
        for v in branches(rd):
            snap = verify_snapshot(root, v)
            ids[v] = {r["image_id"] for r in snap["images"]}
            for r in snap["images"]:
                if r["image_id"] in union:
                    decision, rows = audit[r["image_id"]]
                    require(decision["annotation_sha256"] == r["annotation_sha256"] and rows == r["rows"],
                            f"{v} 人工裁定与快照不符")
        names = paths(rd, direction, records, ids=ids)
        for name in names:
            if name.endswith(".json"):
                load_locked(root / name)
        return names
    state, history = read(root / DEPLOY), read(root / LEDGER)
    require(is_approved(root, state["current"]), "缺少当前稳定版本的有效批准")
    for version in branches(rd):
        entry = verify_run(root, version)
        require(any(r["version"] == version and r.get("validation", {}).get("identity") == run_identity(entry)
                    for r in history), f"{version} 缺少对应的验证记录")
        for k in ("environment", "log"):
            ref = entry[k]
            require(file_sha(regular(root, ref["path"])) == ref["sha256"], f"{version} 日志或环境损坏")
    if rd in NEXT:
        log, _ = sel.predictions(root, NEXT[rd])
        sel._same_protocol(root, NEXT[rd], log["deployment"], sel._gate(root, NEXT[rd]))
    version = rd + "_feedback"
    approval = (root / f"registry/approvals/{version}.json").exists()
    require(not approval or is_approved(root, version), "准入回执无效")
    return paths(rd, direction, records, approval=approval)


def pack(root, rd, direction, file):
    require(not file.exists() and not file.is_symlink(), "输出包已存在，请换用新文件名")
    require(not (root / "registry/final_freeze.json").exists(), "终局已冻结，保留原任务不变")
    locks, records = bind(root, rd, direction)
    names = verified_files(root, rd, direction, records)
    info = dict(schema=1, round=rd, direction=direction, locks=locks,
                files={n: file_sha(regular(root, n)) for n in sorted(names)})
    with tempfile.TemporaryDirectory(dir=file.parent) as scratch:
        tmp = Path(scratch) / "transfer.zip"
        with zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as out:
            out.writestr("transfer.json", json.dumps(info, sort_keys=True))
            for n, digest in info["files"].items():
                src = regular(root, n)
                out.write(src, n)
                require(file_sha(src) == digest, f"{n} 在打包时有变化，停止并行操作")
        os.link(tmp, file)
    return file_sha(file)


def receive(root, stage, rd, direction, file, digest):
    require(DIGEST.fullmatch(digest) and file_sha(file) == digest, "传输包 SHA-256 不符")
    locks, records = bind(root, rd, direction)
    allowed = paths(rd, direction, records, approval=True)
    with zipfile.ZipFile(file) as z:
        names = set(z.namelist())
        require(len(names) == len(z.infolist()) and names <= allowed | {"transfer.json"}
                and "transfer.json" in names and z.getinfo("transfer.json").file_size < 2**20
                and sum(item.file_size for item in z.infolist()) < 2**30, "包内有额外文件、重名或体积异常")
        meta = json.loads(z.read("transfer.json"))
        require(meta["schema"] == 1 and meta["round"] == rd and meta["direction"] == direction
                and meta["locks"] == locks and set(meta["files"]) == names - {"transfer.json"},
                "传输方向、批次、历史快照或文件清单不符")
        for name, expected in meta["files"].items():
            target = checked(stage, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as source, target.open("xb") as dest:
                shutil.copyfileobj(source, dest)
            require(file_sha(target) == expected, f"包内摘要不符 {name}")
    if direction == "up" and rd != TEST:
        # 仅传标注、裁图和清单。完整 PNG 由目标机的同一批冻结图逐字节重建。
        pool = {r["image_id"]: r for r in records if r["round"] == "R0" or
                r["round"] in sel.ROUNDS[:sel.ROUNDS.index(rd)+1]}
        for v in branches(rd):
            rel = f"{DATA}/snapshots/{v}"
            manifest = load_locked(stage / rel / "manifest.json")
            for row in manifest["images"]:
                i = row["image_id"]
                require(i in pool and pool[i]["image_sha256"] == row["image_sha256"], "图片身份不符")
                src = (f"{DATA}/snapshots/R0/yolo/images/{i}.png" if pool[i]["round"] == "R0"
                       else f"{DATA}/desensitized/{i}.png")
                path = checked(stage, f"{rel}/yolo/images/{i}.png")
                path.parent.mkdir(parents=True, exist_ok=True)
                with regular(root, src).open("rb") as original, path.open("xb") as dest:
                    shutil.copyfileobj(original, dest)
                require(file_sha(path) == row["image_sha256"], f"请先恢复 {pool[i]['round']} 对应分区")
    return set(meta["files"]), records

def advance(root, stage, changes, rd):
    """只有完成训练的新登记、账本追加及本轮合格切换能更新已有状态。"""
    for member in MUTABLE:
        regular(root, member)
        regular(stage, member)
    old, new = read(root / REGISTRY), read(stage / REGISTRY)
    require(set(new) - set(old) <= set(branches(rd)) and all(new.get(k) == v for k, v in old.items()),
            "已有模型登记冲突或回退")
    history, updated = read(root / LEDGER), read(stage / LEDGER)
    require(updated[:len(history)] == history and
            all(r["version"] in branches(rd) for r in updated[len(history):]), "验证账本冲突或回退")
    if DEPLOY in changes:
        previous, current = read(root / DEPLOY), read(stage / DEPLOY)
        require(current["current"] == rd + "_feedback"
                and current["previous_stable_deployment"] == previous["current"]
                and current["effective_at"] > previous["effective_at"], "部署状态冲突，请核实切换记录")


@contextmanager
def install(root, stage, rd, direction):
    """相同内容无需重复安装。先检查全部冲突，备份可变登记，验证失败即恢复。"""
    changes = []
    for src in sorted(stage.rglob("*")):
        if not src.is_file():
            continue
        name = src.relative_to(stage).as_posix()
        dst = checked(root, name)
        if dst.exists():
            if file_sha(regular(root, name)) == file_sha(src):
                continue
            require(direction == "down" and name in MUTABLE, f"与原件冲突，停止导入 {name}")
        changes.append(name)
    if direction == "down":
        advance(root, stage, changes, rd)
    backup = root / "scratch" / "transfer-history" / f"{rd}-{uuid.uuid4().hex}"
    originals = [n for n in changes if (root / n).exists()]
    for n in originals:
        path = checked(backup, n)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / n, path)
    installed = []
    try:
        for n in changes:
            dst = root / n
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = stage / n
            src.chmod(0o600 if n in MUTABLE else 0o400)
            if n in originals:
                require(file_sha(backup / n) == file_sha(dst), f"导入期间原件被改动 {n}")
                src.replace(dst)
            else:
                os.link(src, dst)
            installed.append(n)
        yield len(changes), backup if originals else None
    except BaseException:
        for n in reversed(installed):
            if n in originals:
                shutil.copy2(backup / n, stage / n)
                (stage / n).replace(root / n)
            else:
                (root / n).unlink()
        raise


def apply(root, rd, direction, file, digest):
    require(not (root / "registry/final_freeze.json").exists(), "终局已冻结，禁止改动实验材料")
    scratch = checked(root, "scratch")
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        stage = Path(tmp)
        names, records = receive(root, stage, rd, direction, file, digest)
        with install(root, stage, rd, direction) as result:
            require(verified_files(root, rd, direction, records) == names, "传输文件集不完整")
            return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "apply"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--round", choices=[*sel.ROUNDS, TEST], required=True)
    parser.add_argument("--direction", choices=["up", "down"], required=True,
                        help="up 本机送课程，down 课程回本机")
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--sha256", help="接收时输入发送端打印的 64 位摘要")
    args = parser.parse_args()
    if args.action == "apply" and not args.sha256:
        parser.error("接收时需要 --sha256")
    if args.round == TEST and args.direction != "up":
        parser.error("测试真值仅允许传入课程空间")
    os.umask(0o077)
    root = args.root.resolve()
    try:
        import fcntl
        regular(root, "registry/locked_test_lock.json")
        with checked(root, "registry/.transfer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            operation = root, args.round, args.direction, args.file.absolute()
            if args.action == "pack":
                print("私有增量包 SHA-256", pack(*operation))
            else:
                count, backup = apply(*operation, args.sha256.lower())
                print("核验通过，更新文件数", count)
                if backup:
                    print("原有登记备份", backup)
    except (OSError, TypeError, ValueError, KeyError, IndexError, RuntimeError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"传输未完成，请核查两侧进度。{exc}") from exc


if __name__ == "__main__":
    main()
