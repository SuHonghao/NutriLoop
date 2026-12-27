"""先冻结 R0 训练侧置信度，再只用固定验证集审查候选版本。"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import re
import sys

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_io import (digest, environment, file_sha, frozen, measure, now, read,
                             run_identity, write)

VERSION = re.compile(r"R(?:0|[1-3]_(?:feedback|random))(?:__fp(?:16|32))?")
APPROVABLE = re.compile(r"R(?:0|[1-3]_feedback)(?:__fp(?:16|32))?")


def _valid(row):
    return (row.get("split") == "val_fixed" and row.get("total") == 18
            and all(type(row.get(k)) is int and row[k] >= 0 for k in ("correct", "missed"))
            and row["correct"] + row["missed"] <= 18
            and all(isinstance(row.get(k), (int, float)) and math.isfinite(row[k]) and row[k] > 0
                    for k in ("p95_ms", "size_mb")))


def decide(version, candidate, current, p95_limit_ms):
    """每次只判定一个版本。纯函数不写部署状态，故拒绝时不会中断线上服务。"""
    reasons = []
    if not APPROVABLE.fullmatch(version):
        reasons.append("仅准许基线或反馈分支，随机分支只作离线评估")
    if not _valid(candidate) or (current is not None and not _valid(current)):
        reasons.append("验证指标无效或不是 val_fixed 的 18 行结果")
    elif not math.isfinite(p95_limit_ms) or p95_limit_ms <= 0:
        reasons.append("未提供有效预设时延上限")
    else:
        if candidate.get("healthy") is not True:
            reasons.append("健康检查失败")
        if candidate["p95_ms"] > p95_limit_ms:
            reasons.append("超过 P95 时延上限")
        if current is None:
            if version != "R0":
                reasons.append("首个部署必须是 R0")
        else:
            if candidate["correct"] < current["correct"]:
                reasons.append("端到端正确行数下降")
            if candidate["missed"] > current["missed"]:
                reasons.append("漏检行数增加")
            if (candidate["correct"], candidate["missed"]) == (current["correct"], current["missed"]):
                # 5% 是项目的保守决策界限，防止凭一次微小时延波动改变部署。
                if not any(candidate[k] <= current[k] * .95 for k in ("size_mb", "p95_ms")):
                    reasons.append("正确与漏检持平，时延及体积均未降低至少 5%")
    return {"passed": not reasons, "reasons": reasons}


def _rule_id(root=None):
    """计算校验规则模块 SHA-256；当目标目录含固定基线工作树（如 nl-app）时优先校验工作树内文件。"""
    if root is not None:
        pinned = Path(root) / "core/nrv_validator.py"
        if pinned.is_file():
            return file_sha(pinned)
    from core import nrv_validator
    return file_sha(Path(nrv_validator.__file__))


def _policy(root):
    policy = frozen(root / "registry/eval_policy.json")
    thresholds = frozen(root / "registry/thresholds.json")
    if policy["thresholds"] != thresholds or policy["rule_sha256"] != _rule_id(root):
        raise ValueError("置信度或校验规则已变更")
    return policy


def _verified(root, version):
    from scripts.train_baseline_and_round import verify_run
    entry = verify_run(root, version)
    if entry["model_version"] != version or entry["thresholds"] != _policy(root)["thresholds"]:
        raise ValueError(f"版本与冻结阈值不匹配 {version}")
    return entry


def pick_thresholds(details):
    """用可唯一读出的 R0 训练行作开发集，最大化低置信度提醒的 F1。"""
    rows = [r for r in details if r["det_conf"] is not None and r["rec_conf"] is not None]
    if not rows:
        raise ValueError("R0 未匹配到同时有识别、检测置信度的行")
    # 缺少任一类别时不存在可估计的分界。记录这一局限，按经验分位数提醒低尾。
    if len({bool(r["errors"]) for r in rows}) < 2:
        pair = {k: sorted(r[k+"_conf"] for r in rows)[(len(rows)-1)//10] for k in ("det", "rec")}
        return pair, {"method": "p10_one_class", "n": len(rows)}
    best = None
    values = [i/100 for i in range(5, 100, 5)]
    for det in values:
        for rec in values:
            tp = fp = fn = 0
            for r in rows:
                low = r["det_conf"] < det or r["rec_conf"] < rec
                error = bool(r["errors"])
                tp += int(low and error)
                fp += int(low and not error)
                fn += int(not low and error)
            score = (2*tp / (2*tp+fp+fn), -fp, -det-rec, -det)
            if best is None or score > best:
                best = score
                result = ({"det": det, "rec": rec},
                          {"method": "confidence_f1", "n": len(rows), "tp": tp, "fp": fp, "fn": fn})
    return result


def calibrate(root: Path, p95_limit_ms, warmup=3):
    """只接受 R0 开发样本。必须在任何 R1 选样或训练前执行。"""
    from scripts.export_snapshot import verify_snapshot
    from scripts.train_baseline_and_round import verify_run
    reg = root / "registry"
    reg_path = reg / "model_registry.json"
    entries = read(reg_path)
    if (not p95_limit_ms or p95_limit_ms <= 0 or not math.isfinite(p95_limit_ms)
            or warmup < 1):
        raise ValueError("须预设正数 P95 时延上限和预热次数")
    if (set(entries) != {"R0"} or any((root / "data_assets/selections").glob("R1*.json"))
            or (reg / "thresholds.json").exists() or (reg / "eval_policy.json").exists()):
        raise ValueError("只能在 R0 训练完成、R1 选样开始前冻结一次")
    entry = verify_run(root, "R0")
    if entry.get("evaluation", {}).get("warmup", warmup) != warmup:
        raise ValueError("预热次数与 R0 归档配置不一致")
    samples = verify_snapshot(root, "R0")["images"]
    if entry["dataset_version"] != "R0" or len(samples) != 24:
        raise ValueError("R0 训练快照与配额不一致")
    dev = measure(root, "R0", entry, samples, "R0_train", warmup, {"det": 0., "rec": 0.}, crops=False)
    thresholds, method = pick_thresholds(dev["metrics"]["details"])
    if any(not math.isfinite(x) or not 0. <= x <= 1. for x in thresholds.values()):
        raise ValueError("校准阈值越界，请核对推理输出")
    policy = {"created_at": now(), "rule_sha256": _rule_id(root), "thresholds": thresholds,
              "source": "R0_train", "manifest_sha256": entry["manifest_sha256"], "calibration": method,
              "warmup": warmup, "p95_limit_ms": p95_limit_ms}
    entries["R0"]["thresholds"] = thresholds
    write(reg / "thresholds.json", thresholds, freeze=True)
    write(reg / "eval_policy.json", policy, freeze=True)
    write(reg_path, entries)
    return policy


def validate_version(root, version, warmup=None):
    from scripts.export_snapshot import load_truth
    root = Path(root)
    if not VERSION.fullmatch(version):
        raise ValueError("非法版本名")
    entry = _verified(root, version)
    truth = load_truth(root, "val_fixed")
    if len(truth) != 6:
        raise ValueError("固定验证集应有六张图")
    frozen_warmup = _policy(root)["warmup"]
    if warmup is not None and warmup != frozen_warmup:
        raise ValueError("预热次数与冻结的评测配置不符")
    return measure(root, version, entry, truth, "val_fixed", frozen_warmup, entry["thresholds"])


def _state(root):
    path = root / "registry/deployment_state.json"
    return read(path) if path.exists() else {}


@contextmanager
def _registry_lock(root):
    """多个分支可分别验证，共享账本与部署指针的写入须串行。"""
    import fcntl
    path = root / "registry/.gate.lock"
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def review(root, version):
    root = Path(root)
    if not VERSION.fullmatch(version):
        raise ValueError("非法版本名")
    reg = root / "registry"
    if (reg / "final_freeze.json").exists():
        raise ValueError("终局方案已封存，禁止补做版本选择")
    policy = _policy(root)
    state = _state(root)
    current = state.get("current")
    current_summary = state.get("validation") if current else None
    if current and current_summary is None:
        raise ValueError("缺少线上版本的验证记录")
    report = {"version": version, "previous": current, "timestamp": now(),
              "policy": digest(policy), "environment": environment()}
    try:
        result = validate_version(root, version)
        report.update(decide(version, result, current_summary, policy["p95_limit_ms"]))
        if current and state.get("environment") != report["environment"]:
            report.update(passed=False, reasons=report["reasons"] + ["验证设备或环境变化，不能直接比较"])
        report["validation"] = {k: v for k, v in result.items() if k not in ("metrics", "records")}
        report["val_sha256"] = file_sha(root / "data_assets/ground_truth_eval/val_fixed.json")
        report["result"] = result
    except Exception as exc:
        report.update(passed=False, reasons=[f"{type(exc).__name__} {exc}"])
    with _registry_lock(root):
        if state != _state(root) or (reg / "final_freeze.json").exists():
            report.update(passed=False, reasons=report["reasons"] + ["验证期间部署变化或终局已封存"])
        log = reg / "gate_history.json"
        history = read(log) if log.exists() else []
        history.append(report)
        write(log, history)
        # 已部署版本的批准凭证不被随后拒绝的重复审核覆盖。
        permit = reg / f"approvals/{version}.json"
        if report["passed"] and not permit.exists():
            write(permit, {k: v for k,v in report.items() if k != "result"}, freeze=True)
    return {k: v for k,v in report.items() if k != "result"}


def is_approved(root, version):
    root = Path(root)
    if not isinstance(version, str) or not APPROVABLE.fullmatch(version):
        return False
    try:
        record = frozen(root / f"registry/approvals/{version}.json")
        return (record["passed"] is True and record["version"] == version
                and record["policy"] == digest(_policy(root))
                and record["validation"]["identity"] == run_identity(_verified(root, version))
                and record["val_sha256"] == file_sha(root / "data_assets/ground_truth_eval/val_fixed.json"))
    except (ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError):
        return False


def record_switch(root, version, previous):
    """仅在服务已完成模型预加载和健康检查后调用。"""
    root = Path(root)
    with _registry_lock(root):
        return _record_switch_locked(root, version, previous)


def _record_switch_locked(root, version, previous):
    if not is_approved(root, version):
        raise ValueError("版本未批准或材料已变更")
    state = _state(root)
    if state.get("current") != previous:
        raise ValueError("线上指针已变化，请重新核对")
    reg = root / "registry"
    approval = frozen(reg / f"approvals/{version}.json")
    entry = read(reg / "model_registry.json")[version]
    state = {"current": version, "deployment_version": version, "model_version": version,
             "previous_stable_deployment": previous, "effective_at": now(), "backend": entry["backend"],
             "thresholds": entry["thresholds"], "rule_sha256": _rule_id(root),
             "validation": approval["validation"], "environment": approval["environment"]}
    write(reg / "deployment_state.json", state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--mode", choices=["calibrate", "review"], default="review")
    parser.add_argument("--version", default="R0")
    parser.add_argument("--p95-limit-ms", type=float)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    if args.mode == "calibrate":
        print(calibrate(args.root, args.p95_limit_ms, args.warmup))
    else:
        report = review(args.root, args.version)
        print(report)
        if not report["passed"] and not ("random" in args.version and "validation" in report):
            raise SystemExit(2)


if __name__ == "__main__":
    main()
