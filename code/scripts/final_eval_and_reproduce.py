"""冻结实验、一次性评测七套模型及轻量化版本、复核历史权重。"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
import time
from uuid import uuid4

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.metrics import compare_rounds
from scripts.eval_io import (digest, environment, file_sha, frozen, measure, now, read,
                             run_identity, write)
from scripts.eval_report import export_tables
from scripts.ingest_and_split import load_partitions, round_budget
from scripts.gatekeeper import _policy, _registry_lock, _verified, is_approved

NATIVE = ["R0", *(f"R{i}_{b}" for i in (1, 2, 3) for b in ("feedback", "random"))]
TEST = "locked_test"


def _scripts(root=None):
    """汇总 12 个核心评测与训练脚本的 SHA-256；若 root 为独立固定工作树（如 nl-app），优先核验该工作树内的冻结脚本。"""
    base = Path(__file__).resolve().parents[1]
    names = ("scripts/eval_io.py", "scripts/eval_report.py", "core/metrics.py",
             "core/inference.py", "core/nrv_validator.py", "scripts/gatekeeper.py",
             "scripts/final_eval_and_reproduce.py", "scripts/export_snapshot.py",
             "scripts/train_baseline_and_round.py", "scripts/ingest_and_split.py", "scripts/select_round.py",
             "scripts/prepare_off_val.py")
    if root is not None:
        r = Path(root)
        if all((r / name).is_file() for name in names):
            base = r
    return {name: file_sha(base / name) for name in names}


def _locks(root):
    # 冻结阶段只看测试清单及真值摘要文件，不读取核对结果或锁定图片。
    return {"partition": file_sha(root / "registry/locked_test_lock.json"),
            "truth": (root / "data_assets/ground_truth_eval/locked_test.json.sha256")
                     .read_text(encoding="ascii").strip()}


def _inference_shape(root, entry):
    cfg = read(root / entry["train_config_path"])
    return [cfg["det"]["size"], cfg["rec"]["height"], cfg["rec"]["width"]]


def freeze(root: Path):
    """首次开封前要求验证账本齐全，保留未达到部署标准的离线版本。"""
    with _registry_lock(root):
        return _freeze_locked(root)


def _freeze_locked(root):
    reg = root / "registry"
    policy = _policy(root)
    stable = read(reg / "deployment_state.json")["current"].split("__")[0]
    if stable not in NATIVE or not is_approved(root, stable):
        raise ValueError("缺少已部署的稳定组合")
    registry = read(reg / "model_registry.json")
    versions = NATIVE + [stable + "__fp32"]
    if stable + "__fp16" in registry:
        versions.append(stable + "__fp16")
    ledger = read(reg / "gate_history.json")
    identities = {}
    shape, budget = None, None
    for v in versions:
        entry = _verified(root, v)
        if entry["dataset_version"] != v.split("__")[0]:
            raise ValueError(f"{v} 训练集版本不匹配")
        cfg = read(root / entry["train_config_path"])
        contract = digest({"git_commit": entry["git_commit"],
                           "protocol": {k: val for k, val in cfg.items() if k != "environment"}})
        if budget is not None and budget != contract:
            raise ValueError(f"{v} 的训练配置、初始材料或代码与 R0 不一致")
        budget = contract
        current_shape = _inference_shape(root, entry)
        if shape is not None and current_shape != shape:
            raise ValueError("预处理输入尺寸不一致")
        shape = current_shape
        identities[v] = run_identity(entry)
        if not any(row["version"] == v and row.get("validation", {}).get("identity") == identities[v]
                   and row["policy"] == digest(policy) for row in ledger):
            raise ValueError(f"缺少 {v} 的固定验证集记录，先运行 gatekeeper")
    seal = {"frozen_at": now(), "policy": policy, "locks": _locks(root), "stable": stable,
            "versions": versions, "identities": identities, "scripts": _scripts(root), "input_shape": shape}
    if len(seal["locks"]["truth"]) != 64:
        raise ValueError("真值摘要缺失")
    write(reg / "final_freeze.json", seal, freeze=True)
    return seal


def checked_freeze(root):
    seal = frozen(root / "registry/final_freeze.json")
    if seal["scripts"] != _scripts(root) or seal["policy"] != _policy(root) or seal["locks"] != _locks(root):
        raise ValueError("评测脚本、评测配置或数据锁变化，请还原封存材料")
    return seal


def _entry(root, seal, version):
    if version not in seal["versions"]:
        raise ValueError("指定版本未参加终局评测")
    entry = _verified(root, version)
    if run_identity(entry) != seal["identities"][version]:
        raise ValueError(f"{version} 模型、三元组或阈值与封存材料不符")
    return entry


def _truth(root, seal):
    from scripts.export_snapshot import load_truth
    truth = load_truth(root, TEST)
    if seal["locks"]["truth"] != file_sha(root / "data_assets/ground_truth_eval/locked_test.json"):
        raise ValueError("测试真值与冻结记录不符")
    groups = Counter((s["product_id"], s["condition"]) for s in truth)
    expected = {(p, cond) for p in {s["product_id"] for s in truth}
                for cond in ("clear", "tilt", "glare", "low_light")}
    if len(truth) != 48 or len(expected) != 48 or groups != Counter(expected):
        raise ValueError("锁定测试集必须覆盖 12 款独立商品各四种实拍条件")
    return truth


def _compare(reports, stable):
    base = reports[stable]
    return [{"version": k,
             "size_mb": row["size_mb"], "median_ms": row["median_ms"], "p95_ms": row["p95_ms"],
             "delta_pp": row["metrics"]["end_to_end"]["percent"] - base["metrics"]["end_to_end"]["percent"],
             "delta_rows": row["correct"]-base["correct"]}
            for k, row in reports.items() if k == stable or k.startswith(stable + "__")]


def final_eval(root: Path, resume=False):
    """正式开封只执行一次。断点续跑仅接收同环境同冻结摘要，绝不覆盖已完成版本。"""
    seal = checked_freeze(root)
    target = root / "results/final"
    started, complete = target / "started.json", target / "ledger.json"
    if complete.exists():
        raise FileExistsError("已完成统一终局评测。历史核对请用 replay_eval")
    versions = seal["versions"]
    entries = {v: _entry(root, seal, v) for v in versions}
    invariant = {"freeze_sha256": digest(seal), "environment": environment()}
    if resume:
        if frozen(started) != invariant:
            raise ValueError("续跑时冻结材料或设备环境不一致")
    else:
        write(started, invariant, freeze=True)
    truth = _truth(root, seal)
    reports, report_digests = {}, {}
    policy = seal["policy"]
    for v in versions:
        path = target / f"{v}.json"
        if not (resume and path.is_file()):
            t = time.perf_counter()
            result = measure(root, v, entries[v], truth, TEST, policy["warmup"], policy["thresholds"])
            result.update(invariant, elapsed_s=time.perf_counter()-t, completed_at=now())
            if len({s["device"] for s in reports.values()} | {result["device"]}) > 1:
                raise ValueError("推理设备不一致，禁止混算轻量化收益")
            write(path, result, freeze=True)
        result = frozen(path)
        if (result["identity"] != seal["identities"][v] or result["version"] != v
                or any(r["device"] != result["device"] for r in reports.values())
                or result["total"] != 144 or result["metrics"]["recognition"]["denominator"] != 144
                or any(result[k] != val for k, val in invariant.items())):
            raise ValueError(f"{v} 归档结果与当前实验不匹配")
        reports[v], report_digests[v] = result, file_sha(path)
    increment = round_budget(load_partitions(root))
    ledger = {**invariant, "reports": report_digests, "completed_at": now(),
              "increment": increment,
              "paired": compare_rounds(reports, increment=increment), "lightweight": _compare(reports, seal["stable"])}
    export_tables(target, reports, ledger)
    write(complete, ledger, freeze=True)
    return ledger


def _deviation(reference, result):
    def outputs(rep):
        return [(s["image_id"], s["predictions"], s["ocr"]) for s in rep["records"]]
    return {"records_identical": digest(outputs(reference)) == digest(outputs(result)),
            "metrics_identical": digest(reference["metrics"]) == digest(result["metrics"]),
            "delta_correct": result["correct"] - reference["correct"],
            "delta_missed": result["missed"] - reference["missed"],
            "delta_pp": result["metrics"]["end_to_end"]["percent"] - reference["metrics"]["end_to_end"]["percent"],
            "delta_map_50": result["metrics"]["map_50"] - reference["metrics"]["map_50"],
            "delta_ocr_correct": (result["metrics"]["recognition"]["numerator"]
                                  - reference["metrics"]["recognition"]["numerator"]),
            "delta_p95_ms": result["p95_ms"]-reference["p95_ms"]}


def reproduce(root: Path, version: str, mode: str):
    if mode not in {"replay_eval", "full_retrain"}:
        raise ValueError("未知复现模式")
    if mode == "full_retrain":
        if version not in NATIVE:
            raise ValueError("从头重训仅适用于原生组合")
        from scripts.cloud_runtime import require_cloud
        require_cloud(train=True)
        from scripts.train_baseline_and_round import full_retrain
    timer = time.perf_counter()
    seal = checked_freeze(root)
    original = _entry(root, seal, version)
    target = root / "results/final"
    if not (target / "ledger.json").is_file() and (root / "reports/final/ledger.json").is_file():
        target = root / "reports/final"
    ledger = frozen(target / "ledger.json")
    archived = target / f"{version}.json"
    if ledger["freeze_sha256"] != digest(seal) or ledger["reports"][version] != file_sha(archived):
        raise ValueError("历史结果与账本不一致")
    reference = frozen(archived)
    env = environment()
    active, entry = version, original
    if mode == "full_retrain":
        # 仅调用统一的 CloudStudio 训练入口。永不在此实现后备训练或改写历史版本。
        active = full_retrain(root, version)
        entry = _verified(root, active)
        if active == version or any(entry[k] != original[k] for k in
                                    ("manifest_sha256", "config_sha256", "git_commit")):
            raise ValueError("重训必须使用同一三元组并保存为独立版本")
    policy = seal["policy"]
    truth = _truth(root, seal)
    replay = measure(root, active, entry, truth, TEST, policy["warmup"], policy["thresholds"])
    comparison = _deviation(reference, replay)
    summary = {"mode": mode, "archived": version, "replayed": active, "timestamp": now(),
               "environment": env, "same_environment": env == reference["environment"]
               and replay["device"] == reference["device"], "comparison": comparison,
               "elapsed_s": time.perf_counter()-timer, "freeze_sha256": digest(seal)}
    repro_base = root / ("reports/reproduction" if target.parent.name == "reports" else "results/reproduction")
    dst = repro_base / f"{version}_{mode}_{uuid4().hex}.json"
    write(dst, {**summary, "report": replay}, freeze=True)
    return {**summary, "report_file": str(dst)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--mode", choices=["freeze", "final_eval", "replay_eval", "full_retrain"], required=True)
    p.add_argument("--version")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.resume and a.mode != "final_eval":
        p.error("--resume 只用于中断后的 final_eval")
    if a.mode == "freeze":
        print("已封存", freeze(a.root)["versions"])
    elif a.mode == "final_eval":
        print("终局评测已归档", list(final_eval(a.root, a.resume)["reports"]))
    elif not a.version:
        p.error("复现须指定 --version")
    else:
        print(reproduce(a.root, a.version, a.mode))


if __name__ == "__main__":
    main()
