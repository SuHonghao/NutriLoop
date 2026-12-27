"""按商品或 OFF 匹配组盲抽、双阶段筛查与反馈入选。所有清单只写一次并附 SHA-256。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from io import BytesIO
import math
from pathlib import Path
import random
import sys
from time import perf_counter_ns

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from core.inference import LABELS, load_model
from scripts.eval_io import digest, now, read, run_identity
from scripts.export_snapshot import annotation_digest, roster, verify_snapshot
from scripts.gatekeeper import is_approved
from scripts.ingest_and_split import dump_locked, load_locked, load_partitions, round_budget, selection_key, sha

ROUNDS = ("R1", "R2", "R3")
SEED = 20261222
CAUSES = ("无误", "漏框", "框错行", "数字错", "单位错", "百分比错")
BASES = ("100g", "100mL", "serving")


def target(root, rd, suffix):
    if rd not in ROUNDS:
        raise ValueError("轮次应为 R1、R2 或 R3")
    return Path(root) / "data_assets/selections" / f"{rd}_{suffix}.json"


def _gate(root, rd):
    """只接受部署指针所指且已通过验证的稳定模型。前轮被拒绝时沿用旧版。"""
    reg = root / "registry"
    if (reg / "final_freeze.json").exists():
        raise ValueError("终局已经封存")
    receipt = reg / "loop_check.json"
    if not receipt.exists() or load_locked(receipt).get("passed") is not True:
        raise ValueError("R0 首次联调尚未通过")
    state = read(reg / "deployment_state.json")
    current = state["current"]
    prior = ROUNDS[:ROUNDS.index(rd)]
    if current not in {"R0", *(r + "_feedback" for r in prior)} or not is_approved(root, current):
        raise ValueError("须使用已经过门禁的实际线上原生模型")
    entries = read(reg / "model_registry.json")
    if any(f"{rd}_{branch}" in entries for branch in ("random", "feedback")):
        raise ValueError(f"{rd} 已有训练记录，不得再次选样")
    if prior:
        from scripts.train_baseline_and_round import verify_run
        history = read(reg / "gate_history.json")
        for branch in ("random", "feedback"):
            version = prior[-1] + "_" + branch
            entry = verify_run(root, version)
            if not any(h["version"] == version and h.get("validation", {}).get("identity")
                       == run_identity(entry) for h in history):
                raise ValueError(f"缺少上一轮 {version} 验证记录")
    entry = entries[current]
    if state["thresholds"] != entry["thresholds"]:
        raise ValueError("线上置信度与注册项不匹配")
    return dict(model_version=current, model_identity=run_identity(entry),
                thresholds=state["thresholds"], rule_sha256=state["rule_sha256"],
                deployment_version=state["deployment_version"], effective_at=state["effective_at"])


def image_bytes(root, item):
    path = Path(root) / item["path"]
    raw = path.read_bytes()
    if sha(raw) != item["image_sha256"]:
        raise ValueError(f"候选图内容变化 {item['image_id']}")
    return raw


def pool(root, rd):
    records, groups = {}, defaultdict(list)
    parts = load_partitions(root)
    for row in parts:
        if row["round"] != rd or row["split"] != "candidates_R1_R3":
            continue
        i = row["image_id"]
        records[i] = {k: row[k] for k in ("image_id", "product_id", "image_sha256", "condition", "path", "width", "height")}
        if row.get("selection_group"):
            records[i].update(selection_group=row["selection_group"], basis=row["basis"])
        groups[selection_key(row)].append(i)
    k = round_budget(parts)
    width = 3 if k == 8 else 2
    if len(groups) != k or len(records) != width*k or any(len(v) != width for v in groups.values()):
        raise ValueError("候选池与冻结的匹配组数不一致")
    return records, {key: sorted(groups[key]) for key in sorted(groups)}


def _chosen_groups(photos, chosen):
    """仅在管理清单记录分组与商品，盲审界面不返回这些字段。"""
    if not any(p.get("selection_group") for p in photos.values()):
        return {}
    return {"chosen_groups": {photos[i]["selection_group"]: {
        "image_id": i, "product_id": photos[i]["product_id"]} for i in chosen}}


def history_ids(root, rd, branch):
    previous = "R0" if rd == "R1" else f"R{int(rd[1])-1}_{branch}"
    return sorted(roster(root, previous))


def _random_plan(root, rd, photos, groups):
    chosen = [random.Random(f"{SEED}:draw:{rd}:{p}").choice(ids) for p, ids in groups.items()]
    return dict(version=rd + "_random", seed=SEED, selected=chosen,
                cumulative=history_ids(root, rd, "random") + chosen,
                reasons={i: "random" for i in chosen}, pool_sha256=digest(photos),
                **_chosen_groups(photos, chosen))


def _verified_draw(root, rd, photos, groups):
    plan = load_locked(target(root, rd, "random"))
    if any(plan.get(k) != v for k, v in _random_plan(root, rd, photos, groups).items()):
        raise ValueError("封存随机名单与候选池或种子不符")
    return plan


def predictions(root, rd):
    photos, groups = pool(root, rd)
    rand = _verified_draw(root, rd, photos, groups)
    log = load_locked(target(root, rd, "predictions"))
    if (log["draw_sha256"] != digest(rand) or set(log["rows"]) != set(photos)
            or sorted(log["order"]) != sorted(photos) or log["round"] != rd):
        raise ValueError("候选预测身份或数量不一致")
    return log, photos


def _same_protocol(root, rd, original, live):
    """整轮推理结束后允许线上回滚。盲审始终使用当时锁定的原始输出。"""
    if (live["thresholds"], live["rule_sha256"]) != (original["thresholds"], original["rule_sha256"]):
        raise ValueError("盲审期间部署规则或阈值已变化")
    if original == live:
        return
    allowed = {"R0", *(r + "_feedback" for r in ROUNDS[:ROUNDS.index(rd)])}
    original_id = original["model_version"]
    if (live["model_version"] not in allowed or original_id not in allowed or not is_approved(root, original_id)
            or original["model_identity"] != run_identity(read(root / "registry/model_registry.json")[original_id])):
        raise ValueError("原始部署身份已无法核验，停止选样")


def prepare(root, rd):
    root = Path(root)
    output = target(root, rd, "predictions")
    state = _gate(root, rd)
    photos, groups = pool(root, rd)
    for photo in photos.values():
        image_bytes(root, photo)
    # 即使预测过程意外退出，重启也沿用已封存的盲抽结果。
    path = target(root, rd, "random")
    if not path.exists():
        dump_locked(path, dict(_random_plan(root, rd, photos, groups), created_at=now()))
    draw = _verified_draw(root, rd, photos, groups)
    if output.exists():
        log, _ = predictions(root, rd)
        _same_protocol(root, rd, log["deployment"], state)
        return log
    order = sorted(photos)
    random.Random(f"{SEED}:show:{rd}").shuffle(order)
    model = load_model(root, state["model_version"])
    rows, elapsed = {}, {}
    for i in order:
        with Image.open(BytesIO(image_bytes(root, photos[i]))) as im:
            inp = im.convert("RGB")
            start = perf_counter_ns()
            rows[i] = model.predict(inp)
            elapsed[i] = (perf_counter_ns()-start) / 1e6
    if _gate(root, rd) != state:
        raise ValueError("候选推理期间线上部署变化，未发布预测")
    log = dict(round=rd, order=order, deployment=state, draw_sha256=digest(draw),
               created_at=now(), rows=rows, inference_ms=elapsed)
    dump_locked(output, log)
    return log


def checks(rows, basis, thresholds):
    from core.nrv_validator import validate
    return validate(rows, basis, thresholds)


def score(rows, verdicts, rules):
    """前三档同档随机破同分。只有末档才用低置信度排序。"""
    stars, missing = [], []
    for label in LABELS:
        matches = [r for r in rows if r["row_label"] == label]
        if not matches:
            missing.append(label)
        stars.append(min((min(float(r.get("det_conf") or 0), float(r.get("rec_conf") or 0))
                          for r in matches), default=0.))
    if any(not 0 <= x <= 1 for x in stars):
        raise ValueError("置信度超出有效区间")
    # 四档主动反馈选样优先级：① 用户/盲审明确报错 > ② NRV% 差值或零值冲突 > ③ 目标行漏检 > ④ 三行平均最低置信度
    conflicts = [k for k, r in rules.items() if {"zero", "delta"}.intersection(r["codes"])]
    if any(v != "无误" for v in verdicts.values()):
        priority, reason = 1, "user_report"
    elif conflicts:
        priority, reason = 2, "nrv_conflict"
    elif missing:
        priority, reason = 3, "missing"
    else:
        priority, reason = 4, "low_confidence"
    return dict(priority=priority, reason=reason, confidence=sum(stars) / 3,
                missing=missing, conflicts=conflicts)


def review_path(root, rd, i, phase):
    return target(root, rd, "predictions").parent / f"{rd}_blind" / f"{i}.{phase}.json"


def _validate_vote(vote):
    if (vote["basis"] not in BASES or set(vote["verdicts"]) != set(LABELS)
            or any(v not in CAUSES for v in vote["verdicts"].values())):
        raise ValueError("须先确认表头和每一行的独立判断")


class BlindReview:
    """第一遍独立完成本轮全部候选图，第二遍才显示规则。"""

    def __init__(self, root, rd):
        self.root, self.rd = Path(root), rd
        self.log, self.photos = predictions(self.root, rd)
        self.clock = {}
        self.lock_id = digest(self.log)

    def active(self):
        for action, phase in (("vote", "observe"), ("ack", "rules")):
            for n, i in enumerate(self.log["order"], 1):
                if not review_path(self.root, self.rd, i, action).exists():
                    return n, i, phase
        return len(self.photos), None, "done"

    def info(self):
        n, i, phase = self.active()
        view = dict(round=self.rd, number=n, total=len(self.photos), phase=phase)
        if i is None:
            return view
        # 接口层也不提前泄露置信度、冲突、真值、商品和盲抽名单。
        rows = self.log["rows"][i]
        view["rows"] = [{k: row[k] for k in ("row_label", "text", "bbox")} for row in rows]
        if phase == "rules":
            vote = load_locked(review_path(self.root, self.rd, i, "vote"))
            view.update(verdicts=vote["verdicts"], basis=vote["basis"],
                        rules=checks(rows, vote["basis"], self.log["deployment"]["thresholds"]))
        return view

    def _current(self, number, phase):
        n, i, current = self.active()
        if i is None or number != n or current != phase:
            raise ValueError("步骤已变化，请刷新当前页")
        return i

    def image(self, number):
        n, i, _ = self.active()
        if i is None or number != n:
            raise ValueError("当前图片编号无效")
        return image_bytes(self.root, self.photos[i])

    def ready(self, number, phase):
        i = self._current(number, phase)
        stamp = review_path(self.root, self.rd, i, phase + "_start")
        if not stamp.exists():
            dump_locked(stamp, dict(start=now(), prediction_sha256=self.lock_id))
            self.clock[(i, phase)] = perf_counter_ns()

    def submit(self, number, phase, basis=None, verdicts=None):
        i = self._current(number, phase)
        stamp = review_path(self.root, self.rd, i, phase + "_start")
        if not stamp.exists():
            raise ValueError("请在原图加载后开始计时")
        start = load_locked(stamp)
        if start["prediction_sha256"] != self.lock_id:
            raise ValueError("计时记录与本轮不符")
        recovered = (i, phase) not in self.clock
        end = now()
        elapsed = ((datetime.fromisoformat(end)-datetime.fromisoformat(start["start"])).total_seconds()
                   if recovered else (perf_counter_ns()-self.clock[(i, phase)])/1e9)
        if elapsed < 0:
            raise ValueError("时钟回退，请先核实系统时间")
        record = dict(image_id=i, elapsed_seconds=elapsed, started_at=start["start"],
                      recovered_timer=recovered, created_at=end, prediction_sha256=self.lock_id)
        if phase == "observe":
            if not isinstance(verdicts, dict):
                raise ValueError("缺少逐行判断")
            record.update(basis=basis, verdicts=verdicts)
            _validate_vote(record)
            path = review_path(self.root, self.rd, i, "vote")
        else:
            record["vote_sha256"] = digest(load_locked(review_path(self.root, self.rd, i, "vote")))
            path = review_path(self.root, self.rd, i, "ack")
        dump_locked(path, record)
        return self.info()


def _feedback(root, rd, log, photos, groups, draw):
    evidence = {}
    lock_id = digest(log)
    for i in log["order"]:
        if not review_path(root, rd, i, "ack").exists():
            raise ValueError(f"须完成全部 {len(photos)} 张图的独立判断与规则复核")
        vote = load_locked(review_path(root, rd, i, "vote"))
        ack = load_locked(review_path(root, rd, i, "ack"))
        _validate_vote(vote)
        if (ack["vote_sha256"] != digest(vote) or any(
                r["image_id"] != i or r["prediction_sha256"] != lock_id
                or not math.isfinite(r["elapsed_seconds"]) or r["elapsed_seconds"] < 0 for r in (vote, ack))):
            raise ValueError(f"{i} 盲审记录与原始预测不匹配")
        rules = checks(log["rows"][i], vote["basis"], log["deployment"]["thresholds"])
        evidence[i] = dict(score(log["rows"][i], vote["verdicts"], rules),
                           verdicts=vote["verdicts"], basis=vote["basis"],
                           observe_s=vote["elapsed_seconds"], rules_s=ack["elapsed_seconds"],
                           tie=sha(f"{SEED}:tie:{rd}:{i}".encode()))
    def rank(i):
        # 前三档同优先级按固定随机种子哈希破平局；仅第 4 档按综合置信度升序选最不确定样本
        s = evidence[i]
        return s["priority"], s["confidence"] if s["priority"] == 4 else 0, s["tie"]

    # 在每个同计量基准配对组中各选排名最高的 1 张，保证与随机分支严格等预算
    chosen = [min(ids, key=rank) for ids in groups.values()]
    return dict(version=rd + "_feedback", seed=SEED, selected=chosen,
                cumulative=history_ids(root, rd, "feedback") + chosen,
                reasons={i: evidence[i]["reason"] for i in chosen}, scores=evidence,
                deployment=log["deployment"], prediction_sha256=lock_id, pool_sha256=digest(photos),
                intersection=sorted(set(chosen) & set(draw["selected"])),
                screening_s=sum(v["observe_s"] + v["rules_s"] for v in evidence.values()),
                **_chosen_groups(photos, chosen))


def _expected_union(root, rd, log, photos):
    records = [load_locked(target(root, rd, arm)) for arm in ("feedback", "random")]
    for arm in records:
        roster(root, arm["version"])
    ids = sorted(set(records[0]["selected"]) | set(records[1]["selected"]))
    return [dict(photos[i], rows=log["rows"][i], model_version=log["deployment"]["model_version"],
                 branches=[arm["version"] for arm in records if i in arm["selected"]]) for i in ids]


def load_union(root, rd):
    root = Path(root)
    log, photos = predictions(root, rd)
    selection = load_locked(target(root, rd, "feedback"))
    draw = load_locked(target(root, rd, "random"))
    _, groups = pool(root, rd)
    expected = _feedback(root, rd, log, photos, groups, draw)
    if any(selection.get(k) != v for k, v in expected.items()):
        raise ValueError("反馈名单与预测或首份判断不一致")
    result = load_locked(target(root, rd, "union"))
    if _expected_union(root, rd, log, photos) != result:
        raise ValueError("并集、累计名单或原始预测不一致")
    for row in result:
        image_bytes(root, row)
    return result


def freeze(root, rd):
    root = Path(root)
    log, photos = predictions(root, rd)
    _same_protocol(root, rd, log["deployment"], _gate(root, rd))
    for photo in photos.values():
        image_bytes(root, photo)
    _, groups = pool(root, rd)
    draw = _verified_draw(root, rd, photos, groups)
    feedback = _feedback(root, rd, log, photos, groups, draw)
    plan = target(root, rd, "feedback")
    if not plan.exists():
        dump_locked(plan, dict(feedback, created_at=now()))
    else:
        existing = load_locked(plan)
        if any(existing.get(k) != v for k, v in feedback.items()):
            raise ValueError("反馈名单已锁定")
    path = target(root, rd, "union")
    if not path.exists():
        dump_locked(path, _expected_union(root, rd, log, photos))
    return load_union(root, rd)


def labor(root, rd, ls_export):
    """按已复核的 annotation_id 关联 Label Studio lead_time。缺时长时不填零。"""
    rows = load_union(root, rd)
    export = read(ls_export)
    tasks = {str(t["id"]): t for t in export}
    if len(tasks) != len(export):
        raise ValueError("Label Studio 导出存在重复任务编号")
    summaries, seconds = {}, {}
    for branch in ("random", "feedback"):
        version = rd + "_" + branch
        manifest = verify_snapshot(root, version)
        reviewed = {r["image_id"]: r for r in manifest["images"]}
        selected = load_locked(target(root, rd, branch))["selected"]
        for i in selected:
            row = reviewed[i]
            task = tasks[str(row["task_id"])]
            ann = [a for a in task["annotations"] if str(a["id"]) == str(row["annotation_id"])]
            if (len(ann) != 1 or task["data"]["image_id"] != i or ann[0].get("was_cancelled") is not False
                    or annotation_digest(ann[0]["result"]) != row["annotation_sha256"]):
                raise ValueError(f"{i} 标注任务不匹配")
            value = ann[0].get("lead_time")
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{i} 缺少有效 lead_time")
            if seconds.setdefault(i, value) != value:
                raise ValueError(f"{i} 两分支交集工时冲突")
        summaries[branch] = dict(seconds=sum(seconds[i] for i in selected),
                                 ids=selected, conditions=[reviewed[i]["condition"] for i in selected])
    feedback = load_locked(target(root, rd, "feedback"))
    report = dict(branches=summaries, screening_s=feedback["screening_s"], per_image_s=seconds,
                  intersection=feedback["intersection"], union_count=len(rows), union_s=sum(seconds.values()))
    dump_locked(target(root, rd, "labor"), report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--round", required=True, choices=ROUNDS)
    parser.add_argument("--mode", required=True, choices=("prepare", "freeze", "labor"))
    parser.add_argument("--ls-export", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        log = prepare(args.root, args.round)
        print(f"已保存 {len(log['rows'])} 张候选初始预测，版本 {log['deployment']['model_version']}")
    elif args.mode == "freeze":
        union = freeze(args.root, args.round)
        print(f"并集已冻结，共 {len(union)} 张", target(args.root, args.round, "union"))
    else:
        if not args.ls_export:
            parser.error("--mode labor 需要 --ls-export")
        print(labor(args.root, args.round, args.ls_export))


if __name__ == "__main__":
    main()
