"""读取离线复核页的人工选择，核实来源与预标注轨迹，另存一份新表。无需安装依赖。"""

from collections import Counter
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parent
SELF = ("甲_奇数_实拍24张.csv", "乙_偶数_实拍24张.csv")
FIELDS = (
    "image_id product_id round condition file material lighting angle_deg basis serving_size "
    "serving_unit barcode source source_url license masks verified note selection_group pre_read r0_prelabel"
).split()


def require(valid, msg):
    if not valid:
        raise SystemExit("请先核查 " + str(msg))


def rows(path, fields=None):
    path = ROOT / path
    require(path.is_file(), f"缺少 {path.name}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        data = list(reader)
        if fields:
            require(reader.fieldnames == fields, f"{path.name} 表头不符，请使用本工作区的模板")
    require(data and all(None not in r and None not in r.values() for r in data), f"{path.name} 数据或列数")
    if "image_id" in data[0]:
        require(len({r["image_id"] for r in data}) == len(data), f"{path.name} 存在重复图号")
    return data


def indexed(path, fields=None):
    return {r["image_id"]: r for r in rows(path, fields)}


def digest(path):
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for part in iter(lambda: f.read(1 << 18), b""):
            sha.update(part)
    return sha.hexdigest()


def image(name):
    p = (ROOT / name).resolve()
    require(ROOT in p.parents, f"{name} 路径越界")
    return p


def source_data():
    registry = {r["image_id"]: r for r in rows("新增413张来源与筛查.csv") if r["package"] == "主包"}
    for r in rows("验证集来源.csv"):
        registry[Path(r["draft_file"]).stem] = {**r, "file": r["draft_file"]}
    require(len(registry) == 186, "公开原图清单数量")
    for i, r in registry.items():
        p = image(r["file"])
        require(p.is_file() and digest(p) == r["sha256"], i + " 缺图或原图摘要不一致")
    trace = indexed("R0_预标注轨迹_无答案.csv")
    require(len(trace) == 24, "R0 预标注轨迹应有 24 条")
    for i, r in trace.items():
        require(
            i in registry
            and registry[i].get("round") == "R0"
            and r["product_id"] == registry[i]["product_id"]
            and r["source_sha256"] == registry[i]["sha256"]
            and r["ocr_run"] == "yes"
            and r["prelabel_version"] == "rapidocr_1.4.4_ai_review_r0_v1",
            f"{i} 预标注轨迹不符",
        )
    return registry, trace


def opinions(paths, registry):
    data = {i: {"decision": "pending", "note": ""} for i in registry}
    for path in paths:
        current = indexed(path, ["image_id", "decision", "note"])
        require(set(current) == set(registry), f"{path} 不属于本批照片")
        for i, r in current.items():
            require(r["decision"] in ("pending", "pass", "reject"), i + " 意见格式")
            if r["decision"] == "pending" and not r["note"]:
                continue
            old = data[i]
            if old["decision"] != "pending" or old["note"]:
                require(
                    (old["decision"], old["note"]) == (r["decision"], r["note"]),
                    i + " 双人意见不同。先在复核页合并并裁决后使用单份意见表",
                )
            data[i] = r
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="photos.csv", help="初始表或已另存的待核表")
    p.add_argument("--review", nargs="+", help="一份或多份复核页 CSV，默认读取工作区的 review.csv")
    p.add_argument("--self", nargs="+", help="自采登记表。初次合并默认读取两份实拍表")
    p.add_argument(
        "--swap",
        nargs=2,
        action="append",
        default=[],
        metavar=("旧编号", "新编号"),
        help="人工排除的主选和明确通过的候补，可重复",
    )
    p.add_argument("--use-suggested", action="store_true", help="仅替换候补已通过且原主选明确排除的建议组合")
    p.add_argument(
        "--accept-reviewed",
        action="store_true",
        help="仅在人工确认身份、脱敏和表头后，将明确通过的公开图设为已核实",
    )
    p.add_argument("--out", help="工作区下一个尚不存在的 CSV 文件名")
    p.add_argument("--check-only", action="store_true", help="只检查来源、草稿和选项，不写出文件")
    args = p.parse_args()
    targets = args.review or (["review.csv"] if (ROOT / "review.csv").is_file() else [])
    require(
        targets or args.check_only,
        "请将复核页合并导出表命名为 review.csv 放在本工作区，或传入 --review 路径",
    )
    require(not args.accept_reviewed or targets, "正式确认必须有人工意见")
    require(not (args.check_only and args.accept_reviewed), "检查模式与人工验收开关不可同时使用")
    sheet = rows(args.input, FIELDS)
    current = {r["image_id"]: r for r in sheet}
    registry, trace = source_data()
    decisions = opinions(targets, registry)
    backup = indexed("候补登记表.csv", FIELDS)
    require(len(sheet) == 198 and len(backup) == 36, "主表或候补数量")
    swaps = list(args.swap)
    if args.use_suggested:
        for r in rows("04_等基准换图备选.csv"):
            old, new = r["image_id"], r["备选编号"]
            if (
                old in current
                and not any(s == old for s, _ in swaps)
                and decisions[old]["decision"] == "reject"
                and decisions[new]["decision"] == "pass"
            ):
                swaps.append([old, new])
    for old, new in swaps:
        require(
            old in current and current[old]["source"] == "public" and new in backup and new not in current,
            f"{old}、{new} 不是可用替换",
        )
        require(
            decisions[old]["decision"] == "reject" and decisions[new]["decision"] == "pass",
            "原图需明确排除，候补需本人核实通过",
        )
        prev = current[old]
        donor = backup[new]
        require(prev["basis"] == donor["basis"], "候补与原图的计量基准不同")
        replacement = {
            **donor,
            "round": prev["round"],
            "selection_group": prev["selection_group"],
            "note": donor["note"] + "，换下 " + old,
        }
        sheet[sheet.index(prev)] = replacement
        del current[old]
        current[new] = replacement
        print(f"按人工意见替换 {old} → {new}，沿用轮次、组号并携带候补自身遮罩")
        if prev["round"] == "R0":
            print("R0 原预标注不可复用。新图按未试读登记，重新确定计时清单与裁定记录。")
    self_seen = set()
    self_paths = args.self if args.self else (SELF if args.input == "photos.csv" else [])
    for path in self_paths:
        for i, r in indexed(path, FIELDS).items():
            require(
                i not in self_seen and i in current and current[i]["round"] == "locked_test",
                f"{i} 重复实拍编号或分区不符",
            )
            self_seen.add(i)
            require(
                all(
                    current[i][k] == r[k]
                    for k in (
                        "round",
                        "product_id",
                        "condition",
                        "source",
                        "selection_group",
                        "pre_read",
                        "r0_prelabel",
                    )
                ),
                i + " 实拍编号或试读信息不符",
            )
            require(current[i]["verified"] != "yes" or current[i] == r, i + " 已核实的实拍记录存在冲突")
            # 两张自采表起初都为空。默认合并时，不能用空模板冲掉主表中已填的内容。
            if not args.self:
                defaults = {"masks": "[]", "verified": "no", "file": i + ".jpg"}
                for k in ("file", "material", "lighting", "angle_deg", "basis", "serving_size",
                          "serving_unit", "barcode", "masks", "note", "verified"):
                    empty = defaults.get(k, "")
                    if r[k] == empty:
                        r[k] = current[i][k]
                    require(current[i][k] in (empty, r[k]), i + " 主表与实拍表内容冲突，请先核实")
            current[i].update(r)
    groups = {}
    counts = Counter()
    reviews = Counter()
    codes = {}
    missing = []
    unresolved = []
    for r in sheet:
        i = r["image_id"]
        rd = r["round"]
        g = r["selection_group"]
        code = r["barcode"].strip()
        counts[rd] += 1
        if rd in ("R1", "R2", "R3"):
            require(re.fullmatch(rd + r"_G(0[1-9]|1[0-9]|20)", g), i + " 配对编号")
            groups.setdefault(g, []).append(r["basis"])
        else:
            require(not g, i + " 不应分组")
        if code:
            require(
                re.fullmatch(r"[0-9]{1,24}", code)
                and codes.setdefault(code.lstrip("0"), r["product_id"]) == r["product_id"],
                i + " 跨商品条码冲突或非数字条码",
            )
        if rd == "locked_test":
            require(
                r["source"] == "self" and r["pre_read"] == "no" and not r["r0_prelabel"],
                i + " 测试图来源或试读标记错误",
            )
            require(
                code.lstrip("0") not in ("140141789706", "6907992515212"),
                i + " 撞上 F002 的 OFF 编码或包装实码",
            )
            if not image(r["file"]).is_file():
                missing.append(i)
            continue
        require(i in registry and r["source"] == "public", i + " 未列入公开清单")
        require(
            all(r[k] == registry[i][k] for k in ("barcode", "file", "source_url", "license")),
            i + " 公开来源不符",
        )
        require(r["pre_read"] == ("yes" if i in trace or i.startswith("P") else "no"), i + " 试读记录不符")
        expect = trace[i]["prelabel_version"] + ":" + trace[i]["source_sha256"] if i in trace else ""
        require(r["r0_prelabel"] == expect and (i not in trace or rd == "R0"), i + " R0 轨迹缺失或变动")
        require(not i.startswith("P") or rd == "val_fixed", i + " 已读验证图不可调出")
        try:
            masks = json.loads(r["masks"] or "[]")
        except json.JSONDecodeError as exc:
            raise SystemExit(f"请先核查 {i} 遮罩不是有效的 JSON") from exc
        require(
            isinstance(masks, list)
            and all(
                isinstance(b, list)
                and len(b) == 4
                and all(type(x) == int for x in b)
                and 0 <= b[0] < b[2] <= int(registry[i]["width"])
                and 0 <= b[1] < b[3] <= int(registry[i]["height"])
                for b in masks
            ),
            i + " 遮罩格式错误或越界",
        )
        if i in ("F333", "F321", "F409"):
            require(masks, i + " 仍有手机号，需保留或重新设置遮罩")
        dec = decisions[i]["decision"]
        reviews[dec] += 1
        if dec != "pass":
            unresolved.append(i)
        r["verified"] = "yes" if dec == "pass" and args.accept_reviewed else "no"
        if targets:
            entry = "【本批人审】" + {"pending": "待定", "pass": "通过", "reject": "排除"}[dec]
            user_note = decisions[i]["note"].strip()
            if user_note:
                entry += "。" + user_note
            if not r["note"].rstrip().endswith(entry):
                r["note"] = (r["note"].rstrip() + " " + entry).strip()
    require(counts == Counter(R0=24, val_fixed=6, R1=40, R2=40, R3=40, locked_test=48), "分区数量")
    require(
        len(groups) == 60 and all(len(x) == 2 and len(set(x)) == 1 for x in groups.values()),
        "配对数量或计量基准",
    )
    print(
        f'原图摘要已核对 186 张，主表 198 个位置，三轮各 20 对。公开主选通过 {reviews["pass"]} 张、排除 {reviews["reject"]} 张、待定 {reviews["pending"]} 张。'
    )
    print(
        "实拍待补", len(missing), "张，仍未完成正式核验", sum(r["verified"] != "yes" for r in sheet), "张。"
    )
    if unresolved:
        print("尚需处理的前 12 个公开编号", " ".join(unresolved[:12]))
    if args.check_only:
        return
    file = args.out or ("ready.csv" if args.accept_reviewed else "待核合并表.csv")
    require(file == Path(file).name and file.lower().endswith(".csv"), "输出应为工作区下的 CSV 文件名")
    target = ROOT / file
    if args.out:
        require(not target.exists(), file + " 已存在，请另取一个输出文件名")
    else:
        n = 2
        while target.exists():
            target = ROOT / (Path(file).stem + f"_{n}.csv")
            n += 1
    with target.open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(sheet)
    print("已另存", target.name, "。未发布分区。已导出的人工意见请另外保管。")


if __name__ == "__main__":
    main()
