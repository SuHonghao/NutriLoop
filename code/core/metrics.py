"""对同一批原始预测计算定位、识别、端到端及规则开关的配对指标。"""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
import math
import re
import unicodedata

LABELS = ("energy_row", "protein_row", "sodium_row")
ERRORS = ("漏框", "框错行", "数字错", "单位错", "百分比错")


def ratio(n: int, d: int) -> dict:
    """将分子分母封装为包含原始计数、百分数与展示字符串的标准比率字典。"""
    return {"numerator": n, "denominator": d, "percent": 100*n/d if d else None,
            "display": f"{100*n/d:.2f}% ({n}/{d})" if d else "无可评估样本"}


def normalized(text: str) -> str:
    """预先确定的整行 OCR 匹配口径，保留单位、标点、大小写和有效小数位。"""
    return "".join(unicodedata.normalize("NFKC", text).split())


def iou(a, b) -> float:
    """计算两个合法 xyxy 框的交并比（IoU），坐标异常时显式抛错。"""
    x, y, r, s = a
    u, v, p, q = b
    if not (x < r and y < s and u < p and v < q and
            all(math.isfinite(t) for t in (*a, *b))):
        raise ValueError("非法 xyxy 坐标")
    inter = max(0, min(r, p)-max(x, u)) * max(0, min(s, q)-max(y, v))
    return inter / ((r-x)*(s-y) + (p-u)*(q-v) - inter)


def _ap(entries, targets):
    """全点插值 P-R 面积。相同分数合并为一个阈值，避免受图像顺序影响。"""
    if not targets:
        return None
    grouped = defaultdict(list)
    for score, matched in entries:
        grouped[score].append(matched)
    hits = seen = 0
    curve = []
    for score in sorted(grouped, reverse=True):
        hits += sum(grouped[score])
        seen += len(grouped[score])
        curve.append((hits/targets, hits/seen))
    precision = area = 0.
    for i in reversed(range(len(curve))):
        recall, p = curve[i]
        precision = max(precision, p)
        area += (recall - (curve[i-1][0] if i else 0.)) * precision
    return area


def _score(row):
    c = row.get("det_conf")
    if c is None:
        return 0.
    if not 0 <= c <= 1:
        raise ValueError("检测置信度须在 0 到 1 之间")
    return float(c)


def _raw_amount(text):
    part = re.sub(r"\d+(?:\.\d+)?%$", "", normalized(text))
    found = re.findall(r"\d+(?:\.\d+)?", part)
    return Decimal(found[0]) if len(found) == 1 else None


def _field_errors(truth, observed, original_text, recognized_text):
    """按「数字错 → 单位错 → 百分比错」顺序归因文本字段差异，避免因漏读单位前缀导致的重复归因。"""
    errors = []
    if truth["value"] is None or truth["percent"] is None or truth["unit"] is None:
        raise ValueError("真值不可解析，请先核对评测标注")
    bad_unit = not observed["unit_ok"] or observed["unit"] != truth["unit"]
    mismatch = observed["value"] is None or Decimal(str(observed["value"])) != Decimal(str(truth["value"]))
    # 漏读 mg 的 m 会让换算值变化 1,000 倍。若原始数字不变，只归因于单位。
    if mismatch and bad_unit:
        raw = _raw_amount(original_text)
        mismatch = raw is None or raw != _raw_amount(recognized_text)
    if mismatch:
        errors.append("数字错")
    if bad_unit:
        errors.append("单位错")
    if observed["percent"] != truth["percent"]:
        errors.append("百分比错")
    return errors


def evaluate(records, thresholds):
    """每图同类真值恰 1 个。以检测置信度降序贪心匹配，重复框计 FP。

    records 使用真值 rows、模型 predictions、真值框独立 OCR 文本 ocr。
    仅在没有独立识别结果的合成测试中可省略 ocr。所有比例保留原始计数。
    """
    from core.nrv_validator import validate

    records = list(records)
    if len({r["image_id"] for r in records}) != len(records):
        raise ValueError("重复 image_id")
    detections = defaultdict(list)
    details = []
    primary = Counter({k: 0 for k in ERRORS})
    groups = {"product_id": defaultdict(list), "condition": defaultdict(list)}
    missing = duplicates = fp = ocr_ok = ocr_n = hits = 0
    rules = {k: 0 for k in ("review_off", "review_on", "extra_true", "extra_false", "missed")}
    for rec in records:
        gt, preds = rec["rows"], rec["predictions"]
        if sorted(r["row_label"] for r in gt) != sorted(LABELS):
            raise ValueError(f'{rec["image_id"]} 真值必须恰有三个类别各一行')
        if any(r["row_label"] not in LABELS for r in preds):
            raise ValueError(f'{rec["image_id"]} 出现未知类别')
        # 核验同行的含量与百分比，不做份量换算；已审定为单列的图片可省略基准。
        basis = rec.get("basis") or "100g"
        truth = validate(gt, basis, thresholds)
        on = validate(preds, basis, thresholds, use_delta=True)
        off = validate(preds, basis, thresholds, use_delta=False)
        for row in gt:
            label = row["row_label"]
            same = sorted([p for p in preds if p["row_label"] == label], key=_score, reverse=True)
            match = None
            overlap = 0.
            for p in same:
                area = iou(row["bbox"], p["bbox"])
                correct_box = area >= .5 and match is None
                detections[label].append((_score(p), int(correct_box)))
                if correct_box:
                    match, overlap = p, area
                else:
                    fp += 1
                    duplicates += int(area >= .5)
            if match is None:
                missing += 1
                misplaced = bool(same) or any(iou(row["bbox"], p["bbox"]) >= .5 for p in preds)
                errors = ["框错行" if misplaced else "漏框"]
            else:
                # 即使系统因多框提示复核，也要对唯一匹配框单独算端到端主指标。
                pred = on[label] if len(same) == 1 else validate([match], basis, thresholds)[label]
                errors = _field_errors(truth[label], pred, row["text"], match["text"])
            if errors:
                primary[errors[0]] += 1
            else:
                hits += 1
            for key, by_key in groups.items():
                by_key[rec[key]].append(int(not errors))
            if "ocr" in rec:
                ocr_ok += normalized(rec["ocr"][label]) == normalized(row["text"])
                ocr_n += 1
            alert_on, alert_off = on[label]["status"] != "GREEN", off[label]["status"] != "GREEN"
            rules["review_on"] += int(alert_on)
            rules["review_off"] += int(alert_off)
            if alert_on and not alert_off:
                rules["extra_true" if errors else "extra_false"] += 1
            if not alert_on and errors:
                rules["missed"] += 1
            details.append({"image_id": rec["image_id"], "row_label": label, "iou": overlap,
                            "errors": errors, "primary": errors[0] if errors else None,
                            "on": alert_on, "off": alert_off,
                            "det_conf": match.get("det_conf") if match else None,
                            "rec_conf": match.get("rec_conf") if match else None})
    total = len(details)
    aps = {label: _ap(detections[label], len(records)) for label in LABELS}
    per_class = {}
    for label in LABELS:
        tp = sum(flag for _, flag in detections[label])
        per_class[label] = {"precision": ratio(tp, len(detections[label])),
                            "recall": ratio(tp, len(records))}
    return {"detection": per_class, "correct": hits, "total": total, "missed": missing, "duplicates": duplicates,
            "false_positives": fp, "other_false_positives": fp-duplicates, "ap_50": aps,
            "map_50": sum(aps.values())/len(aps) if total else None,
            "end_to_end": ratio(hits, total), "recognition": ratio(ocr_ok, ocr_n),
            "primary": dict(primary), "ablation": rules, "details": details,
            "groups": {k: {name: ratio(sum(v), len(v)) for name, v in buckets.items()}
                       for k, buckets in groups.items()}}


def compare_rounds(reports, *, increment=8):
    """输出每轮增量的配对百分点差。分层前后分母不一致时拒绝比较。"""
    def diff(a, b):
        if a["denominator"] != b["denominator"]:
            raise ValueError("配对样本分母不一致")
        return a["percent"] - b["percent"] if a["denominator"] else None

    def paired(v, w, kind):
        a, b = reports[v]["metrics"], reports[w]["metrics"]
        if {(r["image_id"], r["row_label"]) for r in a["details"]} != {
                (r["image_id"], r["row_label"]) for r in b["details"]}:
            raise ValueError("评估样本不一致")
        parts = {k: {name: diff(val, b["groups"][k][name]) for name, val in bins.items()}
                 for k, bins in a["groups"].items()}
        return {"kind": kind, "version": v, "reference": w,
                "delta_pp": diff(a["end_to_end"], b["end_to_end"]),
                "delta_rows": a["correct"] - b["correct"], "groups_pp": parts}

    out = []
    for i in (1, 2, 3):
        out.append(paired(f"R{i}_feedback", f"R{i}_random", "paired"))
        for branch in ("feedback", "random"):
            prev = f"R{i-1}_{branch}" if i > 1 else "R0"
            out.append(paired(f"R{i}_{branch}", prev, f"per_{increment}_images"))
    return out
