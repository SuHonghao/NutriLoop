"""单列营养成分表的逐行核验。计算与用户确认都保留原始 OCR 文本。"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP, localcontext
import math
import re
import unicodedata

NAMES = {"energy_row": "能量", "protein_row": "蛋白质", "sodium_row": "钠"}
_ENGLISH = {"能量": "energy", "蛋白质": "protein", "钠": "sodium"}
LABELS = tuple(NAMES)
UNITS = dict(zip(LABELS, ("kJ", "g", "mg")))
# GB 28050 附录 A。2 个百分点是项目提醒阈值，单独保存。
# https://www.nhc.gov.cn/sps/c100088/201111/714fdca49f15450580fc03a2ee3163f9/files/1732844863395_24655.pdf#page=6
NRV = dict(zip(LABELS, (Decimal(8400), Decimal(60), Decimal(2000))))
BASES = ("100g", "100mL", "serving")
DELTA_LIMIT = 2
_D = r"[0-9]{1,12}(?:\.[0-9]{1,10})?"
_AMOUNT_UNIT = re.compile(rf"({_D})\s*([a-zA-Z\u4e00-\u9fff](?:\s*[a-zA-Z\u4e00-\u9fff]){{0,8}})")
_PERCENT = re.compile(r"(?<![0-9.])([0-9]{1,10})\s*%\s*$")
_SEP = " \t\r\n,:;|、/"
_KJ, _KCAL = {"kj", "千焦"}, {"kcal", "千卡"}
_G, _MG = {"g", "克"}, {"mg", "毫克"}


def theoretical(value: Decimal, label: str) -> int:
    """依据 GB 28050 附录 A 营养素参考值（能量 8400 kJ / 蛋白质 60 g / 钠 2000 mg）四舍五入计算理论 NRV%。"""
    with localcontext() as ctx:
        ctx.prec = 50
        return int((value * 100 / NRV[label]).to_integral_value(rounding=ROUND_HALF_UP))


def _compact(value):
    return "".join(value.split()).lower()


def _parse(text, label):
    """只取一组含量与表尾一个百分比。不把模糊的多列或负数修猜成合法值。"""
    s = unicodedata.normalize("NFKC", text).strip()
    # 纠正字间空白，不合并相邻的独立数字。
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", s)
    amount = unit = percent = None
    named = None
    pct = _PERCENT.search(s)
    if pct:
        percent = int(pct[1])
        s = re.sub(r"\+\s*$", "", s[:pct.start()]).strip(_SEP)
    if "%" in s:
        return None, None, None, None, True
    for title in NAMES.values():
        if s.startswith(title):
            named = title
            # Only accept the matching translation before a numeric amount.
            tail = s[len(title):]
            alias = re.match(rf"\s*/\s*{_ENGLISH[title]}(?=\s*[0-9])", tail, re.I)
            s = (tail[alias.end():] if alias else tail).strip(_SEP)
            break
    if not named:
        # 框已有明确类别时才允许仅转录数值。出现其他行名则单独提示。
        prefix = re.match(r"^[\u4e00-\u9fffA-Za-z]{1,16}(?=[\s:,|]*[0-9])", s)
        if prefix:
            named, s = prefix[0], s[prefix.end():].strip(_SEP)
    # 真实包装常在中文单位后重复其英文缩写。只折叠同一量纲、同一倍率的别名。
    # 保留原始 text；第二组含数字或单位相互冲突时不猜测。
    suffix = re.fullmatch(r"(.+?)\s*\(([^()]+)\)", s)
    if suffix and (first := _AMOUNT_UNIT.fullmatch(suffix[1])):
        units = {_compact(first[2]), _compact(suffix[2])}
        if any(units == family for family in (_KJ, _KCAL, _G, _MG)):
            s = suffix[1]
    pair = _AMOUNT_UNIT.fullmatch(s)
    if pair:
        amount, unit = pair[1], pair[2]
    elif re.fullmatch(_D, s):
        amount = s
    elif re.fullmatch(r"[a-zA-Z\u4e00-\u9fff ]{1,12}", s):
        unit = s
    elif label == "energy_row" and s:
        # 同一能量的双单位写法优先用千焦，不接受第二列另一个 kJ 或 kcal 值。
        tokens = list(_AMOUNT_UNIT.finditer(s))
        if len(tokens) == 2 and not _AMOUNT_UNIT.sub("", s).strip(_SEP + "()"):
            a, b = tokens
            if _compact(a[2]) in _KCAL:
                a, b = b, a
            if _compact(a[2]) in _KJ and _compact(b[2]) in _KCAL:
                return a[1], a[2], percent, named, False
        return None, None, percent, named, True
    elif s:
        return None, None, percent, named, True
    return amount, unit, percent, named, False


def _normalize(label, amount, raw_unit):
    """将识别到的含量与单位换算到标准物理单位（kJ / g / mg），并标记 kcal→kJ 与 g→mg 换算来源。"""
    if amount is None or raw_unit is None:
        return None, False, False
    unit = _compact(raw_unit)
    value = Decimal(amount)
    if label == "energy_row":
        if unit in _KJ:
            return value, False, False
        if unit in _KCAL:
            return value * Decimal("4.184"), True, False
    if label == "protein_row" and unit in _G:
        return value, False, False
    if label == "sodium_row":
        if unit in _MG:
            return value, False, False
        if unit in _G:
            return value * 1000, False, True
    return None, False, False


def _confident(value, threshold):
    return (type(value) in (int, float) and math.isfinite(value)
            and threshold <= value <= 1)


def _one(label, group, basis, thresholds, use_delta):
    """对单一营养素行执行字段完整性、单位合法性、双置信度阈值、用户报错及 NRV% 一致性校验，输出 RED/YELLOW/GREEN 状态。"""
    row = group[0] if len(group) == 1 else {}
    confirmed = row.get("confirmed") is True
    text = str(row.get("text") or "")
    amount, raw_unit, printed, named, ambiguous = _parse(text, label)
    value, kcal, sodium_g = _normalize(label, amount, raw_unit)
    calculated = theoretical(value, label) if value is not None else None
    delta = abs(calculated-printed) if calculated is not None and printed is not None else None
    info = dict(row_label=label, name=NAMES[label], text=text, basis=basis, bbox=row.get("bbox"),
                det_conf=row.get("det_conf"), rec_conf=row.get("rec_conf"), confirmed=confirmed,
                raw_value=amount, raw_unit=raw_unit, value=format(value, "f") if value is not None else None,
                unit=UNITS[label] if value is not None else None, percent=printed,
                unit_ok=value is not None and (not sodium_g or confirmed), calculated=calculated,
                is_converted_from_kcal=kcal, is_converted_from_g=sodium_g, delta=delta,
                count=len(group), status="RED", codes=[], reasons=[])
    def flag(code, reason):
        info["codes"].append(code)
        info["reasons"].append(reason)

    if basis not in BASES:
        flag("basis", "请核对表头计量基准和对应列")
    if not group:
        flag("missing", f"缺少{NAMES[label]}行，请从整图补录或重拍")
    elif len(group) > 1:
        flag("duplicate", f"{NAMES[label]}有多个框，请对照整图确认唯一一行")
    elif ambiguous:
        flag("ambiguous", "读数格式或列对应不明，请核对单列含量与百分比")
        if printed is None:
            flag("missing_percent", "缺少明确的 NRV 百分比")
    else:
        if amount is None:
            flag("missing_value", "缺少含量")
        if raw_unit is None:
            flag("missing_unit", "缺少单位")
        if printed is None:
            flag("missing_percent", "缺少 NRV 百分比")
    if info["codes"]:
        return info
    if named and named != NAMES[label]:
        flag("name_mismatch", f"识别的行名与{NAMES[label]}框不符，请核对原图")
    if value is None:
        flag("unit_mismatch", f"{NAMES[label]}的单位无法可靠换算为 {UNITS[label]}")
    if sodium_g and not confirmed:
        flag("sodium_g", "钠的单位读为克，可能漏读毫克中的“毫”或 mg 的 m，请核对原图")
    if not confirmed:
        for kind, title in (("det", "检测"), ("rec", "识别")):
            if not _confident(row.get(kind + "_conf"), thresholds[kind]):
                flag("low_" + kind, title + "置信度缺失或偏低")
        if (row.get("user_error") or row.get("reported_error")
                or row.get("user_verdict") in ("wrong", "incorrect", "error", "有误")):
            flag("user_error", "用户已报错，请对照图片核实")
    if row.get("label_suspect") or row.get("user_verdict") in ("label_suspect", "label_issue"):
        flag("label_suspect", "标签疑点，暂停整表解读")
    if value == 0 and printed != 0:
        flag("zero", "含量为零，但印制的百分比非零")
    if use_delta and delta is not None and delta > DELTA_LIMIT:
        flag("delta", f"计算为 {calculated}%，与印制的 {printed}% 相差 {delta} 个百分点")
    info["status"] = "YELLOW" if info["codes"] else "GREEN"
    return info


def validate(rows, basis, thresholds, use_delta=True):
    """返回按三类键索引的结果。confirmed 仅应由后端根据用户核实记录设置。

    use_delta=False 仅用于离线消融，保留零值、置信度、字段和用户提醒。
    """
    if not isinstance(thresholds, dict) or any(not _confident(thresholds.get(k), 0)
                                               for k in ("det", "rec")):
        raise ValueError("缺少合法的检测与识别阈值")
    groups = {k: [] for k in LABELS}
    for r in rows:
        if r.get("row_label") in groups:
            groups[r["row_label"]].append(r)
    return {k: _one(k, group, basis, thresholds, use_delta) for k, group in groups.items()}
