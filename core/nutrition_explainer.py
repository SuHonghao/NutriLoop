"""只在读数通过核验后换算食用量。云端限于选用已核对的事实短句。"""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext
from http.client import HTTPSConnection
import json
import os
from queue import Queue, Empty
import re
from threading import BoundedSemaphore, Thread
from time import perf_counter
import unicodedata

from core.nrv_validator import BASES, DELTA_LIMIT, LABELS, NAMES, NRV, UNITS, theoretical

NOTICE = "能量、蛋白质和钠三项读数不能用于判断过敏风险或疾病适宜性。"
TIMEOUT = 3.0
_SLOTS = BoundedSemaphore(4)
_PROVIDERS = {
    "deepseek": ("api.deepseek.com", "/chat/completions", "DEEPSEEK_API_KEY"),
    "qwen": ("dashscope.aliyuncs.com", "/compatible-mode/v1/chat/completions", "DASHSCOPE_API_KEY"),
}
_INSTRUCTION = (
    '只返回 JSON 对象 {"text":"..."}，用中文组织不超过120字的食品标签说明。'
    '开头使用“本次摄入”，按关注项优先排列一至三句。每句严格按'
    '“营养素名含量单位，占参考值百分比%。”组织，不用引号或其他词。'
    '仅复制 values 内的 value、unit、percent，不计算、不作营养声称或健康建议。'
)


def _decimal(x, *, positive=False):
    try:
        value = Decimal(str(x))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError("份量或含量格式不正确") from None
    if (not value.is_finite() or value < 0 or (positive and not value)
            or abs(value.adjusted()) > 12 or len(value.as_tuple().digits) > 28):
        raise ValueError("份量或含量必须是有效数字，食用量和每份大小须大于零")
    return value


def _plain(x):
    value = format(x, "f")
    return value.rstrip("0").rstrip(".") if "." in value else value


def _display(x):
    # 卡片通常保留三位小数。极小非零量保留有效位，避免显示为零。
    quantum = Decimal(1).scaleb(min(-3, x.adjusted()-2)) if x else Decimal(".001")
    return _plain(x.quantize(quantum, rounding=ROUND_HALF_UP))


def _readings(verified, basis):
    if basis not in BASES or set(verified) != set(LABELS):
        raise ValueError("请先核实表头及三行读数")
    values = {}
    for key in LABELS:
        row = verified[key]
        name = NAMES[key]
        if (row.get("status") != "GREEN" or row.get("codes") or row.get("row_label") != key
                or row.get("basis") != basis or not row.get("unit_ok")
                or row.get("unit") != UNITS[key] or type(row.get("percent")) is not int):
            raise ValueError(f"{name}仍待核对")
        amount = _decimal(row["value"])
        # 额外阻断误传入的规则关闭结果。原始预测与修正记录由调用方分别留存。
        if (abs(theoretical(amount, key)-row["percent"]) > DELTA_LIMIT
                or (amount == 0 and row["percent"] != 0)):
            raise ValueError(f"{name}的含量与印制百分比仍有冲突")
        values[key] = amount
    return values


def _provider():
    provider = os.getenv("NUTRILOOP_CLOUD_PROVIDER", "").lower()
    model = os.getenv("NUTRILOOP_CLOUD_MODEL", "").strip()
    if provider not in _PROVIDERS or not model:
        return None
    host, path, key_name = _PROVIDERS[provider]
    key = os.getenv(key_name, "").strip()
    if not key:
        return None

    def generate(payload):
        request = {
            "model": model,
            "messages": [{"role": "system", "content": _INSTRUCTION},
                         {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            "response_format": {"type": "json_object"},
            "max_tokens": 220,
        }
        if provider == "deepseek":
            request["thinking"] = {"type": "disabled"}
        else:
            request["enable_thinking"] = False
        # 主机固定，不跟随重定向，不记录请求体、异常正文或密钥。
        conn = HTTPSConnection(host, timeout=TIMEOUT)
        try:
            conn.request("POST", path, body=json.dumps(request).encode(),
                         headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
            response = conn.getresponse()
            if response.status != 200:
                raise ConnectionError("云端请求失败")
            obj = json.loads(response.read(65536))
            return obj["choices"][0]["message"]["content"]
        finally:
            conn.close()
    return generate


def _bounded_call(callback, payload):
    """整个请求共用 3 秒上限，涵盖 DNS 和响应读取。迟到结果不会写回。"""
    start = perf_counter()
    if not _SLOTS.acquire(blocking=False):
        return None, "busy"
    q = Queue(maxsize=1)
    def invoke():
        try:
            q.put_nowait((callback(payload), None))
        except TimeoutError:
            q.put_nowait((None, "timeout"))
        except (json.JSONDecodeError, UnicodeError):
            q.put_nowait((None, "invalid_json"))
        except Exception:
            q.put_nowait((None, "cloud_error"))
        finally:
            _SLOTS.release()
    try:
        Thread(target=invoke, daemon=True).start()
    except RuntimeError:
        _SLOTS.release()
        return None, "busy"
    try:
        return q.get(timeout=max(0., TIMEOUT-(perf_counter()-start)))
    except Empty:
        return None, "timeout"


def _guard(result, values):
    """整句匹配本地营养素、数值、单位和百分比，拒绝跨行调换和额外断言。"""
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except (ValueError, RecursionError):
            return None, "invalid_json"
    if not isinstance(result, dict) or not isinstance(result.get("text"), str):
        return None, "invalid_json"
    text = result["text"].strip()
    if not 0 < len(text) <= 120 or re.search(r"\d\s+\d", text):
        return None, "unsafe_response"
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
    s = re.sub(r"^(?:本次摄入|本次食用量|按本次食用量|本次),?", "", s)
    parts = re.split(r"[。;、]|,(?=能量|蛋白质|钠)", s.rstrip("。;"))
    if not 1 <= len(parts) <= 3:
        return None, "unsafe_response"
    seen = set()
    for part in parts:
        key = next((k for k, name in NAMES.items() if part.startswith(name)), None)
        if not key or key in seen:
            return None, "unsafe_response"
        seen.add(key)
        item = values[key]
        aliases = {"kJ": "(?:kJ|千焦)", "g": "(?:g|克)", "mg": "(?:mg|毫克)"}
        amount = re.escape(item["value"]) + aliases[item["unit"]]
        ratio = rf'占(?:{NAMES[key]})?(?:营养素参考值|参考值|NRV)的?{item["percent"]}%'
        if not re.fullmatch(rf'{NAMES[key]}(?:{amount}(?:,?{ratio})?|{ratio})', part):
            return None, "unsafe_response"
    return text, None


def explain(verified: dict, basis: str, serving_size: float | None, portion: float,
            focus: str | None = None, solid: bool = False, cloud=None, *, serving_unit="g", local_only=False) -> dict:
    """食用量与表头用同一物理单位。按份时 serving_size 指每份的 g 或 mL 数。"""
    started = perf_counter()
    readings = _readings(verified, basis)
    amount = _decimal(portion, positive=True)
    if serving_unit not in ("g", "mL"):
        raise ValueError("每份单位仅支持 g 或 mL")
    unit = serving_unit if basis == "serving" else "mL" if basis == "100mL" else "g"
    denominator = _decimal(serving_size, positive=True) if basis == "serving" else Decimal(100)
    titles = {**NAMES, **{k.removesuffix("_row"): v for k, v in NAMES.items()}}
    focus = titles.get(focus, focus)
    if focus not in (*NAMES.values(), None, ""):
        raise ValueError("关注项限能量、蛋白质或钠")
    values = {}
    with localcontext() as ctx:
        ctx.prec = 64
        for k in LABELS:
            product = readings[k]*amount
            exact = product/denominator
            # 百分比直接从未作展示修约的原始乘积折算。
            percent = int((product*100/(denominator*NRV[k])).to_integral_value(rounding=ROUND_HALF_UP))
            values[k] = {"value": _display(exact), "unit": UNITS[k], "percent": percent,
                         "unrounded": _plain(exact)}
    protein_note = None
    # GB 28050 附录 C 表 C.1。只展示固体食品每 100 g 的两个蛋白质含量门槛。
    # https://www.nhc.gov.cn/sps/c100088/201111/714fdca49f15450580fc03a2ee3163f9/files/1732844863395_24655.pdf#page=9
    if solid is True and basis == "100g":
        if readings["protein_row"] >= 12:
            protein_note = "按每 100 g 固体食品计，达到高蛋白质的含量门槛。"
        elif readings["protein_row"] >= 6:
            protein_note = "按每 100 g 固体食品计，达到蛋白质来源的含量门槛。"
    order = sorted(LABELS, key=lambda k: NAMES[k] != focus)
    local = "本次摄入" + "。".join(
        f'{NAMES[k]}{values[k]["value"]}{UNITS[k]}，占参考值{values[k]["percent"]}%' for k in order) + "。"
    if len(local) > 120:
        local = "本次摄入" + "。".join(
            f'{NAMES[k]}占参考值{values[k]["percent"]}%' for k in order) + "。"
    # 不传原图、原文、预测标识、置信度、用户信息或原始反馈。
    payload = {"basis": basis, "portion": _plain(amount), "portion_unit": unit,
               "values": {NAMES[k]: {f: values[k][f] for f in ("value", "unit", "percent")}
                          for k in order}}
    if basis == "serving":
        payload["serving_size"] = _plain(denominator)
    if focus:
        payload["focus"] = focus
    callback = None if local_only else (cloud if cloud is not None else _provider())
    text, reason, cloud_ms = None, "not_configured", None
    if callback is not None:
        t = perf_counter()
        result, reason = _bounded_call(callback, deepcopy(payload))
        cloud_ms = (perf_counter()-t)*1000
        if reason is None:
            text, reason = _guard(result, values)
    return {"source": "cloud" if text else "local", "text": text or local, "notice": NOTICE,
            "protein_note": protein_note, "values": values, "portion": _plain(amount),
            "portion_unit": unit, "reason": reason, "attempted": callback is not None and reason != "busy",
            "fallback": not text, "timed_out": reason == "timeout", "cloud_ms": cloud_ms,
            "elapsed_ms": (perf_counter()-started)*1000}
