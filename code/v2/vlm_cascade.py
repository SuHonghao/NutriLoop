"""NutriLoop V2 难例门控 + VLM 外援级联救场引擎（Strict GB 28050 Arbitration）。

设计目标：
  1. 难例门控 `detect_hard_case`：零额外模型开销，自动识别缺行、GB 28050 NRV% 数学闭环冲突、
     低置信度（det_conf / rec_conf）或几何异常（行序倒置、严重重叠 IoU>0.35、异常宽高比）；
  2. 双后端 `VLMRescuer`：
     - `backend="openai"`：纯标准库 `urllib.request` 调用任意 OpenAI 兼容多模态接口
       （通义千问 DashScope / 本地 Ollama qwen2.5vl / CloudStudio vLLM / SGLang）；
     - `backend="local_hf"`：CloudStudio GPU 本地直跑 `Qwen/Qwen2.5-VL-7B-Instruct`
       （自动优先 ModelScope 镜像加速并支持 HuggingFace 回退，模型仅加载一次并在评测间复用）；
  3. 严格 GB 28050 仲裁 `arbitrate_v2_and_vlm`：
     - 永不覆盖 V2 已洁净命中的行（`nrv_ok=True` 且 `det_conf>=0.55` 且 `rec_conf>=0.88` 且无几何异常）；
     - 仅在 VLM 输出通过 GB 28050 校验（`unit_ok=True` 且 `abs(delta)<=1`）时采纳，
       单行数字错保留 V2 高精 bbox，缺行/框错行/几何异常/低检出置信度时采纳 VLM 0-1000 映射框；
  4. 提供单图统一入口 `rescue_single_image(...)` 供前端展示台与 Multi-Agent 质检员直接调用，
     以及公平的 `locked_test` / `val_fixed` 端到端对比 CLI。
"""
from __future__ import annotations

import argparse
import base64
from copy import deepcopy
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
from time import perf_counter
from typing import Any
from urllib import error as url_error
from urllib import request as url_request

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "code") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "code"))

from core.inference import rgb
from core.metrics import evaluate
from core.nrv_validator import NAMES, validate

LABELS = ("energy_row", "protein_row", "sodium_row")

DEFAULT_TRIGGER_THRESHOLDS: dict[str, float] = {
    "det_conf": 0.50,
    "rec_conf": 0.85,
    "max_delta": 1,
    "max_overlap_iou": 0.35,
    "min_aspect_ratio": 1.8,
    "max_aspect_ratio": 28.0,
    "max_height_ratio": 2.2,
    "max_width_ratio": 1.8,
    "min_width_ratio": 0.45,
}

DEFAULT_PROTECT_THRESHOLDS: dict[str, float] = {
    "det_conf": 0.55,
    "rec_conf": 0.88,
    "max_delta": 1,
}

_UNIT_FIXES = [
    (re.compile(r"干焦|千集|千售|干集"), "千焦"),
    (re.compile(r"高元|毫元|毫免|毫亮"), "毫克"),
    (re.compile(r"蛋自质|蛋日质"), "蛋白质"),
    (re.compile(r"(?<=[0-9])\s*[kK][jJ]"), "kJ"),
    (re.compile(r"(?<=[0-9])\s*[mM][gG]"), "mg"),
]

_LABEL_ALIASES = {
    "energy_row": "energy_row",
    "energy": "energy_row",
    "能量": "energy_row",
    "能量行": "energy_row",
    "protein_row": "protein_row",
    "protein": "protein_row",
    "蛋白质": "protein_row",
    "蛋白质行": "protein_row",
    "sodium_row": "sodium_row",
    "sodium": "sodium_row",
    "钠": "sodium_row",
    "钠行": "sodium_row",
}


def _normalize_gb_text(label: str, text: str) -> str:
    """轻量纯 Python 规范化（无 OpenCV 依赖），统一单位字形与行名前缀。"""
    t = (text or "").strip()
    if not t:
        return ""
    for pat, repl in _UNIT_FIXES:
        t = pat.sub(repl, t)
    t = re.sub(r"(千焦|kJ|克|g|毫克|mg)[.,，。·:：;；]+(?=\d{1,3}%)", r"\1 ", t)
    t = re.sub(r"\s+", " ", t)
    name = NAMES.get(label, "")
    if name:
        if t.startswith(name) and len(t) > len(name) and t[len(name)] != " ":
            t = name + " " + t[len(name):]
        elif not t.startswith(name) and re.match(r"^\d", t):
            t = f"{name} {t}"
    return t


def _valid_raw_bbox(bbox: Any) -> list[float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        vals = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals):
        return None
    if vals[0] >= vals[2] or vals[1] >= vals[3]:
        return None
    return vals


def bbox_iou(a: Any, b: Any) -> float:
    """安全计算两个 xyxy 框的 IoU，非法框返回 0.0。"""
    ba = _valid_raw_bbox(a)
    bb = _valid_raw_bbox(b)
    if ba is None or bb is None:
        return 0.0
    ix1, iy1 = max(ba[0], bb[0]), max(ba[1], bb[1])
    ix2, iy2 = min(ba[2], bb[2]), min(ba[3], bb[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = (ba[2] - ba[0]) * (ba[3] - ba[1])
    area_b = (bb[2] - bb[0]) * (bb[3] - bb[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _merge_thresholds(base: dict[str, float], overrides: dict | None) -> dict[str, float]:
    cfg = dict(base)
    if not overrides:
        return cfg
    if "det_conf" in overrides and overrides["det_conf"] is not None:
        cfg["det_conf"] = float(overrides["det_conf"])
    elif "det" in overrides and overrides["det"] is not None:
        cfg["det_conf"] = float(overrides["det"])
    if "rec_conf" in overrides and overrides["rec_conf"] is not None:
        cfg["rec_conf"] = float(overrides["rec_conf"])
    elif "rec" in overrides and overrides["rec"] is not None:
        cfg["rec_conf"] = float(overrides["rec"])
    for key in (
        "max_delta",
        "max_overlap_iou",
        "min_aspect_ratio",
        "max_aspect_ratio",
        "max_height_ratio",
        "max_width_ratio",
        "min_width_ratio",
    ):
        if key in overrides and overrides[key] is not None:
            cfg[key] = float(overrides[key])
    return cfg


def check_row_nrv(row: dict, label: str, basis: str = "100g", max_delta: int = 1) -> dict:
    """对单行预测执行严格 GB 28050 NRV% 数学闭环核验（要求 unit_ok 且 abs(delta) <= max_delta）。"""
    safe_row = {
        "row_label": label,
        "text": str(row.get("text") or ""),
        "bbox": row.get("bbox"),
        "det_conf": 0.99,
        "rec_conf": 0.99,
    }
    v = validate([safe_row], basis or "100g", {"det": 0.0, "rec": 0.0}, use_delta=True)[label]
    codes = list(v.get("codes") or [])
    parse_fail_codes = {
        "missing",
        "duplicate",
        "ambiguous",
        "missing_value",
        "missing_unit",
        "missing_percent",
        "name_mismatch",
        "unit_mismatch",
        "sodium_g",
    }
    parse_ok = (
        v.get("value") is not None
        and v.get("percent") is not None
        and not any(c in parse_fail_codes for c in codes)
    )
    unit_ok = bool(v.get("unit_ok"))
    zero_conflict = "zero" in codes
    delta = v.get("delta")
    delta_ok = delta is not None and abs(delta) <= max_delta
    nrv_ok = bool(unit_ok and parse_ok and (not zero_conflict) and delta_ok)
    return {
        "nrv_ok": nrv_ok,
        "unit_ok": unit_ok,
        "parse_ok": parse_ok,
        "zero_conflict": zero_conflict,
        "delta": delta,
        "delta_ok": delta_ok,
        "codes": codes,
        "validation": v,
    }


def detect_hard_case(
    preds: list[dict],
    basis: str = "100g",
    thresholds: dict | None = None,
) -> dict:
    """检测当前 V2 预测是否属于难例，需触发 VLM 外援救场。

    触发条件：
      (a) energy_row / protein_row / sodium_row 任一缺失（或重复）；
      (b) 任一行未通过 GB 28050 NRV 核验（unit_ok=False、解析失败、abs(delta)>1、零含量配非零%）；
      (c) 低置信度（det_conf < 0.50 或 rec_conf < 0.85）；
      (d) 几何异常：行序倒置（energy 在 protein 下方或 sodium 在 energy/protein 上方）、
          异类行框严重重叠（IoU > 0.35）、异常宽高比或与兄弟行高/宽显著失配。
    """
    cfg = _merge_thresholds(DEFAULT_TRIGGER_THRESHOLDS, thresholds)
    det_min = cfg["det_conf"]
    rec_min = cfg["rec_conf"]
    max_delta = int(cfg["max_delta"])

    grouped: dict[str, list[dict]] = {lbl: [] for lbl in LABELS}
    for row in preds or []:
        lbl = row.get("row_label")
        if lbl in grouped:
            grouped[lbl].append(row)

    reasons: list[str] = []
    problem_set: set[str] = set()
    geom_set: set[str] = set()
    per_label: dict[str, dict] = {}
    primary_rows: dict[str, dict] = {}
    valid_boxes: dict[str, list[float]] = {}

    def _flag(lbl: str, reason: str, is_geom: bool = False):
        if reason not in reasons:
            reasons.append(reason)
        problem_set.add(lbl)
        if is_geom:
            geom_set.add(lbl)
        per_label[lbl]["reasons"].append(reason)
        if is_geom:
            per_label[lbl]["geom_anomaly"] = True

    for lbl in LABELS:
        group = grouped[lbl]
        per_label[lbl] = {
            "present": bool(group),
            "count": len(group),
            "nrv_ok": False,
            "det_conf": None,
            "rec_conf": None,
            "geom_anomaly": False,
            "reasons": [],
        }
        if not group:
            _flag(lbl, f"missing:{lbl}")
            continue
        if len(group) > 1:
            _flag(lbl, f"duplicate:{lbl}")
        best = max(group, key=lambda r: float(r.get("det_conf") or 0.0))
        primary_rows[lbl] = best

        det_c = best.get("det_conf")
        rec_c = best.get("rec_conf")
        per_label[lbl]["det_conf"] = float(det_c) if isinstance(det_c, (int, float)) and math.isfinite(det_c) else None
        per_label[lbl]["rec_conf"] = float(rec_c) if isinstance(rec_c, (int, float)) and math.isfinite(rec_c) else None

        # (b) GB 28050 NRV validation
        nrv = check_row_nrv(best, lbl, basis=basis or "100g", max_delta=max_delta)
        per_label[lbl]["nrv_ok"] = nrv["nrv_ok"]
        per_label[lbl]["delta"] = nrv["delta"]
        per_label[lbl]["unit_ok"] = nrv["unit_ok"]
        per_label[lbl]["nrv_codes"] = list(nrv["codes"])
        if not nrv["nrv_ok"]:
            if nrv["zero_conflict"]:
                _flag(lbl, f"nrv_zero_conflict:{lbl}")
            elif not nrv["unit_ok"]:
                _flag(lbl, f"nrv_unit_fail:{lbl}")
            elif not nrv["parse_ok"]:
                _flag(lbl, f"nrv_parse_fail:{lbl}")
            else:
                _flag(lbl, f"nrv_delta_fail:{lbl}(delta={nrv['delta']})")

        # (c) Confidence thresholds
        if not best.get("confirmed"):
            dc = per_label[lbl]["det_conf"]
            rc = per_label[lbl]["rec_conf"]
            if dc is None or dc < det_min:
                _flag(lbl, f"low_det_conf:{lbl}({dc})")
            if rc is None or rc < rec_min:
                _flag(lbl, f"low_rec_conf:{lbl}({rc})")

        # Validate bbox geometry existence
        box = _valid_raw_bbox(best.get("bbox"))
        if box is None:
            _flag(lbl, f"geom_invalid_bbox:{lbl}", is_geom=True)
        else:
            valid_boxes[lbl] = box

    # (d1) Y-order inversion checks
    y_centers = {lbl: 0.5 * (b[1] + b[3]) for lbl, b in valid_boxes.items()}
    if "energy_row" in y_centers and "protein_row" in y_centers:
        if y_centers["energy_row"] >= y_centers["protein_row"]:
            _flag("energy_row", "geom_y_order_inversion:energy_below_protein", is_geom=True)
            _flag("protein_row", "geom_y_order_inversion:energy_below_protein", is_geom=True)
    if "sodium_row" in y_centers and "energy_row" in y_centers:
        if y_centers["sodium_row"] <= y_centers["energy_row"]:
            _flag("sodium_row", "geom_y_order_inversion:sodium_above_energy", is_geom=True)
            _flag("energy_row", "geom_y_order_inversion:sodium_above_energy", is_geom=True)
    if "sodium_row" in y_centers and "protein_row" in y_centers:
        if y_centers["sodium_row"] <= y_centers["protein_row"]:
            _flag("sodium_row", "geom_y_order_inversion:sodium_above_protein", is_geom=True)
            _flag("protein_row", "geom_y_order_inversion:sodium_above_protein", is_geom=True)

    # (d2) Severe overlap between distinct rows (IoU > 0.35)
    present_labels = [lbl for lbl in LABELS if lbl in valid_boxes]
    for i in range(len(present_labels)):
        for j in range(i + 1, len(present_labels)):
            la, lb = present_labels[i], present_labels[j]
            ov = bbox_iou(valid_boxes[la], valid_boxes[lb])
            if ov > cfg["max_overlap_iou"]:
                tag = f"geom_overlap:{la}+{lb}(iou={ov:.2f})"
                _flag(la, tag, is_geom=True)
                _flag(lb, tag, is_geom=True)

    # (d3) Abnormally huge box height / width / aspect-ratio mismatch
    heights = {lbl: b[3] - b[1] for lbl, b in valid_boxes.items()}
    widths = {lbl: b[2] - b[0] for lbl, b in valid_boxes.items()}

    for lbl, b in valid_boxes.items():
        w, h = widths[lbl], heights[lbl]
        ar = w / max(h, 1e-6)
        if ar < cfg["min_aspect_ratio"] or ar > cfg["max_aspect_ratio"]:
            _flag(lbl, f"geom_aspect_ratio:{lbl}(ar={ar:.2f})", is_geom=True)

    if len(valid_boxes) >= 3:
        med_h = statistics.median(heights.values())
        med_w = statistics.median(widths.values())
        for lbl in valid_boxes:
            if med_h > 0 and (heights[lbl] > med_h * cfg["max_height_ratio"] or heights[lbl] < med_h / cfg["max_height_ratio"]):
                _flag(lbl, f"geom_height_mismatch:{lbl}", is_geom=True)
            if med_w > 0 and (widths[lbl] > med_w * cfg["max_width_ratio"] or widths[lbl] < med_w * cfg["min_width_ratio"]):
                _flag(lbl, f"geom_width_mismatch:{lbl}", is_geom=True)
    elif len(valid_boxes) == 2:
        la, lb = list(valid_boxes.keys())
        h_ratio = max(heights[la], heights[lb]) / max(min(heights[la], heights[lb]), 1e-6)
        if h_ratio > cfg["max_height_ratio"]:
            tall = la if heights[la] >= heights[lb] else lb
            _flag(tall, f"geom_height_mismatch:{tall}", is_geom=True)
        w_ratio = max(widths[la], widths[lb]) / max(min(widths[la], widths[lb]), 1e-6)
        if w_ratio > cfg["max_width_ratio"]:
            outlier = la if widths[la] >= widths[lb] else lb
            _flag(outlier, f"geom_width_mismatch:{outlier}", is_geom=True)

    if "energy_row" in y_centers and "protein_row" in y_centers:
        pitch = y_centers["protein_row"] - y_centers["energy_row"]
        if pitch >= 8.0:
            for lbl, h in heights.items():
                if h > pitch * 2.5:
                    _flag(lbl, f"geom_huge_height:{lbl}", is_geom=True)

    return {
        "needs_rescue": bool(reasons),
        "reasons": reasons,
        "problem_labels": [lbl for lbl in LABELS if lbl in problem_set],
        "geom_anomaly_labels": [lbl for lbl in LABELS if lbl in geom_set],
        "per_label": per_label,
    }


def validate_bbox_sanity(
    bbox: Any,
    image_size: tuple[int, int],
    *,
    min_px: int = 8,
    min_ar: float = 1.2,
    max_ar: float = 35.0,
    max_height_frac: float = 0.55,
) -> bool:
    """校验映射后的原图 bbox 像素坐标是否合理（在图像边界内、合理长宽比、非全图巨框）。"""
    b = _valid_raw_bbox(bbox)
    if b is None:
        return False
    orig_w, orig_h = image_size
    if orig_w <= 0 or orig_h <= 0:
        return False
    x1, y1, x2, y2 = b
    if x1 < 0 or y1 < 0 or x2 > orig_w or y2 > orig_h:
        return False
    bw, bh = x2 - x1, y2 - y1
    if bw < min_px or bh < min_px:
        return False
    ar = bw / bh
    if ar < min_ar or ar > max_ar:
        return False
    if bh > orig_h * max_height_frac:
        return False
    return True


def project_norm1000_bbox(
    bbox_norm_1000: Any,
    crop_box: tuple[int, int, int, int] | list[int] | None,
    image_size: tuple[int, int],
) -> list[int] | None:
    """将 VLM 返回的 0-1000 归一化框 [x1, y1, x2, y2] 精确映射回原图像素坐标并做合理性检查。"""
    if not isinstance(bbox_norm_1000, (list, tuple)) or len(bbox_norm_1000) != 4:
        return None
    try:
        nx1, ny1, nx2, ny2 = [float(v) for v in bbox_norm_1000]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (nx1, ny1, nx2, ny2)):
        return None
    # 容忍轻微越界（-20 ~ 1020）后截断；明显越界直接判无效
    if min(nx1, ny1, nx2, ny2) < -20.0 or max(nx1, ny1, nx2, ny2) > 1020.0:
        return None
    nx1 = max(0.0, min(1000.0, nx1))
    ny1 = max(0.0, min(1000.0, ny1))
    nx2 = max(0.0, min(1000.0, nx2))
    ny2 = max(0.0, min(1000.0, ny2))
    if nx1 >= nx2 or ny1 >= ny2:
        return None

    orig_w, orig_h = int(image_size[0]), int(image_size[1])
    if orig_w <= 0 or orig_h <= 0:
        return None
    if crop_box is None:
        rx1, ry1, rx2, ry2 = 0, 0, orig_w, orig_h
    else:
        rx1, ry1, rx2, ry2 = [int(round(v)) for v in crop_box]
    cw, ch = rx2 - rx1, ry2 - ry1
    if cw <= 0 or ch <= 0:
        return None

    px1 = max(0, min(orig_w - 1, int(round(rx1 + (nx1 / 1000.0) * cw))))
    py1 = max(0, min(orig_h - 1, int(round(ry1 + (ny1 / 1000.0) * ch))))
    px2 = max(px1 + 1, min(orig_w, int(round(rx1 + (nx2 / 1000.0) * cw))))
    py2 = max(py1 + 1, min(orig_h, int(round(ry1 + (ny2 / 1000.0) * ch))))
    bbox = [px1, py1, px2, py2]
    if not validate_bbox_sanity(bbox, (orig_w, orig_h)):
        return None
    return bbox


def compute_table_roi(
    v2_preds: list[dict],
    image_size: tuple[int, int],
    hard_case: dict | None = None,
) -> list[int]:
    """智能决定发送给 VLM 的图像区域：
    - 若至少有 2 行无几何异常且通过 NRV 的锚点行，围绕锚点外扩生成高清晰表区 ROI；
    - 否则（如全表斜拍框错行或严重缺行）直接发送整图，绝不把真表裁丢。
    """
    orig_w, orig_h = int(image_size[0]), int(image_size[1])
    full_box = [0, 0, orig_w, orig_h]
    if not v2_preds:
        return full_box

    per_label = (hard_case or {}).get("per_label") or {}
    anchor_boxes: list[list[float]] = []
    for row in v2_preds:
        lbl = row.get("row_label")
        if lbl not in LABELS:
            continue
        info = per_label.get(lbl) or {}
        if info.get("nrv_ok") and not info.get("geom_anomaly"):
            b = _valid_raw_bbox(row.get("bbox"))
            if b is not None:
                anchor_boxes.append(b)

    if len(anchor_boxes) < 2:
        return full_box

    ax1 = min(b[0] for b in anchor_boxes)
    ay1 = min(b[1] for b in anchor_boxes)
    ax2 = max(b[2] for b in anchor_boxes)
    ay2 = max(b[3] for b in anchor_boxes)
    aw = max(ax2 - ax1, 1.0)
    ah = max(ay2 - ay1, 1.0)
    med_row_h = statistics.median(b[3] - b[1] for b in anchor_boxes)

    pad_x = max(aw * 0.35, med_row_h * 2.0)
    pad_y_top = max(ah * 0.90, med_row_h * 4.0)
    pad_y_bot = max(ah * 1.40, med_row_h * 6.0)
    rx1 = max(0, int(round(ax1 - pad_x)))
    ry1 = max(0, int(round(ay1 - pad_y_top)))
    rx2 = min(orig_w, int(round(ax2 + pad_x)))
    ry2 = min(orig_h, int(round(ay2 + pad_y_bot)))
    if (rx2 - rx1) < 120 or (ry2 - ry1) < 120:
        return full_box
    return [rx1, ry1, rx2, ry2]


def parse_vlm_json_response(raw_text: str) -> dict[str, dict]:
    """健壮解析 VLM 输出的 JSON，兼容 markdown 代码块、思考标签与字段别名。"""
    if not raw_text or not isinstance(raw_text, str):
        return {}
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S | re.I).strip()

    candidates: list[str] = []
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S | re.I):
        candidates.append(m.group(1))
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(cleaned[first_brace : last_brace + 1])
    candidates.append(cleaned)

    parsed: dict[str, Any] | None = None
    for cand in candidates:
        s = cand.strip()
        if not s:
            continue
        for attempt in (s, re.sub(r",\s*([}\]])", r"\1", s)):
            try:
                obj = json.loads(attempt)
                if isinstance(obj, dict):
                    parsed = obj
                    break
            except json.JSONDecodeError:
                continue
        if parsed is not None:
            break

    if not parsed:
        return {}

    # 支持外层包裹 {"rows": {...}} 或直接 {"energy_row": {...}}
    if isinstance(parsed.get("rows"), dict):
        parsed = parsed["rows"]

    out: dict[str, dict] = {}
    for raw_k, val in parsed.items():
        norm_k = _LABEL_ALIASES.get(str(raw_k).strip().lower()) or _LABEL_ALIASES.get(str(raw_k).strip())
        if not norm_k:
            continue
        if isinstance(val, str):
            out[norm_k] = {"text": val.strip(), "bbox_norm_1000": None}
        elif isinstance(val, dict):
            txt = str(val.get("text") or val.get("ocr_text") or val.get("value") or "").strip()
            bbox_norm = (
                val.get("bbox_norm_1000")
                if val.get("bbox_norm_1000") is not None
                else val.get("bbox_2d")
                if val.get("bbox_2d") is not None
                else val.get("bbox")
            )
            entry = {"text": txt, "bbox_norm_1000": bbox_norm}
            if val.get("bbox_px") is not None:
                entry["bbox_px"] = val.get("bbox_px")
            out[norm_k] = entry
    return out


def _build_vlm_prompt(basis: str = "100g", problem_labels: list[str] | None = None) -> tuple[str, str]:
    focus = ""
    if problem_labels:
        cn_names = "、".join(NAMES.get(lbl, lbl) for lbl in problem_labels)
        focus = f"重点核对以下疑难行：{cn_names}（同时请完整输出全部三行以便交叉校验）。\n"
    system_prompt = (
        "你是严谨的中国预包装食品营养成分表（GB 28050）视觉 OCR 与目标定位专家。"
        "你必须严格依据图片中印制的文字和数字如实转录，严禁猜测或编造。"
        "请只输出合法 JSON，不要输出任何解释或额外文字。"
    )
    user_prompt = (
        f"请阅读图片中的营养成分表（目标计量基准：{basis}），提取「能量」「蛋白质」「钠」三行的精确文本和行框坐标。\n"
        f"{focus}"
        "要求：\n"
        "1. text 字段严格保留原图中的数值、单位（千焦/kJ、克/g、毫克/mg）与印制 NRV%（例如：\"能量 1527千焦 18%\"、\"蛋白质 19.9克 33%\"、\"钠 461毫克 23%\"）；\n"
        "2. bbox_norm_1000 为该整行文字（从项目名到末尾 NRV%）在当前图片中的归一化边界框 [x1, y1, x2, y2]，取 0 到 1000 的整数；\n"
        "3. 严格按以下 JSON 结构输出（不要包裹 markdown 以外的文字）：\n"
        '{"energy_row": {"text": "能量 ...千焦 ...%", "bbox_norm_1000": [x1, y1, x2, y2]}, '
        '"protein_row": {"text": "蛋白质 ...克 ...%", "bbox_norm_1000": [x1, y1, x2, y2]}, '
        '"sodium_row": {"text": "钠 ...毫克 ...%", "bbox_norm_1000": [x1, y1, x2, y2]}}'
    )
    return system_prompt, user_prompt


def _resize_for_vlm(im: Image.Image, max_side: int = 1280) -> Image.Image:
    w, h = im.size
    longest = max(w, h)
    if longest <= max_side:
        return im
    scale = max_side / float(longest)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return im.resize((nw, nh), Image.Resampling.LANCZOS)


def _normalize_vlm_bbox_space(raw_parsed: dict[str, dict], sent_size: tuple[int, int]) -> dict[str, dict]:
    """若 Qwen2.5-VL 返回了 sent_size 像素坐标（某维 > 1000），自动归一至 0-1000 空间。"""
    sw, sh = sent_size
    out: dict[str, dict] = {}
    for lbl, item in raw_parsed.items():
        copied = dict(item)
        bn = copied.get("bbox_norm_1000")
        if isinstance(bn, (list, tuple)) and len(bn) == 4:
            try:
                vals = [float(v) for v in bn]
                if max(vals) > 1000.0 and max(vals[0], vals[2]) <= sw + 8 and max(vals[1], vals[3]) <= sh + 8:
                    copied["bbox_norm_1000"] = [
                        round(vals[0] * 1000.0 / max(sw, 1), 2),
                        round(vals[1] * 1000.0 / max(sh, 1), 2),
                        round(vals[2] * 1000.0 / max(sw, 1), 2),
                        round(vals[3] * 1000.0 / max(sh, 1), 2),
                    ]
            except (TypeError, ValueError):
                pass
        out[lbl] = copied
    return out


class VLMRescuer:
    """双后端多模态外援：支持 OpenAI 兼容 HTTP 接口与 CloudStudio 本地 Qwen2.5-VL-7B-Instruct。"""

    def __init__(
        self,
        backend: str = "openai",
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 45.0,
        max_image_side: int = 1280,
        max_new_tokens: int = 384,
        prefer_modelscope: bool | None = None,
    ):
        if backend not in ("openai", "local_hf"):
            raise ValueError(f"不支持的 VLM 后端: {backend!r}，可选 'openai' 或 'local_hf'")
        self.backend = backend
        self.base_url = (
            base_url
            if base_url is not None
            else os.getenv("NUTRILOOP_VLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or ""
        ).strip()
        self.api_key = (
            api_key
            if api_key is not None
            else os.getenv("NUTRILOOP_VLM_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        ).strip()
        self.model = (
            model
            if model is not None
            else os.getenv("NUTRILOOP_VLM_MODEL") or "Qwen/Qwen2.5-VL-7B-Instruct"
        ).strip()
        self.timeout_s = float(timeout_s)
        self.max_image_side = int(max_image_side)
        self.max_new_tokens = int(max_new_tokens)
        if prefer_modelscope is None:
            env_ms = os.getenv("NUTRILOOP_USE_MODELSCOPE", "1").strip().lower()
            self.prefer_modelscope = env_ms not in ("0", "false", "no")
        else:
            self.prefer_modelscope = bool(prefer_modelscope)

        # local_hf 惰性加载缓存（一次加载、整批复用）
        self._hf_model = None
        self._hf_processor = None
        self._resolved_model_path: str | None = None

    @classmethod
    def from_env(cls) -> "VLMRescuer | None":
        backend = (os.getenv("NUTRILOOP_VLM_BACKEND") or "openai").strip().lower()
        base_url = (os.getenv("NUTRILOOP_VLM_BASE_URL") or "").strip()
        if backend == "openai" and not base_url:
            return None
        return cls(backend=backend)

    def is_configured(self) -> bool:
        if self.backend == "openai":
            return bool(self.base_url and self.model)
        return bool(self.model)

    def _endpoint_url(self) -> str:
        u = self.base_url.rstrip("/")
        if u.endswith("/chat/completions"):
            return u
        return f"{u}/chat/completions"

    def _call_openai(self, im: Image.Image, system_prompt: str, user_prompt: str) -> str:
        from core.label_extractor import (
            _MAX_404_RETRIES,
            _WORKING_MODEL_CACHE,
            _build_404_fallback_candidates,
            _cache_base_key,
            _format_all_404_message,
            _is_model_not_found,
            _resolve_cached_model,
        )

        if not self.base_url:
            raise RuntimeError("未配置 VLM base_url（请设置 NUTRILOOP_VLM_BASE_URL 或在界面填写）")
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=92)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        endpoint = self._endpoint_url()

        def _send_once(target_model: str) -> dict:
            payload = {
                "model": target_model,
                "temperature": 0.0,
                "max_tokens": self.max_new_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            {"type": "text", "text": user_prompt},
                        ],
                    },
                ],
            }
            req = url_request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with url_request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))

        first_model = _resolve_cached_model(self.base_url, self.model, "vl")
        tried = [first_model]
        body = None
        used_model = first_model
        try:
            body = _send_once(first_model)
        except url_error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            if self.api_key:
                detail = detail.replace(self.api_key, "***")
            if not _is_model_not_found(exc.code, detail):
                raise RuntimeError(f"VLM HTTP {exc.code}: {detail}") from exc
            _WORKING_MODEL_CACHE.pop((_cache_base_key(self.base_url), "vl"), None)
            cands, _ = _build_404_fallback_candidates(self.base_url, self.api_key, first_model, "vl")
            if self.model and self.model not in tried and self.model not in cands:
                cands.insert(0, self.model)
                cands = cands[:_MAX_404_RETRIES]
            for cand in cands:
                tried.append(cand)
                try:
                    body = _send_once(cand)
                    used_model = cand
                    break
                except url_error.HTTPError as exc2:
                    d2 = exc2.read().decode("utf-8", errors="replace")[:400]
                    if self.api_key:
                        d2 = d2.replace(self.api_key, "***")
                    if _is_model_not_found(exc2.code, d2):
                        continue
                    raise RuntimeError(f"VLM HTTP {exc2.code} ({cand}): {d2}") from exc2
                except Exception as exc2:
                    err_s = str(exc2).replace(self.api_key, "***") if self.api_key else str(exc2)
                    raise RuntimeError(f"VLM 请求失败 ({cand}): {err_s}") from exc2
            if body is None:
                raise RuntimeError(_format_all_404_message("vl", tried, self.base_url)) from exc
        except Exception as exc:
            err_s = str(exc).replace(self.api_key, "***") if self.api_key else str(exc)
            raise RuntimeError(f"VLM 请求失败: {err_s}") from exc

        _WORKING_MODEL_CACHE[(_cache_base_key(self.base_url), "vl")] = used_model
        self.model = used_model

        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError("VLM 返回空的 choices")
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            parts = [p.get("text", "") for p in content if isinstance(p, dict)]
            return "\n".join(parts)
        return str(content or "")

    def _resolve_local_model_dir(self) -> str:
        if self._resolved_model_path:
            return self._resolved_model_path
        if Path(self.model).is_dir():
            self._resolved_model_path = self.model
            return self._resolved_model_path
        if self.prefer_modelscope:
            try:
                from modelscope import snapshot_download
                cache_dir = os.getenv("MODELSCOPE_CACHE") or None
                local_dir = snapshot_download(self.model, cache_dir=cache_dir)
                self._resolved_model_path = str(local_dir)
                return self._resolved_model_path
            except Exception as exc:
                print(f"[VLMRescuer] ModelScope 下载回退至 HuggingFace: {exc}", flush=True)
        self._resolved_model_path = self.model
        return self._resolved_model_path

    def _ensure_local_hf(self):
        if self._hf_model is not None and self._hf_processor is not None:
            return
        import torch
        from transformers import AutoProcessor

        model_ref = self._resolve_local_model_dir()
        dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else (torch.float16 if torch.cuda.is_available() else torch.float32)
        )
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration
            model_cls = Qwen2_5_VLForConditionalGeneration
        except ImportError:
            from transformers import AutoModelForImageTextToText as model_cls

        self._hf_model = model_cls.from_pretrained(
            model_ref,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        self._hf_model.eval()
        try:
            self._hf_processor = AutoProcessor.from_pretrained(
                model_ref,
                min_pixels=256 * 28 * 28,
                max_pixels=1280 * 28 * 28,
            )
        except TypeError:
            self._hf_processor = AutoProcessor.from_pretrained(model_ref)

    def _call_local_hf(self, im: Image.Image, system_prompt: str, user_prompt: str) -> str:
        import torch

        self._ensure_local_hf()
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": im},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
        prompt_text = self._hf_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        try:
            from qwen_vl_utils import process_vision_info
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self._hf_processor(
                text=[prompt_text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
        except Exception:
            inputs = self._hf_processor(
                text=[prompt_text],
                images=[im],
                padding=True,
                return_tensors="pt",
            )

        target_device = next(self._hf_model.parameters()).device
        inputs = {k: v.to(target_device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            generated = self._hf_model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        prompt_len = inputs["input_ids"].shape[1]
        trimmed = generated[:, prompt_len:]
        decoded = self._hf_processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return decoded[0] if decoded else ""

    def rescue(
        self,
        image_pil: Image.Image,
        *,
        basis: str = "100g",
        problem_labels: list[str] | None = None,
    ) -> dict[str, dict]:
        """调用底层 VLM，返回按行标签索引的原始结构化结果（含 text 与 bbox_norm_1000）。"""
        im = _resize_for_vlm(rgb(image_pil), max_side=self.max_image_side)
        system_prompt, user_prompt = _build_vlm_prompt(basis=basis, problem_labels=problem_labels)
        if self.backend == "openai":
            raw_text = self._call_openai(im, system_prompt, user_prompt)
        else:
            raw_text = self._call_local_hf(im, system_prompt, user_prompt)
        parsed = parse_vlm_json_response(raw_text)
        return _normalize_vlm_bbox_space(parsed, im.size)


def arbitrate_v2_and_vlm(
    v2_preds: list[dict],
    vlm_result: dict[str, dict] | None,
    *,
    basis: str = "100g",
    image_size: tuple[int, int] | None = None,
    crop_box: list[int] | tuple[int, int, int, int] | None = None,
    hard_case: dict | None = None,
    protect_thresholds: dict | None = None,
) -> tuple[list[dict], list[str], dict]:
    """严格 GB 28050 仲裁：融合 V2 原生结果与 VLM 外援结果。

    不可违背保护原则：
      - 若 V2 某行已满足 nrv_ok=True、det_conf>=0.55、rec_conf>=0.88 且无几何异常（且非重复框），
        绝对禁止覆盖该行的 text 与 bbox！
      - 对被标记为问题/缺失的行：
        仅当 VLM 文本通过 GB 28050 校验（unit_ok=True 且 abs(delta)<=1）时才采纳 VLM 文本；
        框选择原则：若 V2 原行存在、几何正常且 det_conf>=0.50，则保留 V2 精确框；
        若 V2 原行缺失、存在几何异常或 det_conf<0.50，则采纳经合法性校验的 VLM 映射框。
    """
    prot = _merge_thresholds(DEFAULT_PROTECT_THRESHOLDS, protect_thresholds)
    prot_det = prot["det_conf"]
    prot_rec = prot["rec_conf"]
    max_delta = int(prot["max_delta"])

    hard = hard_case if hard_case is not None else detect_hard_case(v2_preds, basis=basis)
    per_label = hard.get("per_label") or {}

    grouped: dict[str, list[dict]] = {lbl: [] for lbl in LABELS}
    for row in v2_preds or []:
        lbl = row.get("row_label")
        if lbl in grouped:
            grouped[lbl].append(deepcopy(row))

    vlm_map = vlm_result or {}
    final_preds: list[dict] = []
    rescued_labels: list[str] = []
    decisions: dict[str, dict] = {}

    for lbl in LABELS:
        group = grouped[lbl]
        v2_row = max(group, key=lambda r: float(r.get("det_conf") or 0.0)) if group else None
        info = per_label.get(lbl) or {}

        v2_det = info.get("det_conf")
        v2_rec = info.get("rec_conf")
        v2_nrv_ok = bool(info.get("nrv_ok"))
        v2_geom_bad = bool(info.get("geom_anomaly"))
        v2_dup = len(group) > 1

        # 严格保护：V2 已洁净命中的行永不覆盖
        is_protected = (
            v2_row is not None
            and not v2_dup
            and v2_nrv_ok
            and not v2_geom_bad
            and v2_det is not None
            and v2_det >= prot_det
            and v2_rec is not None
            and v2_rec >= prot_rec
        )
        if is_protected:
            final_preds.append(v2_row)
            decisions[lbl] = {"action": "keep_protected_v2", "reason": "v2_clean_protected"}
            continue

        # 未受保护（缺失/损坏/低置信/几何异常/重复框）-> 评估 VLM 候选
        vlm_entry = vlm_map.get(lbl)
        if not isinstance(vlm_entry, dict):
            if v2_row is not None:
                final_preds.append(v2_row)
            decisions[lbl] = {"action": "keep_v2_no_vlm", "reason": "vlm_absent"}
            continue

        vlm_text = _normalize_gb_text(lbl, str(vlm_entry.get("text") or ""))
        vlm_nrv = check_row_nrv({"text": vlm_text}, lbl, basis=basis, max_delta=max_delta)
        if not vlm_nrv["nrv_ok"]:
            if v2_row is not None:
                final_preds.append(v2_row)
            decisions[lbl] = {
                "action": "reject_vlm_nrv_fail",
                "reason": "vlm_text_failed_gb28050",
                "vlm_text": vlm_text,
                "vlm_codes": vlm_nrv["codes"],
                "vlm_delta": vlm_nrv["delta"],
            }
            continue

        # 解析并校验 VLM 边界框
        vlm_bbox: list[int] | None = None
        if image_size is not None:
            if vlm_entry.get("bbox_norm_1000") is not None:
                vlm_bbox = project_norm1000_bbox(vlm_entry.get("bbox_norm_1000"), crop_box, image_size)
            elif vlm_entry.get("bbox_px") is not None:
                cand_px = _valid_raw_bbox(vlm_entry.get("bbox_px"))
                if cand_px is not None and validate_bbox_sanity(cand_px, image_size):
                    vlm_bbox = [int(round(v)) for v in cand_px]

        v2_box_valid = (
            v2_row is not None
            and _valid_raw_bbox(v2_row.get("bbox")) is not None
            and (image_size is None or validate_bbox_sanity(v2_row.get("bbox"), image_size))
        )
        v2_nrv_codes = set(info.get("nrv_codes") or [])
        # 若 V2 识别出行名不符（如把脂肪/碳水行框成了钠行）或单位量纲不符/解析失败，
        # 属于典型「框错行」，应优先采纳 VLM 接地框而非死守错误 V2 框；
        # 相反，若仅数字错（如 P43_2 protein_row，行名和单位均正确，仅 delta 超限），则保留 V2 高精框。
        v2_wrong_row = bool(v2_nrv_codes & {"name_mismatch", "unit_mismatch", "missing_value", "missing_unit", "ambiguous"})
        need_vlm_bbox = (
            v2_row is None
            or v2_geom_bad
            or v2_wrong_row
            or v2_det is None
            or v2_det < 0.50
            or not v2_box_valid
        )

        if v2_row is None:
            if vlm_bbox is None:
                decisions[lbl] = {
                    "action": "skip_vlm_missing_bbox",
                    "reason": "missing_v2_row_and_invalid_vlm_bbox",
                    "vlm_text": vlm_text,
                }
                continue
            rescued_row = {
                "row_label": lbl,
                "bbox": vlm_bbox,
                "det_conf": 0.80,
                "text": vlm_text,
                "rec_conf": 0.92,
                "source": "vlm_rescue_full",
            }
            final_preds.append(rescued_row)
            rescued_labels.append(lbl)
            decisions[lbl] = {"action": "adopt_vlm_text_and_bbox", "reason": "rescued_missing_row"}
            continue

        adopted = deepcopy(v2_row)
        adopted["text"] = vlm_text
        adopted["rec_conf"] = max(float(v2_rec or 0.0), 0.92)
        if need_vlm_bbox and vlm_bbox is not None:
            adopted["bbox"] = vlm_bbox
            adopted["det_conf"] = max(float(v2_det or 0.0), 0.80)
            adopted["source"] = "vlm_rescue_text_and_bbox"
            decisions[lbl] = {"action": "adopt_vlm_text_and_bbox", "reason": "v2_geom_or_low_det"}
        else:
            adopted["source"] = "vlm_rescue_text_only"
            decisions[lbl] = {"action": "adopt_vlm_text_keep_v2_bbox", "reason": "v2_bbox_sane"}
        final_preds.append(adopted)
        rescued_labels.append(lbl)

    return final_preds, rescued_labels, decisions


def rescue_single_image(
    image_pil: Any,
    v2_preds: list[dict],
    basis: str = "100g",
    rescuer: VLMRescuer | None = None,
    thresholds: dict | None = None,
    *,
    force: bool = False,
) -> dict:
    """单图 VLM 级联救场统一公共入口（供 showcase / FastAPI / Multi-Agent 质检员调用）。

    Returns:
        {
            "triggered": bool,
            "reasons": list[str],
            "problem_labels": list[str],
            "predictions": list[dict],
            "rescued_labels": list[str],
            "vlm_raw": dict | None,
            "vlm_ms": float,
            "arbitration": dict,
            "error": str | None,
        }
    """
    hard = detect_hard_case(v2_preds, basis=basis, thresholds=thresholds)
    triggered = bool(hard["needs_rescue"] or force)
    if not triggered:
        return {
            "triggered": False,
            "reasons": [],
            "problem_labels": [],
            "predictions": deepcopy(list(v2_preds or [])),
            "rescued_labels": [],
            "vlm_raw": None,
            "vlm_ms": 0.0,
            "arbitration": {},
            "error": None,
        }

    active_rescuer = rescuer if rescuer is not None else VLMRescuer.from_env()
    if active_rescuer is None or not active_rescuer.is_configured():
        return {
            "triggered": True,
            "reasons": hard["reasons"],
            "problem_labels": hard["problem_labels"],
            "predictions": deepcopy(list(v2_preds or [])),
            "rescued_labels": [],
            "vlm_raw": None,
            "vlm_ms": 0.0,
            "arbitration": {},
            "error": "未配置 VLM 外援端点（请设置环境变量 NUTRILOOP_VLM_BASE_URL 或在界面填写 VLM 接口配置）",
        }

    im = rgb(image_pil)
    crop_box = compute_table_roi(v2_preds, im.size, hard_case=hard)
    crop_im = im.crop(tuple(crop_box)) if crop_box != [0, 0, im.size[0], im.size[1]] else im

    t0 = perf_counter()
    try:
        vlm_raw = active_rescuer.rescue(
            crop_im,
            basis=basis,
            problem_labels=hard["problem_labels"],
        )
        vlm_ms = round((perf_counter() - t0) * 1000.0, 2)
    except Exception as exc:
        vlm_ms = round((perf_counter() - t0) * 1000.0, 2)
        return {
            "triggered": True,
            "reasons": hard["reasons"],
            "problem_labels": hard["problem_labels"],
            "predictions": deepcopy(list(v2_preds or [])),
            "rescued_labels": [],
            "vlm_raw": None,
            "vlm_ms": vlm_ms,
            "arbitration": {},
            "error": str(exc),
        }

    merged_preds, rescued_labels, decisions = arbitrate_v2_and_vlm(
        v2_preds,
        vlm_raw,
        basis=basis,
        image_size=im.size,
        crop_box=crop_box,
        hard_case=hard,
    )
    return {
        "triggered": True,
        "reasons": hard["reasons"],
        "problem_labels": hard["problem_labels"],
        "predictions": merged_preds,
        "rescued_labels": rescued_labels,
        "vlm_raw": vlm_raw,
        "vlm_ms": vlm_ms,
        "arbitration": decisions,
        "error": None,
    }


def _percentile_ms(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    s = sorted(values)
    med = s[len(s) // 2]
    p95 = s[min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)]
    return round(med, 2), round(p95, 2)


def _compact_metrics(m: dict, median_ms: float, p95_ms: float) -> dict:
    return {
        "end_to_end": m["end_to_end"],
        "recognition": m["recognition"],
        "map_50": m["map_50"],
        "correct": m["correct"],
        "total": m["total"],
        "missed": m["missed"],
        "false_positives": m["false_positives"],
        "primary": m["primary"],
        "groups": m["groups"],
        "median_ms": median_ms,
        "p95_ms": p95_ms,
    }


def _resolve_image_path(repo_root: Path, rec: dict, img_root: Path | None) -> Path:
    rel_path = Path(rec["path"])
    if img_root is not None:
        cand = img_root / rel_path.name
        if cand.is_file():
            return cand
    return repo_root / rel_path


def evaluate_vlm_cascade(
    repo_root: Path,
    split: str,
    rescuer: VLMRescuer,
    out_json: Path,
    *,
    weights_dir: Path | None = None,
    img_root: Path | None = None,
    v2_eval_json: Path | None = None,
    device: str = "0",
    trigger_thresholds: dict | None = None,
) -> dict:
    """在 locked_test / val_fixed 上公平评测 V2_only vs V2+VLM 级联救场效果。"""
    repo_root = Path(repo_root)
    eval_thresholds = json.loads((repo_root / "registry/thresholds.json").read_text(encoding="utf-8"))

    v2_records: list[dict] = []
    v2_latencies: list[float] = []

    if v2_eval_json is not None:
        existing = json.loads(Path(v2_eval_json).read_text(encoding="utf-8"))
        v2_records = deepcopy(existing.get("records") or [])
        if not v2_records:
            raise ValueError(f"--v2-eval-json 中未包含 records: {v2_eval_json}")
        # 若已有每图时延记录则复用，否则使用全局 median_ms 占位
        default_ms = float(existing.get("median_ms") or 0.0)
        for rec in v2_records:
            v2_latencies.append(float(rec.get("v2_ms", default_ms)))
    else:
        if weights_dir is None:
            raise ValueError("未提供 --v2-eval-json 时必须提供 --weights")
        from v2.infer_v2 import V2Predictor
        gt_path = repo_root / f"data_assets/ground_truth_eval/{split}.json"
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        predictor = V2Predictor(repo_root, Path(weights_dir), device=device)
        for rec in gt:
            p = _resolve_image_path(repo_root, rec, img_root)
            im = rgb(p)
            t0 = perf_counter()
            preds = predictor.predict(im, basis=rec.get("basis") or "100g")
            dt = (perf_counter() - t0) * 1000.0
            v2_latencies.append(dt)
            ocr_gt = {}
            for row in rec["rows"]:
                txt, _ = predictor._rec_single(im.crop(row["bbox"]))
                ocr_gt[row["row_label"]] = _normalize_gb_text(row["row_label"], txt)
            v2_records.append({**rec, "predictions": preds, "ocr": ocr_gt, "v2_ms": round(dt, 2)})

    metrics_v2 = evaluate(v2_records, eval_thresholds)
    before_ok_by_img: dict[str, int] = {}
    for d in metrics_v2["details"]:
        iid = d["image_id"]
        before_ok_by_img[iid] = before_ok_by_img.get(iid, 0) + (0 if d["errors"] else 1)

    cascade_records: list[dict] = []
    total_latencies: list[float] = []
    vlm_triggered_latencies: list[float] = []
    rescue_log: list[dict] = []
    triggered_images = 0
    rescued_images = 0
    rescued_rows = 0
    vlm_errors = 0

    for rec, v2_ms in zip(v2_records, v2_latencies):
        p = _resolve_image_path(repo_root, rec, img_root)
        im = rgb(p)
        res = rescue_single_image(
            im,
            rec.get("predictions") or [],
            basis=rec.get("basis") or "100g",
            rescuer=rescuer,
            thresholds=trigger_thresholds,
        )
        if res["triggered"]:
            triggered_images += 1
            if res["vlm_ms"] > 0:
                vlm_triggered_latencies.append(res["vlm_ms"])
        if res["rescued_labels"]:
            rescued_images += 1
            rescued_rows += len(res["rescued_labels"])
        if res["error"]:
            vlm_errors += 1

        total_ms = v2_ms + float(res["vlm_ms"])
        total_latencies.append(total_ms)
        cascade_records.append({**rec, "predictions": res["predictions"]})
        rescue_log.append({
            "image_id": rec["image_id"],
            "product_id": rec.get("product_id", ""),
            "condition": rec.get("condition", ""),
            "triggered": res["triggered"],
            "reasons": res["reasons"],
            "problem_labels": res["problem_labels"],
            "rescued_labels": res["rescued_labels"],
            "v2_ms": round(v2_ms, 2),
            "vlm_ms": res["vlm_ms"],
            "total_ms": round(total_ms, 2),
            "before_correct": before_ok_by_img.get(rec["image_id"], 0),
            "after_correct": None,  # filled after evaluate
            "arbitration": res["arbitration"],
            "error": res["error"],
        })

    metrics_cascade = evaluate(cascade_records, eval_thresholds)
    after_ok_by_img: dict[str, int] = {}
    for d in metrics_cascade["details"]:
        iid = d["image_id"]
        after_ok_by_img[iid] = after_ok_by_img.get(iid, 0) + (0 if d["errors"] else 1)
    for item in rescue_log:
        item["after_correct"] = after_ok_by_img.get(item["image_id"], 0)

    v2_med, v2_p95 = _percentile_ms(v2_latencies)
    tot_med, tot_p95 = _percentile_ms(total_latencies)
    vlm_med, vlm_p95 = _percentile_ms(vlm_triggered_latencies)

    n_imgs = len(v2_records)
    v2_pct = float(metrics_v2["end_to_end"]["percent"] or 0.0)
    cas_pct = float(metrics_cascade["end_to_end"]["percent"] or 0.0)

    trigger_rate = round(triggered_images / n_imgs, 4) if n_imgs else 0.0
    trigger_rate_pct = round(100.0 * triggered_images / n_imgs, 2) if n_imgs else 0.0

    report = {
        "version": "V2_plus_VLM_cascade",
        "split": split,
        "images": n_imgs,
        "backend": rescuer.backend,
        "model": rescuer.model,
        "triggered_count": triggered_images,
        "trigger_rate": trigger_rate,
        "trigger_rate_pct": trigger_rate_pct,
        "v2_only": _compact_metrics(metrics_v2, v2_med, v2_p95),
        "v2_plus_vlm": _compact_metrics(metrics_cascade, tot_med, tot_p95),
        "delta": {
            "end_to_end_pp": round(cas_pct - v2_pct, 2),
            "correct_rows": int(metrics_cascade["correct"] - metrics_v2["correct"]),
            "map_50_delta": round(
                float((metrics_cascade["map_50"] or 0.0) - (metrics_v2["map_50"] or 0.0)), 4
            ),
        },
        "cascade_stats": {
            "triggered_images": triggered_images,
            "total_images": n_imgs,
            "trigger_rate": trigger_rate,
            "trigger_rate_pct": trigger_rate_pct,
            "rescued_images": rescued_images,
            "rescued_rows": rescued_rows,
            "vlm_errors": vlm_errors,
        },
        "latency_breakdown": {
            "v2_median_ms": v2_med,
            "v2_p95_ms": v2_p95,
            "vlm_triggered_median_ms": vlm_med,
            "vlm_triggered_p95_ms": vlm_p95,
            "total_median_ms": tot_med,
            "total_p95_ms": tot_p95,
        },
        "rescue_log": rescue_log,
        "metrics_v2_only": metrics_v2,
        "metrics_v2_plus_vlm": metrics_cascade,
        "records": cascade_records,
    }
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n============= V2 + VLM CASCADE ({split}) =============")
    print(f"Backend/Model: {rescuer.backend} / {rescuer.model}")
    print(f"V2 only:       {metrics_v2['end_to_end']['display']} | mAP@0.5={metrics_v2['map_50']:.4f} | errors={metrics_v2['primary']}")
    print(f"V2 + VLM:      {metrics_cascade['end_to_end']['display']} | mAP@0.5={metrics_cascade['map_50']:.4f} | errors={metrics_cascade['primary']}")
    print(f"Delta:         {report['delta']['end_to_end_pp']:+.2f} pp ({report['delta']['correct_rows']:+d} rows)")
    print(f"Triggered:     {triggered_images}/{n_imgs} ({report['cascade_stats']['trigger_rate_pct']}%) | rescued_rows={rescued_rows}")
    print(f"Latency:       V2 med={v2_med:.1f}ms | Total med={tot_med:.1f}ms, P95={tot_p95:.1f}ms | VLM med={vlm_med:.1f}ms")
    print("======================================================\n", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--split", choices=["val_fixed", "locked_test"], default="locked_test")
    parser.add_argument("--img-root", type=Path, default=None)
    parser.add_argument("--backend", choices=["local_hf", "openai"], default="local_hf")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--device", default="0")
    parser.add_argument("--v2-eval-json", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rescuer = VLMRescuer(
        backend=args.backend,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
    )
    evaluate_vlm_cascade(
        repo_root=args.repo,
        split=args.split,
        rescuer=rescuer,
        out_json=args.out,
        weights_dir=args.weights,
        img_root=args.img_root,
        v2_eval_json=args.v2_eval_json,
        device=args.device,
    )


if __name__ == "__main__":
    main()
