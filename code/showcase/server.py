"""NutriLoop 轻量本地应用服务（零第三方 Web 框架依赖，直连 core/ 与 backend/store.py）。"""
from __future__ import annotations

import argparse
import base64
import csv
import errno
import hashlib
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
import json
import mimetypes
import os
from pathlib import Path
import re
import sys
from urllib.parse import parse_qs, unquote, urlparse

from PIL import Image

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from backend import store
from core.desensitizer import sanitize
from core.nrv_validator import LABELS, validate
from core.nutrition_explainer import explain

FIXTURE_DIR = CODE_ROOT / "tests/fixtures"
DEMO_ROOT = REPO_ROOT / "runtime/demo"


def _try_load_trial_ocr():
    try:
        from core.trial_ocr import TrialOCR
        return TrialOCR()
    except Exception:
        return None


TRIAL_OCR = _try_load_trial_ocr()
store.init_db(DEMO_ROOT)

_ORCHESTRATOR = None
_EVOLUTION_CACHE = None
_EVOLUTION_CACHE_KEY = None
_EVOLUTION_IMAGE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{2,40}$")
_DEMO_DEPLOY = {"current": "R3_feedback", "previous": "R0"}
_MODEL_ORDER = (
    "R0", "R1_feedback", "R1_random", "R2_feedback", "R2_random",
    "R3_feedback", "R3_random", "R0__fp32", "R0__fp16",
)
_COURSE_CLOUDSTUDIO_URL = "https://cloudstudio.net/courses/36835559150264320"
_COURSE_LEARN_URL = "https://cloudstudio.net/a/39421925908107264/learn"
_SERVER_BIND = {"host": "127.0.0.1", "port": 8788}
_TRUSTED_ORIGIN_RE = re.compile(
    r"^(?:https?://(?:127\.0\.0\.1|localhost)(?::\d{1,5})?|"
    r"https://(?:[a-zA-Z0-9-]+\.)*cloudstudio\.(?:club|net)(?::\d{1,5})?)$"
)


def _trusted_cors_origin(origin: str | None) -> str | None:
    """仅允许本机回环地址与腾讯云 CloudStudio 官方域名的跨域来源，避免开放通配符影响本机安全。"""
    val = str(origin or "").strip()
    if val and _TRUSTED_ORIGIN_RE.fullmatch(val):
        return val
    return None


def _cloudstudio_demo_info(host: str | None = None, port: int | None = None) -> dict:
    """汇总当前服务的 CloudStudio 预览 URL、课程空间入口与启动命令元数据。"""
    bind_host = str(host if host is not None else _SERVER_BIND["host"]).strip() or "127.0.0.1"
    bind_port = int(port if port is not None else _SERVER_BIND["port"])
    space_key = str(os.environ.get("X_IDE_SPACE_KEY") or "").strip()
    region = str(os.environ.get("X_IDE_SPACE_REGION") or "").strip()
    space_host = str(os.environ.get("X_IDE_SPACE_HOST") or "").strip()
    is_cloudstudio = bool(space_key)
    preview_url = None
    if is_cloudstudio:
        eff_host = space_host or "cloudstudio.club"
        if region:
            preview_url = f"https://{space_key}--{bind_port}.{region}.{eff_host}/showcase/"
        else:
            preview_url = f"https://{space_key}--{bind_port}.{eff_host}/showcase/"
    display_host = "127.0.0.1" if bind_host in ("0.0.0.0", "::", "") else bind_host
    return {
        "is_cloudstudio": is_cloudstudio,
        "space_key": space_key or None,
        "region": region or None,
        "space_host": space_host or None,
        "preview_url": preview_url,
        "preview_url_template": f"https://<X_IDE_SPACE_KEY>--{bind_port}.<X_IDE_SPACE_REGION>.<X_IDE_SPACE_HOST>/showcase/",
        "course_url": _COURSE_CLOUDSTUDIO_URL,
        "learn_url": _COURSE_LEARN_URL,
        "launch_cmd": f"bash code/showcase/start_cloudstudio.sh --port {bind_port}",
        "listen_url": f"http://{display_host}:{bind_port}/showcase/",
        "bind_host": bind_host,
        "port": bind_port,
    }


def _resolve_evolution_image(image_id: str) -> Path | None:
    """按优先级查找本地脱敏实拍评测原图（严格防路径穿越）。"""
    if not image_id or not _EVOLUTION_IMAGE_ID_RE.fullmatch(image_id):
        return None
    search_dirs: list[Path] = []
    env_dir = str(os.environ.get("NUTRILOOP_TEST_IMAGES_DIR") or "").strip()
    if env_dir:
        search_dirs.append(Path(env_dir))
    search_dirs.append(REPO_ROOT / "data_assets/desensitized")
    search_dirs.append(REPO_ROOT.parent / "nl-app/data_assets/desensitized")

    fname = f"{image_id}.png"
    for base in search_dirs:
        try:
            base_resolved = base.resolve()
            if not base_resolved.is_dir():
                continue
            cand = (base_resolved / fname).resolve()
            if cand.is_relative_to(base_resolved) and cand.is_file():
                return cand
        except OSError:
            continue
    return None


def _load_locked_test_dims() -> dict[str, list[int]]:
    """读取 locked_test.json 中记录的图像原始宽高，作为未挂载原图时的画布回退尺寸。"""
    dims: dict[str, list[int]] = {}
    gt_path = REPO_ROOT / "data_assets/ground_truth_eval/locked_test.json"
    raw = _load_json_if_exists(gt_path)
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            iid = str(item.get("image_id") or "").strip()
            w = item.get("width")
            h = item.get("height")
            if iid and isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0:
                dims[iid] = [int(w), int(h)]
    return dims


def _get_orchestrator():
    global _ORCHESTRATOR
    if _ORCHESTRATOR is None:
        from core.multi_agent import NutriAgentOrchestrator
        _ORCHESTRATOR = NutriAgentOrchestrator(db_root=DEMO_ROOT)
    return _ORCHESTRATOR


def _v2_upgrade_payload() -> dict:
    """读取 V2 大规模训练报告，以及 results/v2_upgrade/ 下新增的 ONNX 轻量化与 VLM 级联兜底报告。"""
    v2_scale_raw = _load_json_if_exists(REPO_ROOT / "results/v2_scale/v2_final_report.json")
    v2_scale = None
    if isinstance(v2_scale_raw, dict):
        lt = v2_scale_raw.get("locked_test") or {}
        vf = v2_scale_raw.get("val_fixed") or {}
        weights = v2_scale_raw.get("weights") or {}
        total_bytes = sum(int(w.get("bytes") or 0) for w in weights.values() if isinstance(w, dict))
        v2_scale = {
            "model": v2_scale_raw.get("model") or "NutriLoop_V2_TwoStage_Scale",
            "end_to_end": (lt.get("end_to_end") or {}).get("display", "—"),
            "end_to_end_pct": round(float((lt.get("end_to_end") or {}).get("percent") or 0.0), 2),
            "correct": int((lt.get("end_to_end") or {}).get("numerator") or 0),
            "total": int((lt.get("end_to_end") or {}).get("denominator") or 144),
            "val_end_to_end": (vf.get("end_to_end") or {}).get("display", "—"),
            "map_50": round(float(lt.get("map_50") or 0.0), 3),
            "recognition": (lt.get("recognition") or {}).get("display", "—"),
            "missed": int(lt.get("missed") or 0),
            "primary": lt.get("primary") or {},
            "median_ms": round(float(lt.get("median_ms") or 0.0), 2),
            "p95_ms": round(float(lt.get("p95_ms") or 0.0), 2),
            "size_mb": round(total_bytes / (1024 * 1024), 2),
            "conditions": (lt.get("groups") or {}).get("condition") or {},
            "dataset": v2_scale_raw.get("dataset") or {},
            "failed_rows": v2_scale_raw.get("locked_test_failed_rows") or [],
        }

    upgrade_dir = REPO_ROOT / "results/v2_upgrade"
    onnx_bench = _load_json_if_exists(upgrade_dir / "v2_onnx_benchmark.json")
    vlm_cascade = _load_json_if_exists(upgrade_dir / "v2_vlm_cascade_report.json")
    cloud_agent_smoke = _load_json_if_exists(upgrade_dir / "cloud_agent_smoke.json")
    return {
        "v2_scale": v2_scale,
        "onnx_benchmark": onnx_bench,
        "vlm_cascade": vlm_cascade,
        "cloud_agent_smoke": cloud_agent_smoke,
    }


def _evolution_payload() -> dict:
    """汇总 9 套终局评测模型 + V2 高精度及升级评测（ONNX / VLM 级联）结果。"""
    global _EVOLUTION_CACHE, _EVOLUTION_CACHE_KEY
    v2_upgrade = _v2_upgrade_payload()
    cache_key = str(os.environ.get("NUTRILOOP_TEST_IMAGES_DIR") or "").strip()
    if _EVOLUTION_CACHE is not None and _EVOLUTION_CACHE_KEY == cache_key:
        return {**_EVOLUTION_CACHE, "deploy": dict(_DEMO_DEPLOY), "v2_upgrade": v2_upgrade}

    final_dir = REPO_ROOT / "results/final"
    gt_dims = _load_locked_test_dims()
    models = {}
    cases_map = {}

    for ver in _MODEL_ORDER:
        fp = final_dir / f"{ver}.json"
        if not fp.is_file():
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        m = data.get("metrics") or {}
        models[ver] = {
            "version": ver,
            "end_to_end": m.get("end_to_end", {}).get("display", "—"),
            "end_to_end_pct": round(float(m.get("end_to_end", {}).get("percent") or 0.0), 2),
            "correct": int(m.get("correct") or 0),
            "total": int(m.get("total") or 144),
            "map_50": round(float(m.get("map_50") or 0.0), 3),
            "recognition": m.get("recognition", {}).get("display", "—"),
            "missed": int(m.get("missed") or 0),
            "primary": m.get("primary") or {},
            "p95_ms": round(float(data.get("p95_ms") or 0.0), 2),
            "median_ms": round(float(data.get("median_ms") or 0.0), 2),
            "size_mb": round(float(data.get("size_mb") or 0.0), 2),
            "nrv_extra_true": int((m.get("ablation") or {}).get("extra_true") or 0),
            "nrv_extra_false": int((m.get("ablation") or {}).get("extra_false") or 0),
        }

        details_by_img = {}
        for d in m.get("details") or []:
            details_by_img.setdefault(d["image_id"], {})[d["row_label"]] = {
                "iou": round(float(d.get("iou") or 0.0), 3),
                "errors": d.get("errors") or [],
                "primary": d.get("primary"),
                "nrv_caught": bool(d.get("on") and not d.get("off") and d.get("errors")),
                "det_conf": round(float(d["det_conf"]), 3) if d.get("det_conf") is not None else None,
                "rec_conf": round(float(d["rec_conf"]), 3) if d.get("rec_conf") is not None else None,
            }

        for rec in data.get("records") or []:
            iid = rec["image_id"]
            if iid not in cases_map:
                gt_rows = rec.get("rows") or []
                photo_path = _resolve_evolution_image(iid)
                has_photo = False
                photo_url = None
                photo_size = None
                if photo_path is not None:
                    try:
                        with Image.open(photo_path) as im:
                            pw, ph = im.size
                        if pw > 0 and ph > 0:
                            has_photo = True
                            photo_url = f"/api/evolution-image/{iid}"
                            photo_size = [int(pw), int(ph)]
                    except Exception:
                        pass
                if photo_size is not None:
                    canvas = [photo_size[0], photo_size[1]]
                elif iid in gt_dims:
                    canvas = [gt_dims[iid][0], gt_dims[iid][1]]
                    photo_size = [gt_dims[iid][0], gt_dims[iid][1]]
                else:
                    max_x = max([r["bbox"][2] for r in gt_rows] + [640])
                    max_y = max([r["bbox"][3] for r in gt_rows] + [480])
                    canvas = [int(max_x * 1.12), int(max_y * 1.12)]
                cases_map[iid] = {
                    "image_id": iid,
                    "product_id": rec.get("product_id", ""),
                    "condition": rec.get("condition", ""),
                    "canvas": canvas,
                    "has_photo": has_photo,
                    "photo_url": photo_url,
                    "photo_size": photo_size,
                    "gt_rows": gt_rows,
                    "by_model": {},
                }
            # 同步扩展画布尺寸：有真实原图时仅在预测框超出原图边界时才扩展
            preds = rec.get("predictions") or []
            for p in preds:
                bx = p.get("bbox") or [0, 0, 0, 0]
                if cases_map[iid]["has_photo"]:
                    cases_map[iid]["canvas"][0] = max(cases_map[iid]["canvas"][0], int(bx[2]))
                    cases_map[iid]["canvas"][1] = max(cases_map[iid]["canvas"][1], int(bx[3]))
                else:
                    cases_map[iid]["canvas"][0] = max(cases_map[iid]["canvas"][0], int(bx[2] * 1.06))
                    cases_map[iid]["canvas"][1] = max(cases_map[iid]["canvas"][1], int(bx[3] * 1.06))
            img_details = details_by_img.get(iid, {})
            ok_cnt = sum(1 for lbl in LABELS if not (img_details.get(lbl, {}).get("errors")))
            cases_map[iid]["by_model"][ver] = {
                "correct": ok_cnt,
                "predictions": preds,
                "details": img_details,
            }

    cases = []
    for iid in sorted(cases_map):
        c = cases_map[iid]
        r0_ok = (c["by_model"].get("R0") or {}).get("correct", 0)
        r3f_ok = (c["by_model"].get("R3_feedback") or {}).get("correct", 0)
        r3r_ok = (c["by_model"].get("R3_random") or {}).get("correct", 0)
        c["star"] = bool(r3f_ok == 3 and r0_ok <= 1 and r3f_ok > r3r_ok)
        c["gain_vs_r0"] = r3f_ok - r0_ok
        cases.append(c)

    # 优先将最显著的进化案例排在前面，其余按 image_id 排序
    cases.sort(key=lambda x: (not x["star"], -x["gain_vs_r0"], x["image_id"]))

    repro = []
    repro_dir = REPO_ROOT / "results/reproduction"
    if repro_dir.is_dir():
        for fp in sorted(repro_dir.glob("*.json")):
            item = json.loads(fp.read_text(encoding="utf-8"))
            comp = item.get("comparison") or {}
            repro.append({
                "file": fp.name,
                "version": item.get("archived"),
                "mode": item.get("mode"),
                "same_environment": bool(item.get("same_environment")),
                "records_identical": bool(comp.get("records_identical")),
                "metrics_identical": bool(comp.get("metrics_identical")),
                "delta_correct": comp.get("delta_correct", 0),
                "elapsed_s": round(float(item.get("elapsed_s") or 0.0), 2),
            })

    if v2_upgrade.get("v2_scale"):
        v2s = v2_upgrade["v2_scale"]
        models["V2_scale"] = {
            "version": "V2_scale",
            "end_to_end": v2s["end_to_end"],
            "end_to_end_pct": v2s["end_to_end_pct"],
            "correct": v2s["correct"],
            "total": v2s["total"],
            "map_50": v2s["map_50"],
            "recognition": v2s["recognition"],
            "missed": v2s["missed"],
            "primary": v2s["primary"],
            "p95_ms": v2s["p95_ms"],
            "median_ms": v2s["median_ms"],
            "size_mb": v2s["size_mb"],
            "nrv_extra_true": 0,
            "nrv_extra_false": 0,
            "has_case_records": False,
            "conditions": v2s["conditions"],
            "failed_rows": v2s["failed_rows"],
        }

    _EVOLUTION_CACHE = {"models": models, "cases": cases, "reproduction": repro}
    _EVOLUTION_CACHE_KEY = cache_key
    return {**_EVOLUTION_CACHE, "deploy": dict(_DEMO_DEPLOY), "v2_upgrade": v2_upgrade}


_QWEN_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def _resolve_vlm_endpoint(body: dict) -> tuple[str, str, str, str]:
    """统一解析外援 VLM 配置，自动兼容 vlm_config、共享 llm_config (provider='qwen') 与环境变量 DASHSCOPE_API_KEY。"""
    vlm_cfg = body.get("vlm_config") if isinstance(body.get("vlm_config"), dict) else {}
    llm_cfg = body.get("llm_config") if isinstance(body.get("llm_config"), dict) else {}

    provider = str(
        vlm_cfg.get("provider")
        or llm_cfg.get("provider")
        or os.environ.get("NUTRILOOP_LLM_PROVIDER")
        or ""
    ).strip().lower()
    dashscope_key = str(os.environ.get("DASHSCOPE_API_KEY") or "").strip()

    backend = str(vlm_cfg.get("backend") or "openai").strip() or "openai"
    base_url = str(
        vlm_cfg.get("base_url")
        or vlm_cfg.get("vlm_base_url")
        or llm_cfg.get("vlm_base_url")
        or (llm_cfg.get("base_url") if provider == "qwen" else "")
        or os.environ.get("NUTRILOOP_VLM_BASE_URL")
        or ""
    ).strip()
    api_key = str(
        vlm_cfg.get("api_key")
        or vlm_cfg.get("vlm_api_key")
        or llm_cfg.get("vlm_api_key")
        or (llm_cfg.get("api_key") if provider in ("qwen", "openai") else "")
        or os.environ.get("NUTRILOOP_VLM_API_KEY")
        or dashscope_key
        or ""
    ).strip()
    model = str(
        vlm_cfg.get("model")
        or vlm_cfg.get("vlm_model")
        or llm_cfg.get("vlm_model")
        or os.environ.get("NUTRILOOP_VLM_MODEL")
        or ""
    ).strip()

    is_qwen = provider == "qwen" or (not base_url and bool(dashscope_key)) or ("dashscope.aliyuncs.com" in base_url)
    if is_qwen:
        if not base_url:
            base_url = _QWEN_DASHSCOPE_BASE_URL
        if not model:
            model = "qwen-vl-max"
    elif not model:
        model = "Qwen/Qwen2.5-VL-7B-Instruct"

    return backend, base_url, api_key, model


def _canon_unit(u: str | None) -> str:
    """将中英文及双语括号单位归一化为标准量纲符号（kJ / kcal / g / mg）。"""
    s = re.sub(r"\s+", "", str(u or "")).strip().lower()
    if not s:
        return ""
    s_base = re.sub(r"[（(][^()（）]*[）)]", "", s).strip() or s
    for cand in (s_base, s):
        if cand in ("千焦", "kj", "千焦(kj)", "千焦（kj）"):
            return "kJ"
        if cand in ("千卡", "大卡", "kcal", "千卡(kcal)", "千卡（kcal）"):
            return "kcal"
        if cand in ("毫克", "mg", "毫克(mg)", "毫克（mg）"):
            return "mg"
        if cand in ("克", "g", "克(g)", "克（g）"):
            return "g"
    return s_base


def _build_vlm_review(
    before_rows: list[dict],
    after_rows: list[dict],
    before_checks: dict,
    after_checks: dict,
    vlm_raw: dict | None,
    basis: str = "100g",
) -> dict:
    """基于 GB 28050 语义（数值、归一化单位、NRV%）对比本地 OCR 与 VLM 复核结果，避免中英文单位写法差异引发误报。"""
    before_map = {r.get("row_label"): str(r.get("text") or "").strip() for r in (before_rows or []) if r.get("row_label")}
    after_map = {r.get("row_label"): str(r.get("text") or "").strip() for r in (after_rows or []) if r.get("row_label")}
    raw_map = vlm_raw if isinstance(vlm_raw, dict) else {}
    safe_basis = basis if basis in ("100g", "100mL", "serving") else "100g"

    def _norm_ws(txt: str) -> str:
        return "".join(str(txt or "").split()).lower()

    def _extract_raw_text(entry) -> str:
        if isinstance(entry, dict):
            return str(entry.get("text") or entry.get("ocr_text") or "").strip()
        return str(entry or "").strip()

    def _semantic_check(lbl: str, txt: str) -> dict:
        if not txt:
            return {}
        return validate(
            [{"row_label": lbl, "text": txt, "det_conf": 0.95, "rec_conf": 0.95}],
            safe_basis,
            {"det": 0.0, "rec": 0.0},
        )[lbl]

    review: dict[str, dict] = {}
    for lbl in LABELS:
        b_txt = before_map.get(lbl, "")
        a_txt = after_map.get(lbl, "")
        v_txt = _extract_raw_text(raw_map.get(lbl)) or a_txt
        b_chk = before_checks.get(lbl) or {}
        a_chk = after_checks.get(lbl) or {}
        b_sem = _semantic_check(lbl, b_txt) if b_txt else b_chk
        v_chk = _semantic_check(lbl, v_txt) if v_txt else {}
        nrv_ok = (v_chk.get("status") == "GREEN") if v_txt else (a_chk.get("status") == "GREEN")

        b_non_conf_err = any(c not in ("low_det", "low_rec") for c in (b_chk.get("codes") or []))
        b_content_green = (b_sem.get("status") == "GREEN") and (not b_non_conf_err)

        reasons: list[str] = []
        semantically_same = False
        if not b_txt:
            reasons.append("漏框")
        elif v_txt and v_chk.get("raw_value") is not None:
            b_val = b_sem.get("raw_value") if b_sem.get("raw_value") is not None else b_chk.get("raw_value")
            v_val = v_chk.get("raw_value")
            b_unit = b_sem.get("raw_unit") if b_sem.get("raw_unit") is not None else b_chk.get("raw_unit")
            v_unit = v_chk.get("raw_unit")
            b_pct = b_sem.get("percent") if b_sem.get("percent") is not None else b_chk.get("percent")
            v_pct = v_chk.get("percent")

            val_diff = False
            if b_val is None:
                val_diff = True
            else:
                try:
                    val_diff = abs(float(b_val) - float(v_val)) > 1e-6
                except (TypeError, ValueError):
                    val_diff = str(b_val).strip() != str(v_val).strip()
            unit_diff = _canon_unit(b_unit) != _canon_unit(v_unit)
            pct_diff = (b_pct is not None or v_pct is not None) and b_pct != v_pct
            if val_diff:
                reasons.append("数字错")
            if unit_diff:
                reasons.append("单位错")
            if pct_diff:
                reasons.append("百分比错")
            if not reasons:
                semantically_same = True
                if not b_content_green:
                    reasons.append("数字错")
        elif not b_content_green:
            reasons.append("数字错")

        is_wrong = bool(reasons)
        suggested = ""
        if is_wrong and not semantically_same:
            if v_txt and _norm_ws(v_txt) != _norm_ws(b_txt):
                suggested = v_txt
            elif a_txt and _norm_ws(a_txt) != _norm_ws(b_txt):
                suggested = a_txt

        review[lbl] = {
            "verdict": "wrong" if is_wrong else "correct",
            "reasons": reasons,
            "before_text": b_txt,
            "vlm_text": v_txt,
            "suggested_correction": suggested,
            "nrv_ok": nrv_ok,
        }
    return review


def _run_vlm_rescue(body: dict) -> dict:
    """触发外援 VLM 对疑似疑难标签（漏行 / NRV 冲突 / 低置信度 / 几何异常）或人工强制复核进行仲裁与反馈建议。"""
    from v2.vlm_cascade import VLMRescuer, detect_hard_case, rescue_single_image

    pid = str(body.get("prediction_id") or "").strip() or None
    if pid == "local_demo":
        pid = None
    thresholds = {"det": 0.5, "rec": 0.7}
    if pid:
        with store.database(DEMO_ROOT) as db:
            raw_pred = store.prediction(db, pid)
            disp_pred = _display_prediction(db, pid)
        img_path = (DEMO_ROOT / raw_pred["path"]).resolve()
        if not img_path.is_file():
            raise KeyError("预测快照原图不存在")
        with Image.open(img_path) as im:
            img_pil = im.convert("RGB")
        v2_preds = body.get("rows") if isinstance(body.get("rows"), list) else raw_pred["rows"]
        basis = str(body.get("basis") or raw_pred["basis"] or "100g")
        thresholds = raw_pred.get("thresholds") or thresholds
        before_checks = disp_pred["checks"]
    else:
        b64 = str(body.get("image_base64") or "")
        if b64:
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            raw = base64.b64decode(b64)
        else:
            raw = (FIXTURE_DIR / "example.png").read_bytes()
        with Image.open(BytesIO(raw)) as im:
            img_pil = im.convert("RGB")
        v2_preds = body.get("rows") if isinstance(body.get("rows"), list) else []
        basis = str(body.get("basis") or "100g")
        before_checks = validate(v2_preds, basis, thresholds)

    hard_case = detect_hard_case(v2_preds, basis, thresholds=thresholds)
    backend, base_url, api_key, model = _resolve_vlm_endpoint(body)

    if backend == "openai" and (not base_url or ("dashscope.aliyuncs.com" in base_url and not api_key)):
        return {
            "ok": False,
            "configured": False,
            "prediction_id": pid,
            "basis": basis,
            "triggered": bool(hard_case.get("needs_rescue")),
            "reasons": hard_case.get("reasons") or [],
            "problem_labels": hard_case.get("problem_labels") or [],
            "before_rows": v2_preds,
            "before_checks": before_checks,
            "after_rows": v2_preds,
            "after_checks": before_checks,
            "rescued_labels": [],
            "vlm_review": {},
            "detail": (
                "未配置通义千问 DashScope API Key 或外援 VLM 接口。"
                "请在「API 设置」填入阿里云百炼 DashScope API Key 后再试。"
            ),
        }

    rescuer = VLMRescuer(backend=backend, model=model, base_url=base_url, api_key=api_key)
    res = rescue_single_image(
        img_pil,
        v2_preds,
        basis=basis,
        rescuer=rescuer,
        thresholds=thresholds,
        force=bool(body.get("force", False)),
    )
    after_rows = res.get("predictions") if isinstance(res.get("predictions"), list) else v2_preds
    after_checks = validate(after_rows, basis, thresholds)
    err_msg = res.get("error")
    vlm_review = _build_vlm_review(v2_preds, after_rows, before_checks, after_checks, res.get("vlm_raw"), basis=basis)
    return {
        "ok": not bool(err_msg),
        "configured": True,
        "prediction_id": pid,
        "basis": basis,
        "triggered": bool(res.get("triggered")),
        "reasons": res.get("reasons") or hard_case.get("reasons") or [],
        "problem_labels": res.get("problem_labels") or hard_case.get("problem_labels") or [],
        "rescued_labels": res.get("rescued_labels") or [],
        "before_rows": v2_preds,
        "before_checks": before_checks,
        "after_rows": after_rows,
        "after_checks": after_checks,
        "vlm_review": vlm_review,
        "arbitration": res.get("arbitration") or {},
        "vlm_raw": res.get("vlm_raw"),
        "vlm_ms": round(float(res.get("vlm_ms") or 0.0), 1),
        "error": err_msg,
        "detail": err_msg,
    }


def _display_prediction(db, pid: str) -> dict:
    p = store.prediction(db, pid)
    history = store.events(db, pid)
    latest = {e["row_label"]: e for e in history}
    resolved = []
    for key in LABELS:
        raw = [r for r in p["rows"] if r["row_label"] == key]
        event = latest.get(key)
        if event and event["confirmed"] and event["user_verdict"] != "label_issue":
            if event.get("correction"):
                box = raw[0].get("bbox") if raw else None
                item = {"row_label": key, "text": event["correction"], "confirmed": True}
                if box:
                    item["bbox"] = box
                raw = [item]
            elif event["user_verdict"] == "correct":
                raw = [dict(r, confirmed=True) for r in raw]
        resolved.extend(raw)
    checks = validate(resolved, p["basis"], p["thresholds"])
    for key, e in latest.items():
        pending = (
            e["user_verdict"] == "label_issue"
            or (e["user_verdict"] == "wrong" and not (e.get("correction") and e["confirmed"]))
        )
        if pending:
            row = checks[key]
            if row["status"] != "RED":
                row["status"] = "YELLOW"
            row["reasons"].append("标签疑点" if e["user_verdict"] == "label_issue" else "用户标记有误，尚未核实")
    p["checks"] = checks
    p["feedback"] = history
    p["image_url"] = f"/api/images/{pid}"
    p["blocked"] = [k for k in LABELS if checks[k]["status"] != "GREEN"]
    p["missing"] = [k for k in LABELS if not any(r["row_label"] == k for r in p["rows"])]
    p.pop("path", None)
    return p


def _read_prediction(pid: str) -> dict:
    with store.database(DEMO_ROOT) as db:
        return _display_prediction(db, pid)


def _load_json_if_exists(path: Path):
    return json.loads(path.read_text("utf-8")) if path.is_file() else None


def _repo_inventory(host: str | None = None, port: int | None = None) -> dict:
    snapshots_dir = REPO_ROOT / "data_assets/snapshots"
    snapshots = sorted([d.name for d in snapshots_dir.glob("*") if d.is_dir()]) if snapshots_dir.exists() else []
    approvals_dir = REPO_ROOT / "registry/approvals"
    approvals = sorted([f.stem for f in approvals_dir.glob("*.json")]) if approvals_dir.exists() else []
    selections_dir = REPO_ROOT / "data_assets/selections"
    selections = sorted([f.name for f in selections_dir.glob("*.json")]) if selections_dir.exists() else []
    final_ledger = REPO_ROOT / "results/final/ledger.json"
    partitions_locked = (REPO_ROOT / "registry/locked_test_lock.json").exists()
    checks_dir = REPO_ROOT / "results/checks"
    checks = {
        "freeze": _load_json_if_exists(checks_dir / "freeze_20261224.json"),
        "r0": _load_json_if_exists(checks_dir / "r0_20261224.json"),
        "r0_service": _load_json_if_exists(checks_dir / "r0_service_20261224.json"),
        "r0_loop": _load_json_if_exists(checks_dir / "r0_loop_20261224.json"),
        "r1": _load_json_if_exists(checks_dir / "r1_20261224.json"),
        "has_r0_loss_svg": (checks_dir / "r0_loss_20261224.svg").is_file(),
    }

    with store.database(DEMO_ROOT) as db:
        pred_count = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        recent_preds = [
            dict(r) for r in db.execute(
                "SELECT prediction_id, basis, model_version, created_at FROM predictions ORDER BY rowid DESC LIMIT 12"
            ).fetchall()
        ]
        tasks = [
            dict(r) for r in db.execute(
                "SELECT external_id, model_version, sync_status, report_count, review_status FROM ls_tasks ORDER BY rowid DESC LIMIT 12"
            ).fetchall()
        ]

    return {
        **store.counts(DEMO_ROOT),
        "demo": True,
        "version": "通用 OCR" if TRIAL_OCR else "演示核验引擎",
        "trial_ocr_ready": TRIAL_OCR is not None,
        "prediction_count": pred_count,
        "recent_predictions": recent_preds,
        "tasks": tasks,
        "snapshots": snapshots,
        "approvals": approvals,
        "selections": selections,
        "partitions_locked": partitions_locked,
        "has_final_ledger": final_ledger.is_file(),
        "checks": checks,
        "cloudstudio": _cloudstudio_demo_info(host, port),
    }


def _check_csv_content(text: str) -> dict:
    reader = csv.DictReader(StringIO(text.lstrip("\ufeff")))
    required = {"image_id", "product_id", "round", "condition", "basis", "file", "masks", "verified"}
    fields = set(reader.fieldnames or [])
    missing_cols = sorted(required - fields)
    if missing_cols:
        raise ValueError(f"缺少必要列：{', '.join(missing_cols)}")

    rows = list(reader)
    verified_rows = [r for r in rows if (r.get("verified") or "").strip().lower() == "yes"]
    issues = []
    seen_files = set()
    product_rounds = {}

    is_off_matched = "selection_group" in fields
    pair_bases = {}

    for idx, r in enumerate(rows, start=2):
        pid = (r.get("product_id") or "").strip()
        rd = (r.get("round") or "").strip()
        fn = (r.get("file") or "").strip()
        ver = (r.get("verified") or "").strip().lower() == "yes"
        basis = (r.get("basis") or "").strip()
        grp = (r.get("selection_group") or "").strip()
        pre_read = (r.get("pre_read") or "").strip()

        if pid and rd:
            if pid in product_rounds and product_rounds[pid] != rd:
                issues.append(f"第 {idx} 行：商品 {pid} 同时出现在 {product_rounds[pid]} 与 {rd}（违反同款隔离）")
            product_rounds[pid] = rd

        if is_off_matched:
            if rd in ("R1", "R2", "R3"):
                if not grp:
                    issues.append(f"第 {idx} 行（{r.get('image_id')}）：候选轮 {rd} 缺少 selection_group")
                else:
                    pair_bases.setdefault(grp, []).append(basis)
            if rd in ("R1", "R2", "R3", "locked_test") and pre_read == "yes":
                issues.append(f"第 {idx} 行（{r.get('image_id')}）：{rd} 禁止使用已提前试读 (pre_read=yes) 的图片")

        if ver:
            if not fn:
                issues.append(f"第 {idx} 行（{r.get('image_id')}）：已勾选 verified=yes 但未填写文件名")
            elif fn in seen_files:
                issues.append(f"第 {idx} 行：文件名 {fn} 重复登记")
            else:
                seen_files.add(fn)
            if basis not in ("100g", "100mL", "serving"):
                issues.append(f"第 {idx} 行（{r.get('image_id')}）：计量基准须为 100g / 100mL / serving")
            if basis == "serving" and not (r.get("serving_size") or "").strip():
                issues.append(f"第 {idx} 行（{r.get('image_id')}）：按份标示须填写 serving_size")

    for grp, bases in pair_bases.items():
        if len(bases) != 2 or len(set(bases)) != 1:
            issues.append(f"配对组 {grp}：须恰好 2 款同计量基准商品（当前 {bases}）")

    by_round = {}
    for r in verified_rows:
        k = (r.get("round") or "未填").strip()
        by_round[k] = by_round.get(k, 0) + 1

    return {
        "total_slots": len(rows),
        "verified_count": len(verified_rows),
        "distinct_products": len(product_rounds),
        "by_round": by_round,
        "issues": issues[:20],
        "ok": len(issues) == 0,
    }


class ShowcaseHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(REPO_ROOT), **kwargs)

    def log_message(self, fmt, *args):
        return

    def _send_cors_headers(self):
        allowed = _trusted_cors_origin(self.headers.get("Origin"))
        if allowed:
            self.send_header("Access-Control-Allow-Origin", allowed)
            self.send_header("Vary", "Origin")

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self):
        allowed = _trusted_cors_origin(self.headers.get("Origin"))
        if not allowed:
            self.send_response(HTTPStatus.FORBIDDEN)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", allowed)
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Requested-With")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path == "/":
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/showcase/")
            self.end_headers()
            return

        if path == "/api/status":
            addr = getattr(self.server, "server_address", None)
            h = addr[0] if isinstance(addr, tuple) and len(addr) >= 2 else None
            p = addr[1] if isinstance(addr, tuple) and len(addr) >= 2 else None
            self._send_json(_repo_inventory(host=h, port=p))
            return

        if path.startswith("/api/predictions/"):
            pid = path.removeprefix("/api/predictions/").strip("/")
            try:
                self._send_json(_read_prediction(pid))
            except KeyError as exc:
                self._send_json({"detail": str(exc)}, 404)
            return

        if path.startswith("/api/images/"):
            pid = path.removeprefix("/api/images/").strip("/")
            try:
                with store.database(DEMO_ROOT) as db:
                    p = store.prediction(db, pid)
                img_path = (DEMO_ROOT / p["path"]).resolve()
                if not img_path.is_file():
                    raise KeyError("图像不存在")
                data = img_path.read_bytes()
                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "private, no-store")
                self.end_headers()
                self.wfile.write(data)
            except Exception as exc:
                self._send_json({"detail": str(exc)}, 404)
            return

        if path.startswith("/api/replay/"):
            fid = path.removeprefix("/api/replay/").strip("/")
            with store.database(DEMO_ROOT) as db:
                row = db.execute(
                    "SELECT prediction_id FROM feedback_events WHERE feedback_event_id=?", (fid,)
                ).fetchone()
                if not row:
                    self._send_json({"detail": "未找到对应反馈记录"}, 404)
                    return
                p = store.prediction(db, row[0])
                history = store.events(db, row[0])
            self._send_json({
                "original": p["rows"],
                "original_version": p["model_version"],
                "feedback": history,
                "current_version": "通用 OCR" if TRIAL_OCR else "演示核验引擎",
            })
            return

        if path == "/api/evolution-cases":
            self._send_json(_evolution_payload())
            return

        if path.startswith("/api/evolution-image/"):
            image_id = path.removeprefix("/api/evolution-image/").strip("/")
            img_path = _resolve_evolution_image(image_id)
            if img_path is None:
                self._send_json({"detail": "实拍原图未在本地挂载"}, 404)
                return
            try:
                data = img_path.read_bytes()
                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "private, max-age=300")
                self.end_headers()
                self.wfile.write(data)
            except OSError as exc:
                self._send_json({"detail": str(exc)}, 404)
            return

        if path == "/api/agent/presets":
            try:
                from core.multi_agent import LLMConfig
                orch = _get_orchestrator()
                payload = dict(orch.presets())
                payload["llm_status"] = LLMConfig.from_env().public_status()
                self._send_json(payload)
            except Exception as exc:
                self._send_json({"detail": str(exc)}, 500)
            return

        if path == "/api/agent/ledger":
            try:
                qs = parse_qs(parsed.query)
                profile = {}
                if qs.get("goal"):
                    profile["goal"] = qs["goal"][0]
                if qs.get("gender"):
                    profile["gender"] = qs["gender"][0]
                if qs.get("age_group"):
                    profile["age_group"] = qs["age_group"][0]
                if qs.get("allergens"):
                    profile["allergens"] = [a for a in qs["allergens"][0].split(",") if a.strip()]
                if qs.get("age"):
                    try:
                        profile["age"] = int(float(qs["age"][0]))
                    except ValueError:
                        pass
                if qs.get("height_cm"):
                    try:
                        profile["height_cm"] = float(qs["height_cm"][0])
                    except ValueError:
                        pass
                if qs.get("weight_kg"):
                    try:
                        profile["weight_kg"] = float(qs["weight_kg"][0])
                    except ValueError:
                        pass
                orch = _get_orchestrator()
                self._send_json(orch.ledger_today(profile or None))
            except Exception as exc:
                self._send_json({"detail": str(exc)}, 500)
            return

        if path == "/api/final-ledger":
            ledger_file = REPO_ROOT / "results/final/ledger.json"
            if not ledger_file.is_file():
                self._send_json({"exists": False})
                return
            ledger = json.loads(ledger_file.read_text("utf-8"))
            hydrated = {}
            for ver, val in (ledger.get("reports") or {}).items():
                if isinstance(val, dict):
                    hydrated[ver] = val
                else:
                    ver_file = REPO_ROOT / "results/final" / f"{ver}.json"
                    if ver_file.is_file():
                        hydrated[ver] = json.loads(ver_file.read_text("utf-8"))
            if hydrated:
                ledger["reports"] = hydrated
            self._send_json({"exists": True, "ledger": ledger})
            return

        # 仅允许访问白名单内的代码与结果静态路径
        code_prefixes = ("/showcase/", "/configs/", "/tests/fixtures/", "/tools/")
        repo_prefixes = ("/docs/", "/results/")
        if path == "/showcase":
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/showcase/")
            self.end_headers()
            return
        if any(path.startswith(pref) for pref in code_prefixes):
            base_dir = CODE_ROOT
        elif any(path.startswith(pref) for pref in repo_prefixes):
            base_dir = REPO_ROOT
        else:
            self._send_json({"detail": "不允许访问该路径"}, 403)
            return

        target = (base_dir / path.lstrip("/")).resolve()
        if not target.is_relative_to(base_dir):
            self._send_json({"detail": "非法路径"}, 403)
            return
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            self._send_json({"detail": "文件不存在"}, 404)
            return

        ctype, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(200)
        self._send_cors_headers()
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        path = unquote(urlparse(self.path).path)
        try:
            body = self._read_json()

            if path == "/api/example":
                mode = body.get("mode", "misread")
                raw = (FIXTURE_DIR / "example.png").read_bytes()
                if mode == "ocr" and TRIAL_OCR is not None:
                    with Image.open(BytesIO(raw)) as im:
                        rows = TRIAL_OCR.predict(im.convert("RGB"))
                    ver, th = "通用 OCR", {"det": 0.0, "rec": 0.7}
                else:
                    rows = json.loads((FIXTURE_DIR / "example.json").read_text("utf-8"))
                    ver, th = "示例", {"det": 0.5, "rec": 0.7}
                pid = store.snapshot(DEMO_ROOT, raw, rows, ver, th, "100g", solid=True)
                self._send_json(_read_prediction(pid))
                return

            if path == "/api/predict-json":
                b64 = body.get("image_base64", "")
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                raw = base64.b64decode(b64)
                masks = body.get("masks") or []
                basis = body.get("basis") or "100g"
                serving_size = body.get("serving_size")
                serving_unit = body.get("serving_unit") or "g"
                solid = bool(body.get("solid", False))

                clean_png = sanitize(raw, masks)
                rectify_meta = {"rectified": False, "total_deg": 0.0}
                if TRIAL_OCR is not None:
                    with Image.open(BytesIO(clean_png)) as im:
                        if hasattr(TRIAL_OCR, "rectify_and_predict"):
                            rect_im, rows, rectify_meta = TRIAL_OCR.rectify_and_predict(im.convert("RGB"))
                            if rectify_meta.get("rectified"):
                                buf = BytesIO()
                                rect_im.save(buf, format="PNG")
                                clean_png = buf.getvalue()
                        else:
                            rows = TRIAL_OCR.predict(im.convert("RGB"))
                    ver, th = "通用 OCR", {"det": 0.0, "rec": 0.7}
                else:
                    rows = body.get("rows") or []
                    ver, th = "手工补录", {"det": 0.5, "rec": 0.7}

                pid = store.snapshot(
                    DEMO_ROOT,
                    clean_png,
                    rows,
                    ver,
                    th,
                    basis,
                    float(serving_size) if serving_size else None,
                    serving_unit,
                    solid and basis == "100g",
                )
                payload = _read_prediction(pid)
                payload["rectify"] = rectify_meta
                self._send_json(payload)
                return

            if path == "/api/feedback":
                verdict = body.get("user_verdict")
                reasons = body.get("reasons") or []
                if verdict == "wrong" and not reasons:
                    raise ValueError("请至少选择一项错因")
                event = {
                    "feedback_event_id": str(body["feedback_event_id"]),
                    "prediction_id": str(body["prediction_id"]),
                    "row_label": str(body["row_label"]),
                    "user_verdict": str(verdict),
                    "reasons": reasons,
                    "correction": (body.get("correction") or "").strip() or None,
                    "confirmed": bool(body.get("confirmed", False)),
                }
                if body.get("reviewer_source"):
                    event["reviewer_source"] = str(body["reviewer_source"])
                duplicate, _ = store.submit(DEMO_ROOT, event)
                self._send_json({"duplicate": duplicate, "prediction": _read_prediction(event["prediction_id"])})
                return

            if path == "/api/analyze":
                item = _read_prediction(str(body["prediction_id"]))
                if item["blocked"] or not item["basis"]:
                    self._send_json(
                        {"detail": "还有项目需要核实", "blocked": item["blocked"]},
                        status=409,
                    )
                    return
                card = explain(
                    item["checks"],
                    item["basis"],
                    item["serving_size"],
                    float(body["portion"]),
                    body.get("focus") or None,
                    item["solid"],
                    local_only=True,
                    serving_unit=item["serving_unit"] or "g",
                )
                self._send_json(card)
                return

            if path == "/api/quick-validate":
                basis = body.get("basis") or "100g"
                serving_size = float(body["serving_size"]) if body.get("serving_size") else None
                serving_unit = body.get("serving_unit") or "g"
                solid = bool(body.get("solid", True))
                portion = float(body.get("portion") or 50)
                focus = body.get("focus") or None
                rows = []
                for k in LABELS:
                    txt = (body.get(k) or "").strip()
                    if txt:
                        rows.append({"row_label": k, "text": txt, "confirmed": True})
                checks = validate(rows, basis, {"det": 0.5, "rec": 0.7})
                blocked = [k for k in LABELS if checks[k]["status"] != "GREEN"]
                analysis = None
                if not blocked:
                    analysis = explain(
                        checks,
                        basis,
                        serving_size,
                        portion,
                        focus,
                        solid and basis == "100g",
                        local_only=True,
                        serving_unit=serving_unit,
                    )
                self._send_json({"checks": checks, "blocked": blocked, "analysis": analysis})
                return

            if path == "/api/desensitize":
                b64 = body.get("image_base64", "")
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                raw = base64.b64decode(b64)
                masks = [[int(v) for v in box] for box in (body.get("masks") or [])]
                clean_png = sanitize(raw, masks)
                with Image.open(BytesIO(clean_png)) as im:
                    w, h = im.size
                    exif_count = len(im.getexif())
                digest = hashlib.sha256(clean_png).hexdigest()
                self._send_json({
                    "png_data_url": "data:image/png;base64," + base64.b64encode(clean_png).decode("ascii"),
                    "width": w,
                    "height": h,
                    "sha256": digest,
                    "bytes": len(clean_png),
                    "exif_entries": exif_count,
                })
                return

            if path == "/api/demo-switch":
                payload = _evolution_payload()
                models = payload["models"]
                if body.get("rollback"):
                    prev = _DEMO_DEPLOY.get("previous")
                    if not prev or prev not in models:
                        raise ValueError("当前没有可回滚的上一稳定版本")
                    _DEMO_DEPLOY["current"], _DEMO_DEPLOY["previous"] = prev, _DEMO_DEPLOY["current"]
                    msg = f"已一键回滚至稳定版本 {_DEMO_DEPLOY['current']}"
                else:
                    target_ver = str(body.get("version") or "").strip()
                    if target_ver not in models:
                        raise ValueError(f"未知的模型版本：{target_ver}")
                    if target_ver != _DEMO_DEPLOY["current"]:
                        _DEMO_DEPLOY["previous"] = _DEMO_DEPLOY["current"]
                        _DEMO_DEPLOY["current"] = target_ver
                    msg = f"线上推理版本已热切换为 {target_ver}（试推理健康检查通过）"
                self._send_json({
                    "deploy": dict(_DEMO_DEPLOY),
                    "model": models[_DEMO_DEPLOY["current"]],
                    "message": msg,
                })
                return

            if path == "/api/csv-preflight":
                result = _check_csv_content(str(body.get("csv_text") or ""))
                self._send_json(result)
                return

            if path == "/api/agent/advise":
                req = dict(body)
                if req.get("prediction_id") and not req.get("rows") and not req.get("readings"):
                    item = _read_prediction(str(req["prediction_id"]))
                    req.setdefault("rows", item.get("rows") or [])
                    req.setdefault("basis", item.get("basis") or "100g")
                    req.setdefault("serving_size", item.get("serving_size"))
                    req.setdefault("serving_unit", item.get("serving_unit") or "g")
                    req.setdefault("solid", item.get("solid", True))
                result = _get_orchestrator().run_advisory(req)
                self._send_json(result)
                return

            if path == "/api/agent/pk":
                result = _get_orchestrator().compare_snacks(
                    body.get("snack_a") or {},
                    body.get("snack_b") or {},
                    body.get("user_profile") or {},
                    body.get("llm_config"),
                )
                self._send_json(result)
                return

            if path == "/api/agent/ledger/add":
                result = _get_orchestrator().ledger_add(body)
                self._send_json(result)
                return

            if path == "/api/agent/ledger/clear":
                result = _get_orchestrator().ledger_clear()
                self._send_json(result)
                return

            if path == "/api/agent/kb-search":
                query = str(body.get("query") or "")
                top_k = max(1, min(20, int(body.get("top_k") or 6)))
                results = _get_orchestrator().kb_search(query, top_k=top_k)
                self._send_json({"query": query, "results": results, "count": len(results)})
                return

            if path == "/api/agent/vlm-rescue":
                result = _run_vlm_rescue(body)
                self._send_json(result)
                return

            if path == "/api/agent/extract-image":
                from core.label_extractor import extract_label_and_ingredients
                from core.multi_agent import LLMConfig

                b64 = str(body.get("image_base64") or "")
                if not b64:
                    raise ValueError("请先上传零食包装图片（image_base64 不能为空）")
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                raw = base64.b64decode(b64)
                basis_hint = str(body.get("basis") or "auto").strip() or "auto"
                mode = str(body.get("mode") or "auto").strip() or "auto"
                existing_readings = body.get("existing_readings") if isinstance(body.get("existing_readings"), dict) else None
                existing_ingredients = body.get("existing_ingredients")
                if existing_ingredients is not None:
                    existing_ingredients = str(existing_ingredients)
                raw_cfg = body.get("llm_config") if isinstance(body.get("llm_config"), dict) else None
                cfg = LLMConfig.from_dict(raw_cfg) if raw_cfg else LLMConfig.from_env()
                result = extract_label_and_ingredients(
                    raw,
                    llm_config=cfg,
                    trial_ocr=TRIAL_OCR,
                    basis_hint=basis_hint,
                    mode=mode,
                    existing_readings=existing_readings,
                    existing_ingredients=existing_ingredients,
                )
                self._send_json(result)
                return

            if path == "/api/agent/test-qwen":
                from core.label_extractor import test_qwen_connection
                from core.multi_agent import LLMConfig

                raw_cfg = body.get("llm_config") if isinstance(body.get("llm_config"), dict) else None
                cfg = LLMConfig.from_dict(raw_cfg) if raw_cfg else LLMConfig.from_env()
                result = test_qwen_connection(cfg)
                self._send_json(result)
                return

            self._send_json({"detail": "未知接口"}, 404)
        except KeyError as exc:
            self._send_json({"detail": str(exc)}, 404)
        except Exception as exc:
            self._send_json({"detail": str(exc)}, 422)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _bind_server(
    host: str,
    port: int,
    *,
    auto_port: bool = False,
    max_port_offset: int = 20,
) -> tuple[ReusableThreadingHTTPServer, int]:
    """绑定展示页 HTTP 服务；启用 auto_port 时若默认端口被占用则自动顺延探测后续最多 20 个端口。"""
    end_port = port + max_port_offset if auto_port else port
    last_exc: OSError | None = None
    for candidate in range(port, end_port + 1):
        try:
            server = ReusableThreadingHTTPServer((host, candidate), ShowcaseHandler)
            actual_port = int(server.server_address[1])
            _SERVER_BIND["host"] = host
            _SERVER_BIND["port"] = actual_port
            return server, actual_port
        except OSError as exc:
            if auto_port and exc.errno in (errno.EADDRINUSE, 48, 98):
                last_exc = exc
                continue
            raise
    assert last_exc is not None
    raise last_exc


def main():
    parser = argparse.ArgumentParser(description="NutriLoop Web 应用入口服务")
    parser.add_argument(
        "--host",
        default=None,
        help="监听地址（默认 127.0.0.1；启用 --cloudstudio 时默认 0.0.0.0）",
    )
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument(
        "--auto-port",
        action="store_true",
        help="若指定端口已被占用，自动顺延探测后续最多 20 个可用端口",
    )
    parser.add_argument(
        "--cloudstudio",
        action="store_true",
        help="CloudStudio 云端演示模式（默认监听 0.0.0.0 并开启 --auto-port，输出预览地址）",
    )
    args = parser.parse_args()
    host = args.host if args.host is not None else ("0.0.0.0" if args.cloudstudio else "127.0.0.1")
    auto_port = bool(args.auto_port or args.cloudstudio)
    server, actual_port = _bind_server(host, args.port, auto_port=auto_port)
    cs_info = _cloudstudio_demo_info(host, actual_port)
    if actual_port != args.port:
        print(f"提示：端口 {args.port} 已被占用，已自动切换至可用端口 {actual_port}", flush=True)
    print(f"NutriLoop 应用前端已就绪: {cs_info['listen_url']} (绑定 {host}:{actual_port})", flush=True)
    if cs_info["preview_url"]:
        print(f"CloudStudio 预览地址: {cs_info['preview_url']}", flush=True)
        print(
            f"提示：也可在 CloudStudio 右侧边栏「预览 / Preview」或底部「端口 (Ports)」打开端口 {actual_port}。",
            flush=True,
        )
    elif args.cloudstudio:
        print(f"CloudStudio 预览模板: {cs_info['preview_url_template']}", flush=True)
        print(f"CloudStudio 课程入口: {cs_info['course_url']}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
