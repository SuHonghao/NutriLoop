"""NutriLoop 轻量本地应用服务（零第三方 Web 框架依赖，直连 core/ 与 backend/store.py）。"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
import json
import mimetypes
from pathlib import Path
import sys
from urllib.parse import unquote, urlparse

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


def _repo_inventory() -> dict:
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

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path == "/":
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/showcase/")
            self.end_headers()
            return

        if path == "/api/status":
            self._send_json(_repo_inventory())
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
                if TRIAL_OCR is not None:
                    with Image.open(BytesIO(clean_png)) as im:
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
                self._send_json(_read_prediction(pid))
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

            if path == "/api/csv-preflight":
                result = _check_csv_content(str(body.get("csv_text") or ""))
                self._send_json(result)
                return

            self._send_json({"detail": "未知接口"}, 404)
        except KeyError as exc:
            self._send_json({"detail": str(exc)}, 404)
        except Exception as exc:
            self._send_json({"detail": str(exc)}, 422)


def main():
    parser = argparse.ArgumentParser(description="NutriLoop Web 应用入口服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8788)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), ShowcaseHandler)
    print(f"NutriLoop 应用前端已就绪: http://{args.host}:{args.port}/showcase/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
