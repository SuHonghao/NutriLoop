"""FastAPI 单进程服务。预测历史不可变，用户修正另存事件。"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, Body, Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.concurrency import run_in_threadpool
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from backend import store
from backend.runtime import LABELS, Loaded, Runtime, lossless_onnx
from core.desensitizer import sanitize, MAX_BYTES
from core.nrv_validator import validate
from core.nutrition_explainer import explain
from scripts.ls_api_client import LSClient

CODE = Path(__file__).resolve().parents[1]
REPO = CODE.parent
FIXTURE = CODE / "tests/fixtures"
DEMO = "示例"
ERRORS = Literal["漏框","框错行","数字错","单位错","百分比错","标签疑点"]

class Feedback(BaseModel):
    model_config=ConfigDict(extra="forbid",str_strip_whitespace=True)
    feedback_event_id: str = Field(min_length=1,max_length=100,pattern=r"^[a-zA-Z0-9_-]+$")
    prediction_id: str
    row_label: Literal["energy_row","protein_row","sodium_row"]
    user_verdict: Literal["correct","wrong","label_issue"]
    reasons: list[ERRORS] = Field(default_factory=list,max_length=6)
    correction: str | None = Field(default=None,max_length=120)
    confirmed: bool = False

class Analyze(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    prediction_id:str
    portion:float=Field(gt=0,le=100000)
    focus:Literal["能量","蛋白质","钠"] | None = None

class Switch(BaseModel):
    version:str

def display(db,pid):
    """合成某次预测的前端展示视图：叠加用户已核实的修正事件并重新执行三行 NRV 校验，但不改写原始快照。"""
    p=store.prediction(db,pid)
    history=store.events(db,pid)
    latest={e["row_label"]:e for e in history}
    resolved=[]
    for key in LABELS:
        raw=[r for r in p["rows"] if r["row_label"]==key]
        event=latest.get(key)
        if event and event["confirmed"] and event["user_verdict"]!="label_issue":
            if event["correction"]:
                raw=[{"row_label":key,"text":event["correction"],"confirmed":True}]
            elif event["user_verdict"]=="correct":
                raw=[dict(r,confirmed=True) for r in raw]
        resolved.extend(raw)
    checks=validate(resolved,p["basis"],p["thresholds"])
    for key,e in latest.items():
        pending=(e["user_verdict"]=="label_issue" or
                 (e["user_verdict"]=="wrong" and not (e["correction"] and e["confirmed"])))
        if pending:
            row=checks[key]
            if row["status"]!="RED":
                row["status"]="YELLOW"
            row["reasons"].append("标签疑点" if e["user_verdict"]=="label_issue" else "用户标记有误，尚未核实")
    p["checks"],p["feedback"]=checks,history
    p["image_url"]="/api/images/"+pid
    p["blocked"]=[k for k in LABELS if checks[k]["status"]!="GREEN"]
    p["missing"]=[k for k in LABELS if not any(r["row_label"]==k for r in p["rows"])]
    p.pop("path")
    return p

def is_trained(root,sha):
    """检查指定图片摘要是否已进入任一已登记模型的训练快照，供反馈回放页标注训练状态。"""
    index=root/"registry/model_registry.json"
    if index.exists():
        for r in json.loads(index.read_text()).values():
            manifest=root/"data_assets/snapshots"/r["dataset_version"]/"manifest.json"
            if manifest.exists() and any(i["image_sha256"]==sha for i in json.loads(manifest.read_text())["images"]):
                return True
    return False

def image_file(root,p):
    path=root/p["path"]
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=p["image_sha256"]:
        raise ValueError("快照图缺失或已变动")
    return path

def create_app(root=None, *, demo=False, trial_ocr=False, connect_ls=False, runtime=None, client=None, cloud=None):
    """构建 FastAPI 在线识别与反馈回流应用，挂载预测、反馈幂等去重、营养解读、历史回放及模型切换/回滚接口。"""
    root=Path(root or REPO).resolve()
    store.init_db(root)
    runtime=runtime or Runtime(root)
    if trial_ocr:
        if not demo or runtime.current:
            raise ValueError("试读 OCR 只可用于独立演示库")
        from core.trial_ocr import TrialOCR
        runtime.current=Loaded("通用 OCR", TrialOCR(), {"det":0.0, "rec":0.7})
    if client is None and (not demo or connect_ls):
        client=LSClient.from_env()
    base=os.environ.get("NUTRILOOP_PUBLIC_URL","http://127.0.0.1:8080")
    sync=store.Synchronizer(root,client,base)
    app=FastAPI(title="NutriLoop",version="3.0")
    app.state.sync=sync
    app.state.runtime=runtime

    def admin(x_admin_key: str = Header("")):
        key=os.environ.get("NUTRILOOP_ADMIN_KEY","")
        if not key or not hmac.compare_digest(key.encode(),x_admin_key.encode()):
            raise HTTPException(403,"需配置并填写管理员密钥")

    @app.exception_handler(ValueError)
    async def bad_input(req,exc):
        return JSONResponse({"detail":str(exc)},status_code=422)

    @app.exception_handler(KeyError)
    async def missing(req,exc):
        return JSONResponse({"detail":str(exc)},status_code=404)

    @app.get("/")
    def index():
        return FileResponse(CODE/"frontend/web/index.html",headers={"Cache-Control":"no-cache"})

    app.mount("/static",StaticFiles(directory=CODE/"frontend/web"),name="static")

    @app.get("/collection")
    def collection():
        return FileResponse(CODE/"tools/采集助手.html",media_type="text/html")

    @app.get("/api/status")
    def status():
        live=runtime.current
        return {**store.counts(root),"version":live.version if live else None,"demo":demo,
                "ls_connected":client is not None,"admin":bool(os.environ.get("NUTRILOOP_ADMIN_KEY"))}

    @app.get("/api/images/{pid}")
    def image(pid:str):
        with store.database(root) as db:
            p=store.prediction(db,pid)
        return FileResponse(image_file(root,p),media_type="image/png",headers={"Cache-Control":"private, no-store"})

    def read(pid):
        with store.database(root) as db:
            return display(db,pid)

    @app.post("/api/example/read")
    def example_read():
        if not demo or not trial_ocr:
            raise HTTPException(404,"请先在演示库启用通用试读")
        return predict((FIXTURE/"example.png").read_bytes(),"[]","100g",None,"g",True)

    @app.get("/api/predictions/{pid}")
    def fetch(pid:str):
        return read(pid)

    @app.post("/api/example")
    def example():
        if not demo:
            raise HTTPException(404,"正式模式不使用示例")
        rows=json.loads((FIXTURE/"example.json").read_text())
        pid=store.snapshot(root,(FIXTURE/"example.png").read_bytes(),rows,DEMO,{"det":.5,"rec":.7},
                           "100g",solid=True)
        return read(pid)

    def predict(raw,masks,basis,serving_size,serving_unit,solid):
        if basis not in ("100g","100mL","serving"):
            raise ValueError("请确认表头，多含量列无法自动解读")
        if basis=="serving" and (not serving_size or not (0<serving_size<=100000)
                                  or serving_unit not in ("g","mL")):
            raise ValueError("请填写每份的质量或体积与单位")
        regions=json.loads(masks)
        out=sanitize(raw,regions)
        digest=hashlib.sha256(out).hexdigest()
        image_id=None
        if (root/"registry/locked_test_lock.json").exists():
            from scripts.ingest_and_split import load_partitions
            frozen={r["image_sha256"]:r for r in load_partitions(root)}
            original=frozen.get(hashlib.sha256(raw).hexdigest())
            encoded=frozen.get(digest)
            if any(r and r["split"]!="R0_train" for r in (original,encoded)):
                raise ValueError("评测与候选图片不能走日常上传通道，请使用对应的独立流程")
            # Different PNG encoders can produce different bytes for the same RGB image.
            # Only reuse an exact frozen upload after checking its decoded pixels.
            if original and not regions and out!=raw:
                with Image.open(BytesIO(raw)) as src, Image.open(BytesIO(out)) as dst:
                    if (src.format!="PNG" or src.mode!="RGB" or src.info or src.getexif()
                            or src.size!=dst.size or src.tobytes()!=dst.tobytes()):
                        raise ValueError("归正图像素或元数据与冻结图不符")
                out=raw
                encoded=original
            if encoded:
                image_id=encoded["image_id"]
        live=runtime.current
        if not live and not demo:
            raise HTTPException(503,"尚无已批准的在线模型，请先完成 R0")
        with Image.open(BytesIO(out)) as img:
            rows=live.predict(img.convert("RGB")) if live else []
        pid=store.snapshot(root,out,rows,live.version if live else "手工录入",
            live.thresholds if live else {"det":.5,"rec":.7},basis,serving_size,serving_unit,
            solid and basis=="100g",image_id)
        return read(pid)

    @app.post("/api/predict")
    async def upload(file:UploadFile=File(...),masks:str=Form("[]"),basis:str=Form(...),
                     serving_size:float|None=Form(None),serving_unit:str=Form("g"),solid:bool=Form(False)):
        raw=await file.read(MAX_BYTES+1)
        return await run_in_threadpool(predict,raw,masks,basis,serving_size,serving_unit,solid)

    @app.post("/api/feedback")
    def feedback(event:Feedback,bg:BackgroundTasks):
        body=event.model_dump()
        if event.user_verdict=="wrong" and not event.reasons:
            raise ValueError("请先标记错因")
        if event.user_verdict=="correct" and (event.correction or event.reasons or not event.confirmed):
            raise ValueError("请核实原图，修改数据时应选择有误")
        duplicate,ext=store.submit(root,body)
        if ext:
            bg.add_task(sync.sync,ext)
        return {"duplicate":duplicate,"prediction":read(event.prediction_id)}

    @app.post("/api/analyze")
    def analyze(req:Analyze):
        item=read(req.prediction_id)
        if item["blocked"] or not item["basis"]:
            return JSONResponse({"detail":"还有项目需要核实","blocked":item["blocked"],
                                 "basis_missing":not item["basis"]},status_code=409)
        card=explain(item["checks"],item["basis"],item["serving_size"],req.portion,req.focus,
                     item["solid"],cloud,local_only=demo and cloud is None,serving_unit=item["serving_unit"] or "g")
        with store.database(root,True) as db:
            db.execute("INSERT INTO analysis_timings VALUES(?,?,?,?,?)",
                (store.now(),card["source"],card.get("elapsed_ms"),card.get("cloud_ms"),card.get("reason")))
        return card

    @app.get("/api/replay/{feedback_id}")
    def replay(feedback_id:str):
        with store.database(root) as db:
            e=db.execute("SELECT prediction_id FROM feedback_events WHERE feedback_event_id=?",(feedback_id,)).fetchone()
            if not e:
                raise HTTPException(404,"反馈不存在")
            p=store.prediction(db,e[0])
            history=store.events(db,e[0])
        live=runtime.current
        with Image.open(image_file(root,p)) as img:
            current=live.predict(img.convert("RGB")) if live else None
        return {"original":p["rows"],"original_version":p["model_version"],"feedback":history,
                "current":current,"current_version":live.version if live else None,
                "trained":is_trained(root,p["image_sha256"])}

    @app.post("/api/queue/retry",dependencies=[Depends(admin)])
    def retry(bg:BackgroundTasks):
        if not client:
            raise HTTPException(503,"未连接 Label Studio")
        bg.add_task(sync.retry)
        return store.counts(root)

    @app.get("/api/models")
    def models():
        approved={x.stem for x in (root/"registry/approvals").glob("*.json")}
        reg_file=root/"registry/model_registry.json"
        if reg_file.is_file():
            for v in json.loads(reg_file.read_text()):
                if lossless_onnx(root,v):
                    approved.add(v)
        return {"versions":sorted(approved)}

    def change(version=None,rollback=False):
        try:
            return runtime.switch(version,rollback)
        except Exception as exc:
            raise HTTPException(409,f"切换未生效，保留原服务。{type(exc).__name__}") from exc

    @app.post("/api/models/switch",dependencies=[Depends(admin)])
    def switch(req:Switch):
        return change(req.version)

    @app.post("/api/models/rollback",dependencies=[Depends(admin)])
    def rollback():
        return change(rollback=True)

    _agent_orch = {"instance": None}

    def get_orchestrator():
        if _agent_orch["instance"] is None:
            from core.multi_agent import NutriAgentOrchestrator
            _agent_orch["instance"] = NutriAgentOrchestrator(db_root=root)
        return _agent_orch["instance"]

    @app.get("/api/agent/presets")
    def agent_presets():
        from core.multi_agent import LLMConfig
        data = dict(get_orchestrator().presets())
        data["llm_status"] = LLMConfig.from_env().public_status()
        return data

    @app.post("/api/agent/advise")
    def agent_advise(payload: dict[str, Any] = Body(default_factory=dict)):
        req = dict(payload)
        if req.get("prediction_id") and not req.get("rows") and not req.get("readings"):
            item = read(str(req["prediction_id"]))
            req.setdefault("rows", item.get("rows") or [])
            req.setdefault("basis", item.get("basis") or "100g")
            req.setdefault("serving_size", item.get("serving_size"))
            req.setdefault("serving_unit", item.get("serving_unit") or "g")
            req.setdefault("solid", item.get("solid", True))
        return get_orchestrator().run_advisory(req)

    @app.post("/api/agent/pk")
    def agent_pk(payload: dict[str, Any] = Body(default_factory=dict)):
        return get_orchestrator().compare_snacks(
            payload.get("snack_a") or {},
            payload.get("snack_b") or {},
            payload.get("user_profile") or {},
            payload.get("llm_config"),
        )

    @app.get("/api/agent/ledger")
    def agent_ledger(
        goal: str | None = None,
        gender: str | None = None,
        age: int | None = None,
        height_cm: float | None = None,
        weight_kg: float | None = None,
        age_group: str | None = None,
        allergens: str | None = None,
    ):
        profile: dict[str, Any] = {}
        if goal:
            profile["goal"] = goal
        if gender:
            profile["gender"] = gender
        if age is not None:
            profile["age"] = age
        if height_cm is not None:
            profile["height_cm"] = height_cm
        if weight_kg is not None:
            profile["weight_kg"] = weight_kg
        if age_group:
            profile["age_group"] = age_group
        if allergens:
            profile["allergens"] = [a.strip() for a in allergens.split(",") if a.strip()]
        return get_orchestrator().ledger_today(profile or None)

    @app.post("/api/agent/ledger/add")
    def agent_ledger_add(payload: dict[str, Any] = Body(default_factory=dict)):
        return get_orchestrator().ledger_add(payload)

    @app.post("/api/agent/ledger/clear")
    def agent_ledger_clear():
        return get_orchestrator().ledger_clear()

    @app.post("/api/agent/kb-search")
    def agent_kb_search(payload: dict[str, Any] = Body(default_factory=dict)):
        query = str(payload.get("query") or "")
        top_k = max(1, min(20, int(payload.get("top_k") or 6)))
        results = get_orchestrator().kb_search(query, top_k=top_k)
        return {"query": query, "results": results, "count": len(results)}

    @app.post("/api/agent/vlm-rescue")
    def agent_vlm_rescue(payload: dict[str, Any] = Body(default_factory=dict)):
        from v2.vlm_cascade import VLMRescuer, detect_hard_case, rescue_single_image

        pid = str(payload.get("prediction_id") or "").strip() or None
        thresholds = {"det": 0.5, "rec": 0.7}
        if pid:
            with store.database(root) as db:
                raw_pred = store.prediction(db, pid)
                disp_pred = display(db, pid)
            with Image.open(image_file(root, raw_pred)) as im:
                img_pil = im.convert("RGB")
            v2_preds = payload.get("rows") if isinstance(payload.get("rows"), list) else raw_pred["rows"]
            basis = str(payload.get("basis") or raw_pred["basis"] or "100g")
            thresholds = raw_pred.get("thresholds") or thresholds
            before_checks = disp_pred["checks"]
        else:
            b64 = str(payload.get("image_base64") or "")
            if not b64:
                raise ValueError("请提供 prediction_id 或 image_base64")
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            with Image.open(BytesIO(base64.b64decode(b64))) as im:
                img_pil = im.convert("RGB")
            v2_preds = payload.get("rows") if isinstance(payload.get("rows"), list) else []
            basis = str(payload.get("basis") or "100g")
            before_checks = validate(v2_preds, basis, thresholds)

        hard_case = detect_hard_case(v2_preds, basis, thresholds=thresholds)
        vlm_cfg = payload.get("vlm_config") if isinstance(payload.get("vlm_config"), dict) else {}
        llm_cfg = payload.get("llm_config") if isinstance(payload.get("llm_config"), dict) else {}
        provider = str(
            vlm_cfg.get("provider")
            or llm_cfg.get("provider")
            or os.environ.get("NUTRILOOP_LLM_PROVIDER")
            or ""
        ).strip().lower()
        dashscope_key = str(os.environ.get("DASHSCOPE_API_KEY") or "").strip()
        qwen_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"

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
                base_url = qwen_url
            if not model:
                model = "qwen-vl-max"
        elif not model:
            model = "Qwen/Qwen2.5-VL-7B-Instruct"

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
                "detail": "未配置通义千问 DashScope API Key 或外援 VLM 接口（请设置 DASHSCOPE_API_KEY / NUTRILOOP_VLM_BASE_URL 或传入配置）。",
            }

        rescuer = VLMRescuer(backend=backend, model=model, base_url=base_url, api_key=api_key)
        res = rescue_single_image(
            img_pil,
            v2_preds,
            basis=basis,
            rescuer=rescuer,
            thresholds=thresholds,
            force=bool(payload.get("force", False)),
        )
        after_rows = res.get("predictions") if isinstance(res.get("predictions"), list) else v2_preds
        after_checks = validate(after_rows, basis, thresholds)
        err_msg = res.get("error")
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
            "arbitration": res.get("arbitration") or {},
            "vlm_raw": res.get("vlm_raw"),
            "vlm_ms": round(float(res.get("vlm_ms") or 0.0), 1),
            "error": err_msg,
            "detail": err_msg,
        }

    @app.post("/api/agent/extract-image")
    def agent_extract_image(payload: dict[str, Any] = Body(default_factory=dict)):
        from core.label_extractor import extract_label_and_ingredients
        from core.multi_agent import LLMConfig

        b64 = str(payload.get("image_base64") or "")
        if not b64:
            raise ValueError("请先上传零食包装图片（image_base64 不能为空）")
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        raw = base64.b64decode(b64)
        basis_hint = str(payload.get("basis") or "auto").strip() or "auto"
        mode = str(payload.get("mode") or "auto").strip() or "auto"
        existing_readings = payload.get("existing_readings") if isinstance(payload.get("existing_readings"), dict) else None
        existing_ingredients = payload.get("existing_ingredients")
        if existing_ingredients is not None:
            existing_ingredients = str(existing_ingredients)
        raw_cfg = payload.get("llm_config") if isinstance(payload.get("llm_config"), dict) else None
        cfg = LLMConfig.from_dict(raw_cfg) if raw_cfg else LLMConfig.from_env()
        live_ocr = runtime.current.predictor if (runtime.current and trial_ocr) else None
        return extract_label_and_ingredients(
            raw,
            llm_config=cfg,
            trial_ocr=live_ocr,
            basis_hint=basis_hint,
            mode=mode,
            existing_readings=existing_readings,
            existing_ingredients=existing_ingredients,
        )

    @app.post("/api/agent/test-qwen")
    def agent_test_qwen(payload: dict[str, Any] = Body(default_factory=dict)):
        from core.label_extractor import test_qwen_connection
        from core.multi_agent import LLMConfig

        raw_cfg = payload.get("llm_config") if isinstance(payload.get("llm_config"), dict) else None
        cfg = LLMConfig.from_dict(raw_cfg) if raw_cfg else LLMConfig.from_env()
        return test_qwen_connection(cfg)

    return app

def main():
    import uvicorn
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=REPO)
    p.add_argument("--demo",action="store_true",help="隔离演示库，默认不加载外部标注端")
    p.add_argument("--trial-ocr",action="store_true",help="只在演示模式启用现成中文 OCR 做本地试读")
    p.add_argument("--connect-ls",action="store_true",help="演示模式下显式连接已配置的 Label Studio 回流项目")
    p.add_argument("--port",type=int,default=8080)
    p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--open",action="store_true",help="独立演示库就绪后在本机浏览器打开")
    args=p.parse_args()
    if args.trial_ocr and not args.demo:
        p.error("--trial-ocr 仅适用于 --demo")
    root=args.root/"runtime/demo" if args.demo else args.root
    application=create_app(root,demo=args.demo,trial_ocr=args.trial_ocr,connect_ls=args.connect_ls)
    if args.open and args.demo and args.host=="127.0.0.1":
        from contextlib import asynccontextmanager
        import webbrowser,threading
        @asynccontextmanager
        async def open_page(_):
            threading.Timer(.6,webbrowser.open,args=(f"http://127.0.0.1:{args.port}/",)).start()
            yield
        application.router.lifespan_context=open_page
    uvicorn.run(application,host=args.host,port=args.port,access_log=False)

if __name__=="__main__":
    main()
