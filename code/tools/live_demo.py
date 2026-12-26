"""答辩现场真闭环一键启动器：拉起本机 Label Studio、挂载实时预标注后端并连通在线服务回流。"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import urlopen

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from backend.main import create_app
from core.inference import cold_predict
from scripts.ls_api_client import LSClient, build_task
from scripts.ls_live_check import settings, shutdown

HOST = "127.0.0.1"
FIXTURE = REPO / "tests/fixtures/example.png"


def _start_demo_ml_backend(app_url: str, predictor_fn):
    """提供标准 Label Studio ML Backend (/health, /setup, /predict) 供原生界面现场触发预标注。"""

    class MLHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def _reply(self, code: int, payload: dict):
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                return self._reply(200, {"status": "UP", "model_class": "NutriLoopLiveMLBackend"})
            if self.path == "/sample.png":
                raw = FIXTURE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self._reply(404, {"error": "not found"})

        def do_POST(self):
            size = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(size)) if size > 0 else {}
            if self.path == "/setup":
                return self._reply(200, {"model_version": "NutriLoop-Prelabel-Backend"})
            if self.path == "/predict":
                results = []
                for t in body.get("tasks", []):
                    img_url = t.get("data", {}).get("image", "")
                    if img_url.startswith("/"):
                        img_url = app_url.rstrip("/") + img_url
                    with urlopen(img_url, timeout=10) as resp:
                        raw = resp.read()
                    with Image.open(BytesIO(raw)) as im:
                        rgb = im.convert("RGB")
                        rows = predictor_fn(rgb)
                        pred = build_task(
                            "http://127.0.0.1/sample.png",
                            t.get("data", {}).get("image_id", "live"),
                            "live_ml",
                            "NutriLoop-Prelabel-Backend",
                            rows,
                            rgb.width,
                            rgb.height,
                        )["predictions"][0]
                        results.append(pred)
                return self._reply(200, {"results": results})
            self._reply(404, {"error": "not found"})

    srv = ThreadingHTTPServer((HOST, 0), MLHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://{HOST}:{srv.server_port}"


def main():
    import uvicorn

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label-studio", default="../nl-ls/bin/label-studio", help="label-studio 可执行文件路径")
    p.add_argument("--root", type=Path, help="已恢复权重的实验工作树（例如 ../nl-app）；省略则启用通用 OCR 真回流演示")
    p.add_argument("--work-dir", type=Path, help="演示运行目录（默认临时目录）")
    p.add_argument("--port", type=int, default=8765, help="NutriLoop 在线服务端口")
    p.add_argument("--ls-port", type=int, default=8085, help="Label Studio 端口")
    args = p.parse_args()

    ls_bin = Path(args.label_studio).expanduser()
    if "/" in args.label_studio:
        ls_bin = ls_bin.resolve()
    work_ctx = None
    if args.work_dir:
        work = args.work_dir.resolve()
        work.mkdir(parents=True, exist_ok=True)
    else:
        work_ctx = tempfile.TemporaryDirectory(prefix="nutriloop-live-demo-")
        work = Path(work_ctx.name)

    token = secrets.token_hex(20)
    admin_key = secrets.token_urlsafe(18)
    env = settings(work, token)
    # 允许本机回环互访（Label Studio 需调用本机 ML Backend 与取图接口）
    env.pop("HTTP_PROXY", None)
    env.pop("HTTPS_PROXY", None)
    user_email = env["LABEL_STUDIO_USERNAME"]
    user_pw = env["LABEL_STUDIO_PASSWORD"]

    ls_url = f"http://{HOST}:{args.ls_port}"
    app_url = f"http://{HOST}:{args.port}"
    cmd = [
        str(ls_bin), "start", "--no-browser", "--internal-host", HOST,
        "--port", str(args.ls_port), "--data-dir", str(work / "ls_state"),
        "--log-level", "ERROR", "--enable-legacy-api-token",
    ]
    proc = subprocess.Popen(
        cmd, cwd=work, env=env, start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        cli = LSClient(ls_url, None, token, timeout=10)
        deadline = time.monotonic() + 120
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                cli._request("GET", "/api/projects/", page_size=5)
                break
            except RuntimeError:
                time.sleep(0.5)
        else:
            raise SystemExit("Label Studio 启动超时，请检查 --label-studio 路径及端口占用。")

        fb_proj = int(cli.create_project("NutriLoop-在线异常反馈回流队列")["id"])
        pre_proj = int(cli.create_project("NutriLoop-智能预标注挂载演示")["id"])

        os.environ["LS_URL"] = ls_url
        os.environ["LS_PROJECT_ID"] = str(fb_proj)
        os.environ["LS_TOKEN"] = token
        os.environ["LS_AUTH"] = "Token"
        os.environ["NUTRILOOP_PUBLIC_URL"] = app_url
        os.environ["NUTRILOOP_ADMIN_KEY"] = admin_key

        use_formal = bool(args.root and (args.root / "registry/deployment_state.json").is_file())
        if use_formal:
            app = create_app(args.root.resolve(), demo=False)
            pred_fn = lambda im: app.state.runtime.current.predict(im)
        else:
            demo_root = work / "demo_store"
            app = create_app(demo_root, demo=True, trial_ocr=True, connect_ls=True)
            pred_fn = cold_predict

        ml_srv, ml_url = _start_demo_ml_backend(app_url, pred_fn)
        cli.project = pre_proj
        cli.attach_ml(ml_url)
        cli._request("POST", f"/api/projects/{pre_proj}/import", [
            {"data": {"image": f"{ml_url}/sample.png", "image_id": "prelabel_demo_01", "external_id": "prelabel_demo_01"}}
        ])

        print("\n================ NutriLoop 现场答辩真闭环环境已就绪 ================", flush=True)
        print(f"1. 在线识别与报错工作台 : {app_url}/", flush=True)
        print(f"   当前加载推理版本     : {app.state.runtime.current.version}", flush=True)
        print(f"   管理员切换/回滚密钥  : {admin_key}", flush=True)
        print(f"2. Label Studio 原生后台: {ls_url}/", flush=True)
        print(f"   登录账号             : {user_email}", flush=True)
        print(f"   登录密码             : {user_pw}", flush=True)
        print(f"   - 项目 #{fb_proj} [在线异常反馈回流队列]：工作台点「有误」提交后，刷新此项目即刻看到新回流任务", flush=True)
        print(f"   - 项目 #{pre_proj} [智能预标注挂载演示]  ：已挂载 ML Backend ({ml_url})，点开任务实时触发 /predict 预标注", flush=True)
        print("====================================================================\n", flush=True)

        uvicorn.run(app, host=HOST, port=args.port, access_log=False)
    finally:
        shutdown(proc)
        if work_ctx is not None:
            work_ctx.cleanup()


if __name__ == "__main__":
    main()
