"""在独立、短时、仅回环的 Label Studio 服务中核对公开 API。全程使用合成样例。"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import tempfile
from threading import Thread
import time
from urllib.request import ProxyHandler, build_opener

from PIL import Image
from scripts.ls_api_client import LSClient, build_task, matches, send_once, _NoRedirect
from scripts.export_snapshot import parse_rows
from scripts.ingest_and_split import load_locked, sha

FIX = Path(__file__).resolve().parents[1] / "tests/fixtures"
HOST = "127.0.0.1"


def ensure(ok, label):
    if not ok:
        raise ValueError("联调检查失败 " + label)


def settings(tmp, token):
    # 不继承用户的账号、数据库连接、令牌或云端状态。
    env = {k:os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT") if os.environ.get(k)}
    env.update(HOME=str(tmp), TMPDIR=str(tmp), XDG_CACHE_HOME=str(tmp/"cache"),
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               LABEL_STUDIO_BASE_DATA_DIR=str(tmp/"state"),
               LABEL_STUDIO_USERNAME=secrets.token_hex(10)+"@example.invalid",
               LABEL_STUDIO_PASSWORD=secrets.token_urlsafe(36),
               LABEL_STUDIO_USER_TOKEN=token, LABEL_STUDIO_ENABLE_LEGACY_API_TOKEN="true",
               LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK="true",
               LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED="false",
               LABEL_STUDIO_LATEST_VERSION_CHECK="false", LABEL_STUDIO_COLLECT_ANALYTICS="false",
               LABEL_STUDIO_FEATURE_FLAGS_OFFLINE="true", LABEL_STUDIO_DISABLE_TELEMETRY="true",
               DO_NOT_TRACK="1", LABEL_STUDIO_SENTRY_DSN="", LABEL_STUDIO_FRONTEND_SENTRY_DSN="",
               COLLECT_ANALYTICS="false", LATEST_VERSION_CHECK="false",
               HTTP_PROXY="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1",
               NO_PROXY="127.0.0.1,localhost")
    return env


def shutdown(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)


def run_check(client, tmp, image_url, opener):
    print("正在创建独立标注项目", flush=True)
    project = client.create_project("NutriLoop-Smoke")
    client.project = int(project["id"])
    with Image.open(FIX/"example.png") as img:
        w, h = img.size
    raw = (FIX/"example.png").read_bytes()
    rows = json.loads((FIX/"example.json").read_text(encoding="utf-8"))
    ext = sha(raw)+"_synthetic"
    task = build_task(image_url, "example", ext, "synthetic", rows, w, h)
    print("正在导入、对账和重复提交", flush=True)
    for _ in range(2):
        ensure(send_once(client, tmp, [task], timeout=7)==1, "对账")
    tasks = list(client.tasks())
    saved = client.lookup(ext)
    ensure(len(tasks)==1 and matches(saved, task), "去重与预测")
    with opener.open(saved["data"]["image"], timeout=5) as f:
        ensure(f.read()==raw, "图片地址及内容")
    print("正在核对模拟纠错、导出和三行像素框", flush=True)
    corrected = deepcopy(task["predictions"][0]["result"])
    corrected[-1]["value"]["text"] = ["钠 680毫克 34%"]
    client._request("POST", f"/api/tasks/{int(saved['id'])}/annotations/", {"result":corrected})
    dest = tmp/"synthetic.json"
    ensure(client.export(dest,external_id=ext)==1, "导出任务计数")
    exported, = load_locked(dest)
    ensure(matches(exported, task), "原始预测留存")
    annotation, = exported["annotations"]
    decoded = parse_rows(annotation["result"], w, h)
    ensure([r["bbox"] for r in decoded]==[r["bbox"] for r in rows], "百分比转像素框")
    ensure([r["text"] for r in decoded]==[rows[0]["text"],rows[1]["text"],"钠 680毫克 34%"], "转录")
    print("正在创建八个独立测试项目并复核重复执行", flush=True)
    from scripts.ls_projects import ensure_projects
    registry = tmp/"projects.json"
    ids = ensure_projects(client,"NutriLoop-Probe",registry)
    ensure(len(ids)==8 and ids==ensure_projects(client,"NutriLoop-Probe",registry), "八项目复跑")
    version = client._request("GET", "/api/version/")
    name = str(version.get("release","")).split("+")[0]
    return dict(utc=datetime.now(timezone.utc).isoformat(), status="passed",
                service="Label Studio", version=name, transport="HTTP loopback",
                fixture="tests/fixtures/example.png", image_sha256=sha(raw), size_px=[w,h],
                synthetic_only=True, training=False, imported_tasks=1, send_attempts=2,
                unique_tasks_after_retry=len(tasks), exported_tasks=1, predictions_preserved=True,
                image_roundtrip=True, rows_checked=len(decoded), geometry_roundtrip=True,
                simulated_correction={"before":rows[2]["text"],"after":decoded[2]["text"]},
                no_human_annotation=True, empty_projects=len(ids), repeated_ids_consistent=True)


def isolated(executable, tmp):
    token = secrets.token_hex(20)
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    class FixtureHandler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def do_GET(self):
            if self.path!="/synthetic.png":
                self.send_error(404)
                return
            raw = (FIX/"example.png").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type","image/png")
            self.send_header("Content-Length",str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
    with ThreadingHTTPServer((HOST,0), FixtureHandler) as service:
        image_url = f"http://{HOST}:{service.server_port}/synthetic.png"
        with socket.socket() as s:
            s.bind((HOST,0))
            port = s.getsockname()[1]
        client = LSClient(f"http://{HOST}:{port}", None, token, timeout=5)
        client._opener = opener
        cmd = [str(executable), "start", "--no-browser", "--internal-host", HOST,
               "--port", str(port), "--data-dir", str(tmp/"state"),
               "--log-level", "ERROR", "--enable-legacy-api-token"]
        proc = subprocess.Popen(cmd, cwd=tmp, env=settings(tmp,token), start_new_session=True,
                                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        thread = Thread(target=service.serve_forever,daemon=True)
        thread.start()
        try:
            deadline = time.monotonic()+120
            while proc.poll() is None and time.monotonic()<deadline:
                try:
                    client._request("GET", "/api/projects/", page_size=10)
                    break
                except RuntimeError as exc:
                    if getattr(exc.__cause__, "code", 0) in (401,403):
                        raise
                    time.sleep(.5)
            else:
                raise RuntimeError(f"独立实例未就绪，退出码 {proc.poll()}")
            return run_check(client,tmp,image_url,opener)
        finally:
            shutdown(proc)
            service.shutdown()
            thread.join(3)


def main():
    def interrupted(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, interrupted)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--executable", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("检查记录已存在，请指定新文件名")
    if not args.executable.is_file():
        ap.error("请指定官方 label-studio 的可执行文件")
    args.work.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.work.resolve(), prefix="loopback-") as scratch:
        result=isolated(args.executable.resolve(), Path(scratch))
    result.update(temporary_services_stopped=True, isolated_directory_removed=not Path(scratch).exists())
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x",encoding="utf-8") as fp:
        json.dump(result,fp,ensure_ascii=False,indent=2)
        fp.write("\n")
    print("Label Studio 合成联调通过，临时服务已关闭。")


if __name__ == "__main__":
    main()
