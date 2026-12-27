"""两种独立服务：只读脱敏图片，或只在冷启动分区提供通用 OCR。"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

from core.inference import cold_predict
from scripts.ingest_and_split import load_partitions, sha
from scripts.ls_api_client import _http_url, build_task

SPLITS = ("R0_train", "val_fixed", "locked_test")
COLD = "cold"


class Assets:
    """只允许通过按图片内容和分区签名的预置路径取图。不接受上传、任意文件名或远端 URL。"""
    def __init__(self, root, split, base=None, key=None):
        self.root, self.split = Path(root), split
        if split not in SPLITS:
            raise ValueError("候选图只允许通过当轮入选并集与报错历史回流")
        self.base = (base or os.environ["LS_ASSET_BASE"]).rstrip("/")
        parsed = _http_url(self.base)
        if parsed.query or parsed.path:
            raise ValueError("LS_ASSET_BASE 只接受协议、主机及端口")
        secret = (key or os.environ["LS_ASSET_KEY"]).encode()
        if len(secret) < 32:
            raise ValueError("请为只读图片配置至少 32 字节的随机 LS_ASSET_KEY")
        self.records = {r["image_id"]: r for r in load_partitions(self.root) if r["split"] == split}
        self.paths = {}
        for i, r in self.records.items():
            # 使用 (split, image_id, image_sha256) 构造 HMAC-SHA256 签名路径，杜绝越权遍历其他分区图片
            scope = f"{split}/{i}/{r['image_sha256']}".encode()
            sig = hmac.digest(secret, scope, "sha256").hex()
            self.paths[i] = f"/assets/{sig}/{i}.png"
        self.index = {p: i for i, p in self.paths.items()}
        self.check_open()

    def check_open(self):
        """若对应评测分区真值已冻结，立即拒绝向外提供图片，确保锁定测试集隔离不被破坏。"""
        if (self.root / f"data_assets/ground_truth_eval/{self.split}.json").exists():
            raise PermissionError("评测真值已冻结，禁止继续向标注服务提供评测图")

    def url(self, image_id):
        return self.base + self.paths[image_id]

    def image(self, path):
        """校验 HMAC 签名路径、目录边界与文件 SHA-256 后返回只读脱敏 PNG 字节。"""
        self.check_open()
        i = self.index[path]
        record = self.records[i]
        file = self.root / record["path"]
        if file.is_symlink() or not file.resolve().is_relative_to(self.root.resolve()):
            raise PermissionError("拒绝越界图像")
        data = file.read_bytes()
        if sha(data) != record["image_sha256"]:
            raise ValueError("图片内容与分区摘要不符")
        return data

    def task(self, i, *, study=None, timings=None):
        """构造单张图片的 Label Studio 导入任务；冷启动预标注模式下附带通用 OCR 预测框与耗时统计。"""
        self.check_open()
        record = self.records[i]
        manual = self.split != "R0_train" or (study and study["mode"] == "manual")
        version = COLD if not manual else "human_" + self.split
        external = record["image_sha256"] + "_" + version
        if manual:
            # 纯手工计时批次与评测集任务均不附带任何预标注框，防止锚定偏差
            task = {"data": {"image": self.url(i), "external_id": external, "image_id": i}}
        else:
            # 冷启动预标注模式：读取脱敏原图并记录通用 OCR 端到端耗时
            raw = self.image(self.paths[i])
            with Image.open(BytesIO(raw)) as im:
                started = time.perf_counter()
                rows = cold_predict(im)
                if timings is not None:
                    timings.append({"image_id": i, "model_version": COLD,
                                    "ocr_wall_seconds": time.perf_counter() - started})
                task = build_task(self.url(i), i, external, version, rows, im.width, im.height)
        if study:
            task["data"].update(study=True, worker=study["worker"], batch=study["batch"], mode=study["mode"])
        return task

    def predict(self, tasks):
        """响应 Label Studio ML Backend /predict 协议，仅为已登记的冷启动任务生成实时预标注结果。"""
        if self.split != "R0_train" or not isinstance(tasks, list) or not 1 <= len(tasks) <= 24:
            raise ValueError("预标注仅可用于冷启动项目，每批接受 1 至 24 张")
        results = []
        for task in tasks:
            data = task["data"]
            i = data["image_id"]
            if (data["image"] != self.url(i) or data.get("mode") == "manual"
                    or data["external_id"] != self.records[i]["image_sha256"] + "_" + COLD):
                raise ValueError("只接受预先登记的冷启动项目任务")
            results.append(self.task(i)["predictions"][0])
        return {"results": results}


def dispatch(assets, mode, method, path, body):
    """HTTP 适配层。测试时可直接调用，避免网络依赖。"""
    if method == "GET" and path == "/health":
        assets.check_open()
        return {"status": "UP", "model_class": "NutriLoopColdOCR" if mode == "ml" else "ReadOnlyAssets"}
    if mode == "assets" and method in ("GET", "HEAD"):
        return assets.image(path)
    if mode == "ml" and method == "POST" and assets.split == "R0_train":
        if path == "/setup":
            return {"model_version": COLD}
        if path == "/predict":
            return assets.predict(body["tasks"])
    raise KeyError("路由不存在")


def handler(assets, mode, origin):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            # 不在日志写入签名 URL、请求内容或账号。
            pass

        def handle_request(self):
            body = {}
            try:
                if self.command == "POST":
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 1_048_576:
                        raise ValueError("无效的内容长度")
                    body = json.loads(self.rfile.read(length))
                result = dispatch(assets, mode, self.command, self.path, body)
                status = 200
            except (KeyError, FileNotFoundError, PermissionError):
                result, status = {"error": "资源不存在或已关闭"}, 404
            except (TypeError, ValueError, AttributeError):
                result, status = {"error": "请求或图片校验失败"}, 400
            except Exception as exc:
                result, status = {"error": type(exc).__name__}, 503
            png = isinstance(result, bytes)
            data = result if png else json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "image/png" if png else "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "private, no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if mode == "assets" and origin and self.headers.get("Origin") == origin:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        do_GET = do_HEAD = do_POST = handle_request
    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--split", choices=SPLITS, default="R0_train")
    p.add_argument("--mode", choices=("assets", "ml"), required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int)
    args = p.parse_args()
    if args.mode == "ml" and args.split != "R0_train":
        p.error("验证和锁定测试项目只允许人工核对")
    assets = Assets(args.root, args.split)
    ls = urlsplit(os.getenv("LS_URL", "http://127.0.0.1:8085"))
    port = args.port or (9090 if args.mode == "ml" else 9091)
    service = handler(assets, args.mode, f"{ls.scheme}://{ls.netloc}")
    with ThreadingHTTPServer((args.host, port), service) as server:
        print(args.mode, args.split, args.host, port, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
