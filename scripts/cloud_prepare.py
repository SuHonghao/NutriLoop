"""在 CloudStudio 下载官方模型并单独锁定来源。不调用优化器。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request

from scripts.cloud_runtime import initial_files, read, require_cloud, require_gpu, save

MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
REC_URL = "https://paddleocr.bj.bcebos.com/PP-OCRv4/chinese/ch_PP-OCRv4_rec_train.tar"
SOURCE = "https://github.com/PaddlePaddle/PaddleOCR.git"


def fetch(url, target, extract=False):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        tmp = Path(directory) / "download"
        with urllib.request.urlopen(url, timeout=120) as stream, tmp.open("wb") as out:
            shutil.copyfileobj(stream, out)
        if extract:
            # 只复制目标权重的字节，拒绝归档路径写入和软链接。
            with tarfile.open(tmp) as archive:
                params = [item for item in archive if item.isfile() and item.name.endswith(".pdparams")]
                candidates = [item for item in params if Path(item.name).name == target.name]
                if len(candidates) != 1:
                    available = [item.name for item in params]
                    raise ValueError(f"官方归档找不到唯一的 {target.name}，请核实版本和文件 {available}")
                path = tmp.with_name("rec")
                with archive.extractfile(candidates[0]) as stream, path.open("wb") as out:
                    shutil.copyfileobj(stream, out)
                tmp = path
        tmp.replace(target)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["check", "fetch", "lock"])
    ap.add_argument("--root", type=Path, default=Path("."))
    args = ap.parse_args()
    require_cloud()
    root = args.root.resolve()
    if args.command == "check":
        env = require_gpu()
        # 在下载模型前发现缺少系统动态库、装错 CPU 包或转换命令的问题。
        import cv2
        import onnxruntime as ort
        import paddle
        import torchvision
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime 未提供 CUDAExecutionProvider，请核对 GPU 包")
        if not shutil.which("paddle2onnx"):
            raise RuntimeError("缺少 paddle2onnx 命令，请检查云端虚拟环境")
        env.update(opencv=cv2.__version__, ort=ort.__version__, paddle=paddle.__version__,
                   paddle_cuda=paddle.version.cuda(), torchvision=torchvision.__version__)
        print(json.dumps({k: v for k, v in env.items() if k != "dependencies"}, ensure_ascii=False))
        return
    cfg = read(root / "configs/training.json")
    if args.command == "fetch":
        dest = root / "vendor/PaddleOCR"
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            subprocess.run(["git", "clone", "--depth", "1", "--branch", "release/2.8",
                            SOURCE, str(dest)], check=True)
        fetch(MODEL_URL, root / cfg["inputs"]["det"])
        fetch(REC_URL, root / cfg["inputs"]["rec"], extract=True)
    files = initial_files(root, cfg)
    print(json.dumps(files, indent=2))
    if args.command == "lock":
        path = root / "registry/initial_lock.json"
        save(path, files)
        path.chmod(0o444)


if __name__ == "__main__":
    main()
