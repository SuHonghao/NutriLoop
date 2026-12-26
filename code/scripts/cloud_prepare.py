"""在 CloudStudio 下载官方模型并单独锁定来源。不调用优化器。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request

from scripts.cloud_assets import pins, restore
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
    ap.add_argument("command", choices=["check", "fetch", "lock", "restore", "probe"])
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--root", type=Path, default=Path("."))
    args = ap.parse_args()
    require_cloud()
    root = args.root.resolve()
    if args.command == "restore":
        if not args.bundle:
            ap.error("restore 需要 --bundle")
        print("已还原文件数", restore(root, args.bundle))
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
        # provider 名称存在不代表依赖加载成功，实际启动最小会话。
        import numpy as np
        import onnx
        from onnx import helper, TensorProto
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])
        g = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "probe", [x], [y])
        model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        session = ort.InferenceSession(model.SerializeToString(), providers=["CUDAExecutionProvider"])
        if session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("CUDA 会话初始化后发生回退，请检查系统动态库")
        result = session.run(None, {"x": np.array([[-1.]], dtype=np.float32)})[0]
        if result.item() != 0.0:
            raise RuntimeError("ONNX 最小会话输出异常")
        env.update(onnx=onnx.__version__, opencv=cv2.__version__, ort=ort.__version__, paddle=paddle.__version__,
                   paddle_cuda=paddle.version.cuda(), torchvision=torchvision.__version__)
        print(json.dumps({k: v for k, v in env.items() if k != "dependencies"}, ensure_ascii=False))
        return
    cfg_path = root / "code/configs/training.json"
    if not cfg_path.is_file():
        cfg_path = root / "configs/training.json"
    cfg = read(cfg_path)
    if args.command in ("fetch", "restore"):
        dest = root / "vendor/PaddleOCR"
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                repo = Path(tmp) / "upstream"
                subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
                commit = pins()["commit"]
                subprocess.run(["git", "-C", str(repo), "fetch", "--depth", "1", SOURCE, commit], check=True)
                subprocess.run(["git", "-C", str(repo), "checkout", "--detach", commit], check=True)
                repo.rename(dest)
        fetch(MODEL_URL, root / cfg["inputs"]["det"])
        fetch(REC_URL, root / cfg["inputs"]["rec"], extract=True)
    files = initial_files(root, cfg)
    print(json.dumps(files, indent=2))
    path = root / "registry/initial_lock.json"
    if args.command in ("lock", "probe") and path.exists() and read(path) != files:
        raise ValueError("已有初始版本锁与当前文件冲突，未覆盖")
    if args.command == "lock" and not path.exists():
        save(path, files)
        path.chmod(0o444)
    if args.command == "probe":
        if not path.exists():
            raise RuntimeError("请先锁定初始材料")
        require_gpu()
        from PIL import Image
        from core.inference import alphabet, checked
        from scripts.train_baseline_and_round import _probe_models, validate_cfg
        validate_cfg(cfg)
        chars = alphabet(checked(root, files["initial"]["alphabet"]))
        os.environ.pop("NUTRILOOP_ALLOW_TRAIN", None)
        _probe_models(root, {**cfg, **files}, chars,
                      [(Image.new("RGB", (640, 640), "white"), None)],
                      [(Image.new("RGB", (320, 48), "white"), None)])
        print("合成输入已通过检测与识别前向检查，未训练，未读取任何分区。")


if __name__ == "__main__":
    main()
