"""评测文件、环境与单图计时。该模块不主动访问任何数据分区。"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from PIL import Image

from core.metrics import evaluate


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def canonical(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)


def digest(data):
    return hashlib.sha256(canonical(data).encode()).hexdigest()


def file_sha(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path: Path, data, *, freeze=False):
    """同目录原子提交。冻结时独占目标路径，并附摘要，拒绝覆盖。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(canonical(data) + "\n")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        if freeze:
            tmp.chmod(0o444)
            os.link(tmp, path)
            sidecar = Path(str(path) + ".sha256")
            with sidecar.open("x", encoding="ascii") as dst:
                dst.write(file_sha(path) + "\n")
            sidecar.chmod(0o444)
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def frozen(path):
    expected = Path(str(path) + ".sha256").read_text(encoding="ascii").strip().split()[0]
    if expected != file_sha(path):
        raise ValueError(f"摘要不一致，停止读取 {path.name}")
    return read(path)


def environment():
    versions = {}
    for name in ("torch", "ultralytics", "paddlepaddle-gpu", "paddlepaddle", "onnxruntime",
                 "onnxruntime-gpu", "numpy", "pillow"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    device = None
    if shutil.which("nvidia-smi"):
        try:
            device = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                text=True, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            device = "查询失败"
    return {"python": platform.python_version(), "platform": platform.platform(),
            "cpu": platform.processor(), "gpu": device, "packages": versions}


def run_identity(entry):
    """只绑定实验材料，不把后续新增的验证结果等可变字段算入身份。"""
    return digest({k: entry[k] for k in ("model_version", "dataset_version", "manifest_sha256",
                  "train_config_path", "config_sha256", "git_commit", "backend", "weights", "thresholds")})


def measure(root: Path, version, entry, truth, split, warmup, thresholds, *, crops=True):
    """统一模型调用。计时从 RGB 图输入到解析与规则校验结束，排除读盘与真值框识别。"""
    from core.inference import load_model
    from core.nrv_validator import validate

    if not truth or warmup < 1:
        raise ValueError("缺少样本或预热次数不足")
    engine = load_model(root, version)

    def single(image, basis):
        start = time.perf_counter_ns()
        preds = engine.predict(image)
        validate(preds, basis, thresholds)
        return preds, (time.perf_counter_ns() - start) / 1e6

    out = []
    for i, sample in enumerate(truth):
        path = root / sample["path"]
        if file_sha(path) != (sample.get("image_sha256") or sample["sha256"]):
            raise ValueError(f'{sample["image_id"]} 图像摘要不一致')
        with Image.open(path) as src:
            image = src.convert("RGB")
        basis = sample.get("basis") or "100g"
        if not i:
            for _ in range(warmup):
                single(image, basis)
        preds, ms = single(image, basis)
        item = {key: sample[key] for key in ("image_id", "product_id", "condition", "rows")}
        item.update(predictions=preds, latency_ms=ms, basis=basis)
        out.append(item)
    # 待整轮计时结束，才运行真值行裁图识别，避免两种模式切换污染时延。
    if crops:
        for sample, item in zip(truth, out):
            item["ocr"] = {}
            with Image.open(root / sample["path"]) as src:
                image = src.convert("RGB")
            for row in sample["rows"]:
                recognized = engine.recognize(image.crop(tuple(row["bbox"])))
                item["ocr"][row["row_label"]] = (recognized if isinstance(recognized, str)
                                                     else recognized[0])
    metrics = evaluate(out, thresholds)
    timings = sorted(r["latency_ms"] for r in out)
    weights = [root / entry["weights"][key]["path"] for key in ("det", "rec")]
    return {"version": version, "identity": run_identity(entry), "split": split,
            "correct": metrics["correct"], "total": metrics["total"],
            "missed": metrics["missed"], "healthy": bool(out and metrics["missed"] < metrics["total"]),
            "median_ms": statistics.median(timings), "p95_ms": timings[math.ceil(.95*len(timings))-1],
            "size_mb": sum(p.stat().st_size for p in weights)/1e6,
            "device": engine.device, "warmup": warmup, "batch": 1, "thresholds": thresholds, "metrics": metrics, "records": out}
