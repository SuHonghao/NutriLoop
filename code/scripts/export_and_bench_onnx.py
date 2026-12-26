"""从已通过准入的当前原生模型导出 ONNX。只在 val_fixed 对比，不接触测试集。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.inference import Predictor, checked, load_model
from scripts.cloud_runtime import (checked_config, read, ref, register, require_gpu,
                                   save, thresholds)
from scripts.train_baseline_and_round import verify_run


def _export_native(engine, tmp):
    import torch
    import paddle
    import onnx

    det = engine.det
    # 固定 batch=1，输出 v8 的 xywh 与三类得分，NMS 由共享后处理统一执行。
    head = det.model[-1]
    head.export, head.format, head.dynamic = True, "onnx", False
    size = engine.config["det"]["size"]
    x = torch.zeros(1, 3, size, size, device=engine.device)
    with torch.no_grad():
        det(x)
        torch.onnx.export(det, x, str(tmp / "det.onnx"), opset_version=17,
                          input_names=["image"], output_names=["detections"])
    rec = engine.config["rec"]
    spec = [paddle.static.InputSpec([1, 3, rec["height"], rec["width"]], "float32", "image")]
    paddle.jit.save(engine.rec, str(tmp / "ctc"), input_spec=spec)
    subprocess.run(["paddle2onnx", "--model_dir", str(tmp), "--model_filename", "ctc.pdmodel",
                    "--params_filename", "ctc.pdiparams", "--opset_version", "17",
                    "--save_file", str(tmp / "rec.onnx")], check=True)
    for key in ("det", "rec"):
        onnx.checker.check_model(str(tmp / f"{key}.onnx"))


def _export_fp16(root, record, tmp):
    import onnx
    from onnxconverter_common.float16 import convert_float_to_float16
    for key in ("det", "rec"):
        source = checked(root, record["weights"][key])
        model = convert_float_to_float16(onnx.load(str(source)), keep_io_types=True)
        onnx.checker.check_model(model)
        onnx.save(model, str(tmp / f"{key}.onnx"))


def _create(root, native, precision, sample):
    start = perf_counter()
    version = native["model_version"]
    name = version + "__" + precision
    if name in read(root / "registry/model_registry.json"):
        existing = verify_run(root, name)
        if existing.get("converted_from") != version:
            raise ValueError("历史 ONNX 来源与当前部署不一致")
        return existing
    dest = root / "artifacts/models" / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp_name:
        tmp = Path(tmp_name)
        if precision == "fp32":
            engine = load_model(root, version)
            _export_native(engine, tmp)
            del engine
            gc.collect()
        else:
            _export_fp16(root, verify_run(root, version + "__fp32"), tmp)
        record = {**native, "model_version": name, "backend": "onnx_" + precision,
                  "converted_from": version, "thresholds": thresholds(root),
                  "converted_at": datetime.now(timezone.utc).isoformat()}
        files = {k: tmp / f"{k}.onnx" for k in ("det", "rec")}
        # 任一网络无法实际执行即不注册。显式跑真实裁图，防止漏检时 OCR 从未被调用。
        probe = Predictor(root, record, checked_config(root, record), files)
        if probe.device != "cuda:0":
            raise RuntimeError("需在同一张 GPU 上测量原生与 ONNX")
        from core.inference import rgb
        image = rgb(root / sample["path"])
        probe.predict(image)
        probe.recognize(image.crop(tuple(sample["rows"][0]["bbox"])))
        dest.mkdir()
        for path in files.values():
            shutil.move(str(path), dest / path.name)
        record["weights"] = {k: ref(root, dest / f"{k}.onnx") for k in files}
        record["conversion_seconds"] = perf_counter() - start
        register(root, record)
        return record


def export_and_bench(root, version=None, *, fp32_only=False):
    from scripts.gatekeeper import is_approved, review, validate_version
    from scripts.export_snapshot import load_truth

    env = require_gpu()
    root = Path(root).resolve()
    if (root / "registry/final_freeze.json").exists():
        raise ValueError("已封存终局，禁止追加部署候选")
    current = read(root / "registry/deployment_state.json")["current"]
    version = version or current
    if current != version or not is_approved(root, version):
        raise ValueError("只允许导出当前通过审核的稳定组合")
    native = verify_run(root, version)
    if native["backend"] != "native":
        raise ValueError("请从稳定的原生版本导出")
    sample = load_truth(root, "val_fixed")[0]
    base = validate_version(root, version)
    stats = {k: base[k] for k in ("correct", "missed", "total", "median_ms", "p95_ms",
                                  "size_mb", "warmup", "healthy", "device")}
    report = {"environment": env, "split": "val_fixed", "native": version, "results": {version: stats}}
    for fmt in (["fp32"] if fp32_only else ["fp32", "fp16"]):
        try:
            candidate = _create(root, native, fmt, sample)
        except Exception as err:
            if fmt == "fp32":
                raise
            # 保留低精度失败证据，不能把失败的模型当成已验证对照。
            report["fp16_error"] = f"{type(err).__name__}: {err}"
            break
        result = review(root, candidate["model_version"])
        if "validation" not in result:
            raise RuntimeError(result["reasons"])
        value = result["validation"]
        if value["device"] != base["device"]:
            raise ValueError("拒绝跨设备比较时延")
        report["results"][candidate["model_version"]] = {
            **value, "passed": result["passed"], "reasons": result["reasons"],
            "delta_correct": value["correct"] - base["correct"],
            "delta_pp": 100 * (value["correct"] - base["correct"]) / base["total"]}
    out = root / "results/onnx" / f"{version}_{uuid4().hex}.json"
    save(out, report)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--version")
    parser.add_argument("--fp32-only", action="store_true")
    args = parser.parse_args()
    print(export_and_bench(args.root, args.version, fp32_only=args.fp32_only))
