"""NutriLoop V2 三阶段流水线 ONNX 模型压缩与加速评测（Lab 4 Model Compression & Acceleration）。

覆盖 V2 全三段原生权重到 ONNX FP32 / FP16 的导出、精度核验与同机公平对测：
  - Stage 1: `stage1_table.pt` (YOLOv8s @ 640px)  -> `stage1_table_fp32.onnx` & `stage1_table_fp16.onnx`
  - Stage 2: `stage2_rows.pt`  (YOLOv8m @ 960px)  -> `stage2_rows_fp32.onnx`  & `stage2_rows_fp16.onnx`
  - Stage 3: `stage3_rec.pdparams` (PP-OCRv4 48×320) -> `stage3_rec_fp32.onnx` & `stage3_rec_fp16.onnx`

提供 `V2OnnxPredictor`，完全复用 V2 几何拉正、行距收紧与 GB 28050 多视图 TTA 闭环逻辑，
将三段模型替换为 `onnxruntime.InferenceSession`（优先 `CUDAExecutionProvider`，自动回退 `CPUExecutionProvider`），
并在 `locked_test` / `val_fixed` 上输出 `V2_native` vs `V2_onnx_fp32` vs `V2_onnx_fp16` 的完整 JSON + CSV 对照报告。
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "code") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "code"))

from core.inference import alphabet, decode_ctc, rec_input, rgb
from core.metrics import evaluate
from core.nrv_validator import validate

LABELS = ("energy_row", "protein_row", "sodium_row")
STAGE1_IMG_SIZE = 640
STAGE2_IMG_SIZE = 960
STAGE3_REC_CFG = {"height": 48, "width": 320}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_size_mb(path: Path) -> float:
    return Path(path).stat().st_size / (1024.0 * 1024.0)


def letterbox_yolo(image_rgb: np.ndarray, size: int) -> tuple[np.ndarray, tuple[float, float, int, int]]:
    """纯 NumPy + PIL YOLOv8 等比缩放与灰边填充预处理，返回 (1,3,size,size) float32 及逆映射参数。"""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"期望 HxWx3 RGB 图像，收到 shape={image_rgb.shape}")
    h, w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    if w <= 0 or h <= 0:
        raise ValueError("图像宽高必须为正")
    scale = float(size) / float(max(w, h))
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    dx, dy = (size - nw) // 2, (size - nh) // 2
    im = Image.fromarray(image_rgb.astype(np.uint8))
    resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(resized, (dx, dy))
    arr = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return np.ascontiguousarray(arr[None]), (nw / float(w), nh / float(h), dx, dy)


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.5) -> list[int]:
    """纯 NumPy 贪心非极大值抑制（NMS），按置信度降序返回保留索引。"""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou_vals = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou_vals <= iou_thresh]
    return keep


def decode_yolo_onnx(
    pred: np.ndarray,
    transform: tuple[float, float, int, int],
    orig_wh: tuple[int, int],
    *,
    num_classes: int,
    conf_thresh: float = 0.20,
    iou_thresh: float = 0.50,
    max_boxes: int = 30,
) -> list[dict]:
    """解析 YOLOv8 ONNX 输出（兼容 [1, 4+C, N] 与 [1, N, 4+C]），反投影至原图坐标并执行按类 NMS。"""
    arr = np.asarray(pred, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 1 or not np.isfinite(arr).all():
        raise ValueError(f"YOLO ONNX 输出维度或数值异常: shape={arr.shape}")
    expected_ch = 4 + num_classes
    if arr.shape[1] == expected_ch:
        candidates = arr[0].T  # [N, 4+C]
    elif arr.shape[2] == expected_ch:
        candidates = arr[0]  # [N, 4+C]
    else:
        raise ValueError(f"YOLO ONNX 通道数不匹配，期望 4+{num_classes}={expected_ch}，收到 shape={arr.shape}")

    cls_scores = candidates[:, 4:]
    cls_ids = cls_scores.argmax(axis=1)
    best_scores = cls_scores.max(axis=1)
    mask = best_scores >= conf_thresh
    if not np.any(mask):
        return []

    filtered = candidates[mask]
    f_cls = cls_ids[mask]
    f_scores = best_scores[mask]

    sx, sy, dx, dy = transform
    orig_w, orig_h = float(orig_wh[0]), float(orig_wh[1])

    cx, cy, bw, bh = filtered[:, 0], filtered[:, 1], filtered[:, 2], filtered[:, 3]
    x1 = np.clip((cx - 0.5 * bw - dx) / sx, 0.0, orig_w)
    y1 = np.clip((cy - 0.5 * bh - dy) / sy, 0.0, orig_h)
    x2 = np.clip((cx + 0.5 * bw - dx) / sx, 0.0, orig_w)
    y2 = np.clip((cy + 0.5 * bh - dy) / sy, 0.0, orig_h)
    valid = (x2 > x1 + 1.0) & (y2 > y1 + 1.0)
    if not np.any(valid):
        return []

    boxes = np.stack([x1[valid], y1[valid], x2[valid], y2[valid]], axis=1)
    f_cls = f_cls[valid]
    f_scores = f_scores[valid]

    out: list[dict] = []
    for cid in range(num_classes):
        idxs = np.where(f_cls == cid)[0]
        if idxs.size == 0:
            continue
        kept_rel = nms_boxes(boxes[idxs], f_scores[idxs], iou_thresh=iou_thresh)
        for rel in kept_rel:
            gi = int(idxs[rel])
            out.append({
                "cls": int(cid),
                "bbox": [float(v) for v in boxes[gi].tolist()],
                "det_conf": float(f_scores[gi]),
            })
    out.sort(key=lambda d: d["det_conf"], reverse=True)
    return out[:max_boxes]


def _verify_onnx_model(onnx_path: Path, sample_shape: tuple[int, ...], providers: list[str] | None = None):
    """使用 onnx.checker 与 onnxruntime 执行一次实测前向验证，杜绝 NaN/Inf 或结构损坏。"""
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(str(onnx_path))
    avail = ort.get_available_providers()
    if providers is None:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    inp = sess.get_inputs()[0]
    dummy = np.zeros(sample_shape, dtype=np.float32)
    out = sess.run(None, {inp.name: dummy})[0]
    if not np.isfinite(out).all():
        raise RuntimeError(f"ONNX 验证前向输出包含 NaN/Inf: {onnx_path.name}")
    del sess


def _convert_onnx_fp32_to_fp16(fp32_path: Path, fp16_path: Path, sample_shape: tuple[int, ...]):
    """安全将 FP32 ONNX 转为 FP16（keep_io_types=True 保持接口兼容，敏感算子失败时自动加白名单重试）。"""
    import onnx
    from onnxconverter_common.float16 import convert_float_to_float16

    fp16_path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    block_lists = [
        None,
        ["LayerNormalization", "Softmax", "Resize", "ReduceMean", "Pow", "Sqrt", "Div"],
        ["LayerNormalization", "Softmax", "Resize", "ReduceMean", "Pow", "Sqrt", "Div", "Add", "Sub", "MatMul"],
    ]
    for bl in block_lists:
        try:
            model = onnx.load(str(fp32_path))
            kwargs: dict[str, Any] = {"keep_io_types": True}
            if bl is not None:
                kwargs["op_block_list"] = bl
            converted = convert_float_to_float16(model, **kwargs)
            onnx.save(converted, str(fp16_path))
            _verify_onnx_model(fp16_path, sample_shape)
            return
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"FP16 转换失败 ({fp32_path.name}): {last_err}") from last_err


def export_yolo_stage(
    pt_path: Path,
    out_fp32: Path,
    out_fp16: Path | None,
    *,
    imgsz: int,
    device: str = "0",
) -> dict[str, Any]:
    """导出 YOLOv8 权重为 FP32（及可选 FP16）ONNX，绝不污染原始权重目录。"""
    from ultralytics import YOLO

    pt_path = Path(pt_path).resolve()
    out_fp32 = Path(out_fp32)
    out_fp32.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=out_fp32.parent) as tmp_dir:
        tmp_pt = Path(tmp_dir) / pt_path.name
        shutil.copy2(pt_path, tmp_pt)
        model = YOLO(str(tmp_pt))
        exported = Path(
            model.export(
                format="onnx",
                imgsz=imgsz,
                simplify=False,
                opset=17,
                dynamic=False,
                half=False,
                device="cpu",
            )
        )
        shutil.move(str(exported), str(out_fp32))

    _verify_onnx_model(out_fp32, (1, 3, imgsz, imgsz))
    info: dict[str, Any] = {
        "fp32": {"path": str(out_fp32), "size_mb": round(file_size_mb(out_fp32), 3), "sha256": sha256_file(out_fp32)},
    }

    if out_fp16 is not None:
        try:
            _convert_onnx_fp32_to_fp16(out_fp32, out_fp16, (1, 3, imgsz, imgsz))
        except Exception as conv_err:
            # 回退到 Ultralytics CUDA half=True 导出
            import torch
            if torch.cuda.is_available() and device != "cpu":
                with TemporaryDirectory(dir=out_fp16.parent) as tmp_dir:
                    tmp_pt = Path(tmp_dir) / pt_path.name
                    shutil.copy2(pt_path, tmp_pt)
                    model = YOLO(str(tmp_pt))
                    exported = Path(
                        model.export(
                            format="onnx",
                            imgsz=imgsz,
                            simplify=False,
                            opset=17,
                            dynamic=False,
                            half=True,
                            device=device,
                        )
                    )
                    shutil.move(str(exported), str(out_fp16))
                _verify_onnx_model(out_fp16, (1, 3, imgsz, imgsz))
            else:
                raise conv_err
        info["fp16"] = {"path": str(out_fp16), "size_mb": round(file_size_mb(out_fp16), 3), "sha256": sha256_file(out_fp16)}
    return info


def export_paddle_rec_stage(
    repo_root: Path,
    pdparams_path: Path,
    out_fp32: Path,
    out_fp16: Path | None,
) -> dict[str, Any]:
    """导出 V2 Stage 3 PP-OCRv4 (.pdparams) 为 FP32（及可选 FP16）ONNX，带多 opset 容错。"""
    import paddle
    from core.inference import make_rec

    repo_root = Path(repo_root)
    out_fp32 = Path(out_fp32)
    out_fp32.parent.mkdir(parents=True, exist_ok=True)

    arch = repo_root / "vendor/PaddleOCR/configs/rec/PP-OCRv4/ch_PP-OCRv4_rec.yml"
    alpha_path = repo_root / "vendor/PaddleOCR/ppocr/utils/ppocr_keys_v1.txt"
    chars = alphabet(alpha_path)

    rec = make_rec(repo_root, arch, len(chars), pdparams_path, initial=False)
    rec.eval()
    sample_shape = (1, 3, STAGE3_REC_CFG["height"], STAGE3_REC_CFG["width"])
    spec = [paddle.static.InputSpec(list(sample_shape), "float32", "image")]

    with TemporaryDirectory(dir=out_fp32.parent) as tmp_dir:
        tmp = Path(tmp_dir)
        paddle.jit.save(rec, str(tmp / "ctc"), input_spec=spec)
        model_file = "ctc.pdmodel" if (tmp / "ctc.pdmodel").is_file() else (
            "ctc.json" if (tmp / "ctc.json").is_file() else None
        )
        exported_ok = False
        last_err: Exception | None = None

        if model_file is not None and (tmp / "ctc.pdiparams").is_file():
            for opset in (17, 16, 13, 11):
                try:
                    subprocess.run(
                        [
                            "paddle2onnx",
                            "--model_dir", str(tmp),
                            "--model_filename", model_file,
                            "--params_filename", "ctc.pdiparams",
                            "--opset_version", str(opset),
                            "--save_file", str(out_fp32),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    _verify_onnx_model(out_fp32, sample_shape)
                    exported_ok = True
                    break
                except Exception as exc:
                    last_err = exc

        if not exported_ok:
            # 备选：使用 paddle.onnx.export 直接导出
            for opset in (17, 13, 11):
                try:
                    paddle.onnx.export(rec, str(out_fp32.with_suffix("")), input_spec=spec, opset_version=opset)
                    _verify_onnx_model(out_fp32, sample_shape)
                    exported_ok = True
                    break
                except Exception as exc:
                    last_err = exc

        if not exported_ok:
            raise RuntimeError(f"Stage 3 PP-OCRv4 ONNX 导出失败: {last_err}") from last_err

    del rec
    gc.collect()

    info: dict[str, Any] = {
        "fp32": {"path": str(out_fp32), "size_mb": round(file_size_mb(out_fp32), 3), "sha256": sha256_file(out_fp32)},
    }
    if out_fp16 is not None:
        _convert_onnx_fp32_to_fp16(out_fp32, out_fp16, sample_shape)
        info["fp16"] = {"path": str(out_fp16), "size_mb": round(file_size_mb(out_fp16), 3), "sha256": sha256_file(out_fp16)}
    return info


def export_all_v2_onnx(
    repo_root: Path,
    weights_dir: Path,
    out_dir: Path,
    *,
    precisions: tuple[str, ...] = ("fp32", "fp16"),
    device: str = "0",
) -> dict[str, Any]:
    """一键导出 V2 三阶段 ONNX 模型（FP32 / FP16）。"""
    weights_dir = Path(weights_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    want_fp16 = "fp16" in precisions

    manifest: dict[str, Any] = {"stages": {}, "fp16_errors": {}}

    s1_fp32 = out_dir / "stage1_table_fp32.onnx"
    s1_fp16 = out_dir / "stage1_table_fp16.onnx" if want_fp16 else None
    try:
        manifest["stages"]["stage1_table"] = export_yolo_stage(
            weights_dir / "stage1_table.pt", s1_fp32, s1_fp16, imgsz=STAGE1_IMG_SIZE, device=device
        )
    except Exception as exc:
        if want_fp16 and s1_fp32.is_file():
            manifest["stages"]["stage1_table"] = {
                "fp32": {"path": str(s1_fp32), "size_mb": round(file_size_mb(s1_fp32), 3), "sha256": sha256_file(s1_fp32)},
            }
            manifest["fp16_errors"]["stage1_table"] = f"{type(exc).__name__}: {exc}"
        else:
            raise

    s2_fp32 = out_dir / "stage2_rows_fp32.onnx"
    s2_fp16 = out_dir / "stage2_rows_fp16.onnx" if want_fp16 else None
    try:
        manifest["stages"]["stage2_rows"] = export_yolo_stage(
            weights_dir / "stage2_rows.pt", s2_fp32, s2_fp16, imgsz=STAGE2_IMG_SIZE, device=device
        )
    except Exception as exc:
        if want_fp16 and s2_fp32.is_file():
            manifest["stages"]["stage2_rows"] = {
                "fp32": {"path": str(s2_fp32), "size_mb": round(file_size_mb(s2_fp32), 3), "sha256": sha256_file(s2_fp32)},
            }
            manifest["fp16_errors"]["stage2_rows"] = f"{type(exc).__name__}: {exc}"
        else:
            raise

    s3_fp32 = out_dir / "stage3_rec_fp32.onnx"
    s3_fp16 = out_dir / "stage3_rec_fp16.onnx" if want_fp16 else None
    try:
        manifest["stages"]["stage3_rec"] = export_paddle_rec_stage(
            repo_root, weights_dir / "stage3_rec.pdparams", s3_fp32, s3_fp16
        )
    except Exception as exc:
        if want_fp16 and s3_fp32.is_file():
            # FP32 已成功但 FP16 失败，保留 FP32 并记录 FP16 失败原因
            manifest["stages"]["stage3_rec"] = {
                "fp32": {"path": str(s3_fp32), "size_mb": round(file_size_mb(s3_fp32), 3), "sha256": sha256_file(s3_fp32)},
            }
            manifest["fp16_errors"]["stage3_rec"] = f"{type(exc).__name__}: {exc}"
        else:
            raise

    return manifest


def _fallback_normalize_gb_text(label: str, text: str) -> str:
    from v2.vlm_cascade import _normalize_gb_text
    return _normalize_gb_text(label, text)


class V2OnnxPredictor:
    """NutriLoop V2 ONNX Runtime 三阶段推理器（复用 V2 几何拉正、行距收紧与 GB 28050 多视图 TTA）。"""

    def __init__(
        self,
        repo_root: Path,
        onnx_dir: Path | None = None,
        precision: str = "fp32",
        *,
        device: str = "0",
        sessions: dict[str, Any] | None = None,
        chars: list[str] | None = None,
    ):
        self.repo_root = Path(repo_root)
        self.precision = precision
        self.rec_cfg = dict(STAGE3_REC_CFG)

        if chars is not None:
            self.chars = list(chars)
        else:
            alpha_path = self.repo_root / "vendor/PaddleOCR/ppocr/utils/ppocr_keys_v1.txt"
            self.chars = alphabet(alpha_path)

        if sessions is not None:
            self.s1 = sessions["stage1"]
            self.s2 = sessions["stage2"]
            self.s3 = sessions["stage3"]
            self.active_providers = ["mock"]
            self.device = "mock"
        else:
            if onnx_dir is None:
                raise ValueError("必须提供 onnx_dir 或 sessions")
            import onnxruntime as ort

            onnx_dir = Path(onnx_dir)
            avail = ort.get_available_providers()
            use_cuda = device != "cpu" and "CUDAExecutionProvider" in avail
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
            self.s1 = ort.InferenceSession(str(onnx_dir / f"stage1_table_{precision}.onnx"), providers=providers)
            self.s2 = ort.InferenceSession(str(onnx_dir / f"stage2_rows_{precision}.onnx"), providers=providers)
            self.s3 = ort.InferenceSession(str(onnx_dir / f"stage3_rec_{precision}.onnx"), providers=providers)
            self.active_providers = list(self.s1.get_providers())
            self.device = "cuda:0" if self.active_providers and self.active_providers[0] == "CUDAExecutionProvider" else "cpu"

        self._s1_in = self.s1.get_inputs()[0].name
        self._s2_in = self.s2.get_inputs()[0].name
        self._s3_in = self.s3.get_inputs()[0].name

        # 惰性导入 V2 几何与图像增强函数；离线测试无 cv2 时退化为纯 PIL 恒等实现
        try:
            from v2 import infer_v2 as _v2
            self._clahe_rgb = _v2._clahe_rgb
            self._gamma_rgb = _v2._gamma_rgb
            self._sharpen_rgb = _v2._sharpen_rgb
            self._normalize_gb_text = _v2._normalize_gb_text
            self._try_decimal_nrv_repair = _v2._try_decimal_nrv_repair
            self._estimate_crop_tilt_deg = _v2._estimate_crop_tilt_deg
            self._warp_table_with_matrix = _v2._warp_table_with_matrix
            self._inv_project_bbox = _v2._inv_project_bbox
        except ImportError:
            self._clahe_rgb = lambda im: im
            self._gamma_rgb = lambda im, gamma=0.55: im
            self._sharpen_rgb = lambda im: im
            self._normalize_gb_text = _fallback_normalize_gb_text
            self._try_decimal_nrv_repair = lambda label, text, basis: text
            self._estimate_crop_tilt_deg = lambda crop_rgb: 0.0
            self._warp_table_with_matrix = self._simple_crop_matrix
            self._inv_project_bbox = self._simple_inv_project

    @staticmethod
    def _simple_crop_matrix(im_rgb: np.ndarray, roi: list[int], angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
        x0, y0, x1, y1 = roi
        crop = im_rgb[y0:y1, x0:x1]
        T = np.array([[1.0, 0.0, -float(x0)], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)
        return crop, T

    @staticmethod
    def _simple_inv_project(bbox_rect: list[float], H_mat: np.ndarray, orig_w: int, orig_h: int) -> list[int]:
        u0, v0, u1, v1 = bbox_rect
        tx, ty = float(H_mat[0, 2]), float(H_mat[1, 2])
        x0 = max(0, min(orig_w - 1, int(round(u0 - tx))))
        y0 = max(0, min(orig_h - 1, int(round(v0 - ty))))
        x1 = max(x0 + 1, min(orig_w, int(round(u1 - tx))))
        y1 = max(y0 + 1, min(orig_h, int(round(v1 - ty))))
        return [x0, y0, x1, y1]

    def _run_s1(self, img_rgb: np.ndarray, conf_th: float = 0.20) -> list[dict]:
        h, w = img_rgb.shape[:2]
        x, transform = letterbox_yolo(img_rgb, STAGE1_IMG_SIZE)
        raw = self.s1.run(None, {self._s1_in: x})[0]
        return decode_yolo_onnx(raw, transform, (w, h), num_classes=1, conf_thresh=conf_th, iou_thresh=0.50)

    def _run_s2(self, img_rgb: np.ndarray, conf_th: float = 0.18) -> list[dict]:
        h, w = img_rgb.shape[:2]
        x, transform = letterbox_yolo(img_rgb, STAGE2_IMG_SIZE)
        raw = self.s2.run(None, {self._s2_in: x})[0]
        return decode_yolo_onnx(raw, transform, (w, h), num_classes=len(LABELS), conf_thresh=conf_th, iou_thresh=0.55)

    def _rec_single(self, crop: Image.Image) -> tuple[str, float]:
        x = rec_input(rgb(crop), self.rec_cfg)
        probs = self.s3.run(None, {self._s3_in: x[None].astype(np.float32)})[0][0]
        return decode_ctc(probs, self.chars)

    def _recognize_tta(self, rect_im: Image.Image, bbox_rect: list[float], label: str, basis: str) -> tuple[str, float, bool]:
        rw, rh = rect_im.size
        u0, v0, u1, v1 = [int(round(v)) for v in bbox_rect]
        bh = max(12, v1 - v0)
        pad_y = max(2, int(round(bh * 0.07)))
        pad_x = max(3, int(round(bh * 0.10)))

        c_base = rect_im.crop((max(0, u0 - pad_x), max(0, v0 - pad_y), min(rw, u1 + pad_x), min(rh, v1 + pad_y)))
        c_tight = rect_im.crop((max(0, u0), max(0, v0), min(rw, u1), min(rh, v1)))
        c_clahe = self._clahe_rgb(c_base)

        views = [c_base, c_clahe, c_tight]
        candidates = []
        for idx, crop in enumerate(views):
            if crop.width < 8 or crop.height < 6:
                continue
            raw_txt, conf = self._rec_single(crop)
            txt = self._normalize_gb_text(label, raw_txt)
            txt = self._try_decimal_nrv_repair(label, txt, basis)
            v = validate(
                [{"row_label": label, "text": txt, "bbox": [0, 0, 100, 20], "det_conf": 0.99, "rec_conf": conf}],
                basis,
                {"det": 0.0, "rec": 0.0},
                use_delta=True,
            )[label]
            nrv_ok = bool(v.get("unit_ok") and v.get("delta") is not None and abs(v["delta"]) <= 1)
            has_unit = bool(v.get("unit_ok"))
            has_pct = v.get("percent") is not None
            score = (int(nrv_ok), int(has_unit and has_pct), int(has_unit), round(conf, 4), -idx)
            candidates.append((score, txt, float(conf), nrv_ok))
            if idx == 0 and nrv_ok and conf >= 0.90:
                return txt, float(conf), True

        if not any(c[3] for c in candidates) and c_base.width >= 8 and c_base.height >= 6:
            extra_views = [
                self._gamma_rgb(c_base, 0.52),
                self._sharpen_rgb(c_clahe),
                self._gamma_rgb(c_base, 1.55),
            ]
            for j, crop in enumerate(extra_views, start=len(views)):
                raw_txt, conf = self._rec_single(crop)
                txt = self._normalize_gb_text(label, raw_txt)
                txt = self._try_decimal_nrv_repair(label, txt, basis)
                v = validate(
                    [{"row_label": label, "text": txt, "bbox": [0, 0, 100, 20], "det_conf": 0.99, "rec_conf": conf}],
                    basis,
                    {"det": 0.0, "rec": 0.0},
                    use_delta=True,
                )[label]
                nrv_ok = bool(v.get("unit_ok") and v.get("delta") is not None and abs(v["delta"]) <= 1)
                has_unit = bool(v.get("unit_ok"))
                has_pct = v.get("percent") is not None
                score = (int(nrv_ok), int(has_unit and has_pct), int(has_unit), round(conf, 4), -j)
                candidates.append((score, txt, float(conf), nrv_ok))

        if not candidates:
            return "", 0.0, False
        candidates.sort(key=lambda t: t[0], reverse=True)
        _, best_txt, best_conf, best_ok = candidates[0]
        return best_txt, best_conf, best_ok

    def _detect_table_rois(self, im_rgb: np.ndarray) -> list[list[int]]:
        H, W = im_rgb.shape[:2]
        rois: list[list[int]] = []

        def _add_dets(dets: list[dict], pad_x_r: float, pad_y_r: float):
            for d in dets[:2]:
                x0, y0, x1, y1 = d["bbox"]
                bw, bh = x1 - x0, y1 - y0
                px, py = bw * pad_x_r, bh * pad_y_r
                rois.append([
                    max(0, int(round(x0 - px))),
                    max(0, int(round(y0 - py))),
                    min(W, int(round(x1 + px))),
                    min(H, int(round(y1 + py * 1.25))),
                ])

        _add_dets(self._run_s1(im_rgb, conf_th=0.20), 0.10, 0.12)
        if not rois:
            cl = np.asarray(self._clahe_rgb(Image.fromarray(im_rgb)))
            _add_dets(self._run_s1(cl, conf_th=0.15), 0.12, 0.14)
        if not rois:
            rois.append([0, 0, W, H])
        return rois

    def _detect_rows_in_rect(self, rect_rgb: np.ndarray) -> dict[str, dict]:
        best_by_cls: dict[str, dict] = {}

        def _merge(img_arr: np.ndarray, conf_th: float):
            for d in self._run_s2(img_arr, conf_th=conf_th):
                lbl = LABELS[d["cls"]]
                c = d["det_conf"]
                if lbl not in best_by_cls or c > best_by_cls[lbl]["det_conf"]:
                    best_by_cls[lbl] = {"row_label": lbl, "bbox_rect": d["bbox"], "det_conf": c}

        _merge(rect_rgb, conf_th=0.18)
        if len(best_by_cls) < 3:
            cl = np.asarray(self._clahe_rgb(Image.fromarray(rect_rgb)))
            _merge(cl, conf_th=0.12)
        if len(best_by_cls) < 3:
            _merge(rect_rgb, conf_th=0.08)
        return best_by_cls

    def _tighten_row_boxes(self, rows_map: dict[str, dict], rect_w: int, rect_h: int) -> dict[str, dict]:
        if "energy_row" not in rows_map or "protein_row" not in rows_map:
            return rows_map
        eb = rows_map["energy_row"]["bbox_rect"]
        pb = rows_map["protein_row"]["bbox_rect"]
        ye = 0.5 * (eb[1] + eb[3])
        yp = 0.5 * (pb[1] + pb[3])
        pitch = yp - ye
        if pitch < 14.0 or pitch > rect_h * 0.45:
            return rows_map

        xs0 = sorted(r["bbox_rect"][0] for r in rows_map.values())
        xs1 = sorted(r["bbox_rect"][2] for r in rows_map.values())
        med_x0 = xs0[len(xs0) // 2]
        med_x1 = xs1[len(xs1) // 2]
        med_w = max(med_x1 - med_x0, 1.0)

        out = {}
        max_h = pitch * 1.14
        target_h = pitch * 1.04
        for lbl, item in rows_map.items():
            u0, v0, u1, v1 = [float(v) for v in item["bbox_rect"]]
            bh = v1 - v0
            yc = 0.5 * (v0 + v1)
            if bh > max_h:
                v0 = max(0.0, yc - 0.5 * target_h)
                v1 = min(float(rect_h), yc + 0.5 * target_h)
            if (u1 - u0) > med_w * 1.18:
                if u0 < med_x0 - med_w * 0.10:
                    u0 = med_x0
                if u1 > med_x1 + med_w * 0.10:
                    u1 = med_x1
            out[lbl] = {**item, "bbox_rect": [u0, v0, u1, v1]}
        return out

    def _eval_candidate(self, im_rgb: np.ndarray, roi: list[int], angle_deg: float, basis: str):
        orig_h, orig_w = im_rgb.shape[:2]
        rect_rgb, H_mat = self._warp_table_with_matrix(im_rgb, roi, angle_deg)
        rows_map = self._detect_rows_in_rect(rect_rgb)
        rh, rw = rect_rgb.shape[:2]
        rows_map = self._tighten_row_boxes(rows_map, rw, rh)
        rect_im = Image.fromarray(rect_rgb)
        preds = []
        nrv_ok_cnt = 0
        det_sum = 0.0
        for lbl in LABELS:
            if lbl not in rows_map:
                continue
            item = rows_map[lbl]
            text, rec_conf, nrv_ok = self._recognize_tta(rect_im, item["bbox_rect"], lbl, basis)
            proj_box = list(item["bbox_rect"])
            if abs(angle_deg) >= 3.0:
                bh = proj_box[3] - proj_box[1]
                shrink = bh * min(0.18, abs(angle_deg) * 0.012)
                proj_box[1] += shrink
                proj_box[3] -= shrink
            orig_bbox = self._inv_project_bbox(proj_box, H_mat, orig_w, orig_h)
            nrv_ok_cnt += int(nrv_ok)
            det_sum += float(item["det_conf"])
            preds.append({
                "row_label": lbl,
                "bbox": orig_bbox,
                "det_conf": item["det_conf"],
                "text": text,
                "rec_conf": rec_conf,
            })
        clean_width_bonus = 1
        if len(preds) >= 2 and "energy_row" in rows_map and "protein_row" in rows_map:
            eb, pb = rows_map["energy_row"]["bbox_rect"], rows_map["protein_row"]["bbox_rect"]
            pitch = max(10.0, 0.5 * (pb[1] + pb[3]) - 0.5 * (eb[1] + eb[3]))
            max_ratio = max((r["bbox_rect"][2] - r["bbox_rect"][0]) / pitch for r in rows_map.values())
            if max_ratio > 14.5:
                clean_width_bonus = 0
        zero_bonus = 1 if abs(angle_deg) < 1e-3 else 0
        score = (nrv_ok_cnt, clean_width_bonus, len(preds), zero_bonus, round(det_sum, 4))
        return score, preds, nrv_ok_cnt, clean_width_bonus

    def predict(self, image: Any, basis: str = "100g") -> list[dict]:
        im = rgb(image)
        im_rgb = np.asarray(im)
        H, W = im_rgb.shape[:2]
        rois = self._detect_table_rois(im_rgb)

        primary_roi = rois[0]
        best_score, best_preds, best_nrv, best_clean = self._eval_candidate(im_rgb, primary_roi, 0.0, basis)
        if best_nrv == 3 and len(best_preds) == 3 and best_clean == 1:
            return best_preds

        crop_rgb = im_rgb[primary_roi[1]:primary_roi[3], primary_roi[0]:primary_roi[2]]
        tilt_deg = self._estimate_crop_tilt_deg(crop_rgb)
        extra_trials: list[tuple[list[int], float]] = []
        rw = primary_roi[2] - primary_roi[0]
        extra_trials.append(([min(W - 40, primary_roi[0] + int(rw * 0.14)), primary_roi[1], primary_roi[2], primary_roi[3]], 0.0))
        for r in rois[1:]:
            extra_trials.append((r, 0.0))
        if primary_roi != [0, 0, W, H]:
            extra_trials.append(([0, 0, W, H], 0.0))
        if abs(tilt_deg) >= 3.0:
            extra_trials.append((primary_roi, tilt_deg))
            extra_trials.append((primary_roi, -tilt_deg))
        for ang in (-4.0, 4.0, -8.0, 8.0, -14.0, 14.0, -24.0, 24.0):
            extra_trials.append((primary_roi, ang))

        for r, ang in extra_trials:
            sc, pr, nrv, clean = self._eval_candidate(im_rgb, r, ang, basis)
            if sc > best_score:
                best_score, best_preds, best_nrv, best_clean = sc, pr, nrv, clean
            if best_nrv == 3 and len(best_preds) == 3 and best_clean == 1:
                return best_preds

        if best_nrv < 2:
            for ang in (90.0, 180.0, 270.0):
                sc, pr, nrv, clean = self._eval_candidate(im_rgb, primary_roi, ang, basis)
                if sc > best_score:
                    best_score, best_preds, best_nrv, best_clean = sc, pr, nrv, clean
                if best_nrv == 3:
                    break
        return best_preds


def _bench_predictor(
    predictor: Any,
    repo_root: Path,
    gt: list[dict],
    thresholds: dict,
    img_root: Path | None,
    *,
    warmup: int = 2,
) -> tuple[dict, float, float, list[dict]]:
    images = []
    for rec in gt:
        rel_path = Path(rec["path"])
        p = (img_root / rel_path.name) if img_root else (repo_root / rel_path)
        if not p.is_file():
            p = repo_root / rel_path
        images.append(rgb(p))

    for idx in range(min(warmup, len(images))):
        predictor.predict(images[idx], basis=gt[idx].get("basis") or "100g")

    records = []
    latencies = []
    norm_fn = getattr(predictor, "_normalize_gb_text", _fallback_normalize_gb_text)
    for rec, im in zip(gt, images):
        t0 = perf_counter()
        preds = predictor.predict(im, basis=rec.get("basis") or "100g")
        latencies.append((perf_counter() - t0) * 1000.0)
        ocr_gt = {}
        for row in rec["rows"]:
            txt, _ = predictor._rec_single(im.crop(row["bbox"]))
            ocr_gt[row["row_label"]] = norm_fn(row["row_label"], txt)
        records.append({**rec, "predictions": preds, "ocr": ocr_gt})

    metrics = evaluate(records, thresholds)
    lat_sorted = sorted(latencies)
    med = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(math.ceil(0.95 * len(lat_sorted))) - 1)] if lat_sorted else 0.0
    return metrics, round(med, 2), round(p95, 2), records


def summarize_onnx_benchmark(variants: dict[str, dict]) -> dict[str, dict]:
    """相对 V2_native 计算各变体的体积缩减百分比、时延加速比与准确率差分。"""
    base = variants.get("V2_native")
    summary: dict[str, dict] = {}
    for name, item in variants.items():
        row = dict(item)
        if base is not None:
            base_size = float(base.get("size_mb") or 0.0)
            cur_size = float(item.get("size_mb") or 0.0)
            row["size_reduction_pct"] = (
                round(100.0 * (base_size - cur_size) / base_size, 2) if base_size > 0 else 0.0
            )
            base_med = float(base.get("median_ms") or 0.0)
            cur_med = float(item.get("median_ms") or 0.0)
            row["median_speedup_pct"] = (
                round(100.0 * (base_med - cur_med) / base_med, 2) if base_med > 0 else 0.0
            )
            row["median_speedup_x"] = round(base_med / cur_med, 2) if cur_med > 0 else 0.0

            base_p95 = float(base.get("p95_ms") or 0.0)
            cur_p95 = float(item.get("p95_ms") or 0.0)
            row["p95_speedup_pct"] = (
                round(100.0 * (base_p95 - cur_p95) / base_p95, 2) if base_p95 > 0 else 0.0
            )
            row["p95_speedup_x"] = round(base_p95 / cur_p95, 2) if cur_p95 > 0 else 0.0

            base_e2e = float((base.get("end_to_end") or {}).get("percent") or 0.0)
            cur_e2e = float((item.get("end_to_end") or {}).get("percent") or 0.0)
            row["delta_e2e_pp"] = round(cur_e2e - base_e2e, 2)
        summary[name] = row
    return summary


def write_benchmark_csv(report: dict, csv_path: Path):
    """输出简洁、可直接粘贴到课程报告的 Lab 4 ONNX 对照 CSV。"""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "variant",
        "size_mb",
        "size_reduction_pct",
        "median_ms",
        "median_speedup_pct",
        "median_speedup_x",
        "p95_ms",
        "p95_speedup_pct",
        "end_to_end_pct",
        "end_to_end_display",
        "delta_e2e_pp",
        "gt_ocr_pct",
        "gt_ocr_display",
        "map_50",
        "missed",
        "false_positives",
    ]
    variants = report.get("variants") or {}
    with csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for name, v in variants.items():
            e2e = v.get("end_to_end") or {}
            rec = v.get("recognition") or {}
            writer.writerow({
                "variant": name,
                "size_mb": round(float(v.get("size_mb") or 0.0), 2),
                "size_reduction_pct": v.get("size_reduction_pct", 0.0),
                "median_ms": v.get("median_ms", 0.0),
                "median_speedup_pct": v.get("median_speedup_pct", 0.0),
                "median_speedup_x": v.get("median_speedup_x", 1.0),
                "p95_ms": v.get("p95_ms", 0.0),
                "p95_speedup_pct": v.get("p95_speedup_pct", 0.0),
                "end_to_end_pct": round(float(e2e.get("percent") or 0.0), 2),
                "end_to_end_display": e2e.get("display", ""),
                "delta_e2e_pp": v.get("delta_e2e_pp", 0.0),
                "gt_ocr_pct": round(float(rec.get("percent") or 0.0), 2),
                "gt_ocr_display": rec.get("display", ""),
                "map_50": round(float(v.get("map_50") or 0.0), 4),
                "missed": v.get("missed", 0),
                "false_positives": v.get("false_positives", 0),
            })


def _variant_record(metrics: dict, med_ms: float, p95_ms: float, stage_sizes: dict[str, float], device: str) -> dict:
    return {
        "device": device,
        "size_mb": round(sum(stage_sizes.values()), 3),
        "stage_sizes_mb": {k: round(v, 3) for k, v in stage_sizes.items()},
        "median_ms": med_ms,
        "p95_ms": p95_ms,
        "end_to_end": metrics["end_to_end"],
        "recognition": metrics["recognition"],
        "map_50": round(float(metrics["map_50"] or 0.0), 4),
        "correct": metrics["correct"],
        "total": metrics["total"],
        "missed": metrics["missed"],
        "false_positives": metrics["false_positives"],
        "primary": metrics["primary"],
        "groups": metrics["groups"],
    }


def run_export_and_benchmark(
    repo_root: Path,
    weights_dir: Path,
    out_dir: Path,
    split: str,
    img_root: Path | None,
    report_out: Path,
    *,
    csv_out: Path | None = None,
    precisions: tuple[str, ...] = ("fp32", "fp16"),
    device: str = "0",
    skip_export: bool = False,
    skip_native: bool = False,
) -> dict:
    repo_root = Path(repo_root)
    weights_dir = Path(weights_dir)
    out_dir = Path(out_dir)
    report_out = Path(report_out)
    csv_out = Path(csv_out) if csv_out is not None else report_out.with_suffix(".csv")

    export_manifest: dict[str, Any] = {}
    if not skip_export:
        export_manifest = export_all_v2_onnx(
            repo_root, weights_dir, out_dir, precisions=precisions, device=device
        )

    gt_path = repo_root / f"data_assets/ground_truth_eval/{split}.json"
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    thresholds = json.loads((repo_root / "registry/thresholds.json").read_text(encoding="utf-8"))

    variants: dict[str, dict] = {}
    errors: dict[str, str] = dict(export_manifest.get("fp16_errors") or {})

    if not skip_native:
        from v2.infer_v2 import V2Predictor

        native_sizes = {
            "stage1_table": file_size_mb(weights_dir / "stage1_table.pt"),
            "stage2_rows": file_size_mb(weights_dir / "stage2_rows.pt"),
            "stage3_rec": file_size_mb(weights_dir / "stage3_rec.pdparams"),
        }
        native_pred = V2Predictor(repo_root, weights_dir, device=device)
        m_nat, med_nat, p95_nat, _ = _bench_predictor(native_pred, repo_root, gt, thresholds, img_root)
        variants["V2_native"] = _variant_record(m_nat, med_nat, p95_nat, native_sizes, f"cuda:{device}" if device != "cpu" else "cpu")
        del native_pred
        gc.collect()

    for prec in precisions:
        req_files = {
            "stage1_table": out_dir / f"stage1_table_{prec}.onnx",
            "stage2_rows": out_dir / f"stage2_rows_{prec}.onnx",
            "stage3_rec": out_dir / f"stage3_rec_{prec}.onnx",
        }
        if not all(p.is_file() for p in req_files.values()):
            errors[f"V2_onnx_{prec}"] = f"缺少 {prec} 导出文件，跳过评测"
            continue
        try:
            onnx_sizes = {k: file_size_mb(p) for k, p in req_files.items()}
            onnx_pred = V2OnnxPredictor(repo_root, out_dir, precision=prec, device=device)
            m_ox, med_ox, p95_ox, _ = _bench_predictor(onnx_pred, repo_root, gt, thresholds, img_root)
            variants[f"V2_onnx_{prec}"] = _variant_record(m_ox, med_ox, p95_ox, onnx_sizes, onnx_pred.device)
            del onnx_pred
            gc.collect()
        except Exception as exc:
            errors[f"V2_onnx_{prec}"] = f"{type(exc).__name__}: {exc}"

    summarized = summarize_onnx_benchmark(variants)
    report = {
        "benchmark": "V2_three_stage_onnx_compression",
        "split": split,
        "images": len(gt),
        "onnx_dir": str(out_dir),
        "export_manifest": export_manifest,
        "variants": summarized,
        "errors": errors,
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_benchmark_csv(report, csv_out)

    print(f"\n============= V2 ONNX BENCHMARK ({split}) =============")
    for name, v in summarized.items():
        print(
            f"{name:14s} | size={v['size_mb']:6.2f}MB ({v.get('size_reduction_pct', 0.0):+6.2f}%) "
            f"| med={v['median_ms']:6.1f}ms ({v.get('median_speedup_pct', 0.0):+6.2f}%) "
            f"| P95={v['p95_ms']:7.1f}ms | E2E={v['end_to_end']['display']} | mAP={v['map_50']:.4f}"
        )
    if errors:
        print("Errors:", errors)
    print(f"Saved JSON: {report_out}\nSaved CSV:  {csv_out}")
    print("=======================================================\n", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["val_fixed", "locked_test"], default="locked_test")
    parser.add_argument("--img-root", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, required=True)
    parser.add_argument("--csv-out", type=Path, default=None)
    parser.add_argument("--precisions", default="fp32,fp16")
    parser.add_argument("--device", default="0")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--skip-native", action="store_true")
    args = parser.parse_args()

    precs = tuple(p.strip().lower() for p in args.precisions.split(",") if p.strip())
    run_export_and_benchmark(
        repo_root=args.repo,
        weights_dir=args.weights,
        out_dir=args.out_dir,
        split=args.split,
        img_root=args.img_root,
        report_out=args.report_out,
        csv_out=args.csv_out,
        precisions=precs,
        device=args.device,
        skip_export=args.skip_export,
        skip_native=args.skip_native,
    )


if __name__ == "__main__":
    main()
