"""共享图像预处理与后处理。只有加载模型时才导入框架，模块本身不下载或训练。"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
from threading import RLock

from PIL import Image

LABELS = ("energy_row", "protein_row", "sodium_row")
NAMES = ("能量", "蛋白质", "钠")
_COLD_LOCK = RLock()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for buf in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(buf)
    return digest.hexdigest()


def checked(root, ref):
    root = Path(root).resolve()
    path = (root / ref["path"]).resolve()
    if not path.is_relative_to(root) or not path.is_file() or sha256(path) != ref["sha256"]:
        raise ValueError(f"文件缺失、越界或摘要不符 {ref['path']}")
    return path


def rgb(image):
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    with Image.open(image) as im:
        return im.convert("RGB")


def group_tokens(blocks):
    """按文字块长边的中位方向投影聚类。无法确认字段名时留空。"""
    tokens, slopes = [], []
    for quad, (text, score) in blocks or []:
        if len(quad) != 4 or not text.strip():
            continue
        xs, ys = zip(*quad)
        width, height = max(xs) - min(xs), max(ys) - min(ys)
        if min(width, height) <= 0:
            continue
        if xs[1] - xs[0] > 0:
            slopes.append((ys[1] - ys[0]) / (xs[1] - xs[0]))
        tokens.append((list(xs), list(ys), text.strip(), float(score)))
    slope = statistics.median(slopes) if slopes else 0
    lines = []
    for xs, ys, text, score in sorted(tokens, key=lambda t: min(t[0])):
        projected = [y - slope * x for x, y in zip(xs, ys)]
        center, height = statistics.mean(projected), max(projected) - min(projected)
        point = (center, height, [min(xs), min(ys), max(xs), max(ys)], text, score)
        if lines:
            row = min(lines, key=lambda r: abs(r[-1][0] - center))
            if abs(row[-1][0] - center) <= 0.55 * min(height, row[-1][1]):
                row.append(point)
                continue
        lines.append([point])
    rows = []
    for line in lines:
        text = " ".join(i[3] for i in line)
        matches = [i for i, name in enumerate(NAMES) if text.replace(" ", "").startswith(name)]
        if len(matches) != 1:
            continue
        xs, ys, xe, ye = zip(*(p[2] for p in line))
        rows.append(dict(row_label=LABELS[matches[0]], text=text,
                         bbox=list(map(round, (min(xs), min(ys), max(xe), max(ye)))),
                         det_conf=None, rec_conf=min(p[4] for p in line)))
    return sorted(rows, key=lambda row: row["bbox"][1])


@lru_cache(maxsize=1)
def _cold_ocr():
    import importlib.util
    if importlib.util.find_spec("paddleocr") is None:
        from core.trial_ocr import TrialOCR
        return TrialOCR()
    os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
    from paddleocr import PaddleOCR
    return PaddleOCR(lang="ch", ocr_version="PP-OCRv4", use_angle_cls=False,
                     use_gpu=os.getenv("NUTRILOOP_COLD_GPU") == "1", show_log=False)


def cold_predict(image):
    import numpy as np
    im = rgb(image)
    with _COLD_LOCK:
        engine = _cold_ocr()
        if hasattr(engine, "predict"):
            return engine.predict(im)
        bgr = np.ascontiguousarray(np.asarray(im)[:, :, ::-1])
        result = engine.ocr(bgr, cls=False)
    return group_tokens(result[0] if result else [])


def alphabet(path):
    # PaddleOCR CTC 索引 0 为 blank，use_space_char=True 会在末尾添加空格。
    chars = Path(path).read_text(encoding="utf-8").splitlines()
    return [""] + chars + [" "]


def det_input(image, size):
    import numpy as np
    w, h = image.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    dx, dy = (size - nw) // 2, (size - nh) // 2
    square = Image.new("RGB", (size, size), (114, 114, 114))
    square.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (dx, dy))
    tensor = np.asarray(square, dtype=np.float32).transpose(2, 0, 1) / 255
    return np.ascontiguousarray(tensor), (nw / w, nh / h, dx, dy)


def rec_input(image, rec):
    import numpy as np
    h, w = rec["height"], rec["width"]
    rw = min(w, max(1, math.ceil(h * image.width / image.height)))
    img = image.resize((rw, h), Image.Resampling.BILINEAR)
    array = np.asarray(img, dtype=np.float32)[:, :, ::-1].transpose(2, 0, 1)
    tensor = np.zeros((3, h, w), dtype=np.float32)
    tensor[:, :, :rw] = array / 127.5 - 1
    return tensor


def decode_ctc(probs, chars):
    import numpy as np
    if probs.ndim != 2 or probs.shape[1] != len(chars) or not np.isfinite(probs).all():
        raise ValueError("OCR 输出格式、字典或数值异常")
    last, text, scores = -1, [], []
    for row in probs:
        index = int(row.argmax())
        if index and index != last:
            text.append(chars[index])
            scores.append(float(row[index]))
        last = index
    return "".join(text), statistics.mean(scores) if scores else 0.0


def overlap(a, b):
    x0, y0, x1, y1 = a
    u0, v0, u1, v1 = b
    area = max(0, min(x1, u1) - max(x0, u0)) * max(0, min(y1, v1) - max(y0, v0))
    return area / max((x1-x0)*(y1-y0) + (u1-u0)*(v1-v0) - area, 1)


def decode_yolo(pred, transform, wh, det):
    """v8 输出 [1,4+C,N]。按类 NMS，保留真实多框供红灯与误检统计。"""
    import numpy as np
    if pred.ndim != 3 or pred.shape[:2] != (1, 4+len(LABELS)) or not np.isfinite(pred).all():
        raise ValueError("YOLO 输出格式或数值异常")
    sx, sy, dx, dy = transform
    W, H = wh
    candidates = pred[0].T
    ids = candidates[:, 4:].argmax(1)
    scores = candidates[:, 4:].max(1)
    keep = []
    for i in scores.argsort()[::-1]:
        if scores[i] < det["confidence_floor"] or len(keep) >= det["max_boxes"]:
            break
        x, y, w, h = map(float, candidates[i, :4])
        box = [max(0, round((x-w/2-dx)/sx)), max(0, round((y-h/2-dy)/sy)),
               min(W, round((x+w/2-dx)/sx)), min(H, round((y+h/2-dy)/sy))]
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        label = LABELS[ids[i]]
        if any(r["row_label"] == label and overlap(box, r["bbox"]) > det["nms_iou"] for r in keep):
            continue
        keep.append(dict(row_label=label, bbox=box, det_conf=float(scores[i])))
    return keep


def make_rec(root, arch, num_classes, checkpoint, initial=False):
    """构造 PP-OCRv4 真实推理路径。只保留 backbone 和 CTC 分支，跳过训练辅助头。"""
    import paddle
    import yaml
    src = str(Path(root).resolve() / "vendor/PaddleOCR")
    if src not in sys.path:
        sys.path.insert(0, src)
    from ppocr.modeling.architectures import build_model
    cfg = yaml.safe_load(Path(arch).read_text(encoding="utf-8"))["Architecture"]
    cfg["Head"]["out_channels_list"] = {"CTCLabelDecode": num_classes, "NRTRLabelDecode": num_classes + 3}
    base = build_model(cfg)

    class Recognizer(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.backbone = base.backbone
            self.ctc_encoder = base.head.ctc_encoder
            self.ctc_head = base.head.ctc_head

        def forward(self, x):
            return self.ctc_head(self.ctc_encoder(self.backbone(x)))

    model = Recognizer()
    source = paddle.load(str(checkpoint))
    state = {}
    for key, expected in model.state_dict().items():
        key0 = "head." + key if initial and key.startswith("ctc_") else key
        choices = [key0, "Student." + key0] if initial else [key0]
        match = next((k for k in choices if k in source), None)
        if match is None or tuple(source[match].shape) != tuple(expected.shape):
            raise ValueError(f"PP-OCRv4 参数缺失或形状不匹配 {key0}")
        state[key] = source[match]
    model.set_state_dict(state)
    return model


def make_det():
    from ultralytics.nn.tasks import DetectionModel
    net = DetectionModel("yolov8n.yaml", nc=len(LABELS), verbose=False)
    net.names = dict(enumerate(LABELS))
    return net


class Predictor:
    """原生模型和 ONNX 模型共用输入、解码、裁剪与坐标系。"""

    def __init__(self, root, record, config, paths):
        self.version = record["model_version"]
        self.backend = record["backend"]
        self.config = config
        self.chars = alphabet(checked(root, config["initial"]["alphabet"]))
        if self.backend == "native":
            os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
            import torch
            import paddle
            self.device = "cuda:0"
            if not torch.cuda.is_available() or not paddle.is_compiled_with_cuda():
                raise RuntimeError("原生版本需要 CUDA。可在支持的设备上使用导出的 ONNX FP32 版。")
            paddle.set_device("gpu:0")
            self.det = make_det()
            self.det.load_state_dict(torch.load(paths["det"], map_location="cpu", weights_only=True))
            self.det.to(self.device).eval()
            self.rec = make_rec(root, checked(root, config["initial"]["architecture"]),
                                len(self.chars), paths["rec"])
            self.rec.eval()
        else:
            import onnxruntime as ort
            if self.backend not in ("onnx_fp32", "onnx_fp16"):
                raise ValueError(f"未知推理后端 {self.backend}")
            gpu = "CUDAExecutionProvider" in ort.get_available_providers()
            if not gpu and self.backend == "onnx_fp16":
                raise RuntimeError("FP16 需要 ONNX Runtime CUDA provider")
            self.device = "cuda:0" if gpu else "cpu"
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
            self.det, self.rec = (ort.InferenceSession(str(paths[k]), providers=providers) for k in ("det", "rec"))
            if any(m.get_providers()[0] != providers[0] for m in (self.det, self.rec)):
                raise RuntimeError("ONNX Runtime 后端加载失败，禁止悄悄切换设备")

    def _forward(self, field, batch):
        net = getattr(self, field)
        if self.backend != "native":
            return net.run(None, {net.get_inputs()[0].name: batch})[0]
        if field == "det":
            import torch
            with torch.inference_mode():
                return net(torch.from_numpy(batch).to(self.device))[0].cpu().numpy()
        import paddle
        with paddle.no_grad():
            return net(paddle.to_tensor(batch)).numpy()

    def recognize(self, crop):
        x = rec_input(rgb(crop), self.config["rec"])
        return decode_ctc(self._forward("rec", x[None])[0], self.chars)

    def predict(self, image):
        im = rgb(image)
        det = self.config["det"]
        x, transform = det_input(im, det["size"])
        rows = decode_yolo(self._forward("det", x[None]), transform, im.size, det)
        for row in rows:
            row["text"], row["rec_conf"] = self.recognize(im.crop(row["bbox"]))
        return rows


def load_model(root, version):
    root = Path(root)
    registry = json.loads((root / "registry/model_registry.json").read_text(encoding="utf-8"))
    entry = registry[version]
    if entry["model_version"] != version:
        raise ValueError("模型版本与注册项不一致")
    cfg = checked(root, {"path": entry["train_config_path"], "sha256": entry["config_sha256"]})
    paths = {k: checked(root, entry["weights"][k]) for k in ("det", "rec")}
    return Predictor(root, entry, json.loads(cfg.read_text(encoding="utf-8")), paths)
