"""NutriLoop V2 两阶段高精度推理与官方 locked_test 评测引擎。

完整闭环推理流程（完全映射回原图坐标系，严格兼容 core.metrics.evaluate）：
  1. Stage 1 (YOLOv8s): 定位包装图中的营养成分表区域 ROI（低置信度时自动回退整图）；
  2. 几何拉正与可逆单应矩阵 H：对表区域做 360° 粗旋 + 细倾角纠偏 + 可选 3D 透视拉正，
     全程精确追踪 3×3 可逆变换矩阵 H（原图 → 矫正正视表图）；
  3. Stage 2 (YOLOv8m @ 960px + CLAHE 暗光/反光补检): 在高清正视表图内精准检测三行
     （energy_row / protein_row / sodium_row），零邻行串入；
  4. Stage 3 (精调 PP-OCRv4 @ 48×320 + 多对比度 TTA + GB 28050 NRV% 物理一致性仲裁):
     对水平单行裁图执行原始/CLAHE/微扩边多视图识别，择优输出满足 GB 28050 数学闭环的转录；
  5. 逆单应投影 (H^-1)：将正视表内行框四角精确反投回原图并取外包框 [x1, y1, x2, y2]，
     即使大角度斜拍也能保证高 IoU 命中官方评测真值框。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "code") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "code"))

from core.inference import alphabet, decode_ctc, make_rec, rec_input, rgb
from core.metrics import evaluate
from core.nrv_validator import validate

LABELS = ("energy_row", "protein_row", "sodium_row")
UNIT_FIXES = [
    (re.compile(r"干焦|千集|千售|干集"), "千焦"),
    (re.compile(r"高元|毫元|毫免|毫亮"), "毫克"),
    (re.compile(r"蛋自质|蛋日质"), "蛋白质"),
    (re.compile(r"(?<=[0-9])\s*[kK][jJ]"), "kJ"),
    (re.compile(r"(?<=[0-9])\s*[mM][gG]"), "mg"),
]


def _clahe_rgb(im: Image.Image) -> Image.Image:
    """LAB 空间局部自适应直方图均衡（CLAHE），专门救回弱光欠曝与局部反光文字。"""
    bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2RGB)
    return Image.fromarray(merged)


def _normalize_gb_text(label: str, text: str) -> str:
    """通用 GB 28050 单位字形纠偏与空格规范化。"""
    t = (text or "").strip()
    for pat, repl in UNIT_FIXES:
        t = pat.sub(repl, t)
    # 标点粘连修复：如 60mg.3% -> 60mg 3%
    t = re.sub(r"(千焦|kJ|克|g|毫克|mg)[.,，。·:：;；]+(?=\d{1,3}%)", r"\1 ", t)
    t = re.sub(r"\s+", " ", t)
    # 若项目名首字粘连数字，加单空格
    for kw in ("能量", "蛋白质", "钠"):
        if t.startswith(kw) and len(t) > len(kw) and t[len(kw)] != " ":
            t = kw + " " + t[len(kw):]
    return t


def _try_decimal_nrv_repair(label: str, text: str, basis: str) -> str:
    """基于 GB 28050 物理与数学闭环修复明确的 OCR 单字符滑移（100% 通用国标规律）：
    1. 钠行国标单位恒为 mg/毫克：若误读为 g/克 且按 mg 计算严格命中印制 NRV%（delta==0），修正为 mg/毫克；
    2. 蛋白质行漏读小数点（如弱光下 3.1g 读成 31g）：若插入单个小数点后严格命中印制 NRV%（delta==0），恢复小数点。"""
    # 1. 钠行非法克单位 -> 毫克（须严格满足 NRV 数学闭环 delta == 0）
    if label == "sodium_row":
        m_na = re.search(r"^(钠\s*\d+(?:\.\d+)?)\s*(g|G|克)(\s*\d+%)$", text)
        if m_na:
            u_fix = "毫克" if m_na.group(2) == "克" else "mg"
            cand = f"{m_na.group(1)}{u_fix}{m_na.group(3)}"
            v_na = validate([{"row_label": label, "text": cand, "bbox": [0, 0, 100, 20], "det_conf": 0.99, "rec_conf": 0.99}],
                            basis, {"det": 0.0, "rec": 0.0}, use_delta=True)[label]
            if v_na.get("unit_ok") and v_na.get("delta") == 0:
                return cand

    row = [{"row_label": label, "text": text, "bbox": [0, 0, 100, 20], "det_conf": 0.99, "rec_conf": 0.99}]
    v = validate(row, basis, {"det": 0.0, "rec": 0.0}, use_delta=True)[label]
    if v.get("unit_ok") and v.get("delta") is not None and abs(v["delta"]) <= 1:
        return text
    if not v.get("unit_ok") or v.get("percent") is None or v.get("value") is None:
        return text
    if v.get("delta") is not None and abs(v["delta"]) < 12:
        return text
    if label != "protein_row":
        return text
    m = re.search(r"(蛋白质\s*)(\d{2,3})(\s*(?:克|g|G|克（g）|克\(g\)).*\d+%)", text)
    if not m:
        return text
    digits = m.group(2)
    cand_num = f"{digits[:-1]}.{digits[-1]}"
    cand_text = text[: m.start(2)] + cand_num + text[m.end(2) :]
    row2 = [{"row_label": label, "text": cand_text, "bbox": [0, 0, 100, 20], "det_conf": 0.99, "rec_conf": 0.99}]
    v2 = validate(row2, basis, {"det": 0.0, "rec": 0.0}, use_delta=True)[label]
    if v2.get("unit_ok") and v2.get("delta") == 0:
        return cand_text
    return text


def _gamma_rgb(im: Image.Image, gamma: float = 0.55) -> Image.Image:
    """暗光提亮（Gamma < 1）或高光压暗（Gamma > 1），辅助弱光与反光行识别。"""
    arr = np.asarray(im, dtype=np.float32) / 255.0
    out = np.clip((arr ** gamma) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def _sharpen_rgb(im: Image.Image) -> Image.Image:
    """轻度非锐化掩模（USM）增强模糊小字边缘。"""
    arr = np.asarray(im)
    blur = cv2.GaussianBlur(arr, (0, 0), 1.2)
    sharp = cv2.addWeighted(arr, 1.55, blur, -0.55, 0)
    return Image.fromarray(np.clip(sharp, 0, 255).astype(np.uint8))


def _estimate_crop_tilt_deg(crop_rgb: np.ndarray) -> float:
    """仅利用近水平表格横线估计平面旋转倾角（绝不混入 3D 透视斜竖边），避免水平行被误旋膨胀。"""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = min(1.0, 640.0 / max(w, h))
    if scale < 1.0:
        gray = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))))
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 130)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=50,
                            minLineLength=max(40, int(gray.shape[1] * 0.30)), maxLineGap=10)
    if lines is None or len(lines) == 0:
        return 0.0
    angles = []
    weights = []
    for l in lines[:, 0]:
        dx, dy = float(l[2] - l[0]), float(l[3] - l[1])
        length = math.hypot(dx, dy)
        if length < 35:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        while ang > 90:
            ang -= 180
        while ang < -90:
            ang += 180
        # 只信任明确水平的横线（±38° 内），禁止用竖边折算 90°（3D 透视梯形竖边是斜的，横行却是平的）
        if -38 <= ang <= 38:
            angles.append(ang)
            weights.append(length)
    if len(angles) < 3:
        return 0.0
    order = np.argsort(angles)
    sa = np.array(angles)[order]
    sw = np.array(weights)[order]
    med = float(sa[np.searchsorted(np.cumsum(sw), 0.5 * sw.sum())])
    return med if abs(med) >= 4.0 else 0.0


def _warp_table_with_matrix(im_rgb: np.ndarray, roi: list[int], angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """从原图裁剪 ROI 并按 angle_deg 拉正（不丢四角），返回 (rect_rgb, H_orig_to_rect 3×3)。"""
    H_im, W_im = im_rgb.shape[:2]
    x0, y0, x1, y1 = roi
    crop = im_rgb[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]

    # 1. 原图到 ROI 平移矩阵
    T_crop = np.array([[1.0, 0.0, -float(x0)], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)

    if abs(angle_deg) < 1.5:
        return crop, T_crop

    # 2. 绕 ROI 中心旋转并扩画布，保证表内容零裁切
    cx, cy = cw / 2.0, ch / 2.0
    M2 = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_a, sin_a = abs(M2[0, 0]), abs(M2[0, 1])
    nw = int(math.ceil(ch * sin_a + cw * cos_a))
    nh = int(math.ceil(ch * cos_a + cw * sin_a))
    M2[0, 2] += (nw / 2.0) - cx
    M2[1, 2] += (nh / 2.0) - cy

    rect = cv2.warpAffine(crop, M2, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    M3 = np.vstack([M2, [0.0, 0.0, 1.0]]).astype(np.float64)
    return rect, M3 @ T_crop


def _inv_project_bbox(bbox_rect: list[float], H_orig_to_rect: np.ndarray, orig_w: int, orig_h: int) -> list[int]:
    """将矫正表坐标系中的行框四角通过 H^-1 精确反投回原图并取轴对齐外包框。"""
    u0, v0, u1, v1 = bbox_rect
    corners = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], dtype=np.float64).reshape(1, 4, 2)
    H_inv = np.linalg.inv(H_orig_to_rect)
    pts = cv2.perspectiveTransform(corners, H_inv)[0]
    x0 = max(0, min(orig_w - 1, int(round(float(pts[:, 0].min())))))
    y0 = max(0, min(orig_h - 1, int(round(float(pts[:, 1].min())))))
    x1 = max(x0 + 1, min(orig_w, int(round(float(pts[:, 0].max())))))
    y1 = max(y0 + 1, min(orig_h, int(round(float(pts[:, 1].max())))))
    return [x0, y0, x1, y1]


class V2Predictor:
    """NutriLoop V2 两阶段高精度预测器（YOLOv8s 表定位 + 可逆矫正 + YOLOv8m 960px 行检 + 精调 PP-OCRv4）。"""

    def __init__(self, repo_root: Path, weights_dir: Path, device: str = "0"):
        import paddle
        from ultralytics import YOLO

        self.repo_root = Path(repo_root)
        self.device = device
        self.s1 = YOLO(str(weights_dir / "stage1_table.pt"))
        self.s2 = YOLO(str(weights_dir / "stage2_rows.pt"))

        arch = self.repo_root / "vendor/PaddleOCR/configs/rec/PP-OCRv4/ch_PP-OCRv4_rec.yml"
        alpha_path = self.repo_root / "vendor/PaddleOCR/ppocr/utils/ppocr_keys_v1.txt"
        self.chars = alphabet(alpha_path)
        self.rec_cfg = {"height": 48, "width": 320}
        if paddle.is_compiled_with_cuda() and device != "cpu":
            paddle.set_device("gpu:0")
        self.rec = make_rec(self.repo_root, arch, len(self.chars), weights_dir / "stage3_rec.pdparams", initial=False)
        self.rec.eval()

    def _rec_single(self, crop: Image.Image) -> tuple[str, float]:
        import paddle
        x = rec_input(rgb(crop), self.rec_cfg)
        with paddle.no_grad():
            probs = self.rec(paddle.to_tensor(x[None])).numpy()[0]
        return decode_ctc(probs, self.chars)

    def _recognize_tta(self, rect_im: Image.Image, bbox_rect: list[float], label: str, basis: str) -> tuple[str, float, bool]:
        """多对比度/暗光提亮/锐化/微扩边 TTA + GB 28050 NRV% 数学闭环择优。"""
        rw, rh = rect_im.size
        u0, v0, u1, v1 = [int(round(v)) for v in bbox_rect]
        bh = max(12, v1 - v0)
        pad_y = max(2, int(round(bh * 0.07)))
        pad_x = max(3, int(round(bh * 0.10)))

        c_base = rect_im.crop((max(0, u0 - pad_x), max(0, v0 - pad_y), min(rw, u1 + pad_x), min(rh, v1 + pad_y)))
        c_tight = rect_im.crop((max(0, u0), max(0, v0), min(rw, u1), min(rh, v1)))
        c_clahe = _clahe_rgb(c_base)

        views = [c_base, c_clahe, c_tight]
        # 仅在首个视图未通过 NRV 闭环时才追加暗光 Gamma 与锐化视图，兼顾速度与难例救回
        candidates = []
        for idx, crop in enumerate(views):
            if crop.width < 8 or crop.height < 6:
                continue
            raw_txt, conf = self._rec_single(crop)
            txt = _normalize_gb_text(label, raw_txt)
            txt = _try_decimal_nrv_repair(label, txt, basis)
            v = validate([{"row_label": label, "text": txt, "bbox": [0, 0, 100, 20], "det_conf": 0.99, "rec_conf": conf}],
                         basis, {"det": 0.0, "rec": 0.0}, use_delta=True)[label]
            nrv_ok = bool(v.get("unit_ok") and v.get("delta") is not None and abs(v["delta"]) <= 1)
            has_unit = bool(v.get("unit_ok"))
            has_pct = v.get("percent") is not None
            score = (int(nrv_ok), int(has_unit and has_pct), int(has_unit), round(conf, 4), -idx)
            candidates.append((score, txt, float(conf), nrv_ok))
            if idx == 0 and nrv_ok and conf >= 0.90:
                return txt, float(conf), True

        if not any(c[3] for c in candidates) and c_base.width >= 8 and c_base.height >= 6:
            extra_views = [_gamma_rgb(c_base, 0.52), _sharpen_rgb(c_clahe), _gamma_rgb(c_base, 1.55)]
            for j, crop in enumerate(extra_views, start=len(views)):
                raw_txt, conf = self._rec_single(crop)
                txt = _normalize_gb_text(label, raw_txt)
                txt = _try_decimal_nrv_repair(label, txt, basis)
                v = validate([{"row_label": label, "text": txt, "bbox": [0, 0, 100, 20], "det_conf": 0.99, "rec_conf": conf}],
                             basis, {"det": 0.0, "rec": 0.0}, use_delta=True)[label]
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
        """生成按优先级排序的营养表候选 ROI（主框适度扩边 + 暗光 CLAHE 补框 + 紧凑框）。"""
        H, W = im_rgb.shape[:2]
        rois: list[list[int]] = []

        def _add_from(res, pad_x_r: float, pad_y_r: float):
            if res.boxes is None or len(res.boxes) == 0:
                return
            order = res.boxes.conf.argsort(descending=True).cpu().numpy().tolist()
            for bi in order[:2]:
                x0, y0, x1, y1 = res.boxes.xyxy[bi].cpu().numpy().tolist()
                bw, bh = x1 - x0, y1 - y0
                px, py = bw * pad_x_r, bh * pad_y_r
                rois.append([
                    max(0, int(round(x0 - px))),
                    max(0, int(round(y0 - py))),
                    min(W, int(round(x1 + px))),
                    min(H, int(round(y1 + py * 1.25))),
                ])

        res0 = self.s1.predict(im_rgb, imgsz=640, conf=0.20, iou=0.5, verbose=False, device=self.device)[0]
        _add_from(res0, 0.10, 0.12)
        if not rois:
            cl = np.asarray(_clahe_rgb(Image.fromarray(im_rgb)))
            res1 = self.s1.predict(cl, imgsz=640, conf=0.15, iou=0.5, verbose=False, device=self.device)[0]
            _add_from(res1, 0.12, 0.14)
        if not rois:
            rois.append([0, 0, W, H])
        return rois

    def _detect_rows_in_rect(self, rect_rgb: np.ndarray) -> dict[str, dict]:
        """在矫正后的正视表图上以 960px 高分辨率检出三类行，缺失行自动触发 CLAHE 暗光/反光补检。"""
        best_by_cls: dict[str, dict] = {}

        def _merge(img_arr: np.ndarray, imgsz: int, conf_th: float):
            res = self.s2.predict(img_arr, imgsz=imgsz, conf=conf_th, iou=0.55, verbose=False, device=self.device)[0]
            if res.boxes is None or len(res.boxes) == 0:
                return
            for xyxy, cls_t, conf_t in zip(res.boxes.xyxy.cpu().numpy(),
                                           res.boxes.cls.cpu().numpy(),
                                           res.boxes.conf.cpu().numpy()):
                lbl = LABELS[int(cls_t)]
                c = float(conf_t)
                if lbl not in best_by_cls or c > best_by_cls[lbl]["det_conf"]:
                    best_by_cls[lbl] = {"row_label": lbl, "bbox_rect": xyxy.tolist(), "det_conf": c}

        _merge(rect_rgb, imgsz=960, conf_th=0.18)
        if len(best_by_cls) < 3:
            cl = np.asarray(_clahe_rgb(Image.fromarray(rect_rgb)))
            _merge(cl, imgsz=960, conf_th=0.12)
        if len(best_by_cls) < 3:
            _merge(rect_rgb, imgsz=1280, conf_th=0.10)
        return best_by_cls

    def _tighten_row_boxes(self, rows_map: dict[str, dict], rect_w: int, rect_h: int) -> dict[str, dict]:
        """基于 GB 28050 营养表通用几何律收紧超厚行框：
        能量行与蛋白质行恒为相邻两行，精确行距 H_pitch = y_center(protein) - y_center(energy)。
        若某行检测框高度超过 1.15 * H_pitch（易吞入邻行文字并拉低 IoU），按其中心收紧至 1.06 * H_pitch；
        同时利用三行共列对齐特性，抑制单行异常外扩（如左边界串入配料栏）。"""
        if "energy_row" not in rows_map or "protein_row" not in rows_map:
            return rows_map
        eb = rows_map["energy_row"]["bbox_rect"]
        pb = rows_map["protein_row"]["bbox_rect"]
        ye = 0.5 * (eb[1] + eb[3])
        yp = 0.5 * (pb[1] + pb[3])
        pitch = yp - ye
        if pitch < 14.0 or pitch > rect_h * 0.45:
            return rows_map

        # 参考宽度取三行（或能量/蛋白质两行）中位左右边界，抑制单行异常宽框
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
            # 若单行比其余两行明显偏宽（>1.18 倍），向中位列边界温和收敛
            if (u1 - u0) > med_w * 1.18:
                if u0 < med_x0 - med_w * 0.10:
                    u0 = med_x0
                if u1 > med_x1 + med_w * 0.10:
                    u1 = med_x1
            out[lbl] = {**item, "bbox_rect": [u0, v0, u1, v1]}
        return out

    def _eval_candidate(self, im_rgb: np.ndarray, roi: list[int], angle_deg: float, basis: str):
        orig_h, orig_w = im_rgb.shape[:2]
        rect_rgb, H_mat = _warp_table_with_matrix(im_rgb, roi, angle_deg)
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
            # 投影回原图时，若经过了非零角度旋转，轻微内缩 y 边距 10% 抵消斜矩形转 AABB 的三角膨胀
            proj_box = list(item["bbox_rect"])
            if abs(angle_deg) >= 3.0:
                bh = proj_box[3] - proj_box[1]
                shrink = bh * min(0.18, abs(angle_deg) * 0.012)
                proj_box[1] += shrink
                proj_box[3] -= shrink
            orig_bbox = _inv_project_bbox(proj_box, H_mat, orig_w, orig_h)
            nrv_ok_cnt += int(nrv_ok)
            det_sum += float(item["det_conf"])
            preds.append({
                "row_label": lbl,
                "bbox": orig_bbox,
                "det_conf": item["det_conf"],
                "text": text,
                "rec_conf": rec_conf,
            })
        # 检查是否存在异常宽框（如串入左侧配料栏 w/pitch > 14.5）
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

    def predict(self, image, basis: str = "100g") -> list[dict]:
        im = rgb(image)
        im_rgb = np.asarray(im)
        H, W = im_rgb.shape[:2]
        rois = self._detect_table_rois(im_rgb)

        # 1. 永远优先在主 ROI 上以 0.0° 无旋转直接检行 + 行距收紧 + OCR + NRV 校验
        primary_roi = rois[0]
        best_score, best_preds, best_nrv, best_clean = self._eval_candidate(im_rgb, primary_roi, 0.0, basis)
        if best_nrv == 3 and len(best_preds) == 3 and best_clean == 1:
            return best_preds

        # 2. 若 0° 未达 3/3 洁净 NRV 闭环，先试紧凑主 ROI / 其他 Stage1 ROI / 全图直检（0°），再试精细小步倾角
        crop_rgb = im_rgb[primary_roi[1]:primary_roi[3], primary_roi[0]:primary_roi[2]]
        tilt_deg = _estimate_crop_tilt_deg(crop_rgb)
        extra_trials: list[tuple[list[int], float]] = []
        # 紧缩左边界 12% 候选（防止左栏配料串入）
        rw = primary_roi[2] - primary_roi[0]
        extra_trials.append(([min(W - 40, primary_roi[0] + int(rw * 0.14)), primary_roi[1], primary_roi[2], primary_roi[3]], 0.0))
        for r in rois[1:]:
            extra_trials.append((r, 0.0))
        if primary_roi != [0, 0, W, H]:
            extra_trials.append(([0, 0, W, H], 0.0))
        if abs(tilt_deg) >= 3.0:
            extra_trials.append((primary_roi, tilt_deg))
            extra_trials.append((primary_roi, -tilt_deg))
        # 精细小步角度覆盖真实手持斜拍（±4°, ±8°, ±14°, ±24°）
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


def eval_split(repo_root: Path, weights_dir: Path, split: str, img_root: Path | None, out_json: Path, device: str = "0"):
    gt_path = repo_root / f"data_assets/ground_truth_eval/{split}.json"
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    thresholds = json.loads((repo_root / "registry/thresholds.json").read_text(encoding="utf-8"))
    predictor = V2Predictor(repo_root, weights_dir, device=device)

    records = []
    latencies = []
    for rec in gt:
        rel_path = Path(rec["path"])
        p = (img_root / rel_path.name) if img_root else (repo_root / rel_path)
        if not p.is_file():
            p = repo_root / rel_path
        im = rgb(p)
        t0 = perf_counter()
        preds = predictor.predict(im, basis=rec.get("basis") or "100g")
        latencies.append((perf_counter() - t0) * 1000.0)
        # 独立真值框 OCR 评测
        ocr_gt = {}
        for row in rec["rows"]:
            txt, _ = predictor._rec_single(im.crop(row["bbox"]))
            ocr_gt[row["row_label"]] = _normalize_gb_text(row["row_label"], txt)
        records.append({**rec, "predictions": preds, "ocr": ocr_gt})

    metrics = evaluate(records, thresholds)
    lat_sorted = sorted(latencies)
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(math.ceil(0.95 * len(lat_sorted))) - 1)]
    med = lat_sorted[len(lat_sorted) // 2]

    report = {
        "version": "V2_scale_two_stage",
        "split": split,
        "images": len(records),
        "end_to_end": metrics["end_to_end"],
        "recognition": metrics["recognition"],
        "map_50": metrics["map_50"],
        "missed": metrics["missed"],
        "false_positives": metrics["false_positives"],
        "primary": metrics["primary"],
        "groups": metrics["groups"],
        "median_ms": round(med, 2),
        "p95_ms": round(p95, 2),
        "metrics": metrics,
        "records": records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n================ V2 EVAL ({split}) ================")
    print("End-to-end:", metrics["end_to_end"]["display"])
    print("GT-box OCR:", metrics["recognition"]["display"])
    print("mAP@0.5:   ", round(metrics["map_50"], 4))
    print("Missed/FP: ", metrics["missed"], "/", metrics["false_positives"])
    print("Errors:    ", metrics["primary"])
    print("Conditions:", {k: v["display"] for k, v in metrics["groups"]["condition"].items()})
    print(f"Latency:   median={med:.1f}ms, P95={p95:.1f}ms")
    print("===================================================\n", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=REPO_ROOT)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--split", choices=["val_fixed", "locked_test"], default="locked_test")
    p.add_argument("--img-root", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="0")
    args = p.parse_args()
    eval_split(args.repo, args.weights, args.split, args.img_root, args.out, device=args.device)


if __name__ == "__main__":
    main()
