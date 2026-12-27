"""采集前试读。只用已发布的 PP-OCRv4 ONNX 参数做前向推理。与正式模型登记完全隔离。

采用通用的「表区定位 -> 单行行高估计 -> 非重叠单行条带直读」三步几何表解析算法：
1. 依据表头与营养素关键词锁定营养成分表左右边界，自动隔离包装旁栏（配料/厂家信息）；
2. 以表内单行文字块高度中位数估计标准行高 H_row，过滤 DBNet 跨多行粘连大框（如「钠钙」合并框）；
3. 基于表内全部单行块（行名列或数值列均可锚定）生成严格 1 倍行高的水平条带，逐条直读 PP-OCRv4
   并按精确行名（能量 / 蛋白质 / 钠）与 GB 28050 格式匹配输出，杜绝跨行吞并或漏读右列百分比。
"""
from __future__ import annotations

import math
import re
import statistics

from core.inference import LABELS, NAMES, group_tokens
from core.nrv_validator import validate

_HEADER_KEYS = ("营养成分", "营养素参考", "NRV", "每100", "每份", "项目")
_TABLE_KEYS = (*_HEADER_KEYS, "能量", "蛋白质", "脂肪", "饱和脂肪", "碳水化合物", "碳水", "糖", "钠", "钙", "千焦", "毫克")
_PCT_RE = re.compile(r"[0-9]{1,4}\s*%")
_VAL_UNIT_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?\s*(?:千焦|千卡|kJ|kcal|毫克|mg|克|g)", re.I)


def _quad_bbox(quad):
    xs = [float(p[0]) for p in quad]
    ys = [float(p[1]) for p in quad]
    return [min(xs), min(ys), max(xs), max(ys)]


def _parse_ok(row: dict) -> bool:
    """判断单行文本是否已具备完整且可解析的「含量 + 单位 + NRV%」结构。"""
    lbl = row.get("row_label")
    if lbl not in LABELS:
        return False
    res = validate([dict(row, confirmed=True)], "100g", {"det": 0.0, "rec": 0.0})[lbl]
    return res["value"] is not None and res["percent"] is not None and res["unit_ok"]


def _is_nutri_block(text: str) -> bool:
    clean = text.replace(" ", "")
    return (
        any(k in clean for k in _TABLE_KEYS)
        or bool(_VAL_UNIT_RE.search(clean))
        or bool(_PCT_RE.search(clean))
    )


def _estimate_table_bounds(blocks, width: int, height: int):
    """定位营养成分表主体边界 [table_left, header_bottom, table_right, table_bottom] 及局部 ROI。"""
    parsed = [(_quad_bbox(q), t.strip(), float(s)) for q, (t, s) in blocks if len(q) == 4 and t.strip()]
    if not parsed:
        return None

    headers = [item for item in parsed if any(k in item[1].replace(" ", "") for k in ("营养成分", "营养素参考", "NRV", "每100", "每份"))]
    nutri = [item for item in parsed if _is_nutri_block(item[1])]
    if not nutri:
        return None

    if headers:
        # 优先取最靠下的表头行（如「项目 / 每100g / NRV%」或「营养成分表」），排除配料表里顺带出现的「/100g」
        main_hdr = [h for h in headers if any(k in h[1].replace(" ", "") for k in ("营养成分", "营养素参考", "NRV"))]
        ref_hdr = main_hdr or headers
        hx0 = min(h[0][0] for h in ref_hdr)
        hx1 = max(h[0][2] for h in ref_hdr)
        hy0 = min(h[0][1] for h in ref_hdr)
        hw = max(hx1 - hx0, 120.0)
        # 仅保留水平范围与表头处于同一栏且位于表头附近及下方的营养表块
        in_col = [
            it for it in nutri
            if it[0][1] >= hy0 - 20
            and it[0][0] <= hx1 + hw * 0.25
            and it[0][2] >= hx0 - hw * 0.90
        ]
        # 同时把位于表头同一水平带内的「项目」列纳入左边界
        if in_col:
            ax0 = min(it[0][0] for it in in_col)
            ax1 = max(it[0][2] for it in in_col)
            ay0 = min(it[0][1] for it in in_col)
            ay1 = max(it[0][3] for it in in_col)
        else:
            ax0, ax1, ay0, ay1 = hx0, hx1, hy0, max(h[0][3] for h in ref_hdr)
        # 计算表头下沿，避免将表头自身或配料表上方文字误作数据行
        header_y_cut = max(h[0][3] for h in ref_hdr)
    else:
        ax0 = min(it[0][0] for it in nutri)
        ax1 = max(it[0][2] for it in nutri)
        ay0 = min(it[0][1] for it in nutri)
        ay1 = max(it[0][3] for it in nutri)
        header_y_cut = ay0 - 10

    tw = max(ax1 - ax0, 150.0)
    roi = [
        max(0, int(ax0 - tw * 0.28)),
        max(0, int(ay0 - 20)),
        min(width, int(ax1 + tw * 0.12)),
        min(height, int(max(ay1 + 70, ay0 + tw * 2.0))),
    ]
    return roi, header_y_cut


def _clean_strip_text(text: str, lbl: str) -> str:
    """清洗单行条带直读结果：规整单位与右列百分比之间的标点噪点（如 60mg.3% -> 60mg 3%），并裁掉 % 后表外杂字。"""
    s = text.strip()
    if not s:
        return s
    # 单位词（千焦/kJ/千卡/kcal/毫克/mg/克/g）后若因噪点粘连 . , · : 等符号再接百分比，规整为空格（绝不触碰数字小数点）
    s = re.sub(r"(千焦|千卡|kJ|kcal|毫克|mg|克|g)[.,·:;|、]+(?=[0-9]{1,4}\s*%)", r"\1 ", s, flags=re.I)
    m_end = re.match(r"^(.+?[0-9]{1,4}\s*%)[^\d%]+$", s)
    if m_end:
        trimmed = m_end.group(1).strip()
        if _parse_ok(dict(row_label=lbl, text=trimmed, bbox=[0, 0, 10, 10], det_conf=None, rec_conf=0.9)):
            return trimmed
    return s


def _estimate_tilt_angle(full_blocks, roi) -> float:
    """利用表区内长边文字块（长宽比 >= 1.6）稳健估计营养表倾角，支持 ±50° 大角度斜拍。"""
    tx0, ty0, tx1, ty1 = roi
    long_angles = []
    header_angles = []
    for q, (t, _) in full_blocks:
        if len(q) != 4 or not _is_nutri_block(t):
            continue
        b = _quad_bbox(q)
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if not (tx0 - 40 <= cx <= tx1 + 40 and ty0 - 40 <= cy <= ty1 + 40):
            continue
        # 计算文字块顶边长度（长边）与侧边厚度，剔除正方形短词（如单字「钠」或两字「能量」）避免角度噪声
        dx, dy = float(q[1][0]) - float(q[0][0]), float(q[1][1]) - float(q[0][1])
        sx, sy = float(q[3][0]) - float(q[0][0]), float(q[3][1]) - float(q[0][1])
        length = math.hypot(dx, dy)
        thick = max(math.hypot(sx, sy), 1.0)
        if length < 42.0 or (length / thick) < 1.55:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        if abs(ang) <= 50.0:
            long_angles.append(ang)
            if any(k in t.replace(" ", "") for k in ("营养成分", "营养素参考", "NRV", "每100", "每份", "碳水化合物", "饱和脂肪")):
                header_angles.append(ang)
    if header_angles:
        return statistics.median(header_angles)
    if len(long_angles) >= 2:
        return statistics.median(long_angles)
    return 0.0


def _map_box_from_rotated(box, orig_size, rot_size, tilt_deg: float):
    """将 expand=True 旋转后坐标系下的矩形框精确反变换回原图轴对齐边界框。"""
    w, h = orig_size
    rw, rh = rot_size
    cx0, cy0 = w / 2.0, h / 2.0
    rcx, rcy = rw / 2.0, rh / 2.0
    rad = math.radians(tilt_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    x0, y0, x1, y1 = box
    pts = []
    for px, py in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        # PIL.rotate(tilt_deg) 为逆时针旋转；原图点 (x, y) 到旋转图点 (u, v)：
        # u - rcx = (x - cx0)*cos(a) + (y - cy0)*sin(a)
        # v - rcy = -(x - cx0)*sin(a) + (y - cy0)*cos(a)
        # 故逆变换：
        du, dv = px - rcx, py - rcy
        ox = cx0 + du * cos_a - dv * sin_a
        oy = cy0 + du * sin_a + dv * cos_a
        pts.append((ox, oy))
    return [
        max(0, round(min(p[0] for p in pts))),
        max(0, round(min(p[1] for p in pts))),
        min(w, round(max(p[0] for p in pts))),
        min(h, round(max(p[1] for p in pts))),
    ]
def _perspective_rectify_table(work_img, work_blocks):
    """检测营养成分表外框四边形，存在明显 3D 梯形/俯仰透视畸变（>= 2.5°）时执行四点透视拉平。"""
    import cv2
    import numpy as np
    from PIL import Image

    bounds = _estimate_table_bounds(work_blocks, work_img.width, work_img.height)
    if bounds is None:
        return None
    roi, _ = bounds
    x0, y0, x1, y1 = roi
    px0, py0 = max(0, x0 - 48), max(0, y0 - 48)
    px1, py1 = min(work_img.width, x1 + 48), min(work_img.height, y1 + 48)
    if px1 - px0 < 120 or py1 - py0 < 120:
        return None

    patch = np.asarray(work_img.crop((px0, py0, px1, py1)))
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 140)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # 收集表内营养文字块中心点（相对 patch 坐标），用于验证四边形确实包住营养成分表主体
    nutri_pts = []
    for q, (t, _) in work_blocks:
        if len(q) != 4 or not _is_nutri_block(t):
            continue
        b = _quad_bbox(q)
        cx, cy = (b[0] + b[2]) / 2.0 - px0, (b[1] + b[3]) / 2.0 - py0
        if 0 <= cx <= (px1 - px0) and 0 <= cy <= (py1 - py0):
            nutri_pts.append((float(cx), float(cy)))
    if len(nutri_pts) < 2:
        return None

    patch_area = float(patch.shape[0] * patch.shape[1])
    best_quad = None
    best_area = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < patch_area * 0.12 or area > patch_area * 0.94 or area <= best_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        inside = sum(1 for pt in nutri_pts if cv2.pointPolygonTest(approx, pt, False) >= 0)
        if inside < max(2, int(len(nutri_pts) * 0.45)):
            continue
        best_area = area
        best_quad = approx.reshape(4, 2).astype(np.float32)

    if best_quad is None:
        return None

    # 顺时针排序四角：TL, TR, BR, BL
    s = best_quad.sum(axis=1)
    d = np.diff(best_quad, axis=1).ravel()
    quad = np.array(
        [best_quad[np.argmin(s)], best_quad[np.argmin(d)], best_quad[np.argmax(s)], best_quad[np.argmax(d)]],
        dtype=np.float32,
    )
    top_w = float(np.linalg.norm(quad[1] - quad[0]))
    bot_w = float(np.linalg.norm(quad[2] - quad[3]))
    left_h = float(np.linalg.norm(quad[3] - quad[0]))
    right_h = float(np.linalg.norm(quad[2] - quad[1]))
    if min(top_w, bot_w, left_h, right_h) < 80.0:
        return None

    dst_w = int(round(max(top_w, bot_w)))
    dst_h = int(round(max(left_h, right_h)))
    aspect = dst_w / max(dst_h, 1)
    if not (0.35 <= aspect <= 2.6):
        return None

    # 计算四边偏离正交的倾角，仅当存在明显梯形/剪切畸变（>= 2.5°）时执行透视变换
    left_slant = abs(math.degrees(math.atan2(quad[3][0] - quad[0][0], max(1.0, quad[3][1] - quad[0][1]))))
    right_slant = abs(math.degrees(math.atan2(quad[2][0] - quad[1][0], max(1.0, quad[2][1] - quad[1][1]))))
    top_slant = abs(math.degrees(math.atan2(quad[1][1] - quad[0][1], max(1.0, quad[1][0] - quad[0][0]))))
    bot_slant = abs(math.degrees(math.atan2(quad[2][1] - quad[3][1], max(1.0, quad[2][0] - quad[3][0]))))
    if max(left_slant, right_slant, top_slant, bot_slant) < 2.5:
        return None

    # 为顶部的「营养成分表」标题与四周边框留出自然边距
    mx = max(20, int(dst_w * 0.12))
    mtop = max(36, int(dst_h * 0.22))
    mbot = max(20, int(dst_h * 0.08))
    dst_quad = np.array(
        [[mx, mtop], [mx + dst_w, mtop], [mx + dst_w, mtop + dst_h], [mx, mtop + dst_h]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad, dst_quad)
    warped = cv2.warpPerspective(
        patch, matrix, (dst_w + 2 * mx, dst_h + mtop + mbot),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray(warped)


def _match_row_label(text: str):
    """严格按行首营养素名称归类，杜绝将钙/铁/脂肪等其他行误判为目标三行。"""
    compact = text.replace(" ", "")
    for idx, name in enumerate(NAMES):
        if compact.startswith(name):
            return LABELS[idx]
    return None


class TrialOCR:
    """基于 RapidOCR (PP-OCRv4 ONNX) 的本地免 GPU 试读适配器，采用单行网格条带直读提升跨包装鲁棒性。"""

    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self.engine = RapidOCR(
            intra_op_num_threads=2,
            inter_op_num_threads=1,
            det_limit_side_len=1440,
            det_thresh=0.25,
            det_box_thresh=0.35,
            unclip_ratio=1.5,
        )
        # 表区局部复检使用更紧凑的 unclip_ratio=1.35，防止行距紧密的盒装标签发生跨行纵向融合
        self.roi_engine = RapidOCR(
            intra_op_num_threads=2,
            inter_op_num_threads=1,
            det_limit_side_len=1600,
            det_thresh=0.22,
            det_box_thresh=0.28,
            unclip_ratio=1.35,
        )

    def _rec_strip(self, image, box):
        """对单个 1 倍行高水平裁剪条直接调用 PP-OCRv4 识别模型，低置信度时自动尝试对比度增强复读。"""
        import numpy as np
        from PIL import ImageOps
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(image.width, x1), min(image.height, y1)
        if x1 - x0 < 12 or y1 - y0 < 10:
            return "", 0.0
        crop = image.crop((x0, y0, x1, y1))

        def run_once(pil_im):
            arr = np.ascontiguousarray(np.asarray(pil_im)[:, :, ::-1])
            res, _ = self.engine(arr, use_det=False, use_cls=False, use_rec=True)
            if res and res[0]:
                return str(res[0][0]).strip(), float(res[0][1])
            return "", 0.0

        txt, conf = run_once(crop)
        lbl = _match_row_label(txt)
        if lbl and _parse_ok(dict(row_label=lbl, text=_clean_strip_text(txt, lbl), bbox=[0, 0, 10, 10], det_conf=None, rec_conf=conf)) and conf >= 0.85:
            return txt, conf
        # 弱光、低对比度或红底白字场景：做一次自适应对比度拉伸复读，择优返回
        enhanced = ImageOps.autocontrast(crop, cutoff=2)
        txt2, conf2 = run_once(enhanced)
        lbl2 = _match_row_label(txt2)
        ok1 = bool(lbl and _parse_ok(dict(row_label=lbl, text=_clean_strip_text(txt, lbl), bbox=[0, 0, 10, 10], det_conf=None, rec_conf=conf)))
        ok2 = bool(lbl2 and _parse_ok(dict(row_label=lbl2, text=_clean_strip_text(txt2, lbl2), bbox=[0, 0, 10, 10], det_conf=None, rec_conf=conf2)))
        if (ok2 and not ok1) or (ok2 == ok1 and conf2 > conf):
            return txt2, conf2
        return txt, conf

    def _scan_table_rows(self, rgb_img, full_blocks):
        """通用单行条带表解析：基于长边块自动扶正（支持 ±50°）、过滤跨行融合框、按标准单行高逐行直读。"""
        import numpy as np
        from PIL import Image

        bounds = _estimate_table_bounds(full_blocks, rgb_img.width, rgb_img.height)
        if bounds is None:
            return []
        roi, _ = bounds
        tx0, ty0, tx1, ty1 = roi
        if tx1 - tx0 < 80 or ty1 - ty0 < 80:
            return []

        # 估计表内长边文字块中位倾角（支持 ±50° 大角度斜拍），采用 expand=True 无损扶正
        tilt_deg = _estimate_tilt_angle(full_blocks, roi)
        if abs(tilt_deg) >= 1.8:
            rotated = rgb_img.rotate(tilt_deg, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(255, 255, 255))
            raw_rot, _ = self.engine(np.ascontiguousarray(np.asarray(rotated)[:, :, ::-1]), use_cls=False)
            rot_blocks = [(r[0], (r[1], float(r[2]))) for r in raw_rot or []]
            rot_rows = self._scan_table_rows_straight(rotated, rot_blocks)
            if rot_rows:
                return [
                    dict(row, bbox=_map_box_from_rotated(row["bbox"], rgb_img.size, rotated.size, tilt_deg))
                    for row in rot_rows
                ]

        return self._scan_table_rows_straight(rgb_img, full_blocks)

    def _scan_table_rows_straight(self, rgb_img, full_blocks):
        """对正向（或已扶正）图像执行单行网格条带表解析。"""
        import numpy as np
        from PIL import Image

        bounds = _estimate_table_bounds(full_blocks, rgb_img.width, rgb_img.height)
        if bounds is None:
            return []
        roi, header_y_cut = bounds
        tx0, ty0, tx1, ty1 = roi
        if tx1 - tx0 < 80 or ty1 - ty0 < 80:
            return []

        # 在表 ROI 内高清复检（紧凑 unclip 避免多行粘连）
        crop = rgb_img.crop((tx0, ty0, tx1, ty1))
        cw, ch = crop.size
        scale = 2.0 if max(cw, ch) < 900 else 1.5
        crop_up = crop.resize((int(cw * scale), int(ch * scale)), Image.Resampling.BICUBIC)
        raw_roi, _ = self.roi_engine(np.ascontiguousarray(np.asarray(crop_up)[:, :, ::-1]), use_cls=False)

        # 收集所有落入 ROI 内的检测块（合并复检块与全图块）
        all_items = []
        for r in raw_roi or []:
            mapped = [[p[0] / scale + tx0, p[1] / scale + ty0] for p in r[0]]
            all_items.append((_quad_bbox(mapped), str(r[1]).strip(), float(r[2])))
        for q, (t, s) in full_blocks:
            b = _quad_bbox(q)
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if tx0 - 10 <= cx <= tx1 + 10 and ty0 - 10 <= cy <= ty1 + 10 and t.strip():
                all_items.append((b, t.strip(), float(s)))

        if not all_items:
            return []

        # 仅保留表内营养相关块，估算精确的左右表宽与标准单行高度 H_row
        nutri_items = [it for it in all_items if _is_nutri_block(it[1])]
        if not nutri_items:
            return []

        heights = sorted(it[0][3] - it[0][1] for it in nutri_items if 8 <= (it[0][3] - it[0][1]) <= 180)
        if not heights:
            return []
        # 使用较低分位/中位数（第 40 百分位）估计单行高度，天然免疫跨 2~3 行粘连大框的干扰
        h_row = heights[max(0, int(len(heights) * 0.40))]
        h_row = max(h_row, 16.0)

        # 严格过滤掉跨多行纵向融合块（height > 1.55 * h_row）
        single_line_nutri = [it for it in nutri_items if (it[0][3] - it[0][1]) <= h_row * 1.55]
        if not single_line_nutri:
            single_line_nutri = nutri_items

        # 过滤表头上方块，确定表主体左右边界
        table_left = min(it[0][0] for it in single_line_nutri)
        table_right = max(it[0][2] for it in single_line_nutri)
        # 若表头比表体更宽（例如右列百分比在检测时被漏检），用表头右缘补齐右边界
        hdr_items = [it for it in single_line_nutri if any(k in it[1].replace(" ", "") for k in ("营养成分", "营养素参考", "NRV", "每100", "每份"))]
        if hdr_items:
            table_right = max(table_right, max(it[0][2] for it in hdr_items))
            # 过滤位于主表头（如「每100g NRV%」）之上的配料表文字
            col_hdr = [it for it in hdr_items if any(k in it[1].replace(" ", "") for k in ("营养素参考", "NRV", "每100", "每份"))]
            if col_hdr:
                header_y_cut = max(it[0][3] for it in col_hdr) - h_row * 0.25

        # 从全部表体内单行块（行名列、数值列、百分比列均可）提取候选行中心纵坐标
        body_items = [
            it for it in single_line_nutri
            if ((it[0][1] + it[0][3]) / 2) > header_y_cut
            and it[0][0] <= table_right + h_row * 0.5
        ]
        if not body_items:
            body_items = single_line_nutri

        # 将属于同一水平行的候选中心合并为干净的非重叠单行列表
        body_items.sort(key=lambda it: (it[0][1] + it[0][3]) / 2)
        row_bands = []
        for it in body_items:
            cy = (it[0][1] + it[0][3]) / 2
            if row_bands and abs(cy - row_bands[-1]["cy"]) <= h_row * 0.48:
                row_bands[-1]["items"].append(it)
                row_bands[-1]["cy"] = statistics.mean((x[0][1] + x[0][3]) / 2 for x in row_bands[-1]["items"])
            else:
                row_bands.append({"cy": cy, "items": [it]})

        # 若检测到营养表斜率（中位行内斜率），逐行裁切时保持严格单行高 [cy - 0.54*h_row, cy + 0.54*h_row]
        pad_x = max(6.0, h_row * 0.16)
        found = {}
        unmatched_bands = []
        for band in row_bands:
            cy = band["cy"]
            strip_box = [
                max(0, round(table_left - pad_x)),
                max(0, round(cy - h_row * 0.54)),
                min(rgb_img.width, round(table_right + pad_x)),
                min(rgb_img.height, round(cy + h_row * 0.54)),
            ]
            # 先尝试组合该单行带内的独立块（仅取单行高度块）
            band_items = sorted(band["items"], key=lambda x: x[0][0])
            # 去掉重复坐标块
            dedup = []
            for it in band_items:
                if dedup and abs(it[0][0] - dedup[-1][0][0]) < h_row * 0.5 and it[1] == dedup[-1][1]:
                    continue
                dedup.append(it)
            joined = " ".join(it[1] for it in dedup)
            joined_lbl = _match_row_label(joined)
            joined_conf = min(it[2] for it in dedup)

            # 直接对严格 1 倍行高的整行条带做 PP-OCRv4 识别（一次拿到行名 + 数值 + 单位 + NRV%）
            raw_strip, strip_conf = self._rec_strip(rgb_img, strip_box)
            strip_lbl = _match_row_label(raw_strip)

            lbl = strip_lbl or joined_lbl
            if lbl is None:
                unmatched_bands.append((cy, strip_box, raw_strip, strip_conf, joined, joined_conf))
                continue

            strip_txt = _clean_strip_text(raw_strip, lbl) if raw_strip else ""
            strip_cand = dict(row_label=lbl, text=strip_txt, bbox=strip_box, det_conf=None, rec_conf=strip_conf)
            joined_cand = dict(row_label=lbl, text=joined, bbox=strip_box, det_conf=None, rec_conf=joined_conf)

            # 择优：完整通过 GB 28050 解析优先，其次选置信度更高者
            chosen = None
            if strip_lbl == lbl and _parse_ok(strip_cand):
                chosen = strip_cand
            elif joined_lbl == lbl and _parse_ok(joined_cand):
                chosen = joined_cand
            elif strip_lbl == lbl and strip_txt:
                # 若整行条带已读出行名+数值但缺右列 %，补读右列 32% 区域
                if _VAL_UNIT_RE.search(strip_txt) and not _PCT_RE.search(strip_txt):
                    rx0 = strip_box[0] + int((strip_box[2] - strip_box[0]) * 0.68)
                    pct_txt, pct_conf = self._rec_strip(rgb_img, [rx0, strip_box[1], strip_box[2], strip_box[3]])
                    if _PCT_RE.search(pct_txt):
                        patched = dict(strip_cand, text=f"{strip_txt} {pct_txt}", rec_conf=min(strip_conf, pct_conf))
                        if _parse_ok(patched):
                            chosen = patched
                chosen = chosen or strip_cand
            else:
                chosen = joined_cand

            # 同类只保留质量最高的一行（避免同表重复命中）
            prev = found.get(lbl)
            if prev is None or (_parse_ok(chosen) and not _parse_ok(prev)) or (
                _parse_ok(chosen) == _parse_ok(prev) and (chosen["rec_conf"] or 0) > (prev["rec_conf"] or 0)
            ):
                found[lbl] = chosen

        # 第二遍单位/国标先验兜底：仅当能量或钠行因失焦/曲面导致行首单字误读（如「钠」误读作「销」）时触发
        # 忠实保留原始 OCR 读数不捏造数字，交由 NRV% 校验器和人工核对闭环处理
        _OTHER_MINERALS = ("钙", "铁", "钾", "锌", "镁", "磷", "锰", "铜", "硒", "碘", "维生素")
        if "energy_row" not in found:
            for _, sbox, stxt, sconf, jtxt, jconf in unmatched_bands:
                txt = stxt or jtxt
                if re.search(r"(?:千焦|kJ|千卡|kcal)", txt, re.I):
                    found["energy_row"] = dict(
                        row_label="energy_row", text=_clean_strip_text(txt, "energy_row"),
                        bbox=sbox, det_conf=None, rec_conf=sconf if stxt else jconf,
                    )
                    break
        if "sodium_row" not in found:
            # 优先挑满足 GB 28050 钠 NRV% 一致性（2000 mg 基准）的 mg 行，否则取表内首个非其他矿物质的 mg 行
            mg_cands = []
            for cy, sbox, stxt, sconf, jtxt, jconf in unmatched_bands:
                txt = stxt or jtxt
                compact = txt.replace(" ", "")
                if not re.search(r"(?:毫克|mg)", compact, re.I):
                    continue
                if any(compact.startswith(m) for m in _OTHER_MINERALS):
                    continue
                # 仅在存在清晰右列百分比且与钠 NRV 2000mg 一致时给予高优先级（排除钙 95mg 12% 等行）
                cand_txt = _clean_strip_text(txt, "sodium_row")
                chk = validate([dict(row_label="sodium_row", text=cand_txt, confirmed=True)], "100g", {"det": 0.0, "rec": 0.0})["sodium_row"]
                nrv_match = chk["delta"] is not None and chk["delta"] <= 2
                nrv_conflict = chk["delta"] is not None and chk["delta"] > 2
                if nrv_conflict:
                    continue
                mg_cands.append((not nrv_match, cy, dict(
                    row_label="sodium_row", text=cand_txt, bbox=sbox, det_conf=None,
                    rec_conf=sconf if stxt else jconf,
                )))
            if mg_cands:
                mg_cands.sort(key=lambda x: (x[0], x[1]))
                found["sodium_row"] = mg_cands[0][2]

        return sorted(found.values(), key=lambda r: r["bbox"][1])

    def _probe_orientation(self, rgb_img):
        """检测全向粗方向（0° / 180° / 90° / 270°）：按文字块真实顶边倾角 |angle| <= 48° 打分，实现 360° 无死角覆盖。"""
        import numpy as np
        from PIL import Image

        def score_blocks(blocks):
            hdr_hits = 0
            nutri_hits = 0
            conf_sum = 0.0
            for q, (t, s) in blocks:
                if len(q) != 4:
                    continue
                c = t.replace(" ", "")
                # 计算文字块真实顶边倾角：任意 360° 旋转在 {0°,90°,180°,270°} 中必有唯一粗方向落入 ±45° 内
                dx, dy = float(q[1][0]) - float(q[0][0]), float(q[1][1]) - float(q[0][1])
                ang = abs(math.degrees(math.atan2(dy, dx)))
                if len(c) >= 2 and ang > 48.0:
                    continue
                if any(k in c for k in ("营养成分", "营养素参考", "NRV", "每100", "每份")):
                    hdr_hits += 1
                    conf_sum += s
                elif any(k in c for k in ("能量", "蛋白质", "脂肪", "碳水", "钠", "千焦", "毫克")):
                    nutri_hits += 1
                    conf_sum += s
            return (hdr_hits * 3 + nutri_hits, conf_sum)

        # 1) 优先在原图 0° 执行一次检测（仅当 0° 已存在充足 ±48° 内水平/小斜角营养块时提前返回）
        raw0, _ = self.engine(np.ascontiguousarray(np.asarray(rgb_img)[:, :, ::-1]), use_cls=False)
        blocks0 = [(r[0], (r[1], float(r[2]))) for r in raw0 or []]
        s0 = score_blocks(blocks0)
        if s0[0] >= 7:
            return 0, rgb_img, blocks0

        # 2) 用 960px 缩放探针快速探测全部 4 个粗方向，择优命中真正落入 ±45° 窗口的正向视角
        best_deg = 0
        best_score = s0
        w, h = rgb_img.size
        scale = min(1.0, 960.0 / max(w, h))
        probe = rgb_img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR) if scale < 1.0 else rgb_img

        for deg in (90, 180, 270):
            cand_probe = probe.rotate(deg, expand=True)
            raw_p, _ = self.engine(np.ascontiguousarray(np.asarray(cand_probe)[:, :, ::-1]), use_cls=False)
            blocks_p = [(r[0], (r[1], float(r[2]))) for r in raw_p or []]
            sc = score_blocks(blocks_p)
            if sc > best_score:
                best_score = sc
                best_deg = deg

        if best_deg == 0:
            return 0, rgb_img, blocks0

        oriented = rgb_img.rotate(best_deg, expand=True)
        raw_o, _ = self.engine(np.ascontiguousarray(np.asarray(oriented)[:, :, ::-1]), use_cls=False)
        blocks_o = [(r[0], (r[1], float(r[2]))) for r in raw_o or []]
        return best_deg, oriented, blocks_o

    def rectify_and_predict(self, image):
        """先定位营养成分表方向与倾角，将整图校准为正常水平视角后再做三行框选与识别。

        返回 (rectified_rgb_image, rows, meta)，其中 rows 坐标严格对齐 rectified_rgb_image。
        """
        import numpy as np
        from PIL import Image

        rgb_img = image.convert("RGB")
        coarse_deg, oriented, full_blocks = self._probe_orientation(rgb_img)

        # 快速路径：0° 正向且排版规整清晰图（如 example.png）一步到位
        if coarse_deg == 0:
            fast_rows = group_tokens(full_blocks)
            if len(fast_rows) == 3 and all(_parse_ok(r) for r in fast_rows):
                return rgb_img, fast_rows, {
                    "coarse_deg": 0, "fine_deg": 0.0, "total_deg": 0.0,
                    "perspective": False, "cropped": False, "rectified": False,
                }

        bounds = _estimate_table_bounds(full_blocks, oriented.width, oriented.height)
        fine_deg = 0.0
        working_img = oriented
        working_blocks = full_blocks

        if bounds is not None:
            roi, _ = bounds
            tilt_deg = _estimate_tilt_angle(full_blocks, roi)
            if abs(tilt_deg) >= 1.8:
                fine_deg = round(tilt_deg, 1)
                working_img = oriented.rotate(
                    tilt_deg, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(245, 245, 245)
                )
                raw_rot, _ = self.engine(np.ascontiguousarray(np.asarray(working_img)[:, :, ::-1]), use_cls=False)
                working_blocks = [(r[0], (r[1], float(r[2]))) for r in raw_rot or []]

        grid_rows = self._scan_table_rows_straight(working_img, working_blocks)
        fast_rows = group_tokens(working_blocks)

        def rank(rows):
            return (sum(1 for r in rows if _parse_ok(r)), len(rows))

        rows = grid_rows if rank(grid_rows) >= rank(fast_rows) else fast_rows

        # 若营养成分表存在明显 3D 梯形透视畸变，执行四点透视拉平并择优替换（绝不降低识别质量）
        perspective = False
        warped_img = _perspective_rectify_table(working_img, working_blocks)
        if warped_img is not None:
            raw_w, _ = self.engine(np.ascontiguousarray(np.asarray(warped_img)[:, :, ::-1]), use_cls=False)
            w_blocks = [(r[0], (r[1], float(r[2]))) for r in raw_w or []]
            w_rows = self._scan_table_rows_straight(warped_img, w_blocks)
            if w_rows and rank(w_rows) >= rank(rows):
                working_img = warped_img
                working_blocks = w_blocks
                rows = w_rows
                perspective = True

        # 自动聚焦裁切到营养成分表主体区域（若已完成透视拉平则已自带紧凑表区，不再重复裁切）
        cropped = perspective
        if rows and not perspective:
            rx0 = min(r["bbox"][0] for r in rows)
            ry0 = min(r["bbox"][1] for r in rows)
            rx1 = max(r["bbox"][2] for r in rows)
            ry1 = max(r["bbox"][3] for r in rows)
            rw = max(rx1 - rx0, 120)
            rh = max(ry1 - ry0, 100)
            # 纳入紧邻表体上方的「营养成分表 / 项目 / 每100g / NRV%」表头块
            for q, (t, _) in working_blocks:
                if len(q) != 4:
                    continue
                b = _quad_bbox(q)
                c = t.replace(" ", "")
                if (
                    any(k in c for k in ("营养成分", "营养素参考", "NRV", "每100", "每份", "项目"))
                    and b[0] <= rx1 + rw * 0.25
                    and b[2] >= rx0 - rw * 0.25
                    and ry0 - rh * 0.75 <= b[1] <= ry1
                ):
                    rx0 = min(rx0, int(b[0]))
                    ry0 = min(ry0, int(b[1]))
                    rx1 = max(rx1, int(b[2]))
                    ry1 = max(ry1, int(b[3]))

            tw, th = max(rx1 - rx0, 120), max(ry1 - ry0, 120)
            pad_x = max(24, int(tw * 0.14))
            pad_top = max(24, int(th * 0.10))
            pad_bot = max(28, int(th * 0.14))
            cx0 = max(0, int(rx0 - pad_x))
            cy0 = max(0, int(ry0 - pad_top))
            cx1 = min(working_img.width, int(rx1 + pad_x))
            cy1 = min(working_img.height, int(ry1 + pad_bot))

            crop_area = (cx1 - cx0) * (cy1 - cy0)
            full_area = working_img.width * working_img.height
            # 仅当能明显剔除冗余背景或旋转空白边时执行裁切（保留已构图紧凑的图如 example.png）
            if full_area > 0 and crop_area < full_area * 0.80 and (cx1 - cx0) >= 160 and (cy1 - cy0) >= 120:
                working_img = working_img.crop((cx0, cy0, cx1, cy1))
                rows = [
                    dict(
                        r,
                        bbox=[
                            max(0, r["bbox"][0] - cx0),
                            max(0, r["bbox"][1] - cy0),
                            min(working_img.width, r["bbox"][2] - cx0),
                            min(working_img.height, r["bbox"][3] - cy0),
                        ],
                    )
                    for r in rows
                ]
                cropped = True

        total_deg = round((coarse_deg + fine_deg) % 360.0, 1)
        if total_deg > 180.0:
            total_deg -= 360.0
        rectified = (coarse_deg != 0) or (abs(fine_deg) >= 1.8) or cropped or perspective
        meta = {
            "coarse_deg": coarse_deg,
            "fine_deg": fine_deg,
            "total_deg": total_deg,
            "perspective": perspective,
            "cropped": cropped,
            "rectified": rectified,
        }
        return working_img, rows, meta

    def predict(self, image):
        """执行通用文字检测与识别（保持原图坐标系兼容），输出能量/蛋白质/钠三行预测结果。"""
        import numpy as np

        rgb_img = image.convert("RGB")
        pixels = np.ascontiguousarray(np.asarray(rgb_img)[:, :, ::-1])
        raw_blocks, _ = self.engine(pixels, use_cls=False)
        full_blocks = [(r[0], (r[1], float(r[2]))) for r in raw_blocks or []]

        # 快速路径：对排版规整清晰图（如 example.png）直接命中全部三行且解析通过
        fast_rows = group_tokens(full_blocks)
        if len(fast_rows) == 3 and all(_parse_ok(r) for r in fast_rows):
            return fast_rows

        # 通用表格单行条带解析路径
        grid_rows = self._scan_table_rows(rgb_img, full_blocks)

        def rank(rows):
            return (sum(1 for r in rows if _parse_ok(r)), len(rows))

        return grid_rows if rank(grid_rows) >= rank(fast_rows) else fast_rows
