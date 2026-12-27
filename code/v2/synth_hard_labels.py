"""生成 1,200+ 张高仿真中文国标（GB 28050）难例营养成分表合成训练图。

针对第一步摸底与 R3_feedback 错因分析，精准覆盖四大真实短板：
  1. 字体与单位多样性：千焦 / kJ / 千焦（kJ）、克 / g / 克（g）、毫克 / mg / 毫克（mg），
     重点覆盖 0克 0%、小数（3.1g / 19.9克）、高位数字（2124千焦 / 1527千焦）；
  2. 强干扰包装上下文：左右紧邻配料表/食品添加剂、底部条码与警示语，训练检测器绝不串行或外扩；
  3. 四类实拍极端成像退化：清晰、强反光高光斑（glare）、弱光欠曝+ISO噪点+微虚焦（low_light）、
     大角度斜拍+3D透视+圆柱瓶曲面弯曲（tilt/curve）；
  4. 100% 精准零噪声标注：同步输出 Stage 1 整表 ROI、Stage 2 矫正表三行框、Stage 3 高清行图及净文本。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_CANDIDATES = [
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]

PALETTES = [
    # (bg_rgb, fg_rgb, border_rgb, outer_bg_rgb)
    ((248, 248, 246), (22, 24, 28), (35, 38, 42), (235, 232, 224)),     # 白底黑字
    ((244, 248, 255), (20, 56, 138), (28, 66, 148), (228, 238, 250)),   # 蓝字酸奶盒
    ((142, 24, 28), (245, 240, 235), (230, 215, 210), (120, 18, 22)),   # 红底白字咖啡瓶
    ((242, 222, 165), (38, 28, 18), (55, 42, 25), (224, 198, 135)),     # 牛皮纸/黄底
    ((26, 30, 36), (232, 212, 152), (210, 188, 128), (18, 22, 28)),     # 黑底金字
    ((245, 248, 238), (28, 86, 44), (36, 98, 52), (220, 234, 212)),     # 绿字软包装
    ((252, 242, 232), (96, 42, 24), (112, 54, 34), (236, 215, 196)),    # 棕字饼干袋
    ((32, 74, 118), (248, 248, 248), (225, 235, 245), (24, 58, 96)),    # 深蓝底白字
]

INGREDIENTS_SNIPPETS = [
    "配料：生牛乳、白砂糖、无水奶油、牛奶蛋白粉、羟丙基二淀粉磷酸酯、保加利亚乳杆菌、嗜热链球菌。",
    "配料：水、全脂乳粉、白砂糖、咖啡浓缩液、速溶咖啡、食品添加剂（碳酸氢钠、单双甘油脂肪酸酯、微晶纤维素）。",
    "配料：小麦粉、植物油、白砂糖、食用盐、谷氨酸钠、辣椒粉、花椒粉、食品添加剂（碳酸氢铵、磷酸二氢钙）。",
    "配料：水、果葡糖浆、白砂糖、食品添加剂（二氧化碳、焦糖色、磷酸、咖啡因）、食用香精。",
    "贮存条件：置于阴凉干燥处，避免阳光直射。开启后请冷藏并尽快饮用。产品标准代号：GB/T 21733。",
    "委托方：某食品有限公司  地址：广东省深圳市南山区高新南路  生产日期见瓶盖喷码  保质期：9个月。",
]

EXTRA_ROWS_POOL = [
    ("脂肪", lambda rng: (f"{rng.choice([0, 0.5, 1.3, 3.2, 6.8, 12.5, 24.0, 31.6])}", "g", 60.0)),
    ("—饱和脂肪", lambda rng: (f"{rng.choice([0, 0.9, 1.8, 2.8, 4.5, 8.2])}", "g", 20.0)),
    ("—反式脂肪", lambda rng: ("0", "g", None)),
    ("碳水化合物", lambda rng: (f"{rng.choice([0, 4.5, 6.2, 10.6, 12.0, 38.5, 62.4, 74.0])}", "g", 300.0)),
    ("—糖", lambda rng: (f"{rng.choice([0, 3.5, 5.5, 9.5, 14.2])}", "g", None)),
    ("膳食纤维", lambda rng: (f"{rng.choice([1.2, 2.5, 4.8, 7.6])}", "g", 25.0)),
    ("钙", lambda rng: (f"{rng.choice([80, 95, 110, 120, 150])}", "mg", 800.0)),
]


def _load_fonts() -> list[str]:
    avail = [p for p in FONT_CANDIDATES if Path(p).is_file()]
    if not avail:
        raise RuntimeError("未找到可用中文字体")
    return avail


def _sample_nutrients(rng: random.Random) -> tuple[dict, str]:
    """按 GB 28050 精确公式采样能量/蛋白质/钠三行及单位排版风格。"""
    unit_style = rng.choices(
        ["en", "zh", "zh_en_full", "zh_en_half"],
        weights=[0.42, 0.32, 0.16, 0.10],
    )[0]
    basis = rng.choice(["每100克", "每100g", "每100毫升", "每100mL", "每份(30g)", "每份(250mL)"])

    # 覆盖 0 值、小数、大数值等全谱段
    if rng.random() < 0.08:
        e_val = 0
        p_val = 0
        s_val = rng.choice([0, 12, 25, 36])
    else:
        e_val = rng.choice([
            rng.randint(70, 450),
            rng.randint(450, 1200),
            rng.randint(1200, 2650),
        ])
        if rng.random() < 0.18:
            p_val = 0
        elif rng.random() < 0.72:
            p_val = round(rng.uniform(0.5, 24.5), 1)
        else:
            p_val = rng.randint(1, 28)
        s_val = rng.choice([
            0,
            rng.randint(8, 95),
            rng.randint(100, 680),
            rng.randint(700, 1950),
        ])

    e_pct = int(round(e_val / 8400.0 * 100.0))
    p_pct = int(round(p_val / 60.0 * 100.0))
    s_pct = int(round(s_val / 2000.0 * 100.0))

    def fmt_num(v):
        if isinstance(v, float) and v.is_integer() and rng.random() < 0.5:
            return str(int(v))
        return str(v)

    def fmt_unit(kind: str) -> str:
        if unit_style == "en":
            return {"e": "kJ", "p": "g", "s": "mg"}[kind]
        if unit_style == "zh":
            return {"e": "千焦", "p": "克", "s": "毫克"}[kind]
        if unit_style == "zh_en_full":
            return {"e": "千焦（kJ）", "p": "克（g）", "s": "毫克（mg）"}[kind]
        return {"e": "千焦(kJ)", "p": "克(g)", "s": "毫克(mg)"}[kind]

    e_u, p_u, s_u = fmt_unit("e"), fmt_unit("p"), fmt_unit("s")
    rows = {
        "energy_row": (
            "能量",
            f"{fmt_num(e_val)}{e_u}",
            f"{e_pct}%",
            f"能量 {fmt_num(e_val)}{e_u} {e_pct}%",
        ),
        "protein_row": (
            "蛋白质",
            f"{fmt_num(p_val)}{p_u}",
            f"{p_pct}%",
            f"蛋白质 {fmt_num(p_val)}{p_u} {p_pct}%",
        ),
        "sodium_row": (
            "钠",
            f"{fmt_num(s_val)}{s_u}",
            f"{s_pct}%",
            f"钠 {fmt_num(s_val)}{s_u} {s_pct}%",
        ),
    }
    return rows, basis


def _apply_degradation(img_rgb: np.ndarray, mode: str, rng: random.Random) -> np.ndarray:
    """按目标退化模式施加真实感反光、弱光噪点、模糊与压缩。"""
    arr = img_rgb.astype(np.float32)
    h, w = arr.shape[:2]

    if mode in ("glare", "glare_tilt"):
        # 1~2 处斜向高光带/椭圆形反光斑，模拟塑料袋/铝箔/玻璃瓶反光
        for _ in range(rng.randint(1, 2)):
            cx = rng.uniform(0.15, 0.85) * w
            cy = rng.uniform(0.15, 0.85) * h
            rx = rng.uniform(0.12, 0.42) * w
            ry = rng.uniform(0.06, 0.25) * h
            ang = rng.uniform(-0.8, 0.8)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            dx, dy = xx - cx, yy - cy
            u = dx * math.cos(ang) + dy * math.sin(ang)
            v = -dx * math.sin(ang) + dy * math.cos(ang)
            spot = np.exp(-0.5 * ((u / max(rx, 1.0)) ** 2 + (v / max(ry, 1.0)) ** 2))
            strength = rng.uniform(85.0, 175.0)
            arr = arr + spot[:, :, None] * strength

    if mode in ("low_light", "low_light_tilt"):
        # 欠曝 + 暖/冷色偏 + ISO 传感器颗粒噪点 + 轻微失焦
        gamma = rng.uniform(1.5, 2.5)
        gain = rng.uniform(0.32, 0.62)
        arr = ((np.clip(arr, 0, 255) / 255.0) ** gamma) * 255.0 * gain
        tint = np.array([rng.uniform(0.92, 1.08), rng.uniform(0.94, 1.04), rng.uniform(0.88, 1.08)], dtype=np.float32)
        arr = arr * tint[None, None, :]
        sigma = rng.uniform(6.0, 18.0)
        arr = arr + rng.gauss(0, 1) * 2.0 + np.random.default_rng(rng.randint(0, 10**9)).normal(0, sigma, arr.shape)

    # 轻度照明渐变（真实手持拍照几乎总有非均匀打光）
    grad_x = np.linspace(rng.uniform(0.85, 1.05), rng.uniform(0.85, 1.05), w, dtype=np.float32)
    grad_y = np.linspace(rng.uniform(0.88, 1.05), rng.uniform(0.88, 1.05), h, dtype=np.float32)
    arr = arr * (grad_y[:, None, None] * grad_x[None, :, None])

    out = np.clip(arr, 0, 255).astype(np.uint8)
    if mode in ("low_light", "low_light_tilt") and rng.random() < 0.65:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), rng.uniform(0.5, 1.3))
    elif rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 0.7))
    return out


def _render_table_card(font_path: str, rng: random.Random):
    """渲染高保真正视营养成分表及精确三行像素框，返回 (table_img, row_records, palette)。"""
    pal = rng.choice(PALETTES)
    bg, fg, border, outer_bg = pal
    nutrients, basis = _sample_nutrients(rng)

    # 表格尺寸与字号随机化
    font_size = rng.randint(24, 42)
    title_size = int(font_size * rng.uniform(1.05, 1.25))
    font = ImageFont.truetype(font_path, font_size)
    font_title = ImageFont.truetype(font_path, title_size)

    col_w1 = int(font_size * rng.uniform(5.8, 7.6))
    col_w2 = int(font_size * rng.uniform(5.6, 7.6))
    col_w3 = int(font_size * rng.uniform(5.0, 6.4))
    pad_x = int(font_size * 0.55)
    table_w = pad_x * 2 + col_w1 + col_w2 + col_w3
    row_h = int(font_size * rng.uniform(1.38, 1.72))

    # 组装完整表格行（含干扰中间行：脂肪/饱和脂肪/反式脂肪/碳水化合物/糖/钙）
    mid_rows = []
    # 脂肪几乎必有
    for name, fn in EXTRA_ROWS_POOL[:5]:
        if name in ("脂肪", "碳水化合物") or rng.random() < 0.55:
            val_s, u_s, base = fn(rng)
            u_txt = u_s if rng.random() < 0.6 else ("克" if u_s == "g" else "毫克")
            pct_s = f"{int(round(float(val_s) / base * 100))}%" if base else ""
            mid_rows.append((None, name, f"{val_s}{u_txt}", pct_s, ""))
    tail_rows = []
    for name, fn in EXTRA_ROWS_POOL[5:]:
        if rng.random() < 0.35:
            val_s, u_s, base = fn(rng)
            pct_s = f"{int(round(float(val_s) / base * 100))}%" if base else ""
            tail_rows.append((None, name, f"{val_s}{u_s}", pct_s, ""))

    all_rows = [
        ("energy_row", *nutrients["energy_row"]),
        ("protein_row", *nutrients["protein_row"]),
        *mid_rows,
        ("sodium_row", *nutrients["sodium_row"]),
        *tail_rows,
    ]

    margin = int(font_size * rng.uniform(0.9, 1.6))
    title_h = int(title_size * 1.6)
    header_h = int(row_h * 1.15)
    footer_h = int(font_size * 1.4) if rng.random() < 0.45 else int(font_size * 0.5)
    card_w = table_w + margin * 2
    card_h = margin * 2 + title_h + header_h + row_h * len(all_rows) + footer_h

    im = Image.new("RGB", (card_w, card_h), bg)
    draw = ImageDraw.Draw(im)

    tx0, ty0 = margin, margin
    tx1 = tx0 + table_w
    # 标题
    title_text = "营养成分表"
    tb = draw.textbbox((0, 0), title_text, font=font_title)
    tw_t = tb[2] - tb[0]
    draw.text((tx0 + (table_w - tw_t) // 2, ty0 + int(title_size * 0.2)), title_text, fill=fg, font=font_title)

    box_top = ty0 + title_h
    box_bot = box_top + header_h + row_h * len(all_rows)
    line_w = rng.choice([2, 3])
    draw.rectangle([tx0, box_top, tx1, box_bot], outline=border, width=line_w)

    # 表头
    nrv_hdr = rng.choice(["NRV%", "营养素参考值%", "营养素参考值(%)"])
    font_hdr = ImageFont.truetype(font_path, max(16, int(font_size * (0.76 if len(nrv_hdr) > 5 else 0.92))))
    hy = box_top + (header_h - font_size) // 2
    draw.text((tx0 + pad_x, hy), "项目", fill=fg, font=font_hdr)
    draw.text((tx0 + pad_x + col_w1, hy), basis, fill=fg, font=font_hdr)
    draw.text((tx0 + pad_x + col_w1 + col_w2, hy), nrv_hdr, fill=fg, font=font_hdr)
    draw.line([tx0, box_top + header_h, tx1, box_top + header_h], fill=border, width=line_w)

    has_grid_h = rng.random() < 0.55
    has_grid_v = rng.random() < 0.25
    if has_grid_v:
        draw.line([tx0 + pad_x + col_w1 - 8, box_top, tx0 + pad_x + col_w1 - 8, box_bot], fill=border, width=1)
        draw.line([tx0 + pad_x + col_w1 + col_w2 - 8, box_top, tx0 + pad_x + col_w1 + col_w2 - 8, box_bot], fill=border, width=1)

    target_rows = []
    cur_y = box_top + header_h
    for lbl, name, amt, pct, full_text in all_rows:
        ry = cur_y + (row_h - font_size) // 2
        x_name = tx0 + pad_x
        x_amt = tx0 + pad_x + col_w1 + rng.randint(-6, 12)
        x_pct = tx0 + pad_x + col_w1 + col_w2 + rng.randint(0, 16)
        b1 = draw.textbbox((x_name, ry), name, font=font)
        draw.text((x_name, ry), name, fill=fg, font=font)
        b2 = draw.textbbox((x_amt, ry), amt, font=font)
        draw.text((x_amt, ry), amt, fill=fg, font=font)
        b3 = b2
        if pct:
            b3 = draw.textbbox((x_pct, ry), pct, font=font)
            draw.text((x_pct, ry), pct, fill=fg, font=font)

        if lbl is not None:
            rx0 = max(tx0 + 2, min(b1[0], b2[0]) - 6)
            ry0 = max(cur_y + 1, min(b1[1], b2[1], b3[1]) - 4)
            rx1 = min(tx1 - 2, max(b1[2], b2[2], b3[2]) + 6)
            ry1 = min(cur_y + row_h - 1, max(b1[3], b2[3], b3[3]) + 4)
            target_rows.append({
                "row_label": lbl,
                "bbox": [int(rx0), int(ry0), int(rx1), int(ry1)],
                "text": full_text,
            })

        cur_y += row_h
        if has_grid_h and cur_y < box_bot:
            draw.line([tx0, cur_y, tx1, cur_y], fill=border, width=1)

    if footer_h > font_size:
        f_small = ImageFont.truetype(font_path, max(14, int(font_size * 0.65)))
        draw.text((tx0 + pad_x, box_bot + 6), "儿童青少年应避免过量摄入盐油糖。", fill=fg, font=f_small)

    return im, target_rows, pal, (tx0, ty0, tx1, box_bot)


def _embed_on_packaging(card: Image.Image, pal, font_path: str, mode: str, rng: random.Random, bg_paths: list[Path] | None = None):
    """将营养成分表嵌入真实食品包装背景或仿真实拍底图（含配料与条码干扰）并施加旋转/透视，输出 Stage 1 全图与精确整表框。"""
    bg, fg, border, outer_bg = pal
    cw, ch = card.size
    scale = rng.uniform(0.45, 0.95)
    nw, nh = max(180, int(cw * scale)), max(180, int(ch * scale))
    small_card = card.resize((nw, nh), Image.Resampling.LANCZOS)

    full_w = int(nw * rng.uniform(1.7, 2.8))
    full_h = int(nh * rng.uniform(1.6, 2.5))
    if bg_paths and rng.random() < 0.72:
        try:
            with Image.open(rng.choice(bg_paths)) as bg_im:
                canvas = bg_im.convert("RGB").resize((full_w, full_h), Image.Resampling.BILINEAR)
            # 轻度模糊背景纹理使真实感自然且突出前景营养表
            if rng.random() < 0.5:
                canvas = canvas.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.8, 2.2)))
        except Exception:
            canvas = Image.new("RGB", (full_w, full_h), outer_bg)
    else:
        canvas = Image.new("RGB", (full_w, full_h), outer_bg)
    draw = ImageDraw.Draw(canvas)

    # 背景色块与配料表干扰文字（专门训练 Stage 1 不把配料表混入营养表）
    f_ing = ImageFont.truetype(font_path, max(16, int(nw * 0.036)))
    ox = rng.randint(int(full_w * 0.12), max(int(full_w * 0.14), full_w - nw - int(full_w * 0.12)))
    oy = rng.randint(int(full_h * 0.12), max(int(full_h * 0.14), full_h - nh - int(full_h * 0.12)))

    # 左侧和上方放干扰配料文字
    snippet = rng.choice(INGREDIENTS_SNIPPETS)
    for k in range(6):
        draw.text((max(8, ox - int(nw * 0.72)), oy + k * int(nw * 0.055)), snippet[:18], fill=fg, font=f_ing)
        draw.text((ox, max(8, oy - int(nh * 0.35) + k * int(nw * 0.05))), snippet[:24], fill=fg, font=f_ing)

    # 底部画简易条码干扰
    bc_y = min(full_h - 60, oy + nh + 18)
    for bx in range(ox + 15, min(full_w - 20, ox + nw - 15), 7):
        if rng.random() < 0.65:
            draw.rectangle([bx, bc_y, bx + rng.choice([2, 4]), min(full_h - 10, bc_y + 42)], fill=fg)

    canvas.paste(small_card, (ox, oy))
    corners = np.array([[ox, oy], [ox + nw, oy], [ox + nw, oy + nh], [ox, oy + nh]], dtype=np.float32)

    arr = np.asarray(canvas)
    # 旋转与 3D 透视变换
    if "tilt" in mode or rng.random() < 0.55:
        angle = rng.uniform(-38.0, 38.0) if "tilt" in mode else rng.uniform(-12.0, 12.0)
        M_rot = cv2.getRotationMatrix2D((full_w / 2.0, full_h / 2.0), angle, 1.0)
        arr = cv2.warpAffine(arr, M_rot, (full_w, full_h), borderMode=cv2.BORDER_REPLICATE)
        ones = np.ones((4, 1), dtype=np.float32)
        corners = (np.hstack([corners, ones]) @ M_rot.T).astype(np.float32)

    # 轻度 3D 梯形透视
    jitter = rng.uniform(0.03, 0.09) if "tilt" in mode else rng.uniform(0.01, 0.04)
    src = np.array([[0, 0], [full_w, 0], [full_w, full_h], [0, full_h]], dtype=np.float32)
    dst = src + np.array([
        [rng.uniform(0, jitter) * full_w, rng.uniform(0, jitter) * full_h],
        [-rng.uniform(0, jitter) * full_w, rng.uniform(0, jitter) * full_h],
        [-rng.uniform(0, jitter) * full_w, -rng.uniform(0, jitter) * full_h],
        [rng.uniform(0, jitter) * full_w, -rng.uniform(0, jitter) * full_h],
    ], dtype=np.float32)
    M_p = cv2.getPerspectiveTransform(src, dst)
    arr = cv2.warpPerspective(arr, M_p, (full_w, full_h), borderMode=cv2.BORDER_REPLICATE)
    corners = cv2.perspectiveTransform(corners[None], M_p)[0]

    arr = _apply_degradation(arr, mode, rng)
    x0 = max(0, int(round(float(corners[:, 0].min()))))
    y0 = max(0, int(round(float(corners[:, 1].min()))))
    x1 = min(full_w, int(round(float(corners[:, 0].max()))))
    y1 = min(full_h, int(round(float(corners[:, 1].max()))))
    return Image.fromarray(arr), [x0, y0, x1, y1]


def generate(out_dir: Path, count: int = 1200, seed: int = 20261227, bg_dir: Path | None = None):
    fonts = _load_fonts()
    rng = random.Random(seed)
    bg_paths = sorted(bg_dir.glob("*.jpg"))[:600] if (bg_dir and bg_dir.is_dir()) else None
    out_dir.mkdir(parents=True, exist_ok=True)
    full_dir = out_dir / "full_images"
    rect_dir = out_dir / "rect_tables"
    crop_dir = out_dir / "row_crops"
    for d in (full_dir, rect_dir, crop_dir):
        d.mkdir(parents=True, exist_ok=True)

    modes = ["clear", "glare", "low_light", "tilt", "glare_tilt", "low_light_tilt"]
    weights = [0.20, 0.22, 0.22, 0.16, 0.10, 0.10]

    records = []
    for i in range(1, count + 1):
        sid = f"SYNTH_{i:04d}"
        mode = rng.choices(modes, weights=weights)[0]
        font_path = rng.choice(fonts)
        card, rows, pal, _ = _render_table_card(font_path, rng)

        # Stage 1 全图（带真实包装背景、旋转透视与退化）
        full_im, table_bbox = _embed_on_packaging(card, pal, font_path, mode, rng, bg_paths=bg_paths)
        full_file = f"{sid}_full.jpg"
        full_im.save(full_dir / full_file, format="JPEG", quality=rng.randint(72, 92))

        # Stage 2 矫正表图（施加同分布反光/弱光/轻微残余透视 ±2.5°，贴合真实矫正后分布）
        card_arr = np.asarray(card)
        cw, ch = card.size
        # 轻度残余旋转 ±2.5° + 退化
        rem_ang = rng.uniform(-2.5, 2.5)
        M_rem = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), rem_ang, 1.0)
        card_arr = cv2.warpAffine(card_arr, M_rem, (cw, ch), borderMode=cv2.BORDER_REPLICATE)
        card_arr = _apply_degradation(card_arr, mode.replace("_tilt", ""), rng)
        rect_im = Image.fromarray(card_arr)
        rect_file = f"{sid}_rect.jpg"
        rect_im.save(rect_dir / rect_file, format="JPEG", quality=rng.randint(75, 93))

        # 更新轻微残余旋转后的行框并导出 Stage 3 行裁图
        out_rows = []
        for r in rows:
            x0, y0, x1, y1 = r["bbox"]
            pts = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], dtype=np.float32)
            tpts = pts @ M_rem.T
            nx0 = max(0, int(round(float(tpts[:, 0].min()))))
            ny0 = max(0, int(round(float(tpts[:, 1].min()))))
            nx1 = min(cw, int(round(float(tpts[:, 0].max()))))
            ny1 = min(ch, int(round(float(tpts[:, 1].max()))))
            crop_file = f"{sid}_{r['row_label']}.jpg"
            rect_im.crop((max(0, nx0 - 2), max(0, ny0 - 2), min(cw, nx1 + 2), min(ch, ny1 + 2))).save(
                crop_dir / crop_file, format="JPEG", quality=rng.randint(78, 95)
            )
            out_rows.append({
                "row_label": r["row_label"],
                "bbox": [nx0, ny0, nx1, ny1],
                "text": r["text"],
                "crop_file": crop_file,
            })

        records.append({
            "id": sid,
            "mode": mode,
            "full_file": full_file,
            "full_width": full_im.width,
            "full_height": full_im.height,
            "table_bbox": table_bbox,
            "rect_file": rect_file,
            "rect_width": rect_im.width,
            "rect_height": rect_im.height,
            "rows": out_rows,
        })
        if i % 200 == 0 or i == count:
            print(f"[synth] generated {i}/{count} hard-case nutrition labels", flush=True)

    (out_dir / "synth_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    print(f"[synth] DONE: {count} samples saved to {out_dir}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=1200)
    p.add_argument("--seed", type=int, default=20261227)
    p.add_argument("--bg-dir", type=Path, default=None, help="真实包装背景图目录（提升真背景泛化）")
    args = p.parse_args()
    generate(args.out, count=args.count, seed=args.seed, bg_dir=args.bg_dir)


if __name__ == "__main__":
    main()
