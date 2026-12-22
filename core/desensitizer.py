"""统一源图。仅处理明确登记的遮罩，不依赖自动隐私检测。"""
from __future__ import annotations

from io import BytesIO
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_PIXELS = 32_000_000
MAX_BYTES = 40 * 1024 * 1024


def sanitize(raw: bytes, masks=()) -> bytes:
    """归正 EXIF 方向，按归正后的左上/右下像素坐标遮盖，返回无 EXIF 的 RGB PNG。"""
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("请选择 40 MiB 以内的单张图片")
    if not isinstance(masks, (tuple, list)):
        raise ValueError("遮罩列表无效")
    try:
        with Image.open(BytesIO(raw)) as src:
            if src.width * src.height > MAX_PIXELS or getattr(src, "n_frames", 1) != 1:
                raise ValueError("仅接受不超过 3200 万像素的单帧图片")
            oriented = ImageOps.exif_transpose(src)
            # 对透明部分统一铺白底，防止显示与训练内容不一致。
            image = Image.new("RGB", oriented.size, "white")
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                overlay = oriented.convert("RGBA")
                image.paste(overlay, mask=overlay.getchannel("A"))
            else:
                image.paste(oriented.convert("RGB"))
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("图片损坏、分辨率过大或格式不受支持") from exc
    for box in masks:
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(type(n) is not int for n in box)
                or not 0 <= box[0] < box[2] <= image.width
                or not 0 <= box[1] < box[3] <= image.height):
            raise ValueError("遮罩须为归正图内的整数像素 [left, top, right, bottom]")
        image.paste((0, 0, 0), tuple(box))
    out = BytesIO()
    image.save(out, format="PNG")
    with Image.open(out) as check:
        if (check.size != image.size or check.getexif() or check.info
                or check.tobytes() != image.tobytes()):
            raise ValueError("归正图尺寸、像素方向或元数据复验失败")
    return out.getvalue()
