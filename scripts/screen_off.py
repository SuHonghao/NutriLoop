"""对 OFF 候选进行离线 OCR 试读。仅用于快速复核，不写训练集或评测真值。"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import re

from core.inference import group_tokens, LABELS
from scripts.fetch_openfoodfacts_cn import inspect_jpeg, safe_record


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def ocr_reader():
    from rapidocr_onnxruntime import RapidOCR
    from PIL import Image, ImageOps
    import numpy as np

    engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)

    def run(path):
        with Image.open(path) as im:
            bgr = np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(im).convert("RGB"))[:, :, ::-1])
        blocks, _ = engine(bgr, use_cls=True)
        return blocks or []
    return run


def screening(folder, reader=None):
    folder = Path(folder)
    target = folder / "off_screening.csv"
    if target.exists():
        raise FileExistsError(f"已存在 {target}，请先备份")
    if any(p.casefold() in ("data_assets", "registry", "locked_test") for p in folder.resolve().parts):
        raise ValueError("只能在独立候选目录试读")
    manifest = read(folder / "off_metadata.csv")
    path = folder / "off_visual.csv"
    notes = {r["product_id"]: r for r in read(path)} if path.is_file() else {}
    reader = reader or ocr_reader()
    output = []
    for row in manifest:
        key = row["product_id"]
        path = folder / row["file"]
        if (not re.fullmatch("OFF_[0-9]{1,24}", key) or row["file"] != key + ".jpg"
                or path.is_symlink() or not path.is_file()):
            raise ValueError("文件名与商品编号不匹配")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"{key} 图片摘要不符")
        inspect_jpeg(raw)
        blocks = reader(path)
        lines = group_tokens([(q, (s, prob)) for q, s, prob in blocks])
        guesses = [" / ".join(r["text"] for r in lines if r["row_label"] == label)
                   for label in LABELS]
        text = "\n".join(t[1] for t in blocks)
        basis = re.search(r"每(?:100(?:克|毫升|g|ml)|份[^\n]{0,12})", text, re.I)
        group = "需细看" if any(guesses) else "暂缓"
        reason = "仅据 OCR 行名初筛，请检查原图。"
        if all(guesses) and basis and all("%" in s or "％" in s for s in guesses):
            group = "优先复核"
        hint = notes.get(key)
        draft = ""
        base = basis.group() if basis else ""
        if hint:
            if hint["sha256"] != row["sha256"]:
                raise ValueError(f"{key} 看图提示与原图不一致")
            draft = hint.get("draft", "")
            reason = (f"验证草稿 {draft} · " if draft else "") + hint["reason"]
            group, base = hint["group"], hint["basis"]
        output.append(safe_record(dict(product_id=key, group=group, draft=draft, basis=base,
                       energy=guesses[0], protein=guesses[1], sodium=guesses[2],
                       reason=reason, ocr_text=text)))
    if not output:
        raise ValueError("没有已下载的照片")
    with target.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    print(screening(p.parse_args().directory))
