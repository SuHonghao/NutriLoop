"""Open Food Facts 公开补充源。网络查询与正式入组始终分开。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from PIL import Image

SEARCH = "https://world.openfoodfacts.org/api/v2/search?"
OFF_FIELDS = "code,product_name,lang,languages_codes,selected_images,image_nutrition_url"
LICENSE = "https://openfoodfacts.github.io/openfoodfacts-server/api/tutorials/license-be-on-the-legal-side/"


def candidate(product):
    """销售地、语言与营养图片分别筛选，无法判断文字清晰度的图片仍需人工验收。"""
    code = str(product.get("code", ""))
    versions = (product.get("selected_images") or {}).get("nutrition") or {}
    images = {lang: url for size in ("small", "display", "full")
              for lang, url in (versions.get(size) or {}).items() if url}
    url = next((v for k, v in images.items() if k.split("-")[0].lower() == "zh"), "")
    has_zh = (str(product.get("lang", "")).startswith("zh")
              or any(k.startswith("zh") for k in product.get("languages_codes") or {}))
    row = dict(barcode=code, name=product.get("product_name", ""),
               source_url=f"https://world.openfoodfacts.org/product/{code}",
               image_url=url or product.get("image_nutrition_url") or "",
               attribution="Open Food Facts contributors", license="CC BY-SA",
               db_license="ODbL / DbCL", license_url=LICENSE, file="", sha256="",
               status="needs_manual_review")
    u = urlparse(row["image_url"])
    if not re.fullmatch("[0-9]{1,24}", code):
        row["status"] = "invalid_code"
    elif not url and not has_zh:
        row["status"] = "no_chinese_hint"
    elif (u.scheme != "https" or u.netloc != "images.openfoodfacts.org"
          or not u.path.startswith("/images/products/")):
        row["status"] = "missing_nutrition_image"
    return row


def fetch(user_agent, url):
    req = Request(url, headers={"User-Agent": user_agent})
    with urlopen(req, timeout=20) as response:
        raw = response.read(20_000_001)
    if len(raw) > 20_000_000:
        raise ValueError("文件过大")
    return raw


def collect(dest: Path, contact: str, pages: int, download: int):
    if not re.fullmatch(r"[^@\s]+@[^@\s]+", contact) or not contact.isascii():
        raise ValueError("请在 User-Agent 中填写有效联系邮箱")
    if not 1 <= pages <= 50 or not 0 <= download <= 10:
        raise ValueError("限定 1–50 页，每次至多试取 10 张营养图")
    agent = f"NutriLoop/3.0 ({contact})"
    dest.mkdir(parents=True, exist_ok=True)
    seen, digests = set(), set()
    with (dest / "candidates.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(candidate({})))
        writer.writeheader()
        for page in range(1, pages + 1):
            if page > 1:
                time.sleep(6.2)  # 每分钟至多十次查询，逐页请求
            query = urlencode(dict(countries_tags_en="china", fields=OFF_FIELDS,
                                   page=page, page_size=50))
            products = json.loads(fetch(agent, SEARCH + query))["products"]
            if not products:
                break
            for item in products:
                row = candidate(item)
                code = row["barcode"]
                if code in seen:
                    row["status"] = "duplicate_product"
                seen.add(code)
                if row["status"] == "needs_manual_review" and download:
                    download -= 1
                    try:
                        raw = fetch(agent, row["image_url"])
                        with Image.open(BytesIO(raw)) as img:
                            if img.width * img.height > 32_000_000:
                                raise ValueError("图片过大")
                            img.load()
                        row["sha256"] = hashlib.sha256(raw).hexdigest()
                        if row["sha256"] in digests:
                            row["status"] = "duplicate_image"
                        else:
                            digests.add(row["sha256"])
                            row["file"] = f"OFF_{code}.jpg"
                            with (dest / row["file"]).open("xb") as file:
                                file.write(raw)
                    except (OSError, ValueError, Image.DecompressionBombError) as exc:
                        row["status"] = f"fetch_failed:{type(exc).__name__}"
                # 避免在电子表格打开外部贡献者填写的字段时执行公式。
                writer.writerow({k: "'" + str(v) if str(v).lstrip().startswith(("=", "+", "-", "@"))
                                 else v for k, v in row.items()})
                stream.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contact", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pages", type=int, default=1)
    p.add_argument("--download", type=int, default=0)
    args = p.parse_args()
    collect(args.out, args.contact, args.pages, args.download)
