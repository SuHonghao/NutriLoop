"""只采集 OFF 公开候选。批量使用 AWS 实拍图，小批可选 OFF 的 .full.jpg 选区。"""
from __future__ import annotations

import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from PIL import Image

SEARCH = "https://world.openfoodfacts.org/api/v2/search?"
OFF_FIELDS = "code,product_name,product_name_zh,images,image_nutrition_url,selected_images,lang,languages_tags"
LICENSE = "https://creativecommons.org/licenses/by-sa/3.0/"
OFF = "https://images.openfoodfacts.org/images/products/"
AWS = "https://openfoodfacts-images.s3.eu-west-3.amazonaws.com/data/"
AGENT = "NutriLoopCourseProject/1.0 (ShenzhenUniversity)"
MAX_BYTES = 20_000_000


def barcode_to_path(code):
    if not re.fullmatch(r"[0-9]{1,24}", code):
        raise ValueError("条码只能是数字")
    value = code.zfill(13)
    return "/".join((value[:3], value[3:6], value[6:9], value[9:]))


def candidate(product):
    """保留营养选区与原始上传图的对应关系。销售地与标签语言只供初筛。"""
    code = str(product.get("code", ""))
    name = product.get("product_name_zh") or product.get("product_name") or ""
    page = f"https://world.openfoodfacts.org/product/{code}"
    images = product.get("images") or {}
    nutrition = images.get("nutrition_zh") or {}
    rev, imgid = (str(nutrition.get(k) or "") for k in ("rev", "imgid"))
    size = (nutrition.get("sizes") or {}).get("full") or {}
    uploader = (images.get(imgid) or {}).get("uploader") or ""
    credit = "Open Food Facts contributors" + (f" / {uploader}" if uploader else "")
    row = dict(product_id=f"OFF_{code}", barcode=code, product_name=name, name=name,
               lang_key="nutrition_zh" if nutrition else "", product_url=page, source_url=page,
               image_url="", raw_url="", imgid=imgid, rev=rev,
               selected_width=size.get("w", ""), selected_height=size.get("h", ""),
               attribution=credit, license="CC BY-SA 3.0", license_url=LICENSE,
               db_license="ODbL / DbCL", file="", width="", height="", sha256="",
               status="needs_manual_review")
    if not re.fullmatch("[0-9]{1,24}", code):
        row["status"] = "invalid_code"
        return row
    folder = barcode_to_path(code)
    if re.fullmatch("[0-9]+", rev):
        row["image_url"] = f"{OFF}{folder}/nutrition_zh.{rev}.full.jpg"
    if re.fullmatch("[0-9]+", imgid):
        row["raw_url"] = f"{AWS}{folder}/{imgid}.jpg"
    if row["image_url"] or row["raw_url"]:
        return row
    # 兼容旧响应。若只给出了缩略图，不声称它是原图。
    selected = (product.get("selected_images") or {}).get("nutrition") or {}
    zh = next((url for size in ("full", "display", "small")
               for lang, url in (selected.get(size) or {}).items()
               if lang.lower().split("-")[0] == "zh" and url), "")
    hint = (str(product.get("lang", "")).startswith("zh")
            or any(k.startswith("zh") for k in product.get("languages_codes") or {})
            or "en:chinese" in (product.get("languages_tags") or []))
    link = zh or product.get("image_nutrition_url") or ""
    if not zh and not hint:
        row["status"] = "no_chinese_hint"
    elif not link.startswith(OFF) or urlparse(link).netloc != "images.openfoodfacts.org":
        row["status"] = "missing_nutrition_image"
    else:
        row["lang_key"] = "selected_zh" if zh else "language_hint_only"
        row["image_url"] = link
    return row


def fetch(user_agent, url):
    req = Request(url, headers={"User-Agent": user_agent})
    with urlopen(req, timeout=35) as response:
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("文件过大")
    return raw


def search_page(agent, number):
    query = urlencode(dict(countries_tags_en="china", states_tags_en="nutrition-photo-selected",
                           page_size=50, page=number, fields=OFF_FIELDS), safe=",")
    for attempt in range(3):
        try:
            data = json.loads(fetch(agent, SEARCH + query))
            if not isinstance(data["products"], list) or int(data.get("page", number)) != number:
                raise ValueError("搜索页与请求不匹配")
            return data
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                raise
            if attempt == 2:
                raise
            delay = (exc.headers or {}).get("Retry-After", "") if isinstance(exc, HTTPError) else ""
            time.sleep(max(16 * (attempt + 1), int(delay) if delay.isdigit() else 0))


def inspect_jpeg(raw):
    with Image.open(BytesIO(raw)) as img:
        if img.format != "JPEG" or img.width * img.height > 32_000_000:
            raise ValueError("非 JPEG 或像素超限")
        if 34853 in img.getexif():
            raise ValueError("含 GPS 元数据，跳过")
        img.load()
        return img.size


def safe_record(row):
    return {k: "'" + str(v) if str(v).lstrip().startswith(("=", "+", "-", "@"))
            else v for k, v in row.items()}


def collect(dest: Path, contact: str, pages: int, download: int, *, mode="auto",
            min_side=0, skip_water=False, page_numbers=None):
    if contact and (not re.fullmatch(r"[^@\s]+@[^@\s]+", contact) or not contact.isascii()):
        raise ValueError("请在 User-Agent 中填写有效联系邮箱")
    if not 1 <= pages <= 50 or not 0 <= download <= 1000 or min_side < 0:
        raise ValueError("请核对页数、图片数与最小边长")
    if mode not in ("auto", "aws", "selected") or (mode == "selected" and download > 10):
        raise ValueError("超过 10 张请用 aws 或 auto 模式")
    bulk = mode == "aws" or (mode == "auto" and download > 10)
    agent = f"NutriLoop/3.0 ({contact})" if contact else AGENT
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError("请使用新的空目录")
    seen, digests = set(), set()
    saved = direct_calls = 0
    numbers = page_numbers if page_numbers is not None else range(1, pages + 1)
    with (dest / "candidates.csv").open("x", encoding="utf-8-sig", newline="") as audit, \
         (dest / "off_metadata.csv").open("x", encoding="utf-8-sig", newline="") as manifest:
        columns = [*candidate({}), "search_page", "search_count", "variant"]
        log, valid = (csv.DictWriter(f, fieldnames=columns) for f in (audit, manifest))
        log.writeheader()
        valid.writeheader()
        for index, page in enumerate(numbers):
            if index:
                time.sleep(14.5)
            data = search_page(agent, page)
            if not data["products"]:
                break
            for item in data["products"]:
                row = candidate(item)
                row.update(search_page=page, search_count=data.get("count", ""), variant="")
                code = row["barcode"]
                if code in seen:
                    row["status"] = "duplicate_product"
                seen.add(code)
                if row["status"] == "needs_manual_review" and min_side:
                    size = min(int(row[key] or 0) for key in ("selected_width", "selected_height"))
                    if size < min_side:
                        row["status"] = "small_or_unknown_selection"
                if (skip_water and row["status"] == "needs_manual_review"
                        and re.search("矿泉水|饮用天然水|纯净水|^农夫山泉$", row["name"])):
                    row["status"] = "water_name_hint"
                if row["status"] == "needs_manual_review" and download and saved < download:
                    url = row["raw_url"] if bulk else row["image_url"]
                    if not bulk and direct_calls >= 10:
                        row["status"] = "direct_limit"
                    elif not url:
                        row["status"] = "missing_requested_variant"
                    else:
                        row.update(source_url=url, variant="aws_raw" if bulk else
                                   ("off_full" if url.endswith(".full.jpg") else "off_legacy"))
                        try:
                            if not bulk:
                                direct_calls += 1
                            raw = fetch(agent, url)
                            row["width"], row["height"] = inspect_jpeg(raw)
                            digest = row["sha256"] = hashlib.sha256(raw).hexdigest()
                            if digest in digests:
                                row["status"] = "duplicate_image"
                            else:
                                file = f"OFF_{code}.jpg"
                                with (dest / file).open("xb") as fp:
                                    fp.write(raw)
                                row["file"] = file
                                digests.add(digest)
                                valid.writerow(safe_record(row))
                                manifest.flush()
                                saved += 1
                        except (OSError, ValueError, Image.DecompressionBombError) as exc:
                            row["status"] = f"fetch_failed:{getattr(exc, 'code', type(exc).__name__)}"
                        time.sleep(0.35 if bulk else 1.5)
                log.writerow(safe_record(row))
                audit.flush()
            print(f"第 {page} 页，已登记 {len(seen)} 款，已保存 {saved} 张", flush=True)
            if ((download and saved >= download) or direct_calls >= 10
                    or (page_numbers is None and page * 50 >= int(data.get("count") or 10**9))):
                break
    return saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contact", default="")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pages", type=int, default=1)
    p.add_argument("--download", type=int, default=0)
    p.add_argument("--mode", choices=["auto", "selected", "aws"], default="auto")
    p.add_argument("--min-side", type=int, default=0, help="选区最短边下限，像素")
    p.add_argument("--skip-water", action="store_true", help="跳过名称疑似普通饮用水的商品")
    args = p.parse_args()
    saved = collect(args.out, args.contact, args.pages, args.download,
                    mode=args.mode, min_side=args.min_side, skip_water=args.skip_water)
    if saved < args.download:
        raise SystemExit(f"已保留 {saved}/{args.download} 张。候选不足，详见 candidates.csv。")


if __name__ == "__main__":
    main()
