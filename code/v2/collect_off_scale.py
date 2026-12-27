"""基于 Open Food Facts 高速 Search-a-licious (ElasticSearch) 接口全量扫描中文与大陆 69* 营养表并并发下载原图。

特性：
  1. 使用 https://search.openfoodfacts.org/search（无主站 503 限流，100 条/页秒级响应），
     三路联合去重扫描：
       - languages:"en:chinese" AND states_tags:"en:nutrition-photo-selected" (~5,903 条)
       - countries:"en:china" AND states_tags:"en:nutrition-photo-selected" (~655 条)
       - lang:"zh" AND states_tags:"en:nutrition-photo-selected" (~1,568 条)
  2. 精准锁定含中文营养表图（images.selected.nutrition.zh / 中国大陆 690-699 条码 / 中国销售商品），
     自动跳过无中文营养表的纯欧美包装；
  3. 严格零泄漏：自动剔除 locked_test 与 val_fixed 的全部条码；
  4. 16 线程优先从 AWS S3 公开镜像直下高分辨率原图（失败回退 nutrition_zh.{rev}.full.jpg），
     自动 EXIF 方向归正、剥离 GPS 隐私、SHA-256 去重并支持断点续传。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image, ImageOps

SAL_API = "https://search.openfoodfacts.org/search?"
AWS_BASE = "https://openfoodfacts-images.s3.eu-west-3.amazonaws.com/data/"
OFF_IMG_BASE = "https://images.openfoodfacts.org/images/products/"
USER_AGENT = "NutriLoopV2CourseProject/2.0 (ShenzhenUniversity; https://github.com/SuHonghao/NutriLoop)"
MAX_BYTES = 25_000_000


def _opener(proxy: str | None = None):
    p = proxy or os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or ""
    if p:
        return build_opener(ProxyHandler({"http": p, "https": p}))
    return build_opener()


def barcode_to_path(code: str) -> str:
    value = code.zfill(13)
    return "/".join((value[:3], value[3:6], value[6:9], value[9:]))


def load_excluded_barcodes(repo_root: Path) -> set[str]:
    """加载 locked_test 与 val_fixed 的全部条码，严防任何商品泄漏到 V2 训练集。"""
    excluded: set[str] = set()
    for rel in (
        "data_assets/ground_truth_eval/locked_test.json",
        "data_assets/ground_truth_eval/val_fixed.json",
    ):
        p = repo_root / rel
        if p.is_file():
            for row in json.loads(p.read_text(encoding="utf-8")):
                bc = str(row.get("barcode") or "").strip()
                if bc:
                    excluded.add(bc)
                    excluded.add(bc.lstrip("0"))
    return excluded


def extract_sal_candidate(hit: dict) -> dict | None:
    code = str(hit.get("code") or "").strip()
    if not re.fullmatch(r"[0-9]{6,24}", code):
        return None
    name = str(hit.get("product_name") or "").strip()
    countries = hit.get("countries_tags") or []
    langs = hit.get("languages_tags") or []
    lang = str(hit.get("lang") or "")

    is_gs1_cn = bool(re.match(r"^69[0-9]", code))
    is_china = "en:china" in countries
    is_zh_lang = lang.startswith("zh") or ("en:chinese" in langs)

    images = hit.get("images") or {}
    sel_nut = (images.get("selected") or {}).get("nutrition") or {}
    uploaded = images.get("uploaded") or {}

    # 优先选 selected.nutrition 中的 zh / zh-Hans / zh-CN；
    # 若为中国大陆 69* 条码或中国销售商品，也允许 fallback 到 en/其它语言键（常有国内包装被错标 en）
    chosen_lang = ""
    chosen = {}
    for lk in ("zh", "zh-Hans", "zh-CN", "zh-Hant", "zh-TW", "zh-HK"):
        if isinstance(sel_nut.get(lk), dict):
            chosen_lang = lk
            chosen = sel_nut[lk]
            break
    if not chosen and (is_gs1_cn or is_china):
        for lk, info in sel_nut.items():
            if isinstance(info, dict):
                chosen_lang = lk
                chosen = info
                break
    if not chosen:
        return None

    imgid = str(chosen.get("imgid") or "")
    rev = str(chosen.get("rev") or "")
    size_full = (chosen.get("sizes") or {}).get("full") or {}
    sel_w = int(size_full.get("w") or 0)
    sel_h = int(size_full.get("h") or 0)
    # 若 selected 里没有 imgid，看 uploaded 里是否刚好有同尺寸原图
    if not imgid and isinstance(uploaded, dict) and sel_w and sel_h:
        for uid, uinfo in uploaded.items():
            us = ((uinfo or {}).get("sizes") or {}).get("full") or {}
            if int(us.get("w") or 0) == sel_w and int(us.get("h") or 0) == sel_h:
                imgid = str(uid)
                break

    folder = barcode_to_path(code)
    raw_url = f"{AWS_BASE}{folder}/{imgid}.jpg" if re.fullmatch(r"[0-9]+", imgid) else ""
    selected_url = (
        f"{OFF_IMG_BASE}{folder}/nutrition_{chosen_lang}.{rev}.full.jpg"
        if (chosen_lang and re.fullmatch(r"[0-9]+", rev))
        else ""
    )
    if not raw_url and not selected_url:
        u = str(hit.get("image_nutrition_url") or "")
        if u:
            selected_url = re.sub(r"\.\d+\.jpg$", ".full.jpg", u)
        else:
            return None

    priority = 0
    if is_gs1_cn:
        priority += 60
    if is_china:
        priority += 35
    if chosen_lang.startswith("zh"):
        priority += 30
    if lang.startswith("zh"):
        priority += 15
    if min(sel_w, sel_h) >= 400:
        priority += 10

    return {
        "barcode": code,
        "product_name": name,
        "chosen_lang": chosen_lang,
        "imgid": imgid,
        "rev": rev,
        "raw_url": raw_url,
        "selected_url": selected_url,
        "sel_w": sel_w,
        "sel_h": sel_h,
        "is_gs1_cn": is_gs1_cn,
        "is_china": is_china,
        "is_zh_lang": is_zh_lang,
        "priority": priority,
        "product_url": f"https://world.openfoodfacts.org/product/{code}",
        "license": "CC BY-SA 3.0",
    }


def crawl_metadata_sal(out_dir: Path, proxy: str | None = None, page_size: int = 100, pace_sec: float = 0.25) -> list[dict]:
    opener = _opener(proxy)
    cache_dir = out_dir / "sal_pages"
    cache_dir.mkdir(parents=True, exist_ok=True)

    queries = [
        ("cn", 'countries:"en:china" AND states_tags:"en:nutrition-photo-selected"', 10),
        ("lang_zh", 'lang:"zh" AND states_tags:"en:nutrition-photo-selected"', 20),
        ("languages_zh", 'languages:"en:chinese" AND states_tags:"en:nutrition-photo-selected"', 65),
    ]

    all_products: dict[str, dict] = {}
    for tag, q, max_pages in queries:
        for page in range(1, max_pages + 1):
            cache_file = cache_dir / f"{tag}_p{page:03d}.json"
            if cache_file.is_file():
                data = json.loads(cache_file.read_text(encoding="utf-8"))
            else:
                url = SAL_API + urlencode({"q": q, "page_size": page_size, "page": page})
                data = None
                for attempt in range(4):
                    try:
                        req = Request(url, headers={"User-Agent": USER_AGENT})
                        with opener.open(req, timeout=30) as resp:
                            data = json.loads(resp.read().decode("utf-8"))
                        break
                    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                        wait = 1.5 * (attempt + 1)
                        print(f"[sal:{tag} p{page}] retry {attempt+1}/4 after {wait:.1f}s: {exc}", flush=True)
                        time.sleep(wait)
                if data is None:
                    print(f"[sal:{tag} p{page}] FAILED, continuing...", flush=True)
                    continue
                cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                time.sleep(pace_sec)

            hits = data.get("hits") or []
            total_count = int(data.get("count") or 0)
            for h in hits:
                cand = extract_sal_candidate(h)
                if cand is None:
                    continue
                bc = cand["barcode"]
                if bc not in all_products or cand["priority"] > all_products[bc]["priority"]:
                    all_products[bc] = cand
            if page == 1 or page % 10 == 0 or len(hits) < page_size:
                print(
                    f"[sal:{tag}] page {page} | hits={len(hits)} | api_total={total_count} | "
                    f"zh_candidates={len(all_products)}",
                    flush=True,
                )
            if not hits or (total_count and page * page_size >= total_count):
                break

    items = sorted(all_products.values(), key=lambda r: (-r["priority"], r["barcode"]))
    (out_dir / "candidates_sal.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return items


def _download_one(item: dict, img_dir: Path, proxy: str | None, min_side: int) -> dict:
    bc = item["barcode"]
    dst = img_dir / f"OFF_{bc}.jpg"
    if dst.is_file() and dst.stat().st_size > 4096:
        try:
            with Image.open(dst) as im:
                w, h = im.size
            sha = hashlib.sha256(dst.read_bytes()).hexdigest()
            return {**item, "status": "ok_cached", "file": str(dst.name), "width": w, "height": h, "sha256": sha}
        except Exception:
            dst.unlink(missing_ok=True)

    opener = _opener(proxy)
    urls = []
    if item.get("raw_url"):
        urls.append(("aws_raw", item["raw_url"]))
    if item.get("selected_url"):
        urls.append(("off_selected", item["selected_url"]))

    last_err = "no_url"
    for variant, url in urls:
        for attempt in range(3):
            try:
                req = Request(url, headers={"User-Agent": USER_AGENT})
                with opener.open(req, timeout=25) as resp:
                    raw = resp.read(MAX_BYTES + 1)
                if len(raw) > MAX_BYTES or len(raw) < 2048:
                    last_err = f"bad_size:{len(raw)}"
                    break
                with Image.open(BytesIO(raw)) as im:
                    im = ImageOps.exif_transpose(im)
                    im = im.convert("RGB")
                    w, h = im.size
                    if min(w, h) < min_side or w * h > 36_000_000:
                        last_err = f"bad_dim:{w}x{h}"
                        break
                    # 统一限制超大边至 2200px，兼顾高清晰度与磁盘/传输速度，自动剥离 GPS EXIF
                    if max(w, h) > 2200:
                        s = 2200.0 / max(w, h)
                        im = im.resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)
                        w, h = im.size
                    buf = BytesIO()
                    im.save(buf, format="JPEG", quality=91, optimize=True)
                    clean_bytes = buf.getvalue()
                sha = hashlib.sha256(clean_bytes).hexdigest()
                dst.write_bytes(clean_bytes)
                return {
                    **item,
                    "status": "ok",
                    "variant": variant,
                    "used_url": url,
                    "file": str(dst.name),
                    "width": w,
                    "height": h,
                    "sha256": sha,
                }
            except Exception as exc:
                last_err = f"{type(exc).__name__}:{getattr(exc, 'code', exc)}"
                time.sleep(0.5 * (attempt + 1))
    return {**item, "status": f"failed:{last_err}"}


def download_all(
    items: list[dict],
    out_dir: Path,
    excluded_barcodes: set[str],
    *,
    proxy: str | None = None,
    workers: int = 20,
    min_side: int = 320,
    limit: int = 0,
) -> list[dict]:
    img_dir = out_dir / "raw_images"
    img_dir.mkdir(parents=True, exist_ok=True)

    filtered = []
    skipped_leak = 0
    for item in items:
        bc = item["barcode"]
        if bc in excluded_barcodes or bc.lstrip("0") in excluded_barcodes:
            skipped_leak += 1
            continue
        filtered.append(item)
    if limit > 0:
        filtered = filtered[:limit]
    print(
        f"[download] total_zh_candidates={len(items)}, excluded_leak={skipped_leak}, "
        f"to_process={len(filtered)}, workers={workers}",
        flush=True,
    )

    seen_sha: set[str] = set()
    ok_cnt = fail_cnt = dup_cnt = 0
    manifest_path = out_dir / "manifest_raw.jsonl"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_download_one, it, img_dir, proxy, min_side): it for it in filtered}
        with manifest_path.open("w", encoding="utf-8") as mf:
            for idx, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                if res["status"].startswith("ok"):
                    sha = res["sha256"]
                    if sha in seen_sha:
                        res["status"] = "duplicate_sha256"
                        dup_cnt += 1
                    else:
                        seen_sha.add(sha)
                        ok_cnt += 1
                else:
                    fail_cnt += 1
                mf.write(json.dumps(res, ensure_ascii=False) + "\n")
                if idx % 200 == 0 or idx == len(filtered):
                    mf.flush()
                    print(
                        f"[download] {idx}/{len(filtered)} | ok={ok_cnt} dup={dup_cnt} fail={fail_cnt}",
                        flush=True,
                    )
    print(f"[download] ALL DONE: ok={ok_cnt}, dup={dup_cnt}, fail={fail_cnt}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("/Users/lyh/.gemini/antigravity/scratch/NutriLoop"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--proxy", default="")
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--min-side", type=int, default=320)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--meta-only", action="store_true")
    p.add_argument("--skip-meta", action="store_true")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    excluded = load_excluded_barcodes(args.repo)
    print(f"[init] loaded {len(excluded)} excluded locked_test/val_fixed barcode keys", flush=True)

    cand_file = args.out / "candidates_sal.json"
    if args.skip_meta and cand_file.is_file():
        items = json.loads(cand_file.read_text(encoding="utf-8"))
    else:
        items = crawl_metadata_sal(args.out, proxy=args.proxy or None)
    print(f"[sal] total unique Chinese nutrition candidates={len(items)}", flush=True)
    if args.meta_only:
        return
    download_all(
        items,
        args.out,
        excluded,
        proxy=args.proxy or None,
        workers=args.workers,
        min_side=args.min_side,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
