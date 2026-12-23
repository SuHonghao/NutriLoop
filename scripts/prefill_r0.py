"""两人四组计时首稿完成后，给独立的 R0 裁定项目生成本地预测任务。"""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageOps

from ml_backend.server import Assets
from scripts.export_snapshot import parse_rows
from scripts.ingest_and_split import R0_PRELABEL, dump_locked, load_locked, sha
from scripts.ls_api_client import build_task
from scripts.reference_tools import csv_rows, indexed, member, new_output, private_dir, unique_file

VERSION = R0_PRELABEL.removesuffix(":")
GROUPS = {("A", "1", "manual"), ("A", "2", "assisted"),
          ("B", "1", "assisted"), ("B", "2", "manual")}


def _key(data):
    return tuple(str(data[k]) for k in ("image_id", "batch", "worker", "mode"))


def first_drafts(records, study, files):
    """在读取参考答案前核对首稿。预测、草稿和被取消的标注都不能代替提交。"""
    plan = load_locked(study / "plan.json")["assignments"]
    expected = {_key(d) for d in plan}
    seen, batches = set(), set()
    if len(plan) != 40 or len(expected) != 40 or len({k[0] for k in expected}) != 20:
        raise ValueError("计时计划应覆盖 20 张 R0 图片和 40 份独立首稿")
    for path in files:
        tasks = load_locked(path)
        if len(tasks) != 10:
            raise ValueError("每个计时项目应导出十张图")
        groups = set()
        for task in tasks:
            data = task["data"]
            k = _key(data)
            if (k not in expected or k in seen or k[0] not in records or data.get("study") is not True
                    or not data["external_id"].startswith(records[k[0]]["image_sha256"] + "_")):
                raise ValueError("首稿与计时计划或当前 R0 分区不符")
            if not task.get("id") or not any(
                a.get("id") and a.get("was_cancelled") is False and a.get("completed_by") is not None
                and not a.get("is_draft") and not a.get("skipped") for a in task.get("annotations", [])
            ):
                raise ValueError("存在未提交的计时首稿")
            if k[-1] == "manual" and task.get("predictions"):
                raise ValueError("纯手工计时项目含有预测")
            seen.add(k)
            groups.add(k[1:])
        if len(groups) != 1:
            raise ValueError("单份导出混入其他计时组")
        batches.update(groups)
    if seen != expected or batches != GROUPS:
        raise ValueError("四组计时首稿不齐或组别不符")


def _references(base, edited):
    sources = []
    for path in base.glob("*.csv"):
        table = csv_rows(member(base, path.name))
        if table and {"draft_file", "source_id", "sha256"} <= set(table[0]):
            sources.append(table)
    if len(sources) != 1:
        raise ValueError("参考目录须提供唯一的 R0 原图来源表")
    source = indexed(sources[0], 24)
    bundle = json.loads(unique_file(base, "*/*.json").read_text(encoding="utf-8"))
    if (bundle["status"] != "draft_not_ground_truth" or bundle["version"] != VERSION
            or set(source) != set(bundle["items"])):
        raise ValueError("预标注材料版本或名单不一致")
    overrides = {}
    if edited:
        view = json.loads(edited.read_text(encoding="utf-8"))
        if view["status"] != "draft_not_ground_truth" or view["schema"] != "nutriloop.r0.reference.v1":
            raise ValueError("只接受本轮 R0 复核页导出的 JSON 草稿")
        overrides = indexed(view["items"], 24)
        if set(overrides) != set(source):
            raise ValueError("修订清单与本批图片不符")
    return source, bundle["items"], overrides


def proposals(assets, base, edited=None):
    """不复制原图至任务。只提供冻结脱敏图的签名地址，行内像素有变化时不沿用旧框。"""
    if len(assets.records) != 24 or assets.split != "R0_train":
        raise ValueError("只接收 24 张 R0 正式裁定图")
    source, predictions, overrides = _references(base, edited)
    output, skipped = [], []
    for i, record in sorted(assets.records.items()):
        w, h = record["width"], record["height"]
        ref = source.get(i)
        draft = []
        if (ref and ref["source_id"] == record["product_id"] and ref["barcode"] == record["barcode"]
                and record["source"] == "public" and ref["source_url"] == record["source_url"]
                and (w, h) == (int(ref["width"]), int(ref["height"]))):
            if record.get("pre_read") != "yes" or record.get("r0_prelabel") != R0_PRELABEL + ref["sha256"]:
                raise ValueError(f"{i} 缺少与原图一致的 R0 独立预标注登记")
            raw = member(base, ref["draft_file"]).read_bytes()
            pred = predictions[i]
            if not sha(raw) == ref["sha256"] == pred["source_sha256"] or pred["image_id"] != i:
                raise ValueError(f"{i} 原图与预标注摘要不一致")
            with Image.open(BytesIO(raw)) as im:
                original = ImageOps.exif_transpose(im).convert("RGB")
            with Image.open(BytesIO(assets.image(assets.paths[i]))) as im:
                clean = im.convert("RGB")
            if clean.size != original.size or clean.size != (w, h):
                raise ValueError(f"{i} 画幅与分区尺寸不符")
            result = pred["ai_review_prediction"]["result"]
            if edited:
                custom = overrides[i]
                if custom["sha256"] != ref["sha256"] or (custom["width"], custom["height"]) != (w, h):
                    raise ValueError(f"{i} 复核页导出数据来源不符")
                result = custom["comparison_result"]
            for row in parse_rows(result, w, h):
                box = row["bbox"]
                if original.crop(box).tobytes() != clean.crop(box).tobytes():
                    skipped.append(f"{i} {row['row_label']} 行内像素变化，需人工补框")
                else:
                    draft.append(row)
        else:
            skipped.append(f"{i} 替换图或商品信息变化，需人工补全三行")
        version = VERSION + ("_edited" if edited else "")
        task = build_task(assets.url(i), i, record["image_sha256"] + "_" + version, version, draft, w, h)
        if not draft:
            task.pop("predictions")
        output.append(task)
    return output, skipped


def prepare(root, reference_dir, study, first, out, edited=None):
    if (root / "data_assets/snapshots/R0").exists():
        raise ValueError("R0 训练快照已发布，停止生成裁定任务")
    new_output(root, out, ".json")
    assets = Assets(root, "R0_train")
    first_drafts(assets.records, study, first)
    tasks, skipped = proposals(assets, private_dir(root, reference_dir), edited)
    dump_locked(out, tasks)
    return sum(len(p["result"]) // 2 for t in tasks for p in t.get("predictions", [])), skipped


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-dir", type=Path, required=True, help="独立解压的私有 R0 参考目录")
    p.add_argument("--study", type=Path, default=Path("scratch/study"))
    p.add_argument("--first", type=Path, nargs=4,
                   default=[Path(f"scratch/{x}-first.json") for x in ("A1", "A2", "B1", "B2")])
    p.add_argument("--edited", type=Path, help="可选的 R0 复核页修订 JSON")
    p.add_argument("--out", type=Path, default=Path("scratch/R0-prefill.json"))
    args = p.parse_args()
    try:
        count, skipped = prepare(Path.cwd(), args.reference_dir, args.study, args.first, args.out, args.edited)
    except (ValueError, KeyError, OSError, TypeError) as error:
        p.error(str(error))
    print(f"本地生成 24 张 R0 裁定任务，预填 {count} 行。未上传或提交标注。")
    for reason in skipped:
        print(reason)


if __name__ == "__main__":
    main()
