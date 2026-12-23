"""OFF 二选一可选协议。仅合成像素、虚构来源及预测替身，不联网或训练。"""
import csv
from types import SimpleNamespace
import shutil
import subprocess
import re

from PIL import Image
import pytest

from core.metrics import compare_rounds, evaluate
from frontend.blind import PAGE
from scripts import select_round as select
from scripts.annotation_study import plan, summarize
from scripts.eval_report import export_tables
from scripts.export_snapshot import approve, publish, roster, verify_snapshot
from scripts.final_eval_and_reproduce import NATIVE
from scripts.ingest_and_split import (MATCHED_FIELDS, MAPPING, check_records, ingest,
                                     load_locked, load_partitions, round_budget, template_rows)
from scripts.train_baseline_and_round import dataset_files
from tests.test_data import _mock_ls
from tests.test_eval import sample
from tests.test_selection import OK, STATE, TH, rows


def fixture(k):
    records = []
    for n, r in enumerate(template_rows()):
        if r["round"] in select.ROUNDS:
            continue
        r.update(material=("纸盒", "软袋")[n % 2], lighting=("室内", "室外")[n % 2],
                 angle_deg="20" if r["condition"] == "tilt" else "0",
                 pre_read="yes" if r["round"] == "val_fixed" else "")
        records.append(r)
    for rd in select.ROUNDS:
        for n in range(1, k + 1):
            group = f"{rd}_G{n:02d}"
            for side in ("a", "b"):
                code = str(6900000000000 + len(records))
                records.append(dict(image_id=group + side, product_id="OFF_" + code, round=rd,
                                    source="public", selection_group=group, pre_read="no",
                                    barcode=code, license="CC BY-SA 3.0", masks="[]",
                                    source_url=f"https://images.openfoodfacts.org/images/products/{code}/1.jpg",
                                    condition="unknown" if side == "a" else "clear", material="unknown",
                                    lighting="unknown", angle_deg="unknown"))
    return [dict(r, file=r["image_id"] + ".png", split=MAPPING[r["round"]],
                 verified="yes", basis="100g") for r in records]


def _sheet(root, records):
    sheet = root / "photos.csv"
    with sheet.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=MATCHED_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    return sheet


@pytest.mark.parametrize("k", [12, 20, 24, 30])
def test_registered_budget(k):
    records = fixture(k)
    check_records(records)
    assert round_budget(records) == k and len(records) == 78 + 6 * k
    assert len({r["product_id"] for r in records}) == 26 + 6 * k
    records[-2].update(basis="serving", serving_size="20", serving_unit="g")
    records[-1].update(basis="serving", serving_size="30", serving_unit="g")
    check_records(records)


@pytest.mark.parametrize("k", [11, 31])
def test_quota_range(k):
    with pytest.raises(ValueError, match="匹配组"):
        check_records(fixture(k))


@pytest.mark.parametrize("field,value,reason", [
    ("basis", "100mL", "计量基准"),
    ("product_id", "P01", "跨区"),
    ("selection_group", "R1_G01", "匹配组"),
    ("selection_group", "R3_G02", "两款"),
    ("selection_group", "", "匹配组"),
    ("pre_read", "yes", "未试读"),
    ("pre_read", "", "未试读"),
    ("source", "self", "公开候选"),
    ("source_url", "https://example.org/fake.jpg", "图片网址"),
    ("license", "", "许可"),
    ("angle_deg", "NaN", "角度"),
])
def test_reject_bad_pair(field, value, reason):
    records = fixture(12)
    records[-1][field] = value
    with pytest.raises(ValueError, match=reason):
        check_records(records)


def test_no_silent_shrink(tmp_path):
    records = fixture(13)
    with pytest.raises(ValueError, match="组数须相同"):
        check_records(records[:-2])
    with pytest.raises(ValueError, match="两款独立商品"):
        check_records(records[:-1])
    records[0]["barcode"] = records[-2]["barcode"]
    with pytest.raises(ValueError, match="同条码"):
        check_records(records)
    records[0].pop("barcode")
    records[-1]["product_id"] = records[-2]["product_id"]
    with pytest.raises(ValueError, match="一张"):
        check_records(records)
    records = fixture(13)
    for item in records:
        if item.get("selection_group", "").endswith("G13"):
            item["verified"] = "no"
    with pytest.raises(ValueError, match="verified=yes"):
        ingest(tmp_path, _sheet(tmp_path, records))
    assert not (tmp_path / "registry").exists()


@pytest.mark.skipif(not shutil.which("node"), reason="Node 未安装")
def test_page_javascript():
    script = re.search(r"<script>(.*?)</script>", PAGE, re.S).group(1)
    subprocess.run(["node", "--check"], input=script, text=True, check=True, capture_output=True)


@pytest.mark.parametrize("single_cold", [False, True])
def test_off_three_rounds(tmp_path, monkeypatch, single_cold):
    """在无模型环境完整走通导入、随机封存、盲审、选样、审批、两格式快照、统计。"""
    k = 20
    data = public_cold(k) if single_cold else fixture(k)
    for i, r in enumerate(data):
        Image.new("RGB", (120, 100), (i % 256, i // 256, 68)).save(tmp_path / r["file"])
    parts = ingest(tmp_path, _sheet(tmp_path, data))
    assert len(load_partitions(tmp_path)) == 78 + 6*k
    assert load_locked(tmp_path/"registry/locked_test_lock.json")["groups_per_round"] == k
    tasks, decisions = _mock_ls(parts)
    cold = sorted(roster(tmp_path, "R0"))
    approve(tmp_path, [tasks[i] for i in cold], [decisions[i] for i in cold])
    publish(tmp_path, "R0", [tasks[i] for i in cold])
    assert len(cold) == 24
    assert "data.number===data.total" in PAGE and "2*data.total" in PAGE
    monkeypatch.setattr(select, "_gate", lambda *_: STATE)
    seen = {b: set(cold) for b in ("feedback", "random")}
    for n, rd in enumerate(select.ROUNDS, 1):
        def predictor(root, version):
            draw = load_locked(select.target(root, rd, "random"))
            assert len(draw["chosen_groups"]) == k
            return SimpleNamespace(predict=lambda _: rows())
        monkeypatch.setattr(select, "load_model", predictor)
        log = select.prepare(tmp_path, rd)
        assert len(log["rows"]) == 2*k
        review = select.BlindReview(tmp_path, rd)
        with pytest.raises(ValueError, match=str(2*k)):
            select.freeze(tmp_path, rd)
        for phase in ("observe", "rules"):
            for pos, i in enumerate(log["order"], 1):
                info = review.info()
                assert info["total"] == 2*k and info["phase"] == phase
                assert not {"product_id", "selection_group", "pre_read", "chosen_groups"} & info.keys()
                review.ready(pos, phase)
                result = review.submit(pos, phase, "100g", dict(OK, sodium_row="数字错") if i.endswith("a") else OK)
        assert result["number"] == result["total"] == 2*k and result["phase"] == "done"
        union = select.freeze(tmp_path, rd)
        assert union == select.load_union(tmp_path, rd)
        new_ids = sorted(item["image_id"] for item in union)
        assert k <= len(new_ids) <= 2*k
        approve(tmp_path, [tasks[i] for i in new_ids], [decisions[i] for i in new_ids])
        for branch in seen:
            version = rd + "_" + branch
            curr = roster(tmp_path, version)
            assert len(curr) == 24+n*k and seen[branch] < set(curr)
            added = set(curr)-seen[branch]
            assert len({curr[i]["selection_group"] for i in added}) == k
            assert all(curr[i]["pre_read"] == "no" for i in added)
            if branch == "feedback":
                assert all(i.endswith("a") for i in added)
            seen[branch] = set(curr)
            snap = publish(tmp_path, version, [tasks[i] for i in sorted(curr)])
            assert snap["image_count"] == 24+n*k and snap["row_count"] == 3*(24+n*k)
            assert snap["distributions"]["source"]["public"] == n*k + (24 if single_cold else 0)
            assert verify_snapshot(tmp_path, version) == snap
            pairs, lines = dataset_files(tmp_path/"data_assets/snapshots"/version, snap,
                                         set("能量蛋白质钠千焦千卡kJkcal克毫克gmg0123456789.% "))
            assert len(lines) == 3 * len(pairs) == 3 * (24+n*k)
    from unittest.mock import patch
    draw_path = select.target(tmp_path, "R1", "random")
    forged = load_locked(draw_path)
    forged["chosen_groups"]["R1_G01"]["product_id"] = "wrong_product"
    with patch("scripts.export_snapshot.load_locked", return_value=forged):
        with pytest.raises(ValueError, match="匹配组与入选商品"):
            roster(tmp_path, "R1_random")
    metrics = evaluate([sample()], TH)
    reports = {v: dict(metrics=metrics, p95_ms=1., median_ms=1., size_mb=0.) for v in NATIVE}
    comparisons = compare_rounds(reports, increment=k)
    assert {c["kind"] for c in comparisons} == {"paired", f"per_{k}_images"}
    export_tables(tmp_path, reports, dict(paired=comparisons, increment=k, lightweight=[{"version": "R0"}]))
    with (tmp_path/"metrics.csv").open(encoding="utf-8-sig") as stream:
        assert [int(r["train_images"]) for r in csv.DictReader(stream)] == [24, 44, 44, 64, 64, 84, 84]
    assert "每轮每组新增 20 张" in (tmp_path/"paired.svg").read_text()


def public_cold(k=12):
    records = fixture(k)
    for i, r in enumerate(row for row in records if row["round"] == "R0"):
        code = str(6920000000000 + i)
        r.update(product_id="OFF_" + code, image_id=f"Cold_{i:02d}", file=f"Cold_{i:02d}.png",
                 selection_group="", pre_read="no", source="public", barcode=code,
                 source_url=f"https://openfoodfacts-images.s3.eu-west-3.amazonaws.com/data/{code}/2.jpg",
                 license="CC BY-SA 3.0", condition="unknown" if i else "tilt",
                 material="unknown", lighting="unknown", angle_deg="unknown")
    return records


@pytest.mark.parametrize("field,value,reason", [
    ("source", "self", "公开候选"), ("pre_read", "yes", "未试读"),
    ("pre_read", "", "未试读"), ("barcode", "", "条码"),
    ("license", "", "许可"), ("source_url", "https://images.openfoodfacts.org/images/products/123/1.jpg", "条码"),
    ("selection_group", "R1_G01", "非候选区"), ("product_id", "OFF_6920000000001", "24 款"),
    ("product_id", "P39", "跨区"),
])
def test_invalid_public_cold(field, value, reason):
    data = public_cold()
    data[0][field] = value
    with pytest.raises(ValueError, match=reason):
        check_records(data)


def test_cold_must_be_complete_and_verified(tmp_path):
    data = public_cold()
    with pytest.raises(ValueError, match="24 款"):
        check_records(data[1:])
    no_pairs = [r for r in data if r["round"] not in select.ROUNDS]
    with pytest.raises(ValueError):
        check_records(no_pairs)
    data[1]["verified"] = "no"
    with pytest.raises(ValueError, match="verified=yes"):
        ingest(tmp_path, _sheet(tmp_path, data))
    assert not (tmp_path / "registry").exists()
    Image.new("RGB", (120, 100)).save(tmp_path / data[0]["file"])
    partial = ingest(tmp_path, _sheet(tmp_path, data[:2]), preview_dir=tmp_path / "preview")
    assert len(partial) == 1 and not (tmp_path / "registry").exists()


def test_public_cold_study(tmp_path):
    from copy import deepcopy
    data = public_cold()
    for i, r in enumerate(data):
        Image.new("RGB", (120, 100), (i, 3, 50)).save(tmp_path / r["file"])
    parts = ingest(tmp_path, _sheet(tmp_path, data))
    assert load_locked(tmp_path / "registry/locked_test_lock.json")["r0_protocol"] == "off_single"
    tasks, decisions = _mock_ls(parts)
    cold = roster(tmp_path, "R0")
    assert len({r["product_id"] for r in cold.values()}) == len(cold) == 24
    approve(tmp_path, [tasks[i] for i in cold], [decisions[i] for i in cold])
    publish(tmp_path, "R0", [tasks[i] for i in cold])
    study = tmp_path / "study"
    assignments = plan(tmp_path, study, 20261222)
    assert assignments == plan(tmp_path, tmp_path / "replay", 20261222)
    assert len(assignments) == 40
    used = {a["image_id"] for a in assignments}
    assert used < set(cold) and len(used) == 20
    a, b = [{r["product_id"] for r in assignments if r["batch"] == batch} for batch in "AB"]
    assert len(a) == len(b) == 10 and not a & b
    for i in used:
        assert {r["mode"] for r in assignments if r["image_id"] == i} == {"manual","assisted"}
    drafts = []
    for worker in ("1", "2"):
        sheet = study / f"worker_{worker}.csv"
        with sheet.open(encoding="utf-8-sig", newline="") as f:
            schedule = list(csv.DictReader(f))
        assert len(schedule) == 20
        for j, item in enumerate(schedule):
            assert (item["mode"] == "manual") == ((worker == "1") == (j < 10))
            task = deepcopy(tasks[item["image_id"]])
            task["id"] = 1000 + len(drafts)
            task["data"].update(mode=item["mode"], worker=worker)
            ann = task["annotations"][0]
            ann["id"] = 2000 + len(drafts)
            drafts.append(task)
            item.update(task_id=task["id"], annotation_id=ann["id"],
                        elapsed_seconds=j+1, wait_seconds=0)
        with sheet.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=schedule[0].keys())
            writer.writeheader()
            writer.writerows(schedule)
    result = summarize(tmp_path, study, drafts)
    assert len(result["details"]) == 40
    for mode in ["manual", "assisted"]:
        assert result["summary"][mode]["exact"] == result["summary"][mode]["rows"] == 60


def public_val():
    records = public_cold()
    val = [r for r in records if r["round"] == "val_fixed"]
    for n, r in enumerate(val):
        code = str(6930000000000 + n)
        r.update(source="public", selection_group="", pre_read=("yes", "no")[n % 2],
                 barcode=code, license="CC BY-SA 3.0",
                 source_url=f"https://images.openfoodfacts.org/images/products/{code}/1.jpg",
                 condition="unknown", material="unknown", lighting="unknown", angle_deg="unknown")
    return records, val


def test_public_val_freeze_and_preview(tmp_path):
    data, val = public_val()
    for j, r in enumerate(data):
        Image.new("RGB", (120, 100), (30, j, 9)).save(tmp_path / r["file"])
        r["verified"] = "no"
    val[0]["verified"] = val[1]["verified"] = "yes"
    val[1].update(condition="clear", material="纸盒", lighting="室内")
    preview = tmp_path / "preview"
    assert len(ingest(tmp_path, _sheet(tmp_path, data), preview_dir=preview)) == 2
    assert len(list(preview.glob("*.png"))) == 2
    assert not (tmp_path / "registry").exists()
    with pytest.raises(ValueError, match="verified=yes"):
        ingest(tmp_path, _sheet(tmp_path, data))
    for r in data:
        r["verified"] = "yes"
    ingest(tmp_path, _sheet(tmp_path, data))
    stored = [r for r in load_partitions(tmp_path) if r["round"] == "val_fixed"]
    assert len(stored) == 6
    assert {r["pre_read"] for r in stored} == {"yes", "no"}
    assert {r["angle_deg"] for r in stored} == {"unknown"}
    assert {r["material"] for r in stored} == {"纸盒", "unknown"}


@pytest.mark.parametrize("field,value,reason", [
    ("source", "self", "拍摄条件"),
    ("pre_read", "", "pre_read"),
    ("pre_read", "unknown", "pre_read"),
    ("barcode", "", "条码"),
    ("source_url", "https://images.openfoodfacts.org/images/products/12345/2.jpg", "条码"),
    ("source_url", "https://example.org/1.jpg", "图片网址"),
    ("license", "", "许可"),
    ("condition", "", "拍摄条件"),
    ("angle_deg", "", "角度"),
    ("angle_deg", "91", "角度"),
    ("material", "", "材质"),
    ("lighting", "", "光照"),
    ("selection_group", "R1_G01", "非候选区"),
])
def test_off_val_metadata(field, value, reason):
    data, val = public_val()
    val[0][field] = value
    with pytest.raises(ValueError, match=reason):
        check_records(data)
    with pytest.raises(ValueError, match=reason):
        check_records(val[:1], partial=True)


def test_off_val_limits():
    data, val = public_val()
    check_records(data)
    with pytest.raises(ValueError, match="6 款"):
        check_records([r for r in data if r is not val[1]])
    for r in val:
        r["angle_deg"] = "0"
    with pytest.raises(ValueError, match="多种 angle_deg"):
        check_records(data)
    for r in val[:2]:
        r.update(source="self", condition="clear", material="纸盒", lighting="室内")
    with pytest.raises(ValueError, match="多种 material"):
        check_records(data)
    old = [dict(r) for r in val[2:]]
    for r in old:
        r.pop("selection_group")
        r.pop("pre_read")
    with pytest.raises(ValueError, match="拍摄条件"):
        check_records(old, partial=True)
    all_legacy = list(template_rows())
    for r in all_legacy:
        r.update(split=MAPPING[r["round"]], basis="100g", material="纸盒", lighting="室内",
                 angle_deg="20" if r["condition"] == "tilt" else "0")
    legacy_val = next(r for r in all_legacy if r["round"] == "val_fixed")
    legacy_val.update(old[0])
    with pytest.raises(ValueError, match="拍摄条件"):
        check_records(all_legacy)


@pytest.mark.parametrize("field,value,reason", [
    ("condition", "unknown", "拍摄条件"),
    ("angle_deg", "unknown", "角度"),
    ("material", "unknown", "材质"),
    ("lighting", "unknown", "光照"),
    ("pre_read", "yes", "试读标记"),
])
def test_off_val_does_not_relax_locked_test(field, value, reason):
    data, _ = public_val()
    row = next(r for r in data if r["round"] == "locked_test")
    row.update(source="public", pre_read="no", barcode="6930000000555", license="CC BY-SA 3.0",
               source_url="https://images.openfoodfacts.org/images/products/6930000000555/1.jpg")
    row[field] = value
    with pytest.raises(ValueError, match=reason):
        check_records(data)
