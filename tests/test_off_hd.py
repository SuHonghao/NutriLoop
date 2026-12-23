from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse
import csv
import json

from PIL import Image
import pytest

from scripts import fetch_openfoodfacts_cn as off
from scripts.screen_off import screening
from scripts.build_off_review import load_data, build_review


def product(code="12345678"):
    return {"code": code, "product_name_zh": "样例</script>", "images": {
        "1": {"uploader": "tester"}, "nutrition_zh": {"rev": "5", "imgid": 1,
        "sizes": {"full": {"w": 640, "h": 480}}}}}


def jpeg():
    stream = BytesIO()
    Image.new("RGB", (640, 480), "white").save(stream, format="JPEG")
    return stream.getvalue()


def test_two_paths():
    record = off.candidate(product())
    assert record["image_url"] == off.OFF + "000/001/234/5678/nutrition_zh.5.full.jpg"
    assert record["raw_url"] == off.AWS + "000/001/234/5678/1.jpg"
    assert record["attribution"].endswith("tester")
    assert off.candidate(product("../bad"))["status"] == "invalid_code"
    assert off.candidate({"code": "12", "images": {"nutrition_en": {"rev": 2}}})["status"] != "needs_manual_review"
    assert off.barcode_to_path("6922255451427") == "692/225/545/1427"


@pytest.mark.parametrize("n,variant", [(1, "off_full"), (60, "aws_raw")])
def test_pipeline(tmp_path, n, variant):
    reply = json.dumps({"count": 1, "page": 1, "products": [product()]}).encode()
    with patch.object(off, "fetch", side_effect=[reply, jpeg()]) as get, patch.object(off.time, "sleep"):
        assert off.collect(tmp_path, "", 2, n, skip_water=True, min_side=450) == 1
    args = parse_qs(urlparse(get.call_args_list[0].args[1]).query)
    assert args["states_tags_en"] == ["nutrition-photo-selected"]
    assert "images" in args["fields"][0].split(",")
    with (tmp_path / "off_metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        row, = list(csv.DictReader(f))
    assert row["variant"] == variant
    assert get.call_args.args[1] == row["source_url"]
    assert row["status"] == "needs_manual_review"
    assert row["width"] == "640"
    screening(tmp_path, lambda p: [])
    assert load_data(tmp_path)["items"][0]["group"] == "暂缓"
    assert "样例</script>" not in build_review(tmp_path).read_text()
    with pytest.raises(FileExistsError):
        off.collect(tmp_path, "", 2, n)
    with pytest.raises(FileExistsError):
        screening(tmp_path, lambda p: [])


def test_retry_and_ignore_invalid(tmp_path):
    item = product()
    item["images"]["nutrition_zh"]["sizes"]["full"]["h"] = 100
    reply = json.dumps({"products": [item, {**product("45"), "product_name_zh": "矿泉水"}]}).encode()
    err = HTTPError("https://example.org", 503, "temporary", {}, None)
    with patch.object(off, "fetch", side_effect=[err, reply]), patch.object(off.time, "sleep") as sleep:
        assert off.collect(tmp_path, "", 1, 1, min_side=450, skip_water=True) == 0
        sleep.assert_called_once()
    assert not list(tmp_path.glob("*.jpg"))
    with pytest.raises(ValueError):
        off.collect(tmp_path, "", 1, 60, mode="selected")
