"""Node 只执行内嵌纯函数，独立验证浏览器以外的 CSV 契约。"""
import csv
import io
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from scripts.ingest_and_split import template_rows

ROOT = Path(__file__).resolve().parents[1]


def test_collection_script_offline():
    page = (ROOT / "tools/采集助手.html").read_text(encoding="utf8")
    assert "connect-src 'none'" in page
    assert not re.search(r'<script[^>]+src=|fetch\(|XMLHttpRequest|localStorage', page)
    items = re.findall(r'\bid="([^"]+)"', page)
    assert len(items) == len(set(items))
    assert set(re.findall(r'\$\("([^"]+)"\)', page)) <= set(items)


@pytest.mark.skipif(not shutil.which("node"), reason="Node 未安装")
def test_collection_csv_contract():
    page = (ROOT / "tools/采集助手.html").read_text(encoding="utf8")
    logic, ui = re.findall(r'<script id="[^"]+">(.*?)</script>', page, re.S)
    subprocess.run(["node", "--check"], input=ui, text=True, check=True)
    checks = r"""
const assert=require("node:assert/strict");
assert.equal(template().length,150);
assert.throws(()=>mergeCSV(template(),"selection_group,pre_read\nR1_G01,no"),/扩充版 OFF/);
const pending={...template()[24],condition:"",source:"public",license:"CC BY-SA 3.0",source_url:"https://example.org/photo.jpg"};
assert.equal(mergeCSV(template(),csvText([pending]))[24].condition,"");
assert.match(issue(pending,template()),/拍摄条件/);
assert.throws(()=>mergeCSV(template(),csvText([{...pending,verified:"yes"}])));
assert.equal(numbers("1-3,P14,20").size,5);
assert.throws(()=>numbers("52"));
assert.throws(()=>numbers("4-1"));
const t=template(), files=["IMG_10.JPG","P02_2.jpg","IMG_2.JPG","P42_1.jpg"].map(name=>({name,size:256}));
const p=pair(t,t.slice(0,6),files,[]);
assert.deepEqual(p.result.map(x=>x.id),["P02_2","P01_1","P01_2"]);
assert.equal(p.skipped.length,1);
const r={...t[0],note:'盒装,"A"',file:"实拍.JPG",lighting:"室内",basis:"100g",material:"纸盒",angle_deg:"0",verified:"yes"};
assert.equal(issue(r,t),"");
assert.ok(issue({...r,condition:"tilt"},t));
const a=mergeCSV(t,csvText([r]));
assert.equal(a[0].note,r.note);
assert.equal(a[0].verified,"yes");
assert.throws(()=>mergeCSV(a,csvText([{...r,note:"冲突"}])));
assert.throws(()=>csvText([{...r,note:"=foo"}]));
assert.equal(csvText(t).charCodeAt(0),65279);
process.stdout.write(csvText(t));
"""
    output = subprocess.run(["node"], input=(logic + checks).encode(), check=True, capture_output=True).stdout
    actual = list(csv.DictReader(io.StringIO(output.decode("utf-8-sig"))))
    with (ROOT / "configs/collection_template.csv").open(encoding="utf-8-sig") as file:
        assert actual == list(csv.DictReader(file))
    assert len(actual) == len(list(template_rows()))
