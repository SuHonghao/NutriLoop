"""生成独立的 Open Food Facts 样图复核页。只读本地清单与照片，不调用网络或模型。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

META = ("product_id", "barcode", "product_name", "lang_key", "source_url", "product_url",
        "license", "file", "width", "height", "sha256", "attribution")
HINTS = ("draft", "group", "basis", "energy", "protein", "sodium", "reason", "ocr_text")
GROUPS = ("优先复核", "需细看", "暂缓", "未初筛")


def _read(path: Path, required: set[str]) -> dict:
    records = {}
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} 缺少列 {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, start=2):
            key = (row.get("product_id") or "").strip()
            if not key or key in records or None in row:
                raise ValueError(f"{path.name} 第 {line} 行商品号重复、为空或 CSV 列数不符")
            records[key] = {k: (v or "").strip() for k, v in row.items()}
    return records


def _local_image(folder: Path, file: str) -> str:
    """仅嵌入当前目录树中实际存在的栅格图片，URL 与目录穿越均不接受。"""
    if not file or any(c in file for c in ("\x00", ":", "\r", "\n")):
        return ""
    rel = Path(file.replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts:
        return ""
    if rel.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
        return ""
    try:
        full = (folder / rel).resolve(strict=True)
    except (RuntimeError, OSError):
        return ""
    if not full.is_relative_to(folder) or not full.is_file():
        return ""
    return "./" + quote(rel.as_posix(), safe="/")


def load_data(folder: Path) -> dict:
    folder = folder.resolve()
    meta = _read(folder / "off_metadata.csv", {"product_id", "file"})
    screening = folder / "off_screening.csv"
    hints = _read(screening, {"product_id", "group"}) if screening.is_file() else {}
    items = []
    for key, record in meta.items():
        item = {k: record.get(k, "") for k in META}
        item.update({k: hints.get(key, {}).get(k, "") for k in HINTS})
        if item["group"] not in GROUPS:
            item["group"] = "未初筛"
        item["src"] = _local_image(folder, item["file"])
        items.append(item)
    # CSV 排序和初筛结果更新不影响人工复核记录。换图时切换存储区，避免继承旧标签。
    identity = sorted((i["product_id"], i["file"], i["sha256"]) for i in items)
    dataset = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()
    return {"items": items, "dataset": dataset, "groups": list(GROUPS)}


def build_review(directory: str | Path) -> Path:
    folder = Path(directory).resolve()
    data = json.dumps(load_data(folder), ensure_ascii=False, separators=(",", ":"))
    # 即使名称或 OCR 中含结束标签，也不能提前闭合 JSON 块。
    escaped = data.translate(str.maketrans({"<": r"\u003c", ">": r"\u003e", "&": r"\u0026",
                                            "\u2028": r"\u2028", "\u2029": r"\u2029"}))
    page = PAGE.replace("__OFF_PAYLOAD__", escaped)
    dest = folder / "打开查看.html"
    with NamedTemporaryFile("w", encoding="utf-8", dir=folder, delete=False) as tmp:
        path = Path(tmp.name)
        try:
            tmp.write(page)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    try:
        os.replace(path, dest)
    finally:
        path.unlink(missing_ok=True)
    return dest


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; base-uri 'none'; form-action 'none'; connect-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>NutriLoop · 营养标签候选图集</title>
<style>
:root{--ink:#17362d;--green:#12634f;--dark:#104f3e;--soft:#e8f3eb;--line:#dbe4dc;--gray:#65766e;--red:#9e3930;--muted:#f0f3ef;--amber:#8c520a;color:var(--ink);background:#f5f7f3;font:14px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
*{box-sizing:border-box}html{scroll-padding-top:12px}body,p,h1,h2,h3{margin:0}body:has(dialog[open]){overflow:hidden}button,select,input,textarea{font:inherit;color:inherit;background:white;border:1px solid var(--line);border-radius:9px;min-width:0;max-width:100%;padding:9px 13px}
button,select{cursor:pointer}button{font-weight:550;display:inline-flex;align-items:center;justify-content:center;gap:7px;transition:background .14s,border-color .14s}button:hover,select:hover{border-color:#86aa98;background:#f1f8f2}button:disabled{opacity:.42;cursor:default}button.primary{color:white;background:var(--dark);border-color:var(--dark)}button.primary:hover{background:var(--green)}button:focus-visible,select:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid #b8dbbd;outline-offset:1px}
svg{width:18px;height:18px;stroke:currentColor;fill:none;stroke-linecap:round;stroke-linejoin:round;stroke-width:1.8}
nav,.bar,.group,.brand,.hero,.tools,.filters,.cardhead,.foot,.stepper,.zoom,.sub,.switch,.source,.decision,.progressRow{display:flex;align-items:center;gap:10px}.bar,.hero,.tools,.cardhead,.foot,.sub,.progressRow{justify-content:space-between}
header{background:white;border-bottom:1px solid var(--line)}nav,main{max-width:1440px;margin:auto;padding-inline:clamp(16px,4.8vw,76px)}nav{min-height:72px;justify-content:space-between;gap:14px;padding-block:12px;flex-wrap:wrap}.brand{font-weight:760;font-size:22px;letter-spacing:-.8px;color:var(--dark)}.brand span{letter-spacing:0;font-size:13px;font-weight:450;color:var(--gray);border-left:1px solid var(--line);padding-left:14px;margin-left:4px}.brand svg{width:36px;height:36px;stroke:none}
.hero{margin:29px 0 19px;gap:22px}.hero h1{font-size:27px;line-height:1.35;letter-spacing:-.9px;margin-bottom:6px}.hero p,.muted,small,.foot{color:var(--gray)}.progress{min-width:255px}.progressRow{font-size:13px;margin-bottom:7px}.progressRow strong{font-size:15px;color:var(--green)}progress{display:block;appearance:none;width:100%;height:7px;border:0;border-radius:10px;overflow:hidden;background:#dfe9df;accent-color:var(--green)}progress::-webkit-progress-bar{background:#dfe9df}progress::-webkit-progress-value{background:var(--green);border-radius:10px}progress::-moz-progress-bar{background:var(--green)}
.rule{background:#e8f2e7;color:#275b44;padding:12px 16px;border-radius:11px;display:flex;align-items:flex-start;gap:10px;font-size:13px}.rule svg{flex:none;margin-top:1px}.rule b{margin-right:8px}.caution{padding:11px 14px;background:#fff0d8;color:var(--amber);border-radius:9px;margin:12px 0}
.tools{margin:23px 0 13px;flex-wrap:wrap;gap:12px 8px}.filters{gap:5px;flex-wrap:wrap}.filters button{border-color:transparent;background:transparent;color:var(--gray);font-size:13px;padding:7px 10px}.filters button span{font-size:12px;font-weight:500;opacity:.87}.filters button:hover{color:var(--green);background:var(--soft)}.filters button[aria-pressed="true"]{background:var(--dark);color:white}
.group{gap:8px}.search{position:relative;flex:auto;min-width:110px}.search input{width:226px;max-width:100%;padding-left:35px}.search svg{position:absolute;left:11px;top:12px;color:#83948a;width:16px;height:16px}.tools select{font-size:13px;padding:10px 8px}
.sub{font-size:13px;color:var(--gray);margin-bottom:12px}.sub button{background:none;color:var(--green);border:0;padding:3px 5px}.sub button:hover{text-decoration:underline}.sub .left{flex:1}.deck{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(222px,100%),1fr));gap:16px}
.card{padding:0;display:block;width:100%;overflow:hidden;text-align:left;border-radius:13px;background:white;box-shadow:0 2px 3px #163c2d04;position:relative}.card:hover{background:white;box-shadow:0 6px 17px #163c2d10;transform:translateY(-2px)}.cardhead{padding:12px 13px 9px;color:var(--gray);font-size:12px;font-weight:500}.tag{display:inline-flex;align-items:center;background:var(--muted);padding:3px 8px;border-radius:6px;font-weight:600;font-size:12px;line-height:1.55;color:var(--gray)}.tag.g0{background:#def1e5;color:#0c6547}.tag.g1{background:#fff0d3;color:var(--amber)}.thumb{height:184px;background:#eff2ed;margin-inline:10px;display:flex;justify-content:center;align-items:center;border-radius:7px;overflow:hidden}.thumb img{display:block;width:100%;height:100%;object-fit:contain}.cardtext{display:block;padding:11px 14px 14px}.cardtext b{display:block;text-overflow:ellipsis;overflow:hidden;white-space:nowrap;font-size:15px;margin-bottom:6px}.cardtext small{font-size:12px;font-weight:450}.cardtext .bar{font-size:12px;color:var(--gray)}.manual{color:#53675e;font-size:12px;font-weight:550}.manual.m1{color:var(--green)}.manual.m2{color:var(--amber)}.manual.m3{color:var(--red)}.empty{padding:65px 12px;text-align:center;grid-column:1/-1;color:var(--gray);border:1px dashed #bdcbbf;border-radius:12px}
.stepper{justify-content:center;margin:22px auto}.stepper button{padding:7px 15px}.stepper span{min-width:80px;text-align:center}.foot{margin:15px 0 27px;border-top:1px solid var(--line);padding-top:15px;font-size:12px;flex-wrap:wrap}
dialog{background:white;border:0;border-radius:18px;color:inherit;width:min(1280px,96vw);max-width:96vw;height:min(920px,95vh);max-height:95vh;padding:0;box-shadow:0 12px 75px #0820184b;overflow:hidden}dialog::backdrop{background:#0a241ec4}dialog[open]{display:flex;flex-direction:column}.dialogHead{border-bottom:1px solid var(--line);padding:12px 17px;flex:none}.dialogHead h2{font-size:17px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}.dialogHead .switch{flex:none}.switch button,.zoom button{padding:6px 11px;font-size:13px}.switch .close{border:0;font-size:22px;line-height:1;padding:8px}.modalbody{display:grid;grid-template-columns:minmax(0,1fr) minmax(340px,35%);flex:1;min-height:0}.viewer{background:#e9eee9;display:flex;flex-direction:column;min-width:0;min-height:0;gap:12px;padding:14px}.stage{overflow:auto;display:flex;flex:1;min-height:0;overscroll-behavior:contain;align-items:flex-start}.stage img{margin:auto;flex:none;display:block;cursor:zoom-in}.stage img.large{cursor:zoom-out}.stage .missing{margin:auto;align-self:center;color:var(--gray)}.zoom{justify-content:center;gap:6px;flex-wrap:wrap}.zoom button{padding:6px 11px}.zoom span{min-width:50px;text-align:center}.inspector{padding:17px 18px;overflow:auto;min-width:0;border-left:1px solid var(--line);font-size:13px}.inspector h3{font-size:15px}.info{margin:2px 0 12px;overflow-wrap:anywhere}.evidence{padding:12px 13px;background:#f5f7f3;border-radius:10px;margin:12px 0}.evidence p{margin-top:6px;overflow-wrap:anywhere}.values{margin:8px 0 0}.values div{display:grid;grid-template-columns:48px 1fr;gap:6px;padding:6px 0;border-top:1px solid var(--line)}.values dt{color:var(--gray)}.values dd{margin:0;white-space:pre-wrap;overflow-wrap:anywhere}.decision{margin:10px 0;gap:5px;display:grid;grid-template-columns:1.3fr 1fr 1fr}.decision button{font-size:13px;padding:8px 4px}.decision button[aria-pressed="true"]{color:white;background:var(--green);border-color:var(--green)}.decision button:nth-child(2)[aria-pressed="true"]{background:var(--amber);border-color:var(--amber)}.decision button:nth-child(3)[aria-pressed="true"]{background:var(--red);border-color:var(--red)}
.clear{border:none;background:none;padding:2px 5px;color:var(--green);font-size:13px}textarea{resize:vertical;width:100%;padding:8px;margin-top:5px;display:block;min-height:65px}.hint{font-size:12px;color:var(--gray);margin-top:9px}details{border-top:1px solid var(--line);padding:11px 0 0;margin-top:12px}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:var(--muted);padding:9px;font-family:inherit;font-size:13px;line-height:1.55;max-height:240px;overflow:auto}.source{margin-top:8px;gap:6px;align-items:flex-start}.source input{width:100%;font-size:12px;padding:6px}.source button{padding:5px 8px;white-space:nowrap;font-size:12px}.cred{overflow-wrap:anywhere;line-height:1.7;margin-top:7px}#toast{position:fixed;bottom:22px;left:50%;transform:translateX(-50%);background:var(--dark);color:white;max-width:88vw;width:max-content;box-shadow:0 5px 20px #0c251a22;padding:11px 16px;border-radius:11px;z-index:20}#toast.warn{background:#86352c}
[hidden]{display:none!important}@media(max-width:820px){.hero{align-items:flex-start;flex-direction:column;gap:11px;margin-top:20px}.progress{width:100%}.hero h1{font-size:23px}.modalbody{grid-template-columns:minmax(0,1fr);overflow:auto;display:block}.viewer{height:46vh;padding:8px;gap:6px}.inspector{overflow:visible;border-left:0}.dialogHead{flex-wrap:wrap;gap:5px;padding:9px 12px}.switch{width:100%;justify-content:space-between}.dialogHead h2{width:100%;font-size:15px}.group{width:100%}.search input{width:100%}.deck{gap:12px}.filters{gap:3px}.filters button{padding-inline:7px}.tools{margin-top:16px}.brand span{font-size:12px}.brand{font-size:20px}.actions{display:flex}.thumb{height:158px}}
@media(max-width:550px){nav{gap:7px}.deck{grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}.thumb{height:128px;margin-inline:6px}.cardhead{padding:7px}.cardtext{padding:7px 9px 10px}.cardtext b{font-size:13px}.cardtext .bar{display:block}.cardtext small{display:block;overflow:hidden;text-overflow:ellipsis}.cardtext .manual{display:block;margin-top:2px}.group button{font-size:13px;padding:8px 10px}.filters button{padding:5px 6px}.sub{gap:5px;font-size:12px}.hero p{font-size:13px}.rule{padding:10px 11px;font-size:12px}.brand svg{width:31px;height:31px}.tools{gap:8px}.actions{width:auto}.actions button{padding:7px 9px}.foot{justify-content:center;text-align:center}.tipline{display:none}}
</style>
</head>
<body>
<header><nav>
<div class="brand"><svg viewBox="0 0 40 40" aria-hidden="true"><rect width="40" height="40" rx="13" fill="#115543"/><path fill="#c7ee8c" d="M10 27C6 14 18 9 31 9c1 13-4 25-17 21l10-13z"/><path d="M9 32 22 20" stroke="#c7ee8c" stroke-linecap="round" stroke-width="2"/></svg>NutriLoop<span>本地复核工作台</span></div>
<div class="group actions"><button id="restore">导入记录</button><input hidden type="file" accept=".csv,text/csv" id="csv"><button class="primary" id="export"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/></svg>下载复核记录</button></div>
</nav></header>
<main>
<section class="hero">
<div><h1>营养标签候选图集</h1><p>Open Food Facts 公开图片 · 销售地为中国的商品也可能使用其他语言。请对照原图判断。</p></div>
<div class="progress"><div class="progressRow"><strong id="count"></strong><span class="muted" id="percent"></span></div><progress id="progress" value="0" max="1" aria-label="人工标记进度"></progress></div>
</section>
<div class="rule"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 11v6m0-11v1"/></svg><span><b>人工核对</b>确认中文表头和计量基准清楚，只有一列含量与对应的 NRV%，能量、蛋白质、钠三行均完整可读。AI 初筛可能误读，人工标记仅供选图，不自动入组。</span></div>
<p class="caution" id="warning" hidden></p>
<section class="tools" id="tools">
<div class="filters" id="groups" aria-label="按AI 初筛筛选"></div>
<div class="group"><label class="search"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10" cy="10" r="6.5"/><path d="M15 15l5 5"/></svg><input type="search" id="search" placeholder="搜商品、条码或 P09 等草稿号" aria-label="搜索商品"></label>
<select id="status" aria-label="按人工标记筛选"><option value="">全部人工标记</option><option>未标记</option><option>优先复核</option><option>待定</option><option>排除</option><option>有备注</option></select></div>
</section>
<div class="sub"><span id="found" class="left"></span><span class="tipline">卡片顶部为AI 初筛 · 点击照片放大核对</span><button id="reset">重置筛选</button></div>
<section class="deck" id="deck" aria-label="图片清单"></section>
<div class="stepper"><button id="prevPage">← 上一页</button><span id="page"></span><button id="nextPage">下一页 →</button></div>
<footer class="foot"><span id="saved"></span><span>图片来源与许可见每张照片详情。转发时请保留原图、元数据和本页面。</span></footer>
</main>
<dialog id="detail" aria-labelledby="detailTitle">
<div class="bar dialogHead"><h2 id="detailTitle"></h2><div class="switch"><button id="prev">← 上一张</button><span id="position"></span><button id="next">下一张 →</button><button class="close" id="close" aria-label="关闭">×</button></div></div>
<div class="modalbody" id="modalbody">
<section class="viewer">
<div class="stage" id="stage"><span class="missing" id="missing">载入图片中…</span><img id="full" alt="营养表原图，点击切换原始尺寸" hidden></div>
<div class="zoom"><button id="fit">适应窗口</button><button id="minus" aria-label="缩小">−</button><span id="scale"></span><button id="plus" aria-label="放大">＋</button><button id="original">原尺寸</button></div>
</section>
<section class="inspector" id="inspector">
<p class="info muted" id="identity"></p>
<div class="bar"><h3>人工标记</h3><button class="clear" id="clear">撤销标记</button></div>
<div class="decision" id="decision"><button>优先复核</button><button>待定</button><button>排除</button></div>
<label for="note">备注</label><textarea rows="2" id="note" maxlength="1000" placeholder="例如，表头被裁掉或含量列有两组"></textarea>
<p class="hint" id="saveStatus" role="status"></p>
<div class="evidence">
<div class="bar"><h3>AI 看图提示与 OCR 试读</h3><span class="tag" id="group"></span></div>
<p id="reason"></p>
<dl class="values"><div><dt>基准</dt><dd id="basis"></dd></div><div><dt>能量</dt><dd id="energy"></dd></div><div><dt>蛋白质</dt><dd id="protein"></dd></div><div><dt>钠</dt><dd id="sodium"></dd></div></dl>
</div>
<p class="muted">核对中文计量基准、单列含量及对应 NRV%，查看三行是否完整可读。AI 看图提示与 OCR 试读可能有误。</p>
<details id="raw"><summary>查看 OCR 原文</summary><pre id="ocr_text"></pre></details>
<details open><summary>图片来源与许可</summary><p class="cred" id="credit"></p>
<div class="source"><input readonly id="product_url" aria-label="商品页面地址"><button data-copy="product_url">复制商品页</button></div>
<div class="source"><input readonly id="source_url" aria-label="原图来源地址"><button data-copy="source_url">复制图片网址</button></div>
</details>
<p class="hint">按 ← → 切换，1 / 2 / 3 标记，0 撤销，Esc 返回。可用滚轮查看放大后的图片。</p>
</section>
</div>
</dialog>
<div id="toast" role="status" hidden></div>
<script type="application/json" id="payload">__OFF_PAYLOAD__</script>
<script>
"use strict";
const $=id=>document.getElementById(id), txt=(id,value)=>{$(id).textContent=value};
const el=(tag,style,value)=>{const n=document.createElement(tag);if(style)n.className=style;if(value!=null)n.textContent=value;return n};
const {items,groups,dataset}=JSON.parse($("payload").textContent);
const labels=["未标记","优先复核","待定","排除"],key="nutriloop.off.review.v1."+dataset;
const index=new Map(items.map(i=>[i.product_id,i])), source=r=>r.product_name||r.product_id;
const groupIndex=r=>groups.indexOf(r.group), memo=r=>records.get(r.product_id)||{status:"未标记",note:"",updated_at:""};
const needle=s=>s.normalize("NFKC").toLowerCase();
items.sort((a,b)=>Number(!a.draft)-Number(!b.draft)||a.draft.localeCompare(b.draft)||groupIndex(a)-groupIndex(b));
const searchText=new Map(items.map(r=>[r.product_id,needle([r.product_id,r.barcode,r.product_name,r.file,r.lang_key,r.basis,r.energy,r.protein,r.sodium,r.ocr_text,r.reason].join(" "))]));
let records=new Map(),storage=true,dirty=false,group="",page=0,filtered=[],stack=[],pos=0,zoom=1,zoomFit=true,lastSaved=null;
const perPage=24;
let toastTimer;
function say(message,bad=false){
 const t=$("toast");t.textContent=message;t.hidden=false;t.classList.toggle("warn",bad);
 clearTimeout(toastTimer);toastTimer=setTimeout(()=>{t.hidden=true},5500);
}
function readRecord(id,o){
 if(!index.has(id)||!o||!labels.includes(o.status)||typeof o.note!=="string"||o.note.length>1000||typeof o.updated_at!=="string"||o.updated_at.length>48)throw Error("记录格式不匹配。");
 return {status:o.status,note:o.note,updated_at:o.updated_at};
}
function remember(){
 if(storage)try{
   // 同一批图若在别的标签页被修改，保留当前页草稿并引导用户分别导出。
   if(localStorage.getItem(key)!==lastSaved)storage=false;
   else if(dirty){lastSaved=JSON.stringify(Array.from(records));localStorage.setItem(key,lastSaved)}
 }catch(e){storage=false}
 $("warning").hidden=storage;
 txt("warning",storage?"":"当前浏览器无法安全保存记录，关闭前请先下载 CSV。切换浏览器后可导入恢复。");
 txt("saved",storage?"记录仅保存在当前浏览器，换设备前请下载 CSV。":"当前记录暂存于页面，请先下载 CSV。");
 txt("saveStatus",storage?"已保存在当前浏览器 · 不会自动入组":"仅在此页面暂存，关闭前请下载 CSV。");
}
try{
 lastSaved=localStorage.getItem(key);
 const saved=JSON.parse(lastSaved||"[]");
 if(!Array.isArray(saved))throw Error();
 records=new Map(saved.map(([id,o])=>[id,readRecord(id,o)]));
}catch(e){storage=false}
remember();
window.addEventListener("beforeunload",e=>{if(!storage&&dirty){e.preventDefault();e.returnValue=""}});
function refreshCount(){
 const total=items.length,done=items.filter(r=>memo(r).status!==labels[0]).length;
 txt("count","人工已标记 "+done+" / "+total+" 张");txt("percent",total?Math.round(done*100/total)+"%":"—");
 $("progress").max=total||1;$("progress").value=done;
}
function groupButtons(){
 const frag=document.createDocumentFragment();
 for(const g of ["",...groups]){
   const count=g?items.filter(r=>r.group===g).length:items.length;
   if(g==="未初筛"&&!count)continue;
   const b=el("button","",g||"全部图片");b.append(el("span","",count));
   b.setAttribute("aria-pressed",String(group===g));b.onclick=()=>{group=g;page=0;render()};
   frag.append(b);
 }
 $("groups").replaceChildren(frag);
}
function makeCard(r,i){
 const b=el("button","card"), head=el("span","cardhead"), photo=el("span","thumb"), body=el("span","cardtext");
 head.append(el("span","tag g"+groupIndex(r),r.draft?"草稿 "+r.draft:r.group),el("span","",r.width&&r.height?r.width+" × "+r.height:"尺寸未知"));
 const fail=()=>photo.replaceChildren(el("span","muted","图片缺失或无法打开"));
 if(r.src){
   const im=el("img");im.loading="lazy";im.decoding="async";im.alt=source(r);im.onerror=fail;im.src=r.src;photo.append(im);
 }else fail();
 const meta=el("span","bar"),state=memo(r);
 meta.append(el("small","",r.barcode||r.product_id),el("span","manual m"+labels.indexOf(state.status),state.status+(state.note?" · 有注":"")));
 body.append(el("b","",source(r)),meta);b.append(head,photo,body);b.title=source(r);
 b.onclick=()=>{stack=filtered.slice();pos=i;$("detail").showModal();show()};
 return b;
}
function render(){
 const q=needle($("search").value.trim()), filter=$("status").value;
 filtered=items.filter(r=>{
  const m=memo(r);
  return (!group||r.group===group)&&(!q||searchText.get(r.product_id).includes(q)||needle(m.note).includes(q))&&
     (!filter||(filter==="有备注"?m.note.trim():m.status===filter));
 });
 const n=filtered.length,pages=Math.max(1,Math.ceil(n/perPage));
 page=Math.min(Math.max(page,0),pages-1);
 const start=page*perPage, end=Math.min(n,start+perPage);
 const frag=document.createDocumentFragment();
 if(!n)frag.append(el("div","empty",items.length?"没有符合筛选的商品，请调整搜索词或筛选条件。":"本批清单为空。"));
 for(let i=start;i<end;i++)frag.append(makeCard(filtered[i],i));
 $("deck").replaceChildren(frag);
 txt("found",n?"显示 "+(start+1)+"–"+end+"，共 "+n+" 张":"未找到图片");txt("page",(page+1)+" / "+pages);
 $("prevPage").disabled=page===0;$("nextPage").disabled=page>=pages-1;
 refreshCount();groupButtons();
}
$("prevPage").onclick=()=>{page--;render();$("tools").scrollIntoView()};
$("nextPage").onclick=()=>{page++;render();$("tools").scrollIntoView()};
$("search").oninput=$("status").onchange=()=>{page=0;render()};
$("reset").onclick=()=>{group="";page=0;$("status").value="";$("search").value="";render()};
function notifySelection(){
 const m=memo(stack[pos]);
 Array.from($("decision").children).forEach((b,i)=>b.setAttribute("aria-pressed",String(labels[i+1]===m.status)));
 $("clear").disabled=m.status==="未标记";
}
function edit(status){
 const id=stack[pos].product_id,note=$("note").value;
 if(!note&&status==="未标记")records.delete(id);
 else records.set(id,{status,note,updated_at:new Date().toISOString()});
 dirty=true;remember();notifySelection();refreshCount();
}
function scale(factor,xy){
 const s=$("stage"), img=$("full");
 if(img.hidden||!img.naturalWidth)return;
 const old=img.getBoundingClientRect(), center=s.getBoundingClientRect();
 const point=xy||[center.left+center.width/2,center.top+center.height/2];
 const x=(point[0]-old.left)/Math.max(old.width,1),y=(point[1]-old.top)/Math.max(old.height,1);
 const fit=Math.min(s.clientWidth/img.naturalWidth,s.clientHeight/img.naturalHeight);
 zoomFit=factor===null;
 zoom=zoomFit?fit:Math.max(Math.min(fit,0.05),Math.min(factor,Math.max(fit*2,4)));
 img.style.width=Math.max(1,Math.floor(img.naturalWidth*zoom))+"px";
 img.style.height=Math.max(1,Math.floor(img.naturalHeight*zoom))+"px";
 img.classList.toggle("large",!zoomFit);
 s.scrollLeft=zoomFit?0:x*img.clientWidth-(point[0]-center.left);
 s.scrollTop=zoomFit?0:y*img.clientHeight-(point[1]-center.top);
 txt("scale",Math.round(100*zoom)+"%");
}
function show(){
 const r=stack[pos], im=$("full"), state=memo(r);
 $("modalbody").scrollTop=0;$("inspector").scrollTop=0;$("raw").open=false;
 txt("position",(pos+1)+" / "+stack.length);txt("detailTitle",source(r));
 txt("identity",[r.product_id,r.barcode&&r.product_id!=="OFF_"+r.barcode?r.barcode:"",r.width&&r.height?r.width+" × "+r.height+" 像素":"",r.lang_key].filter(Boolean).join(" · "));
 $("prev").disabled=pos===0;$("next").disabled=pos===stack.length-1;
 txt("group",r.group);$("group").className="tag g"+groupIndex(r);
 txt("reason",r.reason||"请以实际图片为准。");
 for(const k of ["basis","energy","protein","sodium","ocr_text"])txt(k,r[k]||"暂无识别提示");
 $("note").value=state.note;notifySelection();
 txt("credit",[r.attribution||"Open Food Facts contributors",r.license||"授权信息待核实",r.file].filter(Boolean).join(" · "));
 for(const k of ["source_url","product_url"]){
    $(k).value=r[k]||"未记录";$(k).nextElementSibling.disabled=!r[k];
 }
 const missing=$("missing");
 im.hidden=true;missing.hidden=false;missing.textContent="载入图片中…";txt("scale","—");
 im.onload=()=>{im.hidden=false;missing.hidden=true;scale(null)};
 im.onerror=()=>{im.hidden=true;missing.hidden=false;missing.textContent="图片加载失败，请检查图集与照片的相对位置。"};
 if(r.src)im.src=r.src;
 else{im.removeAttribute("src");missing.textContent="未找到本地图片，请检查原始清单。"}
}
function move(d){if(pos+d<0||pos+d>=stack.length)return;pos+=d;show()}
$("full").onclick=e=>scale(zoomFit?Math.max(1,zoom*2):null,[e.clientX,e.clientY]);
$("fit").onclick=()=>scale(null);$("original").onclick=()=>scale(1);
$("plus").onclick=()=>scale(zoom*1.4);$("minus").onclick=()=>scale(zoom/1.4);
window.addEventListener("resize",()=>{if($("detail").open&&zoomFit)scale(null)});
$("prev").onclick=()=>move(-1);$("next").onclick=()=>move(1);
$("close").onclick=()=>$("detail").close();
$("detail").onclose=()=>{
 render();
 const target=filtered.indexOf(stack[pos]);
 if(target>=0){
   if(page!==Math.floor(target/perPage)){page=Math.floor(target/perPage);render()}
   $("deck").children[target%perPage].focus({preventScroll:true});
 }
 stack=[];
};
$("clear").onclick=()=>edit(labels[0]);
$("note").oninput=()=>edit(memo(stack[pos]).status);
Array.from($("decision").children).forEach((b,i)=>b.onclick=()=>edit(labels[i+1]));
$("detail").addEventListener("keydown",e=>{
 if(e.target.matches("input,textarea")||e.altKey||e.metaKey||e.ctrlKey)return;
 if(e.key==="ArrowRight")move(1);
 else if(e.key==="ArrowLeft")move(-1);
 else if(/^[0-3]$/.test(e.key))edit(labels[Number(e.key)]);
 else if(e.key==="+")scale(zoom*1.4);
 else if(e.key==="-")scale(zoom/1.4);
 else return;
 e.preventDefault();
});
for(const b of document.querySelectorAll("[data-copy]"))b.onclick=async()=>{
 const input=$(b.dataset.copy);input.select();const before=b.textContent;
 try{await navigator.clipboard.writeText(input.value);b.textContent="已复制"}catch{b.textContent="请手动复制"}
 setTimeout(()=>{b.textContent=before},1800);
};
const fields=["product_id","barcode","file","sha256","group","review_status","note","updated_at","product_name","source_url","product_url","license","attribution"];
function protective(s){
 const value=String(s??"");
 return /^(?:'|[\r\n\t]|\s*[=+@-])/.test(value)?"'"+value:value;
}
function toCSV(){
 const lines=[fields.join(",")];
 for(const r of items){
  const m=memo(r),row={...r,review_status:m.status,note:m.note,updated_at:m.updated_at};
  lines.push(fields.map(k=>'"'+protective(row[k]).replaceAll('"','""')+'"').join(","));
 }
 return "\uFEFF"+lines.join("\r\n")+"\r\n";
}
function fromCSV(s){
 let rows=[],row=[],value="",quote=false;
 s=s.replace(/^\uFEFF/,"")+"\n";
 for(let i=0;i<s.length;i++){
   const ch=s[i];
   if(ch==='"'){
     if(quote&&s[i+1]==='"'){value+='"';i++}else quote=!quote;
   }else if(!quote && (ch===","||ch==="\n"||ch==="\r")){
     row.push(value.startsWith("'")?value.slice(1):value);value="";
     if(ch!==","){if(row.some(Boolean))rows.push(row);row=[];if(ch==="\r"&&s[i+1]==="\n")i++}
   }else value+=ch;
 }
 if(quote||rows.shift()?.join(",")!==fields.join(","))throw Error("请使用本页导出的 UTF-8 复核记录 CSV。");
 const incoming=new Map(),seen=new Set();
 for(const cells of rows){
    const [id,,file,sha256,,status,note,updated_at]=cells;
    const r=index.get(id);
    if(cells.length!==fields.length||!r||seen.has(id)||r.file!==file||r.sha256!==sha256)throw Error("清单与当前图集不一致或存在重复行，未导入。");
    seen.add(id);
    const entry=readRecord(id,{status,note,updated_at});
    if(status!=="未标记"||note)incoming.set(id,entry);
 }
 if(!incoming.size)throw Error("没有可恢复的人工标记或备注。");
 return incoming;
}
$("export").onclick=()=>{
 const a=document.createElement("a");
 a.href=URL.createObjectURL(new Blob([toCSV()],{type:"text/csv;charset=utf-8"}));
 a.download="NutriLoop_复核记录_"+new Date().toISOString().replace(/[-:]/g,"").slice(0,15)+".csv";
 document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
 dirty=false;say("已请求下载全部 "+items.length+" 条记录。请确认 CSV 已保存。");
};
$("restore").onclick=()=>$("csv").click();
$("csv").onchange=async e=>{
 const f=e.target.files[0];e.target.value="";if(!f)return;
 try{
   if(f.size>16*1024*1024)throw Error("CSV 文件过大，请核对文件。");
   const incoming=fromCSV(await f.text());
   let conflicts=0;
   for(const [id,r] of incoming){const old=records.get(id);if(old&&(old.status!==r.status||old.note!==r.note))conflicts++}
   if(conflicts&&!confirm("其中 "+conflicts+" 条已有不同的人工记录。是否用导入内容覆盖？取消则保持原样。"))return;
   for(const [id,r] of incoming)records.set(id,r);
   dirty=true;remember();render();say("已恢复 "+incoming.size+" 条人工记录。");
 }catch(e){say(e.message,true)}
};
render();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="off_metadata.csv 所在目录")
    args = parser.parse_args()
    try:
        print(build_review(args.directory))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
