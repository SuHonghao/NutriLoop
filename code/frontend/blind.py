"""候选盲审独立服务。浏览器在提交首轮判断之前拿不到规则输出。"""
from __future__ import annotations

import argparse
import base64
import os
from pathlib import Path
from secrets import compare_digest
from threading import RLock

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, ConfigDict

from scripts.select_round import BlindReview, ROUNDS


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")
    number: int
    phase: str
    basis: str | None = None
    verdicts: dict[str, str] | None = None


def create_app(root, rd):
    state = BlindReview(root, rd)
    lock = RLock()
    password = os.environ.get("NUTRILOOP_BLIND_PASSWORD")
    auth = "Basic " + base64.b64encode(f"review:{password}".encode()).decode() if password else None
    app = FastAPI(title="NutriLoop 逐图盲审", docs_url=None, redoc_url=None, openapi_url=None)

    def operation(fn, *args):
        try:
            with lock:
                return fn(*args)
        except (KeyError, OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.middleware("http")
    async def private(request, call_next):
        # 仅供受控的本地/私有预览使用。禁止跨站表单和框架嵌入。
        if auth and not compare_digest(request.headers.get("authorization", "").encode(), auth.encode()):
            return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="NutriLoop"'})
        if request.method == "POST" and request.headers.get("x-nutri-review") != "1":
            return JSONResponse({"detail": "请在盲审界面操作"}, status_code=403)
        result = await call_next(request)
        result.headers.update({"Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                               "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY"})
        return result

    @app.get("/", response_class=HTMLResponse)
    def index():
        return PAGE

    @app.get("/api/current")
    def current():
        return jsonable_encoder(operation(state.info))

    @app.get("/api/image/{number}")
    def image(number: int):
        return Response(operation(state.image, number), media_type="image/png")

    @app.post("/api/ready")
    def ready(action: Action):
        operation(state.ready, action.number, action.phase)
        return {"ok": True}

    @app.post("/api/submit")
    def submit(action: Action):
        return jsonable_encoder(operation(state.submit, action.number, action.phase,
                                          action.basis, action.verdicts))
    return app


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NutriLoop · 候选盲审</title>
<style>
:root{color-scheme:light;--ink:#162e29;--sub:#526863;--line:#dce4df;--brand:#076c57}
*{box-sizing:border-box}body{margin:0;background:#f4f6f2;color:var(--ink);font:15px/1.55 system-ui,"PingFang SC",sans-serif}
header,.bar,.between,.toolbar{display:flex;align-items:center;gap:12px}header,.between{justify-content:space-between}
header{background:#143e35;color:#fff;padding:16px max(5%,calc((100% - 1260px)/2));flex-wrap:wrap}
.brand{font-size:22px;font-weight:750}.logo{display:inline-block;vertical-align:middle;width:21px;height:21px;
margin-right:8px;border-radius:50% 0 50% 50%;box-shadow:inset 0 0 0 5px #bef381;transform:rotate(-9deg)}
header .small{color:#c4ddd3}main{max-width:1260px;margin:26px auto;padding:0 22px}
h1{margin:0;font-size:24px}h2{font-size:17px;margin:0}p{margin:5px 0}.small{color:var(--sub);font-size:13px}
progress{width:100%;height:8px;accent-color:var(--brand);margin:14px 0 20px}
#layout{display:grid;grid-template-columns:minmax(0,1.43fr) minmax(360px,1fr);gap:20px;align-items:start}
section{background:white;border:1px solid var(--line);border-radius:16px;overflow:hidden}
.toolbar{justify-content:space-between;padding:12px;flex-wrap:wrap}.tools{display:flex;gap:6px}
button,select{font:inherit;border:1px solid #c5d3cc;color:var(--ink);background:#fff;border-radius:8px;padding:7px 10px}
button{cursor:pointer;font-weight:600}button:hover{background:#eff6ec}button:disabled{opacity:.55;cursor:default}
select{max-width:100%;font-size:14px}#frame{height:min(66vh,690px);overflow:auto;display:grid;
background-color:#e5ebe6;background-image:radial-gradient(#c6d2ca .8px,transparent .8px);background-size:14px 14px}
canvas{margin:auto;display:block}form{padding:20px}#basis{width:100%;margin:8px 0 10px}
.row{padding:13px 0;border-top:1px solid var(--line)}.ocr{font-size:16px;font-variant-numeric:tabular-nums;
margin-top:8px;white-space:pre-wrap;word-break:break-all}.hint{margin-top:7px;font-size:14px;color:#95660d}
.GREEN{color:#087659}.RED{color:#af3228}
#go{width:100%;background:var(--brand);color:white;padding:12px;margin-top:8px}#go:hover{background:#035441}
#notice{color:#ac3929}#notice:empty{display:none}.foot{padding:12px 14px}.hidden{display:none!important}
@media(max-width:810px){#layout{grid-template-columns:minmax(0,1fr)}#frame{height:45vh}main{padding:0 12px;margin:18px auto}h1{font-size:21px}form{padding:16px}}
</style>
<header><div class="bar"><span class="brand"><i class="logo"></i>NutriLoop</span><span class="small">候选盲审</span></div>
<div id="count"></div></header>
<main>
<div class="between"><h1 id="title">正在读取当前图片</h1><span class="small" id="clock"></span></div>
<p id="desc" class="small"></p><progress id="progress" value="0" max="1"></progress>
<p role="alert" id="notice"></p>
<div id="layout" class="hidden">
<section><div class="toolbar"><h2>包装原图</h2><div class="tools">
<button id="boxes" type="button">隐藏框</button><button type="button" id="fit">适应</button>
<button type="button" id="minus" aria-label="缩小">−</button><button type="button" id="plus" aria-label="放大">＋</button>
</div></div><div id="frame"><canvas id="canvas" aria-label="脱敏包装图与预测框"></canvas></div>
<p class="foot small">蓝框为原始预测。放大后可滚动查看整图。</p></section>
<section><form id="form"><label for="basis"><strong>表头计量基准</strong></label>
<select id="basis" required><option value="">对照表头后选择</option><option value="100g">每 100 g</option>
<option value="100mL">每 100 mL</option><option value="serving">每份</option></select>
<div id="readings"></div><button type="submit" id="go" disabled>提交独立判断</button>
</form></section></div>
</main>
<script>
'use strict';
const $=x=>document.getElementById(x);
const names={energy_row:'能量',protein_row:'蛋白质',sodium_row:'钠'};
const verdicts=['无误','漏框','框错行','数字错','单位错','百分比错'];
let view, image=new Image(), zoom=1, show=true, started=0;
async function api(route,payload){
 const res=await fetch('api/'+route,payload?{method:'POST',headers:{'Content-Type':'application/json','X-Nutri-Review':'1'},body:JSON.stringify(payload)}:{});
 if(!res.ok){let msg=await res.json();throw Error(msg.detail||'请求失败，请刷新页面')}
 return route.startsWith('image/')?res.blob():res.json()
}
function tag(type,txt,cls){const e=document.createElement(type);e.textContent=txt;e.className=cls||'';return e}
function draw(){
 if(!image.naturalWidth)return;
 const c=$('canvas'),f=$('frame'), w=image.naturalWidth,h=image.naturalHeight;
 c.width=w;c.height=h;
 const scale=zoom*Math.min(f.clientWidth/w,f.clientHeight/h);
 c.style.width=Math.max(1,Math.floor(w*scale))+'px';c.style.height=Math.max(1,Math.floor(h*scale))+'px';
 const g=c.getContext('2d');g.drawImage(image,0,0);if(!show)return;
 g.strokeStyle='#2464ee';g.lineWidth=2/scale;
 for(const r of view.rows){const [x,y,X,Y]=r.bbox;g.strokeRect(x,y,X-x,Y-y)}
}
function action(){return {number:view.number,phase:view.phase}}
function failure(e){$('notice').textContent=e.message+'。如已提交，请刷新页面继续。'}
async function render(data){
 view=data;started=0;$('go').disabled=true;$('notice').textContent='';$('clock').textContent='';
 const done=data.phase==='done', blind=data.phase==='observe';
 $('layout').classList.toggle('hidden',done);
 $('count').textContent=data.round+'　'+data.number+' / '+data.total;
 $('progress').max=2*data.total;
 $('progress').value=done?2*data.total:data.number-1+(blind?0:data.total);
 $('title').textContent=done?'本轮盲审完成':blind?'第一遍　独立判断':'第二遍　查看规则核验';
 $('desc').textContent=done?data.total+' 张判断已保存。请由实验管理员冻结名单。':
 blind?'逐行对照图片与识别原文。判断提交后不可修改，完成 '+data.total+' 张后统一显示规则。':'首份判断已锁定。请对照规则提示和包装原文，核对完毕后继续。';
 if(done)return;
 $('basis').disabled=!blind;$('basis').value=data.basis||'';
 $('readings').replaceChildren();
 for(const [key,name] of Object.entries(names)){
  const row=tag('div','','row'),head=tag('div','','between'),sel=tag('select','');
  sel.required=true;sel.id=key;sel.setAttribute('aria-label',name+'判断');
  sel.append(new Option('请选择',''));verdicts.forEach(v=>sel.append(new Option(v,v)));
  sel.disabled=!blind;sel.value=data.verdicts?.[key]||'';
  head.append(tag('strong',name),sel);row.append(head);
  const values=data.rows.filter(r=>r.row_label===key).map(r=>r.text||'（转录为空）');
  row.append(tag('div',values.join('\n')||'（无预测）','ocr'));
  if(!blind){const r=data.rules[key];row.append(tag('div',r.reasons.join(' · ')||'未发现冲突','hint '+r.status))}
  $('readings').append(row)
 }
 $('go').textContent=blind?(data.number===data.total?'提交判断，开始第二遍':'提交判断，下一张'):data.number===data.total?'确认并结束本轮':'已核对，下一张';
 const uri=URL.createObjectURL(await api('image/'+data.number));
 try{image.src=uri;await image.decode()}finally{URL.revokeObjectURL(uri)}
 zoom=1;show=true;$('boxes').textContent='隐藏框';draw();
 $('frame').scrollTo(0,0);
 await api('ready',action());started=performance.now();$('go').disabled=false
}
$('form').onsubmit=async(e)=>{
 e.preventDefault();if($('go').disabled)return;$('go').disabled=true;
 const p=action();if(view.phase==='observe'){
 p.basis=$('basis').value;p.verdicts=Object.fromEntries(Object.keys(names).map(k=>[k,$(k).value]))}
 try{await render(await api('submit',p));window.scrollTo(0,0)}catch(err){failure(err)}
};
$('boxes').onclick=()=>{show=!show;$('boxes').textContent=show?'隐藏框':'显示框';draw()};
$('fit').onclick=()=>{zoom=1;draw()};$('plus').onclick=()=>{zoom=Math.min(8,zoom*1.5);draw()};
$('minus').onclick=()=>{zoom=Math.max(1,zoom/1.5);draw()};window.addEventListener('resize',draw);
setInterval(()=>{if(started)$('clock').textContent='本步 '+Math.floor((performance.now()-started)/1000)+' 秒'},250);
api('current').then(render).catch(failure)
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", choices=ROUNDS, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not os.getenv("NUTRILOOP_BLIND_PASSWORD"):
        parser.error("非回环地址请设置 NUTRILOOP_BLIND_PASSWORD 保护尚未公开的候选照片")
    import uvicorn
    uvicorn.run(create_app(args.root, args.round), host=args.host, port=args.port)
