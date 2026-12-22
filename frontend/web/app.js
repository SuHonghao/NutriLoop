'use strict';
const $=s=>document.getElementById(s),names={energy_row:'能量',protein_row:'蛋白质',sodium_row:'钠'};
const labels=Object.keys(names), esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let item, state, editing, timer, masks=[], original, drag, lastEvent, priorBody;
function toast(message){
  const dialog=document.querySelector('dialog[open]');
  if(dialog){
    let box=dialog.querySelector('.warn');
    if(!box){box=document.createElement('p');box.className='warn';dialog.append(box)}
    box.textContent=message;box.scrollIntoView({block:'nearest'});return
  }
  $('toast').textContent=message;$('toast').hidden=false;clearTimeout(timer);timer=setTimeout(()=>$('toast').hidden=true,3800)
}
async function api(path,data,auth=false){
  const opts={headers:{}};
  if(data!==undefined){opts.method='POST';if(data instanceof FormData)opts.body=data;
    else{opts.headers['Content-Type']='application/json';opts.body=JSON.stringify(data)}}
  if(auth)opts.headers['X-Admin-Key']=$('key').value;
  const r=await fetch('/api/'+path,opts),out=await r.json();
  if(!r.ok)throw new Error(typeof out.detail==='string'?out.detail:'请检查输入和上传文件');
  return out
}
async function run(button,doWork){
  if(button)button.disabled=true;
  try{await doWork()}catch(e){toast(e.message)}
  finally{if(button)button.disabled=false}
}
async function refresh(){
  state=await api('status');
  $('version').textContent=state.demo?(state.version?'通用 OCR 试用':'演示模式'):state.version||'待部署';
  $('queue').textContent=state.pending_review;$('pending').textContent=state.pending_sync;
  $('example').hidden=!state.demo;
  $('read-example').hidden=!state.demo||state.version!=='通用 OCR'||(!!item&&item.model_version!=='示例');
  $('example').textContent=item&&item.model_version==='示例'?'重置示例':'纠错示例';
  $('mode').textContent=state.demo?'独立演示库 · 不进入训练集':(state.ls_connected?'已配置 Label Studio':'标注服务未配置');
  $('upload-note').textContent=state.demo?(state.version?'用现成中文 OCR 试读，需逐行确认。仅保存在本机演示库，请勿上传预留测试图。':'演示模式下，上传的照片需手工补录三行。只使用可公开试拍的包装照片。'):'支持 JPG、PNG、WebP 单张照片。请避开个人信息和商品追溯码。';
}
document.querySelectorAll('.close').forEach(btn=>btn.onclick=()=>btn.closest('dialog').close());
document.querySelectorAll('dialog').forEach(d=>d.onclose=()=>d.querySelector('.warn')?.remove());
function units(){return item.basis==='100mL'?'mL':item.basis==='serving'?item.serving_unit:'g'}
function rowBox(k){return item.rows.find(r=>r.row_label===k)?.bbox}
function detail(k,container='detail'){
  const box=k&&rowBox(k);
  const img=$('label'),canvas=document.createElement('canvas');
  $(container).replaceChildren(canvas);
  const [a,b,c,d]=box||[0,0,img.naturalWidth,img.naturalHeight];
  canvas.width=c-a;canvas.height=d-b;canvas.getContext('2d').drawImage(img,a,b,c-a,d-b,0,0,c-a,d-b);
  if(container==='detail'){
    $('zoomtitle').textContent=k&&box?names[k]+' · 原图局部':'标签原图';
    $('full').hidden=!box;if(!$('lightbox').open)$('lightbox').showModal()
  }
}
function boxes(){
  const img=$('label');$('photo').querySelectorAll('button').forEach(b=>b.remove());
  if(!item||!img.naturalWidth)return;
  const scale=Math.min(img.clientWidth/img.naturalWidth,img.clientHeight/img.naturalHeight);
  const left=(img.clientWidth-img.naturalWidth*scale)/2,top=(img.clientHeight-img.naturalHeight*scale)/2;
  item.rows.forEach(r=>{
    const [a,b,c,d]=r.bbox,button=document.createElement('button');
    button.className='bbox '+item.checks[r.row_label].status;button.ariaLabel='放大'+names[r.row_label]+'行';
    Object.assign(button.style,{left:left+a*scale+'px',top:top+b*scale+'px',width:(c-a)*scale+'px',height:(d-b)*scale+'px'});
    button.onclick=()=>detail(r.row_label);$('photo').append(button)
  })
}
new ResizeObserver(boxes).observe($('label'));
$('label').onload=boxes;$('label').onclick=$('zoom').onclick=$('full').onclick=()=>detail(null);
function render(p){
  item=p;
  $('read-example').hidden=state.version!=='通用 OCR'||p.model_version!=='示例';
  $('example').textContent=p.model_version==='示例'?'重置示例':'纠错示例';
  $('desk').hidden=false;$('empty').hidden=true;$('card').hidden=true;
  if($('label').getAttribute('src')!==p.image_url)$('label').src=p.image_url;
  $('basis').textContent=p.basis==='serving'?'每份 '+p.serving_size+' '+units():'每 100 '+units();
  $('subtitle').textContent=p.model_version==='示例'?(p.blocked.length?'纠错示例故意读错一处数字。请对照原图核实后再解读。':'示例已核实。可修改食用量查看换算结果。'):
      p.model_version==='通用 OCR'?'通用 OCR 试读未提供行检测置信度，请对照原图逐行确认。':
      p.model_version==='手工录入'?'未加载识别模型。对照原图补录三行，体验数值核验。':'本次识别使用 '+p.model_version+'，请核对含量、单位和 NRV%。';
  const count=p.blocked.length;
  $('progress').textContent=count?count+' 项待核对':'全部通过核验';$('progress').className=count?'alert':'';
  $('gate').textContent=count?'请先核实'+p.blocked.map(k=>names[k]).join('、')+'的读数。':'根据已核实的读数换算本次摄入量。';
  $('tip').textContent='NRV% 表示含量占营养素参考值的百分比。';
  $('analyze').disabled=!!count;$('unit').textContent=units();
  $('replay').hidden=!p.feedback.length;
  $('rows').innerHTML=labels.map(k=>{
    const r=p.checks[k],ok=r.status==='GREEN',missing=p.missing.includes(k),title=r.confirmed&&ok?'已核实':({GREEN:'未发现冲突',YELLOW:'待核对',RED:'待补充'})[r.status];
    const raw=p.rows.filter(x=>x.row_label===k).map(v=>v.text).join(' / ');
    const value=esc(r.raw_value??'—')+' '+esc(r.raw_unit||'');
    return '<div class="row '+r.status+'"><div class="itemline"><h3>'+names[k]+'</h3><span class="pill '+r.status+'">'+title+'</span><div class="control">'+
    (missing?'':'<button data-ok="'+k+'" '+(r.confirmed&&ok?'disabled class="chosen"':'')+'>正确</button>')+
    '<button data-edit="'+k+'" class="'+(ok?'':'fix')+'">'+(missing?'整图补录':'有误')+'</button></div></div>'+
    '<div class="stats"><div class="stat">含量<strong>'+value+'</strong></div><div class="stat">印制 NRV<strong>'+(r.percent==null?'—':r.percent+'%')+'</strong></div><div class="stat">计算 NRV<strong>'+(r.calculated==null?'—':r.calculated+'%')+'</strong></div></div>'+
    (r.reasons.length?'<p class="reason">'+r.reasons.map(esc).join(' · ')+'</p>':'')+
    ((r.confirmed||r.status==='RED')&&raw?'<p class="raw">原始预测　'+esc(raw)+'</p>':'')+'</div>'
  }).join('');
  $('rows').querySelectorAll('[data-edit]').forEach(b=>b.onclick=()=>edit(b.dataset.edit));
  $('rows').querySelectorAll('[data-ok]').forEach(b=>b.onclick=()=>run(b,()=>submit(b.dataset.ok,'correct',[],null,true)));
  boxes()
}
function edit(k){
  editing=k;$('feedback').reset();$('edit-title').textContent='核对'+names[k];
  detail(k,'slice');
  $('rawtext').textContent='原始预测　'+(item.rows.filter(r=>r.row_label===k).map(r=>r.text).join(' / ')||'未检出，请对照整图补录');
  $('reasons').innerHTML=['漏框','框错行','数字错','单位错','百分比错','标签疑点'].map(v=>'<label><input type="checkbox" value="'+v+'" '+(v==='漏框'&&item.missing.includes(k)?'checked':'')+'>'+v+'</label>').join('');
  $('correction').placeholder={protein_row:'例如　蛋白质 7.2 克 12%',energy_row:'例如　能量 1680 千焦 20%',sodium_row:'例如　钠 680 毫克 34%'}[k];
  $('editor').showModal()
}
async function submit(k,user_verdict,reasons,correction,confirmed){
  const body={prediction_id:item.prediction_id,row_label:k,user_verdict,reasons,correction,confirmed};
  // 连接中断后，相同请求沿用事件号，服务端据此去重。
  if(JSON.stringify(body)!==priorBody){priorBody=JSON.stringify(body);lastEvent=crypto.randomUUID()}
  const r=await api('feedback',{...body,feedback_event_id:lastEvent});
  priorBody=null;$('editor').close();render(r.prediction);await refresh();
  toast(r.prediction.blocked.includes(k)?'反馈已记录，该行仍需核实':'已记录核对结果')
}
$('feedback').onsubmit=e=>{
  e.preventDefault();
  const reasons=[...$('reasons').querySelectorAll(':checked')].map(c=>c.value);
  if(!reasons.length)return toast('请至少选择一项错因');
  const correction=$('correction').value.trim()||null,confirmed=$('confirmed').checked;
  if(confirmed&&!correction)return toast('请填写已核实的整行读数');
  run($('save'),()=>submit(editing,reasons.includes('标签疑点')?'label_issue':'wrong',reasons,correction,confirmed))
};
$('portions').oninput=()=>$('card').hidden=true;
$('portions').onsubmit=e=>{
  e.preventDefault();
  const pid=item.prediction_id;
  run($('analyze'),async()=>{
    const c=await api('analyze',{prediction_id:pid,portion:Number($('portion').value),focus:$('focus').value||null});
    if(item.prediction_id!==pid||item.blocked.length)return;
    $('card').innerHTML='<b>'+esc(c.portion)+' '+esc(c.portion_unit)+' · '+(c.source==='cloud'?'云端说明':'本地计算')+'</b><br>'+esc(c.text)+'<p>'+esc(c.protein_note||'')+' '+esc(c.notice)+'</p>';
    $('card').hidden=false;$('card').scrollIntoView({behavior:'smooth',block:'nearest'})
  })
};
$('replay').onclick=()=>run($('replay'),async()=>{
  const d=await api('replay/'+item.feedback.at(-1).feedback_event_id);
  const col=(v,a)=>'<article><b>'+esc(v)+'</b>'+(a==null?'<p>尚无正式在线模型</p>':a.map(r=>'<p>'+esc(r.text)+'</p>').join('')||'<p>未检出</p>')+'</article>';
  $('compare').innerHTML='<div class="layout">'+col('报错时 · '+d.original_version,d.original)+col('当前重跑 · '+(d.current_version||'未部署'),d.current)+'</div>'+
  d.feedback.map(e=>'<p>'+names[e.row_label]+'　'+esc(e.reasons.join('、')||'正确')+'　'+esc(e.correction)+'</p>').join('')+(d.trained?'<b>已用于训练（泛化能力以锁定测试集为准）</b>':'');
  $('history').showModal()
});
const canvas=$('mask');
function paint(preview){
  const ctx=canvas.getContext('2d');
  ctx.drawImage(original,0,0,canvas.width,canvas.height);ctx.fillStyle='#141818';
  for(const [x,y,w,h] of [...masks,...(preview?[preview]:[])])ctx.fillRect(x,y,w-x,h-y)
}
const point=e=>{const r=canvas.getBoundingClientRect();return [Math.min(canvas.width,Math.max(0,Math.round((e.clientX-r.left)/r.width*canvas.width))),Math.min(canvas.height,Math.max(0,Math.round((e.clientY-r.top)/r.height*canvas.height)))]};
function rectangle(e){const [a,b]=drag,[x,y]=point(e);return [Math.min(a,x),Math.min(b,y),Math.max(a,x),Math.max(b,y)]}
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=point(e)};
canvas.onpointermove=e=>{if(drag)paint(rectangle(e))};
canvas.onpointerup=e=>{if(!drag)return;const box=rectangle(e);if(box[2]>box[0]&&box[3]>box[1])masks.push(box);drag=null;paint()};
$('undo').onclick=()=>{masks.pop();paint()};
$('file').onchange=()=>run($('submit-photo'),async()=>{
  masks=[];original=null;$('mask-area').hidden=true;
  const file=$('file').files[0];if(!file)return;
  if(file.size>40*1024*1024)throw Error('文件超过 40 MiB');
  const img=await createImageBitmap(file,{imageOrientation:'from-image'});
  if(img.width*img.height>32000000)throw Error('图片超过 3200 万像素');
  original=img;canvas.width=img.width;canvas.height=img.height;paint();$('mask-area').hidden=false
});
$('basis-select').onchange=()=>{
  const serving=$('basis-select').value==='serving',size=$('portion-size').querySelector('input');
  $('portion-size').hidden=!serving;size.disabled=!serving;size.required=serving;$('solid').hidden=$('basis-select').value!=='100g'
};
$('upload').onclick=()=>{$('transfer').reset();$('basis-select').onchange();$('mask-area').hidden=true;original=null;$('upload-dialog').showModal()};
$('transfer').onsubmit=e=>{
  e.preventDefault();if(!original)return toast('请先选择可正常显示的照片');
  run($('submit-photo'),async()=>{
    const data=new FormData($('transfer'));data.append('masks',JSON.stringify(masks));
    const result=await api('predict',data);$('upload-dialog').close();render(result)
  })
};
$('tools').onclick=()=>run($('tools'),async()=>{
  await refresh();const models=(await api('models')).versions;
  $('models').innerHTML=models.map(v=>'<option>'+esc(v)+'</option>').join('')||'<option>暂无已批准的版本</option>';
  $('switch').disabled=!models.length;
  $('queue-info').textContent=(state.demo?'演示库仅保留本机反馈。':(state.ls_connected?'已配置标注项目。':'尚未连接 Label Studio。'))+'待复核 '+state.pending_review+' 条，待同步 '+state.pending_sync+' 条。'+(!state.admin?' 管理操作未启用。':'');
  $('admin-controls').hidden=!state.admin||state.demo;$('settings').showModal()
});
$('settings').addEventListener('close',()=>$('key').value='');
for(const action of ['switch','rollback','retry'])$(action).onclick=()=>run($(action),async()=>{
  await api(action==='retry'?'queue/retry':'models/'+action,action==='switch'?{version:$('models').value}:{},true);
  $('settings').close();await refresh();toast('操作已受理，已有识别保留原版本快照')
});
$('read-example').onclick=()=>run($('read-example'),async()=>render(await api('example/read',{})));
$('example').onclick=()=>run($('example'),async()=>render(await api('example',{})));
run(null,async()=>{await refresh();if(state.demo)await $('example').onclick();else $('empty').hidden=false});
setInterval(()=>refresh().catch(()=>{$('mode').textContent='服务连接中断'}),8000);
