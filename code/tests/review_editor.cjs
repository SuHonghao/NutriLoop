/* Synthetic browser contract check; no server, data, network or actual clock. */
const assert=require('node:assert/strict'), vm=require('node:vm'), fs=require('node:fs');
const html=fs.readFileSync(__dirname+'/../tools/review.html','utf8');
const mapped=new Map();
class Element {
  constructor(){this.style={setProperty(){}};this.classList={toggle(){},add(){},remove(){}};this.clientWidth=1225;this.clientHeight=1425;this.hidden=false;this.value='';this.children=[];this.naturalWidth=1200;this.naturalHeight=1400}
  append(...items){this.children.push(...items)}
  replaceChildren(...items){this.children=items}
  removeAttribute(k){delete this[k]}
  setAttribute(k,v){this[k]=v}
  setPointerCapture(){}
  addEventListener(k,handler){this[k]=handler}
  focus(){}
  scrollTo(){}
  async decode(){assert.equal(this.src,'http://127.0.0.1/a/image/current')}
  getBoundingClientRect(){return {width:1200,height:1400,top:0,left:0}}
  getContext(){return {drawImage(){}}}
}
for(const id of html.matchAll(/\bid="(\w+)"/g)){assert(!mapped.has(id[1]));mapped.set(id[1],new Element())}
const doc={getElementById:k=>mapped.get(k),createElement:()=>new Element(),createTextNode:s=>s};
const labels=['energy_row','protein_row','sodium_row'];
const draft=labels.map((row_label,i)=>({row_label,bbox:[10,20+i*50,700,40+i*50],text:'draft #'+i}));
const raw=[{...draft[0],text:'first'},{...draft[0],text:'second',bbox:[7,31,400,90]},draft[2]];
const rawReference=JSON.stringify(raw);
const feedback=[{row_label:'energy_row',reasons:['数字错'],correction:'<b>synthetic</b>',user_verdict:'wrong',automated:true}];
let now=0,done=false,fail=false;
const calls=[];
async function fetch(path,opt){
  const body=opt.body&&JSON.parse(opt.body);
  calls.push(path); const ok=data=>({ok:true,json:async()=>data});
  if(path==='state')return ok({stage:done?'done':'review',key:'k',index:1,total:1,count:1,reviewer:'',image_id:'test',basis:'100g',width:1200,height:1400,overall:0,interrupted:false,rows:[]});
  assert.equal(opt.method,'POST');assert.equal(body.key,'k');
  if(path==='begin'){
    assert.equal(body.reviewer,'tester');
    return ok({url:'image/current',rows:draft,model_rows:raw,feedback,first:'能量 数字错',cause:'数字错',note:'<b>synthetic</b>'});
  }
  if(path==='ready')return ok({ok:true});
  if(path==='submit'){
    assert.equal(body.rows.length,3);assert(body.confirmed&&body.elapsed===1.3);
    assert.equal(body.main_error,'数字错');
    assert.deepEqual(body.checked,labels);
    assert.equal(body.rows[0].text,'edited zero');
    assert.deepEqual(body.rows[2].bbox,[11,122,680,145]);
    if(fail)return {ok:false,json:async()=>({error:'retry'})};
    done=true;return ok({ok:true});
  }
  assert.fail('unknown path');
}
const ctx=vm.createContext({document:doc,window:new Element(),location:{origin:'http://127.0.0.1',href:'http://127.0.0.1/a/'},URL,ResizeObserver:class{observe(){}},fetch,setInterval(){},clearInterval(){},performance:{now:()=>now}});
const ev=src=>vm.runInContext(src,ctx);
(async()=>{
  await ev(html.match(/<script>([\s\S]*?)<\/script>/)[1]);
  assert.deepEqual(calls,['state']);
  assert(ev('!editing && !photo.src && cards.length===0 && $("desk").hidden'));
  await ev('$("reviewer").value="tester"; $("form").onsubmit({preventDefault(){}})');
  assert.deepEqual(calls,['state','begin','ready']);
  assert(ev('editing && cards.length===3 && !$("desk").hidden && !$("clock").hidden'));
  assert(ev('cards[0].input.value==="draft #0" && cards[0].raw.textContent.includes("first ／ second") && cards[1].raw.textContent.includes("未检出")'));
  assert(ev('$("feedback").children[2].textContent.includes("<b>synthetic</b>")'));
  assert(ev('$("feedback").children[1].textContent.includes("数字错")'));
  assert(ev('cards.every(c=>!c.check.checked) && $("send").disabled && $("main_error").value==="数字错"'));
  ev('$("main_error").value="";$("main_error").onchange()');
  ev('$("original").onclick(); board.onpointerdown({isPrimary:true,pointerId:2,button:0,clientX:11,clientY:122})');
  assert(ev('modelView && !drag'));
  ev('$("edited").onclick()');
  assert(ev('!modelView'));
  now=1300;
  ev('tick()');assert(ev('$("clock").textContent.includes("00:01")'));
  await ev('$("send").onclick()');assert(!calls.includes('submit'));
  ev('cards.forEach(c=>{c.check.checked=true;c.check.onchange()})');
  assert(ev('$("send").disabled'));
  await ev('$("send").onclick()');assert(!calls.includes('submit'));
  ev('$("main_error").value="数字错";$("main_error").onchange()');
  assert(ev('!$("send").disabled'));
  ev('cards[0].input.value="edited zero";cards[0].input.oninput()');
  assert(ev('$("send").disabled && !cards[0].check.checked'));
  ev('select(2);board.onpointerdown({isPrimary:true,pointerId:1,button:0,clientX:11,clientY:122});board.onpointerup({pointerId:1,clientX:680,clientY:145})');
  assert(ev('!cards[2].check.checked && $("send").disabled'));
  assert.equal(draft[0].text,'draft #0');
  assert.deepEqual(draft[2].bbox,[10,120,700,140]);
  ev('cards.forEach(c=>{c.check.checked=true;c.check.onchange()})');
  assert(ev('!$("send").disabled'));
  fail=true;await ev('$("send").onclick()');
  assert(ev('$("error").textContent==="retry" && editing && !$("send").disabled'));
  fail=false;await ev('$("send").onclick()');
  assert(done);
  assert(ev('$("title").textContent==="复核已提交并导出，可关闭本页。" && !photo.src && cards.length===0 && $("feedback").children.length===0'));
  assert.equal(JSON.stringify(raw),rawReference);
  console.log('Synthetic feedback review passed. Verified duplicates, missing labels, read-only comparison, explicit reason, three checks, edited text and box, timing, rejected submission and cleanup.');
})().catch(e=>{console.error(e);process.exitCode=1});
