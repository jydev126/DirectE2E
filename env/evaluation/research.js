'use strict';
const $=id=>document.getElementById(id), val=id=>$(id).value;
const esc=x=>String(x??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(n,d=3)=>n==null?'—':typeof n==='number'?n.toFixed(d):esc(n);
const options=(id,items,selected)=>{const el=$(id);el.replaceChildren(...items.map(([v,label])=>new Option(label,v)));if(items.some(x=>x[0]===selected))el.value=selected};
const input=new URLSearchParams(location.search),pageSize=40;
let runs=[],sets=[],result,params={},frames=[],anchor='',raw='',seq=0,request=0,chosen=[],focus=0,sortKey='score',descending=true;
let highlighted=null,mapData=null,heat=null,zoom=1,pan=[0,0],timer=0,loading=false;
const presets=[
 ['常用条件',''],['EPDMS 零分','a.epdms=0'],['仅 DAC 归零','a.dac=0 AND a.nc=1 AND a.ddc=1 AND a.tlc=1'],
 ...['nc','ttc','ddc','tlc','dac'].map(k=>[k.toUpperCase()+' 违规','a.'+k+'<1']),
 ['EC 未通过 · 单帧良好','a.ec<1 AND a.nc*a.dac*a.ddc*a.tlc*a.ttc*a.lk*a.hc=1 AND a.ep>.9'],
 ['低进度 · 无碰撞越界','a.ep<.5 AND a.nc=1 AND a.dac=1'],['高置信越界','a.dac=0 AND a.road_pred>=.95'],
 ['选轨零分 · 有高分备选','a.pdms=0 AND a.oracle_pdms>.9'],['无安全候选','a.safe_count=0'],
 ['模仿项逆转合规备选','a.dac=0 AND a.imitation_flip=1'],['偏移碰撞','abs(a.lateral_m)>=1 AND a.nc=0'],
 ['仅 B 归零','a.epdms>0 AND b.epdms=0'],['共同归零 · 原因不同','a.epdms=0 AND b.epdms=0 AND a.reason<>b.reason'],
 ['三版均归零','a.epdms=0 AND b.epdms=0 AND c.epdms=0'],['道路改善 · 碰撞变差','b.dac>a.dac AND b.nc<a.nc'],
 ['重排改选','a.original_selected<>a.selected'],['已标记',"n.tag<>''"],['已收藏',"n.tag LIKE '%★%'"],
 ['高速转弯','a.speed>=10 AND abs(a.turn)>.2'],['停车','a.speed<.5'],['目标密集','a.density>=32']
];
const layers={map:'道路',actors:'目标与速度',expert:'专家',prediction:'选轨',tracked:'跟踪',oracle:'Oracle',others:'对照',all:'全候选（分析模型）',previous:'上帧规划',branch:'后继',x:'生成 x',y:'生成 y'};
const colors={expert:'#227e4a'};
let show=JSON.parse(localStorage.getItem('replay.layers')||'null')||Object.fromEntries(Object.keys(layers).map(k=>[k,!['all','previous','x','y'].includes(k)]));
let toast;
function status(s){$('message').textContent=s;$('message').hidden=!s;clearTimeout(toast);toast=setTimeout(()=>$('message').hidden=true,6000)}
window.onunhandledrejection=e=>status(e.reason?.message||String(e.reason));
function url(action,args){return '/api/research/'+action+'?'+new URLSearchParams(Object.entries(args).filter(([,v])=>v!==''&&v!=null))}
async function api(action,args={},write=false){
 const r=await fetch(url(action,write?{}:args),write?{method:'POST',body:JSON.stringify(args),headers:{'Content-Type':'application/json','X-Replay-Request':'1'}}:{});
 const data=await r.json();if(!r.ok)throw Error(data.error||r.status);return data;
}
const pending=new Map(),sheets=new Map(),tiles=new Map();
function memo(cache,key,limit,fn,ttl=300000){
 const old=cache.get(key);
 if(old&&Date.now()-old.at<ttl)return old.data;
 const data=fn();
 if(cache.size>=limit)cache.delete(cache.keys().next().value);
 cache.set(key,{at:Date.now(),data});
 data.catch(()=>{if(cache.get(key)?.data===data)cache.delete(key)});
 return data
}
function readFrame(a){
 return memo(pending,url('frame',a),24,()=>api('frame',a),90000)
}
function cameraArgs(a,token,s){
 // S2 reference images are read through the original parent, never the synthetic sensor root.
 const anchor=s.reference_parent&&token!==s.window[0].token?s.reference_parent:a.token;
 return {...a,token:anchor,context:token===anchor?'':token}
}
function sheet(a){
 const src=url('preview',a);
 return memo(sheets,src,22,async()=>{
  const img=new Image();img.src=src;
  try{await img.decode();return img}catch{return null}
 })
}
function cameraAt(s,step){
 const time=step*100000;
 const frame=s.window.reduce((a,b)=>Math.abs(b.dt-time)<Math.abs(a.dt-time)?b:a);
 return Math.abs(frame.dt-time)<=260000?frame:null
}
let shownSheet='',zoomCamera='';
function updateCameras(){
 const s=frames[0]?.sensors;if(!s)return;
 const frame=cameraAt(s,val('mode')==='plan'?+val('time'):0);
 const a=frame&&cameraArgs(args(),frame.token,s),src=frame?url('preview',a):'missing';
 const key=src+'|'+(s.scene_id||'')+'|'+s.time_us;
 if(shownSheet===key)return;
 shownSheet=key;
 const panel=$('cams'),label=$('cameraTime');
 if(!frame){
  label.textContent=s.scene_id?'S2 无对应原日志参考图像':'该时刻无对应 GT 图像';
  panel.replaceChildren();if($('zoom').open)$('zoom').close();return
 }
 const apply=img=>{
  if(shownSheet!==key)return;
  if(!img){
   label.textContent=(s.scene_id&&frame.index===0?'合成输入':'原日志')+' · '+(frame.dt/1e6).toFixed(3)+' s · '+frame.token+' · 图像缺失或读取失败';
   panel.replaceChildren();if($('zoom').open)$('zoom').close();return
  }
  if(!panel.children.length)panel.replaceChildren(...s.cameras.map(({camera},j)=>{
   const box=document.createElement('div'),tag=document.createElement('small');
   box.style.backgroundPosition=(j%4*100/3)+'% '+(j<4?0:100)+'%';
   tag.textContent=camera.replace('CAM_','');box.append(tag);box.title=camera;
   box.onclick=()=>{zoomCamera=camera;const el=$('zoom').querySelector('img');
    el.src=url('photo',{...cameraArgs(args(),panel.dataset.token,frames[0].sensors),camera});$('zoom').showModal()};
   return box
  }));
  panel.dataset.token=frame.token;
  for(const box of panel.children)box.style.backgroundImage='url("'+img.src+'")';
  const source=s.scene_id?(frame.index===0?'S2 合成输入 · 未来仅有原日志参考':'S2 原日志参考 · 非合成视角'):'实拍 GT';
  label.textContent=source+' · '+(frame.dt/1e6).toFixed(3)+' s · '+frame.token+' · 2 Hz 最近帧';
  if($('zoom').open)$('zoom').querySelector('img').src=url('photo',{...a,camera:zoomCamera})
 };
 const record=sheets.get(src);
 if(record&&'image' in record){apply(record.image);return}
 panel.replaceChildren();label.textContent='读取实拍 GT…';
 sheet(a).then(apply,()=>{if(shownSheet===key)label.textContent='实拍 GT 缺失'})
}
async function prepare(a){
 const img=await sheet(a),record=sheets.get(url('preview',a));
 if(record)record.image=img
}
function mapFor(s,a){
 const [x,y]=s.pose;
 for(const rec of tiles.values())if(rec.tile?.location===s.location&&Math.hypot(x-rec.tile.origin[0],y-rec.tile.origin[1])<=62)return Promise.resolve(rec.tile);
 const key=[s.location,Math.round(x/80),Math.round(y/80)].join('/');
 return memo(tiles,key,8,async()=>{
  const data=await api('map',a);
  if(data.location!==s.location||Math.hypot(x-data.origin[0],y-data.origin[1])>62)throw Error('地图区域不一致');
  if(tiles.has(key))tiles.get(key).tile=data;
  return data
 })
}
async function warmWindow(id,s,names){
 const a=args();
 const offsets=val('mode')==='plan'?[1,-1,2,-2,3,4,5,6,7,8,9]:[1,-1,2,-2,3];
 const list=offsets.map(i=>s.window.find(f=>f.index===i)).filter(Boolean);
 async function next(){
  while(id===seq&&list.length){
   const f=list.shift(),target=cameraArgs(a,f.token,s);
   const ready=prepare(target).catch(()=>{});
   if(!s.scene_id&&Math.abs(f.index)<=2){
    names.forEach((run,i)=>readFrame({...target,run,sensors:i?'0':'1'}).then(row=>{
     if(id!==seq)return;
     if(!i&&show.map&&mapData)mapFor(row.sensors,target).catch(()=>{});
     if(i===focus&&Math.abs(f.index)===1&&row.row&&val('mode')==='plan')fetchTraffic(row)
    }).catch(()=>{}))
   }
   await ready
  }
 }
 if(s.reference_parent){
  const parent={...a,token:s.reference_parent,context:''};
  names.forEach((run,i)=>readFrame({...parent,run,sensors:i?'0':'1'}).catch(()=>{}));
  prepare(parent).catch(()=>{})
 }
 await Promise.all([next(),next()])
}
function runLabel(m){
 return m.legacy_job?m.model.replace(/\.json$/,'')+' · '+m.legacy_scene+' · '+m.legacy_job.slice(0,6):m.run_id
}
function refreshModels(a,b,c){
 const list=runs.filter(r=>r.split===val('split')).sort((a,b)=>Number(!!a.legacy_job)-Number(!!b.legacy_job));
 const item=r=>[r.run_id,runLabel(r)+(r.epoch?' · Ep'+r.epoch:'')];
 options('run',list.map(item),a);
 const current=list.find(r=>r.run_id===val('run'));if(!current)return;
 const other=list.filter(r=>r!==current&&r.protocol===current.protocol&&
  (!r.legacy_job||!current.legacy_job||current.log===r.log)).map(item);
 options('compare',[['','对照 B'],...other],b);options('third',[['','对照 C'],...other],c);
 options('collection',[['','全部集合'],...sets.filter(s=>s.snapshot===current.id).map(s=>[s.name,s.name+' · '+s.n])],val('collection'));
 $('stage').hidden=current.split!=='navhard';if($('stage').hidden)$('stage').value='';
 $('identity').textContent='NAVSIM  /  '+current.split+'  /  '+current.method+'  /  '+(current.protocol.startsWith('navhard')?'v2.2 双阶段 IDM':current.protocol.split('-').slice(0,2).join(' · '));
}
function controls(){
 const obj={};for(const k of ['run','split','compare','third','stage','collection','order','where','top','seed'])if(val(k))obj[k]=val(k);
 if($('dedupe').checked)obj.dedupe='1';return obj;
}
function sync(){
 if(!anchor)return;
 const obj={...params,token:anchor};
 if(raw)obj.context=raw;if(chosen.length)obj.candidates=chosen.join(',');if(focus)obj.inspect=focus;
 history.replaceState(null,'','/research?'+new URLSearchParams(obj));
 localStorage.setItem('replay.run',JSON.stringify({run:params.run,split:params.split,compare:params.compare,third:params.third}));
}
async function search(offset=0,token='',keep=false,context='',step=0){
 const id=++request;pause();const args=keep?params:controls();
 $('search').textContent='查询中';
 try{
 const res=await api('query',{...args,offset,token,limit:pageSize});
 if(id!==request)return;pending.clear();params=args;result=res;
 const s=res.stats;
 $('stats').innerHTML=(args.split==='navhard'?'逐输入统计 · ':'')+'<b>'+s.n.toLocaleString()+'</b> 帧　'+res.ms+' ms<br>'+['epdms','pdms','b_epdms'].filter(k=>s[k]!=null).map(k=>k.toUpperCase()+' '+fmt(s[k],4)+' · 零分 '+s[k+'_zero']).join('<br>')+
 '<div class="muted">'+Object.keys(s).filter(k=>k.endsWith('_fail')).map(k=>k.split('_')[0].toUpperCase()+' '+s[k]).join(' · ')+'</div>';
 $('pagination').textContent=(res.total?res.offset+1:0)+'–'+(res.offset+res.rows.length)+' / '+res.total;
 $('pageprev').disabled=!res.offset;$('pagenext').disabled=res.offset+res.rows.length>=res.total;
 $('hits').replaceChildren(...res.rows.map(r=>{
   const e=document.createElement('button');e.className='hit';e.dataset.token=r.token;
   const score=r.epdms??r.pdms;
   e.innerHTML='<div><span class="mono">'+esc(r.token)+'</span><span class="'+(score===0?'bad':'good')+'">'+fmt(score)+(r.b_epdms!=null?' / '+fmt(r.b_epdms):'')+'</span></div>'+
   '<div class="muted"><span>'+esc(r.tag||'')+' '+(r.stage?'S'+r.stage+' ':'')+fmt(r.speed,1)+' m/s</span><span>'+esc(r.reason||r.violations||'')+'</span></div>';
   e.onclick=()=>{pause();load(r.token)};return e;
 }));
 if(!res.total&&!token){clear();status('无匹配帧');return}
 await load(token||res.rows[0].token,context,true,step);
 }finally{if(id===request)$('search').textContent='查询 ↵'}
}
function clear(){
 frames=[];shownSheet='';$('cameraTime').textContent='';anchor='';seq++;mapData=heat=null;loading=false;
 $('attrib').hidden=true;$('legend').textContent='';$('tag').value=$('note').value='';
 $('noteSave').disabled=$('star').disabled=true;
 history.replaceState(null,'','/research?'+new URLSearchParams(params));
 for(const id of ['traffic','case','official','why','pool','debug','branches','cams','clock'])$(id).replaceChildren();
 draw();
}
const current=()=>frames[focus]||frames[0];
function args(run=params.run){return {run,split:params.split,token:anchor,context:raw}}
async function load(token,context='',keep=false,step=0){
 if(!token)return;
 const id=++seq;loading=true;
 const target={run:params.run,split:params.split,token,context};
 if(!frames.length)$('clock').textContent='读取 '+(context||token)+' …';
 const names=[params.run,params.compare,params.third].filter(Boolean);
 try{
 const rows=await Promise.all(names.map((run,i)=>readFrame({...target,run,sensors:i?'0':'1'})));
 if(id!==seq)return;
 if(rows.some(r=>r.token!==rows[0].token||r.log_name!==rows[0].log_name||r.context.time_us!==rows[0].context.time_us||r.row?.stage!==rows[0].row?.stage||!!r.unscored!==!!rows[0].unscored))
   throw Error('对照场景身份不一致');
 const sensors=rows[0].sensors;
 const pic=cameraAt(sensors,val('mode')==='plan'?step:0);
 const map=show.map?mapFor(sensors,target).catch(e=>{if(id===seq)status('地图缺失 · '+e.message);return null}):null;
 const sameLog=frames[0]?.log_name===rows[0].log_name&&mapData;
 const [tile]=await Promise.all([sameLog?map:null,pic&&prepare(cameraArgs(target,pic.token,sensors)).catch(()=>null)]);
 if(id!==seq)return;
 anchor=token;raw=context;$('time').value=step;
 if(!keep)chosen=[];
 frames=rows;highlighted=heat=null;mapData=tile;
 if(focus>=names.length)focus=0;
 options('inspect',names.map((name,i)=>[String(i),runLabel(rows[i].meta||{run_id:name})]),String(focus));
 const f=frames[0],s=f.sensors;
 if(f.unscored)chosen=[];
 $('clock').textContent=f.log_name+' · '+s.time_us+' µs'+(s.scene_id?' · S2 合成后继 · 原日志起点相差 '+fmt(Math.hypot(...s.reference_delta.slice(0,2)),2)+' m':f.row?.stage===1?' · S1 原始输入':f.unscored?' · 原始上下文，未评测':'');
 $('home').disabled=!raw;$('prev').disabled=!s.raw_prev;$('next').disabled=!s.raw_next;
 $('back').disabled=!result?.total;$('forward').disabled=!result?.total;
 for(const e of $('hits').children){e.classList.toggle('active',e.dataset.token===token);if(e.classList.contains('active'))e.scrollIntoView({block:'nearest'})}
 $('tag').value=f.annotation?.tag||'';$('note').value=f.annotation?.note||'';
 $('noteSave').disabled=$('star').disabled=!!f.unscored;
 details();sync();draw();fetchTraffic(current());loadComparisonTracks();
 if(map&&!sameLog)map.then(t=>{if(id===seq&&t){mapData=t;draw()}});
 warmWindow(id,s,names);if(show.x||show.y)getHeat(id);
 const idx=result.rows.findIndex(r=>r.token===token);
 if(idx>=0&&!raw&&val('mode')==='hits')for(const r of [result.rows[idx+1],result.rows[idx-1]])if(r)
   names.forEach((run,i)=>readFrame({...args(run),token:r.token,sensors:i?'0':'1'},true));

 }catch(e){if(id===seq){clear();throw e}}finally{if(id===seq)loading=false}
}
async function getMap(id){
 try{const data=await mapFor(frames[0].sensors,args());if(seq===id){mapData=data;draw()}}catch(e){if(id===seq)status('地图缺失 · '+e.message)}
}
function heatChoices(){
 const list=[['','生成坐标 x/y']];
 for(const d of current()?.diagnostics||[])for(const [label,h] of Object.entries(d.fields.heatmaps||{})){
  if(['Attention','Input × Grad'].includes(h.kind)&&h.shape?.join(',')==='128,128'&&h.extent?.length===4&&h.vmax>0)
    list.push([JSON.stringify([d.method,d.idx,label]),h.kind+' · '+label])
 }
 options('attrib',list,'');$('attrib').hidden=list.length===1
}
$('attrib').onchange=()=>{heat=null;draw();getHeat(seq)};
async function getHeat(id){
 if(val('attrib')){
  const [method,idx,label]=JSON.parse(val('attrib'));
  const h=current().diagnostics.find(d=>d.method===method&&d.idx===idx).fields.heatmaps[label];
  const data=new Float32Array(Uint8Array.from(atob(h.raw),c=>c.charCodeAt(0)).buffer);
  if(data.length!==16384||!data.every(Number.isFinite))throw Error('无效的空间热图');
  heat={values:data,vmax:h.vmax,extent:h.extent,kind:h.kind};draw();return
 }
 if(!show.x&&!show.y)return;
 const f=current(),path=f?.context.attribution;
 if(!path){heat=null;draw();return}
 const h=await (await fetch(path)).json();if(id!==seq||f!==current()||val('attrib'))return;
 const hframe=h.frames.find(x=>x.token===f.token);
 if(h.checkpoint!==f.meta.checkpoint_sha256||hframe?.selectedIndex!==f.row.selected)throw Error('归因身份不匹配');
 heat={values:new Float32Array(Uint8Array.from(atob(hframe.raw),c=>c.charCodeAt(0)).buffer),vmax:h.vmax,extent:h.extent};draw()
}
function table(head,rows){
 return '<table><thead><tr>'+head.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody></table>'
}
function tr(values,cls=''){return '<tr class="'+cls+'">'+values.map(x=>'<td>'+x+'</td>').join('')+'</tr>'}
function details(){
 heatChoices();
 const f=frames[0],s=f.sensors,r=f.row;
 $('case').innerHTML='<h2 class="mono">'+esc(f.token)+' <small>'+esc(s.location)+'</small></h2>'+fmt(Math.hypot(...s.ego.slice(0,2)),2)+' m/s · 指令 ['+s.command.join(',')+'] · '+s.density+' 个目标 · '+(s.expert_valid?'专家 4 s':'缺少完整专家轨迹');
 $('branches').hidden=true;
 if(f.unscored){$('official').textContent='此原始帧无评测结果';$('why').textContent='—';$('pool').replaceChildren();$('debug').textContent='';return}
 const keys=['nc','dac','ddc','tlc','ep','ttc','lk','hc','ec','epdms'];
 const v1=['nc','dac','ddc','ep','ttc','comfort','pdms'];
 const lines=frames.map(({meta:m,row:r})=>'<b>'+esc(runLabel(m))+'</b> '+(r.reason?'<span class="bad">归零 '+esc(r.reason)+'</span>':'')+'　'+esc(r.epdms==null&&r.pdms==null?'无官方评分':r.violations===r.reason&&r.reason?'':r.violations||'无已知违规')+'　ADE '+fmt(r.ade)+' m').join('<br>');
 const metrics=(ks,old)=>table(['分项',...frames.map(d=>runLabel(d.meta))],ks.map(k=>tr([k.toUpperCase(),...frames.map(d=>{
  const v=d.row[old&&k!=='pdms'?'v1_'+k:k];return v===0?'<span class="bad">0</span>':fmt(v,4)
 })])));
 $('official').innerHTML='<h2>官方评分 <small>'+(r.stage?'阶段 '+r.stage+' · 逐输入':'逐帧')+'</small></h2>'+lines+
 (r.epdms==null?'':'<details open><summary>v2 · EPDMS</summary>'+metrics(keys,false)+'</details>')+
 (r.pdms==null?'':'<details '+(r.epdms==null?'open':'')+'><summary>v1.1 · PDMS '+fmt(r.pdms)+'</summary>'+metrics(v1,true)+'</details>')+
 (r.previous_token?'<button id="ecPrev">EC 对应前帧</button> '+esc(r.previous_token):'')+'<div id="events" class="muted"></div>';
 if(frames.every(f=>f.arrays.pre_aggregation?.length===19)){
  const values=keys.slice(0,8).map((k,j)=>tr([k.toUpperCase(),...frames.map(f=>fmt(f.arrays.pre_aggregation[j],4))]));
  $('official').insertAdjacentHTML('beforeend','<details><summary>v2 聚合前仿真分项</summary>'+table(['原始',...frames.map(f=>f.meta.run_id)],values)+'</details>');
 }
 if($('ecPrev'))$('ecPrev').onclick=()=>{pause();load(r.previous_token)};
 if(f.context.quality)$('case').insertAdjacentHTML('beforeend','<br>选轨预测 · '+Object.entries(f.context.quality).map(([k,v])=>esc(k)+' '+fmt(v)).join(' · '));
 if(r.stage)branches();
 eventControl();
 pool();
}
function eventControl(){
 const target=$('events'),f=current();
 if(!target||!f.row)return;
 target.innerHTML='<button>'+(f.row.stage?'检查道路':'检查道路与原日志接触')+'</button> · 几何抽样，非官方事件';
 target.querySelector('button').onclick=async()=>{
  target.textContent='检查中…';
  const data=await api('events',{run:f.meta.run_id,split:params.split,token:f.token});
  if(f!==current())return;
  f.geometryCheck=data;target.textContent='当前地图车身覆盖 / 原日志标注框相交，不含官方责任、TTC 或 IDM 修正。';
  for(const [name,rec] of Object.entries(data)){
   const row=document.createElement('div');
   row.textContent=layers[name]+' · '+rec.step/10+' s · 道路 '+rec.road_samples+' / 目标 '+rec.actor_samples+' 次　';
   for(const [k,label] of [['outside','越界'],['contact','接触']]){
    const event=rec[k];if(!event)continue;
    const b=document.createElement('button');b.textContent=label+' '+event.step/10+'s '+(event.actor?.category||'');
    b.title=JSON.stringify(event);b.onclick=()=>{pause();highlighted=event;$('time').value=event.step;draw()};row.append(b);
   }
   target.append(row)
  }
 }
}
function branches(){
 const r=frames[0].row,box=$('branches');box.hidden=false;
 const family=frames[0].family, names=frames.map(f=>f.meta.run_id);
 const metrics=[['第一阶段',null],['后继等权','equal_child'],['官方加权','weighted_child'],['链乘积','combined'],['双侧均值','group_score']];
 box.innerHTML='<h2>双阶段 · 组 '+r.group_id+' / '+r.side+'</h2>第一阶段 × 加权后继 = 链乘积<br>纵向 '+fmt(r.longitudinal_m,2)+' m　横向 '+fmt(r.lateral_m,2)+' m　航向 '+fmt(r.heading_rad)+' rad<br>'+
 frames.map(f=>esc(f.meta.run_id)+' · 全集 '+fmt(f.meta.summary.combined.EPDMS,6)+(f.row.fallback?' · <span class="bad">等权回退</span>':'')).join('<br>')+
 table(['成绩',...names],metrics.map(([label,k])=>tr([label,...frames.map(f=>fmt(k?f.row[k]:f.family[0].epdms))])))+
 '<button id="parent">返回父场景</button> <button id="paired">对应另一侧</button><div class="scroll">'+
 table(['后继 Δy',...names.flatMap(n=>[n+' 距离','权重','得分','违规'])],family.slice(1).map(c=>tr([fmt(c.lateral_m,2),...frames.flatMap(f=>{
 const t=f.family.find(x=>x.token===c.token);return [fmt(t.distance,2),fmt(t.weight,5),fmt(t.epdms),esc(t.violations||'·')]
 })],c.token===r.token?'mark':'')))+'</div>';
 $('parent').onclick=()=>{pause();load(r.parent)};$('paired').onclick=()=>{pause();load(r.paired_token)};
 box.querySelectorAll('.scroll tbody tr').forEach((el,i)=>{el.title=family[i+1].token;el.onclick=()=>{pause();load(family[i+1].token)}})
}
function pool(){
 const f=current(),a=f.arrays,r=f.row;
 $('debug').textContent=JSON.stringify({run:f.meta,scene:r,context:f.context,diagnostics:f.diagnostics},(k,v)=>k==='raw'&&typeof v==='string'?'[见完整调试 JSON]':v,2);
 if(!a?.candidates){$('why').textContent='仅保存原选轨 #'+r.selected+'，无完整候选';$('pool').replaceChildren();return}
 const n=a.candidates.length;
 chosen=chosen.filter(i=>Number.isInteger(i)&&i>=0&&i<n);
 const cols={score:'总分',road_pred:'R',col_pred:'C',hw_pred:'H',imitation:'I',jerk_norm:'P',ade:'ADE',pdms:'PDMS',nc:'NC',dac:'DAC',ep:'EP',ttc:'TTC',comfort:'Comfort',ddc:'DDC',road_M_hat:'道路余量',progress:'进度预测'};
 const fields={...a};
 if(f.meta.weights?.R!=null&&a.y?.[0]?.length===3)for(const [j,k] of ['R','C','H'].entries()){
  cols['label_'+k]='训练标签 '+k;fields['label_'+k]=a.y.map(v=>v[j])
 }
 if(!fields.ade&&f.context.expert_valid){
  fields.ade=a.candidates.map(p=>p.reduce((s,[x,y],i)=>s+Math.hypot(x-f.context.expert[i][0],y-f.context.expert[i][1]),0)/p.length)
 }
 for(const [k,v] of Object.entries(f.context.idm_candidates||{})){fields['idm_'+k]=v;cols['idm_'+k]='IDM '+k}
 for(const [k,v] of Object.entries(a)){
  if((k.startsWith('w_')||k==='residual'||k.startsWith('head_'))&&v.length===n)cols[k]=k==='residual'?'余项估计':k
 }
 for(const d of f.diagnostics.filter(d=>d.idx>=0))for(const [k,v] of Object.entries(d.fields)){
  const name='ext.'+d.method+'.'+k;cols[name]=name;(fields[name]??=[])[d.idx]=v;
 }
 if(f.meta.weights?.R!=null&&a.z_safe?.[0]?.length===3)for(const [j,k] of ['R','C','H'].entries()){
  cols['logit_'+k]=k+' logit';fields['logit_'+k]=a.z_safe.map(v=>v[j])
 }
 if(f.meta.weights?.I!=null&&a.z_im){cols.z_im='I logit';fields.z_im=a.z_im}
 const keys=Object.keys(cols).filter(k=>fields[k]);
 const ids=Array.from({length:n},(_,i)=>i),arr=fields[sortKey]||ids;
 ids.sort((i,j)=>(descending?-1:1)*((arr[i]??-Infinity)-(arr[j]??-Infinity)));
 const targets=chosen.filter(i=>i!==r.selected);
 const noIm=i=>a.score[i]-a.w_I[i];
 const flips=r.imitation_flip?ids.filter(i=>a.dac[i]===1&&a.road_pred[i]>r.road_pred&&
  a.score[i]<=a.score[r.selected]&&noIm(i)>noIm(r.selected)).sort((i,j)=>a.pdms[j]-a.pdms[i]):[];
 if(!targets.length&&r.oracle!=null&&r.oracle!==r.selected)targets.push(r.oracle);
 const delta=targets.map(i=>'#'+r.selected+' − #'+i+'　'+['score',...keys.filter(k=>k.startsWith('w_')||k==='residual')].filter(k=>a[k]).map(k=>{
  const v=a[k][r.selected]-a[k][i];return '<span class="'+(v>0?'good':'bad')+'">'+esc(cols[k])+' '+(v>0?'+':'')+fmt(v,4)+'</span>'
 }).join(' · ')).join('<br>');
 $('why').innerHTML='<b>选轨 #'+r.selected+'</b>　原始 #'+r.original_selected+' · '+n+' 条'+
 (r.stage?(f.context.idm_candidates?'<br>有逐候选 IDM 八分项':'<br>仅选轨有 IDM 官方分项'):r.safe_count==null?'<br>缺少全候选 v1 官方评分':'<br>安全 '+r.safe_count+' / '+n+'（NC、DAC、TTC 均为 1）<br>Oracle #'+r.oracle+' · v1 PDMS '+fmt(r.oracle_pdms)+'　差 '+fmt(r.oracle_gap))+
 (flips.length?'<br>扣除模仿项后，'+flips.length+' 条更高 R 且 DAC=1 的候选超过原选轨。<button id="flip">查看其中 PDMS 最高的 #'+flips[0]+'</button>':'')+
 (f.meta.score_precision==='float16'?'<br><span class="bad">FP16 · 保留原赢家，分差含舍入误差</span>':'')+
 (a.residual?'<div class="muted">余项为总分扣除已知项，包含控制惩罚与舍入误差</div>':'')+
 '<div class="mono">'+delta+'</div><small>正差支持选轨 · 点击行多选，再点取消</small>';
 if($('flip'))$('flip').onclick=()=>selectCandidate(flips[0],true);
 $('pool').innerHTML=table(['#',...keys.map(k=>cols[k]+(k===sortKey?(descending?' ↓':' ↑'):''))],ids.map(i=>tr([
  (r.selected===i?'●':r.oracle===i?'◇':'')+i,...keys.map(k=>fmt(fields[k][i],4))],chosen.includes(i)||r.selected===i?'mark':'')));
 $('pool').querySelectorAll('th').forEach((e,i)=>e.onclick=()=>{const k=keys[i-1]||'index';descending=k===sortKey?!descending:true;sortKey=k;pool()});
 $('pool').querySelectorAll('tbody tr').forEach((e,i)=>{e.onclick=()=>selectCandidate(ids[i]);if(ids[i]===chosen.at(-1)){
   const box=$('pool'),y=e.getBoundingClientRect().top-box.getBoundingClientRect().top;
   if(y<30||y+e.clientHeight>box.clientHeight)box.scrollTop+=y-box.clientHeight/2
  }})
}
function selectCandidate(i,single=false){
 if(!current()?.arrays?.candidates?.[i])return;
 chosen=single?[i]:chosen.includes(i)?chosen.filter(x=>x!==i):[...chosen,i];pool();sync();draw()
}
const canvas=$('bev'),g=canvas.getContext('2d');
let scale=1,cx=0,cy=0;
function line(points,color,width=.15,dash=[]){
 if(!points?.length)return;
 g.beginPath();for(const [x,y] of points)g.lineTo(x,y);g.strokeStyle=color;g.lineWidth=width;g.setLineDash(dash);g.stroke();g.setLineDash([])
}
function box(x,y,h,l,w,color){
 g.save();g.translate(x,y);g.rotate(h);g.fillStyle=color+'45';g.strokeStyle=color;g.lineWidth=.13;g.fillRect(-l/2,-w/2,l,w);g.strokeRect(-l/2,-w/2,l,w);
 line([[0,-w/3],[l*.35,0],[0,w/3]],color);g.restore()
}
function dot(p,c,r=.37){g.fillStyle=c;g.beginPath();g.arc(p[0],p[1],r,0,Math.PI*2);g.fill()}
function trajectory(points,color,width,dt,dash=[]){
 if(!points?.length)return;
 const path=dt===1?points:[[0,0,0],...points];
 line(path,color,width,dash);
 const k=+val('time')/dt,i=Math.floor(k),j=Math.min(i+1,path.length-1);
 if(!path[i])return;
 const p=path[i].map((x,d)=>x+(path[j][d]-x)*(k-i));
 dot(p,color,.42);
 if(+val('time')&&p.length>2)box(p[0]+1.461*Math.cos(p[2]),p[1]+1.461*Math.sin(p[2]),p[2],5.176,2.297,color)
}
const modelColors=['#005ed6','#bf7000','#8b388b'];
const modelName=f=>runLabel(f.meta)+(f.meta.epoch?' Ep'+f.meta.epoch:'');
const typeName=t=>({VEHICLE:'车辆',PEDESTRIAN:'行人',BICYCLE:'骑行者'}[t]||t);
function trafficPanel(){
 const f=current(),panel=$('traffic');
 panel.replaceChildren();
 if(!f?.row||val('mode')!=='plan')return;
 const data=f.traffic;
 const label=document.createElement('span');panel.append(label);
 label.textContent=modelName(f)+' · '+(f.row.stage?'IDM':'评测交通')+' · ';
 if(!data){
  label.textContent+=f.trafficError||'正在读取 41 个时刻 · 可先播放相机和轨迹，交通框待加载';
  if(f.trafficError){const b=document.createElement('button');b.textContent='重试';b.onclick=()=>{f.trafficError='';fetchTraffic(f)};panel.append(b)}
  return
 }
 label.textContent+=(data.diagnostic?'回放复算 NC ':'官方 NC ')+fmt(data.nc,1)+' · '+(data.events.length?'':'无新增接触');
 for(const event of data.events){
  const b=document.createElement('button');
  b.textContent=(event.fault?'责任碰撞':'接触')+' '+(event.step/10).toFixed(1)+' s · '+typeName(event.category)+' '+event.token;
  b.title=event.kind+' · 点击定位并高亮';
  if(event.fault)b.className='bad';
  b.onclick=()=>{
   pause();highlighted=null;$('time').value=event.step;
   for(const k of ['actors','tracked']){show[k]=true;$('layer-'+k).checked=true}
   const [x,y]=data.tracked[event.step];
   pan=[y*scale,x*scale-canvas.clientHeight*.3];draw()
  };
  panel.append(b)
 }
}
function loadComparisonTracks(){
 if(!show.others||!show.tracked||val('mode')!=='plan')return;
 for(const other of frames)if(other!==current()&&other.row&&!other.arrays.tracked&&!other.traffic)fetchTraffic(other)
}
async function fetchTraffic(f){
 if(!f?.row||val('mode')!=='plan'){if(f===current())trafficPanel();return}
 if(f.traffic||f.trafficPending){if(current()===f)trafficPanel();return}
 f.trafficPending=true;if(current()===f)trafficPanel();
 try{
  const t=await api('traffic',{run:f.meta.run_id,split:f.meta.split,token:f.token,snapshot:f.meta.id});
  if(t.token!==f.token||t.snapshot!==f.meta.id||t.steps.length!==41)throw Error('交通快照不一致');
  f.traffic=t
 }catch(e){f.trafficError='评测交通不可用 · '+e.message}
 finally{f.trafficPending=false;if(frames.includes(f)){if(f===current())trafficPanel();draw()}}
}
function polygon(points,color,stroke=.13){
 if(!points?.length)return;
 g.beginPath();for(const [x,y] of points)g.lineTo(x,y);
 g.closePath();g.fillStyle=color+'44';g.fill();g.lineWidth=stroke;g.strokeStyle=color;g.stroke()
}
function trafficBoxes(data,step){
 const shapes=data.steps[step],next=data.steps[Math.min(step+1,40)];
 const center=p=>p.reduce(([x,y],[u,v])=>[x+u/p.length,y+v/p.length],[0,0]);
 for(const [id,p] of Object.entries(shapes)){
  const hit=data.events.find(e=>e.token===id&&e.step===step);
  const color=hit?'#d30024':data.actors[id]==='PEDESTRIAN'?'#9b4163':'#566771';
  polygon(p,color,hit ? .48 : .13);
  const [x,y]=center(p);
  if(next[id]){
   const [u,v]=center(next[id]);
   line([[x,y],[x+10*(u-x),y+10*(v-y)]],color,.12)
  }
  if(hit){
   g.save();g.translate(x,y);g.transform(0,-1/scale,-1/scale,0,0,0);
   g.font='bold 13px monospace';g.fillStyle=color;g.fillRect(9,-35,g.measureText(id).width+12,21);
   g.fillStyle='white';g.fillText(id,15,-20);g.restore()
  }
 }
}

const background=document.createElement('canvas');
let backdropKey='',backdropMap=null;
function draw(){
 const w=canvas.clientWidth,h=canvas.clientHeight,dpr=devicePixelRatio||1;
 if(canvas.width!==Math.floor(w*dpr)||canvas.height!==Math.floor(h*dpr)){
  canvas.width=w*dpr;canvas.height=h*dpr
 }
 g.resetTransform();g.clearRect(0,0,canvas.width,canvas.height);
 if(!w||!h)return;
 const f=current();if(!f)return;
 const s=frames[0].sensors,a=f.arrays;
 scale=Math.min(w/60,h/64)*zoom;cx=w*.5+pan[0];cy=h*.8+pan[1];
 g.setTransform(0,-scale*dpr,-scale*dpr,0,cx*dpr,cy*dpr);g.lineJoin='round';
 const key=[w,h,dpr,scale,cx,cy,show.map,...s.pose].join('/');
 if(key===backdropKey&&backdropMap===mapData){
  g.save();g.resetTransform();g.drawImage(background,0,0);g.restore()
 }else{
  if(mapData&&show.map){
   g.save();g.rotate(-s.pose[2]);g.translate(mapData.origin[0]-s.pose[0],mapData.origin[1]-s.pose[1]);
   const layers=mapData.layers;
   for(const [k,color] of Object.entries({drivable_area:'#c4d2cf',lane:'#d9e1df',walkway:'#b6ceba',ped_crossing:'#e7d9aa'})){
    g.fillStyle=color;for(const rings of layers[k]){
     g.beginPath();for(const ring of rings){g.moveTo(...ring[0]);for(const p of ring)g.lineTo(...p);g.closePath()}g.fill('evenodd')
    }
   }
   for(const path of layers.lane_divider)line(path,'#829494',.11);
   for(const [x,y,h] of layers.direction){g.save();g.translate(x,y);g.rotate(h);line([[-.6,.3],[0,0],[-.6,-.3]],'#92a39d',.12);g.restore()}
   g.restore()
  }
  for(let i=-100;i<=100;i+=10){line([[i,-90],[i,90]],'#4a605625',.08);line([[-90,i],[90,i]],'#4a605625',.08)}
  background.width=canvas.width;background.height=canvas.height;
  background.getContext('2d').drawImage(canvas,0,0);
  backdropKey=key;backdropMap=mapData
 }
 if(heat&&(heat.kind||show.x||show.y)){
  const [l,r,b,t]=heat.extent;
  for(let i=0;i<16384;i++){
   const alpha=.85*Math.min(1,(heat.kind?heat.values[i]:Math.max(show.x?heat.values[i]:0,show.y?heat.values[i+16384]:0))/heat.vmax);
   if(alpha<.01)continue;g.fillStyle='rgba(48,32,168,'+alpha+')';g.fillRect(l+i%128*(r-l)/128,b+(i>>7)*(t-b)/128,(r-l)/128,(t-b)/128)
  }
 }
 const step=+val('time'),traffic=val('mode')==='plan'?f.traffic:null;
 if(show.actors&&traffic)trafficBoxes(traffic,step);
 else if(show.actors&&(!step||val('mode')!=='plan'))for(const obj of s.actors){
  const [x,y]=obj.xy;box(x,y,obj.yaw,obj.size[1],obj.size[0],/pedestrian/.test(obj.category)?'#9b4163':'#566771');
  if(obj.vel){const [u,v]=obj.vel;line([[x,y],[x+u,y+v]],'#566771',.14);dot([x+u,y+v],'#566771',.17)}
 }
 if(show.branch&&f.family?.length){
  g.save();g.rotate(-s.pose[2]);g.translate(-s.pose[0],-s.pose[1]);
  for(const r of f.family){
   if(r.stage===1)dot([r.endpoint_x,r.endpoint_y],modelColors[focus],.5);
   else dot([r.start_point_x,r.start_point_y],'#c3810099',.21+.44*Math.sqrt(r.weight))
  }
  if(show.others)frames.forEach((o,i)=>{if(o!==f)dot([o.family[0].endpoint_x,o.family[0].endpoint_y],modelColors[i],.48)});
  g.restore()
 }
 if(show.all&&a?.candidates){
  const k=val('color'),values=a[k]||[],lo=Math.min(...values),hi=Math.max(...values);
  a.candidates.forEach((p,i)=>{
   const color=k==='failure'?(a.dac?.[i]===0?'#cf484b':a.nc?.[i]<1?'#cc8200':a.ttc?.[i]<1?'#9356af':a.dac?'#20847a':'#73838f'):
    values.length?'hsl('+(10+160*(values[i]-lo)/(hi-lo||1))+' 75% 38%)':'#73838f';
   g.globalAlpha=.55;line([[0,0],...p],color,.13);g.globalAlpha=1
  })
 }
 if(show.expert)trajectory(s.expert,colors.expert,.35,5);
 const overlays=[];
 frames.forEach((o,i)=>{
  if(!o.row||(!show.others&&i!==focus))return;
  const data=o.arrays,r=o.row,c=modelColors[i],labels=[];
  const path=(idx,points,width,dash)=>{
   const full=data.traj_40?.[idx];
   trajectory(full?[[0,0,0],...full]:points,c,width,full?1:5,dash)
  };
  if(show.previous){
   if(data.previous)line(data.previous,c,.23,[1.6,.45,.24,.45]);
   labels.push(data.previous?'┅ 上帧':'无上帧')
  }
  if(show.prediction){
   path(r.selected,data.prediction,.32,[]);
   labels.push('━ 选轨 #'+r.selected)
  }
  if(show.tracked){
   const tracked=data.tracked||o.traffic?.tracked;
   trajectory(tracked,c,.53,1,[1.05,.55]);
   if(i===focus&&traffic)polygon(traffic.ego[step],c,.25);
   labels.push(tracked?'╍ 跟踪':o.trafficPending?'跟踪读取中':'缺跟踪')
  }
  if(show.oracle){
   const best=r.oracle==null?null:data.candidates?.[r.oracle];
   if(best)path(r.oracle,best,.45,[.22,.52]);
   labels.push(best?'┈ Oracle #'+r.oracle:'缺 Oracle 评分')
  }
  if(labels.length)overlays.push([c,modelName(o)+'　'+labels.join('　')])
 });
 chosen.forEach((i,j)=>trajectory(a?.candidates?.[i],['#df1677','#00a8b4','#753d0c'][j%3],.3,5));
 if(highlighted&&highlighted.step===+val('time')){
  dot(highlighted.pose,'#cf0f20',.72);
  const a=highlighted.actor;if(a)box(...a.xy,a.yaw,a.size[1],a.size[0],'#ee1522')
 }
 box(1.461,0,0,5.176,2.297,'#122b37');dot([0,0],'#112938',.18);
 const legends=[],legend=(c,label)=>legends.push('<span style="color:'+c+'">━ '+esc(label)+'</span>');
 if(show.expert&&s.expert_valid)legend(colors.expert,'专家');
 for(const [color,label] of overlays)legend(color,label);
 if(f.row){
  chosen.forEach((idx,j)=>legend(['#df1677','#00a8b4','#753d0c'][j%3],f.meta.run_id+' #'+idx))
 }
 const markup=legends.join('<br>')+
 '<br>网格 10 m · '+(zoom*100).toFixed()+'%'+(show.map&&!mapData?' · 地图加载中':'')+(show.all?'<br>'+(val('color')==='failure'?esc(f.meta?.run_id)+' 候选 · 红 DAC · 橙 NC · 紫 TTC · 灰缺失':esc(f.meta?.run_id)+' 候选 · 低 橙 → 高 绿 · 灰缺失'):'')+
 (chosen.length?'<br>已选 #'+chosen.join(' #'):'');
 if($('legend').innerHTML!==markup)$('legend').innerHTML=markup;
 updateCameras();
 $('future').textContent=(val('time')/10).toFixed(1)+' s'
}
let drag;
canvas.onpointerdown=e=>{drag=[e.offsetX,e.offsetY,...pan];canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(drag){pan=[drag[2]+e.offsetX-drag[0],drag[3]+e.offsetY-drag[1]];draw()}};
canvas.onpointerup=e=>{
 if(!drag)return;
 const moved=Math.hypot(e.offsetX-drag[0],e.offsetY-drag[1]);drag=null;
 if(moved>4||!current()?.arrays?.candidates)return;
 const x=(cy-e.offsetY)/scale,y=(cx-e.offsetX)/scale;let best=9/scale,winner;
 current().arrays.candidates.forEach((p,i)=>{
  let u=0,v=0;for(const [a,b] of p){
   const dx=a-u,dy=b-v,t=Math.min(1,Math.max(0,((x-u)*dx+(y-v)*dy)/(dx*dx+dy*dy||1)));
   const d=Math.hypot(x-u-t*dx,y-v-t*dy);if(d<best){best=d;winner=i}u=a;v=b
  }
 });
 if(winner!=null)selectCandidate(winner)
};
canvas.onpointercancel=()=>drag=null;
canvas.onwheel=e=>{e.preventDefault();const next=Math.max(.3,Math.min(15,zoom*Math.exp(-e.deltaY*.0015)));pan[0]+=(e.offsetX-cx)*(1-next/zoom);pan[1]+=(e.offsetY-cy)*(1-next/zoom);zoom=next;draw()};
$('fit').onclick=()=>{pan=[0,0];zoom=1;draw()};
new ResizeObserver(draw).observe(canvas);
let playbackGeneration=0;
function pause(){playbackGeneration++;clearTimeout(timer);timer=0;$('play').textContent='▶'}
async function moveHit(d,auto=false){
 if(!auto)pause();
 const index=result.rows.findIndex(r=>r.token===anchor);
 const target=index<0?0:index+d;
 if(result.rows[target])return load(result.rows[target].token);
 const pos=result.offset+target;
 if(pos<0||pos>=result.total){pause();return}
 await search(Math.floor(pos/pageSize)*pageSize,'',true);
 if(target<0)await load(result.rows.at(-1).token);
 if(auto)timer=-1
}
async function moveRaw(d,auto=false){
 if(!auto)pause();
 const s=frames[0]?.sensors,t=d>0?s?.raw_next:s?.raw_prev;
 if(!t){pause();return}
 await load(anchor,t===anchor?'':t);
 if(frames.length){
 const gap=(frames[0].sensors.time_us-s.time_us)/1e6;
 $('clock').textContent+=' · Δ '+gap.toFixed(3)+' s';
 if(Math.abs(gap)>1){pause();status('原始帧间隔 '+gap.toFixed(3)+' s，播放已暂停')}
 }
}
let playbackStart=0,playbackStep=0;
async function tick(){
 const mode=val('mode'),begin=performance.now(),generation=playbackGeneration;
 if(!frames.length){pause();return}
 if(mode==='plan'){
  if(+val('time')>=40){pause();return}
  const due=playbackStep+Math.floor((begin-playbackStart)*+val('rate')/100);
  // A throttled tab may miss timer callbacks. Still stop on each contact sample.
  const now=+val('time'),events=current()?.traffic?.events||[];
  const step=Math.min(40,Math.max(now+1,due),...events.filter(e=>e.step>now).map(e=>e.step));
  const id=seq,frame=cameraAt(frames[0].sensors,step);
  if(frame)await prepare(cameraArgs(args(),frame.token,frames[0].sensors)).catch(()=>null);
  if(generation!==playbackGeneration||id!==seq||!timer||mode!==val('mode'))return;
  $('time').value=step;draw();
  if(step===40){pause();return}
 }else if(!loading){
  if(mode==='hits')await moveHit(1,true);else await moveRaw(1,true)
 }
 if(timer)timer=setTimeout(tick,Math.max(5,({plan:100,log:500,hits:1700}[mode])/+val('rate')-(performance.now()-begin)))
}
$('play').onclick=()=>{
 if(timer){pause();return}
 if(val('mode')==='plan'&&!current()?.row){
  status('原帧未评测，请切换传感器模式');return
 }
 if(val('mode')==='log'&&frames[0]?.sensors.scene_id){status('合成输入之间没有连续时间轴');return}
 if(+val('time')===40){$('time').value=0;draw()}
 playbackStart=performance.now();playbackStep=+val('time');
 $('play').textContent='Ⅱ';timer=-1;tick()
};
$('rate').onchange=()=>{playbackStart=performance.now();playbackStep=+val('time')};
$('mode').onchange=()=>{pause();$('time').value=0;fetchTraffic(current());loadComparisonTracks();if(frames.length)warmWindow(seq,frames[0].sensors,[params.run,params.compare,params.third].filter(Boolean));draw()};$('time').oninput=()=>{pause();draw()};$('color').onchange=draw;
$('back').onclick=()=>moveHit(-1);$('forward').onclick=()=>moveHit(1);
$('next').onclick=()=>moveRaw(1);$('prev').onclick=()=>moveRaw(-1);
$('home').onclick=()=>{pause();load(anchor)};
$('pageprev').onclick=()=>search(result.offset-pageSize,'',true);$('pagenext').onclick=()=>search(result.offset+pageSize,'',true);
$('inspect').onchange=()=>{
 pause();focus=+val('inspect');fetchTraffic(current());chosen=[];heat=highlighted=null;heatChoices();eventControl();if(!current()?.row)return;pool();draw();sync();if(show.x||show.y)getHeat(seq)
};
$('search').onclick=()=>search();
for(const id of ['compare','third'])$(id).onchange=()=>{
 const other=id==='compare'?'third':'compare';
 if(val(id)&&val(id)===val(other))$(other).value='';
 const active=current()?.meta?.run_id;
 const names=['run','compare','third'].map(val).filter(Boolean);
 if(!names.includes(active))chosen=[];
 focus=Math.max(0,names.indexOf(active));
 const clause=val('where');
 if((!val('compare')&&/\bb\./i.test(clause))||(!val('third')&&/\bc\./i.test(clause))){
  $('where').value='';$('preset').value='';status('已清除依赖被移除模型的条件')
 }
 if(!val('compare')&&val('order')==='trajectory_delta')$('order').value='';
 search(0,anchor,false,raw,+val('time'))
};
$('split').onchange=()=>{refreshModels();$('reset').click()};
$('run').onchange=()=>{refreshModels(val('run'),val('compare'),val('third'));search()};
$('preset').onchange=()=>{
 let sql=val('preset');
 const r=runs.find(r=>r.run_id===val('run')&&r.split===val('split'));
 if(r.stats.avg_epdms==null&&r.stats.avg_pdms!=null)sql=sql.replaceAll('epdms','pdms').replace(/([abc])\.(nc|dac|ddc|ep|ttc)\b/g,'$1.v1_$2').replace(' AND a.tlc=1','');
 $('where').value=sql
};
$('reset').onclick=()=>{for(const k of ['preset','where','order','collection','top','seed','stage','compare','third'])$(k).value='';$('dedupe').checked=false;search()};
$('collection').onchange=()=>{$('where').value='';$('order').value='';$('seed').value='';$('top').value='';$('dedupe').checked=false;$('stage').value='';search()};
$('copy').onclick=async()=>{pause();await navigator.clipboard.writeText(JSON.stringify({url:location.href,frames,mapData,show,chosen,focus,step:+val('time'),zoom,pan,heat},null,2));status('已复制当前案例')};
$('save').onclick=async()=>{
 const name=prompt('保存全部命中为命名集合，同名会更新');if(!name)return;
 const out=await api('save',{...params,save:name},true);
 sets=(await api('runs')).collections;refreshModels(params.run,params.compare,params.third);status('已保存 '+out.saved+' 帧')
};
$('export').onclick=()=>{
 if(!result?.total)return;
 const a=document.createElement('a');a.href=url('export',params);a.download=params.run+'-'+params.split+'.csv';a.click()
};
$('noteSave').onclick=async()=>{
 if(!frames[0]?.row)return;
 await api('note',{run:params.run,split:params.split,token:frames[0].token,tag:val('tag'),note:val('note')},true);pending.clear();status('已保存')
};
$('star').onclick=()=>{$('tag').value=val('tag').includes('★')?val('tag').replace('★',''):'★'+val('tag');$('noteSave').click()};
$('zoom').onclick=()=>$('zoom').close();
document.onkeydown=e=>{
 if(e.target.matches('input,select,textarea')){if(e.key==='Enter'&&e.target.id==='where'&&!e.shiftKey){e.preventDefault();search()}return}
 if($('zoom').open||!frames.length)return;
 const i=chosen.at(-1)??current().row?.selected??0;
 const keys={ArrowRight:()=>moveHit(1),ArrowLeft:()=>moveHit(-1),ArrowUp:()=>selectCandidate(i-1,true),ArrowDown:()=>selectCandidate(i+1,true),
 '[':()=>moveRaw(-1),']':()=>moveRaw(1),' ':()=>$('play').click(),x:()=>{
  if(!params.compare)return;
  refreshModels(params.compare,params.run,params.third);$('where').value='';$('collection').value='';search(0,anchor,false,raw,+val('time'))
 }};
 if(keys[e.key]){e.preventDefault();keys[e.key]()}
};
async function init(){
 for(const [k,name] of Object.entries(layers)){
  const el=document.createElement('label'),check=document.createElement('input');check.type='checkbox';check.checked=show[k];check.id='layer-'+k;
  check.onchange=()=>{
   show[k]=check.checked;if(k==='tracked'||k==='others')loadComparisonTracks();localStorage.setItem('replay.layers',JSON.stringify(show));draw();
   if(frames.length&&show[k]&&k==='map'&&!mapData)getMap(seq);
   if(show[k]&&['x','y'].includes(k)){$('attrib').value='';heat=null;draw();if(!current()?.context.attribution)status('该帧无匹配的生成坐标归因');else getHeat(seq)}
  };el.append(check,name);$('layers').append(el)
 }
 const catalog=await api('runs');runs=catalog.runs;sets=catalog.collections;
 if(!runs.length){status('无已注册结果，请用 research.sh index 导入');return}
 const last=JSON.parse(localStorage.getItem('replay.run')||'{}'),get=k=>input.get(k)??(input.has('run')?'':last[k]);
 options('split',[...new Set(runs.map(r=>r.split))].map(s=>[s,'NAVSIM · '+s]),get('split')||'navtest');
 refreshModels(get('run')||'v4',get('compare'),get('third'));
 options('preset',presets.map(([a,b])=>[b,a]));
 options('order',[['','日志时间'],['a.epdms asc','低 EPDMS'],['a.pdms asc','低 PDMS'],['a.oracle_gap','Oracle 差距'],['a.road_pred','道路置信度'],['a.speed','速度'],['a.curvature','曲率'],['a.density','目标数'],['trajectory_delta','两版轨迹差'],['a.weight','后继权重']],input.get('order'));
 if(input.get('order')&&!val('order'))$('order').add(new Option(input.get('order'),input.get('order'),true,true));
 for(const k of ['where','top','seed','stage','collection'])if(input.has(k))$(k).value=input.get(k);
 $('dedupe').checked=['1','True'].includes(input.get('dedupe'));focus=Math.max(0,parseInt(input.get('inspect'))||0);
 chosen=(input.get('candidates')||'').split(',').filter(Boolean).map(Number);
 await search(0,input.get('token')||'',false,input.get('context')||'')
}
init();
