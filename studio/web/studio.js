'use strict';
const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const db = window.CASEBOOK;
if (!db) {
  $('loading').textContent = 'Missing case data. Keep all the files in the web folder together and reload.';
  throw Error('Missing cases.js');
}
const icons = {
  focus:'M8 3H4v4m12-4h4v4M4 17v4h4m12-4v4h-4M8 12a4 4 0 1 0 8 0a4 4 0 1 0-8 0',
  chart:'M3 4v16h18M8 15v-3m5 3V5m5 10V8',
  layers:'m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5',
  expand:'M9 4H4v5m11-5h5v5m0 6v5h-5M4 15v5h5',
  upload:'M12 16V3m-5 5 5-5 5 5M4 14v6h16v-6',
  prev:'m15 6-6 6 6 6',next:'m9 6 6 6-6 6',
  slide:'M8 8l-4 4 4 4m8-8 4 4-4 4',
  eye:'M2 12Q12-3 22 12Q12 27 2 12ZM9 12a3 3 0 1 0 6 0a3 3 0 1 0-6 0',
  zoom:'M3 10a7 7 0 1 0 14 0a7 7 0 1 0-14 0m12 5 6 6M7 10h6m-3-3v6',
  photo:'M3 4h18v16H3zM3 16l5-5 5 5 3-3 5 5M16 8a1 1 0 1 0 2 0a1 1 0 1 0-2 0',
  split:'M3 4h18v16H3zM12 2v20M6 8v8m3-8v8',
  heat:'M4 11c-1-5 4-9 9-8 8 1 12 14 3 17-6 2-12-2-12-9Zm5 0a4 4 0 1 0 8 0a4 4 0 1 0-8 0',
  info:'M3 12a9 9 0 1 0 18 0a9 9 0 1 0-18 0M12 11v5m0-9v.4',
  tune:'M3 7h4m4 0h10M3 17h10m4 0h4M7 7a2 2 0 1 0 4 0a2 2 0 1 0-4 0m6 10a2 2 0 1 0 4 0a2 2 0 1 0-4 0',
  close:'m6 6 12 12M6 18 18 6',edit:'M4 20l1-5L17 3l4 4L9 19zM14 6l4 4',
  shield:'M12 2l8 4v6q0 6-8 10-8-4-8-10V6zM8 12l3 3 5-6'
};
for (const node of all('[data-icon]')) node.insertAdjacentHTML('afterbegin',
  '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8"><path d="'+icons[node.dataset.icon]+'"/></svg>');

const codes = Object.keys(db.classes), rates = [0,10,30,50];
const current = () => index === -1 ? upload : db.cases[index];
const pct = p => p > 0 && p < .0005 ? '<0.1%' : (100*p).toFixed(1)+'%';
const press = (el,yes) => el.setAttribute('aria-pressed',String(yes));
const params = new URLSearchParams(location.hash.split('?')[1]);
const allowed = (v, arr) => arr.includes(v) ? v : arr[0];
let index = allowed(Number(params.get('case'))-1,db.cases.map((_,i)=>i));
let rate = allowed(Number(params.get('mask')),rates);
let mode = allowed(params.get('view'),['split','original','heat']);
let page = allowed(location.hash.slice(1).split('?')[0],['explorer','results','method']);
let ref=false,reveal=false,upload=null,live=false,stage=0;
const filters=['split','metric','subset'];
for(const id of filters){
  if([...$(id).options].some(o=>o.value===params.get(id))) $(id).value=params.get(id);
  $(id).onchange=()=>{drawStudy();save()};
}
function save(){
  const state = new URLSearchParams();
  if(index>=0){
    state.set('case',index+1);
    state.set('mask',rate);
    state.set('view',mode);
  }
  if(page==='results') for(const f of filters) state.set(f,$(f).value);
  history.replaceState(null,'','#'+page+'?'+state);
}
function navigate(to){
  page=to;
  for(const id of ['explorer','method','results']) $(id).hidden=id!==page;
  all('nav a').forEach(a=>a.hash==='#'+page ? a.setAttribute('aria-current','page') : a.removeAttribute('aria-current'));
  if(page==='results') drawStudy();
  if(page==='explorer') draw();
  window.scrollTo(0,0);
  save();
}
all('header a').forEach(a=>a.onclick=e=>{e.preventDefault();navigate(a.hash.slice(1))});
function note(title,text){
  $('noteTitle').textContent=title;
  $('noteBody').replaceChildren();
  for(const line of text){const p=document.createElement('p');p.textContent=line;$('noteBody').append(p)}
  $('note').showModal();
}
all('[data-close]').forEach(b=>b.onclick=()=>b.closest('dialog').close());
for(const d of all('dialog')) d.addEventListener('click',e=>{
  if(e.target===d && (e.offsetX<0||e.offsetY<0||e.offsetX>d.clientWidth||e.offsetY>d.clientHeight))d.close();
});
$('aboutMap').onclick=()=>note('Reading Grad-CAM++',[
  'Drag the handle to compare the original 224 × 224 model input with the overlay. Warmer colours indicate regions that support the top MAMG class in this view.',
  'The target class can change with masking. The colours are relative within one image. They do not mark a lesion boundary or establish a diagnosis.']);
$('aboutMal').onclick=()=>note('Malignant class sum',['This adds the model scores for BCC, MEL and SCC. It is not a calibrated risk estimate. The six-way prediction uses the largest single score.']);
$('aboutGate').onclick=()=>note('Gate value',['The learned multiplier scales the attention update added to the image features. It is not a confidence score. It may increase when answers are removed.','Choose Gate off to force zero in the same network. Only the original image is shown in this mode.']);
$('fields').onclick=()=>{
  const c=current(), hidden=c.levels[rate].hidden;
  const fields=hidden.map(key=>db.fields.find(f=>f.key===key).label);
  note('Questionnaire masking',[
    c.recorded+' fields recorded before masking. '+(21-c.recorded)+' already unavailable.',
    fields.length?'Hidden in this view: '+fields.join(', ')+'.':'No additional fields are hidden.',
    'The requested percentage applies to observed fields, rounded half up. The choices use mask seed 0. The bars here count fields and do not identify individual answers.',
    ref?'With the gate off, these answers cannot change the prediction.':'Change the percentage to see how the prediction responds.'
  ]);
};
$('enlarge').onclick=()=>{$('large').append($('viewer'));$('inspect').showModal();$('wipe').focus()};
$('inspect').onclose=()=>{document.querySelector('.photos').append($('viewer'));$('enlarge').focus()};
$('full').onclick=async()=>{
  try{if(document.fullscreenElement) await document.exitFullscreen();else await document.documentElement.requestFullscreen()}
  catch{note('Full screen',['Use your browser’s full-screen command to enlarge this view.'])}
};
document.addEventListener('fullscreenchange',()=>press($('full'),!!document.fullscreenElement));
function choose(i){
  index=(i+db.cases.length)%db.cases.length;
  reveal=false;rate=0;ref=false;
  draw();
}
$('film').innerHTML=db.cases.map((c,i)=>'<button type="button" aria-label="Show case '+(i+1)+'"><img alt="" src="'+c.photo+'"></button>').join('');
all('#film button').forEach((b,i)=>b.onclick=()=>choose(i));
$('next').onclick=()=>choose(index+1);
$('prev').onclick=()=>choose(index-1);
document.addEventListener('keydown',e=>{
  if(page!=='explorer'||index<0||document.querySelector('dialog[open]')||e.target.matches('input,select,textarea')||e.ctrlKey||e.metaKey||e.altKey)return;
  if(e.key==='ArrowRight') choose(index+1);
  if(e.key==='ArrowLeft') choose(index-1);
});
$('truth').onclick=()=>{reveal=!reveal;draw()};
$('rates').innerHTML=rates.map(r=>'<button type="button">'+r+'%</button>').join('');
all('#rates button').forEach((b,i)=>b.onclick=()=>{rate=rates[i];draw()});
all('[data-ref]').forEach(b=>b.onclick=()=>{ref=b.dataset.ref==='1';draw()});
all('[data-mode]').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;if(mode==='split')$('wipe').value=52;draw()});
$('wipe').oninput=()=>{
  const v=Number($('wipe').value);
  $('viewer').style.setProperty('--cut',v+'%');
  const tags=all('.imgLabels span');
  tags[0].style.visibility=v<25&&mode==='split'&&!ref?'hidden':'visible';
  tags[1].style.visibility=v>70&&mode==='split'&&!ref?'hidden':'visible';
};
$('bars').innerHTML=codes.map(()=>'<div class="bar"><span></span><div class="track"><i></i></div><b></b></div>').join('');
function draw(){
  const c=current(), data=c.levels[rate], scores=ref?c.reference:data.scores;
  const ranked=codes.slice().sort((a,b)=>scores[b]-scores[a]), winner=ranked[0];
  const sample=index!==-1;
  $('caseTitle').textContent=sample?'Case '+String(index+1).padStart(2,'0'):'Your analysis';
  $('source').textContent=sample?'Validation replay':'Live inference';
  $('edit').hidden=!upload;$('clear').hidden=!upload;
  $('truth').hidden=$('paging').hidden=!sample;
  $('truth').lastChild.textContent=reveal?'Hide label':'Reveal label';
  press($('truth'),reveal);
  if($('original').getAttribute('src')!==c.photo)$('original').src=c.photo;
  if($('overlay').getAttribute('src')!==data.map)$('overlay').src=data.map;
  $('viewer').dataset.view=ref?'original':mode;
  $('wipe').oninput();
  all('#film button').forEach((b,i)=>press(b,i===index));
  all('[data-mode]').forEach(b=>{b.disabled=ref&&b.dataset.mode!=='original';press(b,b.dataset.mode===$('viewer').dataset.view)});
  all('[data-ref]').forEach(b=>press(b,(b.dataset.ref==='1')===ref));
  $('winner').textContent=db.classes[winner];
  $('score').textContent=pct(scores[winner]);
  $('compareLabel').textContent=sample&&reveal?'Recorded label: '+db.classes[c.truth]+(winner===c.truth?' (match)':' (mismatch)'):
    ref?'Image path only. The gate is forced to zero.':'Top class out of six / '+db.run.split('_')[0]+' model, seed 3';
  const rows=all('.bar');
  const previous=new Map(rows.map(row=>[row.dataset.code,row.getBoundingClientRect().top]));
  const canMove=previous.has(ranked[0])&&!matchMedia('(prefers-reduced-motion: reduce)').matches;
  ranked.forEach((code,i)=>{
    const row=rows.find(el=>el.dataset.code===code)||rows[i];
    row.dataset.code=code;
    $('bars').append(row);

    row.querySelector('span').textContent=db.classes[code];
    row.querySelector('i').style.transform='scaleX('+scores[code]+')';
    row.querySelector('b').textContent=pct(scores[code]);
    row.title=code+' '+(100*scores[code]).toFixed(4)+'%';
  });
  if(canMove){
    for(const row of rows){
      row.getAnimations().forEach(animation=>animation.cancel());
      const delta=previous.get(row.dataset.code)-row.getBoundingClientRect().top;
      if(delta)row.animate([{transform:'translateY('+delta+'px)'},{transform:'translateY(0)'}],{duration:300,easing:'cubic-bezier(.22,.75,.28,1)'});
    }
  }
  $('mal').textContent=pct(db.malignant.reduce((a,k)=>a+scores[k],0));
  $('gate').textContent=ref?'0.000':data.gate.toFixed(3);
  all('#rates button').forEach((b,i)=>{press(b,rates[i]===rate);b.disabled=c.recorded===0&&i>0});
  const n=c.recorded-data.hidden.length;
  $('bits').innerHTML=Array.from({length:21},(_,i)=>'<i class="'+(i<n?'visible':'')+'"></i>').join('');
  $('count').textContent=n+' of 21 answers visible';
  save();
}
const models=[['gated','MAMG'],['late','Late fusion'],['impute','Imputation'],['image','Image only']];
function drawStudy(){
  const split=$('split').value, subset=$('subset').value, metric=$('metric').value;
  const pop=subset==='all'?(split==='val'?364:345):(split==='val'?228:243);
  $('size').textContent=pop+' '+(split==='val'?'validation':'test')+' images';
  const points=models.map(([id])=>rates.map(r=>db.metrics.find(v=>v[0]===split&&v[1]===id&&v[2]===subset&&v[3]===metric&&v[4]===r)[5]));
  const low=Math.floor(Math.min(...points.flat())*10)/10, high=Math.ceil(Math.max(...points.flat())*10)/10;
  const x=r=>54+9*r,y=v=>24+(high-v)/(high-low)*240;
  let svg='<svg viewBox="0 0 530 335" role="img" aria-label="Mean scores by share of answers hidden. Model values at the endpoints are given in the table.">';
  for(let i=0;i<=4;i++){
    const v=low+i*(high-low)/4;
    svg+='<text x="1" y="'+(y(v)+5)+'">'+v.toFixed(3)+'</text><line x1="54" x2="504" y1="'+y(v)+'" y2="'+y(v)+'"/>';
  }
  for(const r of rates)svg+='<text text-anchor="middle" x="'+x(r)+'" y="294">'+r+'%</text>';
  svg+='<text x="275" y="329" text-anchor="middle">Recorded answers hidden</text>';
  $('values').replaceChildren();
  models.forEach(([id,label],i)=>{
    const v=points[i], drop=v[0]-v[3];
    const coords=v.map((p,k)=>x(rates[k])+','+y(p)).join(' ');
    svg+='<g class="series'+i+'"><polyline points="'+coords+'" stroke="currentColor" stroke-dasharray="'+['none','9 3','3 4','2 6'][i]+'"/>';
    v.forEach((p,k)=>svg+='<circle fill="currentColor" cx="'+x(rates[k])+'" cy="'+y(p)+'" r="5"><title>'+label+' at '+rates[k]+'% = '+p.toFixed(4)+'</title></circle>');
    svg+='</g>';
    $('values').insertAdjacentHTML('beforeend','<tr><th class="series'+i+'">'+label+'</th><td>'+v[0].toFixed(3)+'</td><td>'+v[3].toFixed(3)+'</td><td>'+drop.toFixed(3)+'</td></tr>');
  });
  $('plot').innerHTML=svg+'</svg>';
  const best=k=>models[points.map(v=>v[k]).indexOf(Math.max(...points.map(v=>v[k])))][1];
  $('finding').textContent=best(0)+' has the highest mean at 0% masking. '+best(3)+' leads at 50%. Drop is the starting score minus the final score.';
  $('context').textContent=metric==='macro_f1'?'MAMG loses the least mean macro-F1 among the fusion models. The paired comparisons do not establish a consistent advantage across training seeds.':
    metric==='balanced_accuracy'?'Balanced accuracy gives equal weight to the recall of each represented class.':'Malignant sensitivity counts BCC, MEL and SCC predictions as hits for any of those true classes. It does not measure false alarms.';
}
const stages=[
 ['Image encoder','EfficientNet-B0 turns a 224 × 224 RGB crop into a 7 × 7 feature grid. A 1 × 1 projection gives each of 49 positions 256 features. Averaging over positions gives the direct image vector.'],
 ['Questionnaire','The model joins 18 categorical embeddings, three numeric values and three missing flags into 150 features. Three linear layers produce a 256-feature query.'],
 ['Cross-attention','Four attention heads use the form as a query and the image tokens as keys and values. They produce a 256-feature update.'],
 ['Gate and residual','A sigmoid maps the form embedding and missing fraction to a multiplier. The fused vector equals the image average plus that multiplier times the update.'],
 ['Six class scores','A linear layer produces six logits. Softmax converts them into scores summing to one. The largest score wins. The scores have not been clinically calibrated.']
];
$('pipeline').innerHTML=stages.map(([name],i)=>'<button type="button">'+(i+1)+'. '+name+'</button>').join('');
all('#pipeline button').forEach((b,i)=>b.onclick=()=>{
  stage=i; all('#pipeline button').forEach((n,j)=>press(n,j===stage)); $('stageText').textContent=stages[i][1];
});
document.querySelector('#pipeline button').click();

const groups=[
 ['Lesion and symptoms','region diameter_1 diameter_2 itch grew hurt changed bleed elevation'],
 ['Patient and history','age gender fitspatrick skin_cancer_history cancer_history'],
 ['Background and environment','smoke drink pesticide background_father background_mother has_piped_water has_sewage_system']
];
for(const [group,keys] of groups){
  const section=document.createElement('details');
  section.open=!$('questions').children.length;
  section.innerHTML='<summary>'+group+'</summary><div class="fields"></div>';
  for(const key of keys.split(' ')){
    const f=db.fields.find(field=>field.key===key);
    const label=document.createElement('label');
    label.textContent=f.label;
    const control=document.createElement(f.choices?'select':'input');
    control.name=key;
    if(f.choices){
      control.add(new Option('Not recorded',''));
      for(const [value,name] of f.choices) control.add(new Option(name,value));
    } else {
      Object.assign(control,{type:'number',min:'0',max:'1000000',step:'any',placeholder:'Not recorded',inputMode:'decimal'});
    }
    control.oninvalid=()=>section.open=true;
    label.append(control);section.querySelector('.fields').append(label);
  }
  $('questions').append(section);
}
let objectUrl,requestId,timer,awaiting,lastSubmission;
if(location.protocol==='file:') $('new').lastChild.textContent='Connect model';
const stream=window.parent!==window && location.pathname.includes('/component/');
const post=(type,values)=>parent.postMessage({isStreamlitMessage:true,type:'streamlit:'+type,...values},location.origin);
if(stream){
  // The component can be much taller than the visible Streamlit page, especially on phones.
  // Keep dialogs inside the visible part of the frame below the host toolbar.
  if(window.frameElement){
    const fitDialogs=()=>{
      const {top,bottom}=window.frameElement.getBoundingClientRect();
      const start=Math.max(0,60-top);
      const end=Math.max(0,bottom-parent.innerHeight);
      const style=document.documentElement.style;
      style.setProperty('--dialog-start',start+'px');
      style.setProperty('--dialog-end',end+'px');
      style.setProperty('--dialog-height',Math.max(180,innerHeight-start-end)+'px');
    };
    fitDialogs();
    document.addEventListener('beforetoggle',fitDialogs,true);
    window.addEventListener('resize',fitDialogs);
    parent.addEventListener('resize',fitDialogs);
    parent.addEventListener('scroll',fitDialogs,true);
    window.addEventListener('pagehide',()=>{
      parent.removeEventListener('resize',fitDialogs);
      parent.removeEventListener('scroll',fitDialogs,true);
    });
  }
  window.addEventListener('message',e=>{
    if(e.source!==window.parent||e.origin!==location.origin||e.data.type!=='streamlit:render')return;
    const args=e.data.args;
    live=args.ready && args.run===db.run;
    if(requestId && args.reply?.id===requestId) awaiting?.(args.reply);
  });
  post('componentReady',{apiVersion:1});
  new ResizeObserver(()=>post('setFrameHeight',{height:Math.ceil(document.body.getBoundingClientRect().height)+4})).observe(document.body);
}else if(location.protocol!=='file:'){
  fetch('/api/status').then(r=>r.json()).then(r=>live=r.run===db.run).catch(()=>{live=false});
}
function resetForm(){
  $('analysis').reset();$('message').textContent='';
  if(objectUrl)URL.revokeObjectURL(objectUrl);
  $('preview').hidden=true;$('preview').removeAttribute('src');
}
$('new').onclick=()=>{
  if(!live)return note('Connect the trained model',[
    'The six validation examples work offline. To analyse a new image, launch studio/server.py with the seed 3 inference export and open http://127.0.0.1:7861, or use the Streamlit deployment.',
    'If the server has just started, wait for the model to finish loading and reload this page.']);
  resetForm();
  $('newTitle').textContent='New analysis';
  $('upload').showModal();$('upload').scrollTop=0;
};
$('edit').onclick=()=>{
  resetForm();
  $('newTitle').textContent='Edit inputs';
  const transfer=new DataTransfer();
  transfer.items.add(lastSubmission.file);
  $('file').files=transfer.files;
  $('file').onchange();
  for(const [key,value] of Object.entries(lastSubmission.answers))$('analysis').elements.namedItem(key).value=value;
  $('upload').showModal();$('upload').scrollTop=0;
};
$('clear').onclick=()=>{
  upload=null;lastSubmission=null;resetForm();if(stream)post('setComponentValue',{value:{clear:true},dataType:'json'});
  choose(index<0?0:index);
};
$('resetAnswers').onclick=()=>all('#questions input,#questions select').forEach(f=>f.value='');
$('file').onchange=()=>{
  const file=$('file').files[0];
  if(objectUrl)URL.revokeObjectURL(objectUrl);
  $('preview').hidden=true;$('message').textContent='';
  if(!file)return;
  if(!['image/png','image/jpeg'].includes(file.type)||file.size>6291456){
    $('file').value='';$('message').className='error';$('message').textContent='Select a JPEG or PNG up to 6 MiB.';return;
  }
  objectUrl=URL.createObjectURL(file);
  $('preview').src=objectUrl;$('preview').hidden=false;
};
let abort;
function finish(){
  clearTimeout(timer);requestId=null;awaiting=null;abort?.abort();
  $('submit').disabled=false;$('analysis').removeAttribute('aria-busy');
  all('#analysis input,#analysis select,#resetAnswers').forEach(el=>el.disabled=false);
}
$('upload').onclose=()=>{finish();resetForm()};
$('analysis').onsubmit=async e=>{
  e.preventDefault();
  if(requestId)return;
  const file=$('file').files[0];
  if(!file)return;
  const answers={};
  for(const f of all('#questions input,#questions select')) if(f.value!=='')answers[f.name]=f.type==='number'?Number(f.value):f.value;
  const id=requestId=String(Date.now());
  $('submit').disabled=true;$('analysis').setAttribute('aria-busy','true');
  all('#analysis input,#analysis select,#resetAnswers').forEach(el=>el.disabled=true);
  $('message').className='';$('message').textContent='Computing four views and heatmaps…';
  try{
    const image=await new Promise((resolve,reject)=>{
      const reader=new FileReader();reader.onload=()=>resolve(reader.result.split(',')[1]);reader.onerror=reject;reader.readAsDataURL(file);
    });
    if(id!==requestId)return;
    const packet={id,image,answers};
    let data;
    if(stream){
      data=await new Promise((resolve,reject)=>{
        awaiting=resolve;timer=setTimeout(reject,90000);
        post('setComponentValue',{value:packet,dataType:'json'});
      });
    }else{
      abort=new AbortController();timer=setTimeout(()=>abort.abort(),90000);
      const response=await fetch('/api/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(packet),signal:abort.signal});
      data=await response.json();
    }
    if(id!==requestId)return;
    if(data.error||!data.levels){
      $('message').className='error';$('message').textContent=data.error||'The server returned no prediction.';return;
    }
    lastSubmission={file,answers};upload=data;index=-1;reveal=ref=false;rate=0;mode='split';$('wipe').value=52;
    $('message').textContent='';$('upload').close();navigate('explorer');
  }catch{
    if(id===requestId){$('message').className='error';$('message').textContent='Analysis failed. Check your connection and retry.'}
  }finally{if(requestId===id)finish()}
};
$('loading').hidden=true;
navigate(page);
