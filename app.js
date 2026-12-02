(()=>{
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
const ic=(n,c='')=>`<svg class="i ${c}"><use href="#i-${n}"/></svg>`;
const esc=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const fmt=t=>t.split(/```/).map((s,i)=>i%2?`<pre><code>${esc(s.replace(/^\w*\n/,''))}</code></pre>`:esc(s).replace(/`([^`]+)`/g,'<code>$1</code>').replace(/\*\*([^*]+)\*\*/g,'<b>$1</b>').replace(/\n/g,'<br>')).join('');

/* ---------- i18n ---------- */
const T={
en:{new:'New chat',settings:'Settings',lang:'Language',persona:'AI personalization prompt',localPref:'Prefer local models',status:'Layer status',cancel:'Cancel',del:'Delete',delTitle:'Delete chat',delMsg:'This chat will be permanently deleted.',ph:'Message VOID GPT',sub:'Speak into the dark.',err:'All providers are unavailable right now. Try again shortly.',limit:'Temporary limit reached. Redirecting...',newChat:'New chat',gA:'Anonymous',gC:'Chinese',gL:'Local in browser',dl:'Downloading model'},
es:{new:'Nuevo chat',settings:'Ajustes',lang:'Idioma',persona:'Prompt de personalización de la IA',localPref:'Preferir modelos locales',status:'Estado de las capas',cancel:'Cancelar',del:'Eliminar',delTitle:'Eliminar chat',delMsg:'Este chat se eliminará de forma permanente.',ph:'Escribe a VOID GPT',sub:'Habla a la oscuridad.',err:'Todos los proveedores no están disponibles ahora. Inténtalo en unos instantes.',limit:'Límite temporal alcanzado. Redirigiendo...',newChat:'Nuevo chat',gA:'Anónimos',gC:'Chinos',gL:'Locales en el navegador',dl:'Descargando modelo'},
pt:{new:'Novo chat',settings:'Configurações',lang:'Idioma',persona:'Prompt de Personalização da IA',localPref:'Modo Local Preferido',status:'Status das camadas',cancel:'Cancelar',del:'Apagar',delTitle:'Apagar chat',delMsg:'Este chat será apagado permanentemente.',ph:'Mensagem para o VOID GPT',sub:'Fale com a escuridão.',err:'Todos os provedores estão indisponíveis no momento. Tente novamente em instantes.',limit:'Limite temporário atingido. Redirecionando...',newChat:'Novo chat',gA:'Anônimos',gC:'Chineses',gL:'Locais no Navegador',dl:'Baixando modelo'},
fr:{new:'Nouveau chat',settings:'Paramètres',lang:'Langue',persona:'Prompt de personnalisation de l\'IA',localPref:'Préférer les modèles locaux',status:'État des couches',cancel:'Annuler',del:'Supprimer',delTitle:'Supprimer le chat',delMsg:'Ce chat sera supprimé définitivement.',ph:'Écrire à VOID GPT',sub:'Parle dans les ténèbres.',err:'Tous les fournisseurs sont indisponibles pour le moment. Réessayez dans un instant.',limit:'Limite temporaire atteinte. Redirection...',newChat:'Nouveau chat',gA:'Anonymes',gC:'Chinois',gL:'Locaux dans le navigateur',dl:'Téléchargement du modèle'},
de:{new:'Neuer Chat',settings:'Einstellungen',lang:'Sprache',persona:'KI-Personalisierungs-Prompt',localPref:'Lokale Modelle bevorzugen',status:'Status der Ebenen',cancel:'Abbrechen',del:'Löschen',delTitle:'Chat löschen',delMsg:'Dieser Chat wird endgültig gelöscht.',ph:'Nachricht an VOID GPT',sub:'Sprich in die Dunkelheit.',err:'Alle Anbieter sind derzeit nicht verfügbar. Bitte gleich erneut versuchen.',limit:'Vorübergehendes Limit erreicht. Weiterleitung...',newChat:'Neuer Chat',gA:'Anonym',gC:'Chinesisch',gL:'Lokal im Browser',dl:'Modell wird geladen'}
};

/* ---------- estado ---------- */
const ld=(k,d)=>{try{return JSON.parse(localStorage.getItem(k))??d}catch{return d}};
const sv=(k,v)=>{try{localStorage.setItem(k,JSON.stringify(v))}catch{}};
const S={chats:ld('void.chats',[]),cur:ld('void.cur',null),model:ld('void.model','poll-o'),set:ld('void.set',{lang:(navigator.language||'en').slice(0,2),persona:'',localPref:false}),busy:false,img:null,del:null};
if(!T[S.set.lang])S.set.lang='en';
const t=k=>T[S.set.lang][k];
const save=()=>{sv('void.chats',S.chats);sv('void.cur',S.cur);sv('void.model',S.model);sv('void.set',S.set)};

/* ---------- provedores e modelos ---------- */
const P={ovh:'https://oai.endpoints.kepler.ai.cloud.ovh.net/v1',poll:'https://text.pollinations.ai/openai',key:'https://keylessai.thryx.workers.dev/v1',vlm:'https://api.vlm.run/v1/openai',qwen:'https://chat.qwen.ai/api',nov:'https://api.novai.su/v1'};
const M=(id,n,g,p,m,v)=>({id,n,g,p,m,v:!!v,l:false});
const MODELS=[
M('ovh-qvl','Qwen2.5-VL 72B','A','ovh','Qwen2.5-VL-72B-Instruct',1),M('ovh-q38','Qwen3.8 27B','A','ovh','Qwen3.8-27B',1),M('ovh-q36','Qwen3.6 27B','A','ovh','Qwen3.6-27B',1),M('ovh-q35','Qwen3.5 9B','A','ovh','Qwen3.5-9B',1),M('ovh-m32','Mistral Small 3.2 24B','A','ovh','Mistral-Small-3.2-24B-Instruct',1),M('ovh-gpt','GPT-OSS 120B','A','ovh','gpt-oss-120b'),M('ovh-llama','Llama 3.3 70B','A','ovh','Meta-Llama-3_3-70B-Instruct'),
M('poll-o','Pollinations OpenAI','A','poll','openai'),M('poll-g','Pollinations GPT-OSS','A','poll','gpt-oss'),M('key','KeylessAI','A','key','gpt-4o'),M('vlm','VLM Run','A','vlm','vlmrun-orion-1',1),
M('qwen','Qwen','C','qwen','qwen3-235b-a22b'),M('nov-f','GLM-4.7-Flash','C','nov','glm-4.7-flash'),M('nov-v','GLM-4.6V-Flash','C','nov','glm-4.6v-flash',1)
];
const loc=(id,n,p,m,v)=>MODELS.push({id,n,g:'L',p,m,v:!!v,l:true});
const cur=()=>MODELS.find(x=>x.id===S.model)||MODELS.find(x=>x.id==='poll-o');

async function detectLocal(){
 if(navigator.gpu){loc('wl-phi','Phi-3.5 mini (WebGPU)','wl','Phi-3.5-mini-instruct-q4f16_1-MLC');loc('wl-llama','Llama 3.1 8B (WebGPU)','wl','Llama-3.1-8B-Instruct-q4f16_1-MLC')}
 loc('tf-t','LaMini Flan T5 (WASM)','tf','Xenova/LaMini-Flan-T5-77M');
 loc('tf-v','ViT-GPT2 Caption (WASM)','tf','Xenova/vit-gpt2-image-captioning',1);
 try{const c=await window.ai?.languageModel?.capabilities?.();if(c&&c.available&&c.available!=='no')loc('nano','Gemini Nano (Local)','nano','nano')}catch{}
 buildMenu();syncModel();
}

/* ---------- UI: render ---------- */
const chatObj=()=>S.chats.find(c=>c.id===S.cur);
function applyLang(){
 document.documentElement.lang=S.set.lang;
 $$('[data-t]').forEach(e=>e.textContent=t(e.dataset.t));
 $$('[data-p]').forEach(e=>e.placeholder=t(e.dataset.p));
 $('#selLang').value=S.set.lang;buildMenu();renderList();
}
function renderList(){
 $('#chatList').innerHTML='';
 S.chats.forEach(c=>{
  const d=document.createElement('div');d.className='ci'+(c.id===S.cur?' act':'');
  d.innerHTML=`<span>${esc(c.title||t('newChat'))}</span><button class="ib sm" aria-label="delete">${ic('trash')}</button>`;
  d.onclick=()=>{S.cur=c.id;save();renderList();renderMsgs();closeSb()};
  d.querySelector('button').onclick=e=>{e.stopPropagation();S.del=c.id;$('#mDel').classList.remove('hidden')};
  $('#chatList').appendChild(d);
 });
}
function msgEl(m){
 const d=document.createElement('div');d.className='m '+(m.role==='user'?'u':'a');
 const b=document.createElement('div');b.className='b';
 if(m.role!=='user')d.insertAdjacentHTML('beforeend',`<div class="av">${ic('skull')}</div>`);
 d.appendChild(b);paint(b,m);return {d,b};
}
function paint(b,m,live){
 if(m.err)b.innerHTML=`<div class="note">${ic('alert')}<span>${esc(t('err'))}</span></div>`;
 else b.innerHTML=(m.img?`<img src="${m.img}" alt="">`:'')+fmt(m.content||'');
 if(live)b.classList.add('cur');else b.classList.remove('cur');
}
function renderMsgs(){
 const c=chatObj(),l=$('#list');l.innerHTML='';
 const has=c&&c.messages.length;$('#welcome').classList.toggle('hidden',!!has);
 if(has)c.messages.forEach(m=>l.appendChild(msgEl(m).d));
 scrollDown();
}
const scrollDown=()=>{const m=$('#msgs');m.scrollTop=m.scrollHeight};
const note=(b,icon,txt,spin)=>{b.classList.remove('cur');b.innerHTML=`<div class="note">${ic(icon,spin?'spin':'')}<span>${esc(txt)}</span></div>`};

/* ---------- seletor de modelo ---------- */
function buildMenu(){
 const mm=$('#modelMenu');mm.innerHTML='';
 [['A','gA'],['C','gC'],['L','gL']].forEach(([g,k])=>{
  const list=MODELS.filter(x=>x.g===g);if(!list.length)return;
  mm.insertAdjacentHTML('beforeend',`<h4>${esc(t(k))}</h4>`);
  list.forEach(x=>{
   const b=document.createElement('button');b.className='mi'+(x.id===S.model?' act':'');
   b.innerHTML=`<span>${esc(x.n)}</span>${x.v?ic('eye'):''}${x.l?ic('off'):''}`;
   b.onclick=()=>{S.model=x.id;save();syncModel();buildMenu();mm.classList.add('hidden')};
   mm.appendChild(b);
  });
 });
}
function syncModel(){
 const m=cur();$('#modelName').textContent=m.n;
 $('#bAtt').classList.toggle('hidden',!m.v);
 if(!m.v)clearImg();
}

/* ---------- imagem ---------- */
function clearImg(){S.img=null;$('#preview').classList.add('hidden');$('#file').value='';upd()}
$('#bAtt').onclick=()=>$('#file').click();
$('#file').onchange=e=>{
 const f=e.target.files[0];if(!f)return;
 const r=new FileReader();r.onload=()=>{S.img=r.result;$('#pimg').src=r.result;$('#preview').classList.remove('hidden');upd()};r.readAsDataURL(f);
};
$('#pRm').onclick=clearImg;

/* ---------- mensagens da API ---------- */
function build(c,vision){
 const out=[];if(S.set.persona.trim())out.push({role:'system',content:S.set.persona.trim()});
 c.messages.forEach(m=>{
  if(m.err||(m.role==='assistant'&&!m.content))return;
  if(m.img&&vision)out.push({role:m.role,content:[{type:'text',text:m.content||' '},{type:'image_url',image_url:{url:m.img}}]});
  else out.push({role:m.role,content:m.content||' '});
 });
 return out;
}

/* ---------- cadeia de fallback ---------- */
function chain(sel,img){
 const out=[],ids=new Set(),g=id=>MODELS.find(x=>x.id===id);
 const add=x=>{if(x&&!ids.has(x.id)&&(!img||x.v)){ids.add(x.id);out.push(x)}};
 const locals=MODELS.filter(x=>x.l);
 if(S.set.localPref)locals.forEach(add);
 add(sel);
 (img?['ovh-qvl','vlm','nov-v','ovh-q38','ovh-m32']:['poll-o','poll-g','key','qwen','nov-f','ovh-gpt','ovh-llama']).forEach(i=>add(g(i)));
 if(!S.set.localPref)locals.forEach(add);
 return out;
}

async function oai(m,msgs,on){
 const url=P[m.p]+'/chat/completions',body=JSON.stringify({model:m.m,messages:msgs,stream:true});
 const go=async h=>{const ctl=new AbortController(),to=setTimeout(()=>ctl.abort(),20000);
  try{return await fetch(url,{method:'POST',headers:{'Content-Type':'application/json',...h},body,signal:ctl.signal})}finally{clearTimeout(to)}};
 let r=await go({});
 if(m.p==='ovh'&&(r.status===401||r.status===403))r=await go({Authorization:'Bearer anonymous'});
 if(!r.ok){const e=new Error('http '+r.status);e.status=r.status;throw e}
 const rd=r.body.getReader(),dec=new TextDecoder();let buf='',full='';
 for(;;){
  const {done,value}=await rd.read();if(done)break;
  buf+=dec.decode(value,{stream:true});const ls=buf.split('\n');buf=ls.pop();
  for(const l of ls){
   const s=l.trim();if(!s.startsWith('data:'))continue;const d=s.slice(5).trim();if(d==='[DONE]')continue;
   try{const j=JSON.parse(d),tk=j.choices?.[0]?.delta?.content||j.choices?.[0]?.message?.content||'';if(tk){full+=tk;on(full)}}catch{}
  }
 }
 if(!full)throw new Error('empty');return full;
}

const eng={};
async function local(m,msgs,on,bubble){
 const last=[...msgs].reverse().find(x=>x.role==='user'),txt=Array.isArray(last.content)?last.content[0].text:last.content;
 const sys=msgs[0].role==='system'?msgs[0].content+'\n\n':'';
 const prog=p=>{bubble.innerHTML=`<div class="note">${ic('retry','spin')}<span>${esc(t('dl'))} ${Math.round(p*100)}%</span></div><div class="prog"><i style="width:${p*100}%"></i></div>`};
 if(m.p==='nano'){
  const s=eng.nano||(eng.nano=await window.ai.languageModel.create());let full='';
  for await(const ch of s.promptStreaming(sys+txt)){full=ch.startsWith(full)?ch:full+ch;on(full)}
  if(!full)throw new Error('empty');return full;
 }
 if(m.p==='wl'){
  if(!eng[m.m]){const lib=await import('https://esm.run/@mlc-ai/web-llm');prog(0);eng[m.m]=await lib.CreateMLCEngine(m.m,{initProgressCallback:r=>prog(r.progress||0)})}
  const st=await eng[m.m].chat.completions.create({messages:msgs.map(x=>({role:x.role,content:Array.isArray(x.content)?x.content[0].text:x.content})),stream:true});let full='';
  for await(const ch of st){full+=ch.choices[0]?.delta?.content||'';on(full)}
  if(!full)throw new Error('empty');return full;
 }
 const lib=eng.tfl||(eng.tfl=await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers'));
 if(!eng[m.m]){prog(0);const f={};eng[m.m]=await lib.pipeline(m.v?'image-to-text':'text2text-generation',m.m,{progress_callback:r=>{if(r.progress!=null)prog(r.progress/100)}})}
 let out;
 if(m.v){const im=[...msgs].reverse().find(x=>Array.isArray(x.content));out=(await eng[m.m](im.content[1].image_url.url))[0].generated_text}
 else out=(await eng[m.m](sys+txt,{max_new_tokens:256}))[0].generated_text;
 on(out);return out;
}

/* ---------- envio ---------- */
async function send(){
 const inp=$('#inp'),text=inp.value.trim();
 if((!text&&!S.img)||S.busy)return;
 let c=chatObj();if(!c){c={id:'c'+Date.now(),title:'',messages:[]};S.chats.unshift(c);S.cur=c.id}
 const um={role:'user',content:text,img:S.img};
 if(!c.title)c.title=(text||'Image').split(/\s+/).slice(0,6).join(' ');
 const am={role:'assistant',content:''};c.messages.push(um,am);
 const hasImg=!!S.img;inp.value='';resize();clearImg();save();renderList();renderMsgs();
 S.busy=true;upd();
 const b=$('#list').lastChild.querySelector('.b');
 let ok=false,first=true;
 for(const m of chain(cur(),hasImg)){
  if(!first)note(b,'retry','…',true);first=false;
  try{
   const msgs=build(c,m.v);
   const on=s=>{am.content=s;paint(b,am,true);scrollDown()};
   if(m.l)await local(m,msgs,on,b);else await oai(m,msgs,on);
   ok=true;break;
  }catch(e){
   if(e.status===429&&m.p==='ovh'){note(b,'retry',t('limit'),true);await new Promise(r=>setTimeout(r,600))}
   am.content='';
  }
 }
 if(!ok){am.err=true;paint(b,am)}else paint(b,am);
 S.busy=false;save();upd();scrollDown();
}

/* ---------- input ---------- */
function resize(){const i=$('#inp');i.style.height='auto';i.style.height=Math.min(i.scrollHeight,160)+'px'}
function upd(){$('#bSend').disabled=S.busy||!($('#inp').value.trim()||S.img)}
$('#inp').oninput=()=>{resize();upd()};
$('#inp').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&innerWidth>=768){e.preventDefault();send()}};
$('#bSend').onclick=send;
const newChat=()=>{S.cur=null;save();renderList();renderMsgs();closeSb()};
$('#sNew').onclick=newChat;$('#hNew').onclick=newChat;

/* ---------- modais ---------- */
$('#bModel').onclick=e=>{e.stopPropagation();$('#modelMenu').classList.toggle('hidden')};
document.addEventListener('click',e=>{if(!e.target.closest('.msel'))$('#modelMenu').classList.add('hidden')});
$('#bSet').onclick=()=>{$('#mSet').classList.remove('hidden');status()};
$('#mSet .close').onclick=()=>$('#mSet').classList.add('hidden');
$$('.modal').forEach(m=>m.addEventListener('click',e=>{if(e.target===m)m.classList.add('hidden')}));
$('#selLang').onchange=e=>{S.set.lang=e.target.value;save();applyLang();syncModel()};
$('#persona').oninput=e=>{S.set.persona=e.target.value;save()};
$('#tgLocal').onclick=()=>{S.set.localPref=!S.set.localPref;$('#tgLocal').classList.toggle('on',S.set.localPref);save()};
$('#delNo').onclick=()=>$('#mDel').classList.add('hidden');
$('#delYes').onclick=()=>{
 S.chats=S.chats.filter(c=>c.id!==S.del);if(S.cur===S.del)S.cur=null;
 save();$('#mDel').classList.add('hidden');renderList();renderMsgs();
};
async function ping(u){const c=new AbortController(),to=setTimeout(()=>c.abort(),5000);try{await fetch(u,{mode:'no-cors',signal:c.signal});return true}catch{return false}finally{clearTimeout(to)}}
async function status(){
 const set=(id,c)=>{$(id).className='dot '+c};['#d1','#d2','#d3'].forEach(i=>set(i,'y'));
 ping(P.ovh+'/models').then(ok=>set('#d1',ok?'g':'r'));
 ping(P.nov+'/models').then(ok=>set('#d2',ok?'g':'r'));
 set('#d3',MODELS.some(x=>x.l)?'g':'r');
}

/* ---------- sidebar (drag touch + mouse) ---------- */
const sb=$('#sidebar'),scrim=$('#scrim');
const setSb=o=>{sb.classList.toggle('open',o);scrim.classList.toggle('on',o)};
const closeSb=()=>setSb(false);
$('#bMenu').onclick=()=>setSb(!sb.classList.contains('open'));scrim.onclick=closeSb;
let dr=null;const px=e=>(e.touches&&e.touches[0]||e.changedTouches&&e.changedTouches[0]||e).clientX;
function ds(e){
 if(innerWidth>=768)return;const o=sb.classList.contains('open'),x=px(e);
 if(!o&&x>28)return;
 dr={x0:x,o,w:sb.offsetWidth,pos:o?0:-sb.offsetWidth,moved:false};
}
function dm(e){
 if(!dr)return;const dx=px(e)-dr.x0;if(Math.abs(dx)>6)dr.moved=true;if(!dr.moved)return;
 dr.pos=Math.max(-dr.w,Math.min(0,(dr.o?0:-dr.w)+dx));
 sb.classList.add('drag');sb.style.transform=`translateX(${dr.pos}px)`;sb.style.opacity=1;
 scrim.style.opacity=1+dr.pos/dr.w;
}
function de(){
 if(!dr)return;const d=dr;dr=null;
 sb.classList.remove('drag');sb.style.transform=sb.style.opacity=scrim.style.opacity='';
 if(d.moved)setSb(d.pos>-d.w/2);
}
['touchstart','mousedown'].forEach(n=>document.addEventListener(n,ds,{passive:true}));
['touchmove','mousemove'].forEach(n=>document.addEventListener(n,dm,{passive:true}));
['touchend','touchcancel','mouseup'].forEach(n=>document.addEventListener(n,de));

/* ---------- init ---------- */
$('#persona').value=S.set.persona;$('#tgLocal').classList.toggle('on',S.set.localPref);
applyLang();syncModel();renderMsgs();upd();
detectLocal().then(()=>{if(!MODELS.some(x=>x.id===S.model)){S.model='poll-o';syncModel()}else syncModel()});
})();
