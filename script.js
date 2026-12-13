'use strict';
/* ==========================================================================
   PARTE 1 — WORKER DE VOZ (Piper)
   ========================================================================== */
function piperWorkerMain() {
  const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  const PHON = 'https://cdn.jsdelivr.net/npm/@diffusionstudio/piper-wasm@1.0.0/build/piper_phonemize';
  const HF = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/';
  let loaded = null, phonFiles = null, ready = false;
  const report = (id, text, value) => postMessage({ id, type: 'progress', text, value });
  function openDB() {
    return new Promise((res) => {
      try { const r = indexedDB.open('vidmaker-models', 1);
        r.onupgradeneeded = () => r.result.createObjectStore('files');
        r.onsuccess = () => res(r.result); r.onerror = () => res(null);
      } catch (e) { res(null); }
    });
  }
  async function cached(url, id, label) {
    const db = await openDB();
    if (db) {
      const hit = await new Promise((res) => {
        const q = db.transaction('files').objectStore('files').get(url);
        q.onsuccess = () => res(q.result); q.onerror = () => res(null);
      });
      if (hit) return hit;
    }
    const resp = await fetch(url);
    if (!resp.ok) throw new Error('Falha ' + label + ' HTTP ' + resp.status);
    const total = +resp.headers.get('content-length') || 0;
    const reader = resp.body.getReader(), parts = []; let got = 0;
    for (;;) { const { done, value } = await reader.read(); if (done) break;
      parts.push(value); got += value.length;
      report(id, 'Baixando ' + label + ': ' + (got/1048576).toFixed(1) + ' MB', total ? got/total : null); }
    const blob = new Blob(parts);
    if (db) try { db.transaction('files','readwrite').objectStore('files').put(blob, url); } catch (e) {}
    return blob;
  }
  async function loadPhonemizer(id) {
    if (!ready) {
      report(id, 'Iniciando motor neural...', null);
      importScripts(ORT + 'ort.min.js', PHON + '.js');
      ort.env.wasm.wasmPaths = ORT; ort.env.wasm.numThreads = 1; ready = true;
    }
    if (!phonFiles) {
      const wasm = await cached(PHON + '.wasm', id, 'WASM');
      const data = await cached(PHON + '.data', id, 'Dicionário');
      phonFiles = {
        wasm: URL.createObjectURL(new Blob([wasm], { type: 'application/wasm' })),
        data: URL.createObjectURL(data)
      };
    }
  }
  async function loadModel(url, id) {
    if (loaded && loaded.url === url) return loaded.session;
    if (loaded) { await loaded.session.release?.(); loaded = null; }
    const model = await (await cached(url, id, 'Voz')).arrayBuffer();
    report(id, 'Preparando voz...', null);
    loaded = { url, session: await ort.InferenceSession.create(model) };
    return loaded.session;
  }
  function join(parts, sr) {
    const a = new Float32Array(parts.reduce((n,p) => n+p.length, 0)); let o = 0;
    for (const p of parts) { a.set(p, o); o += p.length; }
    return { audio: a, sr };
  }
  async function phonemize(texts, lang) {
    const lines = [];
    const mod = await createPiperPhonemize({
      print: (s) => { if (s[0] === '{') lines.push(JSON.parse(s)); },
      printErr: () => {},
      locateFile: (f) => f.endsWith('.wasm') ? phonFiles.wasm : f.endsWith('.data') ? phonFiles.data : f
    });
    try { mod.callMain(['-l', lang, '--input', JSON.stringify(texts.map(t => ({ text: t }))), '--espeak_data', '/espeak-ng-data']); }
    catch (e) { if (!lines.length) throw e; }
    return lines;
  }
  async function synth({ id, path, chunks, noise, noiseW, speaker, lengthScale }) {
    await loadPhonemizer(id);
    const url = encodeURI(HF + path);
    const config = JSON.parse(await (await cached(url + '.json', id, 'Config')).text());
    const session = await loadModel(url, id);
    const sr = config.audio.sample_rate, parts = [], lens = []; let done = 0;
    for (let i = 0; i < chunks.length; i++) {
      report(id, 'Sintetizando cena ' + (done+1) + '/' + chunks.length, done/chunks.length);
      const before = parts.reduce((n,p) => n+p.length, 0);
      const ids = (await phonemize([chunks[i].text], config.espeak.voice)).flatMap(l => l.phoneme_ids);
      if (ids && ids.length) {
        const feeds = {
          input: new ort.Tensor('int64', BigInt64Array.from(ids, n => BigInt(n)), [1, ids.length]),
          input_lengths: new ort.Tensor('int64', BigInt64Array.from([BigInt(ids.length)])),
          scales: new ort.Tensor('float32', Float32Array.from([noise, lengthScale||1, noiseW]))
        };
        if (config.num_speakers > 1) feeds.sid = new ort.Tensor('int64', BigInt64Array.from([BigInt(speaker||0)]));
        const out = await session.run(feeds);
        parts.push(Float32Array.from(out.output.data));
        parts.push(new Float32Array(Math.round(sr * (chunks[i].pause || 200)/1000)));
      }
      lens.push(parts.reduce((n,p) => n+p.length, 0) - before);
      done++;
    }
    return { ...join(parts, sr), lens };
  }
  onmessage = async (e) => {
    const m = e.data;
    try { const r = await synth(m);
      postMessage({ id: m.id, type: 'done', audio: r.audio, sr: r.sr, lens: r.lens }, [r.audio.buffer]); }
    catch (err) { postMessage({ id: m.id, type: 'error', text: String(err?.message||err) }); }
  };
}

/* ==========================================================================
   PARTE 2 — CATÁLOGOS
   ========================================================================== */
const BASE_VOICES = [
  { code:'pt_BR', name:'faber', q:'medium', label:'Faber (Narrador)', path:'pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx' },
  { code:'pt_BR', name:'cadu', q:'medium', label:'Cadu (Documentário)', path:'pt/pt_BR/cadu/medium/pt_BR-cadu-medium.onnx' },
  { code:'pt_BR', name:'jeff', q:'medium', label:'Jeff (Jovem)', path:'pt/pt_BR/jeff/medium/pt_BR-jeff-medium.onnx' },
  { code:'pt_BR', name:'edresson', q:'low', label:'Edresson (Leve)', path:'pt/pt_BR/edresson/low/pt_BR-edresson-low.onnx' },
  { code:'en_US', name:'ryan', q:'high', label:'Ryan (EN — Épico)', path:'en/en_US/ryan/high/en_US-ryan-high.onnx' },
  { code:'en_US', name:'amy', q:'medium', label:'Amy (EN — Misteriosa)', path:'en/en_US/amy/medium/en_US-amy-medium.onnx' }
];
const API_PROVIDERS = {
  groq:{ name:'Groq', url:'https://api.groq.com/openai/v1/chat/completions', defaultModel:'openai/gpt-oss-120b',
    models:[{ id:'openai/gpt-oss-120b', name:'GPT OSS 120B (Grátis)' },{ id:'openai/gpt-oss-20b', name:'GPT OSS 20B (Grátis)' },
    { id:'qwen/qwen3.8-27b', name:'Qwen 27B (Grátis)' },{ id:'groq/compound', name:'Compound (Grátis)' }],
    hint:'Chave grátis em console.groq.com/keys' },
  gemini:{ name:'Gemini', url:'https://generativelanguage.googleapis.com/v1beta/models/', defaultModel:'gemini-2.0-flash',
    models:[{ id:'gemini-2.0-flash', name:'Gemini 2.0 Flash (Grátis)' },{ id:'gemini-1.5-flash', name:'Gemini 1.5 Flash (Grátis)' },
    { id:'gemini-1.5-pro', name:'Gemini 1.5 Pro (Pago)' }],
    hint:'Chave grátis em aistudio.google.com' },
  openai:{ name:'OpenAI', url:'https://api.openai.com/v1/chat/completions', defaultModel:'gpt-4o-mini',
    models:[{ id:'gpt-4o-mini', name:'GPT-4o Mini' },{ id:'gpt-4o', name:'GPT-4o' },{ id:'gpt-4-turbo', name:'GPT-4 Turbo' }],
    hint:'platform.openai.com/api-keys' },
  anthropic:{ name:'Claude', url:'https://api.anthropic.com/v1/messages', defaultModel:'claude-3-5-haiku-latest',
    models:[{ id:'claude-3-5-haiku-latest', name:'Haiku 3.5' },{ id:'claude-3-5-sonnet-latest', name:'Sonnet 3.5' }],
    hint:'console.anthropic.com' },
  deepseek:{ name:'DeepSeek', url:'https://api.deepseek.com/chat/completions', defaultModel:'deepseek-chat',
    models:[{ id:'deepseek-chat', name:'DeepSeek Chat' },{ id:'deepseek-reasoner', name:'DeepSeek Reasoner' }],
    hint:'platform.deepseek.com' },
  openrouter:{ name:'OpenRouter', url:'https://openrouter.ai/api/v1/chat/completions', defaultModel:'meta-llama/llama-3.1-8b-instruct:free',
    models:[{ id:'meta-llama/llama-3.1-8b-instruct:free', name:'Llama 3.1 8B (Grátis)' },
    { id:'google/gemma-2-9b-it:free', name:'Gemma 2 9B (Grátis)' },
    { id:'mistralai/mistral-7b-instruct:free', name:'Mistral 7B (Grátis)' }],
    hint:'openrouter.ai/keys' },
  ollama:{ name:'Ollama local', url:'http://localhost:11434/api/chat', defaultModel:'llama3',
    models:[{ id:'llama3', name:'Llama 3' },{ id:'mistral', name:'Mistral' }],
    hint:'ollama run llama3' }
};
const STYLES = [
  { id:'r6', label:'R6 (Roblox)' }, { id:'r15', label:'R15 articulado' },
  { id:'chibi', label:'Chibi' }, { id:'anime', label:'Anime' },
  { id:'cartoon', label:'Cartoon' }, { id:'stick', label:'Palito' },
  { id:'neon', label:'Neon' }, { id:'lousa', label:'Lousa' },
  { id:'pixel', label:'Pixel art' }, { id:'robo', label:'Robô' },
  { id:'alien', label:'Alien' }, { id:'fantasma', label:'Fantasma' },
  { id:'bicho', label:'Bicho' }
];
const LOOK_DEFAULT = {
  pele:'#ffcc99', camisa:'#2f7de1', detalhe:'#ffffff', calca:'#2b3348', sapato:'#1b1d27',
  roupa:'lisa', perna:'calca', gola:'redonda',
  cabelo:'topete', corCabelo:'#4a2c1d', chapeu:'nenhum', corChapeu:'#e5484d',
  oculos:'nenhum', rosto:'sorriso', olhos:'normal', bicho:'gato',
  cabeca:1, largura:1, bracos:1, pernas:1,
  extra:'nenhum', corExtra:'#e5484d', olhoTam:1, tinta:'#231b2b', sombra:'sim', contorno:1
};
const PRESETS = [
  { name:'Aventureiro', look:{ pele:'#e0a378', camisa:'#4caf50', calca:'#795548', cabelo:'curto', corCabelo:'#3b2314', extra:'mochila', corExtra:'#ff9800', rosto:'sorriso' } },
  { name:'Ninja', look:{ pele:'#ffd7a8', camisa:'#111111', calca:'#111111', cabelo:'coque', corCabelo:'#000000', extra:'cachecol', corExtra:'#e53935', oculos:'escuro', rosto:'serio' } },
  { name:'Astronauta', look:{ pele:'#ffd7a8', camisa:'#e0e0e0', calca:'#cfcfcf', chapeu:'capacete', corChapeu:'#e0e0e0', rosto:'sorriso' } },
  { name:'Mago', look:{ pele:'#ffd7a8', camisa:'#6a1b9a', calca:'#4a148c', chapeu:'cartola', corChapeu:'#311b92', extra:'capa', corExtra:'#4527a0', rosto:'serio' } },
  { name:'Princesa', look:{ pele:'#ffe0bd', camisa:'#ec407a', calca:'#f06292', cabelo:'longo', corCabelo:'#f9a825', chapeu:'coroa', corChapeu:'#ffd700', rosto:'sorriso' } },
  { name:'Skate', look:{ pele:'#d69a73', camisa:'#212121', calca:'#424242', cabelo:'moicano', corCabelo:'#ff1744', chapeu:'bone', corChapeu:'#212121', rosto:'bravo' } },
  { name:'Cientista', look:{ pele:'#ffd7a8', camisa:'#ffffff', calca:'#cfd8dc', oculos:'nerd', cabelo:'espetado', corCabelo:'#d7ccc8', rosto:'serio' } },
  { name:'Atleta', look:{ pele:'#b07850', camisa:'#ff5252', calca:'#212121', roupa:'esportiva', rosto:'dentes', cabelo:'curto' } },
  { name:'Fofa', look:{ pele:'#ffccb3', camisa:'#ff80ab', calca:'#ff80ab', cabelo:'cacheado', corCabelo:'#8d6e63', rosto:'corado', chapeu:'gorro', corChapeu:'#ff80ab' } },
  { name:'Zumbi', look:{ pele:'#9cb87a', camisa:'#424242', calca:'#212121', cabelo:'afro', corCabelo:'#1b1b1b', rosto:'chorando', olhos:'anime' } }
];

/* ==========================================================================
   PARTE 3 — WORKER DE VOZ (host)
   ========================================================================== */
let worker = null, workerSeq = 0, pendingTasks = new Map();
function getWorker() {
  if (worker) return worker;
  const blob = new Blob(['(' + piperWorkerMain.toString() + ')()'], { type:'text/javascript' });
  worker = new Worker(URL.createObjectURL(blob));
  worker.onmessage = (e) => {
    const { id, type, audio, sr, lens, text, value } = e.data;
    const t = pendingTasks.get(id); if (!t) return;
    if (type === 'progress') updateProgress(text, value);
    else if (type === 'done') { pendingTasks.delete(id); t.res({ audio, sr, lens }); }
    else if (type === 'error') { pendingTasks.delete(id); t.rej(new Error(text)); }
  };
  worker.onerror = (e) => { pendingTasks.forEach(t => t.rej(new Error(e.message || 'erro de voz'))); pendingTasks.clear(); worker = null; };
  return worker;
}
function askWorker(msg) {
  return new Promise((res, rej) => {
    const id = ++workerSeq;
    pendingTasks.set(id, { res, rej });
    getWorker().postMessage({ ...msg, id });
  });
}

/* ==========================================================================
   PARTE 4 — ESTADO
   ========================================================================== */
const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const cv = $('#cv'), ctx = cv.getContext('2d');
const state = {
  mode:'ia', engine:'auto', aspect:'9:16', res:720, theme:'dark',
  speed:1.05, pitch:0, noise:.67, pause:250, music:'suspense',
  voice:BASE_VOICES[0].path, cap:'#ffffff', hl:'#ffd23f', wm:'@vidmaker', legenda:'sim',
  bgSource:'galeria', iconSet:'fluent-emoji-flat', iconOn:'sim', pixabayKey:'',
  look:{ ...LOOK_DEFAULT }, style:'r6',
  activeProvider:'groq', apiKeys:{}, selectedModels:{}
};
let scenes = [], audioPCM = null, audioSR = 22050, buffer = null;
let actx, sourceNode, startedAt = 0, offset = 0, playing = false, raf = null;
let current3DSceneIdx = -1;
let recorder = null, recChunks = [], recording = false;

function loadState() {
  try {
    const s = JSON.parse(localStorage.getItem('vm-state') || '{}');
    Object.assign(state, s, { look: { ...LOOK_DEFAULT, ...(s.look || {}) } });
  } catch (e) {}
}
function saveState() {
  try { localStorage.setItem('vm-state', JSON.stringify(state)); } catch (e) {}
}
loadState();

/* ==========================================================================
   PARTE 5 — TEMA
   ========================================================================== */
function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  state.theme = t;
  $$('#themes button').forEach(b => b.classList.toggle('on', b.dataset.v === t));
  const use = t === 'light' ? '#i-sun' : '#i-moon';
  const btn = $('#themeBtn use'); if (btn) btn.setAttribute('href', use);
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute('content', t === 'light' ? '#f5f5f6' : t === 'oled' ? '#000000' : '#10142b');
  saveState();
}
$('#themeBtn').addEventListener('click', () => {
  const order = ['dark','light','oled'];
  applyTheme(order[(order.indexOf(state.theme) + 1) % order.length]);
});
$$('#themes button').forEach(b => b.addEventListener('click', () => applyTheme(b.dataset.v)));
applyTheme(state.theme);

/* ==========================================================================
   PARTE 6 — GALERIA LOCAL (IndexedDB)
   ========================================================================== */
const GAL_DB = 'vidmaker-gallery';
function openGalDB() {
  return new Promise((res, rej) => {
    const r = indexedDB.open(GAL_DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore('images', { keyPath:'id' });
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
}
const galCache = new Map();
async function addGalleryFiles(files) {
  const db = await openGalDB();
  for (const f of files) {
    const name = f.name.replace(/\.(png|jpe?g|webp|gif)$/i, '');
    const id = 'local_' + name + '_' + Date.now() + '_' + Math.random().toString(36).slice(2,6);
    const img = await createImageBitmap(f);
    await new Promise((res, rej) => {
      const tx = db.transaction('images', 'readwrite');
      tx.objectStore('images').put({ id, name, blob: f, width: img.width, height: img.height, added: Date.now() });
      tx.oncomplete = res; tx.onerror = () => rej(tx.error);
    });
    galCache.set(id, img);
  }
  await renderGallery();
}
async function listGallery() {
  const db = await openGalDB();
  return new Promise((res, rej) => {
    const r = db.transaction('images', 'readonly').objectStore('images').getAll();
    r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
  });
}
async function getGalleryBitmap(id) {
  if (galCache.has(id)) return galCache.get(id);
  const db = await openGalDB();
  const rec = await new Promise((res, rej) => {
    const r = db.transaction('images','readonly').objectStore('images').get(id);
    r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
  });
  if (!rec) return null;
  const bmp = await createImageBitmap(rec.blob);
  galCache.set(id, bmp);
  return bmp;
}
async function deleteGalleryItem(id) {
  const db = await openGalDB();
  await new Promise((res) => {
    const tx = db.transaction('images','readwrite');
    tx.objectStore('images').delete(id); tx.oncomplete = res;
  });
  galCache.delete(id);
  await renderGallery();
}
async function renderGallery() {
  const grid = $('#gallery'), empty = $('#gal-empty');
  if (!grid) return;
  const items = await listGallery();
  grid.innerHTML = '';
  if (empty) empty.hidden = items.length > 0;
  for (const it of items) {
    const div = document.createElement('div');
    div.className = 'gal-item';
    div.dataset.id = it.id;
    const url = URL.createObjectURL(it.blob);
    div.innerHTML = `<img src="${url}" alt="${it.name}"><div class="nm">${it.name}</div><button class="x" aria-label="Remover">×</button>`;
    div.querySelector('.x').addEventListener('click', (e) => {
      e.stopPropagation(); URL.revokeObjectURL(url); deleteGalleryItem(it.id);
    });
    grid.appendChild(div);
  }
}
$('#galFiles').addEventListener('change', async (e) => {
  const files = [...(e.target.files || [])];
  if (files.length) { status('Importando ' + files.length + ' imagem(ns)...'); await addGalleryFiles(files); status(''); }
  e.target.value = '';
});
renderGallery();

/* ==========================================================================
   PARTE 7 — GALERIA DO GITHUB (comunidade)
   ========================================================================== */
const repoState = { user:'', name:'', branch:'main', folder:'fundos', items:[], lastFetch:0 };

function autoDetectRepo() {
  const h = location.hostname;
  if (h.endsWith('.github.io')) {
    const user = h.slice(0, -'.github.io'.length);
    const parts = location.pathname.split('/').filter(Boolean);
    return { user, name: parts[0] || '' };
  }
  return null;
}

async function fetchRepoFundos(force = false) {
  const auto = autoDetectRepo();
  const user = repoState.user || auto?.user || '';
  const name = repoState.name || auto?.name || '';
  if (!user || !name) throw new Error('Preencha usuário e repositório do GitHub.');
  const ttl = 5 * 60 * 1000;
  if (!force && repoState.items.length && Date.now() - repoState.lastFetch < ttl) return repoState.items;

  const apiUrl = `https://api.github.com/repos/${user}/${name}/contents/${encodeURIComponent(repoState.folder)}?ref=${repoState.branch}`;
  const res = await fetch(apiUrl, { headers:{ 'Accept':'application/vnd.github+json' } });
  if (res.status === 404) { repoState.items = []; repoState.lastFetch = Date.now(); return []; }
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.message || 'HTTP ' + res.status);
  }
  const list = await res.json();
  const images = (Array.isArray(list) ? list : [])
    .filter(f => f.type === 'file' && /\.(png|jpe?g|webp|gif)$/i.test(f.name))
    .map(f => ({
      id: 'repo:' + f.sha,
      name: f.name.replace(/\.(png|jpe?g|webp|gif)$/i, ''),
      file: f.name,
      url: `https://cdn.jsdelivr.net/gh/${user}/${name}@${repoState.branch}/${repoState.folder}/${f.name}`,
      raw: f.download_url,
      sha: f.sha
    }));
  repoState.items = images;
  repoState.lastFetch = Date.now();
  return images;
}

const repoBmpCache = new Map();
async function loadRepoBg(item) {
  if (repoBmpCache.has(item.id)) return repoBmpCache.get(item.id);
  const p = (async () => {
    const tryUrl = async (u) => {
      const r = await fetch(u);
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return createImageBitmap(await r.blob());
    };
    try { return await tryUrl(item.url); } catch { return await tryUrl(item.raw); }
  })().catch(e => { repoBmpCache.delete(item.id); throw e; });
  repoBmpCache.set(item.id, p);
  return p;
}

async function renderRepoGallery() {
  const grid = $('#repoGallery'), empty = $('#repoEmpty'), msg = $('#repoMsg');
  if (!grid) return;
  try {
    if (msg) msg.textContent = 'Buscando no GitHub...';
    const items = await fetchRepoFundos(true);
    grid.innerHTML = '';
    if (!items.length) {
      if (empty) empty.hidden = false;
      if (msg) msg.textContent = '';
      return;
    }
    if (empty) empty.hidden = true;
    if (msg) msg.textContent = items.length + ' fundo(s) encontrados.';
    for (const it of items) {
      const div = document.createElement('div');
      div.className = 'gal-item';
      div.dataset.id = it.id;
      const img = document.createElement('img');
      img.src = it.url; img.alt = it.name; img.loading = 'lazy';
      img.onerror = () => { img.src = it.raw; };
      const badge = document.createElement('div');
      badge.className = 'badge'; badge.textContent = 'comunidade';
      const nm = document.createElement('div');
      nm.className = 'nm'; nm.textContent = it.name;
      div.appendChild(img); div.appendChild(badge); div.appendChild(nm);
      grid.appendChild(div);
    }
  } catch (e) {
    if (msg) msg.textContent = '⚠️ ' + e.message;
  }
}

function saveRepo() { try { localStorage.setItem('vm-repo', JSON.stringify(repoState)); } catch (e) {} }
try { Object.assign(repoState, JSON.parse(localStorage.getItem('vm-repo') || '{}')); } catch (e) {}
const _auto = autoDetectRepo();
if (!repoState.user && _auto) repoState.user = _auto.user;
if (!repoState.name && _auto) repoState.name = _auto.name;
$('#repoUser').value = repoState.user || '';
$('#repoName').value = repoState.name || '';
$('#repoBranch').value = repoState.branch || 'main';
$('#repoFolder').value = repoState.folder || 'fundos';
['repoUser','repoName','repoBranch','repoFolder'].forEach(id => {
  const el = $('#' + id);
  el.addEventListener('input', () => {
    repoState.user = $('#repoUser').value.trim();
    repoState.name = $('#repoName').value.trim();
    repoState.branch = $('#repoBranch').value.trim() || 'main';
    repoState.folder = $('#repoFolder').value.trim() || 'fundos';
    repoState.items = []; repoState.lastFetch = 0;
    saveRepo();
  });
});
$('#repoRefresh').addEventListener('click', renderRepoGallery);
if (repoState.user && repoState.name) setTimeout(() => renderRepoGallery(), 500);

/* ==========================================================================
   PARTE 8 — UTILITÁRIOS
   ========================================================================== */
function status(msg) {
  const el = $('#status');
  if (!msg) { el.hidden = true; return; }
  el.hidden = false; el.querySelector('span').textContent = msg;
}
function updateProgress(text, value) {
  status(text + (typeof value === 'number' && value >= 0 ? ' — ' + Math.round(value*100) + '%' : ''));
}
$('#close').addEventListener('click', () => status(''));

function shade(hex, k) {
  const n = parseInt(hex.slice(1,7), 16);
  const f = v => Math.round(Math.max(0, Math.min(255, k <= 1 ? v*k : v + (255-v)*(k-1))));
  return '#' + [n>>16, n>>8&255, n&255].map(v => f(v).toString(16).padStart(2,'0')).join('');
}
const rect = (x,y,w,h,c) => { ctx.fillStyle = c; ctx.fillRect(x,y,w,h); };
const dot = (x,y,r,c) => { ctx.fillStyle = c; ctx.beginPath(); ctx.arc(x,y,Math.max(0,r),0,7); ctx.fill(); };
const oval = (x,y,rx,ry,c,rot=0) => { ctx.fillStyle = c; ctx.beginPath(); ctx.ellipse(x,y,Math.max(0,rx),Math.max(0,ry),rot,0,7); ctx.fill(); };
const line = (pts,w,c) => { ctx.strokeStyle = c; ctx.lineWidth = w; ctx.lineCap = ctx.lineJoin = 'round';
  ctx.beginPath(); pts.forEach((p,i) => i ? ctx.lineTo(p[0],p[1]) : ctx.moveTo(p[0],p[1])); ctx.stroke(); };
const poly = (pts,fill,stroke,w) => {
  ctx.beginPath(); pts.forEach((p,i) => i ? ctx.lineTo(p[0],p[1]) : ctx.moveTo(p[0],p[1])); ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = w; ctx.lineJoin = 'round'; ctx.stroke(); }
};
const rrect = (x,y,w,h,r,fill,stroke,lw) => {
  ctx.beginPath(); ctx.roundRect(x,y,w,h,r);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke && lw) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
};

/* ==========================================================================
   PARTE 9 — ÍCONES (Iconify)
   ========================================================================== */
const ICONIFY = 'https://api.iconify.design';
const ICON_SETS = { 'fluent-emoji-flat':'Fluent', 'noto':'Noto', 'twemoji':'Twemoji', 'openmoji':'OpenMoji', 'ph':'Phosphor' };
const iconImgs = new Map(), iconIds = new Map();
async function fetchTimeout(url, ms = 12000) {
  const c = new AbortController(), t = setTimeout(() => c.abort(), ms);
  try { const r = await fetch(url, { signal:c.signal }); if (!r.ok) throw new Error('HTTP ' + r.status); return r; }
  finally { clearTimeout(t); }
}
async function searchIcons(q, set = state.iconSet, limit = 32) {
  const get = async (prefixes) => (await (await fetchTimeout(`${ICONIFY}/search?query=${encodeURIComponent(q)}&limit=${limit}&prefixes=${prefixes}`)).json()).icons || [];
  const first = await get(set);
  return first.length ? first : get(Object.keys(ICON_SETS).join(','));
}
function loadIcon(id) {
  if (!iconImgs.has(id)) iconImgs.set(id, (async () => {
    const [p, n] = id.split(':');
    const svg = await (await fetchTimeout(`${ICONIFY}/${p}/${n}.svg?height=256&color=%23232639`)).text();
    const img = new Image();
    img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svg);
    await img.decode();
    return img;
  })().catch(e => { iconImgs.delete(id); throw e; }));
  return iconImgs.get(id);
}
async function resolveIcon(word) {
  const key = state.iconSet + '|' + word;
  if (!iconIds.has(key)) {
    const list = await searchIcons(word);
    const slug = word.toLowerCase().replace(/\s+/g,'-');
    const best = list.find(i => i.split(':')[1] === slug) || list[0];
    if (!best) return null;
    iconIds.set(key, best);
  }
  return iconIds.get(key);
}

/* ==========================================================================
   PARTE 10 — MASTER AUDIO
   ========================================================================== */
async function masterAudio(pcm, sr) {
  const ctx2 = new OfflineAudioContext(1, pcm.length + Math.round(sr*0.3), sr);
  const buf = ctx2.createBuffer(1, pcm.length, sr);
  buf.copyToChannel(pcm, 0);
  const src = ctx2.createBufferSource(); src.buffer = buf;
  const comp = ctx2.createDynamicsCompressor();
  comp.threshold.value = -18; comp.ratio.value = 3;
  src.connect(comp); comp.connect(ctx2.destination); src.start();
  const out = await ctx2.startRendering();
  return out.getChannelData(0);
}

/* ==========================================================================
   PARTE 11 — IA (com max_tokens + extractJSON + repair + retry + fallback)
   ========================================================================== */
async function callAiChat(prompt, system) {
  const key = state.activeProvider, cfg = API_PROVIDERS[key];
  const apiKey = state.apiKeys[key];
  const model = state.selectedModels[key] || cfg.defaultModel;
  if (!apiKey && key !== 'ollama') throw new Error(`Insira a chave da ${cfg.name} na aba IA.`);

  if (['groq','openai','deepseek','openrouter'].includes(key)) {
    const res = await fetch(cfg.url, {
      method:'POST',
      headers:{ 'Content-Type':'application/json', 'Authorization':`Bearer ${apiKey}` },
      body: JSON.stringify({
        model, temperature:0.8, max_tokens:8000,
        messages:[{ role:'system', content:system }, { role:'user', content:prompt }]
      })
    });
    if (!res.ok) { const err = await res.json().catch(() => ({})); throw new Error(err.error?.message || 'HTTP ' + res.status); }
    const d = await res.json(); return d.choices[0].message.content.trim();
  }
  if (key === 'gemini') {
    const url = `${cfg.url}${model}:generateContent?key=${apiKey}`;
    const res = await fetch(url, {
      method:'POST',
      headers:{ 'Content-Type':'application/json' },
      body: JSON.stringify({
        contents:[{ role:'user', parts:[{ text:`${system}\n\n${prompt}` }] }],
        generationConfig:{ maxOutputTokens:8000, temperature:0.8 }
      })
    });
    if (!res.ok) { const err = await res.json().catch(() => ({})); throw new Error(err.error?.message || 'HTTP ' + res.status); }
    const d = await res.json(); return d.candidates[0].content.parts[0].text.trim();
  }
  if (key === 'anthropic') {
    const res = await fetch(cfg.url, {
      method:'POST',
      headers:{ 'Content-Type':'application/json', 'x-api-key':apiKey, 'anthropic-version':'2023-06-01', 'anthropic-dangerous-direct-browser-access':'true' },
      body: JSON.stringify({ model, max_tokens:8000, system, messages:[{ role:'user', content:prompt }] })
    });
    if (!res.ok) { const err = await res.json().catch(() => ({})); throw new Error(err.error?.message || 'HTTP ' + res.status); }
    const d = await res.json(); return d.content.filter(c => c.type === 'text').map(c => c.text).join('').trim();
  }
  if (key === 'ollama') {
    const res = await fetch(cfg.url, {
      method:'POST',
      headers:{ 'Content-Type':'application/json' },
      body: JSON.stringify({ model, stream:false, messages:[{ role:'system', content:system }, { role:'user', content:prompt }] })
    });
    if (!res.ok) throw new Error('Ollama offline');
    const d = await res.json(); return d.message.content.trim();
  }
  throw new Error('Provedor não suportado');
}

function extractJSON(raw) {
  if (!raw || typeof raw !== 'string') throw new Error('Resposta vazia da IA');
  let s = raw.replace(/^\s*```(?:json|javascript|js)?\s*/i, '').replace(/\s*```\s*$/i, '').trim();
  let start = -1;
  for (let i = 0; i < s.length; i++) if (s[i] === '{') { start = i; break; }
  if (start < 0) throw new Error('IA não retornou JSON');
  let depth = 0, inStr = false, esc = false, end = -1;
  for (let i = start; i < s.length; i++) {
    const c = s[i];
    if (inStr) {
      if (esc) esc = false;
      else if (c === '\\') esc = true;
      else if (c === '"') inStr = false;
    } else {
      if (c === '"') inStr = true;
      else if (c === '{') depth++;
      else if (c === '}') { depth--; if (depth === 0) { end = i; break; } }
    }
  }
  const candidate = end > start ? s.slice(start, end+1) : s.slice(start);
  try { return JSON.parse(candidate); } catch (e) {}
  const repaired = repairJSON(candidate);
  try { return JSON.parse(repaired); } catch (e) {}
  const trimmed = candidate.replace(/,?\s*$/, '');
  for (let i = trimmed.length - 1; i >= Math.max(0, trimmed.length - 4000); i--) {
    const c = trimmed[i];
    if (c === '}' || c === ']') {
      const closed = closeBalanced(trimmed.slice(0, i+1));
      try { return JSON.parse(closed); } catch (e2) {}
    }
  }
  throw new Error('JSON inválido mesmo após reparo');
}

function repairJSON(s) {
  let out = '', inStr = false, esc = false;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (inStr) {
      if (esc) { out += c; esc = false; continue; }
      if (c === '\\') { out += c; esc = true; continue; }
      if (c === '"') { out += c; inStr = false; continue; }
      if (c === '\n') { out += '\\n'; continue; }
      if (c === '\r') { out += '\\r'; continue; }
      if (c === '\t') { out += '\\t'; continue; }
      if (c.charCodeAt(0) < 0x20) { out += '\\u' + c.charCodeAt(0).toString(16).padStart(4,'0'); continue; }
      out += c;
    } else {
      if (c === '"') { out += c; inStr = true; continue; }
      out += c;
    }
  }
  if (inStr) out += '"';
  out = out.replace(/,\s*([}\]])/g, '$1');
  out = out.replace(/,\s*$/, '');
  return closeBalanced(out);
}

function closeBalanced(s) {
  s = s.replace(/,\s*([}\]])/g, '$1');
  const stack = [];
  let inStr = false, esc = false;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (inStr) {
      if (esc) esc = false;
      else if (c === '\\') esc = true;
      else if (c === '"') inStr = false;
    } else {
      if (c === '"') inStr = true;
      else if (c === '{' || c === '[') stack.push(c);
      else if (c === '}' || c === ']') stack.pop();
    }
  }
  if (inStr) s += '"';
  while (stack.length) { const o = stack.pop(); s += (o === '{' ? '}' : ']'); }
  return s.replace(/,\s*([}\]])/g, '$1');
}

function fallbackStory(prompt) {
  const short = (prompt || 'A aventura começou').slice(0, 60);
  return {
    title: short,
    characters: [{ id:'hero', name:'Herói', rig:'r6', look:{ ...LOOK_DEFAULT }, personality:'curioso' }],
    scenes: [
      { narration: short, pose:'comemorar', engine:'three',
        scene3d: {
          sky:{ top:'#ff80ab', bottom:'#87ceeb' },
          ground:{ color:'#ff6b9d' },
          camera:{ mode:'follow', height:6, distance:10 },
          platforms:[
            { x:0, y:0, z:0, w:4, h:1, d:4, color:'#ff6b9d' },
            { x:0, y:0, z:-8, w:4, h:1, d:4, color:'#4dd0e1', move:'bob', speed:1 },
            { x:3, y:2, z:-16, w:4, h:1, d:4, color:'#ffd54f' }
          ],
          coins:[{x:0,y:2,z:-4},{x:3,y:4,z:-16}],
          decorations:[{ type:'cloud', x:-6, y:5, z:-10 }],
          characters:[{ ref:'hero', x:0, y:1, z:0, animation:'run' }]
        }
      }
    ]
  };
}

/* ==========================================================================
   PARTE 12 — PROMPT DE HISTÓRIA 3D
   ========================================================================== */
const OB_3D_SYSTEM = `Você é DIRETOR de vídeos verticais estilo Roblox Obby (kidcore, engraçado).
Gere APENAS JSON, sem markdown, sem comentários.

Formato:
{
  "title":"string curta",
  "characters":[
    { "id":"hero", "name":"...", "rig":"r6|r15|chibi|anime|pixel",
      "look": {"pele":"#hex","camisa":"#hex","calca":"#hex","cabelo":"curto|topete|longo|moicano","corCabelo":"#hex","extra":"nenhum|capa|mochila","rosto":"sorriso|serio|dentes"},
      "personality":"..." }
  ],
  "scenes":[
    { "narration":"1 frase curta e divertida",
      "pose":"andar|comemorar|surpreso|explicar|dancar",
      "engine":"three",
      "scene3d":{
        "sky":{"top":"#hex","bottom":"#hex"},
        "ground":{"color":"#hex"},
        "camera":{"mode":"follow|orbit","height":6,"distance":10},
        "platforms":[
          {"x":0,"y":0,"z":0,"w":4,"h":1,"d":4,"color":"#hex","move":"none|bob|slide","speed":1}
        ],
        "obstacles":[
          {"x":0,"y":3,"z":-8,"w":2,"h":2,"d":2,"color":"#hex","type":"spinner|saw","speed":2}
        ],
        "coins":[{"x":0,"y":2,"z":-4}],
        "decorations":[
          {"type":"tree|sign|cloud","x":-4,"y":0,"z":-3}
        ],
        "characters":[
          {"ref":"hero","x":0,"y":1,"z":0,"animation":"run|idle|jump|wave"}
        ]
      }
    }
  ]
}

Regras do obby:
- Cores fortes kidcore: rosa choque, ciano, amarelo, verde limão, roxo neon.
- Plataformas flutuantes NO CÉU (y entre 0 e 8) com movimento (bob/slide).
- Obstáculos girando (spinner) ou serras (saw).
- Sempre pelo menos 3 moedas brilhando em cada cena.
- 4 a 8 plataformas por cena, coloridas, formando caminho.
- Céu com gradiente (rosa→azul, amarelo→laranja, etc).
- Personagem principal corre pela plataforma (animation:"run").
- Narração curta, humorada, tipo "Nossa, esse salto foi DEMAIS!".
- 4 a 8 cenas no total.`;

async function generateStory(userPrompt, enginePref) {
  const base = `Tema/roteiro: ${userPrompt}\nMotor preferido: ${enginePref === 'vector' ? 'vector (2D)' : enginePref === 'three' ? 'three (3D obby)' : 'auto (escolha)'}\nResponda SOMENTE JSON válido.`;
  const attempts = [
    base,
    base + '\n\nATENÇÃO: retorne APENAS o objeto JSON. Sem markdown. Sem texto fora. Frases CURTAS. Máximo 5 cenas. Sem vírgula final.'
  ];
  for (let i = 0; i < attempts.length; i++) {
    try {
      const raw = await callAiChat(attempts[i], OB_3D_SYSTEM);
      const data = extractJSON(raw);
      if (!data.scenes || !data.scenes.length) throw new Error('sem cenas');
      return data;
    } catch (e) {
      console.warn('Tentativa ' + (i+1) + ' falhou:', e.message);
      if (i === attempts.length - 1) {
        status('IA não retornou JSON válido, usando modo simplificado...');
        return fallbackStory(userPrompt);
      }
    }
  }
}

/* ==========================================================================
   PARTE 13 — GERAR VÍDEO
   ========================================================================== */
async function makeVideo() {
  const prompt = state.mode === 'ia' ? $('#prompt').value.trim() : $('#script').value.trim();
  if (!prompt) { status('Escreva um tema ou roteiro'); return; }
  $('#make').disabled = true;
  try {
    status('Chamando IA...');
    const data = await generateStory(prompt, state.engine);
    status('Preparando cenas...');
    scenes = data.scenes.map((s, i) => {
      const engine = state.engine === 'three' ? 'three' : state.engine === 'vector' ? 'vector' : (s.engine || (s.scene3d ? 'three' : 'vector'));
      const chars = (s.scene3d?.characters || []).map(c => {
        const ref = (data.characters || []).find(x => x.id === c.ref);
        return { ...c, look: ref?.look || state.look, rig: ref?.rig || state.style };
      });
      return {
        narration: s.narration || '',
        pose: s.pose || 'explicar',
        engine,
        scene3d: engine === 'three' ? { ...s.scene3d, characters: chars } : null,
        scene2d: engine === 'vector' ? { cenario: s.scene2d?.cenario || 'sala' } : null,
        duration: 3.2,
        bgPick: '',
        bgImg: null,
        iconImg: null,
        _built: false
      };
    });
    status('Sintetizando voz...');
    const chunks = scenes.map(s => ({ text: s.narration, pause: 250 }));
    try {
      const { audio, sr, lens } = await askWorker({
        path: state.voice, chunks, noise: .667, noiseW: .8, speaker: 0, lengthScale: 1.05
      });
      audioPCM = await masterAudio(audio, sr);
      audioSR = sr;
      scenes.forEach((s, i) => { if (lens[i]) s.duration = Math.max(1.2, lens[i] / sr); });
    } catch (e) {
      console.warn('Voz falhou:', e.message);
      scenes.forEach(s => s.duration = 3.2);
    }
    for (let i = 0; i < scenes.length; i++) {
      const sc = scenes[i];
      if (sc.engine === 'vector') {
        if (state.iconOn === 'sim') {
          const q = (sc.narration || '').split(/\s+/).find(w => w.length > 4) || 'star';
          try { const id = await resolveIcon(q); if (id) sc.iconImg = await loadIcon(id); } catch (e) {}
        }
        if (!sc.bgPick && state.bgSource === 'galeria') {
          const list = await listGallery();
          if (list.length) {
            sc.bgPick = 'local:' + list[i % list.length].id;
            try { sc.bgImg = await getGalleryBitmap(sc.bgPick.slice(6)); } catch (e) {}
          }
        }
      }
    }
    buildAudioBuffer();
    renderScenes();
    enablePlayback();
    current3DSceneIdx = -1;
    status(`Pronto! ${scenes.length} cenas${data.title ? ' — ' + data.title : ''}`);
    setTimeout(() => status(''), 3000);
  } catch (e) {
    status('Erro: ' + e.message);
    console.error(e);
  } finally {
    $('#make').disabled = false;
  }
}
$('#make').addEventListener('click', makeVideo);

/* ==========================================================================
   PARTE 14 — MOTOR 3D (Three.js)
   ========================================================================== */
let THREE = null, threeCanvas = null, threeRenderer = null, threeScene = null, threeCamera = null;
let threeAnim = null, threeReady = false;

async function ensureThree() {
  if (threeReady) return;
  status('Carregando motor 3D...');
  THREE = await import('https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js');
  threeCanvas = document.createElement('canvas');
  threeRenderer = new THREE.WebGLRenderer({ canvas: threeCanvas, antialias: true, alpha: false });
  threeRenderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  threeRenderer.shadowMap.enabled = true;
  threeRenderer.shadowMap.type = THREE.PCFSoftShadowMap;
  threeReady = true;
}

function makeR6(THREE, look) {
  const L = { pele:'#ffcc99', camisa:'#2f7de1', calca:'#2b3348', sapato:'#1b1d27', corCabelo:'#4a2c1d', ...look };
  const mat = (c) => new THREE.MeshStandardMaterial({ color:c, roughness:.85 });
  const part = (w,h,d,c) => { const m = new THREE.Mesh(new THREE.BoxGeometry(w,h,d), mat(c)); m.castShadow = true; m.receiveShadow = true; return m; };
  const root = new THREE.Group();
  const torso = part(2,2,1,L.camisa); torso.position.y = 3; root.add(torso);
  const head = new THREE.Group(); head.position.y = 4.65;
  head.add(part(1.3,1.3,1.3,L.pele));
  for (const dx of [-.3,.3]) {
    const e = new THREE.Mesh(new THREE.SphereGeometry(.09,12,8), new THREE.MeshBasicMaterial({ color:0x1f1a22 }));
    e.position.set(dx,.1,.66); head.add(e);
  }
  if (L.cabelo === 'longo' || L.cabelo === 'moicano') {
    const h = part(1.35,.3,1.35,L.corCabelo); h.position.y = .65; head.add(h);
  }
  root.add(head);
  const limb = (x,y,c,len=2) => { const p = new THREE.Group(); p.position.set(x,y,0); const m = part(1,len,1,c); m.position.y = -len/2; p.add(m); root.add(p); return p; };
  const armL = limb(-1.5, 3.5, L.pele);
  const armR = limb( 1.5, 3.5, L.pele);
  const legL = limb(-.5, 2.0, L.calca);
  const legR = limb( .5, 2.0, L.calca);
  for (const leg of [legL, legR]) { const s = part(1,.35,1.35,L.sapato); s.position.set(0,-2.1,.15); leg.add(s); }
  root.userData.bones = { torso, head, armL, armR, legL, legR };
  return root;
}

async function buildObbyScene(data) {
  await ensureThree();
  if (threeScene) {
    threeScene.traverse(o => { o.geometry?.dispose?.(); o.material?.dispose?.(); });
  }
  threeScene = new THREE.Scene();
  const W = cv.width, H = cv.height;
  threeRenderer.setSize(W, H, false);
  threeCamera = new THREE.PerspectiveCamera(60, W/H, .1, 500);
  const cam = data.camera || { mode:'follow', height:6, distance:10 };
  const sky = data.sky || { top:'#87ceeb', bottom:'#ffcc99' };
  threeScene.background = new THREE.Color(sky.bottom || '#87ceeb');

  threeScene.add(new THREE.AmbientLight(0xffffff, .75));
  const sun = new THREE.DirectionalLight(0xffffff, 1.2);
  sun.position.set(10, 20, 10); sun.castShadow = true;
  sun.shadow.camera.left = -20; sun.shadow.camera.right = 20;
  sun.shadow.camera.top = 20; sun.shadow.camera.bottom = -20;
  sun.shadow.mapSize.width = 1024; sun.shadow.mapSize.height = 1024;
  threeScene.add(sun);

  if (data.ground) {
    const g = new THREE.Mesh(new THREE.PlaneGeometry(80,80), new THREE.MeshStandardMaterial({ color:data.ground.color || '#3a3a5a', roughness:.95 }));
    g.rotation.x = -Math.PI/2; g.position.y = -0.02; g.receiveShadow = true; threeScene.add(g);
  }

  const anims = [];
  for (const p of (data.platforms || [])) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(p.w||4, p.h||1, p.d||4), new THREE.MeshStandardMaterial({ color:p.color||'#ff6b9d', roughness:.6 }));
    mesh.position.set(p.x||0, p.y||0, p.z||0);
    mesh.castShadow = mesh.receiveShadow = true;
    threeScene.add(mesh);
    if (p.move === 'bob') anims.push({ mesh, type:'bob', base:p.y||0, speed:p.speed||1 });
    if (p.move === 'slide') anims.push({ mesh, type:'slide', base:p.x||0, speed:p.speed||1 });
  }

  for (const o of (data.obstacles || [])) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(o.w||2, o.h||2, o.d||2), new THREE.MeshStandardMaterial({ color:o.color||'#ff4444', emissive:o.color||'#ff4444', emissiveIntensity:.2 }));
    mesh.position.set(o.x||0, o.y||0, o.z||0); mesh.castShadow = true;
    threeScene.add(mesh);
    if (o.type === 'spinner' || o.type === 'saw') anims.push({ mesh, type:'spin', speed:o.speed||2 });
  }

  const coinMat = new THREE.MeshStandardMaterial({ color:'#ffd700', emissive:'#ffcc00', emissiveIntensity:.5, metalness:.7, roughness:.3 });
  const coins = (data.coins || []).map(c => {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(.4,.4,.1,16), coinMat);
    m.position.set(c.x||0, c.y||2, c.z||0); m.rotation.x = Math.PI/2;
    threeScene.add(m); return m;
  });
  if (coins.length) anims.push({ type:'coins', coins });

  for (const d of (data.decorations || [])) {
    if (d.type === 'tree') {
      const trunk = new THREE.Mesh(new THREE.CylinderGeometry(.3,.3,2,8), new THREE.MeshStandardMaterial({ color:'#6b4a2f' }));
      trunk.position.set(d.x||0, (d.y||0)+1, d.z||0); trunk.castShadow = true; threeScene.add(trunk);
      const leaves = new THREE.Mesh(new THREE.SphereGeometry(1.2, 12, 10), new THREE.MeshStandardMaterial({ color:'#2f8f4e' }));
      leaves.position.set(d.x||0, (d.y||0)+2.8, d.z||0); leaves.castShadow = true; threeScene.add(leaves);
    } else if (d.type === 'sign') {
      const post = new THREE.Mesh(new THREE.BoxGeometry(.15,2,.15), new THREE.MeshStandardMaterial({ color:'#444' }));
      post.position.set(d.x||0, (d.y||0)+1, d.z||0); threeScene.add(post);
      const board = new THREE.Mesh(new THREE.BoxGeometry(1.5,1,.1), new THREE.MeshStandardMaterial({ color:'#ffcc00' }));
      board.position.set(d.x||0, (d.y||0)+2.2, d.z||0); threeScene.add(board);
    } else if (d.type === 'cloud') {
      for (const dx of [-.6,0,.6]) {
        const p = new THREE.Mesh(new THREE.SphereGeometry(.8, 8, 8), new THREE.MeshBasicMaterial({ color:0xffffff }));
        p.position.set((d.x||0)+dx, (d.y||5)+.3, d.z||0); threeScene.add(p);
      }
    }
  }

  const chars = [];
  for (const c of (data.characters || [])) {
    const rig = makeR6(THREE, c.look || state.look);
    rig.position.set(c.x||0, c.y||1, c.z||0);
    rig.userData.animation = c.animation || 'idle';
    threeScene.add(rig);
    chars.push(rig);
  }

  const hero = chars[0];
  const updateCamera = (t) => {
    if (!hero) { threeCamera.position.set(0,6,12); threeCamera.lookAt(0,1,0); return; }
    if (cam.mode === 'orbit') {
      const r = cam.distance || 10, a = t*.3;
      threeCamera.position.set(Math.sin(a)*r, (cam.height||6), Math.cos(a)*r);
      threeCamera.lookAt(hero.position.x, hero.position.y+1, hero.position.z);
    } else {
      threeCamera.position.set(hero.position.x, hero.position.y + (cam.height||6), hero.position.z + (cam.distance||10));
      threeCamera.lookAt(hero.position.x, hero.position.y + 1, hero.position.z - 5);
    }
  };
  threeAnim = { anims, chars, updateCamera };
}

function draw3D(t) {
  if (!threeRenderer || !threeScene || !threeAnim) return;
  const { anims, chars, updateCamera } = threeAnim;
  for (const a of anims) {
    if (a.type === 'bob') a.mesh.position.y = a.base + Math.sin(t*a.speed*2)*.5;
    else if (a.type === 'slide') a.mesh.position.x = a.base + Math.sin(t*a.speed)*3;
    else if (a.type === 'spin') a.mesh.rotation.y += .05 * a.speed;
    else if (a.type === 'coins') a.coins.forEach((c,i) => { c.rotation.z += .08; c.position.y += Math.sin(t*2+i)*.01; });
  }
  for (const rig of chars) {
    const b = rig.userData.bones, anim = rig.userData.animation;
    const s = Math.sin(t*5);
    if (anim === 'run') { b.legL.rotation.x = s*.7; b.legR.rotation.x = -s*.7; b.armL.rotation.x = -s*.6; b.armR.rotation.x = s*.6; }
    else if (anim === 'wave') { b.armR.rotation.z = -Math.PI/2 + Math.sin(t*8)*.3; }
    else if (anim === 'jump') { b.legL.rotation.x = -1; b.legR.rotation.x = -1; b.armL.rotation.x = -2; b.armR.rotation.x = -2; }
    else { b.torso.position.y = 3 + Math.sin(t*2)*.02; b.head.rotation.y = Math.sin(t*1.3)*.1; }
    if (anim === 'run') rig.position.z -= .03;
  }
  updateCamera(t);
  threeRenderer.render(threeScene, threeCamera);
  ctx.drawImage(threeCanvas, 0, 0, cv.width, cv.height);
}

/* ==========================================================================
   PARTE 15 — DESENHO VETORIAL
   ========================================================================== */
const rX = (p,a) => { const c = Math.cos(a), s = Math.sin(a); return [p[0], p[1]*c - p[2]*s, p[1]*s + p[2]*c]; };
const rY = (p,a) => { const c = Math.cos(a), s = Math.sin(a); return [p[0]*c + p[2]*s, p[1], p[2]*c - p[0]*s]; };
const rZ = (p,a) => { const c = Math.cos(a), s = Math.sin(a); return [p[0]*c - p[1]*s, p[0]*s + p[1]*c, p[2]]; };
const add3 = (a,b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
const sub3 = (a,b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const dot3 = (a,b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const unit = (a) => { const l = Math.hypot(...a) || 1; return a.map(v => v/l); };
const LIGHT = unit([-.45,.65,.75]);
const CAM = [0,3.6,18];
const project = (p, v) => { const s = CAM[2]/(CAM[2]-p[2]); return [v.cx + p[0]*v.U*s, v.base - (p[1] + v.lift - p[2]*.16)*v.U*s]; };

function box(x0,x1,y0,y1,z0,z1) {
  const v = i => [i&1 ? x1 : x0, i&2 ? y1 : y0, i&4 ? z1 : z0];
  return [[4,5,7,6],[1,0,2,3],[5,1,3,7],[0,4,6,2],[6,7,3,2],[0,1,5,4]].map(f => f.map(v));
}
function prism(x0,x1,y0,y1,z0,z1,b=.11) {
  const p = [[x0+b,z1],[x1-b,z1],[x1,z1-b],[x1,z0+b],[x1-b,z0],[x0+b,z0],[x0,z0+b],[x0,z1-b]];
  const F = p.map(([x,z],i) => { const [X,Z] = p[(i+1)%8]; return [[x,y0,z],[X,y0,Z],[X,y1,Z],[x,y1,z]]; });
  F.push(p.map(([x,z]) => [x,y1,z]), p.map(([x,z]) => [x,y0,z]).reverse());
  return F;
}
function lathe(prof, seg = 20, capTop = true, capBottom = true, from = 0, to = Math.PI*2) {
  const F = [], at = (r,y,a) => [Math.sin(a)*r, y, Math.cos(a)*r];
  for (let i = 0; i < seg; i++) {
    const a = from + (to-from)*i/seg, b = from + (to-from)*(i+1)/seg;
    for (let k = 0; k < prof.length-1; k++) {
      const [r0,y0] = prof[k], [r1,y1] = prof[k+1];
      F.push([at(r0,y0,a), at(r0,y0,b), at(r1,y1,b), at(r1,y1,a)]);
    }
  }
  const ring = [...Array(seg)].map((_,i) => from + (to-from)*i/seg);
  if (capTop) { const [r,y] = prof[prof.length-1]; F.push(ring.map(a => at(r,y,a))); }
  if (capBottom) { const [r,y] = prof[0]; F.push(ring.map(a => at(r,y,a)).reverse()); }
  return F;
}
function solid(faces, tf, color, v, opts = {}) {
  const list = [];
  for (const f of faces) {
    const w = f.map(tf);
    const n = unit(cross(sub3(w[1],w[0]), sub3(w[w.length-1],w[0])));
    const facing = dot3(n, sub3(CAM, w[0]));
    if (facing <= 0 && !opts.double) continue;
    const z = w.reduce((a,p) => a+p[2],0)/w.length;
    list.push({ pts:w.map(p => project(p,v)), z, k:.68 + .42*Math.max(0, dot3(facing > 0 ? n : n.map(q => -q), LIGHT)) });
  }
  list.sort((a,b) => a.z - b.z);
  for (const q of list) {
    const c = shade(color, state.look.sombra === 'sim' ? q.k : 1);
    poly(q.pts, c, c, 1.2);
    if (opts.edge) poly(q.pts, null, '#14101c55', v.U*.022*state.look.contorno);
  }
}
function poseR6(pose, t) {
  const s = Math.sin(t*4), c = Math.cos(t*4), D = Math.PI/180;
  const P = { ar:[s*2,3], al:[-s*2,3], lr:[0,0], ll:[0,0], head:[Math.sin(t*1.7)*3, Math.sin(t*.9)*7, 0], turn:0, lean:0 };
  if (pose === 'explicar') { P.ar = [48+s*16, 16+c*7]; P.al = [30-s*14, 14-c*5]; }
  if (pose === 'apontar') { P.ar = [18, 108+s*3]; P.al = [4,6]; P.turn = 8; P.head[1] = 16; }
  if (pose === 'pensar') { P.ar = [118+s*3, -30]; P.al = [8,5]; P.head = [8,-8,9]; }
  if (pose === 'surpreso') { P.ar = [62, 78+s*3]; P.al = [62, 78+s*3]; P.head = [-10,0,0]; }
  if (pose === 'comemorar') { P.ar = [165+s*10, -8]; P.al = [165-s*10, -8]; }
  if (pose === 'acenar') { P.ar = [165, -16-Math.sin(t*9)*16]; P.head = [0,0,-6]; }
  if (pose === 'andar') { const w = Math.sin(t*6); P.lr = [w*34,0]; P.ll = [-w*34,0]; P.ar = [-w*36,3]; P.al = [w*36,3]; }
  if (pose === 'dancar') { const w = Math.sin(t*5); P.ar = [90+w*75, 0]; P.al = [90-w*75, 0]; P.lr = [0, Math.max(0,w)*20]; P.ll = [0, Math.max(0,-w)*20]; }
  if (pose === 'sentar') { P.lr = [90,4]; P.ll = [90,4]; }
  if (pose === 'triste') { P.ar = [-4,1]; P.al = [-4,1]; P.head = [22,0,4]; P.lean = 5; }
  if (pose === 'apresentar') { P.ar = [30, 65+s*12]; P.al = [8, 4]; P.turn = -10; }
  if (pose === 'contar') { P.ar = [85+(Math.floor(t*2)%3)*14, 6]; P.al = [50, 4]; }
  if (pose === 'concordar') { P.head = [8+Math.sin(t*7)*12, 0, 0]; P.ar = [25, 12]; }
  if (pose === 'duvida') { P.ar = [35, 40+s*6]; P.al = [35, 40+s*6]; P.head = [0, 0, 12]; }
  for (const k of ['ar','al']) P[k][1] = Math.max(0, Math.min(90, P[k][1]));
  for (const k of ['lr','ll']) P[k][1] = Math.max(0, P[k][1]);
  for (const k of ['ar','al','lr','ll','head']) P[k] = P[k].map(a => a*D);
  P.turn *= D; P.lean *= D;
  return P;
}
function drawR6(sc, t, mouth, v, logo) {
  const L = state.look, P = poseR6(sc.pose, t);
  const yaw = Math.sin(t*.6)*.16 + P.turn;
  const root = (p) => rY(add3(rX(sub3(p,[0,2,0]), P.lean), [0,2,0]), yaw);
  const joint = (pivot, rx, rz, side) => (p) => {
    const a = rx > 1 ? pivot : [0, 2, .5], b = rx > 1 ? [pivot[0], 4, 0] : pivot;
    const q = add3(rX(sub3(p,a), -rx), a);
    return add3(rZ(sub3(q,b), rz*side), b);
  };
  const limb = j => p => root(j(p));
  const arms = [['ar',1],['al',-1]].map(([k,side]) => ({ side, j: joint([side,3.5,0], P[k][0], P[k][1], side) }));
  const legs = [['lr',1],['ll',-1]].map(([k,side]) => ({ side, j: joint([0,2,0], P[k][0], P[k][1], side) }));
  v.lift = 0;
  let low = Infinity;
  for (const g of legs) for (const f of box(g.side*.5-.49, g.side*.5+.49, 0, 2, -.5, .5))
    for (const p of f) low = Math.min(low, g.j(p)[1]);
  v.lift = -low;
  const edge = L.contorno > 0;
  const [sx,sy] = project([0,-v.lift,0], v);
  oval(sx, sy, v.U*1.9, v.U*.34, '#00000045');
  const stack = (tf, x0, x1, parts) => {
    const o = tf([(x0+x1)/2,3,0]), up = unit(sub3(tf([(x0+x1)/2,4,0]), o));
    const camY = dot3(sub3(CAM,o), up);
    const ordered = camY > 0 ? parts : [...parts].reverse();
    for (const [y0,y1,color,inset] of ordered) solid(prism(x0+inset, x1-inset, y0, y1, -.5+inset, .5-inset), tf, color, v, { edge });
  };
  const sleeve = L.roupa === 'regata' ? 3.65 : ['lisa','listrada','xadrez','bolinhas','polo','social','esportiva'].includes(L.roupa) ? 3.05 : 2.45;
  const drawArm = (a) => {
    const x0 = a.side > 0 ? 1.01 : -2, x1 = a.side > 0 ? 2 : -1.01;
    stack(limb(a.j), x0, x1, [[2, sleeve, L.pele, .015], [sleeve, 4, L.camisa, 0]]);
  };
  const drawLeg = (g) => {
    const x0 = g.side > 0 ? .02 : -.99, x1 = g.side > 0 ? .99 : -.02;
    const knee = L.perna === 'shorts' ? 1.15 : .4;
    const parts = [[0,.4,L.sapato,0]];
    if (L.perna === 'shorts') parts.push([.4,knee,L.pele,.02]);
    parts.push([knee,2,L.calca,0]);
    stack(limb(g.j), x0, x1, parts);
  };
  const torso = () => {
    solid(prism(-1,1,2,4,-.5,.5), root, L.camisa, v, { edge });
    torsoDecals(root, v, logo);
    if (L.extra === 'cachecol') {
      solid(prism(-.72,.72,3.74,4.08,-.6,.62), root, L.corExtra, v, { edge });
      solid(box(.2,.55,3.0,3.75,.52,.64), root, L.corExtra, v, { edge });
    }
    if (L.extra === 'gravata') poly([[-.1,3.9],[.1,3.9],[.2,2.75],[0,2.5],[-.2,2.75]].map(([x,y]) => project(root([x,y,.52]),v)), L.corExtra);
  };
  const neck = (p) => root(add3(rZ(rY(rX(sub3(p,[0,4,0]), P.head[0]), P.head[1]), P.head[2]), [0,4,0]));
  const items = [
    { z: root([0,3,0])[2], draw: torso },
    { z: root([0,4.6,0])[2] + .35, draw: () => headR6(neck, v, sc, t, mouth) }
  ];
  for (const a of arms) items.push({ z: limb(a.j)([1.5*a.side,2.8,0])[2] - .05, draw: () => drawArm(a) });
  for (const g of legs) { const z = limb(g.j)([.5*g.side,.8,0])[2]; items.push({ z: z > .7 ? z : z-3, draw: () => drawLeg(g) }); }
  if (L.cabelo === 'longo') items.push({ z:-9, draw: () => solid(box(-.96,.96,3.35,5.05,-.78,-.3), neck, L.corCabelo, v, { edge }) });
  if (L.extra === 'capa') items.push({ z:-10, draw: () => solid([[[-1.05,3.95,-.55],[1.05,3.95,-.55],[1.6,.7,-1.1],[-1.6,.7,-1.1]]], root, L.corExtra, v, { double:true, edge }) });
  items.sort((a,b) => a.z - b.z).forEach(i => i.draw());
}
function torsoDecals(tf, v, logo) {
  const L = state.look;
  if (dot3(sub3(tf([0,3,1.5]), tf([0,3,.5])), sub3(CAM, tf([0,3,.5]))) <= 0) return;
  const F = (u,w) => project(tf([-.89+1.78*u, 4-2*w, .505]), v);
  const q = (pts, c) => poly(pts.map(([a,b]) => F(a,b)), c);
  if (L.roupa === 'listrada') for (let w = .16; w < .95; w += .26) q([[0,w],[1,w],[1,w+.12],[0,w+.12]], L.detalhe);
  if (L.roupa === 'xadrez') {
    for (let i = 0; i < 4; i++) {
      q([[i*.25,0],[i*.25+.12,0],[i*.25+.12,1],[i*.25,1]], L.detalhe);
      q([[0,i*.25],[1,i*.25],[1,i*.25+.12],[0,i*.25+.12]], L.detalhe);
    }
  }
  if (L.roupa === 'bolinhas') for (let i = 0; i < 9; i++) dot(...F((i%3)*.33+.17, Math.floor(i/3)*.33+.17), v.U*.05, L.detalhe);
  if (L.roupa === 'jaqueta') q([[.3,0],[.7,0],[.62,1],[.38,1]], L.detalhe);
  if (L.roupa === 'terno') { q([[.3,0],[.7,0],[.5,.72]], '#f4f4f6'); q([[.46,.04],[.54,.04],[.58,.55],[.5,.66],[.42,.55]], L.detalhe); }
  if (L.roupa === 'moletom') q([[.2,.62],[.8,.62],[.86,.92],[.14,.92]], shade(L.camisa,.84));
  if (L.roupa === 'regata') q([[.28,0],[.72,0],[.62,.2],[.38,.2]], L.pele);
  if (L.roupa === 'colete') q([[.28,0],[.72,0],[.62,.72],[.38,.72]], L.detalhe);
  if (L.roupa === 'social') q([[.4,0],[.6,0],[.5,.7]], '#fff');
  if (L.roupa === 'polo') q([[.4,.02],[.6,.02],[.6,.15],[.4,.15]], L.detalhe);
  if (L.roupa === 'esportiva') { q([[0,.5],[1,.5],[1,.62],[0,.62]], L.detalhe); q([[.4,0],[.6,0],[.6,.8],[.4,.8]], L.detalhe); }
  if (L.roupa === 'macacao') q([[.25,.15],[.75,.15],[.75,.9],[.25,.9]], L.detalhe);
  if (L.roupa === 'armadura') {
    q([[.2,.1],[.8,.1],[.8,.9],[.2,.9]], L.detalhe);
    for (let i = 0; i < 3; i++) line([F(.2,.3+i*.22),F(.8,.3+i*.22)], v.U*.03, shade(L.detalhe,.5));
  }
  if (L.roupa === 'pijama') for (let i = 0; i < 5; i++) dot(...F(.15+i*.17, .3), v.U*.05, L.detalhe);
  if (L.roupa === 'fantasia') for (let i = 0; i < 12; i++) dot(...F(Math.random(), Math.random()), v.U*.04, L.detalhe);
  if (L.roupa === 'lisa') line([F(.34,.02),F(.5,.14),F(.66,.02)], v.U*.07, shade(L.camisa,.7));
  if (L.roupa === 'icone' && logo) {
    const a = F(.24,.2), b = F(.76,.2), c = F(.24,.72);
    ctx.save(); ctx.transform((b[0]-a[0])/100, (b[1]-a[1])/100, (c[0]-a[0])/100, (c[1]-a[1])/100, a[0], a[1]);
    ctx.drawImage(logo,0,0,100,100); ctx.restore();
  }
}
function headR6(tf, v, sc, t, mouth) {
  const L = state.look, edge = L.contorno > 0;
  const R = .66, hat = L.chapeu, hc = L.corCabelo;
  const front = (x, y, r = R+.012) => project(tf([x, y, Math.sqrt(Math.max(0, r*r - x*x))]), v);
  const ink = '#1f1a22', U = v.U, blink = t % 3.4 < .12;
  const feature = (pts, w, c = ink) => line(pts.map(([x,y]) => front(x,y)), U*w, c);
  const disc = (cx, cy, rx, ry, c) => poly([...Array(16)].map((_,i) => front(cx + Math.cos(i/16*6.283)*rx, cy + Math.sin(i/16*6.283)*ry, R+.02)), c);
  const wide = sc.pose === 'surpreso' ? 1.3 : 1;
  if (['longo','curto','topete','coque','rabo'].includes(L.cabelo)) solid(lathe([[.7,4.45],[.71,5.1]], 14, false, false, Math.PI*.55, Math.PI*1.45), tf, hc, v, { double:true });
  solid(lathe([[.46,4.0],[.62,4.07],[R,4.2],[R,5.05],[.62,5.18],[.46,5.25]], 22), tf, L.pele, v);
  for (const d of [-1,1]) {
    const ex = d*.23, ey = 4.74;
    if (blink || L.olhos === 'felizes') feature([[ex-.09,ey-.02],[ex,ey+.08],[ex+.09,ey-.02]], .055);
    else if (L.olhos === 'anime') { disc(ex,ey,.11*wide,.15*wide,'#fff'); disc(ex,ey-.01,.08*wide,.12*wide,'#3b4fd8'); disc(ex,ey-.02,.045,.07,ink); }
    else if (L.olhos === 'grandes') { disc(ex,ey,.12*wide,.13*wide,'#fff'); disc(ex,ey,.06,.07,ink); }
    else disc(ex,ey,.065*wide,.11*wide,ink);
    feature([[ex-.11,4.95],[ex+.11,4.95]], .045, shade(hc,.6));
  }
  if (mouth > .08) { disc(0,4.4,.14,.04+mouth*.13,'#5c1a26'); if (mouth > .35) disc(0,4.36-mouth*.05,.09,.04,'#e8637a'); }
  else if (sc.pose === 'triste') feature([[-.18,4.35],[0,4.44],[.18,4.35]], .055);
  else if (sc.pose === 'surpreso') disc(0,4.4,.08,.1,'#5c1a26');
  else if (L.rosto === 'serio') feature([[-.16,4.42],[.16,4.42]], .055);
  else if (L.rosto === 'dentes') poly([[-.22,4.48],[.22,4.48],[.14,4.34],[0,4.3],[-.14,4.34]].map(([x,y]) => front(x,y)), '#fff', ink, U*.045);
  else feature([[-.22,4.48],[-.12,4.4],[0,4.37],[.12,4.4],[.22,4.48]], .055);
  if (L.rosto === 'corado') { disc(-.4,4.52,.1,.055,'#ff6f8c88'); disc(.4,4.52,.1,.055,'#ff6f8c88'); }
  const cap = [[.7,4.98],[.7,5.16],[.56,5.33],[.3,5.4]];
  if (['curto','topete','longo','coque','rabo'].includes(L.cabelo)) solid(lathe(cap, 18, true, false), tf, hc, v);
  if (L.cabelo === 'longo') for (const d of [-1,1]) solid(box(d*.72-.11, d*.72+.11, 4.0, 5.05, -.2, .3), tf, hc, v, { edge });
  if (hat === 'nenhum') {
    if (L.cabelo === 'topete') solid(box(-.45,.5,5.22,5.55,.05,.68), tf, hc, v, { edge });
    if (L.cabelo === 'moicano') for (let i = 0; i < 6; i++) solid(box(-.13,.13,5.2,5.55+Math.sin(i/5*Math.PI)*.3,-.55+i*.2,-.32+i*.2), tf, hc, v, { edge });
    if (L.cabelo === 'coque') dot(...front(0,5.55,-.25), U*.34, hc);
  }
  if (L.cabelo === 'cacheado') {
    const curls = [];
    for (let i = 0; i < 12; i++) { const a = i/12*6.283; curls.push([Math.sin(a)*.58, 5.12 + (Math.cos(a) < 0 ? -.18 : .06), Math.cos(a)*.58, .25]); }
    curls.sort((a,b) => tf(a)[2] - tf(b)[2]).forEach(([x,y,z,r]) => dot(...front(x,y), U*r, hc));
  }
  if (L.cabelo === 'afro') [[0,5.45,0,.55],[-.55,5.2,-.1,.45],[.55,5.2,-.1,.45],[0,5.15,-.55,.5]].forEach(([x,y,z,r]) => dot(...front(x,y), U*r, hc));
  if (L.cabelo === 'espetado') for (const [x,z] of [[-.35,.3],[0,.4],[.35,.3],[-.3,-.15],[.3,-.15]]) solid(lathe([[.2,5.3],[.01,5.85]], 8), (p) => tf(add3(p,[x,0,z])), hc, v);
  const c = L.corChapeu;
  if (hat === 'bone') { solid(lathe([[.71,5.0],[.7,5.2],[.52,5.45],[.22,5.55]], 18), tf, c, v); }
  if (hat === 'cartola') { solid(lathe([[1.0,5.08],[1.0,5.18]], 18), tf, c, v); solid(lathe([[.6,5.18],[.64,6.15]], 18), tf, c, v); }
  if (hat === 'gorro') { solid(lathe([[.72,4.99],[.72,5.2]], 18,false), tf, shade(c,.75), v); solid(lathe([[.69,5.2],[.6,5.5],[.36,5.72],[.1,5.8]], 18), tf, c, v); }
  if (hat === 'festa') { solid(lathe([[.5,5.18],[.04,6.25]], 14), tf, c, v); }
  if (hat === 'chef') { solid(lathe([[.66,5.08],[.66,5.55]], 18), tf, '#f4f4f6', v); }
  if (hat === 'capacete') { solid(lathe([[.82,4.98],[.8,5.25],[.62,5.52],[.3,5.66]], 18), tf, c, v); }
  if (hat === 'palha') { solid(lathe([[1.25,5.06],[1.22,5.13]], 18), tf, '#e2b65c', v); solid(lathe([[.66,5.13],[.58,5.6],[.4,5.7]], 18), tf, '#ecc572', v); }
  if (hat === 'coroa') solid(lathe([[.58,5.2],[.66,5.5]], 18, false), tf, '#ffcb2e', v);
  if (hat === 'fones') for (const d of [-1,1]) solid(box(d*.76-.14, d*.76+.14, 4.45, 5.05, -.26, .26), tf, c, v, { edge });
  if (['coracao','estrela'].includes(L.oculos)) for (const d of [-1,1]) poly(lens(L.oculos, d*.25, 4.74, .23).map(([x,y]) => front(x,y)), L.oculos === 'coracao' ? '#ff4f7bdd' : '#ffd23fdd', '#14141c', U*.035);
  else if (L.oculos !== 'nenhum') {
    const frame = L.oculos === 'nerd' ? '#2a1a14' : L.oculos === 'redondo' ? '#c99a2e' : '#14141c';
    for (const d of [-1,1]) {
      const shape = [...Array(20)].map((_,i) => { const a = i/20*6.283;
        return front(d*.25 + Math.cos(a)*.19, 4.74 + Math.sin(a)*(L.oculos === 'redondo' ? .19 : .14)); });
      poly(shape, L.oculos === 'escuro' ? '#11131cee' : '#bfe6ff33', frame, U*(L.oculos === 'nerd' ? .09 : .05));
    }
    line([front(-.07,4.77), front(0,4.8), front(.07,4.77)], U*.05, frame);
  }
}
const lens = (kind, x, y, r) => [...Array(20)].map((_,i) => {
  const a = i/20*Math.PI*2;
  if (kind === 'estrela') { const k = i%4 === 0 ? 1.15 : i%2 ? .75 : .55; return [x + Math.sin(a)*r*k, y + Math.cos(a)*r*k]; }
  return [x + Math.sin(a)**3*r, y + (13*Math.cos(a)-5*Math.cos(2*a)-2*Math.cos(3*a)-Math.cos(4*a))/16*r];
});
function drawSimple2D(sc, t, mouth, v) {
  const L = state.look;
  const U = v.U;
  const pose = poseR6(sc.pose, t);
  const cx = v.cx, hipY = v.base - U*1.4;
  oval(cx, v.base, U*1.6, U*.26, '#00000040');
  const lw = U*.11, ink = L.tinta;
  const stick = state.style === 'stick' || state.style === 'neon' || state.style === 'lousa';
  if (state.style === 'neon') { ctx.shadowColor = '#3df5ff'; ctx.shadowBlur = U*.3; }
  const limb = (pts, w, c) => { if (lw) line(pts, w + lw*1.5, ink); line(pts, w, c); };
  const legLen = U*1.1, armLen = U*.9, torsoH = U*1.85, torsoW = U*1.6*L.largura;
  for (const [side, key] of [[1,'lr'],[-1,'ll']]) {
    const a1 = pose[key][0];
    const ex = cx + side*torsoW*.28 + Math.sin(a1)*legLen*.5;
    const ey = hipY + Math.cos(a1)*legLen;
    const fx = ex + Math.sin(a1+pose[key][1])*legLen*.5;
    const fy = ey + Math.cos(a1+pose[key][1])*legLen*.5;
    limb([[cx+side*torsoW*.28, hipY], [ex, ey], [fx, fy]], U*.42, L.calca);
    rrect(fx - U*.25, fy - U*.1, U*.5, U*.26, U*.12, L.sapato, ink, lw*.6);
  }
  if (!stick) rrect(cx - torsoW/2, hipY - torsoH, torsoW, torsoH, U*.2, L.camisa, ink, lw);
  else line([[cx, hipY], [cx, hipY - torsoH]], U*.17, ink);
  for (const [side, key] of [[1,'ar'],[-1,'al']]) {
    const a1 = pose[key][0];
    const ex = cx + side*torsoW*.5 + Math.sin(a1)*armLen*.5;
    const ey = hipY - torsoH + U*.3 + Math.cos(a1)*armLen*.5;
    const fx = ex + Math.sin(a1+pose[key][1])*armLen*.5;
    const fy = ey + Math.cos(a1+pose[key][1])*armLen*.5;
    limb([[cx+side*torsoW*.5, hipY - torsoH + U*.3], [ex, ey], [fx, fy]], U*.32, L.pele);
    dot(fx, fy, U*.2, L.pele);
  }
  const headR = U*.98*L.cabeca;
  const headY = hipY - torsoH - headR*.8;
  ctx.save(); ctx.translate(cx, headY);
  dot(0, 0, headR, L.pele);
  if (lw) { ctx.strokeStyle = ink; ctx.lineWidth = lw; ctx.beginPath(); ctx.arc(0,0,headR,0,7); ctx.stroke(); }
  ctx.beginPath(); ctx.arc(0, 0, headR*1.06, Math.PI*1.05, Math.PI*1.95); ctx.closePath();
  ctx.fillStyle = L.corCabelo; ctx.fill();
  if (lw) { ctx.strokeStyle = ink; ctx.lineWidth = lw; ctx.stroke(); }
  for (const d of [-1,1]) {
    if (L.olhos === 'anime') { dot(d*headR*.35, -headR*.1, headR*.18, '#fff'); dot(d*headR*.35, -headR*.08, headR*.12, '#3b4fd8'); dot(d*headR*.35, -headR*.08, headR*.06, '#000'); }
    else if (L.olhos === 'grandes') { dot(d*headR*.35, -headR*.1, headR*.2, '#fff'); dot(d*headR*.35, -headR*.1, headR*.09, ink); }
    else oval(d*headR*.35, -headR*.1, headR*.09, headR*.14, ink);
  }
  if (mouth > .1) dot(0, headR*.35, headR*.2*(0.5+mouth), '#5c1a26');
  else line([[-headR*.2, headR*.32], [0, headR*.4], [headR*.2, headR*.32]], headR*.07, ink);
  if (L.chapeu !== 'nenhum') {
    const c = L.corChapeu;
    if (L.chapeu === 'bone') { ctx.beginPath(); ctx.arc(0, -headR*.4, headR*.95, Math.PI, 0); ctx.closePath(); ctx.fillStyle = c; ctx.fill(); }
    else if (L.chapeu === 'cartola') { rect(-headR*.6, -headR*1.95, headR*1.2, headR*1.3, c); rect(-headR*1.1, -headR*.85, headR*2.2, headR*.22, c); }
    else if (L.chapeu === 'coroa') { poly([[-headR*.7,-headR*.7],[-headR*.8,-headR*1.5],[-headR*.35,-headR*1.1],[0,-headR*1.7],[headR*.35,-headR*1.1],[headR*.8,-headR*1.5],[headR*.7,-headR*.7]], '#ffcb2e'); }
    else if (L.chapeu === 'festa') { poly([[-headR*.5,-headR*.8],[0,-headR*2.1],[headR*.5,-headR*.8]], c); }
  }
  ctx.restore();
  ctx.shadowBlur = 0;
}
function drawCharacter(sc, t, mouth, v, logo) {
  if (state.style === 'r6' || state.style === 'r15') drawR6(sc, t, mouth, v, logo);
  else drawSimple2D(sc, t, mouth, v);
}
function drawBg(kind, t, W, H) {
  const floor = H*.74;
  const G = { sala:['#8f7ac4','#b7a2e0'], cidade:['#ff8f6b','#ffd0a1'], espaco:['#070920','#2a2266'],
    natureza:['#62bff0','#d4f3ff'], laboratorio:['#8fd3cc','#d5f1ee'], oceano:['#1a93c2','#06395a'],
    praia:['#59c3f3','#ffe9bf'], noite:['#070a1f','#2a2f6b'] }[kind] || ['#333','#555'];
  const g = ctx.createLinearGradient(0,0,0,floor); g.addColorStop(0,G[0]); g.addColorStop(1,G[1]);
  rect(0,0,W,H,g);
  dot(W*.8, H*.13, H*.06, '#ffe372');
  for (let i = 0; i < 3; i++) { const x = ((i*.4 + t*.02) % 1.4 - .2) * W; dot(x, H*(.1+i*.06), H*.04, '#ffffffdd'); }
  rect(0, floor, W, H-floor, kind === 'oceano' ? '#06395a' : '#59b25a');
}

/* ==========================================================================
   PARTE 16 — LEGENDA
   ========================================================================== */
function drawCaption(sc, t, dt) {
  if (state.legenda === 'nao' || !sc.narration) return;
  const W = cv.width, H = cv.height;
  const words = sc.narration.split(/\s+/).filter(Boolean);
  if (!words.length) return;
  const totalDur = sc.duration || 3;
  const perWord = totalDur / Math.max(1, words.length);
  const idx = Math.min(words.length-1, Math.floor(dt / perWord));
  const size = Math.round(W*.062);
  ctx.font = `800 ${size}px "Baloo 2", Manrope, sans-serif`;
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  const start = Math.max(0, idx-2);
  const line = words.slice(start, idx+3).join(' ');
  const y = H - size*1.8;
  ctx.lineWidth = size*.15; ctx.strokeStyle = '#000'; ctx.strokeText(line, W/2, y);
  ctx.fillStyle = state.cap; ctx.fillText(line, W/2, y);
  if (words[idx]) {
    const pre = words.slice(start, idx).join(' ');
    const preW = pre ? ctx.measureText(pre + ' ').width : 0;
    const wW = ctx.measureText(words[idx]).width;
    const total = ctx.measureText(line).width;
    const left = W/2 - total/2 + preW;
    ctx.fillStyle = state.hl;
    ctx.strokeText(words[idx], left + wW/2, y);
    ctx.fillText(words[idx], left + wW/2, y);
  }
  if (state.wm) {
    ctx.font = `600 ${Math.round(W*.035)}px Manrope, sans-serif`;
    ctx.fillStyle = '#ffffffaa'; ctx.textAlign = 'right'; ctx.textBaseline = 'top';
    ctx.fillText(state.wm, W - W*.04, W*.04);
  }
}

/* ==========================================================================
   PARTE 17 — RENDER LOOP
   ========================================================================== */
function sceneIndexAt(t) {
  let acc = 0;
  for (let i = 0; i < scenes.length; i++) { acc += scenes[i].duration || 3; if (t < acc) return i; }
  return Math.max(0, scenes.length - 1);
}
function sceneLocalTime(t) {
  let acc = 0;
  for (const sc of scenes) { if (t < acc + (sc.duration||3)) return t - acc; acc += sc.duration||3; }
  return 0;
}
async function draw(t) {
  if (!scenes.length) {
    ctx.fillStyle = '#111'; ctx.fillRect(0,0,cv.width,cv.height);
    ctx.fillStyle = '#555'; ctx.font = `600 ${Math.round(cv.height*.04)}px Manrope`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText('VidMaker — crie um vídeo na aba Criar', cv.width/2, cv.height/2);
    return;
  }
  const idx = sceneIndexAt(t);
  const sc = scenes[idx];
  const localT = sceneLocalTime(t);
  const W = cv.width, H = cv.height;
  if (sc.engine === 'three' && sc.scene3d) {
    if (current3DSceneIdx !== idx || !sc._built) {
      sc._built = true;
      current3DSceneIdx = idx;
      status('Construindo cena 3D...');
      try { await buildObbyScene(sc.scene3d); } catch (e) { console.error(e); }
      status('');
    }
    draw3D(t);
  } else {
    if (sc.bgImg) ctx.drawImage(sc.bgImg, 0, 0, W, H);
    else drawBg(sc.scene2d?.cenario || 'sala', t, W, H);
    const v = { cx: W/2, base: H*.92, U: Math.min(W,H)*.16, lift: 0 };
    drawCharacter(sc, localT, .2 + Math.sin(localT*8)*.15, v, sc.iconImg);
    if (sc.iconImg) ctx.drawImage(sc.iconImg, W*.78, H*.15, W*.16, W*.16);
  }
  drawCaption(sc, t, localT);
}
function totalDuration() { return scenes.reduce((s,c) => s + (c.duration||3), 0); }
function fmt(s) { const m = Math.floor(s/60), sec = Math.floor(s%60); return m + ':' + String(sec).padStart(2,'0'); }
function frame(now) {
  if (!playing) return;
  const t = (now - startedAt) / 1000 + offset;
  const total = totalDuration();
  if (t >= total) { stop(); return; }
  $('#seek').value = Math.round(t / total * 1000);
  $('#time').textContent = fmt(t) + ' / ' + fmt(total);
  draw(t).catch(console.error);
  raf = requestAnimationFrame(frame);
}
function buildAudioBuffer() {
  if (!audioPCM) { buffer = null; return; }
  if (!actx) actx = new (window.AudioContext || window.webkitAudioContext)();
  buffer = actx.createBuffer(1, audioPCM.length, audioSR);
  buffer.copyToChannel(audioPCM, 0);
}
function play() {
  if (!scenes.length) return;
  if (!buffer) buildAudioBuffer();
  if (buffer) {
    if (!actx) actx = new (window.AudioContext || window.webkitAudioContext)();
    sourceNode = actx.createBufferSource(); sourceNode.buffer = buffer;
    sourceNode.connect(actx.destination);
    sourceNode.start(0, offset);
  }
  startedAt = performance.now();
  playing = true;
  $('#play').innerHTML = '<svg class="i"><use href="#i-pause"/></svg>';
  raf = requestAnimationFrame(frame);
}
function stop() {
  playing = false; cancelAnimationFrame(raf);
  if (sourceNode) { try { sourceNode.stop(); } catch (e) {} sourceNode = null; }
  offset = 0;
  $('#play').innerHTML = '<svg class="i"><use href="#i-play"/></svg>';
  $('#seek').value = 0; $('#time').textContent = '0:00';
  draw(0).catch(console.error);
}
function enablePlayback() {
  $('#play').disabled = false; $('#seek').disabled = false; $('#export').disabled = false;
  $('#play').innerHTML = '<svg class="i"><use href="#i-play"/></svg>';
  draw(0).catch(console.error);
}
$('#play').addEventListener('click', () => { playing ? stop() : play(); });
$('#seek').addEventListener('input', (e) => {
  const total = totalDuration(); offset = e.target.value / 1000 * total;
  if (playing) { try { sourceNode?.stop(); } catch (e) {} play(); }
  else draw(offset).catch(console.error);
});

/* ==========================================================================
   PARTE 18 — EXPORTAR
   ========================================================================== */
$('#export').addEventListener('click', async () => {
  if (!scenes.length) return;
  if (playing) stop();
  recording = true; recChunks = [];
  const stream = cv.captureStream(30);
  const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp9') ? 'video/webm;codecs=vp9' : 'video/webm';
  recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 4_000_000 });
  recorder.ondataavailable = e => { if (e.data.size) recChunks.push(e.data); };
  recorder.onstop = () => {
    const blob = new Blob(recChunks, { type:'video/webm' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = 'vidmaker.webm'; a.click();
    recording = false;
  };
  recorder.start();
  status('Gravando...');
  const total = totalDuration(); const fps = 30; const frameMs = 1000/fps;
  const startT = performance.now();
  const loop = async () => {
    const t = (performance.now() - startT) / 1000;
    if (t >= total) { recorder.stop(); status(''); return; }
    try { await draw(t); } catch (e) {}
    setTimeout(loop, frameMs);
  };
  loop();
});

/* ==========================================================================
   PARTE 19 — UI: NAVEGAÇÃO
   ========================================================================== */
$$('#nav button').forEach(b => b.addEventListener('click', () => {
  $$('#nav button').forEach(x => x.classList.remove('on'));
  b.classList.add('on');
  $$('.tab').forEach(t => t.classList.remove('on'));
  $('#t-' + b.dataset.t).classList.add('on');
}));
$$('#mode button').forEach(b => b.addEventListener('click', () => {
  $$('#mode button').forEach(x => x.classList.remove('on'));
  b.classList.add('on'); state.mode = b.dataset.v;
  $('#prompt').hidden = state.mode !== 'ia';
  $('#script').hidden = state.mode !== 'texto';
}));
$$('#engine button').forEach(b => b.addEventListener('click', () => {
  $$('#engine button').forEach(x => x.classList.remove('on'));
  b.classList.add('on'); state.engine = b.dataset.v; saveState();
}));
$$('#aspect button').forEach(b => b.addEventListener('click', () => {
  $$('#aspect button').forEach(x => x.classList.remove('on'));
  b.classList.add('on'); state.aspect = b.dataset.v;
  resizeCanvas(); saveState();
}));
function resizeCanvas() {
  const s = $('#screen').getBoundingClientRect();
  let w, h;
  if (state.aspect === '9:16') { h = Math.min(s.height, s.width*16/9); w = h*9/16; }
  else { w = Math.min(s.width, s.height*16/9); h = w*9/16; }
  cv.width = state.res === '1080' ? (state.aspect === '9:16' ? 1080 : 1920) : (state.aspect === '9:16' ? 720 : 1280);
  cv.height = state.res === '1080' ? (state.aspect === '9:16' ? 1920 : 1080) : (state.aspect === '9:16' ? 1280 : 720);
  cv.style.width = w + 'px'; cv.style.height = h + 'px';
  if (threeCamera) { threeCamera.aspect = cv.width/cv.height; threeCamera.updateProjectionMatrix(); }
  draw(offset).catch(console.error);
}
window.addEventListener('resize', resizeCanvas);

/* ==========================================================================
   PARTE 20 — CONTROLES DO BONECO
   ========================================================================== */
const STYLES_EL = $('#styles');
STYLES.forEach(s => {
  const b = document.createElement('button');
  b.textContent = s.label; b.dataset.v = s.id;
  if (state.style === s.id) b.classList.add('on');
  b.addEventListener('click', () => {
    $$('#styles button').forEach(x => x.classList.remove('on'));
    b.classList.add('on'); state.style = s.id; saveState(); draw(offset).catch(console.error);
  });
  STYLES_EL.appendChild(b);
});
const PRESETS_EL = $('#presets');
PRESETS.forEach(p => {
  const b = document.createElement('button');
  b.textContent = p.name;
  b.addEventListener('click', () => {
    Object.assign(state.look, p.look); saveState();
    syncLookUI(); draw(offset).catch(console.error);
  });
  PRESETS_EL.appendChild(b);
});
function buildSwatch(id, field) {
  const colors = ['#ffcc99','#e0a378','#d69a73','#b07850','#8a5c3e','#5c3a24','#ffd7a8','#ffe0bd',
    '#ffffff','#111111','#e5484d','#ff6f8c','#ffc53d','#4caf50','#2f7de1','#7c6cff','#6a1b9a','#e0e0e0'];
  const el = $(id); if (!el) return; el.innerHTML = '';
  for (const c of colors) {
    const b = document.createElement('button');
    b.style.setProperty('--c', c); b.dataset.c = c;
    if (state.look[field] === c) b.classList.add('on');
    b.addEventListener('click', () => {
      state.look[field] = c; saveState();
      [...el.children].forEach(x => { if (x.dataset) x.classList.toggle('on', x.dataset.c === c); });
      draw(offset).catch(console.error);
    });
    el.appendChild(b);
  }
  const custom = document.createElement('input');
  custom.type = 'color'; custom.value = state.look[field];
  custom.addEventListener('input', (e) => { state.look[field] = e.target.value; saveState(); draw(offset).catch(console.error); });
  el.appendChild(custom);
}
function syncLookUI() {
  buildSwatch('#sw-pele', 'pele');
  buildSwatch('#sw-cabelo', 'corCabelo');
  buildSwatch('#sw-camisa', 'camisa');
  buildSwatch('#sw-calca', 'calca');
  buildSwatch('#sw-detalhe', 'detalhe');
  buildSwatch('#sw-extra', 'corExtra');
  buildSwatch('#sw-chapeu', 'corChapeu');
  $('#cabelo').value = state.look.cabelo;
  $('#roupa').value = state.look.roupa;
  $('#perna').value = state.look.perna;
  $('#gola').value = state.look.gola;
  $('#extra').value = state.look.extra;
  $('#oculos').value = state.look.oculos;
  $('#chapeu').value = state.look.chapeu;
  $('#rosto').value = state.look.rosto;
  $('#olhos').value = state.look.olhos;
  $('#cabeca').value = state.look.cabeca;
  $('#largura').value = state.look.largura;
  $('#bracos').value = state.look.bracos;
  $('#pernas').value = state.look.pernas;
}
syncLookUI();
['cabelo','roupa','perna','gola','extra','oculos','chapeu','rosto','olhos'].forEach(id => {
  const el = $('#' + id);
  if (el) el.addEventListener('change', () => { state.look[id] = el.value; saveState(); draw(offset).catch(console.error); });
});
['cabeca','largura','bracos','pernas'].forEach(id => {
  const el = $('#' + id);
  if (el) el.addEventListener('input', () => { state.look[id] = parseFloat(el.value); saveState(); draw(offset).catch(console.error); });
});

/* ==========================================================================
   PARTE 21 — CONTROLES DO MUNDO
   ========================================================================== */
$('#legenda').addEventListener('change', e => { state.legenda = e.target.value; saveState(); draw(offset).catch(console.error); });
$('#cap').addEventListener('input', e => { state.cap = e.target.value; saveState(); draw(offset).catch(console.error); });
$('#hl').addEventListener('input', e => { state.hl = e.target.value; saveState(); draw(offset).catch(console.error); });
$('#wm').addEventListener('input', e => { state.wm = e.target.value; saveState(); draw(offset).catch(console.error); });
$('#res').addEventListener('change', e => { state.res = e.target.value; saveState(); resizeCanvas(); });
$('#bgSource').value = state.bgSource;

/* ==========================================================================
   PARTE 22 — CONTROLES DO SOM
   ========================================================================== */
const VOICE_EL = $('#voice');
BASE_VOICES.forEach(v => {
  const o = document.createElement('option');
  o.value = v.path; o.textContent = v.label;
  if (state.voice === v.path) o.selected = true;
  VOICE_EL.appendChild(o);
});
VOICE_EL.addEventListener('change', e => { state.voice = e.target.value; saveState(); });
$('#speed').addEventListener('input', e => { state.speed = parseFloat(e.target.value); saveState(); });
$('#pitch').addEventListener('input', e => { state.pitch = parseFloat(e.target.value); saveState(); });
$('#music').addEventListener('change', e => { state.music = e.target.value; saveState(); });

/* ==========================================================================
   PARTE 23 — CONTROLES DA IA
   ========================================================================== */
const PROV_EL = $('#prov'), MODEL_EL = $('#model');
Object.entries(API_PROVIDERS).forEach(([k, cfg]) => {
  const o = document.createElement('option');
  o.value = k; o.textContent = cfg.name;
  if (state.activeProvider === k) o.selected = true;
  PROV_EL.appendChild(o);
});
function syncModels() {
  const cfg = API_PROVIDERS[state.activeProvider];
  MODEL_EL.innerHTML = '';
  cfg.models.forEach(m => {
    const o = document.createElement('option');
    o.value = m.id; o.textContent = m.name;
    if ((state.selectedModels[state.activeProvider] || cfg.defaultModel) === m.id) o.selected = true;
    MODEL_EL.appendChild(o);
  });
  $('#hint').textContent = cfg.hint || '';
  $('#key').value = state.apiKeys[state.activeProvider] || '';
}
PROV_EL.addEventListener('change', e => { state.activeProvider = e.target.value; saveState(); syncModels(); });
MODEL_EL.addEventListener('change', e => { state.selectedModels[state.activeProvider] = e.target.value; saveState(); });
$('#key').addEventListener('input', e => { state.apiKeys[state.activeProvider] = e.target.value; saveState(); });
syncModels();

/* ==========================================================================
   PARTE 24 — RENDERIZAR CENAS (com select de fundo: local + repo)
   ========================================================================== */
function renderScenes() {
  const box = $('#scenes'); box.innerHTML = '';
  $('#cenas-empty').hidden = scenes.length > 0;
  $('#redo').hidden = scenes.length === 0;
  scenes.forEach((sc, i) => {
    const card = document.createElement('div');
    card.className = 'card scene';
    const engineLabel = sc.engine === 'three' ? '3D Obby' : '2D';
    card.innerHTML = `
      <header>
        <span><b>Cena ${i+1}</b> · ${engineLabel}</span>
        <button class="icon" data-a="up" aria-label="Subir">↑</button>
        <button class="icon" data-a="down" aria-label="Descer">↓</button>
        <button class="icon" data-a="del" aria-label="Remover">×</button>
      </header>
      <textarea rows="2" data-f="narration" placeholder="Narração">${(sc.narration||'').replace(/</g,'&lt;')}</textarea>
      <div class="row">
        <select data-f="engine">
          <option value="vector"${sc.engine==='vector'?' selected':''}>2D vetorial</option>
          <option value="three"${sc.engine==='three'?' selected':''}>3D Obby</option>
        </select>
        <select data-f="pose">
          ${['explicar','apontar','pensar','surpreso','comemorar','andar','acenar','dancar','sentar','triste','apresentar','contar','concordar','duvida'].map(p => `<option value="${p}"${sc.pose===p?' selected':''}>${p}</option>`).join('')}
        </select>
      </div>
      ${sc.engine==='vector' ? `
        <label>Fundo da cena
          <select data-f="bgPick">
            <option value="">— escolher —</option>
            <optgroup label="Minha galeria" id="opt-local-${i}"></optgroup>
            <optgroup label="Comunidade" id="opt-repo-${i}"></optgroup>
          </select>
        </label>
      ` : ''}
    `;
    card.querySelectorAll('[data-a]').forEach(b => b.addEventListener('click', () => {
      const a = b.dataset.a;
      if (a === 'del') scenes.splice(i,1);
      else if (a === 'up' && i > 0) [scenes[i-1], scenes[i]] = [scenes[i], scenes[i-1]];
      else if (a === 'down' && i < scenes.length-1) [scenes[i+1], scenes[i]] = [scenes[i], scenes[i+1]];
      renderScenes(); draw(0).catch(console.error);
    }));
    card.querySelectorAll('[data-f]').forEach(el => el.addEventListener('input', async () => {
      const f = el.dataset.f;
      if (f === 'narration') { sc.narration = el.value; draw(0).catch(console.error); }
      else if (f === 'engine') { sc.engine = el.value; sc._built = false; current3DSceneIdx = -1; renderScenes(); }
      else if (f === 'pose') { sc.pose = el.value; draw(0).catch(console.error); }
      else if (f === 'bgPick') {
        sc.bgPick = el.value || '';
        sc.bgImg = null;
        try {
          if (sc.bgPick.startsWith('local:')) sc.bgImg = await getGalleryBitmap(sc.bgPick.slice(6));
          else if (sc.bgPick.startsWith('repo:')) {
            const item = repoState.items.find(x => x.id === sc.bgPick);
            if (item) sc.bgImg = await loadRepoBg(item);
          }
        } catch (e) { console.warn(e); }
        draw(0).catch(console.error);
      }
    }));
    if (sc.engine === 'vector') {
      const sel = card.querySelector('[data-f="bgPick"]');
      const optL = card.querySelector('#opt-local-'+i);
      const optR = card.querySelector('#opt-repo-'+i);
      listGallery().then(items => {
        for (const it of items) {
          const o = document.createElement('option');
          o.value = 'local:' + it.id; o.textContent = it.name;
          if (sc.bgPick === o.value) o.selected = true;
          optL.appendChild(o);
        }
      });
      for (const it of repoState.items) {
        const o = document.createElement('option');
        o.value = it.id; o.textContent = it.name;
        if (sc.bgPick === it.id) o.selected = true;
        optR.appendChild(o);
      }
    }
    box.appendChild(card);
  });
}
$('#redo').addEventListener('click', makeVideo);

/* ==========================================================================
   PARTE 25 — PICKER DE ÍCONE
   ========================================================================== */
$('#qgo').addEventListener('click', doIconSearch);
$('#q').addEventListener('keydown', e => { if (e.key === 'Enter') doIconSearch(); });
$('#qclose').addEventListener('click', () => $('#picker').close());
$('#noicon').addEventListener('click', () => $('#picker').close());
async function doIconSearch() {
  const q = $('#q').value.trim();
  if (!q) return;
  $('#gridmsg').textContent = 'Buscando...';
  $('#grid').innerHTML = '';
  try {
    const list = await searchIcons(q);
    $('#gridmsg').textContent = list.length ? list.length + ' resultados' : 'Nada encontrado';
    for (const id of list) {
      const b = document.createElement('button');
      const img = document.createElement('img');
      img.src = `${ICONIFY}/${id.split(':')[0]}/${id.split(':')[1]}.svg?height=128`;
      img.alt = id;
      b.appendChild(img);
      b.addEventListener('click', () => $('#picker').close());
      $('#grid').appendChild(b);
    }
  } catch (e) { $('#gridmsg').textContent = 'Erro: ' + e.message; }
}

/* ==========================================================================
   PARTE 26 — INIT
   ========================================================================== */
resizeCanvas();
draw(0).catch(console.error);