'use strict';

/* ============================================================================
 * 1. WORKER DE SÍNTESE VOCAL PIPER NEURAL (OFFLINE & LOCAL)
 * ========================================================================== */
function piperWorkerMain() {
  const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  const PHON = 'https://cdn.jsdelivr.net/npm/@diffusionstudio/piper-wasm@1.0.0/build/piper_phonemize';
  const HF = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/';
  let loaded = null, phonFiles = null, ready = false;

  const report = (id, text, value) => postMessage({ id, type: 'progress', text, value });

  function openDB() {
    return new Promise((res) => {
      try {
        const r = indexedDB.open('vidmaker-models', 1);
        r.onupgradeneeded = () => r.result.createObjectStore('files');
        r.onsuccess = () => res(r.result);
        r.onerror = () => res(null);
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
    if (!resp.ok) throw new Error('Falha ao baixar ' + label + ' (HTTP ' + resp.status + ')');
    const total = +resp.headers.get('content-length') || 0;
    const reader = resp.body.getReader(), parts = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); got += value.length;
      report(id, 'Carregando ' + label + ': ' + (got / 1048576).toFixed(1) + ' MB', total ? got / total : null);
    }
    const blob = new Blob(parts);
    if (db) try { db.transaction('files', 'readwrite').objectStore('files').put(blob, url); } catch (e) {}
    return blob;
  }

  async function loadPhonemizer(id) {
    if (!ready) {
      report(id, 'Iniciando motor neural...', null);
      importScripts(ORT + 'ort.min.js', PHON + '.js');
      ort.env.wasm.wasmPaths = ORT;
      ort.env.wasm.numThreads = 1;
      ready = true;
    }
    if (!phonFiles) {
      const wasm = await cached(PHON + '.wasm', id, 'WASM de Fonemas');
      const data = await cached(PHON + '.data', id, 'Dicionário Fonético');
      phonFiles = {
        wasm: URL.createObjectURL(new Blob([wasm], { type: 'application/wasm' })),
        data: URL.createObjectURL(data)
      };
    }
  }

  async function loadModel(url, id) {
    if (loaded && loaded.url === url) return loaded.session;
    if (loaded) { await loaded.session.release?.(); loaded = null; }
    const model = await (await cached(url, id, 'Voz Neural')).arrayBuffer();
    report(id, 'Preparando modelo de fala...', null);
    loaded = { url, session: await ort.InferenceSession.create(model) };
    return loaded.session;
  }

  function join(parts, sr) {
    const audio = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
    let o = 0;
    for (const p of parts) { audio.set(p, o); o += p.length; }
    return { audio, sr };
  }

  async function phonemize(texts, lang) {
    const lines = [];
    const mod = await createPiperPhonemize({
      print: (s) => { if (s[0] === '{') lines.push(JSON.parse(s)); },
      printErr: () => {},
      locateFile: (f) => f.endsWith('.wasm') ? phonFiles.wasm : f.endsWith('.data') ? phonFiles.data : f
    });
    try {
      mod.callMain(['-l', lang, '--input', JSON.stringify(texts.map((text) => ({ text }))), '--espeak_data', '/espeak-ng-data']);
    } catch (e) { if (!lines.length) throw e; }
    return lines;
  }

  async function synth({ id, path, chunks, noise, noiseW, speaker, lengthScale }) {
    await loadPhonemizer(id);
    const url = encodeURI(HF + path);
    const config = JSON.parse(await (await cached(url + '.json', id, 'Config')).text());
    const session = await loadModel(url, id);
    const sr = config.audio.sample_rate;
    const parts = [], lens = [];
    let done = 0;

    for (let i = 0; i < chunks.length; i++) {
      report(id, 'Sintetizando fala: cena ' + (done + 1) + ' de ' + chunks.length, done / chunks.length);
      const text = chunks[i].text, before = parts.reduce((n, p) => n + p.length, 0);
      const ids = (await phonemize([text], config.espeak.voice)).flatMap((l) => l.phoneme_ids);
      if (ids && ids.length) {
        const feeds = {
          input: new ort.Tensor('int64', BigInt64Array.from(ids, (n) => BigInt(n)), [1, ids.length]),
          input_lengths: new ort.Tensor('int64', BigInt64Array.from([BigInt(ids.length)])),
          scales: new ort.Tensor('float32', Float32Array.from([noise, lengthScale || 1, noiseW]))
        };
        if (config.num_speakers > 1) {
          feeds.sid = new ort.Tensor('int64', BigInt64Array.from([BigInt(speaker || 0)]));
        }
        const out = await session.run(feeds);
        parts.push(Float32Array.from(out.output.data));
        parts.push(new Float32Array(Math.round(sr * (chunks[i].pause || 200) / 1000)));
      }
      lens.push(parts.reduce((n, p) => n + p.length, 0) - before);
      done++;
    }
    return { ...join(parts, sr), lens };
  }

  onmessage = async (e) => {
    const m = e.data;
    try {
      const r = await synth(m);
      postMessage({ id: m.id, type: 'done', audio: r.audio, sr: r.sr, lens: r.lens }, [r.audio.buffer]);
    } catch (err) {
      postMessage({ id: m.id, type: 'error', text: String(err?.message || err) });
    }
  };
}

/* ============================================================================
 * 2. VOZES & PROVEDORES DE IA
 * ========================================================================== */
const BASE_VOICES = [
  { code: 'pt_BR', name: 'faber', label: 'Faber (Narrador Firme, PT-BR)', path: 'pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx' },
  { code: 'pt_BR', name: 'cadu', label: 'Cadu (Documentários & Retenção, PT-BR)', path: 'pt/pt_BR/cadu/medium/pt_BR-cadu-medium.onnx' },
  { code: 'pt_BR', name: 'jeff', label: 'Jeff (Jovem Dinâmico TikTok, PT-BR)', path: 'pt/pt_BR/jeff/medium/pt_BR-jeff-medium.onnx' },
  { code: 'en_US', name: 'ryan', label: 'Ryan (Voz Épica, EN-US)', path: 'en/en_US/ryan/high/en_US-ryan-high.onnx' }
];

const API_PROVIDERS = {
  groq: {
    name: 'Groq Cloud',
    url: 'https://api.groq.com/openai/v1/chat/completions',
    defaultModel: 'openai/gpt-oss-120b',
    models: [
      { id: 'openai/gpt-oss-120b', name: 'GPT OSS 120B (Grátis)', free: true },
      { id: 'qwen/qwen3.8-27b', name: 'Qwen 3.8 27B (Grátis)', free: true }
    ],
    hint: 'Chave grátis em console.groq.com'
  },
  gemini: {
    name: 'Google Gemini',
    url: 'https://generativelanguage.googleapis.com/v1beta/models/',
    defaultModel: 'gemini-3.8-flash',
    models: [
      { id: 'gemini-3.8-flash', name: 'Gemini 3.8 Flash (Grátis)', free: true },
      { id: 'gemini-3.6-flash', name: 'Gemini 3.6 Flash (Grátis)', free: true }
    ],
    hint: 'Chave em aistudio.google.com'
  },
  openai: {
    name: 'OpenAI',
    url: 'https://api.openai.com/v1/chat/completions',
    defaultModel: 'gpt-6.2-sol',
    models: [{ id: 'gpt-6.2-sol', name: 'GPT-6.2 Sol' }, { id: 'gpt-4o-mini', name: 'GPT-4o Mini' }],
    hint: 'Chave em platform.openai.com'
  }
};

/* ============================================================================
 * 3. MOTOR TRIDIMENSIONAL VETORIAL & MATEMÁTICA 3D
 * ========================================================================== */
const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];

const rX = (p, a) => { const c = Math.cos(a), s = Math.sin(a); return [p[0], p[1]*c - p[2]*s, p[1]*s + p[2]*c]; };
const rY = (p, a) => { const c = Math.cos(a), s = Math.sin(a); return [p[0]*c + p[2]*s, p[1], p[2]*c - p[0]*s]; };
const rZ = (p, a) => { const c = Math.cos(a), s = Math.sin(a); return [p[0]*c - p[1]*s, p[0]*s + p[1]*c, p[2]]; };
const add3 = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
const sub3 = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const dot3 = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const unit = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v/l); };

let LIGHT = unit([-0.4, 0.8, 0.5]);

function shade(hex, k) {
  if (!hex || hex[0] !== '#') return hex;
  const n = parseInt(hex.slice(1,7), 16);
  const f = (v) => Math.round(Math.max(0, Math.min(255, k <= 1 ? v*k : v + (255-v)*(k-1))));
  return '#' + [n>>16, (n>>8)&255, n&255].map((v) => f(v).toString(16).padStart(2,'0')).join('');
}

function box(x0, x1, y0, y1, z0, z1) {
  const v = (i) => [i&1 ? x1 : x0, i&2 ? y1 : y0, i&4 ? z1 : z0];
  return [[4,5,7,6],[1,0,2,3],[5,1,3,7],[0,4,6,2],[6,7,3,2],[0,1,5,4]].map((f) => f.map(v));
}

function project(p, cam, cvWidth, cvHeight) {
  const rel = sub3(p, cam.pos);
  const rotated = rY(rX(rel, -cam.pitch), -cam.yaw);
  if (rotated[2] <= 0.1) return null;
  const fovFactor = (cvHeight * 0.9) / Math.tan((cam.fov || 60) * Math.PI / 360);
  const s = fovFactor / rotated[2];
  return [cvWidth/2 + rotated[0]*s, cvHeight/2 - rotated[1]*s, rotated[2]];
}

/* ============================================================================
 * 4. CONFIGURAÇÃO DE ESTADO E PERSONAGENS
 * ========================================================================== */
const DEFAULT_CHAR_1 = {
  id: 'c1', nome: 'Alex', modelo: 'r6',
  pele: '#f5cd30', camisa: '#0055ff', calca: '#222222', sapato: '#111111',
  cabelo: 'topete', corCabelo: '#332211', chapeu: 'bone', corChapeu: '#ff2222',
  oculos: 'escuro', acessorio: 'espada', itemMao: 'mic',
  x: -1.8, z: 0, rotY: 0.25, escala: 1.0
};

const DEFAULT_CHAR_2 = {
  id: 'c2', nome: 'Sam', modelo: 'r6',
  pele: '#ffcc99', camisa: '#ffffff', calca: '#444444', sapato: '#ffffff',
  cabelo: 'curto', corCabelo: '#111111', chapeu: 'fones', corChapeu: '#222222',
  oculos: 'nenhum', acessorio: 'capa', itemMao: 'celular',
  x: 1.8, z: 0, rotY: -0.25, escala: 1.0
};

const state = {
  theme: 'dark', mode: 'ia', aspect: '9:16', world: 'cidade', res: 720,
  speed: 1.05, pitch: 0, music: 'suspense', voice: BASE_VOICES[0].path,
  legenda: 'sim', capAnim: 'karaoke', cap: '#ffffff', hl: '#ffff00', wm: '@vidmaker3d',
  camMode: 'cinematic', camY: 3.6, camDist: 16,
  activeProvider: 'groq', apiKeys: {}, selectedModels: {},
  characters: [ { ...DEFAULT_CHAR_1 }, { ...DEFAULT_CHAR_2 } ]
};

let scenes = [], audio = null, sr = 22050, playing = false, offset = 0, raf = null;
let actx = null, source = null, startedAt = 0, worker = null, workerSeq = 0, pendingTasks = new Map();
const cv = $('#cv'), ctx = cv.getContext('2d');

/* ============================================================================
 * 5. MUNDO 3D: CIDADES, OBBY, ESPAÇO, QUARTO
 * ========================================================================== */
function generateWorld(type) {
  const polys = [];
  const addPoly = (pts, color, isFloor = false) => polys.push({ pts, color, isFloor });
  const addBlock = (x, y, z, w, h, d, color) => {
    for (const f of box(x - w/2, x + w/2, y, y + h, z - d/2, z + d/2)) {
      addPoly(f, color);
    }
  };

  if (type === 'cidade') {
    // Rua e calçadas
    addPoly([[-30, 0, -60], [30, 0, -60], [30, 0, 60], [-30, 0, 60]], '#121212', true);
    // Faixas da avenida
    for (let z = -50; z < 50; z += 12) {
      addPoly([[-0.4, 0.02, z], [0.4, 0.02, z], [0.4, 0.02, z+6], [-0.4, 0.02, z+6]], '#ffffff');
    }
    // Calçadas
    addBlock(-12, 0, 0, 8, 0.4, 100, '#262626');
    addBlock(12, 0, 0, 8, 0.4, 100, '#262626');

    // Edifícios 3D ao fundo
    const buildingColors = ['#1a1a1a', '#222222', '#161616', '#2d2d2d'];
    for (let i = 0; i < 8; i++) {
      const z = -40 + i * 14;
      const h1 = 20 + (i % 3) * 12, h2 = 24 + ((i + 1) % 4) * 10;
      addBlock(-26, 0.4, z, 14, h1, 10, buildingColors[i % buildingColors.length]);
      addBlock(26, 0.4, z, 14, h2, 10, buildingColors[(i + 1) % buildingColors.length]);
      // Janelas iluminadas
      for (let wy = 4; wy < h1 - 4; wy += 5) {
        addPoly([[-18.9, wy, z-2], [-18.9, wy+2.5, z-2], [-18.9, wy+2.5, z+2], [-18.9, wy, z+2]], (i + wy) % 2 ? '#ffea78' : '#45b8ff');
      }
    }
    // Postes de luz
    for (let z = -30; z <= 30; z += 20) {
      addBlock(-7.5, 0.4, z, 0.3, 7, 0.3, '#777777');
      addBlock(-6.5, 7.2, z, 2.2, 0.3, 0.3, '#777777');
      addBlock(-5.5, 6.8, z, 0.8, 0.5, 0.8, '#ffffaa');
      addBlock(7.5, 0.4, z, 0.3, 7, 0.3, '#777777');
      addBlock(6.5, 7.2, z, 2.2, 0.3, 0.3, '#777777');
      addBlock(5.5, 6.8, z, 0.8, 0.5, 0.8, '#ffffaa');
    }
  } else if (type === 'obby') {
    // Estilo Parkour do Roblox com blocos neon flutuantes
    const colors = ['#ff0055', '#00ffcc', '#ffff00', '#ff8800', '#aa00ff'];
    for (let i = 0; i < 18; i++) {
      const z = -35 + i * 5;
      const x = Math.sin(i * 0.9) * 4.5;
      const y = Math.max(0, (i - 5) * 0.8);
      addBlock(x, y, z, 4, 0.8, 3.5, colors[i % colors.length]);
    }
    // Plataforma central
    addBlock(0, 0, 0, 10, 0.6, 10, '#ffffff');
  } else if (type === 'espaco') {
    // Base espacial e asteroides
    addBlock(0, 0, 0, 16, 0.5, 16, '#33333e');
    for (let i = 0; i < 12; i++) {
      const a = (i / 12) * Math.PI * 2;
      const r = 22 + (i % 3) * 6;
      addBlock(Math.sin(a)*r, 4 + (i%5)*3, Math.cos(a)*r, 3, 3, 3, '#665555');
    }
  } else if (type === 'quarto') {
    // Quarto Gamer 3D
    addBlock(0, 0, 0, 18, 0.4, 18, '#3d2817'); // Chão madeira
    addBlock(0, 0, -9, 18, 12, 0.5, '#1e2029'); // Parede fundo
    addBlock(-9, 0, 0, 0.5, 12, 18, '#1e2029'); // Parede lateral
    // Mesa gamer & monitor
    addBlock(0, 0, -6.5, 8, 3.2, 3.5, '#111111');
    addBlock(0, 3.2, -6.5, 4.5, 2.6, 0.4, '#00e1ff'); // Tela acesa
  } else {
    // Cyberpunk
    addPoly([[-30, 0, -40], [30, 0, -40], [30, 0, 40], [-30, 0, 40]], '#080811', true);
    for (let x = -20; x <= 20; x += 10) {
      if (Math.abs(x) < 4) continue;
      addBlock(x, 0, -15, 6, 26, 6, '#121324');
    }
  }
  return polys;
}

let cachedWorldMesh = null, cachedWorldType = '';
function getWorldMesh(type) {
  if (cachedWorldMesh && cachedWorldType === type) return cachedWorldMesh;
  cachedWorldType = type;
  cachedWorldMesh = generateWorld(type);
  return cachedWorldMesh;
}

/* ============================================================================
 * 6. RIG 3D AVANÇADO (ROBLOX R6 / R15 DINÂMICO COM FÍSICA PROCEDURAL)
 * ========================================================================== */
function draw3DCharacter(char, pose, t, isSpeaking, cam, cvW, cvH) {
  const faces = [];
  const s = Math.sin(t * 5), c = Math.cos(t * 5);
  const breath = Math.sin(t * 2.5) * 0.04;

  // Poses e rotações articulares
  let lArmX = s * 0.1, rArmX = -s * 0.1;
  let lArmZ = 0.1, rArmZ = -0.1;
  let lLegX = -s * 0.4, rLegX = s * 0.4;
  let bodyY = char.escala * 2.0 + Math.abs(s) * 0.08;
  let headPitch = 0, headYaw = 0;

  if (pose === 'explicar') {
    rArmX = 1.1 + s * 0.2; rArmZ = -0.5;
    lArmX = 0.4 - c * 0.1; lArmZ = 0.3;
    headYaw = Math.sin(t * 2) * 0.15;
  } else if (pose === 'apontar') {
    rArmX = 1.4; rArmZ = -0.1;
    headYaw = 0.2;
  } else if (pose === 'pensar') {
    rArmX = 1.7; rArmZ = -0.6;
    headPitch = -0.2; headYaw = 0.25;
  } else if (pose === 'surpreso') {
    rArmX = 2.2; lArmX = 2.2;
    rArmZ = -0.4; lArmZ = 0.4;
    bodyY += 0.2 + Math.abs(s) * 0.1;
  } else if (pose === 'comemorar') {
    rArmX = 2.8 + s * 0.3; lArmX = 2.8 - s * 0.3;
    rArmZ = -0.2; lArmZ = 0.2;
  } else if (pose === 'andar') {
    const w = Math.sin(t * 8);
    rLegX = w * 0.7; lLegX = -w * 0.7;
    rArmX = -w * 0.8; lArmX = w * 0.8;
  }

  // Raiz do personagem
  const rootPos = [char.x, 0, char.z];
  const charRot = char.rotY || 0;

  const toWorld = (localPt) => {
    let p = [...localPt];
    p = p.map((v) => v * char.escala);
    p = rY(p, charRot);
    return add3(p, rootPos);
  };

  const addBoxFaces = (x0, x1, y0, y1, z0, z1, color, transformFn = null) => {
    for (const quad of box(x0, x1, y0, y1, z0, z1)) {
      const worldQuad = quad.map((pt) => toWorld(transformFn ? transformFn(pt) : pt));
      faces.push({ pts: worldQuad, color });
    }
  };

  // 1. Pernas R6
  const legPivot = (side, angleX) => (pt) => {
    let p = [pt[0] - side * 0.5, pt[1] - 1.9, pt[2]];
    p = rX(p, angleX);
    return [p[0] + side * 0.5, p[1] + 1.9, p[2]];
  };
  addBoxFaces(-0.95, -0.05, 0, 1.9, -0.45, 0.45, char.calca, legPivot(-1, lLegX));
  addBoxFaces(0.05, 0.95, 0, 1.9, -0.45, 0.45, char.calca, legPivot(1, rLegX));
  // Sapatos
  addBoxFaces(-0.95, -0.05, 0, 0.35, -0.45, 0.55, char.sapato, legPivot(-1, lLegX));
  addBoxFaces(0.05, 0.95, 0, 0.35, -0.45, 0.55, char.sapato, legPivot(1, rLegX));

  // 2. Torso
  const torsoTrans = (pt) => [pt[0], pt[1] + breath, pt[2]];
  addBoxFaces(-1.0, 1.0, 1.9, 3.8, -0.5, 0.5, char.camisa, torsoTrans);

  // 3. Braços
  const armPivot = (side, ax, az) => (pt) => {
    let p = [pt[0] - side * 1.5, pt[1] - 3.6, pt[2]];
    p = rX(p, ax);
    p = rZ(p, az);
    return [p[0] + side * 1.5, p[1] + 3.6 + breath, p[2]];
  };
  addBoxFaces(-1.95, -1.05, 1.9, 3.8, -0.45, 0.45, char.pele, armPivot(-1, lArmX, lArmZ));
  addBoxFaces(-1.95, -1.05, 2.9, 3.8, -0.45, 0.45, char.camisa, armPivot(-1, lArmX, lArmZ));
  addBoxFaces(1.05, 1.95, 1.9, 3.8, -0.45, 0.45, char.pele, armPivot(1, rArmX, rArmZ));
  addBoxFaces(1.05, 1.95, 2.9, 3.8, -0.45, 0.45, char.camisa, armPivot(1, rArmX, rArmZ));

  // 4. Cabeça R6
  const headTrans = (pt) => {
    let p = [pt[0], pt[1] - 3.8, pt[2]];
    p = rX(p, headPitch);
    p = rY(p, headYaw);
    return [p[0], p[1] + 3.8 + breath, p[2]];
  };
  addBoxFaces(-0.6, 0.6, 3.8, 5.0, -0.6, 0.6, char.pele, headTrans);

  // Olhos e Boca Falante
  const mouthOpen = isSpeaking ? 0.08 + Math.abs(Math.sin(t * 18)) * 0.14 : 0.03;
  addBoxFaces(-0.35, -0.15, 4.4, 4.65, 0.58, 0.62, '#000000', headTrans);
  addBoxFaces(0.15, 0.35, 4.4, 4.65, 0.58, 0.62, '#000000', headTrans);
  addBoxFaces(-0.2, 0.2, 4.05 - mouthOpen, 4.15 + mouthOpen, 0.58, 0.62, '#3a0808', headTrans);

  // 5. Acessórios e Chapéus
  if (char.chapeu === 'bone') {
    addBoxFaces(-0.65, 0.65, 4.7, 5.2, -0.65, 0.65, char.corChapeu, headTrans);
    addBoxFaces(-0.6, 0.6, 4.65, 4.8, 0.6, 1.25, char.corChapeu, headTrans);
  } else if (char.chapeu === 'fones') {
    addBoxFaces(-0.7, 0.7, 5.0, 5.25, -0.2, 0.2, '#111111', headTrans);
    addBoxFaces(-0.75, -0.58, 4.2, 4.8, -0.3, 0.3, char.corChapeu, headTrans);
    addBoxFaces(0.58, 0.75, 4.2, 4.8, -0.3, 0.3, char.corChapeu, headTrans);
  }

  // Itens na mão (Espada, Microfone, Celular)
  if (char.itemMao === 'mic') {
    addBoxFaces(1.35, 1.65, 1.5, 2.3, 0.4, 0.7, '#111111', armPivot(1, rArmX, rArmZ));
    addBoxFaces(1.3, 1.7, 2.3, 2.7, 0.35, 0.75, '#aaaaaa', armPivot(1, rArmX, rArmZ));
  } else if (char.itemMao === 'celular') {
    addBoxFaces(1.3, 1.7, 1.8, 2.4, 0.4, 0.5, '#00f0ff', armPivot(1, rArmX, rArmZ));
  }

  return faces;
}

/* ============================================================================
 * 7. PIPELINE DE RENDERIZAÇÃO GRÁFICA DO QUADRO COMPLETO
 * ========================================================================== */
function renderFrame(t) {
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);

  // Determinar cena ativa
  const curScene = scenes.find((s) => t >= s.start && t < s.end) || scenes[scenes.length - 1] || {
    speaker: 'c1', pose: 'explicar', texto: 'VidMaker 3D Pronto.', start: 0, end: 10
  };

  // Câmera dinâmica
  let camX = 0, camY = +state.camY, camZ = +state.camDist;
  let camPitch = 0.08, camYaw = 0;

  if (state.camMode === 'cinematic') {
    const sceneIndex = scenes.indexOf(curScene);
    const sceneProgress = curScene.end > curScene.start ? (t - curScene.start) / (curScene.end - curScene.start) : 0;
    if (sceneIndex % 2 === 0) {
      camX = -2 + sceneProgress * 1.5;
      camYaw = -0.15 + sceneProgress * 0.1;
    } else {
      camX = 2 - sceneProgress * 1.5;
      camYaw = 0.15 - sceneProgress * 0.1;
    }
  } else if (state.camMode === 'handheld') {
    camX += Math.sin(t * 3.5) * 0.18;
    camY += Math.cos(t * 4.0) * 0.12;
    camPitch += Math.sin(t * 2.8) * 0.02;
  } else if (state.camMode === 'orbit') {
    camX = Math.sin(t * 0.8) * state.camDist;
    camZ = Math.cos(t * 0.8) * state.camDist;
    camYaw = Math.atan2(camX, camZ);
  }

  const camera = { pos: [camX, camY, camZ], pitch: camPitch, yaw: camYaw, fov: 55 };

  // Fundo gradiente céu / espaço
  const bgGrad = ctx.createLinearGradient(0, 0, 0, H);
  if (state.theme === 'dark') {
    bgGrad.addColorStop(0, '#000000');
    bgGrad.addColorStop(1, '#0c0c14');
  } else {
    bgGrad.addColorStop(0, '#f2f2f7');
    bgGrad.addColorStop(1, '#ffffff');
  }
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, W, H);

  // Coleta todas as faces 3D do mundo e dos personagens
  const allFaces = [];

  // 1. Cenário 3D
  const worldMesh = getWorldMesh(state.world);
  for (const f of worldMesh) allFaces.push(f);

  // 2. Personagens
  state.characters.forEach((char) => {
    const isSpeaking = playing && curScene.speaker === char.id;
    const pose = (curScene.speaker === char.id) ? (curScene.pose || 'explicar') : 'pensar';
    const charFaces = draw3DCharacter(char, pose, t, isSpeaking, camera, W, H);
    for (const f of charFaces) allFaces.push(f);
  });

  // Ordenação por profundidade (Z-sorting / Painter's Algorithm)
  const projected = [];
  for (const face of allFaces) {
    const pts2D = [];
    let avgZ = 0, valid = true;
    for (const p of face.pts) {
      const pr = project(p, camera, W, H);
      if (!pr) { valid = false; break; }
      pts2D.push([pr[0], pr[1]]);
      avgZ += pr[2];
    }
    if (!valid || pts2D.length < 3) continue;
    avgZ /= face.pts.length;

    // Cálculo de sombreamento pela normal
    const v1 = sub3(face.pts[1], face.pts[0]);
    const v2 = sub3(face.pts[2], face.pts[0]);
    const norm = unit(cross(v1, v2));
    const lightInt = Math.max(0.4, dot3(norm, LIGHT));

    projected.push({ pts: pts2D, z: avgZ, color: shade(face.color, lightInt) });
  }

  projected.sort((a, b) => b.z - a.z);

  // Desenho dos polígonos
  for (const p of projected) {
    ctx.beginPath();
    ctx.moveTo(p.pts[0][0], p.pts[0][1]);
    for (let i = 1; i < p.pts.length; i++) ctx.lineTo(p.pts[i][0], p.pts[i][1]);
    ctx.closePath();
    ctx.fillStyle = p.color;
    ctx.fill();
    ctx.strokeStyle = p.color;
    ctx.lineWidth = 0.5;
    ctx.stroke();
  }

  // 3. Legendas Animadas (TikTok / Shorts Style)
  if (state.legenda === 'sim' && curScene.texto) {
    const words = curScene.texto.split(/\s+/);
    const dur = Math.max(0.1, curScene.end - curScene.start);
    const progress = Math.max(0, Math.min(1, (t - curScene.start) / dur));
    const activeIndex = Math.floor(progress * words.length);

    ctx.save();
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const fontSize = Math.min(W, H) * 0.085;
    ctx.font = `900 ${fontSize}px -apple-system, BlinkMacSystemFont, sans-serif`;

    const startIdx = Math.max(0, activeIndex - (activeIndex % 3));
    const chunk = words.slice(startIdx, startIdx + 3).join(' ');

    const textY = H * 0.85;
    // Borda preta da legenda
    ctx.lineJoin = 'round';
    ctx.lineWidth = fontSize * 0.22;
    ctx.strokeStyle = '#000000';
    ctx.strokeText(chunk, W / 2, textY);

    // Texto preenchido
    ctx.fillStyle = state.cap;
    ctx.fillText(chunk, W / 2, textY);
    ctx.restore();
  }

  // Marca d'água discreta
  if (state.wm) {
    ctx.font = '700 12px sans-serif';
    ctx.fillStyle = state.theme === 'dark' ? '#ffffff66' : '#00000066';
    ctx.fillText(state.wm, 16, 24);
  }
}

/* ============================================================================
 * 8. ÁUDIO, SÍNTESE E EXPORTAÇÃO
 * ========================================================================== */
function getWorker() {
  if (worker) return worker;
  const blob = new Blob(['(' + piperWorkerMain.toString() + ')()'], { type: 'text/javascript' });
  worker = new Worker(URL.createObjectURL(blob));
  worker.onmessage = (e) => {
    const { id, type, audio, sr, lens, text } = e.data;
    const task = pendingTasks.get(id);
    if (!task) return;
    if (type === 'progress') status(text);
    else if (type === 'done') { pendingTasks.delete(id); task.res({ audio, sr, lens }); }
    else if (type === 'error') { pendingTasks.delete(id); task.rej(new Error(text)); }
  };
  return worker;
}

function askWorker(msg) {
  return new Promise((res, rej) => {
    const id = ++workerSeq;
    pendingTasks.set(id, { res, rej });
    getWorker().postMessage({ ...msg, id });
  });
}

function stopAudio() {
  playing = false;
  cancelAnimationFrame(raf);
  if (source) { try { source.stop(); } catch (e) {} source = null; }
  $('#play').innerHTML = `<svg class="i"><use href="#i-play"/></svg>`;
}

async function startPlayback(doneCallback) {
  if (!audio) return;
  actx = actx || new (window.AudioContext || window.webkitAudioContext)();
  await actx.resume();

  const buffer = actx.createBuffer(1, audio.full.length, sr);
  buffer.copyToChannel(audio.full, 0);

  source = actx.createBufferSource();
  source.buffer = buffer;
  source.connect(actx.destination);
  startedAt = actx.currentTime - offset;
  source.start(0, offset);

  playing = true;
  $('#play').innerHTML = `<svg class="i"><use href="#i-pause"/></svg>`;

  (function loop() {
    if (!playing) return;
    const curTime = actx.currentTime - startedAt;
    const dur = audio.full.length / sr;
    if (curTime >= dur) {
      stopAudio();
      offset = 0;
      renderFrame(0);
      if (doneCallback) doneCallback();
      return;
    }
    offset = curTime;
    renderFrame(curTime);
    $('#seek').value = (curTime / dur) * 1000;
    const m = Math.floor(curTime / 60), s = Math.floor(curTime % 60);
    $('#time').textContent = `${m}:${s.toString().padStart(2, '0')}`;
    raf = requestAnimationFrame(loop);
  })();
}

/* ============================================================================
 * 9. IA & GERAÇÃO DE HISTÓRIAS MULTI-PERSONAGEM
 * ========================================================================== */
async function callAI(prompt, systemInstruction) {
  const pKey = state.activeProvider;
  const config = API_PROVIDERS[pKey];
  const apiKey = state.apiKeys[pKey];
  const model = state.selectedModels[pKey] || config.defaultModel;

  if (!apiKey) throw new Error(`Insira sua chave de API para ${config.name} na aba IA.`);

  if (pKey === 'groq' || pKey === 'openai') {
    const res = await fetch(config.url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${apiKey}` },
      body: JSON.stringify({
        model,
        messages: [{ role: 'system', content: systemInstruction }, { role: 'user', content: prompt }],
        temperature: 0.7
      })
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({})))?.error?.message || `Erro HTTP ${res.status}`);
    return (await res.json()).choices[0].message.content.trim();
  }

  if (pKey === 'gemini') {
    const res = await fetch(`${config.url}${model}:generateContent?key=${apiKey}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ contents: [{ role: 'user', parts: [{ text: `${systemInstruction}\n\n${prompt}` }] }] })
    });
    if (!res.ok) throw new Error(`Erro Gemini HTTP ${res.status}`);
    return (await res.json()).candidates[0].content.parts[0].text.trim();
  }
}

async function generateStoryWithAI(prompt) {
  const system = `Você é um diretor de vídeos curtos em 3D no estilo Roblox Shorts/Brainrot com 2 personagens (Alex e Sam).
Responda APENAS com um JSON válido no formato:
{
  "cenas": [
    {
      "speaker": "c1",
      "texto": "Fala curta e impactante do Alex",
      "pose": "explicar|apontar|pensar|surpreso|comemorar|andar"
    },
    {
      "speaker": "c2",
      "texto": "Resposta rápida e engraçada do Sam",
      "pose": "surpreso|pensar|explicar"
    }
  ]
}
Gere entre 6 a 10 cenas dinâmicas com excelente retenção de público.`;

  const raw = await callAI(prompt, system);
  const data = JSON.parse(raw.slice(raw.indexOf('{'), raw.lastIndexOf('}') + 1));
  return data.cenas || [];
}

/* ============================================================================
 * 10. INICIALIZAÇÃO & EVENTOS DA INTERFACE
 * ========================================================================== */
function status(txt) {
  const el = $('#status');
  el.hidden = !txt;
  $('#status span').textContent = txt || '';
}

function updateTheme() {
  document.documentElement.setAttribute('data-theme', state.theme);
  $('#themeToggle').innerHTML = `<svg class="i"><use href="#i-${state.theme === 'dark' ? 'sun' : 'moon'}"/></svg>`;
  renderFrame(offset);
}

function resizeCanvas() {
  const isPort = state.aspect === '9:16';
  const long = Math.round(state.res * (16 / 9));
  cv.width = isPort ? state.res : long;
  cv.height = isPort ? long : state.res;
  renderFrame(offset);
}

function buildUI() {
  // Theme toggle
  $('#themeToggle').onclick = () => {
    state.theme = state.theme === 'dark' ? 'light' : 'dark';
    updateTheme();
  };

  // Abas de navegação
  $$('#nav button').forEach((btn) => {
    btn.onclick = () => {
      $$('#nav button').forEach((b) => b.classList.toggle('on', b === btn));
      $$('.tab').forEach((t) => t.classList.toggle('on', t.id === 't-' + btn.dataset.t));
    };
  });

  // Aspect ratio e mundo
  $('#aspect').onchange = (e) => { state.aspect = e.target.value; resizeCanvas(); };
  $('#worldSelect').onchange = (e) => { state.world = e.target.value; cachedWorldMesh = null; renderFrame(offset); };

  // Controles de câmera
  $('#camMode').onchange = (e) => { state.camMode = e.target.value; renderFrame(offset); };
  $('#camY').oninput = (e) => { state.camY = +e.target.value; renderFrame(offset); };
  $('#camDist').oninput = (e) => { state.camDist = +e.target.value; renderFrame(offset); };

  // Player buttons
  $('#play').onclick = () => {
    if (playing) stopAudio();
    else startPlayback();
  };

  $('#seek').oninput = (e) => {
    if (!audio) return;
    stopAudio();
    offset = (e.target.value / 1000) * (audio.full.length / sr);
    renderFrame(offset);
  };

  // Botão Criar
  $('#make').onclick = async () => {
    $('#make').disabled = true;
    try {
      status('A IA está roteirizando o mundo 3D...');
      let rawScenes = [];
      if (state.mode === 'ia') {
        const p = $('#prompt').value.trim() || 'Uma conversa sobre buracos negros e o multiverso';
        rawScenes = await generateStoryWithAI(p);
      } else {
        const lines = $('#script').value.split('\n').filter(Boolean);
        rawScenes = lines.map((l, i) => ({
          speaker: i % 2 === 0 ? 'c1' : 'c2',
          texto: l.trim(),
          pose: 'explicar'
        }));
      }

      status('Sintetizando vozes neurais 3D...');
      const res = await askWorker({
        path: state.voice,
        chunks: rawScenes.map((c) => ({ text: c.texto, pause: 250 })),
        noise: 0.67, noiseW: 0.8, lengthScale: 1.0 / state.speed
      });

      sr = res.sr;
      let t = 0;
      scenes = rawScenes.map((c, i) => {
        const dur = res.lens[i] / sr;
        const sc = { ...c, start: t, end: t + dur };
        t += dur;
        return sc;
      });

      audio = { full: res.audio };
      $('#play').disabled = $('#seek').disabled = $('#export').disabled = false;
      status('Vídeo 3D pronto! Aperte Play para assistir.');
      renderFrame(0);
    } catch (err) {
      status('Erro: ' + err.message);
    } finally {
      $('#make').disabled = false;
    }
  };

  // Exportar / Gravar vídeo
  $('#export').onclick = async () => {
    if (!window.MediaRecorder || !cv.captureStream) {
      return status('Seu navegador não suporta gravação direta de vídeo.');
    }
    stopAudio();
    offset = 0;
    status('Gravando o vídeo 3D em alta resolução...');

    const stream = cv.captureStream(30);
    const audioDest = actx ? actx.createMediaStreamDestination() : null;
    const tracks = [...stream.getVideoTracks()];
    if (audioDest) tracks.push(...audioDest.stream.getAudioTracks());

    const recorder = new MediaRecorder(new MediaStream(tracks), { mimeType: 'video/webm' });
    const chunks = [];
    recorder.ondataavailable = (e) => chunks.push(e.data);
    recorder.onstop = () => {
      const blob = new Blob(chunks, { type: 'video/webm' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `vidmaker-3d-${Date.now()}.webm`;
      a.click();
      status('Vídeo baixado com sucesso!');
    };

    recorder.start();
    await startPlayback(() => recorder.stop());
  };

  // Provedores de IA
  $('#prov').innerHTML = Object.entries(API_PROVIDERS).map(([k, p]) => `<option value="${k}">${p.name}</option>`).join('');
  $('#prov').onchange = (e) => {
    state.activeProvider = e.target.value;
    const p = API_PROVIDERS[state.activeProvider];
    $('#model').innerHTML = p.models.map((m) => `<option value="${m.id}">${m.name}</option>`).join('');
    $('#hint').textContent = p.hint;
  };
  $('#prov').dispatchEvent(new Event('change'));

  $('#voice').innerHTML = BASE_VOICES.map((v) => `<option value="${v.path}">${v.label}</option>`).join('');

  updateTheme();
  resizeCanvas();

  // Loop de preview contínuo quando parado
  (function idleLoop() {
    if (!playing) renderFrame(performance.now() / 1000);
    requestAnimationFrame(idleLoop);
  })();
}

// Inicialização
window.addEventListener('DOMContentLoaded', buildUI);