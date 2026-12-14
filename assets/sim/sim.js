// Interactive simulation of the planar biped on its boom rig: viewer and controls.
// Physics and policy are in sim-core.js (MuJoCo WebAssembly + the trained networks, mirroring
// rl/biped_env.py). The robot is drawn from the CAD STLs at full resolution (every triangle), with one
// material per solid. Assets are written by rl/export_web.py in the mujoco_ws repository.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import loadMujoco from 'https://cdn.jsdelivr.net/npm/@mujoco/mujoco@4.0.1/mujoco.js';
import { BipedSim } from './sim-core.js?v=2';

const BASE = new URL('./', import.meta.url);
const $ = (id) => document.getElementById(id);
const status = (txt) => { const el = $('sim-status'); if (el) el.textContent = txt; };
const params = new URLSearchParams(location.search);

// ------------------------------------------------------------------ loading
async function fetchBuf(name) {
  const r = await fetch(new URL(name, BASE));
  if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
  return r.arrayBuffer();
}

async function fetchMeshes(total, onProgress) {
  const r = await fetch(new URL('meshes.bin.gz', BASE));
  if (!r.ok) throw new Error(`meshes.bin.gz: HTTP ${r.status}`);
  const reader = r.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress(Math.min(1, got / total));
  }
  const blob = new Blob(parts);
  const head = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
  if (head[0] !== 0x1f || head[1] !== 0x8b) return blob.arrayBuffer();     // already decoded by the server
  return new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

// ------------------------------------------------------------------ materials (match the real robot)
function makeMaterials() {
  const P = (o) => new THREE.MeshPhysicalMaterial(o);
  return {
    white: P({ color: 0xdedfda, roughness: 0.58, clearcoat: 0.1, clearcoatRoughness: 0.55 }),   // printed shell
    black: P({ color: 0x141518, roughness: 0.6, sheen: 0.25, sheenRoughness: 0.6, sheenColor: 0x2a2d33 }),  // printed parts
    steel: P({ color: 0xb4b8bd, metalness: 1, roughness: 0.3 }),
    copper: P({ color: 0xc0743a, metalness: 1, roughness: 0.38 }),
    anodized: P({ color: 0x1d1f23, metalness: 0.75, roughness: 0.35 }),
    alu: P({ color: 0xc9cdd2, metalness: 1, roughness: 0.27 }),
    carbon: P({ color: 0x0b0c0e, roughness: 0.5, clearcoat: 0.4, clearcoatRoughness: 0.35, envMapIntensity: 0.25 }),
    rubber: P({ color: 0x0e0e0f, roughness: 0.9 }),
  };
}
const MAT_ORDER = ['white', 'black', 'steel', 'copper', 'anodized', 'alu', 'carbon', 'rubber'];

function meshGeometry(buf, g) {
  const n = g.n_v;
  const q = new Uint16Array(buf, g.pos_off, n * 3);
  const pos = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 3; k++) pos[i * 3 + k] = g.lo[k] + (q[i * 3 + k] / 65535) * g.scale[k];
  }
  const o = new Int16Array(buf, g.nrm_off, n * 2);
  const nrm = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {                // octahedral decode
    let x = o[i * 2] / 32767, y = o[i * 2 + 1] / 32767;
    const z = 1 - Math.abs(x) - Math.abs(y);
    if (z < 0) { const ox = x; x = (1 - Math.abs(y)) * (ox >= 0 ? 1 : -1); y = (1 - Math.abs(ox)) * (y >= 0 ? 1 : -1); }
    const l = Math.hypot(x, y, z) || 1;
    nrm[i * 3] = x / l; nrm[i * 3 + 1] = y / l; nrm[i * 3 + 2] = z / l;
  }
  const idx = g.idx32 ? new Uint32Array(buf, g.idx_off, g.n_f * 3) : new Uint16Array(buf, g.idx_off, g.n_f * 3);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
  geo.setIndex(new THREE.BufferAttribute(idx.slice(), 1));
  for (const [start, count, mat] of g.groups) geo.addGroup(start, count, MAT_ORDER.indexOf(mat));
  geo.computeBoundingSphere();
  return geo;
}

function floorTexture(renderer) {
  const c = document.createElement('canvas');
  c.width = c.height = 1024;
  const x = c.getContext('2d');
  x.fillStyle = '#2a2e33';
  x.fillRect(0, 0, 1024, 1024);
  for (let i = 0; i < 4000; i++) {             // speckle: a lab floor, not a flat colour
    const v = 38 + Math.random() * 14;
    x.fillStyle = `rgba(${v},${v + 3},${v + 7},0.35)`;
    x.fillRect(Math.random() * 1024, Math.random() * 1024, 2, 2);
  }
  x.strokeStyle = 'rgba(120,135,150,0.14)';
  x.lineWidth = 2;
  for (let i = 0; i <= 1024; i += 102.4) {      // 10 cm lines
    x.beginPath(); x.moveTo(i, 0); x.lineTo(i, 1024); x.stroke();
    x.beginPath(); x.moveTo(0, i); x.lineTo(1024, i); x.stroke();
  }
  x.strokeStyle = 'rgba(150,165,180,0.28)';
  x.lineWidth = 3;
  x.strokeRect(0, 0, 1024, 1024);               // 1 m tiles
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(30, 30);
  t.anisotropy = renderer.capabilities.getMaxAnisotropy();
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// camera presets: offsets in the robot's frame (out from the pillar, along its path, up)
const VIEWS = {
  side: { r: 1.0, t: 0.05, z: 0.3, tz: 0.2 },
  quarter: { r: 0.85, t: 0.6, z: 0.42, tz: 0.2 },
  front: { r: 0.2, t: 1.05, z: 0.3, tz: 0.2 },
  overview: { r: 2.4, t: -0.9, z: 1.55, tz: 0.15, toPivot: 0.45 },
};

// ------------------------------------------------------------------ drawing
class View {
  constructor(canvas, sim, meshBuf) {
    this.sim = sim;
    const S = sim.S;
    const small = Math.min(window.innerWidth, window.innerHeight) < 700;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, small ? 1.5 : 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.scene = new THREE.Scene();
    const sky = document.createElement('canvas');                   // soft backdrop, darker at the top
    sky.width = 2; sky.height = 256;
    const sg = sky.getContext('2d'), grad = sg.createLinearGradient(0, 0, 0, 256);
    grad.addColorStop(0, '#07090b'); grad.addColorStop(0.62, '#161b21'); grad.addColorStop(1, '#232930');
    sg.fillStyle = grad; sg.fillRect(0, 0, 2, 256);
    const skyTex = new THREE.CanvasTexture(sky);
    skyTex.colorSpace = THREE.SRGBColorSpace;
    this.scene.background = skyTex;
    this.scene.fog = new THREE.Fog(0x1a1f25, 4.5, 12);
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.7;

    this.camera = new THREE.PerspectiveCamera(35, 1, 0.02, 40);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.minDistance = 0.25;
    this.controls.maxDistance = 8;
    this.follow = true;

    this.scene.add(new THREE.HemisphereLight(0xdde6f0, 0x22262b, 0.9));
    const key = new THREE.DirectionalLight(0xfff4e8, 2.6);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.bias = -0.0002;
    key.shadow.normalBias = 0.015;
    key.shadow.radius = 4;
    const sc = key.shadow.camera;
    sc.left = -0.8; sc.right = 0.8; sc.top = 0.8; sc.bottom = -0.8; sc.near = 0.5; sc.far = 8;
    this.key = key;
    const rim = new THREE.DirectionalLight(0xbcd7ff, 1.1);
    this.rim = rim;
    this.scene.add(key, key.target, rim, rim.target);

    const floor = new THREE.Mesh(new THREE.PlaneGeometry(30, 30),
      new THREE.MeshStandardMaterial({ map: floorTexture(this.renderer), roughness: 0.82, metalness: 0 }));
    floor.receiveShadow = true;
    this.scene.add(floor);
    const [px, py] = this.pivot();
    const ring = new THREE.Mesh(new THREE.RingGeometry(1.292, 1.308, 256),
      new THREE.MeshBasicMaterial({ color: 0x1fe0b8, transparent: true, opacity: 0.45, depthWrite: false }));
    ring.position.set(px, py, 0.0008);
    this.scene.add(ring);

    // the robot and rig, from the STLs
    this.materials = makeMaterials();
    const matList = MAT_ORDER.map((n) => this.materials[n]);
    this.bodies = S.body_names.map(() => { const g = new THREE.Group(); this.scene.add(g); return g; });
    for (const g of S.geoms) {
      let obj;
      if (g.type === 'mesh') {
        obj = new THREE.Mesh(meshGeometry(meshBuf, g), matList);
      } else if (g.type === 'cylinder' && g.name === 'counterweight') {
        const geo = new THREE.CylinderGeometry(g.size[0], g.size[0], 2 * g.size[1], 64);
        geo.rotateX(Math.PI / 2);
        obj = new THREE.Mesh(geo, this.materials.steel);
        this.cw = obj;
      } else {
        continue;
      }
      obj.castShadow = true;
      obj.receiveShadow = true;
      obj.position.set(...g.pos);
      obj.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
      this.bodies[g.body].add(obj);
    }

    // foot paths
    this.trailOn = params.get('trail') !== '0';
    this.trails = [0x1fe0b8, 0xe8b64c].map((color) => {
      const geo = new LineGeometry();
      geo.setPositions(new Array(6).fill(0));
      const mat = new LineMaterial({ color, linewidth: 2.2, transparent: true, opacity: 0.85, worldUnits: false });
      const line = new Line2(geo, mat);
      line.frustumCulled = false;
      this.scene.add(line);
      return { line, geo, mat, pts: [] };
    });

    this.update();
    this.home(params.get('view') || 'side');
  }

  pivot() {
    const b = this.sim.model.body_pos, id = this.sim.S.body_names.indexOf('boom_yaw');
    return [b[id * 3], b[id * 3 + 1], b[id * 3 + 2]];
  }

  torso() {
    const x = this.sim.data.xpos, i = this.sim.C.torso;
    return new THREE.Vector3(x[i * 3], x[i * 3 + 1], x[i * 3 + 2]);
  }

  frame() {                                    // robot frame: out from the pillar, along the path
    const t = this.torso(), [px, py] = this.pivot();
    const r = new THREE.Vector2(t.x - px, t.y - py).normalize();
    return { t, r, tan: new THREE.Vector2(-r.y, r.x), px, py };
  }

  home(name = this.viewName || 'side', clearTrails = true) {
    this.viewName = name;
    const v = VIEWS[name] || VIEWS.side;
    const { t, r, tan, px, py } = this.frame();
    const tx = v.toPivot ? t.x + (px - t.x) * v.toPivot : t.x, ty = v.toPivot ? t.y + (py - t.y) * v.toPivot : t.y;
    this.controls.target.set(tx, ty, v.tz);
    this.camera.position.set(t.x + r.x * v.r + tan.x * v.t, t.y + r.y * v.r + tan.y * v.t, v.z);
    this.lastAngle = Math.atan2(t.y - py, t.x - px);
    if (clearTrails) this.trails.forEach((tr) => { tr.pts = []; });
    document.querySelectorAll('[data-view]').forEach((b) => b.classList.toggle('on', b.dataset.view === name));
  }

  update() {
    const d = this.sim.data, xp = d.xpos, xq = d.xquat;
    this.bodies.forEach((g, i) => {
      g.position.set(xp[i * 3], xp[i * 3 + 1], xp[i * 3 + 2]);
      g.quaternion.set(xq[i * 4 + 1], xq[i * 4 + 2], xq[i * 4 + 3], xq[i * 4]);
    });
    if (this.cw) this.cw.visible = this.sim.settings.cw > 0.05;
  }

  addTrailPoint() {                            // called once per 20 ms decision
    const feet = this.sim.feet();
    this.trails.forEach((tr, i) => {
      tr.pts.push(feet[i][0], feet[i][1], feet[i][2] + 0.002);
      if (tr.pts.length > 3 * 55) tr.pts.splice(0, 3);
    });
  }

  resize() {
    const c = this.renderer.domElement, w = c.clientWidth, h = c.clientHeight;
    const pr = this.renderer.getPixelRatio();
    if (c.width !== Math.floor(w * pr) || c.height !== Math.floor(h * pr)) {
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.trails.forEach((tr) => tr.mat.resolution.set(w, h));
    }
  }

  render() {
    this.resize();
    this.update();
    const { t, px, py } = this.frame();
    const ang = Math.atan2(t.y - py, t.x - px);
    if (this.follow) {                         // turn the camera around the pillar with the robot
      let da = ang - this.lastAngle;
      if (da > Math.PI) da -= 2 * Math.PI;
      if (da < -Math.PI) da += 2 * Math.PI;
      const c = Math.cos(da), s = Math.sin(da);
      for (const v of [this.camera.position, this.controls.target]) {
        const x = v.x - px, y = v.y - py;
        v.x = px + c * x - s * y;
        v.y = py + s * x + c * y;
      }
    }
    this.lastAngle = ang;
    this.key.position.set(t.x + 1.2, t.y - 1.6, 3.2);
    this.key.target.position.set(t.x, t.y, 0.1);
    this.rim.position.set(t.x - 1.5, t.y + 1.4, 1.2);
    this.rim.target.position.set(t.x, t.y, 0.2);
    this.trails.forEach((tr) => {
      tr.line.visible = this.trailOn && tr.pts.length >= 6;
      if (tr.line.visible) tr.geo.setPositions(tr.pts);
    });
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

// ------------------------------------------------------------------ strip chart
function drawChart(canvas, trace, P) {
  const ctx = canvas.getContext('2d');
  const dpr = devicePixelRatio;
  const w = canvas.width = canvas.clientWidth * dpr;
  const h = canvas.height = canvas.clientHeight * dpr;
  ctx.clearRect(0, 0, w, h);
  if (!trace.length) return;
  const n = 300, dx = w / n, lane = h * 0.12, top = h * 0.06;
  ctx.font = `${10 * dpr}px DM Mono, monospace`;
  [['cL', 'LEFT FOOT ON THE FLOOR', 0, '#1fe0b8'], ['cR', 'RIGHT FOOT ON THE FLOOR', 1, '#e8b64c']].forEach(([k, label, row, col]) => {
    const y = top + row * (lane + 4 * dpr);
    ctx.fillStyle = '#1b1f24';
    ctx.fillRect(0, y, w, lane);
    ctx.fillStyle = col;
    trace.forEach((s, i) => { if (s[k]) ctx.fillRect((n - trace.length + i) * dx, y, dx + 0.5, lane); });
    ctx.fillStyle = 'rgba(11,13,15,.85)';
    ctx.fillRect(2 * dpr, y + 1, ctx.measureText(label).width + 6 * dpr, lane - 2);
    ctx.fillStyle = '#c9d1da';
    ctx.fillText(label, 5 * dpr, y + lane * 0.75);
  });
  const y0 = top + 2 * lane + 14 * dpr, ph = h - y0 - 4 * dpr;
  ctx.strokeStyle = '#2a2f36';
  ctx.strokeRect(0, y0, w, ph);
  const vmax = 1.2;
  const line = (key, scale, color) => {
    ctx.strokeStyle = color; ctx.lineWidth = 1.6 * dpr; ctx.beginPath();
    trace.forEach((s, i) => {
      const x = (n - trace.length + i) * dx, y = y0 + ph - Math.max(0, Math.min(1, s[key] / scale)) * ph;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
  };
  ctx.setLineDash([4 * dpr, 4 * dpr]);
  ctx.strokeStyle = '#5b6370';
  const ty = y0 + ph - (P.speed / vmax) * ph;
  ctx.beginPath(); ctx.moveTo(0, ty); ctx.lineTo(w, ty); ctx.stroke();
  ctx.setLineDash([]);
  line('tau', 1.0, 'rgba(232,96,76,0.7)');
  line('v', vmax, '#1fe0b8');
  const label = (txt, x, color) => {
    ctx.fillStyle = 'rgba(15,18,21,.85)';
    ctx.fillRect(x - 3 * dpr, y0 + 2 * dpr, ctx.measureText(txt).width + 6 * dpr, 14 * dpr);
    ctx.fillStyle = color;
    ctx.fillText(txt, x, y0 + 13 * dpr);
  };
  label('SPEED  (dashed: target)', 5 * dpr, '#1fe0b8');
  label('PEAK MOTOR TORQUE / LIMIT', w * 0.5, 'rgba(240,120,100,0.95)');
}

// ------------------------------------------------------------------ app
async function main() {
  if (params.has('shot')) document.body.classList.add('sim-shot');
  status('Loading the physics engine and the robot…');
  const scene = await fetch(new URL('scene.json', BASE)).then((r) => r.json());
  const bar = $('sim-progress');
  const meshP = fetchMeshes(scene.mesh_gz_bytes, (f) => {
    if (bar) bar.style.width = `${(f * 100).toFixed(1)}%`;
    status(`Loading the robot's CAD meshes: ${(f * scene.mesh_gz_bytes / 1e6).toFixed(1)} of ${(scene.mesh_gz_bytes / 1e6).toFixed(1)} MB…`);
  });
  const [mj, mjb, meshBuf] = await Promise.all([loadMujoco(), fetchBuf('model.mjb'), params.has('test') ? null : meshP]);
  const sim = new BipedSim(mj, scene, mjb);
  const weights = new Map();
  const getWeights = async (id) => {
    if (!weights.has(id)) weights.set(id, await fetchBuf(`policies/${id}.bin`));
    return weights.get(id);
  };
  const byId = Object.fromEntries(scene.policies.map((p) => [p.id, p]));

  // ---- headless self-test: ?test=1 runs 10 s of every final policy as fast as possible
  if (params.has('test')) {
    const out = {};
    for (const p of scene.policies.filter((q) => q.group === 'final' || q.id === 'learn_0')) {
      sim.setPolicy(p, await getWeights(p.id));
      sim.settings.cw = p.counterweight;
      sim.reset();
      for (let k = 0; k < 500 && !sim.fell; k++) sim.decide();
      out[p.id] = { fell: sim.fell, speed: +(sim.distance() / sim.t).toFixed(3), target: p.speed, steps: sim.steps };
    }
    $('sim-test').textContent = JSON.stringify(out);
    status('self-test done');
    return;
  }

  status('Building the 3D scene…');
  await new Promise((r) => setTimeout(r, 0));
  const view = new View($('sim-canvas'), sim, meshBuf);
  let running = true, timeScale = 1, fellAt = null;

  const choose = async (id) => {
    const P = byId[id];
    sim.setPolicy(P, await getWeights(id));
    sim.settings.cw = P.counterweight;
    sim.reset();
    view.home();
    fellAt = null;
    document.querySelectorAll('[data-policy]').forEach((b) => b.classList.toggle('on', b.dataset.policy === id));
    $('sim-policy-title').textContent = P.group === 'learning' ? `Learning to run: ${P.label}` : P.label;
    $('sim-policy-note').textContent = P.note;
    $('sim-policy-meta').textContent =
      `trained ${(P.steps / 1e6).toFixed(0)} M decisions · target ${P.speed} m/s · rhythm ${P.period} s · ` +
      `counterweight ${P.counterweight} kg${P.randomized ? ' · randomized physics' : ''}`;
    syncLabels();
  };

  const list = $('sim-policies');
  scene.policies.filter((p) => p.group === 'final').forEach((p) => {
    const b = document.createElement('button');
    b.className = 'sim-chip';
    b.dataset.policy = p.id;
    b.textContent = p.label;
    b.onclick = () => choose(p.id);
    list.appendChild(b);
  });
  const learn = scene.policies.filter((p) => p.group === 'learning');
  const ls = $('s-learn');
  ls.max = learn.length - 1;
  ls.oninput = () => { $('l-learn').textContent = learn[+ls.value].label; };
  ls.onchange = () => choose(learn[+ls.value].id);
  $('b-learn').onclick = () => choose(learn[+ls.value].id);
  ls.oninput();

  const sliders = {
    's-cw': ['cw', (v) => `${(+v).toFixed(1)} kg`],
    's-torque': ['torque', (v) => `${Math.round(v * 100)} % (${(14 * v).toFixed(1)} A)`],
    's-gain': ['gain', (v) => `× ${(+v).toFixed(2)}`],
    's-delay': ['delay', (v) => `${Math.round(v)} ms`],
    's-friction': ['friction', (v) => `× ${(+v).toFixed(2)}`],
    's-noise': ['noise', (v) => (+v === 0 ? 'off' : `× ${(+v).toFixed(1)}`)],
  };
  function syncLabels() {
    for (const [id, [key, fmt]] of Object.entries(sliders)) {
      $(id).value = sim.settings[key];
      $(id.replace('s-', 'l-')).textContent = fmt(sim.settings[key]);
    }
  }
  for (const [id, [key, fmt]] of Object.entries(sliders)) {
    $(id).oninput = () => {
      sim.settings[key] = +$(id).value;
      $(id.replace('s-', 'l-')).textContent = fmt(sim.settings[key]);
      sim.apply();
    };
  }
  $('b-defaults').onclick = () => {
    Object.assign(sim.settings, { cw: sim.P.counterweight, torque: 1, gain: 1, delay: 0, friction: 1, noise: 0 });
    syncLabels(); sim.apply();
  };
  $('b-reset').onclick = () => { sim.reset(); view.home(); fellAt = null; };
  $('b-pause').onclick = () => { running = !running; $('b-pause').textContent = running ? 'Pause' : 'Play'; };
  $('b-back').onclick = () => sim.kick(-1);
  $('b-fwd').onclick = () => sim.kick(1);
  $('b-follow').onclick = () => { view.follow = !view.follow; $('b-follow').classList.toggle('on', view.follow); };
  $('b-trail').onclick = () => { view.trailOn = !view.trailOn; $('b-trail').classList.toggle('on', view.trailOn); };
  document.querySelectorAll('[data-view]').forEach((b) => { b.onclick = () => view.home(b.dataset.view); });
  document.querySelectorAll('[data-speed]').forEach((b) => {
    b.onclick = () => {
      timeScale = +b.dataset.speed;
      document.querySelectorAll('[data-speed]').forEach((x) => x.classList.toggle('on', x === b));
    };
  });
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' && e.target.type !== 'range') return;
    if (e.key === 'ArrowLeft') sim.kick(-1);
    else if (e.key === 'ArrowRight') sim.kick(1);
    else if (e.key === ' ') { e.preventDefault(); $('b-pause').click(); }
    else if (e.key === 'r' || e.key === 'R') $('b-reset').click();
  });

  await choose(params.get('policy') && byId[params.get('policy')] ? params.get('policy') : 'running_gait_1210');
  if (params.get('view')) view.home(params.get('view'));
  const warm = +(params.get('warmup') || 0);        // ?warmup=N: start N decisions in (for screenshots)
  for (let k = 0; k < warm && !sim.fell; k++) { sim.decide(); view.addTrailPoint(); }
  if (warm) view.home(undefined, false);
  status('');
  $('sim-stage').classList.add('ready');
  if (params.has('shot')) {                     // figure rendering: one still frame, no loop
    view.controls.enableDamping = false;
    view.render();
    view.render();
    document.title = 'shot-ready';
    return;
  }

  const torqueBars = [...document.querySelectorAll('.sim-tq i')];
  let last = performance.now(), debt = 0, simDone = 0, lastRate = performance.now();
  function frame(now) {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (running && !sim.fell) {
      debt += dt * timeScale;
      let n = 0;
      while (debt >= sim.C.ctrl_dt && n < 6) {
        sim.decide(); view.addTrailPoint();
        debt -= sim.C.ctrl_dt; n++; simDone += sim.C.ctrl_dt;
      }
      if (n === 6) debt = 0;                    // cannot keep up: slow down rather than spiral
    }
    if (sim.fell) {
      if (fellAt === null) fellAt = now;
      $('sim-fell').classList.add('on');
      if (now - fellAt > 1800) { sim.reset(); view.home(); fellAt = null; }
    } else {
      $('sim-fell').classList.remove('on');
    }
    view.render();
    torqueBars.forEach((b, i) => {
      const f = Math.min(1, sim.tau[i] || 0);
      b.style.height = `${(f * 54).toFixed(1)}px`;
      b.classList.toggle('hot', f > 0.95);
    });
    if (now - lastRate > 500) {
      const wall = (now - lastRate) / 1000;
      $('t-speed').textContent = `${sim.speed().toFixed(2)} m/s`;
      $('t-dist').textContent = `${sim.distance().toFixed(1)} m`;
      $('t-hip').textContent = `${(sim.hip() * 1000).toFixed(0)} mm`;
      $('t-steps').textContent = `${sim.steps}`;
      $('t-rt').textContent = running ? `${Math.round((simDone / wall) * 100)} %` : 'paused';
      simDone = 0; lastRate = now;
    }
    drawChart($('sim-chart'), sim.trace, sim.P);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

main().catch((e) => {
  console.error(e);
  status(`The simulation could not start in this browser: ${e.message || e}. ` +
    'It needs WebAssembly and WebGL 2 (a recent Chrome, Edge, Firefox or Safari on a desktop works best).');
  const t = $('sim-test');
  if (t) t.textContent = JSON.stringify({ error: String((e && e.stack) || e) });
});
