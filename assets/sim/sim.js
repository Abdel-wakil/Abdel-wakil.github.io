// Interactive simulation of the planar biped on its boom rig.
// MuJoCo (official WebAssembly build) runs the same physics model the policies were trained on
// (1 ms step, ODrive position servos); the trained neural networks run here in plain JavaScript,
// 50 decisions per second, exactly as in rl/biped_env.py. Assets are written by rl/export_web.py.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import loadMujoco from 'https://cdn.jsdelivr.net/npm/@mujoco/mujoco@4.0.1/mujoco.js';

const BASE = new URL('./', import.meta.url);
// sensor noise per observation entry at level 1 (same as training, rl/mjx_env.py OBS_NOISE)
const OBS_NOISE = [0.01, 0.01, 0.01, 0.01, 0.03, 0.03, 0.03, 0.03, 0.03, 0.05, 0.06, 0, 0, 0, 0, 0, 0, 0.01, 0];
const PUSH_N = 15, PUSH_S = 0.12;

const $ = (id) => document.getElementById(id);
const status = (txt) => { const el = $('sim-status'); if (el) el.textContent = txt; };

// ------------------------------------------------------------------ policy network
class Policy {
  constructor(buf) {
    const f = new Float32Array(buf);
    let o = 0;
    const take = (n) => { const a = f.subarray(o, o + n); o += n; return a; };
    this.mean = take(19); this.std = take(19);
    this.layers = [];
    const sizes = [[19, 128], [128, 128], [128, 128], [128, 8]];
    for (const [nin, nout] of sizes) this.layers.push({ W: take(nin * nout), b: take(nout), nin, nout });
    this.buf = [new Float32Array(128), new Float32Array(128)];
  }
  act(obs) {                                   // obs: 19 numbers -> 4 actions in -1..1
    let x = new Float32Array(19);
    for (let i = 0; i < 19; i++) x[i] = (obs[i] - this.mean[i]) / this.std[i];
    this.layers.forEach((L, li) => {
      const y = li === 3 ? new Float32Array(8) : this.buf[li % 2];
      for (let j = 0; j < L.nout; j++) y[j] = L.b[j];
      for (let i = 0; i < L.nin; i++) {
        const xi = x[i], row = i * L.nout;
        if (xi === 0) continue;
        for (let j = 0; j < L.nout; j++) y[j] += xi * L.W[row + j];
      }
      if (li < 3) for (let j = 0; j < L.nout; j++) y[j] = y[j] / (1 + Math.exp(-y[j]));    // silu
      x = y;
    });
    return [Math.tanh(x[0]), Math.tanh(x[1]), Math.tanh(x[2]), Math.tanh(x[3])];
  }
}

function gauss() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ------------------------------------------------------------------ simulation
class BipedSim {
  constructor(mj, scene, mjb) {
    this.mj = mj;
    this.S = scene;
    this.C = scene.consts;
    const vfs = new mj.MjVFS();
    vfs.addBuffer('model.mjb', new Uint8Array(mjb));
    this.model = mj.MjModel.from_binary_path('model.mjb', vfs);
    vfs.delete();
    this.data = new mj.MjData(this.model);
    const m = this.model;
    this.nominal = {                           // model parameters the sliders scale
      gain: Array.from(m.actuator_gainprm), bias: Array.from(m.actuator_biasprm),
      force: Array.from(m.actuator_forcerange), fric: Array.from(m.geom_friction),
    };
    this.footR = this.C.foot_geoms.map((g) => m.geom_size[g * 3]);
    this.settings = { cw: 5, torque: 1, gain: 1, delay: 0, friction: 1, noise: 0 };
    this.policy = null;
    this.P = null;
  }

  apply() {                                    // push slider values into the MuJoCo model
    const m = this.model, s = this.settings, n = this.nominal, C = this.C;
    m.body_mass[C.cw_body] = s.cw;
    const inert = [9e-3, 5.5e-3, 5.5e-3];
    for (let k = 0; k < 3; k++) m.body_inertia[C.cw_body * 3 + k] = inert[k] * s.cw / 5;
    const gp = m.actuator_gainprm, bp = m.actuator_biasprm, fr = m.actuator_forcerange;
    for (let i = 0; i < 4; i++) {
      gp[i * 10] = n.gain[i * 10] * s.gain;
      bp[i * 10 + 1] = n.bias[i * 10 + 1] * s.gain;
      bp[i * 10 + 2] = n.bias[i * 10 + 2] * s.gain;
      fr[i * 2] = n.force[i * 2] * s.torque;
      fr[i * 2 + 1] = n.force[i * 2 + 1] * s.torque;
    }
    const gf = m.geom_friction;
    for (let g = 0; g < m.ngeom; g++) gf[g * 3] = n.fric[g * 3] * s.friction;
  }

  setPolicy(P, weights) {
    this.P = P;
    this.policy = new Policy(weights);
  }

  reset() {
    const mj = this.mj, m = this.model, d = this.data, C = this.C;
    this.apply();
    mj.mj_resetData(m, d);
    const qpos = d.qpos, ctrl = d.ctrl;
    for (let i = 0; i < 4; i++) { qpos[C.qadr[i]] = C.nominal[i]; ctrl[C.act[i]] = C.nominal[i]; }
    C.passive_qadr.forEach(([fq, pq], i) => { const knee = C.nominal[1 + 2 * i]; qpos[fq] = -knee; qpos[pq] = knee; });
    qpos[C.pitch_qadr] = C.start_pitch;
    const settle = Math.round(0.2 / C.timestep);
    for (let k = 0; k < settle; k++) mj.mj_step(m, d);
    this.t = 0;
    this.prevA = [0, 0, 0, 0];
    this.queue = [];
    this.active = C.nominal.slice();
    this.push = { f: 0, left: 0 };
    this.fell = false;
    this.y0 = d.qpos[C.yaw_qadr];
    this.trace = [];
    this.steps = 0;
    this.lastContact = [true, true];
  }

  hip() { return this.data.xpos[this.C.torso * 3 + 2]; }
  speed() { return this.data.qvel[this.C.yaw_dadr] * this.C.boom_radius; }
  distance() { return (this.data.qpos[this.C.yaw_qadr] - this.y0) * this.C.boom_radius; }

  obs() {
    const d = this.data, C = this.C, P = this.P;
    const qpos = d.qpos, qvel = d.qvel, ph = 2 * Math.PI * this.t / P.period;
    const o = [];
    for (let i = 0; i < 4; i++) o.push(qpos[C.qadr[i]] - C.nominal[i]);
    for (let i = 0; i < 4; i++) o.push(qvel[C.dadr[i]] * 0.1);
    o.push(qpos[C.pitch_qadr] * 10, qvel[C.pitch_dadr], qvel[C.yaw_dadr] * C.boom_radius * 3);
    o.push(...this.prevA, Math.sin(ph), Math.cos(ph), (this.hip() - 0.28) * 10, P.speed * 3);
    if (this.settings.noise > 0) for (let i = 0; i < 19; i++) o[i] += gauss() * OBS_NOISE[i] * this.settings.noise;
    return o;
  }

  // one 20 ms decision: sense -> network -> ODrive targets -> 20 physics steps
  decide() {
    const mj = this.mj, m = this.model, d = this.data, C = this.C, P = this.P;
    const a = this.policy.act(this.obs()).map((v) => Math.max(-1, Math.min(1, v)));
    const qpos = d.qpos;
    const target = [];
    for (let i = 0; i < 4; i++) {
      const q = qpos[C.qadr[i]];
      let tg = Math.min(C.hi[i], Math.max(C.lo[i], C.nominal[i] + a[i] * P.scale[i]));
      tg = q + Math.max(-P.max_err[i], Math.min(P.max_err[i], tg - q));     // ODrive vel_limit
      target.push(tg);
    }
    this.queue.push({ t: d.time, ctrl: target });
    // push force on the torso (forward = -y of the torso frame)
    if (this.push.left > 0) {
      const R = d.xmat, b = C.torso * 9, f = this.push.f;
      const xf = d.xfrc_applied;
      xf[C.torso * 6] = -R[b + 1] * f; xf[C.torso * 6 + 1] = -R[b + 4] * f; xf[C.torso * 6 + 2] = -R[b + 7] * f;
      this.push.left -= C.ctrl_dt;
    } else {
      const xf = d.xfrc_applied;
      xf[C.torso * 6] = 0; xf[C.torso * 6 + 1] = 0; xf[C.torso * 6 + 2] = 0;
    }
    const delay = this.settings.delay / 1000;
    for (let k = 0; k < C.n_sub; k++) {
      while (this.queue.length && this.queue[0].t + delay <= d.time + 1e-9) this.active = this.queue.shift().ctrl;
      const ctrl = d.ctrl;
      for (let i = 0; i < 4; i++) ctrl[C.act[i]] = this.active[i];
      mj.mj_step(m, d);
    }
    this.t += C.ctrl_dt;
    this.prevA = a;
    // telemetry
    const gx = d.geom_xpos;
    const contact = C.foot_geoms.map((g, i) => gx[g * 3 + 2] - this.footR[i] < 0.002);
    contact.forEach((c, i) => { if (c && !this.lastContact[i]) this.steps += 1; });
    this.lastContact = contact;
    const af = d.actuator_force;
    const tau = [0, 1, 2, 3].map((i) => Math.abs(af[C.act[i]]) / (C.tau_max[i] * this.settings.torque));
    this.trace.push({ t: d.time, v: this.speed(), cL: contact[0], cR: contact[1], tau: Math.max(...tau), h: this.hip() });
    if (this.trace.length > 300) this.trace.shift();
    const h = this.hip();
    if (!(h > 0.17) || !Number.isFinite(h)) this.fell = true;
  }

  kick(sign) { this.push = { f: sign * PUSH_N, left: PUSH_S }; }
}

// ------------------------------------------------------------------ drawing
class View {
  constructor(canvas, sim, meshBuf) {
    this.sim = sim;
    const S = sim.S;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b0d0f);
    this.scene.fog = new THREE.Fog(0x0b0d0f, 6, 14);
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.02, 50);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.follow = true;

    this.scene.add(new THREE.HemisphereLight(0xdfe8f0, 0x202428, 1.4));
    const sun = new THREE.DirectionalLight(0xffffff, 2.2);
    sun.position.set(2, -3, 4);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    const sc = sun.shadow.camera;
    sc.left = -1; sc.right = 1; sc.top = 1; sc.bottom = -1; sc.near = 0.5; sc.far = 10;
    this.sun = sun;
    this.scene.add(sun, sun.target);

    // floor: dark plane + grid + the circle the robot runs on
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(30, 30),
      new THREE.MeshStandardMaterial({ color: 0x15181c, roughness: 0.95 }));
    floor.receiveShadow = true;
    this.scene.add(floor);
    const grid = new THREE.GridHelper(30, 120, 0x2c323a, 0x1d2228);
    grid.rotation.x = Math.PI / 2;
    grid.position.z = 0.0005;
    this.scene.add(grid);
    const pivot = this.pivot();
    const ring = new THREE.Mesh(new THREE.RingGeometry(1.28, 1.32, 160),
      new THREE.MeshBasicMaterial({ color: 0x1fe0b8, transparent: true, opacity: 0.35 }));
    ring.position.set(pivot[0], pivot[1], 0.001);
    this.scene.add(ring);

    // bodies and their geoms
    const verts = new Float32Array(meshBuf, 0, S.n_verts * 3);
    const faces = new Uint32Array(meshBuf, S.n_verts * 12, S.n_faces * 3);
    this.bodies = S.body_names.map(() => { const g = new THREE.Group(); this.scene.add(g); return g; });
    const mats = new Map();
    const mat = (rgba) => {
      const k = rgba.join(',');
      if (!mats.has(k)) {
        const c = new THREE.Color(rgba[0], rgba[1], rgba[2]);
        const grey = Math.abs(rgba[0] - rgba[2]) < 0.05;
        mats.set(k, new THREE.MeshStandardMaterial({ color: c, roughness: grey ? 0.55 : 0.45,
          metalness: grey && rgba[0] > 0.3 ? 0.55 : 0.1 }));
      }
      return mats.get(k);
    };
    for (const g of S.geoms) {
      let geo;
      if (g.type === 'mesh') {
        geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(verts.slice(g.v_off * 3, (g.v_off + g.v_n) * 3), 3));
        geo.setIndex(new THREE.BufferAttribute(faces.slice(g.f_off * 3, (g.f_off + g.f_n) * 3), 1));
        geo.computeVertexNormals();
      } else if (g.type === 'cylinder' && g.name === 'counterweight') {
        geo = new THREE.CylinderGeometry(g.size[0], g.size[0], 2 * g.size[1], 40);
        geo.rotateX(Math.PI / 2);
      } else {
        continue;                                   // floor plane and helper shapes: drawn above
      }
      const mesh = new THREE.Mesh(geo, mat(g.rgba));
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.position.set(...g.pos);
      mesh.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
      if (g.name === 'counterweight') this.cw = mesh;
      this.bodies[g.body].add(mesh);
    }
    this.update();
    this.home();
  }

  home() {                                     // side view from outside the circle, slightly ahead
    const t = this.torso(), [px, py] = this.pivot();
    const r = new THREE.Vector2(t.x - px, t.y - py).normalize();
    this.controls.target.set(t.x, t.y, 0.22);
    this.camera.position.set(t.x + r.x * 1.05 - r.y * 0.4, t.y + r.y * 1.05 + r.x * 0.4, 0.42);
    this.lastAngle = Math.atan2(t.y - py, t.x - px);
  }

  pivot() {
    const b = this.sim.model.body_pos;         // the boom_yaw body sits on the pivot
    const id = this.sim.S.body_names.indexOf('boom_yaw');
    return [b[id * 3], b[id * 3 + 1], b[id * 3 + 2]];
  }

  torso() {
    const x = this.sim.data.xpos, i = this.sim.C.torso;
    return new THREE.Vector3(x[i * 3], x[i * 3 + 1], x[i * 3 + 2]);
  }

  update() {
    const d = this.sim.data, xp = d.xpos, xq = d.xquat;
    this.bodies.forEach((g, i) => {
      g.position.set(xp[i * 3], xp[i * 3 + 1], xp[i * 3 + 2]);
      g.quaternion.set(xq[i * 4 + 1], xq[i * 4 + 2], xq[i * 4 + 3], xq[i * 4]);
    });
    if (this.cw) this.cw.visible = this.sim.settings.cw > 0.05;
  }

  resize() {
    const c = this.renderer.domElement, w = c.clientWidth, h = c.clientHeight;
    if (c.width !== Math.floor(w * this.renderer.getPixelRatio()) || c.height !== Math.floor(h * this.renderer.getPixelRatio())) {
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }
  }

  render() {
    this.resize();
    this.update();
    const t = this.torso(), [px, py] = this.pivot();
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
    this.sun.position.set(t.x + 1.5, t.y - 2, 3.5);
    this.sun.target.position.set(t.x, t.y, 0);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

// ------------------------------------------------------------------ strip chart
function drawChart(canvas, trace, P) {
  const ctx = canvas.getContext('2d');
  const w = canvas.width = canvas.clientWidth * devicePixelRatio;
  const h = canvas.height = canvas.clientHeight * devicePixelRatio;
  ctx.clearRect(0, 0, w, h);
  if (!trace.length) return;
  const n = 300, dx = w / n, lane = h * 0.12, top = h * 0.06;
  ctx.font = `${10 * devicePixelRatio}px DM Mono, monospace`;
  // foot contacts
  [['cL', 'LEFT FOOT', 0], ['cR', 'RIGHT FOOT', 1]].forEach(([k, label, row]) => {
    const y = top + row * (lane + 4 * devicePixelRatio);
    ctx.fillStyle = '#1d2228';
    ctx.fillRect(0, y, w, lane);
    ctx.fillStyle = row ? '#e8b64c' : '#1fe0b8';
    trace.forEach((s, i) => { if (s[k]) ctx.fillRect((n - trace.length + i) * dx, y, dx + 0.5, lane); });
    ctx.fillStyle = '#a3acb8';
    ctx.fillText(label, 4 * devicePixelRatio, y + lane * 0.75);
  });
  // speed and peak torque
  const y0 = top + 2 * lane + 14 * devicePixelRatio, ph = h - y0 - 4 * devicePixelRatio;
  ctx.strokeStyle = '#313640';
  ctx.strokeRect(0, y0, w, ph);
  const vmax = 1.2;
  const line = (key, scale, color) => {
    ctx.strokeStyle = color; ctx.lineWidth = 1.5 * devicePixelRatio; ctx.beginPath();
    trace.forEach((s, i) => {
      const x = (n - trace.length + i) * dx, y = y0 + ph - Math.max(0, Math.min(1, s[key] / scale)) * ph;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
  };
  ctx.setLineDash([4 * devicePixelRatio, 4 * devicePixelRatio]);
  ctx.strokeStyle = '#6a7280';
  const ty = y0 + ph - (P.speed / vmax) * ph;
  ctx.beginPath(); ctx.moveTo(0, ty); ctx.lineTo(w, ty); ctx.stroke();
  ctx.setLineDash([]);
  line('tau', 1.0, 'rgba(232,96,76,0.75)');
  line('v', vmax, '#1fe0b8');
  ctx.fillStyle = '#1fe0b8';
  ctx.fillText('SPEED (dashed: target)', 4 * devicePixelRatio, y0 + 12 * devicePixelRatio);
  ctx.fillStyle = 'rgba(232,96,76,0.9)';
  ctx.fillText('PEAK MOTOR TORQUE / LIMIT', w * 0.5, y0 + 12 * devicePixelRatio);
}

// ------------------------------------------------------------------ app
async function fetchBuf(name) {
  const r = await fetch(new URL(name, BASE));
  if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
  return r.arrayBuffer();
}

async function main() {
  const params = new URLSearchParams(location.search);
  status('Loading the MuJoCo physics engine (WebAssembly, ~3 MB download)…');
  const [mj, scene, mjb, meshBuf] = await Promise.all([
    loadMujoco(), fetch(new URL('scene.json', BASE)).then((r) => r.json()), fetchBuf('model.mjb'), fetchBuf('meshes.bin'),
  ]);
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
      const t0 = performance.now();
      for (let k = 0; k < 500 && !sim.fell; k++) sim.decide();
      out[p.id] = { fell: sim.fell, speed: +(sim.distance() / sim.t).toFixed(3), target: p.speed,
        ms_per_decision: +((performance.now() - t0) / 500).toFixed(2), steps: sim.steps };
    }
    $('sim-test').textContent = JSON.stringify(out);
    status('self-test done');
    return;
  }

  const view = new View($('sim-canvas'), sim, meshBuf);
  let running = true, timeScale = 1, fellAt = null;

  const ui = {
    choose: async (id) => {
      const P = byId[id];
      sim.setPolicy(P, await getWeights(id));
      sim.settings.cw = P.counterweight;
      $('s-cw').value = P.counterweight;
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
    },
  };

  // gait buttons
  const list = $('sim-policies');
  scene.policies.filter((p) => p.group === 'final').forEach((p) => {
    const b = document.createElement('button');
    b.className = 'sim-chip';
    b.dataset.policy = p.id;
    b.textContent = p.label;
    b.onclick = () => ui.choose(p.id);
    list.appendChild(b);
  });
  // learning slider
  const learn = scene.policies.filter((p) => p.group === 'learning');
  const ls = $('s-learn');
  ls.max = learn.length - 1;
  ls.oninput = () => { $('l-learn').textContent = learn[+ls.value].label; };
  ls.onchange = () => ui.choose(learn[+ls.value].id);
  $('b-learn').onclick = () => ui.choose(learn[+ls.value].id);
  ls.oninput();

  // robot sliders
  const sliders = {
    's-cw': ['cw', (v) => `${(+v).toFixed(1)} kg`],
    's-torque': ['torque', (v) => `${Math.round(v * 100)} %`],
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

  await ui.choose(params.get('policy') && byId[params.get('policy')] ? params.get('policy') : 'running_gait_1210');
  const warm = +(params.get('warmup') || 0);        // ?warmup=N: start N decisions in (for screenshots)
  for (let k = 0; k < warm && !sim.fell; k++) { sim.decide(); view.render(); }
  status('');
  $('sim-stage').classList.add('ready');

  // ---- main loop: physics in real time (decisions of 20 ms), drawing every frame
  let last = performance.now(), debt = 0, cpu = 0, frames = 0, simDone = 0, lastRate = performance.now();
  function frame(now) {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (running && !sim.fell) {
      debt += dt * timeScale;
      const t0 = performance.now();
      let n = 0;
      while (debt >= sim.C.ctrl_dt && n < 6) { sim.decide(); debt -= sim.C.ctrl_dt; n++; simDone += sim.C.ctrl_dt; }
      if (n === 6) debt = 0;                    // cannot keep up: slow down rather than spiral
      cpu += performance.now() - t0;
    }
    if (sim.fell) {
      if (fellAt === null) fellAt = now;
      $('sim-fell').classList.add('on');
      if (now - fellAt > 1800) { sim.reset(); view.home(); fellAt = null; }
    } else {
      $('sim-fell').classList.remove('on');
    }
    view.render();
    frames++;
    if (now - lastRate > 500) {
      const wall = (now - lastRate) / 1000;
      $('t-speed').textContent = `${sim.speed().toFixed(2)} m/s`;
      $('t-dist').textContent = `${sim.distance().toFixed(1)} m`;
      $('t-hip').textContent = `${(sim.hip() * 1000).toFixed(0)} mm`;
      $('t-steps').textContent = `${sim.steps}`;
      $('t-rt').textContent = running ? `${Math.round((simDone / wall) * 100)} %` : 'paused';
      simDone = 0; cpu = 0; frames = 0; lastRate = now;
    }
    drawChart($('sim-chart'), sim.trace, sim.P);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

main().catch((e) => {
  console.error(e);
  status(`The simulation could not start in this browser: ${e.message || e}. ` +
    'It needs WebAssembly and WebGL (a recent Chrome, Edge, Firefox or Safari on a desktop works best).');
  const t = $('sim-test');
  if (t) t.textContent = JSON.stringify({ error: String(e && e.stack || e) });
});
