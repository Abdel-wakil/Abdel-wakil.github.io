// Physics + policy for the biped simulation (no drawing): MuJoCo WebAssembly runs the training model,
// the trained networks run in plain JavaScript. Mirrors rl/biped_env.py (checked by rl/export_web.py).

// sensor noise per observation entry at level 1 (same as training, rl/mjx_env.py OBS_NOISE)
const OBS_NOISE = [0.01, 0.01, 0.01, 0.01, 0.03, 0.03, 0.03, 0.03, 0.03, 0.05, 0.06, 0, 0, 0, 0, 0, 0, 0.01, 0];
const PUSH_N = 15, PUSH_S = 0.12;

// ------------------------------------------------------------------ policy network
export class Policy {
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
export class BipedSim {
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
    this.contact = [true, true];
    this.tau = [0, 0, 0, 0];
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
    this.tau = tau;
    this.contact = contact;
    const tq = [0, 1, 2, 3].map((i) => af[C.act[i]]);                          // signed joint torque, N m
    this.trace.push({ t: d.time, v: this.speed(), cL: contact[0], cR: contact[1], tau: Math.max(...tau), h: this.hip(), tq });
    if (this.trace.length > 300) this.trace.shift();
    const h = this.hip();
    if (!(h > 0.17) || !Number.isFinite(h)) this.fell = true;
  }

  kick(sign) { this.push = { f: sign * PUSH_N, left: PUSH_S }; }

  feet() {                                     // world positions of the two foot contact points
    const g = this.data.geom_xpos;
    return this.C.foot_geoms.map((id, i) => [g[id * 3], g[id * 3 + 1], g[id * 3 + 2] - this.footR[i]]);
  }
}

