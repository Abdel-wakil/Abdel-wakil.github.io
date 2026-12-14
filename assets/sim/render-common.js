// Shared 3D drawing for the biped pages: CAD meshes (written by rl/export_web.py), materials matching the
// real robot, the lit stage (studio environment, soft shadows, lab floor). Used by sim.js and viewer.js.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

export async function fetchMeshes(base, total, onProgress) {
  const r = await fetch(new URL('meshes.bin.gz', base));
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
export function makeMaterials() {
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
export const MAT_ORDER = ['white', 'black', 'steel', 'copper', 'anodized', 'alu', 'carbon', 'rubber'];

export function meshGeometry(buf, g) {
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

export function floorTexture(renderer) {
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

// renderer + scene with the studio environment, a soft backdrop, key/rim/fill lights and the lab floor
export function createStage(canvas, { small = false } = {}) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, small ? 1.5 : 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const scene = new THREE.Scene();
  const sky = document.createElement('canvas');               // backdrop, darker at the top
  sky.width = 2; sky.height = 256;
  const sg = sky.getContext('2d'), grad = sg.createLinearGradient(0, 0, 0, 256);
  grad.addColorStop(0, '#07090b'); grad.addColorStop(0.62, '#161b21'); grad.addColorStop(1, '#232930');
  sg.fillStyle = grad; sg.fillRect(0, 0, 2, 256);
  const skyTex = new THREE.CanvasTexture(sky);
  skyTex.colorSpace = THREE.SRGBColorSpace;
  scene.background = skyTex;
  scene.fog = new THREE.Fog(0x1a1f25, 4.5, 12);
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.7;

  scene.add(new THREE.HemisphereLight(0xdde6f0, 0x22262b, 0.9));
  const key = new THREE.DirectionalLight(0xfff4e8, 2.6);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.bias = -0.0002;
  key.shadow.normalBias = 0.015;
  key.shadow.radius = 4;
  const sc = key.shadow.camera;
  sc.left = -0.8; sc.right = 0.8; sc.top = 0.8; sc.bottom = -0.8; sc.near = 0.5; sc.far = 8;
  const rim = new THREE.DirectionalLight(0xbcd7ff, 1.1);
  scene.add(key, key.target, rim, rim.target);

  const floor = new THREE.Mesh(new THREE.PlaneGeometry(30, 30),
    new THREE.MeshStandardMaterial({ map: floorTexture(renderer), roughness: 0.82, metalness: 0 }));
  floor.receiveShadow = true;
  scene.add(floor);

  const camera = new THREE.PerspectiveCamera(35, 1, 0.02, 40);
  camera.up.set(0, 0, 1);
  return { renderer, scene, camera, key, rim };
}

// light the robot from the same side wherever it is
export function aimLights(stage, t) {
  stage.key.position.set(t.x + 1.2, t.y - 1.6, 3.2);
  stage.key.target.position.set(t.x, t.y, 0.1);
  stage.rim.position.set(t.x - 1.5, t.y + 1.4, 1.2);
  stage.rim.target.position.set(t.x, t.y, 0.2);
}

// the teal circle the robot runs on
export function addTrack(scene, px, py) {
  const ring = new THREE.Mesh(new THREE.RingGeometry(1.292, 1.308, 256),
    new THREE.MeshBasicMaterial({ color: 0x1fe0b8, transparent: true, opacity: 0.45, depthWrite: false }));
  ring.position.set(px, py, 0.0008);
  scene.add(ring);
  return ring;
}

// the robot and rig from the CAD meshes: one THREE.Group per MuJoCo body (pose them from xpos / xquat)
export function addRig(scene, S, meshBuf) {
  const materials = makeMaterials();
  const matList = MAT_ORDER.map((n) => materials[n]);
  const bodies = S.body_names.map(() => { const g = new THREE.Group(); scene.add(g); return g; });
  let cw = null;
  for (const g of S.geoms) {
    let obj;
    if (g.type === 'mesh') {
      obj = new THREE.Mesh(meshGeometry(meshBuf, g), matList);
    } else if (g.type === 'cylinder' && g.name === 'counterweight') {
      const geo = new THREE.CylinderGeometry(g.size[0], g.size[0], 2 * g.size[1], 64);
      geo.rotateX(Math.PI / 2);
      obj = new THREE.Mesh(geo, materials.steel);
      cw = obj;
    } else {
      continue;
    }
    obj.castShadow = true;
    obj.receiveShadow = true;
    obj.position.set(...g.pos);
    obj.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
    bodies[g.body].add(obj);
  }
  return { bodies, cw, materials };
}

export function poseBodies(bodies, xp, xq) {
  bodies.forEach((g, i) => {
    g.position.set(xp[i * 3], xp[i * 3 + 1], xp[i * 3 + 2]);
    g.quaternion.set(xq[i * 4 + 1], xq[i * 4 + 2], xq[i * 4 + 3], xq[i * 4]);
  });
}
