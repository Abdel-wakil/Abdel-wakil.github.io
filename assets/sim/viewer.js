// Static 3D viewer for the project page: the simulation model, frozen mid-stride (a pose recorded from the
// trained 12.10 policy by rl/export_web.py), drawn from the CAD at full resolution. Drag to look all
// around it. No physics engine is loaded here, only three.js and the meshes; the full interactive
// simulation is projects/biped-sim.html.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { fetchMeshes, createStage, aimLights, addTrack, addRig, poseBodies } from './render-common.js?v=2';

const BASE = new URL('./', import.meta.url);

async function start(box) {
  const canvas = box.querySelector('canvas');
  const bar = box.querySelector('.rv-progress i');
  const scene = await fetch(new URL('scene.json', BASE)).then((r) => r.json());
  const meshBuf = await fetchMeshes(BASE, scene.mesh_gz_bytes, (f) => { if (bar) bar.style.width = `${f * 100}%`; });

  const stage = createStage(canvas, { small: window.innerWidth < 700 });
  const { renderer, camera } = stage;
  const S = scene;
  const xp = S.showcase.xpos, xq = S.showcase.xquat;
  const iy = S.body_names.indexOf('boom_yaw'), it = S.consts.torso;
  const px = xp[iy * 3], py = xp[iy * 3 + 1];
  addTrack(stage.scene, px, py);
  const { bodies } = addRig(stage.scene, S, meshBuf);
  poseBodies(bodies, xp, xq);
  const t = new THREE.Vector3(xp[it * 3], xp[it * 3 + 1], xp[it * 3 + 2]);
  aimLights(stage, t);

  // three-quarter view from outside the circle, slightly ahead of the robot
  const r = new THREE.Vector2(t.x - px, t.y - py).normalize(), tan = new THREE.Vector2(-r.y, r.x);
  const controls = new OrbitControls(camera, canvas);
  controls.target.set(t.x, t.y, 0.2);
  camera.position.set(t.x + r.x * 0.95 + tan.x * 0.55, t.y + r.y * 0.95 + tan.y * 0.55, 0.45);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI * 0.49;
  controls.minDistance = 0.3;
  controls.maxDistance = 4;
  controls.enablePan = false;
  controls.autoRotate = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  controls.autoRotateSpeed = 0.6;
  controls.addEventListener('start', () => { controls.autoRotate = false; box.classList.add('touched'); });

  let visible = true, dirty = true;
  controls.addEventListener('change', () => { dirty = true; });
  new IntersectionObserver((e) => { visible = e[0].isIntersecting; }).observe(box);

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight, pr = renderer.getPixelRatio();
    if (canvas.width !== Math.floor(w * pr) || canvas.height !== Math.floor(h * pr)) {
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      dirty = true;
    }
  }
  function frame() {
    if (visible) {
      resize();
      controls.update();                       // auto-rotation and damping
      if (dirty) { renderer.render(stage.scene, camera); dirty = false; }
    }
    requestAnimationFrame(frame);
  }
  renderer.render(stage.scene, camera);
  box.classList.add('ready');
  frame();
}

document.querySelectorAll('.rig-viewer').forEach((box) => {
  const go = () => start(box).catch((e) => {
    console.error(e);
    box.classList.add('failed');            // keeps the still image
  });
  if (!('IntersectionObserver' in window)) { go(); return; }
  const io = new IntersectionObserver((entries) => {
    if (entries[0].isIntersecting) { io.disconnect(); go(); }
  }, { rootMargin: '300px' });
  io.observe(box);
});
