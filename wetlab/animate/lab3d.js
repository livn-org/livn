// 3D view of the wet lab for the animated plan page. animate.py inlines this module into the page.
// It reads the plan from window.labCore and poses the scene at the page's time. Carriages ride the rail,
// arms reach into incubators by inverse kinematics, and plates are picked and placed. A pipette changes
// media, and stimulation makes the plate glow. The plan fixes which action runs when; the motions inside an
// action are an illustration.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

const core = window.labCore;
const host = document.getElementById('view3d');
const V3 = THREE.Vector3;

// Lab geometry in metres. The rail runs along x and north is -z.
const SP = 1.6;                                   // rail slot spacing
const FRONT = 0.85, INC_W = 0.7, INC_D = 0.6;     // incubator front face |z|, width, depth
const BENCH = 0.78, BASE_H = 0.08, CH_H = 0.66;   // bench top, incubator base, chamber height
const CH0 = BENCH + BASE_H;                       // chamber floor
const SHELF = [CH0 + 0.08, CH0 + 0.33];           // shelf tops
const DEPTH = 0.27;                               // plate centre behind the front face
const PL = { w: 0.19, h: 0.024, d: 0.13 };        // culture plate
const CAR_TOP = 0.86, SH = 0.3;                   // carriage top, shoulder height above it
const L1 = 0.55, L2 = 0.47, L3 = 0.135;           // upper arm, forearm, wrist to grip point
const DECK = 0.3;                                 // plate trays on the carriage, either side of the arm
const ARMS = {
  m1: { track: -0.17, sgn: -1, color: 0x1f5fbf, name: 'M1', css: '#1f5fbf' },
  m2: { track: 0.17, sgn: 1, color: 0xb45309, name: 'M2', css: '#b45309' },
};
const KIND_COLOR = { 'stimulate': 0x8b5cf6, 'change-media': 0x0e9fbf, 'replace-cells': 0xdb2777, 'transfer-cells': 0x84cc16 };
const CAMS = {
  overview: { pos: [1.7, 4.7, 4.7], target: [0, 0.92, -0.15] },
  north: { pos: [0.3, 3.2, 3.1], target: [0, 1.0, -1.05] },
  south: { pos: [-0.3, 3.2, -3.1], target: [0, 1.0, 1.05] },
};
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const ease = (u) => { const v = clamp(u, 0, 1); return v * v * (3 - 2 * v); };
const ramp = (t, a, b) => ease((t - a) / Math.max(1e-6, b - a));
const mixYaw = (a, b, u) => { let d = b - a; d = ((((d + Math.PI / 2) % Math.PI) + Math.PI) % Math.PI) - Math.PI / 2; return a + d * u; };
const stats = { misses: 0, nan: 0, frames: 0 };

// Renderer, scene, camera.
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.92;
host.appendChild(renderer.domElement);
const labels = new CSS2DRenderer();
labels.domElement.className = 'labels3d';
host.appendChild(labels.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xc9d0d6);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.42;
const camera = new THREE.PerspectiveCamera(38, 16 / 9, 0.05, 80);
camera.position.set(...CAMS.overview.pos);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(...CAMS.overview.target);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.495;
controls.minDistance = 0.8;
controls.maxDistance = 14;
controls.update();

scene.add(new THREE.HemisphereLight(0xffffff, 0x9aa3ad, 0.32));
const sun = new THREE.DirectionalLight(0xfff6ea, 2.5);
sun.position.set(3.2, 7.5, 4.2);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -6, right: 6, top: 5, bottom: -5, near: 1, far: 22 });
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.02;
scene.add(sun);
const fill = new THREE.DirectionalLight(0xeef3ff, 0.7);
fill.position.set(-3, 5, -6);
scene.add(fill);

const mat = {
  steel: new THREE.MeshStandardMaterial({ color: 0xc7ccd2, metalness: 0.85, roughness: 0.3 }),
  darkSteel: new THREE.MeshStandardMaterial({ color: 0x59616b, metalness: 0.7, roughness: 0.38 }),
  white: new THREE.MeshStandardMaterial({ color: 0xe9ebed, metalness: 0.05, roughness: 0.5 }),
  bench: new THREE.MeshStandardMaterial({ color: 0x9ba3ab, metalness: 0.75, roughness: 0.34 }),
  plinth: new THREE.MeshStandardMaterial({ color: 0x3a4048, metalness: 0.25, roughness: 0.55 }),
  rubber: new THREE.MeshStandardMaterial({ color: 0x2a2e34, roughness: 0.75 }),
  glass: new THREE.MeshPhysicalMaterial({ color: 0xe8f3f8, metalness: 0, roughness: 0.04, transparent: true, opacity: 0.14, depthWrite: false }),
  wall: new THREE.MeshStandardMaterial({ color: 0xdde2e6, roughness: 0.95 }),
  cabinet: new THREE.MeshStandardMaterial({ color: 0xdde2e7, roughness: 0.5 }),
  worktop: new THREE.MeshStandardMaterial({ color: 0x2f353c, roughness: 0.35, metalness: 0.1 }),
  tape: new THREE.MeshStandardMaterial({ color: 0xf2c200, roughness: 0.6 }),
  pipette: new THREE.MeshStandardMaterial({ color: 0xe9eef2, roughness: 0.3 }),
  tip: new THREE.MeshStandardMaterial({ color: 0x9ad6e8, roughness: 0.3, transparent: true, opacity: 0.85 }),
};

function mesh(geo, m, parent, x = 0, y = 0, z = 0, shadow = true) {
  const o = new THREE.Mesh(geo, m);
  o.position.set(x, y, z);
  o.castShadow = shadow;
  o.receiveShadow = shadow;
  parent.add(o);
  return o;
}
const box = (w, h, d, m, parent, x, y, z, shadow) => mesh(new THREE.BoxGeometry(w, h, d), m, parent, x, y, z, shadow);
function cssLabel(cls, html, parent, x, y, z) {
  const div = document.createElement('div');
  div.className = cls;
  if (html != null) div.textContent = html;
  const o = new CSS2DObject(div);
  o.position.set(x, y, z);
  parent.add(o);
  return o;
}

function floorTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 512;
  const g = c.getContext('2d');
  g.fillStyle = '#b4bcc4';
  g.fillRect(0, 0, 512, 512);
  let seed = 7;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  for (let i = 0; i < 5000; i++) {
    g.fillStyle = rnd() < 0.5 ? 'rgba(255,255,255,0.10)' : 'rgba(90,100,110,0.07)';
    g.fillRect(rnd() * 512, rnd() * 512, 2, 2);
  }
  g.strokeStyle = '#a3abb4';
  g.lineWidth = 3;
  g.strokeRect(0, 0, 512, 512);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(18 / 0.75, 15 / 0.75);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

// The room: floor, walls, a run of cabinets, and floor tape around the robot zone.
{
  const floor = mesh(new THREE.PlaneGeometry(18, 15), new THREE.MeshStandardMaterial({ map: floorTexture(), roughness: 0.75 }), scene, 0, 0, 0.5);
  floor.rotation.x = -Math.PI / 2;
  floor.castShadow = false;
  const walls = [[18, 0, -6.5, 0], [18, 0, 7.5, Math.PI], [15, -9, 0.5, Math.PI / 2], [15, 9, 0.5, -Math.PI / 2]];
  for (const [w, x, z, ry] of walls) {
    const o = mesh(new THREE.PlaneGeometry(w, 3.4), mat.wall, scene, x, 1.7, z, false);
    o.rotation.y = ry;
    o.receiveShadow = true;
  }
  for (let i = -4; i <= 4; i++) {
    box(0.97, 0.84, 0.6, mat.cabinet, scene, i, 0.42, -6.15);
    box(0.3, 0.02, 0.02, mat.steel, scene, i, 0.74, -5.84);
  }
  box(9.1, 0.04, 0.66, mat.worktop, scene, 0, 0.86, -6.15);
  for (const z of [-0.74, 0.74]) box(8.7, 0.004, 0.06, mat.tape, scene, 0, 0.002, z, false);
  for (const x of [-4.32, 4.32]) box(0.06, 0.004, 1.54, mat.tape, scene, x, 0.002, 0, false);
}

let lab = new THREE.Group();
scene.add(lab);
let W = null;   // the built world for the current plan

function makeIncubator(name, k, sgn, role, x) {
  const g = new THREE.Group();
  g.position.set(x, 0, sgn * (FRONT + INC_D / 2));
  if (sgn > 0) g.rotation.y = Math.PI;        // built facing +z, toward the rail from the north
  lab.add(g);
  const fz = INC_D / 2;
  box(INC_W, BASE_H, INC_D, mat.white, g, 0, BENCH + BASE_H / 2, 0);
  const led = new THREE.MeshStandardMaterial({ color: 0x30353b, roughness: 0.4, emissive: 0x000000 });
  box(INC_W * 0.62, 0.014, 0.006, led, g, 0, BENCH + BASE_H * 0.55, fz + 0.003, false);
  box(0.09, 0.03, 0.006, mat.rubber, g, INC_W * 0.38, BENCH + BASE_H * 0.55, fz + 0.003, false);
  const top = CH0 + CH_H;
  for (const px of [-INC_W / 2 + 0.01, INC_W / 2 - 0.01]) {
    for (const pz of [-fz + 0.01, fz - 0.01]) box(0.02, CH_H, 0.02, mat.steel, g, px, CH0 + CH_H / 2, pz);
  }
  box(INC_W, 0.02, 0.02, mat.steel, g, 0, top, fz - 0.01);
  box(INC_W, 0.02, 0.02, mat.steel, g, 0, top, -fz + 0.01);
  box(0.02, 0.02, INC_D, mat.steel, g, -INC_W / 2 + 0.01, top, 0);
  box(0.02, 0.02, INC_D, mat.steel, g, INC_W / 2 - 0.01, top, 0);
  box(INC_W - 0.02, 0.006, INC_D - 0.02, mat.glass, g, 0, top, 0, false);
  box(0.012, CH_H, INC_D - 0.02, mat.white, g, -INC_W / 2 + 0.01, CH0 + CH_H / 2, 0);
  box(0.012, CH_H, INC_D - 0.02, mat.white, g, INC_W / 2 - 0.01, CH0 + CH_H / 2, 0);
  box(INC_W - 0.02, CH_H, 0.012, mat.white, g, 0, CH0 + CH_H / 2, -fz + 0.01);
  box(INC_W, 0.09, 0.14, mat.white, g, 0, top + 0.055, -fz + 0.07);
  for (const s of SHELF) box(INC_W - 0.05, 0.008, INC_D - 0.06, mat.steel, g, 0, s - 0.004, 0);
  for (const y of [top + 0.02, CH0 - 0.012]) box(2 * INC_W + 0.06, 0.016, 0.022, mat.steel, g, INC_W / 2 + 0.03, y, fz + 0.03);
  const door = new THREE.Group();
  door.position.set(0, CH0 + CH_H / 2, fz + 0.016);
  g.add(door);
  box(INC_W - 0.01, CH_H - 0.01, 0.006, mat.glass, door, 0, 0, 0, false);
  box(INC_W, 0.03, 0.016, mat.steel, door, 0, CH_H / 2 - 0.015, 0);
  box(INC_W, 0.03, 0.016, mat.steel, door, 0, -CH_H / 2 + 0.015, 0);
  box(0.024, CH_H, 0.016, mat.steel, door, -INC_W / 2 + 0.012, 0, 0);
  box(0.024, CH_H, 0.016, mat.steel, door, INC_W / 2 - 0.012, 0, 0);
  box(0.16, 0.022, 0.03, mat.rubber, door, 0, -CH_H / 2 + 0.05, 0.016);
  const label = cssLabel('il', null, g, 0, top + 0.36, 0);
  label.element.innerHTML = '<b></b> <span class="ro"></span><div class="st"></div><div class="wt"></div>';
  label.element.querySelector('b').textContent = name.toUpperCase();
  label.element.querySelector('.ro').textContent = role;
  return { name, x, sgn, door, led, label, st: label.element.querySelector('.st'), wt: label.element.querySelector('.wt'),
    windows: [], last: '' };
}

function makeArm(mk, len) {
  const spec = ARMS[mk];
  const accent = new THREE.MeshStandardMaterial({ color: spec.color, metalness: 0.2, roughness: 0.4 });
  const root = new THREE.Group();
  root.position.set(0, 0, spec.track);
  lab.add(root);
  box(0.8, 0.04, 0.24, mat.darkSteel, root, 0, 0.77, 0);
  box(0.8, 0.05, 0.28, accent, root, 0, 0.815, 0);
  box(0.8, 0.02, 0.28, mat.steel, root, 0, CAR_TOP - 0.01, 0);
  for (const dx of [-DECK, DECK]) {
    box(0.15, 0.006, 0.21, mat.rubber, root, dx, CAR_TOP + 0.003, 0);
    box(0.15, 0.02, 0.008, mat.steel, root, dx, CAR_TOP + 0.01, 0.105);
    box(0.15, 0.02, 0.008, mat.steel, root, dx, CAR_TOP + 0.01, -0.105);
  }
  mesh(new THREE.CylinderGeometry(0.075, 0.085, SH, 28), mat.white, root, 0, CAR_TOP + SH / 2, 0);
  mesh(new THREE.CylinderGeometry(0.087, 0.087, 0.03, 28), accent, root, 0, CAR_TOP + 0.03, 0);
  const yawG = new THREE.Group();
  yawG.position.set(0, CAR_TOP + SH, 0);
  root.add(yawG);
  const joint = (r, l, parent, m) => { const o = mesh(new THREE.CylinderGeometry(r, r, l, 28), m, parent); o.rotation.x = Math.PI / 2; return o; };
  const link = (r, l, parent) => { const o = mesh(new THREE.CapsuleGeometry(r, l, 6, 16), mat.white, parent, l / 2, 0, 0); o.rotation.z = -Math.PI / 2; return o; };
  joint(0.075, 0.16, yawG, accent);
  const sh = new THREE.Group();
  yawG.add(sh);
  link(0.048, L1, sh);
  const el = new THREE.Group();
  el.position.x = L1;
  sh.add(el);
  joint(0.062, 0.13, el, accent);
  link(0.04, L2, el);
  const wr = new THREE.Group();
  wr.position.x = L2;
  el.add(wr);
  joint(0.046, 0.1, wr, mat.rubber);
  box(0.1, 0.06, 0.08, mat.white, wr, 0.05, 0, 0);
  box(0.03, 0.05, 0.27, mat.darkSteel, wr, 0.1, 0, 0);
  const f1 = box(0.075, 0.045, 0.012, mat.rubber, wr, L3, 0, 0.12);
  const f2 = box(0.075, 0.045, 0.012, mat.rubber, wr, L3, 0, -0.12);
  mesh(new THREE.CylinderGeometry(0.009, 0.009, 0.08, 14), mat.pipette, wr, L3 - 0.085, -0.07, 0);
  mesh(new THREE.CylinderGeometry(0.006, 0.0015, 0.04, 14), mat.tip, wr, L3 - 0.085, -0.13, 0);
  cssLabel('ml', spec.name, root, 0.47, CAR_TOP - 0.03, 0).element.style.background = spec.css;
  return { mk, ...spec, root, yawG, sh, el, wr, f1, f2, motions: [], acts: [], lastYaw: 0, now: null };
}

const wellGeo = new THREE.CylinderGeometry(0.024, 0.024, 0.014, 20);
wellGeo.translate(0, 0.007, 0);
function makePlate(name, labelled) {
  const g = new THREE.Group();
  lab.add(g);
  const body = new THREE.MeshPhysicalMaterial({ color: 0xf4f8fb, roughness: 0.12, transparent: true, opacity: 0.5, depthWrite: false });
  const liquid = new THREE.MeshStandardMaterial({ color: 0xe0566f, roughness: 0.22, transparent: true, opacity: 0.93,
    emissive: 0x8b5cf6, emissiveIntensity: 0 });
  const shell = mesh(new THREE.BoxGeometry(PL.w, PL.h, PL.d), body, g);
  shell.receiveShadow = false;
  const wells = new THREE.Group();
  wells.position.y = -PL.h / 2 + 0.003;
  g.add(wells);
  for (const x of [-0.06, 0, 0.06]) for (const z of [-0.031, 0.031]) mesh(wellGeo, liquid, wells, x, 0, z, false);
  const label = labelled ? cssLabel('pl', name, g, 0, 0.055, 0) : null;
  return { g, body, liquid, wells, label };
}

function build() {
  const { D, M } = core.state();
  lab.traverse((o) => {
    if (o.isMesh && o.geometry !== wellGeo) o.geometry.dispose();
    if (o.isCSS2DObject && o.element.parentNode) o.element.parentNode.removeChild(o.element);
  });
  scene.remove(lab);
  lab = new THREE.Group();
  scene.add(lab);
  const n = D.slots;
  const sx = (k) => (k - (n + 1) / 2) * SP;
  const len = (n - 1) * SP + 1.7;
  const Q = D.ticks.transfer / 4;
  const slotNum = (s) => parseInt(String(s).replace('slot', ''), 10);

  box(len, 0.72, 0.62, mat.plinth, lab, 0, 0.36, 0);
  box(len - 0.08, 0.02, 0.07, mat.darkSteel, lab, 0, 0.73, 0);
  for (const z of [-0.17, 0.17]) box(len - 0.1, 0.03, 0.035, mat.steel, lab, 0, 0.735, z);
  for (const x of [-len / 2 + 0.03, len / 2 - 0.03]) box(0.06, 0.1, 0.6, mat.rubber, lab, x, 0.77, 0);
  for (const sgn of [-1, 1]) {
    const zc = sgn * (FRONT + 0.3);
    box(len, 0.04, 0.8, mat.bench, lab, 0, BENCH - 0.02, zc);
    box(len - 0.1, 0.02, 0.7, mat.bench, lab, 0, 0.18, zc);
    for (let i = 0; i <= n; i++) {
      const x = -len / 2 + 0.05 + (len - 0.1) * i / n;
      for (const dz of [-0.35, 0.35]) box(0.04, BENCH - 0.04, 0.04, mat.bench, lab, x, (BENCH - 0.04) / 2, zc + dz);
    }
  }

  const incs = {};
  for (const sd of ['n', 's']) {
    for (let k = 1; k <= n; k++) {
      const name = sd + k;
      incs[name] = makeIncubator(name, k, sd === 'n' ? -1 : 1, D.roles[k - 1], sx(k));
    }
  }
  const arms = { m1: makeArm('m1', len), m2: makeArm('m2', len) };
  for (const mk in arms) arms[mk].x0 = sx(D.start[mk]);

  const cults = {};
  for (const sd of ['n', 's']) {
    D.cultures.filter((c) => c.at[0] === sd).forEach((c, i) => {
      cults[c.name] = { name: c.name, at: c.at, idx: i % 4, transfers: [], replaces: [], medias: [], stims: [],
        primary: makePlate(c.name, true), spare: makePlate(c.name, false) };
    });
  }
  W = { D, M, incs, arms, cults, Q };
  const rest = (inc, idx) => new V3(incs[inc].x + ((idx & 1) ? 0.14 : -0.14), SHELF[idx >> 1] + PL.h / 2, incs[inc].sgn * (FRONT + DEPTH));
  W.rest = rest;
  const pre = (r, sgn, lift = 0.06) => new V3(r.x, r.y + lift, sgn * (FRONT - 0.16));
  const above = (r) => new V3(r.x, r.y + 0.035, r.z);
  const fixed = (v) => () => v.clone();
  const door = (inc, o0, o1, c0, c1) => incs[inc].windows.push([o0, o1, c0, c1]);

  for (const a of M.acts) {
    if (a.name === 'move') arms[a.m].motions.push({ t0: a.s, t1: a.e, x0: sx(a.from), x1: sx(a.to) });
    if (a.name === 'transfer-cells') arms[a.m].motions.push({ t0: a.s + 2 * Q, t1: a.s + 2 * Q + a.slide, x0: sx(slotNum(a.args[4])), x1: sx(slotNum(a.args[5])) });
  }
  for (const A of Object.values(arms)) A.motions.sort((p, q) => p.t0 - q.t0);

  for (const a of M.acts) {
    const A = a.m ? arms[a.m] : null;
    const C = cults[a.c];
    if (!C) continue;
    const stow = (cx) => stowPos(A, cx);
    if (a.name === 'transfer-cells') {
      const rI = rest(a.i, C.idx), rJ = rest(a.j, C.idx);
      const s = a.s, s3 = a.s + 2 * Q + a.slide, e = a.e;
      a.keys = [
        [s, stow, 0], [s + 0.45 * Q, fixed(pre(rI, A.sgn)), 0], [s + 0.8 * Q, fixed(above(rI)), 0], [s + 0.92 * Q, fixed(rI), 0],
        [s + Q, fixed(rI), 1], [s + 1.15 * Q, fixed(above(rI)), 1], [s + 1.6 * Q, fixed(pre(rI, A.sgn)), 1], [s + 2 * Q, stow, 1],
        [s3, stow, 1], [s3 + 0.4 * Q, fixed(pre(rJ, A.sgn)), 1], [s3 + 0.75 * Q, fixed(above(rJ)), 1], [s3 + 0.88 * Q, fixed(rJ), 1],
        [s3 + 0.98 * Q, fixed(rJ), 0], [s3 + 1.1 * Q, fixed(above(rJ)), 0], [s3 + 1.55 * Q, fixed(pre(rJ, A.sgn)), 0], [e, stow, 0],
      ];
      C.transfers.push({ s, e, arm: a.m, j: a.j, grab: s + Q, grabEnd: s + 1.15 * Q, relStart: s3 + 0.75 * Q, release: s3 + 0.93 * Q });
      door(a.i, s, s + 0.35 * Q, s + 1.65 * Q, s + 2 * Q);
      door(a.j, s3, s3 + 0.35 * Q, e - 0.4 * Q, e);
      A.acts.push(a);
    } else if (a.name === 'replace-cells') {
      const r0 = rest(a.inc, C.idx), sc = a.d / 8, at = (x) => a.s + x * sc;
      const deck = (side, lift) => (cx) => deckPos(A, cx, side).add(new V3(0, lift, 0));
      a.keys = [
        [at(0), stow, 0], [at(0.6), fixed(pre(r0, A.sgn)), 0], [at(0.95), fixed(above(r0)), 0], [at(1.1), fixed(r0), 0],
        [at(1.25), fixed(r0), 1], [at(1.45), fixed(above(r0)), 1], [at(1.9), fixed(pre(r0, A.sgn)), 1],
        [at(2.6), deck(1, 0.07), 1], [at(2.9), deck(1, 0), 1], [at(3.05), deck(1, 0), 0], [at(3.3), deck(1, 0.07), 0],
        [at(3.8), deck(-1, 0.07), 0], [at(4.1), deck(-1, 0), 0], [at(4.25), deck(-1, 0), 1], [at(4.5), deck(-1, 0.07), 1],
        [at(5.2), fixed(pre(r0, A.sgn)), 1], [at(5.6), fixed(above(r0)), 1], [at(5.75), fixed(r0), 1], [at(5.9), fixed(r0), 0],
        [at(6.1), fixed(above(r0)), 0], [at(6.6), fixed(pre(r0, A.sgn)), 0], [at(8), stow, 0],
      ];
      C.replaces.push({ s: a.s, e: a.e, arm: a.m, fadeIn: at(0.6), grabOld: at(1.25), oldIn: at(1.45), oldOut: at(2.6), relOld: at(2.98),
        grabNew: at(4.25), newIn: at(4.5), newOut: at(5.6), relNew: at(5.83), fadeOut: at(7) });
      door(a.inc, a.s, at(0.5), at(6.7), at(7.3));
      A.acts.push(a);
    } else if (a.name === 'change-media') {
      const r0 = rest(a.inc, C.idx), sc = a.d / 6, at = (x) => a.s + x * sc;
      const cx = carX(A, a.s);
      const dir = new V3(r0.x - cx, 0, r0.z - A.track).normalize();
      const pip = (h) => r0.clone().addScaledVector(dir, L3 - 0.05).add(new V3(0, h, 0));
      const hi = fixed(pip(0.18)), dip = fixed(pip(0.155)), preH = fixed(pre(r0, A.sgn, 0.2));
      a.keys = [[at(0), stow, 0], [at(0.8), preH, 0], [at(1.3), hi, 0], [at(1.6), dip, 0], [at(2.4), dip, 0], [at(2.7), hi, 0],
        [at(3.0), dip, 0], [at(3.9), dip, 0], [at(4.2), hi, 0], [at(4.9), preH, 0], [at(6), stow, 0]];
      C.medias.push({ s: a.s, e: a.e, a0: at(1.6), a1: at(2.4), d0: at(3.0), d1: at(3.9) });
      door(a.inc, a.s, at(0.6), at(4.9), at(5.5));
      A.acts.push(a);
    } else if (a.name === 'stimulate') {
      C.stims.push({ s: a.s, e: a.e });
    }
  }
  for (const A of Object.values(arms)) A.acts.sort((p, q) => p.s - q.s);
  for (const C of Object.values(cults)) C.transfers.sort((p, q) => p.s - q.s);
}

function carX(A, t) {
  let x = A.x0;
  for (const mo of A.motions) {
    if (t < mo.t0) return x;
    if (t >= mo.t1) { x = mo.x1; continue; }
    return mo.x0 + (mo.x1 - mo.x0) * ease((t - mo.t0) / (mo.t1 - mo.t0));
  }
  return x;
}
const stowPos = (A, cx) => new V3(cx, CAR_TOP + SH + 0.1, A.track + A.sgn * 0.27);
const deckPos = (A, cx, side) => new V3(cx + side * DECK, CAR_TOP + 0.006 + PL.h / 2, A.track);

function interp(keys, t, cx) {
  if (t <= keys[0][0]) return { p: keys[0][1](cx), g: keys[0][2] };
  for (let i = 1; i < keys.length; i++) {
    const a = keys[i - 1], b = keys[i];
    if (t <= b[0]) {
      const u = ease((t - a[0]) / Math.max(1e-6, b[0] - a[0]));
      return { p: a[1](cx).lerp(b[1](cx), u), g: a[2] + (b[2] - a[2]) * u };
    }
  }
  const z = keys[keys.length - 1];
  return { p: z[1](cx), g: z[2] };
}

function setArm(A, cx, grip, g) {
  A.root.position.x = cx;
  const by = CAR_TOP + SH, dx = grip.x - cx, dz = grip.z - A.track;
  const r = Math.hypot(dx, dz);
  const yaw = r > 1e-6 ? Math.atan2(-dz, dx) : A.lastYaw;
  const rw = r - L3, h = grip.y - by;
  let d = Math.hypot(rw, h);
  if (d > L1 + L2 + 0.005) stats.misses++;
  d = clamp(d, Math.abs(L1 - L2) + 1e-4, L1 + L2 - 1e-4);
  const a = Math.atan2(h, rw);
  const b = Math.acos(clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1));
  const c = Math.acos(clamp((L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2), -1, 1));
  const th1 = a + b, th2 = c - Math.PI;
  if (![yaw, th1, th2].every(Number.isFinite)) { stats.nan++; return A.lastYaw; }
  A.yawG.rotation.y = yaw;
  A.sh.rotation.z = th1;
  A.el.rotation.z = th2;
  A.wr.rotation.z = -(th1 + th2);
  const gap = 0.245 - 0.045 * g;
  A.f1.position.z = gap / 2;
  A.f2.position.z = -gap / 2;
  A.lastYaw = yaw;
  return yaw;
}

function held(A, t, g0, g1, r0, r1, from, to) {
  const n = A.now, hy = n.yaw + A.sgn * Math.PI / 2;
  let yaw = hy;
  if (t < g1) yaw = mixYaw(from, hy, ramp(t, g0, g1));
  if (t > r0) yaw = mixYaw(hy, to, ramp(t, r0, r1));
  return { p: n.grip.clone(), yaw, vis: 1 };
}

function placePlate(P, pose, level, glow) {
  P.g.visible = pose.vis > 0.01;
  if (!P.g.visible) { if (P.label) P.label.visible = false; return; }
  P.g.position.copy(pose.p);
  P.g.rotation.y = pose.yaw;
  P.body.opacity = 0.5 * pose.vis;
  P.liquid.opacity = 0.93 * pose.vis;
  P.wells.scale.y = Math.max(0.05, level);
  P.liquid.emissiveIntensity = glow;
  if (P.label) P.label.visible = pose.vis > 0.5;
}

function pose(t) {
  if (!W) return;
  stats.frames++;
  for (const A of Object.values(W.arms)) {
    const cx = carX(A, t);
    let act = null;
    for (const a of A.acts) { if (t >= a.s && t < a.e) { act = a; break; } }
    const k = act ? interp(act.keys, t, cx) : null;
    const grip = k ? k.p : stowPos(A, cx);
    const g = k ? k.g : 0;
    A.now = { cx, grip, g };
    A.now.yaw = setArm(A, cx, grip, g);
  }
  const PI2 = Math.PI / 2;
  for (const C of Object.values(W.cults)) {
    let home = C.at, tr = null;
    for (const x of C.transfers) {
      if (t >= x.release) { home = x.j; continue; }
      if (t >= x.grab) tr = x;
      break;
    }
    const restPose = { p: W.rest(home, C.idx), yaw: 0, vis: 1 };
    let main = restPose, spare = { vis: 0 };
    const rp = C.replaces.find((x) => t >= x.s && t < x.e);
    if (tr) {
      main = held(W.arms[tr.arm], t, tr.grab, tr.grabEnd, tr.relStart, tr.release, 0, 0);
    } else if (rp) {
      const A = W.arms[rp.arm];
      if (t < rp.grabNew) main = { p: deckPos(A, A.now.cx, -1), yaw: PI2, vis: ramp(t, rp.s, rp.fadeIn) };
      else if (t < rp.relNew) main = held(A, t, rp.grabNew, rp.newIn, rp.newOut, rp.relNew, PI2, 0);
      if (t < rp.grabOld) spare = restPose;
      else if (t < rp.relOld) spare = held(A, t, rp.grabOld, rp.oldIn, rp.oldOut, rp.relOld, 0, PI2);
      else spare = { p: deckPos(A, A.now.cx, 1), yaw: PI2, vis: 1 - ramp(t, rp.fadeOut, rp.e) };
    }
    let level = 1, glow = 0;
    for (const m of C.medias) {
      if (t >= m.s && t < m.e) level = t < m.d0 ? 1 - 0.75 * ramp(t, m.a0, m.a1) : 0.25 + 0.75 * ramp(t, m.d0, m.d1);
    }
    for (const s of C.stims) {
      if (t >= s.s && t < s.e) glow = 0.5 + 1.3 * (0.5 + 0.5 * Math.sin((t - s.s) * Math.PI * 1.2));
    }
    placePlate(C.primary, main, level, glow);
    placePlate(C.spare, spare, 1, 0);
  }
  const status = core.status || {};
  for (const I of Object.values(W.incs)) {
    let open = 0;
    for (const [o0, o1, c0, c1] of I.windows) {
      if (t >= o0 && t <= c1) open = Math.max(open, Math.min(ramp(t, o0, o1), 1 - ramp(t, c0, c1)));
    }
    I.door.position.x = open * (INC_W + 0.02);
    let act = null;
    for (const a of W.M.byInc[I.name] || []) { if (t >= a.s && t < a.e) { act = a; break; } }
    if (act && KIND_COLOR[act.name]) {
      I.led.emissive.setHex(KIND_COLOR[act.name]);
      I.led.emissiveIntensity = act.name === 'stimulate' ? 0.8 + 1.6 * (0.5 + 0.5 * Math.sin((t - act.s) * Math.PI * 1.2)) : 1.6;
    } else {
      I.led.emissive.setHex(0x000000);
    }
    const S = status[I.name] || {};
    const key = (S.status || '') + '|' + (S.wait || '');
    if (key !== I.last) {
      I.last = key;
      I.st.textContent = S.status || '';
      I.st.style.color = S.color || '';
      I.wt.textContent = S.wait || '';
    }
  }
}

// Camera: presets, a short tween between them, and following a carriage.
let tween = null, follow = null, active = true, dirty = true;
function camTo(name) {
  follow = null;
  let pos, target;
  if (CAMS[name]) {
    pos = new V3(...CAMS[name].pos);
    target = new V3(...CAMS[name].target);
  } else if (W && W.arms[name]) {
    const A = W.arms[name];
    follow = A;
    target = new V3(A.now ? A.now.cx : A.x0, 1.05, A.track + A.sgn * 0.45);
    pos = target.clone().add(new V3(0.9, 1.25, -A.sgn * 2.5));
  } else return;
  const quick = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  tween = { t0: performance.now(), dur: quick ? 1 : 700, p0: camera.position.clone(), q0: controls.target.clone(), p1: pos, q1: target };
}

function resize() {
  const w = host.clientWidth, h = host.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h);
  labels.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  dirty = true;
}
const sizer = new ResizeObserver(resize);
sizer.observe(host);

function frame(now) {
  requestAnimationFrame(frame);
  if (!active || document.hidden) return;
  let moved = false;
  if (tween) {
    const u = ease((now - tween.t0) / tween.dur);
    camera.position.lerpVectors(tween.p0, tween.p1, u);
    controls.target.lerpVectors(tween.q0, tween.q1, u);
    if (u >= 1) tween = null;
    moved = true;
  } else if (follow && follow.now) {
    const want = new V3(follow.now.cx, 1.05, follow.track + follow.sgn * 0.45);
    const delta = want.sub(controls.target);
    if (delta.lengthSq() > 1e-8) { camera.position.add(delta); controls.target.add(delta); moved = true; }
  }
  if (controls.update()) moved = true;
  if (dirty || moved) {
    renderer.render(scene, camera);
    labels.render(scene, camera);
    dirty = false;
  }
}

window.lab3d = {
  mount() { build(); dirty = true; },
  update(t) { pose(t); dirty = true; },
  setActive(on) { active = on; if (on) resize(); dirty = true; },
  camera(name) { camTo(name); dirty = true; },
  stats: () => ({ ...stats }),
};
build();
resize();
core.redraw();
const loading = document.getElementById('load3d');
if (loading) loading.remove();
requestAnimationFrame(frame);
