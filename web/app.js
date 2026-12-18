// NOVA FOV Viewer: load a machine URDF (scan + spec model), pose it with the joint sliders,
// place cameras on it and see what each camera sees and which ground is hidden by the machine.
//
// Frames: the URDF uses Z up (x forward, y left). The whole robot sits in a group rotated -90 deg about X,
// so three.js world is Y up. Camera mounts follow ROS body convention: x forward, y left, z up;
// yaw about z, pitch is "nose down" positive, roll about x.
//
// Occlusion: for every camera a cube map of 1/distance to the machine surface is rendered from the
// camera centre (shadow-map style). The ground shader checks each ground point against every camera:
// inside the lens field of view, and not farther than the machine surface in that direction.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';

const DEG = Math.PI / 180;
const DEPTH_CUBE = 512, COLOR_CUBE = 768, STATS_RES = 512, STATS_EXTENT = 60;
const MAX_CAMS = 8;
const CAM_COLORS = ['#ff5a5a', '#4fa3ff', '#ffd23f', '#5fdd7a', '#c77dff', '#ff9f43', '#3fe0d0', '#ff6fb5'];

export const LENSES = {
  'cu86': { label: 'e-con CU86 stock lens, 1080p (98.7 x 55.2 deg)', model: 'pinhole', hfov: 98.7, vfov: 55.2, width: 1920 },
  'cu86-4k': { label: 'e-con CU86 stock lens, 4K (98.7 x 55.2 deg)', model: 'pinhole', hfov: 98.7, vfov: 55.2, width: 3840 },
  'cil282': { label: 'Fisheye CIL282 182 deg on 1080p (~180 x 117 deg)', model: 'fisheye', hfov: 180, vfov: 117, width: 1920 },
  'custom': { label: 'Custom (edit numbers)', model: 'pinhole', hfov: 90, vfov: 60, width: 1920 },
};

const JOINT_LABELS = { J_TURN: 'Swing', J_BOOM: 'Boom', J_STICK: 'Stick', J_EE_PITCH: 'Bucket', J_ARTIC: 'Articulation',
  J_LIFT: 'Lift arm', J_DUMP: 'Dump body', J_BLADE: 'Blade', J_RIPPER: 'Ripper' };

// ---------------------------------------------------------------- renderer + scene
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.autoClear = false;
const scene = new THREE.Scene();
const view = new THREE.PerspectiveCamera(50, 1, 0.1, 2000);
view.position.set(16, 12, 18);
const controls = new OrbitControls(view, canvas);
controls.target.set(0, 2, 0);
controls.update();
scene.add(new THREE.HemisphereLight(0xdde6ff, 0x554433, 1.4));
const sun = new THREE.DirectionalLight(0xffffff, 2.0);
sun.position.set(30, 50, 20);
scene.add(sun);

const robotRoot = new THREE.Group();           // URDF z-up -> three y-up
robotRoot.rotation.x = -Math.PI / 2;
scene.add(robotRoot);
const peopleGroup = new THREE.Group();
scene.add(peopleGroup);

// ---------------------------------------------------------------- state
const state = {
  machines: [], machine: null, robot: null, cams: [], sel: 0,
  mode: 0, targetH: 0, thresh: 25, occ: 'scan', showSpec: false,
  showPeople: false, peopleR: 50, bigCam: -1,
  dirty: true, statsDue: 0, previewRects: [],
};

// ---------------------------------------------------------------- shaders
const GLSL_COMMON = /* glsl */`
float lensIn(vec3 l, vec4 L) {
  // L.x model (0 pinhole, 1 fisheye equidistant); pinhole: L.y = tan(h/2), L.z = tan(v/2);
  // fisheye: L.y = h/2, L.z = v/2 (radians). Camera local: x forward, y left, z up.
  if (L.x < 0.5) {
    if (l.x <= 1e-4) return 0.0;
    return step(abs(l.y / l.x), L.y) * step(abs(l.z / l.x), L.z);
  }
  float th = acos(clamp(l.x / max(length(l), 1e-6), -1.0, 1.0));
  float ph = atan(l.z, -l.y);
  return step(abs(th * cos(ph)), L.y) * step(abs(th * sin(ph)), L.z);
}
vec3 lensDir(vec2 ab, vec4 L) {
  // image coords a (right), b (up) in [-1, 1] -> camera-local ray
  if (L.x < 0.5) return normalize(vec3(1.0, -ab.x * L.y, ab.y * L.z));
  float ax = ab.x * L.y, by = ab.y * L.z;
  float th = length(vec2(ax, by));
  if (th < 1e-6) return vec3(1.0, 0.0, 0.0);
  float ph = atan(by, ax);
  return vec3(cos(th), -sin(th) * cos(ph), sin(th) * sin(ph));
}
`;

function groundMaterial(nCams) {
  let decl = '', body = '';
  for (let i = 0; i < nCams; i++) {
    decl += `uniform samplerCube uDepth${i}; uniform vec3 uPos${i}; uniform mat3 uRot${i}; uniform vec4 uLens${i}; uniform vec3 uCol${i};\n`;
    body += `camTest(P, uPos${i}, uRot${i}, uLens${i}, uDepth${i}, uCol${i}, cnt, best, bestCol);\n`;
  }
  const uniforms = { uTargetH: { value: 0 }, uThresh: { value: 25 }, uMode: { value: 0 }, uStats: { value: 0 } };
  for (let i = 0; i < nCams; i++) {
    uniforms['uDepth' + i] = { value: null }; uniforms['uPos' + i] = { value: new THREE.Vector3() };
    uniforms['uRot' + i] = { value: new THREE.Matrix3() }; uniforms['uLens' + i] = { value: new THREE.Vector4() };
    uniforms['uCol' + i] = { value: new THREE.Color() };
  }
  return new THREE.ShaderMaterial({
    uniforms,
    defines: { NCAMS: nCams },
    vertexShader: /* glsl */`
      varying vec3 vW;
      void main() { vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`,
    fragmentShader: /* glsl */`
      varying vec3 vW;
      uniform float uTargetH, uThresh, uMode, uStats;
      ${decl}
      ${GLSL_COMMON}
      void camTest(vec3 P, vec3 cp, mat3 R, vec4 L, samplerCube D, vec3 col, inout float cnt, inout float best, inout vec3 bestCol) {
        vec3 d = P - cp; float dist = length(d);
        if (lensIn(R * d, L) < 0.5) return;
        float s = textureCube(D, d).r;
        float surf = s > 0.0 ? 1.0 / s : 1e9;
        if (dist > surf + 0.10) return;
        cnt += 1.0;
        float pxm = L.w / max(dist, 0.01);
        if (pxm > best) { best = pxm; bestCol = col; }
      }
      float ring(float r, float R, float w) { float fw = fwidth(r); return 1.0 - smoothstep(w * fw, (w + 1.0) * fw, abs(r - R)); }
      vec3 lin(vec3 c) { return pow(c, vec3(2.2)); }
      void main() {
        vec2 xz = vW.xz; float r = length(xz);
        float cnt = 0.0, best = 0.0; vec3 bestCol = vec3(0.0);
        vec3 P = vec3(vW.x, uTargetH, vW.z);
        ${body}
        if (uStats > 0.5) { gl_FragColor = vec4(cnt > 0.5 ? 1.0 : 0.0, best >= uThresh ? 1.0 : 0.0, 1.0, 1.0); return; }
        vec3 col = lin(vec3(0.50, 0.47, 0.41));
        vec2 g = abs(fract(xz - 0.5) - 0.5) / fwidth(xz);
        float grid = 1.0 - min(min(g.x, g.y), 1.0);
        col = mix(col, col * 0.78, grid * 0.6);
        #if NCAMS > 0
          vec3 red = lin(vec3(0.85, 0.12, 0.10));
          vec3 tint = col; float a = 0.55;
          if (uMode < 0.5) tint = cnt < 0.5 ? red : (best < uThresh ? lin(vec3(1.0, 0.62, 0.05)) : lin(vec3(0.15, 0.75, 0.30)));
          else if (uMode < 1.5) tint = cnt < 0.5 ? red : (cnt < 1.5 ? lin(vec3(1.0, 0.85, 0.1)) : (cnt < 2.5 ? lin(vec3(0.2, 0.75, 0.3)) : lin(vec3(0.15, 0.6, 0.95))));
          else if (uMode < 2.5) tint = cnt < 0.5 ? vec3(0.02) : bestCol;
          else a = 0.0;
          col = mix(col, tint, a);
        #endif
        float rl = 0.0;
        for (float R = 5.0; R <= 60.0; R += 5.0) {
          bool bold = (R == 10.0 || R == 20.0 || R == 50.0);
          rl = max(rl, ring(r, R, bold ? 1.6 : 0.6) * (bold ? 0.85 : 0.45));
        }
        col = mix(col, vec3(0.03), rl);
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }`,
  });
}

const depthMat = new THREE.ShaderMaterial({
  side: THREE.DoubleSide,
  vertexShader: /* glsl */`varying vec3 vW; void main() { vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`,
  fragmentShader: /* glsl */`varying vec3 vW; void main() { gl_FragColor = vec4(1.0 / max(length(vW - cameraPosition), 1e-3), 0.0, 0.0, 1.0); }`,
});
const whiteMat = new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide });

const lensQuadMat = new THREE.ShaderMaterial({
  uniforms: { uCube: { value: null }, uRotW: { value: new THREE.Matrix3() }, uLens: { value: new THREE.Vector4() } },
  vertexShader: /* glsl */`varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`,
  fragmentShader: /* glsl */`
    varying vec2 vUv; uniform samplerCube uCube; uniform mat3 uRotW; uniform vec4 uLens;
    ${GLSL_COMMON}
    void main() {
      vec3 w = uRotW * lensDir(vUv * 2.0 - 1.0, uLens);
      gl_FragColor = textureCube(uCube, w);
      #include <colorspace_fragment>
    }`,
  depthTest: false, depthWrite: false,
});
const quadScene = new THREE.Scene();
quadScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), lensQuadMat));
const quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

// ---------------------------------------------------------------- ground
const groundGeo = new THREE.PlaneGeometry(160, 160);
groundGeo.rotateX(-Math.PI / 2);
const groundPlain = new THREE.Mesh(groundGeo, groundMaterial(0));
const groundCover = new THREE.Mesh(groundGeo, groundMaterial(0));
groundCover.renderOrder = -1;
scene.add(groundPlain, groundCover);

// ---------------------------------------------------------------- URDF loading
const stlLoader = new STLLoader();
const geoCache = new Map();
function loadSTL(url) {
  if (!geoCache.has(url)) geoCache.set(url, new Promise((res, rej) => stlLoader.load(url, res, undefined, rej)));
  return geoCache.get(url);
}
const v3 = (s, d = [0, 0, 0]) => (s ? s.trim().split(/\s+/).map(Number) : d);

async function loadURDF(url) {
  const base = url.substring(0, url.lastIndexOf('/') + 1);
  const xml = new DOMParser().parseFromString(await (await fetch(url)).text(), 'text/xml');
  const robotEl = xml.querySelector('robot');
  const mats = {};
  for (const m of robotEl.querySelectorAll(':scope > material')) {
    const c = m.querySelector('color');
    if (c) mats[m.getAttribute('name')] = v3(c.getAttribute('rgba'));
  }
  const links = {}, joints = {}, meshes = [], pending = [];
  for (const le of robotEl.querySelectorAll(':scope > link')) {
    const name = le.getAttribute('name');
    const obj = new THREE.Group(); obj.name = name;
    links[name] = { name, obj, visual: [], collision: [] };
    for (const kind of ['visual', 'collision']) {
      for (const ve of le.querySelectorAll(':scope > ' + kind)) {
        const o = ve.querySelector('origin');
        const xyz = v3(o?.getAttribute('xyz')), rpy = v3(o?.getAttribute('rpy'));
        const g = ve.querySelector('geometry > *');
        if (!g) continue;
        let rgba = [0.8, 0.8, 0.8, 1];
        const me = ve.querySelector('material');
        if (me) { const c = me.querySelector('color'); rgba = c ? v3(c.getAttribute('rgba')) : (mats[me.getAttribute('name')] || rgba); }
        const material = kind === 'visual'
          ? new THREE.MeshStandardMaterial({ color: new THREE.Color(rgba[0], rgba[1], rgba[2]), roughness: 0.85, metalness: 0.05, side: THREE.DoubleSide })
          : new THREE.MeshStandardMaterial({ color: 0xff8a2a, transparent: true, opacity: 0.35, depthWrite: false, side: THREE.DoubleSide });
        const mesh = new THREE.Mesh(undefined, material);
        mesh.position.set(...xyz);
        mesh.rotation.copy(new THREE.Euler(rpy[0], rpy[1], rpy[2], 'ZYX'));
        mesh.userData = { link: name, kind };
        const t = g.tagName;
        if (t === 'box') mesh.geometry = new THREE.BoxGeometry(...v3(g.getAttribute('size')));
        else if (t === 'cylinder') {
          const geo = new THREE.CylinderGeometry(+g.getAttribute('radius'), +g.getAttribute('radius'), +g.getAttribute('length'), 24);
          geo.rotateX(Math.PI / 2); mesh.geometry = geo;
        } else if (t === 'sphere') mesh.geometry = new THREE.SphereGeometry(+g.getAttribute('radius'), 20, 14);
        else if (t === 'mesh') {
          let fn = g.getAttribute('filename').replace(/^package:\/\/[^/]+\//, '').replace(/^file:\/\//, '');
          const sc = v3(g.getAttribute('scale'), [1, 1, 1]);
          mesh.scale.set(...sc);
          pending.push(loadSTL(base + fn).then((geo) => { mesh.geometry = geo; geo.computeBoundingBox(); }));
        } else continue;
        if (kind === 'collision') mesh.visible = state.showSpec;
        obj.add(mesh); links[name][kind].push(mesh); meshes.push(mesh);
      }
    }
  }
  const childLinks = new Set();
  for (const je of robotEl.querySelectorAll(':scope > joint')) {
    const name = je.getAttribute('name'), type = je.getAttribute('type');
    const parent = je.querySelector('parent').getAttribute('link'), child = je.querySelector('child').getAttribute('link');
    const o = je.querySelector('origin');
    const xyz = v3(o?.getAttribute('xyz')), rpy = v3(o?.getAttribute('rpy'));
    const frame = new THREE.Group();
    frame.position.set(...xyz);
    frame.rotation.copy(new THREE.Euler(rpy[0], rpy[1], rpy[2], 'ZYX'));
    links[parent].obj.add(frame); frame.add(links[child].obj); childLinks.add(child);
    const lim = je.querySelector('limit');
    const j = { name, type, parent, child, frame, origin: xyz,
      axis: new THREE.Vector3(...v3(je.querySelector('axis')?.getAttribute('xyz'), [1, 0, 0])).normalize(),
      lower: lim ? +lim.getAttribute('lower') : -Math.PI, upper: lim ? +lim.getAttribute('upper') : Math.PI, value: 0 };
    if (type === 'continuous') { j.lower = -Math.PI; j.upper = Math.PI; }
    j.home = (j.lower <= 0 && j.upper >= 0) ? 0 : (j.lower + j.upper) / 2;
    joints[name] = j;
  }
  await Promise.all(pending);
  const rootName = Object.keys(links).find((n) => !childLinks.has(n));
  const robot = { name: robotEl.getAttribute('name'), links, joints, meshes, root: links[rootName].obj, comment: '' };
  for (const n of robotEl.childNodes) if (n.nodeType === 8) robot.comment += n.textContent;
  for (const j of Object.values(joints)) setJoint(robot, j.name, j.home);
  return robot;
}

function setJoint(robot, name, v) {
  const j = robot.joints[name];
  if (!j || j.type === 'fixed') return;
  j.value = Math.min(j.upper, Math.max(j.lower, v));
  const child = robot.links[j.child].obj;
  if (j.type === 'prismatic') child.position.copy(j.axis).multiplyScalar(j.value);
  else child.quaternion.setFromAxisAngle(j.axis, j.value);
}

// ---------------------------------------------------------------- cameras
function lensVec(lens) {
  const f = lens.model === 'pinhole' ? (lens.width / 2) / Math.tan(lens.hfov * DEG / 2) : lens.width / (lens.hfov * DEG);
  return lens.model === 'pinhole'
    ? new THREE.Vector4(0, Math.tan(lens.hfov * DEG / 2), Math.tan(lens.vfov * DEG / 2), f)
    : new THREE.Vector4(1, lens.hfov * DEG / 2, lens.vfov * DEG / 2, f);
}
function lensAspect(lens) {
  return lens.model === 'pinhole' ? Math.tan(lens.hfov * DEG / 2) / Math.tan(lens.vfov * DEG / 2) : lens.hfov / lens.vfov;
}
function lensDirJS(L, a, b) {
  if (L.x < 0.5) return new THREE.Vector3(1, -a * L.y, b * L.z).normalize();
  const ax = a * L.y, by = b * L.z, th = Math.hypot(ax, by);
  if (th < 1e-6) return new THREE.Vector3(1, 0, 0);
  const ph = Math.atan2(by, ax);
  return new THREE.Vector3(Math.cos(th), -Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph));
}

function makeGizmo(cam, selected) {
  const g = new THREE.Group();
  const col = new THREE.Color(cam.color);
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.12, 0.12), new THREE.MeshBasicMaterial({ color: col }));
  body.position.x = -0.06; g.add(body);
  const L = lensVec(cam.lens), len = selected ? 3 : 1.4, n = 16, pts = [];
  const border = [];
  for (let i = 0; i < n; i++) border.push([-1 + 2 * i / n, 1]);
  for (let i = 0; i < n; i++) border.push([1, 1 - 2 * i / n]);
  for (let i = 0; i < n; i++) border.push([1 - 2 * i / n, -1]);
  for (let i = 0; i < n; i++) border.push([-1, -1 + 2 * i / n]);
  const bp = border.map(([a, b]) => lensDirJS(L, a, b).multiplyScalar(len));
  for (let i = 0; i < bp.length; i++) pts.push(bp[i], bp[(i + 1) % bp.length]);
  for (const [a, b] of [[-1, 1], [1, 1], [1, -1], [-1, -1]]) pts.push(new THREE.Vector3(), lensDirJS(L, a, b).multiplyScalar(len));
  pts.push(new THREE.Vector3(), new THREE.Vector3(len * 1.15, 0, 0));
  const lines = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineBasicMaterial({ color: col, transparent: !selected, opacity: selected ? 1 : 0.7 }));
  g.add(lines);
  g.userData.gizmo = true;
  return g;
}

function buildCamObjects() {
  for (const c of state.cams) {
    if (c._mount) c._mount.removeFromParent();
    const link = state.robot.links[c.link] || state.robot.links[Object.keys(state.robot.links)[0]];
    const m = new THREE.Group();
    m.position.set(...c.xyz);
    m.rotation.copy(new THREE.Euler(c.roll * DEG, c.pitch * DEG, c.yaw * DEG, 'ZYX'));
    m.add(makeGizmo(c, state.cams[state.sel] === c));
    m.visible = c.enabled;
    link.obj.add(m);
    c._mount = m;
  }
  rebuildCubes();
  markDirty();
}

const cubes = [];   // per camera: {depthRT, depthCam, colorRT, colorCam}
function rebuildCubes() {
  while (cubes.length < state.cams.length) {
    const depthRT = new THREE.WebGLCubeRenderTarget(DEPTH_CUBE, { type: THREE.HalfFloatType, format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false });
    const colorRT = new THREE.WebGLCubeRenderTarget(COLOR_CUBE, { generateMipmaps: false, minFilter: THREE.LinearFilter });
    colorRT.texture.colorSpace = THREE.SRGBColorSpace;
    cubes.push({ depthRT, depthCam: new THREE.CubeCamera(0.03, 1000, depthRT), colorRT, colorCam: new THREE.CubeCamera(0.03, 1000, colorRT) });
  }
  const active = state.cams.filter((c) => c.enabled).length;
  if (groundCover.material.defines.NCAMS !== active) {
    groundCover.material.dispose();
    groundCover.material = groundMaterial(active);
  }
}

function defaultCameras(robot) {
  const L = robot.links;
  const roofLink = L.ROOF ? Object.values(robot.joints).find((j) => j.child === 'ROOF')?.parent : null;
  const mount = roofLink || Object.keys(L).find((n) => !Object.values(robot.joints).some((j) => j.child === n));
  const roofJ = Object.values(robot.joints).find((j) => j.child === 'ROOF');
  const roof = roofJ ? roofJ.origin : [0, 0, 3];
  robotRoot.updateMatrixWorld(true);
  const [fx, fy] = roofEdge(robot, mount, roof[0], roof[1], 1, 0);
  const [lx, ly] = roofEdge(robot, mount, roof[0], roof[1], 0, 1);
  const [rx, ry] = roofEdge(robot, mount, roof[0], roof[1], 0, -1);
  const cams = [
    { name: 'CAM-F front', link: mount, x: fx, y: fy, yaw: 0, pitch: 15, lens: 'cu86' },
    { name: 'CAM-L left', link: mount, x: lx, y: ly, yaw: 90, pitch: 45, lens: 'cil282' },
    { name: 'CAM-R right', link: mount, x: rx, y: ry, yaw: -90, pitch: 45, lens: 'cil282' },
  ];
  const rear = L.REAR_FRAME ? 'REAR_FRAME' : mount;
  const rb = linkBox(robot, rear);
  cams.push({ name: 'CAM-B rear', link: rear, x: (rb ? rb.min.x : roof[0] - 2) + 0.5, y: 0, yaw: 180, pitch: 30, lens: 'cil282' });
  return cams.map((c, i) => {
    let z = dropZ(robot, c.link, c.x, c.y);
    if (z === null) z = roof[2] + 0.1;
    return { name: c.name, link: c.link, xyz: [r3(c.x), r3(c.y), r3(z + 0.3)], yaw: c.yaw, pitch: c.pitch, roll: 0,
      lensPreset: c.lens, lens: { ...LENSES[c.lens] }, enabled: true, color: CAM_COLORS[i % CAM_COLORS.length] };
  });
}
const r3 = (v) => Math.round(v * 1000) / 1000;

function linkBox(robot, name) {
  const l = robot.links[name];
  if (!l || !l.visual.length) return null;
  const box = new THREE.Box3();
  for (const m of l.visual) {
    if (!m.geometry.boundingBox) m.geometry.computeBoundingBox();
    m.updateMatrix();
    box.union(m.geometry.boundingBox.clone().applyMatrix4(m.matrix));
  }
  return box;
}

const raycaster = new THREE.Raycaster();
// Highest surface of a link's mesh around (x, y) in the link frame. Casts a 5 x 5 grid of rays over
// +-0.2 m so a hole in the scan doesn't drop the camera inside the machine.
function dropZ(robot, linkName, x, y, half = 2) {
  const l = robot.links[linkName];
  const bb = linkBox(robot, linkName);
  if (!bb) return null;
  l.obj.updateMatrixWorld(true);
  let best = null;
  for (let i = -half; i <= half; i++) for (let k = -half; k <= half; k++) {
    const px = x + i * 0.1, py = y + k * 0.1;
    const from = l.obj.localToWorld(new THREE.Vector3(px, py, bb.max.z + 2));
    const to = l.obj.localToWorld(new THREE.Vector3(px, py, bb.min.z - 1));
    raycaster.set(from, to.clone().sub(from).normalize());
    const hit = raycaster.intersectObjects(l.visual, false)[0];
    if (hit) { const z = l.obj.worldToLocal(hit.point.clone()).z; if (best === null || z > best) best = z; }
  }
  return best;
}

// Walk from (x, y) in direction (dx, dy) along the roof until the surface drops away; returns the edge point.
function roofEdge(robot, linkName, x, y, dx, dy, maxLen = 4) {
  const z0 = dropZ(robot, linkName, x, y);
  if (z0 === null) return [x, y];
  let lastT = 0, fails = 0;
  for (let t = 0.1; t <= maxLen + 1e-6; t += 0.1) {
    const z = dropZ(robot, linkName, x + dx * t, y + dy * t, 1);
    if (z !== null && z >= z0 - 0.35) { lastT = t; fails = 0; } else if (++fails >= 4) break;
  }
  const t = Math.max(0, lastT - 0.1);   // stay a little inside the edge
  return [x + dx * t, y + dy * t];
}

// ---------------------------------------------------------------- rendering passes
const hiddenForDepth = [];
function setVis(objs, v) { for (const o of objs) o.visible = v; }

function camWorld(c) {
  c._mount.updateWorldMatrix(true, false);
  const pos = new THREE.Vector3(), q = new THREE.Quaternion();
  c._mount.matrixWorld.decompose(pos, q, new THREE.Vector3());
  const rotW = new THREE.Matrix3().setFromMatrix4(new THREE.Matrix4().makeRotationFromQuaternion(q));
  return { pos, rotW, rotInv: rotW.clone().transpose() };
}

function machineMeshes(kind) { return state.robot ? state.robot.meshes.filter((m) => m.userData.kind === kind) : []; }
function gizmos() { return state.cams.map((c) => c._mount).filter(Boolean); }

function renderCubes() {
  if (!state.robot) return;
  scene.updateMatrixWorld(true);
  const vis = machineMeshes('visual'), col = machineMeshes('collision');
  const occ = state.occ === 'spec' ? col : vis;
  const camVis = gizmos().map((g) => g.visible);
  // depth pass: occluders only
  setVis(gizmos(), false); setVis([groundCover, groundPlain, peopleGroup], false);
  setVis(state.occ === 'spec' ? vis : col, false); setVis(occ, true);
  scene.overrideMaterial = depthMat;
  renderer.setClearColor(0x000000, 0);
  renderer.autoClear = true;   // CubeCamera relies on autoClear to wipe each face; without it old shadows pile up
  const active = [];
  state.cams.forEach((c, i) => {
    if (!c.enabled) return;
    const w = camWorld(c);
    cubes[i].depthCam.position.copy(w.pos);
    cubes[i].depthCam.update(renderer, scene);
    active.push([c, i, w]);
  });
  scene.overrideMaterial = null;
  // colour pass: machine as shown + plain ground + people
  setVis(vis, true); setVis(col, state.showSpec);
  setVis([groundPlain], true); setVis([peopleGroup], state.showPeople);
  scene.background = new THREE.Color(0x9fb4c8);
  for (const [, i, w] of active) {
    cubes[i].colorCam.position.copy(w.pos);
    cubes[i].colorCam.update(renderer, scene);
  }
  scene.background = null;
  renderer.autoClear = false;
  setVis([groundPlain], false); setVis([groundCover], true);
  gizmos().forEach((g, k) => { g.visible = camVis[k]; });
  // ground uniforms
  const u = groundCover.material.uniforms;
  active.forEach(([c, i, w], k) => {
    u['uDepth' + k].value = cubes[i].depthRT.texture;
    u['uPos' + k].value.copy(w.pos);
    u['uRot' + k].value.copy(w.rotInv);
    u['uLens' + k].value.copy(lensVec(c.lens));
    u['uCol' + k].value.set(c.color);
  });
  state.active = active;
}

const statsRT = new THREE.WebGLRenderTarget(STATS_RES, STATS_RES, { type: THREE.UnsignedByteType });
const fpRT = new THREE.WebGLRenderTarget(STATS_RES, STATS_RES, { type: THREE.UnsignedByteType });
const topCam = new THREE.OrthographicCamera(-STATS_EXTENT, STATS_EXTENT, STATS_EXTENT, -STATS_EXTENT, 0.1, 400);
topCam.position.set(0, 200, 0); topCam.up.set(0, 0, -1); topCam.lookAt(0, 0, 0); topCam.updateMatrixWorld();

function computeStats() {
  if (!state.robot) return;
  const N = STATS_RES, cov = new Uint8Array(N * N * 4), fp = new Uint8Array(N * N * 4);
  const others = scene.children.filter((o) => o !== groundCover);
  const was = others.map((o) => o.visible);
  setVis(others, false);
  groundCover.material.uniforms.uStats.value = 1;
  renderer.setRenderTarget(statsRT); renderer.setClearColor(0x000000, 0); renderer.clear();
  renderer.render(scene, topCam);
  renderer.readRenderTargetPixels(statsRT, 0, 0, N, N, cov);
  groundCover.material.uniforms.uStats.value = 0;
  others.forEach((o, k) => { o.visible = was[k]; });
  // footprint: machine seen from above
  const vis = machineMeshes('visual'), gz = gizmos(), gzv = gz.map((g) => g.visible);
  setVis([groundCover, groundPlain, peopleGroup], false); setVis(gz, false);
  const colM = machineMeshes('collision'); const colV = colM.map((m) => m.visible);
  setVis(colM, state.occ === 'spec'); setVis(vis, state.occ !== 'spec');
  scene.overrideMaterial = whiteMat;
  renderer.setRenderTarget(fpRT); renderer.clear();
  renderer.render(scene, topCam);
  renderer.readRenderTargetPixels(fpRT, 0, 0, N, N, fp);
  scene.overrideMaterial = null;
  setVis(vis, true); colM.forEach((m, k) => { m.visible = colV[k]; }); gz.forEach((g, k) => { g.visible = gzv[k]; });
  setVis([groundCover], true); setVis([peopleGroup], state.showPeople);
  renderer.setRenderTarget(null);
  // chamfer distance from footprint (pixels)
  const INF = 1e9, dt = new Float32Array(N * N);
  for (let i = 0; i < N * N; i++) dt[i] = fp[i * 4] > 127 ? 0 : INF;
  const D2 = Math.SQRT2;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const i = y * N + x; let d = dt[i];
    if (x > 0) d = Math.min(d, dt[i - 1] + 1);
    if (y > 0) { d = Math.min(d, dt[i - N] + 1); if (x > 0) d = Math.min(d, dt[i - N - 1] + D2); if (x < N - 1) d = Math.min(d, dt[i - N + 1] + D2); }
    dt[i] = d;
  }
  for (let y = N - 1; y >= 0; y--) for (let x = N - 1; x >= 0; x--) {
    const i = y * N + x; let d = dt[i];
    if (x < N - 1) d = Math.min(d, dt[i + 1] + 1);
    if (y < N - 1) { d = Math.min(d, dt[i + N] + 1); if (x < N - 1) d = Math.min(d, dt[i + N + 1] + D2); if (x > 0) d = Math.min(d, dt[i + N - 1] + D2); }
    dt[i] = d;
  }
  const mpp = 2 * STATS_EXTENT / N, pxArea = mpp * mpp;
  const bands = [[0, 5], [5, 10], [10, 20], [20, 50], [0, 50]];
  const acc = bands.map(() => ({ n: 0, seen: 0, det: 0 }));
  for (let i = 0; i < N * N; i++) {
    if (dt[i] === 0) continue;
    const dm = dt[i] * mpp;
    bands.forEach(([a, b], k) => {
      if (dm > a && dm <= b) { acc[k].n++; if (cov[i * 4] > 127) acc[k].seen++; if (cov[i * 4 + 1] > 127) acc[k].det++; }
    });
  }
  const pct = (a, b) => (b ? (100 * a / b).toFixed(0) + '%' : '-');
  let html = `<tr><th>From machine edge</th><th>Blind</th><th>Blind m²</th><th>Detect</th></tr>`;
  bands.forEach(([a, b], k) => {
    const s = acc[k];
    html += `<tr><td>${a === 0 && b === 50 ? '<b>All, 0-50 m</b>' : `${a}-${b} m`}</td><td>${pct(s.n - s.seen, s.n)}</td><td>${Math.round((s.n - s.seen) * pxArea)}</td><td>${pct(s.det, s.n)}</td></tr>`;
  });
  document.getElementById('stats').innerHTML = html;
  state.lastStats = acc.map((s, k) => ({ band: bands[k], area_m2: s.n * pxArea, blind_m2: (s.n - s.seen) * pxArea, detect_m2: s.det * pxArea }));
}

function layoutPreviews(W, H) {
  const act = state.cams.map((c, i) => [c, i]).filter(([c]) => c.enabled);
  if (!act.length) return [];
  let ph = Math.min(200, H * 0.28);
  const gap = 6;
  let total = act.reduce((s, [c]) => s + ph * lensAspect(c.lens) + gap, gap);
  if (total > W) { ph *= (W - gap * (act.length + 1)) / (total - gap * (act.length + 1)); }
  let x = gap;
  return act.map(([c, i]) => { const w = ph * lensAspect(c.lens); const r = { i, x, y: gap, w, h: ph }; x += w + gap; return r; });
}

function drawLensView(i, x, y, w, h) {
  const c = state.cams[i];
  const w0 = camWorld(c);
  lensQuadMat.uniforms.uCube.value = cubes[i].colorRT.texture;
  lensQuadMat.uniforms.uRotW.value.copy(w0.rotW);
  lensQuadMat.uniforms.uLens.value.copy(lensVec(c.lens));
  renderer.setViewport(x, y, w, h); renderer.setScissor(x, y, w, h); renderer.setScissorTest(true);
  renderer.render(quadScene, quadCam);
}

function frame() {
  requestAnimationFrame(frame);
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (canvas.width !== Math.floor(W * renderer.getPixelRatio()) || canvas.height !== Math.floor(H * renderer.getPixelRatio())) {
    renderer.setSize(W, H, false);
  }
  if (state.dirty && state.robot) {
    renderCubes();
    state.dirty = false;
    state.statsDue = performance.now() + 250;
  }
  if (state.statsDue && performance.now() > state.statsDue) { state.statsDue = 0; computeStats(); }
  renderer.setRenderTarget(null);
  renderer.setScissorTest(false);
  renderer.setViewport(0, 0, W, H);
  renderer.setClearColor(0x1b1d21, 1);
  renderer.clear();
  const labels = [];
  if (state.bigCam >= 0 && state.cams[state.bigCam]?.enabled && state.robot) {
    const c = state.cams[state.bigCam], a = lensAspect(c.lens);
    let w = W, h = W / a; if (h > H) { h = H; w = H * a; }
    drawLensView(state.bigCam, (W - w) / 2, (H - h) / 2, w, h);
    labels.push({ text: `${c.name}: ${lensLabel(c)}  (click or Esc to go back)`, x: (W - w) / 2 + 6, y: (H - h) / 2 + 6, color: c.color });
    state.previewRects = [{ i: state.bigCam, x: 0, y: 0, w: W, h: H, big: true }];
  } else {
    view.aspect = W / H; view.updateProjectionMatrix();
    renderer.render(scene, view);
    const rects = state.robot ? layoutPreviews(W, H) : [];
    for (const r of rects) {
      drawLensView(r.i, r.x, r.y, r.w, r.h);
      const c = state.cams[r.i];
      labels.push({ text: c.name, x: r.x + 3, y: H - r.y - r.h + 3, color: c.color });
    }
    state.previewRects = rects;
  }
  renderer.setScissorTest(false);
  drawLabels(labels);
}

let labelKey = '';
function drawLabels(labels) {
  const key = JSON.stringify(labels.map((l) => [l.text, Math.round(l.x), Math.round(l.y)]));
  if (key === labelKey) return;
  labelKey = key;
  document.getElementById('previewLabels').innerHTML = labels.map((l) =>
    `<div style="left:${l.x}px;top:${l.y}px;border-left:3px solid ${l.color}">${escapeHtml(l.text)}</div>`).join('');
}
const escapeHtml = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[ch]));
function lensLabel(c) {
  const L = lensVec(c.lens);
  return `${c.lens.model} ${c.lens.hfov} x ${c.lens.vfov} deg, ${c.lens.width} px wide, ${(L.w / 50).toFixed(0)} px/m at 50 m`;
}

function markDirty() { state.dirty = true; }

// ---------------------------------------------------------------- people markers
function buildPeople() {
  peopleGroup.clear();
  const geo = new THREE.CylinderGeometry(0.25, 0.25, 1.8, 12); geo.translate(0, 0.9, 0);
  const mat = new THREE.MeshStandardMaterial({ color: 0xff7a00, emissive: 0x552200 });
  for (let a = 0; a < 360; a += 30) {
    const m = new THREE.Mesh(geo, mat);
    m.position.set(state.peopleR * Math.cos(a * DEG), 0, -state.peopleR * Math.sin(a * DEG));
    peopleGroup.add(m);
  }
  peopleGroup.visible = state.showPeople;
}

// ---------------------------------------------------------------- UI
const $ = (id) => document.getElementById(id);
function setStatus(t) { $('status').textContent = t || ''; }

async function loadMachines() {
  state.machines = await (await fetch('api/machines')).json();
  const sel = $('machineSel');
  sel.innerHTML = state.machines.map((m) => `<option value="${m.id}">${escapeHtml(m.name)}${m.kind ? ' (' + m.kind + ')' : ''}</option>`).join('');
  if (!state.machines.length) { setStatus('No machine models found. Check settings.json machine_roots, then Refresh models.'); return; }
  const want = new URLSearchParams(location.search).get('machine') || localStorage.getItem('fov.machine');
  const m = state.machines.find((x) => x.id === want) || state.machines[0];
  sel.value = m.id;
  await selectMachine(m.id);
}

async function selectMachine(id) {
  const m = state.machines.find((x) => x.id === id);
  if (!m) return;
  setStatus('Loading ' + m.name + '...');
  localStorage.setItem('fov.machine', id);
  if (state.robot) { state.robot.root.removeFromParent(); }
  state.cams.forEach((c) => c._mount?.removeFromParent());
  const robot = await loadURDF(m.urdf);
  state.robot = robot; state.machine = m;
  robotRoot.add(robot.root);
  robotRoot.updateMatrixWorld(true);
  let saved = null;
  try { const r = await fetch('api/cameras/' + id); if (r.ok) saved = await r.json(); } catch (e) { /* none */ }
  if (saved?.pose) for (const [k, v] of Object.entries(saved.pose)) setJoint(robot, k, v);
  robotRoot.updateMatrixWorld(true);
  state.cams = saved?.cameras?.length ? saved.cameras.map(normCam) : defaultCameras(robot);
  state.sel = 0; state.bigCam = -1;
  const box = new THREE.Box3().setFromObject(robotRoot);
  const size = box.getSize(new THREE.Vector3()), ctr = box.getCenter(new THREE.Vector3());
  controls.target.copy(ctr); view.position.copy(ctr).add(new THREE.Vector3(1, 0.8, 1.1).multiplyScalar(Math.max(size.x, size.z) * 1.4));
  controls.update();
  $('machineInfo').innerHTML = `${escapeHtml(m.name)}: ${m.kind || ''} model ${m.date || ''}. ` +
    `${size.x.toFixed(1)} x ${size.z.toFixed(1)} x ${size.y.toFixed(1)} m. Layout: ${saved ? 'saved' : 'default (not saved yet)'}.`;
  buildJointsUI(); buildCamObjects(); buildCamUI();
  setStatus('');
}

function normCam(c, i) {
  const lens = { ...(LENSES[c.lensPreset] || LENSES.custom), ...(c.lens || {}) };
  return { name: c.name || `CAM-${i + 1}`, link: c.link, xyz: c.xyz || [0, 0, 3], yaw: c.yaw || 0, pitch: c.pitch || 0,
    roll: c.roll || 0, lensPreset: c.lensPreset || 'custom', lens, enabled: c.enabled !== false, color: c.color || CAM_COLORS[i % 8] };
}

function buildJointsUI() {
  const box = $('joints'); box.innerHTML = '';
  for (const j of Object.values(state.robot.joints)) {
    if (j.type === 'fixed') continue;
    const row = document.createElement('div'); row.className = 'joint';
    const prism = j.type === 'prismatic';
    const k = prism ? 1 : 1 / DEG;
    row.innerHTML = `<span title="${j.name}">${JOINT_LABELS[j.name] || j.name}</span>
      <input type="range" min="${j.lower}" max="${j.upper}" step="0.001" value="${j.value}">
      <span>${(j.value * k).toFixed(prism ? 2 : 0)}${prism ? ' m' : '°'}</span>`;
    const inp = row.querySelector('input'), out = row.querySelector('span:last-child');
    inp.addEventListener('input', () => {
      setJoint(state.robot, j.name, +inp.value);
      out.textContent = (j.value * k).toFixed(prism ? 2 : 0) + (prism ? ' m' : '°');
      markDirty();
    });
    j._input = inp; j._out = out;
    box.appendChild(row);
  }
}

function buildCamUI() {
  const list = $('camList');
  list.innerHTML = state.cams.map((c, i) => `<div class="cam ${i === state.sel ? 'sel' : ''}" data-i="${i}">
    <input type="checkbox" ${c.enabled ? 'checked' : ''} data-en="${i}" title="Show / hide">
    <span class="sw" style="background:${c.color}"></span><span>${escapeHtml(c.name)}</span>
    <span class="lens">${c.lens.model === 'fisheye' ? 'fisheye' : ''} ${c.lens.hfov}°</span></div>`).join('');
  list.querySelectorAll('.cam').forEach((el) => el.addEventListener('click', (e) => {
    if (e.target.dataset.en !== undefined) return;
    state.sel = +el.dataset.i; buildCamObjects(); buildCamUI();
  }));
  list.querySelectorAll('[data-en]').forEach((el) => el.addEventListener('change', () => {
    state.cams[+el.dataset.en].enabled = el.checked; buildCamObjects();
  }));
  const c = state.cams[state.sel], ed = $('camEdit');
  if (!c) { ed.innerHTML = ''; return; }
  const linkOpts = Object.keys(state.robot.links).map((n) => `<option ${n === c.link ? 'selected' : ''}>${n}</option>`).join('');
  const lensOpts = Object.entries(LENSES).map(([k, v]) => `<option value="${k}" ${k === c.lensPreset ? 'selected' : ''}>${v.label}</option>`).join('');
  const num = (key, val, step) => `<input type="number" data-k="${key}" value="${val}" step="${step}">`;
  ed.innerHTML = `
    <label>Name <input type="text" data-k="name" value="${escapeHtml(c.name)}"></label>
    <label>Mounted on link <select data-k="link">${linkOpts}</select></label>
    <div class="g3"><label>x fwd (m)${num('x', c.xyz[0], 0.05)}</label><label>y left (m)${num('y', c.xyz[1], 0.05)}</label><label>z up (m)${num('z', c.xyz[2], 0.05)}</label></div>
    <div class="g3"><label>Yaw (° left +)${num('yaw', c.yaw, 5)}</label><label>Tilt down (°)${num('pitch', c.pitch, 5)}</label><label>Roll (°)${num('roll', c.roll, 5)}</label></div>
    <label>Lens <select data-k="lensPreset">${lensOpts}</select></label>
    <div class="g3"><label>H FOV (°)${num('hfov', c.lens.hfov, 1)}</label><label>V FOV (°)${num('vfov', c.lens.vfov, 1)}</label><label>Width (px)${num('width', c.lens.width, 1)}</label></div>
    <label>Projection <select data-k="model"><option ${c.lens.model === 'pinhole' ? 'selected' : ''} value="pinhole">Rectilinear (pinhole)</option><option ${c.lens.model === 'fisheye' ? 'selected' : ''} value="fisheye">Fisheye (equidistant)</option></select></label>
    <div class="muted">${escapeHtml(lensLabel(c))}</div>`;
  ed.querySelectorAll('[data-k]').forEach((el) => el.addEventListener('change', () => {
    const k = el.dataset.k, v = el.value;
    if (k === 'name') c.name = v;
    else if (k === 'link') {
      // keep the camera where it is in the world, re-expressed in the new link
      const wp = c._mount.getWorldPosition(new THREE.Vector3());
      c.link = v; const lp = state.robot.links[v].obj.worldToLocal(wp); c.xyz = [r3(lp.x), r3(lp.y), r3(lp.z)];
    } else if (k === 'x') c.xyz[0] = +v; else if (k === 'y') c.xyz[1] = +v; else if (k === 'z') c.xyz[2] = +v;
    else if (k === 'yaw' || k === 'pitch' || k === 'roll') c[k] = +v;
    else if (k === 'lensPreset') { c.lensPreset = v; c.lens = { ...LENSES[v] }; }
    else if (k === 'hfov' || k === 'vfov' || k === 'width') { c.lens[k] = +v; c.lensPreset = 'custom'; }
    else if (k === 'model') { c.lens.model = v; c.lensPreset = 'custom'; }
    buildCamObjects(); buildCamUI();
  }));
}

function camToJSON(c) {
  const { _mount, ...rest } = c; void _mount;
  return rest;
}

$('machineSel').addEventListener('change', (e) => selectMachine(e.target.value));
$('reimportBtn').addEventListener('click', async () => {
  setStatus('Checking the shared drive...');
  state.machines = await (await fetch('api/reimport', { method: 'POST' })).json();
  const cur = state.machine?.id;
  $('machineSel').innerHTML = state.machines.map((m) => `<option value="${m.id}">${escapeHtml(m.name)}${m.kind ? ' (' + m.kind + ')' : ''}</option>`).join('');
  if (cur) { $('machineSel').value = cur; await selectMachine(cur); }
  setStatus('');
});
$('showSpec').addEventListener('change', (e) => { state.showSpec = e.target.checked; machineMeshes('collision').forEach((m) => { m.visible = state.showSpec; }); markDirty(); });
$('poseReset').addEventListener('click', () => {
  for (const j of Object.values(state.robot.joints)) { setJoint(state.robot, j.name, j.home); }
  buildJointsUI(); markDirty();
});
$('camAdd').addEventListener('click', () => {
  if (state.cams.length >= MAX_CAMS) return alert(`Up to ${MAX_CAMS} cameras.`);
  const base = state.cams[state.sel] || defaultCameras(state.robot)[0];
  state.cams.push({ ...JSON.parse(JSON.stringify(camToJSON(base))), name: `CAM-${state.cams.length + 1}`, color: CAM_COLORS[state.cams.length % 8] });
  state.sel = state.cams.length - 1; buildCamObjects(); buildCamUI();
});
$('camDup').addEventListener('click', () => {
  const c = state.cams[state.sel]; if (!c) return;
  if (state.cams.length >= MAX_CAMS) return alert(`Up to ${MAX_CAMS} cameras.`);
  state.cams.push({ ...JSON.parse(JSON.stringify(camToJSON(c))), name: c.name + ' copy', color: CAM_COLORS[state.cams.length % 8] });
  state.sel = state.cams.length - 1; buildCamObjects(); buildCamUI();
});
$('camDel').addEventListener('click', () => {
  const c = state.cams[state.sel]; if (!c) return;
  c._mount?.removeFromParent(); state.cams.splice(state.sel, 1);
  state.sel = Math.max(0, state.sel - 1); state.bigCam = -1; buildCamObjects(); buildCamUI();
});
$('defaultsBtn').addEventListener('click', () => {
  if (!confirm('Replace the cameras with the default starting layout?')) return;
  state.cams.forEach((c) => c._mount?.removeFromParent());
  state.cams = defaultCameras(state.robot); state.sel = 0; buildCamObjects(); buildCamUI();
});
$('saveBtn').addEventListener('click', async () => {
  const pose = {}; for (const j of Object.values(state.robot.joints)) if (j.type !== 'fixed') pose[j.name] = +j.value.toFixed(4);
  const body = { machine: state.machine.id, name: state.machine.name, saved: new Date().toISOString(), model: state.machine.urdf,
    pose, cameras: state.cams.map(camToJSON), coverage: { target_height_m: state.targetH, detect_px_per_m: state.thresh, bands: state.lastStats } };
  const r = await fetch('api/cameras/' + state.machine.id, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const j = await r.json();
  $('saveMsg').textContent = r.ok ? `Saved ${new Date().toLocaleTimeString()} to ${j.path}` : 'Save failed: ' + (j.error || r.status);
});
$('modeSel').addEventListener('change', (e) => { state.mode = +e.target.value; groundCover.material.uniforms.uMode.value = state.mode; updateLegend(); });
$('targetH').addEventListener('change', (e) => { state.targetH = +e.target.value; markDirty(); });
$('thresh').addEventListener('change', (e) => { state.thresh = +e.target.value; markDirty(); });
$('occSel').addEventListener('change', (e) => { state.occ = e.target.value; markDirty(); });
$('showPeople').addEventListener('change', (e) => { state.showPeople = e.target.checked; peopleGroup.visible = state.showPeople; markDirty(); });
$('peopleR').addEventListener('change', (e) => { state.peopleR = +e.target.value; buildPeople(); markDirty(); });
$('shotBtn').addEventListener('click', () => {
  const a = document.createElement('a');
  a.download = `fov-${state.machine?.id || 'view'}-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '')}.png`;
  a.href = canvas.toDataURL('image/png'); a.click();
});
window.addEventListener('keydown', (e) => { if (e.key === 'Escape') state.bigCam = -1; });

// keep uniforms in step with the UI
setInterval(() => {
  const u = groundCover.material.uniforms;
  u.uTargetH.value = state.targetH; u.uThresh.value = state.thresh; u.uMode.value = state.mode;
}, 100);

function updateLegend() {
  const items = state.mode === 0 ? [['#d91f1a', 'Hidden / outside every view'], ['#ff9e0d', 'Seen, too few px/m'], ['#26bf4d', 'Seen, person detectable']]
    : state.mode === 1 ? [['#d91f1a', '0 cameras'], ['#ffd91a', '1'], ['#33bf4d', '2'], ['#2699f2', '3+']]
      : state.mode === 2 ? [['#262626', 'Hidden'], ...state.cams.filter((c) => c.enabled).map((c) => [c.color, c.name])] : [];
  $('legend').innerHTML = items.map(([c, t]) => `<span><i style="background:${c}"></i>${escapeHtml(t)}</span>`).join('');
}

// click: previews toggle the big view; Shift+click on the machine moves the selected camera there
let downAt = null;
canvas.addEventListener('pointerdown', (e) => { downAt = [e.clientX, e.clientY]; });
canvas.addEventListener('pointerup', (e) => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4) return;
  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left, y = e.clientY - rect.top, H = rect.height;
  for (const r of state.previewRects) {
    if (x >= r.x && x <= r.x + r.w && (H - y) >= r.y && (H - y) <= r.y + r.h) {
      state.bigCam = r.big ? -1 : r.i; return;
    }
  }
  if (!e.shiftKey || !state.robot || state.bigCam >= 0) return;
  const ndc = new THREE.Vector2((x / rect.width) * 2 - 1, -(y / H) * 2 + 1);
  raycaster.setFromCamera(ndc, view);
  const hit = raycaster.intersectObjects(machineMeshes('visual'), false)[0];
  const c = state.cams[state.sel];
  if (!hit || !c) return;
  const link = state.robot.links[hit.object.userData.link];
  const n = hit.face.normal.clone().transformDirection(hit.object.matrixWorld);
  if (n.dot(raycaster.ray.direction) > 0) n.negate();
  const p = hit.point.clone().addScaledVector(n, 0.1);
  const lp = link.obj.worldToLocal(p);
  const lq = link.obj.getWorldQuaternion(new THREE.Quaternion()).invert();
  const ln = n.clone().applyQuaternion(lq);
  c.link = link.name; c.xyz = [r3(lp.x), r3(lp.y), r3(lp.z)];
  if (Math.abs(ln.z) < 0.7) c.yaw = Math.round(Math.atan2(ln.y, ln.x) / DEG);
  buildCamObjects(); buildCamUI();
});

buildPeople();
updateLegend();
requestAnimationFrame(frame);
loadMachines().catch((err) => { console.error(err); setStatus('Error: ' + err.message); });

// for tests / console use
window.fov = { state, setJoint, markDirty, computeStats, THREE, view, controls, groundCover, buildCamObjects, buildCamUI, cubes };
