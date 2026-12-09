// character.js: Clover's portrait (SPEC.md picture 1), film look. 1500 x 1500 for the record.
//
//   node tools/webgl_render.mjs comparison/threejs/character.js --out clover.png --width 1500 --height 1500
//   --set frames=32     jittered frames averaged (antialiasing, soft shadows, sky occlusion, depth of field)
//   --set view=face     close-up for checking the face (also: legs, wings, side, back, top)
//   --set look=toon     the cel-shaded version (same as character_toon.js)
import * as THREE from 'three';
import { createStage, accumulate, finish, makeRig, makeEnvironment, lin } from './kit.js';
import { makeClover } from './clover.js';
import { toonify, renderEdges } from './toon.js';

export const PORTRAIT_POSE = { yaw: -30, pitch: 4, roll: -2, headTurn: 14, headNod: -4, headTilt: 5, wingRaise: 54, wingSweep: 24, wingFace: 18, hindSweep: 15, hindRaise: 1.4, legTuck: 0.55, frontLegLift: 0.45, abdomenCurl: 4 };
export const WONDER = { eyeOpen: 1, lidTilt: -4, smile: 0.75, mouthOpen: 0.45, blush: 0.4 };

// The studio sweep: warm cream in the middle shading to pale honey at the edges, drawn behind everything.
function backdrop(layer, flat) {
  const mat = new THREE.ShaderMaterial({
    depthTest: false, depthWrite: false, toneMapped: false,
    uniforms: { inner: { value: lin('#f3e6c8') }, outer: { value: lin('#e9c98a') }, flatLook: { value: flat ? 1 : 0 } },
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 1.0, 1.0); }',
    fragmentShader: /* glsl */`
      uniform vec3 inner, outer; uniform float flatLook; varying vec2 vUv;
      // the grade's highlight roll-off, inverted, so the sweep lands on the design colours after it
      vec3 pre(vec3 c) { float peak = max(c.r, max(c.g, c.b)); if (peak < 0.76) return c + 0.04; float p = 0.0576 / (1.0 - peak) - 0.24 + 0.76; return c * (p / peak) + 0.04; }
      void main() {
        vec2 q = (vUv - vec2(0.5, 0.52)) * vec2(1.0, 1.05);
        float t = smoothstep(0.3, 0.95, length(q) * 1.25);
        vec3 c = mix(inner, outer, t);
        gl_FragColor = vec4(flatLook > 0.5 ? c : pre(c), 1.0);
      }`,
  });
  const m = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mat);
  m.frustumCulled = false; m.renderOrder = -1000; m.layers.set(layer); m.userData.toon = { keep: true }; m.material.userData.toon = { keep: true };
  return m;
}

const VIEWS = {
  full: { at: [-0.25, 0.05, -0.55], dist: 17.3, fov: 24, az: 0, el: -5 },
  face: { at: [-0.6, 0.45, 1.2], dist: 7.5, fov: 24, az: 0, el: -5 },
  legs: { at: [-0.2, -1.4, 0.3], dist: 7.5, fov: 24, az: 0, el: -5 },
  wings: { at: [0.3, 1.6, -1.2], dist: 9, fov: 24, az: 0, el: -5 },
  side: { at: [0, 0, -0.8], dist: 19, fov: 24, az: 60, el: 0 },
  back: { at: [0, 0, -0.8], dist: 19, fov: 24, az: 150, el: 15 },
  top: { at: [0, 0, -0.8], dist: 19, fov: 24, az: 10, el: 65 },
  under: { at: [0, 0, -0.5], dist: 17, fov: 24, az: -10, el: -55 },
};

export async function render({ width, height, params = {} }) {
  const look = params.look === 'toon' ? 'toon' : 'film';
  const frames = params.frames ?? (look === 'toon' ? 24 : 32);
  const view = VIEWS[params.view] || VIEWS.full;
  const stage = createStage({ width, height, msaa: params.msaa ?? 0 });
  const scene = new THREE.Scene();
  const HERO = 1;

  scene.add(backdrop(HERO, look === 'toon'));
  const pose = { ...PORTRAIT_POSE }, expression = { ...WONDER };
  for (const k of Object.keys(params)) { if (k in pose) pose[k] = params[k]; if (k in expression) expression[k] = params[k]; }
  const clover = makeClover({ pose, expression, pollen: params.pollen ?? 0, look, detail: params.detail ?? 1, layer: HERO });
  scene.add(clover);

  // camera: slightly below her eye level
  const camera = new THREE.PerspectiveCamera(view.fov, width / height, 1, 80);
  const at = new THREE.Vector3(...view.at), az = (view.az + (params.az ?? 0)) * Math.PI / 180, el = (view.el + (params.el ?? 0)) * Math.PI / 180;
  camera.position.set(at.x + view.dist * Math.sin(az) * Math.cos(el), at.y + view.dist * Math.sin(el), at.z + view.dist * Math.cos(az) * Math.cos(el));
  camera.lookAt(at);
  camera.updateMatrixWorld(true);

  // light: warm key up and to the viewer's left, cool sky fill, strong warm rim from behind
  const keyDir = new THREE.Vector3(-0.62, 0.62, 0.5).normalize();
  const rig = makeRig(scene, {
    target: new THREE.Vector3(0, 0.2, -0.8), radius: 4.6, layer: HERO, mapSize: 4096,
    key: { dir: keyDir, color: look === 'toon' ? '#fff4e2' : '#ffe9c8', intensity: look === 'toon' ? 2.0 : 3.0, soft: look === 'toon' ? 0 : 0.07 },
    sky: look === 'toon' ? null : { zenith: '#a9c8ff', horizon: '#ffe6c4', intensity: params.sky ?? 0.62, low: -0.35 },
    rim: { dir: new THREE.Vector3(0.55, 0.5, -0.85), color: '#fff0d8', intensity: look === 'toon' ? 0 : (params.rim ?? 4.5), soft: 0.06 },
    bounce: { color: '#e6ecff', ground: '#f3d9a8', intensity: look === 'toon' ? 1.0 : 0.22 },
  });
  if (look === 'toon') { rig.rim.visible = false; }
  scene.environment = makeEnvironment(stage.renderer, {
    top: '#cfdcf5', horizon: '#f6e6c8', bottom: '#d9b070', intensity: 0.75,
    cards: [
      { dir: new THREE.Vector3(-0.6, 0.55, 0.55), size: 7, aspect: 1.2, color: '#fff4e0', intensity: 9 },
      { dir: new THREE.Vector3(0.75, 0.1, 0.6), size: 6, aspect: 0.7, color: '#cfe0ff', intensity: 2.2 },
      { dir: new THREE.Vector3(0.5, 0.55, -0.7), size: 6, color: '#fff0d8', intensity: 7 },
      { dir: new THREE.Vector3(-0.7, 0.3, -0.6), size: 5, color: '#ffe8c8', intensity: 4 },
    ],
  });
  scene.environmentIntensity = look === 'toon' ? 0 : 0.4;

  clover.userData.placeCatchlights(camera, camera.position.clone().add(new THREE.Vector3(-6, 7.5, 1)));
  const focus = -clover.userData.eyeWorld(1).applyMatrix4(camera.matrixWorldInverse).z;
  const meta = { three_revision: THREE.REVISION, look, frames, msaa: stage.msaa, float_accumulation: stage.floatBlend, view: params.view || 'full' };

  if (look === 'toon') {
    const toon = toonify(scene, { steps: 3, outlineWidth: params.outline ?? 3.2 * (width / 800), resolution: [width, height], shadowTint: '#8a6a9a' });
    await accumulate(stage, scene, camera, { frames, passes: [{ layers: [HERO] }], onFrame: rig.frame, clearColor: lin('#f3e6c8') });
    let source = null;
    if ((params.edges ?? 1) > 0) source = renderEdges(stage, scene, camera, { layers: [HERO], color: '#4a2f1c', width: 1.4 * Math.max(1, width / 1100), strength: 0.85 });
    const img = finish(stage, { tone: false, saturation: 1.04, vignette: 0.05, source });
    meta.toon = toon.stats;
    return { ...img, meta };
  }
  await accumulate(stage, scene, camera, { frames, aperture: params.aperture ?? 0.05, focus, passes: [{ layers: [HERO] }], onFrame: rig.frame, clearColor: lin('#f3e6c8') });
  const img = finish(stage, { exposure: 1, tone: true, contrast: 1.02, saturation: 1.0, vignette: 0.03, bloom: { strength: 0.12, radius: 0.4, threshold: 1.25 } });
  return { ...img, meta };
}
