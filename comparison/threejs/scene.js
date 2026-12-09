// scene.js: the garden clearing (SPEC.md picture 2), 3000 x 1500 for the record.
//
//   node tools/webgl_render.mjs comparison/threejs/scene.js --out clearing.png --width 3000 --height 1500
//   --set frames=32      jittered frames averaged (antialiasing, depth of field, soft shadows, sky occlusion)
//   --set aperture=0.07  lens radius in bee units; focus is on Clover's near eye
//   --set grass=1        blade count multiplier (lower for quick tests)
//
// World: bee units (1 unit is about 2.4 mm), true scale. The camera sits 56 units (13 cm) above the ground, just
// over the grass tops; Clover and the borage are 46-48 units away, the apple trunk about 500, the hedge 2000.
// Three render layers, each with its own light rig (kit.makeRig), share one depth buffer per frame:
//   FAR  sky, ground, far grass, trunk, lavender, marigolds, hedge   (coarse shadows over a wide area)
//   MID  near grass and white clover                                 (finer shadows)
//   HERO Clover and the borage                                       (fine shadows, plus a rim light only they get)
// Each frame draws HERO, then MID, then FAR (so pixels hidden by nearer things are never shaded), then
// HERO_CLEAR: Clover's wings and blush, which blend over everything behind them.
import * as THREE from 'three';
import { createStage, accumulate, finish, makeRig, makeEnvironment, lin, rng } from './kit.js';
import { makeClover } from './clover.js';
import { makeSky, makeGrass, makeAppleTrunk, makeCloverPatch, makeLavender, makeMarigolds, makeHedge, makeBorage } from './garden.js';

const D = Math.PI / 180;
const V = (x, y, z) => new THREE.Vector3(x, y, z);
export const LAYERS = { FAR: 0, HERO: 1, MID: 2, HERO_CLEAR: 3 };
export const DESIGN = { width: 3000, height: 1500, fov: 28, eyeHeight: 56, pitch: -2.5 };
export const SCENE_POSE = { yaw: -58, pitch: -5, roll: 0, headTurn: 6, headNod: 7, headTilt: 6, wingRaise: 56, wingSweep: 26, wingFace: 36, legTuck: 0.5, frontLegLift: 0.6, abdomenCurl: 12 };
export const SCENE_FACE = { eyeOpen: 1, lidTilt: -4, smile: 0.7, mouthOpen: 0.5, blush: 0.4 };

// Everything that needs no renderer: the scene graph, the camera and where things are. Used by render() and by
// layout checks.
export function buildScene(params = {}) {
  const rand = rng(params.seed ?? 20261207);
  const { FAR, HERO, MID, HERO_CLEAR } = LAYERS;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(DESIGN.fov, DESIGN.width / DESIGN.height, 6, 20000);
  camera.position.set(0, DESIGN.eyeHeight, 0);
  camera.rotation.set(DESIGN.pitch * D, 0, 0);
  camera.updateMatrixWorld(true);
  const tanHalf = Math.tan((DESIGN.fov / 2) * D);
  // world point at a design pixel and a depth along the view axis
  const at = (px, py, d) => V(((px - 1500) / 750) * tanHalf * d, ((750 - py) / 750) * tanHalf * d, -d).applyMatrix4(camera.matrixWorld);
  const eye = camera.position;

  scene.fog = new THREE.FogExp2(lin('#dfe9ee'), 0.0004);
  scene.add(makeSky({ layer: FAR }));
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(9000, 9000).rotateX(-Math.PI / 2), new THREE.MeshStandardMaterial({ color: lin('#1c3312'), roughness: 1 }));
  ground.position.set(0, 0, -3000); ground.receiveShadow = true; ground.layers.set(FAR); ground.name = 'ground'; ground.renderOrder = 6;
  scene.add(ground);

  // ---- the apple tree, left page
  const treeAt = V(-150, 0, -500);
  const tree = makeAppleTrunk({ rand: rng(71), layer: FAR, cell: params.treeCell ?? 2.3 });
  tree.position.copy(treeAt);
  scene.add(tree);

  // ---- grass
  const g = params.grass ?? 1;
  const nearTree = (x, z) => Math.hypot(x - treeAt.x, (z - treeAt.z) * 1.2) > 52;
  scene.add(makeGrass({ rand: rng(101), eye, keep: nearTree, name: 'grass-near', bands: [
    { near: 52, far: 140, count: Math.round(9000 * g), width: 2.1, height: [25, 39], segs: 6, layer: MID, renderOrder: 1 },
    { near: 140, far: 330, count: Math.round(24000 * g), width: 2.4, height: [24, 40], segs: 5, layer: MID, renderOrder: 2 },
  ] }));
  scene.add(makeGrass({ rand: rng(102), eye, keep: nearTree, name: 'grass-far', bands: [
    { near: 330, far: 720, count: Math.round(30000 * g), width: 4.2, height: [24, 42], segs: 4, layer: FAR, castShadow: false, renderOrder: 3 },
    { near: 720, far: 1700, count: Math.round(30000 * g), width: 9, height: [26, 46], segs: 3, layer: FAR, castShadow: false, renderOrder: 4 },
  ] }));

  // ---- white clover: a few placed heads where they read, the rest scattered
  const r2 = rng(202), heads = [], leaves = [];
  for (const [px, py, d, r] of [[2290, 1300, 90, 3.9], [2820, 1170, 110, 4.0], [985, 1250, 96, 4.0], [400, 1330, 84, 3.9], [1190, 1090, 132, 4.0], [690, 1140, 122, 3.9], [2640, 1080, 128, 3.9], [1760, 1180, 118, 3.8]])
    heads.push({ p: at(px, py, d), r });
  for (let i = 0; i < 16; i++) {
    const d = 135 + 330 * r2() ** 1.3, x = (r2() - 0.5) * 1.02 * d, p = V(x, 31 + 9 * r2(), -d);
    if (Math.abs(x / d) < 0.045 && d < 260) continue;               // keep the fold clear of near heads
    if (!nearTree(p.x, p.z)) continue;
    heads.push({ p, r: 3.5 + 0.7 * r2(), simple: false });
  }
  for (let i = 0; i < 34; i++) { const d = 480 + 900 * r2(), x = (r2() - 0.5) * 1.02 * d; heads.push({ p: V(x, 34 + 10 * r2(), -d), r: 2.4 + 0.9 * r2(), simple: true }); }
  for (let i = 0; i < Math.round(520 * g); i++) { const d = 56 + 190 * r2() ** 1.4, x = (r2() - 0.5) * 1.05 * d; leaves.push({ p: V(x, 26 + 9 * r2(), -d), r: 3.6 + 2 * r2() }); }
  const cloverNear = makeCloverPatch({ rand: rng(203), heads: heads.filter(h => !h.simple), leaves, layer: MID, name: 'white-clover-near' });
  const cloverFar = makeCloverPatch({ rand: rng(204), heads: heads.filter(h => h.simple), layer: FAR, name: 'white-clover-far' });
  scene.add(cloverNear, cloverFar);

  // ---- lavender (right page, behind Clover; a smaller clump left of the fold), marigolds, far hedge
  scene.add(makeLavender({ rand: rng(301), layer: FAR, clumps: [
    { p: V(182, 0, -440), stems: 44, height: 67, spread: 0.36 }, { p: V(262, 0, -520), stems: 36, height: 70, spread: 0.34 },
    { p: V(120, 0, -610), stems: 26, height: 66, spread: 0.3 }, { p: V(-96, 0, -640), stems: 30, height: 68, spread: 0.34 },
  ] }));
  scene.add(makeMarigolds({ rand: rng(401), layer: FAR, flowers: [
    { p: V(-74, 41, -322), r: 6.2 }, { p: V(-55, 34, -338), r: 5.4 }, { p: V(-93, 37, -356), r: 5.8 }, { p: V(-36, 38, -402), r: 5.6 },
    { p: V(186, 38, -330), r: 5.6 }, { p: V(203, 33, -352), r: 5.2 }, { p: V(-260, 40, -560), r: 7 }, { p: V(330, 40, -700), r: 7 }, { p: V(40, 40, -760), r: 7 },
  ] }));
  const r5 = rng(501), blobs = [];
  for (let i = 0; i < 38; i++) {
    const row = i % 2, d = (row ? 1500 : 2100) + 500 * r5(), x = (-0.58 + 1.16 * (i + r5() * 0.9) / 38) * d, r = (row ? 62 : 96) + 50 * r5();
    blobs.push({ p: V(x, 10 + 18 * r5(), -d), r, squash: 0.78, color: ['#4f8a3a', '#467c38', '#5c9440', '#3f7436'][i % 4], light: '#a9c965', accent: i % 5 === 1 ? '#f4c3d2' : (i % 7 === 3 ? '#b79be0' : null) });
  }
  scene.add(makeHedge({ rand: rng(502), layer: FAR, blobs }));

  // ---- the hero flower and Clover, right page
  const flowerAt = at(1950, 858, 48), facing = V(0.44, 0.3, 0.84);
  const borage = makeBorage({ rand: rng(601), center: flowerAt, facing, root: flowerAt.clone().add(V(-2.5, -26, -8)), size: 3.05, layer: HERO,
    budsAt: [[0.87, 0.5, 1.0, 0.5], [0.8, 2.3, 1.4, 0.42], [0.7, 1.2, 0.8, 0.36]] });
  scene.add(borage);
  const pose = { ...SCENE_POSE }, expression = { ...SCENE_FACE };
  for (const k of Object.keys(params)) { if (k in pose) pose[k] = params[k]; if (k in expression) expression[k] = params[k]; }
  const clover = makeClover({ pose, expression, pollen: params.pollen ?? 0.75, detail: params.detail ?? 0.3, layer: HERO, transparentLayer: HERO_CLEAR });
  clover.position.copy(at(2450, 784, 43.5));
  scene.add(clover);
  scene.updateMatrixWorld(true);

  return { scene, camera, clover, borage, tree, at, flowerAt, treeAt, cloverHeads: heads };
}

// Bounding boxes in design pixels of the things the spec constrains, for the record and for checks.
export function layoutReport({ scene, camera, clover, borage, tree }) {
  scene.updateMatrixWorld(true); camera.updateMatrixWorld(true); camera.updateProjectionMatrix();
  const vp = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse), v = new THREE.Vector4(), m = new THREE.Matrix4();
  const box = (root, filter = () => true) => {
    const b = [1e9, 1e9, -1e9, -1e9];
    root.traverse(o => {
      if (!o.isMesh || !filter(o)) return;
      const p = o.geometry.attributes.position, n = o.isInstancedMesh ? o.count : 1, step = Math.max(1, Math.floor(p.count / 400));
      for (let k = 0; k < n; k += Math.max(1, Math.floor(n / 600))) {
        if (o.isInstancedMesh) { o.getMatrixAt(k, m); m.premultiply(o.matrixWorld); } else m.copy(o.matrixWorld);
        for (let i = 0; i < p.count; i += step) {
          v.set(p.getX(i), p.getY(i), p.getZ(i), 1).applyMatrix4(m).applyMatrix4(vp);
          if (v.w <= 0) continue;
          const x = (v.x / v.w * 0.5 + 0.5) * DESIGN.width, y = (0.5 - v.y / v.w * 0.5) * DESIGN.height;
          b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y); b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], y);
        }
      }
    });
    return b.map(Math.round);
  };
  return {
    clover: box(clover), clover_body: box(clover, o => o.name === 'body'), borage_flower: box(borage, o => o.name === 'borage-petal'),
    blossom: box(tree, o => o.name === 'blossom-petals'), trunk: box(tree, o => o.name === 'trunk'),
  };
}

export async function render({ width, height, params = {} }) {
  const frames = params.frames ?? 32;
  const stage = createStage({ width, height, msaa: params.msaa ?? 0 });
  const t0 = performance.now();
  const built = buildScene(params);
  const { scene, camera, clover, flowerAt } = built;
  const { FAR, HERO, MID, HERO_CLEAR } = LAYERS;
  camera.aspect = width / height; camera.updateProjectionMatrix();
  console.log(`scene built ${((performance.now() - t0) / 1000).toFixed(1)} s`);

  // sun: upper left and a little behind the camera
  const sun = V(-0.52, 0.64, 0.56).normalize();
  const heroTarget = clover.position.clone().lerp(flowerAt, 0.48);
  const sky = { zenith: '#8fbcff', horizon: '#eef2ee' };
  const rigs = [
    // far and mid scenery: one still sun shadow each, sky as an unshadowed hemisphere (they sit under depth of
    // field; moving, shadowed sky lights there cost most of the frame and showed no gain)
    makeRig(scene, { target: V(-60, 70, -860), radius: 820, layer: FAR, seed: 3, mapSize: 4096, still: true,
      key: { dir: sun, color: '#ffe8c4', intensity: 2.5 }, bounce: { color: '#b9d2ff', ground: '#6f9440', intensity: 0.62 } }),
    makeRig(scene, { target: V(0, 22, -192), radius: 218, layer: MID, seed: 5, mapSize: 4096, still: true,
      key: { dir: sun, color: '#ffe8c4', intensity: 2.5 }, bounce: { color: '#b9d2ff', ground: '#6f9440', intensity: 0.62 } }),
    makeRig(scene, { target: heroTarget, radius: 12.5, layer: [HERO, HERO_CLEAR], seed: 7, mapSize: 4096,
      key: { dir: sun, color: '#ffe8c4', intensity: 2.6, soft: 0.05 }, sky: { ...sky, intensity: 0.7, mapSize: 2048, low: -0.3 },
      rim: { dir: V(0.42, 0.5, -0.76), color: '#fff3dc', intensity: 5.5, soft: 0.05, mapSize: 2048 },
      bounce: { color: '#cfe2ff', ground: '#86a84a', intensity: 0.3 } }),
  ];
  scene.environment = makeEnvironment(stage.renderer, { top: '#8fbcff', horizon: '#eef2ee', bottom: '#5f8a3a', intensity: 1.0,
    cards: [{ dir: sun, size: 5, color: '#fff2d8', intensity: 14 }, { dir: V(0.42, 0.5, -0.76), size: 5, color: '#fff3dc', intensity: 6 }] });
  scene.environmentIntensity = 0.36;

  clover.userData.placeCatchlights(camera, camera.position.clone().addScaledVector(sun, 30).add(V(0, 6, 8)));
  const eyeWorld = clover.userData.eyeWorld(1);
  const focus = -eyeWorld.clone().applyMatrix4(camera.matrixWorldInverse).z;
  const aperture = params.aperture ?? 0.07;

  await accumulate(stage, scene, camera, { frames, aperture, focus, seed: 3,
    passes: [{ layers: [HERO] }, { layers: [MID] }, { layers: [FAR] }, { layers: [HERO_CLEAR], keepShadows: true }],
    onFrame: (i, n) => { for (const r of rigs) r.frame(i, n); }, clearColor: lin('#cfe2f2') });
  const img = finish(stage, { exposure: params.exposure ?? 1, tone: true, contrast: 1.04, saturation: 1.06, vignette: 0.1, bloom: { strength: 0.12, radius: 0.5, threshold: 1.2 } });
  const meta = { three_revision: THREE.REVISION, frames, msaa: stage.msaa, aperture, focus: +focus.toFixed(2), float_accumulation: stage.floatBlend,
    layout_design_px: layoutReport(built) };
  console.log(`render total ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  return { ...img, meta };
}
