// garden_layout.js: where everything stands in the garden clearing, as uniforms for garden.glsl.
// Kept apart from scene.js so the layout can be checked (projected to pixels) without a browser.
// World: y up, ground near y = 0, the camera looks toward -Z; one unit is Clover's thorax radius.
import { cloverUniforms, beePlacement, lookAt, vec, DEFAULT_POSE, DEFAULT_FACE } from './clover.js';

const { add, sub, mul, norm, cross, dot, mv } = vec;

export const SCENE_POSE = {
  yaw: 60, pitch: 2, roll: 7,
  headYaw: 12, headPitch: 8, headRoll: -5,
  wingRaise: 58, wingSweep: 14, wingSpread: 30, wingPitch: 100,
  legTuck: 0.9, legSway: 0.5,
};
export const SCENE_FACE = { eyeOpen: 1.0, smile: 0.7, mouthOpen: 0.6, lidTilt: 0.0, blush: 0.6, fuzz: 1.0, pollenDust: 1.0, pollenPellets: 1.0 };

const pick = (defaults, base, params) => Object.fromEntries(Object.keys(defaults).map(k => [k, typeof params[k] === 'number' ? params[k] : (base[k] ?? defaults[k])]));

export function gardenLayout(params = {}) {
  const pose = pick(DEFAULT_POSE, SCENE_POSE, params), face = pick(DEFAULT_FACE, SCENE_FACE, params);

  // camera: a little above the grass, looking across the lawn, tipped down a touch
  const eye = [0, 30, 0];
  const focal = 3.42;
  const pitch = 2.46 * Math.PI / 180;
  const fwd = [0, -Math.sin(pitch), -Math.cos(pitch)];
  const cam = lookAt(eye, add(eye, fwd));

  // Clover and the hero flower, on the right page
  const beePos = [params.beeX ?? 11.13, params.beeY ?? 27.41, params.beeZ ?? -34];
  const place = beePlacement({ pos: beePos, yaw: pose.yaw, pitch: pose.pitch, roll: pose.roll, scale: 1 });
  const flowerPos = add(beePos, [-6.0, 0.2, 2.0]);
  const fz = norm([0.38, 0.18, 0.90]);                       // the way the flower faces: the camera, and a little toward Clover
  const side = norm(cross([0.15, 1, 0], fz));
  const fx = cross(fz, side), fy = mul(side, -1);            // petal 0 points up: the star stands on two points
  const flowerRot = { type: 'm3', value: [fx[0], fy[0], fz[0], fx[1], fy[1], fz[1], fx[2], fy[2], fz[2]] };   // rows fx, fy, fz
  const s0 = sub(flowerPos, mul(fz, 0.3));
  const stem = [s0, add(s0, [-0.5, -2.2, -1.2]), [flowerPos[0] - 1.2, 20, flowerPos[2] - 2.2], [flowerPos[0] - 1.7, 8, flowerPos[2] - 2.6], [flowerPos[0] - 1.9, 0, flowerPos[2] - 3.0]];
  const buds = [[flowerPos[0] - 2.6, 23.2, flowerPos[2] - 2.0, 0.75], [flowerPos[0] + 0.4, 21.0, flowerPos[2] - 1.2, 0.62]];

  // focus on her near eye (her left eye is on the camera's side)
  const eyeWorld = add(beePos, mv(place.toWorld, [0.45, 0.3, 2.0]));
  const focusZ = params.focus ?? dot(sub(eyeWorld, eye), fwd);

  // the apple tree, on the left page
  const tree = [-116, 0, -270];
  const branch = [[16, 32, 6], [38, 38, 10], [58, 34, 13], [76, 39, 15], [90, 37, 16]].map(o => add(tree, o));
  const bmid = mul(add(branch[0], branch[4]), 0.5);
  const branchB = [...add(bmid, [2, 3, 2]), 58];

  // hand-placed white clover heads in front
  const heads = [[-25.9, 16.9, -62, 2.3], [-14.0, 15.8, -56, 2.0], [28.5, 16.4, -58, 2.2], [-10.0, 15.0, -80, 2.2], [19.5, 16.0, -52, 1.9], [-26.3, 16.2, -50, 2.1]];
  const hx = heads.map(h => h[0]), hz = heads.map(h => h[2]);
  const headsB = [Math.min(...hx) - 4, Math.max(...hx) + 4, Math.min(...hz) - 4, Math.max(...hz) + 4];

  const lav = [[-58, -330, 38, 0.72], [165, -300, 40, 1.0], [-128, -235, 26, 0.9]];   // x, z, radius, height scale

  const uniforms = {
    ...cloverUniforms(pose, face), ...place.uniforms,
    uCamPos: eye, uCamRot: cam, uFocal: focal, uExposure: params.exposure ?? 1.0,
    uLensR: params.lens ?? 0.11, uFocusZ: focusZ,
    uFlowerPos: flowerPos, uFlowerRot: flowerRot, uFlowerScale: 0.95,
    uStem: { type: '3fv', value: stem.flat() }, uBud: { type: '4fv', value: buds.flat() },
    uTree: tree, uBranch: { type: '3fv', value: branch.flat() }, uBranchB: branchB,
    uHeads: { type: '4fv', value: heads.flat() }, uHeadsB: headsB,
    uLav: { type: '4fv', value: lav.flat() },
    uQuality: params.quality ?? 1.0,
    uRig: [params.key ?? 1.25, params.fill ?? 0.2, params.rim ?? 4.5, params.ambient ?? 0.13],
    uZero: { type: '1i', value: 0 },
  };
  // project a world point to pixels of a W x H frame (for layout checks)
  const project = (p, W = 3000, H = 1500) => {
    const r = cam.value.slice(0, 3), u = cam.value.slice(3, 6), v = sub(p, eye), z = dot(v, fwd);
    return [W / 2 + dot(v, r) / z * focal * H / 2, H / 2 - dot(v, u) / z * focal * H / 2, z];
  };
  return { uniforms, pose, face, focusZ, project, points: { beePos, eyeWorld, flowerPos, stem, buds, tree, branch, heads, lav, toWorld: place.toWorld } };
}
