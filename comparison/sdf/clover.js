// clover.js: Clover's rig. Turns pose and expression parameters into the uniforms clover.glsl reads.
// Bee space: thorax centre at the origin, thorax radius 1; +Z forward (her face), +Y up, +X her LEFT.
// All angles in degrees.

const rad = d => d * Math.PI / 180;
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = a => mul(a, 1 / Math.hypot(a[0], a[1], a[2]));
const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
// 3x3 matrices as rows
const Rx = a => { const c = Math.cos(a), s = Math.sin(a); return [[1, 0, 0], [0, c, -s], [0, s, c]]; };
const Ry = a => { const c = Math.cos(a), s = Math.sin(a); return [[c, 0, s], [0, 1, 0], [-s, 0, c]]; };
const Rz = a => { const c = Math.cos(a), s = Math.sin(a); return [[c, -s, 0], [s, c, 0], [0, 0, 1]]; };
const mm = (A, B) => A.map(r => [0, 1, 2].map(j => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
const mv = (A, v) => A.map(r => dot(r, v));
const transpose = A => [0, 1, 2].map(i => [A[0][i], A[1][i], A[2][i]]);
const glMat = A => ({ type: 'm3', value: [A[0][0], A[1][0], A[2][0], A[0][1], A[1][1], A[2][1], A[0][2], A[1][2], A[2][2]] });   // column-major
const rotAxis = (v, k, a) => { const c = Math.cos(a), s = Math.sin(a); return add(add(mul(v, c), mul(cross(k, v), s)), mul(k, dot(k, v) * (1 - c))); };

export const vec = { add, sub, mul, dot, cross, norm, lerp, Rx, Ry, Rz, mm, mv, transpose, glMat, rad };

export const DEFAULT_POSE = {
  yaw: 0,            // body turn: positive turns her nose toward the viewer's left when she faces +Z
  pitch: 0,          // nose up
  roll: 0,           // positive tips her left side down
  headYaw: 0,        // head turn toward her own left
  headPitch: 0,      // nod: positive looks up
  headRoll: 0,       // tilt: positive tips her left side down
  wingRaise: 40,     // forewings above horizontal
  wingSweep: 32,     // forewings swept back from straight out
  wingSpread: 26,    // angle between fore and hind wings
  wingPitch: 70,     // chord turned about the span: 0 lies flat, 90 faces the membrane forward
  legTuck: 0.5,      // 0 dangling .. 1 tucked up
  legLength: 0.68,    // scale on the design lengths (femur 0.9, tibia 0.9, foot 0.6)
  legSway: 0.0,      // small left/right asymmetry, -1..1
  antennaLift: 0,    // raise the antennae (degrees)
  antennaSpread: 0,  // spread them apart (degrees)
  curlRadius: 0.16,  // the loop at her left antenna's tip (design 0.12; a little larger so it reads when she is small)
};
export const DEFAULT_FACE = {
  eyeOpen: 1.0,      // 0 closed .. 1 wide
  smile: 0.6,        // -1 frown .. 1 smile
  mouthOpen: 0.4,    // 0 closed .. 1 wide
  lidTilt: 0.0,      // positive: outer corners up
  blush: 0.6,
  fuzz: 1.0,
  pollenDust: 0.0,
  pollenPellets: 0.0,
  faceLight: 0.4,    // how much lighter the face is than the amber of the head
  faceSheen: 0.12,   // fuzz sheen on the face (the back of the head always has it)
  sheen: 0.8,        // overall fuzz sheen
  glow: 1.0,         // subsurface bleed
};

// World placement: returns uBeeRot (world -> bee), uBeePos, uBeeScale.
export function beePlacement({ pos = [0, 0, 0], yaw = 0, pitch = 0, roll = 0, scale = 1 }) {
  const toWorld = mm(Ry(rad(-yaw)), mm(Rx(rad(-pitch)), Rz(rad(roll))));
  return { toWorld, uniforms: { uBeeRot: glMat(transpose(toWorld)), uBeePos: pos, uBeeScale: scale } };
}

export function cloverUniforms(poseIn = {}, faceIn = {}) {
  const P = { ...DEFAULT_POSE, ...poseIn }, F = { ...DEFAULT_FACE, ...faceIn };

  // head: bee -> head rotation is the transpose of the head's own turn
  const headToBee = mm(Ry(rad(P.headYaw)), mm(Rx(rad(-P.headPitch)), Rz(rad(P.headRoll))));
  const uHeadRot = glMat(transpose(headToBee));

  // legs: left side defined, right side mirrored; directions as (out, up, forward)
  const hips = [[0.40, -0.74, 0.50], [0.44, -0.80, 0.02], [0.40, -0.76, -0.48]];
  const dangle = [
    [[0.30, -0.80, 0.52], [0.05, -0.95, 0.30], [0.00, -0.70, 0.71]],
    [[0.50, -0.86, 0.05], [0.05, -0.99, -0.10], [0.05, -0.85, 0.52]],
    [[0.38, -0.80, -0.46], [0.08, -0.90, -0.42], [0.05, -0.75, -0.66]],
  ];
  const tucked = [
    [[0.50, -0.62, 0.60], [-0.25, 0.10, 0.96], [-0.20, -0.62, 0.76]],     // front: held up under the chin like little arms
    [[0.70, -0.70, 0.10], [-0.25, -0.95, -0.15], [0.15, -0.85, -0.50]],   // middle: hanging
    [[0.50, -0.65, -0.57], [-0.05, -0.80, -0.60], [0.10, -0.55, -0.83]],  // hind: trailing back
  ];
  const lens = [0.9, 0.9, 0.6].map(l => l * P.legLength);
  const legs = [], hindW = [], pollen = [];
  for (const side of [1, -1]) {
    for (let j = 0; j < 3; j++) {
      const t = Math.min(1, Math.max(0, P.legTuck + side * P.legSway * 0.18 * (j === 1 ? -1 : 1)));
      let p = [hips[j][0] * side, hips[j][1], hips[j][2]];
      const pts = [p];
      let last;
      for (let k = 0; k < 3; k++) {
        const d = norm(lerp(dangle[j][k], tucked[j][k], t));
        last = [d[0] * side, d[1], d[2]];
        p = add(p, mul(last, lens[k]));
        pts.push(p);
      }
      legs.push(...pts.flat());
      if (j === 2) {
        const axis = norm(sub(pts[2], pts[1]));
        const out = [side, 0, 0];
        const thin = norm(sub(out, mul(axis, dot(out, axis))));   // the basket's flat face looks outward
        const wide = norm(cross(axis, thin));
        hindW.push(...wide);
        pollen.push(...add(lerp(pts[1], pts[2], 0.55), mul(thin, 0.17)));
      }
    }
  }

  // antennae in head space: base segment up and forward, elbow, then forward and out
  const ant = [];
  let curl = null;
  for (const side of [1, -1]) {
    const socket = [0.21 * side, 0.50, 0.63];
    const lift = rad(P.antennaLift), spread = rad(P.antennaSpread) * side;
    let d1 = norm([0.14 * side, 0.86, 0.48]);
    let d2 = norm([0.70 * side, 0.55, 0.45]);
    d1 = rotAxis(rotAxis(d1, [1, 0, 0], -lift), [0, 1, 0], spread);
    d2 = rotAxis(rotAxis(d2, [1, 0, 0], -lift), [0, 1, 0], spread);
    const elbow = add(socket, mul(d1, 0.7));
    const tip = add(elbow, mul(d2, side === 1 ? 0.84 : 0.9));
    ant.push(...socket, ...elbow, ...tip);
    if (side === 1) {   // her LEFT antenna: the tip runs into a little loop that curls up and back
      const nrm = norm(sub([0, 0, 1], mul(d2, d2[2])));          // the loop faces forward, so it reads from the front
      let g = norm(cross(nrm, d2));
      if (g[1] < 0) g = mul(g, -1);
      curl = [...add(tip, mul(g, P.curlRadius)), ...mul(d2, P.curlRadius), ...mul(g, P.curlRadius)];
    }
  }

  // wings: left fore, left hind, right fore, right hind
  const wingO = [], wingU = [], wingV = [], wingS = [];
  for (const side of [1, -1]) {
    for (const hind of [0, 1]) {
      const raise = rad(P.wingRaise - hind * P.wingSpread * 0.5);
      const sweep = rad(P.wingSweep + hind * P.wingSpread);
      const U = [Math.cos(raise) * Math.cos(sweep) * side, Math.sin(raise), -Math.cos(raise) * Math.sin(sweep)];
      // chord: flat (pointing forward) at wingPitch 0, turned about the span so the membrane faces forward at 90
      const flat = norm(sub([0, 0, 1], mul(U, U[2])));
      const upIn = mul(cross(flat, U), side);
      const V = add(mul(flat, Math.cos(rad(P.wingPitch))), mul(upIn, Math.sin(rad(P.wingPitch))));
      wingO.push(...(hind ? [0.30 * side, 0.80, -0.22] : [0.34 * side, 0.84, 0.10]));
      wingU.push(...U); wingV.push(...V);
      wingS.push(...(hind ? [1.6, 0.6] : [2.4, 0.9]));
    }
  }

  return {
    uHeadRot,
    uLeg: { type: '3fv', value: legs },
    uHindW: { type: '3fv', value: hindW },
    uPollen: { type: '3fv', value: pollen },
    uAnt: { type: '3fv', value: ant },
    uCurl: { type: '3fv', value: curl },
    uWingO: { type: '3fv', value: wingO }, uWingU: { type: '3fv', value: wingU }, uWingV: { type: '3fv', value: wingV },
    uWingS: { type: '2fv', value: wingS },
    uFace: [F.eyeOpen, F.smile, F.mouthOpen, F.lidTilt],
    uExtra: [F.pollenDust, F.pollenPellets, F.blush, F.fuzz],
    uLook: [F.faceLight, F.faceSheen, F.sheen, F.glow],
  };
}

// camera helper: columns right, up, forward
export function lookAt(eye, target, up = [0, 1, 0]) {
  const f = norm(sub(target, eye)), r = norm(cross(f, up)), u = cross(r, f);
  return { type: 'm3', value: [...r, ...u, ...f] };
}
