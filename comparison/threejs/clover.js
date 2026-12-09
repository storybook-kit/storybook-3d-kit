// clover.js: Clover the honeybee as parameterised three.js geometry.
//
//   import { makeClover } from './clover.js';
//   const clover = makeClover({ pose: {...}, expression: {...}, pollen: 0.6, look: 'film' });
//   scene.add(clover);                                  // a THREE.Group, in bee units (thorax radius = 1)
//   clover.userData.placeCatchlights(camera, lightPos); // after she and the camera are placed
//
// Axes are the bee's own: +Z forward (toward her face), +Y up, +X her LEFT.
// pose        pitch, yaw, roll (degrees, whole body; pitch + = nose up), headTurn (+ = toward her left), headNod
//             (+ = down), headTilt, wingRaise (degrees up from flat), wingSweep (degrees back), wingFace (degrees,
//             the azimuth the wings' faces look toward, 0 = straight ahead, + = her left), hindSweep (degrees the hind
//             wings sit behind the forewings; negative fans them out in front), hindRaise (x wingRaise), legTuck (0 dangling
//             .. 1 tucked), frontLegLift (0..1, forelegs raised like hands), abdomenCurl (degrees, + = tail down)
// expression  eyeOpen (1 wide .. 0 shut, the upper lid), lidTilt (degrees, + = inner end down: stern; - = worried),
//             smile (0..1), mouthOpen (0..1), blush (0..1)
// pollen      0..1 yellow dust on the fuzz, and pellets on the hind legs above 0.3 (or {dust, pellets})
// look        'film' (instanced hair, physical materials) or 'toon' (a few chunky tufts; convert with toon.js)
// detail      1 = portrait; lower it when she is small in frame (fewer hairs, coarser body mesh)
// layer       render layer for every part (see kit.js accumulate passes); transparentLayer puts the wings and blush
//             on their own layer, for a last pass after everything behind them is drawn
//
// Body plan (CAST.md): three body parts, six legs on the thorax, four wings, two elbowed antennae, two compound
// eyes and three ocelli. Her LEFT antenna tip curls into a loop.
import * as THREE from 'three';
import { rng, lin, meshSDF, scatterOnMesh, roundedPath, sweep, patchMaterial, canvasTexture } from './kit.js';

export const COLORS = {
  thorax: '#9a6a35', amber: '#e8a92c', face: '#f1bd4b', dark: '#3b2a1a', eye: '#2a1a12', eyeGlow: '#7a4420',
  mouth: '#8c4712', mouthIn: '#55230c', tongue: '#d9705a', fuzzTip: '#e2bd84', pollen: '#ffd23e', pellet: '#f08a1c',
};

export const DEFAULTS = {
  pose: { pitch: 0, yaw: 0, roll: 0, headTurn: 0, headNod: 0, headTilt: 0, wingRaise: 40, wingSweep: 34, wingFace: 0, hindSweep: 8, hindRaise: 0.62, legTuck: 0.5, frontLegLift: 0.3, abdomenCurl: 0 },
  expression: { eyeOpen: 1, lidTilt: 0, smile: 0.7, mouthOpen: 0.35, blush: 0.35 },
};

const D = Math.PI / 180;
const V = (x, y, z) => new THREE.Vector3(x, y, z);
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

// design measures (bee units)
const HEAD = { c: V(0, 0.35, 1.35), r: V(1.05, 0.95, 0.8), pivot: V(0, 0.1, 0.72) };
const THORAX = { r: V(1.0, 0.95, 1.0) };
const ABDOMEN = { c: V(0, -0.35, -2.2), r: V(0.9, 0.85, 1.45), tip: -15, pivot: V(0, -0.05, -0.92) };
const BANDS = [[0.27, 0.41], [0.53, 0.66], [0.77, 0.895]];   // dark bands along the abdomen, 0 = waist end, 1 = tail tip
const EYE = { r: V(0.31, 0.43, 0.22), x: 0.5, y: -0.1, sink: 0.07, out: 30 };

function ellipsoid(x, y, z, rx, ry, rz) {
  const ax = x / rx, ay = y / ry, az = z / rz, k0 = Math.hypot(ax, ay, az);
  if (k0 < 1e-6) return -Math.min(rx, ry, rz);
  return (k0 * (k0 - 1)) / Math.hypot(ax / rx, ay / ry, az / rz);
}
const smin = (a, b, k) => { const h = Math.max(k - Math.abs(a - b), 0) / k; return Math.min(a, b) - h * h * k * 0.25; };
const bandAt = u => { let d = 0; for (const [a, b] of BANDS) d = Math.max(d, smooth(a - 0.008, a + 0.008, u) * (1 - smooth(b - 0.008, b + 0.008, u))); return d; };

// The body as one signed distance field, so the parts blend without seams. Returns the field and what it knows
// about a point: which part, the abdomen's band coordinate, the colour.
function bodyField(pose) {
  const H = new THREE.Matrix4().makeTranslation(HEAD.pivot)
    .multiply(new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(pose.headNod * D, pose.headTurn * D, pose.headTilt * D, 'YXZ')))
    .multiply(new THREE.Matrix4().makeTranslation(HEAD.pivot.clone().negate()));
  const A = new THREE.Matrix4().makeTranslation(ABDOMEN.pivot)
    .multiply(new THREE.Matrix4().makeRotationX(pose.abdomenCurl * D))
    .multiply(new THREE.Matrix4().makeTranslation(ABDOMEN.pivot.clone().negate()))
    .multiply(new THREE.Matrix4().makeTranslation(ABDOMEN.c))
    .multiply(new THREE.Matrix4().makeRotationX(ABDOMEN.tip * D));
  const hi = H.clone().invert().elements, ai = A.clone().invert().elements;
  const q = { hx: 0, hy: 0, hz: 0, ax: 0, ay: 0, az: 0, dT: 0, dH: 0, dW: 0, dA: 0 };
  const parts = (x, y, z) => {
    q.dT = ellipsoid(x, y, z, THORAX.r.x, THORAX.r.y, THORAX.r.z);
    const hx = hi[0] * x + hi[4] * y + hi[8] * z + hi[12] - HEAD.c.x, hy = hi[1] * x + hi[5] * y + hi[9] * z + hi[13] - HEAD.c.y, hz = hi[2] * x + hi[6] * y + hi[10] * z + hi[14] - HEAD.c.z;
    q.hx = hx; q.hy = hy; q.hz = hz;
    q.dH = ellipsoid(hx, hy, hz, HEAD.r.x, HEAD.r.y, HEAD.r.z);
    // waist: a short capsule
    const wy = y + 0.03, wz = Math.min(-0.8, Math.max(-1.08, z));
    q.dW = Math.hypot(x, wy, z - wz) - 0.3;
    const ax = ai[0] * x + ai[4] * y + ai[8] * z + ai[12], ay = ai[1] * x + ai[5] * y + ai[9] * z + ai[13], az = ai[2] * x + ai[6] * y + ai[10] * z + ai[14];
    q.ax = ax; q.ay = ay; q.az = az;
    const taper = 1 - 0.3 * smooth(0.1, -1.45, az);       // the tail half narrows to a soft tip
    q.dA = ellipsoid(ax / taper, ay / taper, az, ABDOMEN.r.x, ABDOMEN.r.y, ABDOMEN.r.z) * taper;
    return q;
  };
  const sdf = (x, y, z) => { parts(x, y, z); return smin(smin(smin(q.dT, q.dW, 0.16), q.dA, 0.2), q.dH, 0.07); };
  const cT = lin(COLORS.thorax), cAm = lin(COLORS.amber), cF = lin(COLORS.face), cD = lin(COLORS.dark);
  // colour and band coordinate at a surface point
  const info = (x, y, z) => {
    parts(x, y, z);
    const k = 0.06, m = Math.min(q.dT, q.dH, q.dW, q.dA);
    let wT = Math.exp(-(q.dT - m) / k), wH = Math.exp(-(q.dH - m) / k), wW = Math.exp(-(q.dW - m) / (k * 0.5)), wA = Math.exp(-(q.dA - m) / k);
    const s = wT + wH + wW + wA; wT /= s; wH /= s; wW /= s; wA /= s;
    const faceness = smooth(0.05, 0.62, q.hz / HEAD.r.z) * (1 - 0.35 * smooth(0.2, 0.9, q.hy / HEAD.r.y));
    const head = cAm.clone().lerp(cF, faceness);
    const c = new THREE.Color(0, 0, 0);
    c.r = cT.r * wT + head.r * wH + cD.r * wW + cAm.r * wA; c.g = cT.g * wT + head.g * wH + cD.g * wW + cAm.g * wA; c.b = cT.b * wT + head.b * wH + cD.b * wW + cAm.b * wA;
    const u = Math.min(1, Math.max(0, (ABDOMEN.r.z - q.az) / (2 * ABDOMEN.r.z)));
    return { color: c, u, wT, wH, wW, wA, headZ: q.hz / HEAD.r.z, headY: q.hy / HEAD.r.y, abdY: q.ay / ABDOMEN.r.y };
  };
  return { sdf, info, H, A };
}

// 1D stripe ramp: white where the abdomen is amber, dark/amber where a band is, so vertex colour x map = the design.
function stripeTexture() {
  const n = 1024, data = new Uint8Array(n * 4), amber = lin(COLORS.amber), dark = lin(COLORS.dark);
  const ratio = new THREE.Color(dark.r / amber.r, dark.g / amber.g, dark.b / amber.b);
  for (let i = 0; i < n; i++) {
    const d = bandAt((i + 0.5) / n), c = new THREE.Color(1, 1, 1).lerp(ratio, d).convertLinearToSRGB();
    data.set([Math.round(c.r * 255), Math.round(c.g * 255), Math.round(c.b * 255), 255], i * 4);
  }
  const t = new THREE.DataTexture(data, n, 1, THREE.RGBAFormat);
  t.colorSpace = THREE.SRGBColorSpace; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearFilter;
  t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; t.needsUpdate = true;
  return t;
}

function makeBody(field, detail) {
  const g = meshSDF(field.sdf, [[-1.35, -1.75, -4.15], [1.35, 1.65, 2.5]], 0.034 / Math.sqrt(Math.max(0.25, detail)));
  const pos = g.attributes.position, col = new Float32Array(pos.count * 3), uv = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    const f = field.info(pos.getX(i), pos.getY(i), pos.getZ(i));
    // a little darker underneath: painted occlusion that survives any lighting
    const under = 1 - 0.18 * smooth(0.2, -0.9, g.attributes.normal.getY(i));
    col[i * 3] = f.color.r * under; col[i * 3 + 1] = f.color.g * under; col[i * 3 + 2] = f.color.b * under;
    uv[i * 2] = f.u; uv[i * 2 + 1] = 0.5;
  }
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  return g;
}

// One tapered, slightly bent hair along +Y (root at the origin), bending toward -Z.
function hairGeometry(length, radius, sides = 4, segs = 3, bend = 0.22) {
  const pos = [], nor = [], col = [], idx = [];
  const root = [0.42, 0.40, 0.40], tip = [1.3, 1.36, 1.5];
  for (let j = 0; j <= segs; j++) {
    const t = j / segs, r = radius * (1 - t) ** 0.8, y = length * t, z = -bend * length * t * t;
    for (let k = 0; k < sides; k++) {
      const a = (k / sides) * Math.PI * 2 + 0.4;
      pos.push(Math.cos(a) * r, y, z + Math.sin(a) * r);
      nor.push(Math.cos(a) * 0.45, 0.88, Math.sin(a) * 0.45 - 0.2 * t);   // mostly the skin's normal, so fur shades as a soft mass
      const m = t ** 0.8; col.push(root[0] + (tip[0] - root[0]) * m, root[1] + (tip[1] - root[1]) * m, root[2] + (tip[2] - root[2]) * m);
    }
  }
  for (let j = 0; j < segs; j++) for (let k = 0; k < sides; k++) {
    const a = j * sides + k, b = j * sides + (k + 1) % sides, c = a + sides, d = b + sides;
    idx.push(a, c, b, b, c, d);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.setIndex(idx);
  return g;
}

const hairMaterial = toon => {
  const mat = patchMaterial(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.72, metalness: 0 }), { translucency: [0.22, 0.18, 0.12] });
  mat.userData.toon = { outline: toon };
  return mat;
};

function makeFuzz(bodyGeo, field, { detail, toon, rand, pollen }) {
  const group = new THREE.Group(), q = toon ? 0.03 : detail;
  const sets = {
    thorax: { len: 0.17, rad: 0.0115, items: [] }, head: { len: 0.11, rad: 0.0095, items: [] }, abdomen: { len: 0.065, rad: 0.008, items: [] },
  };
  if (toon) { sets.thorax = { len: 0.3, rad: 0.11, items: [] }; sets.head = { len: 0.2, rad: 0.085, items: [] }; sets.abdomen = { len: 0, rad: 0, items: [] }; }
  const widthBoost = toon ? 1 : 1 / Math.sqrt(Math.min(1, Math.max(0.15, detail)));   // fewer hairs are thicker, to cover the same
  const dens = { thorax: 2700 * q, head: 2300 * q, abdomen: toon ? 0 : 1500 * q };
  const samples = scatterOnMesh(bodyGeo, (p, n) => {
    const f = field.info(p.x, p.y, p.z);
    const headBack = f.wH * (1 - smooth(-0.05, 0.42, f.headZ)) ;
    return dens.thorax * f.wT * (f.wT > 0.5 ? 1 : 0.6) + dens.head * headBack + dens.abdomen * f.wA * (0.45 + 0.55 * smooth(-0.6, 0.3, n.y));
  }, rand);
  const tip = lin(COLORS.fuzzTip), back = V(0, -0.12, -1);
  const dust = [];
  for (const s of samples) {
    const f = field.info(s.p.x, s.p.y, s.p.z);
    const kind = f.wT >= f.wH && f.wT >= f.wA ? 'thorax' : (f.wH >= f.wA ? 'head' : 'abdomen');
    if (toon && kind === 'abdomen') continue;
    const flow = back.clone().addScaledVector(s.n, -s.n.dot(back));
    const dir = s.n.clone().multiplyScalar(kind === 'abdomen' ? 0.55 : 0.8).addScaledVector(flow, kind === 'abdomen' ? 0.8 : 0.5)
      .add(V(rand() - 0.5, rand() - 0.5, rand() - 0.5).multiplyScalar(toon ? 0.25 : 0.42)).normalize();
    // base colour under this hair, lighter and a little varied
    const base = f.color.clone();
    const band = bandAt(f.u) * f.wA;
    base.lerp(lin(COLORS.dark), band);
    if (kind !== 'abdomen') base.lerp(tip, 0.1 + 0.18 * rand()); else base.lerp(tip, band * 0.25);
    base.multiplyScalar((kind === 'thorax' ? 0.92 : 0.95) * (0.8 + 0.4 * rand()));
    sets[kind].items.push({ p: s.p, dir, flow, scale: (0.7 + 0.6 * rand()) * (kind === 'thorax' ? 0.75 + 0.35 * smooth(-0.9, 0.6, s.n.y) : 1), color: base });
    if (kind !== 'abdomen' || s.n.y > 0.2) dust.push({ p: s.p, n: s.n, len: sets[kind].len });
  }
  const mat = hairMaterial(toon);
  const m4 = new THREE.Matrix4(), X = V(), Y = V(), Z = V();
  for (const [name, set] of Object.entries(sets)) {
    if (!set.items.length) continue;
    const geo = toon ? hairGeometry(set.len, set.rad, 7, 3, 0.3) : hairGeometry(set.len, set.rad * widthBoost, 4, 3, 0.25);
    const mesh = new THREE.InstancedMesh(geo, mat, set.items.length);
    mesh.name = `fuzz-${name}`;
    set.items.forEach((h, i) => {
      Y.copy(h.dir);
      Z.copy(h.flow).addScaledVector(Y, -h.flow.dot(Y));               // -Z of the hair (its bend) follows the flow
      if (Z.lengthSq() < 1e-6) Z.set(1, 0, 0).addScaledVector(Y, -Y.x);
      Z.normalize().negate();
      X.crossVectors(Y, Z).normalize();
      m4.makeBasis(X, Y, Z).scale(V(h.scale, h.scale, h.scale)).setPosition(h.p);
      mesh.setMatrixAt(i, m4);
      mesh.setColorAt(i, h.color);
    });
    mesh.castShadow = false; mesh.receiveShadow = true; mesh.frustumCulled = false;
    group.add(mesh);
  }
  // pollen dust: bright grains sitting in the fuzz
  const amount = pollen.dust;
  if (amount > 0 && dust.length) {
    const n = Math.min(dust.length, Math.round((toon ? 60 : 420) * amount));
    const grains = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 1),
      new THREE.MeshStandardMaterial({ color: lin(COLORS.pollen), roughness: 0.8, emissive: lin(COLORS.pollen), emissiveIntensity: 0.12 }), n);
    grains.name = 'pollen-dust';
    const stride = dust.length / n;
    for (let i = 0; i < n; i++) {
      const d = dust[Math.floor(i * stride + rand() * stride * 0.999)], r = (toon ? 0.05 : 0.026) * (0.7 + 0.8 * rand());
      m4.makeScale(r, r, r).setPosition(d.p.clone().addScaledVector(d.n, d.len * (0.55 + 0.4 * rand())));
      grains.setMatrixAt(i, m4);
    }
    grains.castShadow = false; grains.receiveShadow = true; grains.frustumCulled = false;
    group.add(grains);
  }
  return group;
}

// ---- wings

function wingOutline(u) { return 1.58 * u ** 0.55 * (1 - u ** 2.6) ** 0.55 + 0.1 * (1 - u) ** 2; }

function wingGeometry(length, chord, nu = 48, nv = 12) {
  const pos = [], uv = [], idx = [];
  for (let i = 0; i <= nu; i++) {
    const u = i / nu, w = chord * Math.max(wingOutline(Math.min(u, 0.9995)), 0.002);
    for (let j = 0; j <= nv; j++) {
      const v = j / nv;
      const z = 0.3 * w - v * w + 0.06 * chord * Math.sin(u * Math.PI);            // leading edge a little bowed
      const y = 0.05 * chord * Math.sin(v * Math.PI) * (0.4 + u) + 0.07 * length * u * u * 0.35;  // camber, tip lifts
      pos.push(u * length, y, z); uv.push(u, v);
    }
  }
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) { const a = i * (nv + 1) + j, b = a + nv + 1; idx.push(a, b, a + 1, a + 1, b, b + 1); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx); g.computeVertexNormals();
  return g;
}

// Veins drawn in the wing's own (u along the span, v across the chord) space. Returns {map, alphaMap, thickness}.
function wingTextures(seed, hind, toon) {
  const W = 1024, Hh = 512, rand = rng(seed);
  const strokes = [];           // [points, width]
  const curve = (pts, w) => strokes.push([pts, w]);
  const edge = toon ? 9 : 6;
  curve([[0, 0.02], [0.3, 0.015], [0.6, 0.015], [0.9, 0.03], [0.985, 0.2]], edge * 1.5);            // costa (leading edge)
  curve([[0.985, 0.2], [0.995, 0.5], [0.97, 0.8], [0.9, 0.97]], edge * 0.8);                        // round the tip
  curve([[0.9, 0.97], [0.6, 0.985], [0.3, 0.985], [0, 0.98]], edge * 0.8);                          // trailing edge
  const longs = hind
    ? [[[0, 0.3], [0.35, 0.2], [0.7, 0.22], [0.93, 0.3]], [[0, 0.55], [0.3, 0.5], [0.55, 0.58], [0.8, 0.8]], [[0.3, 0.5], [0.5, 0.42], [0.78, 0.5]]]
    : [[[0, 0.25], [0.3, 0.13], [0.62, 0.12], [0.86, 0.2], [0.96, 0.33]], [[0, 0.5], [0.25, 0.4], [0.5, 0.36], [0.72, 0.4], [0.9, 0.55]],
      [[0, 0.75], [0.22, 0.68], [0.45, 0.66], [0.62, 0.74], [0.72, 0.93]], [[0.5, 0.36], [0.6, 0.52], [0.76, 0.62], [0.86, 0.8]]];
  for (const l of longs) curve(l.map(([x, y]) => [x, y + (rand() - 0.5) * 0.02]), 5);
  const cross = hind ? [[0.3, 0.2, 0.3, 0.5], [0.55, 0.22, 0.52, 0.56], [0.75, 0.24, 0.72, 0.5]]
    : [[0.2, 0.17, 0.2, 0.42], [0.36, 0.13, 0.38, 0.37], [0.5, 0.12, 0.5, 0.36], [0.66, 0.13, 0.6, 0.52], [0.8, 0.17, 0.76, 0.62],
      [0.3, 0.4, 0.3, 0.67], [0.46, 0.37, 0.45, 0.66], [0.72, 0.4, 0.86, 0.2], [0.62, 0.74, 0.76, 0.62]];
  for (const [x0, y0, x1, y1] of cross) { const j = (rand() - 0.5) * 0.03; curve([[x0 + j, y0], [(x0 + x1) / 2 + j + 0.012, (y0 + y1) / 2], [x1 + j, y1]], 4); }
  const paint = (ctx, bg, fg) => {
    ctx.fillStyle = bg; ctx.fillRect(0, 0, W, Hh);
    ctx.strokeStyle = fg; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    for (const [pts, w] of strokes) {
      ctx.lineWidth = w; ctx.beginPath(); ctx.moveTo(pts[0][0] * W, pts[0][1] * Hh);
      for (let i = 1; i < pts.length - 1; i++) { const mx = (pts[i][0] + pts[i + 1][0]) / 2, my = (pts[i][1] + pts[i + 1][1]) / 2; ctx.quadraticCurveTo(pts[i][0] * W, pts[i][1] * Hh, mx * W, my * Hh); }
      ctx.lineTo(pts[pts.length - 1][0] * W, pts[pts.length - 1][1] * Hh); ctx.stroke();
    }
  };
  const map = canvasTexture([W, Hh], ctx => {
    const g = ctx.createLinearGradient(0, 0, W, 0);
    g.addColorStop(0, toon ? '#fff3dc' : '#f1ead8'); g.addColorStop(0.5, toon ? '#f4fbff' : '#dfe9f4'); g.addColorStop(1, toon ? '#e9f4ff' : '#d6e4f2');
    paint(ctx, g, toon ? '#4a3320' : '#3b2a1a');
  });
  const membrane = toon ? 0.42 : 0.2;
  const alphaMap = canvasTexture([W, Hh], ctx => {
    const v = Math.round(membrane * 255), g = ctx.createLinearGradient(0, 0, W, 0);
    g.addColorStop(0, `rgb(${v + 40},${v + 40},${v + 40})`); g.addColorStop(0.25, `rgb(${v},${v},${v})`); g.addColorStop(1, `rgb(${v + 6},${v + 6},${v + 6})`);
    paint(ctx, g, '#ffffff');
  }, { srgb: false });
  // film thickness varies smoothly along the wing, so the sheen runs through colours
  const thickness = canvasTexture([256, 128], ctx => {
    const g = ctx.createLinearGradient(0, 0, 256, 128);
    for (let i = 0; i <= 6; i++) { const v = Math.round(60 + 170 * (0.5 + 0.5 * Math.sin(i * 1.9 + seed))); g.addColorStop(i / 6, `rgb(${v},${v},${v})`); }
    ctx.fillStyle = g; ctx.fillRect(0, 0, 256, 128);
  }, { srgb: false });
  return { map, alphaMap, thickness };
}

function makeWings(pose, { toon, seed }) {
  const group = new THREE.Group(); group.name = 'wings';
  const defs = [
    { name: 'fore', length: 2.4, chord: 0.9, root: V(0.4, 0.8, 0.22), sweep: pose.wingSweep, raise: pose.wingRaise, hind: false },
    { name: 'hind', length: 1.6, chord: 0.6, root: V(0.42, 0.76, -0.16), sweep: pose.wingSweep + pose.hindSweep, raise: pose.wingRaise * pose.hindRaise, hind: true },
  ];
  for (const side of [1, -1]) {
    const half = new THREE.Group(); half.scale.x = side; half.name = side > 0 ? 'wings-left' : 'wings-right';
    for (const d of defs) {
      const tex = wingTextures(seed + (d.hind ? 7 : 3), d.hind, toon);
      const mat = new THREE.MeshPhysicalMaterial({ color: '#ffffff', map: tex.map, alphaMap: tex.alphaMap, transparent: true, side: THREE.DoubleSide,
        roughness: 0.22, metalness: 0, ior: 1.45, iridescence: toon ? 0 : 0.5, iridescenceIOR: 1.35, iridescenceThicknessMinimum: 180, iridescenceThicknessMaximum: 620, iridescenceThicknessMap: tex.thickness,
        depthWrite: false, envMapIntensity: 0.9 });
      if (!toon) patchMaterial(mat, { translucency: [0.5, 0.48, 0.4], keepSpecular: true, specClamp: 3 });
      mat.userData.toon = { outline: false, edges: true };
      const mesh = new THREE.Mesh(wingGeometry(d.length, d.chord), mat);
      mesh.name = `wing-${d.name}-${side > 0 ? 'left' : 'right'}`;
      mesh.position.copy(d.root);
      // turn the wing about its span so its face looks toward pose.wingFace (an azimuth, + = her left): both
      // pairs then show their faces to a viewer there instead of one pair going edge-on
      const sw = d.sweep * D, ra = d.raise * D, az = pose.wingFace * D * side;
      const t = V(Math.sin(az), 0.25, Math.cos(az)), yn = V(-Math.sin(ra) * Math.cos(sw), Math.cos(ra), Math.sin(ra) * Math.sin(sw)), zn = V(Math.sin(sw), 0, Math.cos(sw));
      mesh.rotation.set(Math.atan2(zn.dot(t), yn.dot(t)) * (d.hind ? 0.9 : 1), sw, ra, 'YZX');
      mesh.castShadow = false; mesh.receiveShadow = false; mesh.renderOrder = d.hind ? 10 : 11;
      mesh.userData.wing = true;
      half.add(mesh);
    }
    group.add(half);
  }
  return group;
}

// ---- legs

const LEGS = [
  { name: 'front', at: V(0.38, -0.7, 0.55),
    out: [V(0.5, -0.6, 0.6), V(-0.1, -0.95, 0.3), V(0, -0.6, 0.8)], tuck: [V(0.55, -0.5, 0.65), V(-0.35, -0.55, 0.75), V(-0.3, 0.2, 0.9)],
    lift: [V(0.6, -0.35, 0.72), V(-0.4, 0.25, 0.88), V(-0.35, 0.85, 0.4)] },
  { name: 'mid', at: V(0.45, -0.8, 0.02),
    out: [V(0.9, -0.45, 0.02), V(0.05, -1, -0.12), V(0.15, -0.75, -0.6)], tuck: [V(0.9, -0.3, 0.08), V(-0.3, -0.92, -0.22), V(-0.2, -0.4, -0.9)] },
  { name: 'hind', at: V(0.38, -0.7, -0.55),
    out: [V(0.55, -0.5, -0.72), V(0.15, -0.8, -0.6), V(0.05, -0.55, -0.84)], tuck: [V(0.62, -0.25, -0.82), V(-0.05, -0.82, -0.58), V(-0.05, -0.2, -0.97)] },
];
const LEG_LENGTHS = [0.78, 0.78, 0.5];     // femur, tibia, foot: a little shorter than a real bee's, so she does not read as spidery

function makeLegs(pose, { pollen, rand, toon, detail }) {
  const group = new THREE.Group(); group.name = 'legs';
  const mat = new THREE.MeshPhysicalMaterial({ color: lin(COLORS.dark), roughness: 0.5, sheen: 0.6, sheenColor: lin('#c9956a'), sheenRoughness: 0.45, clearcoat: 0.2, clearcoatRoughness: 0.45 });
  patchMaterial(mat, { specClamp: 3 });
  const bristle = [];
  const pelletMat = new THREE.MeshStandardMaterial({ color: lin(COLORS.pellet), roughness: 0.85 });
  const L = LEG_LENGTHS, total = L[0] + L[1] + L[2], baskets = [];
  for (const side of [1, -1]) for (const def of LEGS) {
    const t = pose.legTuck, lift = def.lift ? pose.frontLegLift : 0;
    const dirs = [0, 1, 2].map(i => { const d = def.out[i].clone().normalize().lerp(def.tuck[i].clone().normalize(), t); if (lift > 0) d.lerp(def.lift[i].clone().normalize(), lift); d.normalize(); d.x *= side; return d; });
    const p0 = def.at.clone(); p0.x *= side;
    const p1 = p0.clone().addScaledVector(dirs[0], L[0]), p2 = p1.clone().addScaledVector(dirs[1], L[1]), p3 = p2.clone().addScaledVector(dirs[2], L[2]);
    const start = p0.clone().addScaledVector(dirs[0], -0.12);                    // begins inside the thorax
    const path = roundedPath([start, p1, p2, p3], [0.1, 0.09], 0.03);
    const hind = def.name === 'hind', f1 = (0.12 + L[0]) / (total + 0.12), f2 = (0.12 + L[0] + L[1]) / (total + 0.12);
    const radius = u => {
      let r = u < f1 ? 0.12 - 0.022 * (u / f1) : (u < f2 ? 0.098 - 0.014 * ((u - f1) / (f2 - f1)) : 0.082 - 0.03 * ((u - f2) / (1 - f2)));
      r += 0.012 * Math.exp(-(((u - f1) / 0.03) ** 2)) + 0.01 * Math.exp(-(((u - f2) / 0.03) ** 2));   // knees
      if (!hind) return r;
      const m = smooth(f1 + 0.02, f1 + 0.14, u) * (1 - smooth(f2 - 0.1, f2 + 0.01, u));                    // the flat, wide pollen basket
      return [r + 0.1 * m, r - 0.015 * m];
    };
    const ref = hind ? new THREE.Vector3().crossVectors(dirs[1], V(side, 0, 0)).normalize() : V(0, 0, 1);
    const mesh = new THREE.Mesh(sweep(path, radius, { radial: 14, ref }), mat);
    mesh.name = `leg-${def.name}-${side > 0 ? 'left' : 'right'}`; mesh.castShadow = true; mesh.receiveShadow = true;
    group.add(mesh);
    if (hind) baskets.push({ c: p1.clone().lerp(p2, 0.5), dir: dirs[1], side });
    // short hairs along the femur and tibia: a bee's legs are furry, and bare tubes read as plastic
    if (!toon) {
      const n = Math.round(520 * Math.min(1, detail * 1.5));
      for (let k = 0; k < n; k++) {
        const u = 0.08 + 0.74 * rand(), f = u * (path.length - 1), i = Math.min(path.length - 2, Math.floor(f));
        const p = path[i].clone().lerp(path[i + 1], f - i), tan = path[i + 1].clone().sub(path[i]).normalize();
        const any = Math.abs(tan.y) < 0.9 ? V(0, 1, 0) : V(1, 0, 0), a = new THREE.Vector3().crossVectors(tan, any).normalize(), b = new THREE.Vector3().crossVectors(tan, a);
        const ang = rand() * Math.PI * 2, out = a.multiplyScalar(Math.cos(ang)).addScaledVector(b, Math.sin(ang));
        const rr = radius(u), r0 = Array.isArray(rr) ? Math.min(rr[0], rr[1]) : rr;
        bristle.push({ p: p.addScaledVector(out, r0 * 0.8), dir: out.clone().multiplyScalar(0.55).addScaledVector(tan, 0.75).normalize(), tan, scale: 0.6 + 0.8 * rand() });
      }
    }
  }
  if (bristle.length) {
    const w = 1 / Math.sqrt(Math.min(1, Math.max(0.15, detail)));
    const hairs = new THREE.InstancedMesh(hairGeometry(0.1, 0.009 * w, 4, 2, 0.2), hairMaterial(false), bristle.length);
    hairs.name = 'leg-hair';
    const m4 = new THREE.Matrix4(), X = V(), Z = V(), base = lin('#6b4a2e');
    bristle.forEach((h, i) => {
      Z.copy(h.tan).addScaledVector(h.dir, -h.tan.dot(h.dir)).normalize().negate();
      X.crossVectors(h.dir, Z).normalize();
      m4.makeBasis(X, h.dir, Z).scale(V(h.scale, h.scale, h.scale)).setPosition(h.p);
      hairs.setMatrixAt(i, m4);
      hairs.setColorAt(i, base.clone().multiplyScalar(0.75 + 0.5 * rand()));
    });
    hairs.castShadow = false; hairs.receiveShadow = true; hairs.frustumCulled = false;
    group.add(hairs);
  }
  if (pollen.pellets > 0) for (const b of baskets) {
    const g = new THREE.IcosahedronGeometry(1, 4), p = g.attributes.position, v = V();
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      const bump = 1 + 0.07 * Math.sin(v.x * 9 + 1) * Math.sin(v.y * 8 + 2) * Math.sin(v.z * 10 + 3) + 0.04 * Math.sin(v.x * 21) * Math.sin(v.y * 19 + v.z * 17);
      p.setXYZ(i, v.x * bump, v.y * bump, v.z * bump);
    }
    g.computeVertexNormals();
    const pellet = new THREE.Mesh(g, pelletMat), s = 0.6 + 0.4 * pollen.pellets;
    pellet.scale.set(0.2 * s, 0.3 * s, 0.24 * s);
    pellet.quaternion.setFromUnitVectors(V(0, 1, 0), b.dir.clone().negate());
    pellet.position.copy(b.c).add(V(b.side * 0.12 * s, 0, 0));
    pellet.name = `pollen-pellet-${b.side > 0 ? 'left' : 'right'}`; pellet.castShadow = true; pellet.receiveShadow = true;
    group.add(pellet);
  }
  return group;
}

// ---- head parts (built in the thorax frame of the unturned head, then carried by the head matrix)

const headSurface = (x, y) => HEAD.r.z * Math.sqrt(Math.max(0, 1 - (x / HEAD.r.x) ** 2 - (y / HEAD.r.y) ** 2));
const headNormal = (x, y, z) => V(x / HEAD.r.x ** 2, y / HEAD.r.y ** 2, z / HEAD.r.z ** 2).normalize();

function makeAntenna(side, curl) {
  const mat = new THREE.MeshPhysicalMaterial({ color: lin(COLORS.dark), roughness: 0.45, sheen: 1, sheenColor: lin('#c9956a'), sheenRoughness: 0.5, clearcoat: 0.3, clearcoatRoughness: 0.35 });
  patchMaterial(mat, { specClamp: 3 });
  const bx = 0.21 * side, by = 0.44, base = V(bx, by, headSurface(bx, by) - 0.05).add(HEAD.c);
  const scape = V(0.2 * side, 0.86, 0.46).normalize(), flag = V(0.6 * side, 0.34, 0.72).normalize();
  const elbow = base.clone().addScaledVector(scape, 0.7);
  const pts = [base, elbow];
  let extra = [];
  if (curl) {
    const end = elbow.clone().addScaledVector(flag, 0.72);
    pts.push(end);
    // the loop lies in a plane facing forward, so it reads from the front: it rolls up and back inward
    const m = V(0.25 * side, 0.05, 1).normalize(), a = flag.clone().addScaledVector(m, -flag.dot(m)).normalize(), w = new THREE.Vector3().crossVectors(m, a).multiplyScalar(side).normalize();
    const R0 = 0.135, c = end.clone().addScaledVector(w, R0).addScaledVector(a, 0.03);
    for (let i = 1; i <= 30; i++) {
      const th = (i / 30) * Math.PI * 2.2, R = R0 * (1 - 0.3 * th / (Math.PI * 2.2));
      extra.push(c.clone().addScaledVector(a, Math.sin(th) * R).addScaledVector(w, -Math.cos(th) * R).addScaledVector(m, 0.02 + 0.035 * th / Math.PI));
    }
  } else {
    pts.push(elbow.clone().addScaledVector(flag, 0.5), elbow.clone().addScaledVector(flag, 0.9).add(V(0, -0.05, 0.02)));
  }
  let path = roundedPath(pts, curl ? [0.07, 0.01] : [0.07, 0.3], 0.025);
  if (curl) {
    // blend the straight run into the loop with a spline over the last stretch and the loop
    const tail = path.splice(path.length - 8, 8);
    const cr = new THREE.CatmullRomCurve3([tail[0], tail[3], ...extra.filter((_, i) => i % 2 === 1)], false, 'centripetal');
    path = path.concat(cr.getSpacedPoints(90));
  }
  const g = sweep(path, u => 0.05 - 0.012 * u + 0.012 * Math.exp(-((u / 0.05) ** 2)), { radial: 12, ref: V(0, 0, 1) });
  const mesh = new THREE.Mesh(g, mat);
  mesh.name = `antenna-${side > 0 ? 'left-curled' : 'right'}`; mesh.castShadow = true; mesh.receiveShadow = true;
  return mesh;
}

function makeEye(side, expr, headMat, toon) {
  const ex = EYE.x * side, ey = EYE.y, ez = headSurface(ex, ey);
  const n = headNormal(ex, ey, ez);
  const group = new THREE.Group(); group.name = `eye-${side > 0 ? 'left' : 'right'}`;
  group.position.set(ex, ey, ez).addScaledVector(n, -EYE.sink).add(HEAD.c);
  group.rotation.set(-4 * D, EYE.out * D * side, -5 * D * side, 'YXZ');
  const ball = new THREE.Group(); ball.scale.copy(EYE.r); group.add(ball);
  // the eye: dark, with a warm glow low down (as if light pooled inside), under a clear coat
  const g = new THREE.SphereGeometry(1, 64, 48), p = g.attributes.position, col = new Float32Array(p.count * 3);
  const dark = lin(COLORS.eye), glow = lin(COLORS.eyeGlow);
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i) * side, y = p.getY(i), z = p.getZ(i);
    const k = smooth(0.15, 0.95, Math.hypot(x + 0.25, y + 0.55) < 1.2 ? 1 - Math.hypot(x + 0.2, y + 0.6) / 1.0 : 0) * smooth(0.0, 0.5, z);
    const c = dark.clone().lerp(glow, 0.85 * k);
    col.set([c.r, c.g, c.b], i * 3);
  }
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const mat = patchMaterial(new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.7, metalness: 0, specularIntensity: 0.25, clearcoat: 1, clearcoatRoughness: 0.04, envMapIntensity: 0.6 }), { specClamp: 0.8 });
  mat.userData.toon = { outline: true, color: COLORS.eye };
  const eye = new THREE.Mesh(g, mat); eye.name = 'eyeball'; eye.castShadow = false; eye.receiveShadow = true;
  ball.add(eye);
  // upper lid: a shell that turns down over the eye
  const lidPivot = new THREE.Group(); lidPivot.rotation.z = expr.lidTilt * D * side;
  const lid = new THREE.Mesh(new THREE.SphereGeometry(1.07, 48, 24, 0, Math.PI * 2, 0, Math.PI * 0.5), headMat);
  lid.rotation.x = (-58 + 128 * (1 - Math.min(1, Math.max(0, expr.eyeOpen)))) * D;
  lid.name = 'lid'; lid.castShadow = true; lid.receiveShadow = true;
  lidPivot.add(lid); ball.add(lidPivot);
  // catchlights: placed by placeCatchlights(); a default up and toward the camera until then
  const hiMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(toon ? 1 : 1.6, toon ? 1 : 1.6, toon ? 1 : 1.55), toneMapped: false });
  hiMat.userData.toon = { keep: true };
  const main = new THREE.Mesh(new THREE.SphereGeometry(1.015, 24, 8, 0, Math.PI * 2, 0, 0.27), hiMat);
  const small = new THREE.Mesh(new THREE.SphereGeometry(1.015, 16, 6, 0, Math.PI * 2, 0, 0.1), hiMat);
  main.name = 'catchlight'; small.name = 'catchlight-small';
  const aim = (mesh, d) => mesh.quaternion.setFromUnitVectors(V(0, 1, 0), d.clone().normalize());
  aim(main, V(-0.3 * side, 0.45, 0.85)); aim(small, V(0.28 * side, -0.38, 0.88));
  ball.add(main, small);
  group.userData = { ball, eye, main, small, aim, side };
  return group;
}

function makeMouth(expr) {
  const group = new THREE.Group(); group.name = 'mouth';
  const smile = expr.smile, open = expr.mouthOpen;
  const w = 0.2 + 0.07 * smile, y0 = -0.5, rise = 0.11 * smile + 0.01, drop = 0.03 + 0.2 * open, line = 0.022;
  const nu = 36, nv = 8, pos = [], col = [], idx = [];
  const cLine = lin(COLORS.mouth), cIn = lin(COLORS.mouthIn), cTongue = lin(COLORS.tongue);
  for (let i = 0; i <= nu; i++) {
    const s = -1 + (2 * i) / nu, x = s * w, e = 1 - s * s;
    const top = y0 + rise * s * s + line * 0.5 * Math.sqrt(Math.max(e, 0)), bottom = y0 + rise * s * s - (drop * e ** 0.8 + line * 0.5 * Math.sqrt(Math.max(e, 0)));
    for (let j = 0; j <= nv; j++) {
      const v = j / nv, y = top + (bottom - top) * v, z = headSurface(x, y), n = headNormal(x, y, z);
      const inner = smooth(0.0, 0.12, Math.min(v, 1 - v) * (top - bottom)) ;        // dark inside, lip-coloured rim
      pos.push(x + HEAD.c.x + n.x * 0.006, y + HEAD.c.y + n.y * 0.006, z + HEAD.c.z + n.z * 0.006 - 0.02 * inner * open);
      const tongue = open > 0.15 ? smooth(0.5, 0.95, v) * smooth(1, 0.35, Math.abs(s)) : 0;
      const c = cLine.clone().lerp(cIn, inner).lerp(cTongue, tongue * 0.9 * inner);
      col.push(c.r, c.g, c.b);
    }
  }
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) { const a = i * (nv + 1) + j, b = a + nv + 1; idx.push(a, a + 1, b, a + 1, b + 1, b); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.setIndex(idx); g.computeVertexNormals();
  const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
  mat.userData.toon = { outline: false };
  const mesh = new THREE.Mesh(g, mat); mesh.receiveShadow = true; mesh.castShadow = false;
  group.add(mesh);
  return group;
}

function makeBlush(amount) {
  const group = new THREE.Group(); group.name = 'blush';
  if (amount <= 0) return group;
  const tex = canvasTexture([128, 128], ctx => {
    const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
    g.addColorStop(0, 'rgba(255,255,255,1)'); g.addColorStop(0.45, 'rgba(255,255,255,0.55)'); g.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = g; ctx.fillRect(0, 0, 128, 128);
  }, { srgb: false });
  for (const side of [1, -1]) {
    const pos = [], uv = [], idx = [], n = 10, cx = 0.6 * side, cy = -0.52, r = 0.2;
    for (let i = 0; i <= n; i++) for (let j = 0; j <= n; j++) {
      const a = i / n, b = j / n, x = cx + (a - 0.5) * 2 * r * 1.25, y = cy + (b - 0.5) * 2 * r * 0.8, z = headSurface(x, y), nn = headNormal(x, y, z);
      pos.push(x + HEAD.c.x + nn.x * 0.004, y + HEAD.c.y + nn.y * 0.004, z + HEAD.c.z + nn.z * 0.004); uv.push(a, b);
    }
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const a = i * (n + 1) + j, b = a + n + 1; idx.push(a, b, a + 1, a + 1, b, b + 1); }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({ color: lin('#f07848'), alphaMap: tex, transparent: true, opacity: 0.5 * amount, roughness: 0.7, depthWrite: false,
      polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1, side: THREE.DoubleSide });
    mat.userData.toon = { outline: false };
    const m = new THREE.Mesh(g, mat); m.receiveShadow = true; m.renderOrder = 2;
    group.add(m);
  }
  return group;
}

function makeOcelli() {
  const group = new THREE.Group(); group.name = 'ocelli';
  const mat = patchMaterial(new THREE.MeshPhysicalMaterial({ color: lin(COLORS.eye), roughness: 0.5, clearcoat: 1, clearcoatRoughness: 0.08, envMapIntensity: 0.8 }), { specClamp: 0.8 });
  mat.userData.toon = { outline: false };
  for (const [x, el] of [[0, 43], [0.17, 54], [-0.17, 54]]) {
    const y = Math.sin(el * D) * HEAD.r.y * Math.sqrt(1 - (x / HEAD.r.x) ** 2), z = headSurface(x, y), n = headNormal(x, y, z);
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.058, 20, 14), mat);
    m.position.set(x, y, z).add(HEAD.c).addScaledVector(n, 0.012);
    m.castShadow = false; m.receiveShadow = true; m.name = 'ocellus';
    group.add(m);
  }
  return group;
}

// ---------------------------------------------------------------- the bee

export function makeClover({ pose = {}, expression = {}, pollen = 0, look = 'film', detail = 1, layer = 0, transparentLayer = layer, seed = 2026 } = {}) {
  pose = { ...DEFAULTS.pose, ...pose }; expression = { ...DEFAULTS.expression, ...expression };
  const pol = typeof pollen === 'number' ? { dust: pollen, pellets: pollen > 0.3 ? pollen : 0 } : { dust: 0, pellets: 0, ...pollen };
  const toon = look === 'toon', rand = rng(seed);
  const clover = new THREE.Group(); clover.name = 'clover';
  clover.rotation.set(-pose.pitch * D, pose.yaw * D, pose.roll * D, 'YXZ');

  const field = bodyField(pose);
  const bodyGeo = makeBody(field, detail);
  const bodyMat = new THREE.MeshPhysicalMaterial({ vertexColors: true, map: stripeTexture(), roughness: 0.6, metalness: 0,
    sheen: 0.7, sheenColor: lin('#ffd9a0'), sheenRoughness: 0.5 });
  const body = new THREE.Mesh(bodyGeo, bodyMat); body.name = 'body'; body.castShadow = true; body.receiveShadow = true;
  clover.add(body);
  clover.add(makeFuzz(bodyGeo, field, { detail, toon, rand, pollen: pol }));
  clover.add(makeLegs(pose, { pollen: pol, rand, toon, detail }));
  clover.add(makeWings(pose, { toon, seed }));

  const head = new THREE.Group(); head.name = 'head';
  head.matrixAutoUpdate = false; head.matrix.copy(field.H);
  const lidMat = new THREE.MeshPhysicalMaterial({ color: lin('#d99a26'), roughness: 0.6, sheen: 1, sheenColor: lin('#ffd9a0'), sheenRoughness: 0.45 });
  const eyes = [makeEye(1, expression, lidMat, toon), makeEye(-1, expression, lidMat, toon)];
  head.add(...eyes, makeAntenna(1, true), makeAntenna(-1, false), makeMouth(expression), makeBlush(expression.blush), makeOcelli());
  clover.add(head);

  clover.traverse(o => o.layers.set(o.isMesh && o.material.transparent ? transparentLayer : layer));

  // Put each eye's catchlight where the eye mirrors `lightPos` to the camera (both in world space).
  const placeCatchlights = (camera, lightPos) => {
    clover.updateMatrixWorld(true);
    const cam = camera.getWorldPosition(V());
    for (const e of eyes) {
      const { ball, main, small, aim } = e.userData;
      const frame = e.matrixWorld.clone();                       // rotation + translation (+ the bee's uniform scale)
      const inv = frame.clone().invert(), c = cam.clone().applyMatrix4(inv), l = lightPos.clone().applyMatrix4(inv);
      const r = EYE.r; let p = V(0, 0, r.z), nrm = V(0, 0, 1);
      for (let i = 0; i < 12; i++) {
        nrm = c.clone().sub(p).normalize().add(l.clone().sub(p).normalize()).normalize();
        const d = Math.sqrt((r.x * nrm.x) ** 2 + (r.y * nrm.y) ** 2 + (r.z * nrm.z) ** 2);
        p = V((r.x * r.x * nrm.x) / d, (r.y * r.y * nrm.y) / d, (r.z * r.z * nrm.z) / d);
      }
      const unit = V(p.x / r.x, p.y / r.y, p.z / r.z).normalize();
      // keep it on the visible dome and under the lid
      unit.z = Math.max(unit.z, 0.5); unit.y = Math.min(unit.y, 0.62); unit.normalize();
      aim(main, unit);
      const toCam = V(c.x / r.x, c.y / r.y, c.z / r.z).normalize();
      aim(small, toCam.clone().multiplyScalar(1.75).sub(unit).normalize().lerp(toCam, 0.25));
      ball.updateMatrixWorld(true);
    }
  };
  const eyeWorld = side => { clover.updateMatrixWorld(true); const e = eyes[side > 0 ? 0 : 1]; return V(0, 0, EYE.r.z).applyMatrix4(e.matrixWorld); };
  clover.userData = { pose, expression, eyes, head, body, placeCatchlights, eyeWorld, headCenter: () => HEAD.c.clone().applyMatrix4(field.H).applyMatrix4(clover.matrixWorld) };
  return clover;
}
