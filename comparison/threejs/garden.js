// garden.js: procedural garden pieces for the clearing (SPEC.md picture 2), in bee units (1 unit is about 2.4 mm).
// Every builder takes a seeded `rand` and returns a THREE.Group or Mesh; nothing here reads the clock or a file.
//
//   makeNoise(seed)                         value noise and fbm for JS-side shaping
//   Batch                                   collect instances (matrix + colour), build one InstancedMesh
//   makeSky()                               gradient dome with soft seeded clouds
//   makeGrass({...})                        instanced blades over a camera wedge, denser near
//   makeAppleTrunk({...})                   gnarled trunk + low branch (one SDF mesh), blossom, buds, leaves
//   makeCloverPatch / makeLavender / makeMarigolds / makeHedge
//   makeBorage({...})                       the hero flower: blue star, white throat, dark anther cone, bristly stem
import * as THREE from 'three';
import { rng, lin, meshSDF, roundedPath, sweep, patchMaterial } from './kit.js';

const V = (x, y, z) => new THREE.Vector3(x, y, z);
const D = Math.PI / 180;
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const mix = (a, b, t) => a + (b - a) * t;

export function makeNoise(seed) {
  const h = (x, y, z) => { let n = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(z, 1440662683) ^ seed; n = Math.imul(n ^ (n >>> 13), 1274126177); return ((n ^ (n >>> 16)) >>> 0) / 4294967296; };
  const noise = (x, y, z) => {
    const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z), fx = x - xi, fy = y - yi, fz = z - zi;
    const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy), w = fz * fz * (3 - 2 * fz);
    const l = (a, b, t) => a + (b - a) * t;
    return l(l(l(h(xi, yi, zi), h(xi + 1, yi, zi), u), l(h(xi, yi + 1, zi), h(xi + 1, yi + 1, zi), u), v),
      l(l(h(xi, yi, zi + 1), h(xi + 1, yi, zi + 1), u), l(h(xi, yi + 1, zi + 1), h(xi + 1, yi + 1, zi + 1), u), v), w);
  };
  const fbm = (x, y, z, oct = 3) => { let s = 0, a = 0.5, f = 1; for (let i = 0; i < oct; i++) { s += a * noise(x * f, y * f, z * f); a *= 0.5; f *= 2.03; } return s / (1 - 0.5 ** oct); };
  return { noise, fbm };
}

export class Batch {
  constructor(geometry, material) { this.geometry = geometry; this.material = material; this.m = []; this.c = []; }
  add(matrix, color = null) { this.m.push(matrix.clone()); this.c.push(color); return this; }
  build(name, { layer = 0, castShadow = true, receiveShadow = true, renderOrder = 0 } = {}) {
    const mesh = new THREE.InstancedMesh(this.geometry, this.material, Math.max(1, this.m.length));
    mesh.count = this.m.length; mesh.name = name;
    const white = new THREE.Color(1, 1, 1);
    this.m.forEach((mm, i) => { mesh.setMatrixAt(i, mm); mesh.setColorAt(i, this.c[i] || white); });
    mesh.castShadow = castShadow; mesh.receiveShadow = receiveShadow; mesh.frustumCulled = false; mesh.layers.set(layer); mesh.renderOrder = renderOrder;
    return mesh;
  }
}

// A matrix that stands local +Y along `dir`, turned `roll` about it, scaled, at `p`.
const _x = V(), _z = V(), _q = new THREE.Quaternion();
export function stand(p, dir, roll = 0, sx = 1, sy = 1, sz = 1) {
  const y = dir.clone().normalize();
  _q.setFromUnitVectors(V(0, 1, 0), y).multiply(new THREE.Quaternion().setFromAxisAngle(V(0, 1, 0), roll));
  return new THREE.Matrix4().compose(p, _q, V(sx, sy, sz));
}

const foliage = ({ translucency = [0.75, 1.0, 0.35], ...opts } = {}) =>
  patchMaterial(new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.62, metalness: 0, ...opts }), { translucency });

// ---------------------------------------------------------------- sky

export function makeSky({ zenith = '#5f9fe6', mid = '#a9cdf2', horizon = '#f3ead8', seed = 5, layer = 0, radius = 9000 } = {}) {
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, depthTest: true, fog: false, toneMapped: false,     // drawn last: only where nothing else is
    uniforms: { zenith: { value: lin(zenith) }, mid: { value: lin(mid) }, horizon: { value: lin(horizon) }, seed: { value: seed } },
    vertexShader: 'varying vec3 vDir; void main(){ vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: /* glsl */`
      uniform vec3 zenith, mid, horizon; uniform float seed; varying vec3 vDir;
      float hash(vec2 p) { ivec2 i = ivec2(floor(p)); uint n = uint(i.x) * 1597334673u ^ uint(i.y) * 3812015801u ^ uint(seed) * 2798796415u; n = (n ^ (n >> 15u)) * 2246822519u; n = n ^ (n >> 13u); return float(n & 0xffffffu) / 16777215.0; }
      float noise(vec2 p) { vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f); float a = hash(p), b = hash(p + vec2(1.0, 0.0)), c = hash(p + vec2(0.0, 1.0)), d = hash(p + vec2(1.0, 1.0)); return mix(mix(a, b, f.x), mix(c, d, f.x), f.y); }
      float fbm(vec2 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 5; i++) { s += a * noise(p); p = p * 2.03 + 11.7; a *= 0.5; } return s; }
      void main() {
        vec3 d = normalize(vDir);
        float y = max(d.y, 0.0);
        vec3 c = mix(horizon, mid, smoothstep(0.0, 0.16, y));
        c = mix(c, zenith, smoothstep(0.1, 0.55, y));
        vec2 uv = d.xz / (d.y + 0.22) * 1.6;
        float cl = smoothstep(0.5, 0.78, fbm(uv + 3.0)) * smoothstep(0.03, 0.2, y);
        c = mix(c, vec3(1.0, 0.985, 0.96), cl * 0.55);
        gl_FragColor = vec4(c * 1.02, 1.0);
      }`,
  });
  const sky = new THREE.Mesh(new THREE.SphereGeometry(radius, 48, 24), mat);
  sky.name = 'sky'; sky.renderOrder = 1000; sky.frustumCulled = false; sky.layers.set(layer);
  return sky;
}

// ---------------------------------------------------------------- grass

function bladeGeometry(segs = 5) {
  const pos = [], col = [], idx = [], nor = [];
  for (let j = 0; j <= segs; j++) {
    const t = j / segs, w = 0.5 * (1 - t ** 1.7) + 0.015, z = 0.32 * t * t, y = t * (1 - 0.06 * t);
    for (const [sx, fold] of [[-1, 0], [0, 0.12], [1, 0]]) {
      pos.push(sx * w, y, z - fold * w * 2);
      const side = V(sx * 0.55, 0.62, 0.45 - 0.5 * t).normalize(); nor.push(side.x, side.y, side.z);
      const k = t ** 0.75, dark = sx === 0 ? 0.9 : 1;
      col.push(mix(0.3, 1.22, k) * dark, mix(0.38, 1.1, k) * dark, mix(0.42, 0.72, k) * dark);
    }
  }
  for (let j = 0; j < segs; j++) for (let k = 0; k < 2; k++) { const a = j * 3 + k, b = a + 3; idx.push(a, a + 1, b, a + 1, b + 1, b); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3)); g.setIndex(idx);
  return g;
}

const GREENS = ['#4f8a3a', '#5f9a3c', '#74a843', '#8db44c', '#3f7a35', '#a3b85a'];

// Blades over the part of the ground a camera at `eye` looking along -Z sees between two distances.
//   bands: [{near, far, count, width, height: [lo, hi]}]   keep: (x, z) => bool, to leave gaps
export function makeGrass({ rand, eye, spread = 1.06, bands, ground = () => 0, keep = null, layer = 0, name = 'grass' }) {
  const mat = foliage({ roughness: 0.6 });
  const group = new THREE.Group(); group.name = name;
  const palette = GREENS.map(lin);
  for (const [bi, band] of bands.entries()) {
    const batch = new Batch(bladeGeometry(band.segs ?? 5), mat), items = [];
    for (let i = 0; i < band.count; i++) {
      const d = Math.sqrt(mix(band.near ** 2, band.far ** 2, rand())), x = eye.x + (rand() - 0.5) * (spread * d + (band.margin ?? 30)), z = eye.z - d;
      const yaw = rand() * Math.PI * 2, lean = (rand() ** 1.5) * 0.42, h = mix(band.height[0], band.height[1], rand()), w = band.width * (0.7 + 0.6 * rand());
      const c = palette[Math.floor(rand() * palette.length)].clone().multiplyScalar(0.8 + 0.4 * rand());
      if (keep && !keep(x, z)) continue;
      const dir = V(Math.sin(yaw) * Math.sin(lean), Math.cos(lean), Math.cos(yaw) * Math.sin(lean));
      items.push([d, stand(V(x, ground(x, z), z), dir, rand() * Math.PI * 2, w, h, h * 0.9), c]);
    }
    // near blades first: the far ones behind them then fail the depth test before they are shaded
    items.sort((a, b) => a[0] - b[0]);
    for (const [, m, c] of items) batch.add(m, c);
    group.add(batch.build(`${name}-${bi}`, { layer: band.layer ?? layer, castShadow: band.castShadow ?? true, renderOrder: band.renderOrder ?? 0 }));
  }
  return group;
}

// ---------------------------------------------------------------- apple trunk

function petalGeometry(nu = 6, nv = 5) {
  // a cupped oval, root at the origin, tip at +Y; inside faces +Z
  const pos = [], col = [], idx = [];
  const white = [1.0, 0.97, 0.95], pink = [0.96, 0.52, 0.66];
  for (let i = 0; i <= nu; i++) for (let j = 0; j <= nv; j++) {
    const t = i / nu, s = (j / nv) * 2 - 1, w = 0.46 * Math.sin(Math.PI * t ** 0.75) ** 0.8 + 0.03;
    const x = s * w, y = t, z = 0.22 * t * t - 0.3 * (s * w) ** 2 * 2.2 + 0.05 * Math.sin(t * Math.PI);
    pos.push(x, y, z);
    const k = Math.min(1, 0.55 * Math.abs(s) ** 2 * t + 0.5 * t ** 3);
    col.push(mix(white[0], pink[0], k), mix(white[1], pink[1], k), mix(white[2], pink[2], k));
  }
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) { const a = i * (nv + 1) + j, b = a + nv + 1; idx.push(a, b, a + 1, a + 1, b, b + 1); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3)); g.setIndex(idx); g.computeVertexNormals();
  return g;
}

function leafGeometry(nu = 7, nv = 4, { base = [0.55, 0.75, 0.4], edge = [1.05, 1.1, 0.8], pointed = 1 } = {}) {
  const pos = [], col = [], idx = [];
  for (let i = 0; i <= nu; i++) for (let j = 0; j <= nv; j++) {
    const t = i / nu, s = (j / nv) * 2 - 1, w = 0.34 * Math.sin(Math.PI * t ** (0.6 + 0.25 * pointed)) ** (0.75) + 0.01;
    pos.push(s * w, t, 0.14 * Math.abs(s) * w * 2 + 0.12 * Math.sin(t * Math.PI) - 0.1 * t * t);
    const rib = 1 - 0.22 * Math.exp(-((s * 5) ** 2));
    col.push(mix(base[0], edge[0], t * 0.7 + 0.3 * Math.abs(s)) * rib, mix(base[1], edge[1], t * 0.7 + 0.3 * Math.abs(s)) * rib, mix(base[2], edge[2], t * 0.7 + 0.3 * Math.abs(s)) * rib);
  }
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) { const a = i * (nv + 1) + j, b = a + nv + 1; idx.push(a, b, a + 1, a + 1, b, b + 1); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3)); g.setIndex(idx); g.computeVertexNormals();
  return g;
}

const capsule = (px, py, pz, a, b, ra, rb) => {
  const bax = b.x - a.x, bay = b.y - a.y, baz = b.z - a.z, pax = px - a.x, pay = py - a.y, paz = pz - a.z;
  const h = Math.min(1, Math.max(0, (pax * bax + pay * bay + paz * baz) / (bax * bax + bay * bay + baz * baz)));
  return Math.hypot(pax - bax * h, pay - bay * h, paz - baz * h) - (ra + (rb - ra) * h);
};
const smin = (a, b, k) => { const h = Math.max(k - Math.abs(a - b), 0) / k; return Math.min(a, b) - h * h * k * 0.25; };

// The trunk stands at the group's origin (ground level) and leans toward -X; the low branch reaches toward +X, +Z.
// Returns a group; group.userData.clusters = blossom cluster centres (local), for composition checks.
export function makeAppleTrunk({ rand, seed = 77, layer = 0, cell = 2.3, blossomScale = 1 } = {}) {
  const { fbm, noise } = makeNoise(seed);
  const group = new THREE.Group(); group.name = 'apple-tree';
  const spine = [V(0, -12, 0), V(-6, 45, 0), V(-22, 105, 4), V(-44, 170, 6), V(-66, 250, 4)];
  const radii = [60, 50, 45, 43, 42];
  const roots = [0.3, 1.5, 2.6, 3.7, 4.9, 5.7].map((a, i) => ({ a: V(0, 30, 0), b: V(Math.cos(a) * (95 + 18 * rand()), -10, Math.sin(a) * (80 + 22 * rand())), ra: 26, rb: 9 + 3 * (i % 2) }));
  const branch = [V(-14, 61, 8), V(28, 62, 46), V(66, 55, 94), V(94, 46, 138), V(112, 40, 168)];
  const bRad = [13, 9.5, 7, 4.8, 3];
  const burls = [{ c: V(32, 58, 34), r: 20 }, { c: V(-48, 122, 26), r: 17 }, { c: V(18, 132, -10), r: 14 }];
  const base = (x, y, z) => {
    let d = 1e9;
    for (let i = 0; i < spine.length - 1; i++) d = smin(d, capsule(x, y, z, spine[i], spine[i + 1], radii[i], radii[i + 1]), 12);
    for (const r of roots) d = smin(d, capsule(x, y, z, r.a, r.b, r.ra, r.rb), 22);
    for (const b of burls) d = smin(d, Math.hypot(x - b.c.x, y - b.c.y, z - b.c.z) - b.r, 14);
    let db = 1e9;
    for (let i = 0; i < branch.length - 1; i++) db = smin(db, capsule(x, y, z, branch[i], branch[i + 1], bRad[i], bRad[i + 1]), 4);
    return [d, db];
  };
  const ridge = (x, y, z) => {
    // furrowed bark: ridges running up the trunk, twisted a little
    const tw = y * 0.004, xr = x * Math.cos(tw) - z * Math.sin(tw), zr = x * Math.sin(tw) + z * Math.cos(tw);
    const n = fbm(xr * 0.085, y * 0.016 + 3, zr * 0.085, 3);
    return 1 - Math.abs(n * 2 - 1) ** 0.8;      // 1 on a ridge, 0 in a furrow
  };
  const sdf = (x, y, z) => {
    const [d, db] = base(x, y, z);
    const m = smin(d, db, 9);
    if (m > 9 || m < -9) return m;
    const w = smooth(6, -4, d - db);            // 1 on the trunk, 0 on the branch
    const lump = (fbm(x * 0.022 + 9, y * 0.018, z * 0.022, 2) - 0.5) * 16 * w;
    return m - lump - (ridge(x, y, z) - 0.5) * (4.6 * w + 1.3 * (1 - w));
  };
  const geo = meshSDF(sdf, [[-150, -16, -112], [156, 262, 208]], cell);
  const pos = geo.attributes.position, nor = geo.attributes.normal, col = new Float32Array(pos.count * 3);
  const bark = lin('#7a6352'), deep = lin('#3a2c24'), warm = lin('#a08468'), moss = lin('#7f8f45'), lichen = lin('#b9c2a0');
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i), r = ridge(x, y, z);
    const c = deep.clone().lerp(bark, smooth(0.1, 0.6, r)).lerp(warm, smooth(0.65, 1, r) * 0.7);
    const m = smooth(0.52, 0.72, fbm(x * 0.03 + 20, y * 0.03, z * 0.03, 3)) * smooth(-0.3, 0.5, nor.getY(i) + 0.35 * nor.getX(i)) * smooth(190, 40, y);
    c.lerp(moss, m * 0.75);
    c.lerp(lichen, smooth(0.7, 0.8, noise(x * 0.12, y * 0.12, z * 0.12)) * 0.35 * smooth(0.3, 0.7, r));
    c.multiplyScalar(0.82 + 0.3 * noise(x * 0.3, y * 0.3, z * 0.3));
    c.multiplyScalar(mix(0.55, 1, smooth(-5, 45, y)));          // darker where it meets the ground
    col.set([c.r, c.g, c.b], i * 3);
  }
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const trunk = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.92, metalness: 0 }));
  trunk.name = 'trunk'; trunk.castShadow = true; trunk.receiveShadow = true;
  group.add(trunk);

  // spurs along the branch, each ending in a cluster of blossom, buds and young leaves
  const twigMat = new THREE.MeshStandardMaterial({ color: lin('#6b5140'), roughness: 0.9 });
  const petalMat = patchMaterial(new THREE.MeshPhysicalMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.55, sheen: 0.8, sheenColor: lin('#ffffff'), sheenRoughness: 0.5 }), { translucency: [0.4, 0.3, 0.33] });
  const petals = new Batch(petalGeometry(), petalMat);
  const centers = new Batch(new THREE.SphereGeometry(1, 10, 8), new THREE.MeshStandardMaterial({ roughness: 0.7 }));
  const buds = new Batch(new THREE.SphereGeometry(1, 12, 10), new THREE.MeshStandardMaterial({ roughness: 0.6 }));
  const leaves = new Batch(leafGeometry(), foliage({ roughness: 0.5 }));
  const clusters = [];
  const along = t => { const f = t * (branch.length - 1), i = Math.min(branch.length - 2, Math.floor(f)); return [branch[i].clone().lerp(branch[i + 1], f - i), mix(bRad[i], bRad[i + 1], f - i)]; };
  const flower = (c, axis, size) => {
    const roll0 = rand() * 6.28, side = V(1, 0, 0).applyQuaternion(new THREE.Quaternion().setFromUnitVectors(V(0, 1, 0), axis));
    for (let k = 0; k < 5; k++) {
      const a = roll0 + (k / 5) * Math.PI * 2, q = new THREE.Quaternion().setFromAxisAngle(axis, a);
      const out = side.clone().applyQuaternion(q), dir = axis.clone().multiplyScalar(0.42 + 0.2 * rand()).addScaledVector(out, 1).normalize();
      // the petal's inside (+Z) faces the flower's axis
      const zAxis = axis.clone().addScaledVector(dir, -axis.dot(dir)).normalize(), xAxis = new THREE.Vector3().crossVectors(dir, zAxis).normalize();
      const m = new THREE.Matrix4().makeBasis(xAxis, dir, zAxis).scale(V(size * 1.05, size, size)).setPosition(c.clone().addScaledVector(out, size * 0.12));
      petals.add(m, new THREE.Color(1, 1, 1).multiplyScalar(0.78 + 0.1 * rand()));
    }
    centers.add(new THREE.Matrix4().compose(c.clone().addScaledVector(axis, size * 0.1), new THREE.Quaternion(), V(size * 0.2, size * 0.2, size * 0.2)), lin('#e8cf5a'));
    for (let k = 0; k < 7; k++) {
      const a = rand() * 6.28, r = size * (0.12 + 0.14 * rand()), q = new THREE.Quaternion().setFromAxisAngle(axis, a);
      const p = c.clone().addScaledVector(side.clone().applyQuaternion(q), r).addScaledVector(axis, size * (0.3 + 0.12 * rand()));
      centers.add(new THREE.Matrix4().compose(p, new THREE.Quaternion(), V(size * 0.055, size * 0.055, size * 0.055)), lin('#f2b632'));
    }
  };
  const spurs = [[0.36, 0.6], [0.52, -0.45], [0.65, 0.8], [0.78, -0.35], [0.89, 0.55], [0.985, -0.1]];
  for (const [t, turn] of spurs) {
    const [p, r] = along(t), [p2] = along(Math.min(1, t + 0.04)), tangent = p2.clone().sub(p).normalize();
    const sideways = new THREE.Vector3().crossVectors(tangent, V(0, 1, 0)).normalize();
    const dir = V(0, 0.55, 0).addScaledVector(sideways, turn).addScaledVector(tangent, 0.3).add(V(0, 0, 0.3)).normalize();
    const len = 10 + 7 * rand(), start = p.clone().addScaledVector(dir, r * 0.5), end = start.clone().addScaledVector(dir, len).add(V(0, -2.5, 0));
    const twig = new THREE.Mesh(sweep(roundedPath([start, start.clone().lerp(end, 0.55).add(V(0, 2.2, 0)), end], 3, 1.2), u => 1.7 - 0.8 * u, { radial: 7 }), twigMat);
    twig.castShadow = true; twig.receiveShadow = true; group.add(twig);
    clusters.push(end.clone());
    const n = 4 + Math.floor(rand() * 3);
    for (let k = 0; k < n; k++) {
      const a = (k / n) * Math.PI * 2 + rand(), spread = k === 0 ? 0.15 : 0.95;
      const axis = dir.clone().multiplyScalar(0.55).add(V(Math.cos(a) * spread, 0.35 * Math.sin(a * 1.7), Math.sin(a) * spread + 0.45)).normalize();
      const size = (7.2 + 2 * rand()) * blossomScale, c = end.clone().addScaledVector(axis, 4.5 + 2.5 * rand());
      flower(c, axis, size);
    }
    for (let k = 0; k < 3; k++) {
      const a = rand() * 6.28, axis = dir.clone().add(V(Math.cos(a) * 0.9, 0.3, Math.sin(a) * 0.9)).normalize(), s = (2.1 + 1.1 * rand()) * blossomScale;
      buds.add(new THREE.Matrix4().compose(end.clone().addScaledVector(axis, 6.5 + 3 * rand()), new THREE.Quaternion().setFromUnitVectors(V(0, 1, 0), axis), V(s, s * 1.25, s)), lin(rand() < 0.5 ? '#e86a92' : '#f29ab4'));
    }
    for (let k = 0; k < 4; k++) {
      const a = rand() * 6.28, axis = dir.clone().multiplyScalar(0.2).add(V(Math.cos(a), 0.15 + 0.4 * rand(), Math.sin(a))).normalize(), s = 10 + 5 * rand();
      leaves.add(stand(end.clone().addScaledVector(dir, -2 - 3 * rand()), axis, rand() * 6.28, s, s, s), lin(rand() < 0.5 ? '#6fa53c' : '#86b548').multiplyScalar(0.85 + 0.3 * rand()));
    }
  }
  // a few leaves along the branch itself
  for (let k = 0; k < 9; k++) {
    const [p, r] = along(0.25 + 0.72 * rand()), a = rand() * 6.28, axis = V(Math.cos(a), 0.5 + 0.4 * rand(), Math.sin(a)).normalize(), s = 8 + 5 * rand();
    leaves.add(stand(p.clone().addScaledVector(axis, r * 0.8), axis, rand() * 6.28, s, s, s), lin('#6a9f3a').multiplyScalar(0.85 + 0.3 * rand()));
  }
  group.add(petals.build('blossom-petals'), centers.build('blossom-centres', { castShadow: false }), buds.build('blossom-buds'), leaves.build('apple-leaves'));
  group.traverse(o => o.layers.set(layer));
  group.userData.clusters = clusters;
  return group;
}

// ---------------------------------------------------------------- white clover, lavender, marigolds, hedge

function floretGeometry() {
  // a slim teardrop along +Y, white with a blush at the base
  const g = new THREE.LatheGeometry([[0.0, 0], [0.22, 0.1], [0.34, 0.45], [0.3, 0.8], [0.14, 0.97], [0.0, 1.0]].map(([x, y]) => new THREE.Vector2(x, y)), 7);
  const p = g.attributes.position, col = new Float32Array(p.count * 3);
  for (let i = 0; i < p.count; i++) { const t = p.getY(i); col.set([mix(0.62, 0.86, t), mix(0.62, 0.85, t ** 0.7), mix(0.42, 0.8, t ** 0.7)], i * 3); }
  g.setAttribute('color', new THREE.BufferAttribute(col, 3)); g.computeVertexNormals();
  return g;
}

function leafletGeometry() {
  // a clover leaflet: round, slightly heart-tipped, with the pale chevron
  const nu = 8, nv = 8, pos = [], col = [], idx = [];
  for (let i = 0; i <= nu; i++) for (let j = 0; j <= nv; j++) {
    const t = i / nu, s = (j / nv) * 2 - 1, w = 0.52 * Math.sin(Math.PI * t ** 0.62) ** 0.7 * (1 - 0.1 * smooth(0.8, 1, t) * (1 - Math.abs(s)));
    const x = s * w, y = t * (1 - 0.07 * (1 - Math.abs(s)) * smooth(0.85, 1, t));
    pos.push(x, y, 0.1 * Math.abs(x) + 0.05 * Math.sin(t * Math.PI));
    const chev = Math.exp(-(((t - (0.42 + 0.3 * Math.abs(s))) / 0.07) ** 2)) * 0.6;
    const g0 = [0.5, 0.78, 0.36], g1 = [1.0, 1.08, 0.72], k = 0.25 + 0.5 * t;
    col.push(mix(mix(g0[0], g1[0], k), 1.5, chev * 0.6), mix(mix(g0[1], g1[1], k), 1.45, chev * 0.6), mix(mix(g0[2], g1[2], k), 1.3, chev * 0.6));
  }
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) { const a = i * (nv + 1) + j, b = a + nv + 1; idx.push(a, b, a + 1, a + 1, b, b + 1); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3)); g.setIndex(idx); g.computeVertexNormals();
  return g;
}

// White clover: heads = [{p: Vector3 (top of the stem), r, simple}], leaves = [{p, r}] (p = where the three leaflets meet)
export function makeCloverPatch({ rand, heads = [], leaves = [], layer = 0, name = 'white-clover' }) {
  const group = new THREE.Group(); group.name = name;
  const florets = new Batch(floretGeometry(), patchMaterial(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.75 }), { translucency: [0.25, 0.25, 0.22] }));
  const stems = new Batch(new THREE.CylinderGeometry(0.75, 1, 1, 6, 1, true).translate(0, 0.5, 0), new THREE.MeshStandardMaterial({ roughness: 0.7 }));
  const simple = new Batch(new THREE.IcosahedronGeometry(1, 2), new THREE.MeshStandardMaterial({ roughness: 0.8 }));
  const leaflets = new Batch(leafletGeometry(), foliage({ roughness: 0.55 }));
  const stemCol = lin('#7aa04a');
  heads = [...heads].sort((a, b) => b.p.z - a.p.z); leaves = [...leaves].sort((a, b) => b.p.z - a.p.z);     // near first (the camera looks along -Z)
  for (const h of heads) {
    const lean = V((rand() - 0.5) * 0.3, 1, (rand() - 0.5) * 0.3).normalize(), len = h.p.y + 2, root = h.p.clone().addScaledVector(lean, -len);
    stems.add(stand(root, lean, 0, 0.5, len, 0.5), stemCol);
    if (h.simple) { simple.add(new THREE.Matrix4().compose(h.p.clone().add(V(0, h.r * 0.7, 0)), new THREE.Quaternion(), V(h.r, h.r * 0.95, h.r)), lin('#d8d6c8').multiplyScalar(0.85 + 0.2 * rand())); continue; }
    const c = h.p.clone().addScaledVector(lean, h.r * 0.75), n = 74;
    for (let k = 0; k < n; k++) {
      // spread over the ball; the lowest florets droop
      const y = 1 - (k + 0.5) / n * 1.72, rr = Math.sqrt(Math.max(0, 1 - y * y)), a = k * 2.39996 + rand() * 0.3;
      const dir = V(rr * Math.cos(a), y, rr * Math.sin(a)).applyQuaternion(new THREE.Quaternion().setFromUnitVectors(V(0, 1, 0), lean)).normalize();
      const s = h.r * (0.62 + 0.2 * rand()), tint = y < -0.35 ? lin('#d9bfa0') : new THREE.Color(1, 1, 1).lerp(lin('#f7c6d2'), 0.25 * rand());
      florets.add(stand(c.clone().addScaledVector(dir, h.r * 0.28), dir.clone().add(V(0, 0.12, 0)), rand() * 6.28, s * 0.75, s, s * 0.75), tint.multiplyScalar(0.92 + 0.14 * rand()));
    }
  }
  for (const l of leaves) {
    const lean = V((rand() - 0.5) * 0.5, 1, (rand() - 0.5) * 0.5).normalize(), len = Math.min(l.p.y + 1, 30), a0 = rand() * 6.28;
    stems.add(stand(l.p.clone().addScaledVector(lean, -len), lean, 0, 0.32, len, 0.32), stemCol);
    const tint = lin(GREENS[Math.floor(rand() * 4)]).multiplyScalar(0.85 + 0.3 * rand());
    for (let k = 0; k < 3; k++) {
      const a = a0 + (k / 3) * Math.PI * 2, out = V(Math.cos(a), 0.28 + 0.2 * rand(), Math.sin(a)).normalize();
      // leaflet lies flat: its length along `out`, its face up
      const zAxis = lean.clone().addScaledVector(out, -lean.dot(out)).normalize(), xAxis = new THREE.Vector3().crossVectors(out, zAxis).normalize();
      leaflets.add(new THREE.Matrix4().makeBasis(xAxis, out, zAxis).scale(V(l.r, l.r, l.r)).setPosition(l.p), tint);
    }
  }
  group.add(florets.build('clover-florets', { layer }), stems.build('clover-stems', { layer, castShadow: false }), simple.build('clover-far', { layer }), leaflets.build('clover-leaflets', { layer }));
  return group;
}

// Lavender: clumps = [{p: Vector3 (on the ground), stems, height, spread}]
export function makeLavender({ rand, clumps = [], layer = 0 }) {
  const group = new THREE.Group(); group.name = 'lavender';
  const florets = new Batch(new THREE.OctahedronGeometry(1, 1), patchMaterial(new THREE.MeshStandardMaterial({ roughness: 0.65 }), { translucency: [0.3, 0.22, 0.45] }));
  const stems = new Batch(new THREE.CylinderGeometry(0.7, 1, 1, 5, 1, true).translate(0, 0.5, 0), new THREE.MeshStandardMaterial({ roughness: 0.7 }));
  const leaves = new Batch(leafGeometry(5, 2, { base: [0.7, 0.85, 0.7], edge: [1.05, 1.1, 1.0], pointed: 0.2 }), foliage({ roughness: 0.6 }));
  const purples = ['#7b5cc4', '#8d6fd6', '#6a4fb3', '#a184e0'].map(lin), stemCol = lin('#8fa57a');
  for (const c of clumps) {
    for (let i = 0; i < c.stems; i++) {
      const a = rand() * 6.28, lean = (rand() ** 0.7) * (c.spread ?? 0.38), dir = V(Math.cos(a) * Math.sin(lean), Math.cos(lean), Math.sin(a) * Math.sin(lean));
      const h = c.height * (0.72 + 0.4 * rand()), root = c.p.clone().add(V(Math.cos(a) * 6 * rand(), 0, Math.sin(a) * 6 * rand()));
      stems.add(stand(root, dir, 0, 0.42, h, 0.42), stemCol.clone().multiplyScalar(0.85 + 0.3 * rand()));
      const spike = (c.spike ?? 17) * (0.75 + 0.5 * rand()), whorls = 7, top = root.clone().addScaledVector(dir, h);
      for (let w = 0; w < whorls; w++) {
        const t = w / (whorls - 1), centre = top.clone().addScaledVector(dir, -spike * (1 - t)), n = t > 0.85 ? 3 : 5, rad = 1.55 * (1 - 0.45 * t ** 2);
        for (let k = 0; k < n; k++) {
          const b = (k / n) * 6.28 + w * 0.9 + rand() * 0.4, out = V(Math.cos(b), 0, Math.sin(b)).applyQuaternion(new THREE.Quaternion().setFromUnitVectors(V(0, 1, 0), dir));
          const s = 1.15 * (0.8 + 0.4 * rand()) * (1 - 0.3 * t);
          florets.add(stand(centre.clone().addScaledVector(out, rad), out.clone().add(dir).normalize(), 0, s, s * 1.5, s), purples[Math.floor(rand() * purples.length)].clone().multiplyScalar(0.85 + 0.35 * rand()));
        }
      }
      for (let k = 0; k < 2; k++) {
        const t = 0.1 + 0.4 * rand(), b = rand() * 6.28, out = V(Math.cos(b), 0.9, Math.sin(b)).normalize(), s = 11 + 6 * rand();
        leaves.add(stand(root.clone().addScaledVector(dir, h * t), out, rand() * 6.28, s * 0.45, s, s * 0.45), lin('#9fb48c').multiplyScalar(0.8 + 0.3 * rand()));
      }
    }
  }
  group.add(florets.build('lavender-florets', { layer }), stems.build('lavender-stems', { layer, castShadow: false }), leaves.build('lavender-leaves', { layer }));
  return group;
}

// Marigolds: flowers = [{p: Vector3 (flower centre), r}]; each is rings of orange petals on a stem with a few leaves.
export function makeMarigolds({ rand, flowers = [], layer = 0, colors = ['#f08a24', '#f6a02c', '#e8741c'] }) {
  const group = new THREE.Group(); group.name = 'marigolds';
  const petals = new Batch(petalGeometry(5, 4), patchMaterial(new THREE.MeshStandardMaterial({ side: THREE.DoubleSide, roughness: 0.6 }), { translucency: [1.0, 0.6, 0.2] }));
  const stems = new Batch(new THREE.CylinderGeometry(0.8, 1, 1, 6, 1, true).translate(0, 0.5, 0), new THREE.MeshStandardMaterial({ roughness: 0.7 }));
  const leaves = new Batch(leafGeometry(6, 3), foliage({ roughness: 0.55 }));
  const cols = colors.map(lin);
  for (const f of flowers) {
    const axis = V((rand() - 0.5) * 0.5, 1, 0.25 + (rand() - 0.5) * 0.4).normalize(), side = V(1, 0, 0).applyQuaternion(new THREE.Quaternion().setFromUnitVectors(V(0, 1, 0), axis));
    const base = cols[Math.floor(rand() * cols.length)];
    for (let ring = 0; ring < 4; ring++) {
      const n = 13 - ring * 3, open = 1.25 - ring * 0.33, len = f.r * (1 - ring * 0.17);
      for (let k = 0; k < n; k++) {
        const a = (k / n) * 6.28 + ring * 0.5 + rand() * 0.2, out = side.clone().applyQuaternion(new THREE.Quaternion().setFromAxisAngle(axis, a));
        const dir = axis.clone().multiplyScalar(Math.cos(open)).addScaledVector(out, Math.sin(open)).normalize();
        const zAxis = axis.clone().addScaledVector(dir, -axis.dot(dir)).normalize(), xAxis = new THREE.Vector3().crossVectors(dir, zAxis).normalize();
        petals.add(new THREE.Matrix4().makeBasis(xAxis, dir, zAxis).scale(V(len * 1.1, len, len)).setPosition(f.p.clone().addScaledVector(axis, ring * f.r * 0.07)), base.clone().multiplyScalar(0.85 + 0.3 * rand() + ring * 0.05));
      }
    }
    const len = f.p.y + 2;
    stems.add(stand(f.p.clone().addScaledVector(axis, -len), axis, 0, f.r * 0.11, len, f.r * 0.11), lin('#5f8f3a'));
    for (let k = 0; k < 5; k++) {
      const a = rand() * 6.28, out = V(Math.cos(a), 0.5, Math.sin(a)).normalize(), s = f.r * (1.6 + rand());
      leaves.add(stand(f.p.clone().addScaledVector(axis, -len * (0.25 + 0.5 * rand())), out, rand() * 6.28, s * 0.6, s, s * 0.6), lin('#4f8a3a').multiplyScalar(0.8 + 0.35 * rand()));
    }
  }
  group.add(petals.build('marigold-petals', { layer }), stems.build('marigold-stems', { layer, castShadow: false }), leaves.build('marigold-leaves', { layer }));
  return group;
}

// Soft far foliage: lumpy masses with a little blossom colour. blobs = [{p, r, squash, color}]
export function makeHedge({ rand, seed = 31, blobs = [], layer = 0 }) {
  const { fbm } = makeNoise(seed);
  const group = new THREE.Group(); group.name = 'hedge';
  const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.9 });
  for (const b of blobs) {
    const g = new THREE.IcosahedronGeometry(1, 5), p = g.attributes.position, col = new Float32Array(p.count * 3), v = V();
    const base = lin(b.color ?? '#4f8a3a'), light = lin(b.light ?? '#9cc25a'), accent = b.accent ? lin(b.accent) : null, o = rand() * 100;
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      const n = fbm(v.x * 1.6 + o, v.y * 1.6, v.z * 1.6, 4), n2 = fbm(v.x * 5 + o, v.y * 5 + 7, v.z * 5, 3);
      const s = 1 + 0.34 * (n - 0.5) * 2 + 0.1 * (n2 - 0.5) * 2;
      p.setXYZ(i, v.x * s, v.y * s * (b.squash ?? 0.7), v.z * s);
      const c = base.clone().lerp(light, smooth(0.35, 0.75, n) * (0.4 + 0.6 * Math.max(0, v.y)));
      if (accent) c.lerp(accent, smooth(0.6, 0.72, n2) * 0.8);
      c.multiplyScalar(0.75 + 0.3 * n2);
      col.set([c.r, c.g, c.b], i * 3);
    }
    g.setAttribute('color', new THREE.BufferAttribute(col, 3)); g.computeVertexNormals();
    const m = new THREE.Mesh(g, mat); m.position.copy(b.p); m.scale.setScalar(b.r); m.castShadow = true; m.receiveShadow = true; m.layers.set(layer); m.name = 'hedge-blob';
    group.add(m);
  }
  return group;
}

// ---------------------------------------------------------------- borage, the hero flower

function boragePetal() {
  // pointed oval, root at the origin, tip at +Y, face +Z; blue with a pale base and a darker midrib
  const nu = 14, nv = 8, pos = [], col = [], idx = [];
  const blue = lin('#3f63dc'), deep = lin('#2c44b8'), pale = lin('#f3ecff'), pinkish = lin('#8f7ae8');
  for (let i = 0; i <= nu; i++) for (let j = 0; j <= nv; j++) {
    const t = i / nu, s = (j / nv) * 2 - 1, w = 0.3 * Math.sin(Math.PI * t ** 0.72) ** 0.85 * (1 - 0.25 * t) + 0.012 * (1 - t);
    const x = s * w, z = -0.16 * Math.abs(s) * w * 3 + 0.1 * Math.sin(t * Math.PI * 0.9) - 0.16 * t ** 3;      // folded along the midrib, tip curling back
    pos.push(x, t, z);
    const c = blue.clone().lerp(pinkish, 0.35 * smooth(0.25, 0.0, t)).lerp(pale, smooth(0.2, 0.02, t)).lerp(deep, 0.5 * Math.exp(-((s * 4.5) ** 2)) * smooth(0.1, 0.4, t));
    c.multiplyScalar(0.9 + 0.2 * Math.abs(s));
    col.push(c.r, c.g, c.b);
  }
  for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) { const a = i * (nv + 1) + j, b = a + nv + 1; idx.push(a, b, a + 1, a + 1, b, b + 1); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3)); g.setIndex(idx); g.computeVertexNormals();
  return g;
}

function bristles(batch, path, radiusAt, count, rand, len = 0.55, color = new THREE.Color(1, 1, 1)) {
  for (let i = 0; i < count; i++) {
    const f = rand() * (path.length - 2), k = Math.floor(f), p = path[k].clone().lerp(path[k + 1], f - k), tan = path[k + 1].clone().sub(path[k]).normalize();
    const any = Math.abs(tan.y) < 0.9 ? V(0, 1, 0) : V(1, 0, 0), a = new THREE.Vector3().crossVectors(tan, any).normalize(), b = new THREE.Vector3().crossVectors(tan, a);
    const ang = rand() * 6.28, out = a.multiplyScalar(Math.cos(ang)).addScaledVector(b, Math.sin(ang)), r = radiusAt(k / (path.length - 1));
    const s = len * (0.6 + 0.8 * rand());
    batch.add(stand(p.addScaledVector(out, r * 0.9), out.clone().addScaledVector(tan, 0.25 + 0.3 * rand()), 0, s, s, s), color);
  }
}

// One open borage flower on a bristly stem with buds. `center` is the flower's centre, `facing` the way it looks,
// `root` where the stem meets the ground. Petal length `size` (the star is about 2.1 x size across).
export function makeBorage({ rand, center, facing, root, size = 3, layer = 0, budsAt = [[0.86, 1.3, 1.1, 0.5], [0.8, -1.2, 1.5, 0.42], [0.72, 2.6, 0.7, 0.36]] }) {
  const group = new THREE.Group(); group.name = 'borage';
  const axis = facing.clone().normalize(), q0 = new THREE.Quaternion().setFromUnitVectors(V(0, 1, 0), axis), side = V(1, 0, 0).applyQuaternion(q0);
  const petalMat = patchMaterial(new THREE.MeshPhysicalMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.5, sheen: 1, sheenColor: lin('#b9c8ff'), sheenRoughness: 0.4 }), { translucency: [0.55, 0.6, 1.0] });
  const green = foliage({ roughness: 0.6 });
  const stemMat = new THREE.MeshStandardMaterial({ color: lin('#7c9a4c'), roughness: 0.6 });
  const hairGeo = new THREE.ConeGeometry(0.045, 1, 4, 1, true).translate(0, 0.5, 0);
  const hairs = new Batch(hairGeo, patchMaterial(new THREE.MeshStandardMaterial({ color: lin('#dfe6d2'), roughness: 0.6 }), { translucency: [0.35, 0.35, 0.3] }));
  const flower = (c, ax, sz, open, parent) => {
    const q = new THREE.Quaternion().setFromUnitVectors(V(0, 1, 0), ax), sd = V(1, 0, 0).applyQuaternion(q), roll = rand() * 6.28;
    const petalGeo = boragePetal(), sepalGeo = leafGeometry(8, 3, { base: [0.5, 0.7, 0.4], edge: [0.9, 1.05, 0.7], pointed: 0.1 });
    for (let k = 0; k < 5; k++) {
      const a = roll + (k / 5) * 6.28, out = sd.clone().applyQuaternion(new THREE.Quaternion().setFromAxisAngle(ax, a));
      const dir = ax.clone().multiplyScalar(Math.cos(open)).addScaledVector(out, Math.sin(open)).normalize();
      const zAxis = ax.clone().addScaledVector(dir, -ax.dot(dir)).normalize(), xAxis = new THREE.Vector3().crossVectors(dir, zAxis).normalize();
      const petal = new THREE.Mesh(petalGeo, petalMat);
      petal.applyMatrix4(new THREE.Matrix4().makeBasis(xAxis, dir, zAxis).scale(V(sz * 1.32, sz, sz)).setPosition(c.clone().addScaledVector(out, sz * 0.1)));
      petal.castShadow = true; petal.receiveShadow = true; petal.name = 'borage-petal'; parent.add(petal);
      // a narrow bristly sepal shows between each pair of petals
      const a2 = a + 0.628, out2 = sd.clone().applyQuaternion(new THREE.Quaternion().setFromAxisAngle(ax, a2));
      const sdir = ax.clone().multiplyScalar(Math.cos(open + 0.22)).addScaledVector(out2, Math.sin(open + 0.22)).normalize();
      const sz2 = ax.clone().addScaledVector(sdir, -ax.dot(sdir)).normalize(), sx2 = new THREE.Vector3().crossVectors(sdir, sz2).normalize();
      const sepal = new THREE.Mesh(sepalGeo, green);
      const sm = new THREE.Matrix4().makeBasis(sx2, sdir, sz2).scale(V(sz * 0.42, sz * 0.92, sz * 0.5)).setPosition(c.clone().addScaledVector(ax, -sz * 0.06));
      sepal.applyMatrix4(sm); sepal.castShadow = true; sepal.receiveShadow = true; parent.add(sepal);
      sepal.material = green; sepal.geometry = sepalGeo;
      const tint = lin('#6f9446');
      const cols = sepalGeo.attributes.color; if (!sepalGeo.userData.tinted) { for (let i = 0; i < cols.count; i++) cols.setXYZ(i, cols.getX(i) * tint.r * 2.6, cols.getY(i) * tint.g * 2.2, cols.getZ(i) * tint.b * 2.6); sepalGeo.userData.tinted = true; }
      const sp = [c.clone().addScaledVector(ax, -sz * 0.06), c.clone().addScaledVector(ax, -sz * 0.06).addScaledVector(sdir, sz * 0.5), c.clone().addScaledVector(ax, -sz * 0.06).addScaledVector(sdir, sz * 0.92)];
      // the white scale at the throat
      const scale = new THREE.Mesh(new THREE.SphereGeometry(1, 12, 10), new THREE.MeshStandardMaterial({ color: lin('#fbf8ff'), roughness: 0.5 }));
      scale.position.copy(c).addScaledVector(out, sz * 0.2).addScaledVector(ax, sz * 0.1); scale.scale.set(sz * 0.085, sz * 0.085, sz * 0.085); scale.castShadow = true; scale.receiveShadow = true; parent.add(scale);
    }
    // the dark cone of anthers
    const cone = new THREE.Mesh(new THREE.LatheGeometry([[0.0, 0.46], [0.03, 0.44], [0.09, 0.3], [0.14, 0.12], [0.15, 0.02], [0.12, -0.02]].map(([x, y]) => new THREE.Vector2(x, y)), 20),
      patchMaterial(new THREE.MeshPhysicalMaterial({ color: lin('#2b1c3e'), roughness: 0.4, clearcoat: 0.6, clearcoatRoughness: 0.3, sheen: 0.5, sheenColor: lin('#8a6ac8') }), { specClamp: 3 }));
    cone.quaternion.copy(q); cone.position.copy(c).addScaledVector(ax, sz * 0.06); cone.scale.setScalar(sz); cone.castShadow = true; cone.receiveShadow = true; cone.name = 'borage-anthers';
    parent.add(cone);
  };
  // main stem: from the ground up behind the flower, arching over into its back
  const back = center.clone().addScaledVector(axis, -size * 0.12);
  const neck = back.clone().addScaledVector(axis, -size * 1.5).add(V(0, size * 0.5, 0));
  const mid = root.clone().lerp(neck, 0.6).add(V(size * 0.5, 0, -size * 0.3));
  const path = roundedPath([root, mid, neck, back], size * 1.2, size * 0.12);
  const stemR = u => size * (0.2 - 0.075 * u);
  const stem = new THREE.Mesh(sweep(path, stemR, { radial: 10 }), stemMat);
  stem.castShadow = true; stem.receiveShadow = true; stem.name = 'borage-stem'; group.add(stem);
  bristles(hairs, path.slice(Math.floor(path.length * 0.35)), u => stemR(0.35 + 0.65 * u), 900, rand, size * 0.13);
  flower(center, axis, size, 1.22, group);
  // drooping buds on side stalks
  const budMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6 });
  for (const [t, turn, drop, s] of budsAt) {
    const k = Math.floor(t * (path.length - 1)), p0 = path[k], out = side.clone().applyQuaternion(new THREE.Quaternion().setFromAxisAngle(axis, turn));
    const p1 = p0.clone().addScaledVector(out, size * 0.75).add(V(0, size * 0.3, 0)), p2 = p1.clone().addScaledVector(out, size * 0.35).add(V(0, -size * 0.45 * drop, 0));
    const sp = roundedPath([p0, p1, p2], size * 0.3, size * 0.06);
    const stalk = new THREE.Mesh(sweep(sp, size * 0.055, { radial: 7 }), stemMat); stalk.castShadow = true; stalk.receiveShadow = true; group.add(stalk);
    bristles(hairs, sp, () => size * 0.055, 110, rand, size * 0.11);
    const g = new THREE.LatheGeometry([[0, 1.0], [0.16, 0.9], [0.36, 0.55], [0.4, 0.3], [0.3, 0.08], [0.1, 0]].map(([x, y]) => new THREE.Vector2(x, y)), 14), gp = g.attributes.position, col = new Float32Array(gp.count * 3);
    const tipC = lin('#c58ad6'), baseC = lin('#7c9a4c');
    for (let i = 0; i < gp.count; i++) { const c = baseC.clone().lerp(tipC, smooth(0.45, 0.85, gp.getY(i))); col.set([c.r, c.g, c.b], i * 3); }
    g.setAttribute('color', new THREE.BufferAttribute(col, 3)); g.computeVertexNormals();
    const bud = new THREE.Mesh(g, budMat), down = p2.clone().sub(p1).normalize();
    bud.quaternion.setFromUnitVectors(V(0, 1, 0), down); bud.position.copy(p2).addScaledVector(down, -size * s * 0.1); bud.scale.setScalar(size * s * 1.6); bud.castShadow = true; bud.receiveShadow = true; bud.name = 'borage-bud';
    group.add(bud);
    bristles(hairs, [p2, p2.clone().addScaledVector(down, size * s * 0.8), p2.clone().addScaledVector(down, size * s * 1.5)], u => size * s * 0.55 * Math.sin(Math.PI * (0.15 + 0.7 * u)), 160, rand, size * 0.1);
  }
  group.add(hairs.build('borage-bristles', { castShadow: false }));
  group.traverse(o => o.layers.set(layer));
  return group;
}
