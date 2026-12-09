// clover.glsl: Clover the honeybee as a signed distance field, with her materials, eyes and wings.
// Needs kit.glsl first. Pose and expression arrive as uniforms computed by clover.js (cloverUniforms).
// Bee space: thorax centre at the origin, thorax radius 1; +Z forward (her face), +Y up, +X her LEFT.

uniform mat3 uBeeRot;        // world -> bee rotation
uniform vec3 uBeePos;        // thorax centre in the world
uniform float uBeeScale;     // world units per bee unit
uniform mat3 uHeadRot;       // bee -> head rotation about the neck (head turn, nod, tilt)
uniform vec3 uLeg[24];       // hip, knee, ankle, toe for 6 legs: left front, mid, hind, right front, mid, hind
uniform vec3 uHindW[2];      // the flat (wide) axis of the left and right hind tibia
uniform vec3 uAnt[6];        // socket, elbow, tip of the left then the right antenna, in head space
uniform vec3 uCurl[3];       // left antenna's curl: loop centre and its two in-plane axes (length = loop radius), in head space
uniform vec4 uFace;          // x eye openness 0..1, y smile -1..1, z mouth open 0..1, w lid tilt
uniform vec4 uExtra;         // x pollen dust 0..1, y pollen pellet size 0..1, z blush 0..1, w fuzz amount 0..1
uniform vec3 uPollen[2];     // pellet centres on the hind tibiae
uniform vec4 uLook;          // x face lightening, y face sheen, z sheen scale, w subsurface scale
uniform vec3 uWingO[4];      // wing roots: left fore, left hind, right fore, right hind
uniform vec3 uWingU[4];      // span axes (unit, root to tip)
uniform vec3 uWingV[4];      // chord axes (unit, toward the leading edge)
uniform vec2 uWingS[4];      // length, chord

const vec3 B_NECK = vec3(0.0, 0.15, 0.75);
const vec3 B_HEADC = vec3(0.0, 0.35, 1.38);
const vec3 B_HEADR = vec3(1.05, 0.95, 0.82);
const vec3 B_EYEC = vec3(0.56, -0.08, 0.55);
const vec3 B_EYER = vec3(0.34, 0.46, 0.25);
const float B_EYEYAW = 0.49;
const vec3 B_MOUTHC = vec3(0.0, -0.50, 0.80);
const vec3 B_ABDC = vec3(0.0, -0.35, -2.30);
const vec3 B_ABDR = vec3(0.90, 0.85, 1.45);
const vec3 B_BOUNDC = vec3(0.0, -0.1, -0.3);   // everything but the wings is inside this sphere
const float B_BOUNDR = 4.4;

// part distances of the last beeSDF call, for the material lookup
float gThx, gHead, gAbd, gDark, gEye, gMouth, gPellet, gFuzz, gBody, gOcelli;
vec3 gH, gE, gA;

float beeFuzz(vec3 p) {
  vec3 q = p * 34.0; q.z *= 0.35;                 // stretched front to back, so it reads as short strands
  return 0.62 * vnoise3(q) + 0.38 * vnoise3(q * 2.3 + 7.1);
}

// the raised rear edge of an abdomen plate at x = 0, easing forward
float beePlate(float x) { return smoothstep(0.0, 0.05, x) * (1.0 - smoothstep(0.05, 0.55, x)); }

float beeSDF(vec3 p) {
  // thorax
  float dT = sdEllipsoid(p, vec3(1.0, 0.95, 1.0));

  // head group: head, lids, mouth, eyes, ocelli, antennae
  vec3 h = uHeadRot * (p - B_NECK) - (B_HEADC - B_NECK);
  float lh = length(h);
  float dHead = lh - 2.7, dEye = 1e5, dDark = 1e5, dMouth = 1e5, dOc = 1e5;
  vec3 e = vec3(0.0);
  GATE(lh < 3.1 + gSlack) {
    dHead = sdEllipsoid(h, B_HEADR);
    dHead = smin(dHead, sdEllipsoid(h - vec3(0.0, -0.42, 0.42), vec3(0.50, 0.36, 0.40)), 0.25);   // soft muzzle
    vec3 hm = vec3(abs(h.x), h.y, h.z);
    e = hm - B_EYEC; e.xz = rot2(B_EYEYAW) * e.xz;
    dEye = sdEllipsoid(e, B_EYER);
    float lidY = mix(-B_EYER.y * 1.15, B_EYER.y * 0.92, uFace.x) + uFace.w * e.x;
    float dLid = smax(sdEllipsoid(e, B_EYER + 0.045), lidY - e.y, 0.03);
    dHead = smin(dHead, dLid, 0.07);
    vec3 m = h - B_MOUTHC;
    m.y -= uFace.y * 2.4 * m.x * m.x;
    if (m.y > 0.0) m.y *= 2.2;
    dMouth = sdEllipsoid(m, vec3(0.20 + 0.03 * uFace.y, 0.028 + 0.12 * uFace.z, 0.24));
    dHead = smax(dHead, -dMouth, 0.03);
    // ocelli
    dOc = min(length(h - vec3(0.0, 0.745, 0.525)), length(hm - vec3(0.125, 0.835, 0.395))) - 0.060;
    dDark = dOc;
    // antennae
    float dAnt = min(smin(sdTaper(h, uAnt[0], uAnt[1], 0.060, 0.050), sdTaper(h, uAnt[1], uAnt[2], 0.050, 0.044), 0.03),
                     smin(sdTaper(h, uAnt[3], uAnt[4], 0.060, 0.050), sdTaper(h, uAnt[4], uAnt[5], 0.050, 0.044), 0.03));
    dAnt = min(dAnt, sdTorus(h - uCurl[0], normalize(cross(uCurl[1], uCurl[2])), length(uCurl[1]), 0.044));
    dAnt = min(dAnt, length(h - uAnt[5]) - 0.058);   // a rounded tip on the right antenna
    dDark = min(dDark, dAnt);
  }

  // waist and abdomen
  float dW = sdCapsule(p, vec3(0.0, -0.02, -0.80), vec3(0.0, -0.06, -1.08), 0.30);
  vec3 a = p - B_ABDC; a.yz = rot2(0.262) * a.yz;
  float la = length(a);
  float dA = la - 1.7;
  GATE(la < 2.1 + gSlack) {
    float s = a.z / B_ABDR.z;
    float w = 1.0 - 0.30 * sstep(0.15, 1.0, s) - 0.20 * sstep(-0.25, -1.0, s);
    dA = sdEllipsoid(vec3(a.xy / w, a.z), B_ABDR) * w;
    dA -= 0.028 * (beePlate(a.z - 0.34) + beePlate(a.z + 0.44) + beePlate(a.z + 1.14));   // each plate overlaps the next
  }

  // legs
  float dLeg = length(p - vec3(0.0, -1.8, 0.0)) - 2.6;
  GATE(dLeg < 0.35 + gSlack) {
    dLeg = 1e5;
    for (int i = uZero; i < 6; i++) {
      vec3 H = uLeg[4 * i], K = uLeg[4 * i + 1], A = uLeg[4 * i + 2], T = uLeg[4 * i + 3];
      float d1 = sdTaper(p, H, K, 0.100, 0.085);
      float d2;
      if (i == 2 || i == 5) {   // hind tibia: flattened and wider, the pollen basket
        vec3 wd = uHindW[i == 2 ? 0 : 1];
        vec3 pa = p - K, ba = A - K; float hh = sat(dot(pa, ba) / dot(ba, ba));
        vec3 q = pa - ba * hh; float qw = dot(q, wd); q -= wd * qw;
        float rw = mix(0.095, 0.185, sin(hh * PI));
        d2 = (length(vec2(qw / rw, length(q) / 0.08)) - 1.0) * 0.08;
      } else d2 = sdTaper(p, K, A, 0.085, 0.070);
      float d3 = sdTaper(p, A, T, 0.066, 0.052);
      dLeg = min(dLeg, smin(smin(d1, d2, 0.04), d3, 0.03));
    }
  }
  float dPel = uExtra.y > 0.0 ? min(length(p - uPollen[0]), length(p - uPollen[1])) - 0.21 * uExtra.y : 1e5;

  float d = smin(dT, dHead, 0.10);
  d = smin(d, dW, 0.12);
  d = smin(d, dA, 0.10);
  d = smin(d, dLeg, 0.07);
  d = smin(d, dDark, 0.035);
  float dk = min(min(dW, dLeg), dDark);

  // fuzz: fine strand-like displacement, strongest on the thorax and the back of the head
  float fz = 0.0;
  GATE(d < 0.25 && uExtra.w > 0.0) {
    float wT = sat(1.0 - (dT - d) * 7.0), wH = sat(1.0 - (dHead - d) * 7.0), wA = sat(1.0 - (dA - d) * 7.0);
    float back = sstep(0.45, -0.25, h.z) ;
    float amp = 0.045 * wT + (0.004 + 0.03 * back) * wH + 0.014 * wA;
    amp *= sat(1.0 - sat(1.0 - (dk - d) * 9.0));
    vec3 fp = wH > max(wT, wA) ? h + 3.7 : (wA > wT ? a + 9.1 : p);
    fz = beeFuzz(fp);
    d -= amp * fz * uExtra.w;
  }
  gBody = d;
  d = min(d, dEye);
  if (dPel < 1e4) { dPel -= 0.02 * vnoise3(p * 26.0); d = min(d, dPel); }

  gOcelli = dOc;
  gThx = dT; gHead = dHead; gAbd = dA; gDark = dk; gEye = dEye; gMouth = dMouth; gPellet = dPel; gFuzz = fz;
  gH = h; gE = e; gA = a;
  return d;
}

float beeWorld(vec3 p) { return beeSDF(uBeeRot * (p - uBeePos) / uBeeScale) * uBeeScale; }

// ---------- wings: four flat membranes, intersected analytically ----------
// uv.x runs root to tip, uv.y toward the leading edge. Returns the inside distance to the outline (< 0 outside),
// s = 0..1 along the span, k = -1..1 across the chord.
float wingOutline(vec2 uv, vec2 size, out float s, out float k) {
  s = uv.x / size.x; k = 0.0;
  if (s <= 0.0 || s >= 1.0) return -1.0;
  float hw = 0.5 * size.y * 1.58 * pow(s, 0.7) * sqrt(1.0 - s * s * s);
  float v0 = -0.22 * hw;
  k = (uv.y - v0) / max(hw, 1e-4);
  return (1.0 - abs(k)) * hw;
}
float wingVeins(float s, float k, float hw, float len, float hind) {
  float v = 0.0;
  float w = 0.009;
  float fade = sstep(0.90, 0.72, s);
  // long veins fan out from the root
  v = max(v, (1.0 - sstep(w * 1.6, w * 2.6, abs(k - 0.80) * hw)) * sstep(0.97, 0.80, s));
  v = max(v, (1.0 - smoothstep(w, w * 2.0, abs(k - (0.36 - 0.10 * s)) * hw)) * fade);
  v = max(v, (1.0 - smoothstep(w, w * 2.0, abs(k - (-0.12 + 0.16 * s * s)) * hw)) * fade);
  v = max(v, (1.0 - sstep(w, w * 2.0, abs(k - (-0.58 + 0.10 * s)) * hw)) * sstep(0.80, 0.62, s));
  // cross veins close the cells
  float x1 = abs(s - (0.36 + 0.05 * k)) * len, x2 = abs(s - (0.56 - 0.07 * k)) * len, x3 = abs(s - (0.74 + 0.05 * k)) * len;
  v = max(v, (1.0 - smoothstep(w, w * 2.0, x1)) * step(-0.58, k) * step(k, 0.36));
  v = max(v, (1.0 - smoothstep(w, w * 2.0, x2)) * step(-0.12, k) * step(k, 0.80) * (1.0 - hind));
  v = max(v, (1.0 - smoothstep(w, w * 2.0, x3)) * step(-0.55, k) * step(k, 0.30) * (1.0 - hind));
  return v;
}

// Composites the wings that lie in front of tHit over col (scene light, before tone mapping).
vec3 beeWings(vec3 col, vec3 roW, vec3 rdW, float tHit, Rig L) {
  vec3 ro = uBeeRot * (roW - uBeePos) / uBeeScale, rd = uBeeRot * rdW;
  float tMax = tHit / uBeeScale;
  // quick reject: all wings live inside this sphere
  vec2 tb = raySphere(ro, rd, vec3(0.0, 1.4, -0.9), 3.1);
  GATE(tb.x < tb.y && tb.x < tMax) {
  vec3 kd = uBeeRot * L.keyDir, rdir = uBeeRot * L.rimDir, fdir = uBeeRot * L.fillDir;
  float tw[4]; vec4 cw[4];
  for (int i = uZero; i < 4; i++) {
    tw[i] = 1e9; cw[i] = vec4(0.0);
    vec3 n = normalize(cross(uWingU[i], uWingV[i]));
    float dn = dot(rd, n);
    if (abs(dn) < 1e-4) continue;
    float t = dot(uWingO[i] - ro, n) / dn;
    if (t <= 0.0 || t >= tMax) continue;
    vec3 q = ro + rd * t - uWingO[i];
    vec2 uv = vec2(dot(q, uWingU[i]), dot(q, uWingV[i]));
    float s, k;
    float edge = wingOutline(uv, uWingS[i], s, k);
    if (edge <= 0.0) continue;
    float hw = edge / max(1.0 - abs(k), 1e-3);
    float vein = wingVeins(s, k, hw, uWingS[i].x, float(i & 1));
    float rimLine = 1.0 - smoothstep(0.010, 0.022, edge);
    vein = max(vein, rimLine * 0.9);
    if (dn > 0.0) n = -n;                     // face the viewer
    // a gentle camber so highlights slide across the membrane
    vec3 nb = normalize(n + 0.22 * (uWingU[i] * (s - 0.55) + uWingV[i] * k * 0.6));
    float ndv = sat(dot(nb, -rd));
    float fres = pow(1.0 - ndv, 3.0);
    // thin-film sheen: hue drifts with thickness (along the wing) and view angle
    float ph = 0.9 * s + 0.35 * k + 1.3 * ndv + 0.25 * vnoise2(uv * 3.0 + float(i) * 7.0);
    vec3 film = 0.5 + 0.5 * cos(TAU * (ph + vec3(0.0, 0.33, 0.67)));
    vec3 hk = normalize(kd - rd), hr = normalize(rdir - rd);
    float spK = pow(sat(dot(nb, hk)), 90.0), spR = pow(sat(abs(dot(nb, hr))), 40.0);
    // light scattered by the membrane: from the front, and through it from behind
    float front = sat(dot(nb, kd)), through = sat(-dot(nb, rdir)) + 0.6 * sat(-dot(nb, kd));
    vec3 scat = L.keyCol * front * 0.05 + L.rimCol * through * 0.045 + L.skyCol * 0.18 + L.fillCol * 0.05;
    vec3 c = scat * vec3(0.93, 0.96, 1.0);
    c += film * (0.10 + 0.40 * fres + 0.5 * spK) * (L.skyCol * 2.0 + L.keyCol * 0.25);
    c += L.keyCol * spK * 0.9 + L.rimCol * spR * 0.10;
    float alpha = 0.13 + 0.45 * fres;
    vec3 veinCol = srgb8(59.0, 42.0, 26.0) * (L.skyCol * 3.0 + L.keyCol * 0.5 * (front + through) + L.rimCol * through * 0.08);
    c = mix(c, veinCol, vein * 0.85);
    alpha = mix(alpha, 0.9, vein * 0.85);
    tw[i] = t; cw[i] = vec4(c, alpha);
  }
  // back to front: pick the farthest remaining wing each time
  for (int j = uZero; j < 4; j++) {
    int best = -1; float tf = -1.0;
    for (int i = 0; i < 4; i++) if (tw[i] < 1e8 && tw[i] > tf) { tf = tw[i]; best = i; }
    if (best < 0) break;
    vec4 w = cw[best];
    col = col * (1.0 - w.a) * mix(vec3(1.0), vec3(0.97, 0.98, 1.0), 0.5) + w.rgb;
    tw[best] = 1e9;
  }
  }
  return col;
}

// how much key light the wings let through to p (they cast a faint shadow)
float beeWingShadow(vec3 pW, vec3 dirW) {
  vec3 ro = uBeeRot * (pW - uBeePos) / uBeeScale, rd = uBeeRot * dirW;
  float vis = 1.0;
  for (int i = uZero; i < 4; i++) {
    vec3 n = cross(uWingU[i], uWingV[i]);
    float dn = dot(rd, n);
    if (abs(dn) < 1e-4) continue;
    float t = dot(uWingO[i] - ro, n) / dn;
    if (t <= 0.02) continue;
    vec3 q = ro + rd * t - uWingO[i];
    float s, k;
    float edge = wingOutline(vec2(dot(q, uWingU[i]), dot(q, uWingV[i])), uWingS[i], s, k);
    vis *= 1.0 - 0.22 * smoothstep(0.0, 0.08, edge);
  }
  return vis;
}

// ---------- eyes ----------
vec3 beeEye(vec3 pl, vec3 n, vec3 v, Rig L, float sha, float ao) {
  // n, v, L are in bee space here
  float side = gH.x < 0.0 ? -1.0 : 1.0;
  vec3 axis = vec3(side * sin(B_EYEYAW), 0.0, cos(B_EYEYAW)) * uHeadRot;   // eye's facing direction, bee space
  vec3 hv = normalize(L.keyDir + v);
  vec3 c1 = normalize(mix(axis, hv, 0.62));                         // where the main catchlight sits
  vec3 c2 = normalize(axis * 2.0 * dot(axis, c1) - c1 * 1.25 + axis * 0.25);   // the small one, opposite
  vec3 base = srgb8(42.0, 26.0, 18.0);
  float ndl = sat(0.25 + 0.75 * dot(n, L.keyDir));
  vec3 col = base * (L.keyCol * ndl * mix(0.35, 1.0, sha) + L.skyCol * 2.0 + L.fillCol * 0.6) * ao;
  // depth: a warm crescent along the rim opposite the catchlight, as if light pooled under a clear dome
  vec3 he = uHeadRot * hv; he.x *= side; he.xz = rot2(B_EYEYAW) * he.xz;        // key half-vector in this eye's frame
  vec2 eu = gE.xy / B_EYER.xy;
  float er = length(eu);
  float glow = smoothstep(0.30, 0.95, er) * smoothstep(-0.15, 0.95, dot(eu / max(er, 1e-3), -normalize(he.xy + vec2(1e-4))));
  col += srgb8(168.0, 86.0, 30.0) * glow * glow * (L.keyCol * 0.22 + L.skyCol) * (0.5 + 0.5 * sha);
  // clear coat: environment reflection with Fresnel
  float ndv = sat(dot(n, v));
  float F = 0.045 + 0.955 * pow(1.0 - ndv, 5.0);
  vec3 r = reflect(-v, n);
  vec3 rw = r * uBeeRot;   // back to world for the sky gradient
  vec3 env = mix(L.bounceCol * 1.5, L.skyCol * 4.0, smoothstep(-0.25, 0.45, rw.y));
  env += L.rimCol * pow(sat(dot(r, L.rimDir)), 24.0) * 0.5;
  col += env * F * (0.5 + 0.5 * ao);
  // catchlights
  float k1 = smoothstep(0.9790, 0.9860, dot(n, c1));
  float k2 = smoothstep(0.9945, 0.9975, dot(n, c2));
  col += vec3(1.0, 0.98, 0.94) * (k1 * 6.0 + k2 * 2.5);
  return col;
}

// ---------- body shading ----------
// p, n, v in world space; sha = key visibility; ao; thin = thinness toward the rim light
vec3 beeShade(vec3 p, vec3 n, vec3 v, Rig L, float sha, float ao, float thin) {
  vec3 pl = uBeeRot * (p - uBeePos) / uBeeScale;
  float d = beeSDF(pl);
  float m = min(min(gThx, gHead), min(gAbd, gDark));
  if (gEye <= gBody && gEye < gPellet) {
    Rig Ll = L;
    Ll.keyDir = uBeeRot * L.keyDir; Ll.fillDir = uBeeRot * L.fillDir; Ll.rimDir = uBeeRot * L.rimDir;
    return beeEye(pl, uBeeRot * n, uBeeRot * v, Ll, sha, ao);
  }
  const float K = 0.10;
  float wT = sat(1.0 - (gThx - m) / K), wH = sat(1.0 - (gHead - m) / K), wA = sat(1.0 - (gAbd - m) / K), wD = sat(1.0 - (gDark - m) / 0.05);
  wD *= wD; float ws = wT + wH + wA + wD; wT /= ws; wH /= ws; wA /= ws; wD /= ws;

  vec3 amber = srgb8(232.0, 169.0, 44.0), tawny = srgb8(154.0, 106.0, 53.0), dark = srgb8(59.0, 42.0, 26.0);
  float fz = gFuzz;
  // thorax: tawny fuzz, lighter at the tips
  vec3 cT = mix(tawny * 0.72, srgb8(214.0, 165.0, 96.0), smoothstep(0.25, 0.85, fz));
  // head: amber, the face a touch lighter, the back fuzzy and tawnier
  float back = sstep(0.45, -0.30, gH.z);
  vec3 cH = mix(amber, srgb8(246.0, 196.0, 84.0), smoothstep(0.1, 0.8, gH.z) * uLook.x);
  cH = mix(cH, mix(mix(tawny, amber, 0.35), srgb8(226.0, 176.0, 92.0), smoothstep(0.2, 0.8, fz)), back * back * 0.8);
  vec3 hm = vec3(abs(gH.x), gH.y, gH.z);
  float blush = exp(-dot(hm - vec3(0.60, -0.50, 0.52), hm - vec3(0.60, -0.50, 0.52)) / 0.045);
  cH = mix(cH, srgb8(240.0, 128.0, 80.0), blush * 0.45 * uExtra.z);
  float inMouth = sstep(0.02, -0.03, gMouth);
  cH = mix(cH, srgb8(120.0, 48.0, 22.0), inMouth);
  // abdomen: amber with three brown-black bands (the band nearest the waist is amber)
  float z = gA.z + 0.045 * (vnoise3(gA * vec3(11.0, 11.0, 30.0)) - 0.5);
  float band = sstep(0.80, 0.72, z) * sstep(0.34, 0.42, z)
             + sstep(0.02, -0.06, z) * sstep(-0.44, -0.36, z)
             + sstep(-0.74, -0.82, z) * sstep(-1.14, -1.06, z);
  vec3 cA = mix(mix(amber, srgb8(244.0, 190.0, 70.0), smoothstep(0.3, 0.9, fz) * 0.6), dark * 0.85, sat(band));
  cA = mix(cA, cA * vec3(1.0, 0.86, 0.72), sstep(-0.9, -1.45, gA.z) * 0.5);   // tail tip a little deeper

  Surf s;
  s.albedo = cT * wT + cH * wH + cA * wA + dark * wD;
  float fuzzy = wT + wH * (0.25 + 0.75 * back) + wA * (0.55 - 0.3 * sat(band));
  s.rough = mix(0.36, 0.75, fuzzy);
  s.spec = mix(0.05, 0.02, fuzzy);
  s.sheen = (0.75 * wT + wH * (uLook.y + 0.55 * back) + 0.40 * wA * (1.0 - 0.7 * sat(band)) + 0.04 * wD) * uExtra.w * uLook.z;
  s.sheenCol = mix(srgb8(255.0, 226.0, 160.0), s.albedo, 0.35);
  s.wrap = 0.30 + 0.15 * fuzzy;
  s.sss = (srgb8(255.0, 120.0, 30.0) * (wH + wA) * 0.85 + srgb8(230.0, 120.0, 50.0) * wT * 0.6 + dark * wD) * (1.0 - 0.8 * sat(band) * wA) * uLook.w;
  s.coat = 0.0;
  // ocelli: three dark glossy beads
  float oc = 1.0 - smoothstep(0.0, 0.03, gOcelli - gBody);
  s.albedo = mix(s.albedo, srgb8(42.0, 26.0, 18.0), oc);
  s.rough = mix(s.rough, 0.2, oc); s.spec = mix(s.spec, 0.08, oc); s.sheen *= 1.0 - oc; s.sss *= 1.0 - oc;
  if (inMouth > 0.5) { s.sheen = 0.0; s.rough = 0.5; s.sss *= 0.5; }

  // pollen pellets
  if (gPellet < m && gPellet < gEye) {
    s.albedo = srgb8(244.0, 140.0, 28.0) * (0.8 + 0.4 * vnoise3(pl * 26.0));
    s.rough = 0.8; s.spec = 0.02; s.sheen = 0.3; s.sheenCol = srgb8(255.0, 210.0, 120.0); s.wrap = 0.4; s.sss = srgb8(255.0, 120.0, 20.0) * 0.6;
  } else if (uExtra.x > 0.0) {
    // pollen dust: yellow specks caught in the fuzz, on top and in front
    float speck = smoothstep(0.72, 0.80, vnoise3(pl * 27.0 + 3.3)) * (wT + wH * back + 0.22 * wA) * smoothstep(-0.3, 0.5, dot(uBeeRot * n, vec3(0.0, 0.8, 0.4)));
    s.albedo = mix(s.albedo, srgb8(255.0, 214.0, 60.0), speck * uExtra.x);
  }
  return shadeClay(s, L, n, v, sha, ao, thin);
}
