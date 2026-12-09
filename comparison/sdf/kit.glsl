// kit.glsl: shared SDF kit (maths, hashes and noise with fixed constants, primitives, smooth blends, the marcher,
// soft shadows, ambient occlusion, a three-light clay shading model, tone mapping). No time input anywhere.
// A shot shader includes this file, then defines `float map(vec3 p)`.

#define PI 3.14159265
#define TAU 6.28318531
#define sat(x) clamp(x, 0.0, 1.0)

// ---------- colour ----------
vec3 srgb8(float r, float g, float b) {          // sRGB 0..255 to linear
  vec3 c = vec3(r, g, b) / 255.0;
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c));
}
float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
// Tone curve: linear up to TM_A, then a tanh shoulder that reaches 1. Mid-tones keep their hue and saturation
// (albedo times light lands where it was painted); only highlights roll off. Invertible, so a backdrop given in
// display colours can be composited in scene light.
const float TM_A = 0.55;
vec3 tonemap(vec3 c) { c = max(c, 0.0); return mix(c, TM_A + (1.0 - TM_A) * tanh((c - TM_A) / (1.0 - TM_A)), step(TM_A, c)); }
vec3 tonemapInv(vec3 y) {
  y = clamp(y, 0.0, 0.9995);
  return mix(y, TM_A + (1.0 - TM_A) * atanh(max(y - TM_A, 0.0) / (1.0 - TM_A)), step(TM_A, y));
}

// ---------- hashes (no sin; fixed constants) ----------
float hash11(float p) { p = fract(p * .1031); p *= p + 33.33; p *= p + p; return fract(p); }
float hash12(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * .1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float hash13(vec3 p3) { p3 = fract(p3 * .1031); p3 += dot(p3, p3.zyx + 31.32); return fract((p3.x + p3.y) * p3.z); }
vec2 hash22(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973)); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.xx + p3.yz) * p3.zy); }
vec3 hash32(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973)); p3 += dot(p3, p3.yxz + 33.33); return fract((p3.xxy + p3.yzz) * p3.zyx); }
vec3 hash33(vec3 p3) { p3 = fract(p3 * vec3(.1031, .1030, .0973)); p3 += dot(p3, p3.yxz + 33.33); return fract((p3.xxy + p3.yxx) * p3.zyx); }

// ---------- value noise ----------
float vnoise2(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash12(i), hash12(i + vec2(1, 0)), f.x), mix(hash12(i + vec2(0, 1)), hash12(i + vec2(1, 1)), f.x), f.y);
}
float vnoise3(vec3 p) {
  vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash13(i), hash13(i + vec3(1, 0, 0)), f.x), mix(hash13(i + vec3(0, 1, 0)), hash13(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(hash13(i + vec3(0, 0, 1)), hash13(i + vec3(1, 0, 1)), f.x), mix(hash13(i + vec3(0, 1, 1)), hash13(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
float fbm2(vec2 p) { return 0.5 * vnoise2(p) + 0.25 * vnoise2(p * 2.03 + 11.7) + 0.125 * vnoise2(p * 4.01 + 23.1) + 0.0625 * vnoise2(p * 8.05 + 5.3); }
float fbm3(vec3 p) { return 0.533 * vnoise3(p) + 0.267 * vnoise3(p * 2.03 + 11.7) + 0.133 * vnoise3(p * 4.01 + 23.1) + 0.067 * vnoise3(p * 8.05 + 5.3); }

// ---------- transforms ----------
mat2 rot2(float a) { float c = cos(a), s = sin(a); return mat2(c, s, -s, c); }   // rotates a vector by +a (counter-clockwise)

// smoothstep that is defined for either edge order (GLSL leaves edge0 > edge1 undefined)
float sstep(float a, float b, float x) { float t = clamp((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }

// ---------- smooth blends ----------
float smin(float a, float b, float k) { float h = max(k - abs(a - b), 0.0) / k; return min(a, b) - h * h * h * k * (1.0 / 6.0); }
float smax(float a, float b, float k) { return -smin(-a, -b, k); }
// weight of b in the blend made by smin(a, b, k): 0 where a wins, 1 where b wins, soft between
float sblend(float a, float b, float k) { return sat(0.5 + 0.5 * (a - b) / k); }

// ---------- primitives ----------
float sdSphere(vec3 p, float r) { return length(p) - r; }
float sdEllipsoid(vec3 p, vec3 r) { float k0 = length(p / r), k1 = length(p / (r * r)); return k0 * (k0 - 1.0) / max(k1, 1e-6); }
float sdCapsule(vec3 p, vec3 a, vec3 b, float r) { vec3 pa = p - a, ba = b - a; float h = sat(dot(pa, ba) / dot(ba, ba)); return length(pa - ba * h) - r; }
float sdTaper(vec3 p, vec3 a, vec3 b, float ra, float rb) { vec3 pa = p - a, ba = b - a; float h = sat(dot(pa, ba) / dot(ba, ba)); return length(pa - ba * h) - mix(ra, rb, h); }
float sdTorus(vec3 p, vec3 axis, float R, float r) { float y = dot(p, axis); float x = length(p - axis * y) - R; return length(vec2(x, y)) - r; }
float sdRoundBox(vec3 p, vec3 b, float r) { vec3 q = abs(p) - b + r; return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r; }

// ---------- rays ----------
vec2 raySphere(vec3 ro, vec3 rd, vec3 c, float r) {   // (near, far); near > far when missed
  vec3 oc = ro - c; float b = dot(oc, rd), h = b * b - dot(oc, oc) + r * r;
  if (h < 0.0) return vec2(1e9, -1e9);
  h = sqrt(h); return vec2(-b - h, -b + h);
}

// ---------- marching (map is defined by the shot) ----------
float map(vec3 p);
uniform int uZero;   // always 0: loop bounds start here so the compiler keeps one copy of map per loop
// GATE(cond) { ... } runs the block only when cond holds. On a SIMD software rasterizer an `if` body can be
// executed for every pixel group and merely masked; a loop of zero or one turns is really skipped when no pixel
// of the group needs it. Bounding volumes use it. Do not `continue` or `break` an outer loop from inside.
#define GATE(c) for (int g_ = uZero; g_ < int(c); g_++)
// A bounding volume answers "at least this far" when the point is outside it. That is right for hitting things,
// but shadows with penumbra, occlusion and thickness read the distance itself, and a bound would show up there as
// a ghost of the volume. Those probes set gSlack to the largest distance they care about; every gate adds it to
// its threshold, so any bound that is still returned is too far away to matter.
float gSlack = 0.0;

float march(vec3 ro, vec3 rd, float tmin, float tmax, float pixelAngle, int maxSteps, float relax) {
  float t = tmin;
  for (int i = uZero; i < maxSteps; i++) {
    float d = map(ro + rd * t);
    if (d < pixelAngle * t) return t;
    t += d * relax;
    if (t > tmax) break;
  }
  return -1.0;
}
vec3 calcNormal(vec3 p, float e) {
  vec3 n = vec3(0.0);
  for (int i = uZero; i < 4; i++) {
    vec3 s = 0.5773 * (2.0 * vec3(float(((i + 3) >> 1) & 1), float((i >> 1) & 1), float(i & 1)) - 1.0);
    n += s * map(p + e * s);
  }
  return normalize(n);
}
float softShadow(vec3 ro, vec3 rd, float tmin, float tmax, float k, int maxSteps) {
  float res = 1.0, t = tmin, ph = 1e9;
  gSlack = tmax / k;
  for (int i = uZero; i < maxSteps; i++) {
    float h = map(ro + rd * t);
    if (h < 0.0005) { res = 0.0; break; }
    float y = h * h / (2.0 * ph), d = sqrt(max(h * h - y * y, 0.0));
    res = min(res, k * d / max(t - y, 1e-4));
    ph = h;
    t += clamp(h, 0.004 * tmax + 0.02 * t, 0.12 * tmax);
    if (t > tmax) break;
  }
  gSlack = 0.0;
  res = sat(res);
  return res * res * (3.0 - 2.0 * res);
}
float calcAO(vec3 p, vec3 n, float scale) {
  float occ = 0.0, w = 1.0;
  gSlack = scale;
  for (int i = uZero; i < 5; i++) {
    float h = scale * (0.04 + 0.21 * float(i));
    occ += (h - map(p + n * h)) * w;
    w *= 0.72;
  }
  gSlack = 0.0;
  return sat(1.0 - 1.6 * occ / scale);
}
// thickness along a direction: 0 thick .. 1 thin; used for the subsurface glow of backlit parts
float thinness(vec3 p, vec3 dir, float reach) {
  float s = 0.0;
  gSlack = reach;
  for (int i = uZero; i < 3; i++) {
    float h = reach * (0.33 + 0.33 * float(i));
    s += sat(1.0 + map(p + dir * h) / h);
  }
  gSlack = 0.0;
  return s / 3.0;
}

// ---------- shading ----------
struct Surf {
  vec3 albedo;
  float rough;     // 0 mirror .. 1 matte
  float spec;      // specular strength at normal incidence
  float sheen;     // fuzz: grazing-angle brightening
  vec3 sheenCol;
  float wrap;      // diffuse wrap, 0 hard .. 0.6 very soft
  vec3 sss;        // colour of light that bleeds through the terminator and thin parts
  float coat;      // clear coat 0..1 (eyes)
};
struct Rig {
  vec3 keyDir, keyCol;
  vec3 fillDir, fillCol;
  vec3 rimDir, rimCol;
  vec3 skyCol, bounceCol;
  vec3 shadowTint;   // what a key shadow leaves behind (a cool tint, not black)
};
float ggx(float ndh, float a) { float a2 = a * a, d = ndh * ndh * (a2 - 1.0) + 1.0; return a2 / (PI * d * d); }

// Clay-like three-light model: wrapped key with a tinted shadow, cool fill, hemisphere ambient, a back rim that
// catches fuzz, a specular lobe, and warm bleed through the terminator and thin parts.
vec3 shadeClay(Surf s, Rig L, vec3 n, vec3 v, float sha, float ao, float thin) {
  float ndv = sat(dot(n, v));
  float ndl = dot(n, L.keyDir);
  float dif = sat((ndl + s.wrap) / (1.0 + s.wrap));
  vec3 shaCol = mix(L.shadowTint, vec3(1.0), sha);
  vec3 col = s.albedo * L.keyCol * dif * shaCol;
  // terminator bleed: where the wrapped light exceeds plain Lambert, tint toward the subsurface colour
  float bleed = sat((ndl + 0.75) / 1.75) - sat(ndl);
  col += s.sss * L.keyCol * bleed * 0.55 * (0.35 + 0.65 * sha);
  // fill and ambient
  float fd = sat(0.5 + 0.5 * dot(n, L.fillDir));
  col += s.albedo * L.fillCol * fd * fd * ao;
  col += s.albedo * mix(L.bounceCol, L.skyCol, 0.5 + 0.5 * n.y) * ao;
  // rim from behind
  float fres = pow(1.0 - ndv, 2.6);
  float rimN = sat(0.35 + 0.65 * dot(n, L.rimDir));
  col += L.rimCol * (0.45 * s.albedo + 0.55 * s.sheenCol * max(s.sheen, 0.06)) * rimN * fres * (0.4 + 0.6 * ao);
  // light through thin parts
  col += s.sss * L.rimCol * thin * sat(0.3 + 0.7 * dot(-n, L.rimDir)) * 0.22;
  // sheen (fuzz catches light at grazing angles)
  float graz = pow(1.0 - ndv, 2.5);
  col += s.sheen * s.sheenCol * graz * (L.keyCol * (0.25 + 0.75 * dif) * (0.4 + 0.6 * sha) + L.skyCol + L.fillCol * fd) * ao;
  // specular (key and a faint fill kick)
  vec3 h = normalize(L.keyDir + v);
  float a = max(s.rough * s.rough, 0.003);
  float f = s.spec + (1.0 - s.spec) * pow(1.0 - sat(dot(h, v)), 5.0);
  col += L.keyCol * ggx(sat(dot(n, h)), a) * f * sat(ndl) * sha * 0.25;
  vec3 h2 = normalize(L.fillDir + v);
  col += L.fillCol * ggx(sat(dot(n, h2)), a) * f * sat(dot(n, L.fillDir)) * ao * 0.25;
  return col;
}
