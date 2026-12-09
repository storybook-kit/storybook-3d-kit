// garden.glsl: the garden clearing. A lawn of repeated grass blades, white clover, lavender, a gnarled apple
// trunk with blossom, one big borage star, and Clover hovering beside it. Thin-lens depth of field.
// World: y up, the camera looks toward -Z from a little above the grass; one unit is Clover's thorax radius.
#include "kit.glsl"
#include "clover.glsl"

uniform vec2 uRes;       // whole picture
uniform vec2 uOrigin;    // this target's lower-left corner within it
uniform vec2 uTarget;    // this target's size
uniform vec2 uJitter;
uniform vec2 uLens;
uniform int uPass;
uniform vec3 uCamPos;
uniform mat3 uCamRot;       // columns: right, up, forward
uniform float uFocal;       // focal length in half-heights
uniform float uExposure;
uniform float uLensR;       // lens radius in world units (0 = pinhole)
uniform float uFocusZ;      // focus distance along the camera axis
uniform vec3 uFlowerPos;    // hero borage: centre
uniform mat3 uFlowerRot;    // world -> flower (flower +Z is the way it faces)
uniform float uFlowerScale;
uniform vec3 uStem[5];      // hero stem, top to ground
uniform vec4 uBud[2];       // hero buds: centre, radius
uniform vec3 uTree;         // trunk foot
uniform vec3 uBranch[5];    // the low branch
uniform vec4 uBranchB;      // bounding sphere of the branch and its blossom
uniform vec4 uHeads[6];     // hand-placed white clover heads: centre, radius
uniform vec4 uHeadsB;       // their bounding box in xz: min x, max x, min z, max z
uniform vec4 uLav[3];       // lavender clumps: x, z, radius, height scale
uniform float uQuality;     // 1 final; lower trims shadow steps for tests
uniform vec4 uRig;          // key, fill, rim, ambient strength
uniform int uLayer;         // 0: all but Clover and her flower, drawn at reduced size (it is all blurred by the lens);
                            // 1: Clover and the flower at full size over layer 0; 2: everything in one pass
uniform sampler2D uBg;      // layer 0's result, for layer 1
out vec4 fragColor;

const float GRASS_H = 13.0;       // tallest blade
const float GRASS_FAR = 230.0;    // beyond this the lawn is a displaced carpet
const float TOP_Y = 62.0;         // nothing but the trunk rises above this
const float FAR_T = 420.0;        // beyond this distance there is only lawn
const float LAWN_Y = 10.3;        // mean height of the far lawn's top

// ids of what the last map() call was nearest to
int gObj;                         // 1 lawn, 2 meadow flower, 3 lavender, 4 tree, 5 hero flower, 6 bee, 7 clover head
float gPart;                      // sub-part within the object
vec4 gInfo;                       // per-object shading data

// which groups map() includes: the far set (lawn, meadow, lavender, tree, clover heads) and the near set (flower, bee)
float gFarOn = 1.0, gNearOn = 1.0;

// The hit threshold of the primary march at its current distance (0 for probes). Cell walls of the repeated
// growth are step limits, not surfaces: they stay this much further away than anything that could count as a hit.
float gEps = 0.0;
float cellWall(float wall, float margin) { return wall + margin + 1.5 * gEps; }

// y of the ray being marched; -1 for shadow, normal and occlusion probes. Lets flat bounds (the top of the lawn)
// report the distance along the ray instead of straight down, so skimming rays reach the grass in a few steps.
float gRdY = -1.0;
float alongRay(float above) { return above / max(-gRdY, 0.08); }

float terrain(vec2 xz) { return 1.6 + 1.3 * sin(xz.x * 0.021 + 1.0) * cos(xz.y * 0.017 + 0.3) + 0.45 * sin(xz.x * 0.083 + xz.y * 0.061); }

// ---------- lawn: three jittered grids of curved, tapered blades ----------
vec4 gBlade;   // x height fraction, y hue hash, z facing hash, w 1 = blade / 0 = soil or carpet
float bladeGrid(vec3 p, float y, float cell, float seed, float shrink, float camDist, inout float best) {
  vec2 g = p.xz / cell + seed;
  vec2 id = floor(g);
  vec2 f = (g - id - 0.5) * cell;
  vec3 hh = hash32(id + seed * 7.3);
  vec2 hj = hash22(id * 1.7 + seed + 3.1);
  float wall = cellWall(0.5 * cell - max(abs(f.x), abs(f.y)), 0.06);
  float h = mix(6.0, GRASS_H, hh.z) * shrink;
  float t = sat(y / h);
  vec2 lean = (hj * 2.0 - 1.0) * cell * 0.15;                       // which way and how far the tip leans
  vec2 fa = normalize(vec2(hh.z - 0.5, hj.x - 0.5) + 1e-3);         // which way the blade's flat side faces
  vec2 r = f - (hh.xy - 0.5) * cell * 0.30 - lean * t * t;
  r = vec2(fa.x * r.x + fa.y * r.y, fa.x * r.y - fa.y * r.x);
  float w = (0.42 + 0.34 * hh.x) * (1.0 - t * t) + 0.02;
  float d2 = length(vec2(max(abs(r.x) - w, 0.0), r.y + 0.12 * abs(r.x))) - 0.06;
  float d = length(vec2(max(d2, 0.0), max(y - h, 0.0))) + min(d2, 0.0);
  d *= 0.8;
  if (d < best) { best = d; gBlade = vec4(y / h, hh.z, hj.x, 1.0); }
  return min(d, wall);
}
float lawn(vec3 p) {
  float ground = terrain(p.xz);
  float y = p.y - ground;
  float d = y;
  gBlade = vec4(0.0);
  float slab = y - (GRASS_H + 0.5);
  GATE(slab < 1.0 + gSlack) {
    float camDist = length(p.xz - uCamPos.xz);
    float farK = smoothstep(GRASS_FAR - 80.0, GRASS_FAR, camDist);
    // far carpet: the lawn's top as a bumpy sheet
    float bumps = 0.6;
    GATE(farK > 0.0) { bumps = 0.42 + 0.36 * vnoise2(p.xz * 0.33) + 0.12 * vnoise2(p.xz * 1.3); }
    d = (y - farK * GRASS_H * bumps) * 0.7;
    GATE(farK < 1.0) {
      float shrink = 1.0 - 0.35 * farK;
      float best = 1e9;
      float b = bladeGrid(p, y, 2.6, 0.0, shrink, camDist, best);
      b = min(b, bladeGrid(vec3(p.x * 0.819 - p.z * 0.574, p.y, p.x * 0.574 + p.z * 0.819), y, 3.2, 13.7, shrink, camDist, best));
      b = min(b, bladeGrid(vec3(p.x * 0.423 + p.z * 0.906, p.y, -p.x * 0.906 + p.z * 0.423), y, 3.9, 31.1, shrink, camDist, best));
      if (best > d) gBlade.w = 0.0;
      d = min(d, b);
    }
  }
  if (slab >= 1.0 + gSlack) d = alongRay(slab);
  return d;
}

// ---------- meadow flowers: one stemmed head per coarse cell, hashed kind ----------
vec4 gMeadow;   // x kind hash, y shade hash, z 1 = head / 0 = stem, w height in head
float meadow(vec3 p) {
  float camDist = length(p.xz - uCamPos.xz);
  float bound = max(p.y - 26.5, max(70.0 - camDist, camDist - 345.0));
  float d = max(alongRay(p.y - 26.5), max(70.0 - camDist, camDist - 345.0));
  GATE(bound < 1.0 + gSlack) {
    const float CELL = 21.0;
    vec2 g = p.xz / CELL;
    vec2 id = floor(g);
    vec2 f = (g - id - 0.5) * CELL;
    vec3 hh = hash32(id + 71.3);
    vec2 hk = hash22(id + 19.1);
    float wall = cellWall(0.5 * CELL - max(abs(f.x), abs(f.y)), 0.3);
    d = wall;
    float cellDist = length((id + 0.5) * CELL - uCamPos.xz);
    if (hh.z > 0.5 && cellDist > 86.0 && cellDist < 328.0) {
      vec2 c = (hh.xy - 0.5) * CELL * 0.5;
      float ground = terrain((id + 0.5) * CELL + c);
      float top = ground + 12.5 + 7.0 * hk.x;
      bool ball = hk.y < 0.55;                          // white clover balls; the rest are open, lobed flowers
      float r = ball ? 1.8 + 0.6 * hh.y : 1.5 + 0.7 * hh.y;
      vec3 q = vec3(f.x - c.x, p.y - top, f.y - c.y);
      vec3 qq = q;
      if (!ball) qq.yz = rot2(-0.75) * qq.yz;           // open flowers tip their faces toward the camera side
      float lobes = hk.y < 0.72 ? 5.0 : (hk.y < 0.88 ? 11.0 : 5.0);
      float rr = ball ? r : r * (0.70 + 0.30 * cos(lobes * atan(qq.z, qq.x) + hh.x * 6.0));
      float squash = ball ? 1.0 : 0.42;
      float dh = (length(qq * vec3(1.0, 1.0 / squash, 1.0)) - rr) * squash * (ball ? 1.0 : 0.7);
      dh -= (ball ? 0.28 : 0.10) * vnoise3(vec3(f.x, p.y, f.y) * 1.7 + hh * 40.0);
      float ds = sdCapsule(vec3(q.x, p.y, q.z), vec3(0.0, ground, 0.0), vec3(0.0, top - r * 0.5, 0.0), 0.16);
      if (min(dh, ds) < d) { gMeadow = vec4(hk.y, hh.x, dh < ds ? 1.0 : 0.0, q.y / r); }
      d = min(d, min(dh, ds));
    }
  }
  return d;
}

// ---------- lavender: clumps of tall purple spikes ----------
vec4 gLav;
float lavender(vec3 p) {
  float dc = 1e9; float rad = 1.0, tall = 1.0;
  for (int i = 0; i < 3; i++) { float x = length(p.xz - uLav[i].xy) - uLav[i].z; if (x < dc) { dc = x; rad = uLav[i].z; tall = uLav[i].w; } }
  float d = max(dc, p.y - 52.0);
  GATE(d < 1.0 + gSlack) {
    const float CELL = 9.0;
    vec2 g = p.xz / CELL;
    vec2 id = floor(g);
    vec2 f = (g - id - 0.5) * CELL;
    vec3 hh = hash32(id + 5.9);
    float wall = cellWall(0.5 * CELL - max(abs(f.x), abs(f.y)), 0.3);
    d = wall;
    // presence thins toward the clump's rim
    float edge = sat(-dc / (0.6 * rad));
    if (hh.z < 0.35 + 0.6 * edge && dc < 1.0) {
      float top = (30.0 + 16.0 * hh.x) * (0.65 + 0.35 * edge) * tall;
      vec2 c = (hh.xy - 0.5) * CELL * 0.25;
      float t = sat(p.y / top);
      vec2 r = f - c - (hh.yx - 0.5) * 2.0 * t * t;
      float head = top * 0.36;
      // the spike: a long bumpy ellipsoid on a thin stalk
      vec3 q = vec3(r.x, p.y - (top - head * 0.5), r.y);
      float dh = sdEllipsoid(q, vec3(1.7, head * 0.5, 1.7));
      dh -= 0.50 * (0.5 + 0.5 * sin(p.y * 2.1 + hh.x * 20.0)) * sstep(1.0, -0.4, abs(q.y) / (head * 0.5) - 0.2);
      float ds = max(length(r) - 0.32, p.y - (top - head * 0.5));
      dh = min(dh, ds) * 0.8;
      if (dh < d) gLav = vec4(sat(q.y / head + 0.5), hh.z, ds * 0.8 <= dh ? 0.0 : 1.0, 0.0);
      d = min(d, dh);
    }
  }
  return d;
}

// ---------- the apple tree: a gnarled trunk, one low branch, blossom and young leaves ----------
float branchDist(vec3 p) {
  float d = sdTaper(p, uBranch[0], uBranch[1], 8.0, 6.0);
  d = smin(d, sdTaper(p, uBranch[1], uBranch[2], 6.0, 4.4), 2.5);
  d = smin(d, sdTaper(p, uBranch[2], uBranch[3], 4.4, 3.0), 2.0);
  d = smin(d, sdTaper(p, uBranch[3], uBranch[4], 3.0, 1.4), 1.5);
  // two twigs
  d = smin(d, sdTaper(p, uBranch[1], uBranch[1] + vec3(9.0, 7.0, 6.0), 2.6, 0.9), 1.5);
  d = smin(d, sdTaper(p, uBranch[2], uBranch[2] + vec3(10.0, -8.0, 9.0), 2.2, 0.8), 1.5);
  return d;
}
float tree(vec3 p) {
  vec3 q = p - uTree;
  float dTrunkB = max(length(q.xz) - 72.0, q.y - 141.0);
  float dBranchB = length(p - uBranchB.xyz) - uBranchB.w;
  float db = min(dTrunkB, dBranchB);
  float d = db;
  GATE(db < 3.0 + gSlack) {
    float y = q.y;
    // trunk: a leaning, fluted column that flares into roots
    vec2 c = vec2(6.0 * sin(y * 0.030 + 0.6) + 2.5 * sin(y * 0.083 + 2.0) - 0.0016 * y * y, 4.0 * sin(y * 0.036 + 4.0));   // wobble, and an old tree's lean
    vec2 r = q.xz - c;
    float ang = atan(r.y, r.x);
    float flare = exp(-max(y, 0.0) / 13.0);
    float rad = 29.0 - 6.0 * smoothstep(0.0, 150.0, y)
              + 20.0 * flare * (0.55 + 0.45 * cos(ang * 5.0 + 1.3 + 0.8 * sin(ang * 2.0)))
              + 2.6 * sin(ang * 3.0 + y * 0.055 + 0.5) + 1.4 * sin(ang * 7.0 - y * 0.09);
    float dW = max((length(r) - rad) * 0.55, y - 140.0);
    dW = smin(dW, length(q - vec3(-19.0, 30.0, 17.0)) - 9.0, 7.0);      // burls
    dW = smin(dW, length(q - vec3(17.0, 66.0, 15.0)) - 8.0, 7.0);
    dW = smin(dW, length(q - vec3(4.0, 14.0, 26.0)) - 7.0, 8.0);
    float dBr = branchDist(p);
    dW = smin(dW, dBr, 6.0);
    gPart = 0.0;
    GATE(dW < 5.0) {
      // bark: long ridges that twist with the trunk, plus a finer grain
      vec3 bq = vec3(ang * 9.0 + y * 0.03, y * 0.055, length(r) * 0.08);
      float n = vnoise3(bq) ;
      float ridge = 1.0 - abs(2.0 * n - 1.0);
      dW -= 2.4 * ridge * ridge + 0.9 * vnoise3(q * 0.55);
      gInfo.x = ridge;
    }
    d = dW;
    // blossom and leaves: jittered balls in a grid, kept to a sleeve around the branch
    if (dBranchB < d) { d = dBranchB; }       // until the sleeve is entered, its bound stands in for the blossom
    GATE(dBranchB < 3.0 + gSlack) {
      d = dW;
      float sleeve = dBr - 9.0;
      float capY = p.y - 47.0;                      // blossom stays out of the calm top of the picture
      const float CB = 7.5;
      vec3 pb = p; pb.xz = rot2(0.6) * pb.xz; pb.xy = rot2(0.35) * pb.xy;      // turn the grid so its rows do not show
      vec3 gb = pb / CB; vec3 ib = floor(gb); vec3 fb = (gb - ib - 0.5) * CB;
      vec3 hb = hash33(ib + 2.3);
      float wallB = cellWall(0.5 * CB - max(abs(fb.x), max(abs(fb.y), abs(fb.z))), 0.4);
      float dB = wallB;
      if (hb.x > 0.34 + 0.55 * vnoise3(p * 0.08 + 3.0)) {              // blossom comes in clusters
        float rb = 2.0 + 0.9 * hb.y;
        dB = length(fb - (hb.yzx - 0.5) * 0.8) - rb;
        dB -= 0.4 * vnoise3(p * 0.9);
        dB = min(dB, wallB);
      }
      dB = smax(dB, max(sleeve, capY), 1.5);
      dB = max(dB, 2.5 - dBr);                 // keep the wood itself clear
      const float CL = 5.5;
      vec3 gq = (p + 2.7) / CL; vec3 il = floor(gq); vec3 fl = (gq - il - 0.5) * CL;
      vec3 hl = hash33(il + 8.1);
      float wallL = cellWall(0.5 * CL - max(abs(fl.x), max(abs(fl.y), abs(fl.z))), 0.4);
      float dL = wallL;
      if (hl.x > 0.55) {
        vec3 ql = fl - (hl.yzx - 0.5) * 1.0;
        ql.xy = rot2(hl.z * 6.0) * ql.xy; ql.yz = rot2(hl.y * 6.0) * ql.yz;
        dL = min(sdEllipsoid(ql, vec3(2.1, 0.45, 1.1)), wallL);
      }
      dL = smax(dL, max(dBr - 14.0, capY), 1.5);
      dL = max(dL, 2.0 - dBr);
      if (dB < d) { d = dB; gPart = 1.0; gInfo.y = hb.z; }
      if (dL < d) { d = dL; gPart = 2.0; gInfo.y = hl.y; }
    }
  }
  return d;
}

// ---------- hero borage: a five-pointed blue star, white scales, a dark cone, hairy green sepals and stem ----------
float borage(vec3 p) {
  vec3 q = uFlowerRot * (p - uFlowerPos) / uFlowerScale;
  float lq = length(q);
  float d = lq - 3.2;
  float part = 0.0; vec4 info = vec4(0.0);
  GATE(lq < 3.6 + gSlack / uFlowerScale) {
    float r = length(q.xy), ang = atan(q.y, q.x);
    const float SEC = TAU / 5.0;
    float a = mod(ang + 0.5 * SEC, SEC) - 0.5 * SEC;
    float x = r * cos(a), y = r * sin(a);
    float u = sat(x / 2.9);
    float hw = 0.80 * pow(max(sin(PI * pow(u, 0.75)), 0.0), 0.8);
    float zc = 0.42 * u * (1.0 - u) - 0.50 * u * u + 0.14 * abs(y) - 0.05 * sin(y * 9.0) * u;
    float dP = length(vec3(max(abs(y) - hw, 0.0), q.z - zc, max(x - 2.9, 0.0))) - 0.05;
    dP *= 0.75;
    float dC = sdEllipsoid(vec3(x - 0.47, y, q.z - 0.18), vec3(0.21, 0.17, 0.11));
    float dK = sdTaper(q, vec3(0.0, 0.0, 0.10), vec3(0.0, 0.0, 1.10), 0.27, 0.05);
    dK -= 0.02 * sin(ang * 5.0) ;
    float a2 = mod(ang, SEC) - 0.5 * SEC;
    float sx = r * cos(a2), sy = r * sin(a2);
    float us = sat(sx / 2.15);
    float hs = 0.25 * pow(max(sin(PI * pow(us, 0.6)), 0.0), 0.9);
    float dS = length(vec3(max(abs(sy) - hs, 0.0), q.z + 0.16 + 0.22 * us * us, max(sx - 2.15, 0.0))) - 0.055;
    dS = min(dS * 0.85, sdEllipsoid(q - vec3(0.0, 0.0, -0.30), vec3(0.45, 0.45, 0.32)));
    d = dP; part = 0.0; info = vec4(u, y / max(hw, 0.05), r, 0.0);
    if (dC < d) { d = dC; part = 1.0; }
    if (dK < d) { d = dK; part = 2.0; info.x = q.z; }
    if (dS < d) { d = dS; part = 3.0; }
  }
  d *= uFlowerScale;
  // stem and buds (world space)
  vec3 sc = 0.5 * (uStem[0] + uStem[4]);
  float sb = length(p - sc) - (0.5 * length(uStem[0] - uStem[4]) + 4.0);
  float dG = sb;
  GATE(sb < 1.0 + gSlack) {
    dG = sdTaper(p, uStem[0], uStem[1], 0.16, 0.19);
    dG = smin(dG, sdTaper(p, uStem[1], uStem[2], 0.19, 0.23), 0.3);
    dG = smin(dG, sdTaper(p, uStem[2], uStem[3], 0.23, 0.28), 0.3);
    dG = smin(dG, sdTaper(p, uStem[3], uStem[4], 0.28, 0.32), 0.3);
    for (int i = 0; i < 2; i++) {
      vec3 bc = uBud[i].xyz; float br = uBud[i].w;
      vec3 up = normalize(uStem[1 + i] + vec3(0.0, 1.0, 0.0) - bc);
      // stalk from the stem, arching over to the hanging bud
      vec3 knee = bc + up * (br * 2.4) + vec3(0.0, 0.8, 0.0);
      dG = smin(dG, sdTaper(p, uStem[1 + i], knee, 0.15, 0.11), 0.2);
      dG = smin(dG, sdTaper(p, knee, bc + up * br * 0.8, 0.11, 0.10), 0.12);
      vec3 qb = p - bc;
      float along = dot(qb, up);
      float dBud = sdEllipsoid(vec3(length(qb - up * along), along, 0.0), vec3(br * 0.72, br * 1.25, 1.0));
      if (dBud < d) { d = dBud; part = 4.0; info.x = along / br; }
    }
    dG -= 0.016 * vnoise3(p * 11.0);
  }
  if (dG < d) { d = dG; part = 3.0; }
  gPart = part; gInfo = info;
  return d;
}

// ---------- hand-placed white clover heads: a ball of little upturned florets on a stalk ----------
float cloverHeads(vec3 p) {
  float bx = max(max(uHeadsB.x - p.x, p.x - uHeadsB.y), max(uHeadsB.z - p.z, p.z - uHeadsB.w));
  float d = max(bx, p.y - 24.0);
  GATE(d < 1.0 + gSlack) {
    d = 1e9;
    for (int i = uZero; i < 6; i++) {
      vec3 c = uHeads[i].xyz; float r = uHeads[i].w;
      vec3 q = p - c;
      float lq = length(q);
      float dh = lq - r;
      GATE(dh < 0.8 + gSlack) {
        // florets: a latitude/longitude grid of small upturned ellipsoids
        vec3 n = q / max(lq, 1e-4);
        float lat = asin(clamp(n.y, -1.0, 1.0)), lon = atan(n.z, n.x);
        float row = floor(lat / 0.42 + 0.5);
        float latc = row * 0.42;
        float cnt = max(floor(15.0 * cos(latc) + 0.5), 1.0);
        float lonStep = TAU / cnt;
        float lonc = (floor((lon + row * 0.9) / lonStep) + 0.5) * lonStep - row * 0.9;
        vec3 dirc = vec3(cos(latc) * cos(lonc), sin(latc), cos(latc) * sin(lonc));
        vec3 fc = dirc * r * 0.80;
        vec3 fq = q - fc;
        float al = dot(fq, normalize(dirc + vec3(0.0, 0.45, 0.0)));
        float df = sdEllipsoid(vec3(length(fq - normalize(dirc + vec3(0.0, 0.45, 0.0)) * al), al, 0.0), vec3(r * 0.14, r * 0.30, 1.0));
        dh = smin(lq - r * 0.78, df, 0.08) * 0.8;
        if (dh < d) gInfo = vec4(n.y, al / (r * 0.30), hash11(row * 7.0 + lonc * 3.0 + float(i)), 1.0);
      }
      float ds = sdCapsule(p, c - vec3(0.0, r * 0.7, 0.0), vec3(c.x + 0.6, 0.0, c.z - 0.4), 0.17);
      if (ds < dh && ds < d) gInfo = vec4(0.0, 0.0, 0.0, 0.0);
      d = min(d, min(dh, ds));
    }
  }
  return d;
}

float beeBounded(vec3 p) {
  vec3 c = uBeePos + (B_BOUNDC * uBeeScale) * uBeeRot;
  float db = length(p - c) - B_BOUNDR * uBeeScale;
  float d = db;
  GATE(db < 0.4 + gSlack) { d = beeWorld(p); }
  return d;
}

float map(vec3 p) {
  float d = 1e9; gObj = 0;
  float part = 0.0; vec4 info = vec4(0.0);
  float x;
  GATE(gFarOn > 0.5) {
    d = lawn(p); gObj = 1;
    x = meadow(p);      if (x < d) { d = x; gObj = 2; }
    x = lavender(p);    if (x < d) { d = x; gObj = 3; }
    x = tree(p);        if (x < d) { d = x; gObj = 4; part = gPart; info = gInfo; }
    x = cloverHeads(p); if (x < d) { d = x; gObj = 7; part = gPart; info = gInfo; }
  }
  GATE(gNearOn > 0.5) {
    x = borage(p);      if (x < d) { d = x; gObj = 5; part = gPart; info = gInfo; }
    x = beeBounded(p);  if (x < d) { d = x; gObj = 6; }
  }
  gPart = part; gInfo = info;
  return d;
}

// ---------- backdrop: sky, a far hedge, a soft overhang of canopy at the top left; all pre-blurred ----------
vec3 backdrop(vec3 rd, vec2 uv) {
  float el = rd.y / max(length(rd.xz), 1e-3);
  float az = atan(rd.x, -rd.z);
  vec3 zen = srgb8(126.0, 184.0, 236.0), mid = srgb8(186.0, 220.0, 244.0), hor = srgb8(246.0, 240.0, 220.0);
  vec3 c = mix(hor, mid, smoothstep(0.0, 0.16, el));
  c = mix(c, zen, smoothstep(0.12, 0.48, el));
  c += srgb8(255.0, 236.0, 190.0) * 0.30 * exp(-dot(uv - vec2(-1.9, 1.05), uv - vec2(-1.9, 1.05)) / 1.6);   // morning glow, upper left
  // far hedge and garden trees, hazy
  float top = 0.050 + 0.040 * vnoise2(vec2(az * 5.0, 1.7)) + 0.018 * vnoise2(vec2(az * 17.0, 9.2));
  float m = smoothstep(top + 0.016, top - 0.016, el);
  float tex = vnoise2(vec2(az * 26.0, el * 70.0)) * 0.6 + vnoise2(vec2(az * 61.0, el * 150.0)) * 0.4;
  vec3 hedge = mix(srgb8(96.0, 146.0, 98.0), srgb8(170.0, 204.0, 124.0), smoothstep(0.25, 0.8, tex));
  hedge = mix(hedge, srgb8(206.0, 226.0, 214.0), 0.30);
  c = mix(c, hedge, m);
  // canopy overhang, top left: soft leaf and blossom blur, kept light so words can sit beside it
  vec2 cv = uv - vec2(-2.0, 1.0);
  float can = sstep(1.25, 0.25, length(cv * vec2(0.62, 1.35)) + 0.45 * (vnoise2(uv * 2.2 + 3.0) - 0.5));
  float blobs = vnoise2(uv * 5.5 + 7.7);
  vec3 leaf = mix(srgb8(120.0, 170.0, 96.0), srgb8(196.0, 220.0, 140.0), smoothstep(0.3, 0.75, blobs));
  leaf = mix(leaf, srgb8(250.0, 214.0, 224.0), smoothstep(0.55, 0.8, vnoise2(uv * 4.1 + 21.0)));
  c = mix(c, leaf, can * 0.85);
  return c;
}

// The primary march. Far from the focus plane nothing finer than the lens blur can show, so both the hit
// threshold and the smallest step grow with the blur radius there; rays skimming the far lawn finish quickly.
float marchScene(vec3 ro, vec3 rd, float tmax, float pixA, int maxSteps) {
  float t = 0.0, res = -1.0;
  float tEnd = min(tmax, FAR_T);
  gRdY = rd.y;
  for (int i = uZero; i < maxSteps; i++) {
    float blur = uLensR * abs(t - uFocusZ) / uFocusZ;
    float eps = max(0.7 * pixA * t, 0.10 * blur);
    gEps = eps; gSlack = 2.0 * eps;           // bounds and cell walls keep clear of the threshold
    float d = map(ro + rd * t);
    if (d < eps) { res = t; break; }
    t += max(d * 0.75, 0.20 * blur);
    if (t > tEnd) break;
  }
  gRdY = -1.0; gEps = 0.0; gSlack = 0.0;
  if (res < 0.0 && rd.y < -0.0005 && gFarOn > 0.5) {
    // past FAR_T (or out of steps) there is only lawn: finish on its mean plane
    float tp = max(t, (ro.y - LAWN_Y) / (-rd.y));
    if (tp < 1600.0) { res = tp; gObj = 1; gBlade = vec4(0.0); }
  }
  return res;
}

// circle of confusion radius in pixels for a point at depth z along the camera axis
float cocPixels(float z) { return uLensR * abs(z - uFocusZ) / (uFocusZ * max(z, 1e-3)) * (0.5 * uRes.y * uFocal); }

void main() {
  vec2 px = gl_FragCoord.xy + uOrigin + uJitter;
  vec2 uv = (px - 0.5 * uRes) / (0.5 * uRes.y);
  vec3 fwd = uCamRot[2];
  vec3 rd0 = normalize(uCamRot * vec3(uv, uFocal));
  // thin lens: the lens sample turns per pixel by a fixed hash, so a few samples give fine grain instead of ghosts
  float turn = hash12(floor(gl_FragCoord.xy + uOrigin) + 0.5) * TAU;
  vec2 lens = rot2(turn) * uLens * uLensR;
  vec3 focusP = uCamPos + rd0 * (uFocusZ / dot(rd0, fwd));
  vec3 ro = uCamPos + uCamRot[0] * lens.x + uCamRot[1] * lens.y;
  vec3 rd = normalize(focusP - ro);
  float pixA = 1.0 / (0.5 * uRes.y * uFocal);

  // warm sun from the upper left and a little behind the camera, cool sky fill, a rim from behind
  Rig L;
  L.keyDir = normalize(vec3(-0.56, 0.62, 0.55));  L.keyCol = vec3(1.00, 0.91, 0.74) * uRig.x;
  L.fillDir = normalize(vec3(0.70, 0.35, 0.60));  L.fillCol = vec3(0.62, 0.80, 1.00) * uRig.y;
  L.rimDir = normalize(vec3(0.42, 0.50, -0.76));  L.rimCol = vec3(1.00, 0.92, 0.76) * uRig.z;
  L.skyCol = vec3(0.62, 0.80, 1.00) * uRig.w;     L.bounceCol = vec3(0.55, 0.75, 0.30) * uRig.w * 0.6;
  L.shadowTint = vec3(0.06, 0.09, 0.16);

  // how far this ray can meet anything: the ground below, the low growth, or the trunk
  float tmax = 1600.0;
  if (rd.y > 0.0005) {
    tmax = (TOP_Y - ro.y) / rd.y;
    vec3 oc = ro - uTree; float a = dot(rd.xz, rd.xz), b = dot(oc.xz, rd.xz), cc = dot(oc.xz, oc.xz) - 75.0 * 75.0;
    float h = b * b - a * cc;
    if (h > 0.0) tmax = max(tmax, (-b + sqrt(h)) / a);
    tmax = min(tmax, 1600.0);
  }

  vec3 col; float coc;
  bool work = true;
  if (uLayer == 1) {
    // full-size layer: the background comes from layer 0; only rays that pass the bounds of Clover or her flower march
    col = tonemapInv(texture(uBg, gl_FragCoord.xy / uTarget).rgb) / uExposure;
    coc = 0.0;
    gFarOn = 0.0;
    vec3 sc = 0.5 * (uStem[0] + uStem[4]);
    vec2 b1 = raySphere(ro, rd, uBeePos + (B_BOUNDC * uBeeScale) * uBeeRot, B_BOUNDR * uBeeScale + 0.5);
    vec2 b2 = raySphere(ro, rd, uFlowerPos, 3.3 * uFlowerScale + 0.5);
    vec2 b3 = raySphere(ro, rd, sc, 0.5 * length(uStem[0] - uStem[4]) + 5.0);
    work = b1.x < b1.y || b2.x < b2.y || b3.x < b3.y;
    tmax = max(b1.y, max(b2.y, b3.y));
  } else {
    col = vec3(0.0);
    coc = cocPixels(1e5);
    if (uLayer == 0) gNearOn = 0.0;        // the lens-blurred layer leaves Clover and the flower to layer 1
  }
  GATE(uLayer != 1) { col = tonemapInv(backdrop(rd0, uv)) / uExposure; }
  float tHit = 1e9;
  float t = -1.0;
  GATE(work) { t = marchScene(ro, rd, tmax, pixA, int(260.0 * mix(0.6, 1.0, uQuality))); }
  gNearOn = 1.0;                           // they still cast shadows in every layer
  GATE(t > 0.0) {
    tHit = t;
    vec3 p = ro + rd * t;
    float z = dot(p - uCamPos, fwd);
    coc = cocPixels(z);
    int obj = gObj; float part = gPart; vec4 info = gInfo; vec4 blade = gBlade; vec4 mead = gMeadow; vec4 lav = gLav;
    bool isNear = obj >= 5;
    float e = isNear ? max(0.0025, 1.2 * pixA * t) : max(0.02, pixA * t * (1.5 + 0.25 * coc));
    vec3 n = calcNormal(p, e);
    vec3 ps = p + n * (isNear ? 0.08 : (obj == 4 ? 1.2 : 0.08));
    float ao = 1.0, thin = 0.0;
    // one shadow march for everything, sized to what was hit: fine for Clover and the flower, coarse for the tree
    vec4 sp = isNear ? vec4(0.05, 9.0, 9.0, 40.0) : (obj == 4 ? vec4(2.5, 90.0, 5.0, 22.0) : vec4(0.15, 30.0, 7.0, 22.0));
    float sha = softShadow(ps, L.keyDir, sp.x, sp.y, sp.z, int(sp.w * uQuality));
    // dappled light under the apple tree: a soft mottling of the sun, fading out away from the trunk
    float underTree = 1.0 - smoothstep(110.0, 260.0, length(p.xz - uTree.xz - vec2(40.0, 30.0)));
    float dapple = smoothstep(0.30, 0.62, vnoise2(p.xz * 0.045 + 9.0) * 0.65 + vnoise2(p.xz * 0.11 + 2.0) * 0.35);
    if (!isNear) sha *= mix(1.0, 0.35 + 0.65 * dapple, underTree * (obj == 4 ? 0.4 : 1.0));
    GATE(isNear) {
      sha *= beeWingShadow(ps, L.keyDir);
      ao = calcAO(p, n, 0.9);
      thin = thinness(p, L.rimDir, obj == 6 ? 0.5 : 0.25);
    }

    vec3 v = -rd;
    if (obj == 6) {
      col = beeShade(p, n, v, L, sha, ao, thin);
    } else {
      Surf s;
      s.rough = 0.6; s.spec = 0.04; s.sheen = 0.0; s.sheenCol = vec3(1.0); s.wrap = 0.35; s.sss = vec3(0.0); s.coat = 0.0;
      if (obj == 1) {
        // lawn: blades dark at the foot, yellow-green at the tip, each a little different
        float hgt = sat(blade.x);
        vec3 deep = srgb8(28.0, 74.0, 30.0), midg = srgb8(66.0, 134.0, 42.0), tip = srgb8(150.0, 192.0, 66.0);
        vec3 g = mix(deep, midg, smoothstep(0.0, 0.55, hgt));
        g = mix(g, tip, smoothstep(0.45, 1.0, hgt) * (0.45 + 0.55 * blade.y));
        g *= 0.82 + 0.36 * blade.z;
        g *= mix(vec3(0.80, 0.92, 0.78), vec3(1.12, 1.06, 0.86), vnoise2(p.xz * 0.035 + 5.0));   // drifts of cooler and sunnier grass
        vec3 soil = srgb8(52.0, 62.0, 30.0);
        float camDist = length(p.xz - uCamPos.xz);
        float farK = smoothstep(GRASS_FAR - 80.0, GRASS_FAR, camDist);
        vec3 carpet = mix(srgb8(70.0, 136.0, 46.0), srgb8(132.0, 182.0, 64.0), vnoise2(p.xz * 0.21) * 0.6 + vnoise2(p.xz * 0.045) * 0.5);
        s.albedo = mix(mix(soil, carpet, farK), g, blade.w);
        ao = mix(mix(0.35, 1.0, farK), 0.20 + 0.80 * smoothstep(0.0, 0.85, hgt), blade.w);
        s.wrap = 0.5; s.rough = 0.5; s.spec = 0.05;
        s.sss = srgb8(170.0, 220.0, 50.0) * 0.35 * blade.w; thin = 0.6 * hgt * blade.w;
        s.sheen = 0.10; s.sheenCol = srgb8(200.0, 230.0, 120.0);
      } else if (obj == 2) {
        float kind = mead.x;
        vec3 white = srgb8(250.0, 246.0, 232.0);
        vec3 hc = kind < 0.55 ? mix(srgb8(236.0, 196.0, 190.0), white, smoothstep(-0.6, 0.3, mead.w))        // white clover, pink below
                : kind < 0.72 ? srgb8(255.0, 208.0, 40.0)                                                   // buttercup yellow
                : kind < 0.88 ? srgb8(244.0, 132.0, 24.0)                                                   // marigold orange
                : srgb8(82.0, 110.0, 232.0);                                                                // borage blue
        s.albedo = mix(srgb8(96.0, 150.0, 60.0), hc * (0.85 + 0.3 * mead.y), mead.z);
        s.wrap = 0.65; s.sss = s.albedo * 0.8; thin = 0.5; s.sheen = 0.2; s.sheenCol = vec3(1.0, 0.98, 0.9);
        ao = 0.70 + 0.30 * sat(0.5 + 0.5 * mead.w);
        sha = mix(sha, 0.5 + 0.5 * sha, mead.z);   // petals let light through
      } else if (obj == 3) {
        vec3 purple = mix(srgb8(92.0, 62.0, 178.0), srgb8(150.0, 112.0, 224.0), lav.x * 0.7 + 0.3 * lav.y);
        s.albedo = mix(srgb8(120.0, 150.0, 104.0), purple, lav.z);
        s.wrap = 0.5; s.sss = s.albedo * 0.4; thin = 0.3; s.sheen = 0.06; s.sheenCol = srgb8(190.0, 160.0, 250.0);
        ao = 0.45 + 0.55 * smoothstep(0.0, 40.0, p.y);
      } else if (obj == 4) {
        if (part < 0.5) {
          vec3 q = p - uTree;
          float moss = sstep(0.55, 0.8, vnoise3(q * 0.09 + 5.0)) * sstep(60.0, 5.0, q.y);
          vec3 bark = mix(srgb8(112.0, 74.0, 50.0), srgb8(196.0, 148.0, 104.0), info.x * 0.8 + 0.25 * vnoise3(q * 0.3));
          s.albedo = mix(bark, srgb8(110.0, 138.0, 62.0), moss * 0.6);
          s.rough = 0.9; s.spec = 0.02; s.wrap = 0.25;
          ao = (0.65 + 0.35 * info.x) * smoothstep(-4.0, 16.0, q.y);
        } else if (part < 1.5) {
          s.albedo = mix(srgb8(255.0, 244.0, 240.0), srgb8(244.0, 150.0, 184.0), smoothstep(0.25, 0.9, info.y));
          s.wrap = 0.6; s.sss = srgb8(255.0, 190.0, 200.0) * 0.6; thin = 0.5; s.sheen = 0.25; s.sheenCol = vec3(1.0, 0.95, 0.96);
          ao = 0.8;
        } else {
          s.albedo = mix(srgb8(104.0, 160.0, 62.0), srgb8(160.0, 198.0, 84.0), info.y);
          s.wrap = 0.5; s.sss = srgb8(190.0, 230.0, 70.0) * 0.5; thin = 0.5; ao = 0.8;
        }
      } else if (obj == 5) {
        if (part < 0.5) {
          // petal: borage blue, paler and pinker toward the throat, faint veins
          float u = info.x, k = info.y;
          vec3 blue = srgb8(58.0, 92.0, 226.0), deepb = srgb8(40.0, 58.0, 190.0), throat = srgb8(206.0, 176.0, 240.0);
          vec3 c = mix(throat, blue, smoothstep(0.12, 0.42, u));
          c = mix(c, deepb, smoothstep(0.6, 1.0, u) * 0.5);
          c *= 0.90 + 0.10 * cos(k * 16.0) * sstep(0.2, 0.6, u) - 0.12 * sstep(0.10, 0.0, abs(k));
          s.albedo = c; s.rough = 0.55; s.spec = 0.05; s.wrap = 0.45;
          s.sss = srgb8(120.0, 130.0, 255.0) * 0.8; s.sheen = 0.35; s.sheenCol = srgb8(200.0, 210.0, 255.0);
        } else if (part < 1.5) {
          s.albedo = srgb8(250.0, 248.0, 244.0); s.wrap = 0.5; s.sss = srgb8(230.0, 220.0, 255.0) * 0.5; s.rough = 0.5;
        } else if (part < 2.5) {
          s.albedo = mix(srgb8(60.0, 36.0, 70.0), srgb8(34.0, 22.0, 44.0), smoothstep(0.2, 0.9, info.x));
          s.rough = 0.35; s.spec = 0.06; s.wrap = 0.2; s.sss = srgb8(90.0, 40.0, 110.0) * 0.3;
        } else if (part < 3.5) {
          // sepals and stem: green with a silver bristle that the rim light picks out
          s.albedo = mix(srgb8(92.0, 138.0, 66.0), srgb8(130.0, 168.0, 84.0), vnoise3(p * 2.0));
          s.wrap = 0.45; s.rough = 0.7; s.sss = srgb8(170.0, 220.0, 70.0) * 0.5;
          s.sheen = 0.9; s.sheenCol = srgb8(236.0, 244.0, 226.0);
        } else {
          // buds: hairy green cup, a pink-violet tip
          s.albedo = mix(srgb8(214.0, 150.0, 210.0), srgb8(108.0, 150.0, 72.0), smoothstep(-0.6, 0.1, info.x));
          s.wrap = 0.45; s.rough = 0.7; s.sss = s.albedo * 0.5; s.sheen = 0.8; s.sheenCol = srgb8(236.0, 244.0, 226.0);
        }
      } else {
        // hand-placed white clover head
        if (info.w > 0.5) {
          vec3 white = srgb8(252.0, 249.0, 238.0);
          vec3 c = mix(srgb8(226.0, 170.0, 168.0), white, smoothstep(-0.75, -0.05, info.x));          // old pink florets below
          c = mix(c, srgb8(206.0, 222.0, 150.0), smoothstep(0.75, 1.0, info.x) * 0.6);                  // green crown
          c *= 0.80 + 0.20 * smoothstep(-0.8, 0.6, info.y);
          s.albedo = c; s.wrap = 0.7; s.sss = srgb8(255.0, 240.0, 214.0) * 0.9; s.rough = 0.6; s.sheen = 0.25; s.sheenCol = vec3(1.0);
          thin = 0.5; sha = 0.45 + 0.55 * sha;       // a ball of thin petals lets light through
        } else {
          s.albedo = srgb8(104.0, 150.0, 66.0); s.wrap = 0.45; s.sss = srgb8(170.0, 220.0, 70.0) * 0.4;
        }
      }
      col = shadeClay(s, L, n, v, sha, ao, thin);
    }
    // morning haze with distance
    float fog = 1.0 - exp(-max(t - 70.0, 0.0) * 0.0007);
    col = mix(col, tonemapInv(srgb8(204.0, 224.0, 228.0)) * 0.85 / uExposure, fog);
  }
  if (uLayer != 0) col = beeWings(col, ro, rd, tHit, L);
  fragColor = vec4(tonemap(col * uExposure), min(coc, 40.0));
}
