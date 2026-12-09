// portrait.glsl: Clover alone on a studio sweep.
#include "kit.glsl"
#include "clover.glsl"

uniform vec2 uRes;       // whole picture
uniform vec2 uOrigin;    // this target's lower-left corner within it
uniform vec2 uTarget;    // this target's size
uniform vec2 uJitter;
uniform vec2 uLens;
uniform int uPass;
uniform vec3 uCamPos;
uniform mat3 uCamRot;      // columns: right, up, forward
uniform float uFocal;      // focal length in half-heights
uniform float uExposure;
uniform vec4 uRig;          // key, fill, rim, ambient strength
out vec4 fragColor;

float map(vec3 p) { return beeWorld(p); }

// warm cream in the middle shading to pale honey at the edges; display-referred linear
vec3 backdrop(vec2 uv) {
  vec3 cream = srgb8(243.0, 230.0, 200.0), honey = srgb8(233.0, 201.0, 138.0);
  float r = length((uv - vec2(0.0, 0.08)) * vec2(1.0, 1.06));
  vec3 c = mix(cream, honey, smoothstep(0.30, 1.38, r));
  // she hovers: only a breath of shadow far below her, none touching
  float sh = exp(-dot((uv - vec2(0.06, -0.86)) * vec2(1.0, 4.2), (uv - vec2(0.06, -0.86)) * vec2(1.0, 4.2)) / 0.42);
  c *= 1.0 - 0.07 * sh * vec3(0.8, 1.0, 1.3);
  return c;
}

void main() {
  vec2 px = gl_FragCoord.xy + uOrigin + uJitter;
  vec2 uv = (px - 0.5 * uRes) / (0.5 * uRes.y);
  vec3 ro = uCamPos, rd = normalize(uCamRot * vec3(uv, uFocal));
  float pixA = 1.0 / (0.5 * uRes.y * uFocal);

  // key 40 degrees up on the viewer's left, cool fill a fifth of it from the right, warm rim from behind
  Rig L;
  L.keyDir = normalize(vec3(-0.60, 0.70, 0.55));  L.keyCol = vec3(1.00, 0.93, 0.80) * uRig.x;
  L.fillDir = normalize(vec3(0.78, 0.02, 0.60));  L.fillCol = vec3(0.70, 0.82, 1.00) * uRig.y;
  L.rimDir = normalize(vec3(0.50, 0.55, -0.78));  L.rimCol = vec3(1.00, 0.90, 0.74) * uRig.z;
  L.skyCol = vec3(0.95, 0.88, 0.76) * uRig.w;     L.bounceCol = vec3(1.00, 0.82, 0.55) * uRig.w * 0.8;
  L.shadowTint = vec3(0.05, 0.07, 0.13);

  vec3 col = tonemapInv(backdrop(uv)) / uExposure;
  float tHit = 1e9;
  vec3 bc = uBeePos + (B_BOUNDC * uBeeScale) * uBeeRot;
  vec2 tb = raySphere(ro, rd, bc, B_BOUNDR * uBeeScale);
  GATE(tb.x < tb.y) {
    float t = march(ro, rd, max(tb.x, 0.0), tb.y, 0.6 * pixA, 220, 0.7);
    GATE(t > 0.0) {
      tHit = t;
      vec3 p = ro + rd * t;
      vec3 n = calcNormal(p, max(0.0025, 1.2 * pixA * t));
      vec3 ps = p + n * 0.08;                 // start above the fuzz, so single strands do not speckle the light
      float sha = softShadow(ps, L.keyDir, 0.04, 7.0, 9.0, 40) * beeWingShadow(ps, L.keyDir);
      float ao = calcAO(p, n, 0.9);
      float thin = thinness(p, L.rimDir, 0.5);
      col = beeShade(p, n, -rd, L, sha, ao, thin);
    }
  }
  col = beeWings(col, ro, rd, tHit, L);
  fragColor = vec4(tonemap(col * uExposure), 0.0);
}
