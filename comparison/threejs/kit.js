// kit.js: shared three.js helpers for deterministic "film look" stills in headless Chrome (SwiftShader).
//
// What is here
//   sequences     rng(seed), samplePairs(n, seed): shuffled low-discrepancy 2D points for jitter
//   stage         createStage({width, height}): renderer + float render targets
//                 accumulate(stage, scene, camera, opts): N jittered frames averaged in linear float. One loop gives
//                   antialiasing (sub-pixel jitter), depth of field (thin-lens camera shift), soft shadows (the rig moves
//                   its key light inside a disc) and sky occlusion (the rig moves a shadowed sky light over the dome).
//                 finish(stage, opts): bloom, exposure, tone curve, grade, vignette, dither, sRGB; returns RGBA rows
//                   top to bottom for tools/webgl_render.mjs.
//   light         makeRig(scene, opts): key + shadowed sky dome + rim + bounce, limited to render layers ("light linking")
//                 makeEnvironment(renderer, opts): procedural gradient + light cards, prefiltered for reflections
//   material      patchMaterial(mat, {translucency, keepSpecular}): backlit glow for thin things; glass-like alpha
//   geometry      roundedPath(points, r), sweep(path, radius): tubes with varying, flattened sections and round caps
//                 meshSDF(sdf, bounds, cell): marching cubes with shared vertices and gradient normals
//                 scatterOnMesh(geometry, density, rand): seeded surface samples (hair, pollen)
//   colour        lin(hex): THREE.Color from an sRGB hex
//
// Nothing here uses Math.random; the clock is read only to log timings, never for a pixel.
import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { edgeTable, triTable } from 'three/addons/objects/MarchingCubes.js';
import { rng } from '/tools/webgl_helpers.js';

export { rng };

export const lin = hex => new THREE.Color(hex);

// ---------------------------------------------------------------- sequences

// n points in [0,1)^2 from the R2 sequence, offset and shuffled by the seed so different uses do not correlate.
export function samplePairs(n, seed) {
  const r = rng(seed), g = 1.32471795724474602596, a1 = 1 / g, a2 = 1 / (g * g);
  const ox = r(), oy = r(), pts = [];
  for (let i = 0; i < n; i++) pts.push([(ox + a1 * (i + 1)) % 1, (oy + a2 * (i + 1)) % 1]);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [pts[i], pts[j]] = [pts[j], pts[i]]; }
  return pts;
}

// Unit square to unit disc, area preserving (Shirley).
export function toDisc([u, v]) {
  const a = 2 * u - 1, b = 2 * v - 1;
  if (a === 0 && b === 0) return [0, 0];
  let r, phi;
  if (Math.abs(a) > Math.abs(b)) { r = a; phi = (Math.PI / 4) * (b / a); } else { r = b; phi = Math.PI / 2 - (Math.PI / 4) * (a / b); }
  return [r * Math.cos(phi), r * Math.sin(phi)];
}

// ---------------------------------------------------------------- stage

// msaa: samples per frame. accumulate() already antialiases by jitter, so 0 is right when frames >= 16.
export function createStage({ width, height, msaa = 0 }) {
  const canvas = document.createElement('canvas');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1);
  renderer.setSize(width, height, false);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.sortObjects = true;
  const gl = renderer.getContext();
  const floatBlend = !!gl.getExtension('EXT_color_buffer_float') && !!gl.getExtension('EXT_float_blend');
  const frame = new THREE.WebGLRenderTarget(width, height, { type: THREE.HalfFloatType, samples: msaa, depthBuffer: true,
    colorSpace: THREE.LinearSRGBColorSpace, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter });
  const accum = new THREE.WebGLRenderTarget(width, height, { type: floatBlend ? THREE.FloatType : THREE.HalfFloatType, depthBuffer: false,
    colorSpace: THREE.LinearSRGBColorSpace, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter });
  const out = new THREE.WebGLRenderTarget(width, height, { type: THREE.UnsignedByteType, depthBuffer: false,
    colorSpace: THREE.LinearSRGBColorSpace, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
  return { renderer, gl, width, height, frame, accum, out, floatBlend, msaa, stats: { frames: 0 } };
}

const addMaterial = () => new THREE.ShaderMaterial({
  uniforms: { tex: { value: null }, weight: { value: 1 } },
  vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
  fragmentShader: 'uniform sampler2D tex; uniform float weight; varying vec2 vUv; void main(){ gl_FragColor = vec4(texture2D(tex, vUv).rgb * weight, 1.0); }',
  blending: THREE.CustomBlending, blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
  depthTest: false, depthWrite: false, toneMapped: false,
});

// Average `frames` renders of the scene into stage.accum.
//   aperture   lens radius in world units (0 = pinhole); focus = distance of the sharp plane from the camera
//   passes     [{layers: [0]}, {layers: [1]}]: render calls per frame, each seeing only objects and lights on its
//              layers and sharing one depth buffer. This is how lights are linked to subjects (a rig per pass).
//              Order them near to far so hidden pixels are never shaded, with transparent things in a last pass;
//              {keepShadows: true} reuses the shadow maps an earlier pass drew for the same lights.
//   onFrame    (i, n) => void, called before each frame (rigs move their lights here)
//   clearColor linear THREE.Color behind everything
export async function accumulate(stage, scene, camera, { frames = 16, aperture = 0, focus = 10, passes = [{ layers: [0] }],
  onFrame = null, clearColor = new THREE.Color(0, 0, 0), seed = 1, log = true } = {}) {
  const { renderer, width, height, frame, accum } = stage;
  const quad = new FullScreenQuad(addMaterial());
  const px = samplePairs(frames, seed * 7 + 1), lens = samplePairs(frames, seed * 7 + 2);
  camera.updateMatrixWorld(true);
  camera.updateProjectionMatrix();
  const basePos = camera.position.clone(), baseProj = camera.projectionMatrix.clone();
  const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0), up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
  const savedMask = camera.layers.mask;
  renderer.setRenderTarget(accum); renderer.setClearColor(0x000000, 1); renderer.clear();
  const t0 = performance.now();
  for (let i = 0; i < frames; i++) {
    const jx = frames > 1 ? px[i][0] - 0.5 : 0, jy = frames > 1 ? px[i][1] - 0.5 : 0;
    const [lx, ly] = aperture > 0 ? toDisc(lens[i]).map(v => v * aperture) : [0, 0];
    camera.position.copy(basePos).addScaledVector(right, lx).addScaledVector(up, ly);
    camera.updateMatrixWorld(true);
    const P = camera.projectionMatrix.copy(baseProj), e = P.elements;
    e[8] += (2 * jx) / width - (e[0] * lx) / focus;   // sub-pixel shift, and the shear that keeps the focus plane still
    e[9] += (2 * jy) / height - (e[5] * ly) / focus;
    camera.projectionMatrixInverse.copy(P).invert();
    if (onFrame) onFrame(i, frames);
    renderer.setRenderTarget(frame);
    renderer.setClearColor(clearColor, 1);
    renderer.autoClear = false;
    renderer.clear(true, true, true);
    for (const pass of passes) {
      camera.layers.mask = 0;
      for (const l of pass.layers) camera.layers.enable(l);
      renderer.shadowMap.autoUpdate = !pass.keepShadows;
      renderer.render(scene, camera);
      renderer.shadowMap.autoUpdate = true;
    }
    renderer.setRenderTarget(accum);
    quad.material.uniforms.tex.value = frame.texture;
    quad.material.uniforms.weight.value = 1 / frames;
    quad.render(renderer);
    stage.gl.getError();          // a round trip to the GPU process: the frame is really drawn before the next starts
    stage.stats.frames++;
    if (i === 0 && log) console.log(`first frame ${((performance.now() - t0) / 1000).toFixed(2)} s`);
    await new Promise(r => setTimeout(r, 0));
  }
  if (log) console.log(`${frames} frames ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  camera.layers.mask = savedMask;
  camera.position.copy(basePos); camera.projectionMatrix.copy(baseProj); camera.projectionMatrixInverse.copy(baseProj).invert();
  camera.updateMatrixWorld(true);
  renderer.autoClear = true;
  renderer.setRenderTarget(null);
  quad.dispose();
}

const finishShader = {
  uniforms: { tex: { value: null }, exposure: { value: 1 }, contrast: { value: 1 }, saturation: { value: 1 }, vignette: { value: 0 },
    tone: { value: 1 }, lift: { value: new THREE.Vector3(0, 0, 0) }, gain: { value: new THREE.Vector3(1, 1, 1) }, res: { value: new THREE.Vector2(1, 1) } },
  vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
  fragmentShader: /* glsl */`
    uniform sampler2D tex; uniform float exposure, contrast, saturation, vignette, tone; uniform vec3 lift, gain; uniform vec2 res; varying vec2 vUv;
    // Khronos PBR Neutral: colours below about 0.8 pass unchanged, highlights roll off without a hue shift.
    vec3 neutral(vec3 c) {
      const float startCompression = 0.8 - 0.04, desaturation = 0.15;
      float x = min(c.r, min(c.g, c.b));
      float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
      c -= offset;
      float peak = max(c.r, max(c.g, c.b));
      if (peak < startCompression) return c;
      float d = 1.0 - startCompression;
      float newPeak = 1.0 - d * d / (peak + d - startCompression);
      c *= newPeak / peak;
      float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
      return mix(c, vec3(newPeak), g);
    }
    vec3 toSRGB(vec3 c) { return mix(c * 12.92, 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c)); }
    float hash(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
    void main() {
      vec3 c = max(texture2D(tex, vUv).rgb, vec3(0.0)) * exposure;
      vec2 q = vUv - 0.5;
      c *= 1.0 - vignette * smoothstep(0.25, 0.95, length(q) * 1.4142);
      c = c * gain + lift * (1.0 - c);
      if (tone > 0.5) c = neutral(c); else c = min(c, vec3(1.0));
      float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
      c = mix(vec3(l), c, saturation);
      c = toSRGB(clamp(c, 0.0, 1.0));
      c = mix(vec3(0.5), c, contrast);
      vec2 p = floor(vUv * res);
      float n = hash(p) + hash(p + 17.3) - 1.0;      // triangular dither, fixed per pixel
      gl_FragColor = vec4(clamp(c + n / 255.0, 0.0, 1.0), 1.0);
    }`,
};

// Grade stage.accum (or `source`, a texture) into 8-bit sRGB and return {width, height, data}.
export function finish(stage, { exposure = 1, tone = true, contrast = 1, saturation = 1, vignette = 0, bloom = null,
  lift = [0, 0, 0], gain = [1, 1, 1], source = null } = {}) {
  const { renderer, width, height, accum, out } = stage;
  if (bloom && bloom.strength > 0 && !source) {
    const pass = new UnrealBloomPass(new THREE.Vector2(width, height), bloom.strength, bloom.radius ?? 0.6, bloom.threshold ?? 1.0);
    pass.render(renderer, null, accum, 0, false);
    pass.dispose();
  }
  const mat = new THREE.ShaderMaterial({ ...finishShader, uniforms: THREE.UniformsUtils.clone(finishShader.uniforms), depthTest: false, depthWrite: false, toneMapped: false });
  const u = mat.uniforms;
  u.tex.value = source || accum.texture; u.exposure.value = exposure; u.tone.value = tone ? 1 : 0; u.contrast.value = contrast;
  u.saturation.value = saturation; u.vignette.value = vignette; u.lift.value.set(...lift); u.gain.value.set(...gain); u.res.value.set(width, height);
  const quad = new FullScreenQuad(mat);
  renderer.setRenderTarget(out);
  renderer.autoClear = true;
  quad.render(renderer);
  const buf = new Uint8Array(width * height * 4);
  renderer.readRenderTargetPixels(out, 0, 0, width, height, buf);
  renderer.setRenderTarget(null);
  quad.dispose(); mat.dispose();
  const row = width * 4, data = new Uint8Array(buf.length);
  for (let y = 0; y < height; y++) data.set(buf.subarray((height - 1 - y) * row, (height - y) * row), y * row);
  for (let i = 3; i < data.length; i += 4) data[i] = 255;
  return { width, height, data };
}

// ---------------------------------------------------------------- light

// A three-point rig whose lights only reach objects on `layer` (a number or a list) when the camera renders that layer.
//   target, radius   centre and size of the lit subject: shadow frusta are fitted to this sphere
//   key   {dir, color, intensity, soft}   dir points from the subject to the light; soft = angular radius (radians) of the source
//   sky   {zenith, horizon, intensity}    one shadowed light per frame walks the upper dome: this is the ambient occlusion
//   rim   {dir, color, intensity}         shadowed back light
//   bounce {color, ground, intensity}     unshadowed hemisphere light (ground bounce)
// still: true      the lights never move and their shadow maps are drawn once (far scenery under depth of field)
// rig.frame(i, n) moves the lights for frame i of n; pass it as accumulate()'s onFrame.
export function makeRig(scene, { target = new THREE.Vector3(), radius = 5, layer = 0, seed = 11, key, sky, rim, bounce, mapSize = 2048, casterLayers = null, still = false }) {
  const rig = { lights: [], target: target.clone(), radius };
  const dist = radius * 4;
  const shadowed = (light, size, r = radius) => {
    light.castShadow = true;
    light.shadow.mapSize.set(size, size);
    const c = light.shadow.camera;
    c.left = -r; c.right = r; c.top = r; c.bottom = -r; c.near = dist - r * 1.6; c.far = dist + r * 1.6;
    c.updateProjectionMatrix();
    light.shadow.bias = -0.0004;
    light.shadow.normalBias = (2 * r / size) * 1.5;
    light.shadow.radius = 1.5;
    if (casterLayers) { c.layers.mask = 0; for (const l of casterLayers) c.layers.enable(l); }
  };
  const layers = Array.isArray(layer) ? layer : [layer];
  const onLayers = o => { o.layers.set(layers[0]); for (const l of layers.slice(1)) o.layers.enable(l); };
  const add = light => { onLayers(light); scene.add(light); scene.add(light.target || new THREE.Object3D()); rig.lights.push(light); return light; };
  const place = (light, dir) => { light.target.position.copy(rig.target); light.position.copy(rig.target).addScaledVector(dir, dist); light.target.updateMatrixWorld(); };
  const basis = d => { const a = new THREE.Vector3(0, 1, 0).cross(d); if (a.lengthSq() < 1e-6) a.set(1, 0, 0); a.normalize(); return [a, new THREE.Vector3().crossVectors(d, a)]; };
  if (key) {
    rig.key = add(new THREE.DirectionalLight(key.color ?? '#fff2dc', key.intensity ?? 3));
    rig.keyDir = key.dir.clone().normalize();
    shadowed(rig.key, key.mapSize ?? mapSize, key.radius ?? radius);
    place(rig.key, rig.keyDir);
  }
  if (rim) {
    rig.rim = add(new THREE.DirectionalLight(rim.color ?? '#fff6e6', rim.intensity ?? 6));
    rig.rimDir = rim.dir.clone().normalize();
    shadowed(rig.rim, rim.mapSize ?? mapSize, rim.radius ?? radius);
    place(rig.rim, rig.rimDir);
  }
  if (sky) {
    rig.sky = add(new THREE.DirectionalLight('#ffffff', sky.intensity ?? 1));
    shadowed(rig.sky, sky.mapSize ?? Math.min(mapSize, 2048), sky.radius ?? radius);
    rig.skyZenith = lin(sky.zenith ?? '#bcd6ff'); rig.skyHorizon = lin(sky.horizon ?? '#fff1dc');
    rig.skyIntensity = sky.intensity ?? 1;
    place(rig.sky, new THREE.Vector3(0, 1, 0));
  }
  if (bounce) {
    rig.bounce = new THREE.HemisphereLight(bounce.color ?? '#ffffff', bounce.ground ?? '#e9c98a', bounce.intensity ?? 0.3);
    onLayers(rig.bounce); scene.add(rig.bounce); rig.lights.push(rig.bounce);
  }
  let pts = null, n0 = 0;
  rig.frame = (i, n) => {
    if (n !== n0) { n0 = n; pts = { key: samplePairs(n, seed * 13 + 1), sky: samplePairs(n, seed * 13 + 2), rim: samplePairs(n, seed * 13 + 3) }; }
    if (rig.key) {
      const [a, b] = basis(rig.keyDir), [dx, dy] = n > 1 ? toDisc(pts.key[i]) : [0, 0], s = Math.tan(key.soft ?? 0.03);
      place(rig.key, rig.keyDir.clone().addScaledVector(a, dx * s).addScaledVector(b, dy * s).normalize());
    }
    if (rig.rim) {
      const [a, b] = basis(rig.rimDir), [dx, dy] = n > 1 ? toDisc(pts.rim[i]) : [0, 0], s = Math.tan(rim.soft ?? 0.05);
      place(rig.rim, rig.rimDir.clone().addScaledVector(a, dx * s).addScaledVector(b, dy * s).normalize());
    }
    if (rig.sky) {
      // uniform over the dome down to a little below the horizon; the colour follows the height
      const [u, v] = n > 1 ? pts.sky[i] : [0.5, 0.25];
      const low = sky.low ?? -0.15, y = low + (1 - low) * u, r = Math.sqrt(Math.max(0, 1 - y * y)), phi = 2 * Math.PI * v + (sky.turn ?? 0);
      place(rig.sky, new THREE.Vector3(r * Math.cos(phi), y, r * Math.sin(phi)));
      rig.sky.color.copy(rig.skyHorizon).lerp(rig.skyZenith, Math.max(0, y));
      rig.sky.intensity = rig.skyIntensity;
    }
  };
  rig.frame(0, 1);
  if (still) {
    for (const l of rig.lights) if (l.castShadow) { l.shadow.autoUpdate = false; l.shadow.needsUpdate = true; l.shadow.radius = 2.5; }
    rig.frame = () => {};
  }
  return rig;
}

// A prefiltered environment for reflections: a vertical gradient plus soft light cards.
//   cards: [{dir: Vector3, size, color, intensity}]  (dir from the centre toward the card)
export function makeEnvironment(renderer, { top = '#bcd6ff', horizon = '#fff1dc', bottom = '#e9c98a', intensity = 1, cards = [] } = {}) {
  const env = new THREE.Scene();
  const dome = new THREE.Mesh(new THREE.SphereGeometry(50, 48, 24), new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false,
    uniforms: { top: { value: lin(top).multiplyScalar(intensity) }, horizon: { value: lin(horizon).multiplyScalar(intensity) }, bottom: { value: lin(bottom).multiplyScalar(intensity) } },
    vertexShader: 'varying vec3 vDir; void main(){ vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform vec3 top, horizon, bottom; varying vec3 vDir; void main(){ float y = normalize(vDir).y; vec3 c = y > 0.0 ? mix(horizon, top, pow(y, 0.6)) : mix(horizon, bottom, pow(-y, 0.5)); gl_FragColor = vec4(c, 1.0); }',
  }));
  env.add(dome);
  for (const c of cards) {
    const m = new THREE.Mesh(new THREE.CircleGeometry(c.size ?? 6, 40), new THREE.MeshBasicMaterial({ color: lin(c.color ?? '#ffffff').multiplyScalar(c.intensity ?? 4), side: THREE.DoubleSide }));
    if (c.aspect) m.scale.set(c.aspect, 1, 1);
    m.position.copy(c.dir).normalize().multiplyScalar(c.dist ?? 20);
    m.lookAt(0, 0, 0);
    env.add(m);
  }
  const pmrem = new THREE.PMREMGenerator(renderer);
  const tex = pmrem.fromScene(env, 0.02, 0.1, 100).texture;
  pmrem.dispose();
  env.traverse(o => { if (o.isMesh) { o.geometry.dispose(); o.material.dispose(); } });
  return tex;
}

// ---------------------------------------------------------------- material

// Extend a lit material (Standard/Physical/Lambert/Toon) in the shader:
//   translucency  [r,g,b] or number: light arriving on the far side shows through (petals, wings, leaves, hair)
//   keepSpecular  true: highlights stay opaque on a mostly clear surface (wing membrane); sets premultiplied blending
//   specClamp     number: cap on a frame's direct highlight. The sky light moves every frame, so on a glossy surface
//                 each frame has a tiny, enormously bright highlight somewhere else; unclamped they average to
//                 sparkles and flood the bloom (the same reason path tracers clamp fireflies)
export function patchMaterial(mat, { translucency = null, keepSpecular = false, specClamp = null } = {}) {
  const tr = translucency == null ? null : (Array.isArray(translucency) ? translucency : [translucency, translucency, translucency]);
  const key = `kit:${tr ? tr.join(',') : '-'}:${keepSpecular ? 1 : 0}:${specClamp ?? '-'}`;
  const prev = mat.onBeforeCompile;
  mat.onBeforeCompile = (shader, renderer) => {
    if (prev) prev(shader, renderer);
    if (tr) {
      shader.uniforms.kitTransl = { value: new THREE.Vector3(...tr) };
      shader.fragmentShader = shader.fragmentShader
        .replace('void main() {', 'uniform vec3 kitTransl;\nvoid main() {')
        .replace('#include <lights_fragment_end>', /* glsl */`#include <lights_fragment_end>
        #if NUM_DIR_LIGHTS > 0
        for (int kI = 0; kI < NUM_DIR_LIGHTS; kI++) {
          vec3 kL = directionalLights[kI].direction;
          float kBack = saturate(dot(-geometryNormal, kL) * 0.8 + 0.2);
          float kThrough = pow(saturate(dot(geometryViewDir, -kL)), 3.0);
          reflectedLight.directDiffuse += kitTransl * diffuseColor.rgb * directionalLights[kI].color * (kBack * (0.35 + 0.65 * kThrough)) * RECIPROCAL_PI;
        }
        #endif`);
    }
    if (specClamp != null) {
      shader.fragmentShader = shader.fragmentShader.replace('#include <lights_fragment_maps>', /* glsl */`
        reflectedLight.directSpecular = min(reflectedLight.directSpecular, vec3(${specClamp.toFixed(3)}));
        #ifdef USE_CLEARCOAT
          clearcoatSpecularDirect = min(clearcoatSpecularDirect, vec3(${specClamp.toFixed(3)}));
        #endif
        #include <lights_fragment_maps>`);
    }
    if (keepSpecular) {
      shader.fragmentShader = shader.fragmentShader.replace('#include <opaque_fragment>', /* glsl */`
        float kSpec = max(totalSpecular.r, max(totalSpecular.g, totalSpecular.b));
        float kA = clamp(diffuseColor.a + 0.3 * pow(1.0 - abs(dot(normal, geometryViewDir)), 3.0), 0.0, 1.0);   // a film is more visible edge-on
        gl_FragColor = vec4((totalDiffuse + totalEmissiveRadiance) * kA + totalSpecular, clamp(kA + kSpec * 0.6, 0.0, 1.0));`);
    }
  };
  const prevKey = mat.customProgramCacheKey ? mat.customProgramCacheKey.bind(mat) : () => '';
  mat.customProgramCacheKey = () => prevKey() + key;
  if (keepSpecular) {
    mat.transparent = true; mat.blending = THREE.CustomBlending; mat.blendEquation = THREE.AddEquation;
    mat.blendSrc = THREE.OneFactor; mat.blendDst = THREE.OneMinusSrcAlphaFactor;
    mat.blendSrcAlpha = THREE.OneFactor; mat.blendDstAlpha = THREE.OneMinusSrcAlphaFactor;
  }
  mat.needsUpdate = true;
  return mat;
}

// ---------------------------------------------------------------- geometry

// A polyline with its corners rounded (quadratic arcs of reach r), as dense points. r may be an array per corner.
export function roundedPath(points, r = 0.1, step = 0.03) {
  const P = points.map(p => p.clone()), out = [];
  const line = (a, b) => { const n = Math.max(1, Math.ceil(a.distanceTo(b) / step)); for (let i = 0; i < n; i++) out.push(a.clone().lerp(b, i / n)); };
  let prev = P[0];
  for (let i = 1; i < P.length - 1; i++) {
    const a = P[i - 1], b = P[i], c = P[i + 1], ri = Array.isArray(r) ? r[i - 1] : r;
    const d1 = Math.min(ri, a.distanceTo(b) * 0.45), d2 = Math.min(ri, b.distanceTo(c) * 0.45);
    const s = b.clone().add(a.clone().sub(b).setLength(d1)), e = b.clone().add(c.clone().sub(b).setLength(d2));
    line(prev, s);
    const n = Math.max(3, Math.ceil((d1 + d2) / step) + 2);
    for (let k = 0; k < n; k++) { const t = k / n, u = 1 - t; out.push(new THREE.Vector3().addScaledVector(s, u * u).addScaledVector(b, 2 * u * t).addScaledVector(e, t * t)); }
    prev = e;
  }
  line(prev, P[P.length - 1]);
  out.push(P[P.length - 1].clone());
  return out;
}

// Sweep an elliptical section along dense points. radius: number | t => number | t => [ra, rb] (t = arc fraction 0..1).
// The section's `ra` axis starts along `ref` and is carried without twist. Ends get round caps.
export function sweep(path, radius, { radial = 12, ref = new THREE.Vector3(0, 1, 0), caps = true, capRings = 4 } = {}) {
  const n = path.length, len = [0];
  for (let i = 1; i < n; i++) len.push(len[i - 1] + path[i].distanceTo(path[i - 1]));
  const total = len[n - 1] || 1;
  const rad = t => { const v = typeof radius === 'function' ? radius(t) : radius; return Array.isArray(v) ? v : [v, v]; };
  const tan = i => path[Math.min(n - 1, i + 1)].clone().sub(path[Math.max(0, i - 1)]).normalize();
  const pos = [], uv = [], idx = [];
  let T = tan(0), N = ref.clone().addScaledVector(T, -ref.dot(T));
  if (N.lengthSq() < 1e-8) N = new THREE.Vector3(1, 0, 0).addScaledVector(T, -T.x);
  N.normalize();
  const rings = [];
  const ring = (c, Nv, Bv, ra, rb, v) => {
    const start = pos.length / 3;
    for (let k = 0; k < radial; k++) { const a = (k / radial) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a);
      pos.push(c.x + Nv.x * ca * ra + Bv.x * sa * rb, c.y + Nv.y * ca * ra + Bv.y * sa * rb, c.z + Nv.z * ca * ra + Bv.z * sa * rb); uv.push(v, k / radial); }
    rings.push(start);
  };
  const frames = [];
  for (let i = 0; i < n; i++) {
    const Ti = tan(i);
    N.addScaledVector(Ti, -N.dot(Ti)).normalize();
    frames.push({ T: Ti, N: N.clone(), B: new THREE.Vector3().crossVectors(Ti, N).normalize() });
  }
  if (caps) { const [ra, rb] = rad(0), f = frames[0], r0 = Math.min(ra, rb);
    for (let k = capRings; k >= 1; k--) { const a = (k / capRings) * Math.PI / 2, s = Math.cos(a); ring(path[0].clone().addScaledVector(f.T, -Math.sin(a) * r0), f.N, f.B, Math.max(ra * s, 1e-4), Math.max(rb * s, 1e-4), 0); } }
  for (let i = 0; i < n; i++) { const [ra, rb] = rad(len[i] / total), f = frames[i]; ring(path[i], f.N, f.B, ra, rb, len[i] / total); }
  if (caps) { const [ra, rb] = rad(1), f = frames[n - 1], r0 = Math.min(ra, rb);
    for (let k = 1; k <= capRings; k++) { const a = (k / capRings) * Math.PI / 2, s = Math.cos(a); ring(path[n - 1].clone().addScaledVector(f.T, Math.sin(a) * r0), f.N, f.B, Math.max(ra * s, 1e-4), Math.max(rb * s, 1e-4), 1); } }
  for (let r = 0; r < rings.length - 1; r++) for (let k = 0; k < radial; k++) {
    const a = rings[r] + k, b = rings[r] + (k + 1) % radial, c = rings[r + 1] + k, d = rings[r + 1] + (k + 1) % radial;
    idx.push(a, b, c, b, d, c);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

// Marching cubes over a signed distance function (negative inside). Vertices are shared; normals come from the
// field's gradient, so shading is smooth whatever the cell size. bounds = [[x0,y0,z0],[x1,y1,z1]].
export function meshSDF(sdf, bounds, cell) {
  const [lo, hi] = bounds;
  const nx = Math.ceil((hi[0] - lo[0]) / cell), ny = Math.ceil((hi[1] - lo[1]) / cell), nz = Math.ceil((hi[2] - lo[2]) / cell);
  const sx = nx + 1, sy = ny + 1, sxy = sx * sy;
  const val = new Float32Array(sx * sy * (nz + 1));
  for (let k = 0, q = 0; k <= nz; k++) for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++, q++) val[q] = sdf(lo[0] + i * cell, lo[1] + j * cell, lo[2] + k * cell);
  const edgeVert = new Int32Array(val.length * 3).fill(-1);
  const pos = [], idx = [];
  const corner = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
  const edges = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
  const vertOn = (i, j, k, e) => {
    const [a, b] = edges[e], ca = corner[a], cb = corner[b];
    const ax = i + ca[0], ay = j + ca[1], az = k + ca[2], bx = i + cb[0], by = j + cb[1], bz = k + cb[2];
    const qa = ax + ay * sx + az * sxy, qb = bx + by * sx + bz * sxy;
    const axis = ca[0] !== cb[0] ? 0 : (ca[1] !== cb[1] ? 1 : 2), key = Math.min(qa, qb) * 3 + axis;
    if (edgeVert[key] >= 0) return edgeVert[key];
    const va = val[qa], vb = val[qb], t = va / (va - vb);
    pos.push(lo[0] + (ax + (bx - ax) * t) * cell, lo[1] + (ay + (by - ay) * t) * cell, lo[2] + (az + (bz - az) * t) * cell);
    return (edgeVert[key] = pos.length / 3 - 1);
  };
  const ev = new Int32Array(12);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    let ci = 0;
    for (let c = 0; c < 8; c++) if (val[i + corner[c][0] + (j + corner[c][1]) * sx + (k + corner[c][2]) * sxy] < 0) ci |= 1 << c;
    const bits = edgeTable[ci];
    if (!bits) continue;
    for (let e = 0; e < 12; e++) if (bits & (1 << e)) ev[e] = vertOn(i, j, k, e);
    for (let t = ci * 16; triTable[t] !== -1; t += 3) idx.push(ev[triTable[t]], ev[triTable[t + 2]], ev[triTable[t + 1]]);
  }
  const nrm = new Float32Array(pos.length), h = cell * 0.35;
  for (let v = 0; v < pos.length; v += 3) {
    const x = pos[v], y = pos[v + 1], z = pos[v + 2];
    const gx = sdf(x + h, y, z) - sdf(x - h, y, z), gy = sdf(x, y + h, z) - sdf(x, y - h, z), gz = sdf(x, y, z + h) - sdf(x, y, z - h);
    const l = Math.hypot(gx, gy, gz) || 1;
    nrm[v] = gx / l; nrm[v + 1] = gy / l; nrm[v + 2] = gz / l;
  }
  // make the winding agree with the gradient
  if (idx.length) {
    const a = idx[0] * 3, b = idx[1] * 3, c = idx[2] * 3;
    const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2], vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
    const fx = uy * vz - uz * vy, fy = uz * vx - ux * vz, fz = ux * vy - uy * vx;
    if (fx * nrm[a] + fy * nrm[a + 1] + fz * nrm[a + 2] < 0) for (let t = 0; t < idx.length; t += 3) { const s = idx[t + 1]; idx[t + 1] = idx[t + 2]; idx[t + 2] = s; }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
  g.setIndex(idx);
  return g;
}

// Seeded samples on a mesh surface. density(p, n) = samples per unit area at that place. Returns [{p, n}].
export function scatterOnMesh(geometry, density, rand) {
  const pos = geometry.attributes.position, nor = geometry.attributes.normal, index = geometry.index;
  const out = [], a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), na = new THREE.Vector3(), nb = new THREE.Vector3(), nc = new THREE.Vector3();
  const mid = new THREE.Vector3(), nm = new THREE.Vector3(), ab = new THREE.Vector3(), ac = new THREE.Vector3();
  const tris = index ? index.count / 3 : pos.count / 3;
  for (let t = 0; t < tris; t++) {
    const i0 = index ? index.getX(t * 3) : t * 3, i1 = index ? index.getX(t * 3 + 1) : t * 3 + 1, i2 = index ? index.getX(t * 3 + 2) : t * 3 + 2;
    a.fromBufferAttribute(pos, i0); b.fromBufferAttribute(pos, i1); c.fromBufferAttribute(pos, i2);
    na.fromBufferAttribute(nor, i0); nb.fromBufferAttribute(nor, i1); nc.fromBufferAttribute(nor, i2);
    const area = ab.subVectors(b, a).cross(ac.subVectors(c, a)).length() * 0.5;
    mid.copy(a).add(b).add(c).multiplyScalar(1 / 3); nm.copy(na).add(nb).add(nc).normalize();
    const want = area * density(mid, nm);
    let count = Math.floor(want); if (rand() < want - count) count++;
    for (let k = 0; k < count; k++) {
      let u = rand(), v = rand(); if (u + v > 1) { u = 1 - u; v = 1 - v; }
      const w = 1 - u - v;
      out.push({ p: new THREE.Vector3().addScaledVector(a, w).addScaledVector(b, u).addScaledVector(c, v),
        n: new THREE.Vector3().addScaledVector(na, w).addScaledVector(nb, u).addScaledVector(nc, v).normalize() });
    }
  }
  return out;
}

// A soft dot as an alpha texture (pollen dust, blush), drawn once on a canvas.
export function canvasTexture(size, draw, { srgb = true } = {}) {
  const c = document.createElement('canvas'); c.width = size[0]; c.height = size[1];
  draw(c.getContext('2d'), size[0], size[1]);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  t.anisotropy = 8; t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter;
  return t;
}
