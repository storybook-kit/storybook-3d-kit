// toon.js: a reusable cel-shaded look for any three.js scene (three r187, WebGLRenderer).
//
// API
//   toonify(root, options) -> handle
//     Replaces every lit material under `root` (Standard, Physical, Lambert, Phong) with a MeshToonMaterial that
//     keeps its colour, map, vertex colours, alpha and side, shaded in hard steps; and gives every opaque mesh an
//     inverted-hull outline (a back-faced copy pushed out along its normals by a width in pixels).
//     options
//       steps          3 | 4 | [levels...]  brightness of each band, dark to light (default 3 = [0.48, 0.78, 1]).
//                      A level may exceed 1 (an over-bright top band): the ramp is a float texture, nothing wraps
//       shadowTint     colour the dark bands lean toward (default '#7a6a9c', a cool violet); null = plain grey steps
//       outline        false to skip outlines (default true)
//       outlineColor   default '#4a2f1c' (warm dark brown)
//       outlineWidth   pixels at the output resolution (default 3)
//       resolution     [width, height] of the render in pixels (needed for the pixel width)
//       maxWorldWidth  0 = off; otherwise the outline never gets thicker than this in world units (far objects)
//       depthBias      how far the hull sits behind its surface, in outline widths (default 0.3). It hides hull
//                      triangles that the push has flipped over on a dense mesh; raise it (0.5 to 1) if dashes
//                      remain, lower it if outlines thin where one part meets another (an eye in its socket).
//                      Known limit: on a fine mesh (cells well under the outline width) a part seen end-on, such
//                      as a tail root from behind, can still draw a knot of short arcs; a coarser mesh for the
//                      outlined body (or userData.toon.width < 1 on that part) draws one clean tick instead
//       facingFade     [start, end] of normal.view: the push fades to nothing on vertices that face the camera
//                      (default [0.35, 0.85]); false = push every vertex the full width
//       smooth         true: average normals over coincident vertices for the hull, so hard-edged meshes (boxes)
//                      do not split at their corners (default false; meshes with smooth normals do not need it)
//       shadowIntensity  0..1 for every shadow-casting light (default 0.9 x (1 - darkest level)), so a cast
//                      shadow lands near the tone of the dark band instead of going black; false = leave lights alone
//       lights         where to find those lights when they are not under root: an Object3D (usually the scene)
//                      to search, or an array of lights. Lights under root are always included
//     handle: { materials, outlines, gradientMap, stats, setResolution(w, h), setOutline({color, width}), restore() }
//     Per object or per material, userData.toon = { keep: true }      leave it exactly as it is
//                                               = { outline: false }  no hull (decals, flat cards, hair)
//                                               = { width: 0.6 }      scale this object's outline
//                                               = { color: '#...' }   override the toon colour
//                                               = { smooth: true }    as options.smooth, for this object
//                                               = { flat: true }      drop the source material's normal map
//                                               = { edges: true|false }  force in / out of the edge pass below
//     Instanced and skinned meshes get instanced / skinned hulls. Transparent materials get no hull unless
//     userData.toon.outline === true. ShaderMaterial and MeshBasicMaterial are left alone.
//
//   makeGradientMap(steps | levels, shadowTint) -> THREE.DataTexture (float RGBA, NearestFilter), usable as any
//     MeshToonMaterial.gradientMap. With a tint the ramp is coloured; toonify patches its materials to read RGB
//     (a stock MeshToonMaterial reads only the red channel). Levels are clamped at 0 and may exceed 1.
//
//   renderEdges(stage, scene, camera, options) -> THREE.Texture
//     Optional post pass: draws lines where depth or normals jump (inner creases, overlapping parts, flat cards
//     such as wings that a hull cannot outline) over stage.accum (see kit.js) and returns the result; hand it to
//     kit.finish({source}). options: layers [..], color, width (px), strength 0..1, depthThreshold, normalThreshold.
//     It only needs stage = {renderer, width, height, accum}; edgeMask(stage, scene, camera, options) returns the
//     bare mask render target (twice the output size, white = line). Hulls, unlit materials and transparent
//     meshes stay out of the pass; a transparent mesh joins it with userData.toon.edges = true (Clover's wings).
//
// Mesh density and the hull
//   The hull moves each vertex a fixed number of pixels along its normal as seen on screen. Where the mesh is finer
//   than that push and the surface is concave toward the camera (a neck, a tail root), neighbouring vertices cross
//   and small hull triangles flip to face the viewer: dark dashes inside the form. Two things now prevent it: the
//   push fades out on camera-facing vertices (facingFade), and the hull sits a little behind its surface
//   (depthBias). As guidance, keep triangle edges on screen no smaller than about a third of outlineWidth in
//   concave areas, use maxWorldWidth so the push cannot exceed the size of small features, and prefer smooth
//   (averaged) normals: split normals open gaps in the hull at hard edges.
//
// Typical use
//   const toon = toonify(scene, { steps: 3, outlineWidth: 3, resolution: [width, height] });
//   renderer.render(scene, camera);         // or kit.accumulate(...) for jittered antialiasing
//   toon.restore();                         // back to the original materials
import * as THREE from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';

const LEVELS = { 2: [0.55, 1], 3: [0.48, 0.78, 1], 4: [0.4, 0.62, 0.84, 1] };

export function makeGradientMap(steps = 3, shadowTint = null) {
  const levels = Array.isArray(steps) ? steps : (LEVELS[steps] || LEVELS[3]);
  const n = levels.length, data = new Float32Array(n * 4), tint = shadowTint ? new THREE.Color(shadowTint) : null;   // tint stays in sRGB numbers: it is a multiplier
  const peak = tint ? Math.max(tint.r, tint.g, tint.b, 1e-6) : 1;
  for (let i = 0; i < n; i++) {
    const l = Math.max(0, levels[i]), k = tint ? Math.min(1, Math.max(0, 1 - l)) * 0.9 : 0;      // the tint fades out toward the light band
    const c = tint ? [l * (1 - k + k * tint.r / peak), l * (1 - k + k * tint.g / peak), l * (1 - k + k * tint.b / peak)] : [l, l, l];
    data.set([c[0], c[1], c[2], 1], i * 4);
  }
  // a float ramp: levels above 1 stay above 1 (an 8-bit ramp would wrap them to dark values)
  const t = new THREE.DataTexture(data, n, 1, THREE.RGBAFormat, THREE.FloatType);
  t.minFilter = t.magFilter = THREE.NearestFilter; t.generateMipmaps = false; t.colorSpace = THREE.NoColorSpace; t.needsUpdate = true;
  t.userData.levels = levels;
  return t;
}

// the stock ramp reads one channel; this reads the coloured ramp
const RAMP_CHUNK = /* glsl */`
#ifdef USE_GRADIENTMAP
  uniform sampler2D gradientMap;
#endif
vec3 getGradientIrradiance( vec3 normal, vec3 lightDirection ) {
  float dotNL = dot( normal, lightDirection );
  vec2 coord = vec2( dotNL * 0.5 + 0.5, 0.0 );
  #ifdef USE_GRADIENTMAP
    return texture2D( gradientMap, coord ).rgb;
  #else
    vec2 fw = fwidth( coord ) * 0.5;
    return mix( vec3( 0.7 ), vec3( 1.0 ), smoothstep( 0.7 - fw.x, 0.7 + fw.x, coord.x ) );
  #endif
}`;

function toonMaterial(src, gradientMap, override) {
  const m = new THREE.MeshToonMaterial({ gradientMap });
  m.name = src.name ? `${src.name}-toon` : 'toon';
  m.color.copy(override && override.color ? new THREE.Color(override.color) : (src.color || new THREE.Color(1, 1, 1)));
  if (override && override.color) m.vertexColors = false; else m.vertexColors = !!src.vertexColors;
  m.map = override && override.color ? null : (src.map || null);
  m.alphaMap = src.alphaMap || null; m.alphaTest = src.alphaTest || 0;
  m.transparent = src.transparent; m.opacity = src.opacity; m.side = src.side;
  m.depthWrite = src.depthWrite; m.depthTest = src.depthTest;
  m.polygonOffset = src.polygonOffset; m.polygonOffsetFactor = src.polygonOffsetFactor; m.polygonOffsetUnits = src.polygonOffsetUnits;
  if (src.emissive) { m.emissive.copy(src.emissive); m.emissiveIntensity = src.emissiveIntensity ?? 1; m.emissiveMap = src.emissiveMap || null; }
  if (src.normalMap && !(override && override.flat)) { m.normalMap = src.normalMap; m.normalScale.copy(src.normalScale); }
  m.onBeforeCompile = shader => { shader.fragmentShader = shader.fragmentShader.replace('#include <gradientmap_pars_fragment>', RAMP_CHUNK); };
  m.customProgramCacheKey = () => 'toon-rgb-ramp';
  m.userData = { ...src.userData, toonSource: src };
  return m;
}

function outlineMaterial({ color, width, resolution, maxWorldWidth, depthBias, facingFade }) {
  return new THREE.ShaderMaterial({
    name: 'toon-outline', side: THREE.BackSide, toneMapped: false,
    uniforms: { outlineColor: { value: new THREE.Color(color) }, outlineWidth: { value: width }, resolution: { value: new THREE.Vector2(...resolution) }, maxWorldWidth: { value: maxWorldWidth },
      depthBias: { value: depthBias }, facingFade: { value: new THREE.Vector2(...(facingFade || [2, 3])) } },
    vertexShader: /* glsl */`
      #include <common>
      #include <batching_pars_vertex>
      #include <morphtarget_pars_vertex>
      #include <skinning_pars_vertex>
      uniform float outlineWidth, maxWorldWidth, depthBias; uniform vec2 resolution, facingFade;
      void main() {
        #include <batching_vertex>
        #include <beginnormal_vertex>
        #include <morphinstance_vertex>
        #include <morphnormal_vertex>
        #include <skinbase_vertex>
        #include <skinnormal_vertex>
        #include <defaultnormal_vertex>
        #ifdef FLIP_SIDED
          transformedNormal = - transformedNormal;
        #endif
        #include <begin_vertex>
        #include <morphtarget_vertex>
        #include <skinning_vertex>
        #include <project_vertex>
        vec3 nView = normalize( transformedNormal );
        bool persp = isPerspectiveMatrix( projectionMatrix );
        vec3 toEye = persp ? normalize( - mvPosition.xyz ) : vec3( 0.0, 0.0, 1.0 );
        float worldPerPx = ( persp ? - mvPosition.z : 1.0 ) / ( projectionMatrix[1][1] * resolution.y * 0.5 );
        float px = outlineWidth;
        if ( maxWorldWidth > 0.0 ) px = min( px, maxWorldWidth / worldPerPx );
        // sit a little behind the surface, so hull triangles the push has flipped stay hidden
        vec4 mvBack = vec4( mvPosition.xyz - toEye * px * worldPerPx * depthBias, 1.0 );
        gl_Position = projectionMatrix * mvBack;
        // no push where the surface faces the viewer: only silhouette vertices need to move
        px *= 1.0 - smoothstep( facingFade.x, facingFade.y, dot( nView, toEye ) );
        vec2 dir = ( projectionMatrix * vec4( nView, 0.0 ) ).xy;
        float len = length( dir );
        dir = len > 1e-6 ? dir / len : vec2( 0.0 );
        gl_Position.xy += dir * px * 2.0 / resolution * gl_Position.w;
      }`,
    fragmentShader: 'uniform vec3 outlineColor; void main(){ gl_FragColor = vec4(outlineColor, 1.0); }',
  });
}

// A copy of the geometry whose normals are averaged over vertices at the same place.
function smoothedCopy(geometry) {
  const g = geometry.clone(), pos = g.attributes.position, nor = g.attributes.normal;
  if (!nor) { g.computeVertexNormals(); return g; }
  const sums = new Map(), key = i => `${Math.round(pos.getX(i) * 1e4)},${Math.round(pos.getY(i) * 1e4)},${Math.round(pos.getZ(i) * 1e4)}`;
  for (let i = 0; i < pos.count; i++) { const k = key(i), s = sums.get(k) || [0, 0, 0]; s[0] += nor.getX(i); s[1] += nor.getY(i); s[2] += nor.getZ(i); sums.set(k, s); }
  const out = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) { const s = sums.get(key(i)), l = Math.hypot(s[0], s[1], s[2]) || 1; out.set([s[0] / l, s[1] / l, s[2] / l], i * 3); }
  g.setAttribute('normal', new THREE.BufferAttribute(out, 3));
  return g;
}

const isLit = m => m && (m.isMeshStandardMaterial || m.isMeshLambertMaterial || m.isMeshPhongMaterial) && !m.isMeshToonMaterial;

export function toonify(root, { steps = 3, shadowTint = '#7a6a9c', outline = true, outlineColor = '#4a2f1c', outlineWidth = 3, resolution = [1024, 1024],
  maxWorldWidth = 0, depthBias = 0.3, facingFade = [0.35, 0.85], smooth = false, shadowIntensity = null, lights: extraLights = null } = {}) {
  const gradientMap = makeGradientMap(steps, shadowTint);
  const levels = gradientMap.userData.levels;
  const cache = new Map(), swapped = [], outlines = [], outlineMats = new Map(), lights = [];
  const convert = (src, flags) => {
    if (!isLit(src) || (src.userData.toon && src.userData.toon.keep)) return src;
    const k = src.uuid + (flags.color || '');
    if (!cache.has(k)) cache.set(k, toonMaterial(src, gradientMap, { ...(src.userData.toon || {}), ...flags }));
    return cache.get(k);
  };
  const hullMaterial = scale => {
    if (!outlineMats.has(scale)) outlineMats.set(scale, outlineMaterial({ color: outlineColor, width: outlineWidth * scale, resolution, maxWorldWidth, depthBias, facingFade }));
    return outlineMats.get(scale);
  };
  const meshes = [];
  root.traverse(o => { if (o.isMesh && !o.userData.toonOutline) meshes.push(o); if (o.isLight && o.castShadow) lights.push(o); });
  for (const o of meshes) {
    const of = o.userData.toon || {};
    if (of.keep) continue;
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    const mf = (mats[0] && mats[0].userData.toon) || {};
    if (mats.every(m => !isLit(m) || (m.userData.toon && m.userData.toon.keep))) continue;
    const flags = { ...mf, ...of };
    const next = mats.map(m => convert(m, flags));
    swapped.push([o, o.material]);
    o.material = Array.isArray(o.material) ? next : next[0];
    const wantsHull = outline && flags.outline !== false && (flags.outline === true || !mats[0].transparent) && o.geometry.attributes.normal;
    if (!wantsHull) continue;
    const geo = (smooth || flags.smooth) ? smoothedCopy(o.geometry) : o.geometry, mat = hullMaterial(flags.width ?? 1);
    let hull;
    if (o.isInstancedMesh) { hull = new THREE.InstancedMesh(geo, mat, o.count); hull.instanceMatrix = o.instanceMatrix; hull.count = o.count; }
    else if (o.isSkinnedMesh) { hull = new THREE.SkinnedMesh(geo, mat); hull.bind(o.skeleton, o.bindMatrix); }
    else hull = new THREE.Mesh(geo, mat);
    hull.name = `${o.name || 'mesh'}-outline`; hull.userData.toonOutline = true;
    hull.layers.mask = o.layers.mask; hull.castShadow = false; hull.receiveShadow = false; hull.frustumCulled = o.frustumCulled;
    hull.renderOrder = o.renderOrder;
    o.add(hull); outlines.push(hull);
  }
  if (extraLights) {
    const add = o => { if (o && o.isLight && o.castShadow && !lights.includes(o)) lights.push(o); };
    if (Array.isArray(extraLights)) extraLights.forEach(add); else extraLights.traverse(add);
  }
  const si = shadowIntensity === false ? null : Math.min(1, Math.max(0, shadowIntensity ?? (1 - levels[0]) * 0.9));
  const savedShadow = si == null ? [] : lights.map(l => [l, l.shadow.intensity]);
  for (const [l] of savedShadow) l.shadow.intensity = si;
  return {
    materials: [...cache.values()], outlines, gradientMap,
    stats: { toon_materials: cache.size, outlines: outlines.length, steps: levels.length, shadow_lights: savedShadow.length },
    setResolution(w, h) { for (const m of outlineMats.values()) m.uniforms.resolution.value.set(w, h); },
    setOutline({ color, width } = {}) {
      for (const [scale, m] of outlineMats) { if (color) m.uniforms.outlineColor.value.set(color); if (width != null) m.uniforms.outlineWidth.value = width * scale; }
    },
    restore() {
      for (const [o, m] of swapped) o.material = m;
      for (const h of outlines) { h.parent && h.parent.remove(h); }
      for (const [l, v] of savedShadow) l.shadow.intensity = v;
      for (const m of cache.values()) m.dispose();
      for (const m of outlineMats.values()) m.dispose();
      gradientMap.dispose();
    },
  };
}

// ---------------------------------------------------------------- depth / normal edge pass

const edgeShader = {
  vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
  fragmentShader: /* glsl */`
    #include <packing>
    uniform sampler2D tNormal, tDepth; uniform vec2 texel; uniform float near, far, width, depthThreshold, normalThreshold; varying vec2 vUv;
    float viewZ(vec2 uv) { return -perspectiveDepthToViewZ(texture2D(tDepth, uv).x, near, far); }
    vec3 nrm(vec2 uv) { return normalize(texture2D(tNormal, uv).xyz * 2.0 - 1.0); }
    void main() {
      vec2 o = texel * width;
      float d0 = viewZ(vUv + o * vec2(-1.0, -1.0)), d1 = viewZ(vUv + o * vec2(1.0, 1.0)), d2 = viewZ(vUv + o * vec2(-1.0, 1.0)), d3 = viewZ(vUv + o * vec2(1.0, -1.0));
      float dmin = min(min(d0, d1), min(d2, d3));
      float de = (abs(d0 - d1) + abs(d2 - d3)) / dmin;
      vec3 n0 = nrm(vUv + o * vec2(-1.0, -1.0)), n1 = nrm(vUv + o * vec2(1.0, 1.0)), n2 = nrm(vUv + o * vec2(-1.0, 1.0)), n3 = nrm(vUv + o * vec2(1.0, -1.0));
      float ne = (1.0 - dot(n0, n1)) + (1.0 - dot(n2, n3));
      float e = max(smoothstep(depthThreshold, depthThreshold * 2.0, de), smoothstep(normalThreshold, normalThreshold * 1.8, ne));
      gl_FragColor = vec4(vec3(e), 1.0);
    }`,
};

// The edge mask (white = line) as a texture, from a normal + depth prepass at twice the output size.
export function edgeMask(stage, scene, camera, { layers = [0], width = 1.5, depthThreshold = 0.012, normalThreshold = 0.5 } = {}) {
  const { renderer } = stage, W = stage.width * 2, H = stage.height * 2;
  const pre = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, depthBuffer: true, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
  pre.depthTexture = new THREE.DepthTexture(W, H); pre.depthTexture.type = THREE.UnsignedIntType;
  const mask = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter });
  // only real surfaces take part: no hulls, no unlit cards or backdrops
  const hidden = [];
  scene.traverse(o => {
    if (!o.isMesh || !o.visible) return;
    const m = Array.isArray(o.material) ? o.material[0] : o.material, f = { ...((m && m.userData.toon) || {}), ...(o.userData.toon || {}) };
    if (o.userData.toonOutline || f.edges === false || f.keep || (m && (m.isShaderMaterial || m.isMeshBasicMaterial)) || (m && m.transparent && f.edges !== true)) { hidden.push(o); o.visible = false; }
  });
  const savedOverride = scene.overrideMaterial, savedMask = camera.layers.mask, savedEnabled = renderer.shadowMap.enabled;
  scene.overrideMaterial = new THREE.MeshNormalMaterial({ side: THREE.DoubleSide });
  camera.layers.mask = 0; for (const l of layers) camera.layers.enable(l);
  renderer.shadowMap.enabled = false;
  renderer.setRenderTarget(pre); renderer.setClearColor(new THREE.Color(0.5, 0.5, 1), 1); renderer.autoClear = true; renderer.clear();
  renderer.render(scene, camera);
  scene.overrideMaterial.dispose(); scene.overrideMaterial = savedOverride; camera.layers.mask = savedMask; renderer.shadowMap.enabled = savedEnabled;
  for (const o of hidden) o.visible = true;
  const mat = new THREE.ShaderMaterial({ ...edgeShader, depthTest: false, depthWrite: false, toneMapped: false,
    uniforms: { tNormal: { value: pre.texture }, tDepth: { value: pre.depthTexture }, texel: { value: new THREE.Vector2(1 / W, 1 / H) },
      near: { value: camera.near }, far: { value: camera.far }, width: { value: width }, depthThreshold: { value: depthThreshold }, normalThreshold: { value: normalThreshold } } });
  const quad = new FullScreenQuad(mat);
  renderer.setRenderTarget(mask); quad.render(renderer);
  renderer.setRenderTarget(null);
  quad.dispose(); mat.dispose(); pre.depthTexture.dispose(); pre.dispose();
  return mask;
}

// Draw the edge lines over stage.accum; returns the composited texture (linear, float).
export function renderEdges(stage, scene, camera, { color = '#4a2f1c', strength = 0.9, ...maskOptions } = {}) {
  const { renderer, width, height, accum } = stage;
  const mask = edgeMask(stage, scene, camera, maskOptions);
  const out = new THREE.WebGLRenderTarget(width, height, { type: THREE.HalfFloatType, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter });
  const mat = new THREE.ShaderMaterial({ depthTest: false, depthWrite: false, toneMapped: false,
    uniforms: { tColor: { value: accum.texture }, tMask: { value: mask.texture }, lineColor: { value: new THREE.Color(color) }, strength: { value: strength }, texel: { value: new THREE.Vector2(0.5 / width, 0.5 / height) } },
    vertexShader: edgeShader.vertexShader,
    fragmentShader: /* glsl */`uniform sampler2D tColor, tMask; uniform vec3 lineColor; uniform float strength; uniform vec2 texel; varying vec2 vUv;
      void main() {
        float m = 0.25 * (texture2D(tMask, vUv + texel * vec2(-0.5, -0.5)).r + texture2D(tMask, vUv + texel * vec2(0.5, -0.5)).r + texture2D(tMask, vUv + texel * vec2(-0.5, 0.5)).r + texture2D(tMask, vUv + texel * vec2(0.5, 0.5)).r);
        gl_FragColor = vec4(mix(texture2D(tColor, vUv).rgb, lineColor, m * strength), 1.0);
      }` });
  const quad = new FullScreenQuad(mat);
  renderer.setRenderTarget(out); quad.render(renderer); renderer.setRenderTarget(null);
  quad.dispose(); mat.dispose(); mask.dispose();
  return out.texture;
}
