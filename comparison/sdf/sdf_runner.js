// SDF raymarch runner: compiles one fragment shader, renders it full-screen in horizontal tiles, once per
// subsample, adding every pass into a float target; a second small shader resolves (average, optional
// circle-of-confusion-guided cleanup, sRGB, dither) into RGBA8, which is read back top-down.
//
// Fragment shader contract (GLSL ES 3.00, the runner adds "#version 300 es" and precision):
//   uniform vec2 uRes;     // size of the whole picture in pixels (of this pass)
//   uniform vec2 uOrigin;  // where this target's lower-left pixel sits in the whole picture (0,0 unless a detail view)
//   uniform vec2 uTarget;  // size of the target itself
//   uniform vec2 uJitter;  // subpixel offset of this pass, in [-0.5, 0.5)
//   uniform vec2 uLens;    // lens sample of this pass, in the unit disc (0,0 when depth of field is off)
//   uniform int  uPass;    // pass index
//   out vec4 fragColor;    // rgb = display-referred linear colour (already tone-mapped), a = blur radius in pixels
// Everything is deterministic: the subsample table is fixed and nothing depends on time.
import { readPixelsTopDown } from '/tools/webgl_helpers.js';

const VERT = `#version 300 es
in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }`;

const RESOLVE = `#version 300 es
precision highp float;
uniform sampler2D uAcc;
uniform float uInv;
uniform float uClean;   // 0 = plain average; > 0 = cleanup radius as a fraction of the stored blur radius
uniform float uLinear;  // 1 = write linear colour (an intermediate layer), 0 = sRGB with dither (the picture)
out vec4 fragColor;
float h12(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * .1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
vec3 toSRGB(vec3 c) { c = clamp(c, 0.0, 1.0); return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
void main() {
  ivec2 ip = ivec2(gl_FragCoord.xy);
  ivec2 sz = textureSize(uAcc, 0);
  vec4 a = texelFetch(uAcc, ip, 0) * uInv;
  vec3 col = a.rgb;
  if (uClean > 0.0) {
    // A few lens samples leave grain in the blurred parts. Gather neighbours inside a disc sized by the blur
    // radius; a neighbour only counts if its own blur radius reaches this pixel, so sharp pixels stay sharp.
    float r0 = a.a * uClean;
    vec3 sum = col; float wsum = 1.0;
    const int N = 48;
    float rot = h12(gl_FragCoord.xy) * 6.2831853;
    for (int i = 0; i < N; i++) {
      float fi = float(i) + 0.5;
      float rr = sqrt(fi / float(N));
      float th = fi * 2.39996323 + rot;
      vec2 o = vec2(cos(th), sin(th)) * rr * max(r0, 1.5);
      ivec2 q = clamp(ip + ivec2(floor(o + 0.5)), ivec2(0), sz - 1);
      vec4 s = texelFetch(uAcc, q, 0) * uInv;
      float w = smoothstep(0.0, 1.0, (s.a * uClean + 0.75) - length(o));
      sum += s.rgb * w; wsum += w;
    }
    col = sum / wsum;
  }
  if (uLinear > 0.5) { fragColor = vec4(col, 1.0); return; }
  col = toSRGB(col);
  col += (h12(gl_FragCoord.xy + 17.0) - 0.5) / 255.0;   // fixed-pattern dither against banding
  fragColor = vec4(col, 1.0);
}`;

// Fixed subpixel pattern: Halton (2,3), centred. Lens pattern: Vogel disc. Same table every run.
export function samplePattern(n) {
  const halton = (i, b) => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };
  const out = [];
  for (let i = 0; i < n; i++) {
    const jx = n === 1 ? 0 : halton(i + 1, 2) - 0.5, jy = n === 1 ? 0 : halton(i + 1, 3) - 0.5;
    const r = Math.sqrt((i + 0.5) / n), th = i * 2.399963229728653;
    out.push({ jx, jy, lx: r * Math.cos(th), ly: r * Math.sin(th) });
  }
  return out;
}

// Resolve `#include "name.glsl"` lines relative to the including file.
export async function loadGLSL(url, seen = new Set()) {
  if (seen.has(url)) return '';
  seen.add(url);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`cannot load ${url}`);
  const src = await res.text();
  const base = url.slice(0, url.lastIndexOf('/') + 1);
  const lines = [];
  for (const line of src.split('\n')) {
    const m = line.match(/^\s*#include\s+"([^"]+)"/);
    lines.push(m ? await loadGLSL(base + m[1], seen) : line);
  }
  return lines.join('\n');
}

function compile(gl, type, src, label) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh) || '';
    const numbered = src.split('\n').map((l, i) => `${i + 1}: ${l}`);
    const bad = [...log.matchAll(/ERROR: \d+:(\d+)/g)].slice(0, 12).map(m => numbered[+m[1] - 1]).join('\n');
    throw new Error(`${label} shader failed to compile:\n${log}\n${bad}`);
  }
  return sh;
}

function link(gl, vsSrc, fsSrc, label) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vsSrc, label + ' vertex'));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fsSrc, label + ' fragment'));
  gl.bindAttribLocation(p, 0, 'aPos');
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`${label} program failed to link: ${gl.getProgramInfoLog(p)}`);
  return p;
}

// uniforms: { name: number | [x,y] | [x,y,z] | [x,y,z,w] | { type: '1i'|'m3'|'3fv'|'2fv'|'4fv'|'1fv', value } }
function setUniforms(gl, prog, uniforms) {
  for (const [name, v] of Object.entries(uniforms)) {
    const loc = gl.getUniformLocation(prog, name);
    if (loc === null) continue;
    if (typeof v === 'number') gl.uniform1f(loc, v);
    else if (Array.isArray(v)) gl[`uniform${v.length}f`](loc, ...v);
    else if (v.type === '1i') gl.uniform1i(loc, v.value);
    else if (v.type === 'm3') gl.uniformMatrix3fv(loc, false, new Float32Array(v.value));
    else gl[`uniform${v.type}`](loc, new Float32Array(v.value));
  }
}

const tick = () => new Promise(r => setTimeout(r, 0));

// renderSDF renders `frag` at width x height with `samples` passes.
// With `background: { scale, samples, clean, uniforms }` it first renders the same program at a reduced size into a
// linear float texture (for the parts of a picture that depth of field blurs anyway), then hands it to the
// full-size pass as `uniform sampler2D uBg`. The program tells the two apart by `uniform int uLayer`
// (0 = background pass, 1 = full-size pass over the background texture).
// `view: { fullWidth, fullHeight, x, y }` renders only the width x height window whose top-left corner is (x, y) of
// the full picture, at the full picture's scale (for looking at a detail without rendering everything).
export async function renderSDF({ width, height, frag, uniforms = {}, samples = 4, tileRows = 96, clean = 0, background = null, view = null, log = true }) {
  const full = view ? [view.fullWidth, view.fullHeight] : [width, height];
  const origin = view ? [view.x, view.fullHeight - view.y - height] : [0, 0];    // GL rows run bottom to top
  const t0 = performance.now();
  const canvas = document.createElement('canvas');
  canvas.width = 4; canvas.height = 4;
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, depth: false, stencil: false, preserveDrawingBuffer: true });
  if (!gl) throw new Error('no WebGL2');
  const hasFloat = !!gl.getExtension('EXT_color_buffer_float');
  const hasBlend = !!gl.getExtension('EXT_float_blend');
  const fmt = hasFloat && hasBlend ? gl.RGBA32F : gl.RGBA16F;
  if (!hasFloat) throw new Error('EXT_color_buffer_float is required');

  const prog = link(gl, VERT, `#version 300 es\nprecision highp float;\nprecision highp int;\n${frag}`, 'scene');
  const resolve = link(gl, VERT, RESOLVE, 'resolve');

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.disable(gl.DEPTH_TEST);

  const target = (internal, w, h, filter = gl.NEAREST) => {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, internal, w, h);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('framebuffer incomplete');
    return { tex, fbo, w, h };
  };

  // n passes of the scene program, added into a float target
  const accumulate = async (w, h, n, extra, label, scale = 1) => {
    const acc = target(fmt, w, h);
    const pattern = samplePattern(n);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, null);          // the target must not stay bound where a sampler could read it
    gl.bindFramebuffer(gl.FRAMEBUFFER, acc.fbo);
    gl.viewport(0, 0, w, h);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.enable(gl.SCISSOR_TEST);
    gl.useProgram(prog);
    setUniforms(gl, prog, { uRes: [full[0] * scale, full[1] * scale], uOrigin: [origin[0] * scale, origin[1] * scale], uTarget: [w, h],
      uBg: { type: '1i', value: 1 }, ...uniforms, ...extra });
    const uJ = gl.getUniformLocation(prog, 'uJitter'), uL = gl.getUniformLocation(prog, 'uLens'), uP = gl.getUniformLocation(prog, 'uPass');
    for (let s = 0; s < n; s++) {
      const ts = performance.now();
      gl.uniform2f(uJ, pattern[s].jx, pattern[s].jy);
      gl.uniform2f(uL, pattern[s].lx, pattern[s].ly);
      gl.uniform1i(uP, s);
      for (let y = 0; y < h; y += tileRows) {
        gl.scissor(0, y, w, Math.min(tileRows, h - y));
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.finish();
      }
      // a 1-pixel read forces the queue to drain before the next pass is issued
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, new Float32Array(4));
      if (log) console.log(`${label} pass ${s + 1}/${n}: ${((performance.now() - ts) / 1000).toFixed(1)} s`);
      await tick();
    }
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    return acc;
  };
  // average (and clean up) an accumulation into `dst`; linear float when linearOut, else sRGB with dither
  const resolveInto = (acc, n, cleanK, dst, linearOut) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
    gl.viewport(0, 0, dst.w, dst.h);
    gl.useProgram(resolve);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, acc.tex);
    gl.uniform1i(gl.getUniformLocation(resolve, 'uAcc'), 0);
    gl.uniform1f(gl.getUniformLocation(resolve, 'uInv'), 1 / n);
    gl.uniform1f(gl.getUniformLocation(resolve, 'uClean'), cleanK);
    gl.uniform1f(gl.getUniformLocation(resolve, 'uLinear'), linearOut ? 1 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.finish();
  };

  // texture unit 1 carries the background layer; until there is one, a 1 x 1 black texture
  const dummy = gl.createTexture();
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, dummy);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, 1, 1);
  gl.activeTexture(gl.TEXTURE0);

  const meta = { samples, tile_rows: tileRows, accumulation: fmt === gl.RGBA32F ? 'RGBA32F' : 'RGBA16F', cleanup: clean };
  let extra = {};
  if (background) {
    const bw = Math.max(1, Math.round(width * background.scale)), bh = Math.max(1, Math.round(height * background.scale));
    const bacc = await accumulate(bw, bh, background.samples, { uLayer: { type: '1i', value: 0 }, ...(background.uniforms || {}) }, 'background', background.scale);
    const bg = target(gl.RGBA16F, bw, bh, gl.LINEAR);
    resolveInto(bacc, background.samples, background.clean ?? 0, bg, true);
    gl.deleteFramebuffer(bacc.fbo); gl.deleteTexture(bacc.tex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, bg.tex);
    gl.activeTexture(gl.TEXTURE0);
    extra = { uLayer: { type: '1i', value: 1 } };
    meta.background = { size: [bw, bh], samples: background.samples, cleanup: background.clean ?? 0 };
    if (log) console.log(`background done at ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  }
  const acc = await accumulate(width, height, samples, extra, 'main');
  const out = target(gl.RGBA8, width, height);
  resolveInto(acc, samples, clean, out, false);
  gl.bindFramebuffer(gl.FRAMEBUFFER, out.fbo);
  const data = readPixelsTopDown(gl, width, height);
  if (log) console.log(`total ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  return { width, height, data, meta: { sdf: meta } };
}
