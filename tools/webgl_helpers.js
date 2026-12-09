// Helpers for modules rendered by tools/webgl_render.mjs.

// RGBA pixels of the current framebuffer (or the one bound), rows top to bottom.
export function readPixelsTopDown(gl, width, height) {
  const buf = new Uint8Array(width * height * 4);
  gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, buf);
  const row = width * 4, out = new Uint8Array(buf.length);
  for (let y = 0; y < height; y++) out.set(buf.subarray((height - 1 - y) * row, (height - y) * row), y * row);
  return out;
}

// Seeded generator (mulberry32). Use it for every random choice; Math.random is reseeded by the harness but
// shared with library code, so a module's own picks must come from here.
export function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
