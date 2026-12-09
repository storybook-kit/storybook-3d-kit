// Render a WebGL module to a PNG in a pinned headless Chrome with software GL (SwiftShader).
//
//   node tools/webgl_render.mjs <module.js> --out <file.png> [--width 3000] [--height 1500] [--set key=value ...] [--mount <dir>]
//
// This repository is served at / (with an import map for three and three/addons), so a module can import
// '/comparison/threejs/toon.js' and the like. A module outside it is served from --mount <dir> (default: the module's
// own directory) at /ext/, so its relative imports work. The module must export
//   async function render({ width, height, params }) -> { width, height, data: Uint8Array (RGBA, rows top to bottom), meta? }
// tools/webgl_helpers.js has readPixelsTopDown(gl, w, h) for that.
//
// Determinism: the browser is Playwright's chromium-headless-shell build pinned by playwright-core in package-lock.json;
// WebGL runs on SwiftShader (CPU); Math.random is replaced by a seeded generator before any page script runs, so code
// that calls it (three.js does, for object ids) still renders the same picture. The PNG is written by our own encoder.
// CHROME_PATH overrides the browser binary (used to test another build of the same version, e.g. the x86-64 one).
import { chromium } from 'playwright-core';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const ORIGIN = 'http://render.local';

const MIME = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.html': 'text/html',
  '.glsl': 'text/plain', '.frag': 'text/plain', '.vert': 'text/plain', '.png': 'image/png', '.jpg': 'image/jpeg',
  '.hdr': 'application/octet-stream', '.bin': 'application/octet-stream' };

function parseArgs(argv) {
  const a = { width: 3000, height: 1500, params: {} };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i];
    if (k === '--out') a.out = argv[++i];
    else if (k === '--width') a.width = +argv[++i];
    else if (k === '--height') a.height = +argv[++i];
    else if (k === '--mount') a.mount = path.resolve(argv[++i]);
    else if (k === '--set') { const [key, ...v] = argv[++i].split('='); const s = v.join('='); a.params[key] = isNaN(+s) || s === '' ? s : +s; }
    else if (!a.module) a.module = k;
    else throw new Error(`unknown argument ${k}`);
  }
  if (!a.module || !a.out) throw new Error('usage: webgl_render.mjs <module.js> --out <file.png> [--width W] [--height H] [--set k=v] [--mount DIR]');
  return a;
}

const CRC = new Int32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c; });
function crc32(buf) { let c = -1; for (const b of buf) c = CRC[(c ^ b) & 255] ^ (c >>> 8); return (c ^ -1) >>> 0; }
function chunk(type, data) {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
  const td = Buffer.concat([Buffer.from(type, 'ascii'), data]);
  const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td));
  return Buffer.concat([len, td, crc]);
}
export function encodePNG(width, height, rgba) {
  const raw = Buffer.alloc((width * 4 + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (width * 4 + 1)] = 0;
    Buffer.from(rgba.buffer, rgba.byteOffset + y * width * 4, width * 4).copy(raw, y * (width * 4 + 1) + 1);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0); ihdr.writeUInt32BE(height, 4); ihdr[8] = 8; ihdr[9] = 6; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr),
    chunk('IDAT', zlib.deflateSync(raw, { level: 9 })), chunk('IEND', Buffer.alloc(0))]);
}

async function main() {
  const a = parseArgs(process.argv.slice(2));
  const modAbs = path.resolve(a.module);
  const inside = (dir, f) => f === dir || f.startsWith(dir + path.sep);
  const mount = a.mount || (inside(ROOT, modAbs) ? null : path.dirname(modAbs));
  let modUrl;
  if (mount && inside(mount, modAbs)) modUrl = '/ext/' + path.relative(mount, modAbs).split(path.sep).join('/');
  else if (inside(ROOT, modAbs)) modUrl = '/' + path.relative(ROOT, modAbs).split(path.sep).join('/');
  else throw new Error(`${modAbs} is neither in this repository nor under --mount`);
  const modPath = inside(ROOT, modAbs) ? path.relative(ROOT, modAbs) : modAbs;
  const shell = `<!doctype html><html><head><meta charset="utf-8">
<script type="importmap">{"imports":{"three":"/node_modules/three/build/three.module.js","three/addons/":"/node_modules/three/examples/jsm/"}}</script>
</head><body style="margin:0;background:#000">
<script type="module">
window.__mod = await import('${modUrl}');
window.__ready = true;
</script></body></html>`;

  const browser = await chromium.launch({
    headless: true,
    ...(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : {}),
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist',
      '--disable-gpu-watchdog', '--force-color-profile=srgb', '--disable-background-timer-throttling'],
  });
  const page = await browser.newPage({ viewport: { width: 800, height: 600 }, deviceScaleFactor: 1 });
  await page.addInitScript(() => {
    let s = 0x9e3779b9;
    Math.random = () => { s |= 0; s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  });
  const errors = [];
  page.on('console', m => console.log(`[page ${m.type()}] ${m.text()}`));
  page.on('pageerror', e => { errors.push(String(e)); console.error(`[page error] ${e}`); });
  await page.route(`${ORIGIN}/**`, async route => {
    const url = new URL(route.request().url());
    if (url.pathname === '/') return route.fulfill({ status: 200, contentType: 'text/html', body: shell });
    const rel = decodeURIComponent(url.pathname);
    const base = mount && rel.startsWith('/ext/') ? mount : ROOT;
    const file = path.join(base, base === ROOT ? rel : rel.slice(4));
    if (!inside(base, file) || !fs.existsSync(file) || !fs.statSync(file).isFile()) return route.fulfill({ status: 404, body: 'not found' });
    return route.fulfill({ status: 200, contentType: MIME[path.extname(file)] || 'application/octet-stream', body: fs.readFileSync(file) });
  });
  await page.goto(`${ORIGIN}/`);
  await page.waitForFunction(() => window.__ready === true || false, null, { timeout: 60000 }).catch(() => {});
  if (errors.length) throw new Error(`page failed to load: ${errors.join('; ')}`);

  const result = await page.evaluate(async ({ width, height, params }) => {
    const gl = document.createElement('canvas').getContext('webgl2');
    const dbg = gl && gl.getExtension('WEBGL_debug_renderer_info');
    const glInfo = gl ? { version: gl.getParameter(gl.VERSION), renderer: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
      max_texture_size: gl.getParameter(gl.MAX_TEXTURE_SIZE) } : null;
    const r = await window.__mod.render({ width, height, params });
    const u8 = r.data instanceof Uint8Array ? r.data : new Uint8Array(r.data.buffer || r.data);
    let s = '';
    for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return { width: r.width, height: r.height, b64: btoa(s), meta: r.meta || {}, gl: glInfo };
  }, { width: a.width, height: a.height, params: a.params });
  const version = browser.version();
  await browser.close();
  if (errors.length) throw new Error(`page errors: ${errors.join('; ')}`);

  const rgba = new Uint8Array(Buffer.from(result.b64, 'base64'));
  if (rgba.length !== result.width * result.height * 4) throw new Error(`pixel buffer is ${rgba.length} bytes, expected ${result.width * result.height * 4}`);
  fs.mkdirSync(path.dirname(path.resolve(a.out)), { recursive: true });
  fs.writeFileSync(a.out, encodePNG(result.width, result.height, rgba));
  const pkg = n => JSON.parse(fs.readFileSync(path.join(ROOT, 'node_modules', n, 'package.json'), 'utf8')).version;
  fs.writeFileSync(a.out + '.meta.json', JSON.stringify({
    toolchain: 'webgl', module: modPath, browser: `chromium-headless-shell ${version}`, gl: result.gl,
    node: process.version, 'playwright-core': pkg('playwright-core'), three: pkg('three'),
    size: [result.width, result.height], params: a.params, ...result.meta,
  }, null, 2) + '\n');
  console.log(`wrote ${a.out} (${result.width}x${result.height})`);
}

main().catch(e => { console.error(e.stack || String(e)); process.exit(1); });
