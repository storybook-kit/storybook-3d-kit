// scene.js: the garden clearing (3000 x 1500, one two-page spread).
// Left page: the apple trunk and its blossom branch. Right page: Clover beside a borage star. Top 30 % calm.
// Two layers: everything the lens blurs (all but Clover and her flower) is rendered at a reduced size with lens
// samples and a blur-guided cleanup; Clover and the flower are rendered over it at full size.
//   --set aa=N        full-size passes (one subpixel and one lens sample each; default 10)
//   --set bg=N        background passes (default 8)
//   --set bgscale=S   background size as a fraction of the picture (default 0.5)
//   --set clean=K     cleanup radius of the background as a fraction of its blur radius (default 0.8; 0 = off)
//   --set layers=0    one pass for everything at full size (slow; for reference)
//   --set quality=Q   0.5 trims shadow and march steps for tests (default 1)
//   --set lens=R      lens radius in world units (default 0.11; 0 = pinhole)
//   --set fullW=3000 --set fullH=1500 --set cropX=.. --set cropY=..   render only a window of the full picture
// Pose and face parameters of clover.js can be overridden the same way.
import { renderSDF, loadGLSL } from './sdf_runner.js';
import { gardenLayout } from './garden_layout.js';

export async function render({ width, height, params = {} }) {
  const frag = await loadGLSL('/comparison/sdf/garden.glsl');
  const g = gardenLayout(params);
  const layered = (params.layers ?? 1) !== 0;
  // a detail view: --set fullW=3000 --set fullH=1500 --set cropX=.. --set cropY=.. with --width/--height as the window
  const view = params.fullW ? { fullWidth: params.fullW, fullHeight: params.fullH ?? params.fullW, x: params.cropX ?? 0, y: params.cropY ?? 0 } : null;
  const out = await renderSDF({
    width, height, frag, view, tileRows: params.tile ?? 64,
    uniforms: { ...g.uniforms, uLayer: { type: '1i', value: 2 } },
    samples: params.aa ?? 10,
    clean: layered ? 0 : (params.clean ?? 0.8),
    background: layered ? { scale: params.bgscale ?? 0.5, samples: params.bg ?? 8, clean: params.clean ?? 0.8 } : null,
  });
  out.meta.sdf.shot = 'scene'; out.meta.sdf.pose = g.pose; out.meta.sdf.face = g.face;
  out.meta.sdf.lens_radius = g.uniforms.uLensR; out.meta.sdf.focus_depth = +g.focusZ.toFixed(3);
  return out;
}
