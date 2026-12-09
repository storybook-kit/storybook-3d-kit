// character.js: Clover's portrait (1500 x 1500). Hovering, three-quarter front, wide-eyed wonder, on a studio sweep.
//   --set aa=N       subsamples per pixel (default 16)
//   --set fullW=1500 --set cropX=.. --set cropY=..   render only a window of the full picture (size from --width/--height)
//   --set tile=N     rows per tile (default 96)
// Any pose or face parameter of clover.js can be overridden the same way (--set headYaw=10, --set smile=0.8 ...).
import { renderSDF, loadGLSL } from './sdf_runner.js';
import { cloverUniforms, beePlacement, lookAt, DEFAULT_POSE, DEFAULT_FACE } from './clover.js';

export const PORTRAIT_POSE = {
  yaw: 30, pitch: -2, roll: 9,
  headYaw: 18, headPitch: 9, headRoll: -4,
  wingRaise: 58, wingSweep: 16, wingSpread: 30, wingPitch: 104,
  legTuck: 1.0, legSway: 0.5,
};
export const PORTRAIT_FACE = { eyeOpen: 1.0, smile: 0.7, mouthOpen: 0.55, lidTilt: 0.0, blush: 0.6, fuzz: 1.0 };

const pick = (defaults, base, params) => Object.fromEntries(Object.keys(defaults).map(k => [k, typeof params[k] === 'number' ? params[k] : (base[k] ?? defaults[k])]));

export async function render({ width, height, params = {} }) {
  const frag = await loadGLSL('/comparison/sdf/portrait.glsl');
  const pose = pick(DEFAULT_POSE, PORTRAIT_POSE, params), face = pick(DEFAULT_FACE, PORTRAIT_FACE, params);
  const place = beePlacement({ pos: [0, 0, 0], yaw: pose.yaw, pitch: pose.pitch, roll: pose.roll, scale: 1 });
  const eye = [params.camX ?? 0.0, params.camY ?? -0.7, params.camZ ?? 19.5];
  const target = [params.tgtX ?? -0.04, params.tgtY ?? 0.4, params.tgtZ ?? -0.4];
  const uniforms = {
    ...cloverUniforms(pose, face), ...place.uniforms,
    uCamPos: eye, uCamRot: lookAt(eye, target), uFocal: params.focal ?? 5.3, uExposure: params.exposure ?? 1.0,
    uRig: [params.key ?? 1.3, params.fill ?? 0.25, params.rim ?? 5.0, params.ambient ?? 0.10],
    uZero: { type: '1i', value: 0 },
  };
  // a detail view: --set fullW=3000 --set fullH=1500 --set cropX=.. --set cropY=.. with --width/--height as the window
  const view = params.fullW ? { fullWidth: params.fullW, fullHeight: params.fullH ?? params.fullW, x: params.cropX ?? 0, y: params.cropY ?? 0 } : null;
  const out = await renderSDF({ width, height, frag, uniforms, view, samples: params.aa ?? 16, tileRows: params.tile ?? 96 });
  out.meta.sdf.shot = 'character'; out.meta.sdf.pose = pose; out.meta.sdf.face = face;
  return out;
}
