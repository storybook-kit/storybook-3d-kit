// character_toon.js: Clover's portrait in the cel-shaded look of toon.js (same pose, camera and backdrop as
// character.js). 1500 x 1500 for the record.
//
//   node tools/webgl_render.mjs comparison/threejs/character_toon.js --out clover_toon.png --width 1500 --height 1500
//   --set outline=3.2   outline width in pixels      --set edges=0   skip the depth/normal edge pass
import { render as renderCharacter } from './character.js';

export async function render({ width, height, params = {} }) {
  return renderCharacter({ width, height, params: { ...params, look: 'toon' } });
}
