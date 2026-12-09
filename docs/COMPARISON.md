# Four ways to render 3D-looking storybook art in code

The same character (Clover, the honeybee of the sample book *Clover and the Honey Dance*) and the same garden-clearing
spread, built from one design (`comparison/SPEC.md`) in four toolchains, each by its own builder, and judged on look,
render time, peak memory and determinism. No image-generation model is involved anywhere: every pixel comes from
source code in this repository and pinned tool versions.

Sheet: `comparison_sheet.webp` beside this file (full renders, then faces at native pixels; built by
`tools/sheet.py image` from the record renders).

## Verdict

**Blender's Cycles, through the `bpy` module on the CPU, is the kit's renderer.** It gives the most film-like picture
(path-traced subsurface skin, refracting corneas, 230 k strands of real hair, depth of field, light linking for a
catchlight), it handled the garden's 50 k instances without effort, and it was byte-identical in every pair of fresh
runs, at full size and at different thread counts. Its cost is time and memory: 9–11 minutes and up to 4.8 GB for the
3000 × 1500 spread on this Mac (7 minutes and 3.6 GB for the 1500 × 1500 portrait).

**three.js on SwiftShader stays as the second route, for the toon look.** Its lit portrait comes close to Blender's at
under a third of the memory, the toon portrait renders in under a minute, and `comparison/threejs/toon.js` is the shared cel-shaded look that the
cartoon exploration builds on. It has no real subsurface or bounced light, and its garden was the slowest render of
all (20–37 minutes: shadows, sky occlusion and depth of field all come from averaging jittered frames on a CPU
rasterizer), so it is not the edition's renderer.

SDF raymarching is the fastest and lightest by far (23 s for the portrait) and has real charm as a clay or vinyl toy,
but every prop is hand-written maths and the environment reads as a toy set. Mitsuba 3 got clean and deterministic
only after four renderer workarounds, has no CPU denoiser, and was the slowest per quality.

The kit built on this choice is described in `docs/KIT.md`.

## Numbers

Record renders, two fresh processes each, through `tools/bench.py`. Times are wall clock on an M4 (10 cores, 24 GB)
shared with other sessions' renders, so they carry the machine's load: where the two runs differ a lot, the faster one
ran on a quieter machine.

| Render | Size | Run 1 | Run 2 | Peak memory | Identical | PNG sha256 | Renderer |
|---|---|---|---|---|---|---|---|
| blender-character | 1500x1500 | 424.64 s | 411.32 s | 3612 MB | yes | `f8a76657d9258ddd…` | bpy 5.3.0, 320 samples, OIDN, 8 threads |
| blender-scene | 3000x1500 | 530.59 s | 651.12 s | 4819 MB | yes | `a1b0537da4be6dae…` | bpy 5.3.0, 48 samples, OIDN, 8 threads |
| threejs-character | 1500x1500 | 190.19 s | 224.98 s | 1041 MB | yes | `5defe416fbf28ec9…` | chromium-headless-shell 159.0.8154.6, three 0.187.0, SwiftShader |
| threejs-toon-character | 1500x1500 | 49.0 s | 25.69 s | 915 MB | yes | `1730dfabdcc24f7b…` | chromium-headless-shell 159.0.8154.6, three 0.187.0, SwiftShader |
| threejs-scene | 3000x1500 | 2221.71 s | 1187.07 s | 1469 MB | yes | `1138f65bed3f3ea3…` | chromium-headless-shell 159.0.8154.6, three 0.187.0, SwiftShader |
| sdf-character | 1500x1500 | 22.95 s | 23.65 s | 657 MB | yes | `3b7c82b98a4c39c2…` | chromium-headless-shell 159.0.8154.6, three 0.187.0, SwiftShader |
| sdf-scene | 3000x1500 | 154.98 s | 445.97 s | 1022 MB | yes | `3df5589f8abff097…` | chromium-headless-shell 159.0.8154.6, three 0.187.0, SwiftShader |
| mitsuba-character | 1500x1500 | 380.75 s | 394.79 s | 2722 MB | yes | `61d67e1bfb68f404…` | Mitsuba 3.9.1 scalar_rgb, 256 spp, 8 threads |
| mitsuba-scene | 3000x1500 | 317.47 s | 1397.58 s | 2081 MB | yes | `a6d2784e0ed94e75…` | Mitsuba 3.9.1 scalar_rgb, 36 spp, 8 threads |

| Toolchain | Low-resolution test render | Code (lines) |
|---|---|---|
| Blender Cycles | portrait 600 × 600, 32 samples: 13 s; scene 750 × 375: 26 s | 2,141 |
| three.js | portrait 600 × 600, 8 frames: 10 s | 2,280 |
| SDF GLSL | portrait 750 × 750: 3 s; scene 750 × 375: 12 s | 1,785 |
| Mitsuba | portrait 1000 × 1000, 64 spp: 24–39 s; scene 1200 × 600, 64 spp: 42–212 s | 2,233 |

## Determinism

All nine record pairs are byte-identical (`identical_png`), and so are the three smoke pairs. `toon.js` also
reproduced byte for byte on other content: the cartoon exploration's duckling sheet and puddle spread, 3000 × 1500,
two fresh browsers each. The recipe:

- Pinned versions: `uv.lock` (bpy 5.3.0, mitsuba 3.9.1, numpy 2.5.5, Pillow 13.0.0 on Python 3.13.18) and
  `package-lock.json` (three 0.187.0, playwright-core 1.65.2, which pins chromium-headless-shell 159.0.8154.6).
- Seeded randomness only: `rng(seed)` in JavaScript (the harness also reseeds `Math.random`), `numpy.random.default_rng`
  in Python, fixed node seeds in Blender, hash noise with fixed constants in GLSL.
- Cycles: CPU, fixed samples and adaptive threshold, seed fixed with the animated seed off, fixed threads and tile
  size, OpenImageDenoise on the CPU. The pixels were the same at 4 and 8 threads.
- Mitsuba `scalar_rgb`: the pixels were the same at 4 and 8 threads.
- WebGL: ANGLE on SwiftShader (CPU), pixels read back with `readPixels`, written by our own PNG encoder.
- Every output is re-encoded by `tools/canon.py` and recorded with two hashes: of the PNG file and of the raw pixels.

Not proven here:

- Across machines. Only one machine was available. An attempt with the x86-64 build of the same Chrome under Rosetta
  could not start during a machine-wide service failure and was not repeated. SwiftShader and Cycles both generate
  CPU-specific code, so expect the same pixels on the same CPU family and treat other families as a new baseline.
- Every way of building a scene. A separate exploration found Cycles renders that differed in about 0.4 % of pixels
  (before denoising) between fresh runs. Its bisection found the cause in the build, not in Cycles: spheres made
  with `bpy.ops.mesh.primitive_uv_sphere_add` had identical vertices but a different edge and face-corner order
  in each process, which reorders the acceleration structure. Built from numpy arrays, the same scene is
  identical: two fresh builds agree on all 3,892 parts (38 differed before) and a fresh-build render pair matches
  byte for byte. The kit builds every mesh from arrays, records a deep build hash (`storybook3d.scenehash`) with every
  render, and `storybook3d verify` renders every page of the edition again before delivery.

## Look, side by side

| | Reads as film quality | Reads as CG or toy | Could not get |
|---|---|---|---|
| Blender Cycles | eyes (dark iris under a refracting cornea, linked catchlight), seamless subsurface skin, real fur with rim light, wings, the lawn with clover leaves, sun shadows and soft focus | head fuzz an even plush fringe; legs fuzzy tubes; borage petals smooth sheets; plain sky; shader-only bark | all three abdomen bands in the three-quarter view; a strong catchlight at scene scale |
| three.js | eyes with depth and two catchlights, 52 k instanced hairs, wings with a rainbow band | flat painted mouth; plastic leg tubes; popcorn clover; hills for hedges | subsurface, refraction, bounced light |
| SDF GLSL | seamless body, glossy eyes, soft shadows and AO, crisp borage | felt instead of fur; turf-like lawn; painted sky and canopy; balls for blossom | strands, transparency beyond flat wings, tree shadows on the lawn |
| Mitsuba | blossom, depth of field, physically right light | dull, olive skin; grain in out-of-focus greens at 36 spp | a denoiser; light linking; hair curves (they crash `scalar_rgb`) |

All four kept the body plan: six legs, four wings, three ocelli, the loop on her left antenna. All four put the apple
trunk through the top band at the far left; for the book, the trunk moves or the words move.

## What each toolchain was like to build in

- **Blender:** physically based features need no tricks; geometry nodes instance cheaply; native Curves take numpy
  arrays. No interactive view (every check is a queued render), no mesher in the bpy wheel (the seamless body is a
  numpy distance field through our own surface nets), and light levels need calibrating by hand. The Subdivision
  Surface modifier on a dense skin cost 3 GB for nothing.
- **three.js:** instancing, clearcoat, sheen and iridescence are easy; render layers stand in for light linking.
  Shadow maps, sky-dome occlusion and depth of field all come from averaging jittered frames, which costs time on a
  CPU rasterizer; fill rate, not triangles, sets the cost.
- **SDF:** smooth blends, soft shadows and AO fall out of the distance field in a few lines, and pose and expression
  are uniforms. SwiftShader runs both sides of every branch, so bounding volumes only help when written as loops, and
  every prop is maths written by hand.
- **Mitsuba:** instancing corrupted vertex colours, the `sunsky` emitter barely samples its sun, lights are picked
  with equal odds, and curve shapes segfault. Each has a workaround in `comparison/mitsuba/`, but together they make it
  the costliest route to a clean picture.
