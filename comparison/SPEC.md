# Toolchain comparison: one character, one scene, four renderers

Each toolchain renders the same two pictures from the same design, so they can be judged side by side on look,
render time, peak memory and determinism.

| Toolchain | Code in | Render harness |
|---|---|---|
| three.js in headless Chrome, SwiftShader | `comparison/threejs/` | `tools/webgl_render.mjs` |
| SDF raymarching in GLSL, same browser | `comparison/sdf/` | `tools/webgl_render.mjs` |
| Blender as a Python module, Cycles on the CPU | `comparison/blender/` | `tools/bpy_render.py` |
| Mitsuba 3, `scalar_rgb` (CPU) | `comparison/mitsuba/` | `tools/mitsuba_render.py` |

The subject is Clover, the young honeybee of the sample book *Clover and the Honey Dance* (`HONEY`). Her design
comes from `books/clover-and-the-honey-dance/CAST.md` in [storybook-kit/sample-books](https://github.com/storybook-kit/sample-books) (read it in full) and must stay true to
`FACTS.md` beside it. This file adds the proportions and the two shots, so every toolchain models the same bee.

## The two pictures

### 1. `character`: Clover's portrait, 1500 × 1500

- Clover hovering, three-quarter front view: her body turned about 30° to the viewer's left of the camera, head
  turned a little more toward the camera, camera slightly below her eye level.
- Expression: wide-eyed wonder, small open smile.
- Everything in the design list below must be readable: three body parts, six legs, four wings, two elbowed
  antennae with the left tip curled, three tiny ocelli, big glossy eyes with a catchlight, fuzz.
- Background: a soft seamless studio sweep, warm cream (`#f3e6c8`) shading to pale honey (`#e9c98a`) at the edges,
  with a soft contact-free shadow or none (she hovers). Nothing else in frame.
- She fills about 70 % of the frame height.

### 2. `scene`: a garden clearing, 3000 × 1500 (one two-page spread)

- A sunny late-spring morning in a wildflower garden, seen from a bee's eye height (the camera about a hand's
  height above the grass, so the flowers are big).
- Left page (x < 1380): the gnarled trunk of an old apple tree rises out of the grass, with pink-and-white blossom
  on a low branch. No hive entrance needed.
- Right page (x > 1620): Clover hovers beside one big open flower (a blue borage star, an orange marigold or a
  sunflower; choose), looking at it with wonder, about 300–400 px long on the canvas. Some yellow pollen dust on her
  fuzz and two small orange pollen pellets on her hind legs.
- Around them: grass, white clover heads, purple lavender spikes, a few more flowers, depth with soft focus far
  away.
- The top 30 % of the height (y < 450) is calm: sky or soft out-of-focus foliage, with no face, flower head or
  key object in it. The words go there later.
- Nothing key in the centre strip x 1380–1620 (the fold), and nothing important within 60 px of any edge.
- Light: warm sun from the upper left and a little behind the camera (key), cool sky fill, a rim of light on
  Clover's fuzz and wings from behind.

No lettering, numbers or signs anywhere. No other characters. No people, no house.

## Clover's design

All measures are in bee units: the thorax radius is 1. Directions are the bee's own: forward (toward her face),
up, and her right and left (her left is the viewer's right when she faces the viewer).

| Part | Shape and place | Colour |
|---|---|---|
| Thorax | ellipsoid, radii 1.0 (side) × 0.95 (up) × 1.0 (forward), at the origin; fuzzy | tawny brown `#9a6a35` |
| Head | ellipsoid, radii 1.05 × 0.95 × 0.8, centre 1.35 forward and 0.35 up; bigger than a real bee's, for appeal | golden amber `#e8a92c`, face a touch lighter |
| Compound eyes | two tall glossy ovals on the front-sides of the head, each about 0.5 wide × 0.7 tall, set low and about one eye-width apart, turned 25–35° outward | dark brown `#2a1a12`, a clear white catchlight |
| Ocelli | three tiny dark beads in a triangle on the top of the head, radius 0.05 | `#2a1a12` |
| Mouth | a small smile low on the face; no teeth | darker amber |
| Antennae | from the top of the face between the eyes: a straight base segment 0.7 long, up and forward, an elbow, then a 0.9 segment forward and out; thickness 0.06. Her LEFT antenna's tip curls into a small loop (radius 0.12) | dark brown `#3b2a1a` |
| Waist | a short narrow stalk (radius 0.3) 0.95 behind the thorax centre | `#3b2a1a` |
| Abdomen | ellipsoid, radii 0.9 × 0.85 × 1.45, centre 2.2 behind and 0.35 down, tipped tail-down about 15°, tapering to a soft rounded tip; no sting | amber `#e8a92c` with three brown-black bands `#3b2a1a` (the band nearest the waist is amber) |
| Legs | six, all from the underside of the thorax, pairs at 0.5 forward, 0, 0.5 back; each femur 0.9, tibia 0.9, foot 0.6, thickness 0.07–0.1. Hind tibiae flattened and wider (the pollen baskets) | `#3b2a1a` |
| Wings | four, from the top of the thorax: forewings (length 2.4, chord 0.9) just ahead of the hindwings (1.6 × 0.6); raised up and back about 40°, a little spread. Clear, with a faint rainbow sheen and fine dark veins | clear |
| Fuzz | short hair (about 0.12) over the thorax and the back of the head; finer, shorter fuzz on the abdomen | tawny, lighter at the tips |

Her proportions may be finessed for appeal (head size, eye size, curves) but not her body plan or colours.

## Appeal notes (from the animated-film-quality session)

- The eyes carry the appeal: glossy, deep (a clear coat or cornea over the dark), a clean catchlight in every frame;
  an eye light near the camera if the toolchain allows light linking or an equivalent.
- Smooth blends between parts, no seams; no tangent contours.
- Key light 30–45° up and to one side; fill a quarter to a third of the key, cooler, opposite; rim from behind at
  2–4× the key. Shift shadow hue cool rather than only darkening.
- Thin parts (wings, antenna tips) should glow a little when backlit where the toolchain can do it.
- Depth of field on the scene, focused on Clover's near eye.

## Rules for the code

- Deterministic: no `Math.random`, no unseeded noise, no time-based values. Use a seeded generator
  (`rng(seed)` in `tools/webgl_helpers.js`; `random.Random(seed)` or `numpy.random.default_rng(seed)` in Python).
- Nothing downloaded at render time; no textures or HDRIs from the internet. Procedural textures and environments
  only. No image-generation models.
- Clover is parameterised code (a function or module taking pose and expression parameters), not baked numbers in
  the scene file, so the winning toolchain's version can become the kit's character.
- Every render, low-resolution tests included, goes through the machine's heavy queue: prefix it with `tools/q`.
  Seven sessions render on this Mac; the queue gives one of two slots. Keep threads at 8 and peak memory under 4 GB.

## Rendering for the record

From the repository's root, with `<tc>` the toolchain and `<shot>` `character` or `scene`:

```
tools/q .venv/bin/python tools/bench.py --name <tc>-<shot> --out-dir <bench folder> \
    --runs 2 --src comparison/<tc> --src tools -- <render command with --out {out}>
```

It renders twice in fresh processes and writes `bench.json` with time, peak memory and both hashes. Render quality
settings are each toolchain's own call (samples, AA), chosen for the best picture within about 10 minutes per render.
