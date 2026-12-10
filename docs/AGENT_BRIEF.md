# Brief for anyone building kit assets

Run every command from the repository's root. The kit is the Python package
`storybook3d` in `src/storybook3d/`, rendering with Blender's Cycles through `bpy` on the CPU. Read first:

- `docs/KIT.md` (layout, rules, the render command) and the Verdict and "Look, side by side" sections of
  `docs/COMPARISON.md` (what the Blender build did well and where it fell short).
- `books/honey/SHOTS.md`: the HONEY edition's assets and its fifteen spreads.
- The book: `books/clover-and-the-honey-dance/CAST.md` in [storybook-kit/sample-books](https://github.com/storybook-kit/sample-books) (looks; it wins over everything else on a
  look), `FACTS.md`, `manuscript.md`.
- `src/storybook3d/core.py`: geometry (`Geo`, `tube`, `uv_sphere`, `grid`, `sd_*`, `smin`, `surface_nets`),
  `hair_object`, `scatter` (geometry-nodes instancing), the `Nodes` shader helper and materials, lights (`area_light`
  and `sun_light`, which can link, and `spot_light`, which links nothing; a page links none, and aims its lamps
  with `light.lamp` and `light.spot`), `camera`, `depth_of_field`, `studio_world`, `sky_world`, `look`,
  `cycles_quality`, and helpers for built things (`mesh_points`, `with_children`, `swell`). Reuse it.
- `src/storybook3d/light.py`: the sky and light by time of day, the lamps a page aims (`lamp`, `spot`), and
  `shade_lift`. `src/storybook3d/shading.py`: built materials changed in place (`darken`, `scale_subsurface`,
  `rescale_materials`, `lift`, `shade_by`) and painted shadow (`Occluder`, `Silhouette`, `shadow_share`,
  `paint_dark`, `shade_under`).
- `src/storybook3d/cli.py` docstring: what a shot module defines (`build(params)`, `SIZE`, `SAMPLES`, `WORDS`,
  `SPREAD`, `key_objects()`, `picture_problems(W, H)`).
- Worked example: `examples/clover_portrait.py` with `src/storybook3d/cast/bee.py` (Clover, from the comparison).

## Rules

- **Ownership.** Edit only the files your task lists. Other agents are editing the rest of `src/storybook3d/` at the
  same time. Never edit `core.py`, `cli.py`, `layout.py` or `canon.py`: put a helper you need in your own module and
  name any change you would want in the shared files in your report. No git commands that change state (no add,
  commit, reset, stash, checkout); `git diff` and `git status` are fine. You may import another agent's module but
  only through functions that exist now, since it is changing under you.
- **Every render through the shared queue**, heavy lane (the default):
  `tools/q .venv/bin/storybook3d render <shot.py> --out <png> [--scale 0.25] [--samples 16] [--crop x,y,w,h] [--set k=v]`.
  Never `--lane light` (bpy alone peaks near 1 GB). The queue has two heavy slots shared with other sessions, so
  expect waits; have at most one render of your own queued or running at a time; split anything longer than about
  20 minutes. Iterate at low scale and samples; judge detail with `--crop` at native pixels.
- **Outputs** go to `<scratch>/<your area>/`, where `<scratch>` is the folder your task names, outside the
  repository; never write images into the repository.
- **Look at every render** (Read the PNG) and iterate until it meets the bar: animated-feature polish (appeal, clean
  readable silhouettes, soft believable light, materials that read). That is the quality bar, not a look to copy:
  every design is original, with no studio's characters or look-alikes, and nothing from any real family's people,
  pets, places or photos.
- **No lettering** on anything: no text, numbers, signs or labels.
- **Deterministic.** All randomness from `numpy.random.default_rng(seed)` with explicit seeds. No time, no Python
  `hash()` (it is randomised per process), and never build geometry by iterating a `set` or `frozenset` of strings
  (its order changes per process): use sorted lists. No network.
- **No mesh operators.** Never build geometry with `bpy.ops.mesh.*` (`primitive_uv_sphere_add` and friends) or
  `bmesh` operators: they can give the same vertices with a different edge and face-corner order in each process,
  which reorders Cycles' acceleration structure and changes pixels (found by the film-quality session). Build every
  mesh from numpy arrays through `core.Geo(...).to_object()` (`foreach_set`, then `update(calc_edges=True)`). Every
  render records a deep `build_sha256`; if `verify` says the scene built differently, run
  `python -m storybook3d.scenehash <shot.py> --parts a.json` twice and diff the two files to name the part.
- **Units.** One unit is Clover's thorax radius, 2 mm. A honeycomb cell is 5.4 mm across = 2.7 units; Rafi (five
  years old) is about 1.1 m = 550 units tall. Kit modules build at true scale unless a parameter says otherwise; a
  shot may cheat scale for composition.
- **Memory.** The denoiser alone costs about 2 GB at 3200 × 1600 (an empty scene peaks near 2.8 GB with the render's
  fast prefilter), so the budget is for the scene itself: a full 3200 × 1600 render **with `--no-denoise`**
  must peak under 2.5 GB (the record's `peak_rss_mb`; it varies by about 0.5 GB between identical runs, so leave
  that margin). Hair curves and instances are the levers: give heavy assets a level-of-detail parameter.
- **Code.** Parameterised (pose, expression, season, time, seed); no numbers for one particular shot inside a kit
  module. Docstrings say what is built, the parameters and units, and the object names a shot needs (focus targets,
  light-linking collections). Example shots define `SIZE`, `SAMPLES`, `WORDS`, `SPREAD` and `key_objects()`.
- **Before you finish**, run `tools/q .venv/bin/storybook3d verify <record.json>` on one of your example renders (a
  reduced scale is fine); it must print IDENTICAL.

## Report (under about 70 lines)

Files written (one line each); the public API (signatures); example shots with the paths of their best renders and
what each shows; peak memory and render time at the scale tested, and an estimate at 3200 × 1600; the verify result;
what still falls short of the bar; any change you want in a shared file.
