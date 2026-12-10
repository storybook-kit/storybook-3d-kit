# storybook-3d-kit

3D-looking picture-book art made entirely in code. Characters, plants, places and light are built from numbers and
seeded generators in Python, and rendered by Blender's Cycles path tracer, used as the `bpy` Python module, on the CPU.
The same source, the same pinned versions and the same machine always give a byte-identical PNG.

No image-generation model is involved at any step, and nothing is fetched over the network while rendering. Every
character, place and story in this repository is invented.

![The same bee and garden built in four toolchains; Blender's Cycles was chosen](docs/comparison_sheet.webp)

## Determinism

- **Versions:** Python 3.13, `bpy` 5.3.0, numpy 2.5.5 and Pillow 13.0.0, pinned exactly in `pyproject.toml` and
  `uv.lock`.
- **Settings:** a fixed seed with the animated seed off, fixed samples and adaptive threshold, a fixed thread count
  and tile size, Open Image Denoise on the CPU (fast prefilter, albedo and normal passes), and a canonical PNG
  re-encode with no metadata (`storybook3d.canon`).
- **Geometry from arrays:** every mesh is built from numpy arrays (`core.Geo.to_object`). Blender's mesh operators
  are never used, because they can order edges and face corners differently in each process, which reorders Cycles'
  acceleration structure and changes pixels. `tests/test_rules.py` enforces this.
- **Randomness:** only `numpy.random.default_rng(seed)` with explicit seeds; no `hash()`, no `random` module, no
  clock.
- **Record:** each render writes a JSON record beside the PNG. It holds the sha256 of the file and of its pixels, a
  deep hash of the built scene (`storybook3d.scenehash`: topology order, attributes, node trees, lights, and the
  pixels of every image a node uses), the shot's path inside its repository with the commit and a hash of every
  source file it imported, every setting that affects the pixels (with the view transform, look and exposure the
  shot chose), the versions, and the command that wrote it (`cli`). It holds no absolute paths.
- **Proof:** `storybook3d verify <record>` renders the record's shot again in a fresh process and compares both the
  scene hash and the image. `storybook3d repeat <shot>` renders a shot small in several fresh processes and checks
  they agree: a scene can give two pictures in two processes, so one verify can pass by luck.
- **Not claimed:** the same pixels on another machine or CPU family. Cycles has CPU-specific code paths, so a render
  made elsewhere is a new baseline. `docs/COMPARISON.md` has the measurements.

## Use

In a clone, with [uv](https://docs.astral.sh/uv/):

```
uv sync --locked --no-default-groups      # bpy, numpy, Pillow (the default "comparison" group adds Mitsuba)
.venv/bin/storybook3d render examples/clover_portrait.py --out out/clover.png --scale 0.25 --samples 32
.venv/bin/storybook3d build examples/clover_portrait.py              # build only: layout boxes and problems
.venv/bin/storybook3d verify out/clover.json
.venv/bin/storybook3d repeat examples/clover_portrait.py             # 5 small renders, each in a new process
.venv/bin/python -m storybook3d.wordsband out/page.png      # is a spread's words band calm?
make verify
make pages                                # each delivered page builds to its delivered build_sha256
```

`make pages` builds every page in `books/honey/builds.json` and compares its `build_sha256` with the one the page was
delivered with (`tools/pages.py`; `tools/q .venv/bin/python tools/pages.py books/honey/builds.json HONEY-07` checks
one page). It exits 1 when a page differs or does not build. Each build needs about a gigabyte, so it is not part of
`make verify`.

From a release: download the wheel and the requirements file, check both against the sha256 printed in the
release, then

```
python3.13 -m venv .venv
.venv/bin/pip install --require-hashes -r storybook-3d-<version>-requirements.txt
.venv/bin/pip install --no-deps ./storybook_3d-<version>-py3-none-any.whl
.venv/bin/storybook3d render <shot.py> --out <page.png> --threads 8 --seed 0
```

`storybook3d render` prints `sha256 <hash>  <file>` and writes `<page>.json` beside the PNG. It exits 0 when it wrote
both, 2 when it cannot run (the shot adds no camera), and 1 with Python's traceback when the shot itself fails.
Options:

| Option | Effect |
|---|---|
| `--out FILE` | the PNG to write (required) |
| `--width PX`, `--height PX` | canvas size (default the shot's `SIZE`) |
| `--scale F` | render at this fraction of the size, for previews |
| `--crop x,y,w,h` | render only this region, in full-size pixels |
| `--samples N`, `--adaptive-threshold T` | Cycles sampling (default the shot's `SAMPLES` and `ADAPTIVE_THRESHOLD`) |
| `--threads N`, `--seed N` | CPU threads (default 8) and the sampling seed (default 0) |
| `--no-denoise` | skip Open Image Denoise (about 2 GB less memory at 3200 x 1600) |
| `--set key=value` | a shot parameter (repeatable): JSON when the value starts with `{` or `[`, else a number, `true`, `false`, `none` or a string |

`storybook3d verify` exits 0 when the image is byte-identical, 1 when it differs and 2 when it cannot run (for
example when the source files no longer match the record). `storybook3d repeat` (`--runs 5 --scale 0.25 --samples 8`,
`--threads 8 --seed 0` as for render, `--set` and `--out-dir`, no denoiser) exits 0 when every run gave the same image
and build, 1 when they differ and 2 when a run fails or fewer than 2 runs are asked for. It says where the runs are,
and replaces any `run<N>.png` and `run<N>.json` already in a reused `--out-dir`.

`storybook3d build <shot.py>` (`--width`, `--height`, `--samples` and `--set` as for render) builds the shot as render
does and stops. It prints the build time, the build's sha256, the canvas and words band, each key object's box, the
layout problems, the shot's own picture problems and the build's peak memory, and exits 0 with no layout or picture
problems, 1 with some and 2 when the shot adds no camera.

`render` and `build` name every lamp whose light or shadow is linked to a collection (`linked: ...`), and `render`
keeps the list in the record as `linked`. Across fresh processes linked lamps gave two different pictures from one
build, so `tools/deliver.py` refuses a page that has any.

The four commands are also functions in `storybook3d.cli`, for a command built on this one. Each takes a shot (verify
the path of a record) and the command's options as keyword arguments: `render(shot, out, ...)` writes the PNG and its
record and returns the record, `build(shot, ...)` returns the report `storybook3d build` prints, `verify(record_path,
out=None)` returns the record with its `verified` entry, and `repeat(shot, ...)` returns each different result with the
runs that gave it. They raise `CannotRun` when they cannot do their work (no camera, a malformed `--set` value, a shot
not found, changed sources, a run that failed), which each command reports with exit code 2; `main()` is a thin wrapper
that prints and exits as the commands do.

- `render(..., cli="storybook3d", versions=None)`: the command name the record gives, and the caller's own packages
  to record beside storybook3d.
- `render(..., hide=[prefix, ...])` leaves out of the render every object whose name starts with a prefix, for
  finding which part of a scene does something. The record lists the names as `hidden`, `verify` hides them again,
  and `tools/deliver.py` refuses the page.
- `build`'s report adds `parts`: what each datablock (`object:<name>`, `material:<name>`, ...) contributes to the
  build's sha256, so two builds can be compared part by part.
- `add_render_args(parser)` adds `storybook3d render`'s arguments (the shot, `--out` and every flag above) to an
  argparse parser, and `render_kwargs(args)` turns what it parsed into `render()`'s keyword arguments. The render
  command is built with both, so a command that builds its own render command with them takes the same flags.
  `add_set_arg(parser)` adds `--set` alone, as `build` and `repeat` take it.

## Shots

A shot is a Python module that defines `build(params)`, which builds the scene in an empty Blender file, and
optionally:

| Name | Meaning |
|---|---|
| `SIZE = (3200, 1600)` | canvas size in pixels |
| `SAMPLES = 64`, `ADAPTIVE_THRESHOLD = 0.01` | Cycles sampling |
| `WORDS = "top"` | where a picture book's words go: `"top"`, `"bottom"` or `None` |
| `SPREAD = True` | a two-page spread, checked for the fold strip |
| `key_objects()` | `{label: object}`, checked against the fold strip, the words band and the edges |
| `picture_problems(W, H)` | the shot's own checks of the built picture on a W x H canvas, as a list of problems; `render` and `build` print them (`picture: ...`) and record them with the layout problems |

`params` holds the `--set` values as parsed (a JSON dict or list, a number, `true`, `false`, `None` or a string), plus
`width`, `height` and `samples`; the record keeps the `--set` ones as `shot_params`. `examples/` has small shots that
each show one part of the kit, and `tests/shots/tiny.py` is the smallest complete one.

## Picture-book pages

`storybook3d.layout` holds the rules of a two-page spread (2:1): the words band (by default the top 30 %), the fold
strip (4 % of the width either side of the centre) and the edge margin (4 % of the height). Every render checks the
shot's key objects against them and writes any problem into the record.

`storybook3d.wordsband` measures a spread the way a lettering kit's quiet mask does: on the 3000 x 1500 frame, in
10 px cells, a cell is busy when its luminance standard deviation is over 9 or the range of the 3 x 3 cell means
around it is over 14; busy cells grow 40 px; words keep 90 px inside the frame and out of x 1390 to 1610. A spread
is calm when at least 95 % of each page's words band is open.

`storybook3d.frame` composes in canvas pixels: the world point at a pixel and depth, where a pixel's ray meets the
ground, and the depth at which an object of a given size spans a given number of pixels. `frame.Level` is a level
camera as plain numbers (the eye, a lens or field of view, the horizon's row and the vanishing point's column), so a
page can place everything by pixel and depth before it builds, then make the scene camera from the same numbers.
`Level.stand_in` says where and at what scale to build a figure nearer (or farther) on its own line of sight so that
it draws the same, and `Level.lens_radius` and `Level.depth_at_blur` set the lens by how soft the far distance is.

## The sample cast

`src/storybook3d/cast/` and `src/storybook3d/sets/` hold the cast and places of the sample book *Clover and the Honey
Dance* from [storybook-kit/sample-books](https://github.com/storybook-kit/sample-books): five kinds of honeybee with
poses, expressions and crowds (`bee.py`, `swarm.py`), Rafi the five-year-old boy in two outfits (`child.py`), his
magnifying glass and apple (`props.py`), the hive and its comb (`hive.py`), a cut-away of it staged for one camera
(`cutaway.py`) and the trunk the cut leaves standing, with the entrance and its guards (`trunk.py`), the wildflower
garden, the old apple tree in three seasons and the small house (`garden.py`, `flora.py`, `apple_tree.py`, `house.py`),
with light by time of day (`light.py`). For a page that comes closer than the garden's plants, `flora.clover_ball`
builds a white clover head floret by floret (its look a `flora.CloverBall`), `bee.feet_on` stands a bee's feet on
it, `bee.grains` makes loose pollen and `bee.dust_on` shakes it onto the head, `eyes.aimed_glints` paints
catchlights where the page aims them, and `core.mat_clear_glass` is the clear glass of a lens or of a dome over an
eye. `flora.make_hero("borage", stars=1)` is one borage flower on its stalk, and `flora.nectar_guides` paints a
bee's-eye flower's stripes again, dark enough to read where its glow would wash them out. `shading.seen_through` shows
a thing only inside a six-sided window on the canvas, for a cut-in. `books/honey/SHOTS.md` plans the book's fifteen
spreads, and `books/honey/` holds the finished pages' shot modules.

## Layout

```
src/storybook3d/      the package: core geometry and materials, frame, layout, scenehash, canon, wordsband, cli
src/storybook3d/cast/ characters
src/storybook3d/sets/ places and plants
examples/             one shot per part of the kit
books/honey/          the sample book's shot plan (SHOTS.md), a shot module for each page as it is finished, and
                      builds.json, each delivered page's build_sha256
tests/                the rules, the words band, camera mapping, and a build-render-verify round trip
tools/                release (wheel, hashed requirements, release.json), deliver (pages for the sample books),
                      pages (each delivered page builds as delivered), bench, wheelcheck, canon, q (an optional
                      machine-wide queue for heavy work)
comparison/           the same bee and garden in Blender, three.js, SDF raymarching and Mitsuba
docs/                 KIT.md (kit rules), COMPARISON.md (why Cycles), AGENT_BRIEF.md (brief for asset builders)
```

## Comparison

Before this kit, one bee portrait and one garden scene were built in four toolchains and measured for look, speed,
memory, lines of code and determinism: Blender's Cycles, three.js in headless Chromium, signed-distance-field
raymarching in GLSL, and Mitsuba 3. `docs/COMPARISON.md` has the numbers and the verdict, and `comparison/` the four
builds; the Mitsuba and three.js builds need the `comparison` dependency group and `npm ci`.

## License

Copyright (C) 2026 Caleb Piekstra. Licensed under the GNU Affero General Public License, version 3 only
(AGPL-3.0-only); see LICENSE.
