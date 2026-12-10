# The storybook3d kit

Python package `storybook3d` (in `src/storybook3d/`), built on Blender as a Python module (`bpy`) and its Cycles
renderer on the CPU. Everything is code: characters, plants, places and light are built procedurally from numbers
and seeded generators, and every render carries a record that lets anyone reproduce it byte for byte.

## Layout

| Path | Holds |
|---|---|
| `src/storybook3d/core.py` | colour, geometry (`Geo`, tubes, sheets, distance fields meshed by surface nets; `height_on`, the top of a Geo over a point; `hoop`, a closed band round a closed path, such as a frame round a window), hair curves, instancing, shader-node helpers, materials (`mat_clear_glass`: a lens or an eye's dome that bends the camera's rays, lets light and shadow through, and keeps as much of a mirror as asked), lights, cameras, worlds, quality settings; helpers for built things (`mesh_points`, `with_children`, `swell`) |
| `src/storybook3d/frame.py` | compose in canvas pixels: `to_world(px, py, depth)`, `on_plane(px, py, z)`, `to_pixel`, `depth_for(length, pixels)`; `Level`, a level camera as plain numbers (`point`, `pixel`, `on_ground`, `camera()`; `stand_in`, where and at what scale to build a thing nearer or farther on its own line of sight so that it draws the same; `lens_radius` and `depth_at_blur`, the lens set by how soft the far distance is) |
| `src/storybook3d/layout.py` | the spread canvas (fold strip, words band, edge margin) and `check()` of key objects against it |
| `src/storybook3d/scenehash.py` | deep hash of a built scene (topology order, attributes, node trees, lights, and each image a node uses by its pixels, size, channels, colour space and file path); `--parts` to diff two builds |
| `src/storybook3d/canon.py` | canonical PNG re-encoding and the two hashes |
| `src/storybook3d/wordsband.py` | the words-band check (the lettering kit's strict quiet mask, in numpy) |
| `src/storybook3d/cli.py` | the `storybook3d render`, `build`, `verify` and `repeat` commands, and the same four as functions (`render`, `build`, `verify`, `repeat`) that return the record or report, for a command built on this one, which takes render's flags with `add_render_args(parser)` and `render_kwargs(args)`, and `--set` alone with `add_set_arg(parser)` |
| `src/storybook3d/cast/` | characters: one module per kind (`bee.py`, `child.py`; `make_child(head_only=True)` builds Rafi's head alone, for a close-up of his face; `bee.placed` says where a bee will stand before she is built and `bee.stretched` how lengthening moves her, a built bee can have her tail bent, be lengthened, have milky wings or no fuzz, and `antenna_loop` finds her curl and `pack_pellets` beds grains in her pellets; `grains` is loose pollen, `dust_on` shakes it onto a flower head's crown and `feet_on` stands her feet on the head), crowds and rings of bees (`swarm.py`; `court_layout` places the Queen's court from numbers, `court` builds it), and `eyes.py`, the painted catchlights both use (`glints` aims them from a camera and a light, `aimed_glints` where the page aims them) |
| `src/storybook3d/sets/` | places and props (`flora.py`, with a white clover head for a close look built floret by floret, `clover_ball` and `clover_floret`, shaped by `CloverBall` and `FloretShape`, one borage flower on its stalk, `make_hero("borage", stars=1)` (`borage_stalk`), and `nectar_guides`, a bee's-eye flower's stripes painted again where its glow would wash them out; `garden.py`, `apple_tree.py`, `hive.py`), `cutaway.py`, a hive cut-away staged for one level camera (the comb it sees and the crowd on it), and `trunk.py`, the trunk at the cut (the bark the cut leaves standing, the entrance through it and its guards) |
| `src/storybook3d/light.py` | lighting presets by time of day and place, and the sky; the lamps a page aims (`lamp`, `spot`), set by what arrives on their axis and never linked to objects; `shade_lift`, a glow in a thing's own colour for what sits in shade (it gathers the materials for `shading.lift`) |
| `src/storybook3d/shading.py` | changing built materials in place (`darken`, `scale_subsurface`, `rescale_materials`, `lift`, `shade_by`), cut-ins (`seen_through`, a copy of a material that shows only inside a six-sided window round a canvas pixel, the shape of `cell_outline`), and painted shadow where no lamp may throw it (`Occluder`, `Silhouette`, `shadow_share`, `paint_dark`, `shade_under`) |
| `examples/` | small shots that show one part of the kit (a portrait, a turnaround, a set) |
| `books/honey/` | the HONEY edition: `SHOTS.md` and one shot module per page, each built in named stages (`STAGES`; `--set <stage>=0` leaves one out); `builds.json`, the `build_sha256` each page was delivered with, which `make pages` (`tools/pages.py`) builds every page against, exiting 1 on a difference |
| `books/honey/honey_cover.py` | the cover: Clover flying at the reader over the clover, Marigold among the lavender, Rafi far off with his glass |
| `books/honey/honey_01.py` | HONEY-01: Rafi crouched in the clover holding out his glass, and in its lens a clover head with Clover on it, a larger model that only the glass shows |
| `books/honey/honey_02.py` | HONEY-02: the cut-away hollow in the apple tree at dawn, Clover on the left page and the Queen's court on the right |
| `books/honey/honey_05.py` | HONEY-05: Clover close on a leaf in the flower bed, Auntie Marigold behind her, and a dandelion, a borage flower and a pot marigold each beside its twin as a bee sees it, in a window that is a cell of comb |
| `books/honey/honey_07.py` | HONEY-07: Clover on a clover head at a bee's eye level, and Rafi's eye, enlarged in his glass, looking at her |

## Rules for kit code

- **Deterministic.** Every random choice comes from `numpy.random.default_rng(seed)` (or `[seed, key]`) passed in or
  derived from a fixed key. Nothing reads the time, the machine or the network.
- **Meshes from arrays only.** No `bpy.ops.mesh.*` or `bmesh` operators: they can change edge and face-corner
  order between processes, which changes Cycles' pixels. `core.Geo.to_object()` builds from numpy arrays. Each
  record carries a deep `build_sha256` (`storybook3d.scenehash`), so a build that differs is named before pixels
  are compared.
- **Parameterised.** A character is a function of pose and expression parameters with sensible defaults; a set is a
  function of season, time and layout parameters. No baked numbers for one shot inside the kit: those go in the
  shot.
- **No lettering.** No text, numbers or signs on any surface.
- **Invented only.** Every character, place and prop is invented. "Animated-feature polish" is the quality bar, not a
  look to copy: no studio's characters or look-alikes.
- **Units.** One unit is one bee unit (Clover's thorax radius, about 2 mm). A five-year-old is about 1,100 mm tall,
  so about 550 units. Sets built at true scale can be shown at any camera distance; a shot may cheat scale for
  composition, but a kit module builds at true scale unless a parameter says otherwise.
- **Memory.** OpenImageDenoise costs about 2 GB at 3200 × 1600 whatever the scene (an empty scene peaks near 2.8 GB with
  the fast prefilter the render uses; 4.9–5.2 GB with the accurate one), so the budget is for the scene: under 2.5 GB at full size with `--no-denoise`.
  Hair and instances are the levers: crowds and far plants use cheaper levels of detail (`lod`).
- **Docstrings** say what a function builds, its parameters and units, and the names of objects a shot may need
  (focus targets, light-linking collections).

## Rendering

```
tools/q .venv/bin/storybook3d render <shot.py> --out page.png              # full size, prints the sha256
tools/q .venv/bin/storybook3d render <shot.py> --out p.png --scale 0.25 --samples 16    # quick preview
tools/q .venv/bin/storybook3d render <shot.py> --out c.png --crop 2200,500,600,450       # native-pixel detail
.venv/bin/storybook3d build <shot.py> [--set key=value]                    # build only: boxes, problems, hash
tools/q .venv/bin/storybook3d verify page.json                              # render again, compare hashes
tools/q .venv/bin/storybook3d repeat <shot.py>                              # 5 small renders in new processes agree?
make pages                                                 # each delivered page builds to its delivered build_sha256
.venv/bin/python -m storybook3d.wordsband page.png [--where bottom] [--overlay mask.png]   # words band calm?
```

`storybook3d.wordsband` measures a spread with the sample books' strict quiet mask (10 px cells on a 3000 × 1500
frame, standard deviation 9, neighbourhood range 14, busy cells grown by 40 px, a 90 px safe line, gutter
x 1390–1610) and reports the open share of each page's words band; a spread is ready when both pages are at least
95 % open.

`tools/q` puts the job in a machine-wide queue for heavy work when one is configured (`$HEAVY_QUEUE`, or an untracked
`.heavy-queue` file holding the queue script's path), and otherwise runs it directly. A shot module defines
`build(params)` (`params` holds the `--set key=value` values: JSON when a value starts with `{` or `[`, else a
number, `true`, `false`, `none` or a string), and optionally `SIZE`, `SAMPLES`, `WORDS`, `key_objects()` and
`picture_problems(W, H)` (see `cli.py`). The record (`page.json`) holds the command that wrote it, the shot's
repository-relative path, commit, a hash of every source file used, all settings (with the view transform, look and
exposure the shot chose), the versions, the layout check with the shot's picture problems, the objects hidden from
the render (`hidden`, empty unless a caller of `cli.render` hid some), and both image hashes; it holds no absolute
paths.
