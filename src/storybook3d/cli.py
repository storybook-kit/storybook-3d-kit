"""storybook3d: render a shot to a PNG with a reproducible record, or check that a record still reproduces.

    storybook3d render <shot.py> --out <page.png> [--width W --height H] [--scale 0.25] [--crop x,y,w,h]
        [--samples N] [--adaptive-threshold T] [--threads 8] [--seed 0] [--no-denoise] [--set key=value ...]
    storybook3d build <shot.py> [--width W --height H] [--samples N] [--set key=value ...]
    storybook3d verify <page.json> [--out <other.png>]
    storybook3d repeat <shot.py> [--runs 5] [--scale 0.25] [--samples 8] [--threads 8] [--seed 0]
        [--set key=value ...] [--out-dir <dir>]

render builds the shot in an empty Blender scene, hashes the build deeply (storybook3d.scenehash: topology order,
attributes, node trees, lights, image pixels), renders it with Cycles on the CPU, re-encodes the image without
metadata (storybook3d.canon), writes <page>.json beside it and prints `sha256 <hash>  <file>`. The record names the
shot by its path inside its git repository, with the commit, a hash of every source file it used, the versions and
every setting that affects the pixels; it holds no absolute paths. It exits 0 when it wrote the image and its record,
2 when it cannot run (the shot adds no camera), and 1 with Python's traceback when the shot itself fails.

build builds the shot as render would and stops there: it prints the build time, the build's deep hash, each key
object's box on the canvas, the layout problems, the shot's own picture problems and the build's peak memory, in
seconds rather than a render's minutes. It exits 0 with no layout or picture problems, 1 with some, 2 when the shot
adds no camera.

render and build both name every lamp (or glowing object) whose light or shadow is linked to a collection
("linked: <name>: lights only '<collection>'"), and render keeps the list in the record as "linked". Across fresh
processes linked lamps gave two different pictures from one build, so tools/deliver.py refuses a page that has any.

verify renders the record's shot again in a new process with the record's settings, compares the hashes and adds the
outcome to the record under "verified". It exits 0 when the image is byte-identical, 1 when it differs, 2 when it
cannot run (for example when the source files no longer hash to the record's source_sha256).

repeat renders a shot several times, each in a new process, small, fast and without the denoiser, and compares the
images. A scene can render two different pictures from one build in different processes while every render inside
one process agrees (light linking did this on one page), and a single verify can pass by luck. It prints how many
runs gave each result (image and build) and where the runs are kept, and exits 0 when all agree, 1 when they differ,
2 when a run fails or fewer than 2 runs are asked for. In a reused --out-dir it replaces run<N>.png and run<N>.json.

render, build, verify and repeat are also functions of this module, for a command built on this one: each takes a
shot (verify a record) and options, and returns the record or a report. main() is a thin argparse wrapper over them.
The record names the command that wrote it ("cli", "storybook3d" unless the caller names its own) and holds the
caller's own package beside storybook3d under "versions" when the caller adds it. build's report lists what each
datablock contributes to the build's hash ("parts", from storybook3d.scenehash.scene_digest). render(hide=[...])
leaves out of the render every object whose name starts with one of the prefixes, for finding which part of a scene
does something; the record names them under "hidden", verify hides them again, and tools/deliver.py refuses the
page.

A shot module defines build(params) and may define:
  SIZE = (3200, 1600)        canvas size in pixels (--width/--height override)
  SAMPLES = 64               Cycles samples (--samples overrides); ADAPTIVE_THRESHOLD = 0.01
  WORDS = "top"              where the words go: "top", "bottom" or None
  SPREAD = True              a two-page spread (checked for the fold strip); False for a single picture
  key_objects() -> {label: object or [objects]}   checked against the fold strip, the words band and the edges
  picture_problems(W, H) -> [str]   the shot's own checks of the built picture on a W x H canvas; render and build
                             print them ("picture: ...") and record them with the layout problems
params holds the --set values plus width, height and samples. A --set value that starts with { or [ is JSON (a dict
or a list; one that does not parse stops the command, naming the key); otherwise it is an int, a float, true, false,
none, or else the string as given. The record keeps the parsed values under source.shot_params.
"""
import argparse
import hashlib
import importlib.util
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

PACKAGE = Path(__file__).resolve().parent
TILE = 1024
DENOISER = "OpenImageDenoise CPU, fast prefilter, albedo+normal"


def _value(s):
    """A --set value: JSON when it starts with { or [ (a dict or a list), else an int, a float, true, false or none,
    else the string as given. Raises json.JSONDecodeError for a { or [ that is not JSON."""
    if s[:1] in ("{", "["):
        return json.loads(s)
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None}.get(s.lower(), s)


def _params(sets):
    """The shot parameters from "key=value" strings, as --set gives them, each value parsed by _value. Raises
    ValueError naming the key when a value is not what it claims to be (JSON that does not parse)."""
    params = {}
    for kv in sets:
        key, eq, raw = kv.partition("=")
        if not eq:
            raise ValueError(f"--set {kv}: write it as key=value")
        try:
            params[key] = _value(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"--set {key}: a value that starts with {raw[0]} is read as JSON, and {raw!r} is not "
                             f"JSON ({e.msg} at character {e.pos})") from None
    return params


def _set_arg(kv):
    """argparse's check of one --set, so a bad value stops the command before it builds, naming the key."""
    try:
        _params([kv])
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return kv


def _set_strings(params):
    """The --set strings that give `params` back through _params: dicts and lists as JSON, the rest as text."""
    return [f"{k}={json.dumps(v) if isinstance(v, (dict, list)) else v}" for k, v in params.items()]


def _git(cwd, *args):
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _repo_top(path):
    top = _git(Path(path).resolve().parent, "rev-parse", "--show-toplevel")
    return Path(top) if top else Path(path).resolve().parent


def used_sources(shot):
    """The shot and every Python module it has imported from this package or from its own repository (never from a
    virtual environment), as repository-relative paths. Call after build(), when every import has happened."""
    shot = Path(shot).resolve()
    top = _repo_top(shot)
    files = {shot}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f or not f.endswith(".py"):
            continue
        f = Path(f).resolve()
        if f.is_relative_to(PACKAGE):
            files.add(f)
        elif f.is_relative_to(top) and not {".venv", "site-packages", "node_modules"} & set(f.parts):
            files.add(f)
    return sorted(_rel(f, top) for f in files)


def _rel(f, top):
    if f.is_relative_to(top):
        return f.relative_to(top).as_posix()
    return ("storybook3d" / f.relative_to(PACKAGE)).as_posix()


def _resolve(rel, top):
    for cand in (top / rel, PACKAGE.parent / rel):
        if cand.exists():
            return cand
    return None


def sources_sha256(files, top):
    """sha256 over (path, sha256 of contents) for each file, in order; None if a file is missing."""
    h = hashlib.sha256()
    for rel in files:
        f = _resolve(rel, top)
        if f is None:
            return None
        h.update(rel.encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def source_record(shot, files):
    """Where the shot lives (repository name, path inside it, commit, whether its sources differ from the commit) and
    a hash of the files it rendered from. No absolute paths."""
    shot = Path(shot).resolve()
    top = _repo_top(shot)
    remote = _git(top, "remote", "get-url", "origin")
    repo = (remote.rstrip("/").removesuffix(".git").split("/")[-1].split(":")[-1]) if remote else top.name
    paths = [str(_resolve(r, top)) for r in files]
    dirty = bool(_git(top, "status", "--porcelain", "--", *paths))
    return {"repository": repo, "path": _rel(shot, top), "commit": _git(top, "rev-parse", "HEAD"), "dirty": dirty,
            "source_sha256": sources_sha256(files, top), "files": files}


def load_shot(path):
    spec = importlib.util.spec_from_file_location("shot_module", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).resolve().parent))
    spec.loader.exec_module(mod)
    return mod


class CannotRun(Exception):
    """A command could not do its work: a shot parameter is malformed, the shot added no camera, a record's shot or
    sources are missing or have changed, or a render it started failed. The message says why; it is empty when a
    failed render has already printed the reason. Every command exits 2 for it."""


class Built(NamedTuple):
    """A shot built in an empty scene: its module, canvas, samples and parameters, the build time, the deep hash, each
    part's hash and the names of the objects hidden from the render."""
    mod: object
    W: int
    H: int
    samples: int
    params: dict
    secs: float
    build_sha256: str
    parts: dict
    hidden: list


def _build(shot, width=None, height=None, samples=None, sets=(), hide=()):
    """Build the shot in an empty scene, as render and build both do. A size or samples left None is the shot's own
    (SIZE, SAMPLES); `sets` are "key=value" shot parameters. Objects whose names start with a `hide` prefix are
    hidden from the render before the build is hashed, so build_sha256 describes the scene that renders."""
    import bpy

    from . import scenehash

    # The values are parsed twice: at the command line (_set_arg), so a bad --set stops the command before it starts,
    # and here, for a caller of render() or build() that passes `sets` itself. Both stop before anything is built.
    try:
        params = _params(sets)
    except ValueError as e:
        raise CannotRun(str(e)) from None
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.view_settings.view_transform = "AgX"

    mod = load_shot(shot)
    W, H = getattr(mod, "SIZE", (3200, 1600))
    W, H = width or W, height or H
    samples = samples or getattr(mod, "SAMPLES", 64)
    params.update(width=W, height=H, samples=samples)

    scene.render.resolution_x, scene.render.resolution_y = W, H   # so a shot can compose in pixels while it builds
    t0 = time.monotonic()
    mod.build(params)
    build_secs = time.monotonic() - t0
    if isinstance(hide, str):
        raise TypeError("hide takes a list of name prefixes, not one string")
    hidden = sorted(ob.name for ob in bpy.data.objects if ob.name.startswith(tuple(hide))) if hide else []
    for name in hidden:
        bpy.data.objects[name].hide_render = True
    build_sha256, parts = scenehash.scene_digest()
    return Built(mod, W, H, samples, params, build_secs, build_sha256, parts, hidden)


def _layout(mod, W, H):
    """The words band the shot asks for, its key objects' boxes and layout problems, and the problems the shot's
    own picture_problems(W, H) finds, when it defines one."""
    from . import layout

    words = getattr(mod, "WORDS", "top")
    boxes, problems = {}, []
    if hasattr(mod, "key_objects"):
        boxes, problems = layout.check(mod.key_objects(), words=words, canvas=layout.Canvas(W, H),
                                       fold=getattr(mod, "SPREAD", True))
    picture = list(mod.picture_problems(W, H)) if hasattr(mod, "picture_problems") else []
    return {"words": words, "boxes": boxes, "problems": problems, "picture_problems": picture}


def _linked(scene):
    """Every object in the scene whose light or shadow is linked to a collection, as "<name>: lights only '<c>'" or
    "<name>: shadowed only by '<c>'", sorted. Across fresh processes, linked lamps gave two different pictures from
    one build (on one test page: 7 of 18 runs), so a page meant to reproduce should have none."""
    out = []
    for ob in scene.objects:
        ll = getattr(ob, "light_linking", None)
        if ll is None:
            continue
        if ll.receiver_collection is not None:
            out.append(f"{ob.name}: lights only '{ll.receiver_collection.name}'")
        if ll.blocker_collection is not None:
            out.append(f"{ob.name}: shadowed only by '{ll.blocker_collection.name}'")
    return sorted(out)


def _peak_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)


def render(shot, out, *, width=None, height=None, scale=1.0, crop=None, samples=None, adaptive_threshold=None,
           threads=8, seed=0, denoise=True, sets=(), hide=(), cli="storybook3d", versions=None):
    """Build the shot in an empty scene, render it with Cycles on the CPU to the PNG `out`, write the record beside
    it as <out>.json, and return the record (a dict).

    width, height, samples and adaptive_threshold left None are the shot's own (SIZE, SAMPLES, ADAPTIVE_THRESHOLD);
    scale renders at a fraction of that size, for previews; crop is [x, y, w, h] in full-size pixels; sets are
    "key=value" shot parameters, as --set takes them. Settings the shot makes in build() (view transform, look,
    exposure, bounces) stay as it made them: render sets only the ones below, which fix the pixels, after the
    build, and the record keeps the view transform, look and exposure the shot left. Every object whose name starts
    with one of the `hide` prefixes is left out of the render, and the record lists the names under "hidden" (a
    debugging aid: tools/deliver.py refuses such a page). `cli` names the command in the
    record, and `versions` ({package: version}) adds the caller's own packages to the record's versions. The layout
    and picture problems and the linked lamps are printed to stderr before the render starts, since a full-size
    render takes minutes. Raises CannotRun when a `sets` entry is malformed (naming its key) or the shot adds no
    camera, and ValueError when `versions` names a package the record already holds."""
    import bpy

    from . import __version__, canon

    clash = sorted(set(versions or {}) & {"bpy", "bpy_build", "python", "numpy", "pillow", "storybook3d"})
    if clash:
        raise ValueError(f"versions adds the caller's packages; {', '.join(clash)} the record holds already")
    mod, W, H, samples, params, build_secs, build_sha256, _, hidden = _build(shot, width, height, samples, sets,
                                                                             hide)
    threshold = adaptive_threshold or getattr(mod, "ADAPTIVE_THRESHOLD", 0.01)
    scene = bpy.context.scene
    if scene.camera is None:
        raise CannotRun("the shot added no camera")

    r = scene.render
    r.resolution_x, r.resolution_y = W, H
    r.resolution_percentage = round(scale * 100)
    if crop:
        x, y, w, h = crop
        r.use_border, r.use_crop_to_border = True, True
        r.border_min_x, r.border_max_x = x / W, (x + w) / W
        r.border_min_y, r.border_max_y = 1 - (y + h) / H, 1 - y / H
    r.threads_mode, r.threads = "FIXED", threads
    r.use_persistent_data = False
    r.use_stamp = False
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = "PNG", "RGB", "8"

    c = scene.cycles
    c.device = "CPU"
    c.samples = samples
    c.use_adaptive_sampling, c.adaptive_threshold = True, threshold
    c.seed, c.use_animated_seed = seed, False
    c.use_auto_tile, c.tile_size = True, TILE
    c.use_denoising = denoise
    c.denoiser, c.denoising_use_gpu = "OPENIMAGEDENOISE", False
    # FAST: one OIDN filter instead of three (albedo and normal are not prefiltered). At 3200 x 1600 it peaks about
    # 2 GB lower than ACCURATE; A/B on the garden, the entrance and the portrait's fuzz found no visible difference.
    c.denoising_prefilter, c.denoising_input_passes = "FAST", "RGB_ALBEDO_NORMAL"

    layout = _layout(mod, W, H)
    for p in layout["problems"]:
        print(f"layout: {p}", file=sys.stderr)
    for p in layout["picture_problems"]:
        print(f"picture: {p}", file=sys.stderr)
    linked = _linked(scene)
    for line in linked:
        print(f"linked: {line}", file=sys.stderr)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.png"
        r.filepath = str(raw)
        t0 = time.monotonic()
        bpy.ops.render.render(write_still=True)
        secs = time.monotonic() - t0
        hashes = canon.canonicalize(str(raw), str(out))

    record = {
        "cli": cli,
        "image": out.name,
        "png_sha256": hashes["png_sha256"],
        "pixels_sha256": hashes["pixels_sha256"],
        "size": hashes["size"],
        "build_sha256": build_sha256,
        "source": {**source_record(shot, used_sources(shot)), "shot_params": {k: v for k, v in params.items()
                                                           if k not in ("width", "height", "samples")}},
        "settings": {"width": W, "height": H, "scale": scale, "crop": list(crop) if crop else None,
                     "samples": samples, "adaptive_threshold": threshold, "seed": seed, "threads": threads,
                     "tile_size": TILE, "denoiser": DENOISER if denoise else None,
                     "view_transform": scene.view_settings.view_transform, "look": scene.view_settings.look,
                     "exposure": round(scene.view_settings.exposure, 6)},
        "versions": {"bpy": bpy.app.version_string, "bpy_build": bpy.app.build_hash.decode()
                     if isinstance(bpy.app.build_hash, bytes) else bpy.app.build_hash,
                     "python": sys.version.split()[0], "numpy": __import__("numpy").__version__,
                     "pillow": __import__("PIL").__version__, "storybook3d": __version__, **(versions or {})},
        "layout": layout,
        "linked": linked,
        "hidden": hidden,
        "seconds": {"build": round(build_secs, 1), "render": round(secs, 1)},
        "peak_rss_mb": _peak_mb(),
    }
    Path(str(out.with_suffix("")) + ".json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def _render_command(**kw):
    """render(**kw) as `storybook3d render` runs it: it prints `sha256 <hash>  <file>` and gives exit code 0, or
    prints why and gives 2, as build, verify and repeat do, when it cannot run (the shot adds no camera)."""
    try:
        record = render(**kw)
    except CannotRun as e:
        print(e, file=sys.stderr)
        return 2
    print(f"sha256 {record['png_sha256']}  {Path(kw['out'])}")
    return 0


def _in_new_process(stdout=None, **kw):
    """Run render(**kw) in a new Python process, as `storybook3d render` would, and return its exit code. verify and
    repeat render this way because a scene can render differently in a new process than in the one that built it
    first. The options go as JSON on the child's stdin, so verify can repeat any render a record describes, including
    one that a command built on this one made with options `storybook3d render` does not have, however many names it
    hid. Raises CannotRun when the process cannot be started."""
    code = ("import json, sys; from storybook3d.cli import _render_command; "
            "sys.exit(_render_command(**json.load(sys.stdin)))")
    try:
        return subprocess.run([sys.executable, "-c", code], input=json.dumps(kw).encode(), stdout=stdout).returncode
    except OSError as e:
        raise CannotRun(f"could not start a new process to render in: {e}") from e


def verify(record_path, out=None):
    """Render the shot of the record at `record_path` (the JSON render wrote) again in a new process with the
    record's settings, add the outcome to the record under "verified", write the record back and return it. The
    second image goes to `out` (default a temporary folder), with its own record beside it. The objects the record
    hid are hidden again: their names, used as prefixes, hide exactly the objects the first render's prefixes hid
    when the build is the same. A record without "hidden" was written before render could hide anything, and hides
    nothing.

    The shot is looked for in the record's git repository, then under the current folder. Raises CannotRun when it
    is not found, when the source files no longer hash to the record's source_sha256 (the record names the commit
    to check out), or when the render fails."""
    rec_path = Path(record_path)
    rec = json.loads(rec_path.read_text())
    src = rec["source"]
    top = _git(rec_path.parent, "rev-parse", "--show-toplevel")
    shot = None
    for base in filter(None, [Path(top) if top else None, Path.cwd()]):
        cand = base / src["path"]
        if cand.exists():
            shot = cand
            break
    if shot is None:
        raise CannotRun(f"cannot find the shot {src['path']} (run from inside its repository)")
    now = sources_sha256(src["files"], _repo_top(shot))
    if now != src["source_sha256"]:
        raise CannotRun(f"the source files differ from the record (now {(now or 'a file is missing')[:16]}, recorded "
                        f"{src['source_sha256'][:16]}); check out commit {src['commit']}")
    s = rec["settings"]
    out = Path(out) if out else Path(tempfile.mkdtemp()) / rec["image"]
    code = _in_new_process(shot=str(shot), out=str(out), width=s["width"], height=s["height"], scale=s["scale"],
                           crop=s.get("crop") or None, samples=s["samples"],
                           adaptive_threshold=s["adaptive_threshold"], threads=s["threads"], seed=s["seed"],
                           denoise=bool(s.get("denoiser")),
                           sets=_set_strings(src.get("shot_params", {})),
                           hide=rec.get("hidden", []))
    if code != 0:
        raise CannotRun()                                           # the render has printed why
    again = json.loads(Path(str(out.with_suffix("")) + ".json").read_text())
    rec["verified"] = {"identical": again["png_sha256"] == rec["png_sha256"], "png_sha256_again": again["png_sha256"],
                       "same_build": again.get("build_sha256") == rec.get("build_sha256"),
                       "seconds": again["seconds"], "peak_rss_mb": again["peak_rss_mb"],
                       "when": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    rec_path.write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def build(shot, *, width=None, height=None, samples=None, sets=()):
    """Build the shot as render would and stop there, in seconds rather than a render's minutes, and return a report
    (a dict) of what render would record about the build: the canvas, build_sha256, the layout (the words band, each
    key object's box on the canvas, the layout problems and the shot's picture problems), the linked lamps, the build
    time and the peak memory. "parts" adds what render does not record: what each datablock contributes to
    build_sha256 ({"object:<name>": sha256, "material:<name>": ...}, from scenehash.scene_digest), so two builds
    can be diffed part by part. The options are render's. Raises CannotRun when a `sets` entry is malformed (naming
    its key) or the shot adds no camera."""
    import bpy

    b = _build(shot, width, height, samples, sets)
    scene = bpy.context.scene
    if scene.camera is None:
        raise CannotRun("the shot added no camera")
    return {"canvas": [b.W, b.H], "build_sha256": b.build_sha256, "parts": b.parts,
            "layout": _layout(b.mod, b.W, b.H), "linked": _linked(scene), "seconds": {"build": round(b.secs, 1)},
            "peak_rss_mb": _peak_mb()}


def repeat(shot, *, runs=5, scale=0.25, samples=8, threads=8, seed=0, sets=(), out_dir=None):
    """Render the shot `runs` times, each in a new process, small, fast and without the denoiser, and return
    {"runs", "out_dir", "results"}: results holds each different outcome as {"png_sha256", "build_sha256", "runs"},
    in the order first seen, so a single entry means every run agreed.

    A scene can render two different pictures from one build in different processes while every render inside one
    process agrees (light linking did this on one page), and a single verify can pass by luck. The runs are kept in
    out_dir (default a new temporary folder) as run<N>.png and run<N>.json, replacing any already there. Raises
    ValueError for fewer than 2 runs and CannotRun when a run fails."""
    if runs < 2:
        raise ValueError("repeat needs at least 2 runs")
    out_dir = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="storybook3d-repeat-"))
    out_dir.mkdir(parents=True, exist_ok=True)
    seen = {}                                                       # (png, build) -> the runs that gave it
    for i in range(1, runs + 1):
        out = out_dir / f"run{i}.png"
        record = Path(str(out.with_suffix("")) + ".json")
        for old in (out, record):                                   # a reused folder must not answer for this run
            old.unlink(missing_ok=True)
        code = _in_new_process(stdout=subprocess.DEVNULL, shot=str(shot), out=str(out), scale=scale,
                               samples=samples, threads=threads, seed=seed, denoise=False, sets=list(sets))
        if code != 0:
            raise CannotRun(f"run {i} failed: storybook3d render exited {code}; its output is above (runs in "
                            f"{out_dir})")
        try:
            rec = json.loads(record.read_text())
            seen.setdefault((rec["png_sha256"], rec["build_sha256"]), []).append(i)
        except (OSError, ValueError, KeyError) as e:
            raise CannotRun(f"run {i} failed: its record {record} is missing or incomplete ({e!r})") from e
    return {"runs": runs, "out_dir": str(out_dir),
            "results": [{"png_sha256": png, "build_sha256": b, "runs": r} for (png, b), r in seen.items()]}


def _build_command(a):
    report = build(a.shot, width=a.width, height=a.height, samples=a.samples, sets=a.set)
    lay = report["layout"]
    W, H = report["canvas"]
    print(f"built in {report['seconds']['build']:.1f} s; build sha256 {report['build_sha256']}; canvas {W} x {H}; "
          f"words {lay['words']}")
    for label, box in lay["boxes"].items():
        print(f"  {label}: {box}")
    for p in lay["problems"]:
        print(f"layout: {p}")                                       # stdout: the layout is what build is for
    for p in lay["picture_problems"]:
        print(f"picture: {p}")
    for line in report["linked"]:
        print(f"linked: {line}")
    print(f"peak {report['peak_rss_mb']} MB (the build alone)")
    return 1 if lay["problems"] or lay["picture_problems"] else 0


def _verify_command(a):
    rec = verify(a.record, a.out)
    v = rec["verified"]
    if not v["same_build"]:
        print("the scene built differently (build_sha256); find the part with "
              "`python -m storybook3d.scenehash <shot> --parts a.json` run twice and diffed", file=sys.stderr)
    print(f"{'IDENTICAL' if v['identical'] else 'DIFFERENT'}: recorded {rec['png_sha256'][:16]}, now "
          f"{v['png_sha256_again'][:16]} ({v['seconds']['render']} s)")
    return 0 if v["identical"] else 1


def _repeat_command(a):
    report = repeat(a.shot, runs=a.runs, scale=a.scale, samples=a.samples, threads=a.threads, seed=a.seed,
                    sets=a.set, out_dir=a.out_dir)
    results, out_dir = report["results"], report["out_dir"]
    if len(results) == 1:
        (one,) = results
        print(f"IDENTICAL: {a.runs} of {a.runs} runs gave {one['png_sha256'][:16]} (build "
              f"{one['build_sha256'][:16]}); runs in {out_dir}")
        return 0
    print(f"DIFFERENT: {len(results)} different results from {a.runs} runs; runs in {out_dir}")
    for r in results:
        print(f"  image {r['png_sha256'][:16]}, build {r['build_sha256'][:16]}: runs {', '.join(map(str, r['runs']))}")
    return 1


_SET_HELP = ("a shot parameter, repeatable; a value starting with { or [ is JSON, otherwise a number, true, false, "
             "none or a string")


def add_set_arg(parser):
    """Add --set KEY=VALUE to an argparse parser and return it: the shot's parameters, repeatable, each checked as it is
    parsed so a malformed one stops the command before it builds. render, build and repeat take it this way, and so
    can a command built on this one."""
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", type=_set_arg, help=_SET_HELP)
    return parser


def _add_size_args(parser):
    """--width, --height and --samples, as render and build both take them."""
    parser.add_argument("--width", type=int, help="the canvas width in pixels (default: the shot's SIZE)")
    parser.add_argument("--height", type=int, help="the canvas height in pixels (default: the shot's SIZE)")
    parser.add_argument("--samples", type=int, help="Cycles samples (default: the shot's SAMPLES), also given to the "
                        "shot as params['samples']")
    return parser


def add_render_args(parser):
    """Add `storybook3d render`'s arguments to an argparse parser and return it: the shot, --out, and the flags for
    size, scale, crop, samples, adaptive threshold, threads, seed, denoiser and shot parameters (--set). main's render
    command is built this way, so a command built on this one (film3d) that builds its render command the same way,
    adding only its own flags, takes the same flags with the same defaults and cannot drift from storybook3d's."""
    parser.add_argument("shot")
    parser.add_argument("--out", required=True)
    _add_size_args(parser)
    parser.add_argument("--scale", type=float, default=1.0, help="render at this fraction of the size (previews)")
    parser.add_argument("--crop", type=lambda s: [int(v) for v in s.split(",")], help="x,y,w,h in full-size pixels")
    parser.add_argument("--adaptive-threshold", type=float)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-denoise", action="store_true")
    return add_set_arg(parser)


def render_kwargs(args):
    """The keyword arguments render() takes, from what a parser set up by add_render_args parsed. Arguments a caller
    added for itself (film3d's --hide, say) are not among them: the caller passes those to render() itself. A test
    checks that every argument add_render_args adds is read here, so none is dropped."""
    return {"shot": args.shot, "out": args.out, "width": args.width, "height": args.height, "scale": args.scale,
            "crop": args.crop, "samples": args.samples, "adaptive_threshold": args.adaptive_threshold,
            "threads": args.threads, "seed": args.seed, "denoise": not args.no_denoise, "sets": args.set}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="storybook3d", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_render_args(sub.add_parser("render", help="render a shot and write its record"))
    b = sub.add_parser("build", help="build a shot without rendering: layout boxes, problems, build hash, memory")
    b.add_argument("shot")
    add_set_arg(_add_size_args(b))
    v = sub.add_parser("verify", help="render a record's shot again and compare the hashes")
    v.add_argument("record")
    v.add_argument("--out", help="where to write the second image (default: a temporary folder)")
    p = sub.add_parser("repeat", help="render a shot in several new processes and check the images agree")
    p.add_argument("shot")
    p.add_argument("--runs", type=int, default=5, help="at least 2")
    p.add_argument("--scale", type=float, default=0.25)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    add_set_arg(p)
    p.add_argument("--out-dir", help="where to keep the runs (default: a temporary folder); run<N>.png and "
                   "run<N>.json already in it are replaced")
    a = ap.parse_args(argv)
    if a.cmd == "repeat" and a.runs < 2:
        ap.error("repeat needs --runs of at least 2")
    if a.cmd == "render":
        return _render_command(**render_kwargs(a))
    try:
        return {"build": _build_command, "verify": _verify_command, "repeat": _repeat_command}[a.cmd](a)
    except CannotRun as e:
        if str(e):
            print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
