"""storybook3d: render a shot to a PNG with a reproducible record, or check that a record still reproduces.

    storybook3d render <shot.py> --out <page.png> [--width W --height H] [--scale 0.25] [--crop x,y,w,h]
        [--samples N] [--adaptive-threshold T] [--threads 8] [--seed 0] [--no-denoise] [--set key=value ...]
    storybook3d build <shot.py> [--width W --height H] [--samples N] [--set key=value ...]
    storybook3d verify <page.json> [--out <other.png>]
    storybook3d repeat <shot.py> [--runs 5] [--scale 0.25] [--samples 8] [--threads 8] [--seed 0]
        [--set key=value ...] [--out-dir <dir>]

render builds the shot in an empty Blender scene, hashes the build deeply (storybook3d.scenehash: topology order,
attributes, node trees, lights), renders it with Cycles on the CPU, re-encodes the image without metadata
(storybook3d.canon), writes <page>.json beside it and prints `sha256 <hash>  <file>`. The record names the
shot by its path inside its git repository, with the commit, a hash of every source file it used, the versions and
every setting that affects the pixels; it holds no absolute paths.

build builds the shot as render would and stops there: it prints the build time, the build's deep hash, each key
object's box on the canvas, the layout problems and the build's peak memory, in seconds rather than a render's
minutes. It exits 0 with no layout problems, 1 with some, 2 when the shot adds no camera.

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

A shot module defines build(params) and may define:
  SIZE = (3200, 1600)        canvas size in pixels (--width/--height override)
  SAMPLES = 64               Cycles samples (--samples overrides); ADAPTIVE_THRESHOLD = 0.01
  WORDS = "top"              where the words go: "top", "bottom" or None
  SPREAD = True              a two-page spread (checked for the fold strip); False for a single picture
  key_objects() -> {label: object or [objects]}   checked against the fold strip, the words band and the edges
params holds the --set values plus width, height and samples.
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


def _value(s):
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None}.get(s.lower(), s)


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


class Built(NamedTuple):
    """A shot built in an empty scene: its module, canvas, samples and parameters, the build time and deep hash."""
    mod: object
    W: int
    H: int
    samples: int
    params: dict
    secs: float
    build_sha256: str


def _build(shot, width=None, height=None, samples=None, sets=()):
    """Build the shot in an empty scene, as render and build both do. A size or samples left None is the shot's own
    (SIZE, SAMPLES); `sets` are "key=value" shot parameters."""
    import bpy

    from . import scenehash

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.view_settings.view_transform = "AgX"

    mod = load_shot(shot)
    W, H = getattr(mod, "SIZE", (3200, 1600))
    W, H = width or W, height or H
    samples = samples or getattr(mod, "SAMPLES", 64)
    params = {k: _value(v) for k, v in (s.split("=", 1) for s in sets)}
    params.update(width=W, height=H, samples=samples)

    scene.render.resolution_x, scene.render.resolution_y = W, H   # so a shot can compose in pixels while it builds
    t0 = time.monotonic()
    mod.build(params)
    build_secs = time.monotonic() - t0
    build_sha256, _ = scenehash.scene_digest()
    return Built(mod, W, H, samples, params, build_secs, build_sha256)


def _layout(mod, W, H):
    """The words band the shot asks for, and its key objects' boxes and layout problems."""
    from . import layout

    words = getattr(mod, "WORDS", "top")
    if not hasattr(mod, "key_objects"):
        return words, {}, []
    boxes, problems = layout.check(mod.key_objects(), words=words, canvas=layout.Canvas(W, H),
                                   fold=getattr(mod, "SPREAD", True))
    return words, boxes, problems


def _linked(scene):
    """Every object in the scene whose light or shadow is linked to a collection, as "<name>: lights only '<c>'" or
    "<name>: shadowed only by '<c>'", sorted. Across fresh processes, linked lamps gave two different pictures from
    one build (HONEY-07: 7 of 18 runs), so a page meant to reproduce should have none."""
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


def render(a):
    import bpy

    from . import canon

    mod, W, H, samples, params, build_secs, build_sha256 = _build(a.shot, a.width, a.height, a.samples, a.set)
    threshold = a.adaptive_threshold or getattr(mod, "ADAPTIVE_THRESHOLD", 0.01)
    scene = bpy.context.scene
    if scene.camera is None:
        sys.exit("the shot added no camera")

    r = scene.render
    r.resolution_x, r.resolution_y = W, H
    r.resolution_percentage = round(a.scale * 100)
    if a.crop:
        x, y, w, h = a.crop
        r.use_border, r.use_crop_to_border = True, True
        r.border_min_x, r.border_max_x = x / W, (x + w) / W
        r.border_min_y, r.border_max_y = 1 - (y + h) / H, 1 - y / H
    r.threads_mode, r.threads = "FIXED", a.threads
    r.use_persistent_data = False
    r.use_stamp = False
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = "PNG", "RGB", "8"

    c = scene.cycles
    c.device = "CPU"
    c.samples = samples
    c.use_adaptive_sampling, c.adaptive_threshold = True, threshold
    c.seed, c.use_animated_seed = a.seed, False
    c.use_auto_tile, c.tile_size = True, TILE
    c.use_denoising = not a.no_denoise
    c.denoiser, c.denoising_use_gpu = "OPENIMAGEDENOISE", False
    # FAST: one OIDN filter instead of three (albedo and normal are not prefiltered). At 3200 x 1600 it peaks about
    # 2 GB lower than ACCURATE; A/B on the garden, the entrance and the portrait's fuzz found no visible difference.
    c.denoising_prefilter, c.denoising_input_passes = "FAST", "RGB_ALBEDO_NORMAL"

    words, boxes, problems = _layout(mod, W, H)
    for p in problems:
        print(f"layout: {p}", file=sys.stderr)
    linked = _linked(scene)
    for line in linked:
        print(f"linked: {line}", file=sys.stderr)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.png"
        r.filepath = str(raw)
        t0 = time.monotonic()
        bpy.ops.render.render(write_still=True)
        secs = time.monotonic() - t0
        hashes = canon.canonicalize(str(raw), str(out))

    record = {
        "image": out.name,
        "png_sha256": hashes["png_sha256"],
        "pixels_sha256": hashes["pixels_sha256"],
        "size": hashes["size"],
        "build_sha256": build_sha256,
        "source": {**source_record(a.shot, used_sources(a.shot)), "shot_params": {k: v for k, v in params.items()
                                                             if k not in ("width", "height", "samples")}},
        "settings": {"width": W, "height": H, "scale": a.scale, "crop": a.crop, "samples": samples,
                     "adaptive_threshold": threshold, "seed": a.seed, "threads": a.threads, "tile_size": TILE,
                     "denoiser": None if a.no_denoise else "OpenImageDenoise CPU, fast prefilter, albedo+normal",
                     "view_transform": scene.view_settings.view_transform, "look": scene.view_settings.look},
        "versions": {"bpy": bpy.app.version_string, "bpy_build": bpy.app.build_hash.decode()
                     if isinstance(bpy.app.build_hash, bytes) else bpy.app.build_hash,
                     "python": sys.version.split()[0], "numpy": __import__("numpy").__version__,
                     "pillow": __import__("PIL").__version__, "storybook3d": __import__(__package__).__version__},
        "layout": {"words": words, "boxes": boxes, "problems": problems},
        "linked": linked,
        "seconds": {"build": round(build_secs, 1), "render": round(secs, 1)},
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20),
    }
    Path(str(out.with_suffix("")) + ".json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"sha256 {hashes['png_sha256']}  {out}")
    return 0


def verify(a):
    rec_path = Path(a.record)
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
        print(f"cannot find the shot {src['path']} (run from inside its repository)", file=sys.stderr)
        return 2
    now = sources_sha256(src["files"], _repo_top(shot))
    if now != src["source_sha256"]:
        print(f"the source files differ from the record (now {(now or 'a file is missing')[:16]}, recorded "
              f"{src['source_sha256'][:16]}); check out commit {src['commit']}", file=sys.stderr)
        return 2
    s = rec["settings"]
    out = Path(a.out) if a.out else Path(tempfile.mkdtemp()) / rec["image"]
    cmd = [sys.executable, "-m", "storybook3d.cli", "render", str(shot), "--out", str(out),
           "--width", str(s["width"]), "--height", str(s["height"]), "--scale", str(s["scale"]),
           "--samples", str(s["samples"]), "--adaptive-threshold", str(s["adaptive_threshold"]),
           "--seed", str(s["seed"]), "--threads", str(s["threads"])]
    if s.get("crop"):
        cmd += ["--crop", ",".join(map(str, s["crop"]))]
    if not s.get("denoiser"):
        cmd.append("--no-denoise")
    for k, v in src.get("shot_params", {}).items():
        cmd += ["--set", f"{k}={v}"]
    res = subprocess.run(cmd)
    if res.returncode != 0:
        return 2
    again = json.loads(Path(str(out.with_suffix("")) + ".json").read_text())
    same = again["png_sha256"] == rec["png_sha256"]
    same_build = again.get("build_sha256") == rec.get("build_sha256")
    if not same_build:
        print("the scene built differently (build_sha256); find the part with "
              "`python -m storybook3d.scenehash <shot> --parts a.json` run twice and diffed", file=sys.stderr)
    rec["verified"] = {"identical": same, "png_sha256_again": again["png_sha256"], "same_build": same_build,
                       "seconds": again["seconds"], "peak_rss_mb": again["peak_rss_mb"],
                       "when": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    rec_path.write_text(json.dumps(rec, indent=2) + "\n")
    print(f"{'IDENTICAL' if same else 'DIFFERENT'}: recorded {rec['png_sha256'][:16]}, now {again['png_sha256'][:16]}"
          f" ({again['seconds']['render']} s)")
    return 0 if same else 1


def build(a):
    import bpy

    b = _build(a.shot, a.width, a.height, a.samples, a.set)
    if bpy.context.scene.camera is None:
        print("the shot added no camera", file=sys.stderr)
        return 2
    words, boxes, problems = _layout(b.mod, b.W, b.H)
    print(f"built in {b.secs:.1f} s; build sha256 {b.build_sha256}; canvas {b.W} x {b.H}; words {words}")
    for label, box in boxes.items():
        print(f"  {label}: {box}")
    for p in problems:
        print(f"layout: {p}")                                       # stdout: the layout is what build is for
    for line in _linked(bpy.context.scene):
        print(f"linked: {line}")
    print(f"peak {round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)} MB (the build alone)")
    return 1 if problems else 0


def repeat(a):
    out_dir = Path(a.out_dir) if a.out_dir else Path(tempfile.mkdtemp(prefix="storybook3d-repeat-"))
    out_dir.mkdir(parents=True, exist_ok=True)
    seen = {}                                                       # (png, build) -> the runs that gave it
    for i in range(1, a.runs + 1):
        out = out_dir / f"run{i}.png"
        record = Path(str(out.with_suffix("")) + ".json")
        for old in (out, record):                                   # a reused folder must not answer for this run
            old.unlink(missing_ok=True)
        cmd = [sys.executable, "-m", "storybook3d.cli", "render", a.shot, "--out", str(out), "--scale", str(a.scale),
               "--samples", str(a.samples), "--threads", str(a.threads), "--seed", str(a.seed), "--no-denoise"]
        for kv in a.set:
            cmd += ["--set", kv]
        code = subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode
        if code != 0:
            print(f"run {i} failed: storybook3d render exited {code}; its output is above (runs in {out_dir})",
                  file=sys.stderr)
            return 2
        try:
            rec = json.loads(record.read_text())
            seen.setdefault((rec["png_sha256"], rec["build_sha256"]), []).append(i)
        except (OSError, ValueError, KeyError) as e:
            print(f"run {i} failed: its record {record} is missing or incomplete ({e!r})", file=sys.stderr)
            return 2
    if len(seen) == 1:
        (png, build), = seen
        print(f"IDENTICAL: {a.runs} of {a.runs} runs gave {png[:16]} (build {build[:16]}); runs in {out_dir}")
        return 0
    print(f"DIFFERENT: {len(seen)} different results from {a.runs} runs; runs in {out_dir}")
    for (png, build), runs in seen.items():
        print(f"  image {png[:16]}, build {build[:16]}: runs {', '.join(map(str, runs))}")
    return 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="storybook3d", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="render a shot and write its record")
    r.add_argument("shot")
    r.add_argument("--out", required=True)
    r.add_argument("--width", type=int)
    r.add_argument("--height", type=int)
    r.add_argument("--scale", type=float, default=1.0, help="render at this fraction of the size (previews)")
    r.add_argument("--crop", type=lambda s: [int(v) for v in s.split(",")], help="x,y,w,h in full-size pixels")
    r.add_argument("--samples", type=int)
    r.add_argument("--adaptive-threshold", type=float)
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--no-denoise", action="store_true")
    r.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    b = sub.add_parser("build", help="build a shot without rendering: layout boxes, problems, build hash, memory")
    b.add_argument("shot")
    b.add_argument("--width", type=int)
    b.add_argument("--height", type=int)
    b.add_argument("--samples", type=int, help="as given to render, for a shot that reads them while building")
    b.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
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
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--out-dir", help="where to keep the runs (default: a temporary folder); run<N>.png and "
                   "run<N>.json already in it are replaced")
    a = ap.parse_args(argv)
    if a.cmd == "repeat" and a.runs < 2:
        ap.error("repeat needs --runs of at least 2")
    return {"render": render, "build": build, "verify": verify, "repeat": repeat}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
