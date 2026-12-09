"""Render a scene module with Blender's Cycles on the CPU, with every setting that affects the pixels fixed.

    .venv/bin/python tools/bpy_render.py <scene.py> --out <file.png> [--width 3000] [--height 1500]
        [--samples 128] [--threads 8] [--seed 0] [--no-denoise] [--set key=value ...]

The scene module defines build(params) and builds into an empty scene (factory settings, nothing in it), adding at
least a camera. It may change the colour management and world; the harness owns resolution, sampling, seed, threads,
denoising and output. params holds the --set values plus width, height, samples.

Pixels depend only on the scene, these settings and the bpy build: Cycles on the CPU, a fixed seed with the animated
seed off, a fixed sample count and adaptive threshold, a fixed thread count and tile size, OpenImageDenoise on the
CPU. Blender writes metadata into its PNGs; tools/canon.py re-encodes them, so render through tools/bench.py or
canonicalize afterwards.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parent.parent


def parse():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scene")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=3000)
    ap.add_argument("--height", type=int, default=1500)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--adaptive-threshold", type=float, default=0.01)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return ap.parse_args()


def value(s):
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(s.lower(), s)


def load(path):
    spec = importlib.util.spec_from_file_location("scene_module", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).resolve().parent))
    sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(mod)
    return mod


def _rel(path):
    """The scene's path inside this repository, or its file name when it lives elsewhere (no absolute paths)."""
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name


def main():
    a = parse()
    params = {k: value(v) for k, v in (s.split("=", 1) for s in a.set)}
    params.update(width=a.width, height=a.height, samples=a.samples)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"

    load(a.scene).build(params)
    if scene.camera is None:
        sys.exit("the scene module added no camera")

    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = a.width, a.height, 100
    r.threads_mode, r.threads = "FIXED", a.threads
    r.use_stamp = False
    for f in ("date", "time", "render_time", "frame", "frame_range", "memory", "hostname", "camera", "lens",
              "scene", "marker", "filename", "sequencer_strip", "note"):
        setattr(r, f"use_stamp_{f}", False)
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB" if not scene.render.film_transparent else "RGBA"
    r.image_settings.color_depth = "8"
    r.image_settings.compression = 90

    c = scene.cycles
    c.device = "CPU"
    c.samples = a.samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = a.adaptive_threshold
    c.seed, c.use_animated_seed = a.seed, False
    c.use_auto_tile, c.tile_size = True, 1024
    c.use_denoising = not a.no_denoise
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_use_gpu = False
    c.denoising_prefilter = "ACCURATE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"

    r.filepath = str(Path(a.out).resolve())
    t0 = time.monotonic()
    bpy.ops.render.render(write_still=True)
    secs = time.monotonic() - t0

    meta = {
        "toolchain": "blender-cycles",
        "bpy": bpy.app.version_string, "build_hash": bpy.app.build_hash.decode() if isinstance(bpy.app.build_hash, bytes) else bpy.app.build_hash,
        "python": sys.version.split()[0], "scene_module": _rel(a.scene),
        "size": [a.width, a.height], "samples": a.samples, "adaptive_threshold": a.adaptive_threshold,
        "seed": a.seed, "threads": a.threads, "denoiser": None if a.no_denoise else "OpenImageDenoise (CPU, accurate prefilter, albedo+normal)",
        "view_transform": scene.view_settings.view_transform, "look": scene.view_settings.look,
        "render_seconds": round(secs, 2), "params": params,
    }
    Path(a.out + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {a.out} in {secs:.1f} s")


if __name__ == "__main__":
    main()
