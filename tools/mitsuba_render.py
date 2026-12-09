"""Render a scene module with Mitsuba 3 on the CPU (scalar_rgb variant).

    .venv/bin/python tools/mitsuba_render.py <scene.py> --out <file.png> [--width 3000] [--height 1500]
        [--spp 256] [--passes 1] [--threads 8] [--seed 0] [--set key=value ...]

The scene module defines build(params) -> dict for mi.load_dict (shapes, emitters, integrator, sensor). The sensor's
film must be params["width"] x params["height"]; its sampler's sample_count is set from --spp here. It may define
tonemap(rgb: numpy float32 HxWx3, linear) -> numpy float32 sRGB-encoded 0..1; otherwise the linear image is clipped
and sRGB-encoded.

--passes N renders N images of spp/N samples each (seeds seed .. seed+N-1) and hands the stack (N, H, W, 3) to the
module's combine(stack) -> (H, W, 3), or averages them. A module uses this to reject fireflies: a pixel value that
only one pass saw is an outlier, and can be pulled toward the others before averaging.

build() may also return a list of scene dicts: light layers of one picture (the same geometry, different lamps),
rendered one after another and added, which is exact because light adds. Mitsuba's path tracer picks one lamp per
light sample with equal odds, so a small lamp in the same scene as the sun takes half the sun's samples; in its own
layer it takes none. A layer dict may carry "_layer": {"spp_scale": 0.25, "crop": [x0, y0, width, height]} to
render with fewer samples, or only the part of the film its lamp reaches.

scalar_rgb is the variant that runs without libLLVM; the llvm_* variants need a system LLVM, not installed here.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
VARIANT = "scalar_rgb"


def value(s):
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(s.lower(), s)


def srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _rel(path):
    """The scene's path inside this repository, or its file name when it lives elsewhere (no absolute paths)."""
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scene")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=3000)
    ap.add_argument("--height", type=int, default=1500)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()

    mi.set_variant(VARIANT)
    dr.set_thread_count(a.threads)
    params = {k: value(v) for k, v in (s.split("=", 1) for s in a.set)}
    if a.passes < 1 or a.spp % a.passes:
        ap.error("--spp must be a multiple of --passes")
    per_pass = a.spp // a.passes
    params.update(width=a.width, height=a.height, spp=a.spp)

    spec = importlib.util.spec_from_file_location("scene_module", a.scene)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(a.scene).resolve().parent))
    sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(mod)

    built = mod.build(params)
    layers = built if isinstance(built, list) else [built]
    img = np.zeros((a.height, a.width, 3), dtype=np.float32)
    load_secs = secs = 0.0
    for d in layers:
        opts = d.pop("_layer", {})
        spp = max(1, int(round(per_pass * opts.get("spp_scale", 1.0))))
        d["sensor"]["sampler"] = {**d["sensor"].get("sampler", {"type": "independent"}), "sample_count": spp}
        x0, y0, w, h = opts.get("crop", (0, 0, a.width, a.height))
        if "crop" in opts:
            d["sensor"]["film"] = {**d["sensor"]["film"], "crop_offset_x": x0, "crop_offset_y": y0, "crop_width": w,
                                   "crop_height": h}
        t0 = time.monotonic()
        scene = mi.load_dict(d)
        load_secs += time.monotonic() - t0
        t0 = time.monotonic()
        stack = np.stack([np.array(mi.render(scene, seed=a.seed + i, spp=spp), dtype=np.float32)[..., :3]
                          for i in range(a.passes)])
        secs += time.monotonic() - t0
        if a.passes == 1:
            part = stack[0]
        else:
            part = np.asarray(mod.combine(stack) if hasattr(mod, "combine") else stack.mean(0), dtype=np.float32)
        img[y0:y0 + h, x0:x0 + w] += part
        del stack, scene
    out = mod.tonemap(img) if hasattr(mod, "tonemap") else srgb(img)
    Image.fromarray(np.round(np.clip(out, 0, 1) * 255).astype(np.uint8), "RGB").save(a.out)

    Path(a.out + ".meta.json").write_text(json.dumps({
        "toolchain": "mitsuba3", "mitsuba": mi.__version__, "drjit": dr.__version__, "variant": VARIANT,
        "python": sys.version.split()[0], "scene_module": _rel(a.scene),
        "size": [a.width, a.height], "spp": a.spp, "passes": a.passes, "layers": len(layers), "seed": a.seed, "threads": a.threads,
        "load_seconds": round(load_secs, 2), "render_seconds": round(secs, 2), "params": params,
    }, indent=2) + "\n")
    print(f"wrote {a.out} in {secs:.1f} s (scene load {load_secs:.1f} s)")


if __name__ == "__main__":
    main()
