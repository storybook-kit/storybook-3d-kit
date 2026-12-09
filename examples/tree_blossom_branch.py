"""A branch of the old apple tree in blossom, close: the set piece for a bee among the flowers (HONEY-08).

    tools/q .venv/bin/storybook3d render examples/tree_blossom_branch.py --out <file.png> [--scale 0.25 --samples 16]
    ... --set season=late_spring | summer | autumn

One branch from apple_tree.make_branch against the sky, at bee scale: pink-and-white blossom with buds and young
leaves. The branch hands back where each open blossom is and which way it faces, for landing a bee. A study, not a
page. Every number can be overridden with --set name=value.
"""
import numpy as np

from storybook3d import core as kit
from storybook3d import light
from storybook3d.sets import apple_tree

SIZE = (3200, 1600)
SAMPLES = 64
WORDS = None
SPREAD = False
_b = None


def build(params):
    g = params.get
    global _b
    light.outdoor(g("time", "midday"), sun_azimuth=g("sun_azimuth", 230.0), sun_elevation=g("sun_elevation", 52.0),
                  cloud_band=(3.0, 50.0), cloud_seed=g("cloud_seed", 3), exposure=g("exposure", None))
    kit.cycles_quality(diffuse=3, glossy=3, transmission=6, transparent=16, clamp_indirect=5.0)
    _b = apple_tree.make_branch(location=(-170.0, 0.0, 1000.0), toward=(1.0, 0.1, 0.12), season=g("season", "spring"),
                                seed=g("seed", 5), length=g("length", 340.0), sprays=int(g("sprays", 5)))
    at, facing = _b.blossoms[int(g("blossom", 7)) % len(_b.blossoms)]               # focus on one open blossom
    target = np.array([g("aim_x", 20.0), 0.0, 1000.0 + g("aim_z", 62.0)])
    eye = target + np.array([g("cam_x", 40.0), -g("distance", 430.0), g("cam_z", -130.0)])
    cam = kit.camera("camera", tuple(eye), tuple(target), lens=g("lens", 50.0), clip=(2.0, 200000.0))
    kit.depth_of_field(cam, float(np.linalg.norm(at - eye)), g("lens_radius", 0.9))


def key_objects():
    return {"branch": _b.objects[1]}
