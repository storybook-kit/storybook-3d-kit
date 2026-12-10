"""The old apple tree in spring, summer and autumn: the same tree three times, side by side on a lawn.

    tools/q .venv/bin/storybook3d render examples/tree_seasons.py --out <file.png> [--scale 0.25 --samples 16]
    ... --set only=late_spring     one tree alone, nearer (spring, late_spring, summer or autumn)

Left to right: blossom, green leaves, red apples among yellowing leaves. Each trunk shows its hollow and the round
entrance. Every number can be overridden with --set name=value.
"""
import dataclasses

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import light
from storybook3d.sets import apple_tree, garden

SIZE = (3200, 1600)
SAMPLES = 48
WORDS = None
SPREAD = False
_trees = []


def build(params):
    g = params.get
    only = g("only", None)
    seasons = [only] if only else ["spring", "summer", "autumn"]
    gap = g("gap", 2950.0)
    xs = [(i - (len(seasons) - 1) / 2) * gap for i in range(len(seasons))]
    lens = g("lens", 50.0)
    dist = g("distance", 5200.0 if only else 13000.0)
    eye = np.array([0.0, -dist, g("eye", 600.0)])
    target = np.array([0.0, 0.0, g("aim", 930.0)])
    light.outdoor(g("time", "late_morning"), sun_azimuth=g("sun_azimuth", 215.0), sun_elevation=g("sun_elevation", 40.0),
                  cloud_band=(2.0, 30.0), cloud_seed=g("cloud_seed", 4), exposure=g("exposure", None))
    kit.cycles_quality(diffuse=3, glossy=2, transmission=4, transparent=12, clamp_indirect=5.0)
    view = garden.View(eye, target, lens=lens, aspect=params["width"] / params["height"])
    half = gap * len(seasons) / 2 + 2500.0
    layout = dataclasses.replace(garden.Layout(), extent=(-half, -dist - 2500.0, half, 3600.0), tree=(1e6, 1e6),
                                 clover_patch=(0.0, -900.0, 2600.0), bed=(1e6, 1e6, 10.0, 10.0, 0.0), house=(1e6, 1e6))
    garden.make_garden(season="spring", seed=g("seed", 1), view=view, layout=layout,
                       include={"ground", "lawn", "clover", "flowers", "hedge"}, density=g("density", 1.0))
    _trees.clear()
    for x, season in zip(xs, seasons):
        _trees.append(apple_tree.make_tree(location=(x, 0.0, 0.0), season=season, seed=g("tree_seed", 10),
                                           entrance_azimuth=g("entrance_azimuth", -72.0), detail=g("detail", "near"),
                                           glow=g("glow", 0.0), name=f"tree.{season}", ground_z=26.0))
        light.shade_lift(_trees[-1].wood, g("lift", 0.24))         # each trunk sits in its crown's shade
    kit.camera("camera", tuple(eye), tuple(target), lens=lens, clip=(20.0, 200000.0))


def key_objects():
    return {t.name: t.trunk for t in _trees}
