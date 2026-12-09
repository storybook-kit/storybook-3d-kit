"""Three flowers, each as people see it and as a bee sees it: a dandelion, a blue borage star and a pot marigold.

    tools/q .venv/bin/storybook3d render examples/garden_flower_pairs.py --out <file.png> [--scale 0.25 --samples 16]

Six hero plants in a row at bee height (flora.make_hero): each kind twice from the same seed, so the pair is the same
flower; the second of each pair is the `ultraviolet` variant, glowing violet-white with a bullseye centre and stripes
running in to the nectar. All six stand at one distance, so their sizes compare truly. The bed and the
garden lie out of focus behind. A study sheet for HONEY-05, not a page.
Every number can be overridden with --set name=value.
"""
import dataclasses
import math

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import light
from storybook3d.sets import garden

SIZE = (3200, 1600)
SAMPLES = 64
WORDS = None
SPREAD = False
KINDS = (("dandelion", 9.0), ("borage", 6.2), ("marigold", 14.0))                  # kind, flower radius in units
_g = None


def build(params):
    g = params.get
    global _g
    eye = np.array([g("cam_x", -300.0), g("cam_y", 0.0), g("eye", 100.0)])
    heading = math.radians(g("heading", 40.0))
    f = np.array([math.sin(heading), math.cos(heading), 0.0])
    r = np.array([f[1], -f[0], 0.0])
    lens = g("lens", 85.0)
    tan = 18.0 / lens
    target = eye + f * 100.0
    light.outdoor(g("time", "late_morning"), sun_azimuth=g("sun_azimuth", math.degrees(heading) + 150.0),
                  sun_elevation=g("sun_elevation", 36.0), cloud_band=(2.0, 20.0), exposure=g("exposure", None))
    kit.cycles_quality(diffuse=3, glossy=3, transmission=6, transparent=16, clamp_indirect=5.0)
    view = garden.View(eye, target, lens=lens, aspect=params["width"] / params["height"])
    at = lambda ahead, side: tuple((eye + f * ahead + r * side)[:2])
    heroes = []
    ahead = g("ahead", 420.0)                                                       # all six at one distance: true relative sizes
    places = (-0.80, -0.50, -0.16, 0.12, 0.47, 0.81)                                # across the frame, -1 left edge .. +1 right edge
    for i, (kind, radius) in enumerate(KINDS):
        for j, uv in enumerate((False, True)):
            head = eye + f * ahead + r * (places[2 * i + j] * tan * ahead) + np.array([0.0, 0.0, g("rise", 5.0)])
            heroes.append(dict(kind=kind, head_at=tuple(head), yaw=-math.degrees(heading), ultraviolet=uv,
                               seed=g("flower_seed", 11) + i, clear=40.0,
                               facing=(0.0, -0.92, -0.15 if kind == "borage" else 0.38)))
    layout = dataclasses.replace(garden.Layout(), clover_patch=(*at(120.0, 0.0), 420.0),
                                 bed=(*at(2400.0, 0.0), 1300.0, 420.0, 180.0 - math.degrees(heading)))
    _g = garden.make_garden(season=g("season", "spring"), seed=g("seed", 1), view=view, layout=layout, heroes=heroes,
                            clear=[(eye[0], eye[1], 90.0)], density=g("density", 1.0), near=g("near", 420.0))
    cam = kit.camera("camera", tuple(eye), tuple(target), lens=lens, clip=(2.0, 200000.0))
    kit.depth_of_field(cam, float(g("focus", 418.0)), g("lens_radius", 0.8))


def key_objects():
    return {h.name: bpy.data.objects[f"{h.name}.flower"] for h in _g.heroes}
