"""The garden from a bee's height: a 3200 x 1600 spread among the white clover, looking across to the flower bed.

    tools/q .venv/bin/storybook3d render examples/garden_bee_height.py --out <file.png> [--scale 0.25 --samples 16]
    ... --set ultraviolet=1        the dandelion, the borage and the pot marigold as a bee sees them

Clover heads and leaves stand close on both pages; a dandelion and a pot marigold rise on the left page, a blue borage
star hangs on the right, each a full-detail hero plant at an exact point; Spanish lavender and the rest of the bed
stand behind, then the tree and the sky. The camera hovers 9 cm above the ground, just over the clover heads. The top band is sky and soft
distance; nothing key sits in the fold strip. Every number can be overridden with --set name=value.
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
WORDS = "top"
SPREAD = True
_g = None


def build(params):
    g = params.get
    global _g
    uv = bool(g("ultraviolet", 0))
    eye = np.array([g("cam_x", -420.0), g("cam_y", 180.0), g("eye", 46.0)])
    heading = math.radians(g("heading", 74.0))                                      # compass bearing the camera looks along
    f = np.array([math.sin(heading), math.cos(heading), 0.0])
    r = np.array([f[1], -f[0], 0.0])
    lens, shift = g("lens", 30.0), g("shift", 0.05)
    target = eye + f * 100.0 + np.array([0.0, 0.0, g("tilt", 0.5)])
    light.outdoor(g("time", "late_morning"), sun_azimuth=g("sun_azimuth", math.degrees(heading) + 108.0),
                  sun_elevation=g("sun_elevation", 46.0), cloud_band=(1.5, 8.5), cloud_seed=g("cloud_seed", 1),
                  exposure=g("exposure", None))
    kit.cycles_quality(diffuse=3, glossy=3, transmission=6, transparent=16, clamp_indirect=5.0)
    view = garden.View(eye, target, lens=lens, aspect=params["width"] / params["height"], shift_y=shift)
    at = lambda ahead, side: tuple((eye + f * ahead + r * side)[:2])                # a ground point by distance ahead and to the right
    # the bed lies just beyond the clover, across the view
    layout = dataclasses.replace(garden.Layout(), clover_patch=(eye[0] + f[0] * 150.0, eye[1] + f[1] * 150.0, 520.0),
                                 bed=(*at(g("bed_ahead", 1400.0), 60.0), 1000.0, 400.0, 180.0 - math.degrees(heading)))
    yaw = -math.degrees(heading)                                                    # the heroes' own -Y turned to the camera
    heroes = [dict(kind="dandelion", at=at(g("dandelion_ahead", 170.0), g("dandelion_side", -64.0)), ultraviolet=uv, height=62.0,
                   yaw=yaw, facing=(0.0, -0.75, 0.7), clear=26.0),
              dict(kind="marigold", at=at(g("marigold_ahead", 345.0), g("marigold_side", -42.0)), ultraviolet=uv, height=88.0,
                   yaw=yaw, facing=(0.0, -0.85, 0.55), clear=40.0),
              dict(kind="borage", at=at(g("borage_ahead", 300.0), g("borage_side", 105.0)), ultraviolet=uv,
                   height=g("borage_height", 84.0), yaw=yaw + 15.0, facing=(0.1, -0.85, -0.3), clear=45.0),
              dict(kind="clover", at=at(g("clover_ahead", 100.0), g("clover_side", 30.0)), height=38.0, clear=14.0)]
    _g = garden.make_garden(season=g("season", "spring"), seed=g("seed", 1), view=view, layout=layout, heroes=heroes,
                            clear=[(eye[0], eye[1], g("clear", 75.0))], density=g("density", 1.0), near=g("near", 520.0))
    cam = kit.camera("camera", tuple(eye), tuple(target), lens=lens, clip=(2.0, 200000.0))
    cam.data.shift_y = shift
    kit.depth_of_field(cam, float(g("focus", 215.0)), g("lens_radius", 0.5))


def key_objects():
    return {k: bpy.data.objects[f"hero.{k}.{i}.flower"] for i, k in enumerate(("dandelion", "marigold", "borage"))}
