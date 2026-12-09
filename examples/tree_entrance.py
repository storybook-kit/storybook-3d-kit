"""The hive entrance, close: the small round hole in the old apple tree's trunk at bee scale, a 3200 x 1600 spread.

    tools/q .venv/bin/storybook3d render examples/tree_entrance.py --out <file.png> [--scale 0.25 --samples 16]
    ... --set glow=1 --set time=sunset        the warm glow from inside, at sunset (HONEY-11, HONEY-12)
    ... --set bee=0                           without the bee

A study, not a page: the entrance (3.6 cm across) sits left of centre with its worn lip and the hollow's collar round
it; the plated bark runs off to the right, where the trunk turns away and the garden shows beyond, out of focus. One
Clover stands on the lip below the hole, for scale only.
Every number can be overridden with --set name=value.
"""
import dataclasses
import math

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import frame as fr
from storybook3d import light
from storybook3d.sets import garden

SIZE = (3200, 1600)
SAMPLES = 48
WORDS = None
SPREAD = False
_keys = {}


def build(params):
    g = params.get
    time = g("time", "early_morning")
    L = garden.Layout()
    tx, ty = L.tree
    faces = np.array([L.tree_faces[0] - tx, L.tree_faces[1] - ty, 0.0])
    az = math.degrees(math.atan2(faces[1], faces[0]))                              # the side of the trunk the entrance is on
    # the sun stands off to one side of the entrance's facing (negative: its right), low enough to rake the bark
    bearing = (90.0 - az) % 360.0
    warm = g("sun_warmth", 0.65)                                                    # 1 keeps the preset's golden sun; less lets the bark's
    sun = tuple(1.0 + (c - 1.0) * warm for c in light.PRESETS[time]["sun_color"])   # own greys and greens show
    light.outdoor(time, sun_azimuth=g("sun_azimuth", bearing + g("sun_side", -36.0)), sun_elevation=g("sun_elevation", None),
                  cloud_band=(3.0, 30.0), exposure=g("exposure", None), sun_color=sun,
                  # what lights the bark from below is the shaded earth at the tree's foot, not a green lawn
                  ground=g("ground", "#6a6455"))
    kit.cycles_quality(diffuse=3, glossy=3, transmission=6, transparent=12, clamp_indirect=5.0)

    # the camera's place is known before the tree is built: beside the entrance's outward axis, a hand's width away
    n = kit.unit(faces)
    x = np.cross([0.0, 0.0, 1.0], n)
    near = np.array([tx, ty, 430.0]) + n * 160.0
    eye = near + n * g("cam_out", 120.0) + x * g("cam_side", -45.0) + np.array([0.0, 0.0, g("cam_up", 6.0)])
    target = near + x * g("aim_side", 14.0) + np.array([0.0, 0.0, g("aim_up", 1.0)])
    lens = g("lens", 50.0)
    view = garden.View(eye, target, lens=lens, aspect=params["width"] / params["height"])
    gd = garden.make_garden(season=g("season", "late_spring"), seed=g("seed", 1), view=view, layout=L,
                            density=g("density", 1.0), near=0.0,
                            tree=dict(detail=(g("fine", 0.2), g("fine_radius", 50.0), 5.0), detail_centre=(g("fine_right", 16.0), 0.0),
                                      glow=g("glow", 0.0),
                                      canopy=g("canopy", 1.0)))
    tree = gd.tree
    E = tree.entrance_matrix
    o, ex, ey, ez = E[:3, 3], E[:3, 0], E[:3, 1], E[:3, 2]
    eye = o + ez * g("cam_out", 120.0) + ex * g("cam_side", -45.0) + ey * g("cam_up", 6.0)
    target = o + ex * g("aim_side", 14.0) + ey * g("aim_up", 1.0)
    cam = kit.camera("camera", tuple(eye), tuple(target), lens=lens, clip=(1.0, 200000.0))
    kit.depth_of_field(cam, tree.entrance, g("lens_radius", 0.25))
    _keys.clear()
    if g("bee", 1):
        from storybook3d.cast import bee
        p, nrm = tree.on_bark(g("bee_a", -3.0), g("bee_b", -11.5))             # on the lip under the hole, where guards stand
        root = bee.make_clover(bpy.context.scene.collection, pose=dict(leg_tuck=0.0, wing_raise=18.0, wing_sweep=62.0),
                               fuzz_density=g("fuzz_density", 2500.0), name="Clover")
        up = kit.unit(np.array([-0.45, 0.0, 1.0]) @ np.stack([ex, ey, ez]))          # heading up the trunk, toward the hole
        fwd = kit.unit(up - nrm * (up @ nrm))
        R = np.stack([np.cross(-fwd, nrm), -fwd, nrm], 1)                           # her axes: left +X, forward -Y, up +Z
        root.matrix_world = kit.to_matrix(kit.frame(p + nrm * g("bee_lift", 1.15), R))
        _keys["Clover"] = root


def key_objects():
    return dict(_keys)
