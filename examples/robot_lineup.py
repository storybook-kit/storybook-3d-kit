"""The kit's example robot in every pose and expression, side by side on a studio sweep, 3200 x 1600.

    tools/q .venv/bin/storybook3d render examples/robot_lineup.py --out <file.png> [--scale 0.25 --samples 16]

Left to right: standing calm, waving happy, walking, and surprised, each turned a little toward the camera. Each robot has its own seed, so the tin's speckle differs.
"""
import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d.example import robot

SIZE = (3200, 1600)
SAMPLES = 64
WORDS = "top"
SPREAD = True
_key = {}

ROBOTS = (
    ("calm", dict(pose="stand", expression="calm", heading=15.0)),
    ("wave", dict(pose="wave", expression="happy", heading=5.0)),
    ("step1", dict(pose="walk", phase=1, expression="calm", heading=-25.0)),
    ("surprised", dict(pose="stand", expression="surprised", heading=-20.0)),
)


def build(params):
    g = params.get
    scene = bpy.context.scene.collection
    kit.look("Khronos PBR Neutral")
    kit.studio_world("#f3ead8", "#d9c9a8", light=0.35)
    floor = kit.grid(4, 4, lambda u, v: np.stack([(u - 0.5) * 600.0, (v - 0.5) * 600.0, np.zeros_like(u)], -1))
    floor.to_object("floor", scene, None, kit.mat_soft("floor", "#e8dcc2", rough=0.85))
    gap = g("gap", 26.0)
    for i, (key, kw) in enumerate(ROBOTS):
        x = (i - (len(ROBOTS) - 1) / 2) * gap
        _key[key] = robot.make_robot(scene, seed=11 + i, location=(x, 0.0, 0.0), name=f"Robot {key}", **kw)
    kit.area_light("key", (-60.0, -90.0, 110.0), (0.0, 0.0, 10.0), 60.0, 90000.0)
    kit.area_light("rim", (70.0, 80.0, 60.0), (0.0, 0.0, 12.0), 40.0, 30000.0)
    kit.camera("camera", (0.0, -150.0, 20.0), (0.0, 0.0, 15.0), lens=g("lens", 50.0))


def key_objects():
    return dict(_key)
