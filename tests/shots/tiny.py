"""A small test shot: one bee at the cheapest level of detail on a floor, under one area light.

Built and rendered by tests/test_build.py at 160 x 80 with 4 samples, so the whole round trip (build, hash, render,
verify) takes seconds on a CI runner.
"""
import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d.cast import bee

SIZE = (160, 80)
SAMPLES = 4
WORDS = "top"
SPREAD = True
_key = {}


def build(params):
    g = params.get
    scene = bpy.context.scene.collection
    kit.look("Khronos PBR Neutral")
    kit.studio_world("#f3e6c8", "#e9c98a", light=0.3)
    floor = kit.grid(4, 4, lambda u, v: np.stack([(u - 0.5) * 60.0, (v - 0.5) * 60.0, np.zeros_like(u)], -1))
    floor.to_object("floor", scene, None, kit.mat_soft("floor", "#d9b87c", rough=0.8))
    _key["bee"] = bee.make_bee(scene, "clover", lod=int(g("lod", 2)), seed=int(g("seed", 7)),
                               location=(g("bee_x", 13.0), 0.0, 2.0), name="Clover")
    kit.area_light("key", (20.0, -30.0, 40.0), (0.0, 0.0, 2.0), 20.0, 4000.0)
    kit.camera("camera", (0.0, -60.0, 14.0), (0.0, 0.0, 4.0), lens=35.0)


def key_objects():
    return dict(_key)
