"""A test shot that does not reproduce, on purpose: where its ball stands depends on the clock when it is built, so
two processes build and render two different scenes. tests/test_build.py checks that `storybook3d repeat` says so."""
import time

import bpy

from storybook3d import core as kit

SIZE = (160, 80)
SAMPLES = 2
WORDS = None
SPREAD = False


def build(params):
    scene = bpy.context.scene.collection
    kit.studio_world("#f3e6c8", "#e9c98a", light=0.3)
    x = (time.time_ns() % 1_000_003) * 1e-5 - 5.0               # nanoseconds: no two builds share a value
    kit.uv_sphere(6.0, 16, 8).to_object("ball", scene, None, kit.mat_soft("ball", "#d9b87c", rough=0.8),
                                        matrix=kit.frame((x, 0.0, 6.0)))
    kit.camera("camera", (0.0, -60.0, 14.0), (0.0, 0.0, 4.0), lens=35.0)
