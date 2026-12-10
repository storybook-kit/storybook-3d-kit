"""A test shot that adds no camera, so `storybook3d build` exits 2 (tests/test_build.py)."""
import bpy

from storybook3d import core as kit

SIZE = (160, 80)


def build(params):
    kit.uv_sphere(1.0, 8, 4).to_object("ball", bpy.context.scene.collection, None, kit.mat_soft("ball", "#d9b87c"))
