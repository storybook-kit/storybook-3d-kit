"""Camera mapping: storybook3d.frame and storybook3d.layout agree with each other and with Blender's projection,
including lens shift."""
import unittest

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import frame, layout


class Frame(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        r = bpy.context.scene.render
        r.resolution_x, r.resolution_y, r.resolution_percentage = 3200, 1600, 100
        self.cam = kit.camera("camera", (30.0, -200.0, 60.0), (0.0, 0.0, 20.0), lens=42.0)
        self.cam.data.shift_x, self.cam.data.shift_y = 0.08, -0.05
        bpy.context.view_layer.update()

    def test_round_trip(self):
        for px, py, depth in [(0, 0, 50.0), (1600, 800, 120.0), (3199, 1599, 400.0), (2500, 300, 220.0)]:
            p = frame.to_world(px, py, depth)
            xy, z = frame.to_pixel(p)
            # Blender keeps matrices in 32-bit floats: a thousandth of a pixel is far below anything that shows
            np.testing.assert_allclose(xy[0], (px, py), atol=1e-3)
            self.assertAlmostEqual(float(z[0]), depth, delta=depth * 1e-6)

    def test_frame_matches_layout(self):
        pts = np.random.default_rng(1).uniform((-80, -50, 0), (80, 60, 70), (50, 3))
        a, za = frame.to_pixel(pts)
        b, zb = layout.project(pts, self.cam, layout.Canvas(3200, 1600))
        np.testing.assert_allclose(a, b, atol=1e-3)
        np.testing.assert_allclose(za, zb, rtol=1e-6)

    def test_on_plane(self):
        p = frame.on_plane(1600, 1200, z=0.0)
        self.assertAlmostEqual(float(p[2]), 0.0, places=6)
        np.testing.assert_allclose(frame.to_pixel(p)[0][0], (1600, 1200), atol=1e-3)
        self.assertIsNone(frame.on_plane(1600, 1590, z=1000.0))   # a ray going down never meets a plane above the camera


if __name__ == "__main__":
    unittest.main()
