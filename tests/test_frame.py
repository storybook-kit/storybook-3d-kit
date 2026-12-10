"""Camera mapping: storybook3d.frame and storybook3d.layout agree with each other and with Blender's projection,
including lens shift; frame.Level agrees with itself and with the camera it builds, its stand-ins draw what the thing
would, and its lens radius and depths agree with a thin lens's blur."""
import math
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


class LevelCamera(unittest.TestCase):
    SIZE = (3200, 1600)

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        r = bpy.context.scene.render
        r.resolution_x, r.resolution_y, r.resolution_percentage = *self.SIZE, 100
        # the vanishing point off the canvas's middle both ways, so both lens shifts are exercised
        self.view = frame.Level((40.0, -300.0, 62.0), self.SIZE, fov=62.0, horizon=1090.0, centre=1300.0)

    def test_point_and_pixel_round_trip(self):
        px, py = np.array([0.0, 1300.0, 2450.0, 3199.0]), np.array([0.0, 1090.0, 1004.0, 1599.0])
        depth = np.array([5.0, 18.0, 900.0, 9000.0])
        p = self.view.point(px, py, depth)
        self.assertEqual(p.shape, (4, 3))
        xy, z = self.view.pixel(p)
        np.testing.assert_allclose(xy, np.stack([px, py], -1), atol=1e-9)
        np.testing.assert_allclose(z, depth, rtol=1e-12)
        one, d = self.view.pixel(self.view.point(2450.0, 1004.0, 18.0))     # one point: (2,) and a number
        self.assertEqual(one.shape, (2,))
        np.testing.assert_allclose(one, (2450.0, 1004.0), atol=1e-9)
        self.assertAlmostEqual(float(d), 18.0, places=12)

    def test_horizon_row(self):
        for depth in (10.0, 400.0, 20000.0):
            xy, _ = self.view.pixel(self.view.eye + (0.0, depth, 0.0))
            np.testing.assert_allclose(xy, (1300.0, 1090.0), atol=1e-9)       # the eye's level, straight ahead
            g = self.view.on_ground(700.0, depth)
            self.assertEqual(float(g[2]), 0.0)
            self.assertAlmostEqual(float(self.view.pixel(g)[0][0]), 700.0, places=9)
            self.assertGreater(float(self.view.pixel(g)[0][1]), 1090.0)        # the ground is below the horizon

    def test_sizes(self):
        v = self.view
        self.assertAlmostEqual(v.ppu(v.depth(148.0)), 148.0, places=9)
        a, b = v.point(1000.0, 900.0, 250.0), v.point(1000.0 + v.ppu(250.0), 900.0, 250.0)
        self.assertAlmostEqual(float(b[0] - a[0]), 1.0, places=9)              # one unit across at that depth
        self.assertAlmostEqual(v.lens, frame.lens_for(62.0), places=9)
        same = frame.Level(v.eye, self.SIZE, lens=v.lens, horizon=1090.0, centre=1300.0)
        self.assertAlmostEqual(same.k, v.k, places=6)
        self.assertAlmostEqual(same.fov, 62.0, places=9)
        self.assertAlmostEqual(v.k, 1600.0 / math.tan(math.radians(31.0)), places=9)
        for bad in (dict(), dict(lens=50.0, fov=40.0)):
            with self.assertRaises(ValueError):
                frame.Level((0, 0, 0), self.SIZE, **bad)

    def test_agrees_with_the_camera_it_builds(self):
        cam = self.view.camera(clip=(0.5, 2e5))
        bpy.context.view_layer.update()
        self.assertIs(bpy.context.scene.camera, cam)
        want = np.random.default_rng(2).uniform((0, 0, 10), (3200, 1600, 5000), (60, 3))   # pixel x, y and depth
        a, za = frame.to_pixel(self.view.point(want[:, 0], want[:, 1], want[:, 2]))
        np.testing.assert_allclose(a, want[:, :2], atol=1e-3)                  # Blender's matrices are 32-bit
        np.testing.assert_allclose(za, want[:, 2], rtol=1e-6)
        np.testing.assert_allclose(frame.to_world(2450.0, 1004.0, 18.0), self.view.point(2450.0, 1004.0, 18.0),
                                   atol=1e-4)

    def test_a_stand_in_draws_the_same_picture(self):
        v = self.view
        p, s = v.stand_in(2450.0, 1004.0, 40.0, 300.0)
        np.testing.assert_allclose(p, v.point(2450.0, 1004.0, 300.0))
        self.assertAlmostEqual(s, 300.0 / v.depth(40.0), places=12)
        self.assertAlmostEqual(v.ppu(300.0) * s, 40.0, places=9)                    # a unit, built s long, spans 40 px
        true = v.point(2450.0, 1004.0, v.depth(40.0))
        offsets = np.random.default_rng(3).uniform(-5.0, 5.0, (20, 3))              # a thing's points about its centre
        np.testing.assert_allclose(v.pixel(p + offsets * s)[0], v.pixel(true + offsets)[0], atol=1e-9)
        far, s_far = v.stand_in(2450.0, 1004.0, 40.0, 2 * v.depth(40.0))           # or farther and larger
        self.assertAlmostEqual(s_far, 2.0, places=12)
        np.testing.assert_allclose(v.pixel(far)[0], (2450.0, 1004.0), atol=1e-9)

    def test_the_lens_by_how_soft_the_far_distance_is(self):
        v, focus, far = self.view, 50.0, 24.0
        radius = v.lens_radius(focus, far)

        def blur(depth):                                                            # a thin lens's blur, in pixels
            return 2.0 * radius * v.k * abs(1.0 / focus - 1.0 / depth)
        self.assertAlmostEqual(blur(1e12), far, places=6)
        self.assertAlmostEqual(blur(focus), 0.0, places=12)
        for b in (0.0, 2.0, 12.0):
            d = v.depth_at_blur(focus, far, b)
            self.assertGreaterEqual(d, focus)
            self.assertAlmostEqual(blur(d), b, places=9)
        for b in (-1.0, far, 30.0):
            with self.assertRaisesRegex(ValueError, "^depth_at_blur: "):
                v.depth_at_blur(focus, far, b)


if __name__ == "__main__":
    unittest.main()
