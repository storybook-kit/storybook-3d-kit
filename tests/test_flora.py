"""flora's white clover for a close look: one floret (clover_floret) and a flower head of them (clover_ball)."""
import dataclasses
import unittest

import numpy as np

from storybook3d import core
from storybook3d.sets import flora


class CloverFloret(unittest.TestCase):
    def test_the_keel_grows_up_z_with_the_banner_on_its_upper_side(self):
        keel, banner = flora.clover_floret(3.0, 0.6)
        np.testing.assert_allclose([keel.attrs["along"].min(), keel.attrs["along"].max()], [0.0, 1.0])
        self.assertGreaterEqual(keel.verts[:, 2].max(), 3.0)
        self.assertLess(keel.verts[:, 2].max(), 3.2)                       # the tip, rounded off
        self.assertIn("uvw", banner.attrs)
        self.assertGreater(banner.verts[:, 1].mean(), keel.verts[:, 1].mean() + 0.1)
        z = banner.verts[:, 2]                                             # 0.40 of the way up, to 0.03 past the tip
        self.assertAlmostEqual(float(z.min()), 0.40 * 3.0, delta=0.1)
        self.assertAlmostEqual(float(z.max()), 1.03 * 3.0, delta=0.1)

    def test_without_the_hood_the_same_keel_alone(self):
        keel, banner = flora.clover_floret(3.0, 0.6)
        bare, none = flora.clover_floret(3.0, 0.6, hood=False)
        self.assertIsNone(none)
        np.testing.assert_array_equal(bare.verts, keel.verts)

    def test_the_shape_sets_the_keels_rings_and_sides(self):
        keel, _ = flora.clover_floret(3.0, 0.6, hood=False)
        coarse, _ = flora.clover_floret(3.0, 0.6, flora.FloretShape(points=16, sides=12), hood=False)
        self.assertLess(len(coarse.verts), len(keel.verts))
        thin, _ = flora.clover_floret(3.0, 0.6, flora.FloretShape(keel_depth=0.25), hood=False)
        self.assertLess(np.ptp(thin.verts[:, 1]), np.ptp(keel.verts[:, 1]))  # flatter top to bottom
        np.testing.assert_allclose(np.ptp(thin.verts[:, 0]), np.ptp(keel.verts[:, 0]))


class CloverBall(unittest.TestCase):
    def head(self, seed=1, count=190, **kw):
        return flora.clover_ball(np.random.default_rng([7, seed]), 4.2, count, **kw)

    def test_a_floret_on_each_direction_above_the_lowest_round_a_core(self):
        per = len(flora.clover_floret(1.0, 0.2, hood=False)[0].verts)
        core_verts = len(core.uv_sphere(1.0, 28, 16).verts)
        for lowest in (-0.62, 0.0):
            look = flora.CloverBall(lowest=lowest)
            n = int((core.fib_sphere(190)[:, 2] > lowest).sum())
            self.assertEqual(len(self.head(look=look, hood=False).verts), n * per + core_verts)

    def test_the_hood_adds_banners_to_the_same_florets(self):
        hooded, bare = self.head(), self.head(hood=False)
        self.assertGreater(len(hooded.verts), len(bare.verts))
        self.assertIn("col", hooded.attrs)
        self.assertTrue(np.all((hooded.attrs["col"] >= 0.0) & (hooded.attrs["col"] <= 1.0)))

    def test_the_head_sits_round_the_origin_within_its_radius(self):
        r = np.linalg.norm(self.head().verts, axis=1)
        self.assertLess(r.max(), 1.3 * 4.2)
        self.assertGreater(r.max(), 0.9 * 4.2)

    def test_the_same_draws_give_the_same_head(self):
        a, b, c = self.head(), self.head(), self.head(seed=2)
        np.testing.assert_array_equal(a.verts, b.verts)
        np.testing.assert_array_equal(a.attrs["col"], b.attrs["col"])
        self.assertFalse(np.array_equal(a.verts, c.verts))

    def test_the_core_and_where_the_florets_stand_come_from_the_look(self):
        per = len(flora.clover_floret(1.0, 0.2, hood=False)[0].verts)
        n = int((core.fib_sphere(190)[:, 2] > -0.62).sum())
        coarse = self.head(look=flora.CloverBall(core_segments=12, core_rings=6), hood=False)
        self.assertEqual(len(coarse.verts), n * per + len(core.uv_sphere(1.0, 12, 6).verts))
        np.testing.assert_allclose(np.linalg.norm(coarse.verts[n * per:], axis=1), 0.5 * 4.2)
        big = self.head(look=flora.CloverBall(core_radius=0.6), hood=False)
        np.testing.assert_allclose(np.linalg.norm(big.verts[n * per:], axis=1), 0.6 * 4.2)
        near, far = self.head(hood=False), self.head(look=flora.CloverBall(standoff=0.5), hood=False)
        out = [float(np.linalg.norm(h.verts[:n * per], axis=1).max()) for h in (near, far)]
        self.assertAlmostEqual(out[1] - out[0], (0.5 - 0.34) * 4.2, delta=0.1)   # every floret moved out

    def test_the_look_is_fixed_once_made(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            flora.CloverBall().lowest = 0.0


if __name__ == "__main__":
    unittest.main()
