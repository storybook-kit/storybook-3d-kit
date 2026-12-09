"""The apple tree's bark as a height field (bark_relief): its shape and ranges, that a seed decides it, that the
fissures only cut in, that a mesh too coarse for the bark gets none, and that `detail` stands for a finer mesh."""
import unittest

import numpy as np

from storybook3d.sets import apple_tree, flora

PERIOD = 2 * np.pi * 132.0                                   # a trunk of radius 120 (Trunk.Rref is 1.1 times it)
S, T = np.meshgrid(np.arange(0.0, 60.0, 0.5), np.arange(0.0, 120.0, 0.5), indexing="ij")


def relief(step=0.5, seed=7, **kw):
    return apple_tree.bark_relief(S, T, PERIOD, seed, step, step, **kw)


class BarkRelief(unittest.TestCase):
    def test_shape_and_ranges(self):
        r = relief(fissures=apple_tree.FISSURES)
        self.assertIsInstance(r, apple_tree.Relief)
        for name, a in r._asdict().items():
            with self.subTest(name=name):
                self.assertEqual(a.shape, S.shape)
                self.assertTrue(np.isfinite(a).all())
        for a in (r.crack, r.plate, r.flake):
            self.assertGreaterEqual(a.min(), 0.0)
            self.assertLessEqual(a.max(), 1.0)
        self.assertLessEqual(r.height.max(), max(d for _, _, d in apple_tree.BARK))
        self.assertLess(r.height.min(), 0.0)                 # there are cracks

    def test_seed_decides(self):
        a, b, c = relief(seed=7), relief(seed=7), relief(seed=8)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(np.array_equal(a.height, c.height))

    def test_fissures_only_cut_in(self):
        plain, cut = relief(), relief(fissures=40)            # many, so some cross this small patch
        self.assertTrue((cut.height <= plain.height).all())
        self.assertTrue((cut.crack >= plain.crack).all())
        self.assertLess(cut.height.min(), plain.height.min())

    def test_too_coarse_a_mesh_carries_no_bark(self):
        r = relief(step=200.0, fissures=apple_tree.FISSURES)
        np.testing.assert_array_equal(r.height, 0.0)
        np.testing.assert_array_equal(r.crack, 0.0)

    def test_finer_mesh_carries_more_sizes(self):
        fine, coarse = relief(step=0.25), relief(step=3.0)    # sampled on the same grid: the finer has more small detail
        self.assertGreater(np.abs(np.diff(fine.height, axis=1)).mean(), np.abs(np.diff(coarse.height, axis=1)).mean())

    def test_detail_is_a_finer_mesh(self):
        a = apple_tree.bark_relief(S, T, PERIOD, 7, 2.0, 2.0, detail=apple_tree.LIMB_DETAIL)
        b = apple_tree.bark_relief(S, T, PERIOD, 7, 2.0 / apple_tree.LIMB_DETAIL, 2.0 / apple_tree.LIMB_DETAIL)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


class PetalMarker(unittest.TestCase):
    """apple_tree.mat_foliage shades a petal's back apart where 'col' has alpha flora.PETAL_ALPHA."""

    def test_petals_carry_the_marker_and_nothing_else_does(self):
        for light in (False, True):
            with self.subTest(light=light):
                g = flora.apple_blossom(np.random.default_rng(3), light=light)
                alpha = g.attrs["col"][:, 3]
                petals = alpha == flora.PETAL_ALPHA
                self.assertTrue(set(np.unique(alpha)) <= {flora.PETAL_ALPHA, 1.0})
                self.assertGreater(petals.sum(), 0)
                self.assertGreater((~petals).sum(), 0)                  # the stamens and the centre


if __name__ == "__main__":
    unittest.main()
