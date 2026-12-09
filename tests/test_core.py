"""core helpers whose output must not depend on the process: merged attributes, distance fields, the sky world."""
import unittest

import bpy
import numpy as np

from storybook3d import core


def tri(attrs):
    return core.Geo(np.zeros((3, 3)), np.zeros((0, 4), int), np.array([[0, 1, 2]]), attrs)


class Core(unittest.TestCase):
    def test_merge_keeps_shared_attributes_in_sorted_order(self):
        a = tri({"pine": np.zeros(3), "ash": np.ones(3), "oak": np.ones(3), "elm": np.ones(3)})
        b = tri({"oak": np.zeros(3), "ash": np.ones(3), "pine": np.ones(3)})
        m = core.Geo.merge([a, b])
        self.assertEqual(list(m.attrs), ["ash", "oak", "pine"])
        np.testing.assert_array_equal(m.attrs["oak"], [1, 1, 1, 0, 0, 0])

    def test_ellipsoid_centre_is_inside(self):
        d = core.sd_ellipsoid(np.array([[0, 0, 0], [2, 0, 0], [3, 0, 0]], np.float32), (2, 1, 1))
        self.assertEqual(d[0], -1.0)
        self.assertAlmostEqual(float(d[1]), 0.0, places=6)
        self.assertGreater(d[2], 0.0)

    def test_tinted_sky_world(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        w = core.sky_world(tint=(1.0, 0.9, 0.8, 1.0))
        (mix,) = [n for n in w.node_tree.nodes if n.bl_idname == "ShaderNodeMix"]
        self.assertTrue(any(l.from_node == mix and l.to_node.bl_idname == "ShaderNodeBackground"
                            for l in w.node_tree.links))


if __name__ == "__main__":
    unittest.main()
