"""core helpers whose output must not depend on the process: merged attributes, distance fields, the sky world; and
the helpers for built objects (mesh_points, with_children, swell)."""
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

    def test_fib_sphere_spreads_unit_directions_evenly(self):
        from storybook3d.sets import flora
        d = core.fib_sphere(200)
        self.assertEqual(d.shape, (200, 3))
        np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-12)
        self.assertLess(np.abs(d.mean(0)).max(), 0.01)                  # no side heavier than another
        self.assertIs(flora.fib_sphere, core.fib_sphere)

    def test_tinted_sky_world(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        w = core.sky_world(tint=(1.0, 0.9, 0.8, 1.0))
        (mix,) = [n for n in w.node_tree.nodes if n.bl_idname == "ShaderNodeMix"]
        self.assertTrue(any(l.from_node == mix and l.to_node.bl_idname == "ShaderNodeBackground"
                            for l in w.node_tree.links))


class ChangingBuilt(unittest.TestCase):
    def test_mesh_points_are_world_positions(self):
        g = core.Geo(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), np.zeros((0, 4), int),
                     np.array([[0, 1, 2]]))
        ob = g.to_object("core-test.tri", matrix=core.frame((1.0, 2.0, 3.0), core.rot("z", 90.0) * 2.0))
        bpy.context.view_layer.update()
        np.testing.assert_allclose(core.mesh_points(ob), [[1.0, 4.0, 3.0], [-1.0, 2.0, 3.0], [1.0, 2.0, 5.0]], atol=1e-6)
        with self.assertRaises(ValueError):
            core.mesh_points(core.empty("core-test.empty"))

    def test_with_children_reaches_every_depth(self):
        a = core.empty("core-test.a")
        b = core.empty("core-test.b", parent=a)
        c = core.empty("core-test.c", parent=b)
        self.assertEqual(core.with_children(a), [a, b, c])

    def test_swell_scales_every_instance(self):
        src = core.hide_source(tri({}).to_object("core-test.src"))
        ob = core.scatter("core-test.scatter", src, np.zeros((4, 3)), np.zeros((4, 3)), np.array([1.0, 2.0, 3.0, 4.0]))
        self.assertIs(core.swell(ob, 1.5), ob)
        v = np.empty(12, np.float32)
        ob.data.attributes["inst_scale"].data.foreach_get("vector", v)
        np.testing.assert_allclose(v.reshape(4, 3), np.repeat([[1.5], [3.0], [4.5], [6.0]], 3, 1))
        with self.assertRaises(ValueError):
            core.swell(src, 1.5)


if __name__ == "__main__":
    unittest.main()
