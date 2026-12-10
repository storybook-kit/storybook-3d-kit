"""core helpers whose output must not depend on the process: merged attributes, distance fields, the sky world; and
the helpers that change built objects and materials (mesh_points, swell, darken, scale_subsurface, rescale_materials)."""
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



def principled(name, **inputs):
    m, N = core.material(name)
    N.output(N.principled(**inputs))
    return m


def node(m, idname):
    return next(n for n in m.node_tree.nodes if n.bl_idname == idname)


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
        core.swell(ob, 1.5)
        v = np.empty(12, np.float32)
        ob.data.attributes["inst_scale"].data.foreach_get("vector", v)
        np.testing.assert_allclose(v.reshape(4, 3), np.repeat([[1.5], [3.0], [4.5], [6.0]], 3, 1))
        with self.assertRaises(ValueError):
            core.swell(src, 1.5)

    def test_darken_multiplies_a_plain_and_a_linked_colour(self):
        plain = principled("core-test.plain", **{"Base Color": (0.5, 0.4, 0.2, 1.0)})
        core.darken(plain, (0.5, 0.5, 0.25))
        mix = node(plain, "ShaderNodeMix")
        self.assertEqual(mix.blend_type, "MULTIPLY")
        a = next(s for s in mix.inputs if s.identifier == "A_Color")
        np.testing.assert_allclose(tuple(a.default_value), (0.5, 0.4, 0.2, 1.0), atol=1e-6)
        self.assertEqual(node(plain, "ShaderNodeBsdfPrincipled").inputs["Base Color"].links[0].from_node, mix)
        m, N = core.material("core-test.linked")
        N.output(N.principled(**{"Base Color": N.attr("col", "Color")}))
        core.darken(m, (0.5, 0.5, 0.5))
        mix = node(m, "ShaderNodeMix")
        a = next(s for s in mix.inputs if s.identifier == "A_Color")
        self.assertEqual(a.links[0].from_node.bl_idname, "ShaderNodeAttribute")

    def test_a_material_with_no_principled_is_refused(self):
        m, N = core.material("core-test.emit")
        N.output(N.new("ShaderNodeEmission").outputs[0])
        for change in (lambda: core.darken(m, (0.5, 0.5, 0.5)), lambda: core.scale_subsurface(m, 0.0)):
            with self.assertRaises(ValueError):
                change()

    def test_scale_subsurface(self):
        m = principled("core-test.sss", **{"Subsurface Weight": 0.8})
        core.scale_subsurface(m, 0.25)
        self.assertAlmostEqual(node(m, "ShaderNodeBsdfPrincipled").inputs["Subsurface Weight"].default_value, 0.2, places=6)

    def test_rescale_materials_once_per_material(self):
        m, N = core.material("core-test.rescale")
        p = N.principled(**{"Subsurface Scale": 0.2})
        N.set(p, "Normal", N.bump(N.noise(1.0), 0.3, 0.05))
        N.output(p)
        a, b = tri({}).to_object("core-test.one", material=m), tri({}).to_object("core-test.two", material=m)
        core.rescale_materials([a, b], 4.0)
        self.assertAlmostEqual(node(m, "ShaderNodeBsdfPrincipled").inputs["Subsurface Scale"].default_value, 0.8, places=6)
        self.assertAlmostEqual(node(m, "ShaderNodeBump").inputs["Distance"].default_value, 0.2, places=6)


if __name__ == "__main__":
    unittest.main()
