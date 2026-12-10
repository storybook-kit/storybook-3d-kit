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



class HeightOn(unittest.TestCase):
    def test_the_highest_vertex_within_reach_or_the_nearest(self):
        geo = core.Geo(np.array([[0.0, 0.0, 1.0], [0.2, 0.0, 3.0], [1.0, 0.0, 9.0], [5.0, 5.0, 2.0]]))
        self.assertEqual(core.height_on(geo, (0.0, 0.0), 0.5), 3.0)       # the 9 is out of reach
        self.assertEqual(core.height_on(geo, (0.0, 0.0), 1.5), 9.0)
        self.assertEqual(core.height_on(geo, (4.0, 4.0), 0.5), 2.0)       # none in reach: the nearest


class ClearGlass(unittest.TestCase):
    def tearDown(self):
        for m in [m for m in bpy.data.materials if m.name.startswith("clear-test.")]:
            bpy.data.materials.remove(m)

    def seen(self, m):
        """The shader the camera's rays see, after checking light, shadow and diffuse rays pass straight through."""
        out = m.node_tree.get_output_node("CYCLES")
        mix = out.inputs["Surface"].links[0].from_node
        self.assertEqual(mix.bl_idname, "ShaderNodeMixShader")
        through = mix.inputs[0].links[0].from_node
        self.assertEqual((through.bl_idname, through.operation), ("ShaderNodeMath", "MAXIMUM"))
        self.assertEqual(sorted(l.from_socket.name for i in through.inputs[:2] for l in i.links),
                         ["Is Diffuse Ray", "Is Shadow Ray"])
        self.assertEqual(mix.inputs[2].links[0].from_node.bl_idname, "ShaderNodeBsdfTransparent")
        return mix.inputs[1].links[0].from_node

    def test_no_mirror_is_refraction_alone(self):
        m = core.mat_clear_glass("clear-test.plain", 1.376)
        bend = self.seen(m)
        self.assertEqual(bend.bl_idname, "ShaderNodeBsdfRefraction")
        self.assertAlmostEqual(bend.inputs["IOR"].default_value, 1.376, places=6)
        self.assertNotIn("ShaderNodeBsdfGlass", [n.bl_idname for n in m.node_tree.nodes])

    def test_a_mirror_share_mixes_in_glass_by_it(self):
        lens = self.seen(core.mat_clear_glass("clear-test.share", 1.5, mirror=0.6))
        self.assertEqual(lens.bl_idname, "ShaderNodeMixShader")
        self.assertAlmostEqual(lens.inputs[0].default_value, 0.6, places=6)
        self.assertEqual([lens.inputs[i].links[0].from_node.bl_idname for i in (1, 2)],
                         ["ShaderNodeBsdfRefraction", "ShaderNodeBsdfGlass"])

    def test_a_mirror_rise_follows_the_objects_own_y(self):
        lens = self.seen(core.mat_clear_glass("clear-test.rise", 1.5, mirror_rise=(2.0, 4.0)))
        rise = lens.inputs[0].links[0].from_node
        self.assertEqual((rise.bl_idname, rise.interpolation_type), ("ShaderNodeMapRange", "SMOOTHSTEP"))
        self.assertEqual((rise.inputs["From Min"].default_value, rise.inputs["From Max"].default_value), (2.0, 4.0))
        y = rise.inputs["Value"].links[0]
        self.assertEqual((y.from_node.bl_idname, y.from_socket.name), ("ShaderNodeSeparateXYZ", "Y"))
        self.assertEqual(y.from_node.inputs[0].links[0].from_socket.name, "Object")

    def test_mirror_and_mirror_rise_together_are_refused(self):
        with self.assertRaises(ValueError):
            core.mat_clear_glass("clear-test.both", 1.5, mirror=0.5, mirror_rise=(0.0, 1.0))
        self.assertIsNone(bpy.data.materials.get("clear-test.both"))

    def test_a_mirror_outside_0_to_1_is_refused_and_its_ends_are_not(self):
        for mirror in (-0.1, 1.2):
            with self.assertRaises(ValueError):
                core.mat_clear_glass("clear-test.out", mirror=mirror)
        self.assertIsNone(bpy.data.materials.get("clear-test.out"))
        for mirror in (0.0, 1.0):
            lens = self.seen(core.mat_clear_glass(f"clear-test.end{mirror:g}", mirror=mirror))
            self.assertEqual(lens.inputs[0].default_value, mirror)

    def test_the_index_of_refraction_is_glasss_by_default(self):
        for kw in ({}, {"mirror": 0.5}):
            m = core.mat_clear_glass(f"clear-test.ior{len(kw)}", **kw)
            iors = [n.inputs["IOR"].default_value for n in m.node_tree.nodes if "IOR" in n.inputs]
            self.assertEqual(len(iors), 1 + len(kw))                          # the refraction, and the glass mixed in
            for ior in iors:
                self.assertAlmostEqual(ior, 1.45, places=6)


if __name__ == "__main__":
    unittest.main()
