"""shading: built materials changed in place (darken, scale_subsurface, rescale_materials, lift, shade_by), what each
refuses and returns; painted shadow (what a Silhouette hides, the share of a lamp it keeps from a point, and the
attributes paint_dark and shade_under write, a second time included)."""
import unittest

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import shading


def principled(name, **inputs):
    m, N = kit.material(name)
    N.output(N.principled(**inputs))
    return m


def node(m, idname):
    return next(n for n in m.node_tree.nodes if n.bl_idname == idname)


def tri(name, material=None):
    return kit.Geo(np.eye(3), np.zeros((0, 4), int), np.array([[0, 1, 2]])).to_object(name, material=material)


def square(half=2.0, y=0.0, step=0.25):
    """The points of a flat square 2 * half across in the plane y, centred on the Y axis."""
    u = np.arange(-half, half + 1e-9, step)
    x, z = np.meshgrid(u, u, indexing="ij")
    return np.stack([x.ravel(), np.full(x.size, y), z.ravel()], 1)


class BuiltMaterials(unittest.TestCase):
    def test_darken_multiplies_a_plain_and_a_linked_colour(self):
        plain = principled("shading-test.plain", **{"Base Color": (0.5, 0.4, 0.2, 1.0)})
        self.assertEqual(shading.darken(plain, (0.5, 0.5, 0.25)), plain)
        mix = node(plain, "ShaderNodeMix")
        self.assertEqual(mix.blend_type, "MULTIPLY")
        a = next(s for s in mix.inputs if s.identifier == "A_Color")
        np.testing.assert_allclose(tuple(a.default_value), (0.5, 0.4, 0.2, 1.0), atol=1e-6)
        self.assertEqual(node(plain, "ShaderNodeBsdfPrincipled").inputs["Base Color"].links[0].from_node, mix)
        m, N = kit.material("shading-test.linked")
        N.output(N.principled(**{"Base Color": N.attr("col", "Color")}))
        shading.darken(m, (0.5, 0.5, 0.5))
        mix = node(m, "ShaderNodeMix")
        a = next(s for s in mix.inputs if s.identifier == "A_Color")
        self.assertEqual(a.links[0].from_node.bl_idname, "ShaderNodeAttribute")

    def test_a_material_with_no_principled_is_refused(self):
        m, N = kit.material("shading-test.emit")
        N.output(N.new("ShaderNodeEmission").outputs[0])
        for change in (lambda: shading.darken(m, (0.5, 0.5, 0.5)), lambda: shading.scale_subsurface(m, 0.0),
                       lambda: shading.lift([m], 0.3)):
            with self.assertRaises(ValueError):
                change()

    def test_scale_subsurface_compounds(self):
        m = principled("shading-test.sss", **{"Subsurface Weight": 0.8})
        self.assertEqual(shading.scale_subsurface(m, 0.5), m)
        shading.scale_subsurface(m, 0.5)
        self.assertAlmostEqual(node(m, "ShaderNodeBsdfPrincipled").inputs["Subsurface Weight"].default_value, 0.2,
                               places=6)

    def bumpy(self, name):
        m, N = kit.material(name)
        p = N.principled(**{"Subsurface Scale": 0.2})
        N.set(p, "Normal", N.bump(N.noise(1.0), 0.3, 0.05))
        N.output(p)
        return m

    def test_rescale_materials_once_per_material(self):
        m = self.bumpy("shading-test.rescale")
        a, b = tri("shading-test.one", m), tri("shading-test.two", m)
        self.assertEqual(shading.rescale_materials([a, b], 4.0), [m])
        self.assertAlmostEqual(node(m, "ShaderNodeBsdfPrincipled").inputs["Subsurface Scale"].default_value, 0.8,
                               places=6)
        self.assertAlmostEqual(node(m, "ShaderNodeBump").inputs["Distance"].default_value, 0.2, places=6)

    def test_rescale_materials_refuses_a_material_shared_outside(self):
        m = self.bumpy("shading-test.shared")
        mine, theirs = tri("shading-test.mine", m), tri("shading-test.theirs", m)
        with self.assertRaisesRegex(ValueError, "shading-test.theirs"):
            shading.rescale_materials([mine], 4.0)
        self.assertAlmostEqual(node(m, "ShaderNodeBump").inputs["Distance"].default_value, 0.05, places=6)
        self.assertEqual(shading.rescale_materials([mine, theirs], 2.0), [m])

    def test_rescale_materials_refuses_nothing_to_rescale(self):
        m, N = kit.material("shading-test.flat")
        N.output(N.new("ShaderNodeEmission").outputs[0])
        for objects in ([tri("shading-test.flat", m)], [kit.empty("shading-test.nothing")]):
            with self.assertRaises(ValueError):
                shading.rescale_materials(objects, 2.0)

    def test_lift_returns_the_materials(self):
        m = principled("shading-test.lift", **{"Base Color": (0.4, 0.3, 0.2, 1.0)})
        self.assertEqual(shading.lift((x for x in [m]), 0.3), [m])
        self.assertAlmostEqual(node(m, "ShaderNodeBsdfPrincipled").inputs["Emission Strength"].default_value, 0.3,
                               places=6)
        self.assertEqual(m.cycles.emission_sampling, "NONE")
        with self.assertRaisesRegex(ValueError, "^lift: amount must be above 0"):
            shading.lift([m], 0.0)
        flat, N = kit.material("shading-test.lift.flat")
        N.output(N.new("ShaderNodeEmission").outputs[0])
        with self.assertRaisesRegex(ValueError, "^lift: material 'shading-test.lift.flat' has no Principled BSDF"):
            shading.lift([flat], 0.3)
        with self.assertRaisesRegex(ValueError, "^glow: material 'shading-test.lift.flat'"):
            shading.lift([flat], 0.3, who="glow")


class PaintedShadow(unittest.TestCase):
    EYE = np.array([0.0, -10.0, 0.0])

    def test_silhouette_is_an_occluder_and_hides_only_what_is_behind_it(self):
        s = shading.Silhouette(square(), cell=0.25)
        self.assertIsInstance(s, shading.Occluder)
        pts = np.array([[0.0, 10.0, 0.0],        # straight behind it
                        [1.5, 5.0, -1.5],        # behind it, off the axis, still inside its outline
                        [6.0, 10.0, 0.0],        # behind, past its edge as seen from the eye
                        [0.0, -5.0, 0.0],        # between the eye and it
                        [0.0, 0.0, 0.0]])        # on it
        hidden = s.hides(self.EYE, pts)
        self.assertEqual((hidden.dtype, hidden.shape), (np.dtype(bool), (5,)))
        np.testing.assert_array_equal(hidden, [True, True, False, False, False])

    def test_silhouette_needs_points(self):
        with self.assertRaises(ValueError):
            shading.Silhouette(np.zeros((0, 3)))

    def test_shadow_share_is_whole_behind_none_beside_and_soft_at_the_edge(self):
        s = shading.Silhouette(square(), cell=0.25)
        pts = np.stack([np.arange(0.0, 9.5, 0.5), np.full(19, 10.0), np.zeros(19)], 1)    # outward from behind it
        share = shading.shadow_share(pts, self.EYE, 2.0, (x for x in [s]))
        self.assertEqual(share[0], 1.0)
        self.assertEqual(share[-1], 0.0)
        self.assertTrue(np.all(np.diff(share) <= 0.0))
        self.assertGreaterEqual(int(((share > 0.0) & (share < 1.0)).sum()), 3)     # a soft edge, not a step
        self.assertEqual(shading.shadow_share(pts, self.EYE, 2.0, []).tolist(), [0.0] * 19)

    def test_shade_by_and_paint_dark(self):
        m, N = kit.material("shading-test.wax")
        N.output(N.principled(**{"Base Color": (0.8, 0.6, 0.3, 1.0)}))
        self.assertEqual(shading.shade_by(m), m)
        out = next(n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial")
        mix = out.inputs["Surface"].links[0].from_node
        self.assertEqual(mix.bl_idname, "ShaderNodeMixShader")
        self.assertEqual(mix.inputs[0].links[0].from_node.attribute_name, "dark")
        g = kit.Geo(square(1.0, step=1.0), np.zeros((0, 4), int), np.array([[0, 1, 2]]))
        ob = g.to_object("shading-test.sheet", material=m)
        bpy.context.view_layer.update()
        painted = shading.paint_dark([ob, kit.empty("shading-test.empty")], lambda p: (p[:, 0] > 0.5).astype(float), 2.0)
        self.assertEqual(painted, [ob])
        dark = np.empty(len(ob.data.vertices), np.float32)
        ob.data.attributes["dark"].data.foreach_get("value", dark)
        np.testing.assert_allclose(dark, np.where(g.verts[:, 0] > 0.5, 0.9, 0.0))

    def test_paint_dark_a_second_time_overwrites(self):
        ob = kit.Geo(square(1.0, step=1.0), np.zeros((0, 4), int), np.array([[0, 1, 2]])).to_object("shading-test.twice")
        bpy.context.view_layer.update()
        shading.paint_dark([ob], lambda p: np.full(len(p), 0.5), 1.0)
        shading.paint_dark([ob], lambda p: np.full(len(p), 0.25), 1.0)
        self.assertEqual(sorted(a.name for a in ob.data.attributes if a.name.startswith("dark")), ["dark"])
        dark = np.empty(len(ob.data.vertices), np.float32)
        ob.data.attributes["dark"].data.foreach_get("value", dark)
        np.testing.assert_allclose(dark, 0.25)

    def test_paint_dark_replaces_an_attribute_of_another_kind(self):
        ob = kit.Geo(square(1.0, step=1.0), np.zeros((0, 4), int), np.array([[0, 1, 2]])).to_object("shading-test.kind")
        ob.data.attributes.new("dark", "FLOAT_COLOR", "CORNER")
        bpy.context.view_layer.update()
        shading.paint_dark([ob], lambda p: np.full(len(p), 0.5), 1.0)
        a = ob.data.attributes["dark"]
        self.assertEqual((a.data_type, a.domain), ("FLOAT", "POINT"))
        self.assertEqual(sorted(a.name for a in ob.data.attributes if a.name.startswith("dark")), ["dark"])

    def test_shade_by_refuses_an_empty_surface(self):
        m, _ = kit.material("shading-test.bare")
        for n in list(m.node_tree.nodes):
            m.node_tree.nodes.remove(n)
        with self.assertRaises(ValueError):
            shading.shade_by(m)

    def test_shade_under_darkens_below_the_surface(self):
        verts = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, -2.0]])
        g = kit.Geo(verts, np.zeros((0, 4), int), np.array([[0, 1, 2]])).with_attr("col", np.ones((3, 4)))
        ob = g.to_object("shading-test.skin")
        bpy.context.view_layer.update()
        self.assertEqual(shading.shade_under(ob, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), strength=0.8, soft=(-0.3, 1.2)), ob)
        col = np.empty(12, np.float32)
        ob.data.attributes["col"].data.foreach_get("color", col)
        np.testing.assert_allclose(col.reshape(3, 4)[:, 0], [1.0, 1.0 - 0.8 * kit.smoothstep(-0.3, 1.2, 0.0), 0.2],
                                   atol=1e-6)
        with self.assertRaises(ValueError):
            shading.shade_under(ob, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), attribute="paint")


if __name__ == "__main__":
    unittest.main()
