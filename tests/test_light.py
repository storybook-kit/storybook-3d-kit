"""light.add_haze: a hazed material that emitted nothing before is not sampled as a lamp; one with its own emission
keeps Cycles' default, so its light still reaches the scene. light.shade_lift on a built tree's wood. light.lamp and
light.spot: their power for what arrives on the axis in either unit, and, rendered, that a sun, a disc lamp and a
spot asked for the same give the same."""
import math
import tempfile
import unittest
from pathlib import Path

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import light
from storybook3d.example import robot


def material(name, **principled):
    m, N = kit.material(name)
    N.output(N.principled(**principled))
    return m


class HazeSampling(unittest.TestCase):
    def test_plain_material_is_not_a_lamp(self):
        m = light.add_haze(material("haze-test.plain", **{"Base Color": (0.5, 0.5, 0.5, 1.0)}))
        self.assertEqual(m.cycles.emission_sampling, "NONE")
        self.assertIsNotNone(m.node_tree.nodes.get("kit.haze.mix"))

    def test_emitting_material_keeps_the_default(self):
        m = light.add_haze(material("haze-test.glow", **{"Emission Strength": 2.0}))
        self.assertEqual(m.cycles.emission_sampling, "AUTO")

    def test_linked_emission_keeps_the_default(self):
        m, N = kit.material("haze-test.linked")
        p = N.principled()
        N.set(p, "Emission Strength", N.attr("ember", "Fac"))
        N.output(p)
        self.assertEqual(light.add_haze(m).cycles.emission_sampling, "AUTO")

    def test_emission_node_keeps_the_default(self):
        m, N = kit.material("haze-test.node")
        N.output(N.new("ShaderNodeEmission").outputs[0])
        self.assertEqual(light.add_haze(m).cycles.emission_sampling, "AUTO")

    def test_emission_inside_a_group_keeps_the_default(self):
        import bpy
        g = bpy.data.node_groups.new("haze-test.glow-group", "ShaderNodeTree")
        g.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
        em, out = g.nodes.new("ShaderNodeEmission"), g.nodes.new("NodeGroupOutput")
        g.links.new(em.outputs[0], out.inputs[0])
        m, N = kit.material("haze-test.group")
        node = N.new("ShaderNodeGroup")
        node.node_tree = g
        N.output(node.outputs[0])
        self.assertEqual(light.add_haze(m).cycles.emission_sampling, "AUTO")


class ShadeLift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.coll = bpy.data.collections.new("lift-test")
        bpy.context.scene.collection.children.link(cls.coll)
        cls.robot = robot.make_robot(cls.coll, name="lift-test robot")

    @classmethod
    def tearDownClass(cls):
        for ob in list(cls.coll.all_objects):
            bpy.data.objects.remove(ob)
        bpy.data.collections.remove(cls.coll)

    def test_the_tin_glows_in_its_own_colour(self):
        tin = bpy.data.materials["lift-test robot.tin"]
        self.assertEqual(tin.cycles.emission_sampling, "AUTO")
        parts = [bpy.data.objects[f"lift-test robot.{p}"] for p in ("body", "head", "arm.L", "rivets")]
        made = light.shade_lift(parts, 0.3)
        paint = bpy.data.materials["lift-test robot.paint"]
        self.assertEqual(made, [tin, paint])                  # the body, head and arm share the tin: lifted once
        for m in made[:1]:
            self.assertEqual(m.cycles.emission_sampling, "NONE")
            for n in (n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"):
                base, glow = n.inputs["Base Color"], n.inputs["Emission Color"]
                self.assertAlmostEqual(n.inputs["Emission Strength"].default_value, 0.3, places=6)
                self.assertTrue(base.is_linked)
                self.assertEqual(glow.links[0].from_socket, base.links[0].from_socket)
        self.assertIsNone(parts[0].light_linking.receiver_collection)

    def test_an_emission_of_its_own_is_kept(self):
        m, N = kit.material("lift-test.ember")
        p = N.principled(**{"Base Color": (0.4, 0.3, 0.2, 1.0), "Emission Color": (1.0, 0.6, 0.2, 1.0)})
        ember = N.attr("ember", "Fac")
        N.set(p, "Emission Strength", ember)
        N.output(p)
        ob = kit.Geo(np.eye(3), [], [[0, 1, 2]]).to_object("lift-test.ember", self.coll, material=m)
        self.assertEqual(light.shade_lift([ob, m], 0.25), [m])               # an object, its material: once
        strength, colour = p.inputs["Emission Strength"], p.inputs["Emission Color"]
        self.assertFalse(strength.is_linked)
        self.assertEqual(strength.default_value, 1.0)
        both = colour.links[0].from_node                                     # its own glow plus the lift
        own, lift = (both.inputs[i].links[0].from_node for i in (0, 1))
        self.assertEqual((both.operation, own.operation, lift.operation), ("ADD", "SCALE", "SCALE"))
        self.assertEqual(own.inputs["Scale"].links[0].from_socket, ember)
        np.testing.assert_allclose(own.inputs[0].default_value, (1.0, 0.6, 0.2), atol=1e-6)
        np.testing.assert_allclose(lift.inputs[0].default_value, (0.4, 0.3, 0.2), atol=1e-6)
        self.assertAlmostEqual(lift.inputs["Scale"].default_value, 0.25, places=6)
        self.assertEqual(m.cycles.emission_sampling, "NONE")

    def test_a_second_lift_adds_to_the_first(self):
        m, N = kit.material("lift-test.twice")
        p = N.principled(**{"Base Color": (0.5, 0.4, 0.3, 1.0)})
        N.output(p)
        light.shade_lift(m, 0.2)
        light.shade_lift(m, 0.2)
        both = p.inputs["Emission Color"].links[0].from_node
        own, lift = (both.inputs[i].links[0].from_node for i in (0, 1))
        total = (np.array(own.inputs[0].default_value) * own.inputs["Scale"].default_value
                 + np.array(lift.inputs[0].default_value) * lift.inputs["Scale"].default_value)
        np.testing.assert_allclose(total * p.inputs["Emission Strength"].default_value, np.array([0.5, 0.4, 0.3]) * 0.4,
                                   atol=1e-6)

    def test_refuses_an_amount_not_above_zero(self):
        dark = bpy.data.materials["lift-test robot.dark"]
        for amount in (0.0, -0.2):
            with self.assertRaisesRegex(ValueError, "^shade_lift: amount must be above 0"):
                light.shade_lift(dark, amount)

    def test_refuses_a_material_with_no_principled_bsdf(self):
        flat, N = kit.material("lift-test.emission")
        N.output(N.new("ShaderNodeEmission").outputs[0])
        dark = bpy.data.materials["lift-test robot.dark"]
        before = dark.cycles.emission_sampling
        with self.assertRaisesRegex(ValueError, "^shade_lift: material 'lift-test.emission' has no Principled BSDF"):
            light.shade_lift([dark, flat], 0.3)
        self.assertEqual(dark.cycles.emission_sampling, before)          # nothing was changed


class Lamps(unittest.TestCase):
    AT, TO = (30.0, -40.0, 120.0), (30.0, 0.0, 90.0)              # 50 units apart

    def test_power_for_what_arrives(self):
        dd = 50.0 ** 2
        cases = ((light.lamp("lamp-test.sun", self.AT, self.TO, size=4.0, sun=2.0), 2.0 * math.pi * dd),
                 (light.lamp("lamp-test.studio", self.AT, self.TO, size=4.0, studio=0.3), light.STUDIO * dd * 0.3),
                 (light.spot("lamp-test.spot.sun", self.AT, self.TO, sun=2.0), 4.0 * math.pi * dd * 2.0),
                 (light.spot("lamp-test.spot.studio", self.AT, self.TO, studio=0.3), 4.0 * light.STUDIO * dd * 0.3))
        bpy.context.view_layer.update()
        for ob, watts in cases:
            with self.subTest(lamp=ob.name):
                self.assertAlmostEqual(ob.data.energy / watts, 1.0, places=6)
                self.assertIsNone(ob.light_linking.receiver_collection)
                self.assertIsNone(ob.light_linking.blocker_collection)
                self.assertFalse(ob.visible_camera)
                np.testing.assert_allclose(ob.location, self.AT, atol=1e-5)
                axis = -np.array(ob.matrix_world)[:3, 2]
                np.testing.assert_allclose(axis, kit.unit(np.subtract(self.TO, self.AT)), atol=1e-6)

    def test_narrow_spread_keeps_what_arrives(self):
        wide = light.lamp("lamp-test.wide", self.AT, self.TO, size=4.0, studio=0.3)
        narrow = light.lamp("lamp-test.narrow", self.AT, self.TO, size=4.0, studio=0.3, spread=27.0)
        h = math.radians(27.0) / 2.0
        self.assertAlmostEqual(wide.data.energy / narrow.data.energy, math.tan(h) / (math.tan(h) - h), places=3)

    def test_one_unit_only(self):
        for kw in (dict(), dict(sun=1.0, studio=1.0)):
            with self.assertRaises(ValueError):
                light.lamp("lamp-test.bad", self.AT, self.TO, size=4.0, **kw)
            with self.assertRaises(ValueError):
                light.spot("lamp-test.bad", self.AT, self.TO, **kw)


    def test_refuses_what_it_cannot_make(self):
        for kw in (dict(sun=0.0), dict(studio=-1.0), dict(sun=1.0, spread=0.0), dict(sun=1.0, spread=190.0)):
            with self.subTest(**kw), self.assertRaises(ValueError):
                light.lamp("lamp-test.bad", self.AT, self.TO, size=4.0, **kw)
        for kw in (dict(sun=0.0), dict(sun=1.0, cone=0.0), dict(sun=1.0, cone=200.0), dict(sun=1.0, blend=1.5),
                   dict(sun=1.0, soft=-1.0)):
            with self.subTest(**kw), self.assertRaises(ValueError):
                light.spot("lamp-test.bad", self.AT, self.TO, **kw)
        with self.assertRaises(ValueError):
            light.lamp("lamp-test.bad", self.AT, self.AT, size=4.0, sun=1.0)

    def test_lamp_and_spot_take_the_same_arguments(self):
        import inspect
        lamp, spot = (list(inspect.signature(f).parameters.values()) for f in (light.lamp, light.spot))
        self.assertEqual([p.name for p in lamp[:4]], ["name", "at", "to", "color"])
        self.assertEqual([p.name for p in spot[:4]], ["name", "at", "to", "color"])
        self.assertTrue(all(p.kind is p.KEYWORD_ONLY for p in lamp[4:] + spot[4:]))


class OnAxis(unittest.TestCase):
    """Rendered: a white plane square to each lamp's axis, D units off, gets what a sun lamp of the asked strength
    gives (the world's own light taken away)."""

    def lit(self, make):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        sc.render.engine = "CYCLES"
        sc.cycles.device, sc.cycles.samples, sc.cycles.use_denoising = "CPU", 4, False
        sc.render.resolution_x = sc.render.resolution_y = 8
        sc.render.image_settings.file_format = "OPEN_EXR"
        sc.view_settings.view_transform = "Standard"
        m, N = kit.material("white")
        N.output(N.new("ShaderNodeBsdfDiffuse", inputs={"Color": (1.0, 1.0, 1.0, 1.0)}))
        kit.Geo(np.array([(-50.0, -50.0, 0.0), (50.0, -50.0, 0.0), (50.0, 50.0, 0.0), (-50.0, 50.0, 0.0)]),
                [[0, 1, 2, 3]]).to_object("plane", material=m, smooth=False)
        cam = kit.camera("camera", (0.0, 0.0, 10.0), (0.0, 0.0, 0.0))
        cam.data.type, cam.data.ortho_scale = "ORTHO", 2.0
        make()
        with tempfile.TemporaryDirectory() as d:
            sc.render.filepath = str(Path(d) / "lit.exr")
            bpy.ops.render.render(write_still=True)
            im = bpy.data.images.load(sc.render.filepath)
            value = float(np.array(im.pixels[:]).reshape(-1, 4)[:, :3].mean())
            bpy.data.images.remove(im)
        return value

    def test_sun_lamp_and_spot_agree(self):
        at, to = (0.0, 0.0, 100.0), (0.0, 0.0, 0.0)                        # 100 units apart
        world = self.lit(lambda: None)
        sun = self.lit(lambda: kit.sun_light("sun", (0.0, 0.0, 1.0), 1.5, angle_deg=0.0)) - world
        self.assertAlmostEqual(sun, 1.5 / math.pi, places=3)                  # a white plane, square to the sun
        for name, make in (("lamp", lambda: light.lamp("lamp", at, to, size=1.0, sun=1.5)),
                           ("lamp, studio", lambda: light.lamp("lamp", at, to, size=1.0, studio=1.5 * math.pi / light.STUDIO)),
                           ("lamp, 80 degrees", lambda: light.lamp("lamp", at, to, size=1.0, sun=1.5, spread=80.0)),
                           ("spot", lambda: light.spot("spot", at, to, sun=1.5, cone=60.0, blend=0.0)),
                           ("spot, studio", lambda: light.spot("spot", at, to, studio=1.5 * math.pi / light.STUDIO,
                                                               cone=60.0, blend=0.0))):
            with self.subTest(name):
                self.assertAlmostEqual((self.lit(make) - world) / sun, 1.0, delta=0.015)


if __name__ == "__main__":
    unittest.main()
