"""light.add_haze: a hazed material that emitted nothing before is not sampled as a lamp; one with its own emission
keeps Cycles' default, so its light still reaches the scene. light.lamp and light.spot: their power for what arrives
on the axis in either unit, and, rendered, that a sun, a disc lamp and a spot asked for the same give the same."""
import math
import tempfile
import unittest
from pathlib import Path

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import light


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


class Lamps(unittest.TestCase):
    AT, TO = (30.0, -40.0, 120.0), (30.0, 0.0, 90.0)              # 50 units apart

    def test_power_for_what_arrives(self):
        dd = 50.0 ** 2
        cases = ((light.lamp("lamp-test.sun", self.AT, self.TO, 4.0, sun=2.0), 2.0 * math.pi * dd),
                 (light.lamp("lamp-test.studio", self.AT, self.TO, 4.0, studio=0.3), light.STUDIO * dd * 0.3),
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
        wide = light.lamp("lamp-test.wide", self.AT, self.TO, 4.0, studio=0.3)
        narrow = light.lamp("lamp-test.narrow", self.AT, self.TO, 4.0, studio=0.3, spread=27.0)
        h = math.radians(27.0) / 2.0
        self.assertAlmostEqual(wide.data.energy / narrow.data.energy, math.tan(h) / (math.tan(h) - h), places=3)

    def test_one_unit_only(self):
        for kw in (dict(), dict(sun=1.0, studio=1.0)):
            with self.assertRaises(ValueError):
                light.lamp("lamp-test.bad", self.AT, self.TO, 4.0, **kw)
            with self.assertRaises(ValueError):
                light.spot("lamp-test.bad", self.AT, self.TO, **kw)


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
        for name, make in (("lamp", lambda: light.lamp("lamp", at, to, 1.0, sun=1.5)),
                           ("lamp, studio", lambda: light.lamp("lamp", at, to, 1.0, studio=1.5 * math.pi / light.STUDIO)),
                           ("lamp, 80 degrees", lambda: light.lamp("lamp", at, to, 1.0, sun=1.5, spread=80.0)),
                           ("spot", lambda: light.spot("spot", at, to, sun=1.5, cone=60.0, blend=0.0)),
                           ("spot, studio", lambda: light.spot("spot", at, to, studio=1.5 * math.pi / light.STUDIO,
                                                               cone=60.0, blend=0.0))):
            with self.subTest(name):
                self.assertAlmostEqual((self.lit(make) - world) / sun, 1.0, delta=0.015)


if __name__ == "__main__":
    unittest.main()
