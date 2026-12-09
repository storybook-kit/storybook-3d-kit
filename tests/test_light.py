"""light.add_haze: a hazed material that emitted nothing before is not sampled as a lamp; one with its own emission
keeps Cycles' default, so its light still reaches the scene."""
import unittest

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


if __name__ == "__main__":
    unittest.main()
