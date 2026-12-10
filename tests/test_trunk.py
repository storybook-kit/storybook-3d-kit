"""sets.trunk: the bark a cut-away leaves standing (mat_bark, bark_sliver and its on_bark) and the guards at its
entrance, for a small level camera and a coarse mesh."""
import unittest

import bpy
import numpy as np

from storybook3d import frame
from storybook3d.sets import trunk


class Trunk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # the cut plane is 100 units from the eye; the bark stands at the canvas's left, about 5.6 pixels per unit
        cls.view = frame.Level((0.0, -100.0, 0.0), (400, 200), lens=50.0, horizon=100.0, centre=200.0)
        cls.hole_px = (80.0, 110.0)
        cls.bark, cls.entrance, on_bark = trunk.bark_sliver(
            bpy.context.scene.collection, cls.view, 0.0, 8.0, left_px=40.0, right_px=120.0, hole_px=cls.hole_px,
            arch_px=(120.0, 60.0), bulge=10.0, hole=3.0, lean=(6.0, 4.0), cell=1.5, name="trunk-test.bark")
        cls.on_bark = staticmethod(on_bark)

    def test_mat_bark_reads_the_cut(self):
        m = trunk.mat_bark("trunk-test.mat")
        self.assertEqual(m.name, "trunk-test.mat")
        self.assertIn("cut", [n.attribute_name for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeAttribute"])

    def test_the_bark_and_its_cut(self):
        ob = self.bark
        self.assertEqual((ob.name, ob.data.materials[0].name), ("trunk-test.bark", "trunk-test.bark"))
        self.assertGreater(len(ob.data.vertices), 100)
        cut = ob.data.attributes.get("cut")
        self.assertIsNotNone(cut)
        v = np.empty(len(ob.data.vertices), np.float32)
        cut.data.foreach_get("value", v)
        self.assertTrue(((v >= 0.0) & (v <= 1.0)).all())
        self.assertTrue((v == 0.0).any() and (v == 1.0).any())        # bark, and bare wood at the jamb

    def test_the_entrance_and_on_bark(self):
        e = self.entrance
        for key in ("position", "out", "radius", "wall", "mouth", "normal"):
            self.assertIn(key, e)
        at, normal = self.on_bark(*self.hole_px)
        np.testing.assert_array_equal(at, e["mouth"])
        np.testing.assert_array_equal(normal, e["normal"])
        self.assertAlmostEqual(float(np.linalg.norm(e["out"])), 1.0, places=6)
        self.assertLess(float(e["normal"][1]), 0.0)                    # the bark faces the camera
        with self.assertRaises(ValueError):
            self.on_bark(390.0, 100.0)                                 # the canvas's right edge: no bark there
        with self.assertRaises(ValueError):
            trunk.bark_sliver(bpy.context.scene.collection, self.view, 0.0, 8.0, left_px=40.0, right_px=120.0,
                              hole_px=(390.0, 100.0), arch_px=(120.0, 60.0), bulge=10.0, hole=3.0, cell=1.5,
                              name="trunk-test.nowhere")

    def test_guards(self):
        spots = [(60.0, 130.0, (0.6, 0.0, 0.8)), (95.0, 95.0, (-0.5, 0.0, 0.87))]
        roots = trunk.guards(bpy.context.scene.collection, self.entrance, self.on_bark, spots, name="trunk-test.guard")
        self.assertEqual(len(roots), 1 + len(spots))
        self.assertEqual([r.name for r in roots], ["trunk-test.guard.0", "trunk-test.guard.1", "trunk-test.guard.2"])


if __name__ == "__main__":
    unittest.main()
