"""sets.cutaway: what a level camera sees of a comb face (visible, seen_cells), where its bees gather (patches) and
the crowd placed on it (crowd), on a small sheet hanging in front of the camera."""
import unittest

import bpy
import numpy as np

from storybook3d import frame
from storybook3d.cast import bee, swarm
from storybook3d.sets import cutaway, hive


class Cutaway(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sheet = hive.comb_sheet("cutaway-test", width=40.0, height=24.0, seed=2, far=True, attach=False,
                                    faces=(-1,))
        bpy.context.view_layer.update()
        cls.face = hive.Face(cls.sheet, seed=3, full=0.6)
        # the sheet's right half is on the canvas, its left half off it
        cls.view = frame.Level((-10.0, -150.0, -8.0), (800, 400), lens=50.0, horizon=200.0, centre=0.0)

    def grid(self):
        f = self.face
        gu, gv = np.meshgrid(np.arange(0.0, f.size[0], 1.5), np.arange(0.0, f.size[1], 1.5), indexing="ij")
        return gu.ravel() + f.x0, gv.ravel() + f.z0

    def test_visible_and_seen_cells(self):
        x, z = self.sheet.x, self.sheet.z
        px, _ = self.view.pixel(self.face.flat(x, z))
        on = (px[:, 0] > 0) & (px[:, 0] < 800) & (px[:, 1] > 0) & (px[:, 1] < 400)
        self.assertTrue(on.any() and (~on).any())
        np.testing.assert_array_equal(cutaway.visible(self.view, self.face, x, z), on)
        seen = cutaway.seen_cells(self.view, self.face, margin=0.0)
        self.assertTrue((seen >= on).all())                      # every cell on the canvas, and a ring past its edge
        self.assertGreater(int(seen.sum()), int(on.sum()))
        self.assertFalse(seen[px[:, 0] < -60.0].any())
        # a face hung in front, over the same cells, hides them all
        front = hive.Face(self.sheet, seed=3, full=0.6)
        front.M = front.M.copy()
        front.M[1, 3] -= 30.0
        front.Mi = np.linalg.inv(front.M)
        hidden = cutaway.visible(self.view, self.face, x, z, in_front=[front])
        self.assertLess(int(hidden.sum()), int(on.sum()) // 4)

    def test_patches_cover_the_share_asked(self):
        x, z = self.grid()
        deep = self.face.deep(x, z)
        on = self.face.flat(x, z)                                  # patches test world points on the face
        for share in (0.25, 0.6):
            between = cutaway.patches(self.face, share, seed=4, size=6.0)
            self.assertAlmostEqual(float((~between(on[deep])).mean()), share, delta=0.08)
        brood = cutaway.patches(self.face, 0.3, seed=4, size=6.0, on=("capped_brood", "larva", "egg"), pull=0.5)
        in_brood = self.face.holds(x, z, ("capped_brood", "larva", "egg")) & deep
        self.assertGreater(float((~brood(on[in_brood])).mean()), 0.3)

    def test_patches_refuses_a_share_outside_0_1_and_no_full_depth_comb(self):
        for share in (-0.1, 1.5):
            with self.assertRaises(ValueError):
                cutaway.patches(self.face, share, seed=4)
        shallow = hive.Face(self.sheet, seed=3, full=1.01)            # no rim reaches past the highest one
        with self.assertRaises(ValueError):
            cutaway.patches(shallow, 0.3, seed=4)
        with self.assertRaises(ValueError):
            cutaway.patches(self.face, 0.3, seed=4, within=lambda x, z: np.zeros(len(x), bool))

    def test_crowd_stands_on_seen_full_comb_outside_the_keep_out(self):
        variants, weights = swarm.sources(bpy.context.scene.collection, [(bee.pose("stand"), 1.0)], 1, "cutaway-test.src")
        x0 = float(self.sheet.x.mean())
        keep = (x0 + 6.0, -10.0, 4.0)                              # a circle of the sheet's (x, z)
        centre = self.face.flat([x0 - 6.0], [-6.0])[0]             # and a test of world points, as court_clear is
        world = lambda p: np.linalg.norm(p - centre, axis=1) < 4.0  # noqa: E731
        obs, n = cutaway.crowd(bpy.context.scene.collection, self.view, self.face, variants, weights, seed=5,
                               spacing=2.25, name="cutaway-test.crowd", keep_out=[keep, world],
                               area=(0.0, 0.0, 800.0, 400.0))
        self.assertGreater(n, 5)
        body = next(o for o in obs if o.name.endswith(".body"))
        self.assertEqual(len(body.data.vertices), n)
        co = np.empty(n * 3, np.float32)
        body.data.vertices.foreach_get("co", co)
        at = co.reshape(-1, 3)                     # each bee's thorax, a unit from her middle (the scattered point)
        x, z = at[:, 0], at[:, 2]                  # the sheet hangs unturned at the origin: its (x, z) are the world's
        # her middle is a unit behind her thorax, on a rim that the cells' tilt lifts about 1.4 units over the
        # sheet's (x, z): every thorax is within 2.5 units of full-depth comb
        near = np.zeros(n, bool)
        for r in (1.0, 2.5):
            for a in np.radians(np.arange(0.0, 360.0, 10.0)):
                near |= self.face.deep(x + r * np.cos(a), z + r * np.sin(a))
        self.assertTrue(near.all())
        self.assertGreater(float(np.hypot(x - keep[0], z - keep[1]).min()), keep[2] - 2.5)
        self.assertGreater(float(np.hypot(x - centre[0], z - centre[2]).min()), 4.0 - 2.5)
        px, _ = self.view.pixel(at)
        margin = 1.0 * self.view.ppu(150.0) + 1.0
        self.assertTrue(((px[:, 0] > -margin) & (px[:, 0] < 800.0 + margin)).all())
        self.assertTrue(((px[:, 1] > -margin) & (px[:, 1] < 400.0 + margin)).all())


if __name__ == "__main__":
    unittest.main()
