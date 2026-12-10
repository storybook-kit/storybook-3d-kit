"""flora's white clover for a close look: one floret (clover_floret) and a flower head of them (clover_ball); one
borage star on its stalk (borage_stalk, make_hero(..., stars=1)); nectar guides painted on a built bee's-eye flower
(nectar_guides)."""
import dataclasses
import unittest

import bpy
import numpy as np

from storybook3d import core
from storybook3d.sets import flora


class CloverFloret(unittest.TestCase):
    def test_the_keel_grows_up_z_with_the_banner_on_its_upper_side(self):
        keel, banner = flora.clover_floret(3.0, 0.6)
        np.testing.assert_allclose([keel.attrs["along"].min(), keel.attrs["along"].max()], [0.0, 1.0])
        self.assertGreaterEqual(keel.verts[:, 2].max(), 3.0)
        self.assertLess(keel.verts[:, 2].max(), 3.2)                       # the tip, rounded off
        self.assertIn("uvw", banner.attrs)
        self.assertGreater(banner.verts[:, 1].mean(), keel.verts[:, 1].mean() + 0.1)
        z = banner.verts[:, 2]                                             # 0.40 of the way up, to 0.03 past the tip
        self.assertAlmostEqual(float(z.min()), 0.40 * 3.0, delta=0.1)
        self.assertAlmostEqual(float(z.max()), 1.03 * 3.0, delta=0.1)

    def test_without_the_hood_the_same_keel_alone(self):
        keel, banner = flora.clover_floret(3.0, 0.6)
        bare, none = flora.clover_floret(3.0, 0.6, hood=False)
        self.assertIsNone(none)
        np.testing.assert_array_equal(bare.verts, keel.verts)

    def test_the_shape_sets_the_keels_rings_and_sides(self):
        keel, _ = flora.clover_floret(3.0, 0.6, hood=False)
        coarse, _ = flora.clover_floret(3.0, 0.6, flora.FloretShape(points=16, sides=12), hood=False)
        self.assertLess(len(coarse.verts), len(keel.verts))
        thin, _ = flora.clover_floret(3.0, 0.6, flora.FloretShape(keel_depth=0.25), hood=False)
        self.assertLess(np.ptp(thin.verts[:, 1]), np.ptp(keel.verts[:, 1]))  # flatter top to bottom
        np.testing.assert_allclose(np.ptp(thin.verts[:, 0]), np.ptp(keel.verts[:, 0]))


class CloverBall(unittest.TestCase):
    def head(self, seed=1, count=190, **kw):
        return flora.clover_ball(np.random.default_rng([7, seed]), 4.2, count, **kw)

    def test_a_floret_on_each_direction_above_the_lowest_round_a_core(self):
        per = len(flora.clover_floret(1.0, 0.2, hood=False)[0].verts)
        core_verts = len(core.uv_sphere(1.0, 28, 16).verts)
        for lowest in (-0.62, 0.0):
            look = flora.CloverBall(lowest=lowest)
            n = int((core.fib_sphere(190)[:, 2] > lowest).sum())
            self.assertEqual(len(self.head(look=look, hood=False).verts), n * per + core_verts)

    def test_the_hood_adds_banners_to_the_same_florets(self):
        hooded, bare = self.head(), self.head(hood=False)
        self.assertGreater(len(hooded.verts), len(bare.verts))
        self.assertIn("col", hooded.attrs)
        self.assertTrue(np.all((hooded.attrs["col"] >= 0.0) & (hooded.attrs["col"] <= 1.0)))

    def test_the_head_sits_round_the_origin_within_its_radius(self):
        r = np.linalg.norm(self.head().verts, axis=1)
        self.assertLess(r.max(), 1.3 * 4.2)
        self.assertGreater(r.max(), 0.9 * 4.2)

    def test_the_same_draws_give_the_same_head(self):
        a, b, c = self.head(), self.head(), self.head(seed=2)
        np.testing.assert_array_equal(a.verts, b.verts)
        np.testing.assert_array_equal(a.attrs["col"], b.attrs["col"])
        self.assertFalse(np.array_equal(a.verts, c.verts))

    def test_the_core_and_where_the_florets_stand_come_from_the_look(self):
        per = len(flora.clover_floret(1.0, 0.2, hood=False)[0].verts)
        n = int((core.fib_sphere(190)[:, 2] > -0.62).sum())
        coarse = self.head(look=flora.CloverBall(core_segments=12, core_rings=6), hood=False)
        self.assertEqual(len(coarse.verts), n * per + len(core.uv_sphere(1.0, 12, 6).verts))
        np.testing.assert_allclose(np.linalg.norm(coarse.verts[n * per:], axis=1), 0.5 * 4.2)
        big = self.head(look=flora.CloverBall(core_radius=0.6), hood=False)
        np.testing.assert_allclose(np.linalg.norm(big.verts[n * per:], axis=1), 0.6 * 4.2)
        near, far = self.head(hood=False), self.head(look=flora.CloverBall(standoff=0.5), hood=False)
        out = [float(np.linalg.norm(h.verts[:n * per], axis=1).max()) for h in (near, far)]
        self.assertAlmostEqual(out[1] - out[0], (0.5 - 0.34) * 4.2, delta=0.1)   # every floret moved out

    def test_the_look_is_fixed_once_made(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            flora.CloverBall().lowest = 0.0


def mesh_arrays(ob):
    """A mesh object's vertex positions, 'col' and 'glow' (None if it has none), as numpy arrays."""
    me = ob.data
    n = len(me.vertices)
    co, col = np.empty(n * 3, np.float32), np.empty(n * 4, np.float32)
    me.vertices.foreach_get("co", co)
    me.attributes["col"].data.foreach_get("color", col)
    glow = None
    if me.attributes.get("glow") is not None:
        glow = np.empty(n, np.float32)
        me.attributes["glow"].data.foreach_get("value", glow)
    return co.reshape(-1, 3), col.reshape(-1, 4), glow


class Built(unittest.TestCase):
    """Builds into a collection of its own and removes what it made."""

    def setUp(self):
        self.coll = bpy.data.collections.new("flora-test")
        bpy.context.scene.collection.children.link(self.coll)

    def tearDown(self):
        for ob in list(self.coll.all_objects):
            bpy.data.objects.remove(ob)
        bpy.data.collections.remove(self.coll)
        for m in [m for m in bpy.data.materials if m.name.startswith("flora-test.")]:
            bpy.data.materials.remove(m)


class OneBorageStar(Built):
    def test_one_star_at_the_height_looking_along_facing_on_a_stalk_from_the_ground(self):
        fl, green, heads = flora.borage_stalk(np.random.default_rng(1), 40.0, (0.0, -2.0, 0.0))
        ((at, face),) = heads
        np.testing.assert_allclose(at, (0.0, 0.0, 40.0))
        np.testing.assert_allclose(face, (0.0, -1.0, 0.0))
        self.assertLess(abs(float(green.verts[:, 2].min())), 1.6)                   # the stalk stands on the ground
        self.assertGreater(float(green.verts[:, 2].max()), 40.0)                    # and crooks over the star
        star = fl.verts[np.linalg.norm(fl.verts - at, axis=1) < 8.0] - at          # the buds hang farther off
        along = star @ face
        across = np.linalg.norm(star - along[:, None] * face, axis=1)
        self.assertLess(float(np.abs(along).max()), 4.0)                            # the star lies across its facing,
        self.assertGreater(float(across.max()), 6.0)                                # its anthers standing out of it

    def test_as_a_bee_sees_it_the_same_shape(self):
        plain = flora.borage_stalk(np.random.default_rng(4))
        bee = flora.borage_stalk(np.random.default_rng(4), ultraviolet=True)
        for a, b in zip(plain[:2], bee[:2]):
            np.testing.assert_array_equal(a.verts, b.verts)
        self.assertGreater(float(bee[0].attrs["glow"].max()), 0.5)
        self.assertFalse(np.array_equal(plain[0].attrs["col"], bee[0].attrs["col"]))

    def test_make_hero_names_its_parts_as_for_the_spray(self):
        root = flora.make_hero("borage", self.coll, seed=3, name="flora-test.one", stars=1, height=50.0,
                               facing=(0.0, -1.0, 0.0))
        bpy.context.view_layer.update()
        self.assertEqual(sorted(o.name for o in root.children_recursive),
                         [f"flora-test.one.{p}" for p in ("bristles", "flower", "green", "head")])
        head = np.array(bpy.data.objects["flora-test.one.head"].matrix_local)
        np.testing.assert_allclose(head[:3, 3], (0.0, 0.0, 50.0), atol=1e-5)
        np.testing.assert_allclose(head[:3, 2], (0.0, -1.0, 0.0), atol=1e-6)

    def test_the_same_seed_the_same_star_and_not_the_sprays_first(self):
        a = flora.make_hero("borage", self.coll, seed=3, name="flora-test.a", stars=1, hair=False)
        b = flora.make_hero("borage", self.coll, seed=3, name="flora-test.b", stars=1, hair=False)
        c = flora.make_hero("borage", self.coll, seed=4, name="flora-test.c", stars=1, hair=False)
        bpy.context.view_layer.update()
        va, vb, vc = (mesh_arrays(bpy.data.objects[f"{r.name}.flower"])[0] for r in (a, b, c))
        np.testing.assert_array_equal(va, vb)
        self.assertFalse(np.array_equal(va, vc))
        default = np.array(bpy.data.objects["flora-test.a.head"].matrix_local)
        np.testing.assert_allclose(default[:3, 3], (0.0, 0.0, 60.0), atol=1e-5)

    def test_only_a_borage_takes_stars_and_only_one(self):
        for kind, stars in (("dandelion", 1), ("borage", 2), ("borage", 0)):
            with self.assertRaisesRegex(ValueError, "^make_hero: stars="):
                flora.make_hero(kind, self.coll, name="flora-test.no", stars=stars)
        self.assertEqual(len(self.coll.all_objects), 0)


class NectarGuides(Built):
    def flower(self, ultraviolet=True):
        flora.make_hero("borage", self.coll, seed=3, name="flora-test.uv", ultraviolet=ultraviolet, stars=1,
                        hair=False)
        return bpy.data.objects["flora-test.uv.flower"], bpy.data.objects["flora-test.uv.head"]

    def test_stripes_on_the_petals_only_the_shape_kept(self):
        fl, head = self.flower()
        co0, col0, glow0 = mesh_arrays(fl)
        self.assertEqual(flora.nectar_guides(fl, head, lines=(-0.5, 0.0, 0.5), width=0.15, run=(0.33, 0.74)), 5)
        co1, col1, glow1 = mesh_arrays(fl)
        np.testing.assert_array_equal(co1, co0)
        changed = np.any(col1 != col0, axis=1)
        self.assertGreater(changed.sum(), 0)
        dark = core.lin3(flora.UV_GUIDE)
        before = np.linalg.norm(col0[changed, :3] - dark, axis=1)
        after = np.linalg.norm(col1[changed, :3] - dark, axis=1)
        self.assertTrue(np.all(after < before))                                     # toward the guides' colour
        self.assertTrue(np.all(glow1[changed] < glow0[changed] + 1e-6))
        np.testing.assert_array_equal(glow1[~changed], glow0[~changed])
        p = core.apply(np.linalg.inv(np.array(head.matrix_local)), co0.astype(np.float64))
        rho = np.hypot(p[:, 0], p[:, 1])
        star = flora.borage_star(np.random.default_rng(0))[0].verts                 # the star's petals, drawn half size
        reach = 2.0 * float(np.hypot(star[:, 0], star[:, 1]).max())
        self.assertLessEqual(float(rho[changed].max()), 1.02 * (0.74 + 0.07) * reach)   # within the run
        self.assertGreaterEqual(float(rho[changed].min()), 0.98 * (0.33 - 0.05) * reach)

    def test_without_stripes_nothing_changes(self):
        fl, head = self.flower()
        co0, col0, glow0 = mesh_arrays(fl)
        self.assertEqual(flora.nectar_guides(fl, head, strength=0.0), 5)
        _, col1, glow1 = mesh_arrays(fl)
        np.testing.assert_array_equal(col1, col0)
        np.testing.assert_array_equal(glow1, glow0)

    def test_refuses_a_flower_that_does_not_glow_and_a_head_elsewhere(self):
        fl, head = self.flower(ultraviolet=False)
        co0, col0, _ = mesh_arrays(fl)
        with self.assertRaisesRegex(ValueError, "^nectar_guides: .* is not a bee's-eye flower"):
            flora.nectar_guides(fl, head)
        np.testing.assert_array_equal(mesh_arrays(fl)[1], col0)
        for ob in list(self.coll.all_objects):
            bpy.data.objects.remove(ob)
        fl, head = self.flower()
        loose = core.empty("flora-test.loose", self.coll)
        with self.assertRaisesRegex(ValueError, "is not under"):
            flora.nectar_guides(fl, loose)


if __name__ == "__main__":
    unittest.main()
