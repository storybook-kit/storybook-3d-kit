"""sets.hive: the comb face as a raster (Face), the thinned wax (thinned on small arrays, thin_sheet on a built
sheet), a sheet's contents on one face only, the state maps stores_map and laying_map, soften_wood, wax_join, and the dawn
shaft drawn without a volume (shaft_beam, shaft_motes) where hive_light's shaft lamp shines."""
import unittest

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import shading
from storybook3d.sets import hive


def small_sheet(name, **more):
    args = dict(width=24.0, height=14.0, seed=4, far=True, attach=False)
    args.update(more)
    sheet = hive.comb_sheet(name, **args)
    bpy.context.view_layer.update()
    return sheet


class Thinned(unittest.TestCase):
    """Two cells of three vertices per face: front blocks 0-2 and 3-5, back blocks 6-8 and 9-11."""
    verts = np.arange(12 * 3, dtype=np.float64).reshape(12, 3)
    quads = np.array([[0, 1, 2, 0], [3, 4, 5, 3],              # the -1 face of cells 0 and 1
                      [6, 7, 8, 6], [9, 10, 11, 9],            # the +1 face
                      [0, 6, 7, 1], [3, 9, 10, 4]])            # the edge strips, front to back
    tris = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])

    def test_keeps_the_viewers_face_of_kept_cells_and_reindexes(self):
        attrs = {"age": np.arange(12.0)}
        v, q, t, a = hive.thinned(self.verts, self.quads, self.tris, attrs, 2, np.array([True, False]))
        np.testing.assert_array_equal(v, self.verts[[0, 1, 2, 6, 7]])
        np.testing.assert_array_equal(v[q], self.verts[self.quads[[0, 4]]])
        np.testing.assert_array_equal(v[t], self.verts[self.tris[[0]]])
        np.testing.assert_array_equal(a["age"], [0.0, 1.0, 2.0, 6.0, 7.0])

    def test_keeps_the_other_face_for_a_viewer_on_the_plus_side(self):
        attrs = {"age": np.arange(12.0)}
        v, q, t, a = hive.thinned(self.verts, self.quads, self.tris, attrs, 2, np.array([True, False]), face=1)
        np.testing.assert_array_equal(v, self.verts[[0, 1, 6, 7, 8]])
        np.testing.assert_array_equal(v[q], self.verts[self.quads[[2, 4]]])
        np.testing.assert_array_equal(v[t], self.verts[self.tris[[2]]])
        np.testing.assert_array_equal(a["age"], [0.0, 1.0, 6.0, 7.0, 8.0])
        with self.assertRaises(ValueError):
            hive.thinned(self.verts, self.quads, self.tris, attrs, 2, np.array([True, False]), face=0)

    def test_keeps_nothing_for_no_cells(self):
        v, q, t, _ = hive.thinned(self.verts, self.quads, self.tris, {}, 2, np.array([False, False]))
        self.assertEqual((len(v), len(q), len(t)), (0, 0, 0))

    def test_refuses_a_mesh_that_is_not_two_halves_of_cell_blocks(self):
        for verts, cells, keep in ((self.verts[:11], 2, [True, True]), (self.verts, 4, [True] * 4),
                                   (self.verts, 2, [True])):
            with self.assertRaises(ValueError):
                hive.thinned(verts, self.quads, self.tris, {}, cells, np.array(keep))


class ThinSheet(unittest.TestCase):
    def test_the_layout_comb_sheet_builds(self):
        for far in (False, True):
            sheet = small_sheet(f"layout-test.{int(far)}", far=far)
            me, cells = sheet.comb.data, len(sheet.x)
            total = np.empty(len(me.polygons), np.int32)
            me.polygons.foreach_get("loop_total", total)
            self.assertEqual(len(me.vertices), 2 * cells * hive.WAX_BLOCK[far])
            self.assertEqual(int((total == 3).sum()), 2 * cells * hive.WAX_FAN)

    def test_keeps_the_front_of_the_kept_cells_and_refuses_a_second_time(self):
        self.thin_and_check("thin-test", -1)

    def test_keeps_the_back_for_face_plus_one(self):
        self.thin_and_check("thin-test-back", 1)

    def thin_and_check(self, name, face):
        sheet = small_sheet(name)
        me = sheet.comb.data
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        corner = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", corner)
        total = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get("loop_total", total)
        quads = corner[:int((total == 4).sum()) * 4].reshape(-1, 4)
        cells, half = len(sheet.x), len(co) // 2
        per = half // cells
        keep = sheet.x < 0.0
        seen = np.flatnonzero(np.repeat(keep, per)) + (half if face > 0 else 0)    # every vertex of a kept cell's face
        strips = quads[(quads < half).any(1) & (quads >= half).any(1)]
        strips = strips[keep[(strips % half) // per].all(1)]
        want = np.unique(np.concatenate([seen, strips.ravel()]))
        material = sheet.comb.data.materials[0]
        ob = hive.thin_sheet(sheet, keep, face=face)
        self.assertIs(sheet.comb, ob)
        self.assertEqual((ob.name, ob.parent, ob.data.materials[0]), (f"{name}.comb", sheet.root, material))
        got = np.empty(len(ob.data.vertices) * 3, np.float32)
        ob.data.vertices.foreach_get("co", got)
        np.testing.assert_array_equal(got.reshape(-1, 3), co[want])
        with self.assertRaises(ValueError):
            hive.thin_sheet(sheet, keep, face=face)


class FaceRaster(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sheet = small_sheet("face-test", faces=(-1,))
        cls.face = hive.Face(cls.sheet, seed=5)

    def test_one_face_of_contents(self):
        names = [o.name for obs in self.sheet.contents.values() for o in obs]
        self.assertTrue(names)
        self.assertTrue(all(n.endswith(".front") for n in names))
        with self.assertRaises(ValueError):
            small_sheet("face-test.bad", faces=(0,))

    def test_index_finds_each_cell_at_its_centre_and_nothing_far_off(self):
        f, sh = self.face, self.sheet
        np.testing.assert_array_equal(f.index(sh.x, sh.z), np.arange(len(sh.x)))
        np.testing.assert_array_equal(f.index([1e4, -1e4], [0.0, 0.0]), [-1, -1])
        self.assertTrue(f.built(sh.x, sh.z).all())

    def test_chance_thins_only_the_named_states(self):
        f, sh = self.face, self.sheet
        most = hive.STATES[int(np.bincount(sh.state).argmax())]
        some = sh.state == hive.S[most]
        self.assertTrue((~some).any())
        np.testing.assert_array_equal(f.chance(sh.x, sh.z, {most: 0.0}), ~some)
        self.assertTrue(f.chance(sh.x, sh.z, {most: 1.0}).all())
        half = f.chance(sh.x, sh.z, {most: 0.5})
        np.testing.assert_array_equal(half, f.chance(sh.x, sh.z, {most: 0.5}))
        self.assertTrue(half[some].any() and not half[some].all())
        np.testing.assert_array_equal(f.holds(sh.x, sh.z, [most]), some)

    def test_flat_lies_on_the_rims_and_hides_what_is_behind(self):
        f, sh = self.face, self.sheet
        p = f.flat(sh.x, sh.z)
        np.testing.assert_allclose(p[:, 1], -f.rim)
        np.testing.assert_allclose(f.normal, [0.0, -1.0, 0.0])
        eye = np.array([0.0, -80.0, -6.0])
        i = sh.nearest(0.0, -6.0)
        behind, before = eye + (p[i] - eye) * 1.5, eye + (p[i] - eye) * 0.5
        self.assertEqual(f.hides(eye, np.array([behind, before])).tolist(), [True, False])
        self.assertEqual(f.hides(eye, np.array([[300.0, 40.0, 0.0]])).tolist(), [False])
        np.testing.assert_allclose(f.stand([sh.x[i]], [sh.z[i]])[0], sh.point(float(sh.x[i]), float(sh.z[i])))

    def test_local_undoes_flat_and_a_face_is_an_occluder(self):
        f, sh = hive.Face(self.sheet, seed=5), self.sheet
        f.M = kit.frame((3.0, -40.0, 7.0), kit.rot("z", 30.0) @ kit.rot("x", 10.0))
        f.Mi = np.linalg.inv(f.M)
        for off in (0.0, 2.5):                                     # on the rims' plane, and off it
            x, z = f.local(f.flat(sh.x, sh.z) + f.M[:3, 1] * off)
            np.testing.assert_allclose(x, sh.x, atol=1e-9)
            np.testing.assert_allclose(z, sh.z, atol=1e-9)
        self.assertIsInstance(self.face, shading.Occluder)

    def test_the_other_face(self):
        g = hive.Face(self.sheet, face=1)
        np.testing.assert_allclose(g.normal, [0.0, 1.0, 0.0])
        np.testing.assert_allclose(g.flat([0.0], [-5.0])[0, 1], g.rim)
        with self.assertRaises(ValueError):
            hive.Face(self.sheet, face=0)



def shares(states, names):
    """The share of a state array in the named states."""
    return float(np.isin(states, [hive.S[n] for n in names]).mean())


def disc(cx, cz, r, n=400, seed=0):
    """n points evenly over a disc."""
    rng = np.random.default_rng([seed, 5])
    a, rho = rng.uniform(0.0, 2 * np.pi, n), r * np.sqrt(rng.random(n))
    return cx + rho * np.cos(a), cz + rho * np.sin(a)


class StateMaps(unittest.TestCase):
    def test_laying_map(self):
        tail, mid = (6.0, -20.0), (0.0, -18.0)
        m = hive.laying_map(tail, mid, seed=5)
        self.assertEqual(m(np.array([6.0, 6.3]), np.array([-20.0, -20.4])).tolist(), [hive.S["empty"]] * 2)
        a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
        ring = m(6.0 + 4.0 * np.cos(a), -20.0 + 3.5 * np.sin(a))                     # inside the eggs, past the cell
        self.assertGreater(shares(ring, ["egg"]), 0.5)
        self.assertGreater(shares(m(*disc(-9.0, -18.0, 2.0)), ["larva"]), 0.6)        # in the nest, past the eggs
        self.assertGreater(shares(m(*disc(0.0, -50.0, 3.0)), ["capped_brood"]), 0.6)  # round the nest
        self.assertGreater(shares(m(*disc(-30.0, -30.0, 3.0)), ["pollen", "honey", "nectar"]), 0.9)
        self.assertGreater(shares(m(np.linspace(10, 40, 30), np.full(30, -1.0)), ["capped_honey"]), 0.7)

    def test_stores_map(self):
        m = hive.stores_map(10.0, 100.0, 80.0, seed=3, capped=8.0, brood=(-0.6, 0.3, 0.2))
        self.assertGreater(shares(m(np.linspace(-30, 50, 40), np.full(40, -2.0)), ["capped_honey"]), 0.8)
        self.assertGreater(shares(m(*disc(10.0, -48.0, 3.0)), ["capped_brood"]), 0.8)          # the nest's middle
        self.assertGreater(shares(m(*disc(10.0, -28.0, 1.5)), ["pollen", "empty"]), 0.9)       # the arch over it
        self.assertGreater(shares(m(*disc(-35.0, -15.0, 3.0)), ["honey", "nectar", "capped_honey"]), 0.9)


class Wood(unittest.TestCase):
    @staticmethod
    def zones(m):
        return sorted((round(n.inputs["From Min"].default_value, 5), round(n.inputs["From Max"].default_value, 5))
                      for n in m.node_tree.nodes if n.label.startswith("hive.zone."))

    def test_soften_wood_widens_both_zone_switches(self):
        m = hive.mat_wood("soften-test.wood")
        self.assertIs(hive.soften_wood(m, 0.3), m)
        self.assertEqual(self.zones(m), [(0.1, 0.9), (1.1, 1.9)])
        with self.assertRaises(ValueError):
            hive.soften_wood(hive.mat_cap("soften-test.cap"))

    def test_soften_wood_is_cumulative(self):
        m = hive.mat_wood("soften-twice.wood")
        hive.soften_wood(m, 0.3)
        hive.soften_wood(m, 0.3)
        self.assertEqual(self.zones(m), [(-0.2, 1.2), (0.8, 2.2)])

    def test_wax_join(self):
        sheet = small_sheet("join-test")
        ob = hive.wax_join(sheet, -8.0, 8.0, 2.5, seed=2)
        self.assertEqual((ob.name, ob.parent, ob.data.materials[0]), ("join-test.join", sheet.root,
                                                                       sheet.comb.data.materials[0]))
        co = np.empty(len(ob.data.vertices) * 3, np.float32)
        ob.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        self.assertLess(co[:, 2].max(), 2.5 + 0.5)
        self.assertGreater(co[:, 0].min(), -8.0 - 4.0)
        self.assertLess(co[:, 0].max(), 8.0 + 4.0)
        self.assertEqual(sorted(a.name for a in ob.data.attributes if a.name in ("age", "deep", "rnd")),
                         ["age", "deep", "rnd"])



class Shaft(unittest.TestCase):
    ENTRANCE = dict(position=(-40.0, 10.0, 60.0), out=(-0.8, -0.6, 0.0), side=(-1.0, 0.0, 0.0), radius=4.0, wall=20.0)

    def axis(self):
        e, o, r = (np.array(self.ENTRANCE[k], np.float64) for k in ("position", "out", "radius"))
        src = e + o * (6.0 * r + 20.0) + np.array([0.0, 0.0, 0.25 * 6.0 * r])
        return src, (e - o * 2.0 * r - src) / np.linalg.norm(e - o * 2.0 * r - src), 6.0 * r + 20.0

    def test_the_lamp_beam_and_motes_share_the_shaft(self):
        lamps = hive.hive_light("dawn", entrance=self.ENTRANCE, haze=0.0, bark=0.0, spill=0.0, key=0.0, fill=0.0,
                                back=0.0)
        bpy.context.view_layer.update()
        src, axis, to_mouth = self.axis()
        lamp = np.array(lamps["shaft"].matrix_world)
        np.testing.assert_allclose(lamp[:3, 3], src, atol=1e-4)
        np.testing.assert_allclose(-lamp[:3, 2], axis, atol=1e-5)               # a spot shines down its -Z
        eye = np.array([0.0, -200.0, 40.0])
        beam = hive.shaft_beam(self.ENTRANCE, 30.0, 1.0, (1.0, 0.8, 0.6), eye, name="shaft-test.beam")
        self.assertEqual((beam.name, beam.data.materials[0].name), ("shaft-test.beam", "shaft-test.beam"))
        self.assertEqual([beam.visible_camera, beam.visible_shadow, beam.visible_diffuse], [True, False, False])
        bpy.context.view_layer.update()
        M = np.array(beam.matrix_world)
        np.testing.assert_allclose(M[:3, 2], axis, atol=1e-6)
        along = M[:3, 3] + M[:3, 2] * (to_mouth + 15.0)
        self.assertAlmostEqual(float(M[:3, 0] @ (along - eye)), 0.0, places=4)       # square to the line of sight
        motes = hive.shaft_motes(self.ENTRANCE, 30.0, 50, seed=2, name="shaft-test.mote")
        self.assertEqual(motes.name, "shaft-test.motes")
        self.assertTrue(bpy.data.objects["shaft-test.mote"].hide_render)
        co = np.empty(50 * 3, np.float32)
        motes.data.vertices.foreach_get("co", co)
        q = co.reshape(-1, 3) - src
        z = q @ axis
        rho = np.linalg.norm(q - z[:, None] * axis, axis=1)
        self.assertTrue(((z >= to_mouth) & (z <= to_mouth + 30.0)).all())
        self.assertTrue((rho <= 0.85 * z * 4.0 / to_mouth + 1e-4).all())


if __name__ == "__main__":
    unittest.main()
