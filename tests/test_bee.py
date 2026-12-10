"""The bee's upper lid: _lid_threshold turns eye_open (the share of the eye that shows to someone looking at the
face) into the cap threshold the lid mesh is cut at."""
import math
import unittest

import numpy as np

from storybook3d.cast import bee

R = np.array(bee.EYE_R)
LOOK = math.radians(10.0)


def seen(y, k=1.0):
    """Height on the picture of the front point at unit height y on a shell k times the eye, looked at from ten
    degrees above its axis (the projection the lid is solved in)."""
    return k * (R[1] * y * math.cos(LOOK) - R[2] * math.sqrt(max(0.0, 1.0 - y * y)) * math.sin(LOOK))


def up_vector(brow_tilt=0.0, side=1.0):
    t = math.radians(brow_tilt) * side
    return np.array([math.sin(t), math.cos(t), 0.12])            # as eye_geos builds it


class LidThreshold(unittest.TestCase):
    def test_opens_monotonically(self):
        for tilt in (0.0, -6.5, 12.0):
            h = [bee._lid_threshold(e, R, up_vector(tilt)) for e in np.linspace(0.0, 0.97, 30)]
            self.assertTrue(all(b > a for a, b in zip(h, h[1:])), f"brow_tilt {tilt}")

    def test_stays_where_cap_can_cut(self):
        for tilt in (0.0, -6.5, 12.0):
            for e in (0.0, 0.5, 0.97, 1.0):
                h = bee._lid_threshold(e, R, up_vector(tilt))
                self.assertGreater(h, -1.0)
                self.assertLess(h, 1.0)

    def test_shows_the_asked_share(self):
        up = np.array([0.0, 1.0, 0.0])                            # threshold equals the edge's unit height
        top, bottom = seen(0.9, 1.05), seen(-0.866)
        for e in (0.0, 0.25, 0.6, 0.84, 0.92):
            y = bee._lid_threshold(e, R, up)
            shown = (seen(y, 1.05) - bottom) / (top - bottom)
            self.assertAlmostEqual(shown, e, places=6)

    def test_closed_lid_meets_the_lower_rim(self):
        y = bee._lid_threshold(0.0, R, np.array([0.0, 1.0, 0.0]))
        self.assertAlmostEqual(seen(y, 1.05), seen(-0.866), places=6)

    def test_clamps_outside_the_range(self):
        up = up_vector()
        self.assertEqual(bee._lid_threshold(-0.3, R, up), bee._lid_threshold(0.0, R, up))
        self.assertEqual(bee._lid_threshold(1.4, R, up), bee._lid_threshold(1.0, R, up))


def clover_head():
    design = bee.design_for("clover")
    pose, expr = bee._resolve("stand", None, design, 7)
    return bee.Body(pose, expr, design), pose


def loop_of(path):
    return path[bee._STEM_STEPS:]


def plane_normal(points):
    return np.linalg.svd(points - points.mean(0))[2][-1]


class Curl(unittest.TestCase):
    """The loop at Clover's left antenna tip: its radius, the plane it rolls in, and the taper along it."""

    def test_only_a_kind_that_curls_has_a_loop(self):
        self.assertEqual(bee.antennae_of(bee.design_for("clover"))["curl_radius"], bee.CURL_R)
        self.assertEqual(bee.antennae_of(bee.design_for("worker"))["curl_radius"], 0.0)
        self.assertEqual(bee.antennae_of(bee.design_for("worker", curl=True, curl_radius=0.3))["curl_radius"], 0.3)

    def test_path_length_follows_the_radius(self):
        body, pose = clover_head()
        for r in (0.05, bee.CURL_R, 0.2, 0.4):
            self.assertEqual(len(bee.antenna_path(body, "L", pose, r)), bee._STEM_STEPS + bee._loop_steps(r))
        self.assertEqual(bee._loop_steps(0.05), bee._LOOP_STEPS)

    def test_only_the_left_antenna_curls(self):
        body, pose = clover_head()
        self.assertEqual(len(bee.antenna_path(body, "R", pose, 0.4)), bee._STEM_STEPS)
        self.assertEqual(len(bee.antenna_path(body, "L", pose, 0.0)), bee._STEM_STEPS)

    def test_a_larger_radius_scales_the_loop_and_keeps_the_stem(self):
        body, pose = clover_head()
        small, big = (bee.antenna_path(body, "L", pose, r) for r in (bee.CURL_R, 0.4))
        self.assertTrue(np.array_equal(small[:bee._STEM_STEPS], big[:bee._STEM_STEPS]))
        span = [np.ptp(loop_of(p), axis=0).max() for p in (small, big)]
        ratio = 0.4 / bee.CURL_R
        self.assertAlmostEqual(span[1] / span[0], ratio, delta=0.06 * ratio)   # the coarser loop misses its extremes
        steps = [np.linalg.norm(np.diff(loop_of(p), axis=0), axis=1).max() for p in (small, big)]
        self.assertLess(steps[1], steps[0] * 1.1)               # drawn as finely, not with longer chords

    def test_without_face_the_loop_stands_upright(self):
        body, pose = clover_head()
        n = plane_normal(loop_of(bee.antenna_path(body, "L", pose, 0.4)))
        self.assertLess(abs(n[2]), 0.1)

    def test_face_turns_the_loop_flat_to_a_point(self):
        body, pose = clover_head()
        path = bee.antenna_path(body, "L", pose)
        end, tan = path[-1], bee.unit(path[-1] - path[-2])
        side = bee.unit(np.cross(tan, [0.0, 0.0, 1.0]))
        eye = end + 5.0 * side + 1.0 * np.array([0.0, 0.0, 1.0])
        n = plane_normal(loop_of(bee.antenna_path(body, "L", pose, 0.4, face=eye)))
        see = bee.unit(eye - end)
        see = bee.unit(see - tan * (see @ tan))
        self.assertGreater(abs(n @ see), 0.97)

    def test_face_along_the_tip_keeps_the_upright_loop(self):
        body, pose = clover_head()
        path = bee.antenna_path(body, "L", pose)
        ahead = path[-1] + 5.0 * bee.unit(path[-1] - path[-2])
        self.assertTrue(np.array_equal(bee.antenna_path(body, "L", pose, 0.4, face=ahead),
                                       bee.antenna_path(body, "L", pose, 0.4)))

    def test_the_default_taper_is_even(self):
        n = bee._STEM_STEPS + bee._LOOP_STEPS
        self.assertTrue(np.array_equal(bee._taper(n), np.linspace(0, 1, n)))
        self.assertTrue(np.array_equal(bee._taper(bee._STEM_STEPS), np.linspace(0, 1, bee._STEM_STEPS)))

    def test_a_finer_loop_keeps_the_stems_taper(self):
        fine = bee._taper(bee._STEM_STEPS + 83)
        even = bee._taper(bee._STEM_STEPS + bee._LOOP_STEPS)
        self.assertTrue(np.array_equal(fine[:bee._STEM_STEPS], even[:bee._STEM_STEPS]))
        self.assertTrue(np.all(np.diff(fine) > 0))
        self.assertEqual(fine[-1], 1.0)

    def test_width_scales_the_antennae_and_their_beads(self):
        body, pose = clover_head()
        paths = np.concatenate([bee.antenna_path(body, s, pose, bee.CURL_R) for s in ("L", "R")])

        def off_axis(width):
            v = bee.antennae_geo(body, pose, {}, 10, None, bee.CURL_R, width).verts
            return np.sqrt(((v[:, None, :] - paths[None]) ** 2).sum(-1).min(1))
        ratio = off_axis(2.0) / off_axis(1.0)
        self.assertAlmostEqual(float(np.median(ratio)), 2.0, delta=0.02)


class DesignOverrides(unittest.TestCase):
    """design_for's overrides: a number given is the number used, and one that would do nothing is refused."""

    def test_a_given_number_wins_over_a_workers_variation(self):
        varied, given = bee.design_for("worker", 3), bee.design_for("worker", 3, size=1.2)
        self.assertEqual(given["size"], 1.2)
        self.assertEqual({k: v for k, v in given.items() if k != "size"},
                         {k: v for k, v in varied.items() if k != "size"})

    def test_refused(self):
        for kind, over, says in (("clover", {"curl_radus": 0.4}, "curl_radus"),
                                 ("clover", {"vary": 1.0}, "worker"),
                                 ("worker", {"curl_radius": 0.4}, "curl=True"),
                                 ("clover", {"curl_radius": 0.0}, "above 0"),
                                 ("clover", {"antenna_width": -1.0}, "above 0"),
                                 ("clover", {"vein_width": 0.0}, "above 0"),
                                 ("clover", {"vein_alpha": 0.0}, r"\(0, 1\]"),
                                 ("clover", {"vein_alpha": None}, r"\(0, 1\]"),
                                 ("clover", {"rim_alpha": 1.5}, r"\(0, 1\]"),
                                 ("clover", {"vein_color": "brown"}, "rrggbb"),
                                 ("clover", {"vein_color": "#7a4a2"}, "rrggbb")):
            with self.subTest(over=over), self.assertRaisesRegex(ValueError, says):
                bee.design_for(kind, **over)

    def test_make_bee_refuses_before_building(self):
        with self.assertRaisesRegex(ValueError, "curl_radus"):
            bee.make_bee(None, "clover", design={"curl_radus": 0.4})


class WingVeins(unittest.TestCase):
    """vein_width, vein_color, vein_alpha and rim_alpha: the defaults build the veins as before; the numbers thin
    the veins, change their material, and draw the rim apart."""

    def test_wing_geo_is_its_parts_merged(self):
        for kind, side, wear in (("fore", "L", 0.0), ("hind", "R", 0.0), ("fore", "R", 1.0)):
            sheet, veins = bee.wing_geo(kind, side, wear)
            sheet2, tubes, edge = bee.wing_parts(kind, side, wear)
            merged = bee._merge(tubes + [edge])
            self.assertTrue(np.array_equal(veins.verts, merged.verts))
            self.assertTrue(np.array_equal(veins.quads, merged.quads))
            self.assertTrue(np.array_equal(sheet.verts, sheet2.verts))

    def test_vein_width_thins_the_veins_not_the_rim(self):
        _, wide, rim = bee.wing_parts("fore", "L")
        _, thin, rim2 = bee.wing_parts("fore", "L", vein_width=0.5)
        self.assertTrue(np.array_equal(rim.verts, rim2.verts))
        for a, b in zip(wide, thin):
            mid_a, mid_b = a.verts.mean(0), b.verts.mean(0)
            spread_a = np.linalg.norm(a.verts - mid_a, axis=1).max()
            spread_b = np.linalg.norm(b.verts - mid_b, axis=1).max()
            self.assertLessEqual(spread_b, spread_a)
            self.assertFalse(np.allclose(a.verts, b.verts))

    def _build(self, design, lod=1, name="VeinTest"):
        import bpy
        coll = bpy.data.collections.new("vein-test")
        bpy.context.scene.collection.children.link(coll)
        root = bee.make_bee(coll, "clover", "stand", lod=lod, name=name, design=design)
        names = {o.name for o in coll.all_objects}
        mats = {o.name: o.active_material for o in coll.all_objects if ".veins." in o.name or ".rim." in o.name}
        return coll, root, names, mats

    def _drop(self, coll):
        import bpy
        for ob in list(coll.all_objects):
            bpy.data.objects.remove(ob)
        bpy.data.collections.remove(coll)

    def test_defaults_keep_one_opaque_vein_object_per_wing(self):
        coll, root, names, mats = self._build(None)
        try:
            self.assertFalse([n for n in names if ".rim." in n])
            self.assertEqual(len([n for n in names if ".veins." in n]), 4)
            self.assertTrue(all(m.name == "VeinTest.vein" for m in mats.values()))
        finally:
            self._drop(coll)

    def test_a_crowd_bee_takes_the_vein_colour_and_width(self):
        import bpy
        from storybook3d.core import lin3
        built = {}
        for label, design in (("plain", None), ("drawn", {"vein_color": "#ff0000", "vein_width": 0.5})):
            coll, root, names, mats = self._build(design, lod=2, name=f"VeinCrowd.{label}")
            try:
                me = bpy.data.objects[f"VeinCrowd.{label}.body"].data
                col = np.empty(len(me.vertices) * 4, np.float32)
                me.attributes["col"].data.foreach_get("color", col)
                co = np.empty(len(me.vertices) * 3)
                me.vertices.foreach_get("co", co)
                built[label] = (col.reshape(-1, 4)[:, :3], co.reshape(-1, 3))
            finally:
                self._drop(coll)
        red = np.all(np.isclose(built["drawn"][0], lin3("#ff0000"), atol=1e-4), axis=1)
        self.assertGreater(red.sum(), 0)
        self.assertFalse(np.all(np.isclose(built["plain"][0], lin3("#ff0000"), atol=1e-4), axis=1).any())
        plain_co, drawn_co = built["plain"][1], built["drawn"][1]
        self.assertEqual(plain_co.shape, drawn_co.shape)
        moved = ~np.all(np.isclose(plain_co, drawn_co), axis=1)
        self.assertGreater(moved.sum(), 0)
        self.assertFalse((moved & ~red).any())                    # only veins moved (the rim, also red, did not)

    def test_drawn_veins_and_a_rim_apart(self):
        coll, root, names, mats = self._build({"vein_width": 0.7, "vein_color": "#7a4a20", "vein_alpha": 0.4,
                                               "rim_alpha": 0.55})
        try:
            self.assertEqual(len([n for n in names if ".rim." in n]), 4)
            veins = {m for n, m in mats.items() if ".veins." in n}
            rims = {m for n, m in mats.items() if ".rim." in n}
            self.assertEqual(len(veins), 1)
            self.assertEqual(len(rims), 1)
            for m, alpha in ((veins.pop(), 0.4), (rims.pop(), 0.55)):
                mix = [n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeMixShader"]
                self.assertEqual(len(mix), 1)
                self.assertAlmostEqual(mix[0].inputs[0].default_value, alpha, places=6)
        finally:
            self._drop(coll)


class CurlFace(unittest.TestCase):
    """make_bee takes curl_face as a world point and turns her loop to it."""

    def test_world_point_reaches_the_loop_in_head_space(self):
        import bpy
        coll = bpy.data.collections.new("curl-face-test")
        bpy.context.scene.collection.children.link(coll)
        eye = (1.0, 0.8, 6.0)                                      # above her: an upright loop is edge on
        try:
            root = bee.make_bee(coll, "clover", {"preset": "stand", "curl_face": eye}, lod=1, location=(0.4, 0.2, 0.0),
                                heading=(1.0, 1.0, 0.0), scale=1.3, name="CurlFace", design={"curl_radius": 0.3})
            info = bee.rig(root)
            body, M = info["body"], info["matrix"]
            face = bee.apply(np.linalg.inv(body.H), bee.apply(np.linalg.inv(M), np.array(eye)))
            want = bee.antennae_geo(body, info["pose"], {}, bee.LOD[1]["sides"] - 2, face, 0.3).verts
            unturned = bee.antennae_geo(body, info["pose"], {}, bee.LOD[1]["sides"] - 2, None, 0.3).verts
            me = bpy.data.objects[f"{root.name}.antennae"].data
            got = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", got)
            got = got.reshape(-1, 3)
            self.assertTrue(np.allclose(got, want, atol=1e-5))
            self.assertFalse(np.allclose(got, unturned, atol=1e-3))
        finally:
            for ob in list(coll.all_objects):
                bpy.data.objects.remove(ob)
            bpy.data.collections.remove(coll)


if __name__ == "__main__":
    unittest.main()
