"""The bee's upper lid (_lid_threshold turns eye_open, the share of the eye that shows to someone looking at the face,
into the cap threshold the lid mesh is cut at), the curl, design overrides, wing veins; where a bee is placed
(placed, stretched); finding and adding to a built bee's parts (antenna_loop, pack_pellets), loose pollen (grains)
and a bee on a flower head (feet_on, dust_on); changing a built bee (bent, bend_tail, lengthen, tail_tip,
milky_wings, drop_fuzz) and the order those keep; and the court round her (swarm.court_layout and court_clear on
numbers, swarm.court built)."""
import inspect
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



class Bent(unittest.TestCase):
    """bent: the identity before `start`, an even arc after it that keeps lengths along the axis and distances from
    it, turned by `angle` at the tip."""
    A = bee.frame((0.3, 1.1, -0.2), bee.rot("x", -25.0) @ bee.rot("z", 10.0))
    RY, START, ANGLE = 3.0, 1.0, 80.0

    def own(self, q):
        return bee.apply(self.A, np.asarray(q, np.float64))

    def back(self, p):
        return (np.asarray(p) - self.A[:3, 3]) @ self.A[:3, :3]

    def test_identity_before_start(self):
        q = np.stack([np.linspace(-1, 1, 7), np.linspace(-3.0, self.START, 7), np.linspace(-0.5, 0.6, 7)], 1)
        got = bee.bent(self.own(q), self.A, self.RY, self.START, self.ANGLE)
        np.testing.assert_allclose(got, self.own(q), atol=1e-12)

    def test_the_arc_keeps_its_length_and_turns_by_angle(self):
        y = np.linspace(self.START, self.RY, 2001)
        axis = self.back(bee.bent(self.own(np.stack([0 * y, y, 0 * y], 1)), self.A, self.RY, self.START, self.ANGLE))
        self.assertAlmostEqual(float(np.linalg.norm(np.diff(axis, axis=0), axis=1).sum()), self.RY - self.START, places=6)
        tip = axis[-1] - axis[-2]
        a = math.radians(self.ANGLE)
        np.testing.assert_allclose(tip / np.linalg.norm(tip), [0.0, math.cos(a), -math.sin(a)], atol=1e-3)

    def test_points_keep_their_distance_from_the_axis(self):
        y = np.linspace(self.START, self.RY, 9)
        on = bee.bent(self.own(np.stack([0 * y, y, 0 * y], 1)), self.A, self.RY, self.START, self.ANGLE)
        off = bee.bent(self.own(np.stack([0 * y, y, 0 * y + 0.4], 1)), self.A, self.RY, self.START, self.ANGLE)
        np.testing.assert_allclose(np.linalg.norm(off - on, axis=1), 0.4, atol=1e-12)

    def test_no_angle_and_a_start_past_the_tip(self):
        P = self.own([[0.0, 2.5, 0.1]])
        np.testing.assert_array_equal(bee.bent(P, self.A, self.RY, self.START, 0.0), P)
        for start in (-0.1, self.RY):
            with self.assertRaises(ValueError):
                bee.bent(P, self.A, self.RY, start, self.ANGLE)


QUEEN_POSE = dict(preset="lay", ground=1.9, pitch=6.0, abdomen_curl=10.0)
QUEEN_AT = dict(kind="queen", location=(0.0, 0.0, 0.0), normal=(0.0, -1.0, 0.0), heading=(-1.0, 0.0, 0.2), scale=1.2)


class Placing(unittest.TestCase):
    """placed works out what make_bee does, with make_bee's defaults, and refuses what make_bee does not take."""

    def test_placed_is_what_make_bee_records(self):
        import bpy
        coll = bpy.data.collections.new("placed-test")
        p = bee.placed(pose=bee.pose(**QUEEN_POSE), **QUEEN_AT)
        root = bee.make_bee(coll, pose=bee.pose(**QUEEN_POSE), lod=2, name="PlacedQueen", **QUEEN_AT)
        info = bee.rig(root)
        np.testing.assert_array_equal(info["matrix"], p.matrix)
        self.assertEqual((info["scale"], info["ground"], info["kind"]), (p.scale, p.ground, p.kind))
        np.testing.assert_array_equal(info["location"], p.location)
        np.testing.assert_array_equal(info["normal"], p.normal)
        np.testing.assert_array_equal(bee.body_point(p._asdict(), "head", (0.0, -1.0, 0.0)),
                                      bee.body_point(root, "head", (0.0, -1.0, 0.0)))
        np.testing.assert_array_equal(bee.mouth_point(p._asdict()), bee.mouth_point(root))
        for ob in list(coll.all_objects):
            bpy.data.objects.remove(ob)
        bpy.data.collections.remove(coll)

    def test_placed_takes_make_bees_defaults(self):
        p = bee.placed()
        self.assertEqual(p.kind, "worker")
        np.testing.assert_array_equal(p.location, [0.0, 0.0, 0.0])
        self.assertEqual(p.design, bee.design_for("worker", 7))
        with self.assertRaisesRegex(TypeError, "lod"):
            bee.placed(lod=1)

    def test_placed_has_make_bees_placement_parameters_and_defaults(self):
        mine = inspect.signature(bee.placed).parameters
        theirs = inspect.signature(bee.make_bee).parameters
        self.assertEqual(list(mine), ["kind", "pose", "expression", "seed", "location", "normal", "heading", "scale",
                                      "design"])
        for name, p in mine.items():
            self.assertIn(name, theirs)
            self.assertEqual(p.default, theirs[name].default, name)

    def test_stretched_is_what_lengthen_leaves_and_keeps_its_input(self):
        rig = bee.placed(pose=bee.pose(**QUEEN_POSE), **QUEEN_AT)._asdict()
        M0 = rig["matrix"].copy()
        once = bee.stretched(rig, 1.3)
        self.assertNotIn("built_matrix", rig)
        np.testing.assert_array_equal(rig["matrix"], M0)
        np.testing.assert_array_equal(once["matrix"], M0 @ np.diag([1.0, 1.3, 1.0, 1.0]))
        np.testing.assert_array_equal(once["built_matrix"], M0)
        self.assertEqual(once["along"], 1.3)
        again = bee.stretched(bee.stretched(rig, 1.8), 1.3)              # from as built, as a second lengthen
        np.testing.assert_array_equal(again["matrix"], once["matrix"])


class BuiltParts(unittest.TestCase):
    """antenna_loop finds the loop make_bee built at her left tip; pack_pellets beds grains over the pellets
    legs_geo made, one ball per hind leg, and builds nothing for a bee without them."""

    def setUp(self):
        import bpy
        self.coll = bpy.data.collections.new("parts-test")
        bpy.context.scene.collection.children.link(self.coll)

    def tearDown(self):
        import bpy
        for ob in list(self.coll.all_objects):
            bpy.data.objects.remove(ob)
        bpy.data.collections.remove(self.coll)

    @staticmethod
    def world_verts(ob):
        import bpy
        bpy.context.view_layer.update()
        co = np.empty(len(ob.data.vertices) * 3)
        ob.data.vertices.foreach_get("co", co)
        return bee.apply(np.array(ob.matrix_world), co.reshape(-1, 3))

    def test_antenna_loop_lies_on_the_built_antenna(self):
        import bpy
        scale = 1.3
        root = bee.make_bee(self.coll, "clover", {"preset": "stand", "curl_face": (1.0, -6.0, 2.0),
                                                  "antenna_target": {"L": (2.0, -1.0, 2.5)}},
                            lod=1, location=(0.4, 0.2, 0.0), heading=(1.0, 1.0, 0.0), scale=scale, name="LoopBee",
                            design={"curl_radius": 0.3})
        loop = bee.antenna_loop(root)
        self.assertGreater(len(loop), 8)
        np.testing.assert_array_equal(loop, bee.antenna_loop(bee.rig(root)))
        tube = self.world_verts(bpy.data.objects[f"{root.name}.antennae"])
        near = np.linalg.norm(loop[:, None, :] - tube[None, :, :], axis=2).min(1)
        self.assertLess(near.max(), 0.15 * scale)                          # within the tube's girth of its surface
        reach = np.linalg.norm(loop - loop.mean(0), axis=1).max()
        self.assertLess(reach, 2.5 * 0.3 * scale)                          # one loop of about the radius, not the stem

    def test_antenna_loop_is_empty_for_a_bee_that_does_not_curl(self):
        root = bee.make_bee(self.coll, "worker", "stand", lod=2, name="NoLoopBee")
        self.assertEqual(bee.antenna_loop(root).shape, (0, 3))

    def test_pack_pellets_beds_grains_over_both_pellets(self):
        import bpy
        root = bee.make_bee(self.coll, "worker", "stand", pollen=0.6, pellets=1.0, lod=1, name="PelletBee")
        pellets = self.world_verts(bpy.data.objects[f"{root.name}.pellets"])
        ob = bee.pack_pellets(root, self.coll, 20, seed=1)
        self.assertEqual(ob.name, f"{root.name}.pellets.grains")
        self.assertIs(ob.parent, root)
        self.assertEqual(ob.active_material.name, f"{root.name}.dust")
        per = len(bee.kit.uv_sphere(1.0, 8, 5).verts)
        self.assertEqual(len(ob.data.vertices), 2 * 20 * per)
        grains = self.world_verts(ob).reshape(2, 20, per, 3).mean(2)       # each grain's centre, per ball
        for ball, half in zip(grains, np.split(pellets, 2)):
            c, r = half.mean(0), np.linalg.norm(half - half.mean(0), axis=1).max()
            d = np.linalg.norm(ball - c, axis=1)
            self.assertLess(d.max(), 1.05 * r)                             # on that ball's surface, not the other's
            self.assertGreater(d.min(), 0.3 * r)

    def test_pack_pellets_builds_nothing_without_pellets_or_grains(self):
        bare = bee.make_bee(self.coll, "worker", "stand", lod=1, name="BareBee")
        self.assertIsNone(bee.pack_pellets(bare, self.coll, 20))
        laden = bee.make_bee(self.coll, "worker", "stand", pollen=0.6, lod=1, name="LadenBee")
        self.assertIsNone(bee.pack_pellets(laden, self.coll, 0))

    def test_pack_pellets_refuses_a_bee_without_her_dust(self):
        import bpy
        root = bee.make_bee(self.coll, "worker", "stand", pollen=0.6, lod=1, name="DustlessBee")
        dust = bpy.data.materials[f"{root.name}.dust"]
        dust.name = "parts-test.dust"
        try:
            with self.assertRaises(ValueError):
                bee.pack_pellets(root, self.coll, 20)
            self.assertIsNotNone(bee.pack_pellets(root, self.coll, 4, material=dust))
        finally:
            dust.name = f"{root.name}.dust"


class Grains(unittest.TestCase):
    def test_one_small_uneven_ball_at_each_point(self):
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 1.0]])
        geo = bee.grains(pts, np.random.default_rng(3), (0.03, 0.05))
        per = len(bee.kit.uv_sphere(1.0, 8, 5).verts)
        self.assertEqual(len(geo.verts), 3 * per)
        for p, ball in zip(pts, geo.verts.reshape(3, per, 3)):
            np.testing.assert_allclose(ball.mean(0), p, atol=1e-9)
            r = np.linalg.norm(ball - p, axis=1)
            self.assertLessEqual(r.max(), 0.05 * 1.15 + 1e-9)
            self.assertGreaterEqual(r.min(), 0.03 * 0.85 * 0.5)            # an uneven ball, not a flat one

    def test_the_same_draws_give_the_same_grains_and_no_points_is_refused(self):
        pts = np.random.default_rng(1).normal(size=(5, 3))
        a = bee.grains(pts, np.random.default_rng(4), (0.03, 0.05))
        np.testing.assert_array_equal(a.verts, bee.grains(pts, np.random.default_rng(4), (0.03, 0.05)).verts)
        with self.assertRaises(ValueError):
            bee.grains(np.zeros((0, 3)), np.random.default_rng(4), (0.03, 0.05))


class OnAFlower(unittest.TestCase):
    """feet_on and dust_on on a dome z = 1 - 0.1 (x^2 + y^2) sampled every 0.05, and on a ball."""
    dome = None

    @classmethod
    def setUpClass(cls):
        u = np.linspace(-3.0, 3.0, 121)
        x, y = np.meshgrid(u, u)
        cls.dome = bee.kit.Geo(np.stack([x, y, 1.0 - 0.1 * (x ** 2 + y ** 2)], -1).reshape(-1, 3))

    def test_each_foot_stands_on_the_surface_under_it(self):
        S = bee.surface_basis((0.0, 0.0, 1.0), 0.0, (0.3, -1.0, 0.0))
        feet = {"front": (1.1, -1.2), "mid": (1.6, 0.1), "hind": (1.4, 1.8)}
        legs = bee.feet_on(self.dome, S, feet, 0.05, 0.04)
        self.assertEqual(list(legs), ["front.L", "front.R", "mid.L", "mid.R", "hind.L", "hind.R"])
        for leg, (kind, x, y, lift) in legs.items():
            which, side = leg.split(".")
            self.assertEqual(kind, "foot")
            self.assertEqual((x, y), ((1.0 if side == "L" else -1.0) * feet[which][0], feet[which][1]))
            p = S[:, 0] * x + S[:, 1] * y
            under = 1.0 - 0.1 * (p[0] ** 2 + p[1] ** 2)                    # the dome's height under the foot
            self.assertAlmostEqual(lift, under - 1.0 + 0.05 - 0.02, delta=0.02)
        some = bee.feet_on(self.dome, S, feet, 0.05, 0.04, legs=("hind.R", "front.L"), press=0.0)
        self.assertEqual(list(some), ["hind.R", "front.L"])
        self.assertAlmostEqual(some["front.L"][3], legs["front.L"][3] + 0.02, places=12)

    def test_dust_lies_on_the_crown_off_the_surface(self):
        ball = bee.kit.uv_sphere(1.0, 48, 24)
        geo = bee.dust_on(ball, 60, np.random.default_rng(5), (0.03, 0.05), crown=(0.6, 0.9), standoff=0.03)
        per = len(bee.kit.uv_sphere(1.0, 8, 5).verts)
        centres = geo.verts.reshape(60, per, 3).mean(1)
        np.testing.assert_allclose(np.linalg.norm(centres, axis=1), 1.03, atol=0.02)
        self.assertGreater(centres[:, 2].min(), 0.6 * 1.03 - 0.02)         # none below the crown

    def test_dust_draws_its_places_then_its_grains_from_rng(self):
        ball = bee.kit.uv_sphere(1.0, 48, 24)
        rng = np.random.default_rng(6)
        geo = bee.dust_on(ball, 30, rng, (0.03, 0.05))
        again = np.random.default_rng(6)
        r = np.linalg.norm(ball.verts, axis=1)
        w = bee.smoothstep(0.55, 0.97, ball.verts[:, 2]) * (r > 0.8)
        pts, nrm, _ = bee.kit.sample_surface(ball, 30, again, weight=w)
        np.testing.assert_array_equal(geo.verts, bee.grains(pts + nrm * 0.03, again, (0.03, 0.05)).verts)
        self.assertEqual(rng.random(), again.random())                       # and leaves rng where they leave it


class ChangingBuilt(unittest.TestCase):
    """lengthen, bend_tail and tail_tip agree with each other on a built queen and keep their order; milky_wings,
    drop_fuzz and swarm.without_fuzz take what they say and refuse a bee without it, changing nothing; swarm.court
    stands round her."""

    def setUp(self):
        import bpy
        self.coll = bpy.data.collections.new("change-test")
        bpy.context.scene.collection.children.link(self.coll)

    def tearDown(self):
        import bpy
        for ob in list(self.coll.all_objects):
            bpy.data.objects.remove(ob)
        bpy.data.collections.remove(self.coll)

    def queen(self, name, lod=2, **more):
        return bee.make_bee(self.coll, pose=bee.pose(**QUEEN_POSE), lod=lod, name=name, **QUEEN_AT, **more)

    def test_tail_tip_is_where_the_built_tail_ends(self):
        root = self.queen("ChangeQueen")
        body = bee.rig(root)["body"]
        ry = float(body.abd_r[1])
        self.assertEqual([o.name for o in bee.bend_tail(root, 0.5, 80.0)], ["ChangeQueen.body", "ChangeQueen.fuzz"])
        self.assertEqual(bee.lengthen(root, 1.2), root)
        M = bee.world_matrix(root)
        np.testing.assert_array_equal(bee.rig(root)["matrix"], M)
        ends = bee.bent(bee.apply(body.A, np.array([[0.0, ry, 0.0], [0.0, ry - 0.7, 0.0]])), body.A, ry, 0.5 * ry, 80.0)
        tip, sunk = bee.tail_tip(bee.placed(pose=bee.pose(**QUEEN_POSE), **QUEEN_AT), 1.2, 0.5, 80.0)
        np.testing.assert_array_equal(np.array([tip, sunk]), bee.apply(M, ends))
        self.assertEqual(bee.rig(root)["bent"], (0.5, 80.0))

    def test_start_share_is_checked_in_its_own_terms(self):
        root = self.queen("ChangeShare")
        for share in (-0.1, 1.0, 3.2):
            with self.assertRaisesRegex(ValueError, "start_share"):
                bee.bend_tail(root, share, 80.0)
            with self.assertRaisesRegex(ValueError, "start_share"):
                bee.tail_tip(bee.placed(pose=bee.pose(**QUEEN_POSE), **QUEEN_AT), start_share=share, angle=80.0)
        self.assertNotIn("bent", bee.rig(root))

    def test_lengthen_moves_body_points_and_keeps_the_thorax(self):
        root = self.queen("ChangeLong")
        centre, head = bee.body_point(root, "thorax"), bee.body_point(root, "head")
        mouth = bee.mouth_point(root)
        M0 = bee.rig(root)["matrix"]
        bee.lengthen(root, 1.5)
        M = bee.rig(root)["matrix"]
        np.testing.assert_array_equal(bee.rig(root)["built_matrix"], M0)
        np.testing.assert_allclose(np.array(root.matrix_world), M, atol=1e-5)
        np.testing.assert_allclose(bee.body_point(root, "thorax"), centre, atol=1e-9)
        np.testing.assert_allclose(bee.body_point(root, "head") - centre, (head - centre) @ (M @ np.linalg.inv(M0))[:3, :3].T,
                                   atol=1e-9)
        self.assertGreater(np.linalg.norm(bee.mouth_point(root) - centre), np.linalg.norm(mouth - centre))

    def test_a_second_lengthen_replaces_the_first(self):
        once, twice = self.queen("ChangeOnce"), self.queen("ChangeTwice")
        bee.lengthen(once, 1.3)
        bee.lengthen(twice, 1.8)
        bee.lengthen(twice, 1.3)
        np.testing.assert_array_equal(bee.world_matrix(twice), bee.world_matrix(once))
        self.assertEqual(bee.rig(twice)["along"], 1.3)

    def test_bend_tail_once_and_before_lengthen(self):
        bent_twice = self.queen("ChangeBentTwice")
        bee.bend_tail(bent_twice, 0.5, 80.0)
        with self.assertRaisesRegex(ValueError, "bent already"):
            bee.bend_tail(bent_twice, 0.5, 80.0)
        long_first = self.queen("ChangeLongFirst")
        bee.lengthen(long_first, 1.2)
        with self.assertRaisesRegex(ValueError, "lengthened already"):
            bee.bend_tail(long_first, 0.5, 80.0)
        self.assertNotIn("bent", bee.rig(long_first))

    def test_bend_tail_moves_only_the_end_of_the_skin(self):
        import bpy
        root = self.queen("ChangeBend")
        me = bpy.data.objects["ChangeBend.body"].data
        before = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", before)
        bee.bend_tail(root, 0.5, 80.0)
        after = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", after)
        moved = np.linalg.norm((after - before).reshape(-1, 3), axis=1) > 1e-4
        self.assertTrue(moved.any())
        self.assertGreater((~moved).sum(), moved.sum())
        with self.assertRaises(ValueError):
            bee.bend_tail(self.empty_bee(), 0.5, 80.0)

    def empty_bee(self):
        import bpy
        root = self.queen("ChangeBare")
        bpy.data.objects.remove(bpy.data.objects["ChangeBare.body"])
        return root

    def test_drop_fuzz(self):
        import bpy
        root = self.queen("ChangeFuzz")
        self.assertEqual(bee.drop_fuzz(root), root)
        self.assertIsNone(bpy.data.objects.get("ChangeFuzz.fuzz"))
        with self.assertRaises(ValueError):
            bee.drop_fuzz(root)

    def test_milky_wings(self):
        root = self.queen("ChangeWings", lod=1, cell=0.1, fuzz_density=50.0)
        clear = [o.data.materials[0] for o in root.children if ".wing." in o.name]
        with self.assertRaises(ValueError):                         # a crowd bee among them: nothing changes
            bee.milky_wings([root, self.queen("ChangeCrowd")], 0.1, "change-test.wing.crowd")
        self.assertEqual([o.data.materials[0] for o in root.children if ".wing." in o.name], clear)
        wings = bee.milky_wings([root], 0.1, "change-test.wing")
        self.assertEqual(sorted(o.name for o in wings), sorted(o.name for o in root.children if ".wing." in o.name))
        self.assertEqual(len(wings), 4)
        film = wings[0].data.materials[0]
        self.assertEqual(film.name, "change-test.wing")
        self.assertTrue(all(o.data.materials[0] == film for o in wings))

    def test_without_fuzz(self):
        from storybook3d.cast import swarm
        variants, _ = swarm.sources(self.coll, [(bee.pose("stand"), 1.0)], 1, "change-test.crowd")
        bare = swarm.without_fuzz(variants)
        self.assertEqual([o.type for o in variants[0] if o not in bare[0]], ["CURVES"])
        self.assertTrue(bare[0])

    def test_court_stands_round_a_lengthened_queen_and_keeps_her_clear(self):
        from storybook3d.cast import swarm
        root = self.queen("ChangeCourtQueen")
        bee.lengthen(root, 1.2)
        court = swarm.court(self.coll, root, seed=3, name="change-test.att", cell=0.12, fuzz_density=20.0)
        self.assertEqual([r.name for r in court.roots], [f"change-test.att.{k}" for k in range(7)]
                         + ["change-test.att.feed.0", "change-test.att.feed.1"])
        self.assertEqual(court.drop.name, "change-test.att.drop")
        self.assertNotIn(court.drop, court.roots)
        places = swarm.court_layout(bee.rig(root), seed=3, name="change-test.att")
        for r, p in zip(court.roots, places):                      # each stands where court_layout put her
            np.testing.assert_array_equal(bee.rig(r)["matrix"], bee.placed(
                kind="worker", pose=p.pose, expression=p.expression, seed=p.seed, location=p.location,
                normal=p.normal, heading=p.heading, scale=p.scale).matrix)
        centre = bee.rig(root)["location"]
        far = centre + bee.world_matrix(root)[:3, 0] * 40.0
        self.assertEqual(court.clear(np.array([centre, far])).tolist(), [True, False])
        with self.assertRaises(ValueError):
            swarm.court(self.coll, root, name="change-test.design", design={"curl_radius": 0.2})


class CourtLayout(unittest.TestCase):
    """court_layout and court_clear on numbers: a queen placed, not built."""

    def queen(self, along=1.0):
        return bee.stretched(bee.placed(pose=bee.pose(**QUEEN_POSE), **QUEEN_AT)._asdict(), along)

    def test_the_ring_and_the_two_at_her_head(self):
        from storybook3d.cast import swarm
        q = self.queen(1.2)
        places = swarm.court_layout(q, seed=3, name="att")
        self.assertEqual([p.name for p in places], [f"att.{k}" for k in range(7)] + ["att.feed.0", "att.feed.1"])
        self.assertEqual([p.feeds for p in places], [False] * 7 + [True, False])
        loc, n = q["location"], q["normal"]
        for p in places:                                            # on her surface, clear of her, facing her
            self.assertAlmostEqual(float((p.location - loc) @ n), 0.0, places=9)
            self.assertGreater(float(np.linalg.norm(p.location - loc)), 3.0)
            self.assertAlmostEqual(float(p.heading @ n), 0.0, places=9)
            np.testing.assert_array_equal(p.normal, n)
            self.assertGreater(float(p.heading @ (loc - p.location)), 0.0)
        ring = places[:7]
        self.assertEqual([p.touch for p in ring], ["antenna_target" in p.pose for p in ring])
        self.assertGreaterEqual(sum(p.touch for p in ring), 3)
        self.assertEqual(places[7].pose["tongue_target"].tolist(), bee.mouth_point(q).tolist())
        left = np.cross(bee.world_matrix(q)[:3, 1], n)              # four on one flank, three on the other
        self.assertEqual(sorted(int(np.sign((p.location - loc) @ left)) for p in ring), [-1] * 3 + [1] * 4)

    def test_a_rig_is_needed_not_a_root(self):
        from storybook3d.cast import swarm
        for wrong in (object(), [self.queen()]):
            with self.assertRaisesRegex(TypeError, r"^expected a rig \(bee.rig\(root\)\), got "):
                swarm.court_layout(wrong)
            with self.assertRaisesRegex(TypeError, "^expected a rig"):
                swarm.court_clear(wrong, [])

    def test_the_same_seed_gives_the_same_court(self):
        from storybook3d.cast import swarm
        a, b = swarm.court_layout(self.queen(), seed=5), swarm.court_layout(self.queen(), seed=5)
        c = swarm.court_layout(self.queen(), seed=6)
        self.assertTrue(all(np.array_equal(x.location, y.location) for x, y in zip(a, b)))
        self.assertFalse(all(np.array_equal(x.location, y.location) for x, y in zip(a, c)))

    def test_clear_keeps_the_court_her_and_the_comb_behind_her(self):
        from storybook3d.cast import swarm
        q = self.queen(1.2)
        places = swarm.court_layout(q, seed=3)
        clear = swarm.court_clear(q, places, margin=2.0)
        loc, n = q["location"], q["normal"]
        back = bee.world_matrix(q)[:3, 1] / np.linalg.norm(bee.world_matrix(q)[:3, 1])
        tail = bee.body_point(q, "abdomen", (0.0, float(q["body"].abd_r[1]), 0.0))
        side = np.cross(back, n)
        pts = np.array([loc,                                        # under her
                        tail + back * 2.0 - n * ((tail - loc) @ n),  # the open comb behind her tail
                        places[0].location,                         # where one of the court stands
                        loc + side * 60.0,                          # far off to her side
                        loc - back * 60.0])                         # far ahead of her
        self.assertEqual(clear(pts).tolist(), [True, True, True, False, False])
        wider = swarm.court_clear(q, places, margin=30.0)
        self.assertTrue(wider(loc + side * 30.0)[0])
        self.assertFalse(clear(loc + side * 30.0)[0])


if __name__ == "__main__":
    unittest.main()
