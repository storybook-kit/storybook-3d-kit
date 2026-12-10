"""Rafi's gaze and his held-out glass, checked on the rig alone (no meshes are built): how far the head follows a
gaze, the limits on head and eyes, how near the eyes converge, and the turn of a lens held out to face a camera; and
his head built alone (lod 0) against all of him."""
import math
import unittest

import bpy
import numpy as np

from storybook3d.cast import child
from storybook3d.core import rot

Z = np.array([0.0, 0.0, 1.0])


def rig(name="stand", lens_face=None, **changes):
    pose = child.named_pose(name, side="L", lens_face=lens_face, **changes)
    return child.Rig({**child.DEFAULT_POSE, **pose}, dict(child.DEFAULT_EXPRESSION))


def sight(r, s):
    """The eye's line of sight: (origin, direction) in his own space, and its yaw and pitch in the eye's frame."""
    E = r.F[f"eye_{s}"]
    v = r.eye_R[s] @ Z
    return E[:3, 3], E[:3, :3] @ v, math.degrees(math.atan2(v[0], v[2])), math.degrees(math.asin(np.clip(v[1], -1, 1)))


def eye_mid(r):
    return 0.5 * (r.F["eye_L"][:3, 3] + r.F["eye_R"][:3, 3])


class HeadFollow(unittest.TestCase):
    def test_eyes_take_the_first_degrees(self):
        self.assertEqual(child.head_follow(child.EYE_EASE[0], -child.EYE_EASE[1], 0.9), (0.0, 0.0))

    def test_head_takes_its_share_of_the_rest(self):
        dturn, dnod = child.head_follow(40.0, -30.0, 0.5)
        self.assertAlmostEqual(dturn, 0.5 * (40.0 - child.EYE_EASE[0]))
        self.assertAlmostEqual(dnod, 0.75 * 0.5 * (30.0 - child.EYE_EASE[1]))      # a look down nods the head down

    def test_no_follow_keeps_the_pose_head(self):
        r = rig(head_turn=10.0, head_nod=5.0, head_follow=0.0, gaze=(600.0, -100.0, 50.0))
        self.assertEqual(r.head_angles[:2], (10.0, 5.0))

    def test_gaze_at_a_hand_does_not_turn_the_head(self):
        r = rig("crouch_glass", head_follow=0.9, gaze=("hand_L", (0.0, 0.0, 0.0)))
        pose = child.named_pose("crouch_glass", side="L")
        self.assertEqual(r.head_angles[:2], (pose["head_turn"], pose["head_nod"]))

    def test_unknown_gaze_name_is_an_error(self):
        with self.assertRaises(KeyError):
            rig(gaze=("hnad_L", (0.0, 0.0, 0.0)))


class Limits(unittest.TestCase):
    def test_wide_gazes_stay_within_the_limits(self):
        for gaze in ((900.0, -100.0, 40.0), (-900.0, -50.0, 600.0), (200.0, -300.0, -400.0), (0.0, 400.0, 900.0)):
            for follow in (0.0, 0.45, 0.9):
                with self.subTest(gaze=gaze, follow=follow):
                    r = rig(gaze=gaze, head_follow=follow)
                    turn, nod, _ = r.head_angles
                    self.assertLessEqual(abs(turn), child.HEAD_LIMIT[0])
                    self.assertTrue(child.HEAD_LIMIT[1] <= nod <= child.HEAD_LIMIT[2])
                    for s in ("L", "R"):
                        _, _, yaw, pitch = sight(r, s)
                        self.assertLessEqual(abs(yaw), child.EYE_LIMIT[0] + 1e-6)
                        self.assertTrue(child.EYE_LIMIT[1] - 1e-6 <= pitch <= child.EYE_LIMIT[2] + 1e-6)


class Convergence(unittest.TestCase):
    def meet(self, ahead):
        base = rig(head_follow=0.0)
        r = rig(head_follow=0.0, gaze=tuple(eye_mid(base) + [0.0, -ahead, 0.0]))
        (a, u, _, _), (b, v, _, _) = sight(r, "L"), sight(r, "R")
        # the closest points of the two lines of sight
        w = a - b
        uu, uv, vv, uw, vw = u @ u, u @ v, v @ v, u @ w, v @ w
        den = uu * vv - uv * uv
        p = a + u * ((uv * vw - vv * uw) / den)
        q = b + v * ((uu * vw - uv * uw) / den)
        return np.linalg.norm(0.5 * (p + q) - eye_mid(r)), np.linalg.norm(p - q)

    def test_near_target_converges_no_nearer_than_gaze_near(self):
        dist, miss = self.meet(150.0)
        self.assertLess(miss, 1e-6)
        self.assertAlmostEqual(dist, child.GAZE_NEAR, delta=1.0)

    def test_far_target_converges_on_it(self):
        dist, _ = self.meet(2000.0)
        self.assertAlmostEqual(dist, 2000.0, delta=2.0)


class LensFace(unittest.TestCase):
    def test_held_lens_faces_the_point(self):
        for face in ((0.0, -900.0, 110.0), (300.0, -700.0, 400.0)):
            with self.subTest(face=face):
                r = rig("crouch_glass", lens_face=face)
                spec = r.pose["hand_L"]
                G = r.F["grip_L"]
                normal = G[:3, :3] @ rot("y", r.grip_roll["L"]) @ Z            # as place_in_hand turns the glass
                lens = G[:3, 3] + spec["reach"] * G[:3, 1]
                to = np.asarray(face) - lens
                self.assertGreater(normal @ (to / np.linalg.norm(to)), 0.999)

    def test_no_turn_without_a_face(self):
        self.assertEqual(rig("crouch_glass").grip_roll, {"L": 0.0, "R": 0.0})

    def test_lens_face_needs_a_lens(self):
        with self.assertRaises(ValueError):
            child.named_pose("stand_glass", lens_face=(0.0, -900.0, 110.0))


class HeadOnly(unittest.TestCase):
    def test_the_head_as_in_a_whole_build_without_arms_body_or_clothes(self):
        coll = bpy.data.collections.new("child-test")
        bpy.context.scene.collection.children.link(coll)
        try:
            whole = child.make_child(coll, lod=0, name="Whole")
            head = child.make_child(coll, lod=0, name="Head", head_only=True)
            parts = {o.name.split(".", 1)[1]: o for o in whole.children_recursive}
            kept = {o.name.split(".", 1)[1]: o for o in head.children_recursive}
            dropped = sorted(set(parts) - set(kept))
            self.assertEqual(set(kept) - set(parts), set())
            self.assertEqual(dropped, ["arm.L", "arm.R", "body", "boot.L", "boot.R", "boot.rim.L", "boot.rim.R",
                                       "shorts", "shorts.hems", "tee", "tee.collar", "tee.hem"])
            for k, ob in kept.items():
                if ob.type == "MESH":
                    a, b = np.empty(len(ob.data.vertices) * 3), np.empty(len(parts[k].data.vertices) * 3)
                    ob.data.vertices.foreach_get("co", a)
                    parts[k].data.vertices.foreach_get("co", b)
                    np.testing.assert_array_equal(a, b, err_msg=k)
            for m in ("tee", "shorts", "boot"):                                    # made all the same
                self.assertIn(f"Head.{m}", bpy.data.materials)
        finally:
            for ob in list(coll.all_objects):
                bpy.data.objects.remove(ob)
            bpy.data.collections.remove(coll)


if __name__ == "__main__":
    unittest.main()
