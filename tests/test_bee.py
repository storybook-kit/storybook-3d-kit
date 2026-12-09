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

    def test_true_is_the_default_radius(self):
        body, pose = clover_head()
        self.assertTrue(np.array_equal(bee.antenna_path(body, "L", pose, True),
                                       bee.antenna_path(body, "L", pose, bee.CURL_R)))

    def test_only_the_left_antenna_curls(self):
        body, pose = clover_head()
        self.assertEqual(len(bee.antenna_path(body, "R", pose, 0.4)), bee._STEM_STEPS)
        self.assertEqual(len(bee.antenna_path(body, "L", pose, False)), bee._STEM_STEPS)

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
        path = bee.antenna_path(body, "L", pose, False)
        end, tan = path[-1], bee.unit(path[-1] - path[-2])
        side = bee.unit(np.cross(tan, [0.0, 0.0, 1.0]))
        eye = end + 5.0 * side + 1.0 * np.array([0.0, 0.0, 1.0])
        n = plane_normal(loop_of(bee.antenna_path(body, "L", pose, 0.4, face=eye)))
        see = bee.unit(eye - end)
        see = bee.unit(see - tan * (see @ tan))
        self.assertGreater(abs(n @ see), 0.97)

    def test_face_along_the_tip_keeps_the_upright_loop(self):
        body, pose = clover_head()
        path = bee.antenna_path(body, "L", pose, False)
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

    def test_make_bee_refuses_unknown_design_numbers(self):
        with self.assertRaisesRegex(ValueError, "curl_radus"):
            bee.make_bee(None, "clover", design={"curl_radus": 0.4})


if __name__ == "__main__":
    unittest.main()
