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


if __name__ == "__main__":
    unittest.main()
