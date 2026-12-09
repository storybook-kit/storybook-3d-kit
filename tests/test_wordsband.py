"""The words-band mask (storybook3d.wordsband) on synthetic pages."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from storybook3d import wordsband


def page(busy=None, size=(3200, 1600), seed=0):
    """A flat page, with random noise inside busy = (x0, y0, x1, y1) in 3000 x 1500 frame pixels."""
    a = np.full((size[1], size[0], 3), 200, np.uint8)
    if busy:
        sx, sy = size[0] / 3000, size[1] / 1500
        x0, y0, x1, y1 = (round(v * s) for v, s in zip(busy, (sx, sy, sx, sy)))
        a[y0:y1, x0:x1] = np.random.default_rng(seed).integers(0, 255, (y1 - y0, x1 - x0, 3))
    return Image.fromarray(a)


class WordsBand(unittest.TestCase):
    def cells(self, img):
        o, allowed, busy = wordsband.open_cells(img)
        self.assertEqual(o.shape, (150, 300))
        return o, allowed, busy

    def test_flat_page_is_open_everywhere_allowed(self):
        o, allowed, busy = self.cells(page())
        self.assertFalse(busy.any())
        self.assertTrue((o == allowed).all())

    def test_safe_line_and_gutter_are_never_open(self):
        o, allowed, _ = self.cells(page())
        cell = wordsband.CELL
        self.assertFalse(allowed[:, wordsband.GUTTER[0] // cell:wordsband.GUTTER[1] // cell].any())
        self.assertFalse(allowed[:90 // cell].any())
        self.assertFalse(allowed[:, :90 // cell].any())
        self.assertTrue(allowed[90 // cell, 90 // cell])

    def test_busy_cells_grow_by_40_px(self):
        o, _, busy = self.cells(page((1000, 200, 1100, 300)))
        self.assertTrue(busy[20:30, 100:110].all())
        self.assertFalse(o[16:34, 96:114].any())          # 4 cells of growth on every side
        self.assertTrue(o[16:34, 94].all() and o[35, 100])

    def test_calm_follows_the_band(self):
        with tempfile.TemporaryDirectory() as d:
            top = Path(d) / "top.png"
            page((300, 150, 900, 400)).save(top)
            rep, _, _ = wordsband.report(top, "top")
            self.assertFalse(rep["calm"])
            self.assertLess(rep["pages"]["left"]["open"], 0.95)
            self.assertEqual(rep["pages"]["right"]["open"], 1.0)
            rep, _, _ = wordsband.report(top, "bottom")
            self.assertTrue(rep["calm"])


if __name__ == "__main__":
    unittest.main()
