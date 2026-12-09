"""Is a spread's words band calm enough to letter? A numpy copy of the lettering kit's strict quiet mask.

    python -m storybook3d.wordsband <spread.png> [--where top|bottom] [--overlay out.png]

The sample books' rule (their README, "words band"): the picture is measured on a 3000 x 1500 frame in 10 px cells,
after a 2 x 2 average. A cell is busy when the standard deviation of its luminance is over 9, or when the range of the
3 x 3 cell means around it is over 14 (luminance 0-255). Busy cells grow by 40 px (4 cells). Words stay inside a 90 px
safe line and out of the gutter band x 1390-1610. About 30 words fill the top 30 % of both pages.

This module reports, for the words band of each page (left, right), the share of cells that are open, and the
largest open rectangle. The lettering kit draws the image in a browser canvas before measuring; this copy resizes
with Pillow, so a cell right at a threshold can land on the other side. Aim for clear margins, not the edge.
"""
import argparse
import json
import sys

import numpy as np
from PIL import Image

W, H, CELL = 3000, 1500, 10
S_MAX, R_MAX, GROW = 9.0, 14.0, 4
SAFE = (90, 90, W - 90, H - 90)
GUTTER = (1390, 1610)
BAND = 0.30


def cell_stats(img):
    """Per-cell (std, mean) of luminance on the 3000 x 1500 frame after the 2 x 2 average."""
    rgb = np.asarray(img.convert("RGB").resize((W, H), Image.Resampling.BILINEAR), np.float64)
    y = rgb @ np.array([0.2126, 0.7152, 0.0722])
    y = y.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))
    c = y.reshape(H // CELL, CELL // 2, W // CELL, CELL // 2)
    mean = c.mean(axis=(1, 3))
    std = np.sqrt(np.maximum(0.0, (c ** 2).mean(axis=(1, 3)) - mean ** 2))
    return std, mean


def _window(a, n, fn):
    a = np.asarray(a, np.float64)
    p = np.pad(a, n, mode="edge")
    out = np.full_like(a, -np.inf if fn is np.maximum else np.inf)
    for dy in range(2 * n + 1):
        for dx in range(2 * n + 1):
            out = fn(out, p[dy:dy + a.shape[0], dx:dx + a.shape[1]])
    return out


def open_cells(img):
    """Boolean (150, 300) grid: True where words may sit."""
    std, mean = cell_stats(img)
    rng = _window(mean, 1, np.maximum) - _window(mean, 1, np.minimum)
    busy = (std > S_MAX) | (rng > R_MAX)
    grown = _window(busy, GROW, np.maximum) > 0
    ch, cw = busy.shape
    ys, xs = np.mgrid[0:ch, 0:cw] * CELL
    allowed = ((xs >= SAFE[0]) & (xs + CELL <= SAFE[2]) & (ys >= SAFE[1]) & (ys + CELL <= SAFE[3])
               & ((xs + CELL <= GUTTER[0]) | (xs >= GUTTER[1])))
    return ~grown & allowed, allowed, busy


def largest_rect(mask):
    """Largest all-True rectangle (x, y, w, h) in cells, by the histogram method."""
    best, h = (0, 0, 0, 0), np.zeros(mask.shape[1], int)
    for y in range(mask.shape[0]):
        h = np.where(mask[y], h + 1, 0)
        st = []
        for x in range(len(h) + 1):
            cur = h[x] if x < len(h) else 0
            start = x
            while st and st[-1][1] >= cur:
                sx, sh = st.pop()
                if sh * (x - sx) > best[2] * best[3]:
                    best = (sx, y - sh + 1, x - sx, sh)
                start = sx
            st.append((start, cur))
    return best


def report(path, where="top"):
    img = Image.open(path)
    o, allowed, busy = open_cells(img)
    ch = o.shape[0]
    rows = slice(0, round(ch * BAND)) if where == "top" else slice(ch - round(ch * BAND), ch)
    out = {"image": str(path), "where": where, "pages": {}}
    for page, cols in (("left", slice(0, GUTTER[0] // CELL)), ("right", slice(GUTTER[1] // CELL, o.shape[1]))):
        band, ok = o[rows, cols], allowed[rows, cols]
        x, y, w, h = largest_rect(band)
        out["pages"][page] = {
            "open": round(float(band.sum() / max(1, ok.sum())), 3),
            "largest_open_px": [int(v) * CELL for v in (x + cols.start, y + rows.start, w, h)],
        }
    out["calm"] = all(p["open"] >= 0.95 for p in out["pages"].values())
    return out, o, busy


def overlay(path, o, busy, out_path):
    """The picture at 1500 x 750 with busy cells red, grown margins orange and open cells untouched."""
    img = Image.open(path).convert("RGB").resize((W, H), Image.Resampling.BILINEAR)
    a = np.asarray(img, np.float64)
    big = lambda m: np.repeat(np.repeat(m, CELL, 0), CELL, 1)
    shade = np.zeros_like(a)
    shade[big(~o & ~busy)] = (255, 150, 0)
    shade[big(busy)] = (230, 30, 30)
    m = big(busy | ~o)[..., None]
    a = np.where(m, a * 0.55 + shade * 0.45, a)
    Image.fromarray(a.astype(np.uint8)).resize((W // 2, H // 2), Image.Resampling.BILINEAR).save(out_path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image")
    ap.add_argument("--where", choices=["top", "bottom"], default="top")
    ap.add_argument("--overlay", help="write a picture of the mask here")
    a = ap.parse_args(argv)
    rep, o, busy = report(a.image, a.where)
    if a.overlay:
        overlay(a.image, o, busy, a.overlay)
    print(json.dumps(rep, indent=1))
    return 0 if rep["calm"] else 1


if __name__ == "__main__":
    sys.exit(main())
