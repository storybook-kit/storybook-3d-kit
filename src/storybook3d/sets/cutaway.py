"""Staging a hive cut-away for one level camera (frame.Level): which comb the camera sees, and the house bees on it.
The trunk the cut leaves standing at the edge of the picture, with the entrance and its guards, is sets.trunk.

    face = hive.Face(sheet)                                          # after the view layer is updated
    hive.thin_sheet(sheet, seen_cells(view, face, in_front=[nearer]))
    obs, n = crowd(collection, view, face, variants, weights, seed=40, spacing=2.25, name="far.0", in_front=[nearer])
    between = patches(face, 0.4, seed=70, within=lambda x, z: visible(view, face, x, z))     # crowd's keep_out

A comb face is a hive.Face: it rasters the cells (which is under a point, how deep, what it holds) and hides what
hangs behind it. Positions on a comb are in the sheet's own (x, z) units; on the picture, in pixels of the view's
canvas; a keep-out test (crowd's keep_out: patches, swarm.court_clear) takes world points. Everything random comes
from the seeds given.
"""
import math

import numpy as np

from ..cast import swarm
from . import hive

# ------------------------------------------------------------------------------------------------- what the camera sees


def visible(view, face, x, z, in_front=(), margin=0.0):
    """True for points (x, z) of a comb face (on the plane of its rims) that land on the canvas, or within `margin`
    pixels of it, and are not behind any of the faces `in_front` as seen from the camera."""
    p = face.flat(x, z)
    px, _ = view.pixel(p)
    on = (px[:, 0] > -margin) & (px[:, 0] < view.W + margin) & (px[:, 1] > -margin) & (px[:, 1] < view.H + margin)
    for f in in_front:
        on &= ~f.hides(view.eye, p)
    return on


def seen_cells(view, face, in_front=(), reach=4.0, margin=60.0):
    """A mask over the cells of a face's sheet (for hive.thin_sheet): True where the camera sees the cell, or the
    comb within `reach` units of it (six points round it), on the canvas and `margin` pixels round it, and not
    behind one of the faces `in_front`."""
    x, z = face.sheet.x, face.sheet.z
    seen = np.zeros(len(x), bool)
    for a in [None] + list(np.radians(np.arange(6) * 60.0)):
        dx, dz = (0.0, 0.0) if a is None else (reach * math.cos(a), reach * math.sin(a))
        seen |= visible(view, face, x + dx, z + dz, in_front, margin)
    return seen


# ------------------------------------------------------------------------------------------------- the crowd


def crowd(collection, view, face, variants, weights, seed, spacing, name, in_front=(), keep_out=(), thin=None, quiet=(),
          inset=0.8, fill=0.66, area=None):
    """House bees (crowd sources from swarm.sources, each with a weight) on the part of a comb face the camera sees:
    on full-depth comb, with the middle of each bee inside `area` = (x0, y0, x1, y1) canvas pixels (default the
    canvas and 40 pixels round it), not behind any of the faces `in_front`, and outside the keep-out regions:
    circles (x, z, radius) in the sheet's own units, or tests of world points (N, 3) returning True where nobody
    stands, given points on the plane of the face's rims (Face.flat): patches, or swarm.court_clear (a Court's
    clear) as it is. They face every way: each is about her own work.

    spacing     the least distance between two bees' middles, in units
    thin        {state name: share of those cells kept} keeps bees off the rest of the cells in those states (few
                stand on capped honey); see hive.Face.chance
    quiet       ellipses of the canvas (px, py, rx, ry) behind which nobody stands (round a hero's antennae)
    inset       how far from the edge of the full-depth comb a bee's middle keeps, so nobody hangs over a free edge
    fill        how full the open comb is packed, as a share of one bee per spacing squared: 0.66 is as dense as a
                random scatter gets in one pass; more keeps trying, which fills narrow strips
    Instancers are named '<name>.at.<variant>.<part>'. Returns (instancers, number of bees)."""
    rng = np.random.default_rng([seed, 21])
    W, H = view.W, view.H
    x0, y0, x1, y1 = area if area is not None else (-40.0, -40.0, W + 40.0, H + 40.0)

    def out(uv):
        x, z = uv[:, 0] + face.x0, uv[:, 1] + face.z0
        bad = ~face.deep(x, z)
        for dx, dz in ((inset, 0.0), (-inset, 0.0), (0.0, inset), (0.0, -inset)):
            bad |= ~face.deep(x + dx, z + dz)
        if thin:
            bad |= ~face.chance(x, z, thin)
        p = face.flat(x, z)
        for k in keep_out:
            bad |= k(p) if callable(k) else np.hypot(x - k[0], z - k[1]) < k[2]
        px, _ = view.pixel(p)
        bad |= (px[:, 0] < x0) | (px[:, 0] > x1) | (px[:, 1] < y0) | (px[:, 1] > y1)
        for qx, qy, rx, ry in quiet:
            bad |= ((px[:, 0] - qx) / rx) ** 2 + ((px[:, 1] - qy) / ry) ** 2 < 1.0
        for f in in_front:
            bad |= f.hides(view.eye, p)
        return bad

    # ask for about as many as fit: the open area, measured on a coarse grid, at the densest a random scatter gets
    gu, gv = np.meshgrid(np.arange(0.0, face.size[0], 1.5), np.arange(0.0, face.size[1], 1.5), indexing="ij")
    room = float((~out(np.stack([gu.ravel(), gv.ravel()], 1))).sum()) * 1.5 * 1.5
    count = int(fill * room / spacing ** 2)
    if count < 1:
        return [], 0
    uv = swarm.scatter_points(rng, face.size, count, spacing, [out], tries=10)
    if not len(uv):
        return [], 0
    x, z = uv[:, 0] + face.x0, uv[:, 1] + face.z0
    pts = face.stand(x, z)
    head = swarm.facing_random(len(pts), rng, face.normal)
    obs = swarm.place(collection, variants, weights, pts, face.normal, head, rng, name, centre=1.0)
    return obs, len(pts)


def patches(face, share, seed, size=18.0, on=(), off=(), pull=0.12, ragged=0.14, within=None):
    """Where the bees of a comb gather, for crowd's keep_out: a test of world points on the face (Face.local takes
    them to the sheet's (x, z)) that is True between the patches. The patches are the highest ground of a smooth
    seeded noise (its hills about 2 * `size` units apart), raised by `pull` over cells in the states `on` (bees
    cluster on brood) and lowered by it over those in `off` (few stand on capped honey), and cover about the share
    `share` (0..1) of the full-depth comb, or of the part of it where within(x, z) is True (a function of the
    sheet's (x, z): the part the camera sees, visible). ragged: how far their edges fray, as a share of the noise's
    range. Refuses a face with no full-depth comb (within `within`)."""
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"patches: share {share} is outside 0..1")

    def ground(x, z):
        h = 0.7 * hive.vnoise(x, z, [seed, 1], size, 2) + 0.3 * hive.vnoise(x, z, [seed, 2], size * 0.4, 2)
        return h + pull * (face.holds(x, z, on).astype(np.float64) - face.holds(x, z, off))

    gu, gv = np.meshgrid(np.arange(0.0, face.size[0], 1.5), np.arange(0.0, face.size[1], 1.5), indexing="ij")
    x, z = gu.ravel() + face.x0, gv.ravel() + face.z0
    deep = face.deep(x, z)
    if within is not None:
        deep &= within(x, z)
    if not deep.any():
        raise ValueError("patches: no full-depth comb to gather on")
    level = float(np.quantile(ground(x[deep], z[deep]), 1.0 - share))

    def between(points):
        x, z = face.local(points)
        return ground(x, z) + ragged * (hive.vnoise(x, z, [seed, 3], 1.7, 1) - 0.5) < level

    return between
