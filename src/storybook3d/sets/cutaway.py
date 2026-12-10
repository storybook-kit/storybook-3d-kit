"""Staging a hive cut-away for one level camera (frame.Level): which comb the camera sees, the house bees on it, and
the trunk the cut leaves standing at the edge of the picture, with the entrance and its guards.

    face = hive.Face(sheet)                                          # after the view layer is updated
    hive.thin_sheet(sheet, seen_cells(view, face, in_front=[nearer]))
    obs, n = crowd(collection, view, face, variants, weights, seed=40, spacing=2.25, name="far.0", in_front=[nearer])
    bark, entrance, on_bark = bark_sliver(collection, view, cut, top, left_px, right_px, hole_px, arch_px)
    guards(collection, entrance, on_bark, [(px, py, heading), ...])

A comb face is a hive.Face: it rasters the cells (which is under a point, how deep, what it holds) and hides what
hangs behind it. Positions on a comb are in the sheet's own (x, z) units; on the picture, in pixels of the view's
canvas; a keep-out test (crowd's keep_out: patches, swarm.court_clear) takes world points. Everything random comes
from the seeds given.
"""
import math

import numpy as np

from .. import core as kit
from ..cast import bee, swarm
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


# ------------------------------------------------------------------------------------------------- the trunk at the cut


def mat_bark(name="bark", unit=1.0):
    """The bark of an old apple tree: grey-brown plates, taller than wide, with dark furrows between them, rough and
    matt. Reads the mesh's 'cut' (0 bark .. 1 wood laid bare: the cut edge of the trunk and the inside of the
    entrance), which is smooth warm wood. unit: the size of the pattern (see bark_sliver)."""
    m, N = kit.material(name)
    size = N.new("ShaderNodeMapping", inputs={"Scale": (1.0 / unit, 1.0 / unit, 1.0 / unit)})
    N.set(size, "Vector", N.new("ShaderNodeTexCoord").outputs["Object"])
    co = size.outputs[0]
    tall = N.new("ShaderNodeMapping", inputs={"Scale": (1.0, 1.0, 0.2)})
    N.set(tall, "Vector", co)
    plates = N.new("ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE",
                   inputs={"Vector": tall.outputs[0], "Scale": 0.21, "Randomness": 0.9})
    plate = N.smooth(plates.outputs["Distance"], 0.0, 0.07)                 # 0 in a furrow .. 1 on a plate
    grain = N.noise(0.6, 5.0, 0.62, vector=tall.outputs[0])
    broad = N.noise(0.05, 2.0, 0.5, vector=co)
    tone = N.math("ADD", N.math("MULTIPLY", grain, 0.6), N.math("MULTIPLY", broad, 0.4))
    bark = N.ramp(tone, [(0.3, kit.lin("#4a3a2e")), (0.55, kit.lin("#7d6855")), (0.8, kit.lin("#a8947f"))])
    bark = N.mix(N.math("ADD", 0.45, N.math("MULTIPLY", plate, 0.55)), kit.lin("#2a1d14"), bark)
    wood = N.mix(grain, kit.lin("#40260f"), kit.lin("#7a4c22"))
    cut = N.attr("cut")
    shader = N.principled(**{"Base Color": N.mix(cut, bark, wood), "Roughness": 0.84, "Specular IOR Level": 0.25})
    relief = N.math("ADD", plate, N.math("MULTIPLY", grain, 0.4))
    N.set(shader, "Normal", N.bump(relief, N.math("SUBTRACT", 0.8, N.math("MULTIPLY", cut, 0.65)), 0.8 * unit))
    N.output(shader)
    return m


def bark_sliver(collection, view, cut, top, left_px, right_px, hole_px, arch_px, bulge=26.0, hole=6.8,
                into=(0.7, 0.7, -0.1), lean=(45.0, 28.0), seed=5, cell=1.0, unit=1.0, name="bark"):
    """The part of the trunk a cut-away leaves standing at the far left of the picture: a round shoulder of bark in
    front of the cut, with the hive's entrance through it, a knot-hole with a lip of healed bark. Its left edge is
    the trunk's outline against the sky; its right edge is where the cut-away begins, a jamb of bare wood that
    arches over to the left near the top of the picture (the hollow's wood above it holds the words).

    view: the level camera (frame.Level, looking along +Y); cut: the y of the hollow's cut plane; top: the height of
    the hollow's ceiling. left_px, right_px: the canvas columns of its two edges; bulge: how far it stands out in
    front of the cut, in units; hole_px: where the entrance is on the canvas; hole: its radius (a round porch goes
    straight in from the bark); into: the direction of the tunnel that leaves the porch's far end (it comes out
    through the jamb, toward the hollow); arch_px: the canvas rows where the jamb starts to arch and where it leaves
    the canvas; lean = (units below the ceiling where the trunk starts to widen, units it widens by); cell: the
    meshing step; unit: the size of the bark's own detail (furrows, the lip, the pattern): 1 as drawn for a trunk at
    7 pixels per unit, less when the trunk is nearer, so that it keeps its size on the canvas.

    The object and its material (mat_bark) are named `name`. Returns (the object, the entrance as a dictionary like
    hive.Hollow.entrance for the tunnel's inner end, with 'mouth', 'normal' and 'hole' for the porch as well,
    on_bark) where on_bark(px, py) gives the point of the bark's shoulder under a canvas pixel and its outward
    normal there."""
    depth = cut - view.eye[1]
    column, rows = view.column, view.row
    x_left, x_jamb = column(left_px, depth), column(right_px, depth - 0.95 * bulge)
    w = (x_jamb - x_left) / 1.25                                            # the jamb cuts the shoulder past its crest
    z_a, z_b = rows(arch_px[0], depth - bulge), rows(arch_px[1], depth)
    over = x_jamb - column(0.0, depth) + 14.0 * unit                        # the arch ends beyond the canvas edge
    into = kit.unit(into)

    def shoulder(p):
        """The smooth shoulder alone: negative inside."""
        xc = x_left - lean[1] * kit.smoothstep(top - lean[0], top, p[:, 2]) + w
        return (np.hypot((p[:, 0] - xc) / w, (p[:, 1] - cut) / bulge) - 1.0) * min(w, bulge)

    def under(px, py):
        """The point of the smooth shoulder under a canvas pixel, and its outward normal there."""
        d = np.linspace(depth - bulge - 4.0 * unit, depth, 600)
        pts = np.array([view.point(px, py, v) for v in d])
        at = pts[int(np.argmax(shoulder(pts) < 0.0))]
        e = np.eye(3) * 0.05 * unit
        grad = np.array([float(shoulder((at + e[i])[None])[0] - shoulder((at - e[i])[None])[0]) for i in range(3)])
        return at, kit.unit(grad)

    mouth, normal = under(*hole_px)
    porch = 1.3 * hole                                                      # how deep the round porch goes, straight in
    elbow = mouth - normal * porch                                          # where the tunnel leaves it for the hollow
    bore = 0.85 * hole

    def tunnel(p):
        """Negative inside the entrance: the porch, and the tunnel that slants away from its far end."""
        q = p - mouth
        h = q @ normal
        radial = np.linalg.norm(q - h[:, None] * normal, axis=1)
        qe = p - elbow
        along = qe @ into
        pipe = np.maximum(np.linalg.norm(qe - along[:, None] * into, axis=1) - bore, -along - 0.5 * hole)
        return kit.smin(np.maximum(radial - hole, -h - porch), pipe, 1.0 * unit), radial, h

    def field(p):
        p = p.astype(np.float64)
        x, z = p[:, 0], p[:, 2]
        xs, zs = x / unit, z / unit                                                      # the pattern, in its own units
        furrow = np.abs(2.0 * hive.vnoise(xs * 5.0, zs, [seed, 1], 30.0, 3) - 1.0)      # 0 along the furrows
        d = shoulder(p) + unit * (0.9 * (1.0 - kit.smoothstep(0.0, 0.2, furrow))
                                  - 1.4 * (hive.vnoise(xs * 2.2, zs, [seed, 2], 42.0, 2) - 0.5))
        hollow, radial, h = tunnel(p)
        d = kit.smin(d, np.hypot(radial - (hole + 1.3 * unit), h + 0.3 * unit) - 1.6 * unit, 1.4 * unit)   # the lip
        d = kit.smax(d, -hollow, 0.6 * unit)
        u = np.clip((z - z_a) / (z_b - z_a), 0.0, 1.0)
        d = kit.smax(d, x - (x_jamb - over * (1.0 - np.sqrt(1.0 - u * u))), 0.8 * unit)
        return kit.smax(d, p[:, 1] - (cut - 0.25 * unit), 0.3 * unit).astype(np.float32)

    low = rows(view.H + 40.0, depth - bulge)
    geo = kit.surface_nets(field, [x_left - lean[1] - 3.0 * unit, cut - bulge - 4.0 * unit, low],
                           [x_jamb + 2.0 * unit, cut + 1.0 * unit, z_b + 2.0 * unit], cell)
    v = geo.verts
    inside = tunnel(v)[0] < 0.45 * unit
    u = np.clip((v[:, 2] - z_a) / (z_b - z_a), 0.0, 1.0)
    jamb = v[:, 0] > x_jamb - over * (1.0 - np.sqrt(1.0 - u * u)) - 0.45 * unit
    geo.with_attr("cut", np.where(jamb, 1.0, np.where(inside, 0.8, 0.0)))
    ob = geo.to_object(name, collection, material=mat_bark(name, unit=unit))
    # the tunnel comes out into the open through the jamb, or else through the cut plane
    length = float(min((cut - elbow[1]) / max(into[1], 1e-6), (x_jamb - elbow[0]) / max(into[0], 1e-6)))
    entrance = dict(position=elbow + into * length, out=-into, side=normal, radius=bore, wall=length + porch,
                    mouth=mouth, normal=normal, hole=hole)
    return ob, entrance, under


def guards(collection, entrance, on_bark, spots, seed=60, name="guard"):
    """Guard bees at an entrance from bark_sliver: one in its porch looking out ('<name>.0'), and one on the bark
    for each of `spots`, (px, py, heading): a canvas pixel (on_bark finds the bark under it) and a world direction
    laid on the bark ('<name>.1', ...). Crowd detail (lod 2) without fuzz: they are a few dozen pixels long.
    Returns their roots."""
    out = entrance["normal"]
    up = kit.unit(np.array([0.0, 0.0, 1.0]) - out * out[2])
    floor = entrance["mouth"] - out * (0.3 * entrance["hole"]) - up * (entrance["hole"] - 0.2)
    made = [bee.make_bee(collection, "worker", bee.pose("guard", head_nod=-4.0), None, seed=seed, lod=2,
                         location=floor, normal=up, heading=out, name=f"{name}.0")]
    for i, (px, py, heading) in enumerate(spots):
        at, normal = on_bark(px, py)
        made.append(bee.make_bee(collection, "worker", "guard", None, seed=seed + 1 + i, lod=2,
                                 location=at + normal * 0.5, normal=normal, heading=heading, name=f"{name}.{i + 1}"))
    for root in made:
        bee.drop_fuzz(root)
    return made
