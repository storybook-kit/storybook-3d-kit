"""HONEY-02 · The hive in the apple tree: the hero interior spread of *Clover and the Honey Dance*, 3D edition.

    tools/q .venv/bin/storybook3d render books/honey/honey_02.py --out <file.png>

Early morning inside the old apple tree, as a cut-away. At the far left a sliver of dawn sky, then the bark the
cut-away leaves standing, with the small round entrance in it, its guards, and the first light going in; then the
hollow opens out across both pages into warm, dim amber, hung with upright sheets of wax comb crowded with house
bees, about two thousand of them in view. On the left page Clover hovers near the front, looking to the right with
wide-eyed wonder, the curled tip of her left antenna against pale capped honey. On the right page the Queen stands
on the nearest comb laying an egg, the end of her long abdomen lowered into a cell: twice a worker's length, inside
a loose ring of nine attendants who face her across a strip of clear comb with level heads, reach for her with
their antennae and feed her; round the ring the comb is left clear, and its cells hold eggs, white larvae, capped
brood, pollen in many colours and honey. The top band of both pages is the calm dark cut wood above the hollow: the
words go there.

Staging: one level camera whose eye is at the height of the hollow's ceiling, so that every sheet hangs from the
same line of the picture (a lens shift puts that line just under the words band, and the vanishing point on the
left page), and combs that step back from it:
  the Queen's comb (hive.comb_sheet), nearest, on the right page, with Clover in its plane on the left page: the
  plane of focus. Its free edge is cut at full depth and seen a little from the left, so its thickness shows;
  the middle comb, a third of that scale, behind Clover; then two far combs, each smaller, softer and darker, which
  show beside and below the one in front (hive.hollow; its sheets hang much further apart than real combs do);
  at the far left, in front of the hollow's cut, the bark with the entrance (bark_sliver).
What hangs in front throws a soft shadow on the combs behind (a lamp beside the camera, for those combs alone).
The crowd is instanced (swarm.sources / swarm.place) only where the camera sees it: on full-depth comb, inside the
canvas, not behind a nearer sheet, and not in or near the court; and of the far sheets' wax only the seen part is
kept (thin_out). Positions are given in canvas pixels (3200 x 1600) and pixels per unit. --set name=value overrides
any number read through `g(...)` below; heroes=0 or crowd=0 leaves them out, and only=court or only=bark builds
that part alone, for a quick look.
"""
import math

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d.cast import bee, swarm
from storybook3d.sets import hive

SIZE = (3200, 1600)
SAMPLES = 40
ADAPTIVE_THRESHOLD = 0.02
WORDS = "top"
SPREAD = True
_key = {}
STATS = {}     # what the last build placed (the camera, the comb faces, the crowd counts): for layout checks


# ------------------------------------------------------------------------------------------------- the camera


class View:
    """The shot's camera as plain numbers: level, looking along +Y, with its vanishing point on a chosen pixel of the
    canvas (`centre`, `horizon`: a lens shift, so uprights stay upright and every plane that faces the camera is
    drawn without distortion). Pixels are canvas pixels (y down); depth is distance along +Y from the eye."""

    def __init__(self, eye, lens=50.0, horizon=572.0, size=SIZE, sensor=36.0, centre=None):
        self.eye = np.asarray(eye, np.float64)
        self.lens, self.sensor, self.horizon = lens, sensor, horizon
        self.W, self.H = size
        self.cx = self.W / 2 if centre is None else centre
        self.k = (self.W / 2) / (sensor / 2 / lens)        # pixels per unit at depth 1

    def scale(self, depth):
        """Pixels per unit at a depth."""
        return self.k / depth

    def depth(self, pixels_per_unit):
        return self.k / pixels_per_unit

    def pixel(self, points):
        """Canvas pixels (N, 2) and depths (N) of world points."""
        p = np.asarray(points, np.float64).reshape(-1, 3) - self.eye
        z = p[:, 1]
        return np.stack([self.cx + p[:, 0] / z * self.k, self.horizon - p[:, 2] / z * self.k], -1), z

    def column(self, px, depth):
        """The world x that lands on a canvas column at a depth."""
        return self.eye[0] + (px - self.cx) / self.k * depth

    def row(self, py, depth):
        """The world z that lands on a canvas row at a depth."""
        return self.eye[2] + (self.horizon - py) / self.k * depth

    def point(self, px, py, depth):
        """The world point at `depth` that lands on pixel (px, py)."""
        return np.array([self.column(px, depth), self.eye[1] + depth, self.row(py, depth)])

    def camera(self, name="camera"):
        cam = kit.camera(name, tuple(self.eye), tuple(self.eye + [0.0, 100.0, 0.0]), lens=self.lens, sensor=self.sensor,
                         clip=(1.0, 5000.0))
        cam.data.shift_x, cam.data.shift_y = (self.W / 2 - self.cx) / self.W, (self.horizon - self.H / 2) / self.W
        return cam


# ------------------------------------------------------------------------------------------------- comb faces


class Face:
    """The viewer's face (-1) of a comb sheet as a raster over the sheet's own (x, z): which built cell lies under a
    point, whether the comb there has its full depth, and what the cell holds. Also the face's plane in the world."""

    def __init__(self, sheet, seed=0, full=0.86, step=hive.CELL / 3):
        self.sheet, self.step = sheet, step
        self.x0, self.z0 = float(sheet.x.min()) - 3 * hive.CELL, float(sheet.z.min()) - 3 * hive.CELL
        self.size = (float(sheet.x.max()) + 3 * hive.CELL - self.x0, float(sheet.z.max()) + 3 * hive.CELL - self.z0)
        n = len(sheet.x)
        i = np.rint((sheet.x - self.x0) / step).astype(np.int64)
        j = np.rint((sheet.z - self.z0) / step).astype(np.int64)
        self.cell = np.full((int(self.size[0] / step) + 3, int(self.size[1] / step) + 3), -1, np.int64)
        for di, dj in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)):
            self.cell[i + di, j + dj] = np.arange(n)          # cell centres are more than one step apart: no clashes
        self.rim = float(sheet.top.max())
        self.full = sheet.top >= full * self.rim
        self.dice = np.random.default_rng([int(seed), 77]).random(n)      # one fixed number per cell, for thinning
        self.M = np.array(sheet.root.matrix_world, np.float64)
        self.Mi = np.linalg.inv(self.M)
        self.normal = -self.M[:3, 1]

    def index(self, x, z):
        i = np.rint((np.asarray(x) - self.x0) / self.step).astype(np.int64)
        j = np.rint((np.asarray(z) - self.z0) / self.step).astype(np.int64)
        ok = (i >= 0) & (j >= 0) & (i < self.cell.shape[0]) & (j < self.cell.shape[1])
        return np.where(ok, self.cell[np.where(ok, i, 0), np.where(ok, j, 0)], -1)

    def built(self, x, z):
        return self.index(x, z) >= 0

    def deep(self, x, z):
        k = self.index(x, z)
        return (k >= 0) & self.full[np.maximum(k, 0)]

    def chance(self, x, z, thin):
        """True where a bee may stand when the crowd is thinned: thin = {state name: share of those cells kept}."""
        k = np.maximum(self.index(x, z), 0)
        keep = np.ones(len(k))
        for s, v in thin.items():
            keep = np.where(self.sheet.state[k] == hive.S[s], v, keep)
        return self.dice[k] < keep

    def holds(self, x, z, names):
        """True where the cell under a point is in one of the named states."""
        k = self.index(x, z)
        return (k >= 0) & np.isin(self.sheet.state[np.maximum(k, 0)], [hive.S[n] for n in names])

    def flat(self, x, z):
        """World points on the face's plane of rims (the bow of the sheet left out): for culling."""
        x, z = np.asarray(x, np.float64), np.asarray(z, np.float64)
        return kit.apply(self.M, np.stack([x, np.full(x.shape, -self.rim), z], -1))

    def stand(self, x, z):
        """World points on the rims themselves, where a bee's feet go."""
        return np.array([self.sheet.point(float(a), float(b), -1, 0.0) for a, b in zip(x, z)]).reshape(-1, 3)

    def hides(self, eye, points):
        """Which world points cannot be seen from `eye` (the camera, a lamp) because this sheet hangs in front."""
        eye = np.asarray(eye, np.float64)
        p0 = kit.apply(self.M, np.array([0.0, -self.rim, 0.0]))
        d = np.asarray(points, np.float64) - eye
        t = ((p0 - eye) @ self.normal) / np.minimum(d @ self.normal, -1e-9)
        hit = kit.apply(self.Mi, eye + d * t[:, None])
        return (t > 0) & (t < 0.999) & self.built(hit[:, 0], hit[:, 2])


class Silhouette:
    """What a small thing hides, taken as flat in a plane that faces the camera: a raster of the points of its skin
    (world points; the plane is at their mean depth)."""

    def __init__(self, points, cell=0.5):
        p = np.asarray(points, np.float64)
        self.y, self.cell = float(p[:, 1].mean()), cell
        self.x0, self.z0 = float(p[:, 0].min()) - 2 * cell, float(p[:, 2].min()) - 2 * cell
        mask = np.zeros((int(np.ptp(p[:, 0]) / cell) + 6, int(np.ptp(p[:, 2]) / cell) + 6), bool)
        mask[((p[:, 0] - self.x0) / cell).astype(np.int64), ((p[:, 2] - self.z0) / cell).astype(np.int64)] = True
        grown = mask.copy()                                               # close the gaps between the points
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            grown |= np.roll(np.roll(mask, di, 0), dj, 1)
        self.mask = grown

    def hides(self, eye, points):
        eye = np.asarray(eye, np.float64)
        d = np.asarray(points, np.float64) - eye
        t = (self.y - eye[1]) / np.maximum(d[:, 1], 1e-9)
        hit = eye + d * t[:, None]
        i = np.floor((hit[:, 0] - self.x0) / self.cell).astype(np.int64)
        j = np.floor((hit[:, 2] - self.z0) / self.cell).astype(np.int64)
        ok = (t > 0) & (t < 0.999) & (i >= 0) & (j >= 0) & (i < self.mask.shape[0]) & (j < self.mask.shape[1])
        return ok & self.mask[np.where(ok, i, 0), np.where(ok, j, 0)]


def shadow_share(points, lamp, radius, things, samples=24):
    """For world points, the share (0..1) of a round lamp (centre `lamp`, radius in units, facing the combs) that
    the `things` (each with hides(eye, points)) keep from them: 0 in the light, 1 in full shadow, between the two
    in the soft edge. The lamp is not in the scene: its shadows are painted on (see paint_dark)."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    share = np.zeros(len(points))
    for i in range(samples):                                              # an even spiral of points over the lamp's disc
        r, a = radius * math.sqrt((i + 0.5) / samples), i * 2.399963
        at = np.asarray(lamp, np.float64) + [r * math.cos(a), 0.0, r * math.sin(a)]
        hidden = np.zeros(len(points), bool)
        for thing in things:
            hidden |= thing.hides(at, points)
        share += hidden
    return share / samples


def crowd(collection, view, face, variants, weights, seed, spacing, name, in_front=(), keep_out=(), thin=None,
          quiet=(), inset=0.8, fill=0.66, canvas=(-30.0, 500.0, 30.0, 40.0)):
    """House bees on the part of a comb face the camera can see: on full-depth comb, inside the canvas (canvas =
    margins left, top, right, bottom in pixels: bees are placed that far past the left, right and bottom edges and
    no higher than the top value), not behind any of the faces `in_front`, outside the keep-out regions of the sheet
    (circles (x, z, radius), or functions of (x, z) arrays returning a mask). thin: {state name: share} keeps the
    bees off the rest of the cells in those states
    (few bees stand on capped honey). quiet: ellipses of the canvas (px, py, rx, ry) behind which nobody stands.
    inset: how far from the edge of the full-depth comb a bee's middle keeps, so nobody hangs over a free edge.
    fill: how full the open comb is packed, as a share of one bee per spacing squared (0.66 is as dense as a random
    scatter gets in one pass; more keeps trying, which fills narrow strips). They
    face every way: each is about her own work. Returns (instancers, number of bees)."""
    rng = np.random.default_rng([seed, 21])
    W, H = view.W, view.H

    def out(uv):
        x, z = uv[:, 0] + face.x0, uv[:, 1] + face.z0
        bad = ~face.deep(x, z)
        for dx, dz in ((inset, 0.0), (-inset, 0.0), (0.0, inset), (0.0, -inset)):
            bad |= ~face.deep(x + dx, z + dz)
        if thin:
            bad |= ~face.chance(x, z, thin)
        for k in keep_out:
            bad |= k(x, z) if callable(k) else np.hypot(x - k[0], z - k[1]) < k[2]
        p = face.flat(x, z)
        px, _ = view.pixel(p)
        bad |= (px[:, 0] < canvas[0]) | (px[:, 0] > W + canvas[2]) | (px[:, 1] < canvas[1]) | (px[:, 1] > H + canvas[3])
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
    """Where the bees of a comb gather, for crowd's keep_out: a function of the sheet's (x, z) that is True between
    the patches. The patches are the highest ground of a smooth noise (its hills about 2 * `size` units apart),
    raised by `pull` over cells in the states `on` (bees cluster on brood) and lowered by it over those in `off`
    (few stand on capped honey), and cover about the share `share` of the full-depth comb, or of the part of it
    where within(x, z) is True (the part the camera sees). ragged: how far their edges fray, as a share of the
    noise's range."""
    def ground(x, z):
        h = 0.7 * hive.vnoise(x, z, [seed, 1], size, 2) + 0.3 * hive.vnoise(x, z, [seed, 2], size * 0.4, 2)
        return h + pull * (face.holds(x, z, on).astype(np.float64) - face.holds(x, z, off))

    gu, gv = np.meshgrid(np.arange(0.0, face.size[0], 1.5), np.arange(0.0, face.size[1], 1.5), indexing="ij")
    x, z = gu.ravel() + face.x0, gv.ravel() + face.z0
    deep = face.deep(x, z)
    if within is not None:
        deep &= within(x, z)
    level = float(np.quantile(ground(x[deep], z[deep]), 1.0 - share))
    return lambda x, z: ground(x, z) + ragged * (hive.vnoise(x, z, [seed, 3], 1.7, 1) - 0.5) < level


def seen_cells(view, face, in_front, reach=4.0, margin=60.0):
    """A mask over the cells of a comb sheet: True where the camera can see the cell or the comb within `reach`
    units of it: inside the canvas (and `margin` pixels round it), not behind one of the faces `in_front`."""
    x, z = face.sheet.x, face.sheet.z
    seen = np.zeros(len(x), bool)
    for a in [None] + list(np.radians(np.arange(6) * 60.0)):
        dx, dz = (0.0, 0.0) if a is None else (reach * math.cos(a), reach * math.sin(a))
        p = face.flat(x + dx, z + dz)
        px, _ = view.pixel(p)
        on = (px[:, 0] > -margin) & (px[:, 0] < view.W + margin) & (px[:, 1] > -margin) & (px[:, 1] < view.H + margin)
        for f in in_front:
            on &= ~f.hides(view.eye, p)
        seen |= on
    return seen


def thinned(verts, quads, tris, attrs, cells, keep):
    """The wax of a kit comb sheet without what is never seen. The kit's mesh holds, for each of `cells` cells, a
    block of vertices for the face toward the viewer, then the same again for the far face, and strips that close
    the sheet's edges between the two. Kept: the viewer's face of the cells in the mask `keep`, and their edge
    strips. Returns (verts, quads, tris, attrs) with the unused vertices left out."""
    half = len(verts) // 2
    per = half // cells

    def wanted(faces):
        front = faces < half
        return front.any(1) & keep[(faces % half) // per].all(1)

    quads, tris = quads[wanted(quads)], tris[wanted(tris)]
    used = np.zeros(len(verts), bool)
    used[quads.ravel()] = True
    used[tris.ravel()] = True
    new = np.cumsum(used) - 1
    return verts[used], new[quads], new[tris], {k: np.asarray(v)[used] for k, v in attrs.items()}


def thin_out(collection, sheet, keep):
    """Replace a far comb sheet's wax by the part of it the camera can see (see thinned): the kit builds both
    faces of every cell, and here most of a sheet hangs behind the one in front of it."""
    old = sheet.comb
    me = old.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    total = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", total)
    corner = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", corner)
    nq = int((total == 4).sum())                                            # the kit's meshes list their quads first
    attrs = {}
    for name in ("age", "deep", "rnd"):
        attrs[name] = np.empty(len(me.vertices), np.float32)
        me.attributes[name].data.foreach_get("value", attrs[name])
    geo = kit.Geo(*thinned(co.reshape(-1, 3), corner[:nq * 4].reshape(-1, 4), corner[nq * 4:].reshape(-1, 3), attrs,
                           len(sheet.x), keep))
    name, material = old.name, me.materials[0]
    bpy.data.objects.remove(old)
    bpy.data.meshes.remove(me)
    sheet.comb = geo.to_object(name, collection, sheet.root, material)
    return sheet.comb


# ------------------------------------------------------------------------------------------------- what the cells hold


def stores_map(xc, width, length, seed, capped, brood):
    """A far sheet: pale capped honey under the ceiling (`capped` units deep: calm behind Clover's antennae), open
    honey and nectar, pollen arched over a brood nest (brood = centre z and radii as fractions of the length and
    width)."""
    cz, rx, rz = brood[0] * length, brood[1] * width, brood[2] * length
    nest = lambda k: hive.ellipse(xc, cz, rx * k, rz * k)
    return hive.state_map([
        (hive.band(-1e6, 1e6), {"honey": 0.8, "nectar": 0.2}),
        (hive.band(-capped, 1e6), {"capped_honey": 0.95, "honey": 0.05}, 2.4),
        (hive.band(-1e6, cz - rz * 0.3), {"empty": 0.5, "nectar": 0.3, "pollen": 0.2}),
        (hive.arch(xc, cz, rx, rz, 15.0), {"nectar": 0.75, "honey": 0.15, "empty": 0.1}),
        (hive.arch(xc, cz, rx, rz, 7.0), {"pollen": 0.92, "empty": 0.08}),
        (nest(1.0), {"egg": 0.6, "larva": 0.2, "empty": 0.2}),
        (nest(0.8), {"larva": 0.92, "empty": 0.08}),
        (nest(0.5), {"capped_brood": 0.94, "larva": 0.06}),
    ], default="empty", seed=seed)


def court_map(tail, mid, seed):
    """The Queen's comb, in its own (x, z) with her thorax over (0, zq): she is laying across the middle of the brood
    nest, so the cell under her tail is empty, the cells round it hold new eggs, then young larvae, then capped
    brood; a strip of capped honey under the ceiling and stores (pollen, honey, nectar) toward the free edge."""
    return hive.state_map([
        (hive.band(-1e6, 1e6), {"capped_brood": 0.8, "larva": 0.15, "empty": 0.05}),
        (hive.box(-1e6, mid[0] - 15.5, -1e6, 1e6), {"pollen": 0.55, "honey": 0.3, "nectar": 0.15}, 1.2),
        (hive.band(-5.2, 1e6), {"capped_honey": 0.9, "honey": 0.1}, 0.8),
        (hive.ellipse(mid[0], mid[1], 15.0, 11.5), {"larva": 0.78, "egg": 0.14, "empty": 0.08}, 1.0),
        (hive.ellipse(tail[0], tail[1], 7.0, 6.0), {"egg": 0.72, "empty": 0.28}, 0.8),
        (hive.ellipse(tail[0], tail[1], 1.7, 1.7), "empty", 0.0),
    ], default="empty", seed=seed)


def wax_join(sheet, x0, x1, top, seed, collection=None):
    """Where a comb seen close meets the wood: a band of wax along its top edge, flush with the ceiling above (at
    `top` units over the sheet's top row) and uneven below, where it runs down over the first cells in lumps. In
    place of the kit's even bead, which reads as a pipe at this size. x0, x1: its ends in the sheet's own x."""
    x = np.linspace(x0, x1, int((x1 - x0) / 0.45) + 2)
    lumps = (0.55 * hive.vnoise(x, 0.0 * x, [seed, 1], 6.5, 2) + 0.3 * hive.vnoise(x, 0.0 * x, [seed, 2], 2.3, 2)
             + 0.15 * hive.vnoise(x, 0.0 * x, [seed, 3], 0.9, 1))
    half = 0.75 + 1.9 * np.clip((lumps - 0.3) / 0.4, 0.0, 1.0) ** 1.5                   # its half height
    half = half * (0.4 + 0.6 * kit.smoothstep(0.0, 5.0, np.minimum(x - x0, x1 - x)))    # it thins out toward its ends
    deep = sheet.top.max() * (1.05 + 0.1 * hive.vnoise(x, 0.0 * x, [seed, 4], 3.0, 2)) + 0.3
    geo = kit.tube(np.stack([x, 0.0 * x, top - half], 1), np.stack([deep, half], 1), sides=16, ref=(0.0, 1.0, 0.0))
    geo.with_attr("age", 0.5 + 0.4 * hive.vnoise(geo.verts[:, 0], geo.verts[:, 2], [seed, 5], 5.0))
    geo.with_attr("deep", 0.0).with_attr("rnd", 0.5)
    return geo.to_object(f"{sheet.name}.join", collection, sheet.root, sheet.comb.data.materials[0])


# ------------------------------------------------------------------------------------------------- the Queen


def lengthen(root, along):
    """Stretch a built bee along her own axis, head to tail, about her thorax; her feet stay on the surface. The
    Queen's design is a long abdomen on a body a little larger than a worker's, and beside her court on a comb seen
    from in front it is her length that has to read. Returns the matrix that maps her own frame to the world now."""
    M = bee.rig(root)["matrix"] @ np.diag([1.0, along, 1.0, 1.0])
    root.matrix_world = kit.to_matrix(M)
    return M


def body_at(root, M, part="thorax", local=(0.0, 0.0, 0.0)):
    """bee.body_point for a bee whose root has since been given the matrix M (see lengthen)."""
    return kit.apply(M @ np.linalg.inv(bee.rig(root)["matrix"]), bee.body_point(root, part, local))


def bent(points, A, ry, start, angle):
    """Points of a bee, in her own frame, with the end of her abdomen curved down toward her belly: from `start`
    units along the abdomen's axis (A is its frame: y toward the tail, z toward her back; ry its half length) the
    axis follows an even arc that has turned by `angle` degrees at the tip. What lies before `start` stays."""
    P = np.asarray(points, np.float64).reshape(-1, 3)
    q = (P - A[:3, 3]) @ A[:3, :3]
    k = math.radians(angle) / (ry - start)
    phi = k * np.clip(q[:, 1] - start, 0.0, None)
    y = start + np.sin(phi) / k + q[:, 2] * np.sin(phi)
    z = -(1.0 - np.cos(phi)) / k + q[:, 2] * np.cos(phi)
    q = np.stack([q[:, 0], np.where(phi > 0.0, y, q[:, 1]), np.where(phi > 0.0, z, q[:, 2])], 1)
    return q @ A[:3, :3].T + A[:3, 3]


def bend_tail(root, start, angle):
    """Curve the end of a built bee's abdomen down (see bent; start is a share of the abdomen's half length, from
    its middle): her skin and the fuzz on it. The kit's abdomen is one stiff piece; a queen laying lowers the end
    of hers into the cell while the rest of it lies over the comb."""
    body = bee.rig(root)["body"]
    A, ry = body.A, float(body.abd_r[1])
    skin = bpy.data.objects[f"{root.name}.body"].data
    co = np.empty(len(skin.vertices) * 3, np.float32)
    skin.vertices.foreach_get("co", co)
    skin.vertices.foreach_set("co", bent(co, A, ry, start * ry, angle).astype(np.float32).ravel())
    skin.update()
    fuzz = bpy.data.objects.get(f"{root.name}.fuzz")
    if fuzz is not None:
        points = fuzz.data.attributes["position"].data
        co = np.empty(len(points) * 3, np.float32)
        points.foreach_get("vector", co)
        points.foreach_set("vector", bent(co, A, ry, start * ry, angle).astype(np.float32).ravel())


def tail_offset(pose, normal, heading, scale=1.0, along=1.0, start=0.1, angle=0.0):
    """Where a laying Queen's abdomen ends, relative to the point of the comb under her thorax (world axes): the tip,
    and the middle of the part that goes down into the cell (a little short of the tip). Measured on a crowd-detail
    stand-in, which is removed again. along, start, angle: as for lengthen and bend_tail."""
    probe = bee.make_bee(bpy.context.scene.collection, "queen", pose, None, lod=2, location=(0.0, 0.0, 0.0),
                         normal=normal, heading=heading, scale=scale, name="queen.probe")
    info = bee.rig(probe)
    A, ry = info["body"].A, float(info["body"].abd_r[1])
    ends = kit.apply(A, np.array([[0.0, ry, 0.0], [0.0, ry - 0.7, 0.0]]))
    if angle:
        ends = bent(ends, A, ry, start * ry, angle)
    tip, sunk = kit.apply(info["matrix"] @ np.diag([1.0, along, 1.0, 1.0]), ends)
    obs = parts(probe)
    used = [o.data for o in obs if o.data is not None] + [m for m in bpy.data.materials if m.name.startswith("queen.probe.")]
    bpy.data.batch_remove(obs + used)
    return tip, sunk


def retinue(collection, queen, M, sides=((0.04, 0.37, 0.69, 1.0), (0.16, 0.56, 0.93)), gap=4.2, margin=4.0, seed=3,
            scale=0.95, name="attendant", **bee_args):
    """The Queen's court, placed so that it reads from across the page: workers in a loose ring round her on the
    same comb, every one facing her with her head level, a clear strip of comb between their faces and her flank
    (`gap` units from her outline to the point under each one's thorax) that their antennae reach across; two more
    at her head, the first mouth to mouth with her passing food, a drop of it between them, the second a step back
    waiting her turn. The comb behind her tail is left open, so the cell she is laying into shows.

    M: her root's matrix (lengthen). sides: for her left and her right, where along that flank each worker stands
    (0 beside her head .. 1 beside her tail). Returns (roots, clear): clear(world points on the comb) is True
    where a house bee standing there would come within `margin` units of the court."""
    rng = np.random.default_rng([seed, 31])
    info = bee.rig(queen)
    loc, nrm, s = info["location"], info["normal"], info["scale"]
    back = kit.unit(M[:3, 1] - nrm * (M[:3, 1] @ nrm))
    left = np.cross(back, nrm)
    ry = float(info["body"].abd_r[1])
    head_y = float((body_at(queen, M, "head", (0.0, -bee.HEAD_R[1], 0.0)) - loc) @ back)
    tail_y = float((body_at(queen, M, "abdomen", (0.0, ry, 0.0)) - loc) @ back)
    mid, half, wide = 0.5 * (head_y + tail_y), 0.5 * (tail_y - head_y), 1.0 * s
    high = nrm * (info["ground"] * s * 0.95)                              # the height of her flank over the comb
    mouth = kit.apply(M @ np.linalg.inv(info["matrix"]), bee.mouth_point(queen))

    def outline(t):
        """A point of her outline (an ellipse round her axis) and the unit normal to it there, in (left, back)."""
        e = np.stack([wide * np.sin(t), mid - half * np.cos(t)], -1)
        n = np.stack([np.sin(t) / wide, -np.cos(t) / half], -1)
        return e, n / np.linalg.norm(n, axis=-1, keepdims=True)

    ts = np.radians(np.linspace(46.0, 150.0, 400))                        # the flank, short of the open comb behind her
    e, n = outline(ts)
    run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(e + n * gap, axis=0), axis=1))])
    roots, k = [], 0
    for sign, places in zip((1.0, -1.0), sides):
        for f in places:
            t = float(np.interp(f * run[-1], run, ts))
            touch = rng.random() < 0.7
            g = gap + (rng.uniform(-0.45, -0.2) if touch else rng.uniform(0.2, 0.7))
            (ex, ey), (nx, ny) = outline(t)
            p = loc + left * sign * (ex + nx * g) + back * (ey + ny * g)
            on_axis = float(np.clip(ey + ny * g, head_y + 0.9 * s, tail_y - 1.6 * s))
            ps = bee.pose("attend", head_nod=float(rng.uniform(-3.0, 2.0)), head_turn=float(rng.uniform(-6.0, 6.0)),
                          pitch=float(rng.uniform(2.0, 5.0)))
            if touch:
                ps["antenna_target"] = loc + back * (0.7 * on_axis + 0.3 * ey) + left * sign * (0.8 * ex) + high
            roots.append(bee.make_bee(collection, "worker", ps, ("neutral", "approving", "warm_smile")[k % 3],
                                      seed=seed * 50 + k, lod=1, location=p, normal=nrm, heading=loc + back * on_axis - p,
                                      scale=scale, name=f"{name}.{k}", **bee_args))
            k += 1
    flat = mouth - loc - nrm * ((mouth - loc) @ nrm)
    for j, (turn, away) in enumerate(((24.0, 0.5), (-50.0, 3.4))):       # the two at her head
        d = kit.unit(-back * math.cos(math.radians(turn)) + left * math.sin(math.radians(turn)))
        size = bee.design_for("worker", seed * 50 + 40 + j)["size"] * scale
        p = loc + flat + d * (2.3 * size + away)
        if j == 0:
            # she reaches up: the Queen stands taller
            ps = bee.pose("pass_nectar", pitch=10.0, head_nod=-8.0, tongue_target=mouth)
            expr = dict(smile=0.5, mouth_open=0.6, eye_open=0.8)
        else:
            ps = bee.pose("attend", antenna_target=mouth + d * 0.6, pitch=4.0, head_nod=-2.0)
            expr = "approving"
        r = bee.make_bee(collection, "worker", ps, expr, seed=seed * 50 + 40 + j, lod=1, location=p, normal=nrm,
                         heading=-d, scale=scale, name=f"{name}.feed.{j}", **bee_args)
        if j == 0:
            bee.nectar_drop(collection, mouth, r, radius=0.15, name=f"{name}.drop")
        roots.append(r)
    centres = np.array([bee.body_point(r, "thorax", (0.0, 1.0, 0.0)) for r in roots])
    room = 3.4 * scale + 3.1 + margin                                     # half an attendant, the margin, half a house bee

    def clear(points):
        """World points on the comb -> True where no house bee may stand: within `margin` units of the ring, of
        the Queen, or of the open comb behind her tail."""
        q = np.asarray(points, np.float64)
        near = np.linalg.norm(q[:, None, :] - centres[None, :, :], axis=2).min(1) < room
        along = np.clip((q - loc) @ back, head_y, tail_y + 3.0)
        return near | (np.linalg.norm(q - loc - along[:, None] * back, axis=1) < wide + 4.0 + margin)

    return roots, clear


def milky_wings(roots, alpha=0.22, name="court.wing"):
    """Give built bees the pale, slightly milky wing film of the crowd bees in place of the hero's clear membrane,
    which over a lit comb two hundred pixels away does not show at all."""
    film = bee.mat_wing_far(name, alpha)
    for root in roots:
        for ob in root.children_recursive:
            if ".wing." in ob.name and ob.type == "MESH":
                ob.data.materials[0] = film


def parts(root):
    return [root] + list(root.children_recursive)


def without(objects, ending):
    """Remove from the scene those of the objects whose name ends so (a crowd bee's hint of fuzz, the cell contents
    of a comb face nobody sees); returns the rest."""
    gone = [o for o in objects if o.name.endswith(ending)]
    rest = [o for o in objects if not o.name.endswith(ending)]
    for o in gone:
        bpy.data.objects.remove(o)
    return rest


def lamp(name, at, to, size, level, colour, spread=180.0, glossy=True):
    """A soft disc lamp at `at` aimed at `to` whose level (a fraction of a bright studio key, as in hive.LIGHT) is
    what arrives on its own axis whatever its spread: Cycles keeps a lamp's total power when the spread narrows, so
    a 27 degree lamp is 53 times brighter on its axis than a 180 degree one of the same power."""
    d = np.asarray(at, np.float64) - np.asarray(to, np.float64)
    h = math.radians(spread) / 2.0
    gain = 1.0 if spread > 179.0 else math.tan(h) / (math.tan(h) - h)
    return kit.area_light(name, tuple(at), tuple(to), size, hive.STUDIO * float(d @ d) * level / gain, colour,
                          spread=spread, glossy=glossy)


def spot(name, at, to, level, colour, cone=30.0, soft=4.0, blend=0.5, glossy=True, collection=None):
    """A spot lamp at `at` aimed at `to` that lights only what is inside its cone (`cone` degrees across, its edge
    faded over the share `blend`): this page lights each of its actors apart by where its lamps stand and how wide
    they open, not by light linking, which does not render the same in every process. soft: the lamp's radius in
    units (the softness of its shadows). level: what arrives on its axis at `to`, as in lamp().

    Cycles masks every ray from the lamp's sphere by its own angle to the axis, so the radius blurs the cone: at
    the distance D only what is within D tan(cone / 2) - soft of the axis gets the whole lamp, and the light ends
    at D tan(cone / 2) + soft. A lamp whose radius is as large as its cone's reach lights its target with a
    fraction of `level` and spills far outside the cone."""
    d = np.asarray(at, np.float64) - np.asarray(to, np.float64)
    light = bpy.data.lights.new(name, "SPOT")
    # a point lamp of P watts gives on its axis what a disc lamp of P / pi watts gives
    light.energy = math.pi * hive.STUDIO * float(d @ d) * level
    light.color = colour
    light.spot_size, light.spot_blend, light.shadow_soft_size = math.radians(cone), blend, soft
    ob = kit.add_object(name, light, collection)
    ob.location = tuple(float(v) for v in at)
    kit.aim(ob, tuple(float(v) for v in to))
    ob.visible_glossy = glossy
    return ob


def shade_by(material, instancer=False, attribute="dark"):
    """Let a built material be darkened from the geometry: the share `attribute` (0 none .. 1 black; a point
    attribute of the mesh, or of the points that instance it) of its surface is replaced by black. A thing with no
    such attribute is left as it is."""
    tree = material.node_tree
    surface = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial").inputs["Surface"]
    if not surface.links:
        return
    share = tree.nodes.new("ShaderNodeAttribute")
    share.attribute_type, share.attribute_name = ("INSTANCER" if instancer else "GEOMETRY"), attribute
    black = tree.nodes.new("ShaderNodeBsdfDiffuse")
    black.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(share.outputs["Fac"], mix.inputs[0])
    tree.links.new(surface.links[0].from_socket, mix.inputs[1])
    tree.links.new(black.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], surface)


def paint_dark(objects, share, strength, attribute="dark"):
    """Write the darkening of each mesh object (or of each point of an instancer) into its `attribute`, for
    materials prepared with shade_by: strength times share(world points)."""
    for ob in objects:
        if ob.type != "MESH" or not len(ob.data.vertices):
            continue
        dark = np.clip(strength * share(mesh_points(ob)), 0.0, 0.9).astype(np.float32)
        ob.data.attributes.new(attribute, "FLOAT", "POINT").data.foreach_set("value", dark)


def shade_under(ob, point, normal, strength=0.8, soft=(-0.3, 1.2)):
    """Darken the 'col' of a built skin where it nears and goes under a plane (a point of it and its outward
    normal), from soft[0] units (negative: above it) and fully from soft[1] units under it: the shade on the end
    of the Queen's abdomen where it goes down into a cell. The lamps of this staging shine almost straight into
    the cells (so that the eggs and larvae show), and would light it like the rest of her."""
    co = mesh_points(ob)
    depth = (np.asarray(point, np.float64) - co) @ kit.unit(normal)
    keep = 1.0 - strength * kit.smoothstep(soft[0], soft[1], depth)
    data = ob.data.attributes["col"].data
    col = np.empty(len(co) * 4, np.float32)
    data.foreach_get("color", col)
    col = col.reshape(-1, 4)
    col[:, :3] *= keep[:, None].astype(np.float32)
    data.foreach_set("color", col.ravel())


def rescale_materials(objects, k):
    """Materials keep some lengths in scene units (how far light travels under the skin, how deep a bump is). On a
    bee built at k times her size those are multiplied by k, so she looks as she does at her own size."""
    done = []
    for ob in objects:
        for slot in ob.material_slots:
            m = slot.material
            if m is None or m.name in done:
                continue
            done.append(m.name)
            for n in m.node_tree.nodes:
                if n.type == "BUMP":
                    n.inputs["Distance"].default_value *= k
                elif n.type == "BSDF_PRINCIPLED" and not n.inputs["Subsurface Scale"].is_linked:
                    n.inputs["Subsurface Scale"].default_value *= k


def scatter_less(material, share):
    """Scale a built material's subsurface scattering (every Principled shader in it) by share."""
    for n in material.node_tree.nodes:
        if n.bl_idname == "ShaderNodeBsdfPrincipled" and not n.inputs["Subsurface Weight"].links:
            n.inputs["Subsurface Weight"].default_value *= share


def soften_zones(material, spread=0.3):
    """Widen the borders between the zones of the kit's wood (wall, cut face, bark). The zone is a number on each
    vertex and the shader switches over a narrow range of it, which draws the meshing grid as a row of teeth along
    the edge of the cut; a wider range makes that edge a soft band."""
    for n in material.node_tree.nodes:
        if n.bl_idname == "ShaderNodeMapRange" and not n.inputs["From Min"].links:
            lo, hi = n.inputs["From Min"].default_value, n.inputs["From Max"].default_value
            if abs(hi - lo - 0.2) < 1e-3 and min(abs(lo - 0.4), abs(lo - 1.4)) < 1e-3:
                n.inputs["From Min"].default_value, n.inputs["From Max"].default_value = lo - spread, hi + spread


def darken(material, rgb):
    """Multiply a built material's base colour by rgb (a Mix node put in front of the Principled shader)."""
    tree = material.node_tree
    shader = next((n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if shader is None:
        return
    base = shader.inputs["Base Color"]
    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    ins = {s.identifier: s for s in mix.inputs}
    ins["Factor_Float"].default_value = 1.0
    ins["B_Color"].default_value = (*rgb, 1.0)
    if base.links:
        tree.links.new(base.links[0].from_socket, ins["A_Color"])
    else:
        ins["A_Color"].default_value = tuple(base.default_value)
    tree.links.new(next(o for o in mix.outputs if o.identifier == "Result_Color"), base)


def swell(instancer, factor):
    """Scale every instance of a kit.scatter object (the eggs in the Queen's comb: true to size they do not show)."""
    scale = instancer.data.attributes["inst_scale"].data
    v = np.empty(len(scale) * 3, np.float32)
    scale.foreach_get("vector", v)
    scale.foreach_set("vector", v * factor)


def mesh_points(ob):
    """World positions of a mesh object's vertices (after a view layer update)."""
    co = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", co)
    return kit.apply(np.array(ob.matrix_world, np.float64), co.reshape(-1, 3))


def dawn_beam(entrance, length, strength, color, view, collection=None):
    """The dawn shaft made visible without a volume: one see-through, faintly glowing sheet that holds the shaft's
    axis and is turned to face the camera, as wide as the shaft at every point along it. Its glow at a point is
    what a line of sight through an evenly glowing cone would gather there: most along the axis, none at the
    edge; it comes up over a short way from the entrance and fades out toward the far end. Seen by the camera
    only; it casts no shadow. entrance: a dictionary as Hollow.entrance; length: in units from its inner mouth."""
    e, o, r = np.asarray(entrance["position"]), np.asarray(entrance["out"]), entrance["radius"]
    away, wall = 6.0 * r, entrance.get("wall", 0.0)
    src = e + o * (away + wall) + np.array([0.0, 0.0, 0.25 * away])          # where hive_light puts the shaft's lamp
    axis = kit.unit(e - o * 2.0 * r - src)
    z0, z1 = away + wall, away + wall + length
    side = kit.unit(np.cross(axis, src + axis * (z0 + z1) / 2 - view.eye))  # across the shaft, square to the line of sight
    m, N = kit.material("dawn.beam")
    xyz = N.new("ShaderNodeSeparateXYZ", inputs={0: N.new("ShaderNodeTexCoord").outputs["Object"]})
    z = xyz.outputs["Z"]
    wide = N.math("MULTIPLY", z, r / (away + wall))                             # the shaft's radius here
    rho = N.math("DIVIDE", N.math("ABSOLUTE", xyz.outputs["X"]), wide)
    chord = N.math("SQRT", N.math("MAXIMUM", N.math("SUBTRACT", 1.0, N.math("MULTIPLY", rho, rho)), 0.0))
    fade = N.math("MULTIPLY", N.math("SUBTRACT", 1.0, N.smooth(z, z0, z1)), N.smooth(z, z0, z0 + 0.1 * length))
    k = N.math("MULTIPLY", N.math("MULTIPLY", fade, chord), N.math("MULTIPLY", wide, strength * 0.017))
    glow = N.new("ShaderNodeEmission", inputs={"Color": (*color, 1.0), "Strength": k})
    film = N.new("ShaderNodeAddShader", inputs={0: glow.outputs[0], 1: N.new("ShaderNodeBsdfTransparent").outputs[0]})
    N.set(N.new("ShaderNodeOutputMaterial"), "Surface", film.outputs[0])
    zs = np.linspace(z0, z1, 2)
    verts = np.array([[sx * zz * r / (away + wall), 0.0, zz] for zz in zs for sx in (-1.0, 1.0)])
    ob = kit.Geo(verts, [[0, 1, 3, 2]]).to_object("dawn.beam", collection, material=m, smooth=False,
                                                  matrix=kit.frame(src, np.stack([side, np.cross(axis, side), axis], 1)))
    ob.visible_shadow = ob.visible_diffuse = ob.visible_glossy = ob.visible_transmission = False
    return ob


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


def bark_sliver(collection, view, cut, top, left_px=86.0, right_px=338.0, bulge=26.0, hole_px=(226.0, 846.0),
                hole=6.8, into=(0.7, 0.7, -0.1), arch_px=(770.0, 566.0), lean=(45.0, 28.0), seed=5, cell=1.0, unit=1.0):
    """The part of the trunk the cut-away leaves standing at the far left: a round shoulder of bark in front of the
    cut, with the hive's entrance through it, a knot-hole with a lip of healed bark. Its left edge is the trunk's
    outline against the sky; its right edge is where the cut-away begins, a jamb of bare wood that arches over to
    the left under the words band.

    view: the shot's View; cut: the y of the hollow's cut plane; top: the height of the hollow's ceiling (the
    camera's height). left_px, right_px: the canvas columns of its two edges; bulge: how far it stands out in front
    of the cut, in units; hole_px: where the entrance is on the canvas; hole: its radius (a round porch goes
    straight in from the bark); into: the direction of the tunnel that leaves the porch's far end (it comes out
    through the jamb, toward the right page); arch_px: the canvas rows where the jamb starts to arch and where it
    leaves the canvas;
    lean = (units below the ceiling where the trunk starts to widen, units it widens by); unit: the size of the
    bark's own detail (furrows, the lip, the pattern): 1 as drawn for a trunk at 7 pixels per unit, less when the
    trunk is nearer, so that it keeps its size on the canvas. Returns (the object, the
    entrance as a dictionary like Hollow.entrance for the tunnel's inner end, with 'mouth', 'normal' and 'hole' for
    the porch as well, on_bark) where on_bark(px, py) gives the point of the bark under a canvas pixel and the
    outward normal of the shoulder there."""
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
        d = kit.smin(d, np.hypot(radial - (hole + 1.3 * unit), h + 0.3 * unit) - 1.6 * unit, 1.4 * unit)   # the lip of healed bark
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
    ob = geo.to_object("bark", collection, material=mat_bark(unit=unit))
    # the tunnel comes out into the open through the jamb, or else through the cut plane
    length = float(min((cut - elbow[1]) / max(into[1], 1e-6), (x_jamb - elbow[0]) / max(into[0], 1e-6)))
    entrance = dict(position=elbow + into * length, out=-into, side=normal, radius=bore, wall=length + porch,
                    mouth=mouth, normal=normal, hole=hole)
    return ob, entrance, under


def guards(collection, entrance, under, spots):
    """Guard bees at the entrance: one in its porch looking out, the others on the bark beside it. spots: canvas
    pixels and headings (world directions laid on the bark) for those on the bark. Crowd detail: they are small."""
    out = entrance["normal"]
    up = kit.unit(np.array([0.0, 0.0, 1.0]) - out * out[2])
    floor = entrance["mouth"] - out * (0.3 * entrance["hole"]) - up * (entrance["hole"] - 0.2)
    made = [bee.make_bee(collection, "worker", bee.pose("guard", head_nod=-4.0), None, seed=60, lod=2, location=floor,
                         normal=up, heading=out, name="guard.0")]
    for i, (px, py, heading) in enumerate(spots):
        at, normal = under(px, py)
        made.append(bee.make_bee(collection, "worker", "guard", None, seed=61 + i, lod=2, location=at + normal * 0.5,
                                 normal=normal, heading=heading, name=f"guard.{i + 1}"))
    for root in made:                                                       # forty pixels long: no fuzz
        without(list(root.children), ".fuzz")
    return made


def dust_motes(entrance, length, count, seed, collection=None):
    """Motes of dust in the dawn shaft: `count` tiny pale grains inside the shaft's cone (the lamp of hive_light
    lights them), from the entrance out to `length` units, more of them near the axis."""
    rng = np.random.default_rng([seed, 55])
    e, o, r = np.asarray(entrance["position"]), np.asarray(entrance["out"]), entrance["radius"]
    away, wall = 6.0 * r, entrance.get("wall", 0.0)
    src = e + o * (away + wall) + np.array([0.0, 0.0, 0.25 * away])
    axis = kit.unit(e - o * 2.0 * r - src)
    z = away + wall + 2.0 * r + (length - 2.0 * r) * rng.random(count) ** 0.8
    rho = 0.85 * rng.random(count) ** 0.75 * z * r / (away + wall)
    a = rng.uniform(0.0, 2.0 * np.pi, count)
    pts = kit.apply(kit.frame(src, kit.basis_from(axis)), np.stack([rho * np.cos(a), rho * np.sin(a), z], 1))
    grain = kit.uv_sphere(1.0, 8, 5).to_object("dawn.mote", collection, material=kit.mat_soft("dawn.mote", "#fff1d8", rough=0.7))
    kit.hide_source(grain)
    ob = kit.scatter("dawn.motes", grain, pts, np.zeros((count, 3)), rng.uniform(0.07, 0.17, count), collection)
    ob.visible_shadow = False
    return ob


# ------------------------------------------------------------------------------------------------- the spread


def build(params):
    g = params.get
    scene = bpy.context.scene.collection
    only = str(g("only", "all"))                                        # "court" or "bark": that part alone, for a quick look
    whole = only == "all"
    kit.look("Khronos PBR Neutral", exposure=g("exposure", 0.0))
    kit.cycles_quality(diffuse=3, glossy=4, transmission=8, transparent=20, clamp_indirect=4.0)
    bpy.context.scene.cycles.debug_use_compact_bvh = bool(g("compact", 1))   # the renderer's leaner ray structure
    # every strand of fuzz is short and nearly straight: one subdivision is enough, and halves what the fuzz costs
    bpy.context.scene.cycles_curves.subdivisions = int(g("fuzz_subdivisions", 1))
    W, H = SIZE

    # ---- the hollow, cut open along a plane that faces the camera, with three sheets stepping back in it: the
    # middle comb at a third of the scale of the Queen's comb, and two far combs behind it, each smaller on the page,
    # which show beside and below the one in front. (The steps are much longer than the bee space between real
    # combs: the page needs the depth.) The camera's vanishing point is on the left page, so the Queen's comb on the
    # right is seen a little from its left and shows its thickness. The hollow's own entrance is put out of sight
    # at the far end: the entrance of the picture is in the bark at the left (below).
    A, TOP, WALL, CUT = g("half_x", 240.0), g("top", 250.0), g("wall", 17.0), g("cut", -25.0)
    horizon, cx = g("horizon", 572.0), g("centre_px", 1300.0)
    k = (W / 2) / (18.0 / g("lens", 50.0))
    scales = (g("mid_scale", 9.5), g("far_scale", 6.6), g("back_scale", 5.4))      # pixels per unit on the three sheets
    depths = [k / sc for sc in scales]
    sheet_y = g("sheet_y", 45.0)
    cut_depth = depths[0] - (sheet_y - CUT)
    ys = [sheet_y + d - depths[0] for d in depths]
    B = g("half_y", 1.25 * ys[2])                                    # deep enough to be wide still at the last sheet
    wall_x = -A * math.sqrt(1.0 - (CUT / B) ** 2)                    # the inner end of the cut wall, on the left
    eye = np.array([wall_x + (cx - g("wall_px", 300.0)) / (k / cut_depth), CUT - cut_depth, TOP])
    view = View(eye, g("lens", 50.0), horizon, centre=cx)
    x_at = lambda px, y: view.column(px, y - eye[1])                 # world x that lands on a canvas column at y
    a_left, a_right = g("a_left_px", 575.0), g("a_right_px", 1370.0)
    faces = []
    if whole:
        # the far two are built only as wide as the strip of them the camera sees, between the middle comb's free
        # edge and the Queen's comb; how far each hangs is given as a canvas row (its lobed lower edge comes up to a
        # fifth short of that: the first and third run off the page)
        edges = [(a_left, a_right), (a_right - 60.0, 2330.0), (a_right - 110.0, 2660.0)]
        bottoms = (2000.0, g("far_bottom_px", 1260.0), 2000.0)
        bands = (g("capped_px", 252.0), 190.0, 160.0)                   # pale capped honey under the ceiling, in pixels
        nests = [(-0.6, 0.42, 0.19), (-0.6, 0.36, 0.20), (-0.74, 0.36, 0.11)]
        sheets = []
        for i, (y, sc) in enumerate(zip(ys, scales)):
            sp, ln = (x_at(edges[i][0], y), x_at(edges[i][1], y)), (bottoms[i] - horizon) / sc
            sheets.append(dict(offset=y, span=sp, length=ln, round=5.0, taper=2, seed=101 + i, age=0.74 - 0.04 * i,
                               states=stores_map((sp[0] + sp[1]) / 2, sp[1] - sp[0], ln, 31 + i, bands[i] / sc, nests[i])))
        hv = hive.hollow("hive", scene, half=(A, B), height=TOP, wall=WALL, cut=CUT, seed=int(g("seed", 1)),
                         sheets=sheets, entrance_angle=180.0, entrance_height=0.2, entrance_radius=4.0,
                         entrance_turn=0.0, above=g("above", 70.0), square=g("square", 8.0), burls=[], far_from=0,
                         mesh=g("mesh", 3.0))
        soften_zones(hive.materials("hive")["wood"])
        # behind the Queen's comb a cell is twenty pixels and out of focus: no subsurface scattering in the wax, lids
        # and stores (it costs a fifth of the render time and shows nothing at this size). The Queen's comb keeps it.
        for sh in hv.sheets:
            for state in sorted(sh.contents):                            # the far face of each sheet is never seen
                sh.contents[state] = without(sh.contents[state], ".back")
        for m in hive.materials("hive").values():
            scatter_less(m, g("far_sss", 0.0))
        bpy.context.view_layer.update()
        faces = [Face(sh, 60 + i, full=0.6) for i, sh in enumerate(hv.sheets)]
    cam = view.camera()

    # ---- the far left: the bark the cut-away leaves standing, with the round entrance in it and its guards
    entrance = None
    if only in ("all", "bark"):
        hole_px = (g("hole_px", 226.0), g("hole_py", 846.0))
        unit = 6.94 / view.scale(cut_depth)                             # the bark keeps the size it was drawn at on the canvas
        bark, entrance, under = bark_sliver(scene, view, CUT, TOP, left_px=g("bark_left_px", 86.0),
                                            right_px=g("bark_right_px", 338.0), bulge=g("bark_bulge", 26.0) * unit,
                                            hole_px=hole_px, hole=g("hole", 6.8) * unit, lean=(45.0 * unit, 28.0 * unit),
                                            cell=g("bark_cell", 1.0) * unit, unit=unit)
        guards(scene, entrance, under, [(hole_px[0] - 82.0, hole_px[1] + 74.0, (0.6, 0.0, 0.8)),
                                        (hole_px[0] + 26.0, hole_px[1] - 104.0, (-0.5, 0.0, 0.87))])

    # ---- the Queen's comb, near, on the right page: its top meets the ceiling line just above the horizon
    heroes = int(g("heroes", 1)) and only in ("all", "court")
    cf, court_bees, clear, queen = None, [], None, None
    q_px = (g("queen_px", 2630.0), g("queen_py", 990.0))
    q_scale = g("queen_scale", 29.0)                                    # pixels per unit on her comb
    q_depth = view.depth(q_scale)
    q_world = view.point(q_px[0], q_px[1], q_depth)
    q_at = q_world
    if only in ("all", "court"):
        rise = math.radians(g("queen_rise", 10.0))
        q_head = np.array([-math.cos(rise), 0.0, math.sin(rise)])       # she faces the left page, a little up the comb
        # she stands tall, her long abdomen lies over the comb well past her wingtips, and its end curves down into
        # one cell (bend_tail)
        q_pose = bee.pose("lay", ground=g("queen_ground", 1.9), pitch=g("queen_pitch", 6.0),
                          abdomen_curl=g("queen_curl", 10.0), head_turn=g("queen_head_turn", -6.0), head_nod=-1.0,
                          antenna_fwd=22.0, wing_sweep=76.0, wings={"hind": (8.0, 86.0, 0.0)})
        # (her wings folded close, so her abdomen runs on well past them)
        # larger than her daughters (on top of the kind's own 1.13), and longer again: see lengthen
        q_size, q_long = g("queen_size", 1.2), g("queen_long", 1.2)
        q_bend = (g("tail_from", 0.5), g("tail_bend", 80.0))            # where her abdomen starts to curve down, and by how much
        tip, sunk = tail_offset(q_pose, (0.0, -1.0, 0.0), q_head, q_size, q_long, *q_bend)
        top_px = g("court_top_px", 546.0)                               # the top of the wax that joins it to the wood
        # its cells a little shallower than true (4.5 for 5.5 units): seen from the left as they are here, more of
        # their floors shows, with the eggs and larvae on them
        cell_depth = g("court_depth", 4.5)
        origin = np.array([q_world[0], q_world[1] + cell_depth + 0.3, view.point(0.0, top_px, q_depth)[2] - 2.5])
        zq = q_world[2] - origin[2]
        left = (g("court_left_px", 2010.0) - q_px[0]) / q_scale         # the free edge, in the sheet's own x
        right = (W + 150.0 - q_px[0]) / q_scale
        drop = (g("court_bottom_px", 1640.0) - top_px) / q_scale + 2.5
        outline = hive.lobe(2.0 * (right - left) + 16.0, drop, 7, power=g("court_round", 3.2), wobble=0.05)
        xc = right + 8.0
        # its free edge is a cut, not the thin lobe of new wax the kit grows there: the comb keeps its full depth right
        # up to it, and since the camera looks at it a little from the left, that side shows how thick it is
        court = hive.comb_sheet("court", scene, shape=lambda x, z: np.ones(np.broadcast(x, z).shape, bool),
                                clip=lambda x, z: outline(x - xc, z) & (z <= 0.0), depth=cell_depth,
                                states=court_map((sunk[0], zq + sunk[2]), (tip[0] * 0.33, zq), 5), age=0.9, seed=17,
                                tilt=g("court_tilt", 5.0), taper=2, bow=0.0, wobble=0.12, far=False, attach=False,
                                bounds=(left - 1.0, right, -drop * 1.06, 0.0), matrix=kit.frame(origin), prefix="court")
        wax_join(court, left + 0.3, right + 6.0, 2.5, 23, scene)
        for state in sorted(court.contents):                            # the far face is never seen
            court.contents[state] = without(court.contents[state], ".back")
        for eggs in court.contents.get("egg", []):
            swell(eggs, g("egg_size", 1.5))
        # old brood comb is dark, and so are its lids: on pale new wax the amber bees of the court would not read.
        # The comb and its bees share their lamps, so it is this darkness that sets the bees off from the comb.
        mats = hive.materials("court")
        darken(mats["wax"], (g("court_wax_r", 0.30), g("court_wax_g", 0.21), g("court_wax_b", 0.14)))
        darken(mats["cap"], (g("court_cap_r", 0.60), g("court_cap_g", 0.49), g("court_cap_b", 0.37)))
        for part in ("grub", "honey", "jelly", "nectar", "pollen"):
            darken(mats[part], (g("court_stores", 0.78),) * 3)
        bpy.context.view_layer.update()
        cf = Face(court, 70)

        # the Queen: the sunken end of her abdomen over the middle of the nearest cell to where it would fall. She
        # and her court stand on the plane of the highest rims (rims differ by a few tenths of a unit between cells)
        want = np.array([sunk[0], zq + sunk[2]])
        cell = court.nearest(want[0], want[1])
        shift = np.array([court.x[cell] - want[0], court.z[cell] - want[1]])
        q_at = cf.flat([shift[0]], [zq + shift[1]])[0]
        if heroes:
            queen = bee.make_bee(scene, "queen", q_pose, dict(eye_open=0.84, smile=0.7, mouth_open=0.35, lower_lid=0.3),
                                 location=q_at, normal=cf.normal, heading=q_head, name="Queen", scale=q_size,
                                 lod=int(g("queen_lod", 0)), cell=g("queen_cell", 0.04), fuzz_density=g("queen_fuzz", 1200.0),
                                 fuzz_width=g("queen_fuzz_width", 2.2))
            bend_tail(queen, *q_bend)
            q_matrix = lengthen(queen, q_long)
            bpy.context.view_layer.update()
            shade_under(bpy.data.objects[f"{queen.name}.body"], q_at, cf.normal, g("cell_shade", 0.82), (-0.6, 0.8))
            court_bees, clear = retinue(scene, queen, q_matrix, gap=g("court_gap", 4.2), margin=g("court_margin", 2.6),
                                        seed=int(g("court_seed", 3)), scale=g("court_size", 0.95), cell=0.055,
                                        fuzz_density=g("court_fuzz", 430.0), fuzz_width=3.6)
            milky_wings(court_bees, g("court_wing", 0.22))
            milky_wings([queen], g("queen_wing", 0.1), "queen.wing")
            _key["Queen"] = queen
            for i, r in enumerate(court_bees):
                _key[f"attendant {i + 1}"] = r

    # ---- the far wax: only the part of each sheet the camera can see is kept (its viewer's face, not behind a nearer
    # sheet or off the canvas), with flat faces in place of sharp edges (the cells are flat-sided anyway, and sharp
    # edges make the renderer split every corner)
    for i, f in enumerate(faces):
        if int(g("thin", 1)):
            thin_out(scene, f.sheet, seen_cells(view, f, faces[:i] + ([cf] if cf is not None else [])))
        wax = f.sheet.comb.data
        wax.shade_flat()
        if wax.attributes.get("sharp_edge") is not None:
            wax.attributes.remove(wax.attributes["sharp_edge"])

    # ---- Clover, on the left page: hovering in the plane of the Queen's comb, so one focus holds them both, and
    # built larger, to be the size on the page she would have nearer the reader. Turned three quarters to the right.
    c_size = g("clover_scale", 95.0) / q_scale
    c_at = view.point(g("clover_px", 1010.0), g("clover_py", 985.0), q_depth)
    clover = None
    if int(g("heroes", 1)) and whole:
        c_pose = dict(yaw=g("clover_yaw", 54.0), pitch=g("clover_pitch", 13.0), roll=g("clover_roll", -3.0),
                      head_turn=g("clover_head_turn", -14.0), head_nod=-3.0, wing_raise=g("wing_raise", 54.0),
                      wing_sweep=g("wing_sweep", 27.0), wing_twist=-32.0, leg_tuck=0.42, abdomen_curl=9.0)
        clover = bee.make_bee(scene, "clover", c_pose, bee.expression("wonder", mouth_open=0.7), location=c_at,
                              scale=c_size, name="Clover", lod=0, cell=g("clover_cell", 0.03),
                              fuzz_density=g("clover_fuzz", 3000.0), fuzz_width=1.4)
        rescale_materials(parts(clover), c_size)
        _key["Clover"] = clover

    # ---- the house bees: one set of crowd sources. Those on the two far combs go without their hint of fuzz (it
    # does not show at that size). Round the court the comb is left clear, so the ring reads and the eggs and
    # larvae in the cells show.
    n_far = n_near = 0
    far_bees, crowd_mats = [], {}
    if int(g("crowd", 1)) and only in ("all", "court"):
        crowd_mats = bee.crowd_materials("housebees")
        variants, weights = swarm.sources(scene, swarm.COMB_POSES, 4, "housebees", crowd_mats)
        bare = [[o for o in obs if not o.name.endswith(".fuzz")] for obs in variants]
        thin = {"capped_honey": g("thin_capped", 0.3), "pollen": 0.6, "honey": 0.85}      # the stores show between the bees
        quiet = []
        if clover is not None:                                          # nobody behind Clover's antennae: the curl must read
            bpy.context.view_layer.update()
            a, _ = view.pixel(mesh_points(bpy.data.objects["Clover.antennae"]))
            lo, hi = a.min(0), a.max(0)
            quiet.append((*(lo + hi) / 2, *(hi - lo) / 2 * 1.25 + g("quiet_px", 46.0)))
        # the second comb, seen between the first and the Queen's comb, is out of focus and a carpet of bees on it
        # reads as speckle: its bees stand in patches, mostly on the brood, and the cells show between them
        gather = {"capped_honey": g("gather_capped", 0.1), "pollen": 0.5, "honey": 0.7}

        def in_view(x, z, f, front):
            p = f.flat(x, z)
            px, _ = view.pixel(p)
            seen = (px[:, 0] > 0.0) & (px[:, 0] < W) & (px[:, 1] > 0.0) & (px[:, 1] < H)
            for o in front:
                seen &= ~o.hides(view.eye, p)
            return seen

        for i, f in enumerate(faces):
            apart = i == 1 and g("gather", 0.42) < 1.0
            between = [patches(f, g("gather", 0.42), int(g("gather_seed", 70)), g("gather_size", 13.0),
                               on=("egg", "larva", "capped_brood"), off=("capped_honey",), pull=g("gather_pull", 0.1),
                               within=lambda x, z, f=f, front=faces[:i] + [cf]: in_view(x, z, f, front))] if apart else []
            obs, n = crowd(scene, view, f, variants if i == 0 else bare, weights, 40 + i, g("spacing", 2.25), f"far.{i}",
                           in_front=faces[:i] + [cf], keep_out=between, thin=gather if apart else thin, quiet=quiet)
            far_bees += obs
            n_far += n
            STATS[f"sheet {i}"] = n
        keep = [lambda x, z: clear(cf.flat(x, z))] if clear is not None else []
        _, n_near = crowd(scene, view, cf, variants, weights, 50, g("near_spacing", 4.2), "near", keep_out=keep,
                          thin={"capped_honey": 0.5, "egg": 0.5}, inset=g("near_inset", 4.0), fill=1.3)
    STATS.update(far=n_far, near=n_near, view=view, faces=faces, court=cf, queen_at=q_at, clover_at=c_at)
    print(f"honey_02: {n_far} house bees in view on the far sheets, {n_near} on the Queen's comb")

    # ---- focus: on the plane of the Queen's comb and Clover; the combs of the hollow soften behind it
    if g("lens_radius", 0.12) > 0.0:
        kit.depth_of_field(cam, float(q_depth), g("lens_radius", 0.12))

    # ---- no lamp on this page is linked to particular objects (light linking does not render the same in every
    # process): each actor is lit apart by where its lamps stand and how wide they open (spot), and what must be
    # darker is darkened in its material.

    # ---- shadows on the combs of the hollow, painted: as a round lamp beside the camera, a little to its right
    # and above it, would throw them, the Queen's comb and Clover darken the combs behind, just to their left and
    # below, with a soft edge. (A real lamp there would light the two of them ten times as much as those combs.)
    if faces and g("shadow", 0.42) > 0.0:
        bpy.context.view_layer.update()
        things = [cf] if cf is not None else []
        if clover is not None:
            things.append(Silhouette(mesh_points(bpy.data.objects[f"{clover.name}.body"])))
        for part, mat in sorted(hive.materials("hive").items()):
            if part != "wood":
                shade_by(mat, instancer=part != "wax")
        for part in sorted(crowd_mats):
            shade_by(crowd_mats[part], instancer=True)
        beside = eye + [g("shadow_dx", 10.0), 0.0, g("shadow_dz", 4.0)]

        def darkness(points):
            dark = g("shadow", 0.42) * shadow_share(points, beside, g("shadow_size", 2.5), things)
            # the second comb has few bees on its pale capped honey: without the ceiling's shade on that strip it
            # would be paler than the same strip of the comb in front of it, and come forward
            second = np.abs(points[:, 1] - ys[1]) < 15.0
            shade = g("under_ceiling", 0.3) * second * kit.smoothstep(TOP - g("under_reach", 45.0), TOP, points[:, 2])
            return 1.0 - (1.0 - dark) * (1.0 - shade)

        paint_dark([o for f in faces for o in parts(f.sheet.root)] + far_bees, darkness, 1.0)

    # ---- light in the hollow: the dim amber glow of the hive from the upper left, and the dawn coming in through
    # the entrance. The wood above the cut keeps most of that glow off the upper half of the combs, so a broad lamp
    # hangs in front of them under the line of the ceiling: behind Clover and the Queen's comb and shining away
    # from the camera, so it lights neither of them. Each far comb has a lamp of its own as well, hung in the hollow
    # between it and the comb in front of it, lower each time: every comb back is a little darker and warmer.
    target = view.point(g("light_px", 1250.0), g("light_py", 1000.0), depths[0] - 6.0)
    dawn = (g("dawn_r", 1.0), g("dawn_g", 0.82), g("dawn_b", 0.70))      # the colour of the light from outside
    hive.hive_light("dawn", target=tuple(target), normal=(0.0, -1.0, 0.0), reach=g("reach", 240.0), entrance=entrance,
                    level=g("level", 1.0), side=g("side", -0.35), key=g("key", 0.19), fill=g("fill", 0.2), back=0.0,
                    ambient=g("ambient", 0.045), haze=0.0, spill=g("spill", 1.0), bark=0.0, shaft=g("shaft", 0.6),
                    shaft_color=dawn)
    if faces:
        lamp("hollow.front", view.point(g("front_px", 1050.0), g("front_py", 900.0), g("front_depth", 300.0)),
             view.point(g("front_px", 1050.0), 1100.0, depths[0]), g("front_size", 80.0), g("front", 0.22),
             (1.0, 0.80, 0.56), glossy=False)
        for i, (px, py, level, colour) in enumerate(((1700.0, 950.0, g("far_one", 0.16), (1.0, 0.76, 0.48)),
                                                     (1750.0, 1430.0, g("far_two", 0.09), (1.0, 0.70, 0.40))), 1):
            aim = view.point(px, py, depths[i])
            at = aim + [-40.0, -0.7 * (ys[i] - ys[i - 1]), 0.0]
            # the second comb's lamp hangs a little under the middle of what it lights, so the strip of capped honey
            # under the ceiling gets two thirds of what the brood below it gets
            at[2] = aim[2] - 10.0 if i == 1 else min(aim[2] + 55.0, TOP - 12.0)
            lamp(f"far.{i}", at, aim, 70.0, level, colour, glossy=False)
    if entrance is not None:
        # the kit's own haze is a volume; here the beam is drawn as a glowing sheet instead (dawn_beam), with motes
        # of dust in it. It runs from the entrance into the hollow and is gone before the first comb.
        into = -np.asarray(entrance["out"])
        beam = g("beam", min((ys[0] - hive.DEPTH - 8.0 - entrance["position"][1]) / into[1], 40.0))
        dawn_beam(entrance, beam, g("haze", 1.6) * g("level", 1.0) / unit, (1.0, 0.80, 0.56), view, scene)   # warm in the air
        dust_motes(entrance, beam * 0.8, int(g("motes", 70)), 9, scene)
        # the low sun on the bark, from the left and a little above: a pool round the entrance, another lower down
        # the trunk, and a little cool sky from in front. Their cones end at the edge of the cut-away, so that hardly
        # any of this light goes on into the open hollow.
        mouth = entrance["mouth"]
        spot("bark.sun", mouth + np.array([-95.0, -60.0, 42.0]) * unit, mouth + np.array([0.0, 0.0, -8.0]) * unit,
             g("bark_sun", 0.62), dawn, cone=22.0, soft=17.0 * unit, blend=0.8)
        low = mouth + np.array([-3.0, 0.0, -62.0]) * unit
        spot("bark.low", low + np.array([-90.0, -70.0, 20.0]) * unit, low, g("bark_low", 0.5), dawn, cone=24.0,
             soft=17.0 * unit, blend=0.6)
        spot("bark.sky", mouth + np.array([10.0, -120.0, -20.0]) * unit, mouth + np.array([0.0, 0.0, -30.0]) * unit,
             g("bark_sky", 0.12), (0.80, 0.86, 1.0), cone=34.0, soft=40.0 * unit, blend=0.5, glossy=False)

    # ---- the Queen's comb: a warm key from the upper left whose cone holds the comb and no more, a narrower pool
    # inside it on the court (the eye goes there), a lamp raking down the face from above that picks out every
    # back, a lamp behind that lights the wax from inside, a little fill, a small lamp on the camera's own line of
    # sight (it runs straight down the cells and reaches their floors, so the eggs and the curled larvae show),
    # and one more, narrower still, on the Queen.
    if cf is not None:
        q = np.asarray(q_at) + np.array([2.5 * q_scale / 29.0, 0.0, 0.0])
        for name, d, level, colour, cone, soft, blend, gloss in (
                ("court.key", (-44.0, -70.0, 52.0), g("court_key", 0.40), (1.0, 0.87, 0.66), 32.0, 14.0, 0.5, True),
                ("court.ring", (-46.0, -64.0, 46.0), g("court_pool", 0.22), (1.0, 0.88, 0.68), 19.0, 5.0, 0.7, True),
                ("court.fill", (42.0, -70.0, -34.0), g("court_fill", 0.06), (1.0, 0.60, 0.30), 34.0, 30.0, 0.5, False),
                ("court.top", (8.0, -30.0, 72.0), g("court_top", 0.30), (1.0, 0.80, 0.54), 37.0, 12.0, 0.5, True),
                ("court.back", (24.0, 66.0, 30.0), g("court_back", 0.26), (1.0, 0.62, 0.26), 36.0, 20.0, 0.5, True)):
            spot(name, q + d, q + [0.0, 0.0, -1.0], level, colour, cone, soft, blend, gloss)
        spot("court.cells", q + kit.unit(eye - q) * 110.0, q, g("court_cells", 0.10), (1.0, 0.86, 0.66), 24.0, 7.0, 0.5, False)
        if queen is not None:
            spot("queen.key", q + [-34.0, -40.0, 58.0], q, g("queen_key", 0.35), (1.0, 0.92, 0.76), 12.0, 6.0, 0.7)

    # ---- Clover: the hive's glow on her face from the front right, the dawn behind her from the entrance, a glint
    # in each eye, and a broad faint fill from below (the only one of the four that reaches the Queen's comb, at
    # a twentieth of that comb's own light). The beams of the other three are cut to her: each lights everything
    # within `around` units of its axis and nothing past the near edge of the Queen's comb, 34 units to her right.
    # That is why the key stands in front of her and not out to her right: the more a beam comes from the
    # side, the nearer its edge passes to that comb.
    if clover is not None:
        c = np.asarray(c_at)
        face = bee.body_point(clover, "head", (0.0, 0.0, 0.0))
        around = g("clover_around", 3.7) * c_size
        a, e = math.radians(g("clover_key_side", 35.0)), math.radians(g("clover_key_up", 28.0))
        for name, d, to, reach, level, colour, soft, within in (
                ("clover.key", (math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)), c, 21.5,
                 g("clover_key", 0.45), (1.0, 0.90, 0.74), 2.5, around),
                ("clover.rim", (-22.0, 34.0, 15.0), c, 30.0, g("clover_rim", 1.6), tuple(0.5 + 0.5 * v for v in dawn),
                 2.0, around),
                ("clover.eye", (9.0, -44.0, 13.0), face, 45.4, g("clover_eye", 0.14), (1.0, 0.98, 0.95), 2.5,
                 2.0 * c_size)):
            reach, soft = reach * c_size, soft * c_size
            spot(name, to + kit.unit(d) * reach, to, level, colour, 2.0 * math.degrees(math.atan((within + soft) / reach)),
                 soft, 0.1)
        lamp("clover.fill", c + np.array([-18.0, -30.0, -8.0]) * c_size, c, 30.0 * c_size, g("clover_fill", 0.10),
             (1.0, 0.62, 0.32), glossy=False)

    for ob in bpy.data.objects:                                           # nothing here may be light-linked
        if ob.type == "LIGHT":
            assert ob.light_linking.receiver_collection is None and ob.light_linking.blocker_collection is None, ob.name


def key_objects():
    return dict(_key)
