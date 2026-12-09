"""The wildflower garden beside the small house, at true scale (one unit = 2 mm; the lawn is about 20 m square).

    g = garden.make_garden(season="spring", seed=1, view=garden.View(position, target, lens=35.0))

Named regions (Layout holds where each is; g.regions holds what was built there):
  clover_patch   the patch of white clover in the lawn where Rafi crouches
  bed            the lavender-and-borage bed, edged with pot marigolds
  bean_row       the row of beans on canes
  birdbath       the little stone birdbath where bees drink (pebbles stand out of the water for them)
  tree           the old apple tree at the edge (sets/apple_tree.py), its entrance turned toward the garden
  house          the house beyond (sets/house.py); a hedge runs all round the lawn, with trees in the country beyond

Planting is thinned by distance from the camera so a wide shot stays in memory. Every plant's place comes from a
hash of its grid cell and the seed, never from the view: the same garden is there from every camera, and a nearer
camera only sees more of it. Within `near` units of the camera, grass tufts, clover leaves and clover heads are
separate instances (a shot can clear them from a spot); beyond it the lawn is laid in 12 cm tiles (one mesh of many
tufts each), in three levels of detail by distance. Flowers, bushes and canes are always separate instances, with a
lighter mesh when far. Nothing outside the camera's view is planted except what stands right by it.

Hero plants: `heroes=[dict(kind="dandelion", at=(x, y), ...)]` (or head_at=(x, y, z) for the flower itself) stands a
full-detail flower at an exact point and clears the planting round it; see flora.make_hero for the kinds and options. `clear=[(x, y, radius)]` clears a spot.

Object names a shot may need: 'garden' (root empty), 'garden.ground', 'garden.birdbath', 'garden.birdbath.water',
'apple tree.entrance' (see apple_tree), 'house'. Heroes are named 'hero.<kind>.<n>' unless given a name.
"""
import math
from dataclasses import dataclass
from types import SimpleNamespace

import bpy
import numpy as np

from .. import core as kit
from .. import light
from ..core import Geo, frame, lin3, rot, smoothstep, unit
from . import apple_tree, flora, house
from .flora import blend, paint

SEASONS = ("spring", "late_spring", "summer", "autumn")
TILE = 60.0
PARTS = ("ground", "lawn", "clover", "bed", "flowers", "beans", "birdbath", "tree", "house", "hedge")
# what flowers by season (share of plants or stems in flower) and the tint of the greens
SEASON = {
    "spring": dict(clover=1.0, lavender=0.85, borage=1.0, marigold=1.0, dandelion=1.0, green=(1.12, 1.18, 0.95)),
    "late_spring": dict(clover=1.0, lavender=0.9, borage=1.0, marigold=1.0, dandelion=0.8, green=(1.1, 1.15, 0.95)),
    "summer": dict(clover=0.6, lavender=0.5, borage=1.0, marigold=1.0, dandelion=0.4, green=(1.08, 1.05, 0.86)),
    "autumn": dict(clover=0.0, lavender=0.12, borage=0.35, marigold=0.7, dandelion=0.25, green=(1.16, 0.98, 0.66)),
}


@dataclass(frozen=True)
class Layout:
    """Where things stand, in units on the ground plane (+Y runs from the near end of the garden toward the house)."""
    extent: tuple = (-4600.0, -3400.0, 5400.0, 6400.0)       # the lawn: x0, y0, x1, y1; the hedge runs along its far edge
    tree: tuple = (-2200.0, 4400.0)
    tree_faces: tuple = (300.0, -2600.0)                     # the entrance looks toward this point
    clover_patch: tuple = (-700.0, 400.0, 800.0)             # centre x, y and radius
    bed: tuple = (1250.0, 520.0, 1000.0, 450.0, -8.0)        # centre x, y, half length, half width, turn in degrees
    bean_row: tuple = ((900.0, 4650.0), (3000.0, 4400.0))    # its two ends
    birdbath: tuple = (-700.0, 2100.0)
    house: tuple = (9800.0, 13000.0)
    house_yaw: float = 14.0


class View:
    """The camera the garden is thinned for: its place, what it looks at, lens and sensor (mm), the picture's
    aspect, a vertical lens shift (as Blender's shift_y) and a margin round the frame that still gets planted."""

    def __init__(self, position, target, lens=35.0, sensor=36.0, aspect=2.0, shift_y=0.0, margin=1.15):
        self.position = np.asarray(position, np.float64)
        self.f = unit(np.asarray(target, np.float64) - self.position)
        self.r = unit(np.cross(self.f, [0.0, 0.0, 1.0]))
        self.u = np.cross(self.r, self.f)
        self.tan, self.aspect, self.shift_y, self.margin, self.lens = sensor / 2.0 / lens, aspect, shift_y, margin, lens

    def distance(self, pts):
        """Distance from the camera, as if through a 35 mm lens (a longer lens brings things nearer)."""
        return np.linalg.norm(np.asarray(pts, np.float64) - self.position, axis=-1) * (35.0 / self.lens)

    def sees(self, pts, radius=0.0):
        """True where a ball of `radius` round each point may show in the frame (or sits right by the camera)."""
        d = np.asarray(pts, np.float64) - self.position
        z = d @ self.f
        zz = np.maximum(z, 1e-6)
        pad = radius / (zz * self.tan)
        x = (d @ self.r) / (zz * self.tan)
        y = (d @ self.u) / (zz * self.tan) * self.aspect - 2 * self.shift_y * self.aspect
        inside = (z > -radius) & (np.abs(x) < self.margin + pad) & (np.abs(y) < self.margin + pad * self.aspect)
        return inside | (np.linalg.norm(d, axis=-1) < radius + 60.0)


class _Everywhere:
    """No camera given: plant the whole garden at the middle level of detail."""
    lens = 35.0
    position = np.array([0.0, 0.0, 1e9])

    def distance(self, pts):
        return np.full(np.asarray(pts).shape[:-1], 3000.0)

    def sees(self, pts, radius=0.0):
        return np.ones(np.asarray(pts).shape[:-1], bool)


def cells(x0, y0, x1, y1, cell, seed):
    """One jittered point per grid cell over a rectangle: (x, y, rand) where rand(k) gives each cell's k-th random
    number in [0, 1). The numbers depend on the cell and the seed only."""
    ix = np.arange(math.floor(x0 / cell), math.ceil(x1 / cell))
    iy = np.arange(math.floor(y0 / cell), math.ceil(y1 / cell))
    IX, IY = (a.ravel() for a in np.meshgrid(ix, iy))
    rand = lambda k: flora.hash01(IX, IY, seed * 16 + k)
    return (IX + rand(0)) * cell, (IY + rand(1)) * cell, rand


def tile(rng, singles, count, size=TILE, scale=(0.85, 1.25), tilt=7.0):
    """One lawn tile: `count` copies of the given plants strewn over a size x size square centred on the origin."""
    geos = []
    for _ in range(count):
        g = singles[int(rng.integers(len(singles)))]
        R = rot("z", rng.uniform(0, 360)) @ rot("x", rng.normal() * tilt) @ rot("y", rng.normal() * tilt)
        geos.append(g.transformed(frame([rng.uniform(-size / 2, size / 2), rng.uniform(-size / 2, size / 2), 0.0],
                                        R * rng.uniform(*scale))))
    return Geo.merge(geos)


def tinted(build, tint):
    """A builder whose plants are multiplied by a colour (the season's tint of the greens)."""
    if tuple(tint) == (1.0, 1.0, 1.0):
        return build

    def fn(rng, lod=0):
        g = build(rng, lod)
        g.attrs["col"][:, :3] *= np.asarray(tint, np.float32)
        return g
    return fn


# ------------------------------------------------------------------------------------------------- the birdbath


def birdbath(rng, scale=0.8):
    """A little stone birdbath: a turned pedestal and a shallow bowl, weathered, with lichen, and flat pebbles that
    stand out of the water where a bee can land to drink. Returns (stone Geo, water Geo, info): info has the
    water level, the bowl's inner radius and the tops of the pebbles (local points), all in units."""
    prof = np.array([(0, 0), (96, 0), (102, 7), (102, 22), (90, 31), (62, 37), (45, 54), (40, 82), (36, 140),
                     (37, 200), (44, 236), (62, 250), (70, 262), (96, 270), (142, 289), (170, 311), (178, 330),
                     (176, 339), (167, 342), (160, 336), (140, 324), (100, 313), (50, 307), (0, 305)], float) * scale
    prof = kit.polyline(prof, 120)
    prof[:, 0] = np.maximum(prof[:, 0], 0.0)
    prof[0, 0] = prof[-1, 0] = 0.0
    g = flora.lathe(prof, 72)
    seed = int(rng.integers(1, 2 ** 30))
    u, v = g.attrs["uvw"][:, 0], g.attrs["uvw"][:, 1]
    n = g.normals()
    rough = flora.fbm(u * 24, v * 60, seed, 4, period_x=24) - 0.5
    chips = smoothstep(0.72, 0.8, flora.value_noise(u * 40, v * 110, seed + 1, 40))
    g.verts = g.verts + n * (rough * 3.0 * scale - chips * 1.6 * scale)[:, None]
    col = blend(blend("#a7a59b", "#c2bfb2", flora.fbm(u * 9, v * 14, seed + 2, 3, period_x=9)), "#84847c", chips)
    lich = smoothstep(0.55, 0.7, flora.fbm(u * 7, v * 9, seed + 3, 3, period_x=7))
    col = blend(col, "#b9bf8f", lich * 0.6)
    col = blend(col, "#d0b548", smoothstep(0.8, 0.9, flora.value_noise(u * 60, v * 90, seed + 4, 60)) * lich * 0.8)
    moss = smoothstep(0.5, 0.75, flora.fbm(u * 5, v * 6, seed + 5, 3, period_x=5)) * smoothstep(0.22, 0.02, v)
    col = blend(col, "#5e7a33", moss * 0.8)
    water_z = 327.0 * scale
    wet = smoothstep(0.80, 0.86, v) * (g.verts[:, 2] < water_z + 2)
    col = blend(col, "#6d6f62", wet * 0.6)
    parts, perches = [paint(g, col)], []
    for k in range(6):
        a = rng.uniform(0, 2 * math.pi) if k else -1.2
        rad = rng.uniform(96, 128) * scale
        size = np.array([rng.uniform(14, 22), rng.uniform(11, 16), rng.uniform(5, 7.5)]) * scale
        c = np.array([rad * math.cos(a), rad * math.sin(a), water_z - size[2] * 0.25])
        pebble = kit.uv_sphere(size, 18, 10).transformed(frame(c, rot("z", rng.uniform(0, 180))))
        tone = blend("#8f8a80", "#b8b0a0", rng.random()) * (0.8 + 0.25 * (pebble.verts[:, 2:3] > water_z))
        parts.append(paint(pebble, tone))
        perches.append(c + [0, 0, size[2]])
    wr = 158.0 * scale
    ph = np.arange(64) * 2 * math.pi / 64
    wv = np.concatenate([[[0, 0, water_z]], np.stack([wr * np.cos(ph), wr * np.sin(ph), np.full(64, water_z)], 1)])
    water = Geo(wv, tris=np.stack([np.zeros(64, int), 1 + np.arange(64), 1 + (np.arange(64) + 1) % 64], 1))
    return Geo.merge(parts), water, SimpleNamespace(water_z=water_z, radius=wr, rim_z=341.0 * scale,
                                                    rim_radius=172.0 * scale, perches=np.array(perches))


# ------------------------------------------------------------------------------------------------- materials


def materials():
    """The garden's materials by role (made once per scene): leafy, lawn, petal, ground, stone, far (hedges). All
    fade with distance once light.outdoor() has set the haze."""
    roles = ("leafy", "lawn", "petal", "ground", "stone", "far")
    if "garden.far" in bpy.data.materials:
        return {k: bpy.data.materials[f"garden.{k}"] for k in roles}
    m = dict(
        leafy=flora.shared_material("leafy"),
        lawn=kit.mat_attr_soft("garden.lawn", rough=0.45, translucent=0.26, vary=0.16, spec=0.35, patch=(0.0016, 0.2)),
        petal=flora.shared_material("petal"),
        ground=kit.mat_attr_soft("garden.ground", rough=0.95, spec=0.05, patch=(0.004, 0.18)),
        stone=kit.mat_attr_soft("garden.stone", rough=0.85, spec=0.25, bump_scale=0.35, bump_strength=0.35),
        far=kit.mat_attr_soft("garden.far", rough=0.9, spec=0.0, bump_scale=260.0, bump_strength=0.6),
    )
    for k in roles:
        light.add_haze(m[k])
    return m


# ------------------------------------------------------------------------------------------------- planting


class _Planter:
    """Builds hidden source meshes once and instances them at points."""

    def __init__(self, coll, root, seed):
        self.coll, self.root, self.seed, self.cache, self.objects, self.count = coll, root, seed, {}, [], 0

    def rng(self, *key):
        return np.random.default_rng([self.seed, *key])

    def sources(self, name, build, variants, material, key):
        """`variants` hidden objects from build(rng); made once per name."""
        if name not in self.cache:
            self.cache[name] = [kit.hide_source(build(self.rng(key, i)).to_object(f"src.{name}.{i}", self.coll, self.root, material))
                                for i in range(variants)]
        return self.cache[name]

    def strew(self, name, srcs, xy, rand, k0, scale=(0.85, 1.25), tilt=0.1, z=0.0, yaw=None):
        """Instance the variants in `srcs` at ground points xy (N, 2); rand(k) are the points' own random numbers."""
        n = len(xy)
        if not n:
            return
        which = np.minimum((rand(k0) * len(srcs)).astype(int), len(srcs) - 1)
        eul = np.stack([(rand(k0 + 1) - 0.5) * 2 * tilt, (rand(k0 + 2) - 0.5) * 2 * tilt,
                        rand(k0 + 3) * 2 * math.pi if yaw is None else yaw], 1)
        scl = scale[0] + (scale[1] - scale[0]) * rand(k0 + 4)
        pos = np.concatenate([xy, np.full((n, 1), z)], 1)
        for i, src in enumerate(srcs):
            m = which == i
            if m.any():
                self.objects.append(kit.scatter(f"{name}.{i}", src, pos[m], eul[m], scl[m], self.coll, self.root))
                self.count += int(m.sum())


def bed_local(layout, x, y):
    """Garden x, y in the bed's own frame: along it, and across it (negative is its front, the near side)."""
    cx, cy, a, b, turn = layout.bed
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    return (x - cx) * c + (y - cy) * s, -(x - cx) * s + (y - cy) * c


def bed_q(layout, x, y):
    """0 at the middle of the bed, 1 on its edge, more outside: a rounded oblong, turned."""
    xr, yr = bed_local(layout, x, y)
    return ((np.abs(xr) / layout.bed[2]) ** 3 + (np.abs(yr) / layout.bed[3]) ** 2) ** 0.5


def _ground(x, y):
    return np.stack([x, y, np.zeros(len(x))], 1)


def _flowers(P, V, name, key, builder, x, y, rand, keep, material, lod_distances, k, scale=(0.85, 1.15), variants=3,
             tilt=0.04, reach=300.0):
    """Instance one kind of flowering plant at the kept points, with a lighter mesh by distance."""
    pts = _ground(x, y)
    keep = keep & V.sees(pts, reach)
    lod = np.digitize(V.distance(pts), lod_distances)
    for lv in range(3):
        m = keep & (lod == lv)
        if m.any():
            srcs = P.sources(f"{key}.{lv}", lambda r, lv=lv: builder(r, lv), variants, material, k * 10 + lv)
            P.strew(f"{name}.{key}.{lv}", srcs, np.stack([x[m], y[m]], 1), lambda j, m=m: rand(j)[m], 3, scale=scale, tilt=tilt)


def plant_bed(P, L, V, M, season, seed, density, free, lod_distances, name):
    """The bed: Spanish lavender bushes and borage through the middle and back, pot marigolds along the front."""
    S = SEASON[season]
    bx, by, ba, bb, _ = L.bed
    box = (bx - ba * 1.1, by - ba * 1.1, bx + ba * 1.1, by + ba * 1.1)
    x, y, rand = cells(*box, 215.0, seed * 100 + 20)
    q = bed_q(L, x, y)
    _, yr = bed_local(L, x, y)
    inside = (q < 0.9) & (yr > -0.5 * bb) & (rand(2) < density) & free(x, y)
    pick = rand(5) < 0.56
    _flowers(P, V, name, "lavender", lambda r, lv: flora.spanish_lavender(r, lv, bloom=S["lavender"]), x, y, rand,
             inside & pick, M["petal"], lod_distances, 20)
    _flowers(P, V, name, "borage", lambda r, lv: flora.borage(r, lv, bloom=S["borage"]), x, y, rand, inside & ~pick,
             M["petal"], lod_distances, 21)
    x, y, rand = cells(*box, 105.0, seed * 100 + 22)
    q = bed_q(L, x, y)
    _, yr = bed_local(L, x, y)
    front = (q > 0.45) & (q < 1.0) & (yr < -0.2 * bb) & (rand(2) < 0.85 * density) & free(x, y)
    _flowers(P, V, name, "marigold", lambda r, lv: flora.pot_marigold(r, lv, bloom=S["marigold"]), x, y, rand, front,
             M["petal"], lod_distances, 22, reach=150.0)


def plant_lawn_flowers(P, L, V, M, season, seed, density, free, lawn_w, lod_distances, name):
    """Dandelions through the lawn."""
    x0, y0, x1, y1 = L.extent
    x, y, rand = cells(x0, y0, x1, y1, 380.0, seed * 100 + 25)
    keep = lawn_w(x, y) & (rand(2) < 0.5 * density * SEASON[season]["dandelion"]) & free(x, y)
    _flowers(P, V, name, "dandelion", flora.dandelion, x, y, rand, keep, M["petal"], lod_distances, 25, reach=120.0)


# ------------------------------------------------------------------------------------------------- the garden


def make_garden(season="spring", seed=1, view=None, layout=None, heroes=(), clear=(), collection=None, near=500.0,
                lod_distances=(2200.0, 5000.0), flower_lod_distances=(700.0, 4500.0), density=1.0, tree=None, include=None,
                name="garden"):
    """Build the garden and return a namespace: root, regions, tree (the apple_tree handle), house, heroes, objects,
    instances (how many were placed), layout, materials.

    season: "spring", "late_spring" (the tree's late blossom), "summer" or "autumn". seed: everything random.
    view: a garden.View (the shot's camera) to thin the planting for; None plants the whole garden at middle detail.
    layout: a Layout (dataclasses.replace(Layout(), bed=...) to move a region).
    heroes: [dict(kind, at=(x, y), ...)] full-detail plants with their foot at exact points, or dict(kind,
      head_at=(x, y, z), ...) with the flower itself at an exact point (flora.make_hero's options, plus clear=radius
      of the spot kept free round it); clear: [(x, y, radius)] spots kept free of separate plants.
    near: the radius round the camera where the lawn is separate tufts and leaves; lod_distances: where the lawn
      tiles step down a level, and flower_lod_distances: where the flowers, bushes and canes do (both as seen through
      a 35 mm lens); density scales the planting everywhere (0.5 for a quick preview).
    tree: overrides for apple_tree.make_tree (for example dict(glow=1.0, openness=0.5)). Its `detail` follows the
      camera's distance and sets only the trunk's mesh; a shot among the blossom adds apple_tree.make_branch.
    include: the parts to build, default all of PARTS.
    regions: clover_patch (center, radius), bed (center, half, turn, inside(x, y)), bean_row (a, b), birdbath
      (center, water_z, radius, rim_z, rim_radius, perches: world points on the pebbles), tree (base, handle), house
      (center, yaw).
    """
    assert season in SEASONS, season
    L = layout or Layout()
    V = view or _Everywhere()
    coll = collection or bpy.context.scene.collection
    parts = set(include) if include is not None else set(PARTS)
    assert parts <= set(PARTS), sorted(parts - set(PARTS))
    root = kit.empty(name, coll)
    M = materials()
    P = _Planter(coll, root, seed)
    S = SEASON[season]
    regions, objects = {}, [root]
    x0, y0, x1, y1 = L.extent
    tx, ty = L.tree
    spots = [(float(x), float(y), float(r)) for x, y, r in clear] + [
        (float((h.get("at") or h["head_at"])[0]), float((h.get("at") or h["head_at"])[1]), float(h.get("clear", 30.0)))
        for h in heroes]

    def free(x, y):
        ok = np.ones(len(x), bool)
        for sx, sy, sr in spots:
            ok &= np.hypot(x - sx, y - sy) > sr
        return ok

    def lawn_w(x, y):
        """True on the lawn, False off it (the bed, the foot of the tree, outside the garden)."""
        w = (bed_q(L, x, y) > 1.0) & (np.hypot(x - tx, y - ty) > 210.0)
        return w & (x > x0) & (x < x1) & (y > y0) & (y < y1)

    def clover_w(x, y):
        cx, cy, cr = L.clover_patch
        return 0.07 + 0.93 * smoothstep(1.05, 0.7, np.hypot(x - cx, y - cy) / cr)

    # ---------------------------------------------------------------- ground
    if "ground" in parts:
        step = 80.0
        gx = np.arange(x0 - 2400, x1 + 2400 + step, step)
        gy = np.arange(y0 - 1600, y1 + 4000 + step, step)
        g = kit.grid(len(gx), len(gy), lambda u, v: np.stack([gx[0] + u * (gx[-1] - gx[0]), gy[0] + v * (gy[-1] - gy[0]),
                                                              np.zeros_like(u)], -1))
        x, y = g.verts[:, 0], g.verts[:, 1]
        col = blend("#3a6220", "#679a34", flora.fbm(x / 900.0, y / 900.0, seed + 11, 3)) * np.asarray(S["green"])
        soil = smoothstep(1.04, 0.9, bed_q(L, x, y))
        col = blend(col, blend("#3d2b1e", "#5a4230", flora.value_noise(x / 150.0, y / 150.0, seed + 12)), soil)
        col = blend(col, "#33401c", smoothstep(1500.0, 300.0, np.hypot(x - tx, y - ty)) * 0.5)        # worn under the tree
        col = blend(col, "#5f8a3a", smoothstep(y1 + 300, y1 + 2500, y) * 0.8)                         # the fields beyond
        objects.append(paint(g, col).to_object(f"{name}.ground", coll, root, M["ground"], smooth=False))
        far = Geo(np.array([[-90000, -30000, -2], [90000, -30000, -2], [90000, 140000, -2], [-90000, 140000, -2]], float),
                  [[0, 1, 2, 3]])
        objects.append(paint(far, lin3("#5f8a3a")).to_object(f"{name}.fields", coll, root, M["ground"], smooth=False))

    # ---------------------------------------------------------------- lawn: tiles far, separate tufts near
    def lawn_layer(key, single, tile_count, cell_density, weight, material, k, scale=(0.85, 1.25), levels=3):
        """One kind of lawn plant: near the camera one instance per plant, beyond it tiles of `tile_count` plants."""
        tx_, ty_, rand = cells(x0, y0, x1, y1, TILE, seed * 100 + k)
        cx_, cy_ = (np.floor(tx_ / TILE) + 0.5) * TILE, (np.floor(ty_ / TILE) + 0.5) * TILE
        pts = _ground(cx_, cy_)
        raw = np.linalg.norm(pts - V.position, axis=1)
        keep = (rand(2) < weight(cx_, cy_) * density) & V.sees(pts, TILE * 1.2) & (raw >= near)
        lod = np.minimum(np.digitize(V.distance(pts), lod_distances), levels - 1)
        for lv in range(levels):
            m = keep & (lod == lv)
            if not m.any():
                continue
            cnt = max(1, int(round(tile_count * (1.0, 0.6, 0.35)[lv])))
            grow = (1.0, 1.25, 1.6)[lv]
            srcs = P.sources(f"{key}.tile{lv}", lambda r, lv=lv, cnt=cnt, grow=grow: tile(
                r, [single(r, lv) for _ in range(4)], cnt, scale=(scale[0] * grow, scale[1] * grow)), 4, material, k * 10 + lv)
            P.strew(f"{name}.{key}.tiles{lv}", srcs, np.stack([cx_[m], cy_[m]], 1), lambda j, m=m: rand(j)[m], 3,
                    scale=(1.0, 1.0), tilt=0.0, yaw=np.floor(rand(6)[m] * 4) * (math.pi / 2))
        if not isinstance(V, View) or near <= 0:
            return
        # separate plants near the camera: the plants of the tiles left out above
        c = 1.0 / math.sqrt(cell_density)
        px, py = V.position[0], V.position[1]
        x, y, rand = cells(max(x0, px - near - TILE), max(y0, py - near - TILE), min(x1, px + near + TILE),
                           min(y1, py + near + TILE), c, seed * 100 + k + 50)
        if not len(x):
            return
        tcx, tcy = (np.floor(x / TILE) + 0.5) * TILE, (np.floor(y / TILE) + 0.5) * TILE
        inner = np.linalg.norm(_ground(tcx, tcy) - V.position, axis=1) < near
        m = inner & (rand(2) < weight(x, y) * density) & free(x, y) & V.sees(_ground(x, y), 60.0)
        if m.any():
            srcs = P.sources(f"{key}.single", lambda r: single(r, 0), 6, material, k * 10 + 9)
            P.strew(f"{name}.{key}.near", srcs, np.stack([x[m], y[m]], 1), lambda j, m=m: rand(j)[m], 3, scale=scale)

    green = S["green"]
    if "lawn" in parts:
        grass_w = lambda x, y: lawn_w(x, y) * (1.0 - 0.8 * smoothstep(0.3, 0.9, clover_w(x, y)))   # thin where clover rules
        lawn_layer("grass", tinted(flora.lawn_tuft, green), 36, 0.010, grass_w, M["lawn"], 1)
        # taller grass along the hedge and round the foot of the tree
        x, y, rand = cells(x0, y0, x1, y1, 120.0, seed * 100 + 3)
        edge = np.maximum(smoothstep(y1 - 900, y1 - 100, y), smoothstep(520.0, 230.0, np.hypot(x - tx, y - ty)))
        m = lawn_w(x, y) & (rand(2) < edge * density) & free(x, y) & V.sees(_ground(x, y), 100.0)
        lod = np.digitize(V.distance(_ground(x, y)), lod_distances)
        for lv in range(3):
            mm = m & (lod == lv)
            if mm.any():
                srcs = P.sources(f"meadow{lv}", lambda r, lv=lv: tinted(flora.meadow_tuft, green)(r, lv), 4, M["lawn"], 30 + lv)
                P.strew(f"{name}.meadow{lv}", srcs, np.stack([x[mm], y[mm]], 1), lambda j, mm=mm: rand(j)[mm], 3)
    if "clover" in parts:
        cw = lambda x, y: lawn_w(x, y) * clover_w(x, y)
        lawn_layer("clover leaves", tinted(flora.white_clover_leaf, green), 110, 0.032, cw, M["leafy"], 5, scale=(0.8, 1.3),
                   levels=2)
        if S["clover"]:
            lawn_layer("clover heads", flora.white_clover_head, 8, 0.0024, lambda x, y: cw(x, y) * S["clover"], M["petal"], 6,
                       scale=(0.9, 1.2), levels=2)
    cx, cy, cr = L.clover_patch
    regions["clover_patch"] = SimpleNamespace(center=np.array([cx, cy, 0.0]), radius=cr)

    # ---------------------------------------------------------------- the bed and the lawn's flowers
    bx, by, ba, bb, bturn = L.bed
    regions["bed"] = SimpleNamespace(center=np.array([bx, by, 0.0]), half=(ba, bb), turn=bturn,
                                     inside=lambda x, y: bed_q(L, np.asarray(x, float), np.asarray(y, float)) < 1.0)
    if "bed" in parts:
        plant_bed(P, L, V, M, season, seed, density, free, flower_lod_distances, name)
    if "flowers" in parts:
        plant_lawn_flowers(P, L, V, M, season, seed, density, free, lawn_w, flower_lod_distances, name)

    # ---------------------------------------------------------------- beans, birdbath
    (ax, ay), (bx2, by2) = L.bean_row
    regions["bean_row"] = SimpleNamespace(a=np.array([ax, ay, 0.0]), b=np.array([bx2, by2, 0.0]))
    if "beans" in parts:
        length = math.hypot(bx2 - ax, by2 - ay)
        mid = np.array([(ax + bx2) / 2, (ay + by2) / 2, 0.0])
        if V.sees(mid[None], length / 2 + 500.0)[0]:
            lod = int(np.digitize(V.distance(mid[None])[0], flower_lod_distances))
            g = flora.bean_row(P.rng(40), length=length, season=season, lod=lod)
            objects.append(g.to_object(f"{name}.beans", coll, root, M["leafy"],
                                       matrix=frame(mid, rot("z", math.degrees(math.atan2(by2 - ay, bx2 - ax))))))
    wx, wy = L.birdbath
    stone, water, info = birdbath(P.rng(41))
    Mb = frame([wx, wy, 0.0], rot("z", 25.0))
    regions["birdbath"] = SimpleNamespace(center=np.array([wx, wy, 0.0]), water_z=info.water_z, radius=info.radius,
                                          rim_z=info.rim_z, rim_radius=info.rim_radius, perches=kit.apply(Mb, info.perches))
    if "birdbath" in parts:
        objects.append(stone.to_object(f"{name}.birdbath", coll, root, M["stone"], matrix=Mb))
        objects.append(water.to_object(f"{name}.birdbath.water", coll, root, kit.mat_cornea(f"{name}.water", ior=1.33),
                                       smooth=False, matrix=Mb))

    # ---------------------------------------------------------------- the tree
    handle = None
    if "tree" in parts:
        dt = float(V.distance(np.array([[tx, ty, 430.0]]))[0])
        opts = dict(season=season, seed=seed * 7 + 3, detail="bee" if dt < 260 else "near" if dt < 1600 else "far",
                    entrance_azimuth=math.degrees(math.atan2(L.tree_faces[1] - ty, L.tree_faces[0] - tx)),
                    ground_z=26.0)
        opts.update(tree or {})
        handle = apple_tree.make_tree(coll, location=(tx, ty, 0.0), **opts)
        handle.root.parent = root
        for mname in (f"{handle.name}.bark", f"{handle.name}.foliage", f"{handle.name}.twig"):
            light.add_haze(bpy.data.materials[mname])
        objects += handle.objects
    regions["tree"] = SimpleNamespace(base=np.array([tx, ty, 0.0]), handle=handle)

    # ---------------------------------------------------------------- the house, the hedge, far trees
    hx, hy = L.house
    regions["house"] = SimpleNamespace(center=np.array([hx, hy, 0.0]), yaw=L.house_yaw)
    hs = None
    if "house" in parts:
        hs = house.make_house(coll, location=(hx, hy, 0.0), yaw=L.house_yaw, seed=seed * 7 + 5)
        hs.parent = root
        objects.append(hs)
    if "hedge" in parts:
        geos = []
        tones = (("#234a22", "#5f913c"), ("#2c5a2c", "#7da548"), ("#2a5536", "#5c9458"), ("#3a6426", "#93b04e"))
        far_tones = (("#3f6f4a", "#86ad72"), ("#4a7a44", "#9bbb6e"), ("#3a6a55", "#7fa98a"))
        leafy = {}                                                                   # tone -> clumps of leaves to lay over the mounds

        def clothe(geo, key, tone, count, size, r):
            """Lay `count` leaf clumps of about `size` over a mound, and darken the mound under them."""
            pts, nrm, _ = kit.sample_surface(geo, count, r)
            geo.attrs["col"][:, :3] *= 0.85
            rec = leafy.setdefault(key, dict(tone=tone, pts=[], dirs=[], scl=[], spin=[]))
            rec["pts"].append(pts - nrm * size * 0.15)
            rec["dirs"].append(unit(nrm + np.array([0, 0, 0.35]) + r.normal(size=(count, 3)) * 0.3))
            rec["scl"].append(size / 70.0 * r.uniform(0.8, 1.3, count))
            rec["spin"].append(r.uniform(0, 2 * math.pi, count))
        m = 330.0                                                                    # the hedge stands this far outside the lawn
        corners = [(x0 - m, y1 + m), (x1 + m, y1 + m), (x1 + m, y0 - m), (x0 - m, y0 - m)]
        k = 0
        for e in range(4):                                                           # a clipped hedge of mixed shrubs, all round
            a, b = np.array(corners[e]), np.array(corners[(e + 1) % 4])
            length, t = float(np.linalg.norm(b - a)), 0.0
            while t < length:
                r = P.rng(42, k)                                                     # each shrub from its own number: the
                rad = r.uniform(330.0, 470.0)                                        # same hedge whatever the camera sees
                c = np.array([*(a + (b - a) * t / length + r.uniform(-60, 60, 2)), rad * 0.45])
                if V.sees(c[None], rad * 1.5)[0]:
                    geos.append(flora.bush(r, rad, tone=tones[k % 4], segments=40, rings=22).transformed(frame(c)))
                    clothe(geos[-1], k % 4, tones[k % 4], int(300 * density), 75.0, r)
                t += rad * r.uniform(1.05, 1.35)
                k += 1
        for k in range(64):                                                          # round trees in the country round about
            r = P.rng(43, k)
            if k < 26:                                                               # beyond the far hedge, toward the house
                c = np.array([x0 - 5000.0 + (x1 - x0 + 10000.0) * (k + r.uniform(0, 1)) / 26, y1 + r.uniform(5000, 10000), 0.0])
            else:                                                                    # and thinly on the other three sides
                side, f, out = (k - 26) % 3, r.uniform(0, 1), r.uniform(5000, 10500)
                c = np.array([(x0 - out, y0 + (y1 - y0) * f, 0.0), (x1 + out, y0 + (y1 - y0) * f, 0.0),
                              (x0 + (x1 - x0) * f, y0 - out, 0.0)][side])
            rad = r.uniform(500.0, 850.0)                                           # low enough to stay under a words band
            tone = far_tones[k % 3]
            by_house = np.hypot(c[0] - hx, c[1] - hy) < 2600.0 or (abs(c[0] - hx) < 2600.0 and c[1] < hy)   # keep its garden side open
            if by_house or not V.sees(c[None] + [0, 0, rad], rad * 2.5)[0]:
                continue
            geos.append(flora.round_tree(r, rad, tone=tone).transformed(frame(c)))
            clothe(geos[-1], 4 + k % 3, tone, int(600 * density), 0.15 * rad, r)
        if geos:
            objects.append(Geo.merge(geos).to_object(f"{name}.hedge", coll, root, M["far"]))
        for key in sorted(leafy):
            rec = leafy[key]
            srcs = P.sources(f"clump.{key}", lambda r, tone=rec["tone"]: flora.leaf_clump(r, 70.0, tone), 3, M["far"], 60 + key)
            pts, dirs, scl, spin = (np.concatenate(rec[n]) for n in ("pts", "dirs", "scl", "spin"))
            eul = flora.eulers_for(dirs, spin)
            for i, src in enumerate(srcs):
                objects.append(kit.scatter(f"{name}.leaves.{key}.{i}", src, pts[i::3], eul[i::3], scl[i::3], coll, root))
            P.count += len(pts)

    # ---------------------------------------------------------------- hero plants at exact points
    made = []
    for i, h in enumerate(heroes):
        h = dict(h)
        kind, at = h.pop("kind"), h.pop("at", None)
        h.pop("clear", None)
        if at is not None:
            h["location"] = (at[0], at[1], at[2] if len(at) > 2 else 0.0)
        made.append(flora.make_hero(kind, coll, seed=h.pop("seed", seed * 31 + i), name=h.pop("name", f"hero.{kind}.{i}"), **h))
    objects += P.objects + made
    return SimpleNamespace(root=root, regions=regions, tree=handle, house=hs, heroes=made, objects=objects,
                           instances=P.count, layout=L, materials=M)
