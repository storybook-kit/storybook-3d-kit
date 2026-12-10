"""Crowds of honeybees: thousands of instanced crowd bees placed by seeded rules, and the small rings of individually
built bees that stand round a hero (the Queen's attendants, the sisters round a dancer).

    patch = Patch(origin, u_axis, v_axis, (width, height))          # a flat region of a comb face, a board, bark
    obs = comb_crowd(collection, patch, 3000, seed=4, keep_out=[(u, v, radius)])
    rows = fanning_rows(collection, patch, rows=2, per_row=9, seed=2)
    sky = sky_stream(collection, entrance, 400, seed=3)
    ring = attendants(queen_root, n=8, seed=1)
    roots, drop, clear = court(collection, queen_root)              # a court that reads from across the page

A crowd is a handful of pose variants (`sources`), each built once at level of detail 2 by `bee.crowd_source` and
instanced through geometry nodes (`core.scatter`), with a seeded heading, size and tint per bee, so several thousand
cost little more memory than the handful. Units are bee units. Every random choice comes from the seed given.

Placement helpers: `Patch` (a rectangle on a plane), `scatter_points` (random points with a minimum spacing and
keep-out regions), the facing rules `facing_toward`, `facing_along`, `facing_random`, and `place` (instance sources
at points with headings on a surface) / `place_flying`; `without_fuzz` (sources for a crowd too small for fuzz).
Rings: `ring`, `attendants` and `watchers` stand close round a hero; `court` builds the Queen's attendants to read
from across a page, where `court_layout` puts them (numbers only, nothing built), and says where a crowd round them
must keep clear (`court_clear`, a test of world points that sets.cutaway.crowd takes as a keep_out as it is).
"""
import math
from typing import NamedTuple

import bpy
import numpy as np

from .. import core as kit
from ..core import unit
from . import bee

COMB_POSES = [
    # (pose, weight): house bees standing, walking, heads down in cells, wings a little open
    (bee.pose("stand"), 3.0),
    (bee.pose("stand", head_turn=22.0, antenna_perk=8.0), 2.0),
    (bee.pose("walk"), 2.5),
    (bee.pose("walk", stride=-0.85, head_turn=-10.0), 2.5),
    (bee.pose("perch", head_turn=-16.0, head_nod=6.0), 1.5),
    (bee.pose("stand", pitch=-14.0, head_nod=26.0, abdomen_curl=-16.0, antenna_fwd=30.0), 2.0),   # head in a cell
]
WATCH_POSES = [(bee.pose("attend"), 2.0), (bee.pose("attend", head_tilt=8.0, antenna_perk=6.0), 1.0),
               (bee.pose("stand", antenna_fwd=25.0), 1.0)]
FAN_POSES = [(bee.pose("fan"), 1.0), (bee.pose("fan", pitch=-13.0, wing_arc=(-14.0, 66.0)), 1.0),
             (bee.pose("fan", head_turn=9.0, abdomen_curl=-25.0), 1.0)]
FLY_POSES = [(bee.pose("fly"), 2.0), (bee.pose("fly", pitch=14.0, leg_tuck=0.6), 1.0),
             (bee.pose("fly", roll=14.0, head_turn=-8.0), 1.0), (bee.pose("fly", roll=-12.0, pitch=2.0, leg_tuck=0.75), 1.0)]


class Patch:
    """A flat rectangle of a surface. origin: its lower-left corner (world); u_axis, v_axis: the directions of its
    two sides (made unit and square to each other); size: (width, height). Its normal is u x v. Points on it are
    (u, v) with 0 <= u <= width, 0 <= v <= height."""

    def __init__(self, origin, u_axis, v_axis, size):
        self.origin = np.asarray(origin, np.float64)
        self.u = unit(u_axis)
        v = np.asarray(v_axis, np.float64)
        self.v = unit(v - self.u * np.dot(v, self.u))
        self.normal = np.cross(self.u, self.v)
        self.size = (float(size[0]), float(size[1]))

    def point(self, uv):
        uv = np.asarray(uv, np.float64)
        return self.origin + uv[..., :1] * self.u + uv[..., 1:2] * self.v

    def uv(self, world):
        d = np.asarray(world, np.float64) - self.origin
        return np.stack([d @ self.u, d @ self.v], -1)

    def direction(self, duv):
        """A world direction from an in-plane (du, dv)."""
        duv = np.asarray(duv, np.float64)
        return duv[..., :1] * self.u + duv[..., 1:2] * self.v


def _kept_out(uv, keep_out):
    out = np.zeros(len(uv), bool)
    for k in keep_out:
        if callable(k):
            out |= np.asarray(k(uv), bool)
        elif len(k) == 3:                                                           # a circle (u, v, radius)
            out |= np.hypot(uv[:, 0] - k[0], uv[:, 1] - k[1]) < k[2]
        else:                                                                       # a box (u0, v0, u1, v1)
            out |= (uv[:, 0] > k[0]) & (uv[:, 1] > k[1]) & (uv[:, 0] < k[2]) & (uv[:, 1] < k[3])
    return out


def scatter_points(rng, size, count, spacing, keep_out=(), margin=0.0, density=None, tries=40):
    """Up to `count` random points in a (width, height) rectangle, no two closer than `spacing`, none inside a
    keep-out region: a circle (u, v, radius), a box (u0, v0, u1, v1) or a function of an (N, 2) array returning a
    mask. density: an optional function of (N, 2) -> 0..1, the chance a candidate is kept (thin a crowd toward its
    edge). Returns (N, 2); N is less than count when the region is full."""
    w, h = size
    cell = spacing / math.sqrt(2.0)
    nx, ny = int(w / cell) + 1, int(h / cell) + 1
    grid = -np.ones((nx, ny), np.int64)
    pts = []
    for _ in range(tries):
        need = count - len(pts)
        if need <= 0:
            break
        cand = np.stack([rng.uniform(margin, w - margin, need * 3), rng.uniform(margin, h - margin, need * 3)], 1)
        ok = ~_kept_out(cand, keep_out)
        if density is not None:
            ok &= rng.random(len(cand)) < np.asarray(density(cand))
        for p in cand[ok]:
            i, j = int(p[0] / cell), int(p[1] / cell)
            near = grid[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3].ravel()
            near = near[near >= 0]
            if len(near) and (np.hypot(*(np.array([pts[k] for k in near]) - p).T) < spacing).any():
                continue
            grid[i, j] = len(pts)
            pts.append(p)
            if len(pts) >= count:
                break
    return np.array(pts).reshape(-1, 2)


def facing_toward(points, target, rng=None, jitter=0.0):
    """Headings (N, 3) from each point toward a world point, with a seeded spread of up to `jitter` degrees."""
    d = unit(np.asarray(target, np.float64) - np.asarray(points, np.float64))
    return _jitter(d, rng, jitter)


def facing_along(direction, count, rng=None, jitter=0.0, both_ways=False):
    """The same heading for everyone (along the comb, up the bark), spread by `jitter` degrees; both_ways turns a
    seeded half of them round."""
    d = np.tile(unit(direction), (count, 1))
    if both_ways and rng is not None:
        d = d * np.where(rng.random(count) < 0.5, 1.0, -1.0)[:, None]
    return _jitter(d, rng, jitter)


def facing_random(count, rng, normal=(0, 0, 1)):
    """Seeded headings in every direction of the plane with this normal."""
    n = unit(normal)
    a = unit(np.cross(n, [0.3, 0.5, 0.81]))
    b = np.cross(n, a)
    t = rng.uniform(0, 2 * np.pi, count)
    return np.cos(t)[:, None] * a + np.sin(t)[:, None] * b


def _jitter(d, rng, degrees):
    if rng is None or not degrees:
        return d
    k = np.radians(degrees) * rng.uniform(-1, 1, len(d))
    axis = unit(np.cross(d, rng.normal(size=d.shape)) + 1e-9)
    return unit(d * np.cos(k)[:, None] + np.cross(axis, d) * np.sin(k)[:, None])


def _eulers(R):
    """XYZ Euler angles (radians) of rotation matrices (N, 3, 3), as the instancer reads them."""
    b = -np.arcsin(np.clip(R[:, 2, 0], -1, 1))
    a = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    c = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    return np.stack([a, b, c], 1)


def surface_frames(normals, headings):
    """Rotation matrices (N, 3, 3) for bees standing on a surface: columns are left, back and the normal."""
    n = unit(np.broadcast_to(np.asarray(normals, np.float64), np.shape(headings)))
    f = np.asarray(headings, np.float64)
    f = unit(f - n * (f * n).sum(1, keepdims=True))
    return np.stack([np.cross(-f, n), -f, n], 2)


def flying_frames(headings, rng=None, bank=0.0):
    """Rotation matrices (N, 3, 3) for bees flying along their headings, world +Z up, with a seeded bank."""
    f = unit(headings)
    up = np.array([0.0, 0.0, 1.0]) - f * f[:, 2:3]
    up = unit(up)
    if rng is not None and bank:
        k = np.radians(bank) * rng.uniform(-1, 1, len(f))
        up = unit(up * np.cos(k)[:, None] + np.cross(f, up) * np.sin(k)[:, None])
    return np.stack([np.cross(-f, up), -f, up], 2)


def tints(rng, count, value=(0.86, 1.08), hue=0.5):
    """Seeded per-bee colour multipliers (N, 4): a little darker or lighter, a little deeper or paler amber."""
    v = rng.uniform(value[0], value[1], count)
    h = rng.uniform(-hue, hue, count)
    rgb = np.stack([v * (1 + 0.02 * h), v * (1 - 0.10 * h), v * (1 - 0.30 * h)], 1)
    return np.concatenate([np.clip(rgb, 0, 1.5), np.ones((count, 1))], 1)


def sources(collection, poses, seed, name="crowd", mats=None, pollen=0.0, pellets=None):
    """Build one crowd bee per (pose, weight) as hidden instancing sources. Returns ([objects per variant],
    weights). The sources share one set of materials (pass `mats` to share them between several crowds)."""
    mats = mats or bee.crowd_materials(name)
    out = [bee.crowd_source(collection, p, seed * 100 + i, pollen=pollen, pellets=pellets, name=f"{name}.{i}", mats=mats)
           for i, (p, _w) in enumerate(poses)]
    return out, np.array([w for _p, w in poses], np.float64)


def _instance(name, variants, weights, positions, R, rng, collection, scale=(0.93, 1.06)):
    """Instance the variants at positions with rotations R; a seeded variant, size and tint for each bee."""
    n = len(positions)
    if n == 0:
        return []
    pick = rng.choice(len(variants), size=n, p=weights / weights.sum())
    scl = rng.uniform(scale[0], scale[1], n)
    tint = tints(rng, n)
    eul = _eulers(R)
    obs = []
    for k, objs in enumerate(variants):
        m = pick == k
        if not m.any():
            continue
        for src in objs:
            ob = kit.scatter(f"{name}.at.{k}.{src.name.rsplit('.', 1)[-1]}", src, positions[m], eul[m], scl[m], collection)
            ob.data.attributes.new("tint", "FLOAT_COLOR", "POINT").data.foreach_set("color", tint[m].astype(np.float32).ravel())
            ob.visible_shadow = src.visible_shadow
            bee._rigid([ob])
            obs.append(ob)
    return obs


def place(collection, variants, weights, points, normals, headings, rng, name="crowd", scale=(0.93, 1.06), centre=0.0):
    """Instance crowd sources standing at world `points` on a surface with `normals` (one or N), facing `headings`.
    A point is where a bee's thorax stands; centre=1.0 puts the middle of her body there instead (her thorax one
    unit ahead), which packs a scattered crowd more evenly."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    R = surface_frames(normals, headings)
    return _instance(name, variants, weights, points - R[:, :, 1] * centre, R, rng, collection, scale)


def place_flying(collection, variants, weights, points, headings, rng, name="sky", bank=12.0, scale=(0.93, 1.06)):
    """Instance flying crowd sources at world `points`, flying along `headings`."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    return _instance(name, variants, weights, points, flying_frames(headings, rng, bank), rng, collection, scale)


def comb_crowd(collection, patch, count, seed=1, spacing=3.8, keep_out=(), toward=None, toward_radius=None,
               along=None, jitter=25.0, density=None, poses=None, name="housebees", mats=None):
    """House bees over a patch of comb: `count` bees (fewer if they do not fit at this spacing) at seeded places,
    outside the keep-out regions (see scatter_points; in the patch's own (u, v)).

    Facing: along=(du, dv) makes them all head that way along the comb (both ways, spread by `jitter` degrees);
    otherwise every direction. toward=(u, v) turns those within toward_radius (all, if None) to face that point: the
    sisters round a dancer, the hive turning toward the Queen. Returns the instancing objects."""
    rng = np.random.default_rng([seed, 1])
    uv = scatter_points(rng, patch.size, count, spacing, keep_out, density=density)
    pts = patch.point(uv)
    n = len(uv)
    if along is not None:
        head = facing_along(patch.direction(along), n, rng, jitter, both_ways=True)
    else:
        head = facing_random(n, rng, patch.normal)
    if toward is not None and n:
        t = np.asarray(toward, np.float64)
        d = np.hypot(*(uv - t).T)
        near = d < (toward_radius if toward_radius is not None else np.inf)
        aim = facing_toward(pts, patch.point(t), rng, jitter * 0.5)
        fade = np.clip((toward_radius - d) / (0.35 * toward_radius), 0, 1)[:, None] if toward_radius else 1.0
        head = np.where(near[:, None], unit(aim * fade + head * (1 - fade) + 1e-9), head)
    variants, weights = sources(collection, poses or COMB_POSES, seed, name, mats)
    return place(collection, variants, weights, pts, patch.normal, head, rng, name, centre=1.0)


def fanning_rows(collection, patch, rows=2, per_row=8, seed=1, heading=(0.0, 1.0), start=(0.0, 0.0), pitch=4.6,
                 row_gap=6.4, stagger=0.5, jitter=6.0, name="fanners", mats=None):
    """Rows of house bees fanning, wings a blur, all facing `heading` (du, dv) in the patch, shoulder to shoulder
    across it. start: (u, v) of the first bee of the first row; pitch: the spacing along a row; rows step back by
    row_gap against the heading, every other row shifted by `stagger` of the pitch."""
    rng = np.random.default_rng([seed, 2])
    h = unit(np.array([heading[0], heading[1]], np.float64))
    side = np.array([h[1], -h[0]])
    uv = []
    for r in range(rows):
        for k in range(per_row):
            uv.append(np.asarray(start) + side * (k + (stagger if r % 2 else 0.0)) * pitch - h * r * row_gap
                      + rng.uniform(-0.35, 0.35, 2))
    uv = np.array(uv)
    head = facing_along(patch.direction(h), len(uv), rng, jitter)
    variants, weights = sources(collection, FAN_POSES, seed, name, mats)
    return place(collection, variants, weights, patch.point(uv), patch.normal, head, rng, name)


def sky_stream(collection, entrance, count, seed=1, direction=(1.0, -0.2, 0.35), length=600.0, spread=0.32,
               near=12.0, jitter=14.0, pollen=0.5, name="foragers", mats=None):
    """Foragers flying home: `count` bees in a cone that opens away from `entrance` (a world point) along
    `direction`, out to `length`, half-angle `spread` (radians), all heading for the entrance. More of them far away
    than near. About half carry yellow pellets when pollen > 0. Returns the instancing objects."""
    rng = np.random.default_rng([seed, 3])
    axis = unit(direction)
    a = unit(np.cross(axis, [0.0, 0.0, 1.0]))
    b = np.cross(a, axis)
    t = near + (length - near) * rng.random(count) ** 0.6
    r = spread * t * np.sqrt(rng.random(count))
    ang = rng.uniform(0, 2 * np.pi, count)
    pts = np.asarray(entrance, np.float64) + axis * t[:, None] + (np.cos(ang) * r)[:, None] * a + (np.sin(ang) * r * 0.6)[:, None] * b
    head = facing_toward(pts, entrance, rng, jitter)
    mats = mats or bee.crowd_materials(name)
    plain, w = sources(collection, FLY_POSES, seed, name, mats)
    if pollen > 0:
        laden, w2 = sources(collection, FLY_POSES[:2], seed + 7, f"{name}.laden", mats, pollen=pollen)
        plain, w = plain + laden, np.concatenate([w, w2 * (w.sum() / w2.sum())])
    return place_flying(collection, plain, w, pts, head, rng, name)


def _surface_of(root):
    """A standing bee's surface frame from what make_bee recorded: point under her thorax, left, back, normal."""
    info = bee.rig(root)
    n = info["normal"]
    back = np.asarray(info["matrix"][:3, 1], np.float64)
    back = unit(back - n * np.dot(back, n))
    return info, info["location"], np.cross(back, n), back, n


def ring(collection, centre_root, n=6, seed=1, gap=3.3, arc=(0.0, 360.0), touch=0.6, lod=1, kind="worker",
         pose="attend", expressions=("neutral", "approving", "warm_smile"), name="sister", loose=0.7, **bee_args):
    """n bees standing round another on the same surface, in a loose ring that follows her outline `gap` away,
    each facing her, heads level. arc: the part of the ring used, in degrees from straight ahead of her, turning to
    her left (0..360 is all round; (60, 300) leaves her path ahead clear). touch: the share of them whose antennae
    reach her body. Returns their roots."""
    rng = np.random.default_rng([seed, 4])
    info, loc, left, back, nrm = _surface_of(centre_root)
    s = info["scale"]
    body = info["body"]
    head_y, tail_y = -2.2 * s, (0.95 + 2.0 * body.abd_r[1]) * s                     # her outline along her own axis
    mid, half = 0.5 * (head_y + tail_y), 0.5 * (tail_y - head_y)
    a0, a1 = arc
    full = abs((a1 - a0) - 360.0) < 1e-6
    angles = a0 + (a1 - a0) * (np.arange(n) + (0.5 if full else 0.0)) / (n if full else max(n - 1, 1))
    angles = angles + rng.uniform(-0.3, 0.3, n) * (a1 - a0) / max(n, 1) * loose
    roots = []
    for i, ang in enumerate(angles):
        t = math.radians(ang)
        g = gap + rng.uniform(-0.2, 1.0) * loose
        # a point of the outline (an ellipse round her axis) and the same point pushed out by the gap
        ex, ey = (0.95 * s) * math.sin(t), mid - half * math.cos(t)
        out = unit(np.array([math.sin(t) / (0.95 * s), -math.cos(t) / half]))
        px, py = ex + out[0] * g, ey + out[1] * g
        p = loc + left * px + back * py
        axis_y = float(np.clip(py, head_y + 0.9 * s, tail_y - 0.8 * s))
        aim = loc + back * axis_y                                                    # the nearest point of her axis
        target = loc + back * (0.75 * axis_y + 0.25 * ey) + left * (0.6 * ex) + nrm * (info["ground"] * s * 0.95)
        ps = bee.pose(pose, head_nod=float(rng.uniform(-3.0, 2.0)), head_turn=float(rng.uniform(-6, 6)),
                      pitch=float(rng.uniform(2.0, 5.0)))
        if rng.random() < touch:
            ps["antenna_target"] = target
        roots.append(bee.make_bee(collection, kind, ps, expressions[i % len(expressions)], seed=seed * 50 + i, lod=lod,
                                  location=p, normal=nrm, heading=aim - p, name=f"{name}.{i}", **bee_args))
    return roots


def attendants(queen_root, n=8, seed=1, collection=None, lod=1, feed=2, touch=0.65, gap=3.2, name="attendant",
               **bee_args):
    """The Queen's court: n (6 to 10) workers in a loose ring round her on the same surface, facing her, heads level
    (nobody bows); about two thirds touch her with their antennae, and `feed` of them (one or two) stand at her head:
    the first mouth to mouth with her, passing food, with a drop of it between them, the second a step back waiting
    her turn. lod and bee_args (fuzz_density, ...) go to make_bee for every attendant. Returns (roots, drops)."""
    collection = collection or bpy.context.scene.collection
    rng = np.random.default_rng([seed, 5])
    info, loc, left, back, nrm = _surface_of(queen_root)
    feed = int(min(feed, 2, n))
    roots = ring(collection, queen_root, n - feed, seed, gap=gap, arc=(52.0, 308.0) if feed else (0.0, 360.0),
                 touch=touch, lod=lod, name=name, **bee_args)
    drops = []
    mouth = bee.mouth_point(queen_root)
    fwd = -back
    for k in range(feed):
        side = (1.0 if k == 0 else -1.0) * (1.0 if feed > 1 else 0.3)
        d = unit(fwd * math.cos(math.radians(24.0 * side)) + left * math.sin(math.radians(24.0 * side)))
        wscale = bee.design_for("worker", seed * 50 + 40 + k)["size"]
        if k > 0:                                                                   # the second waits her turn, a step back
            p = loc + (mouth - loc - nrm * np.dot(mouth - loc, nrm)) + d * (2.3 * wscale + 2.2)
            ps = bee.pose("attend", antenna_target=mouth + d * 0.6, pitch=4.0, head_nod=-2.0)
            roots.append(bee.make_bee(collection, "worker", ps, "approving", seed=seed * 50 + 40 + k, lod=lod, location=p,
                                      normal=nrm, heading=-d, name=f"{name}.feed.{k}", **bee_args))
            continue
        p = loc + (mouth - loc - nrm * np.dot(mouth - loc, nrm)) + d * (2.3 * wscale + 0.42)
        ps = bee.pose("pass_nectar", pitch=4.0, head_nod=-2.0)
        r = bee.make_bee(collection, "worker", ps, dict(smile=0.5, mouth_open=0.6, eye_open=0.8), seed=seed * 50 + 40 + k,
                         lod=lod, location=p, normal=nrm, heading=-d, name=f"{name}.feed.{k}", **bee_args)
        roots.append(r)
        drops.append(bee.nectar_drop(collection, queen_root, r, radius=0.13, name=f"{name}.drop.{k}"))
    return roots, drops


# The court's shape (court_layout, court_clear), in bee units unless marked.
COURT_SIDES = ((0.04, 0.37, 0.69, 1.0), (0.16, 0.56, 0.93))   # where along her left and her right flank each of the
                                                              # ring stands: 0 beside her head .. 1 beside her tail
COURT_ARC = (46.0, 150.0)       # the part of her outline the ring stands along, in degrees from straight ahead of
                                # her (0) to straight behind (180): it stops short of her tail, so the comb behind
                                # it, the cell she lays into, stays open
COURT_TOUCH = 0.7               # the share of the ring whose antennae reach her (the rest stand a little further off)
MOUTH_REACH = 2.3               # how far the point under a worker's thorax is from her mouth, times her size
COURT_FEEDERS = ((24.0, 0.5), (-50.0, 3.4))   # the two at her head: degrees round from straight ahead of her (to
                                # her left), and units past mouth to mouth; the first feeds her, the second, further
                                # off, waits her turn
HALF_ATTENDANT = 3.4            # half an attendant's length, at scale 1
HALF_HOUSE_BEE = 3.1            # half the length of a house bee in a crowd round the court
COURT_OPEN = 3.0                # how far past the tip of her abdomen the comb is kept open
COURT_SIDE = 4.0                # room kept along her flanks past her half width, besides the margin


class Placement(NamedTuple):
    """Where one of the Queen's court stands and how (court_layout): make_bee's arguments for a worker, and what she
    does."""
    name: str
    pose: dict
    expression: object          # a preset name or a dictionary
    seed: int
    location: np.ndarray        # the point of the surface under her thorax
    normal: np.ndarray          # the surface's normal: the Queen's
    heading: np.ndarray         # the direction she faces
    scale: float
    touch: bool                 # her antennae reach the Queen
    feeds: bool                 # she passes food mouth to mouth with the Queen


class Court(NamedTuple):
    """What court builds. roots: the court's bees, the ring and then the two at her head; drop: the drop of food
    between the Queen's mouth and the feeder's ('<name>.drop'), not among the roots; clear: court_clear's test."""
    roots: list
    drop: object
    clear: object


class QueenFrame(NamedTuple):
    """The Queen on her surface, as she is now: loc (the point under her thorax), normal, scale, back (toward her
    tail, along the surface) and left (unit vectors), head_y and tail_y (where her outline reaches along `back`,
    from loc) and wide (her outline's half width across `back`)."""
    loc: np.ndarray
    normal: np.ndarray
    scale: float
    back: np.ndarray
    left: np.ndarray
    head_y: float
    tail_y: float
    wide: float


def _queen_frame(queen_rig):
    """The Queen's frame on her surface (QueenFrame) from her rig as she is now. Raises TypeError for anything but
    a rig dict (her root, say)."""
    if not isinstance(queen_rig, dict):
        raise TypeError(f"expected a rig (bee.rig(root)), got {type(queen_rig).__name__}")
    M = bee.world_matrix(queen_rig)
    loc, nrm, s = queen_rig["location"], queen_rig["normal"], queen_rig["scale"]
    back = kit.unit(M[:3, 1] - nrm * (M[:3, 1] @ nrm))
    left = np.cross(back, nrm)
    ry = float(queen_rig["body"].abd_r[1])
    head_y = float((bee.body_point(queen_rig, "head", (0.0, -bee.HEAD_R[1], 0.0)) - loc) @ back)
    tail_y = float((bee.body_point(queen_rig, "abdomen", (0.0, ry, 0.0)) - loc) @ back)
    return QueenFrame(loc, nrm, s, back, left, head_y, tail_y, 1.0 * s)


def court_layout(queen_rig, sides=COURT_SIDES, gap=4.2, seed=3, scale=0.95, name="attendant"):
    """Where the Queen's court stands, to read from across a page (attendants is the close-up ring), worked out from
    numbers and building nothing: workers in a loose ring round her on the same surface, every one facing her with
    her head level, a clear strip of comb between their faces and her flank that their antennae reach across (`gap`
    units from her outline to the point under each one's thorax; about COURT_TOUCH of them touch her); two more at
    her head, the first mouth to mouth with her passing food, the second a step back waiting her turn. The comb
    behind her tail is left open, so the cell she is laying into shows.

    queen_rig: her rig as she is now, a dict: bee.rig(root) (lengthen included), or for a queen not built
    bee.stretched(bee.placed(...)._asdict(), along) (bee.placed(...)._asdict() if she will not be lengthened).
    sides: for her left and her right, where along that flank each of the ring stands (0 beside her head .. 1
    beside her tail). scale: the workers' scale (on top of each one's own size). Names: '<name>.<k>' round her,
    '<name>.feed.0' and '.1' at her head. Returns a list of Placement, the ring first."""
    rng = np.random.default_rng([seed, 31])
    f = _queen_frame(queen_rig)
    loc, nrm, s, back, left, head_y, tail_y, wide = f
    mid, half = 0.5 * (head_y + tail_y), 0.5 * (tail_y - head_y)
    high = nrm * (queen_rig["ground"] * s * 0.95)                             # the height of her flank over the comb
    mouth = bee.mouth_point(queen_rig)

    def outline(t):
        """A point of her outline (an ellipse round her axis) and the unit normal to it there, in (left, back)."""
        e = np.stack([wide * np.sin(t), mid - half * np.cos(t)], -1)
        n = np.stack([np.sin(t) / wide, -np.cos(t) / half], -1)
        return e, n / np.linalg.norm(n, axis=-1, keepdims=True)

    ts = np.radians(np.linspace(*COURT_ARC, 400))
    e, n = outline(ts)
    run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(e + n * gap, axis=0), axis=1))])
    places, k = [], 0
    for sign, along in zip((1.0, -1.0), sides):
        for f in along:
            t = float(np.interp(f * run[-1], run, ts))
            touch = rng.random() < COURT_TOUCH
            g = gap + (rng.uniform(-0.45, -0.2) if touch else rng.uniform(0.2, 0.7))
            (ex, ey), (nx, ny) = outline(t)
            p = loc + left * sign * (ex + nx * g) + back * (ey + ny * g)
            on_axis = float(np.clip(ey + ny * g, head_y + 0.9 * s, tail_y - 1.6 * s))     # where on her she looks
            ps = bee.pose("attend", head_nod=float(rng.uniform(-3.0, 2.0)), head_turn=float(rng.uniform(-6.0, 6.0)),
                          pitch=float(rng.uniform(2.0, 5.0)))
            if touch:
                ps["antenna_target"] = loc + back * (0.7 * on_axis + 0.3 * ey) + left * sign * (0.8 * ex) + high
            places.append(Placement(f"{name}.{k}", ps, ("neutral", "approving", "warm_smile")[k % 3], seed * 50 + k,
                                    p, nrm, loc + back * on_axis - p, scale, touch, False))
            k += 1
    flat = mouth - loc - nrm * ((mouth - loc) @ nrm)
    for j, (turn, away) in enumerate(COURT_FEEDERS):
        d = kit.unit(-back * math.cos(math.radians(turn)) + left * math.sin(math.radians(turn)))
        size = bee.design_for("worker", seed * 50 + 40 + j)["size"] * scale
        p = loc + flat + d * (MOUTH_REACH * size + away)
        if j == 0:                                                        # she reaches up: the Queen stands taller
            ps = bee.pose("pass_nectar", pitch=10.0, head_nod=-8.0, tongue_target=mouth)
            expr = dict(smile=0.5, mouth_open=0.6, eye_open=0.8)
        else:
            ps = bee.pose("attend", antenna_target=mouth + d * 0.6, pitch=4.0, head_nod=-2.0)
            expr = "approving"
        places.append(Placement(f"{name}.feed.{j}", ps, expr, seed * 50 + 40 + j, p, nrm, -d, scale, j > 0, j == 0))
    return places


def court_clear(queen_rig, places, margin=4.0):
    """Where a crowd round the court keeps clear, as a test of world points: clear(points (N, 3) on the surface she
    stands on) is True where a house bee standing there would come within `margin` units of one of the court
    (`places`, from court_layout), of the Queen or of the open comb behind her tail. queen_rig: her rig as she is
    now, as for court_layout. Numbers only: nothing is built. sets.cutaway.crowd takes it as a keep_out as it is; it
    is not a keep_out for scatter_points, Patch or comb_crowd here, whose keep-out regions and functions are in a
    patch's (u, v)."""
    f = _queen_frame(queen_rig)
    centres = np.array([bee.body_point(bee.placed(kind="worker", pose=p.pose, expression=p.expression, seed=p.seed,
                                                  location=p.location, normal=p.normal, heading=p.heading,
                                                  scale=p.scale)._asdict(), "thorax", (0.0, 1.0, 0.0)) for p in places])
    room = np.array([HALF_ATTENDANT * p.scale + HALF_HOUSE_BEE + margin for p in places])

    def clear(points):
        q = np.asarray(points, np.float64).reshape(-1, 3)
        near = (np.linalg.norm(q[:, None, :] - centres[None, :, :], axis=2) < room[None, :]).any(1)
        along = np.clip((q - f.loc) @ f.back, f.head_y, f.tail_y + COURT_OPEN)
        return near | (np.linalg.norm(q - f.loc - along[:, None] * f.back, axis=1) < f.wide + COURT_SIDE + margin)

    return clear


def court(collection, queen_root, sides=COURT_SIDES, gap=4.2, margin=4.0, seed=3, scale=0.95, name="attendant",
          **bee_args):
    """Build the Queen's court where court_layout puts it, on a queen as she is now (after lengthen): workers at lod 1
    named '<name>.<k>' and '<name>.feed.0' / '.1', and a drop of food between her mouth and the feeder's
    ('<name>.drop'). bee_args go to make_bee (cell, fuzz_density, ...), except design: court_layout places them by
    their kind's design. Returns a Court(roots, drop, clear); clear is court_clear for the court and `margin`, and
    takes world points."""
    if "design" in bee_args:
        raise ValueError("court: the court keeps the worker's design (court_layout places them by it)")
    places = court_layout(bee.rig(queen_root), sides, gap, seed, scale, name)
    roots, drop = [], None
    for p in places:
        r = bee.make_bee(collection, "worker", p.pose, p.expression, seed=p.seed, lod=1, location=p.location,
                         normal=p.normal, heading=p.heading, scale=p.scale, name=p.name, **bee_args)
        if p.feeds:
            drop = bee.nectar_drop(collection, bee.mouth_point(queen_root), r, radius=0.15, name=f"{name}.drop")
        roots.append(r)
    return Court(roots, drop, court_clear(bee.rig(queen_root), places, margin))


def without_fuzz(variants):
    """The variants of sources() without each one's hint of fuzz (its curves object), for a crowd too small on the
    page for the fuzz to show."""
    return [[ob for ob in objs if ob.type != "CURVES"] for objs in variants]


def watchers(collection, dancer_root, n=6, seed=1, lod=1, gap=3.2, name="watcher", **bee_args):
    """The sisters close round a dancer: n bees behind and beside her (her run ahead stays clear), facing her,
    antennae reaching toward her to smell the flowers on her. Returns their roots."""
    return ring(collection, dancer_root, n, seed, gap=gap, arc=(58.0, 302.0), touch=1.0, lod=lod, name=name,
                expressions=("wonder", "neutral", "joy"), **bee_args)
