"""Flora for the storybook kit: every plant of the garden as numpy geometry, plus the helpers they are built from.

Every builder returns a core.Geo in its own local space (base at the origin, growing along +Z unless noted) with a
per-vertex 'col' colour, so a scene can merge pieces into one mesh or instance them. All randomness comes from the
caller's numpy Generator. Sizes are in bee units (one unit = Clover's thorax radius = 2 mm).

Two families:
  the comparison's builders (grass_tuft, clover_leaf, clover_head, lavender_stem, marigold, borage_flower,
    borage_bud, apple_blossom, apple_leaf, blossom_cluster, apple_trunk, bush) take their sizes as arguments and
    default to the comparison shot's cheated scale;
  the garden's plants at true scale, each `name(rng, lod)` with lod 0 (a plant a bee flies past), 1 (across the
    lawn) or 2 (the far end of the garden): lawn_tuft, meadow_tuft, white_clover_leaf, white_clover_head,
    spanish_lavender (Lavandula stoechas: a fat purple head topped with petal 'ears', on a grey-green mound),
    borage (hanging blue stars with real thickness, hairy stems), dandelion, pot_marigold (calendula), bean_row.
    The *_parts functions return flowers and greenery separately with the flower heads' places. No sunflowers.

Close up: clover_ball builds a white clover flower head floret by floret (clover_floret: a keel and its folded
banner), its look and its florets' shape set by CloverBall and FloretShape.

Hero plants: make_hero(kind, ...) stands one full-detail dandelion, borage, pot marigold, clover or lavender stem at
an exact point, with real hair curves for bristles; ultraviolet=True gives the same flower as a bee sees it (glowing
violet-white, a bullseye centre, stripes running in to the nectar). A borage is a nodding spray of stars, or with
stars=1 one star on a stalk of its own (borage_stalk). nectar_guides paints a built bee's-eye flower's stripes again,
dark enough to read where its glow would wash them out.

Helpers: seeded periodic noise in numpy (hash01, value_noise, fbm, worley), sheet / ring / spiral / oriented /
solid (thickness for petals) / lathe / bristles, and eulers_for (instance rotations for core.scatter).
"""
import dataclasses
import math

import bpy
import numpy as np

from .. import core as kit
from ..core import Geo, apply, fib_sphere, lin, lin3, rot, frame, unit, smoothstep


# ------------------------------------------------------------------------------------------------- small helpers

# the alpha of 'col' on a petal whose back a material shades apart (apple_blossom); paint() gives everything else 1.
# It rides in 'col' because merged pieces keep only the attributes they all have (Geo.merge)
PETAL_ALPHA = 0.0


def paint(geo, rgb):
    """Set the per-vertex 'col' (and drop other attributes so pieces merge cleanly)."""
    rgb = np.asarray(rgb, np.float32)
    if rgb.ndim == 1:
        rgb = np.tile(rgb, (len(geo.verts), 1))
    geo.attrs = {"col": np.concatenate([rgb, np.ones((len(rgb), 1), np.float32)], 1)}
    return geo


def blend(a, b, t):
    a = lin3(a) if isinstance(a, str) else np.asarray(a, np.float32)
    b = lin3(b) if isinstance(b, str) else np.asarray(b, np.float32)
    t = np.asarray(t, np.float32)[..., None]
    return a * (1 - t) + b * t


def place(geo, origin=(0, 0, 0), z=(0, 0, 1), x_hint=(1, 0, 0), scale=1.0, spin=0.0):
    R = kit.basis_from(z, x_hint) @ rot("z", spin) * scale
    return geo.transformed(frame(origin, R))


def round_tip(u):
    return np.sin(np.pi * np.clip(u, 0, 1) ** 0.7) ** 0.6


def pointed_tip(u):
    u = np.clip(u, 0, 1)
    return np.sin(np.pi * u ** 0.55) * (1 - u) ** 0.12


def leaf_shape(u):
    return np.sin(np.pi * np.clip(u, 0, 1) ** 0.8) ** 0.85


def sheet(length, width, profile, nu=12, nv=7, cup=0.0, fold=0.0, arch=0.0):
    """A leaf or petal: base at the origin, growing along +Y, facing +Z. u runs along it, v across (in 'uvw')."""
    def fn(u, v):
        s = v - 0.5
        w = width * profile(u)
        z = length * arch * u ** 2 + fold * np.abs(s) * w + cup * width * 4 * s ** 2 * profile(u)
        return np.stack([s * w, length * u, z], -1)
    return kit.grid(nu, nv, fn)


def ring(geo, count, radius=0.0, tilt=0.0, spin0=0.0, height=0.0):
    """Copies of a +Y-growing piece arranged round the Z axis, each tipped up by `tilt` degrees."""
    out = []
    for k in range(count):
        R = rot("z", spin0 + 360.0 * k / count) @ rot("x", tilt)
        out.append(geo.transformed(frame(R @ np.array([0, radius, 0.0]) + np.array([0, 0, height]), R)))
    return Geo.merge(out)


# ------------------------------------------------------------------------------------------------- grass and clover


def grass_tuft(rng, blades=9, height=(8.0, 16.0), width=1.2, spread=2.4, lean=(0.1, 0.6), segments=8):
    """A tuft of creased grass blades growing from the origin. height (lowest, tallest), width and spread in units;
    segments along each blade (fewer for tufts seen from far)."""
    geos = []
    for _ in range(blades):
        h, az, ln = rng.uniform(*height), rng.uniform(0, 2 * math.pi), rng.uniform(*lean)
        w = width * rng.uniform(0.7, 1.2)
        base = np.array([spread * rng.normal() * 0.5, spread * rng.normal() * 0.5, 0.0])
        t = np.linspace(0, 1, segments)
        out = np.array([math.cos(az), math.sin(az), 0.0])
        side = np.array([-math.sin(az), math.cos(az), 0.0])
        c = base + out * (ln * h * t ** 2)[:, None] + np.array([0, 0, 1.0]) * (h * (t - 0.28 * ln * t ** 2))[:, None]
        half = 0.5 * w * (1 - t ** 2.2) * (0.75 + 0.25 * np.minimum(t * 4, 1))
        crease = out * (0.25 * half)[:, None]                                       # a shallow V so blades catch light
        verts = np.concatenate([c - side * half[:, None] + crease, c, c + side * half[:, None] + crease])
        n = len(t)
        i = np.arange(n - 1)
        quads = np.concatenate([np.stack([i, i + n, i + n + 1, i + 1], 1),
                                np.stack([i + n, i + 2 * n, i + 2 * n + 1, i + n + 1], 1)])
        tone = rng.uniform(0.8, 1.15)
        warm = rng.uniform(0, 1)
        tip = blend("#7fb23c", "#b4c452", warm * 0.6)
        col = blend(blend("#17380f", "#3f7f26", smoothstep(0.0, 0.5, t)), tip, smoothstep(0.4, 1.0, t)) * tone
        geos.append(paint(Geo(verts, quads), np.tile(col, (3, 1))))
    return Geo.merge(geos)


def clover_leaf(rng, stalk=8.0, size=3.2, light=False):
    """A three-part clover leaf on its stalk, each leaflet with the pale chevron. light: a coarser mesh for leaves
    seen from across the lawn."""
    lf = sheet(size, size * 0.95, round_tip, *((5, 5) if light else (9, 7)), fold=0.18, arch=0.08)
    u, v = lf.attrs["uvw"][:, 0], lf.attrs["uvw"][:, 1]
    chev = np.exp(-((u - (0.38 + 0.55 * np.abs(v - 0.5))) / 0.085) ** 2)
    col = blend(blend("#3f7f2a", "#5c9e38", u), "#b5d79a", chev * 0.75) * rng.uniform(0.85, 1.1)
    lf = paint(lf, col)
    top = ring(lf, 3, radius=0.15, tilt=rng.uniform(8, 22), spin0=rng.uniform(0, 120))
    lean = np.array([rng.normal() * 0.18, rng.normal() * 0.18, 1.0])
    path = np.array([[0, 0, 0], lean * stalk * 0.5 + [0, 0, 0], lean * stalk])
    st = kit.tube(path, 0.16, 3, round_start=False, round_end=False) if light else kit.tube(kit.polyline(path, 6), 0.16, 5)
    return Geo.merge([paint(st, lin3("#6fa346")), place(top, path[-1], z=lean)])


def clover_head(rng, stalk=16.0, radius=3.6, light=False):
    """A white clover flower head: a ball of slim florets, the lowest ones drooping and blushed, on a stalk.
    light: fewer, fatter florets for heads seen from across the lawn."""
    dirs = fib_sphere(40 if light else 74)
    dirs = dirs[dirs[:, 2] > -0.62]
    floret = kit.uv_sphere((0.55, 0.55, 1.3), 5, 4) if light else kit.uv_sphere((0.40, 0.40, 1.25), 7, 5)
    geos = []
    for d in dirs:
        low = smoothstep(0.1, -0.6, d[2])
        dd = unit(d + np.array([0, 0, -0.9]) * low + rng.normal(size=3) * 0.12)
        s = radius / 3.6 * rng.uniform(0.85, 1.15)
        g = place(floret, d * radius * 0.56, z=dd, scale=s)
        t = smoothstep(-1.25, 1.25, floret.verts[:, 2])
        col = blend(blend("#dfe7b4", "#fffaf0", t), blend("#d9b3a0", "#f3dfd2", t), low * rng.uniform(0.5, 1.0))
        geos.append(paint(g, col))
    geos.append(paint(kit.uv_sphere(radius * 0.5, *((6, 4) if light else (10, 6))), lin3("#cfdc9a")))
    head = Geo.merge(geos)
    lean = np.array([rng.normal() * 0.1, rng.normal() * 0.1, 1.0])
    path = kit.polyline(np.array([[0, 0, 0], lean * stalk * 0.5, lean * stalk - [0, 0, radius * 0.4]]), 4 if light else 8)
    st = paint(kit.tube(path, 0.38, 3 if light else 6, round_start=not light, round_end=not light), lin3("#7fae4f"))
    return Geo.merge([st, head.transformed(frame(lean * stalk))])


# ------------------------------------------------------------------------------------------------- clover up close

@dataclasses.dataclass(frozen=True)
class FloretShape:
    """The shape of one white clover floret (clover_floret), every number a share of the floret's length or width.
    Along the keel q runs 0 (base) to 1 (tip); along the banner u runs 0 to 1, and across it s runs -0.5 to 0.5."""
    points: int = 20                # the keel's rings, base to tip
    sides: int = 14                 # and the sides of each
    tip_rise: float = 0.10          # how far the keel's tip turns up, in lengths: tip_rise * q ** rise_power
    rise_power: float = 2.2
    swell_base: float = 0.34        # the keel's swell along it: swell_base + swell_gain
    swell_gain: float = 0.66        #   * sin(pi q^swell_skew)^swell_round
    swell_skew: float = 1.3
    swell_round: float = 0.75
    keel_width: float = 0.5         # the keel's half-width across, in widths, times the swell
    keel_depth: float = 0.5         # and its half-thickness, top to bottom
    banner_start: float = 0.40      # where the banner leaves the keel (q)
    banner_length: float = 0.63     # how far it runs on (past the tip where the two add to more than 1)
    banner_width: float = 1.04      # its width in widths: banner_width * sin(pi u^banner_skew)^banner_round
    banner_skew: float = 0.7        #   * (taper_from + taper_by * u)
    banner_round: float = 0.6
    taper_from: float = 1.0
    taper_by: float = 0.0
    banner_lift: float = 0.035      # its middle lies on the keel's top, banner_lift + banner_arch * u^2 widths higher
    banner_arch: float = 0.10
    fold: float = 0.50              # its sides fall away by fold * |s| * w + fold_round * w * s^2 (w its width there)
    fold_round: float = 0.6
    banner_rows: int = 11           # its grid along
    banner_cols: int = 7            # and across
    banner_thickness: float = 0.045


def clover_floret(length, width, shape=FloretShape(), hood=True):
    """One white clover floret for a close look: base at the origin, growing along +Z, its upper side toward +Y. A
    slim keel that swells past the middle to a blunt tip turned a little up, and the folded banner petal lying along
    its top (the hood), shaped by `shape` (FloretShape). Returns the keel (with 'along', 0 base .. 1 tip) and the
    banner (with 'uvw'), or None in its place when hood is False."""
    sh = shape
    n = sh.points
    t = np.linspace(0.0, 1.0, n)
    rise = lambda q: sh.tip_rise * length * q ** sh.rise_power
    swell = lambda q: sh.swell_base + sh.swell_gain * np.sin(np.pi * q ** sh.swell_skew) ** sh.swell_round
    keel = kit.tube(np.stack([np.zeros(n), rise(t), length * t], 1),
                    np.stack([sh.keel_width * width * swell(t), sh.keel_depth * width * swell(t)], 1), sh.sides,
                    ref=(1.0, 0.0, 0.0))
    if not hood:
        return keel, None

    def banner(u, v):
        q = sh.banner_start + sh.banner_length * u
        qk = np.minimum(q, 1.0)
        s = v - 0.5
        w = sh.banner_width * width * np.sin(np.pi * np.clip(u, 0.0, 1.0) ** sh.banner_skew) ** sh.banner_round * (
            sh.taper_from + sh.taper_by * u)
        ridge = (rise(qk) + sh.keel_depth * width * swell(qk) + sh.banner_lift * width
                 + sh.banner_arch * width * u ** 2)
        return np.stack([s * w, ridge - sh.fold * np.abs(s) * w - sh.fold_round * w * s ** 2, length * q], -1)

    return keel, solid(kit.grid(sh.banner_rows, sh.banner_cols, banner), sh.banner_thickness * width)


@dataclasses.dataclass(frozen=True)
class CloverBall:
    """How clover_ball builds a white clover flower head: its florets' shape, how they stand, spread and age, their
    colours (hex) and how those mix, and the core they grow from. A floret's height is the z of its direction from
    the centre (-1 .. 1); its droop runs 0 (upright) to 1 (the lowest) and its youth 0 (grown) to 1 (the crown's); t
    runs 0 to 1 along its keel. Lengths and widths are shares of the head's radius; a pair (a, b) is a smoothstep
    from a to b, or, for a spread, the range a draw is taken from."""
    floret: FloretShape = dataclasses.field(default_factory=FloretShape)
    lowest: float = -0.62           # no floret points lower than this
    droop: tuple = (0.1, -0.6)      # from upright to drooping, as the height falls
    droop_toward: tuple = (0.0, 0.0, -0.9)   # a drooping floret's direction leans this way, times its droop
    young: tuple = (0.88, 0.995)    # from grown to young, as the height rises
    jitter: float = 0.08            # each floret's random turn
    standoff: float = 0.34          # each floret's base, out from the centre
    length: float = 0.64            # a grown floret's length
    width: float = 0.165            # and width
    length_spread: tuple = (0.93, 1.07)   # each floret's length is multiplied by a draw from this
    width_spread: tuple = (0.9, 1.1)      # and its width by one from this
    young_short: float = 0.14       # a young floret is this share shorter
    young_slim: float = 0.10        # and this share slimmer
    white: str = "#fffaf0"          # a grown keel's tip
    cream: str = "#e9edc4"          # and its base
    green: str = "#b9d184"          # the young ones' tint
    green_base: float = 0.5         # how much of it a young keel's base takes
    green_tip: float = 0.3          # its tip
    green_banner: float = 0.22      # its banner
    blush_base: str = "#d9b3a0"     # a drooping keel's base
    blush_tip: str = "#f3dfd2"      # and tip
    blush_spread: tuple = (0.5, 1.0)  # how much blush a floret takes: its droop times a draw from this
    banner_blush: str = "#f1d9cc"   # a drooping floret's banner
    banner_blush_share: float = 0.8   # how much of the blush its banner takes
    banner_base: str = "#f1ecd4"    # the banner where it leaves the keel
    banner_fade: tuple = (0.0, 0.5)   # from its base colour to the keel's tip colour, along it (u)
    cup: str = "#9fbf6a"            # the little cup each floret sits in
    cup_fade: tuple = (0.20, 0.04)  # the cup covers the keel's base: a smoothstep on t
    core_colour: str = "#cfdc9a"    # the ball they grow from
    core_radius: float = 0.5        # its radius
    core_segments: int = 28         # and its mesh, round
    core_rings: int = 16            # and pole to pole


def clover_ball(rng, radius, count, look=CloverBall(), hood=True):
    """A white clover flower head for a close look, centred on the origin: a floret (clover_floret) on each of
    `count` directions spread over the ball (fib_sphere), less those pointing lower than look.lowest, round a core.
    The lowest florets are older, drooping and blushed; the young ones at the crown short, tight and a little green.
    look: a CloverBall. hood=False leaves the banners off (a plainer head, for further off). Every random draw
    comes from rng. Returns the Geo, with 'col'."""
    lk = look
    dirs = fib_sphere(count)
    dirs = dirs[dirs[:, 2] > lk.lowest]
    white, cream, green = lin3(lk.white), lin3(lk.cream), lin3(lk.green)
    old_base, old_tip = lin3(lk.blush_base), lin3(lk.blush_tip)
    toward = np.array(lk.droop_toward, np.float64)
    geos = []
    for d in dirs:
        low = float(smoothstep(lk.droop[0], lk.droop[1], d[2]))
        young = float(smoothstep(lk.young[0], lk.young[1], d[2]))
        dd = unit(d + toward * low + rng.normal(size=3) * lk.jitter)
        length = radius * lk.length * rng.uniform(*lk.length_spread) * (1.0 - lk.young_short * young)
        width = radius * lk.width * rng.uniform(*lk.width_spread) * (1.0 - lk.young_slim * young)
        keel, banner = clover_floret(length, width, lk.floret, hood)
        t = keel.attrs["along"][:, None]
        blush = low * rng.uniform(*lk.blush_spread)
        tip = white * (1 - lk.green_tip * young) + green * lk.green_tip * young
        col = (cream * (1 - lk.green_base * young) + green * lk.green_base * young) * (1 - t) + tip * t
        col = col * (1 - blush) + (old_base * (1 - t) + old_tip * t) * blush
        cup = smoothstep(lk.cup_fade[0], lk.cup_fade[1], t)
        col = col * (1 - cup) + lin3(lk.cup) * cup
        parts = [paint(keel, col)]
        if banner is not None:
            u = smoothstep(lk.banner_fade[0], lk.banner_fade[1], banner.attrs["uvw"][:, 0:1])
            bcol = (white * (1 - lk.green_banner * young) + green * lk.green_banner * young) * u \
                + lin3(lk.banner_base) * (1 - u)
            bcol = bcol * (1 - lk.banner_blush_share * blush) + lin3(lk.banner_blush) * lk.banner_blush_share * blush
            parts.append(paint(banner, bcol))
        side = np.array([0.0, 0.0, 1.0]) - dd * dd[2]                          # the floret's upper side faces up
        if np.linalg.norm(side) < 0.25:
            side = np.array([0.0, -1.0, 0.0]) + dd * dd[1]
        yf = unit(side)
        R = np.stack([np.cross(yf, dd), yf, dd], 1)
        geos.append(Geo.merge(parts).transformed(frame(d * radius * lk.standoff, R)))
    geos.append(paint(kit.uv_sphere(radius * lk.core_radius, lk.core_segments, lk.core_rings), lin3(lk.core_colour)))
    return Geo.merge(geos)


# ------------------------------------------------------------------------------------------------- lavender, marigold


def lavender_stem(rng, height=44.0, lean=(0.0, 0.0)):
    top = np.array([lean[0] * height, lean[1] * height, height])
    ctrl = np.array([[0, 0, 0], top * [0.25, 0.25, 0.45], top * [0.62, 0.62, 0.8], top])
    path = kit.polyline(ctrl, 26)
    geos = [paint(kit.tube(path, np.linspace(0.36, 0.2, len(path)), 5), lin3("#8ea67c"))]
    spike = int(len(path) * 0.62)
    floret = kit.uv_sphere((0.55, 0.55, 1.0), 6, 4)
    tz = smoothstep(-1.0, 1.0, floret.verts[:, 2])
    k0 = rng.uniform(0, 60)
    for j, i in enumerate(range(spike, len(path))):
        f = j / max(1, len(path) - spike - 1)
        tan = unit(path[min(i + 1, len(path) - 1)] - path[i - 1])
        B = kit.basis_from(tan)
        size = (1.15 - 0.55 * f) * (0.55 + 0.45 * smoothstep(0.0, 0.18, f))
        for k in range(6):
            a = math.radians(k0 + 60 * k + 30 * (j % 2))
            out = B[:, 0] * math.cos(a) + B[:, 1] * math.sin(a)
            col = blend(blend("#5b3f9e", "#7c5cc4", rng.uniform(0, 1)), "#b39ae6", tz * rng.uniform(0.5, 1.0))
            geos.append(paint(place(floret, path[i] + out * 0.55 * size, z=unit(out + tan * 0.9), scale=size), col))
    lf = sheet(9.0, 0.95, leaf_shape, 6, 3, fold=0.3, arch=-0.12)
    for _ in range(4):
        i = int(rng.uniform(0.08, 0.5) * len(path))
        a = rng.uniform(0, 2 * math.pi)
        d = unit(np.array([math.cos(a), math.sin(a), rng.uniform(0.5, 1.2)]))
        g = place(Geo(lf.verts[:, [0, 2, 1]] * [1, -1, 1], lf.quads), path[i], z=d, scale=rng.uniform(0.7, 1.1))
        geos.append(paint(g, lin3("#91a888") * rng.uniform(0.85, 1.1)))
    return Geo.merge(geos)


def lavender_clump(rng, stems=11, height=(36.0, 48.0), splay=0.22):
    geos = []
    for _ in range(stems):
        ln = rng.normal(size=2) * splay
        g = lavender_stem(rng, rng.uniform(*height), ln)
        geos.append(g.transformed(frame([rng.normal() * 2.5, rng.normal() * 2.5, 0])))
    return Geo.merge(geos)


def marigold(rng, stalk=20.0):
    geos = []
    for n, length, tilt, hgt in ((15, 3.6, 12, 0.0), (12, 2.9, 38, 0.35), (9, 2.0, 62, 0.6), (6, 1.2, 80, 0.8)):
        p = sheet(length, length * 0.62, round_tip, 7, 5, cup=0.1, arch=-0.1)
        u = p.attrs["uvw"][:, 0]
        p = paint(p, blend("#e9741c", "#f8b326", u * rng.uniform(0.6, 1.0)))
        geos.append(ring(p, n, radius=0.3, tilt=tilt, spin0=rng.uniform(0, 60), height=hgt))
    geos.append(paint(kit.uv_sphere((0.9, 0.9, 0.7), 10, 6).transformed(frame([0, 0, 0.5])), lin3("#d86a16")))
    geos.append(paint(kit.uv_sphere((1.1, 1.1, 1.3), 10, 6).transformed(frame([0, 0, -0.9])), lin3("#5f9440")))
    head = Geo.merge(geos)
    lean = np.array([rng.normal() * 0.12, rng.normal() * 0.12, 1.0])
    path = kit.polyline(np.array([[0, 0, 0], lean * stalk * 0.5, lean * stalk - [0, 0, 1.2]]), 8)
    parts = [paint(kit.tube(path, 0.45, 6), lin3("#5f9440")), place(head, lean * stalk, z=unit(lean + [0, -0.25, 0]))]
    lf = sheet(8.0, 2.6, leaf_shape, 7, 5, fold=0.2, arch=-0.15)
    for i in range(3):
        a = rng.uniform(0, 2 * math.pi)
        d = unit(np.array([math.cos(a), math.sin(a), 0.7]))
        g = place(Geo(lf.verts[:, [0, 2, 1]] * [1, -1, 1], lf.quads), path[2 + i] , z=d)
        parts.append(paint(g, lin3("#4f8a3a") * rng.uniform(0.85, 1.1)))
    return Geo.merge(parts)


# ------------------------------------------------------------------------------------------------- borage (the hero flower)


def borage_flower(rng, size=3.1):
    """An open borage star, centre at the origin, facing +Z: five pointed blue petals, a white ring of scales, a
    dark cone of anthers, five slim hairy sepals showing between the petals. Returns (flower Geo, sepal Geo)."""
    p = sheet(size, size * 0.66, pointed_tip, 20, 13, cup=0.16, arch=-0.10)
    u, v = p.attrs["uvw"][:, 0], p.attrs["uvw"][:, 1]
    p.verts[:, 2] += 0.05 * size * np.sin(u * 7.0 + rng.uniform(0, 6)) * (2 * (v - 0.5)) * u     # a slight twist
    blue = blend("#4f83f2", "#3350d0", smoothstep(0.15, 1.0, u))
    blue = blend(blue, "#2f3fb6", np.exp(-((v - 0.5) / 0.06) ** 2) * 0.35)          # midrib
    veins = np.exp(-((np.abs(v - 0.5) - 0.22 * u) / 0.035) ** 2) * smoothstep(0.1, 0.4, u) * smoothstep(0.95, 0.6, u)
    blue = blend(blue, "#3c5fdc", veins * 0.5)
    col = blend("#e9defc", blue, smoothstep(0.03, 0.24, u))
    col = blend(col, "#8f6be0", smoothstep(0.75, 1.0, u) * 0.35)                    # violet tips
    petals = ring(paint(p, col), 5, radius=0.32, tilt=9.0)
    scale_ = paint(kit.uv_sphere((0.3, 0.22, 0.34), 8, 6), lin3("#fbf8ff"))
    scales = ring(scale_, 5, radius=0.62, tilt=0.0, height=0.2)
    anther = kit.tube(np.array([[0, 0.42, 0.15], [0, 0.34, 0.7], [0, 0.16, 1.25], [0, 0.03, 1.7]]),
                      np.array([0.17, 0.2, 0.15, 0.06]), 7)
    cone = ring(paint(anther, lin3("#2b1d3d")), 5, spin0=36.0)
    s = sheet(size * 0.86, size * 0.2, pointed_tip, 9, 5, fold=0.35, arch=-0.12)
    sepals = ring(paint(s, blend("#587f3a", "#7f9a52", s.attrs["uvw"][:, 0])), 5, radius=0.2, tilt=-10.0, spin0=36.0,
                  height=-0.12)
    back = paint(kit.uv_sphere((0.55, 0.55, 0.4), 10, 6).transformed(frame([0, 0, -0.3])), lin3("#688a44"))
    return Geo.merge([petals, scales, cone]), Geo.merge([sepals, back])


def borage_bud(rng, size=1.0):
    """A nodding bud, hanging along -Z from the origin. Returns (bud Geo, hairy sepal Geo)."""
    b = kit.uv_sphere((0.5 * size, 0.5 * size, 1.15 * size), 10, 8).transformed(frame([0, 0, -1.3 * size]))
    t = smoothstep(-0.2, -2.4, b.verts[:, 2] / size)
    bud = paint(b, blend("#c78ad8", "#5b74e6", t))
    s = sheet(1.9 * size, 0.42 * size, pointed_tip, 7, 5, fold=0.4, arch=0.12)
    s = paint(s, blend("#587f3a", "#8aa25a", s.attrs["uvw"][:, 0]))
    sep = ring(s, 5, radius=0.12, tilt=-68.0)
    cap = paint(kit.uv_sphere(0.42 * size, 8, 6).transformed(frame([0, 0, -0.25 * size])), lin3("#688a44"))
    return bud, Geo.merge([sep, cap])


# ------------------------------------------------------------------------------------------------- apple tree


def apple_blossom(rng, size=3.4, stamens=13, light=False):
    """Open apple blossom facing +Z: five round white petals blushed pink, a tuft of yellow stamens. light: coarser
    petals and a few plain stamens, for a blossom on a tree seen whole."""
    if light:                                                                        # a little larger, to hold its white from afar
        size = size * 1.15
    p = sheet(size, size * 0.98, round_tip, *((5, 4) if light else (10, 7)), cup=0.16, arch=0.12)
    u, v = p.attrs["uvw"][:, 0], p.attrs["uvw"][:, 1]
    blush = np.clip(smoothstep(0.55, 1.0, u) * 0.4 + smoothstep(0.3, 0.5, np.abs(v - 0.5)) * 0.3, 0, 1)
    col = blend("#fffdfb", "#fbc4d4", blush * rng.uniform(0.25, 0.8))
    col = blend("#f3f6d8", col, smoothstep(0.0, 0.16, u))
    petal = paint(p, col)
    petal.attrs["col"][:, 3] = PETAL_ALPHA
    geos = [ring(petal, 5, radius=0.25, tilt=rng.uniform(14, 30), spin0=rng.uniform(0, 72))]
    geos.append(paint(kit.uv_sphere((0.5, 0.5, 0.3), 8, 5), lin3("#c9d266")))
    for k in range(stamens):
        a = rng.uniform(0, 2 * math.pi)
        r, h = rng.uniform(0.25, 0.85), rng.uniform(0.75, 1.15)
        tip = np.array([r * math.cos(a), r * math.sin(a), h])
        if not light:
            geos.append(paint(kit.tube(np.array([[0, 0, 0.1], tip * [0.5, 0.5, 0.6], tip]), 0.045, 4), lin3("#f6f0cc")))
        geos.append(paint(kit.uv_sphere(0.22 if light else 0.16, *((4, 3) if light else (6, 4))).transformed(frame(tip)), lin3("#f1c232")))
    if not light:
        geos.append(paint(kit.uv_sphere((0.6, 0.6, 0.75), 8, 5).transformed(frame([0, 0, -0.55])), lin3("#7aa648")))
    return Geo.merge(geos)


def apple_bud(rng, size=1.0):
    b = kit.uv_sphere((0.85 * size, 0.85 * size, 1.1 * size), 10, 8).transformed(frame([0, 0, 0.8 * size]))
    t = smoothstep(0.0, 1.9, b.verts[:, 2] / size)
    geos = [paint(b, blend("#d8487a", "#f4a0bd", t * rng.uniform(0.5, 1.0)))]
    geos.append(paint(kit.uv_sphere((0.6 * size, 0.6 * size, 0.6 * size), 8, 5), lin3("#7aa648")))
    return Geo.merge(geos)


def apple_leaf(rng, length=6.5, turn=0.0, young=0.0, light=False):
    """An apple leaf growing along +Y, facing +Z. turn (0..1) is the share of leaves gone to autumn yellow, orange
    and russet; young (0..1) gives the fresh yellow-green of new spring growth."""
    lf = sheet(length, length * 0.55, leaf_shape, *((5, 3) if light else (10, 7)), fold=0.28, arch=rng.uniform(-0.2, 0.05))
    u, v = lf.attrs["uvw"][:, 0], lf.attrs["uvw"][:, 1]
    t = rng.uniform(0.2, 0.9) * (0.4 + 0.6 * u)
    col = blend(blend("#3f7a28", "#74a83e", t), blend("#5f9a34", "#9ccb58", t), 0.35 + 0.65 * young)
    rib = np.exp(-((v - 0.5) / 0.06) ** 2) * 0.5
    if rng.random() < turn:
        k = rng.random()
        gold = blend(blend("#cfc24a", "#d8ac30", smoothstep(0.2, 0.8, k)), "#b8782a", smoothstep(0.9, 1.0, k))
        edge = smoothstep(0.15, 0.5, np.abs(v - 0.5)) * 0.5 + smoothstep(0.5, 1.0, u) * 0.5
        col = blend(col, gold, np.clip(rng.uniform(0.3, 0.85) + edge * 0.4, 0, 1))
        col = blend(col, "#e9cf6a", rib * 0.7)
    else:
        col = blend(col, "#c2dc86", rib)
    return paint(lf, col * rng.uniform(0.85, 1.1))


def blossom_cluster(rng, blossoms=5, buds=3, leaves=5, size=3.4, toward=(0, -1, 0.2), places=None, stamens=13, light=False):
    """A spur with open blossoms, buds and young leaves, growing from the origin; flowers lean toward `toward`.
    places: a list that receives (centre, facing) of each open blossom. light: coarser meshes throughout, for a
    tree seen whole."""
    stalk = (lambda p: kit.tube(p[[0, -1]], 0.14, 3, round_start=False, round_end=False)) if light else (lambda p: kit.tube(p, 0.14, 5))
    geos = []
    toward = unit(toward)
    for k in range(blossoms):
        d = unit(toward + rng.normal(size=3) * 0.55)
        tip = d * rng.uniform(3.0, 5.5) + rng.normal(size=3) * 1.2
        geos.append(paint(stalk(kit.polyline(np.array([[0, 0, 0], tip * 0.5 + [0, 0, 0.6], tip]), 6)), lin3("#8aa24a")))
        geos.append(place(apple_blossom(rng, size * rng.uniform(0.85, 1.1), stamens, light), tip, z=unit(d + toward * 0.6),
                          spin=rng.uniform(0, 72)))
        if places is not None:
            places.append((tip, unit(d + toward * 0.6)))
    for k in range(buds):
        d = unit(toward * 0.4 + rng.normal(size=3) * 0.8 + [0, 0, 0.5])
        tip = d * rng.uniform(2.5, 4.5)
        geos.append(paint(kit.tube(np.array([[0, 0, 0], tip]), 0.13, 5), lin3("#8aa24a")))
        geos.append(place(apple_bud(rng, size / 3.4 * rng.uniform(0.8, 1.1)), tip, z=d))
    for k in range(leaves):
        a = rng.uniform(0, 2 * math.pi)
        d = unit(np.array([math.cos(a), math.sin(a), rng.uniform(-0.2, 0.7)]) - toward * 0.3)
        lf = apple_leaf(rng, size * rng.uniform(1.5, 2.1), light=light)
        geos.append(place(Geo(lf.verts[:, [0, 2, 1]] * [1, -1, 1], lf.quads, attrs=lf.attrs), -toward * 0.6, z=d,
                          spin=rng.uniform(0, 360)))
    return Geo.merge(geos)


def apple_trunk(rng, height=180.0, radius=34.0, cell=3.0):
    """The foot of an old apple tree: a leaning, fluted, burled column with spreading roots, as a smooth union of
    signed-distance shapes. Base at the origin."""
    zs = np.linspace(-8, height + 20, 9)
    wob = np.cumsum(rng.normal(size=(len(zs), 2)) * 5.0, axis=0)
    wob -= wob[1]
    lean = np.array([-0.10, 0.02])
    cen = np.concatenate([wob + lean * zs[:, None], zs[:, None]], 1).astype(np.float32)
    rad = radius * (0.86 + 0.5 * np.exp(-np.maximum(zs, 0) / 22.0) + 0.06 * rng.normal(size=len(zs)))
    roots = []
    for k in range(6):
        a = k * math.pi / 3 + rng.uniform(-0.3, 0.3)
        L = radius * rng.uniform(1.5, 2.3)
        roots.append((np.array([0.3 * radius * math.cos(a), 0.3 * radius * math.sin(a), 20.0]),
                      np.array([L * math.cos(a), L * math.sin(a), -6.0]), radius * 0.42, radius * 0.14))
    burls = [(np.array([radius * 0.95 * math.cos(a), radius * 0.95 * math.sin(a), z]), r)
             for a, z, r in ((-1.9, 70.0, 13.0), (-0.9, 118.0, 10.0), (-2.6, 30.0, 11.0), (-1.3, 150.0, 9.0))]
    ph = rng.uniform(0, 6.28, 3)

    def field(p):
        d = np.full(len(p), 1e6, np.float32)
        for i in range(len(cen) - 1):
            d = np.minimum(d, kit.sd_capsule(p, cen[i], cen[i + 1], rad[i], rad[i + 1]))
        th = np.arctan2(p[:, 1], p[:, 0] + 0.1 * p[:, 2])
        d = d + 2.6 * np.sin(5 * th + p[:, 2] / 26.0 + ph[0]) + 1.4 * np.sin(9 * th - p[:, 2] / 15.0 + ph[1]) \
            + 1.2 * np.sin(p[:, 2] / 7.0 + 3 * th + ph[2])
        for a, b, ra, rb in roots:
            d = kit.smin(d, kit.sd_capsule(p, a, b, ra, rb), 9.0)
        for c, r in burls:
            d = kit.smin(d, kit.sd_sphere(p, c, r), 6.0)
        return d

    R = radius * 2.6
    geo = kit.surface_nets(field, [-R - 20, -R, -6], [R, R, height], cell, project=2)
    return paint(geo, lin3("#6b5644"))


def limb(path, r0, r1, sides=8):
    """A branch or twig along a polyline, tapering from r0 to r1."""
    P = kit.polyline(np.asarray(path, float), max(8, 6 * len(path)))
    return paint(kit.tube(P, np.linspace(r0, r1, len(P)) , sides), lin3("#6b5644"))


def bush(rng, radius=1.0, lumps=40, tone=("#28522a", "#6a9a44"), segments=48, rings=28):
    """A soft leafy mound (far hedges, shrubs, round trees): a ball covered in smaller leafy lumps with mottled
    greens, meant to be seen out of focus."""
    g = kit.uv_sphere(1.0, segments, rings)
    v = g.verts
    d = np.ones(len(v))
    shade = np.zeros(len(v))
    for _ in range(lumps):
        c = unit(rng.normal(size=3) * [1, 1, 0.8] + [0, 0, 0.35])
        k = np.exp(-((1 - v @ c) / rng.uniform(0.012, 0.05)))
        d += rng.uniform(0.10, 0.24) * k
        shade = np.maximum(shade, k * rng.uniform(0.4, 1.0))
    # a finer leafy roughness over the lumps, and its light and dark
    seed = int(rng.integers(1, 2 ** 30))
    az, el = np.arctan2(v[:, 1], v[:, 0]) / (2 * math.pi) + 0.5, np.arcsin(np.clip(v[:, 2], -1, 1)) / math.pi
    fine = fbm(az * 16, el * 16, seed, 3, period_x=16) - 0.5
    d += 0.16 * fine * np.cos(el * math.pi)
    g.verts = v * d[:, None] * radius * [1, 1, 0.82]
    shade = np.clip(0.7 * shade + 0.22 * smoothstep(-0.4, 1.0, v[:, 2]) + 0.5 * fine, 0, 1)
    return paint(g, blend(tone[0], tone[1], shade) * rng.uniform(0.88, 1.08))


def leaf_clump(rng, size=70.0, tone=("#28522a", "#6a9a44"), leaves=9):
    """A handful of broad leaves opening along +Z from the origin. Laid over a bush or a far tree's crown by the
    hundred (instanced), they give it a leafy outline and texture in place of a smooth mound."""
    lf = sheet(size, size * 0.55, leaf_shape, 4, 3, fold=0.25, arch=-0.2)
    u = lf.attrs["uvw"][:, 0]
    geos = []
    for k in range(leaves):
        a = k * 2.39996 + rng.normal() * 0.3
        d = unit([math.cos(a), math.sin(a), rng.uniform(0.25, 1.1)])
        g = oriented(lf, [0, 0, 0], d, (0, 0, 1), scale=rng.uniform(0.75, 1.2))
        geos.append(paint(g, blend(tone[0], tone[1], np.clip(0.25 + 0.5 * u + 0.6 * (rng.random() - 0.5), 0, 1))))
    return Geo.merge(geos)


def round_tree(rng, radius=1000.0, tone=("#3f6f4a", "#86ad72"), trunk="#4a3b2e"):
    """A broad-leaved tree for the far distance, base at the origin: a crown of overlapping leafy mounds (see bush)
    on a short trunk, about 2.3 x radius tall. Meant to be seen small and hazed."""
    geos = [bush(rng, radius * 0.78, lumps=60, tone=tone, segments=32, rings=18).transformed(frame([0, 0, radius * 1.25]))]
    n = int(rng.integers(5, 8))
    a0 = rng.uniform(0, 2 * math.pi)
    for k in range(n):
        a = a0 + 2 * math.pi * k / n + rng.normal() * 0.25
        rr = radius * rng.uniform(0.42, 0.62)
        c = np.array([math.cos(a), math.sin(a), 0.0]) * radius * rng.uniform(0.45, 0.62) + [0, 0, radius * rng.uniform(0.75, 1.5)]
        geos.append(bush(rng, rr, lumps=40, tone=tone, segments=28, rings=16).transformed(frame(c)))
    geos.append(paint(kit.tube(np.array([[0, 0, 0.0], [0, 0, radius * 0.8]]), radius * 0.08, 8), lin3(trunk)))
    return Geo.merge(geos)


# ------------------------------------------------------------------------------------------------- materials


def mat_bark(name="bark"):
    m, N = kit.material(name)
    co = N.new("ShaderNodeTexCoord").outputs["Object"]
    mp = N.new("ShaderNodeMapping", inputs={"Scale": (1.0, 1.0, 0.14)})
    N.set(mp, "Vector", co)
    stretch = mp.outputs[0]
    streak = N.noise(0.16, 6.0, 0.62, vector=stretch)
    patch = N.noise(0.035, 3.0, 0.5, vector=co)
    col = N.ramp(streak, [(0.28, lin("#2b2119")), (0.5, lin("#5a4636")), (0.72, lin("#8a7663"))])
    col = N.mix(N.math("MULTIPLY", N.smooth(patch, 0.52, 0.7), 0.55), col, lin("#7d8660"))
    p = N.principled(**{"Base Color": col, "Roughness": 0.88, "Specular IOR Level": 0.2})
    N.set(p, "Normal", N.bump(streak, 1.0, 3.0))
    N.output(p)
    return m


def mat_ground(name="ground"):
    m, N = kit.material(name)
    co = N.new("ShaderNodeTexCoord").outputs["Object"]
    n = N.noise(0.03, 4.0, 0.6, vector=co)
    col = N.ramp(n, [(0.3, lin("#1f3a16")), (0.55, lin("#355f20")), (0.8, lin("#4f7d2a"))])
    p = N.principled(**{"Base Color": col, "Roughness": 0.9, "Specular IOR Level": 0.1})
    N.output(p)
    return m


# ------------------------------------------------------------------------------------------------- numpy noise (seeded, periodic)


def hash01(ix, iy, seed=0):
    """A fixed integer hash of lattice points (int arrays) to floats in [0, 1): the same on every machine and run."""
    m = np.uint64(0xFFFFFFFF)
    h = (np.asarray(ix, np.int64).astype(np.uint64) * np.uint64(0x9E3779B1)
         + np.asarray(iy, np.int64).astype(np.uint64) * np.uint64(0x85EBCA77)
         + np.uint64(int(seed) & 0xFFFFFFFF) * np.uint64(0xC2B2AE3D)) & m
    h ^= h >> np.uint64(15)
    h = (h * np.uint64(0x2C1B3C6D)) & m
    h ^= h >> np.uint64(12)
    h = (h * np.uint64(0x297A2D39)) & m
    h ^= h >> np.uint64(15)
    return h.astype(np.float64) / 4294967296.0


def value_noise(x, y, seed=0, period_x=None):
    """Smooth value noise in [0, 1] on the unit lattice; period_x (an integer) makes it wrap in x."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    wrap = (lambda i: i % period_x) if period_x else (lambda i: i)
    a, b = hash01(wrap(ix), iy, seed), hash01(wrap(ix + 1), iy, seed)
    c, d = hash01(wrap(ix), iy + 1, seed), hash01(wrap(ix + 1), iy + 1, seed)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def fbm(x, y, seed=0, octaves=4, gain=0.5, period_x=None):
    """Summed value noise, in [0, 1]."""
    out, amp, tot = 0.0, 1.0, 0.0
    for k in range(octaves):
        f = 2 ** k
        out = out + amp * value_noise(np.asarray(x) * f, np.asarray(y) * f, seed + 31 * k, period_x * f if period_x else None)
        tot += amp
        amp *= gain
    return out / tot


def worley(x, y, seed=0, period_x=None):
    """Cellular noise on the unit lattice. Returns (f1, f2, id, ox, oy): the distances to the nearest and second
    nearest feature points, a random number in [0, 1) that is constant over each cell, and the offset from the
    nearest feature point. f2 - f1 is zero on the borders between cells. period_x (an integer) wraps it in x."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    f1, f2 = np.full(x.shape, 1e9), np.full(x.shape, 1e9)
    cid, ox, oy = np.zeros(x.shape), np.zeros(x.shape), np.zeros(x.shape)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cx, cy = ix + dx, iy + dy
            kx = cx % period_x if period_x else cx
            px = cx + 0.15 + 0.7 * hash01(kx, cy, seed)
            py = cy + 0.15 + 0.7 * hash01(kx, cy, seed + 1)
            d = np.hypot(x - px, y - py)
            closer = d < f1
            f2 = np.where(closer, f1, np.minimum(f2, d))
            cid = np.where(closer, hash01(kx, cy, seed + 2), cid)
            ox, oy = np.where(closer, x - px, ox), np.where(closer, y - py, oy)
            f1 = np.where(closer, d, f1)
    return f1, f2, cid, ox, oy


# ------------------------------------------------------------------------------------------------- more geometry helpers


def scaled(geo, k):
    """The same Geo, k times larger about its origin (attributes kept)."""
    return Geo(geo.verts * k, geo.quads, geo.tris, dict(geo.attrs))


def upright(geo):
    """Turn a sheet that grows along +Y and faces +Z into one that grows along +Z and faces -Y."""
    return Geo(geo.verts[:, [0, 2, 1]] * [1, -1, 1], geo.quads, geo.tris, dict(geo.attrs))


def oriented(geo, origin, along, face=(0, 0, 1), scale=1.0):
    """Place a sheet (growing +Y, facing +Z) so that it grows along `along` with its face as near `face` as it can."""
    y = unit(along)
    z = np.asarray(face, np.float64) - y * np.dot(face, y)
    if np.linalg.norm(z) < 1e-6:
        z = np.cross(y, [1.0, 0.0, 0.0])
    z = unit(z)
    return geo.transformed(frame(origin, np.stack([np.cross(y, z), y, z], 1) * scale))


def solid(geo, thickness):
    """Give an open sheet of quads a thickness: a closed shell (top, underside, rim), so a petal has substance and
    subsurface light has a volume to travel through. Per-vertex attributes are copied to the underside."""
    n = geo.normals()
    N = len(geo.verts)
    th = np.broadcast_to(np.asarray(thickness, np.float64), (N,))[:, None]
    verts = np.concatenate([geo.verts + n * th * 0.5, geo.verts - n * th * 0.5])
    q = geo.quads
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    key = e[:, 0] * N + e[:, 1]
    rim = e[~np.isin(key, e[:, 1] * N + e[:, 0])]
    side = np.stack([rim[:, 0], rim[:, 0] + N, rim[:, 1] + N, rim[:, 1]], 1)
    quads = np.concatenate([q, q[:, ::-1] + N, side])
    return Geo(verts, quads, attrs={k: np.concatenate([v, v]) for k, v in geo.attrs.items()})


def lathe(profile, segments=32):
    """Revolve a profile of (radius, z) points round the Z axis. Stores (angle / 2 pi, arc length fraction) in 'uvw'."""
    pr = np.asarray(profile, np.float64)
    ph = np.arange(segments) * 2 * np.pi / segments
    verts = np.stack([np.outer(pr[:, 0], np.cos(ph)), np.outer(pr[:, 0], np.sin(ph)),
                      np.repeat(pr[:, 1:2], segments, 1)], -1).reshape(-1, 3)
    i = np.arange(len(pr) - 1)[:, None] * segments + np.arange(segments)[None, :]
    j = np.arange(len(pr) - 1)[:, None] * segments + (np.arange(segments)[None, :] + 1) % segments
    quads = np.stack([i, j, j + segments, i + segments], -1).reshape(-1, 4)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))])
    uvw = np.stack([np.tile(ph / (2 * np.pi), len(pr)), np.repeat(s / max(s[-1], 1e-9), segments),
                    np.zeros(len(verts))], 1)
    return Geo(verts, quads, attrs={"uvw": uvw.astype(np.float32)})


def eulers_for(z_dirs, spins=None, x_hint=(1.0, 0.0, 0.0)):
    """XYZ Euler angles (radians, as core.scatter wants) that turn local +Z to each of z_dirs (N, 3), with a spin
    (radians) about that axis."""
    z = unit(np.asarray(z_dirs, np.float64).reshape(-1, 3))
    h = np.asarray(x_hint, np.float64)
    x = h - z * (z @ h)[:, None]
    bad = np.linalg.norm(x, axis=1) < 1e-6
    x[bad] = np.array([0.0, 1.0, 0.0]) - z[bad] * z[bad, 1:2]
    x = unit(x)
    y = np.cross(z, x)
    if spins is not None:
        c, s = np.cos(spins)[:, None], np.sin(spins)[:, None]
        x, y = x * c + y * s, y * c - x * s
    b = -np.arcsin(np.clip(x[:, 2], -1, 1))
    a = np.arctan2(y[:, 2], z[:, 2])
    c = np.arctan2(x[:, 1], x[:, 0])
    return np.stack([a, b, c], 1)


# ------------------------------------------------------------------------------------------------- the garden's plants, at true scale
# One unit is 2 mm. Each builder takes (rng, lod): lod 0 is the plant a bee flies past, 1 a plant across the lawn,
# 2 a plant at the far end of the garden. Base at the origin, growing along +Z.


def lawn_tuft(rng, lod=0):
    """Lawn grass left a little long: blades 4 to 8 cm."""
    return grass_tuft(rng, blades=(10, 7, 5)[lod], height=(20.0, 42.0), width=(1.7, 2.6, 3.8)[lod], spread=6.0,
                      segments=(8, 5, 3)[lod])


def meadow_tuft(rng, lod=0):
    """Taller grass for edges and corners: blades 10 to 18 cm."""
    return grass_tuft(rng, blades=(8, 6, 4)[lod], height=(50.0, 92.0), width=(2.2, 3.2, 4.6)[lod], spread=8.0,
                      lean=(0.15, 0.7), segments=(9, 6, 4)[lod])


def white_clover_leaf(rng, lod=0):
    """A white clover leaf: three leaflets about 1.6 cm long on a 4 to 7 cm stalk."""
    return scaled(clover_leaf(rng, stalk=rng.uniform(8.0, 14.0), light=lod > 0), 2.3)


def white_clover_head(rng, lod=0):
    """A white clover flower head about 2 cm across on a 6 to 8 cm stalk."""
    return scaled(clover_head(rng, stalk=rng.uniform(22.0, 32.0), light=lod > 0), 1.3)


# ---- shapes and colours shared by the flowers


def strap(u):
    """A strap-shaped ray floret: parallel sides, a blunt squared tip."""
    u = np.clip(u, 0, 1)
    return smoothstep(0.0, 0.16, u) ** 0.6 * (1 - 0.55 * smoothstep(0.9, 1.0, u) ** 2)


def obovate(u):
    """Widest two thirds of the way along (lavender ears, calendula leaves)."""
    return np.sin(np.pi * np.clip(u, 0, 1) ** 1.6) ** 0.7


def spiral(geo, k, count, radius, tilt, height=0.0, phase=0.0):
    """The k-th of `count` copies of a +Y-growing piece set on a golden-angle spiral round the Z axis."""
    R = rot("z", phase + k * 137.508) @ rot("x", tilt)
    return geo.transformed(frame(R @ np.array([0, radius, 0.0]) + np.array([0, 0, height]), R))


UV_PALE, UV_MID, UV_DARK, UV_RING = "#f3ecff", "#c7b0ff", "#5a25c9", "#3a119a"
UV_GUIDE = "#27107c"      # nectar_guides' stripes: darker than UV_RING, to hold against petals that glow


def ultraviolet_colour(rho, v=None, lines=(0.5,), ring=(0.16, 0.40), line_width=0.09):
    """A flower as a bee sees it, for the vertices of a petal: glowing violet-white, a bullseye at the centre (a
    bright middle inside a dark ring) and dark stripes running in to it. rho: distance from the flower's centre as a
    share of its radius; v: position across the petal (0..1), None for no stripes. Returns (colour, glow 0..1)."""
    rho = np.clip(np.asarray(rho, np.float64), 0, 1.2)
    col = blend(UV_PALE, UV_MID, smoothstep(0.55, 1.0, rho) * 0.55)
    dark = np.zeros(rho.shape)
    if v is not None:
        st = np.zeros(rho.shape)
        for l in lines:
            st = np.maximum(st, np.exp(-((np.asarray(v) - l) / line_width) ** 2))
        dark = st * smoothstep(ring[1] - 0.04, ring[1] + 0.08, rho) * smoothstep(1.0, 0.78, rho) * 0.9
        col = blend(col, UV_DARK, dark)
    band = smoothstep(ring[0], ring[0] + 0.05, rho) * smoothstep(ring[1] + 0.05, ring[1], rho)
    col = blend(col, UV_RING, band * 0.92)
    col = blend(col, "#ffffff", smoothstep(ring[0] + 0.02, ring[0] - 0.04, rho))
    return col, 1.0 - 0.8 * np.maximum(dark, band)


def glowing(geo, rgb, glow):
    """paint() plus the per-vertex 'glow' the ultraviolet material reads."""
    paint(geo, rgb)
    geo.attrs["glow"] = np.broadcast_to(np.asarray(glow, np.float32), (len(geo.verts),)).copy()
    return geo


def dusk(geo, amount=0.72):
    """Recolour the green parts of a bee's-eye flower: dim violet-grey, so the glowing flower leads."""
    c = geo.attrs["col"][:, :3]
    lum = c @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    geo.attrs["col"][:, :3] = c * (1 - amount) + (lum[:, None] * lin3("#6a55a8") * 2.2) * amount
    return geo


def bristles(geo, rng, density=0.5, length=(1.2, 2.4), width=0.16, colour="#e2e8d2"):
    """Short pale bristles as slim triangles standing on a Geo's surface (borage and marigold stems): the cheap
    kind, for plants that are instanced. Hero plants get real hair curves instead."""
    n = int(geo.area() * density)
    if n < 1:
        return None
    pts, nrm, _ = kit.sample_surface(geo, n, rng)
    d = unit(nrm + rng.normal(size=(n, 3)) * 0.45)
    side = unit(np.cross(d, rng.normal(size=(n, 3)))) * width * 0.5
    L = rng.uniform(*length, n)[:, None]
    verts = np.stack([pts - side, pts + side, pts + d * L], 1).reshape(-1, 3)
    return paint(Geo(verts, tris=np.arange(3 * n).reshape(n, 3)), lin3(colour))


# ---- Spanish lavender (Lavandula stoechas)


def lavender_head(rng, lod=0, length=13.0, radius=3.2):
    """The flower head of Spanish lavender, base at the origin, growing along +Z: a fat dark-purple spike of
    overlapping bracts in ranks, and on top the long pale petal-like 'ears'."""
    geos = []
    core = kit.uv_sphere((radius * 0.82, radius * 0.82, length * 0.52), (12, 10, 8)[lod], (8, 7, 6)[lod])
    t = smoothstep(-1, 1, core.verts[:, 2] / (length * 0.52))
    geos.append(paint(core, blend("#4a2a70", "#7a52b4", t * (0.4 if lod < 2 else 1.0))).transformed(frame([0, 0, length * 0.5])))
    ranks, rows = ((8, 7), (6, 5), (0, 0))[lod]
    if rows:
        br = sheet(length * 0.30, radius * 1.3, round_tip, *((5, 4) if lod == 0 else (3, 3)), cup=0.35, arch=0.25)
        ub = br.attrs["uvw"][:, 0]
        for j in range(rows):
            z = length * (0.06 + 0.82 * j / (rows - 1))
            rr = radius * (0.70 + 0.30 * math.sin(math.pi * (j + 0.6) / (rows + 0.4)))
            for i in range(ranks):
                a = 2 * math.pi * (i + 0.5 * (j % 2)) / ranks
                out = np.array([math.cos(a), math.sin(a), 0.0])
                g = oriented(br, out * rr * 0.78 + [0, 0, z], unit(out * 0.5 + [0, 0, 1.0]), out)
                geos.append(paint(g, blend("#56318a", "#8f66c8", ub) * rng.uniform(0.85, 1.12)))
                if lod == 0 and rng.random() < 0.3:                                   # a few tiny open flowers
                    f = kit.uv_sphere(0.55, 6, 4).transformed(frame(out * rr * 1.1 + [0, 0, z + length * 0.1]))
                    geos.append(paint(f, lin3("#2a1650")))
    for k in range((4, 3, 2)[lod]):
        L = rng.uniform(9.0, 13.0) * length / 13.0
        e = sheet(L, L * 0.44, obovate, *((10, 6), (6, 4), (3, 3))[lod], cup=0.10, fold=0.12, arch=rng.uniform(-0.12, 0.12))
        u, v = e.attrs["uvw"][:, 0], e.attrs["uvw"][:, 1]
        e.verts[:, 2] += 0.05 * L * np.sin(u * 9.0 + rng.uniform(0, 6)) * (2 * (v - 0.5)) * u
        col = blend(blend("#a77ae0", "#dcbcf8", u), "#8a60c8", np.exp(-((v - 0.5) / 0.08) ** 2) * 0.55 * (1 - 0.5 * u))
        a = rng.uniform(0, 2 * math.pi) if lod == 2 else 2 * math.pi * (k + rng.uniform(-0.2, 0.2)) / (4, 3, 2)[lod]
        out = np.array([math.cos(a), math.sin(a), 0.0])
        geos.append(oriented(paint(e, col * rng.uniform(0.92, 1.08)), out * radius * 0.25 + [0, 0, length * 0.93],
                             unit(out * rng.uniform(0.25, 0.6) + [0, 0, 1.0]), -out))
    return Geo.merge(geos)


def spanish_lavender(rng, lod=0, radius=105.0, height=(135.0, 190.0), bloom=0.85):
    """A bush of Spanish lavender: a grey-green mound of narrow leaves with flower heads standing clear of it.
    radius and height (shortest, tallest stem) in units; bloom is the share of stems in flower."""
    stems = (60, 36, 20)[lod]
    heads = [lavender_head(rng, lod) for _ in range(3)]
    lf = sheet(18.0, 2.6, leaf_shape, *((5, 3), (3, 2), (2, 2))[lod], fold=0.3, arch=-0.15)
    geos = []
    for _ in range(stems):
        a, lean = rng.uniform(0, 2 * math.pi), rng.uniform(0.1, 1.0) ** 0.8
        out = np.array([math.cos(a), math.sin(a), 0.0])
        h = rng.uniform(*height) * (1 - 0.38 * lean ** 2)
        base = out * rng.uniform(0, 0.3) * radius
        top = base + out * lean * radius * 0.85 + [0, 0, h]
        path = kit.polyline(np.array([base, base + out * lean * radius * 0.22 + [0, 0, h * 0.45], top]), (11, 8, 5)[lod])
        geos.append(paint(kit.tube(path, np.linspace(1.2, 0.6, len(path)), (5, 4, 3)[lod], round_start=False, round_end=False),
                          lin3("#8b9a78")))
        pairs = (12, 7, 4)[lod]
        for j in range(pairs):
            i = int((0.12 + 0.68 * j / pairs) * (len(path) - 1))
            tan = unit(path[i + 1] - path[i])
            B = kit.basis_from(tan)
            for sgn in (-1, 1):
                d = (B[:, 0] * math.cos(j * 1.57) + B[:, 1] * math.sin(j * 1.57)) * sgn
                g = oriented(lf, path[i], unit(d * 0.75 + tan * 0.65), tan, scale=rng.uniform(0.8, 1.25) * (1.0, 1.3, 1.7)[lod])
                geos.append(paint(g, blend("#7f9478", "#a9b99c", rng.random())))
        if rng.random() < bloom:
            tan = unit(path[-1] - path[-2])
            geos.append(place(heads[int(rng.integers(3))], path[-1], z=tan, scale=rng.uniform(0.95, 1.35) * (1.0, 1.1, 1.3)[lod],
                              spin=rng.uniform(0, 360)))
    # the mound of foliage the stems stand in: a lumpy dome clothed in narrow leaves
    mh = height[0] * 0.78
    mound = bush(rng, 1.0, lumps=18, tone=("#5a7350", "#8fa583"))
    mound = Geo(mound.verts * [radius * 0.86, radius * 0.86, mh * 0.62] + [0, 0, mh * 0.3], mound.quads, mound.tris, mound.attrs)
    geos.append(mound)
    n = (900, 620, 280)[lod]
    if n:
        pts, nrm, _ = kit.sample_surface(mound, n, rng)
        big = sheet(22.0, 3.2, leaf_shape, *((5, 3), (3, 2), (3, 2))[lod], fold=0.3, arch=-0.2)
        for p_, n_ in zip(pts, nrm):
            d = unit(n_ + np.array([0, 0, 0.8]) + rng.normal(size=3) * 0.45)
            g = oriented(big, p_ - n_ * 2.0, d, n_, scale=rng.uniform(0.8, 1.3) * (1.0, 1.8, 3.0)[lod])
            geos.append(paint(g, blend("#6f8f66", "#a9c09a", rng.random())))
    return Geo.merge(geos)


# ---- blue borage


def borage_star(rng, size=3.1, detail=0, ultraviolet=False):
    """An open borage star, centre at the origin, facing +Z: five pointed blue petals with a creased midrib, raised
    veins, a ruffled edge and real thickness (detail 0), the white ring of scales, the dark cone of anthers, and
    five slim sepals showing between the petals. Returns (flower Geo, sepal Geo)."""
    nu, nv = ((22, 13), (10, 7), (4, 3))[detail]
    p = sheet(size, size * 0.66, pointed_tip, nu, nv, cup=0.16, arch=-0.10)
    u, v = p.attrs["uvw"][:, 0], p.attrs["uvw"][:, 1]
    s = np.abs(v - 0.5) * 2
    rib = np.exp(-((v - 0.5) / 0.07) ** 2)
    veins = np.exp(-((np.abs(v - 0.5) - 0.20 * u - 0.03) / 0.035) ** 2) * smoothstep(0.1, 0.35, u) * smoothstep(0.95, 0.6, u)
    if detail == 0:
        p.verts[:, 2] += size * (-0.045 * rib * smoothstep(0.05, 0.3, u) + 0.022 * veins
                                 + 0.035 * np.sin(u * 11.0 + rng.uniform(0, 6)) * s ** 2 * u
                                 - 0.10 * smoothstep(0.72, 1.0, u) ** 2)
    else:
        p.verts[:, 2] += 0.05 * size * np.sin(u * 7.0 + rng.uniform(0, 6)) * (2 * (v - 0.5)) * u
    if ultraviolet:
        col, glow = ultraviolet_colour(0.12 + 0.88 * u, v, lines=(0.25, 0.5, 0.75), ring=(0.14, 0.34), line_width=0.06)
    else:
        blue = blend("#8db2ff", "#5f84f8", smoothstep(0.15, 1.0, u))
        blue = blend(blue, "#4a63e0", rib * 0.4)
        blue = blend(blue, "#6a8cf4", veins * 0.4)
        col = blend("#e9defc", blue, smoothstep(0.03, 0.24, u))
        col = blend(col, "#9a6fe0", smoothstep(0.7, 1.0, u) * 0.4)                   # violet tips
        glow = 0.0
    p = glowing(p, col, glow)
    if detail == 0:
        n0 = len(p.verts)
        p = solid(p, size * 0.05 * (0.45 + 0.55 * (1 - s ** 2)))
        if not ultraviolet:
            p.attrs["col"][n0:, :3] = blend(p.attrs["col"][n0:, :3], "#b9a6f0", 0.35)   # the paler underside
    petals = ring(p, 5, radius=0.32, tilt=9.0)
    seg = (8, 6) if detail < 2 else (5, 4)
    sc_col, an_col = (lin3("#ffffff"), lin3(UV_RING)) if ultraviolet else (lin3("#fbf8ff"), lin3("#2b1d3d"))
    scales = ring(glowing(kit.uv_sphere((0.3, 0.22, 0.34), *seg), sc_col, 1.0), 5, radius=0.62, tilt=0.0, height=0.2)
    anther = kit.tube(np.array([[0, 0.42, 0.15], [0, 0.34, 0.7], [0, 0.16, 1.25], [0, 0.03, 1.7]]) * (size / 3.1),
                      np.array([0.17, 0.2, 0.15, 0.06]) * (size / 3.1), 7 if detail < 2 else 4)
    cone = ring(glowing(anther, an_col, 0.25), 5, spin0=36.0)
    sp = sheet(size * 0.86, size * 0.2, pointed_tip, *((9, 5) if detail < 2 else (3, 3)), fold=0.35, arch=-0.12)
    sepals = ring(paint(sp, blend("#587f3a", "#7f9a52", sp.attrs["uvw"][:, 0])), 5, radius=0.2, tilt=-10.0, spin0=36.0,
                  height=-0.12)
    back = paint(kit.uv_sphere((0.55, 0.55, 0.4), 10, 6).transformed(frame([0, 0, -0.3])), lin3("#688a44"))
    return Geo.merge([petals, scaled(scales, size / 3.1), cone]), Geo.merge([sepals, scaled(back, size / 3.1)])


def borage_parts(rng, lod=0, height=(170.0, 250.0), bloom=1.0, ultraviolet=False, hero=None, branches=None, leaves=None,
                 stem=1.0):
    """A borage plant in its parts: (flowers Geo, green Geo, heads) where heads is a list of (centre, facing) for the
    open stars. A thick bristly stem with side branches, big rough leaves, and at each tip a nodding spray of
    hanging blue stars and pink-to-blue buds. height: (shortest, tallest) stem; bloom: the share of sprays in
    flower; branches, leaves: how many (default by lod); stem: thickness factor. hero: a facing vector; the top spray then arches toward -Y
    and its first star (heads[0]) looks that way."""
    H = rng.uniform(*height)
    K = 2.0                                                                          # a star 2.5 cm across
    lean = rng.normal(size=2) * 0.07
    ctrl = np.array([[0, 0, 0], [lean[0] * H * 0.5 + rng.normal() * 5, lean[1] * H * 0.5 + rng.normal() * 5, H * 0.45],
                     [lean[0] * H, lean[1] * H, H * 0.86]])
    main = kit.polyline(ctrl, (24, 12, 7)[lod])
    sides = (8, 6, 4)[lod]
    green = [paint(kit.tube(main, np.linspace(2.5, 1.2, len(main)) * stem, sides), lin3("#6f9148"))]
    tips = [(main[-1], unit(main[-1] - main[-2]), 0.0)]
    for b in range((5, 4, 3)[lod] if branches is None else branches):
        i = int(rng.uniform(0.35, 0.8) * (len(main) - 1))
        a = rng.uniform(0, 2 * math.pi)
        out = np.array([math.cos(a), math.sin(a), 0.0])
        L = H * rng.uniform(0.22, 0.34)
        br = kit.polyline(np.array([main[i], main[i] + out * L * 0.45 + [0, 0, L * 0.4], main[i] + out * L * 0.7 + [0, 0, L]]),
                          (12, 7, 5)[lod])
        green.append(paint(kit.tube(br, np.linspace(1.6, 0.9, len(br)), sides), lin3("#6f9148")))
        tips.append((br[-1], unit(br[-1] - br[-2]), a))
    for j in range((9, 6, 4)[lod] if leaves is None else leaves):                    # the big rough leaves
        f = 0.06 + 0.62 * j / 9
        i = int(f * (len(main) - 1))
        Ln = (64.0 - 44.0 * f) * rng.uniform(0.85, 1.15)
        lf = sheet(Ln, Ln * 0.5, leaf_shape, *((14, 9), (8, 5), (4, 3))[lod], fold=0.22, arch=-0.32)
        u, v = lf.attrs["uvw"][:, 0], lf.attrs["uvw"][:, 1]
        if lod == 0:                                                                 # puckered between the veins
            lf.verts[:, 2] += Ln * 0.025 * np.sin(u * 19.0 + 3 * np.abs(v - 0.5) * 8) * np.sin(np.abs(v - 0.5) * 15.0)
        col = blend(blend("#4c8036", "#7fae4e", u * rng.uniform(0.5, 1.0)), "#b4cf8a", np.exp(-((v - 0.5) / 0.05) ** 2) * 0.6)
        a = j * 2.39996 + rng.normal() * 0.3
        d = np.array([math.cos(a), math.sin(a), 0.0])
        green.append(oriented(paint(lf, col * rng.uniform(0.88, 1.08)), main[i] + d * 2.0, unit(d + [0, 0, 0.55]), (0, 0, 1)))
    flowers, heads = [], []
    for ti, (tip, tan, a0) in enumerate(tips):                                       # a nodding spray at each tip
        if ti and rng.random() > bloom:
            continue
        a = a0 + rng.uniform(-0.6, 0.6) if ti else rng.uniform(0, 2 * math.pi)
        if hero is not None and ti == 0:
            a = -math.pi / 2
        out = np.array([math.cos(a), math.sin(a), 0.0])
        t = np.linspace(0, 1, 9)
        axis = tip + out * (26.0 * t)[:, None] + np.array([0, 0, 1.0]) * (13.0 * np.sin(math.pi * t * 0.85) - 15.0 * t ** 2)[:, None]
        green.append(paint(kit.tube(axis, np.linspace(1.0, 0.45, 9), max(sides - 2, 3)), lin3("#7c8a4c")))
        nodes = (8, 6, 4)[lod]
        for k in range(nodes):
            at = axis[1 + int(k * 7 / nodes)]
            side = np.cross(out, [0, 0, 1.0]) * (1 if k % 2 else -1)
            hang = unit(out * 0.35 + side * 0.55 + [0, 0, -0.75] + rng.normal(size=3) * 0.12)
            Lp = rng.uniform(9.0, 15.0)
            end = at + hang * Lp
            is_hero = hero is not None and ti == 0 and k == 0
            green.append(paint(kit.tube(kit.polyline(np.array([at, (at + end) / 2 + [0, 0, 2.0], end]), 6), 0.4,
                                        max(sides - 3, 3)), lin3("#7c8a4c")))
            if k < nodes * 0.65 and (rng.random() < bloom or is_hero):
                face = unit(hero) if is_hero else unit(hang + out * 0.25)
                fl, sep = borage_star(rng, 3.1, min(lod, 2), ultraviolet)
                Mf = frame(end, kit.basis_from(face) @ rot("z", rng.uniform(0, 72)) * K)
                flowers.append(fl.transformed(Mf))
                green.append(sep.transformed(Mf))
                heads.append((end, face))
            else:
                bud, sep = borage_bud(rng, rng.uniform(0.75, 1.05))
                Mb = frame(end, kit.basis_from(-hang) * K)
                bud = glowing(bud, bud.attrs["col"][:, :3], 0.0)
                flowers.append(dusk(bud.transformed(Mb)) if ultraviolet else bud.transformed(Mb))
                green.append(sep.transformed(Mb))
    green = Geo.merge(green)
    return Geo.merge(flowers) if flowers else None, green, heads


def borage_stalk(rng, height=60.0, facing=(0.0, -0.97, -0.10), ultraviolet=False):
    """One open borage star on a stalk of its own, for a page that shows a single flower (borage_parts' spray has
    many stars, each as large as the next): the star (borage_star at detail 0, twice its drawn size as on the plants)
    at (0, 0, height) looking along `facing`; a stalk that comes up from the ground behind it (toward +Y), crooks over
    and holds it from the back; and a nodding bud either side of the crook on a short stalk of its own. No bristles:
    make_hero(..., stars=1) gives the stalks real hair. ultraviolet: the same flower as a bee sees it (the buds
    dimmed with dusk(); the green is left for the caller to dim, as make_hero does). Returns (flowers Geo, green Geo,
    heads) as borage_parts does, heads being [(centre, unit facing)] for the one star."""
    K = 2.0                                                                          # a star 2.5 cm across
    at, face = np.array([0.0, 0.0, float(height)]), unit(facing)
    top = at + [1.2, 5.6, 7.4]                                                       # where the stalk crooks over
    main = kit.polyline(np.array([[rng.normal() * 3.0, 11.0, 0.0], [2.5, 9.0, height * 0.55], top + [0.6, 1.2, -7.0],
                                  top]), 30)
    green = [paint(kit.tube(main, np.linspace(1.5, 0.75, len(main)), 8), lin3("#6f9148"))]
    crook = kit.polyline(np.array([top, top + [-0.7, -2.6, 1.3], at - face * 3.2 + [0.0, 0.0, 3.4], at - face * 0.9]),
                         16)
    green.append(paint(kit.tube(crook, np.linspace(0.75, 0.42, len(crook)), 7), lin3("#7c8a4c")))
    fl, sep = borage_star(rng, 3.1, 0, ultraviolet)
    Mf = frame(at, kit.basis_from(face) @ rot("z", rng.uniform(0, 72)) * K)
    flowers = [fl.transformed(Mf)]
    green.append(sep.transformed(Mf))
    for sx, size in ((1.0, 1.0), (-1.0, 0.8)):                                      # a bud either side
        hang = unit(np.array([sx * 0.82, 0.25, -0.48]) + rng.normal(size=3) * 0.06)
        end = top + [0.0, 0.0, -0.4] + hang * rng.uniform(8.5, 10.5)
        green.append(paint(kit.tube(kit.polyline(np.array([top, (top + end) / 2 + [0.0, 0.0, 1.6], end]), 8), 0.36, 5),
                           lin3("#7c8a4c")))
        bud, bsep = borage_bud(rng, size)
        Mb = frame(end, kit.basis_from(-hang) * K)
        bud = glowing(bud, bud.attrs["col"][:, :3], 0.0)
        flowers.append(dusk(bud.transformed(Mb)) if ultraviolet else bud.transformed(Mb))
        green.append(bsep.transformed(Mb))
    return Geo.merge(flowers), Geo.merge(green), [(at, face)]


def borage(rng, lod=0, bloom=1.0):
    """A borage plant as one mesh for instancing (see borage_parts); at lod 0 its stems carry mesh bristles."""
    fl, green, _ = borage_parts(rng, lod, bloom=bloom)
    geos = [paint(fl, fl.attrs["col"][:, :3]) if fl is not None else None, green]
    if lod == 0:
        geos.append(bristles(green, rng, 0.35))
    return Geo.merge(geos)


# ---- dandelion


def dandelion_head(rng, radius=9.0, lod=0, ultraviolet=False):
    """A dandelion flower head facing +Z, centre at the origin: strap florets on a spiral, flat at the rim and
    standing up toward the middle, over a cup of green bracts with the outer row turned down. Returns (flower Geo,
    green Geo)."""
    R = radius
    n = (150, 60, 22)[lod]
    res = ((8, 3), (5, 3), (3, 2))[lod]
    ph = rng.uniform(0, 360)
    geos = []
    for k in range(n):
        f = (k + 0.5) / n
        L = R * (1.0 - 0.60 * f) * rng.uniform(0.9, 1.06)
        w = R * (0.125, 0.19, 0.34)[lod] * (1 - 0.3 * f)
        fl = sheet(L, w, strap, *res, fold=0.25, arch=-0.14 * (1 - f) + 0.05)
        u, v = fl.attrs["uvw"][:, 0], fl.attrs["uvw"][:, 1]
        r0 = R * 0.24 * (1 - f) ** 0.7
        tilt = 3.0 + 80.0 * f ** 1.25 + rng.normal() * 4.0
        if ultraviolet:
            rho = (r0 + L * u * math.cos(math.radians(tilt))) / R
            col, glow = ultraviolet_colour(rho, np.full(len(u), 0.5 if k % 5 == 0 else 9.0), ring=(0.15, 0.42), line_width=0.3)
        else:
            col = blend(blend("#ffd61a", "#f7ac00", f ** 0.8), "#e89a00", smoothstep(0.3, 0.0, u) * 0.5) * rng.uniform(0.93, 1.05)
            glow = 0.0
        geos.append(spiral(glowing(fl, col, glow), k, n, r0, tilt, height=R * 0.06 * f, phase=ph))
    if lod == 0:                                                                     # the styles standing in the middle
        for k in range(26):
            a, r = rng.uniform(0, 2 * math.pi), R * 0.16 * math.sqrt(rng.random())
            top = np.array([r * math.cos(a) * 1.5, r * math.sin(a) * 1.5, R * rng.uniform(0.28, 0.42)])
            st = kit.tube(np.array([[r * math.cos(a), r * math.sin(a), 0.0], top]), 0.13, 4)
            geos.append(glowing(st, lin3("#ffffff") if ultraviolet else lin3("#f2a500"), 1.0 if ultraviolet else 0.0))
    green = [paint(kit.uv_sphere((R * 0.42, R * 0.42, R * 0.32), 12, 8).transformed(frame([0, 0, -R * 0.22])), lin3("#5d8f3a"))]
    br = sheet(R * 0.95, R * 0.2, pointed_tip, *((7, 3) if lod < 2 else (3, 2)), fold=0.2, arch=0.25)
    cb = blend("#5d8f3a", "#3f6b2a", br.attrs["uvw"][:, 0])
    green.append(ring(paint(br, cb), 13 if lod < 2 else 6, radius=R * 0.2, tilt=58.0, height=-R * 0.45))
    if lod < 2:
        out = sheet(R * 0.62, R * 0.17, pointed_tip, 6, 3, fold=0.2, arch=-0.55)
        green.append(ring(paint(out, blend("#5d8f3a", "#4a7a30", out.attrs["uvw"][:, 0])), 10, radius=R * 0.3, tilt=-28.0,
                          spin0=18.0, height=-R * 0.42))
    return Geo.merge(geos), Geo.merge(green)


def dandelion_leaf(rng, length=60.0, lod=0):
    """A dandelion leaf growing along +Y, facing +Z: lobes cut back toward the stalk like teeth, a pale midrib."""
    teeth = int(rng.integers(4, 7))
    ph = rng.uniform(0, 0.5)

    def profile(u):
        k = u * teeth + ph
        lobe = (k - np.floor(k)) ** 0.7
        w = (0.30 + 0.70 * lobe) * (0.45 + 0.55 * u ** 0.6)
        return np.where(u > (teeth - 0.5 - ph) / teeth, np.sin(np.pi * np.clip(u, 0, 1) ** 2.2) ** 0.5 * 0.95, w) * smoothstep(0.0, 0.05, u)

    lf = sheet(length, length * 0.30, profile, (34, 16, 8)[lod], (5, 3, 3)[lod], fold=0.18, arch=rng.uniform(-0.05, 0.22))
    u, v = lf.attrs["uvw"][:, 0], lf.attrs["uvw"][:, 1]
    lf.verts[:, 2] += length * 0.012 * np.sin(u * 30.0) * np.abs(v - 0.5) * 2
    col = blend(blend("#3f7a2a", "#6da23c", u * rng.uniform(0.5, 1.0)), "#b9cf8c", np.exp(-((v - 0.5) / 0.07) ** 2) * 0.7)
    return paint(lf, col * rng.uniform(0.88, 1.08))


def dandelion_parts(rng, lod=0, ultraviolet=False, stalk=None, facing=None, leaves=None, extra=True):
    """A dandelion plant in its parts: (flowers Geo, green Geo, heads [(centre, facing)]). A rosette of toothed
    leaves on the ground and one to three hollow stalks, each with a flower head. stalk: the first stalk's height
    (default 35 to 90 units); facing: the way its head looks."""
    green, flowers, heads = [], [], []
    for k in range(leaves if leaves is not None else int(rng.integers(7, 12))):
        a = k * 2.39996 + rng.normal() * 0.25
        d = np.array([math.cos(a), math.sin(a), 0.0])
        lf = dandelion_leaf(rng, rng.uniform(42.0, 78.0), lod)
        green.append(oriented(lf, d * 1.5, unit(d + [0, 0, rng.uniform(0.08, 0.45)]), (0, 0, 1)))
    for s in range(int(rng.integers(1, 4)) if extra else 1):
        h = (stalk if (s == 0 and stalk) else rng.uniform(35.0, 90.0))
        a = rng.uniform(0, 2 * math.pi)
        lean = np.array([math.cos(a), math.sin(a), 0.0]) * rng.uniform(0.0, 0.22) * h * (0.3 if s == 0 and stalk else 1.0)
        top = lean + [0, 0, h]
        face = unit(facing) if (s == 0 and facing is not None) else unit(lean * 0.6 / h + [rng.normal() * 0.1, rng.normal() * 0.1, 1.0])
        R = rng.uniform(8.0, 10.0)
        path = kit.polyline(np.array([[0, 0, 0], lean * 0.35 + [0, 0, h * 0.5], top - face * R * 2.2, top - face * R * 0.55]),
                            (16, 9, 5)[lod])
        col = blend("#9dbb6a", "#c9a59a", smoothstep(0.5, 0.0, np.linspace(0, 1, len(path))) * 0.5)
        tube = kit.tube(path, np.linspace(1.25, 0.95, len(path)), (7, 5, 4)[lod])
        green.append(paint(tube, blend("#9dbb6a", "#b98f86", smoothstep(0.55, 0.0, tube.attrs["along"]) * 0.5)))
        fl, gr = dandelion_head(rng, R, lod, ultraviolet)
        Mh = frame(top, kit.basis_from(face) @ rot("z", rng.uniform(0, 360)))
        flowers.append(fl.transformed(Mh))
        green.append(gr.transformed(Mh))
        heads.append((top, face))
    return Geo.merge(flowers), Geo.merge(green), heads


def dandelion(rng, lod=0):
    """A dandelion plant as one mesh for instancing (see dandelion_parts)."""
    fl, green, _ = dandelion_parts(rng, lod)
    return Geo.merge([paint(fl, fl.attrs["col"][:, :3]), green])


# ---- pot marigold (calendula)


def marigold_head(rng, radius=14.0, lod=0, ultraviolet=False):
    """A pot marigold flower facing +Z, centre at the origin: three rows of long orange ray florets with grooved
    faces and real thickness (lod 0) round a domed disc of tiny florets, darker toward the middle. Returns (flower
    Geo, green Geo)."""
    R = radius
    geos = []
    for row, (count, Lf, tilt, r0) in enumerate(((30, 0.78, 5.0, 0.26), (27, 0.68, 15.0, 0.24), (21, 0.56, 28.0, 0.22), (14, 0.42, 44.0, 0.2))[:(4, 3, 2)[lod]]):
        if lod == 2:
            count = count // 2
        ph = rng.uniform(0, 360)
        for k in range(count):
            L = R * Lf * rng.uniform(0.93, 1.06)
            w = R * (0.155 if lod < 2 else 0.31)
            fl = sheet(L, w, strap, *((12, 7), (6, 3), (3, 2))[lod], cup=0.06, arch=-0.16 + 0.05 * row)
            u, v = fl.attrs["uvw"][:, 0], fl.attrs["uvw"][:, 1]
            if lod == 0:
                groove = np.exp(-((v - 0.33) / 0.07) ** 2) + np.exp(-((v - 0.67) / 0.07) ** 2)
                fl.verts[:, 2] -= w * 0.06 * groove * smoothstep(0.05, 0.25, u)
                fl.verts[:, 2] += w * 0.10 * smoothstep(0.93, 1.0, u) * np.abs(np.sin(3 * np.pi * v))      # the notched tip
            if ultraviolet:
                col, glow = ultraviolet_colour(r0 + Lf * u, v, lines=(0.5,), ring=(0.2, 0.44), line_width=0.16)
            else:
                col = blend(blend("#f47400", "#ff9d1c", smoothstep(0.0, 0.7, u)), "#d85a00", smoothstep(0.22, 0.0, u) * 0.7)
                col = col * rng.uniform(0.92, 1.06)
                glow = 0.0
            fl = glowing(fl, col, glow)
            if lod == 0:
                fl = solid(fl, 0.14)
            Rm = rot("z", ph + 360.0 * k / count + rng.normal() * 2.0) @ rot("x", tilt + rng.normal() * 3.0)
            geos.append(fl.transformed(frame(Rm @ np.array([0, R * r0, 0.0]) + [0, 0, R * 0.03 * row], Rm)))
    n = (90, 36, 0)[lod]
    for k in range(n):                                                               # the disc florets
        f = (k + 0.5) / n
        r, a = R * 0.26 * math.sqrt(f), k * 2.39996
        z = R * 0.11 * (1 - f) + R * 0.03
        b = kit.uv_sphere((R * 0.036, R * 0.036, R * 0.05), 6, 4).transformed(frame([r * math.cos(a), r * math.sin(a), z]))
        if ultraviolet:
            col, glow = ultraviolet_colour(np.full(len(b.verts), 0.26 * math.sqrt(f)), ring=(0.2, 0.44))
        else:
            col, glow = blend(blend("#9a4a10", "#d9700c", smoothstep(0.05, 0.5, f)), "#f9a51c", smoothstep(0.5, 0.95, f)), 0.0
        geos.append(glowing(b, col, glow))
    dome = kit.uv_sphere((R * 0.27, R * 0.27, R * 0.13), 16, 8).transformed(frame([0, 0, R * 0.02]))
    if ultraviolet:
        dc, dg = ultraviolet_colour(np.hypot(dome.verts[:, 0], dome.verts[:, 1]) / R, ring=(0.2, 0.44))
    else:
        dc, dg = blend("#9a4a10", "#e07a0e", smoothstep(0.05, 0.26, np.hypot(dome.verts[:, 0], dome.verts[:, 1]) / R)), 0.0
    geos.append(glowing(dome, dc, dg))
    green = [paint(kit.uv_sphere((R * 0.36, R * 0.36, R * 0.24), 12, 8).transformed(frame([0, 0, -R * 0.12])), lin3("#6a9a44"))]
    br = sheet(R * 0.5, R * 0.13, pointed_tip, 5, 3, fold=0.2, arch=0.2)
    green.append(ring(paint(br, blend("#6a9a44", "#557f36", br.attrs["uvw"][:, 0])), 16 if lod < 2 else 8, radius=R * 0.26,
                      tilt=28.0, height=-R * 0.2))
    return Geo.merge(geos), Geo.merge(green)


def marigold_parts(rng, lod=0, ultraviolet=False, height=None, facing=None, branches=None, bloom=1.0):
    """A pot marigold plant in its parts: (flowers Geo, green Geo, heads [(centre, facing)]). A ridged stem with
    one or two side branches, soft spoon-shaped leaves, a flower (or a bud) at each tip. height: of the first
    flower (default 110 to 170 units); facing: the way it looks."""
    H = height or rng.uniform(110.0, 170.0)
    green, flowers, heads = [], [], []
    sides = (7, 5, 4)[lod]
    f0 = unit(facing) if facing is not None else unit([rng.normal() * 0.18, rng.normal() * 0.18, 1.0])
    top = np.array([rng.normal() * H * 0.05, rng.normal() * H * 0.05, H])
    stems = [(np.zeros(3), top, f0, 2.0)]
    for b in range(int(rng.integers(1, 3)) if branches is None else branches):
        a = rng.uniform(0, 2 * math.pi)
        out = np.array([math.cos(a), math.sin(a), 0.0])
        base = top * rng.uniform(0.3, 0.55)
        end = base + out * H * rng.uniform(0.22, 0.34) + [0, 0, H * rng.uniform(0.3, 0.5)]
        stems.append((base, end, unit(out * 0.3 + [0, 0, 1.0]), 1.5))
    for si, (a, b, face, r) in enumerate(stems):
        R = rng.uniform(12.5, 15.5) * (1.0 if si == 0 else 0.9)
        mid = (a + b) / 2 + np.array([rng.normal() * 4, rng.normal() * 4, 0.0])
        if si:
            mid = a + (b - a) * [0.75, 0.75, 0.35]
        path = kit.polyline(np.array([a, mid, b - face * R * 1.2, b - face * R * 0.2]), (14, 8, 5)[lod])
        green.append(paint(kit.tube(path, np.linspace(r, r * 0.6, len(path)), sides), lin3("#6a9a44")))
        Mh = frame(b, kit.basis_from(face) @ rot("z", rng.uniform(0, 360)))
        if si == 0 or rng.random() < bloom:
            fl, gr = marigold_head(rng, R, lod, ultraviolet)
            flowers.append(fl.transformed(Mh))
            green.append(gr.transformed(Mh))
            heads.append((b, face))
        else:
            bud = kit.uv_sphere((R * 0.3, R * 0.3, R * 0.36), 10, 7)
            green.append(paint(bud, blend("#6a9a44", "#f08a10", smoothstep(0.5, 1.0, bud.verts[:, 2] / (R * 0.36)))).transformed(Mh))
        for j in range((4, 3, 2)[lod] if si == 0 else 2):
            i = int((0.12 + 0.6 * j / 4) * (len(path) - 1))
            Ln = rng.uniform(30.0, 48.0) * (1 - 0.35 * j / 4)
            lf = sheet(Ln, Ln * 0.3, obovate, *((10, 5), (6, 3), (3, 3))[lod], fold=0.15, arch=-0.22)
            u, v = lf.attrs["uvw"][:, 0], lf.attrs["uvw"][:, 1]
            lf.verts[:, 2] += Ln * 0.02 * np.sin(u * 13.0) * np.abs(v - 0.5) * 2
            col = blend(blend("#5f9a3c", "#8cbc58", u), "#b3d48a", np.exp(-((v - 0.5) / 0.06) ** 2) * 0.5)
            aa = j * 2.39996 + si
            d = np.array([math.cos(aa), math.sin(aa), 0.0])
            green.append(oriented(paint(lf, col * rng.uniform(0.9, 1.08)), path[i], unit(d + [0, 0, 0.6]), (0, 0, 1)))
    return Geo.merge(flowers), Geo.merge(green), heads


def pot_marigold(rng, lod=0, bloom=1.0):
    """A pot marigold plant as one mesh for instancing (see marigold_parts)."""
    fl, green, _ = marigold_parts(rng, lod, bloom=bloom)
    return Geo.merge([paint(fl, fl.attrs["col"][:, :3]), green])


# ---- the bean row


def bean_leaf(rng, size=44.0, lod=0, turn=0.0):
    """One bean leaf at the origin, its stalk growing along +Y: three broad pointed leaflets."""
    geos = []
    res = ((9, 6), (5, 4), (3, 3))[lod]
    stalk = size * 0.7
    geos.append(paint(kit.tube(np.array([[0, 0, 0.0], [0, stalk, size * 0.08]]), size * 0.02, 4, round_start=False, round_end=False),
                      lin3("#7fa84a")))
    for k, (ang, sc) in enumerate(((0.0, 1.0), (62.0, 0.86), (-62.0, 0.86))):
        lf = sheet(size * sc, size * sc * 0.8, pointed_tip, *res, fold=0.16, arch=-0.25)
        u, v = lf.attrs["uvw"][:, 0], lf.attrs["uvw"][:, 1]
        col = blend(blend("#3f8030", "#63a640", u * rng.uniform(0.5, 1.0)), "#a9cf7a", np.exp(-((v - 0.5) / 0.05) ** 2) * 0.5)
        if rng.random() < turn:
            col = blend(col, "#d9c04a", rng.uniform(0.4, 0.9))
        geos.append(paint(lf, col * rng.uniform(0.88, 1.08)).transformed(frame([0, stalk, size * 0.08], rot("z", ang) @ rot("x", -8.0))))
    return Geo.merge(geos)


def bean_row(rng, length=2000.0, season="spring", lod=0, cane=960.0, gap=150.0, foot=170.0):
    """A row of runner beans on canes, centred on the origin and running along X: pairs of bamboo canes leaning
    together and tied to a ridge cane, each with a vine twining up it, three-part leaves, and scarlet flowers (spring
    and summer) or long green pods (summer and autumn). In spring the vines are two thirds of the way up.
    length of the row, cane length, gap between pairs and each foot's distance from the row's line, in units."""
    reach = {"spring": 0.66, "late_spring": 0.72, "summer": 1.0, "autumn": 1.0}[season]
    turn = 0.45 if season == "autumn" else 0.0
    pairs = max(2, int(length / gap) + 1)
    cross = 0.9                                                                      # where along the cane the pair crosses
    zc = math.sqrt(max((cane * cross) ** 2 - foot ** 2, 1.0))
    geos = []
    bamboo = lambda p, r: paint(kit.tube(p, r, (7, 5, 4)[lod]), blend("#cbb57c", "#a89258", rng.random()))
    geos.append(bamboo(np.array([[-length / 2 - 60, 0, zc + 7], [length / 2 + 60, 0, zc + 7.0]]), 5.0))
    leaves = [bean_leaf(rng, rng.uniform(38.0, 50.0), lod, turn) for _ in range(5)]
    for i in range(pairs):
        x = -length / 2 + length * i / (pairs - 1) + rng.normal() * 6
        for sgn in (-1, 1):
            a = np.array([x + rng.normal() * 5, sgn * foot, 0.0])
            d = unit(np.array([x, 0.0, zc]) - a)
            geos.append(bamboo(np.array([a, a + d * cane]), np.array([6.0, 4.2])))
            if lod < 2:                                                              # the joints of the bamboo
                for t in np.arange(0.12, 1.0, 0.17):
                    geos.append(paint(kit.tube(np.array([a + d * (cane * t - 1.5), a + d * (cane * t + 1.5)]), 6.6 - 2 * t, 6,
                                               round_start=False, round_end=False), lin3("#8f7a48")))
            top = reach * rng.uniform(0.8, 1.05)
            n = (70, 36, 16)[lod]
            t = np.linspace(0.01, min(top, 0.98), n)
            B = kit.basis_from(d)
            turns = 9.0 * top
            ph = rng.uniform(0, 2 * math.pi)
            ang = ph + 2 * math.pi * turns * t / max(top, 1e-6) * top
            vine = a + d * (cane * t)[:, None] + (B[:, 0] * np.cos(ang)[:, None] + B[:, 1] * np.sin(ang)[:, None]) * 7.5
            geos.append(paint(kit.tube(vine, np.linspace(1.9, 0.9, n), (5, 4, 3)[lod]), lin3("#6f9a44")))
            for j in range(int((22, 20, 18)[lod] * top)):
                f = (j + rng.uniform(0.2, 0.8)) / ((22, 20, 18)[lod] * top)
                p = vine[min(int(f * (n - 1)), n - 1)]
                az = rng.uniform(0, 2 * math.pi)
                out = unit(np.array([math.cos(az), math.sin(az) + 0.5 * sgn, 0.25]))
                lfg = leaves[int(rng.integers(len(leaves)))]
                geos.append(oriented(lfg, p, out, (0, 0, 1), scale=rng.uniform(0.8, 1.2) * (1.0, 1.2, 1.5)[lod]))
                if lod < 2 and season != "autumn" and f > 0.35 and rng.random() < 0.3:          # scarlet flowers
                    for q in range(4):
                        c = p + out * (16.0 + 5 * q) + [0, 0, 10.0 + 4 * q]
                        geos.append(paint(kit.uv_sphere((3.4, 2.6, 3.8), 7, 5).transformed(frame(c)), lin3("#d62a1e")))
                if lod < 2 and season in ("summer", "autumn") and rng.random() < 0.3:           # pods
                    c = p + out * 14.0
                    geos.append(paint(kit.tube(np.array([c, c + [0, 0, -30.0], c + [2, 2, -64.0]]), np.array([1.5, 3.2, 1.2]), 5),
                                      lin3("#6fa040")))
    return Geo.merge(geos)


# ---- hero plants: one full-detail flower a shot can place, as people see it or as a bee does


def mat_ultraviolet(name="garden.ultraviolet", strength=2.4):
    """The bee's-eye flower: its painted colour glowing by the per-vertex 'glow'."""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m, N = kit.material(name)
    col = N.attr("col", "Color")
    p = N.principled(**{"Base Color": col, "Roughness": 0.55, "Specular IOR Level": 0.2, "Sheen Weight": 0.3})
    N.set(p, "Emission Color", col)
    N.set(p, "Emission Strength", N.math("MULTIPLY", N.attr("glow", "Fac"), strength))
    N.output(p)
    return m


def shared_material(role):
    """The garden's 'petal' or 'leafy' material (made once per scene), shared by the garden and the hero plants."""
    name = f"garden.{role}"
    m = bpy.data.materials.get(name)
    if m:
        return m
    if role == "petal":
        # a short scattering distance: petals built with real thickness go dark if light can cross them
        return kit.mat_attr_soft(name, rough=0.5, translucent=0.22, sheen=0.4, sss=0.2, sss_scale=0.08, spec=0.3, vary=0.05)
    return kit.mat_attr_soft(name, rough=0.45, translucent=0.4, vary=0.14, spec=0.35)


HERO_KINDS = ("borage", "clover", "dandelion", "lavender", "marigold")


# the stream one borage star on its stalk draws from (make_hero(..., stars=1)), apart from the spray's
_ONE_STAR = 505


def make_hero(kind, collection=None, location=(0, 0, 0), seed=0, name=None, ultraviolet=False, facing=None,
              height=None, yaw=0.0, scale=1.0, hair=True, head_at=None, stars=None):
    """Stand one full-detail plant at an exact point and return its root empty.

    kind: "dandelion", "borage" (one nodding spray on its stem), "marigold" (the pot marigold), "clover" (a white
      clover head with leaves) or "lavender" (one stem of Spanish lavender).
    stars: borage only: 1 for one open star on a stalk of its own with a bud either side (borage_stalk) instead of
      the spray; its default height is 60 and it looks toward -Y and a little down.
    location: the foot of the plant on the ground; yaw (degrees) turns it; scale enlarges it.
    height: of the flower above the ground in units, before scale (default: the kind's own).
    head_at: instead of location and height, the world point where the centre of the flower is to be (the foot is
      then put under it on the ground at z = 0 and the stalk made that long).
    facing: the way the flower looks (a vector in the plant's own frame, before yaw); default up, a little toward
      -Y; borage hangs its star toward -Y and down by default. Borage's spray arches toward -Y, so yaw points it.
    ultraviolet: the same flower (same seed, same shape) as a bee sees it: glowing violet-white with a bullseye
      centre and stripes running in to the nectar, on dimmed violet-grey greenery. Dandelion, borage and marigold.
    hair: real hair curves for the bristles of borage and marigold stems.
    Objects: '<name>' (root), '<name>.flower', '<name>.green', '<name>.bristles' (if any) and '<name>.head', an
    empty at the centre of the flower with +Z along the way it faces (focus and landing target).
    """
    assert kind in HERO_KINDS, kind
    if stars is not None and (kind != "borage" or stars != 1):
        raise ValueError(f"make_hero: stars={stars!r} for a {kind}: only a borage takes stars, and only 1")
    key = [seed, HERO_KINDS.index(kind)] if stars is None else [seed, _ONE_STAR]
    rng = np.random.default_rng(key)
    coll = collection or bpy.context.scene.collection
    name = name or f"hero.{kind}"
    if head_at is not None:
        height = float(head_at[2]) / scale
    hairy, bristle = None, (1.0, 2.6, 1.0)                   # what carries bristles; their lengths, uniform(lo, hi) * k
    if kind == "dandelion":
        fl, green, heads = dandelion_parts(rng, 0, ultraviolet, stalk=height or 70.0, facing=facing or (0.0, -0.45, 1.0), extra=False)
    elif kind == "marigold":
        fl, green, heads = marigold_parts(rng, 0, ultraviolet, height=height or 130.0, facing=facing or (0.0, -0.5, 1.0), branches=1,
                                          bloom=0.0)
        hairy, bristle = green, (1.0, 2.6, 0.6)
    elif kind == "borage" and stars == 1:
        fl, green, heads = borage_stalk(rng, height or 60.0, facing or (0.0, -0.97, -0.10), ultraviolet)
        hairy, bristle = green, (0.8, 2.0, 1.0)
    elif kind == "borage":
        h, face = height or 150.0, facing or (0.0, -0.75, -0.55)
        H = (h + 8.0) / 0.86
        for _ in range(2):                                                           # the star hangs below the tip: solve the stem
            _, _, heads = borage_parts(np.random.default_rng(key), 2, height=(H, H), hero=face, branches=0, leaves=4, stem=0.6)
            H *= h / heads[0][0][2]
        fl, green, heads = borage_parts(rng, 0, height=(H, H), bloom=1.0, ultraviolet=ultraviolet, hero=face, branches=0, leaves=4,
                                        stem=0.6)
        hairy = green
    elif kind == "clover":
        h = height or 36.0
        g = scaled(clover_head(rng, stalk=h / 1.3), 1.3)
        fl, heads = g, [(np.array([0.0, 0.0, h]), np.array([0.0, 0.0, 1.0]))]
        green = Geo.merge([white_clover_leaf(rng).transformed(frame([8 * math.cos(a), 8 * math.sin(a), 0], rot("z", math.degrees(a))))
                           for a in (0.4, 2.3, 4.4)])
    else:
        h = height or 190.0
        path = kit.polyline(np.array([[0, 0, 0], [rng.normal() * 6, rng.normal() * 6, h * 0.5], [0, 0, h - 13.0]]), 16)
        green = [paint(kit.tube(path, np.linspace(1.2, 0.6, len(path)), 6), lin3("#8b9a78"))]
        lf = sheet(18.0, 2.6, leaf_shape, 6, 3, fold=0.3, arch=-0.15)
        for j in range(12):
            i = int((0.08 + 0.6 * j / 12) * (len(path) - 1))
            for sgn in (-1, 1):
                d = np.array([math.cos(j * 1.57), math.sin(j * 1.57), 0.0]) * sgn
                green.append(oriented(paint(lf, blend("#7f9478", "#a9b99c", rng.random())), path[i], unit(d * 0.75 + [0, 0, 0.65]), (0, 0, 1)))
        green = Geo.merge(green)
        fl, heads = lavender_head(rng, 0).transformed(frame(path[-1])), [(np.array([0.0, 0.0, h - 6.0]), np.array([0.0, 0.0, 1.0]))]
    at, face = heads[0]
    if head_at is not None:
        location = np.asarray(head_at, np.float64) - rot("z", yaw) @ at * scale
    root = kit.empty(name, coll, matrix=frame(location, rot("z", yaw) * scale))
    petal, leafy = shared_material("petal"), shared_material("leafy")
    if ultraviolet and kind in ("dandelion", "marigold", "borage"):
        fl.to_object(f"{name}.flower", coll, root, mat_ultraviolet())
        green = dusk(green)
    else:
        paint(fl, fl.attrs["col"][:, :3]).to_object(f"{name}.flower", coll, root, petal)
    green.to_object(f"{name}.green", coll, root, leafy)
    if hair and hairy is not None:
        n = int(hairy.area() * (1.6 if kind == "borage" else 0.5))
        pts, nrm, _ = kit.sample_surface(hairy, n, rng)
        tint = np.tile(np.array([0.55, 0.5, 0.8, 1.0] if ultraviolet else [0.82, 0.86, 0.74, 1.0]), (n, 1))
        lengths = rng.uniform(bristle[0], bristle[1], n) * bristle[2]
        kit.hair_object(f"{name}.bristles", pts, nrm, lengths, rng, coll, root,
                        kit.mat_fuzz(f"{name}.bristle", rough=0.3), points=3, root_radius=0.05, tip_radius=0.012, jitter=0.35,
                        curve_attrs={"root_col": tint, "tip_col": np.ones((n, 4)) * ([0.8, 0.75, 1.0, 1.0] if ultraviolet else 1.0)})
    kit.empty(f"{name}.head", coll, root, frame(at, kit.basis_from(face)))
    return root


def _joined(n, edges):
    """For each of n vertices, the lowest index among the vertices it is joined to through `edges` (E, 2): a label
    that is the same within a connected piece of a mesh and differs between pieces."""
    label = np.arange(n)
    while True:
        new = label.copy()
        np.minimum.at(new, edges[:, 0], label[edges[:, 1]])
        np.minimum.at(new, edges[:, 1], label[edges[:, 0]])
        new = np.minimum(new, new[new])
        if np.array_equal(new, label):
            return label
        label = new


def nectar_guides(flower, head, lines=(), spokes=0, width=0.2, sharp=2.0, run=(0.4, 0.78), colour=UV_GUIDE,
                  strength=1.0, glow=0.02):
    """Paint nectar guides again on a built bee's-eye flower (make_hero(..., ultraviolet=True)): dark stripes down
    every petal or ray, running in to the bullseye, strong enough to read where the flower glows (the stripes
    ultraviolet_colour paints are a mid violet that the glow washes out). Only the mesh's 'col' and 'glow' change,
    so the flower keeps the shape of its twin as people see it.

    flower: the '<name>.flower' mesh object; head: its '<name>.head' empty, under the same parent (the flower's
    centre, +Z the way it faces). The mesh is taken apart into its joined pieces; a piece that reaches outward from
    the centre over a quarter of the flower's radius is a petal or a ray (the disc, the styles and the buds are left
    alone). Each is measured along itself and across it (-1 at one edge, 0 at its midrib, 1 at the other), and:
      lines     where the stripes run across a petal, in that measure, each `width` in half width;
      spokes    instead, for a flower of many narrow florets: that many lines evenly round the flower, each made of
                the whole florets that lie along it (`width` is then half a line's width in degrees);
      sharp     how square a stripe's edge is, the power of its profile (2 a soft bell, 8 a band): a petal that glows
                stays pale wherever any glow is left, so a narrow ray needs a band;
      run       where along the flower's radius the stripes begin and end (0 the centre, 1 the tips);
      colour    the stripes' colour (a hex string), `strength` how much of it, `glow` how much a stripe still glows.
    Raises ValueError, before changing anything, for a flower that is not a mesh with 'col' and 'glow' or a head
    under another parent. Returns how many petals or rays were striped."""
    if flower.type != "MESH" or "col" not in flower.data.attributes or "glow" not in flower.data.attributes:
        raise ValueError(f"nectar_guides: {flower.name} is not a bee's-eye flower (a mesh with 'col' and 'glow')")
    if head.parent is not flower.parent:
        raise ValueError(f"nectar_guides: {head.name} is not under {flower.name}'s parent")
    bpy.context.view_layer.update()
    me = flower.data
    n = len(me.vertices)
    co, col, lit = np.empty(n * 3, np.float32), np.empty(n * 4, np.float32), np.empty(n, np.float32)
    me.vertices.foreach_get("co", co)
    me.attributes["col"].data.foreach_get("color", col)
    me.attributes["glow"].data.foreach_get("value", lit)
    edges = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", edges)
    col = col.reshape(-1, 4)
    p = apply(np.linalg.inv(np.array(head.matrix_local, np.float64)), co.reshape(-1, 3).astype(np.float64))
    rad = np.hypot(p[:, 0], p[:, 1])
    label = _joined(n, edges.reshape(-1, 2).astype(np.int64))
    order = np.argsort(label, kind="stable")
    cuts = np.flatnonzero(np.diff(label[order])) + 1
    pieces = [i for i in np.split(order, cuts)]
    reach = max((rad[i].max() for i in pieces if rad[i].min() < 0.5 * rad[i].max()), default=0.0)
    petals = [i for i in pieces if rad[i].max() - rad[i].min() > 0.25 * reach and rad[i].min() < 0.6 * reach
              and rad[i].max() <= reach * 1.001]
    dark = np.asarray(lin3(colour), np.float32)
    done = 0
    for i in petals:
        q, r = p[i, :2], rad[i]
        lo, hi = np.quantile(r, 0.3), np.quantile(r, 0.7)
        d = unit(q[r >= hi].mean(0) - q[r <= lo].mean(0))                           # the way the petal runs
        along, off = q @ d, q @ np.array([-d[1], d[0]])
        off = off - 0.5 * (off.max() + off.min())
        bins = np.minimum(((along - along.min()) / max(float(np.ptp(along)), 1e-9) * 12).astype(int), 11)
        half = np.zeros(12)
        np.maximum.at(half, bins, np.abs(off))
        half = np.maximum(np.maximum(half, np.roll(half, 1)), np.roll(half, -1))    # a petal's width there, smoothed
        across = off / np.maximum(half[bins], 1e-9)
        if spokes:
            turn = math.atan2(d[1], d[0]) * spokes / (2.0 * math.pi)
            away = abs(turn - round(turn)) * 360.0 / spokes                         # degrees from the nearest line
            mark = np.full(len(i), math.exp(-(away / width) ** 4))
        else:
            mark = np.zeros(len(i))
            for at in lines:
                mark = np.maximum(mark, np.exp(-(np.abs(across - at) / width) ** sharp))
        rho = r / reach
        m = (mark * smoothstep(run[0] - 0.05, run[0] + 0.03, rho) * smoothstep(run[1] + 0.07, run[1] - 0.07, rho)
             * strength).astype(np.float32)
        col[i, :3] = col[i, :3] * (1.0 - m[:, None]) + dark * m[:, None]
        lit[i] = lit[i] * (1.0 - m) + glow * m
        done += 1
    me.attributes["col"].data.foreach_set("color", col.ravel())
    me.attributes["glow"].data.foreach_set("value", lit)
    me.update()
    return done
