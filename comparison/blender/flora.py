"""Garden flora for the storybook kit: grass, white clover, lavender, marigold, borage, apple trunk and blossom.

Every builder returns a kit.Geo in its own local space (base at the origin, growing along +Z unless noted) with a
per-vertex 'col' colour, so a scene can merge the pieces into one mesh or instance them. All randomness comes from
the caller's numpy Generator. Sizes are in bee units (Clover's thorax radius = 1).
"""
import math

import numpy as np

import kit
from kit import Geo, lin, lin3, rot, frame, unit, smoothstep


# ------------------------------------------------------------------------------------------------- small helpers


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


def fib_sphere(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    a = i * math.pi * (3 - math.sqrt(5))
    return np.stack([r * np.cos(a), r * np.sin(a), z], 1)


# ------------------------------------------------------------------------------------------------- grass and clover


def grass_tuft(rng, blades=9, height=(8.0, 16.0), width=1.2, spread=2.4, lean=(0.1, 0.6)):
    geos = []
    for _ in range(blades):
        h, az, ln = rng.uniform(*height), rng.uniform(0, 2 * math.pi), rng.uniform(*lean)
        w = width * rng.uniform(0.7, 1.2)
        base = np.array([spread * rng.normal() * 0.5, spread * rng.normal() * 0.5, 0.0])
        t = np.linspace(0, 1, 8)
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


def clover_leaf(rng, stalk=8.0, size=3.2):
    """A three-part clover leaf on its stalk, each leaflet with the pale chevron."""
    lf = sheet(size, size * 0.95, round_tip, 9, 7, fold=0.18, arch=0.08)
    u, v = lf.attrs["uvw"][:, 0], lf.attrs["uvw"][:, 1]
    chev = np.exp(-((u - (0.38 + 0.55 * np.abs(v - 0.5))) / 0.085) ** 2)
    col = blend(blend("#3f7f2a", "#5c9e38", u), "#b5d79a", chev * 0.75) * rng.uniform(0.85, 1.1)
    lf = paint(lf, col)
    top = ring(lf, 3, radius=0.15, tilt=rng.uniform(8, 22), spin0=rng.uniform(0, 120))
    lean = np.array([rng.normal() * 0.18, rng.normal() * 0.18, 1.0])
    path = np.array([[0, 0, 0], lean * stalk * 0.5 + [0, 0, 0], lean * stalk])
    st = paint(kit.tube(kit.polyline(path, 6), 0.16, 5), lin3("#6fa346"))
    return Geo.merge([st, place(top, path[-1], z=lean)])


def clover_head(rng, stalk=16.0, radius=3.6):
    """A white clover flower head: a ball of slim florets, the lowest ones drooping and blushed, on a stalk."""
    dirs = fib_sphere(74)
    dirs = dirs[dirs[:, 2] > -0.62]
    floret = kit.uv_sphere((0.40, 0.40, 1.25), 7, 5)
    geos = []
    for d in dirs:
        low = smoothstep(0.1, -0.6, d[2])
        dd = unit(d + np.array([0, 0, -0.9]) * low + rng.normal(size=3) * 0.12)
        s = radius / 3.6 * rng.uniform(0.85, 1.15)
        g = place(floret, d * radius * 0.56, z=dd, scale=s)
        t = smoothstep(-1.25, 1.25, floret.verts[:, 2])
        col = blend(blend("#dfe7b4", "#fffaf0", t), blend("#d9b3a0", "#f3dfd2", t), low * rng.uniform(0.5, 1.0))
        geos.append(paint(g, col))
    geos.append(paint(kit.uv_sphere(radius * 0.5, 10, 6), lin3("#cfdc9a")))
    head = Geo.merge(geos)
    lean = np.array([rng.normal() * 0.1, rng.normal() * 0.1, 1.0])
    path = kit.polyline(np.array([[0, 0, 0], lean * stalk * 0.5, lean * stalk - [0, 0, radius * 0.4]]), 8)
    st = paint(kit.tube(path, 0.38, 6), lin3("#7fae4f"))
    return Geo.merge([st, head.transformed(frame(lean * stalk))])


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


def apple_blossom(rng, size=3.4):
    """Open apple blossom facing +Z: five round white petals blushed pink, a tuft of yellow stamens."""
    p = sheet(size, size * 0.98, round_tip, 10, 7, cup=0.16, arch=0.12)
    u, v = p.attrs["uvw"][:, 0], p.attrs["uvw"][:, 1]
    blush = np.clip(smoothstep(0.45, 1.0, u) * 0.6 + smoothstep(0.25, 0.5, np.abs(v - 0.5)) * 0.5, 0, 1)
    col = blend("#fff7f3", "#f7a3bf", blush * rng.uniform(0.45, 0.95))
    col = blend("#eef2c4", col, smoothstep(0.0, 0.22, u))
    geos = [ring(paint(p, col), 5, radius=0.25, tilt=rng.uniform(14, 30), spin0=rng.uniform(0, 72))]
    geos.append(paint(kit.uv_sphere((0.5, 0.5, 0.3), 8, 5), lin3("#c9d266")))
    for k in range(13):
        a = rng.uniform(0, 2 * math.pi)
        r, h = rng.uniform(0.25, 0.85), rng.uniform(0.75, 1.15)
        tip = np.array([r * math.cos(a), r * math.sin(a), h])
        geos.append(paint(kit.tube(np.array([[0, 0, 0.1], tip * [0.5, 0.5, 0.6], tip]), 0.045, 4), lin3("#f6f0cc")))
        geos.append(paint(kit.uv_sphere(0.16, 6, 4).transformed(frame(tip)), lin3("#f1c232")))
    geos.append(paint(kit.uv_sphere((0.6, 0.6, 0.75), 8, 5).transformed(frame([0, 0, -0.55])), lin3("#7aa648")))
    return Geo.merge(geos)


def apple_bud(rng, size=1.0):
    b = kit.uv_sphere((0.85 * size, 0.85 * size, 1.1 * size), 10, 8).transformed(frame([0, 0, 0.8 * size]))
    t = smoothstep(0.0, 1.9, b.verts[:, 2] / size)
    geos = [paint(b, blend("#d8487a", "#f4a0bd", t * rng.uniform(0.5, 1.0)))]
    geos.append(paint(kit.uv_sphere((0.6 * size, 0.6 * size, 0.6 * size), 8, 5), lin3("#7aa648")))
    return Geo.merge(geos)


def apple_leaf(rng, length=6.5):
    lf = sheet(length, length * 0.55, leaf_shape, 10, 7, fold=0.28, arch=rng.uniform(-0.2, 0.05))
    u, v = lf.attrs["uvw"][:, 0], lf.attrs["uvw"][:, 1]
    col = blend("#5f9a34", "#9ccb58", rng.uniform(0.2, 0.9) * (0.4 + 0.6 * u))
    col = blend(col, "#c2dc86", np.exp(-((v - 0.5) / 0.06) ** 2) * 0.5)
    return paint(lf, col * rng.uniform(0.85, 1.1))


def blossom_cluster(rng, blossoms=5, buds=3, leaves=5, size=3.4, toward=(0, -1, 0.2)):
    """A spur with open blossoms, buds and young leaves, growing from the origin; flowers lean toward `toward`."""
    geos = []
    toward = unit(toward)
    for k in range(blossoms):
        d = unit(toward + rng.normal(size=3) * 0.55)
        tip = d * rng.uniform(3.0, 5.5) + rng.normal(size=3) * 1.2
        geos.append(paint(kit.tube(kit.polyline(np.array([[0, 0, 0], tip * 0.5 + [0, 0, 0.6], tip]), 6), 0.14, 5),
                          lin3("#8aa24a")))
        geos.append(place(apple_blossom(rng, size * rng.uniform(0.85, 1.1)), tip, z=unit(d + toward * 0.6),
                          spin=rng.uniform(0, 72)))
    for k in range(buds):
        d = unit(toward * 0.4 + rng.normal(size=3) * 0.8 + [0, 0, 0.5])
        tip = d * rng.uniform(2.5, 4.5)
        geos.append(paint(kit.tube(np.array([[0, 0, 0], tip]), 0.13, 5), lin3("#8aa24a")))
        geos.append(place(apple_bud(rng, size / 3.4 * rng.uniform(0.8, 1.1)), tip, z=d))
    for k in range(leaves):
        a = rng.uniform(0, 2 * math.pi)
        d = unit(np.array([math.cos(a), math.sin(a), rng.uniform(-0.2, 0.7)]) - toward * 0.3)
        lf = apple_leaf(rng, size * rng.uniform(1.5, 2.1))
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


def bush(rng, radius=1.0, lumps=40, tone=("#28522a", "#6a9a44")):
    """A soft leafy mound (far hedges, shrubs, round trees): a ball covered in smaller leafy lumps with mottled
    greens, meant to be seen out of focus."""
    g = kit.uv_sphere(1.0, 48, 28)
    v = g.verts
    d = np.ones(len(v))
    shade = np.zeros(len(v))
    for _ in range(lumps):
        c = unit(rng.normal(size=3) * [1, 1, 0.8] + [0, 0, 0.35])
        k = np.exp(-((1 - v @ c) / rng.uniform(0.012, 0.05)))
        d += rng.uniform(0.10, 0.24) * k
        shade = np.maximum(shade, k * rng.uniform(0.4, 1.0))
    g.verts = v * d[:, None] * radius * [1, 1, 0.82]
    shade = 0.75 * shade + 0.25 * smoothstep(-0.4, 1.0, v[:, 2])
    return paint(g, blend(tone[0], tone[1], shade) * rng.uniform(0.88, 1.08))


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
