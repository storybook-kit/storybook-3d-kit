"""Garden props as formulas: grass, white clover, lavender, borage, marigold, an old apple trunk with blossom.

Every builder returns a dict of material key -> Geo (vertex-coloured), in a local frame with the plant's foot at
the origin and +y up, in bee units. scene.py merges, places or instances them. Material keys: 'leaf' (thin,
light passes through), 'petal' (thin, more translucent), 'solid' (stems, buds, centres), 'bark'.
"""
import numpy as np

import geometry as g
import kit


def _add(parts, key, geo):
    parts.setdefault(key, []).append(geo)


def _done(parts):
    return {k: g.merge(v) for k, v in parts.items()}


def _grad(geo, base, tip, rng=None, tint=0.0, power=1.0):
    """Colour a grid surface along its u (length) coordinate from base to tip."""
    u = geo.UV[:, 0:1] ** power
    c = kit.lin(base)[None, :] * (1 - u) + kit.lin(tip)[None, :] * u
    if rng is not None and tint:
        c = c * (1 + tint * rng.uniform(-1, 1))
    return geo.colored(c)


UP = g.R("x", -90)          # sheets grow along +z facing +y; this stands them up (+z -> +y)


def blade(rng, height, width, bend, base="#2f6a25", tip="#a7d456", lean=0.0, yaw=0.0):
    sh = g.sheet(height, lambda s: width * (1 - s) ** 0.7 * (0.55 + 0.45 * min(1, s * 6)) + 0.004, nu=9, nv=3,
                 bend=bend, cup=0.5)
    sh = _grad(sh, base, tip, rng, 0.18, 0.8)
    return sh.xf(g.chain(g.R("y", yaw), g.R("x", lean), UP))


def grass_clump(rng, blades=12, height=(4.0, 8.0), spread=0.9):
    parts = {}
    for _ in range(blades):
        h = rng.uniform(*height)
        b = blade(rng, h, rng.uniform(0.16, 0.3), rng.uniform(-1.1, -0.15), lean=rng.uniform(-0.0, 22.0),
                  yaw=rng.uniform(0, 360))
        off = rng.normal(size=2) * spread
        _add(parts, "leaf", b.xf(g.T(off[0], -0.3, off[1])))
    return _done(parts)


def stem(points, r0, r1, color="#5f9a3c", color_top=None, sides=8):
    path = g.catmull(np.asarray(points, dtype=np.float64), per=6)
    rad = np.linspace(r0, r1, len(path))
    t = g.tube(path, rad, sides=sides)
    return _grad(t, color, color_top or color)


def leaflet(length, width, base="#3d7d2e", tip="#7fbf4a", mark=False, bend=-0.25, cup=0.2, nu=12, nv=7):
    """A rounded leaflet; mark draws white clover's pale chevron."""
    sh = g.sheet(length, lambda s: width * np.sin(np.pi * min(1.0, s * 0.98 + 0.02) ** 0.75) ** 0.8 + 0.01, nu=nu,
                 nv=nv, bend=bend, cup=cup)
    sh = _grad(sh, base, tip)
    u, v = sh.UV[:, 0], np.abs(sh.UV[:, 1] * 2 - 1)
    mid = (1 - g.smoothstep(0.0, 0.12, v)) * 0.25                         # a lighter midrib
    col = sh.C * (1 - mid[:, None]) + kit.lin("#b5dc7a")[None, :] * mid[:, None]
    if mark:
        d = np.abs(u - (0.62 - 0.3 * v))
        m = (1 - g.smoothstep(0.03, 0.09, d)) * 0.6
        col = col * (1 - m[:, None]) + kit.lin("#d9efc2")[None, :] * m[:, None]
    return sh.colored(col)


def clover_plant(rng, height=None, leaves=4):
    """White clover: a globe of small white florets on a bare stalk, with three-part leaves low down."""
    parts = {}
    h = height or rng.uniform(6.5, 9.5)
    lean = rng.normal(size=2) * 0.8
    top = np.array([lean[0], h, lean[1]])
    _add(parts, "solid", stem([(0, -0.3, 0), top * (0.3, 0.4, 0.3), top * (0.8, 0.8, 0.8), top], 0.16, 0.12,
                              "#6aa046", "#8cb85a"))
    R = rng.uniform(1.35, 1.7)
    n = 110
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = np.pi * (1 + 5 ** 0.5) * k + rng.uniform(0, 6.28)
    d = np.stack([np.sin(phi) * np.cos(th), np.cos(phi), np.sin(phi) * np.sin(th)], 1)
    floret = g.ellipsoid((0.2, 0.16, 0.52), nu=7, nv=9)
    tz = floret.V[:, 2:3] / 0.52 * 0.5 + 0.5
    for di in d:
        droop = g.smoothstep(-0.2, -0.9, di[1])                           # the lowest florets hang, going over
        dd = g.unit(di + np.array([0, -0.9, 0]) * droop + rng.normal(size=3) * 0.12)
        base = g.lerp(kit.lin("#dfe7c4"), kit.lin("#e8b9a8"), droop)
        tipc = g.lerp(kit.lin("#fffdf6"), kit.lin("#f6e3d6"), droop) * rng.uniform(0.94, 1.0)
        col = base[None, :] * (1 - tz) + tipc[None, :] * tz
        _add(parts, "petal", floret.colored(col).xf(g.frame_z(dd, origin=top + di * R * 0.72)))
    _add(parts, "solid", g.sphere(R * 0.7, 8).colored(kit.lin("#cfd9a8")).xf(g.T(top)))
    for i in range(leaves):
        a = rng.uniform(0, 360)
        lh = rng.uniform(2.2, 4.5)
        out = np.array([np.cos(np.radians(a)), 0, np.sin(np.radians(a))]) * rng.uniform(1.2, 2.6)
        tip = out + (0, lh, 0)
        _add(parts, "solid", stem([(0, -0.3, 0), tip * (0.4, 0.6, 0.4), tip], 0.07, 0.05, "#6aa046"))
        for j in range(3):
            lf = leaflet(rng.uniform(1.3, 1.7), 0.72, mark=True)
            M = g.chain(g.T(tip), g.R("y", -a + 90 + (j - 1) * 118), g.R("x", -rng.uniform(5, 28)), g.T(0, 0, 0.08))
            _add(parts, "leaf", lf.xf(M))
    return _done(parts)


def lavender(rng, height=None):
    """A lavender stalk: a grey-green stem, narrow leaves low down, whorls of purple buds toward the top."""
    parts = {}
    h = height or rng.uniform(13, 18)
    lean = rng.normal(size=2) * 1.6
    pts = [np.array([lean[0] * t ** 1.5, h * t - 0.3, lean[1] * t ** 1.5]) for t in (0, 0.35, 0.7, 1.0)]
    _add(parts, "solid", stem(pts, 0.17, 0.09, "#7a9a6a", "#8c93a8"))
    path = g.catmull(np.array(pts), per=10)
    bud = g.ellipsoid((0.2, 0.2, 0.42), nu=6, nv=8)
    whorls = int(rng.integers(8, 11))
    for w in range(whorls):
        t = 0.6 + 0.4 * (w + 0.5) / whorls
        c = path[int(t * (len(path) - 1))]
        size = 1.0 - 0.45 * (w / whorls) ** 2
        for j in range(7):
            a = j * 2 * np.pi / 7 + w * 0.45
            d = g.unit(np.array([np.cos(a), 0.75, np.sin(a)]))
            shade = rng.uniform(0, 1)
            col = g.lerp(kit.lin("#6a4fb5"), kit.lin("#a58be8"), shade)
            if rng.random() < 0.25:
                col = kit.lin("#c7b4f5")                                   # an open floret, paler
            tz = bud.V[:, 2:3] / 0.42 * 0.5 + 0.5
            cc = (col * 0.55)[None, :] * (1 - tz) + col[None, :] * tz
            _add(parts, "petal", bud.colored(cc).xf(g.chain(g.frame_z(d, origin=c + d * 0.25 * size), g.S(size))))
    for i in range(6):
        a = rng.uniform(0, 360)
        lf = g.sheet(rng.uniform(3.5, 6), lambda s: 0.2 * np.sin(np.pi * min(1, s + 0.05)) ** 0.5 + 0.01, nu=8, nv=3,
                     bend=-0.5, cup=0.3)
        lf = _grad(lf, "#6f9468", "#a9bfa0")
        _add(parts, "leaf", lf.xf(g.chain(g.T(path[int(rng.uniform(0.02, 0.3) * len(path))]), g.R("y", a),
                                          g.R("x", -rng.uniform(40, 70)))))
    return _done(parts)


def marigold(rng, height=None):
    """An orange marigold: rings of ruffled petals over a green cup, on a leafy stem."""
    parts = {}
    h = height or rng.uniform(9, 13)
    top = np.array([rng.normal() * 0.8, h, rng.normal() * 0.8])
    _add(parts, "solid", stem([(0, -0.3, 0), top * (0.5, 0.5, 0.5), top], 0.22, 0.2, "#4f8a3a", "#6aa046"))
    face = g.unit(np.array([rng.normal() * 0.25, 1.0, 0.45]))
    F = g.frame_z(face, origin=top)
    _add(parts, "solid", g.ellipsoid((0.75, 0.75, 0.6), nu=8, nv=12).colored(kit.lin("#4f8a3a")).xf(
        g.chain(F, g.T(0, 0, -0.25))))
    rings = [(16, 2.3, 78, "#f08a24", "#ffb347"), (14, 1.9, 58, "#ee7d1c", "#ffa83a"),
             (11, 1.4, 36, "#e8700f", "#f99a2e"), (8, 0.9, 14, "#d95f0a", "#f08a24")]
    for n, length, tilt, c0, c1 in rings:
        for i in range(n):
            a = (i + rng.uniform(-0.25, 0.25)) * 360 / n
            p = g.sheet(length * rng.uniform(0.9, 1.1),
                        lambda s: 0.48 * length / 2.3 * (np.sin(np.pi * min(1, s * 0.85 + 0.12)) ** 0.6) + 0.01,
                        nu=7, nv=5, bend=rng.uniform(-0.9, -0.3), cup=-0.25)
            p = _grad(p, c0, c1, rng, 0.08)
            _add(parts, "petal", p.xf(g.chain(F, g.R("z", a), g.R("x", -tilt - rng.uniform(-6, 6)), g.T(0, 0, 0.15))))
    for i in range(4):
        a = rng.uniform(0, 360)
        y = rng.uniform(0.2, 0.7) * h
        lf = leaflet(rng.uniform(2.5, 3.8), 0.55, base="#3f7a2c", tip="#6aa046", bend=-0.6)
        _add(parts, "leaf", lf.xf(g.chain(g.T(top[0] * y / h, y, top[2] * y / h), g.R("y", a), g.R("x", -rng.uniform(30, 60)))))
    return _done(parts)


def borage(rng, stem_height=13.0, face=(0.45, 0.3, 0.85), scale=1.0):
    """The hero flower: a blue borage star. Five pointed blue petals around a white crown and a dark cone of
    anthers, hairy green sepals between the petals, a bristly arching stem with a leaf and two nodding buds.
    The flower's centre ends up at (0, stem_height, 0), facing `face`. Returns parts plus 'bristle' roots."""
    parts = {}
    face = g.unit(np.array(face, dtype=np.float64))
    centre = np.array([0.0, stem_height, 0.0])
    F = g.frame_z(face, origin=centre)
    blue, blue_edge, violet = kit.lin("#3a63e0"), kit.lin("#5c8dff"), kit.lin("#8d6be0")
    for i in range(5):
        a = i * 72 + 18
        L = 3.7 * rng.uniform(0.96, 1.04)
        p = g.sheet(L, lambda s: 1.28 * (np.sin(np.pi * min(1.0, s * 0.93 + 0.07) ** 0.72) ** 0.85) * (1 - 0.3 * s) + 0.01,
                    nu=22, nv=11, bend=rng.uniform(0.3, 0.45), cup=0.16, twist=rng.uniform(-0.12, 0.12))
        u, v = p.UV[:, 0:1], np.abs(p.UV[:, 1:2] * 2 - 1)
        col = blue[None, :] * (1 - 0.6 * v ** 2) + blue_edge[None, :] * (0.6 * v ** 2)
        col = col * (1 - 0.35 * (1 - g.smoothstep(0.0, 0.2, v)) * (1 - u))            # a darker line down the middle
        base = 1 - g.smoothstep(0.08, 0.34, u)
        col = col * (1 - 0.55 * base) + violet[None, :] * (0.55 * base)
        white = 1 - g.smoothstep(0.03, 0.13, u)
        col = col * (1 - white) + kit.lin("#f4f1ff")[None, :] * white
        _add(parts, "petal", p.colored(col).xf(g.chain(F, g.R("z", a), g.R("x", -78), g.T(0, 0, 0.25))))
        # the white crown scale at the foot of each petal
        sc = g.ellipsoid((0.3, 0.2, 0.42), nu=8, nv=10).colored(kit.lin("#fbfaff"))
        _add(parts, "solid", sc.xf(g.chain(F, g.R("z", a), g.R("x", -50), g.T(0, 0, 0.62))))
        # sepal: narrow, green, between the petals and a little behind
        s = g.sheet(2.9, lambda s: 0.3 * (np.sin(np.pi * min(1.0, s * 0.9 + 0.1)) ** 0.6) + 0.01, nu=10, nv=3,
                    bend=-0.25, cup=0.3)
        s = _grad(s, "#5a8f45", "#7aa860")
        _add(parts, "leaf", s.xf(g.chain(F, g.R("z", a + 36), g.R("x", -98), g.T(0, 0, 0.2))))
        # anther: five dark spindles leaning together into a cone
        an = g.ellipsoid((0.19, 0.15, 0.78), nu=10, nv=10)
        tz = an.V[:, 2:3] / 0.78 * 0.5 + 0.5
        an = an.colored(kit.lin("#3a2452")[None, :] * (1 - tz) + kit.lin("#1d1430")[None, :] * tz)
        _add(parts, "gloss", an.xf(g.chain(F, g.R("z", a + 36), g.T(0, 0.3, 0.1), g.R("x", 11), g.T(0, 0, 0.75))))
    _add(parts, "solid", g.ellipsoid((0.5, 0.5, 0.4), nu=8, nv=12).colored(kit.lin("#5a8f45")).xf(g.chain(F, g.T(0, 0, -0.3))))
    # the stem arches up and over, ending behind the flower
    back = centre - face * 0.5
    foot = np.array([-face[0] * 3.5, -0.4, -face[2] * 3.0 - 1.0])
    crown = back - face * 2.2 + np.array([0, 1.4, 0])
    pts = [foot, foot * (0.75, 1, 0.75) + (0, stem_height * 0.45, 0), crown * (0.9, 1, 0.9) + (0, -1.2, 0), crown, back]
    st = stem(pts, 0.36, 0.2, "#5f8f48", "#7d9a5a", sides=12)
    _add(parts, "solid", st)
    bristle = [st]
    path = g.catmull(np.array(pts), per=6)
    # two nodding buds on side stalks
    for k, t in enumerate((0.55, 0.72)):
        o = path[int(t * (len(path) - 1))]
        side = g.unit(np.cross(face, (0, 1, 0))) * (1 if k == 0 else -1)
        tip = o + side * 2.2 + np.array([0, -1.2 + 2.2 * (k == 1), 0]) - face * 0.6
        bs = stem([o, o + side * 1.3 + (0, 1.0, 0), tip + (0, 0.9, 0), tip], 0.14, 0.1, "#6a9450", "#8a7a70")
        _add(parts, "solid", bs)
        bristle.append(bs)
        bud = g.ellipsoid((0.42, 0.42, 0.8), nu=10, nv=12)
        tz = bud.V[:, 2:3] / 0.8 * 0.5 + 0.5
        bud = bud.colored(kit.lin("#6a9450")[None, :] * (1 - tz) + kit.lin("#b58ad0")[None, :] * tz ** 2)
        Bm = g.frame_z(g.unit(np.array([side[0] * 0.3, -1.0, side[2] * 0.3])), origin=tip + (0, -0.5, 0))
        _add(parts, "solid", bud.xf(Bm))
        bristle.append(bud.xf(Bm))
    # one broad, rough leaf low on the stem
    o = path[int(0.25 * (len(path) - 1))]
    lf = leaflet(5.5, 1.5, base="#44803a", tip="#7aa860", bend=-0.55, cup=0.25, nu=16, nv=9)
    side = g.unit(np.cross(face, (0, 1, 0)))
    yaw = np.degrees(np.arctan2(side[0], side[2]))
    _add(parts, "leaf", lf.xf(g.chain(g.T(o), g.R("y", yaw + 200), g.R("x", -35))))
    out = _done(parts)
    out["_bristle_on"] = g.merge(bristle)
    if scale != 1.0:
        out = {k: v.xf(g.S(scale)) for k, v in out.items()}
    return out


def apple_blossom(rng, open_amount=1.0):
    """One apple flower facing +z: five round white petals blushed pink, a tuft of yellow-tipped stamens."""
    parts = {}
    for i in range(5):
        a = i * 72 + rng.uniform(-6, 6)
        p = g.sheet(1.25, lambda s: 0.62 * (np.sin(np.pi * min(1.0, s * 0.9 + 0.1) ** 0.85) ** 0.6) + 0.01, nu=10, nv=7,
                    bend=-0.5 + 0.9 * (1 - open_amount), cup=0.35)
        u, v = p.UV[:, 0:1], np.abs(p.UV[:, 1:2] * 2 - 1)
        pink = np.clip(0.55 * u ** 2 + 0.35 * v ** 2 * u + rng.uniform(0, 0.12), 0, 1)
        col = kit.lin("#fffaf6")[None, :] * (1 - pink) + kit.lin("#f5a8be")[None, :] * pink
        _add(parts, "petal", p.colored(col).xf(g.chain(g.R("z", a), g.R("x", -62 * open_amount - 12), g.T(0, 0, 0.1))))
    for i in range(9):
        a = rng.uniform(0, 2 * np.pi)
        d = g.unit(np.array([np.cos(a) * 0.45, np.sin(a) * 0.45, 1.0]))
        L = rng.uniform(0.45, 0.65)
        _add(parts, "solid", g.tube(np.array([d * 0.05, d * L]), 0.022, sides=5).colored(kit.lin("#f3efc8")))
        _add(parts, "solid", g.sphere(0.06, 4).colored(kit.lin("#f2c230")).xf(g.T(d * L)))
    _add(parts, "solid", g.ellipsoid((0.22, 0.22, 0.25), nu=6, nv=8).colored(kit.lin("#7aa84a")).xf(g.T(0, 0, -0.12)))
    return _done(parts)


def blossom_cluster(rng, flowers=5, buds=3, leaves=4):
    """A spur of apple blossom at the origin, opening toward +z: flowers, deep-pink buds and young leaves."""
    parts = {}

    def put(sub, M):
        for k, geo in sub.items():
            _add(parts, k, geo.xf(M))

    for i in range(flowers):
        d = g.unit(np.array([rng.normal() * 0.7, rng.normal() * 0.7, 1.0]))
        o = d * rng.uniform(1.0, 1.9)
        _add(parts, "solid", stem([(0, 0, 0), o * 0.5 + rng.normal(size=3) * 0.1, o], 0.045, 0.04, "#8fae5a"))
        put(apple_blossom(rng, rng.uniform(0.75, 1.0)), g.chain(g.frame_z(d, origin=o), g.R("z", rng.uniform(0, 72))))
    for i in range(buds):
        d = g.unit(np.array([rng.normal() * 0.9, rng.normal() * 0.9, 0.8]))
        o = d * rng.uniform(0.9, 1.6)
        _add(parts, "solid", stem([(0, 0, 0), o], 0.04, 0.035, "#8fae5a"))
        bud = g.ellipsoid((0.3, 0.3, 0.42), nu=8, nv=10)
        tz = bud.V[:, 2:3] / 0.42 * 0.5 + 0.5
        bud = bud.colored(kit.lin("#f08aa8")[None, :] * (1 - tz) + kit.lin("#e2557f")[None, :] * tz)
        _add(parts, "petal", bud.xf(g.frame_z(d, origin=o + d * 0.3)))
    for i in range(leaves):
        a = rng.uniform(0, 360)
        lf = leaflet(rng.uniform(1.8, 2.8), 0.62, base="#4f9a3a", tip="#a4d460", bend=-0.4, cup=0.3)
        _add(parts, "leaf", lf.xf(g.chain(g.R("z", a), g.R("x", -rng.uniform(50, 85)), g.T(0, 0, 0.1))))
    return _done(parts)


def bark_color(h, moss):
    """Bark colour from the furrow depth h (0 = deep furrow, 1 = ridge top) and a moss mask."""
    deep, mid, ridge = kit.lin("#3a2a20"), kit.lin("#6b5343"), kit.lin("#9a8470")
    c = np.where(h[:, None] < 0.5, deep + (mid - deep) * (h[:, None] * 2), mid + (ridge - mid) * (h[:, None] * 2 - 1))
    return c * (1 - moss[:, None]) + kit.lin("#6f8a3e")[None, :] * moss[:, None]


def bark_tube(path, radius_fn, seed, nv=96, furrow=0.3, lobes=0.0, ref=(0, 0, 1)):
    """A gnarled limb: a tube whose radius varies around and along with ridged noise (long furrows), optional
    buttress lobes near its start, painted by furrow depth with moss on the upper/shaded side."""
    path = np.asarray(path, dtype=np.float64)
    n = len(path)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    tan, n1, n2 = g.path_frames(path, ref)
    ang = np.linspace(0, 2 * np.pi, nv + 1)
    A, Sg = np.meshgrid(ang, s, indexing="xy")
    r0 = np.array([radius_fn(x) for x in s])[:, None]
    # ridged noise, stretched along the limb, periodic around it (sample on a cylinder)
    q = np.stack([np.cos(A) * 2.2, np.sin(A) * 2.2, Sg * 0.11], -1)
    rid = 1 - np.abs(2 * kit.fbm3(q * 1.0, seed, octaves=4) - 1)
    fine = kit.fbm3(np.stack([np.cos(A) * 9, np.sin(A) * 9, Sg * 0.5], -1), seed + 5, octaves=3)
    h = np.clip(0.75 * rid + 0.25 * fine, 0, 1)
    lump = kit.fbm3(np.stack([np.cos(A) * 0.9, np.sin(A) * 0.9, Sg * 0.07], -1), seed + 9, octaves=2)
    r = r0 * (1 + furrow * (h - 0.6) + 0.22 * (lump - 0.5))
    if lobes:
        r = r * (1 + lobes * np.exp(-Sg / (r0[0, 0] * 0.9)) * (0.5 + 0.5 * np.cos(5 * A + seed)) ** 2)
    ring = np.cos(A)[..., None] * n1[:, None, :] + np.sin(A)[..., None] * n2[:, None, :]
    P = path[:, None, :] + r[..., None] * ring
    geo = g.grid(P, closed_v=True, flip=True)
    up = geo.N[:, 1]
    mossn = kit.fbm3(geo.V * 0.25, seed + 3, octaves=3)
    moss = g.smoothstep(0.5, 0.72, mossn) * g.smoothstep(-0.3, 0.6, up + 0.4 * (h.ravel() - 0.5)) * 0.75
    return geo.colored(bark_color(h.ravel(), moss))


def apple_tree(rng, seed=11, branch_to=(26.0, 3.5, 6.0), branch_y=17.5, top=60.0):
    """The foot of an old apple tree: a wide, furrowed trunk with buttress roots, leaning a little, and one low
    branch reaching out with twigs. Returns parts and the twig tips (for blossom): list of (point, direction)."""
    parts = {}
    trunk_pts = [(0.0, -2.5, 0.0), (0.4, 8.0, 0.2), (-0.6, 20.0, -0.3), (0.8, 34.0, -1.0), (3.0, top, -3.0)]
    tp = g.catmull(np.array(trunk_pts), per=24)
    _add(parts, "bark", bark_tube(tp, lambda s: 4.6 + 2.6 * np.exp(-s / 5.0) - 0.012 * s, seed, nv=128, furrow=0.34,
                                  lobes=0.55))
    # a burl on the trunk
    burl = g.ellipsoid((2.2, 2.0, 1.6), nu=20, nv=28)
    bn = kit.fbm3(burl.V * 0.9, seed + 21, octaves=3)
    burl = g.Geo(burl.V * (1 + 0.25 * (bn[:, None] - 0.5)), burl.F, burl.N, burl.UV)
    burl = burl.colored(bark_color(np.clip(bn * 1.2, 0, 1), np.zeros(len(bn))))
    _add(parts, "bark", burl.xf(g.T(-2.6, 11.0, 3.6)))
    o = np.array([1.5, branch_y - 1.5, 1.0])
    bt = np.array(branch_to) + (0, branch_y, 0)
    d = bt - o
    bp = [o, o + d * 0.22 + (0, 1.6, 0.5), o + d * 0.45 + (0, 0.6, -0.8), o + d * 0.7 + (0, 1.3, 0.6), bt]
    bpath = g.catmull(np.array(bp), per=20)
    L = np.linalg.norm(d)
    _add(parts, "bark", bark_tube(bpath, lambda s: 1.9 * (1 - 0.72 * min(1, s / (L * 1.12))) + 0.12, seed + 1, nv=48,
                                  furrow=0.3, ref=(0, 1, 0)))
    tips = []
    for k, t in enumerate((0.3, 0.44, 0.56, 0.68, 0.8, 0.9, 0.985)):
        p = bpath[int(t * (len(bpath) - 1))]
        down = -1 if k % 2 == 0 else 0.35
        dirn = g.unit(np.array([rng.uniform(-0.2, 0.6), down * rng.uniform(0.7, 1.0), rng.uniform(0.3, 1.0)]))
        ln = rng.uniform(2.2, 4.2) * (1.0 if k < 6 else 0.6)
        q1 = p + dirn * ln * 0.5 + rng.normal(size=3) * 0.3
        q2 = p + dirn * ln + np.array([0, 0.5, 0.4])
        tw = g.catmull(np.array([p, q1, q2]), per=8)
        _add(parts, "bark", bark_tube(tw, lambda s: 0.3 * (1 - 0.6 * min(1, s / ln)) + 0.06, seed + 30 + k, nv=16,
                                      furrow=0.15, ref=(0, 1, 0)))
        tips.append((q2, g.unit(q2 - q1 + np.array([0, -0.2, 0.6]))))
    return _done(parts), tips


def ground(rng, seed=3, x=(-220, 220), z=(70, -700), n=(180, 260)):
    xs = np.linspace(x[0], x[1], n[0])
    zs = z[0] + (z[1] - z[0]) * np.linspace(0, 1, n[1]) ** 1.6          # finer near the camera
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    P2 = np.stack([X * 0.03, np.zeros_like(X), Z * 0.03], -1)
    Y = (kit.fbm3(P2, seed, octaves=3) - 0.5) * 5.0 + (kit.fbm3(P2 * 6, seed + 1, octaves=2) - 0.5) * 0.8
    Y = Y + g.smoothstep(-120, -600, Z) * 26                               # the land rises gently far away
    geo = g.grid(np.stack([X, Y, Z], -1))
    m = kit.fbm3(np.stack([X * 0.08, Z * 0.08, np.zeros_like(X)], -1), seed + 2, octaves=3).ravel()
    col = kit.lin("#35591f")[None, :] * (1 - m[:, None]) + kit.lin("#5d7a2c")[None, :] * m[:, None]
    return geo.colored(col)


def ground_height(seed=3):
    def f(x, z):
        P2 = np.stack([np.asarray(x) * 0.03, np.zeros_like(np.asarray(x, dtype=np.float64)), np.asarray(z) * 0.03], -1)
        y = (kit.fbm3(P2, seed, octaves=3) - 0.5) * 5.0 + (kit.fbm3(P2 * 6, seed + 1, octaves=2) - 0.5) * 0.8
        return y + g.smoothstep(-120, -600, np.asarray(z, dtype=np.float64)) * 26
    return f


def foliage_blob(rng, radius, seed, colors=("#2f5e27", "#5c8f3a", "#8fb85a")):
    """A soft mass of far foliage: a lumpy ball, darker underneath, lighter and yellower on top."""
    b = g.ellipsoid((radius, radius * rng.uniform(0.7, 0.95), radius), nu=40, nv=56)
    nz = kit.fbm3(b.V / radius * 2.2 + seed, seed, octaves=3)
    fine = kit.fbm3(b.V / radius * 6.5 + seed, seed + 3, octaves=2)                 # leaf clumps on the outline
    V = b.V * (1 + 0.45 * (nz[:, None] - 0.5) + 0.16 * (fine[:, None] - 0.5))
    b = g.Geo(V, b.F, b.N, b.UV)
    t = np.clip(0.5 + 0.5 * b.N[:, 1] + 0.5 * (nz - 0.5), 0, 1)
    c0, c1, c2 = (kit.lin(c) for c in colors)
    col = np.where(t[:, None] < 0.5, c0 + (c1 - c0) * (t[:, None] * 2), c1 + (c2 - c1) * (t[:, None] * 2 - 1))
    clumps = kit.fbm3(b.V / radius * 5.0 + 2 * seed, seed + 7, octaves=2)          # leaf masses, lighter and darker
    return b.colored(col * (0.7 + 0.6 * clumps[:, None]))
