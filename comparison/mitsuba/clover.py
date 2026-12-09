"""Clover the honeybee as parameterised code: make_clover(pose, expression, pollen) -> shapes for mi.load_dict.

Units are bee units (thorax radius 1). Her own frame: x = her left, y = up, z = forward; the thorax centre is the
origin. Everything is built in numpy from formulas (distance fields meshed with surface nets for the head, swept
tubes for legs and antennae, outline sheets for wings, B-spline curves for the fuzz) and placed with `xform`.
"""
import numpy as np

import geometry as g
import kit

AMBER = "#e8a92c"
AMBER_LIGHT = "#f4c45a"
TAWNY = "#9a6a35"
DARK = "#3b2a1a"
EYE = "#2a1a12"

POSE = {
    "pitch": 0.0,          # body nose-up, degrees
    "yaw": 0.0,            # body turn toward her own left (+x), degrees
    "roll": 0.0,
    "head_turn": 0.0,      # head toward her left, relative to the body
    "head_nod": 0.0,       # chin down
    "head_tilt": 0.0,      # ear toward her left shoulder
    "abdomen_curl": 0.0,   # extra tail-down
    "wing_raise": 40.0,    # wings up from level
    "wing_sweep": 40.0,    # wings back from straight out
    "wing_twist": 35.0,    # wing face turned toward the front
    "wing_spread": 16.0,   # hindwing fanned back from the forewing
    "leg_tuck": 0.3,       # 0 = dangling, 1 = folded up; a number, (front, middle, hind), or six (left, right each)
    "antenna_lift": 0.0,   # antennae raised (+) or lowered (-), degrees
    "antenna_spread": 0.0,
    "curl_face": (0.35, 0.1, 1.0),   # the direction (head frame) the left antenna's loop shows its face to
}

EXPRESSION = {
    "eye_open": 0.9,       # upper lid: 1 = wide open, 0 = shut
    "lid_tilt": 0.0,       # degrees; + lowers the outer ends of the upper lids (soft, wondering), - the inner (stern)
    "lower_lid": 0.0,      # lower lid raised by a smile
    "smile": 0.7,          # corners of the mouth up
    "mouth_open": 0.35,    # 0 = a closed smile line
    "mouth_width": 1.0,
    "blush": 0.5,
}


def _merge(defaults, given):
    out = dict(defaults)
    out.update(given or {})
    return out


# ----------------------------------------------------------------------------------------------------------------
# parts, each in its own local frame
# ----------------------------------------------------------------------------------------------------------------

HEAD_R = np.array([1.05, 0.95, 0.8])


def _head_base(p):
    d = g.sd_ellipsoid(p, (0, 0, 0), HEAD_R)
    for s in (-1, 1):
        d = g.smin(d, g.sd_sphere(p, (s * 0.4, -0.3, 0.3), 0.52), 0.35)       # soft cheeks
    return d


def _mouth_field(p, ex, base):
    """Distance-like field of the mouth pocket (negative inside), in the head frame: the region under the lip
    line and above the lower lip, sunk a constant depth below the face surface."""
    w = 0.22 * ex["mouth_width"] + 0.05 * ex["smile"]
    y0 = -0.6
    x, y = p[..., 0], p[..., 1]
    xs = x / w
    upper = y0 + 0.13 * ex["smile"] * xs * xs                         # the lip line: its corners rise with the smile
    drop = 0.035 + 0.2 * ex["mouth_open"]
    lower = upper - drop * np.clip(1 - xs * xs, 0, 1) ** 0.6
    d2 = np.maximum(np.maximum(y - upper, lower - y), np.abs(x) - w)
    depth = 0.07 + 0.1 * ex["mouth_open"]
    front = p[..., 2] > 0
    return np.where(front, np.maximum(d2, -base - depth), 1.0)


def head_geo(ex, cell=0.013):
    """The head: an ellipsoid with soft cheeks, a carved smile, and painted colour (lighter face, blush, mouth)."""
    sockets = [np.linalg.inv(eye_place(s)) for s in (1, -1)]

    def field(p):
        d = _head_base(p)
        d = g.smax(d, -_mouth_field(p, ex, d), 0.03)
        for E in sockets:                                              # a socket for each eye, with a soft rim
            d = g.smax(d, -g.sd_ellipsoid(g.pts(E, p), (0, 0, 0), EYE_R * 1.035), 0.06)
        return d

    geo = g.surface_nets(field, (-1.3, -1.2, -1.0), (1.3, 1.15, 1.1), cell)
    P, N = geo.V, geo.N
    amber, light = kit.lin(AMBER), kit.lin("#f6bd45")
    front = g.smoothstep(-0.1, 0.75, N[:, 2])
    col = amber[None, :] * (1 - front[:, None]) + light[None, :] * front[:, None]
    # warmer, deeper amber toward the back and under the chin (a painted occlusion that keeps shadows warm)
    under = g.smoothstep(0.2, 0.95, -N[:, 1]) * 0.35 + g.smoothstep(0.1, 0.9, -N[:, 2]) * 0.25
    col = col * (1 - under[:, None]) + kit.lin("#c9801c")[None, :] * under[:, None]
    for s in (-1, 1):
        d = np.linalg.norm((P - np.array([s * 0.66, -0.36, 0.6])) / np.array([0.26, 0.2, 0.45]), axis=1)
        b = (1 - g.smoothstep(0.3, 1.0, d)) * 0.7 * ex["blush"]
        col = col * (1 - b[:, None]) + kit.lin("#f0853f")[None, :] * b[:, None]
    base = _head_base(P)
    in_mouth = (P[:, 2] > 0) * (np.abs(P[:, 0]) < 0.45) * (P[:, 1] < -0.3)
    inside = g.smoothstep(0.012, 0.045, -base) * in_mouth
    deep = g.smoothstep(0.03, 0.12, -base)
    mouth = kit.lin("#8a4310")[None, :] * (1 - deep[:, None]) + kit.lin("#43200a")[None, :] * deep[:, None]
    col = col * (1 - inside[:, None]) + mouth * inside[:, None]
    geo = geo.colored(col)
    return geo, -base                    # also the depth below the smooth head (mouth pocket, sockets): no fuzz there


def eye_place(side):
    """Matrix (head frame) of an eye: local z looks out of the eye, y is up. side = +1 her left, -1 her right."""
    az, el = np.radians(34.0) * side, np.radians(3.0)
    d = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    surf = d / np.linalg.norm(d / HEAD_R)                    # the point of the head ellipsoid in that direction
    out = g.unit(np.array([np.sin(az * 0.95), -0.02, np.cos(az * 0.95)]))
    return g.frame_z(out, origin=surf - out * 0.035)


EYE_R = np.array([0.32, 0.43, 0.19])


def eye_geo():
    """A tall oval dome painted like a deep eye: near-black above, a warm brown glow low in the eye."""
    e = g.ellipsoid(EYE_R, nu=48, nv=72)
    n = g.unit(e.V / EYE_R)
    base, deep, glow = kit.lin(EYE), kit.lin("#0c0605"), kit.lin("#7a4217")
    low = g.smoothstep(0.15, -0.75, n[:, 1]) * g.smoothstep(-0.2, 0.6, n[:, 2])
    col = base[None, :] + (deep - base)[None, :] * g.smoothstep(-0.1, 0.8, n[:, 1])[:, None]
    col = col + (glow - col) * (0.85 * low)[:, None]
    return e.colored(col)


def lid_geo(ex, side, lower=False):
    """An eyelid: the half of a slightly larger eye shell on one side of a plane through the eye centre, with a
    rounded rim. The plane is set in the head's frame (so both lids sit level seen from the front): eye_open turns
    it about the head's side axis, lid_tilt rolls it about the face's forward axis. Returned in the eye's frame."""
    if lower:
        b = np.radians(70 - 60 * ex["lower_lid"])             # the pole: straight down, leaning back by b
        pole = np.array([0.0, -np.cos(b), -np.sin(b)])
        roll = 0.0
    else:
        b = np.radians(-90 + 168 * ex["eye_open"])            # straight up, leaning back by b (forward when shut)
        pole = np.array([0.0, np.cos(b), -np.sin(b)])
        roll = np.radians(ex["lid_tilt"]) * side
    cr, sr = np.cos(roll), np.sin(roll)
    pole = np.array([pole[0] * cr - pole[1] * sr, pole[0] * sr + pole[1] * cr, pole[2]])
    pole = eye_place(side)[:3, :3].T @ pole                   # head frame -> eye frame
    M = g.frame_z(pole, up=(0, 0, 1))
    th = np.linspace(0, np.pi / 2, 20)
    ph = np.linspace(0, 2 * np.pi, 73)
    s = np.stack([np.sin(th)[:, None] * np.cos(ph)[None, :], np.sin(th)[:, None] * np.sin(ph)[None, :],
                  np.cos(th)[:, None] * np.ones_like(ph)[None, :]], -1)
    s = g.dirs(M, s)
    shell = EYE_R * 1.04 + 0.012
    cap = g.grid(s * shell, closed_v=True)
    cap = g.Geo(cap.V, cap.F, g.unit(cap.V / shell / shell), cap.UV)
    ring = g.dirs(M, np.stack([np.cos(ph), np.sin(ph), np.zeros_like(ph)], -1)) * shell
    rim = g.tube(ring, 0.022, sides=10, caps=False)
    return cap, rim


def antenna_path(side, pose, curl):
    """Centre line of an antenna in the head frame: a base segment up and forward, an elbow, a longer segment
    forward and out that arches a little; the left one ends in a small loop."""
    base = np.array([side * 0.2, 0.5, 0.63])
    lift, spread = np.radians(pose["antenna_lift"]), np.radians(pose["antenna_spread"])
    d1 = g.unit(np.array([side * (0.3 + np.sin(spread)), 0.9, 0.32]))
    d2 = g.unit(np.array([side * (0.72 + np.sin(spread)), 0.12 + np.sin(lift), 0.68]))
    elbow = base + d1 * 0.7
    flen = 0.9 - (0.1 if curl else 0.0)
    arch = g.unit(np.cross(np.cross(d2, (0, 1, 0)), d2))                 # 'up' across the flagellum
    mid = elbow + d2 * flen * 0.5 + arch * 0.07
    end_dir = g.unit(d2 - arch * 0.3)
    tip = elbow + d2 * flen
    path, u = g.fillet([base - d1 * 0.08, elbow, mid, tip], 0.09, n=7)
    u = np.where(u > 1, 1 + (u - 1) / 2, u)                                # joints: 0 base, 1 elbow, 2 tip
    d2 = end_dir
    if curl:
        face = g.unit(np.array(pose["curl_face"], dtype=np.float64))
        nrm = g.unit(face - d2 * (face @ d2))                 # the loop's plane holds the antenna and faces `face`
        w = np.cross(nrm, d2)
        w = w if w[1] > 0 else -w                             # curl upward
        R0 = 0.15
        th = np.linspace(0, np.radians(400), 44)[1:]
        f = th / th[-1]
        r = R0 * (1 - 0.45 * f)
        c = tip + w * R0
        # a spiral that leaves the tip along the antenna and winds up and over, tightening so the end tucks inside
        loop = c[None, :] + r[:, None] * (-np.cos(th)[:, None] * w[None, :] + np.sin(th)[:, None] * d2[None, :]) \
            + nrm[None, :] * (0.06 * f)[:, None]
        path = np.concatenate([path, loop])
        u = np.concatenate([u, 2 + f])
    return path, u


def antenna_geo(side, pose, curl):
    path, u = antenna_path(side, pose, curl)
    path, u = g.resample(path, u, step=0.02)
    rad = np.interp(u, [0, 0.9, 1.1, 2.0, 3.0], [0.052, 0.044, 0.05, 0.042, 0.032])
    return g.tube(path, rad, sides=12)


LEG_ROOTS = [(0.4, -0.76, 0.48), (0.5, -0.8, 0.02), (0.42, -0.76, -0.45)]
LEG_LEN = (0.72, 0.7, 0.45)
# (femur, tibia, foot) directions for her left legs: dangling, and tucked up (front legs come up like little hands)
LEG_DOWN = [
    [(0.5, -0.55, 0.67), (0.0, -0.85, 0.5), (-0.1, -0.95, -0.25)],
    [(0.8, -0.55, 0.0), (0.1, -0.9, -0.4), (-0.1, -0.6, -0.8)],
    [(0.4, -0.45, -0.8), (0.1, -0.7, -0.7), (0.0, -0.45, -0.9)],
]
LEG_TUCK = [
    [(0.6, -0.3, 0.75), (-0.45, 0.3, 0.85), (-0.3, -0.55, 0.75)],
    [(0.85, -0.45, -0.1), (-0.4, -0.8, -0.25), (0.25, -0.6, -0.6)],
    [(0.5, -0.35, -0.8), (-0.15, -0.85, -0.4), (0.1, -0.3, -0.95)],
]


def leg_joints(i, side, tuck):
    p = [np.array(LEG_ROOTS[i]) * (side, 1, 1) + np.array([0, 0.12, 0])]      # start inside the thorax
    for k in range(3):
        d = g.unit(g.lerp(np.array(LEG_DOWN[i][k]), np.array(LEG_TUCK[i][k]), tuck)) * (side, 1, 1)
        p.append(p[-1] + d * (LEG_LEN[k] + (0.12 if k == 0 else 0)))
    return np.array(p)


def leg_geo(i, side, tuck):
    J = leg_joints(i, side, tuck)
    path, u = g.fillet(J, 0.2, n=9)
    path, u = g.resample(path, u, step=0.025)
    rad = np.interp(u, [0, 0.5, 1.0, 1.5, 2.0, 2.5, 2.85, 3.0], [0.095, 0.09, 0.07, 0.072, 0.058, 0.052, 0.058, 0.05])
    for j, amt in ((1.0, 0.16), (2.0, 0.14)):                 # soft knuckles at the knee and ankle
        rad = rad * (1 + amt * np.exp(-((u - j) / 0.09) ** 2))
    wide = None
    if i == 2:   # the hind tibia is the pollen basket: flat and wide
        b = g.smoothstep(1.02, 1.45, u) * (1 - g.smoothstep(1.6, 2.02, u))
        wide = 1 + 0.9 * b
        rad = rad * (1 + 0.12 * b)
    return g.tube(path, rad, sides=14, ref=(0, 0.3, 1), wide=wide), J


def _wing_outline(length, chord, n=40):
    s = np.linspace(0, 1, n)
    grow = 0.2 + 0.8 * g.smoothstep(0.0, 0.5, s)
    tip = np.sqrt(np.clip(1 - np.clip((s - 0.55) / 0.45, 0, 1) ** 2.2, 0, 1))
    w = chord * grow * tip
    bow = 0.07 * chord * np.sin(np.pi * s)             # the leading edge bows forward a little
    lead = np.stack([s * length, -0.22 * w - bow + 0.05 * chord], 1)
    trail = np.stack([s * length, 0.78 * w - bow * 0.3 + 0.05 * chord], 1)
    return lead, trail


def wing_geo(kind):
    lead, trail = _wing_outline(2.4, 0.9) if kind == "fore" else _wing_outline(1.6, 0.6)
    return g.outline_sheet(lead, trail, nv=11, camber=0.06)


def wing_textures(kind, seed, size=(192, 512)):
    """Opacity, vein mask and rainbow tint for a wing, in its (span, chord) UV box. Veins are drawn as distance to
    a few fixed curves, the way a bee's wing has a stiff leading edge, a few long veins and closed cells."""
    lead, trail = _wing_outline(2.4, 0.9) if kind == "fore" else _wing_outline(1.6, 0.6)
    allp = np.concatenate([lead, trail])
    lo, hi = allp.min(0), allp.max(0)
    H, W = size
    v, u = np.mgrid[0:H, 0:W]
    X = lo[0] + (u + 0.5) / W * (hi[0] - lo[0])
    Y = lo[1] + (v + 0.5) / H * (hi[1] - lo[1])
    L = lead[-1, 0]
    yl, yt = np.interp(X, lead[:, 0], lead[:, 1]), np.interp(X, trail[:, 0], trail[:, 1])
    cfrac = (Y - yl) / np.maximum(yt - yl, 1e-4)       # 0 at the leading edge, 1 at the trailing edge
    s = X / L

    def seg_dist(a, b):
        a, b = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
        pa0, pa1 = s - a[0], cfrac - a[1]
        ba = b - a
        h = np.clip((pa0 * ba[0] + pa1 * ba[1]) / (ba @ ba), 0, 1)
        return np.hypot((pa0 - h * ba[0]) * L, (pa1 - h * ba[1]) * np.maximum(yt - yl, 1e-3))

    def poly(points):
        d = np.full(X.shape, 1e9)
        for a, b in zip(points[:-1], points[1:]):
            d = np.minimum(d, seg_dist(a, b))
        return d

    if kind == "fore":
        veins = [
            [(0.0, 0.25), (0.3, 0.12), (0.6, 0.1), (0.82, 0.16)],                  # the stiff front vein
            [(0.0, 0.5), (0.25, 0.36), (0.5, 0.34), (0.72, 0.4), (0.93, 0.5)],    # middle vein to the tip
            [(0.0, 0.75), (0.22, 0.62), (0.45, 0.64), (0.62, 0.78), (0.72, 1.0)],  # back vein to the trailing edge
            [(0.3, 0.12), (0.34, 0.35)], [(0.5, 0.34), (0.47, 0.64)], [(0.6, 0.1), (0.64, 0.37)],
            [(0.72, 0.4), (0.8, 0.72), (0.84, 1.0)], [(0.25, 0.36), (0.24, 0.62)],
            [(0.82, 0.16), (0.86, 0.45)], [(0.62, 0.78), (0.76, 0.56)],
        ]
    else:
        veins = [
            [(0.0, 0.3), (0.35, 0.15), (0.7, 0.14)],
            [(0.0, 0.6), (0.3, 0.45), (0.6, 0.46), (0.9, 0.55)],
            [(0.35, 0.15), (0.4, 0.45)], [(0.6, 0.46), (0.66, 1.0)], [(0.3, 0.45), (0.34, 1.0)],
        ]
    d = np.full(X.shape, 1e9)
    for k, pl in enumerate(veins):
        d = np.minimum(d, poly(pl) - (0.01 if k == 0 else 0.0))
    thick = 1.0 - 0.55 * s                                  # veins thin out toward the tip
    vein = 1 - g.smoothstep(0.004 * thick, 0.018 * thick, d)
    edge = np.minimum(cfrac, 1 - cfrac) * np.maximum(yt - yl, 1e-3)
    edge = np.minimum(edge, (1 - s) * L * 0.8)
    rim = 1 - g.smoothstep(0.0, 0.035, edge)
    inside = (cfrac >= 0) & (cfrac <= 1)
    opacity = np.clip(0.17 + 0.07 * g.smoothstep(0.5, 0.0, s) + 0.8 * vein + 0.5 * rim, 0, 0.96) * inside
    dark = np.clip(vein + 0.6 * rim, 0, 1)
    # rainbow: a slow drift of pastel hue across the wing, like oil on water
    P3 = np.stack([X * 1.6, Y * 2.2, np.full_like(X, seed * 3.7)], -1)
    hue = (kit.fbm3(P3, seed, octaves=3) * 2.2 + 0.25 * s + 0.1 * seed) % 1.0
    rb = np.stack([0.5 + 0.5 * np.cos(2 * np.pi * (hue + o)) for o in (0.0, 0.33, 0.67)], -1)
    tint = 0.55 + 0.45 * rb
    return opacity, dark, tint


def wing_bsdf(kind, seed):
    opacity, dark, tint = wing_textures(kind, seed)
    membrane = {"type": "blendbsdf", "weight": 0.45,
                "a": {"type": "principledthin", "base_color": kit.bitmap(tint * np.array([1.0, 0.97, 0.9])),
                      "diff_trans": 0.9, "roughness": 0.35, "sheen": 1.0, "sheen_tint": 1.0, "eta": 1.5},
                "b": {"type": "roughconductor", "material": "none", "alpha": 0.16,
                      "specular_reflectance": kit.bitmap(tint)}}
    vein = {"type": "twosided", "material": {"type": "diffuse", "reflectance": kit.rgb("#5a3f26")}}
    return {"type": "mask", "opacity": kit.bitmap(opacity),
            "bsdf": {"type": "blendbsdf", "weight": kit.bitmap(dark), "a": membrane, "b": vein}}


def abdomen_geo():
    """A long egg tapering to a soft tip, with three dark bands painted on and a faint step at each band."""
    def profile(t):
        s = np.clip(-t, 0, 1)
        taper = 1 - 0.3 * s ** 1.6
        w = (1 - t) / 2
        ledge = 1 + 0.012 * np.sin(2 * np.pi * (w * 7.6 + 0.1))
        return taper * ledge
    geo = g.ellipsoid((0.9, 0.85, 1.45), nu=140, nv=128, profile=profile, power=0.92)
    return geo.colored(abdomen_color(geo.V, geo.N))


BANDS = [(0.285, 0.405), (0.525, 0.645), (0.765, 0.885)]   # dark bands, as fractions from the waist to the tip


def band_weight(V):
    w = (1 - V[:, 2] / 1.45) / 2
    w = w + 0.012 * np.cos(np.arctan2(V[:, 1], V[:, 0]) * 2)          # the bands sag a touch at the sides
    k = np.zeros(len(V))
    for a, b in BANDS:
        k = np.maximum(k, g.smoothstep(a - 0.012, a + 0.012, w) * (1 - g.smoothstep(b - 0.012, b + 0.012, w)))
    return k


def abdomen_color(V, N):
    k = band_weight(V)
    amber, dark, belly = kit.lin(AMBER), kit.lin(DARK), kit.lin("#f3cf7c")
    under = g.smoothstep(0.35, 0.95, -N[:, 1]) * 0.6
    base = amber[None, :] * (1 - under[:, None]) + belly[None, :] * under[:, None]
    darkc = dark[None, :] * (1 - 0.3 * under[:, None]) + kit.lin("#6b4a2a")[None, :] * (0.3 * under[:, None])
    return base * (1 - k[:, None]) + darkc * k[:, None]


def thorax_geo():
    geo = g.ellipsoid((1.0, 0.95, 1.0), nu=64, nv=96)
    under = g.smoothstep(0.2, 0.95, -geo.N[:, 1])
    col = kit.lin("#7d5226")[None, :] * (1 - under[:, None]) + kit.lin("#a87840")[None, :] * under[:, None]
    return geo.colored(col)


# ----------------------------------------------------------------------------------------------------------------
# assembly
# ----------------------------------------------------------------------------------------------------------------

class Shapes(dict):
    """The shapes for mi.load_dict, plus .anchors: named world-space points (eyes, head, flower-side...)."""
    anchors = None


def make_clover(pose=None, expression=None, pollen=0.0, pellets=False, xform=None, detail=1.0, seed=7,
                prefix="clover", sparkle=None):
    """Build Clover.

    pose, expression: dicts overriding POSE and EXPRESSION. pollen: 0..1 yellow dust on her fuzz. pellets: orange
    pollen loads on her hind legs. xform: 4x4 placing her (her frame -> world). detail scales hair counts (1 for a
    portrait; less when she is small in frame, where each hair is drawn thicker to keep the same cover).
    sparkle: None, or {"light": direction to a lamp, "camera": camera position, "size"} to paint a catchlight on
    each eye."""
    pose, ex = _merge(POSE, pose), _merge(EXPRESSION, expression)
    xform = np.eye(4) if xform is None else np.asarray(xform, dtype=np.float64)
    rng = np.random.default_rng(seed)
    tuck = pose["leg_tuck"]
    tuck = (tuck,) * 6 if np.isscalar(tuck) else tuple(tuck)
    if len(tuck) == 3:
        tuck = tuple(t for t in tuck for _ in (0, 1))        # (front, middle, hind) -> left and right of each

    B = g.chain(xform, g.R("y", pose["yaw"]), g.R("x", -pose["pitch"]), g.R("z", pose["roll"]))   # body -> world
    neck = np.array([0.0, 0.18, 0.72])
    Hm = g.chain(B, g.T(neck), g.R("y", pose["head_turn"]), g.R("x", pose["head_nod"]), g.R("z", pose["head_tilt"]),
                 g.T(np.array([0.0, 0.35, 1.35]) - neck))                                       # head -> world
    waist = np.array([0.0, -0.02, -0.86])
    A = g.chain(B, g.T(waist), g.R("x", -15.0 - pose["abdomen_curl"]), g.T(0, -0.03, -1.36))    # abdomen -> world
    scale = abs(np.linalg.det(xform[:3, :3])) ** (1 / 3)
    out = Shapes()
    fat = 1.0 / np.sqrt(max(detail, 1e-3))          # fewer hairs are drawn thicker, for the same cover

    def add(name, geo, bsdf):
        out[f"{prefix}_{name}"] = g.to_mesh(f"{prefix}_{name}", geo, bsdf)

    def add_fuzz(name, M, P, N, length, root, tip, r_root, r_tip, **kw):
        root, tip = (kit.lin(c) if isinstance(c, str) else c for c in (root, tip))
        geo = g.strands(P, N, length, rng, r_root=r_root * fat, r_tip=r_tip * fat, root_color=root, tip_color=tip,
                        **kw)
        add(name, geo.xf(M), kit.fuzz(kit.vcol()))

    # --- body ---------------------------------------------------------------------------------------------------
    head_local, head_sunk = head_geo(ex)
    thorax_local = thorax_geo()
    abdomen_local = abdomen_geo()
    add("head", head_local.xf(Hm), kit.skin(kit.vcol(), roughness=0.36, sheen=0.5, flatness=0.35, specular=0.5))
    add("thorax", thorax_local.xf(B), kit.skin(kit.vcol(), roughness=0.8, sheen=0.8, flatness=0.3, specular=0.2))
    add("abdomen", abdomen_local.xf(A), kit.skin(kit.vcol(), roughness=0.38, sheen=0.7, flatness=0.45,
                                                 specular=0.5, clearcoat=0.25))
    stalk = g.tube(np.array([[0, -0.02, -0.7], [0, -0.04, -0.95], [0, -0.02, -1.2]]), [0.34, 0.3, 0.34], sides=20,
                   caps=False)
    add("waist", stalk.xf(B), kit.skin(DARK, roughness=0.5, sheen=0.6))

    # --- eyes, lids, ocelli -------------------------------------------------------------------------------------
    eyes, lids, rims = [], [], []
    anchors = {}
    for side in (1, -1):
        E = eye_place(side)
        eyes.append(eye_geo().xf(g.chain(Hm, E)))
        cap, rim = lid_geo(ex, side)
        lids.append(cap.xf(g.chain(Hm, E)))
        rims.append(rim.xf(g.chain(Hm, E)))
        cap, rim = lid_geo(ex, side, lower=True)
        lids.append(cap.xf(g.chain(Hm, E)))
        rims.append(rim.xf(g.chain(Hm, E)))
        anchors["eye_left" if side > 0 else "eye_right"] = g.pts(g.chain(Hm, E), [[0, 0, EYE_R[2]]])[0]
    add("eyes", g.merge(eyes), kit.eye(kit.vcol()))
    add("lids", g.merge(lids), kit.skin("#e3a02a", roughness=0.4, sheen=0.5, flatness=0.4, specular=0.45))
    add("lid_rims", g.merge(rims), kit.skin("#b5731a", roughness=0.4, sheen=0.4, flatness=0.4))
    if sparkle:
        # a painted catchlight, as an animator would add: a small white patch on each eye where a lamp in
        # direction `light` would mirror toward `camera`. For when she is small in frame and the real reflections
        # of sun and sky are only a pixel wide.
        spots = []
        for side in (1, -1):
            EW = g.chain(Hm, eye_place(side))
            c0 = g.pts(EW, [[0, 0, 0]])[0]
            h = g.unit(g.unit(np.asarray(sparkle["light"], dtype=np.float64))
                       + g.unit(np.asarray(sparkle["camera"], dtype=np.float64) - c0))
            n = g.unit(np.linalg.inv(EW[:3, :3]) @ h)                      # the mirror normal, in the eye's frame
            if n[2] < 0.25:
                continue
            p = EYE_R ** 2 * n / np.sqrt(np.sum((EYE_R * n) ** 2))         # the point of the eye with that normal
            r = float(sparkle.get("size", 0.07))
            spots.append(g.ellipsoid((r, r * 1.25, r * 0.12), nu=10, nv=16).xf(g.chain(EW, g.frame_z(n, origin=p * 1.004))))
        if spots:
            # white paint, not a lamp: a tiny emitter would take an equal share of every light sample in the scene
            add("sparkle", g.merge(spots), {"type": "diffuse", "reflectance": kit.rgb([1.0, 1.0, 1.0])})
    oc = []
    for (ax, el) in ((0.0, 61.0), (-13.0, 69.0), (13.0, 69.0)):
        a, e = np.radians(ax), np.radians(el)
        d = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
        surf = d / np.linalg.norm(d / HEAD_R)
        oc.append(g.sphere(0.058, 10).xf(g.chain(Hm, g.T(surf * 0.995))))
    add("ocelli", g.merge(oc), kit.eye(EYE))

    # --- antennae and legs --------------------------------------------------------------------------------------
    ant = [antenna_geo(1, pose, curl=True).xf(Hm), antenna_geo(-1, pose, curl=False).xf(Hm)]
    add("antennae", g.merge(ant), kit.skin(DARK, roughness=0.38, sheen=1.0, flatness=0.2, specular=0.5,
                                           clearcoat=0.3))
    legs, hind_joints = [], {}
    for i in range(3):
        for side in (1, -1):
            geo, J = leg_geo(i, side, tuck[2 * i + (0 if side > 0 else 1)])
            legs.append(geo.xf(B))
            if i == 2:
                hind_joints[side] = J
    legs = g.merge(legs)
    add("legs", legs, kit.skin(DARK, roughness=0.38, sheen=1.0, flatness=0.2, specular=0.5, clearcoat=0.3))
    leg_fuzz = (legs, int(9000 * detail))

    # --- wings --------------------------------------------------------------------------------------------------
    for kind, root, dsweep, draise in (("fore", (0.36, 0.78, 0.12), 0.0, 0.0),
                                       ("hind", (0.34, 0.74, -0.22), pose["wing_spread"], -9.0)):
        W = g.chain(g.T(root), g.R("y", pose["wing_sweep"] + dsweep), g.R("z", pose["wing_raise"] + draise),
                    g.R("x", pose["wing_twist"]))
        wing = wing_geo(kind)
        both = g.merge([wing.xf(g.chain(B, W)), wing.xf(g.chain(B, g.S(-1, 1, 1), W))])
        add(f"wings_{kind}", both, wing_bsdf(kind, seed + (0 if kind == "fore" else 5)))

    # --- fuzz ---------------------------------------------------------------------------------------------------
    n = int(80000 * detail)
    P, N, _ = g.scatter(thorax_local, n, rng)
    collar = g.smoothstep(0.2, 0.9, P[:, 2]) * g.smoothstep(-0.9, 0.2, P[:, 1])
    L = 0.13 + 0.08 * collar + 0.02 * g.smoothstep(0.0, 1.0, P[:, 1])
    add_fuzz("fuzz_thorax", B, P, N, L, "#7a4f24", "#edc07a", 0.0085, 0.003, comb=(0, -0.25, -1), comb_amount=0.55,
             jitter=0.4, curl=0.3, gravity=0.08)

    HV, HN = head_local.V, head_local.N
    eye_gap = np.minimum(*[g.sd_ellipsoid(g.pts(np.linalg.inv(eye_place(s)), HV), (0, 0, 0), EYE_R) for s in (1, -1)])
    clear = g.smoothstep(0.03, 0.2, eye_gap) * (head_sunk < 0.01)
    back = (1 - g.smoothstep(-0.45, 0.2, HN[:, 2])) * g.smoothstep(-0.8, -0.1, HV[:, 1])
    top = g.smoothstep(0.5, 0.9, HN[:, 1]) * (1 - g.smoothstep(0.05, 0.45, HV[:, 2]))
    wgt = np.clip(back + top, 0, 1) ** 1.5 * clear
    n = int(30000 * detail)
    P, N, fw = g.scatter(head_local, n, rng, weight=wgt)
    w = g.interp(wgt, head_local, fw)
    add_fuzz("fuzz_head", Hm, P, N, 0.025 + 0.1 * w, "#dc9f30", "#ffe9a8", 0.0075, 0.003, comb=(0, -0.2, -1),
             comb_amount=0.6, jitter=0.35, curl=0.3, gravity=0.05)
    # a barely-there down over the face: it breaks up the highlight so the skin reads as soft, not moulded
    down = np.clip(1 - wgt, 0, 1) * clear * (np.abs(HV[:, 1] + 0.6) > 0.0)
    n = int(float(pose.get("face_down", 1.0)) * 36000 * detail)
    if n:
        P, N, fw = g.scatter(head_local, n, rng, weight=down)
        skin = g.interp(head_local.C, head_local, fw)             # the down takes the colour of the skin under it
        add_fuzz("fuzz_face", Hm, P, N, 0.012, np.minimum(skin * 1.25, 1.0), skin * 0.5 + kit.lin("#fff0bd") * 0.5, 0.0021, 0.001,
                 comb=(0, -1, 0.2), comb_amount=0.6, jitter=0.25, curl=0.15)

    n = int(60000 * detail)
    P, N, fw = g.scatter(abdomen_local, n, rng)
    k = band_weight(P)
    for name, sel, root, tip in (("fuzz_abdomen_amber", k < 0.5, "#e2a230", "#ffe6a0"),
                                 ("fuzz_abdomen_dark", k >= 0.5, "#3b2a1a", "#8a6a45")):
        add_fuzz(name, A, P[sel], N[sel], 0.055, root, tip, 0.0065, 0.0028, comb=(0, -0.15, -1), comb_amount=0.9,
                 jitter=0.25, curl=0.2)

    geo, n = leg_fuzz                                             # short bristles: legs are already in world space
    P, N, _ = g.scatter(geo, n, rng)
    out[f"{prefix}_fuzz_legs"] = g.to_mesh(f"{prefix}_fuzz_legs", g.strands(
        P, N, 0.045 * scale, rng, comb=g.unit(g.dirs(B, [[0, -1, -0.3]])[0]), comb_amount=0.7, jitter=0.3, curl=0.2,
        r_root=0.005 * fat * scale, r_tip=0.002 * fat * scale, root_color=kit.lin("#3b2a1a"),
        tip_color=kit.lin("#9a7a55")), kit.fuzz(kit.vcol()))

    # --- pollen -------------------------------------------------------------------------------------------------
    if pollen > 0:
        grains = []
        ball = g.sphere(1.0, 5)
        for local, M, count, lift in ((thorax_local, B, 260, 0.17), (head_local, Hm, 90, 0.1),
                                      (abdomen_local, A, 150, 0.06)):
            wv = g.smoothstep(-0.5, 0.4, local.N[:, 1]) if local is not head_local else wgt
            P, N, _ = g.scatter(local, int(count * pollen), rng, weight=wv)
            r = rng.uniform(0.022, 0.04, len(P))
            for p, nn, ri in zip(P + N * lift * rng.uniform(0.5, 1.0, len(P))[:, None], N, r):
                grains.append(ball.xf(g.chain(M, g.T(p), g.S(ri))))
        add("pollen_dust", g.merge(grains), kit.skin("#ffd23a", roughness=0.7, sheen=0.8, flatness=0.6))
    if pellets:
        loads = []
        for side in (1, -1):
            J = hind_joints[side]
            c = g.lerp(J[1], J[2], 0.55) + np.array([side * 0.1, 0, 0])
            ax = g.unit(J[2] - J[1])
            pel = g.ellipsoid((0.17, 0.2, 0.3), nu=28, nv=40)
            bump = 1 + 0.1 * (kit.fbm3(pel.V * 9 + 3 * side, seed, octaves=2) - 0.5)
            pel = g.Geo(pel.V * bump[:, None], pel.F, pel.N, pel.UV)
            loads.append(pel.xf(g.chain(B, g.frame_z(ax, up=(side, 0, 0), origin=c))))
        add("pollen_pellets", g.merge(loads), kit.skin("#f08a1c", roughness=0.75, sheen=1.0, flatness=0.6))

    anchors.update(head=g.pts(Hm, [[0, 0, 0]])[0], thorax=g.pts(B, [[0, 0, 0]])[0],
                   abdomen=g.pts(A, [[0, 0, 0]])[0], forward=g.dirs(B, [[0, 0, 1]])[0],
                   head_forward=g.unit(g.dirs(Hm, [[0, 0, 1]])[0]), scale=scale)
    out.anchors = anchors
    return out
