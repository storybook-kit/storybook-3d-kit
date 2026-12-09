"""Clover, the young honeybee of *Clover and the Honey Dance*, as parameterised geometry for Blender + Cycles.

    root = make_clover(collection, pose={...}, expression={...}, pollen=0.0)

Units are bee units (thorax radius = 1). Her own axes: forward = -Y, up = +Z, her LEFT = +X (so with the default
pose she faces a camera standing on -Y, and her left is on the viewer's right).

Body plan, fixed: head + thorax + abdomen in one seamless skin (a smooth union of signed-distance shapes, meshed
here), six legs from the thorax, four wings (two per side, front pair larger), two elbowed antennae with the LEFT
tip curled into a loop, two compound eyes under clear corneas, three ocelli, fuzz as hair curves.
"""
import math

import bpy
import numpy as np

import kit
from kit import Geo, lin, lin3, rot, frame, apply, unit, smoothstep

# ------------------------------------------------------------------------------------------------- design constants

AMBER = "#e8a92c"
FACE = "#f0b83e"
BELLY = "#efbc4e"
CHEEK = "#ee8a2e"
TAWNY = "#9a6a35"
THORAX_FUZZ = "#9c5c24"       # the fuzz reads a little cooler than the skin under it, so it starts warmer
DARK = "#3b2a1a"
EYE = "#2a1a12"
EYE_GLOW = "#6b3312"
MOUTH = "#6e2f10"
LID = "#d9962a"
FUZZ_TIP = "#eeba6c"
POLLEN_DUST = "#ffd21f"
POLLEN_PELLET = "#f08a1c"

THORAX_R = (1.0, 1.0, 0.95)          # x (side), y (fore-aft), z (up)
HEAD_R = (1.08, 0.82, 0.98)
HEAD_C = (0.0, -1.38, 0.36)          # 1.38 forward, 0.36 up
NECK_PIVOT = (0.0, -0.85, 0.15)
ABDOMEN_R = (0.9, 1.45, 0.85)
ABDOMEN_C = (0.0, 2.32, -0.38)
WAIST = (0.0, 0.95, -0.08)
BANDS = ((-0.30, -0.04), (0.20, 0.44), (0.63, 0.85))   # dark bands along the abdomen axis, -1 waist .. +1 tip

EYE_R = (0.33, 0.44, 0.21)           # half width, half height, half depth: bigger than the sheet's 0.5 x 0.7, for appeal
EYE_AZ, EYE_EL, EYE_ROLL = 32.0, -7.0, 5.0

DEFAULT_POSE = dict(
    pitch=16.0,        # nose up, degrees
    yaw=0.0,           # about up; positive turns her to her own left
    roll=0.0,
    head_turn=0.0,     # positive turns the head to her left
    head_nod=0.0,      # positive looks down
    head_tilt=0.0,     # positive tips the head toward her left shoulder
    wing_raise=44.0,   # forewing dihedral, degrees above level
    wing_sweep=20.0,   # forewing sweep back, degrees
    wing_twist=-12.0,  # wing pitch about its span; negative lifts the leading edge
    wings={},          # per-wing overrides: {"fore.L": (raise, sweep, twist), "hind.R": ...}; a still of a beat need not be symmetric
    leg_tuck=0.25,     # 0 dangling .. 1 folded under the body
    abdomen_curl=0.0,  # extra tail-down, degrees
    antenna_perk=0.0,  # degrees; positive lifts the antennae
)
DEFAULT_EXPRESSION = dict(
    eye_open=0.92,     # upper lid: 0 closed .. 1 wide
    smile=0.6,         # 0 flat .. 1 big curve
    mouth_open=0.3,    # 0 a line .. 1 wide open
    brow_tilt=0.0,     # lid tilt, degrees: positive lifts the inner ends (wonder), negative lowers them (stern)
    lower_lid=0.0,     # 0 none .. 1 a happy squint from below
)


def P(fwd=0.0, up=0.0, left=0.0):
    return np.array([left, -fwd, up], np.float64)


# ------------------------------------------------------------------------------------------------- the skin


class Body:
    """Clover's skin as a signed-distance field, plus the frames that everything attached to it hangs from."""

    def __init__(self, pose, expr):
        self.pose, self.expr = pose, expr
        Rh = rot("z", pose["head_turn"]) @ rot("x", pose["head_nod"]) @ rot("y", pose["head_tilt"])
        piv = np.array(NECK_PIVOT)
        self.H = frame(piv + Rh @ (np.array(HEAD_C) - piv), Rh)                    # head frame, origin at the head centre
        Ra = rot("x", -(15.0 + pose["abdomen_curl"]))
        wa = np.array(WAIST)
        self.A = frame(wa + Ra @ rot("x", 15.0) @ (np.array(ABDOMEN_C) - wa), Ra)  # abdomen frame, y toward the tail
        self.Hi, self.Ai = np.linalg.inv(self.H), np.linalg.inv(self.A)
        self.eyes = {s: self._eye_frame(s) for s in ("L", "R")}
        self.mouth_pts, self.mouth_r = self._mouth()
        self.antenna_base = {s: self.on_head(0.27 * sx, 0.56) for s, sx in (("L", 1), ("R", -1))}

    # -- head helpers (head-local coordinates)
    def on_head(self, x, z, scale=1.0):
        """Point on the front of the head ellipsoid at head-local x, z."""
        r = np.array(HEAD_R) * scale
        y = -r[1] * math.sqrt(max(1e-6, 1.0 - (x / r[0]) ** 2 - (z / r[2]) ** 2))
        return np.array([x, y, z])

    def head_normal(self, p):
        return unit(np.asarray(p) / np.array(HEAD_R) ** 2)

    def _eye_frame(self, side):
        sx = 1.0 if side == "L" else -1.0
        a, e = math.radians(EYE_AZ), math.radians(EYE_EL)
        p = np.array(HEAD_R) * np.array([sx * math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
        n = self.head_normal(p)
        up = unit(np.array([0, 0, 1.0]) - n * n[2])
        R = np.stack([np.cross(up, n), up, n], 1) @ rot("z", sx * EYE_ROLL)
        return frame(p - n * EYE_R[2] * 0.50, R)                                   # head-local eye frame: x side, y up, z out

    def _mouth(self):
        """Carving spheres along the smile, head-local: (K,3) centres and (K,) radii."""
        smile, opn = self.expr["smile"], self.expr["mouth_open"]
        w = 0.19 + 0.07 * smile
        s = np.linspace(-1, 1, 17)
        r = 0.016 + (0.016 + 0.085 * opn) * (1 - s ** 2) ** 0.8
        z = -0.585 + 0.15 * smile * s ** 2 - (r - r[0]) * 0.85                      # top edge stays on the smile line
        pts = np.array([self.on_head(w * si, zi) for si, zi in zip(s, z)])
        return pts, r

    # -- distances to the named parts, in root space
    def parts(self, p):
        p = np.asarray(p, np.float32)
        hp = (p - self.H[:3, 3].astype(np.float32)) @ self.H[:3, :3].astype(np.float32)
        ap = (p - self.A[:3, 3].astype(np.float32)) @ self.A[:3, :3].astype(np.float32)
        taper = 1.0 - 0.34 * smoothstep(-0.3, 1.45, ap[:, 1])
        apw = ap / np.stack([taper, np.ones_like(taper), taper], 1)
        d = {
            "thorax": kit.sd_ellipsoid(p, THORAX_R),
            "head": kit.sd_ellipsoid(hp, HEAD_R),
            "abdomen": kit.sd_ellipsoid(apw, ABDOMEN_R) * 0.8,
            "waist": kit.sd_capsule(p, P(-0.78, -0.02), apply(self.A, [0, -1.25, 0.0]), 0.27),
            "neck": kit.sd_capsule(p, P(0.6, 0.1), apply(self.H, [0, 0.45, -0.25]), 0.42),
        }
        return d, hp, ap

    def field(self, p):
        d, hp, _ = self.parts(p)
        head = d["head"]
        near = np.flatnonzero(head < 0.35)
        if len(near):
            q = hp[near]
            h = head[near]
            for s in ("L", "R"):                                                    # antenna sockets: two soft mounds
                h = kit.smin(h, kit.sd_sphere(q, self.antenna_base[s] * 0.97, 0.085), 0.07)
            for s in ("L", "R"):                                                    # eye sockets: a soft crease round each eye
                E = self.eyes[s]
                e = (q - E[:3, 3].astype(np.float32)) @ E[:3, :3].astype(np.float32)
                h = kit.smax(h, -kit.sd_ellipsoid(e, np.array(EYE_R) * 1.03), 0.035)
            mouth = np.full(len(q), 1e3, np.float32)
            for c, r in zip(self.mouth_pts, self.mouth_r):
                mouth = np.minimum(mouth, kit.sd_sphere(q, c, r))
            h = kit.smax(h, -mouth, 0.018)
            head = head.copy()
            head[near] = h
        body = kit.smin(d["thorax"], d["neck"], 0.10)
        body = kit.smin(body, head, 0.07)
        tail = kit.smin(d["abdomen"], d["waist"], 0.16)
        return kit.smin(body, tail, 0.12)

    def shade(self, p):
        """Per-point skin attributes: base colour, band and mouth signed distances, fuzz density, part weights."""
        d, hp, ap = self.parts(p)
        names = ("thorax", "head", "abdomen", "waist", "neck")
        D = np.stack([d[n] for n in names], 1)
        D[:, 3] += 0.02
        D[:, 4] += 0.10                                                             # the neck hides under the fuzz
        W = np.exp(-(D - D.min(1, keepdims=True)) / 0.045)
        W /= W.sum(1, keepdims=True)
        face = smoothstep(0.1, 0.75, -hp[:, 1] / HEAD_R[1])[:, None]
        head_col = lin3(AMBER) * (1 - face) + lin3(FACE) * face
        cheek = np.exp(-(((np.abs(hp[:, 0]) - 0.62) / 0.26) ** 2 + ((hp[:, 2] + 0.52) / 0.2) ** 2))[:, None] * face
        head_col = head_col * (1 - 0.45 * cheek) + lin3(CHEEK) * 0.45 * cheek
        belly = smoothstep(0.1, 0.8, -ap[:, 2] / ABDOMEN_R[2])[:, None]
        abd_col = lin3(AMBER) * (1 - belly) + lin3(BELLY) * belly
        col = (W[:, 0:1] * lin3(TAWNY) + W[:, 1:2] * head_col + W[:, 2:3] * abd_col
               + (W[:, 3:4] + W[:, 4:5]) * lin3(DARK))
        t = ap[:, 1] / ABDOMEN_R[1]
        band = np.max([np.minimum(t - a, b - t) for a, b in BANDS], 0) * ABDOMEN_R[1]
        band = np.where(W[:, 2] > 0.5, band, -1.0)
        mouth = np.full(len(hp), 1e3, np.float32)
        for c, r in zip(self.mouth_pts, self.mouth_r):
            mouth = np.minimum(mouth, kit.sd_sphere(hp, c, r))
        fuzz = (W[:, 0] + W[:, 4]
                + W[:, 1] * smoothstep(-0.30, 0.12, hp[:, 1]) * 0.9
                + W[:, 2] * 0.75 * smoothstep(1.02, 0.8, t))
        return dict(col=col, band=band, mouth=mouth, fuzz=fuzz, w=W, hp=hp, ap=ap)

    def colour_at(self, sh):
        """The skin colour the shader will show, from shade() output (used for hair roots)."""
        k = smoothstep(-0.02, 0.02, sh["band"])[:, None]
        return sh["col"] * (1 - k) + lin3(DARK) * k

    def mesh(self, cell):
        lo = np.array([-1.35, -2.45, -1.75])
        hi = np.array([1.35, 4.1, 1.6])
        geo = kit.surface_nets(self.field, lo, hi, cell)
        sh = self.shade(geo.verts)
        geo.attrs = {"col": np.concatenate([sh["col"], np.ones((len(geo.verts), 1))], 1).astype(np.float32),
                     "band": sh["band"].astype(np.float32), "mouth": sh["mouth"].astype(np.float32)}
        return geo, sh


def mat_skin(name="clover.skin"):
    """Body skin: colour from the 'col' attribute, crisp abdomen bands from the 'band' distance, the dark inside of
    the mouth from 'mouth', warm subsurface so thin parts glow."""
    m, N = kit.material(name)
    wobble = N.math("MULTIPLY", N.math("SUBTRACT", N.noise(9.0, 2.0), 0.5), 0.035)
    band = N.smooth(N.math("ADD", N.attr("band"), wobble), -0.022, 0.022)
    col = N.mix(band, N.attr("col", "Color"), lin(DARK))
    col = N.mix(N.smooth(N.attr("mouth"), 0.016, 0.002), col, lin(MOUTH))
    p = N.principled(**{"Base Color": col, "Roughness": 0.42, "Specular IOR Level": 0.35, "Sheen Weight": 0.25,
                        "Sheen Roughness": 0.4, "Coat Weight": 0.08, "Coat Roughness": 0.25,
                        "Subsurface Weight": 0.85, "Subsurface Radius": (1.0, 0.42, 0.16), "Subsurface Scale": 0.16})
    N.set(p, "Normal", N.bump(N.noise(55.0, 2.0), 0.05, 0.01))
    N.output(p)
    return m


# ------------------------------------------------------------------------------------------------- face parts


def cap(pole, h, radii, rings=14, segments=40):
    """The part of an ellipsoid (unit-sphere coordinates scaled by radii) with q . pole >= h, as an open sheet."""
    pole = unit(pole)
    B = kit.basis_from(pole)
    amax = math.acos(max(-1.0, min(1.0, h)))
    a = np.linspace(0, amax, rings + 1)[1:]
    b = np.arange(segments) * 2 * np.pi / segments
    q = (np.cos(a)[:, None, None] * B[:, 2] + np.sin(a)[:, None, None]
         * (np.cos(b)[None, :, None] * B[:, 0] + np.sin(b)[None, :, None] * B[:, 1]))
    verts = np.concatenate([pole[None, :], q.reshape(-1, 3)]) * np.asarray(radii)
    i = 1 + np.arange(rings - 1)[:, None] * segments + np.arange(segments)[None, :]
    j = 1 + np.arange(rings - 1)[:, None] * segments + (np.arange(segments)[None, :] + 1) % segments
    quads = np.stack([i, i + segments, j + segments, j], -1).reshape(-1, 4)
    s = np.arange(segments)
    tris = np.stack([np.zeros(segments, int), 1 + s, 1 + (s + 1) % segments], -1)
    edge = verts[1 + (rings - 1) * segments:]
    return Geo(verts, quads, tris), edge


def build_eye(name, body, side, coll, root, mats, expr):
    """Eye (deep dark with a warm glow), clear cornea, upper and lower lids with a dark lash line. The cornea
    object's origin is the eye centre, so a camera can focus on it and an eye light can be linked to it."""
    M = body.H @ body.eyes[side]
    sx = 1.0 if side == "L" else -1.0
    r = np.array(EYE_R)
    cornea = kit.uv_sphere(r, 48, 24).to_object(f"{name}.cornea.{side}", coll, root, mats["cornea"], matrix=M)
    kit.uv_sphere(r * np.array([0.965, 0.965, 0.60]), 48, 24).to_object(f"{name}.eye.{side}", coll, root,
                                                                         mats["eye"], matrix=M)
    lids = []
    lash = []
    tilt = math.radians(expr["brow_tilt"]) * sx
    up = np.array([math.sin(tilt), math.cos(tilt), 0.12])
    h = -0.95 + 1.9 * expr["eye_open"]
    if expr["eye_open"] < 0.97:
        g, edge = cap(up, h, r * 1.05)
        lids.append(g)
        lash.append(kit.tube(np.concatenate([edge, edge[:1]]), 0.013, 6, round_start=False, round_end=False))
    if expr["lower_lid"] > 0.01:
        g, edge = cap(np.array([0.0, -1.0, 0.1]), 0.98 - 0.55 * expr["lower_lid"], r * 1.05)
        lids.append(g)
    if lids:
        ob = Geo.merge(lids).to_object(f"{name}.lid.{side}", coll, root, mats["lid"], matrix=M)
        sol = ob.modifiers.new("thick", "SOLIDIFY")
        sol.thickness, sol.offset = 0.03, 1.0
    if lash:
        Geo.merge(lash).to_object(f"{name}.lash.{side}", coll, root, mats["dark"], matrix=M)
    return cornea


def antenna_path(body, side, perk=0.0):
    """Head-local polyline: a straight base up and forward, an elbow, a longer segment forward and out; the LEFT
    one ends in a little loop."""
    sx = 1.0 if side == "L" else -1.0
    base = body.antenna_base[side] * 0.96
    d1 = unit(rot("x", -perk) @ np.array([0.10 * sx, -0.42, 0.90]))
    d2 = unit(rot("x", -perk) @ np.array([0.52 * sx, -0.62, 0.42]))
    elbow = base + 0.7 * d1
    f = 0.13
    pts = [base, base + 0.35 * d1, elbow - f * d1, elbow + f * 0.4 * (d2 - d1), elbow + f * d2]
    pts += [elbow + 0.9 * ti * d2 + np.array([0, 0, 0.06]) * ti ** 2 for ti in np.linspace(0.25, 1.0, 5)]   # a slight lift
    path = kit.polyline(np.array(pts), 40)
    if side == "L":
        # the curl: a loop of radius 0.14 in the vertical plane of the last segment, rolling up and back
        end, tan = path[-1], unit(path[-1] - path[-2])
        upv = unit(np.array([0, 0, 1.0]) - tan * tan[2])
        R = 0.14
        c = end + R * upv
        a = np.linspace(0, math.radians(405), 30)[1:]
        shrink = 1.0 - 0.18 * a / a[-1]
        side_drift = np.cross(tan, upv) * 0.035 * sx
        loop = [c + shrink_i * R * (math.sin(ai) * tan - math.cos(ai) * upv) + side_drift * (ai / a[-1])
                for ai, shrink_i in zip(a, shrink)]
        path = np.concatenate([path, np.array(loop)])
    return path


def build_antennae(name, body, coll, root, mats, perk):
    geos = []
    for side in ("L", "R"):
        path = antenna_path(body, side, perk)
        n = len(path)
        u = np.linspace(0, 1, n)
        r = 0.056 - 0.026 * u ** 0.8
        g = kit.tube(path, r, 10)
        tip = kit.uv_sphere(0.046, 12, 8).transformed(frame(path[-1]))
        geos += [g, tip.with_attr("along", 1.0)]
    return Geo.merge(geos).to_object(f"{name}.antennae", coll, root, mats["dark"], matrix=body.H)


def build_ocelli(name, body, coll, root, mats):
    geos = []
    for x, ang in ((0.0, 41.0), (0.12, 31.0), (-0.12, 31.0)):
        z = HEAD_R[2] * math.cos(math.radians(ang)) * math.sqrt(1 - (x / HEAD_R[0]) ** 2)
        p = body.on_head(x, z)
        geos.append(kit.uv_sphere(0.058, 16, 10).transformed(frame(p + body.head_normal(p) * 0.012)))
    return Geo.merge(geos).to_object(f"{name}.ocelli", coll, root, mats["bead"], matrix=body.H)


# ------------------------------------------------------------------------------------------------- legs


LEG_POSES = {
    # (azimuth toward the front, depression below level) for femur, tibia, foot; first dangling, then tucked
    "front": (((62, 48), (84, 34), (86, 76)), ((68, 66), (80, -28), (84, 42))),
    "mid": (((8, 40), (2, 82), (-22, 64)), ((0, 62), (-34, 12), (-62, 32))),
    "hind": (((-38, 30), (-72, 84), (-84, 30)), ((-52, 52), (-76, 22), (-86, 14))),
}
LEG_HIPS = {"front": 0.5, "mid": 0.0, "hind": -0.5}
LEG_LEN = (0.70, 0.70, 0.44)       # femur, tibia, foot: a little shorter than the sheet's 0.9 / 0.9 / 0.6, less spidery


def leg_points(which, side, tuck):
    """Hip, knee, ankle, toe in root space and the unit vectors of the three segments."""
    sx = 1.0 if side == "L" else -1.0
    a, b = LEG_POSES[which]
    ang = [(a[i][0] + (b[i][0] - a[i][0]) * tuck, a[i][1] + (b[i][1] - a[i][1]) * tuck) for i in range(3)]

    def d(az, dep):
        az, dep = math.radians(az), math.radians(dep)
        return np.array([sx * math.cos(dep) * math.cos(az), -math.cos(dep) * math.sin(az), -math.sin(dep)])

    dirs = [d(*x) for x in ang]
    hip = P(LEG_HIPS[which], -0.70, sx * 0.40)
    knee = hip + LEG_LEN[0] * dirs[0]
    ankle = knee + LEG_LEN[1] * dirs[1]
    toe = ankle + LEG_LEN[2] * dirs[2]
    return (hip, knee, ankle, toe), dirs


def build_legs(name, coll, root, mats, tuck, pellets, rng, fuzz_density, fuzz_width):
    geos, pollen = [], []
    for which in ("front", "mid", "hind"):
        for side in ("L", "R"):
            (hip, knee, ankle, toe), (d1, d2, d3) = leg_points(which, side, tuck)
            f = 0.09
            lf, lt, lo = LEG_LEN
            perp = lambda a, b: unit(b - a * np.dot(a, b)) if np.linalg.norm(b - a * np.dot(a, b)) > 1e-3 else np.zeros(3)
            bow1, bow2, bow3 = -perp(d1, d2) * 0.06, perp(d2, d1 - d3) * 0.05, -perp(d3, d2) * 0.04   # soft bows, not rulers
            ctrl = np.array([hip - 0.15 * d1, hip + 0.4 * lf * d1 + bow1, knee - f * d1, knee + f * d2,
                             knee + 0.5 * lt * d2 + bow2, ankle - f * d2, ankle + f * d3, ankle + 0.55 * lo * d3 + bow3,
                             toe])
            path = kit.polyline(ctrl, 56)
            seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
            s = np.concatenate([[0], np.cumsum(seg)])
            s = np.interp(s / s[-1] * (0.15 + lf + lt + lo) - 0.15, [-0.15, 0, lf, lf + lt, lf + lt + lo],
                          [-0.15, 0, 0.9, 1.8, 2.4])                                 # femur 0-0.9, tibia 0.9-1.8, foot 1.8-2.4
            wide = np.interp(s, [-0.2, 0.0, 0.45, 0.9, 1.35, 1.8, 2.1, 2.4], [0.125, 0.125, 0.135, 0.095, 0.102, 0.076, 0.068, 0.05])
            thick = wide.copy()
            if which == "hind":                                                     # the pollen basket: a flat, wide tibia
                k = smoothstep(0.95, 1.25, s) * smoothstep(1.86, 1.62, s)
                wide = wide + 0.10 * k
                thick = thick - 0.012 * k
            plane_n = np.cross(d1, d2)
            ref = np.cross(plane_n, d1) if np.linalg.norm(plane_n) > 1e-3 else np.array([0, 0, 1.0])
            geos.append(kit.tube(path, np.stack([wide, thick], 1), 12, ref=ref))
            if which == "hind" and pellets:
                out = unit(plane_n) * (1.0 if np.dot(plane_n, [1.0 if side == "L" else -1.0, 0, 0]) > 0 else -1.0)
                c = knee + 0.56 * LEG_LEN[1] * d2 + out * 0.13
                R = np.stack([np.cross(d2, out), d2, out], 1)
                pollen.append(kit.uv_sphere((0.19, 0.27, 0.15), 24, 14).transformed(frame(c, R)))
    legs = Geo.merge(geos)
    legs.to_object(f"{name}.legs", coll, root, mats["dark"])
    n = int(legs.area() * fuzz_density)
    pts, nrm, interp = kit.sample_surface(legs, n, rng)
    keep = interp(legs.verts)[:, 2] < -0.8                                          # below the body fuzz only
    pts, nrm = pts[keep], nrm[keep]
    n = len(pts)
    col = np.tile(lin3(DARK), (n, 1)) * rng.uniform(0.8, 1.2, (n, 1))
    tip = col * 0.8 + lin3(TAWNY) * 0.2
    down = np.array([0.0, 0.0, -1.0])
    kit.hair_object(f"{name}.legfuzz", pts - nrm * 0.004, kit.unit(nrm + 0.9 * (down - nrm * (nrm @ down)[:, None])),
                    rng.uniform(0.025, 0.05, n), rng, coll, root, mats["fuzz"], points=4, root_radius=0.006 * fuzz_width,
                    tip_radius=0.002 * fuzz_width, jitter=0.3,
                    curve_attrs={"root_col": np.concatenate([col, np.ones((n, 1))], 1),
                                 "tip_col": np.concatenate([tip, np.ones((n, 1))], 1)})
    if pollen:
        Geo.merge(pollen).to_object(f"{name}.pellets", coll, root, mats["pellet"])


# ------------------------------------------------------------------------------------------------- wings


WING_VEINS = {
    # (span u, chord v) control points; v = 0 leading edge .. 1 trailing edge
    "fore": [
        ([(0.0, 0.08), (0.3, 0.05), (0.62, 0.05), (0.9, 0.12)], 0.020),
        ([(0.0, 0.3), (0.28, 0.24), (0.56, 0.23), (0.78, 0.3), (0.95, 0.42)], 0.012),
        ([(0.0, 0.5), (0.22, 0.47), (0.42, 0.52), (0.62, 0.6), (0.82, 0.62), (0.93, 0.7)], 0.011),
        ([(0.0, 0.7), (0.2, 0.76), (0.38, 0.84), (0.55, 0.9)], 0.011),
        ([(0.22, 0.25), (0.22, 0.47)], 0.008),
        ([(0.42, 0.235), (0.42, 0.52)], 0.008),
        ([(0.56, 0.23), (0.62, 0.6)], 0.008),
        ([(0.78, 0.3), (0.82, 0.62)], 0.008),
        ([(0.42, 0.52), (0.38, 0.84)], 0.008),
        ([(0.62, 0.6), (0.66, 0.93)], 0.008),
        ([(0.82, 0.62), (0.84, 0.86)], 0.007),
    ],
    "hind": [
        ([(0.0, 0.1), (0.35, 0.06), (0.7, 0.07), (0.92, 0.16)], 0.016),
        ([(0.0, 0.4), (0.3, 0.36), (0.6, 0.4), (0.9, 0.5)], 0.010),
        ([(0.0, 0.66), (0.25, 0.72), (0.5, 0.84)], 0.010),
        ([(0.3, 0.36), (0.25, 0.72)], 0.007),
        ([(0.6, 0.4), (0.62, 0.9)], 0.007),
    ],
}


def wing_surface(length, chord):
    def fn(u, v):
        u = np.asarray(u, np.float64)
        w = (1.0 - np.abs(2.0 * u ** 1.38 - 1.0) ** 2.3) ** 0.5
        w = np.maximum(w, 0.0) * (0.25 + 0.75 * smoothstep(0.0, 0.25, u)) + 0.045 * (1 - u) ** 2
        lead = chord * w * (0.34 - v) - 0.10 * chord * u ** 2
        z = 0.05 * chord * w * np.sin(np.pi * v) + 0.035 * length * u ** 2
        return np.stack([length * u, -lead, z], -1)
    return fn


def build_wing(name, kind, side, coll, root, mats, raise_deg, sweep_deg, twist_deg=-8.0):
    length, chord = (2.4, 0.9) if kind == "fore" else (1.6, 0.62)
    fn = wing_surface(length, chord)
    sheet = kit.grid(44, 12, fn)
    veins = []
    for ctrl, r in WING_VEINS[kind]:
        uv = kit.polyline(np.array(ctrl, float), 28)
        path = fn(uv[:, 0], uv[:, 1])
        veins.append(kit.tube(path, 0.8 * r * (1.0 - 0.45 * np.linspace(0, 1, len(path))), 6))
    rim = np.concatenate([np.stack([np.linspace(0, 1, 40), np.zeros(40)], 1),
                          np.stack([np.linspace(1, 0, 40), np.ones(40)], 1)])
    veins.append(kit.tube(fn(rim[:, 0], rim[:, 1]), 0.0055, 6))
    veins = Geo.merge(veins)
    hinge = P(0.34, 0.74, 0.34) if kind == "fore" else P(0.02, 0.72, 0.38)
    R = rot("y", -raise_deg) @ rot("z", sweep_deg) @ rot("x", twist_deg)
    M = frame(hinge, R)
    if side == "R":
        mirror = np.diag([-1.0, 1.0, 1.0])
        sheet = Geo(sheet.verts @ mirror, sheet.quads[:, ::-1], attrs=sheet.attrs)
        veins = Geo(veins.verts @ mirror, veins.quads[:, ::-1], veins.tris[:, ::-1])
        M = frame(hinge * np.array([-1, 1, 1]), mirror @ R @ mirror)
    ob = sheet.to_object(f"{name}.wing.{kind}.{side}", coll, root, mats["wing"], matrix=M)
    veins.to_object(f"{name}.veins.{kind}.{side}", coll, ob, mats["vein"])
    return ob


# ------------------------------------------------------------------------------------------------- fuzz and pollen


def build_fuzz(name, body, geo, sh, coll, root, mats, rng, density, width):
    n = int(geo.area(sh["fuzz"]) * density)
    pts, nrm, interp = kit.sample_surface(geo, n, rng, weight=sh["fuzz"])
    s2 = body.shade(pts)
    w = s2["w"]
    thorax, head, abd = w[:, 0] + w[:, 4], w[:, 1], w[:, 2]
    length = (0.21 * thorax + 0.15 * head + 0.085 * abd) * rng.uniform(0.7, 1.25, n)
    length *= 0.3 + 0.7 * smoothstep(0.0, 0.75, s2["fuzz"])                         # shorter where the fuzz thins out
    back = np.array([0.0, 1.0, -0.15])
    comb = back - nrm * (nrm @ back)[:, None]
    lay = (0.3 * thorax + 0.85 * head + 0.9 * abd)[:, None]
    dirs = unit(nrm + lay * comb)
    root_r = width * (0.0085 * thorax + 0.0075 * head + 0.0065 * abd)
    col = body.colour_at(s2)
    col = col + (thorax[:, None] * (lin3(THORAX_FUZZ) - lin3(TAWNY)))
    col = col * rng.uniform(0.82, 1.12, (n, 1))
    lum = col @ np.array([0.2126, 0.7152, 0.0722])
    lift = ((0.12 + 0.26 * smoothstep(0.03, 0.25, lum)) * (1.0 - 0.45 * thorax))[:, None]   # dark bands keep dark tips
    tip = col * (1 - lift) + lin3(FUZZ_TIP) * lift
    ob = kit.hair_object(f"{name}.fuzz", pts - nrm * 0.01, dirs, length, rng, coll, root, mats["fuzz"],
                         points=5, root_radius=root_r, tip_radius=root_r * 0.28, bend=comb * 0.35, jitter=0.28,
                         curve_attrs={"root_col": np.concatenate([col, np.ones((n, 1))], 1),
                                      "tip_col": np.concatenate([tip, np.ones((n, 1))], 1)})
    return ob, (pts, nrm, length, s2)


def build_pollen_dust(name, fuzz_data, coll, root, mats, rng, amount, size=1.0):
    pts, nrm, length, s2 = fuzz_data
    n = int(320 * amount)
    if n <= 0:
        return None
    w = s2["w"]
    # mostly on the thorax and the back of the head, a little on the front of the abdomen
    weight = (w[:, 0] + w[:, 4] + 0.8 * w[:, 1] + 0.35 * w[:, 2] * smoothstep(0.4, -0.6, s2["ap"][:, 1] / ABDOMEN_R[1]))
    pick = rng.choice(len(pts), size=n, replace=False, p=weight / weight.sum())
    geos = []
    for i in pick:
        r = rng.uniform(0.018, 0.036) * size
        c = pts[i] + nrm[i] * length[i] * rng.uniform(0.55, 1.0)
        geos.append(kit.uv_sphere(r * rng.uniform(0.85, 1.15, 3), 8, 5).transformed(frame(c)))
    return Geo.merge(geos).to_object(f"{name}.pollen", coll, root, mats["dust"])


# ------------------------------------------------------------------------------------------------- assembly


def materials(name):
    return {
        "skin": mat_skin(f"{name}.skin"),
        "eye": kit.mat_eye(f"{name}.eye", EYE, EYE_GLOW, radii=np.array(EYE_R) * (0.965, 0.965, 0.6)),
        "cornea": kit.mat_cornea(f"{name}.cornea"),
        "lid": kit.mat_soft(f"{name}.lid", FACE, rough=0.42, sss=0.3, sss_scale=0.05, spec=0.35),
        "dark": kit.mat_soft(f"{name}.dark", DARK, rough=0.38, sss=0.12, sss_radius=(1.0, 0.6, 0.35), sss_scale=0.03,
                             sheen=0.6, spec=0.45, coat=0.15),
        "bead": kit.mat_soft(f"{name}.bead", EYE, rough=0.12, coat=1.0, spec=0.6),
        "wing": kit.mat_wing(f"{name}.wing"),
        "vein": kit.mat_soft(f"{name}.vein", "#2e2015", rough=0.4, spec=0.4),
        "fuzz": kit.mat_fuzz(f"{name}.fuzz"),
        "dust": kit.mat_soft(f"{name}.dust", POLLEN_DUST, rough=0.7, sss=0.6, sss_scale=0.03, spec=0.2),
        "pellet": kit.mat_soft(f"{name}.pellet", POLLEN_PELLET, rough=0.75, sss=0.7, sss_scale=0.06, spec=0.2,
                               bump_scale=26.0, bump_strength=0.6),
    }


def make_clover(collection, pose=None, expression=None, pollen=0.0, pellets=None, location=(0, 0, 0), scale=1.0,
                seed=7, name="Clover", cell=0.02, fuzz_density=7000.0, fuzz_width=1.0, pollen_size=1.0):
    """Build Clover in `collection` and return her root object (an empty at the thorax centre).

    pose / expression override DEFAULT_POSE / DEFAULT_EXPRESSION. pollen in 0..1 dusts her fuzz with yellow grains;
    pellets (default: pollen > 0) packs an orange pellet on each hind leg. Everything random comes from `seed`.
    cell is the skin's meshing step; fuzz_density is hairs per square unit and fuzz_width scales their thickness
    (a small Clover in a wide shot wants fewer, thicker hairs); pollen_size scales the dust grains.
    Objects of note, by name: '<name>.cornea.L' / '.R' (origins at the eye centres; focus and eye light targets),
    and the collection '<name>.eyes' holding both corneas for light linking.
    """
    pose = {**DEFAULT_POSE, **(pose or {})}
    expr = {**DEFAULT_EXPRESSION, **(expression or {})}
    pellets = pollen > 0 if pellets is None else pellets
    rng = np.random.default_rng(seed)
    mats = materials(name)

    R = rot("z", pose["yaw"]) @ rot("x", -pose["pitch"]) @ rot("y", pose["roll"])
    root = kit.empty(name, collection, matrix=frame(location, R * scale))
    body = Body(pose, expr)
    geo, sh = body.mesh(cell)
    # No Subdivision Surface modifier here: on this 125 k-vertex skin it cost 2.4 to 5 GB of peak memory at render
    # time. The vertices already sit on the true surface (surface nets + Newton steps), so smooth shading is enough.
    geo.to_object(f"{name}.body", collection, root, mats["skin"])

    corneas = [build_eye(name, body, s, collection, root, mats, expr) for s in ("L", "R")]
    kit.receivers_collection(f"{name}.eyes", corneas)
    build_antennae(name, body, collection, root, mats, pose["antenna_perk"])
    build_ocelli(name, body, collection, root, mats)
    build_legs(name, collection, root, mats, pose["leg_tuck"], pellets, np.random.default_rng([seed, 2]),
               fuzz_density * 0.35, fuzz_width)
    for side in ("L", "R"):
        fore = (pose["wing_raise"], pose["wing_sweep"], pose["wing_twist"])
        hind = (pose["wing_raise"] * 0.55, pose["wing_sweep"] + 28.0, pose["wing_twist"] * 0.7)
        build_wing(name, "fore", side, collection, root, mats, *pose["wings"].get(f"fore.{side}", fore))
        build_wing(name, "hind", side, collection, root, mats, *pose["wings"].get(f"hind.{side}", hind))
    _, fuzz_data = build_fuzz(name, body, geo, sh, collection, root, mats, rng, fuzz_density, fuzz_width)
    build_pollen_dust(name, fuzz_data, collection, root, mats, rng, pollen, pollen_size)
    return root


def eye_objects(root):
    """Her two cornea objects, left then right."""
    return [bpy.data.objects[f"{root.name}.cornea.{s}"] for s in ("L", "R")]


def eyes_collection(root):
    """The collection holding both corneas: the receiver collection for an eye light."""
    return bpy.data.collections[f"{root.name}.eyes"]
