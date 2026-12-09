"""The old apple tree at the edge of the garden, at true scale (one unit = 2 mm; the default tree is 4 m tall).

    tree = apple_tree.make_tree(season="spring", detail="near")

What is built, all from one seed:
  the trunk     a leaning, fluted, burled column whose surface is one height field over (angle, height): root
                flare, burls, plated bark with real fissures in five sizes, and the hollow (an old limb scar with a
                swollen collar) holding the small round hive entrance with its worn lip. The mesh is graded: dense
                round the entrance, coarse elsewhere, and each size of bark detail fades out where the mesh is too
                coarse to carry it, so one function serves a bee-scale close-up and a whole tree far off.
  the limbs     scaffold limbs, branches and twigs grown inside a crown envelope, with ridged bark on the thick ones.
  the canopy    instanced sprays on the twigs by season: blossom (spring), blossom thinning among new leaves with
                petals in the air and on the grass (late_spring), leaves (summer), yellowing leaves and red apples,
                with leaves and a few windfalls on the grass (autumn).

The trunk's level of detail (`detail`): "far" for a whole tree in a wide shot, "near" for a trunk a few metres off,
"bee" for the entrance filling the frame; or a tuple (fine step, radius of the fine patch, coarse step) in units. It
sets only the trunk's mesh. The crown's
sprays are always the light kind (coarse petals, a few stamens): for a shot among the blossom, make_branch builds one
branch with full-detail sprays and hands back where each open blossom is.

Objects a shot may need, by name (all children of the root empty '<name>'):
  '<name>.trunk'      the trunk mesh
  '<name>.entrance'   an empty at the centre of the entrance, level with its lip: +Z points out of the tree, +Y up the
                      trunk, +X round it (to the right when facing the tree). Focus target; guards stand round it.
  '<name>.glow'       the warm lamp inside the hollow (only when glow > 0)
  '<name>.wood'       a collection of the trunk, limbs and twigs, for light linking (light.lift: a trunk under its
                      own crown sits in shade)
  '<name>.canopy.*', '<name>.apples.*', '<name>.petals.*'   the instanced sprays, apples and loose petals
The returned Tree also has on_bark(a, b): the world point and outward normal on the bark `a` units to the right of
the entrance and `b` units above it, for standing a bee on the trunk.
"""
import math
from types import SimpleNamespace

import bpy
import numpy as np

from .. import core as kit
from ..core import Geo, frame, lin, lin3, rot, smoothstep, unit
from . import flora
from .flora import blend, paint

SEASONS = {
    "spring": dict(blossom=1.0, leaf=0.3, young=1.0, turn=0.0, apples=0.0, petal_fall=0.0),
    "late_spring": dict(blossom=0.5, leaf=0.75, young=0.7, turn=0.0, apples=0.0, petal_fall=0.5),
    "summer": dict(blossom=0.0, leaf=1.0, young=0.0, turn=0.0, apples=0.0, petal_fall=0.0),
    "autumn": dict(blossom=0.0, leaf=0.8, young=0.0, turn=0.6, apples=1.0, petal_fall=0.0, leaf_fall=0.6, windfalls=12),
}
# fine step near the entrance, radius of the fine patch, coarse step elsewhere (units)
DETAIL = {"far": (None, 0.0, 5.0), "near": (0.7, 70.0, 5.0), "bee": (0.2, 40.0, 5.0)}
# bark plates: (width round the trunk, height along it, depth of the fissures between them), coarse to fine
BARK = ((30.0, 100.0, 6.0), (11.0, 36.0, 2.3), (4.0, 12.0, 0.85), (1.45, 4.4, 0.3), (0.5, 1.3, 0.1))


# ------------------------------------------------------------------------------------------------- bark


def bark_relief(s, t, period, seed, ds, dt, octaves=BARK):
    """Plated bark as a height (0 on the plates, negative in the fissures). s runs round the trunk (period `period`),
    t along it; ds, dt are the mesh steps there, and each size of plate is left out where the mesh cannot carry it.
    Returns (height, groove 0..1, plate id 0..1)."""
    s, t = np.asarray(s, np.float64), np.asarray(t, np.float64)
    ds, dt = np.broadcast_to(ds, s.shape), np.broadcast_to(dt, s.shape)
    h, groove, plate = np.zeros(s.shape), np.zeros(s.shape), np.full(s.shape, 0.5)
    for k, (cw, ch, depth) in enumerate(octaves):
        w = smoothstep(1.3, 2.6, cw / ds) * smoothstep(1.3, 2.6, ch / dt)
        m = w > 0
        if not m.any():
            continue
        n = max(3, round(period / cw))
        nw = max(1, round(n / 2.7))
        sm, tm = s[m], t[m]
        warp = flora.value_noise(sm / period * nw, tm / (ch * 1.9), seed + 10 * k + 5, nw) - 0.5
        warp2 = flora.value_noise(sm / period * nw, tm / (ch * 1.9), seed + 10 * k + 6, nw) - 0.5
        f1, f2, cid, ox, oy = flora.worley(sm / period * n + 0.9 * warp, tm / ch + 0.5 * warp2, seed + 10 * k, n)
        ridge = smoothstep(0.0, 0.42, f2 - f1)
        hk = depth * (ridge - 1.0) + depth * (0.30 * (cid - 0.5) + 0.22 * np.clip(-oy, -0.6, 0.6)) * ridge
        h[m] += w[m] * hk
        groove[m] = np.maximum(groove[m], w[m] * (1 - ridge) * (1.0 if k < 3 else 0.5))
        if k == 0:
            plate[m] = cid
    return h, groove, plate


class Trunk:
    """The trunk's surface as a function: a point for every (angle round the trunk, height). Local space: base at
    the origin, +Z up; cross-sections are horizontal."""

    def __init__(self, rng, radius=120.0, height=650.0, entrance_height=430.0, entrance_azimuth=-60.0,
                 entrance_radius=9.0, hollow=(15.5, 19.5), lean=(-0.07, 0.03)):
        self.R0, self.H = float(radius), float(height)
        self.cap = radius * 0.8
        self.Rref = radius * 1.1
        self.period = 2 * math.pi * self.Rref
        self.lean = np.asarray(lean, np.float64)
        self.wob = rng.uniform(0, 2 * math.pi, 4)
        self.flute = rng.uniform(0, 2 * math.pi, 3)
        self.twist = rng.uniform(0.0007, 0.0011) * (1 if rng.random() < 0.5 else -1)
        self.seed = int(rng.integers(1, 2 ** 30))
        self.te, self.the = float(entrance_height), math.radians(entrance_azimuth)
        self.re, self.hollow = float(entrance_radius), hollow
        self.rim = rng.uniform(0, 2 * math.pi, 3)
        self.cracks = rng.uniform(0, 2 * math.pi, 6)
        self.burls = []
        while len(self.burls) < 8:
            th, t = rng.uniform(0, 2 * math.pi), rng.uniform(0.1, 0.92) * height
            hgt, sig = rng.uniform(8, 22) * radius / 120.0, rng.uniform(26, 52) * radius / 120.0
            a = (th - self.the + math.pi) % (2 * math.pi) - math.pi
            if abs(a) * radius < hollow[0] + 2.2 * sig and abs(t - self.te) < hollow[1] + 2.2 * sig:
                continue
            self.burls.append((th, t, hgt, sig))

    def centre(self, t):
        t = np.asarray(t, np.float64)
        a = self.R0 * 0.10
        return (self.lean[0] * t + a * np.sin(t / 230.0 + self.wob[0]) + 0.4 * a * np.sin(t / 97.0 + self.wob[1]),
                self.lean[1] * t + a * np.sin(t / 270.0 + self.wob[2]) + 0.4 * a * np.sin(t / 83.0 + self.wob[3]))

    def base_radius(self, t):
        t = np.asarray(t, np.float64)
        r = self.R0 * (1 + 0.85 * np.exp(-np.maximum(t, 0) / 85.0) + 0.10 * smoothstep(self.H - 220, self.H, t))
        top = np.clip((t - self.H) / self.cap, 0, 1)
        return r * np.sqrt(np.maximum(1 - top ** 2, 0.0)) + 0.5

    def local(self, th, t):
        """Offsets from the entrance along the surface: a round the trunk (to the right, facing it), b up."""
        a = ((th - self.the + math.pi) % (2 * math.pi) - math.pi) * float(self.base_radius(self.te))
        return a, t - self.te

    def surface(self, th, t, ds=0.1, dt=0.1, shade=False):
        """Radius at (angle, height) for mesh steps (ds, dt); with shade=True also colour, roughness and pit depth."""
        th, t = np.asarray(th, np.float64), np.asarray(t, np.float64)
        R = self.base_radius(t)
        tw = th - self.twist * t
        A = 0.22 * np.exp(-np.maximum(t, 0) / 140.0) + 0.035
        r = R * (1 + A * (0.6 * np.cos(5 * tw + self.flute[0]) + 0.3 * np.cos(3 * tw + self.flute[1])
                          + 0.25 * np.cos(8 * tw + self.flute[2])))
        for bth, bt, hgt, sig in self.burls:
            da = ((th - bth + math.pi) % (2 * math.pi) - math.pi) * self.R0
            r = r + hgt * np.exp(-(da ** 2 + (t - bt) ** 2) / (2 * sig ** 2))
        # the hollow: a swollen collar round a smooth recessed face, and in it the round entrance with its lip
        a, b = self.local(th, t)
        rho = np.sqrt((a / self.hollow[0]) ** 2 + (b / self.hollow[1]) ** 2)
        phi = np.arctan2(b, a)
        d = np.hypot(a, b) / (1 + 0.05 * np.sin(3 * phi + self.rim[0]) + 0.03 * np.sin(5 * phi + self.rim[1]))
        re = self.re
        collar = np.exp(-((rho - 1.0) / 0.28) ** 2) * (1 + 0.2 * np.sin(4 * phi + self.rim[2]))
        face = smoothstep(0.95, 0.45, rho)
        lip = np.exp(-((d - 1.38 * re) / (0.42 * re)) ** 2) * (1 + 0.6 * np.clip(-b / np.maximum(d, 1e-6), 0, 1))
        pit = smoothstep(1.08 * re, 0.70 * re, d)
        keep = smoothstep(0.78, 1.3, rho)                                          # bark stops at the collar
        s = tw * self.Rref
        relief, groove, plate = bark_relief(s, t, self.period, self.seed, ds, dt)
        grain = 0.0
        fine = np.broadcast_to(smoothstep(1.2, 0.5, np.maximum(ds, dt)), th.shape)
        if fine.max() > 0:
            # weathered wood inside the collar, only where the mesh can carry it: faint rings, fine grain, and a few
            # drying cracks running out from the hole
            crack = np.zeros(th.shape)
            for ck in self.cracks:
                dphi = (phi - ck + math.pi) % (2 * math.pi) - math.pi
                crack = np.maximum(crack, np.exp(-(dphi * np.maximum(d, 1.0) / 0.22) ** 2))
            crack = crack * smoothstep(1.5 * re, 1.9 * re, d) * smoothstep(0.98, 0.8, rho)
            grain = fine * face * (0.10 * np.sin(rho * 26.0 + 2.0 * flora.value_noise(a / 6.0, b / 6.0, self.seed + 91))
                                   + 0.12 * (flora.value_noise(a / 0.9, b / 3.4, self.seed + 92) - 0.5) - 0.7 * crack)
        r = (r + 0.4 * re * np.exp(-(rho / 1.8) ** 2) + 0.75 * re * collar - 0.55 * re * face
             + relief * (0.1 + 0.9 * keep) * (1 - pit) + grain * (1 - pit) + 0.30 * re * lip * (1 - pit) - 5.0 * re * pit)
        if not shade:
            return r
        tone = flora.value_noise(s / 61.0, t / 143.0, self.seed + 40)
        col = blend(blend("#8a7a68", "#b0a595", plate), "#94765a", tone * 0.6)
        col = blend(col, "#20170f", np.clip(groove, 0, 1) ** 0.8 * keep)
        lich = smoothstep(0.6, 0.76, flora.fbm(s / 37.0, t / 49.0, self.seed + 41, 3)) * (1 - groove) * keep
        col = blend(col, "#b3b8a0", lich * 0.7 * smoothstep(40.0, 260.0, t))
        speck = smoothstep(0.80, 0.9, flora.value_noise(s / 3.1, t / 3.7, self.seed + 42)) * lich
        col = blend(col, "#cfae3f", speck * 0.8)
        moss = smoothstep(0.42, 0.66, flora.fbm(s / 44.0, t / 38.0, self.seed + 43, 3)) * smoothstep(300.0, 20.0, t)
        col = blend(col, "#55702a", moss * 0.85 * keep)
        ring = 0.5 + 0.5 * np.sin(rho * 26.0)
        col = blend(col, blend("#8a745c", "#b59c7b", ring), face)
        col = blend(col, "#6e5c4c", np.clip(collar, 0, 1) * 0.55 * (1 - face))
        wear = np.exp(-((d - 1.3 * re) / (0.75 * re)) ** 2)
        stain = np.exp(-(a / (1.2 * re)) ** 2) * smoothstep(0.0, -1.2 * re, b) * smoothstep(-6.0 * re, -2.0 * re, b)
        col = blend(col, "#5a3d22", np.clip(wear * 0.8 + stain * 0.45, 0, 1))
        col = blend(col, "#070403", pit ** 0.6)
        rough = 0.93 - 0.45 * np.clip(wear, 0, 1) * (1 - pit)
        ember = pit * np.clip(1 - (d / (0.8 * re)) ** 2, 0, 1) ** 0.7                  # the glow inside: bright deep in, dark at the rim
        return r, col, rough, pit, ember

    def point(self, th, t, r):
        cx, cy = self.centre(t)
        return np.stack([cx + r * np.cos(th), cy + r * np.sin(th), np.broadcast_to(t, np.shape(r))], -1)

    def mesh(self, fine, fine_radius, coarse):
        """The trunk as one graded grid: steps of `fine` within `fine_radius` of the entrance, growing to `coarse`."""
        arc = _graded(-math.pi * self.Rref, math.pi * self.Rref, 0.0, fine, coarse, fine_radius)[:-1]
        tt = _graded(-24.0, self.H + self.cap, self.te, fine, coarse, fine_radius)
        th = self.the + arc / self.Rref
        # the surface is periodic in the angle; steps are measured on the reference circle
        ds = np.gradient(np.concatenate([arc[-1:] - 2 * math.pi * self.Rref, arc, arc[:1] + 2 * math.pi * self.Rref]))[1:-1]
        dt = np.gradient(tt)
        TH, T = np.meshgrid(th, tt)
        DS, DT = np.meshgrid(ds, dt)
        r, col, rough, pit, ember = [], [], [], [], []
        for i in range(0, len(tt), 64):                                             # in slabs, to bound memory
            a = self.surface(TH[i:i + 64].ravel(), T[i:i + 64].ravel(), DS[i:i + 64].ravel(), DT[i:i + 64].ravel(), True)
            for lst, v in zip((r, col, rough, pit, ember), a):
                lst.append(v)
        r, col, rough, pit, ember = (np.concatenate(v) for v in (r, col, rough, pit, ember))
        P = self.point(TH.ravel(), T.ravel(), r)
        nt, nth = len(tt), len(th)
        i = (np.arange(nt - 1)[:, None] * nth + np.arange(nth)[None, :]).ravel()
        j = (np.arange(nt - 1)[:, None] * nth + (np.arange(nth)[None, :] + 1) % nth).ravel()
        geo = Geo(P, np.stack([i, j, j + nth, i + nth], 1))
        geo.attrs = {"col": np.concatenate([col, np.ones((len(col), 1))], 1).astype(np.float32),
                     "rough": rough.astype(np.float32), "pit": pit.astype(np.float32), "ember": ember.astype(np.float32)}
        return geo

    def entrance_frame(self):
        """4x4 local matrix at the entrance: origin level with the lip, +Z out of the tree, +Y up, +X to the right."""
        n = np.array([math.cos(self.the), math.sin(self.the), 0.0])
        r = float(self.surface(np.array([self.the + 1.4 * self.re / self.R0]), np.array([self.te]), 1.0, 1.0)[0])
        cx, cy = self.centre(self.te)
        o = np.array([cx, cy, self.te]) + n * (r + 0.2 * self.re)
        return frame(o, np.stack([np.cross([0, 0, 1.0], n), [0, 0, 1.0], n], 1))

    def on_bark(self, a, b, footprint=2.0):
        """Local point and outward normal on the bark `a` units to the right of the entrance and `b` above it: the
        level a bee's feet reach (the higher plates within `footprint`), not the bottom of a fissure."""
        Re = float(self.base_radius(self.te))
        k = np.linspace(-1, 1, 5) * footprint
        A, B = np.meshgrid(a + k, b + k)
        th, t = self.the + A.ravel() / Re, self.te + B.ravel()
        P = self.point(th, t, self.surface(th, t, 0.4, 0.4)).reshape(5, 5, 3)
        n = unit(np.cross(P[2, 4] - P[2, 0], P[4, 2] - P[0, 2]))
        c = P.reshape(-1, 3).mean(0)
        lift = np.percentile((P.reshape(-1, 3) - c) @ n, 80)
        th0, t0 = self.the + a / Re, self.te + b
        p0 = self.point(th0, t0, self.surface(np.array([th0]), np.array([t0]), 0.4, 0.4))[0]
        return p0 + n * (lift - (p0 - c) @ n), n


def _graded(lo, hi, centre, fine, coarse, flat, growth=1.08):
    """Sample positions from lo to hi: steps of `fine` within `flat` of `centre`, growing by `growth` per step up to
    `coarse` away from it. fine=None gives even steps of `coarse`."""
    if fine is None:
        return np.linspace(lo, hi, max(4, int(math.ceil((hi - lo) / coarse)) + 1))

    def side(limit):
        xs, x, step = [0.0], 0.0, fine
        while x < limit:
            step = fine if x < flat else min(coarse, step * growth)
            x += step
            xs.append(x)
        xs = np.array(xs)
        return xs * (limit / xs[-1])
    right, left = side(hi - centre), side(centre - lo)
    return np.concatenate([centre - left[:0:-1], centre + right])


def mat_tree_bark(name, glow=0.0, glow_color="#ff9d30"):
    """Bark shaded from the trunk's own attributes ('col', 'rough', 'ember'), with streaked shader noise and a fine bump
    below the size of the mesh. glow lights the inside of the hollow with warm emission (the 'ember' attribute)."""
    m, N = kit.material(name)
    co = N.new("ShaderNodeTexCoord").outputs["Object"]
    mp = N.new("ShaderNodeMapping", inputs={"Scale": (1.0, 1.0, 0.24)})
    N.set(mp, "Vector", co)
    streak = N.noise(0.8, 5.0, 0.62, vector=mp.outputs[0])
    micro = N.noise(5.0, 3.0, 0.55, vector=co)
    shade = N.math("ADD", 0.86, N.math("MULTIPLY", streak, 0.28))
    col = N.new("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY",
                inputs={"Factor_Float": 1.0, "A_Color": N.attr("col", "Color")})
    N.set(col, "B_Color", N.new("ShaderNodeCombineColor", inputs={0: shade, 1: shade, 2: shade}).outputs[0])
    p = N.principled(**{"Base Color": N.out(col, "Result_Color"), "Roughness": N.attr("rough", "Fac"),
                        "Specular IOR Level": 0.12})
    height = N.math("ADD", streak, N.math("MULTIPLY", micro, 0.35))
    N.set(p, "Normal", N.bump(height, 0.35, 0.3))
    N.set(p, "Emission Color", lin(glow_color))
    N.set(p, "Emission Strength", N.math("MULTIPLY", N.attr("ember", "Fac"), glow))
    N.output(p)
    return m


# ------------------------------------------------------------------------------------------------- limbs


def limb_geo(path, radii, seed, sides=20, ridge=1.0):
    """A thick limb along a polyline with plated bark: the trunk's bark, at the size a limb carries."""
    P = np.asarray(path, np.float64)
    R = np.asarray(radii, np.float64)
    n = len(P)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    T = unit(np.gradient(P, axis=0))
    Nn = np.zeros_like(P)
    ref = np.array([0.0, 0.0, 1.0]) - T[0] * T[0, 2]
    Nn[0] = unit(ref if np.linalg.norm(ref) > 1e-6 else np.cross(T[0], [1.0, 0, 0]))
    for i in range(1, n):
        Nn[i] = unit(Nn[i - 1] - T[i] * np.dot(Nn[i - 1], T[i]))
    B = np.cross(T, Nn)
    ph = np.arange(sides) * 2 * math.pi / sides
    rbar = float(R.mean())
    period = 2 * math.pi * rbar
    S, PH = np.meshgrid(s, ph, indexing="ij")
    octs = tuple((cw, ch, d * ridge) for cw, ch, d in ((rbar * 0.9, rbar * 3.2, rbar * 0.13), (rbar * 0.3, rbar * 1.0, rbar * 0.05)))
    h, groove, plate = bark_relief(PH * rbar, S, period, seed, period / sides, max(float(seg.mean()), 1e-3), octs)
    lump = 1 + 0.09 * (flora.value_noise(S / (rbar * 2.5), PH * 0.0, seed + 3) - 0.5)
    rr = R[:, None] * lump + h * np.minimum(1.0, R[:, None] / rbar)
    V = (P[:, None, :] + rr[:, :, None] * (np.cos(PH)[:, :, None] * Nn[:, None, :] + np.sin(PH)[:, :, None] * B[:, None, :]))
    i = (np.arange(n - 1)[:, None] * sides + np.arange(sides)[None, :]).ravel()
    j = (np.arange(n - 1)[:, None] * sides + (np.arange(sides)[None, :] + 1) % sides).ravel()
    verts = np.concatenate([V.reshape(-1, 3), P[-1:] + T[-1:] * R[-1] * 0.6])
    a = (n - 1) * sides + np.arange(sides)
    tris = np.stack([np.full(sides, len(verts) - 1), a, (n - 1) * sides + (np.arange(sides) + 1) % sides], 1)
    col = blend(blend("#7d6c5c", "#a2978a", plate), "#2a1f16", groove ** 0.8)
    lich = smoothstep(0.62, 0.8, flora.value_noise(S / 40.0, PH * 1.3, seed + 4)) * (1 - groove)
    col = blend(col, "#a9b38c", lich * 0.45).reshape(-1, 3)
    col = np.concatenate([col, col[-1:]])
    geo = Geo(verts, np.stack([i, j, j + sides, i + sides], 1), tris)
    geo.attrs = {"col": np.concatenate([col, np.ones((len(col), 1))], 1).astype(np.float32),
                 "rough": np.full(len(verts), 0.92, np.float32), "pit": np.zeros(len(verts), np.float32),
                 "ember": np.zeros(len(verts), np.float32)}
    return geo


def skeleton(rng, top, trunk_radius, height, spread, fill=1.0, openness=0.72):
    """Grow the limbs inside a crown envelope (a flattened dome over the fork at `top`), then fill the crown: seeded
    targets in its outer shell each get a twig from the nearest branch. The targets gather round the ends of the
    boughs and are thin between them, so the crown is a round whole made of separate masses with
    sky and branches showing between; openness 0 fills it evenly, 1 leaves only the masses. Returns (branches, spur points, spur directions, envelope centre, envelope radii);
    a branch is a dict(path (n, 3), radii (n,), level 0..3)."""
    crown = height - top[2]
    centre = np.array([top[0], top[1], top[2] + 0.46 * crown])
    radii = np.array([spread / 2, spread / 2, 0.54 * crown])
    out = []

    def grow(start, d, length, r0, r1, level, nseg, kink, up, droop, crook=0.0):
        pts, p, d = [np.asarray(start, np.float64)], np.asarray(start, np.float64), unit(d)
        seg = length / nseg
        elbow = int(rng.integers(2, nseg)) if crook else -1
        for i in range(nseg):
            f = (i + 1) / nseg
            d = unit(d + rng.normal(size=3) * (kink + (crook if i == elbow else 0.0))
                     + np.array([0, 0, up * (1 - f) - droop * f * f]))
            e = np.linalg.norm((p + d * seg - centre) / radii)
            if e > 1.0:
                d = unit(d + unit(centre - p) * (0.5 + 2.0 * (e - 1.0)))
            p = p + d * seg
            pts.append(p)
        path = kit.polyline(np.array(pts), nseg * (4 if level < 2 else 2) + 1)
        u = np.linspace(0, 1, len(path))
        br = dict(path=path, radii=r0 + (r1 - r0) * u ** 0.7, level=level)
        out.append(br)
        return br

    def children(parent, count, length, level, nseg, kink, lo=0.25, hi=0.95, shrink=0.62):
        made = []
        path, rad = parent["path"], parent["radii"]
        a0 = rng.uniform(0, 2 * math.pi)
        for k in range(count):
            f = lo + (hi - lo) * (k + rng.uniform(0.15, 0.85)) / count
            i = min(int(f * (len(path) - 1)), len(path) - 2)
            tan = unit(path[i + 1] - path[i])
            B = kit.basis_from(tan, (0, 0, 1))
            az = a0 + k * 2.39996 + rng.normal() * 0.3
            div = math.radians(rng.uniform(42, 68))
            d = tan * math.cos(div) + (B[:, 0] * math.cos(az) + B[:, 1] * math.sin(az)) * math.sin(div)
            d = unit(d + np.array([0, 0, 0.22]))
            L = length * (1 - 0.45 * f) * rng.uniform(0.75, 1.2)
            r0 = min(rad[i] * shrink, rad[0] * 0.75)
            made.append(grow(path[i], d, L, r0, max(r0 * 0.22, 0.9), level, nseg, kink, 0.10, 0.16, 0.25))
        return made

    az0, n0 = rng.uniform(0, 2 * math.pi), 6
    for k in range(n0):
        az = az0 + 2 * math.pi * k / (n0 - 1) + rng.normal() * 0.15
        el = math.radians(74 if k == 0 else 24 + 17 * (k % 2) + rng.uniform(-5, 5))
        d = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
        start = np.asarray(top) + np.array([d[0], d[1], 0]) * trunk_radius * 0.34 - [0, 0, trunk_radius * 0.8]
        L = (0.42 if k == 0 else rng.uniform(0.52, 0.62)) * spread
        sc = grow(start, d, L, trunk_radius * rng.uniform(0.50, 0.60), trunk_radius * 0.08, 0, 9, 0.17, 0.13, 0.30, 0.3)
        for b1 in children(sc, 5, 0.30 * spread, 1, 7, 0.2):
            children(b1, 4, 0.16 * spread, 2, 5, 0.25)

    # fill the crown's shell
    S = np.concatenate([b["path"] for b in out if b["level"] > 0] + [b["path"][len(b["path"]) // 2:] for b in out if b["level"] == 0])
    SR = np.concatenate([b["radii"] for b in out if b["level"] > 0] + [b["radii"][len(b["path"]) // 2:] for b in out if b["level"] == 0])
    cand = unit(rng.normal(size=(9000, 3)))
    cand = cand[cand[:, 2] > -0.32]
    cand = centre + cand * radii * rng.uniform(0.6, 1.0, len(cand))[:, None] ** 0.6
    floor = top[2] + 0.09 * crown                                 # the crown's underside: light reaches the trunk under it
    cand = cand[cand[:, 2] > floor]
    hubs = np.zeros((0, 3))                                       # the ends of the boughs, kept apart from one another
    for b in out:
        e = b["path"][-1]
        if b["level"] <= 1 and e[2] > floor and (not len(hubs) or np.min(np.linalg.norm(hubs - e, axis=1)) > 0.27 * spread):
            hubs = np.concatenate([hubs, e[None]])
    reach = rng.uniform(0.14, 0.2, len(hubs)) * spread
    massed = (np.linalg.norm(cand[:, None, :] - hubs[None], axis=2) < reach[None]).any(1)
    cand = cand[massed | (rng.random(len(cand)) > openness)]
    sep, want = 0.043 * spread, int(1000 * fill)
    targets = np.zeros((0, 3))
    for c in cand:
        if len(targets) >= want:
            break
        if not len(targets) or np.min(np.linalg.norm(targets - c, axis=1)) > sep:
            targets = np.concatenate([targets, c[None]])
    pts, dirs = [], []
    order = np.argsort([np.min(np.linalg.norm(S - c, axis=1)) for c in targets], kind="stable")
    for c in targets[order]:                                    # nearest first; each new twig can carry the next
        dist = np.linalg.norm(S - c, axis=1)
        i = int(np.argmin(dist))
        L = float(dist[i])
        if L > 0.2 * spread:
            continue
        mid = (S[i] + c) / 2 + rng.normal(size=3) * 0.12 * L + np.array([0, 0, 0.10 * L])
        r0 = min(SR[i] * 0.7, max(1.3, L * 0.016))
        tw = dict(path=kit.polyline(np.array([S[i], mid, c]), 9), radii=np.linspace(r0, 0.8, 9), level=3)
        out.append(tw)
        S, SR = np.concatenate([S, tw["path"][2:]]), np.concatenate([SR, tw["radii"][2:]])
        outward = unit(c - centre)
        for f in (0.5, 0.78, 1.0):
            j = int(f * 8)
            pts.append(tw["path"][j])
            dirs.append(unit(unit(tw["path"][j] - tw["path"][j - 1]) * 0.5 + outward * 0.8 + np.array([0, 0, 0.4])
                             + rng.normal(size=3) * 0.3))
    for b in out:
        if b["level"] == 2:
            path = b["path"]
            for f in (0.35, 0.65, 0.95):
                j = int(f * (len(path) - 1))
                pts.append(path[j])
                dirs.append(unit(unit(path[j] - centre) + np.array([0, 0, 0.5]) + rng.normal(size=3) * 0.3))
    pts, dirs = np.array(pts), np.array(dirs)
    massed = (np.linalg.norm(pts[:, None, :] - hubs[None], axis=2) < reach[None] * 1.15).any(1)
    keep = (pts[:, 2] > floor) & (massed | (rng.random(len(pts)) > openness))
    return out, pts[keep], dirs[keep], centre, radii


# ------------------------------------------------------------------------------------------------- sprays, apples, petals


def leaf_rosette(rng, count, length, turn=0.0, young=0.0, toward=(0, 0, 1), light=False):
    """A whorl of apple leaves round a node at the origin, opening toward `toward`."""
    toward = unit(toward)
    B = kit.basis_from(toward)
    geos = []
    a0 = rng.uniform(0, 2 * math.pi)
    for k in range(count):
        a = a0 + k * 2.39996 + rng.normal() * 0.25
        out = B[:, 0] * math.cos(a) + B[:, 1] * math.sin(a)
        g = unit(out + toward * rng.uniform(0.15, 0.9) + np.array([0, 0, -0.25]))
        lf = flora.apple_leaf(rng, length * rng.uniform(0.75, 1.15), turn=turn, young=young, light=light)
        face = unit(toward + np.array([0, 0, 0.8]) + rng.normal(size=3) * 0.35)
        geos.append(flora.oriented(lf, out * length * 0.08, g, face))
        geos.append(paint(kit.tube(np.array([[0, 0, 0.0], out * length * 0.08]), length * 0.012, 4), lin3("#7d9a45")))
    return Geo.merge(geos)


def spray(rng, mix, length=115.0, places=None, light=False):
    """One twig end with what the season hangs on it, growing along +Z from the origin: blossom clusters, leaf
    rosettes, or both. mix: dict(blossom, leaf, young, turn) in 0..1. places: a list that receives (centre, facing)
    of each open blossom; light: coarser meshes and a few plain stamens, for a tree seen whole."""
    ctrl = np.array([[0, 0, 0], [rng.normal() * 9, rng.normal() * 9, 0.35 * length],
                     [rng.normal() * 14, rng.normal() * 14, 0.7 * length], [rng.normal() * 18, rng.normal() * 18, length]])
    path = kit.polyline(ctrl, 13)
    geos = [paint(kit.tube(path, np.linspace(1.5, 0.6, len(path)), 5), lin3("#5d4636"))]
    a0 = rng.uniform(0, 2 * math.pi)
    for k, f in enumerate((0.2, 0.38, 0.55, 0.72, 0.88, 1.0)):
        at = path[int(f * (len(path) - 1))]
        a = a0 + k * 2.39996
        out = unit(np.array([math.cos(a), math.sin(a), 0.6]) if f < 1.0 else np.array([0.1, 0.1, 1.0]))
        if rng.random() < mix["blossom"]:
            found = []
            c = flora.blossom_cluster(rng, blossoms=int(rng.integers(5, 9)), buds=int(rng.integers(1, 4)),
                                      leaves=int(round(1 + 4 * mix["leaf"])), toward=out, places=found, stamens=3 if light else 13,
                                      light=light)
            geos.append(flora.scaled(c, 3.5).transformed(frame(at)))
            if places is not None:
                places.extend((at + p * 3.5, d) for p, d in found)
        elif mix["leaf"] > 0:
            n = int(round((3 + 4 * mix["leaf"]) * rng.uniform(0.7, 1.2)))
            L = 40.0 - 14.0 * mix["young"]
            geos.append(leaf_rosette(rng, n, L, mix["turn"], mix["young"], out, light).transformed(frame(at)))
    return Geo.merge(geos)


def apple(rng, radius=15.0, stalk=9.0):
    """A red apple hanging from the origin on its stalk: shoulders, a stalk cavity, a dimpled base, a yellow-green
    cheek and soft streaks."""
    g = kit.uv_sphere(1.0, 28, 18)
    v = g.verts.copy()
    rho = np.hypot(v[:, 0], v[:, 1])
    ang = np.arctan2(v[:, 1], v[:, 0])
    v[:, :2] *= (1.04 + 0.10 * v[:, 2:3]) * (1 + 0.025 * np.cos(5 * ang) * smoothstep(0.2, -1.0, v[:, 2]))[:, None]
    v[:, 2] = (v[:, 2] * 0.92 - 0.34 * np.exp(-(rho / 0.30) ** 2) * (v[:, 2] > 0)
               + 0.22 * np.exp(-(rho / 0.26) ** 2) * (v[:, 2] < 0))
    lean = rng.normal(size=2) * 0.12
    cheek = smoothstep(0.1, 0.9, 0.5 + 0.5 * np.cos(ang - rng.uniform(0, 6.28))) * rng.uniform(0.2, 0.75)
    streak = 0.5 + 0.5 * np.sin(ang * 23.0 + 3.0 * np.sin(ang * 5.0))
    col = blend(blend("#b3221b", "#d63a2a", streak * 0.6), "#d9c455", cheek * (0.5 + 0.5 * streak))
    col = blend(col, "#c7c46a", np.exp(-(rho / 0.33) ** 2) * (v[:, 2] > 0) * 0.8)
    col = blend(col, "#7c1714", smoothstep(-0.3, -1.0, g.verts[:, 2]) * 0.4) * rng.uniform(0.9, 1.08)
    drop = stalk + radius * 0.62
    body = paint(Geo(v * radius, g.quads, g.tris), col).transformed(
        frame([lean[0] * drop, lean[1] * drop, -drop], rot("x", math.degrees(lean[1]) * 0.8) @ rot("y", -math.degrees(lean[0]) * 0.8)))
    st = kit.tube(np.array([[0, 0, 0.0], [lean[0] * stalk * 0.4, lean[1] * stalk * 0.4, -stalk * 0.55],
                            [lean[0] * drop, lean[1] * drop, -drop + radius * 0.5]]), 0.55, 5)
    return Geo.merge([body, paint(st, lin3("#5a4028"))])


def mat_apple(name="apple"):
    return kit.mat_attr_soft(name, rough=0.3, sss=0.12, sss_scale=1.5, spec=0.5, vary=0.06)


def loose_petal(rng, size=10.0):
    p = flora.sheet(size, size * 0.9, flora.round_tip, 6, 5, cup=0.2, arch=0.15)
    u = p.attrs["uvw"][:, 0]
    return paint(p, blend("#fff6f2", "#f6b3c8", smoothstep(0.3, 1.0, u) * rng.uniform(0.3, 0.9)))


# ------------------------------------------------------------------------------------------------- the tree


def make_branch(collection=None, location=(0, 0, 0), toward=(1.0, 0.0, 0.15), season="spring", seed=5, length=300.0,
                sprays=4, radius=7.0, name="apple branch"):
    """A branch of the apple tree alone, for close shots among the blossom (or leaves, or apples): a limb `length`
    units long from `location` growing toward `toward`, ridged bark, `sprays` full-detail sprays along it.
    season as make_tree. Returns a namespace: root, objects, blossoms (a list of (world centre, world facing) of the
    open blossoms, for landing a bee), tip (world point). Objects: '<name>' (root), '<name>.wood', '<name>.sprays'."""
    mix = dict(SEASONS[season])
    coll = collection or bpy.context.scene.collection
    rng = np.random.default_rng([seed, 77])
    B = kit.basis_from(toward, (0, 0, 1))
    M = frame(location, B)
    root = kit.empty(name, coll, matrix=M)
    ctrl = np.array([[0, 0, 0], [rng.normal() * 0.05 * length, rng.normal() * 0.05 * length, length * 0.35],
                     [rng.normal() * 0.08 * length, rng.normal() * 0.08 * length, length * 0.7],
                     [rng.normal() * 0.1 * length, rng.normal() * 0.1 * length, length]])
    path = kit.polyline(ctrl, 41)
    wood = limb_geo(path, np.linspace(radius, radius * 0.35, len(path)), seed * 17 + 1, sides=18)
    objects = [root, wood.to_object(f"{name}.wood", coll, root, mat_tree_bark(f"{name}.bark"))]
    geos, places = [], []
    for k in range(sprays):
        i = int((0.25 + 0.75 * (k + 0.5) / sprays) * (len(path) - 1))
        tan = unit(path[min(i + 1, len(path) - 1)] - path[i - 1])
        a = k * 2.39996 + rng.uniform(-0.4, 0.4)
        out = unit(tan * 0.5 + kit.basis_from(tan)[:, 0] * math.cos(a) + kit.basis_from(tan)[:, 1] * math.sin(a)) if k < sprays - 1 else tan
        found = []
        g = spray(np.random.default_rng([seed, 78, k]), mix, places=found)
        Ms = frame(path[i], kit.basis_from(out) @ rot("z", rng.uniform(0, 360)))
        geos.append(g.transformed(Ms))
        places += [(kit.apply(Ms, p), Ms[:3, :3] @ d) for p, d in found]
    foliage = kit.mat_attr_soft(f"{name}.foliage", rough=0.5, translucent=0.3, vary=0.10, spec=0.3, sheen=0.2)
    objects.append(Geo.merge(geos).to_object(f"{name}.sprays", coll, root, foliage))
    return SimpleNamespace(root=root, objects=objects, name=name, tip=kit.apply(M, path[-1]),
                           blossoms=[(kit.apply(M, p), B @ d) for p, d in places])


def make_tree(collection=None, location=(0, 0, 0), yaw=0.0, season="spring", seed=3, height=2000.0, spread=2700.0,
              trunk_radius=150.0, trunk_height=620.0, entrance_height=430.0, entrance_azimuth=-60.0,
              entrance_radius=9.0, hollow=(15.5, 19.5), detail="far", glow=0.0, canopy=1.0, openness=0.72, blossom=None, leaf=None,
              apples=None, petal_fall=None, wind=(1.0, -0.3), ground_z=0.0, name="apple tree"):
    """Build the old apple tree and return a Tree handle.

    location: where the foot of the trunk stands; yaw (degrees) turns the tree about the vertical.
    season: "spring", "late_spring" (blossom thinning among new leaves, petals falling), "summer" or "autumn";
      blossom, leaf, apples and petal_fall (each 0..1) override the season's amounts.
    height, spread: the whole tree and the crown's width; trunk_radius at chest height; trunk_height to the fork.
    entrance_height above the ground; entrance_azimuth (degrees, before yaw; 0 is +X, -90 is -Y) is the side of the
      trunk the entrance is on; entrance_radius (9 units is a 3.6 cm hole); hollow: the half width and half height
      of the collar round it.
    detail: the trunk's mesh: "far", "near", "bee", or (fine step, fine radius, coarse step). It does not change the
      crown, whose sprays are the light kind at every level (make_branch builds full ones). glow: 0 for a dark hollow, about 1 for
      a warm amber glow from inside. canopy: share of the sprays to keep (1 is the full crown). openness: how far the
      crown breaks into separate masses of blossom or leaf with sky and branches between (0 an even dome, 1 only
      the masses).
    wind: direction the falling petals drift; ground_z: the height loose petals settle at (the top of the grass).
    Everything random comes from `seed`.

    Returns a namespace: root, trunk, entrance (the empty), entrance_matrix (its 4x4 world matrix as numpy), glow
    (lamp or None), wood (the collection of trunk, limbs and twigs), objects (all), spurs (world points where sprays sit), on_bark(a, b) -> (world point, world
    normal).
    """
    mix = dict(SEASONS[season])
    for k, v in (("blossom", blossom), ("leaf", leaf), ("apples", apples), ("petal_fall", petal_fall)):
        if v is not None:
            mix[k] = v
    coll = collection or bpy.context.scene.collection
    M = frame(location, rot("z", yaw))
    root = kit.empty(name, coll, matrix=M)
    objects = [root]
    rs = lambda *key: np.random.default_rng([seed, *key])

    # ---- trunk
    tk = Trunk(rs(1), trunk_radius, trunk_height, entrance_height, entrance_azimuth, entrance_radius, hollow)
    fine, fine_radius, coarse = DETAIL[detail] if isinstance(detail, str) else detail
    bark = mat_tree_bark(f"{name}.bark", glow=1.3 * glow)
    trunk = tk.mesh(fine, fine_radius, coarse).to_object(f"{name}.trunk", coll, root, bark)
    objects.append(trunk)
    E = tk.entrance_frame()
    entrance = kit.empty(f"{name}.entrance", coll, root, E)
    entrance.empty_display_size = entrance_radius
    objects.append(entrance)
    lamp = None
    if glow > 0:
        L = bpy.data.lights.new(f"{name}.glow", "POINT")
        L.energy, L.color, L.shadow_soft_size = 5e4 * glow * (entrance_radius / 9.0) ** 2, (1.0, 0.62, 0.22), entrance_radius * 0.35
        lamp = kit.add_object(f"{name}.glow", L, coll, root, frame(E[:3, 3] - E[:3, 2] * entrance_radius * 2.2))
        objects.append(lamp)

    # ---- limbs and twigs
    cx, cy = tk.centre(trunk_height)
    top = np.array([float(cx), float(cy), trunk_height])
    branches, pts, dirs, centre, radii = skeleton(rs(2), top, float(tk.base_radius(trunk_height - 1.0)), height, spread,
                                                  openness=openness)
    thick = [limb_geo(b["path"], b["radii"], seed * 131 + i, sides=22 if b["level"] == 0 else 12)
             for i, b in enumerate(branches) if b["level"] < 2]
    objects.append(Geo.merge(thick).to_object(f"{name}.limbs", coll, root, bark))
    thin = [paint(kit.tube(b["path"], b["radii"], 5 if b["level"] == 2 else 4, round_start=False, round_end=False), lin3("#7a6552"))
            for b in branches if b["level"] >= 2]
    twig_mat = kit.mat_attr_soft(f"{name}.twig", rough=0.85, spec=0.2, bump_scale=0.6, bump_strength=0.3)
    objects.append(Geo.merge(thin).to_object(f"{name}.twigs", coll, root, twig_mat))
    wood = kit.receivers_collection(f"{name}.wood", objects[-2:] + [trunk])

    # ---- the sprays sit on the twigs that fill the crown
    r = rs(3)
    keep = r.random(len(pts)) < canopy
    pts, dirs = pts[keep], dirs[keep]
    n = len(pts)

    foliage = kit.mat_attr_soft(f"{name}.foliage", rough=0.5, translucent=0.45, vary=0.10, spec=0.3, sheen=0.2)
    if mix["blossom"] > 0 or mix["leaf"] > 0:
        variants = 6
        # the crown is seen whole or out of focus overhead: light sprays (make_branch gives full ones for a close shot)
        srcs = [kit.hide_source(spray(rs(4, i), mix, light=True).to_object(f"{name}.spray.{i}", coll, root, foliage))
                for i in range(variants)]
        sp, sd = pts, dirs
        which = r.integers(0, variants, len(sp))
        eul = flora.eulers_for(sd, r.uniform(0, 2 * math.pi, len(sp)))
        scl = r.uniform(0.9, 1.3, len(sp))
        for i, src in enumerate(srcs):
            m = which == i
            if m.any():
                objects.append(kit.scatter(f"{name}.canopy.{i}", src, sp[m], eul[m], scl[m], coll, root))
    skin = mat_apple(f"{name}.apple") if mix["apples"] > 0 or mix.get("windfalls", 0) > 0 else None
    if mix["apples"] > 0:
        srcs = [kit.hide_source(apple(rs(5, i), radius=16.0 * (0.92 + 0.05 * i)).to_object(f"{name}.apple.{i}", coll, root, skin))
                for i in range(4)]
        outer = np.linalg.norm((pts - centre) / radii, axis=1)                       # 1 on the crown's surface
        pick = np.flatnonzero(r.random(n) < 0.5 * mix["apples"] * smoothstep(0.55, 0.9, outer))
        ap = pts[pick] + unit(pts[pick] - centre) * 30.0 + r.normal(size=(len(pick), 3)) * [12, 12, 6] - [0, 0, 10]
        which = r.integers(0, len(srcs), len(pick))
        eul = np.stack([r.normal(size=len(pick)) * 0.12, r.normal(size=len(pick)) * 0.12,
                        r.uniform(0, 2 * math.pi, len(pick))], 1)
        for i, src in enumerate(srcs):
            m = which == i
            if m.any():
                objects.append(kit.scatter(f"{name}.apples.{i}", src, ap[m], eul[m], r.uniform(0.9, 1.1, int(m.sum())),
                                           coll, root))
    if mix["petal_fall"] > 0:
        srcs = [kit.hide_source(loose_petal(rs(6, i)).to_object(f"{name}.petal.{i}", coll, root, foliage))
                for i in range(3)]
        count = int(1400 * mix["petal_fall"])
        air = r.random(count) < 0.3
        rad = np.sqrt(r.random(count)) * spread * 0.62
        az = r.uniform(0, 2 * math.pi, count)
        z = np.where(air, r.uniform(0.02, 1.0, count) * (trunk_height + 0.35 * (height - trunk_height)), ground_z + r.uniform(0, 5, count))
        drift = np.asarray(wind, np.float64) * ((trunk_height + 300.0 - z) * 0.35)[:, None]
        pp = np.stack([top[0] + rad * np.cos(az) + drift[:, 0], top[1] + rad * np.sin(az) + drift[:, 1], z], 1)
        tilt = np.where(air, 1.6, 0.35)
        eul = np.stack([r.normal(size=count) * tilt, r.normal(size=count) * tilt, r.uniform(0, 2 * math.pi, count)], 1)
        which = r.integers(0, len(srcs), count)
        for i, src in enumerate(srcs):
            m = which == i
            if m.any():
                objects.append(kit.scatter(f"{name}.petals.{i}", src, pp[m], eul[m], r.uniform(0.8, 1.2, int(m.sum())),
                                           coll, root))

    if mix.get("leaf_fall", 0) > 0:                                                   # autumn: leaves down on the grass
        srcs = [kit.hide_source(flora.apple_leaf(rs(7, i), 38.0, turn=1.0).to_object(f"{name}.fallen.{i}", coll, root, foliage))
                for i in range(4)]
        count = int(900 * mix["leaf_fall"])
        rad, az = np.sqrt(r.random(count)) * spread * 0.6, r.uniform(0, 2 * math.pi, count)
        pp = np.stack([top[0] + rad * np.cos(az), top[1] + rad * np.sin(az), ground_z + r.uniform(0, 6, count)], 1)
        eul = np.stack([r.normal(size=count) * 0.35, r.normal(size=count) * 0.35, r.uniform(0, 2 * math.pi, count)], 1)
        which = r.integers(0, len(srcs), count)
        for i, src in enumerate(srcs):
            m = which == i
            if m.any():
                objects.append(kit.scatter(f"{name}.leaves down.{i}", src, pp[m], eul[m], r.uniform(0.8, 1.2, int(m.sum())),
                                           coll, root))
    if mix.get("windfalls", 0) > 0:                                                   # and a few apples under the tree
        count = int(mix["windfalls"])
        src = kit.hide_source(apple(rs(8), stalk=2.0).to_object(f"{name}.windfall", coll, root, skin))
        rad, az = np.sqrt(r.random(count)) * spread * 0.45 + trunk_radius * 2, r.uniform(0, 2 * math.pi, count)
        pp = np.stack([top[0] + rad * np.cos(az), top[1] + rad * np.sin(az), np.full(count, ground_z + 12.0)], 1)
        eul = np.stack([r.uniform(-1.4, 1.4, count), r.uniform(-1.4, 1.4, count), r.uniform(0, 2 * math.pi, count)], 1)
        objects.append(kit.scatter(f"{name}.windfalls", src, pp, eul, r.uniform(0.9, 1.1, count), coll, root))

    R = M[:3, :3]

    def on_bark(a, b, footprint=2.0):
        p, nrm = tk.on_bark(a, b, footprint)
        return kit.apply(M, p), R @ nrm

    return SimpleNamespace(root=root, trunk=trunk, entrance=entrance, glow=lamp, objects=objects, name=name, wood=wood,
                           spurs=kit.apply(M, pts), on_bark=on_bark, surface=tk, matrix=M, entrance_matrix=M @ E,
                           crown=(kit.apply(M, centre), radii))
