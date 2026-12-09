"""Rafi's props for *Clover and the Honey Dance*: his magnifying glass and the autumn apple.

    glass = magnifying_glass(collection)            # then child.place_in_hand(rafi, "R", glass, face=eye_point)
    fruit = apple(collection)                        # then child.place_in_hand(rafi, "R", fruit)

Units are bee units (1 unit = 2 mm). Both are built at true scale and return a root empty to move or parent.
"""
import math

import bpy
import numpy as np

from .. import core as kit
from ..core import Geo, lin, lin3, rot, frame, smoothstep

HANDLE_RED = "#c2372e"
APPLE_RED, APPLE_DEEP, APPLE_GREEN = "#c3261f", "#8f1420", "#c8c04a"
STALK, LEAF, LEAF_BACK = "#5b3d22", "#5c8f34", "#86a84a"

GLASS_LENS_R = 26.0          # the defaults of magnifying_glass(), for posing a hand before the glass exists
GLASS_HANDLE_R = 5.2
GLASS_HANDLE_L = 52.0
GLASS_NECK = 8.0
GLASS_RIM = 3.5              # the rim's width outside the lens
GLASS_REACH = GLASS_HANDLE_L / 2 + GLASS_NECK + GLASS_RIM + GLASS_LENS_R     # handle middle to lens centre: 63.5
APPLE_R = 17.0


def _spin(profile, segments, axis="y"):
    """Surface of revolution from a profile [(radius, height), ...] running from one end to the other; a radius of
    0 at an end closes it with a single vertex. About +Y (height along Y) or +Z. Outward-facing for a profile that
    runs in the direction of the axis."""
    prof = np.asarray(profile, np.float64)
    first, last = prof[0, 0] < 1e-9, prof[-1, 0] < 1e-9
    body = prof[(1 if first else 0):(len(prof) - 1 if last else len(prof))]
    ph = np.arange(segments) * 2 * np.pi / segments
    a, b, h = body[:, 0, None] * np.cos(ph), body[:, 0, None] * np.sin(ph), np.repeat(body[:, 1, None], segments, 1)
    V = (np.stack([b, h, a], -1) if axis == "y" else np.stack([a, b, h], -1)).reshape(-1, 3)
    m = len(body)
    i = np.arange(m - 1)[:, None] * segments + np.arange(segments)[None, :]
    j = np.arange(m - 1)[:, None] * segments + (np.arange(segments)[None, :] + 1) % segments
    quads = np.stack([i, j, j + segments, i + segments], -1).reshape(-1, 4)
    tris = []
    s = np.arange(segments)
    t = (s + 1) % segments
    pole = lambda height: [0.0, height, 0.0] if axis == "y" else [0.0, 0.0, height]
    if first:
        V = np.concatenate([V, [pole(prof[0, 1])]])
        tris.append(np.stack([np.full(segments, len(V) - 1), t, s], -1))
    if last:
        V = np.concatenate([V, [pole(prof[-1, 1])]])
        base = (m - 1) * segments
        tris.append(np.stack([np.full(segments, len(V) - 1), base + s, base + t], -1))
    return Geo(V, quads, np.concatenate(tris) if tris else None)


def mat_lens(name, ior=1.5):
    """Clear glass that refracts what the camera sees through it and lets light and shadow rays pass straight, so
    what is behind the lens stays lit (the kit renders without caustics)."""
    return kit.mat_cornea(name, ior=ior)


def mat_lacquer(name, color, rough=0.28, coat=0.8):
    m, N = kit.material(name)
    co = N.new("ShaderNodeTexCoord").outputs["Object"]
    p = N.principled(**{"Base Color": lin(color), "Roughness": rough, "Specular IOR Level": 0.5, "Coat Weight": coat,
                        "Coat Roughness": 0.06, "Subsurface Weight": 0.1, "Subsurface Radius": (1.0, 0.3, 0.2),
                        "Subsurface Scale": 0.6})
    N.set(p, "Normal", N.bump(N.noise(0.25, 2.0, 0.5, vector=co), 0.04, 0.5))
    N.output(p)
    return m


def mat_metal(name, color, rough=0.28):
    m, N = kit.material(name)
    p = N.principled(**{"Base Color": lin(color), "Metallic": 1.0, "Roughness": rough})
    N.output(p)
    return m


def magnifying_glass(collection, lens_radius=GLASS_LENS_R, focal_length=100.0, handle_length=GLASS_HANDLE_L,
                     handle_radius=GLASS_HANDLE_R, rim="dark", name="glass", matrix=None, parent=None, ior=1.5):
    """A big round magnifying glass with a red handle. Returns its root.

    Its own frame: the origin is the middle of the handle (where a hand grips it), +Y runs along the handle to the
    lens, and the lens faces +Z and -Z. The lens centre is at (0, reach, 0) with reach = handle_length / 2 + 8 +
    3.5 + lens_radius (GLASS_REACH for the defaults).

    The lens is a real biconvex piece of glass (index `ior`), its two faces ground to the radius that gives
    `focal_length` (units): something closer than the focal length behind it is seen enlarged by
    focal_length / (focal_length - distance). rim: "dark" (gunmetal) or "metal" (brass).
    Objects by name: '<name>.lens' (origin at the lens centre: a focus target), '<name>.rim', '<name>.handle'.
    """
    root = kit.empty(name, collection, parent, matrix)
    name = root.name
    a = float(lens_radius)
    reach = handle_length / 2 + GLASS_NECK + GLASS_RIM + a
    # lens: 1/f = (n - 1) * 2 / Rc for a thin symmetric lens
    Rc = max(2.0 * (ior - 1.0) * focal_length, a * 1.05)
    edge = 1.0
    rho = a * np.sin(np.linspace(0.0, np.pi / 2, 36))
    z = edge / 2 + np.sqrt(Rc * Rc - rho * rho) - math.sqrt(Rc * Rc - a * a)
    front = _spin(list(zip(rho[::-1], z[::-1])), 128, axis="z")
    back = Geo(front.verts * [1, 1, -1], front.quads[:, ::-1], front.tris[:, ::-1])
    band = _spin([(a, -edge / 2), (a, edge / 2)], 128, axis="z")
    lens = Geo.merge([front, back, band])
    lens.to_object(f"{name}.lens", collection, root, mat_lens(f"{name}.glass", ior),
                   matrix=frame((0.0, reach, 0.0)))
    # rim: a rounded band round the lens edge
    ang = np.linspace(0.0, 2 * np.pi, 129)
    circle = np.stack([(a + 1.3) * np.cos(ang), reach + (a + 1.3) * np.sin(ang), np.zeros_like(ang)], 1)
    ring = kit.tube(circle, np.tile([2.6, 2.2], (len(ang), 1)), 16, ref=(0, 0, 1), round_start=False, round_end=False)
    metal = mat_metal(f"{name}.metal", "#b08a3c" if rim == "metal" else "#2b2d33", 0.3 if rim == "metal" else 0.38)
    h2 = handle_length / 2
    neck = _spin([(0.0, h2 - 1.0), (handle_radius * 0.86, h2 - 0.6), (handle_radius * 0.9, h2 + 1.2),
                  (handle_radius * 0.62, h2 + 2.4), (handle_radius * 0.5, h2 + GLASS_NECK * 0.6),
                  (handle_radius * 0.62, h2 + GLASS_NECK + 1.6), (0.0, h2 + GLASS_NECK + 2.0)], 32)
    Geo.merge([ring, neck]).to_object(f"{name}.rim", collection, root, metal)
    # handle: turned wood with a soft swell, lacquered red
    t = np.linspace(0.0, 1.0, 28)
    r = handle_radius * (0.92 + 0.16 * np.sin(np.pi * (1 - t) ** 1.3) * (1 - 0.5 * t) - 0.06 * t)
    y = -h2 + handle_length * t
    profile = [(0.0, -h2 - 2.2)] + [(handle_radius * 1.02 * math.sin(k), -h2 - 2.2 * math.cos(k) + 0.0)
                                    for k in np.linspace(0.25, np.pi / 2, 6)]
    profile += [(r[i] * 1.0, y[i]) for i in range(1, len(t))] + [(0.0, h2)]
    _spin(profile, 40).to_object(f"{name}.handle", collection, root, mat_lacquer(f"{name}.red", HANDLE_RED))
    return root


def lens_object(root):
    """The lens of a magnifying glass (its origin is the lens centre and its local Z the lens axis)."""
    return bpy.data.objects[f"{root.name}.lens"]


def mat_apple(name):
    """Apple skin: colour from 'col', pale speckles, a waxy shine."""
    m, N = kit.material(name)
    co = N.new("ShaderNodeTexCoord").outputs["Object"]
    spots = N.smooth(N.noise(1.6, 1.0, 0.5, vector=co), 0.70, 0.76)
    col = N.mix(N.math("MULTIPLY", spots, 0.45), N.attr("col", "Color"), lin("#e8c98a"))
    p = N.principled(**{"Base Color": col, "Roughness": 0.3, "Specular IOR Level": 0.5, "Coat Weight": 0.45,
                        "Coat Roughness": 0.12, "Subsurface Weight": 0.35, "Subsurface Radius": (1.0, 0.5, 0.3),
                        "Subsurface Scale": 1.2})
    N.set(p, "Normal", N.bump(N.noise(0.22, 2.0, 0.5, vector=co), 0.06, 0.6))
    N.output(p)
    return m


def apple(collection, radius=APPLE_R, seed=5, leaf=True, name="apple", matrix=None, parent=None):
    """A red apple with a stalk and a leaf. Returns its root; the origin is the apple's centre and the stalk points
    along +Z. radius is its half width in units (a real apple is 16 to 20). Streaks and the leaf's turn come from
    `seed`. Objects by name: '<name>.fruit', '<name>.stalk', '<name>.leaf'."""
    rng = np.random.default_rng(seed)
    root = kit.empty(name, collection, parent, matrix)
    name = root.name
    R = float(radius)
    nth, nph = 56, 96
    th = np.linspace(0.0, np.pi, nth + 1)[1:-1]
    ph = np.arange(nph) * 2 * np.pi / nph
    T, Ph = np.meshgrid(th, ph, indexing="ij")
    lobes = 1.0 + 0.022 * np.cos(5 * Ph + rng.uniform(0, 6.28)) * smoothstep(1.2, 2.9, T)
    lop = 1.0 + 0.03 * np.cos(Ph + rng.uniform(0, 6.28)) * np.sin(T)

    def rad(t):
        return R * (1.0 + 0.075 * np.cos(t)) * (1.0 - 0.36 * np.exp(-(t / 0.40) ** 2) - 0.22 * np.exp(-((np.pi - t) / 0.30) ** 2))

    rr = rad(T) * lobes * lop
    V = np.stack([rr * np.sin(T) * np.cos(Ph), rr * np.sin(T) * np.sin(Ph), rr * np.cos(T) * 0.93], -1).reshape(-1, 3)
    top, bottom = [0.0, 0.0, rad(0.0) * 0.93], [0.0, 0.0, -rad(np.pi) * 0.93]
    V = np.concatenate([V, [top, bottom]])
    m = nth - 1
    i = np.arange(m - 1)[:, None] * nph + np.arange(nph)[None, :]
    j = np.arange(m - 1)[:, None] * nph + (np.arange(nph)[None, :] + 1) % nph
    quads = np.stack([i, i + nph, j + nph, j], -1).reshape(-1, 4)
    s = np.arange(nph)
    t = (s + 1) % nph
    tris = np.concatenate([np.stack([np.full(nph, len(V) - 2), s, t], -1),
                           np.stack([np.full(nph, len(V) - 1), (m - 1) * nph + t, (m - 1) * nph + s], -1)])
    # colour: red with deeper streaks running pole to pole, a yellow-green flush round the stalk and on one cheek
    streak = sum(a * np.cos(k * Ph + rng.uniform(0, 6.28)) for k, a in ((3, 0.5), (7, 0.3), (13, 0.25), (23, 0.2)))
    streak = smoothstep(-0.6, 0.8, streak + 0.3 * np.cos(3 * T + rng.uniform(0, 6.28)))
    col = lin3(APPLE_RED)[None, None, :] * (1 - 0.6 * streak[..., None]) + lin3(APPLE_DEEP)[None, None, :] * 0.6 * streak[..., None]
    flush = np.maximum(smoothstep(0.75, 0.15, T), 0.55 * smoothstep(0.5, 1.0, np.cos(Ph - 1.0) * np.sin(T)) * smoothstep(1.9, 1.0, T))
    flush = (flush * (0.75 + 0.25 * np.cos(11 * Ph + 2.0)))[..., None]
    col = col * (1 - flush) + lin3(APPLE_GREEN)[None, None, :] * flush
    col = np.concatenate([col.reshape(-1, 3), [lin3(APPLE_GREEN) * 0.6, lin3(STALK)]])
    fruit = Geo(V, quads, tris)
    fruit.attrs = {"col": np.concatenate([col, np.ones((len(col), 1))], 1).astype(np.float32)}
    fruit.to_object(f"{name}.fruit", collection, root, mat_apple(f"{name}.skin"))
    # stalk: from the bottom of the dimple, leaning a little
    lean = rot("z", rng.uniform(0, 360)) @ np.array([0.22, 0.0, 0.0])
    base = np.array(top) - [0.0, 0.0, 0.6]
    hs = np.linspace(0.0, 1.0, 8)
    path = base[None, :] + np.outer(hs, [0.0, 0.0, 0.52 * R]) + np.outer(hs ** 2, lean * 0.5 * R)
    stalk = kit.tube(path, 0.045 * R * (1.0 + 0.5 * hs ** 4), 8)
    stalk.to_object(f"{name}.stalk", collection, root, kit.mat_soft(f"{name}.stalk", STALK, rough=0.7, spec=0.2))
    if leaf:
        length, width = 0.95 * R, 0.5 * R

        def fn(u, v):
            sde = v - 0.5
            w = width * np.sin(np.pi * np.clip(u, 0, 1) ** 0.75) ** 0.8 * (1 - 0.25 * u)
            return np.stack([sde * w, length * u, 0.10 * length * np.sin(np.pi * u) + 0.6 * np.abs(sde) * w - 0.25 * length * u ** 2], -1)
        g = kit.grid(14, 7, fn)
        vv = g.attrs["uvw"][:, 1]
        lc = lin3(LEAF)[None, :] * (1 - 0.35 * np.abs(vv - 0.5)[:, None] * 2) + lin3(LEAF_BACK)[None, :] * 0.35 * np.abs(vv - 0.5)[:, None] * 2
        g.attrs = {"col": np.concatenate([lc, np.ones((len(lc), 1))], 1).astype(np.float32)}
        at = path[2]
        M = frame(at, rot("z", rng.uniform(0, 360)) @ rot("x", 28.0))
        g.transformed(M).to_object(f"{name}.leaf", collection, root,
                                   kit.mat_attr_soft(f"{name}.leaf", rough=0.5, sss=0.2, sss_scale=0.5, translucent=0.25))
    return root
