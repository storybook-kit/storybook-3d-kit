"""The small house beside the garden, at true scale (one unit = 2 mm): only ever glimpsed, far off or at a frame edge.

    house.make_house(location=(5200, 9500, 0), yaw=10.0)

A one-storey cottage: cream rendered walls on a stone plinth, a pitched roof of clay tiles laid in real rows, a
chimney, a garden door with a stone step, and windows with frames, glazing bars, sills and shutters. It carries no
number, no lettering and no sign of any kind.

The garden side is local -Y (the door and two windows); the ridge runs along X, the gables face +X and -X. The origin
is the middle of the footprint on the ground. Objects: '<name>' (root empty), '<name>.walls' (everything painted),
'<name>.glass' (the panes).
"""
import math

import bpy
import numpy as np

from .. import core as kit
from ..core import Geo, frame, lin3, rot, smoothstep
from .. import light
from . import flora
from .flora import blend, paint


def box(lo, hi, color):
    """An axis-aligned box with its own four corners per face, so it shades flat."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    verts = np.concatenate([c[list(f)] for f in faces])
    return paint(Geo(verts, np.arange(24).reshape(6, 4)), lin3(color) if isinstance(color, str) else color)


def panel(corners, color):
    """One flat quad from four corners in order."""
    return paint(Geo(np.asarray(corners, np.float64), [[0, 1, 2, 3]]), lin3(color) if isinstance(color, str) else color)


def roof_slope(rng, width, run, rise, row=95.0, tile=62.0, lift=9.0):
    """One slope of clay tiles: rows that each lift toward their lower edge and columns of slightly different reds.
    Local frame: x along the eaves (centred), v up the slope from the eaves (0) to the ridge (1)."""
    length = math.hypot(run, rise)
    nu, nv = int(width / (tile / 2)) + 1, int(length / (row / 5)) + 1
    seed = int(rng.integers(1, 2 ** 30))

    def fn(u, v):
        x = (u - 0.5) * width
        s = v * length
        k = s / row
        saw = (1 - (k - np.floor(k))) ** 1.5                                         # each row's lower edge stands proud
        col = np.floor(x / tile + 0.5 * (np.floor(k) % 2))
        hump = 0.5 + 0.5 * np.cos((x / tile + 0.5 * (np.floor(k) % 2) - col - 0.5) * 2 * math.pi)
        h = lift * saw + 3.0 * hump
        n = np.array([0.0, -rise, run]) / length
        return np.stack([x, s / length * run + n[1] * h, s / length * rise + n[2] * h], -1)

    g = kit.grid(nu, nv, fn)
    u, v = g.attrs["uvw"][:, 0], g.attrs["uvw"][:, 1]
    x, k = (u - 0.5) * width, v * length / row
    cid = flora.hash01(np.floor(x / tile + 0.5 * (np.floor(k) % 2)), np.floor(k), seed)
    col = blend(blend("#b4553a", "#cc7450", cid), "#8f4532", smoothstep(0.75, 1.0, cid) * 0.7)
    col = blend(col, "#5a2c20", smoothstep(0.25, 0.0, 1 - (k - np.floor(k))) * 0.5)          # shadow line under each row
    moss = smoothstep(0.62, 0.8, flora.fbm(x / 260.0, v * length / 200.0, seed + 5, 3)) * 0.5
    return paint(g, blend(col, "#7c7a4a", moss))


def window(x, z, w, h, y, frame_col="#f4efe4", shutter="#5f8f8a"):
    """A window on the wall plane y (facing -Y): frame, glazing bars, sill, two shutters. Returns (painted, glass)."""
    t, d = 22.0, 16.0
    parts = [box((x - w / 2 - t, y - d, z - t), (x + w / 2 + t, y + 4, z), frame_col),
             box((x - w / 2 - t, y - d, z + h), (x + w / 2 + t, y + 4, z + h + t), frame_col),
             box((x - w / 2 - t, y - d, z), (x - w / 2, y + 4, z + h), frame_col),
             box((x + w / 2, y - d, z), (x + w / 2 + t, y + 4, z + h), frame_col),
             box((x - 7, y - d * 0.7, z), (x + 7, y + 4, z + h), frame_col),
             box((x - w / 2, y - d * 0.7, z + h * 0.55 - 7), (x + w / 2, y + 4, z + h * 0.55 + 7), frame_col),
             box((x - w / 2 - t - 14, y - d - 26, z - t - 16), (x + w / 2 + t + 14, y + 4, z - t), "#cfc6b4")]
    for sgn in (-1, 1):
        x0 = x + sgn * (w / 2 + t + 6)
        parts.append(box((min(x0, x0 + sgn * w * 0.5), y - 12, z - 6), (max(x0, x0 + sgn * w * 0.5), y + 2, z + h + 6), shutter))
        for k in range(1, 6):                                                        # louvre lines
            zz = z - 6 + (h + 12) * k / 6
            parts.append(box((min(x0, x0 + sgn * w * 0.5) + 10, y - 16, zz - 5), (max(x0, x0 + sgn * w * 0.5) - 10, y - 10, zz + 5),
                             lin3(shutter) * 0.82))
    glass = Geo(np.array([[x - w / 2, y - 3, z], [x + w / 2, y - 3, z], [x + w / 2, y - 3, z + h], [x - w / 2, y - 3, z + h]], float),
                [[0, 1, 2, 3]])
    return Geo.merge(parts), glass


def make_house(collection=None, location=(0, 0, 0), yaw=0.0, seed=5, width=3600.0, depth=2800.0, eaves=1300.0,
               ridge=2300.0, walls="#f1e4c8", door="#3f7f7a", shutters="#5f8f8a", haze=True, name="house"):
    """Build the house and return its root empty.

    location: the middle of the footprint; yaw (degrees) turns it about the vertical (at 0 the garden side faces -Y).
    width (along the ridge), depth, eaves and ridge heights in units. walls, door, shutters: colours.
    haze: let it fade with distance like the rest of the garden's far things (light.add_haze).
    """
    rng = np.random.default_rng(seed)
    coll = collection or bpy.context.scene.collection
    root = kit.empty(name, coll, matrix=frame(location, rot("z", yaw)))
    hw, hd, over = width / 2, depth / 2, 130.0
    wall = lin3(walls)
    parts = [box((-hw, -hd, 0), (hw, hd, eaves), wall),
             box((-hw - 14, -hd - 14, 0), (hw + 14, hd + 14, 150.0), "#b9b1a2")]                 # stone plinth
    for sx in (-1, 1):                                                                    # gable ends
        parts.append(panel([(sx * hw, -sx * hd, eaves), (sx * hw, sx * hd, eaves), (sx * hw, 0, ridge), (sx * hw, 0, ridge)], wall))
    rise, run = ridge - eaves, hd + over
    k = rise / hd
    for sy in (-1, 1):                                                                    # the two slopes
        g = roof_slope(rng, width + 2 * over, run, k * run)
        R = np.diag([1.0, 1.0, 1.0]) if sy < 0 else rot("z", 180.0)
        parts.append(g.transformed(frame(R @ np.array([0, -hd - over, eaves - k * over + 14.0]), R)))
    parts.append(box((-hw - over, -28, ridge - 8), (hw + over, 28, ridge + 30), "#a34c34"))           # ridge tiles
    cx = -hw * 0.45                                                                       # chimney
    parts += [box((cx - 110, 200, eaves + 300), (cx + 110, 420, ridge + 330), "#c9b79d"),
              box((cx - 130, 180, ridge + 330), (cx + 130, 440, ridge + 375), "#a89a86"),
              box((cx - 60, 250, ridge + 375), (cx + 60, 370, ridge + 470), "#b4553a")]
    y = -hd
    dx, dw, dh = hw * 0.18, 460.0, 1040.0                                                 # the garden door and its step
    parts += [box((dx - dw / 2 - 30, y - 18, 150), (dx + dw / 2 + 30, y + 4, 150 + dh + 30), "#f4efe4"),
              box((dx - dw / 2, y - 10, 150), (dx + dw / 2, y + 2, 150 + dh), door),
              box((dx - dw / 2 + 50, y - 16, 230), (dx + dw / 2 - 50, y - 8, 620), lin3(door) * 0.85),
              box((dx - dw / 2 + 50, y - 16, 690), (dx + dw / 2 - 50, y - 8, 150 + dh - 60), lin3(door) * 0.85),
              box((dx - dw / 2 - 90, y - 260, 0), (dx + dw / 2 + 90, y, 150), "#a8a294")]
    knob = paint(kit.uv_sphere(20.0, 12, 8), lin3("#d8b25a")).transformed(frame([dx + dw / 2 - 60, y - 26, 150 + dh * 0.48]))
    parts.append(knob)
    panes = []
    for wx in (-hw * 0.55, hw * 0.62):
        p, g = window(wx, 560.0, 520.0, 560.0, y, shutter=shutters)
        parts.append(p)
        panes.append(g)
    g = Geo.merge(parts)
    spot = flora.fbm(g.verts[:, 0] / 600.0 + g.verts[:, 1] / 900.0, g.verts[:, 2] / 500.0, seed, 3)
    g.attrs["col"][:, :3] *= (0.92 + 0.16 * spot)[:, None].astype(np.float32)
    painted = kit.mat_attr_soft(f"{name}.paint", rough=0.8, spec=0.2, bump_scale=0.02, bump_strength=0.2)
    m, N = kit.material(f"{name}.glass")
    N.output(N.principled(**{"Base Color": (0.05, 0.08, 0.12, 1.0), "Roughness": 0.08, "Specular IOR Level": 0.8}))
    if haze:
        light.add_haze(painted)
        light.add_haze(m)
    g.to_object(f"{name}.walls", coll, root, painted)
    Geo.merge(panes).to_object(f"{name}.glass", coll, root, m, smooth=False)
    return root
