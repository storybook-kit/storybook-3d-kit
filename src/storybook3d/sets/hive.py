"""The inside of a honeybee hive: wax comb sheets with every cell state, a hollow in an old tree, and hive light.

    sheet = comb_sheet("comb", width=90, height=60, states=natural_map(90, 60), seed=3)
    hive = hollow("hive", cut=-22.0, sheets=4, seed=1)
    hive_light("dawn", target=..., normal=..., entrance=hive.entrance)      # or "glow", "afternoon", "dance"

Units are bee units (2 mm). A cell is 2.7 across the flats (CELL); a sheet is about 11.6 thick; sheets hang 17.5 apart
centre to centre, which leaves the bee space between their faces.

A comb sheet (comb_sheet) hangs in its own X-Z plane: X along the sheet, Z up, the top edge at z = 0, the two faces
looking along -Y (face = -1) and +Y (face = +1). It is ONE mesh: per cell and face a hexagonal cup (rim, chamfer,
wall, three-sided floor) whose outer rim corners lie on the shared lattice, so neighbours share walls with no gaps;
the cells slope upward from the midrib to the mouth (tilt). Toward a free edge the cells get shallow and the sheet
thins to a rounded, irregular lobe of fresh wax. What is IN the cells is instanced, one source mesh per state.

Cell states (STATES): empty, egg, larva, pollen, nectar, honey, capped_honey, capped_brood, construction. A state map
is any function (x, z) -> integer array; state_map() builds one from regions with ragged, seeded borders, and
natural_map() is the classic arrangement (honey arched over the brood nest with pollen between), stores_map() a sheet
given mostly to stores, laying_map() the brood comb round a queen laying.

Mesh attributes for the wax shader: 'age' (0 new pale cream .. 1 old deep gold), 'deep' (0 rim .. 1 floor), 'rnd'.
Objects of note, by name: '<name>' (the sheet's root empty), '<name>.comb' (the mesh), '<name>.<state>.front' and
'.back' (the instancers), '<name>.attachment' (the wax where it meets the ceiling; wax_join makes '<name>.join', a
lumpier one for a sheet seen close); for a hollow '<name>.wood' (soften_wood blurs its zone borders), the sheets
'<name>.comb.0' ... counted from the viewer. The collection '<name>.combs' holds every comb mesh of a hollow (for
light linking). Sheet.frame() gives the matrix that stands a bee on a face; Sheet.point() a point on it.

A sheet seen from one side: comb_sheet(faces=(-1,)) (and hollow's) fills only that face's cells; thin_sheet(sheet,
keep, face=-1) cuts the wax down to that face of the cells a camera sees; Face(sheet) is that face as a raster of cells
(which cell is under a point, how deep, what it holds) and an occluder (shading.Occluder) for culling and painted
shadow.
"""
import math
from dataclasses import dataclass, field

import bpy
import numpy as np

from .. import core as kit
from ..core import Geo, lin, smoothstep, unit
from ..light import STUDIO      # watts per square unit of distance for a level of 1.0

# ------------------------------------------------------------------------------------------------- constants

CELL = 2.7                    # across the flats: 5.4 mm
DEPTH = 5.5                   # a worker cell is about 11 mm deep
SPACING = 17.5                # comb centre to comb centre, 35 mm
STATES = ("empty", "egg", "larva", "pollen", "nectar", "honey", "capped_honey", "capped_brood", "construction")
S = {n: i for i, n in enumerate(STATES)}

WAX_NEW, WAX_MID, WAX_OLD = "#fbf3dc", "#f0d68e", "#d6a546"
CAP_HONEY, CAP_BROOD = "#fff4d2", "#b88a4e"
POLLEN = ("#f2c81e", "#ee8a1c", "#9c4a24", "#8a8a34", "#8d7f96", "#f4dd7a")   # yellow, orange, red-brown, olive,
POLLEN_WEIGHTS = (0.30, 0.24, 0.14, 0.12, 0.10, 0.10)                           # purple-grey, pale straw
HONEY, NECTAR = "#f58a08", "#fff0b4"
GRUB = "#fff8ea"

# ------------------------------------------------------------------------------------------------- seeded noise


def vnoise(x, z, seed, scale=10.0, octaves=3):
    """Smooth value noise in 0..1 (mean 0.5) of sheet positions; a pure function of (x, z, seed)."""
    x, z = np.asarray(x, np.float64), np.asarray(z, np.float64)
    out, amp, tot = np.zeros(np.broadcast(x, z).shape), 1.0, 0.0
    for o in range(octaves):
        T = np.random.default_rng([*(int(v) for v in np.atleast_1d(seed)), 9151, o]).random((64, 64))
        u, v = x / scale * 2 ** o + 17.3 * o, z / scale * 2 ** o - 9.1 * o
        iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        fu, fv = u - iu, v - iv
        fu, fv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
        a, b = T[iu % 64, iv % 64], T[(iu + 1) % 64, iv % 64]
        c, d = T[iu % 64, (iv + 1) % 64], T[(iu + 1) % 64, (iv + 1) % 64]
        out += amp * ((a * (1 - fu) + b * fu) * (1 - fv) + (c * (1 - fu) + d * fu) * fv)
        tot += amp
        amp *= 0.5
    return out / tot


# ------------------------------------------------------------------------------------------------- state maps
# A region is a function (x, z) -> signed distance-like value in units, negative inside.


def ellipse(cx, cz, rx, rz):
    return lambda x, z: (np.hypot((x - cx) / rx, (z - cz) / rz) - 1.0) * min(rx, rz)


def box(x0, x1, z0, z1):
    return lambda x, z: np.maximum(np.maximum(x0 - x, x - x1), np.maximum(z0 - z, z - z1))


def band(z0, z1):
    """Everything between two heights."""
    return lambda x, z: np.maximum(z0 - z, z - z1)


def arch(cx, cz, rx, rz, thick):
    """A band of `thick` units arched over the ellipse (cx, cz, rx, rz): the upper half of a ring around it."""
    inner = ellipse(cx, cz, rx, rz)
    return lambda x, z: np.maximum(np.abs(inner(x, z) - thick / 2) - thick / 2, (cz - rz * 0.35) - z)


def outside(region):
    return lambda x, z: -region(x, z)


def both(a, b):
    return lambda x, z: np.maximum(a(x, z), b(x, z))


def state_map(regions, default="empty", seed=0, ragged=1.6, grain=9.0):
    """A state map from regions, later ones painted over earlier ones.

    regions: [(region, states)] or [(region, states, ragged)]; states is a state name or {name: weight} for a
    seeded mix per cell. Each border wanders by `ragged` units of smooth seeded noise (grain = its wavelength).
    Returns fn(x, z) -> int array of indices into STATES.
    """
    def fn(x, z):
        x, z = np.asarray(x, np.float64), np.asarray(z, np.float64)
        st = np.full(x.shape, S[default], np.int8)
        for k, reg in enumerate(regions):
            region, states = reg[0], reg[1]
            rag = reg[2] if len(reg) > 2 else ragged
            d = region(x, z) + rag * (vnoise(x, z, [seed, k], grain) - 0.5) * 2.4
            if isinstance(states, str):
                pick = np.full(x.shape, S[states], np.int8)
            else:
                names = sorted(states)
                w = np.array([states[n] for n in names], np.float64)
                u = np.random.default_rng([int(seed), 77, k]).random(x.shape)
                pick = np.array([S[n] for n in names], np.int8)[np.searchsorted(np.cumsum(w / w.sum()), u).clip(0, len(names) - 1)]
            st = np.where(d < 0, pick, st)
        return st
    return fn


def natural_map(width, height, seed=0, brood=(0.0, -0.58, 0.30, 0.26), pollen=5.0, nectar=9.0, capped=0.22):
    """The classic arrangement on a sheet `width` x `height` (top edge at z = 0): a brood nest (capped brood in the
    middle, then larvae, then eggs toward its rim), a band of pollen arched over it, open nectar and honey above
    that, and capped honey under the ceiling. brood = (centre x, centre z, radius x, radius z) as fractions of the
    width and height; pollen and nectar are band thicknesses in units; capped is the capped-honey share of the
    height."""
    cx, cz, rx, rz = brood[0] * width, brood[1] * height, brood[2] * width, brood[3] * height
    nest = lambda k: ellipse(cx, cz, rx * k, rz * k)
    return state_map([
        (band(-1e6, 1e6), {"honey": 0.86, "nectar": 0.14}),
        (band(-capped * height, 1e6), {"capped_honey": 0.93, "honey": 0.07}, 3.0),
        (band(-1e6, cz - rz * 0.2), {"empty": 0.6, "nectar": 0.4}),
        (arch(cx, cz, rx, rz, pollen + nectar), {"nectar": 0.8, "honey": 0.1, "empty": 0.1}),
        (arch(cx, cz, rx, rz, pollen), {"pollen": 0.9, "empty": 0.1}),
        (nest(1.0), {"egg": 0.8, "empty": 0.2}),
        (nest(0.78), {"larva": 0.92, "empty": 0.08}),
        (nest(0.48), {"capped_brood": 0.94, "larva": 0.06}),
    ], default="empty", seed=seed)


def stores_map(xc, width, length, seed=0, capped=6.0, brood=(-0.6, 0.4, 0.2), pollen=7.0, nectar=8.0):
    """A sheet given mostly to stores, in units of the sheet's own x and z (top edge at z = 0), centred on x = xc:
    honey and some nectar, pale capped honey under the ceiling (`capped` units deep), and a small brood nest with
    pollen arched over it, `pollen` units thick, and nectar over that, `nectar` more. brood = (centre z as a share
    of `length`, half width as a share of `width`, half height as a share of `length`)."""
    cz, rx, rz = brood[0] * length, brood[1] * width, brood[2] * length
    nest = lambda k: ellipse(xc, cz, rx * k, rz * k)
    return state_map([
        (band(-1e6, 1e6), {"honey": 0.8, "nectar": 0.2}),
        (band(-capped, 1e6), {"capped_honey": 0.95, "honey": 0.05}, 2.4),
        (band(-1e6, cz - rz * 0.3), {"empty": 0.5, "nectar": 0.3, "pollen": 0.2}),
        (arch(xc, cz, rx, rz, pollen + nectar), {"nectar": 0.75, "honey": 0.15, "empty": 0.1}),
        (arch(xc, cz, rx, rz, pollen), {"pollen": 0.92, "empty": 0.08}),
        (nest(1.0), {"egg": 0.6, "larva": 0.2, "empty": 0.2}),
        (nest(0.8), {"larva": 0.92, "empty": 0.08}),
        (nest(0.5), {"capped_brood": 0.94, "larva": 0.06}),
    ], default="empty", seed=seed)


def laying_map(tail, mid, seed=0, nest=(15.0, 11.5), eggs=(7.0, 6.0), empty=1.7, stores=15.5, capped=5.2):
    """The brood comb round a queen laying, in units of the sheet's own x and z (top edge at z = 0): the cell under
    the end of her abdomen (`tail`, (x, z)) is empty (`empty` units round it), the cells round it hold new eggs
    (an ellipse of half axes `eggs`), then young larvae round her middle (`mid`, (x, z); half axes `nest`), then
    capped brood; capped honey under the ceiling (`capped` units deep), and stores (pollen, honey, nectar) from
    `stores` units on the -x side of her middle."""
    return state_map([
        (band(-1e6, 1e6), {"capped_brood": 0.8, "larva": 0.15, "empty": 0.05}),
        (box(-1e6, mid[0] - stores, -1e6, 1e6), {"pollen": 0.55, "honey": 0.3, "nectar": 0.15}, 1.2),
        (band(-capped, 1e6), {"capped_honey": 0.9, "honey": 0.1}, 0.8),
        (ellipse(mid[0], mid[1], *nest), {"larva": 0.78, "egg": 0.14, "empty": 0.08}, 1.0),
        (ellipse(tail[0], tail[1], *eggs), {"egg": 0.72, "empty": 0.28}, 0.8),
        (ellipse(tail[0], tail[1], empty, empty), "empty", 0.0),
    ], default="empty", seed=seed)


# ------------------------------------------------------------------------------------------------- the lattice

_A30 = np.radians(30.0 + 60.0 * np.arange(6))          # corner k of a pointy-top hexagon
_CORNER = np.stack([np.cos(_A30), np.sin(_A30)], 1)


def _neighbours(A, fill):
    """Values of a (rows, cols) array at the six neighbours E, NE, NW, W, SW, SE of every cell (rows run downward,
    odd rows are shifted half a cell to +x). Corner k of a cell is shared with neighbours k and k + 1."""
    Pd = np.pad(A, 1, constant_values=fill)
    nj, ni = A.shape
    j, i = np.mgrid[0:nj, 0:ni]
    odd = j & 1
    offs = ((0, 1), (-1, odd), (-1, odd - 1), (0, -1), (1, odd - 1), (1, odd))
    return np.stack([Pd[j + 1 + dj, i + 1 + di] for dj, di in offs])


def _euler_xyz(R):
    """(N, 3, 3) rotation matrices -> (N, 3) XYZ eulers in radians (R = Rz Ry Rx), as the instancer expects."""
    return np.stack([np.arctan2(R[:, 2, 1], R[:, 2, 2]), -np.arcsin(np.clip(R[:, 2, 0], -1, 1)),
                     np.arctan2(R[:, 1, 0], R[:, 0, 0])], 1)


def lobe(width, height, seed=0, power=2.6, wobble=0.07, lobes=3.0):
    """The default free outline of a hanging sheet: full width under the ceiling, rounding in to an irregular
    lower edge. Returns shape(x, z) -> bool."""
    ph = np.random.default_rng([int(seed), 41]).uniform(0, 2 * np.pi, 3)

    def shape(x, z):
        u = np.clip(np.abs(2 * x / width), 0, 1)
        low = -height * (1 - u ** power) ** (1 / power)
        low = low * (1 - wobble * (1 + np.sin(lobes * np.pi * x / width + ph[0]))
                     - 0.5 * wobble * (1 + np.sin(2.3 * lobes * np.pi * x / width + ph[1])))
        return (np.abs(x) < width / 2) & (z > low)
    return shape


# ------------------------------------------------------------------------------------------------- materials


def _glow_value(N):
    v = N.new("ShaderNodeValue", name="hive.glow", label="hive.glow")
    v.outputs[0].default_value = 0.0
    return v.outputs[0]


def set_glow(strength):
    """Make every comb seem to glow from within (emission in the cells, strongest at the floors). 0 turns it off."""
    for m in bpy.data.materials:
        n = m.node_tree.nodes.get("hive.glow") if m.node_tree else None
        if n is not None:
            n.outputs[0].default_value = strength


def mat_wax(name="hive.wax", sss=0.7, sss_scale=0.3, rough=0.4):
    """Beeswax: colour from the mesh's 'age' (pale cream new comb to deep gold old comb), subsurface scattering so
    thin walls and rims glow, deeper and warmer toward the cell floor ('deep'), and the 'hive.glow' emission."""
    m, N = kit.material(name)
    age, deep = N.attr("age"), N.attr("deep")
    col = N.ramp(age, [(0.0, lin(WAX_NEW)), (0.55, lin(WAX_MID)), (1.0, lin(WAX_OLD))])
    co = N.new("ShaderNodeTexCoord").outputs["Object"]
    mottle = N.noise(0.22, 3.0, 0.6, vector=co)
    hsv = N.new("ShaderNodeHueSaturation", inputs={"Color": col, "Hue": 0.5, "Saturation": 1.0})
    N.set(hsv, "Value", N.math("MULTIPLY", N.math("ADD", 0.86, N.math("MULTIPLY", mottle, 0.28)),
                               N.math("ADD", 0.94, N.math("MULTIPLY", N.attr("rnd"), 0.12))))
    col = N.mix(N.math("MULTIPLY", deep, 0.7), hsv.outputs[0], lin("#7a4a18"))
    p = N.principled(**{"Base Color": col, "Roughness": rough, "Specular IOR Level": 0.45,
                        "Subsurface Weight": sss, "Subsurface Radius": (1.0, 0.7, 0.4), "Subsurface Scale": sss_scale})
    N.set(p, "Normal", N.bump(N.noise(5.0, 3.0, 0.6, vector=co), 0.12, 0.03))
    N.set(p, "Emission Color", lin("#ff9a1e"))
    patchy = N.math("ADD", 0.5, N.math("MULTIPLY", N.noise(0.035, 2.0, 0.5, vector=co), 1.0))
    N.set(p, "Emission Strength", N.math("MULTIPLY", N.math("MULTIPLY", _glow_value(N), patchy), N.math("ADD", 0.25, deep)))
    N.output(p)
    return m


def mat_cap(name="hive.cap"):
    """Wax lids: colour per lid from the instancer's 'tint'; a little wrinkled."""
    m, N = kit.material(name)
    tint = N.new("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name="tint").outputs["Color"]
    co = N.new("ShaderNodeTexCoord").outputs["Object"]
    p = N.principled(**{"Base Color": tint, "Roughness": 0.5, "Specular IOR Level": 0.35, "Subsurface Weight": 0.6,
                        "Subsurface Radius": (1.0, 0.55, 0.25), "Subsurface Scale": 0.25})
    N.set(p, "Normal", N.bump(N.noise(3.2, 3.0, 0.65, vector=co), 0.3, 0.05))
    N.set(p, "Emission Color", lin("#ff9a1e"))
    N.set(p, "Emission Strength", N.math("MULTIPLY", _glow_value(N), 0.4))
    N.output(p)
    return m


def mat_liquid(name, color, density, ior=1.47, rough=0.03, body=0.0, body_color=None, clear=True):
    """Nectar and honey. clear=True: a refracting surface over a volume that absorbs light with depth (`density`
    per unit toward `color`), mixed with a share `body` of cloudy subsurface colour so it glows in dim light; light
    and shadow rays pass through the surface so the wax under it stays lit. clear=False: a cheap glossy stand-in
    for far sheets."""
    m, N = kit.material(name)
    col = lin(color)
    cloudy = N.principled(**{"Base Color": lin(body_color or color), "Roughness": rough + 0.05, "Coat Weight": 1.0,
                             "Coat Roughness": rough, "Specular IOR Level": 0.6, "Subsurface Weight": 1.0,
                             "Subsurface Radius": (1.0, 0.45, 0.12), "Subsurface Scale": 0.9})
    N.set(cloudy, "Emission Color", lin("#ff8a10"))
    N.set(cloudy, "Emission Strength", N.math("MULTIPLY", _glow_value(N), 0.5))
    o = N.new("ShaderNodeOutputMaterial")
    if not clear:
        N.set(o, "Surface", cloudy.outputs[0])
        return m
    glass = N.new("ShaderNodeBsdfGlass", inputs={"Color": (1, 1, 1, 1), "Roughness": rough, "IOR": ior})
    surf = N.new("ShaderNodeMixShader", inputs={0: body, 1: glass.outputs[0], 2: cloudy.outputs[0]})
    through = N.new("ShaderNodeBsdfTransparent", inputs={"Color": (1, 1, 1, 1)})
    lp = N.new("ShaderNodeLightPath")
    passing = N.math("MAXIMUM", lp.outputs["Is Shadow Ray"], lp.outputs["Is Diffuse Ray"])
    N.set(o, "Surface", N.new("ShaderNodeMixShader", inputs={0: passing, 1: surf.outputs[0], 2: through.outputs[0]}).outputs[0])
    N.set(o, "Volume", N.new("ShaderNodeVolumeAbsorption", inputs={"Color": col, "Density": density}).outputs[0])
    return m


def mat_pollen(name="hive.pollen"):
    """Packed pollen: matte and grainy, one colour per cell from the instancer's 'tint'."""
    m, N = kit.material(name)
    tint = N.new("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name="tint").outputs["Color"]
    co = N.new("ShaderNodeTexCoord").outputs["Object"]
    grain = N.noise(7.0, 2.0, 0.7, vector=co)
    hsv = N.new("ShaderNodeHueSaturation", inputs={"Color": tint, "Hue": 0.5, "Saturation": 1.0})
    N.set(hsv, "Value", N.math("ADD", 0.8, N.math("MULTIPLY", grain, 0.4)))
    p = N.principled(**{"Base Color": hsv.outputs[0], "Roughness": 0.95, "Specular IOR Level": 0.1, "Sheen Weight": 0.3,
                        "Subsurface Weight": 0.25, "Subsurface Radius": (1.0, 0.6, 0.3), "Subsurface Scale": 0.15})
    N.set(p, "Normal", N.bump(grain, 0.7, 0.05))
    N.output(p)
    return m


def materials(prefix="hive"):
    """The set's materials, made once per scene and shared by every sheet: wax, cap, pollen, honey and nectar (clear
    and the cheap far versions), grub (larvae and eggs), jelly, wood."""
    names = ("wax", "cap", "pollen", "honey", "nectar", "honey.far", "nectar.far", "grub", "jelly", "wood")
    if all(bpy.data.materials.get(f"{prefix}.{n}") for n in names):
        return {n: bpy.data.materials[f"{prefix}.{n}"] for n in names}
    return {
        "wax": mat_wax(f"{prefix}.wax"),
        "cap": mat_cap(f"{prefix}.cap"),
        "pollen": mat_pollen(f"{prefix}.pollen"),
        "honey": mat_liquid(f"{prefix}.honey", HONEY, 0.22, ior=1.49, rough=0.04, body=0.55, body_color="#ff8c0a"),
        "nectar": mat_liquid(f"{prefix}.nectar", NECTAR, 0.06, ior=1.35, rough=0.0, body=0.22, body_color="#fff2b0"),
        "honey.far": mat_liquid(f"{prefix}.honey.far", "#c96206", 0, rough=0.05, clear=False),
        "nectar.far": mat_liquid(f"{prefix}.nectar.far", "#f5c878", 0, rough=0.02, clear=False),
        "grub": kit.mat_soft(f"{prefix}.grub", GRUB, rough=0.2, sss=0.5, sss_radius=(0.9, 0.7, 0.5), sss_scale=0.1,
                             coat=0.8, spec=0.6, emission=(GRUB, 0.05)),
        "jelly": kit.mat_soft(f"{prefix}.jelly", "#fbf3dc", rough=0.08, sss=0.8, sss_radius=(1.0, 0.8, 0.5),
                              sss_scale=0.3, coat=1.0, spec=0.7),
        "wood": mat_wood(f"{prefix}.wood"),
    }


def mat_wood(name="hive.wood"):
    """The tree: reads the mesh's 'zone' (0 the hollow's wall: dark, fibrous, varnished with propolis; 1 a cut
    face: calm dark heartwood with the faintest rings; 2 bark outside)."""
    m, N = kit.material(name)
    zone = N.attr("zone")
    co = N.new("ShaderNodeTexCoord").outputs["Object"]
    mp = N.new("ShaderNodeMapping", inputs={"Scale": (1.0, 1.0, 0.12)})
    N.set(mp, "Vector", co)
    fibre = N.noise(0.3, 5.0, 0.62, vector=mp.outputs[0])
    broad = N.noise(0.03, 2.0, 0.5, vector=co)
    wall = N.ramp(fibre, [(0.25, lin("#1c110a")), (0.55, lin("#4a2c16")), (0.8, lin("#7a4a22"))])
    wall = N.mix(N.math("MULTIPLY", N.smooth(broad, 0.45, 0.75), 0.5), wall, lin("#5a2e10"))
    cut = N.mix(N.math("MULTIPLY", broad, 0.35), lin("#2c1b10"), lin("#3a2414"))
    bark = N.ramp(fibre, [(0.28, lin("#2b2119")), (0.5, lin("#5a4636")), (0.72, lin("#8a7663"))])
    is_cut = N.smooth(zone, 0.4, 0.6)
    is_bark = N.smooth(zone, 1.4, 1.6)
    is_cut.node.label, is_bark.node.label = "hive.zone.cut", "hive.zone.bark"     # for soften_wood
    col = N.mix(is_bark, N.mix(is_cut, wall, cut), bark)
    cutness = N.math("MULTIPLY", is_cut, N.math("SUBTRACT", 1.0, is_bark))
    rough = N.math("ADD", 0.62, N.math("MULTIPLY", cutness, 0.3))
    p = N.principled(**{"Base Color": col, "Roughness": rough, "Specular IOR Level": 0.3})
    N.set(p, "Normal", N.bump(fibre, N.math("SUBTRACT", 1.0, N.math("MULTIPLY", cutness, 0.97)), 2.0))
    N.output(p)
    return m


def soften_wood(material, spread=0.3):
    """Widen the borders between the zones of a mat_wood material (the hollow's wall, the cut face, the bark) by
    `spread` either side. The zone is a number on each vertex and the shader switches over 0.2 of it, which draws
    the meshing grid as a row of teeth along the edge of a cut seen close; a wider range makes that edge a soft
    band. The material is changed in place, so every object that uses it changes, and a second call widens again
    (two calls of 0.3 widen by 0.6 either side). Refuses a material without mat_wood's two zone switches. Returns
    the material."""
    nodes = material.node_tree.nodes if material.node_tree else []
    zones = [next((n for n in nodes if n.bl_idname == "ShaderNodeMapRange" and n.label == label), None)
             for label in ("hive.zone.cut", "hive.zone.bark")]
    if None in zones:
        raise ValueError(f"soften_wood: {material.name} is not a mat_wood material")
    for n in zones:
        lo, hi = n.inputs["From Min"].default_value, n.inputs["From Max"].default_value
        n.inputs["From Min"].default_value, n.inputs["From Max"].default_value = lo - spread, hi + spread
    return material


# ------------------------------------------------------------------------------------------------- cell contents


def _disc(radius, profile, rings=5, hexagon=True, skirt=0.0, seg=24):
    """A cell-filling cap seen from the mouth (local +Z out of the cell): a hexagon (or circle) of corner radius
    `radius`, height profile(rho, theta) with rho 0 centre .. 1 edge, and a skirt going down by `skirt`."""
    th = np.arange(seg) * 2 * np.pi / seg + np.pi / 6
    if hexagon:
        k = np.arange(seg) * 6 // seg
        f = (np.arange(seg) * 6 / seg) - k
        out = _CORNER[k] * (1 - f)[:, None] + _CORNER[(k + 1) % 6] * f[:, None]
    else:
        out = np.stack([np.cos(th), np.sin(th)], 1)
    rho = np.linspace(1.0, 0.0, rings + 1)[:-1]
    P = [np.c_[out * radius * r, profile(np.full(seg, r), th)] for r in rho]
    verts = np.concatenate(P + [np.array([[0.0, 0.0, float(profile(np.zeros(1), np.zeros(1))[0])]])])
    a = np.arange(seg)
    b = (a + 1) % seg
    quads = [np.stack([i * seg + a, i * seg + b, (i + 1) * seg + b, (i + 1) * seg + a], 1) for i in range(rings - 1)]
    tris = np.stack([(rings - 1) * seg + a, (rings - 1) * seg + b, np.full(seg, rings * seg)], 1)
    g = Geo(verts, np.concatenate(quads), tris)
    if skirt:
        n0 = len(g.verts)
        low = g.verts[:seg] - [0, 0, skirt]
        g = Geo(np.concatenate([g.verts, low]), np.concatenate([g.quads, np.stack([n0 + a, n0 + b, b, a], 1)]), g.tris)
    return g


def _plug(radius, profile, length, rings=5):
    """A closed hexagonal column of liquid: meniscus `profile` at local z = 0, the bottom at z = -length."""
    g = _disc(radius, profile, rings, skirt=length)
    seg = 24
    n0 = len(g.verts) - seg
    c = len(g.verts)
    a = np.arange(seg)
    tris = np.stack([n0 + (a + 1) % seg, n0 + a, np.full(seg, c)], 1)
    return Geo(np.concatenate([g.verts, [[0, 0, -length]]]), g.quads, np.concatenate([g.tris, tris]))


def _larva():
    """A curled white grub lying on its bed of brood food (local z = 0), the open side of the C toward +X."""
    n = 44
    u = np.linspace(0, 1, n)
    th = np.radians(28.0 + 304.0 * u)
    rc = 0.60 + 0.05 * np.sin(u * np.pi)
    fat = 0.24 + 0.2 * np.sin(np.clip(u * 1.08, 0, 1) * np.pi) ** 0.6
    rad = fat * (1.0 + 0.075 * np.cos(u * 2 * np.pi * 12.5))
    path = np.stack([rc * np.cos(th), rc * np.sin(th), rad * 0.96 + 0.06], 1)
    body = kit.tube(path, rad, sides=14, ref=(0, 0, 1))
    return body


def _sources(prefix, mats, wall, depth, far):
    """The instanced source meshes, built once per scene for a given wall thickness, depth and level of detail.
    Every one is in the cell's own frame: +Z out of the cell along its axis, +Y up the comb, the origin on the axis
    at the level the instance is placed (the `plan` in comb_sheet)."""
    key = f"{prefix}.src.{wall:.3f}.{depth:.2f}.{int(far)}"
    R = CELL / math.sqrt(3.0)
    inner = R - (wall / 2) / math.cos(math.pi / 6)
    have = {s: bpy.data.objects.get(f"{key}.{s}") for s in ("egg", "larva", "pool", "pollen", "nectar", "honey",
                                                               "capped_honey", "capped_brood")}
    if all(have.values()):
        return have
    hidden = bpy.context.scene.collection
    rng = np.random.default_rng([4721, int(far)])
    rings = 3 if far else 6

    def make(state, geo, mat):
        ob = geo.to_object(f"{key}.{state}", hidden, material=mat)
        ob.data.set_sharp_from_angle(angle=math.radians(50.0))
        return ob

    lumps = [(rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8), rng.uniform(0.25, 0.5), rng.uniform(0.08, 0.22))
             for _ in range(9)]

    def lumpy(r, t):
        x, y = r * np.cos(t) * inner, r * np.sin(t) * inner
        h = -0.12 * (1 - r ** 2)
        for lx, ly, lr, lh in lumps:
            h = h + lh * np.exp(-((x - lx) ** 2 + (y - ly) ** 2) / (2 * lr ** 2))
        return h

    ridges = rng.uniform(0, 2 * np.pi, 3)

    def lid(r, t):
        wr = 0.022 * np.sin(5 * r * np.cos(t - ridges[0]) + ridges[1]) + 0.018 * np.sin(8 * r * np.sin(t + ridges[2]))
        return -0.05 * (1 - r ** 2) + wr * (1 - r ** 4) - 0.09 * r ** 6

    out = {
        "egg": make("egg", kit.uv_sphere((0.22, 0.22, 0.7), 12, 8).transformed(kit.frame((0, 0, 0.62))), mats["grub"]),
        "pollen": make("pollen", _disc(inner + wall * 0.25, lumpy, rings, skirt=1.2), mats["pollen"]),
        # the meniscus of thin nectar climbs the walls; thick honey stands full with a soft bulge
        "nectar": make("nectar", _plug(inner + wall * 0.25, lambda r, t: (0.3 * r ** 2.5 - 0.3) / (0.45 * depth), 1.0, rings),
                       mats["nectar.far" if far else "nectar"]),
        "honey": make("honey", _plug(inner + wall * 0.25, lambda r, t: (0.12 * (1 - r ** 2) - 0.2 * r ** 8) / (0.95 * depth), 1.0, rings),
                      mats["honey.far" if far else "honey"]),
        "capped_honey": make("capped_honey", _disc(inner + 0.02, lid, rings, skirt=0.3), mats["cap"]),
        "capped_brood": make("capped_brood", _disc(inner + 0.02, lambda r, t: 0.42 * (1 - r ** 2.2) ** 0.8 - 0.04,
                                                   rings, skirt=0.3), mats["cap"]),
    }
    out["larva"] = make("larva", _larva(), mats["grub"])
    out["pool"] = make("pool", _disc(inner + wall * 0.25, lambda r, t: 0.06 * r ** 2 + 0.02, 3, skirt=0.3), mats["jelly"])
    for ob in out.values():
        kit.hide_source(ob)
    return out


# ------------------------------------------------------------------------------------------------- the sheet


@dataclass
class Sheet:
    """What comb_sheet returns. Per-cell arrays are for the BUILT cells, in a fixed order."""
    name: str
    root: object                 # the empty every part hangs from; move the sheet by moving it
    comb: object                 # the one wax mesh
    contents: dict               # state name -> [instancer objects], one per face that has the state
    x: np.ndarray                # cell centres in the sheet's plane
    z: np.ndarray
    state: np.ndarray            # index into STATES
    top: np.ndarray              # height of the rim above the midrib plane, per cell
    tilt: float
    warp: object = field(repr=False, default=None)

    def cells(self, state):
        """Indices of the cells in a state (by name)."""
        return np.flatnonzero(self.state == S[state])

    def nearest(self, x, z):
        return int(np.argmin((self.x - x) ** 2 + (self.z - z) ** 2))

    def _local(self, x, z, face, lift):
        i = self.nearest(x, z)
        p, n, up = self.warp(np.array([x]), np.array([z]))
        n = n[0] * face
        return p[0] + n * (self.top[i] + lift) + up[0] * math.tan(math.radians(self.tilt)) * self.top[i], n, up[0]

    def point(self, x, z, face=-1, lift=0.0):
        """World position `lift` units above the rims of the face (-1 looks along -Y, +1 along +Y) at sheet
        position (x, z)."""
        p, _, _ = self._local(x, z, face, lift)
        return kit.apply(np.array(self.root.matrix_world), p)

    def frame(self, x, z, face=-1, heading=0.0, lift=1.5, scale=1.0):
        """4 x 4 world matrix (numpy) for a bee standing on the face at (x, z): her back to the open air, facing
        `heading` degrees clockwise from straight up the comb as seen from outside. Set a bee root's matrix_world
        to it (core.to_matrix)."""
        p, n, up = self._local(x, z, face, lift)
        right = np.cross(up, n)
        h = math.radians(heading)
        fwd = up * math.cos(h) + right * math.sin(h)
        Rm = np.stack([np.cross(-fwd, n), -fwd, n], 1) * scale
        return np.array(self.root.matrix_world) @ kit.frame(p, Rm)


class Face:
    """One face of a comb sheet as a raster over the sheet's own (x, z), `step` units to a pixel: the built cell
    under a point (to within a step), whether the comb there has its full depth (rims at least `full` of the highest
    rim), and what the cell holds; and the plane of its rims in the world, for culling and for bees to stand on.
    face -1 looks along the sheet's -Y (toward a cut-away's viewer), +1 along +Y. The sheet's matrix is read once,
    here: update the view layer after placing it. seed: the fixed number per cell that chance() thins by. A Face
    is a shading.Occluder (hides), for crowd culling and for shading.shadow_share."""

    def __init__(self, sheet, seed=0, full=0.86, step=CELL / 3, face=-1):
        if face not in (-1, 1):
            raise ValueError(f"Face: face {face} is neither -1 nor 1")
        self.sheet, self.step, self.face = sheet, step, face
        self.x0, self.z0 = float(sheet.x.min()) - 3 * CELL, float(sheet.z.min()) - 3 * CELL
        self.size = (float(sheet.x.max()) + 3 * CELL - self.x0, float(sheet.z.max()) + 3 * CELL - self.z0)
        n = len(sheet.x)
        i = np.rint((sheet.x - self.x0) / step).astype(np.int64)
        j = np.rint((sheet.z - self.z0) / step).astype(np.int64)
        self.cell = np.full((int(self.size[0] / step) + 3, int(self.size[1] / step) + 3), -1, np.int64)
        for di, dj in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)):
            self.cell[i + di, j + dj] = np.arange(n)          # each cell's own centre is written last
        self.rim = float(sheet.top.max())
        self.full = sheet.top >= full * self.rim
        self.dice = np.random.default_rng([int(seed), 77]).random(n)
        self.M = np.array(sheet.root.matrix_world, np.float64)
        self.Mi = np.linalg.inv(self.M)
        self.normal = face * self.M[:3, 1]

    def index(self, x, z):
        """The index of the built cell under sheet points (x, z) (into the Sheet's per-cell arrays), or -1."""
        i = np.rint((np.asarray(x) - self.x0) / self.step).astype(np.int64)
        j = np.rint((np.asarray(z) - self.z0) / self.step).astype(np.int64)
        ok = (i >= 0) & (j >= 0) & (i < self.cell.shape[0]) & (j < self.cell.shape[1])
        return np.where(ok, self.cell[np.where(ok, i, 0), np.where(ok, j, 0)], -1)

    def built(self, x, z):
        return self.index(x, z) >= 0

    def deep(self, x, z):
        """True over built cells of full depth."""
        k = self.index(x, z)
        return (k >= 0) & self.full[np.maximum(k, 0)]

    def chance(self, x, z, thin):
        """True where a bee may stand when a crowd is thinned: thin = {state name: share of those cells kept}; cells
        in other states are all kept. Each cell's fate is fixed by the seed, so the same cells are kept every time."""
        k = np.maximum(self.index(x, z), 0)
        keep = np.ones(len(k))
        for s, v in thin.items():
            keep = np.where(self.sheet.state[k] == S[s], v, keep)
        return self.dice[k] < keep

    def holds(self, x, z, names):
        """True where the cell under a point is built and in one of the named states."""
        k = self.index(x, z)
        return (k >= 0) & np.isin(self.sheet.state[np.maximum(k, 0)], [S[n] for n in names])

    def flat(self, x, z):
        """World points on the plane of the face's highest rims (the sheet's bow left out): for culling."""
        x, z = np.asarray(x, np.float64), np.asarray(z, np.float64)
        return kit.apply(self.M, np.stack([x, np.full(x.shape, self.face * self.rim), z], -1))

    def local(self, points):
        """The sheet's own (x, z) of world points, their distance off the sheet's plane dropped: flat undone."""
        q = kit.apply(self.Mi, np.asarray(points, np.float64).reshape(-1, 3))
        return q[:, 0], q[:, 2]

    def stand(self, x, z):
        """World points on the rims themselves (Sheet.point), where a bee's feet go."""
        return np.array([self.sheet.point(float(a), float(b), self.face, 0.0) for a, b in zip(x, z)]).reshape(-1, 3)

    def hides(self, eye, points):
        """True for the world points this sheet keeps from `eye` (a camera or lamp on this face's side): the line
        from the eye crosses the plane of the rims over a built cell before it reaches the point."""
        eye = np.asarray(eye, np.float64)
        p0 = kit.apply(self.M, np.array([0.0, self.face * self.rim, 0.0]))
        d = np.asarray(points, np.float64).reshape(-1, 3) - eye
        t = ((p0 - eye) @ self.normal) / np.minimum(d @ self.normal, -1e-9)
        hit = kit.apply(self.Mi, eye + d * t[:, None])
        return (t > 0) & (t < 0.999) & self.built(hit[:, 0], hit[:, 2])


# The wax mesh comb_sheet builds, which thin_sheet reads back: per cell and face a block of WAX_BLOCK[far] vertices,
# WAX_RINGS[far] rings of six round the cell (rim outer, rim inner, a chamfer unless far, the floor) and the floor's
# centre, the -1 face's blocks first and then the +1 face's in the same cell order; its quads (between the rings,
# -1 face, +1 face, then the strips that close the sheet's edge) before its triangles (per cell and face a fan of
# WAX_FAN to the floor's centre, -1 face first).
WAX_RINGS = {False: 4, True: 3}
WAX_BLOCK = {far: 6 * rings + 1 for far, rings in WAX_RINGS.items()}
WAX_FAN = 6


def comb_sheet(name="comb", collection=None, width=90.0, height=60.0, shape=None, clip=None, states=None, age=0.72,
               seed=0, depth=DEPTH, wall=0.3, tilt=13.0, cell=CELL, taper=5, bow=1.2, wobble=0.2, far=False, attach=True,
               edge_new=1.0, matrix=None, parent=None, prefix="hive", bounds=None, faces=(-1, 1)):
    """One hanging comb sheet, cells on both faces of a midrib, as a single mesh plus instanced cell contents.

    width, height   size in units; the sheet spans x in [-width/2, width/2] and hangs from z = 0 down to -height
    shape(x, z)     -> bool: the free outline (default lobe(width, height, seed)); the sheet thins toward it over
                    `taper` cells, in new pale wax (edge_new 0..1), and its cells there are under construction
    clip(x, z)      -> bool: where cells may exist at all (wood, a cut-away); no thinning toward it. The default
                    clips at the ceiling, z <= 0
    states(x, z)    -> indices into STATES (state_map, natural_map); default natural_map(width, height, seed)
    age             0 pale new comb .. 1 old deep gold: a number, or a function (x, z) -> 0..1
    depth, wall     cell depth (true: 5.5) and wall thickness (true comb is 0.04; 0.3 reads)
    tilt            degrees the cells slope upward from the midrib to the mouth
    bow             units of slow seeded waviness out of the plane; wobble: units the rows wander in the plane
    far             cheaper level of detail: no chamfered rims, coarser contents, liquids without refraction
    attach          build the band of wax that joins the top edge to the ceiling ('<name>.attachment')
    bounds          (x0, x1, z0, z1) of the lattice when shape/clip are custom; default from width and height
    faces           the faces whose cells get their contents: (-1,) for a sheet seen from the -Y side only (the
                    wax is built on both faces whatever this says)
    matrix          4 x 4 placing the sheet (its root) in the world or under `parent`
    Returns a Sheet. Everything random comes from `seed`.
    """
    if not faces or any(f not in (-1, 1) for f in faces):
        raise ValueError(f"comb_sheet: faces {faces} must be taken from (-1, 1)")
    collection = collection or bpy.context.scene.collection
    mats = materials(prefix)
    rng = np.random.default_rng([int(seed), 1])
    shape = shape or lobe(width, height, seed)
    clip = clip or (lambda x, z: z <= 0.0)
    states = states or natural_map(width, height, seed)
    rowh = cell * math.sqrt(3.0) / 2
    R = cell / math.sqrt(3.0)
    tanT = math.tan(math.radians(tilt))
    x0, x1, z0, z1 = bounds or (-width / 2, width / 2, -height * 1.05, 0.0)
    pad = taper + 2
    nj, ni = int(math.ceil((z1 - z0) / rowh)) + 2 * pad, int(math.ceil((x1 - x0) / cell)) + 2 * pad
    jj, ii = np.mgrid[0:nj, 0:ni]
    CX = x0 + (ii - pad + 0.5 * (jj & 1)) * cell
    CZ = z1 - (jj - pad + 0.5) * rowh

    # ring = how many cells in from the free outline; the sheet's thickness follows it
    inside = shape(CX, CZ)
    ring = np.where(inside, 99, 0)
    for _ in range(taper + 5):
        ring = np.where(inside, np.minimum(ring, _neighbours(ring, 99).min(0) + 1), 0)
    grow = smoothstep(0.0, 1.0, (ring - 1) / max(taper - 1, 1))
    full = np.where(inside, 0.10 + 0.90 * grow, 0.0)
    built = inside & clip(CX, CZ)

    st = np.asarray(states(CX, CZ), np.int8)
    st = np.where((full < 0.8) & (st != S["empty"]), S["construction"], st)
    building = st == S["construction"]
    low = 0.16 + 0.5 * vnoise(CX, CZ, [seed, 5], 7.0)
    full = np.where(building & (ring > taper), full * low, full)
    full = full * (0.95 + 0.1 * vnoise(CX, CZ, [seed, 6], 14.0))
    mid = 0.3 * (0.4 + 0.6 * np.clip(full, 0, 1))                 # the midrib's half thickness
    T = np.where(inside, mid + depth * full, 0.15)                # rim level above the midrib plane, per cell
    Tn = _neighbours(T, 0.15)
    top_c = np.stack([(T + Tn[k] + Tn[(k + 1) % 6]) / 3 for k in range(6)], -1)      # per corner: shared by 3 cells
    built_n = _neighbours(built, False)

    if callable(age):
        A = np.clip(age(CX, CZ), 0, 1)
    else:
        A = age + 0.22 * (vnoise(CX, CZ, [seed, 7], 22.0) - 0.5)
        A = A + 0.12 * np.isin(st, (S["egg"], S["larva"], S["capped_brood"])) - 0.1 * (st == S["capped_honey"])
    fresh = 1 - smoothstep(taper * 0.5, taper + 2.5, ring.astype(float))
    A = np.clip(A * (1 - edge_new * fresh), 0, 1)
    A = np.where(building, np.minimum(A, 0.06), A)

    sel = np.flatnonzero(built.ravel())
    n = len(sel)
    cx, cz, mid_s, top_s = CX.ravel()[sel], CZ.ravel()[sel], mid.ravel()[sel], top_c.reshape(-1, 6)[sel]
    st_s, age_s, T_s = st.ravel()[sel], A.ravel()[sel], T.ravel()[sel]
    rnd = rng.random(n)

    # slow waviness of the whole sheet, and the frame that goes with it
    def warp(x, z):
        """Sheet-plane (x, z) -> position on the midrib surface, unit normal (toward +Y) and up tangent."""
        e = 0.5
        f = lambda a, b: bow * 2.0 * (vnoise(a, b, [seed, 8], 55.0, 2) - 0.5)
        y = f(x, z)
        dx, dz = (f(x + e, z) - f(x - e, z)) / (2 * e), (f(x, z + e) - f(x, z - e)) / (2 * e)
        nrm = unit(np.stack([-dx, np.ones_like(dx), -dz], -1))
        up = unit(np.stack([np.zeros_like(dz), dz, np.ones_like(dz)], -1))
        wx = wobble * 2.0 * (vnoise(x, z, [seed, 14], 12.0, 2) - 0.5)       # hand-built: no row is ruler-straight
        wz = wobble * 2.0 * (vnoise(x, z, [seed, 15], 12.0, 2) - 0.5)
        return np.stack([x + wx, y, z + wz], -1), nrm, up

    # ---- the wax mesh: per cell and face, rings of 6 (rim outer, rim inner, [chamfer], floor) and a floor centre
    # (as WAX_RINGS, WAX_BLOCK and WAX_FAN record it, for thin_sheet: change them with it)
    c30 = math.cos(math.pi / 6)
    ch = 0.0 if far else 0.09
    radii = [R, R - (wall / 2) / c30] + ([] if far else [R - (wall / 2 + ch) / c30]) + [R - (wall / 2 + ch + 0.07) / c30]
    alt = np.where(np.arange(6) % 2 == 0, 0.24, 0.0)[None, :]
    floor = np.minimum(mid_s[:, None] + alt, top_s - 0.04)
    apex = np.minimum(mid_s - np.minimum(0.15, 0.5 * mid_s), floor.min(1))
    jit = 0.18 * (vnoise(cx[:, None] + R * _CORNER[None, :, 0], cz[:, None] + R * _CORNER[None, :, 1], [seed, 9], 3.1, 2) - 0.5)
    rim = top_s + jit * np.clip(top_s / depth, 0, 1) * 2
    levels = [rim, rim] + ([] if far else [rim - np.minimum(0.13, 0.4 * (rim - floor))]) + [floor]
    deep = [0.0, 0.0] + ([] if far else [0.12]) + [1.0]
    nr = len(radii)
    per = nr * 6 + 1
    V = np.empty((2, n, per, 3))
    for r in range(nr):
        V[:, :, r * 6:(r + 1) * 6, 0] = cx[:, None] + radii[r] * _CORNER[None, :, 0]
        V[:, :, r * 6:(r + 1) * 6, 2] = cz[:, None] + radii[r] * _CORNER[None, :, 1]
        V[:, :, r * 6:(r + 1) * 6, 1] = levels[r]
    V[:, :, -1, 0], V[:, :, -1, 2], V[:, :, -1, 1] = cx, cz, apex
    w = V[..., 1].copy()
    pos, nrm, up = warp(V[..., 0].ravel(), V[..., 2].ravel())
    side = np.repeat([-1.0, 1.0], n * per)[:, None]
    P = pos + nrm * side * w.reshape(-1, 1) + up * tanT * w.reshape(-1, 1)

    k = np.arange(6)
    k1 = (k + 1) % 6
    cellq = np.concatenate([np.stack([r * 6 + k, r * 6 + k1, (r + 1) * 6 + k1, (r + 1) * 6 + k], 1) for r in range(nr - 1)])
    cellt = np.stack([(nr - 1) * 6 + k, (nr - 1) * 6 + k1, np.full(6, per - 1)], 1)
    base = (np.arange(n) * per)[:, None, None]
    q_front = (base + cellq[None]).reshape(-1, 4)                  # face -1: counter-clockwise seen from -Y
    t_front = (base + cellt[None]).reshape(-1, 3)
    q_back = (n * per + base + cellq[None, :, ::-1]).reshape(-1, 4)
    t_back = (n * per + base + cellt[None, :, ::-1]).reshape(-1, 3)
    # close the sheet's edge: a strip from the front rim to the back rim wherever a cell has no built neighbour
    open_edge = ~np.stack([built_n[(e + 1) % 6].ravel()[sel] for e in range(6)], 1)      # edge e joins corners e, e+1
    ci, ei = np.nonzero(open_edge)
    strip = np.stack([ci * per + ei, n * per + ci * per + ei, n * per + ci * per + (ei + 1) % 6, ci * per + (ei + 1) % 6], 1)
    geo = Geo(P, np.concatenate([q_front, q_back, strip]), np.concatenate([t_front, t_back]))
    deep_v = np.tile(np.concatenate([np.repeat(deep, 6), [1.0]]), 2 * n)
    geo.with_attr("deep", deep_v).with_attr("age", np.tile(np.repeat(age_s, per), 2))
    geo.with_attr("rnd", np.tile(np.repeat(rnd, per), 2))

    root = kit.empty(name, collection, parent, matrix)
    comb = geo.to_object(f"{name}.comb", collection, root, mats["wax"])
    comb.data.set_sharp_from_angle(angle=math.radians(42.0))

    # ---- what is in the cells
    src = _sources(prefix, mats, wall, depth, far)
    pos0, nrm0, up0 = warp(cx, cz)
    cosT, sinT = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    contents = {}
    roomy = (T_s - mid_s) > 0.75 * depth
    for face in (-1, 1):
        if face not in faces:
            continue
        fr = np.random.default_rng([int(seed), 2, face + 1])
        nf = nrm0 * face
        axis = nf * cosT + up0 * sinT
        upT = up0 * cosT - nf * sinT
        Rm = np.stack([np.cross(upT, axis), upT, axis], -1)       # columns: local X, Y, Z
        u1, u2, u3 = fr.random(n), fr.random(n), fr.random(n)
        tall = T_s - mid_s                                         # the cell's depth along the normal
        pollen_tint = np.array([lin(c) for c in POLLEN])[
            np.searchsorted(np.cumsum(POLLEN_WEIGHTS), u2).clip(0, len(POLLEN) - 1)]
        cap_h = np.array(lin(CAP_HONEY))[None, :] * (0.93 + 0.1 * u2[:, None])
        cap_b = np.array(lin(CAP_BROOD))[None, :] * (0.85 + 0.3 * u2[:, None]) * [1, 0.97 + 0.06 * u3[0], 0.95, 1]
        ones = np.ones(n)
        spin6 = np.floor(u3 * 6) * (np.pi / 3)
        # state: (source, level of the origin above the midrib plane, spin about the axis, scale xyz, tint)
        plan = {
            "egg": ("egg", mid_s - 0.08, u3 * 2 * np.pi, np.stack([ones, ones, 0.85 + 0.3 * u1], 1), None,
                    0.08 + 0.2 * u2),
            # a larva grows from a comma on the floor to a fat C that fills the cell, riding up on its bed of food
            "larva": ("larva", mid_s + 0.15 + tall * 0.34 * u1, u3 * 2 * np.pi, np.repeat((0.6 + 0.42 * u1)[:, None], 3, 1), None, None),
            "pool": ("pool", mid_s + 0.15 + tall * 0.34 * u1, 0 * u1, np.stack([ones, ones, ones], 1), None, None),
            "pollen": ("pollen", mid_s + tall * (0.5 + 0.35 * u1), spin6, np.stack([ones, ones, ones], 1), pollen_tint, None),
            "nectar": ("nectar", mid_s + tall * (0.38 + 0.27 * u1), 0 * u1, None, None, None),
            "honey": ("honey", mid_s + tall * (0.9 + 0.07 * u1), 0 * u1, None, None, None),
            "capped_honey": ("capped_honey", mid_s + tall - 0.07, spin6, np.stack([ones, ones, 0.7 + 0.6 * u1], 1), cap_h, None),
            "capped_brood": ("capped_brood", mid_s + tall - 0.05, spin6, np.stack([ones, ones, 0.75 + 0.5 * u1], 1), cap_b, None),
        }
        for key in ("egg", "larva", "pool", "pollen", "nectar", "honey", "capped_honey", "capped_brood"):
            source, level, spin, scale, tint, lean = plan[key]
            m = (st_s == S["larva" if key == "pool" else key]) & roomy
            if not m.any():
                continue
            if scale is None:                                      # a liquid column: stretch the unit plug to the floor
                scale = np.stack([ones, ones, (level - 0.1) / cosT], 1)
            cs, sn = np.cos(spin), np.sin(spin)
            Rz = np.zeros((n, 3, 3))
            Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = cs, -sn, sn, cs, 1.0
            if lean is not None:                                   # eggs lean a little off the axis
                Rz[:, 0, 2], Rz[:, 2, 0] = lean, -lean
            Rf = Rm @ Rz
            p = pos0 + axis * (level / cosT)[:, None]
            ob = kit.scatter(f"{name}.{key}.{'front' if face < 0 else 'back'}", src[source], p[m],
                             _euler_xyz(Rf[m]), scale[m], collection, root)
            if tint is not None:
                ob.data.attributes.new("tint", "FLOAT_COLOR", "POINT").data.foreach_set("color", tint[m].astype(np.float32).ravel())
            contents.setdefault(key, []).append(ob)

    if attach:
        _attachment(name, collection, root, mats, built, CX, CZ, warp, depth, seed)
    return Sheet(name, root, comb, contents, cx, cz, st_s, T_s, tilt, warp)


def _attachment(name, collection, root, mats, built, CX, CZ, warp, depth, seed):
    """The band of wax that fixes the sheet's top edge to the ceiling: a lumpy bead along the top row of cells,
    wide as the comb where it meets the wood."""
    cols = built.any(0)
    if not cols.any():
        return None
    topj = np.argmax(built, 0)
    i = np.flatnonzero(cols)
    x, z = CX[topj[i], i], CZ[topj[i], i] + CELL * 0.55
    order = np.argsort(x)
    x, z = x[order], z[order]
    geos = []
    start = 0
    for brk in list(np.flatnonzero(np.diff(x) > CELL * 1.6) + 1) + [len(x)]:      # one bead per run of columns
        xs, zs = x[start:brk], z[start:brk]
        start = brk
        if len(xs) < 3:
            continue
        m = max(8, len(xs) * 2)
        xi = np.linspace(xs[0] - CELL * 0.4, xs[-1] + CELL * 0.4, m)
        zi = np.interp(xi, xs, zs)
        zi = np.convolve(np.pad(zi, 2, mode="edge"), np.ones(5) / 5, "valid")
        pos, _, _ = warp(xi, zi)
        lump = vnoise(xi, zi, [seed, 12], 4.0, 2)
        rad = np.stack([depth * (1.06 + 0.12 * lump) + 0.3, CELL * (0.55 + 0.3 * lump)], 1)
        geos.append(kit.tube(pos, rad, sides=12, ref=(0, 1, 0)))
    if not geos:
        return None
    g = Geo.merge(geos)
    g.with_attr("age", 0.55 + 0.3 * vnoise(g.verts[:, 0], g.verts[:, 2], [seed, 13], 9.0))
    g.with_attr("deep", 0.0).with_attr("rnd", 0.5)
    return g.to_object(f"{name}.attachment", collection, root, mats["wax"])


def wax_join(sheet, x0, x1, top, seed=0, collection=None, name=None):
    """Where a comb seen close meets the wood, in place of the attachment's even bead (which reads as a pipe at that
    size): a band of wax along the sheet's top edge from x0 to x1 (the sheet's own x), flush with the ceiling at
    `top` units over the sheet's top edge and uneven below, where it runs down over the first cells in lumps,
    thinning toward its ends. In the sheet's wax material, under its root; named '<sheet>.join' unless `name`."""
    x = np.linspace(x0, x1, int((x1 - x0) / 0.45) + 2)
    lumps = (0.55 * vnoise(x, 0.0 * x, [seed, 1], 6.5, 2) + 0.3 * vnoise(x, 0.0 * x, [seed, 2], 2.3, 2)
             + 0.15 * vnoise(x, 0.0 * x, [seed, 3], 0.9, 1))
    half = 0.75 + 1.9 * np.clip((lumps - 0.3) / 0.4, 0.0, 1.0) ** 1.5                   # its half height
    half = half * (0.4 + 0.6 * smoothstep(0.0, 5.0, np.minimum(x - x0, x1 - x)))
    deep = sheet.top.max() * (1.05 + 0.1 * vnoise(x, 0.0 * x, [seed, 4], 3.0, 2)) + 0.3
    geo = kit.tube(np.stack([x, 0.0 * x, top - half], 1), np.stack([deep, half], 1), sides=16, ref=(0.0, 1.0, 0.0))
    geo.with_attr("age", 0.5 + 0.4 * vnoise(geo.verts[:, 0], geo.verts[:, 2], [seed, 5], 5.0))
    geo.with_attr("deep", 0.0).with_attr("rnd", 0.5)
    return geo.to_object(name or f"{sheet.name}.join", collection, sheet.root, sheet.comb.data.materials[0])


def ceiling(name="ceiling", collection=None, size=(160.0, 80.0), z=0.4, seed=0, parent=None, prefix="hive"):
    """A slab of the hollow's ceiling for a stand-alone sheet to hang from: rough dark wood, its underside at about
    `z`, `size` = (along the sheet, across it)."""
    def fn(u, v):
        x, y = (u - 0.5) * size[0], (v - 0.5) * size[1]
        h = 2.2 * (vnoise(x, y, [seed, 21], 16.0) - 0.5) + 0.8 * (vnoise(x * 6, y, [seed, 22], 9.0) - 0.5)
        return np.stack([x, y, z + h], -1)
    g = kit.grid(int(size[0] / 1.5) + 2, int(size[1] / 1.5) + 2, fn)
    g.quads = g.quads[:, ::-1]                                    # the visible side is the underside
    g.with_attr("zone", 0.0)
    return g.to_object(name, collection, parent, materials(prefix)["wood"])


# ------------------------------------------------------------------------------------------------- thinning the wax


def thinned(verts, quads, tris, attrs, cells, keep, face=-1):
    """A comb_sheet's wax mesh as arrays, without what a viewer on the `face` side (-1 or +1, as Face.face) never
    sees: kept are that face of the cells in the mask `keep` (one bool per built cell) and the strips that close the
    sheet's edge at those cells; the vertices nothing uses are left out and the faces re-indexed. The arrays are as
    comb_sheet builds them: per cell a block of vertices for face -1, then the same blocks again for face +1.
    Returns (verts, quads, tris, attrs)."""
    if face not in (-1, 1):
        raise ValueError(f"thinned: face {face} is neither -1 nor 1")
    keep = np.asarray(keep, bool)
    half = len(verts) // 2
    if len(keep) != cells or cells < 1 or len(verts) != 2 * half or half % cells:
        raise ValueError(f"thinned: {len(verts)} vertices are not two equal halves of {cells} cell blocks "
                         f"(keep has {len(keep)})")
    per = half // cells

    def wanted(faces):
        seen = faces < half if face < 0 else faces >= half
        return seen.any(1) & keep[(faces % half) // per].all(1)

    quads, tris = quads[wanted(quads)], tris[wanted(tris)]
    used = np.zeros(len(verts), bool)
    used[quads.ravel()] = True
    used[tris.ravel()] = True
    new = np.cumsum(used) - 1
    return verts[used], new[quads], new[tris], {k: np.asarray(v)[used] for k, v in attrs.items()}


def thin_sheet(sheet, keep, collection=None, face=-1):
    """Replace a sheet's wax ('<name>.comb') by its `face` side (-1 or +1, as the Face that `keep` was worked out on)
    over the cells in `keep` (see thinned): comb_sheet builds both faces of every cell, and of a sheet hanging behind
    another a viewer sees a strip of one face. The new mesh keeps the name, parent and material, is shaded smooth
    with no sharp edges, goes into `collection` (default the scene's) and is not in a hollow's '<name>.combs'.
    Sheet.comb is set to it and returned. Refuses a mesh that is not as comb_sheet built it (WAX_BLOCK, WAX_FAN:
    already thinned, or changed since)."""
    old = sheet.comb
    me = old.data
    cells = len(sheet.x)
    total = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", total)
    start = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", start)
    nq = int((total == 4).sum())
    nv = len(me.vertices)
    per = nv // (2 * cells) if cells else 0
    if (nv != 2 * cells * per or per not in WAX_BLOCK.values() or (total[:nq] != 4).any() or (total[nq:] != 3).any()
            or len(total) - nq != 2 * WAX_FAN * cells or (start != np.concatenate([[0], np.cumsum(total)[:-1]])).any()
            or any(me.attributes.get(a) is None for a in ("age", "deep", "rnd")) or len(keep) != cells):
        raise ValueError(f"thin_sheet: {old.name} is not the wax comb_sheet built for {cells} cells")
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    corner = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", corner)
    attrs = {}
    for name in ("age", "deep", "rnd"):
        attrs[name] = np.empty(nv, np.float32)
        me.attributes[name].data.foreach_get("value", attrs[name])
    geo = Geo(*thinned(co.reshape(-1, 3), corner[:nq * 4].reshape(-1, 4), corner[nq * 4:].reshape(-1, 3), attrs,
                       cells, keep, face))
    name, material = old.name, me.materials[0]
    bpy.data.objects.remove(old)
    bpy.data.meshes.remove(me)
    sheet.comb = geo.to_object(name, collection, sheet.root, material)
    return sheet.comb


# ------------------------------------------------------------------------------------------------- hive light

LIGHT = {
    # levels are fractions of a bright studio key; colours are linear RGB
    "glow": dict(key=0.50, key_color=(1.0, 0.80, 0.55), fill=0.12, fill_color=(1.0, 0.55, 0.25), back=0.35,
                 back_color=(1.0, 0.62, 0.26), ambient=0.02, ambient_color="#ff9d3c", glow=0.03, side=-0.45, shaft=0.0, haze=0.0,
                 shaft_color=(1.0, 0.80, 0.58), bark=0.0, spill=0.0, seen="#0d0704"),
    "dawn": dict(key=0.34, key_color=(1.0, 0.80, 0.56), fill=0.2, fill_color=(1.0, 0.55, 0.25), back=0.25,
                 back_color=(1.0, 0.62, 0.26), ambient=0.045, ambient_color="#ffa850", glow=0.02, side=-0.45, shaft=1.0, haze=1.0,
                 shaft_color=(1.0, 0.84, 0.68), bark=4.0, spill=1.0, seen=("#f9c9a2", "#f8e3c0")),
    "afternoon": dict(key=0.75, key_color=(1.0, 0.66, 0.30), fill=0.16, fill_color=(1.0, 0.46, 0.16), back=0.5,
                      back_color=(1.0, 0.55, 0.18), ambient=0.03, ambient_color="#ff8f2a", glow=0.05, side=-0.45, shaft=0.0, haze=0.0,
                      shaft_color=(1.0, 0.66, 0.30), bark=0.0, spill=0.0, seen="#120804"),
    "dance": dict(key=0.035, key_color=(1.0, 0.56, 0.24), fill=0.012, fill_color=(1.0, 0.45, 0.2), back=0.08,
                  back_color=(1.0, 0.5, 0.2), ambient=0.004, ambient_color="#ff8a30", glow=0.22, side=-0.45, shaft=0.0, haze=0.0,
                  shaft_color=(1.0, 0.7, 0.4), bark=0.0, spill=0.0, seen="#060302"),
}


def hive_world(ambient="#ff9d3c", strength=0.02, seen="#0d0704"):
    """The hive's surroundings: an even dim amber for every light path, and `seen` where the camera looks past the
    set: one colour, or (bottom, top) for a soft gradient up the picture."""
    w = bpy.data.worlds.new("hive")
    N = kit.Nodes(w.node_tree)
    a = N.new("ShaderNodeBackground", inputs={"Color": lin(ambient), "Strength": strength})
    if isinstance(seen, str):
        seen_col = lin(seen)
    else:
        win = N.new("ShaderNodeSeparateXYZ", inputs={0: N.new("ShaderNodeTexCoord").outputs["Window"]})
        seen_col = N.mix(N.smooth(win.outputs["Y"], 0.0, 1.0), lin(seen[0]), lin(seen[1]))
    b = N.new("ShaderNodeBackground", inputs={"Color": seen_col, "Strength": 1.0})
    cam = N.new("ShaderNodeLightPath").outputs["Is Camera Ray"]
    o = N.new("ShaderNodeOutputWorld")
    N.set(o, "Surface", N.new("ShaderNodeMixShader", inputs={0: cam, 1: a.outputs[0], 2: b.outputs[0]}).outputs[0])
    bpy.context.scene.world = w
    return w


def _shaft(entrance):
    """The dawn shaft's lamp for an entrance (Hollow.entrance): where it stands, outside and a little above the
    tunnel; the point it aims at, just inside the inner mouth; and its distance from the inner mouth."""
    e, o, r = np.asarray(entrance["position"]), np.asarray(entrance["out"]), entrance["radius"]
    away = 6.0 * r
    to_mouth = away + entrance.get("wall", 0.0)
    return e + o * to_mouth + np.array([0.0, 0.0, 1.0]) * 0.25 * away, e - o * 2.0 * r, to_mouth


def shaft_beam(entrance, length, strength, color, eye, collection=None, name="hive.beam"):
    """The dawn shaft made visible without a volume, for hive_light(haze=0): one see-through, faintly glowing sheet
    that holds the axis of the shaft's cone (_shaft) and is turned square to the line of sight from `eye`, as wide
    as the cone at every point along it. Its glow at a point is what a line of sight through an evenly glowing cone
    would gather there: most along the axis, none at the edge; it comes up over the first tenth of its `length`
    (units from the inner mouth of the entrance) and fades out toward the end. strength: as hive_light's haze. Seen
    by the camera only; it casts no shadow. The object and its material are named `name`."""
    src, inside, to_mouth = _shaft(entrance)
    r = entrance["radius"]
    axis = unit(inside - src)
    z0, z1 = to_mouth, to_mouth + length
    side = unit(np.cross(axis, src + axis * (z0 + z1) / 2 - np.asarray(eye, np.float64)))
    m, N = kit.material(name)
    xyz = N.new("ShaderNodeSeparateXYZ", inputs={0: N.new("ShaderNodeTexCoord").outputs["Object"]})
    z = xyz.outputs["Z"]
    wide = N.math("MULTIPLY", z, r / to_mouth)                                  # the cone's radius here
    rho = N.math("DIVIDE", N.math("ABSOLUTE", xyz.outputs["X"]), wide)
    chord = N.math("SQRT", N.math("MAXIMUM", N.math("SUBTRACT", 1.0, N.math("MULTIPLY", rho, rho)), 0.0))
    fade = N.math("MULTIPLY", N.math("SUBTRACT", 1.0, N.smooth(z, z0, z1)), N.smooth(z, z0, z0 + 0.1 * length))
    k = N.math("MULTIPLY", N.math("MULTIPLY", fade, chord), N.math("MULTIPLY", wide, strength * 0.017))
    glow = N.new("ShaderNodeEmission", inputs={"Color": (*color, 1.0), "Strength": k})
    film = N.new("ShaderNodeAddShader", inputs={0: glow.outputs[0], 1: N.new("ShaderNodeBsdfTransparent").outputs[0]})
    N.set(N.new("ShaderNodeOutputMaterial"), "Surface", film.outputs[0])
    zs = np.linspace(z0, z1, 2)
    verts = np.array([[sx * zz * r / to_mouth, 0.0, zz] for zz in zs for sx in (-1.0, 1.0)])
    ob = Geo(verts, [[0, 1, 3, 2]]).to_object(name, collection, material=m, smooth=False,
                                              matrix=kit.frame(src, np.stack([side, np.cross(axis, side), axis], 1)))
    ob.visible_shadow = ob.visible_diffuse = ob.visible_glossy = ob.visible_transmission = False
    return ob


def shaft_motes(entrance, length, count, seed=0, collection=None, name="hive.mote"):
    """Motes of dust in the dawn shaft: `count` tiny pale grains inside the shaft's cone (_shaft; hive_light's shaft
    lamp lights them), from just inside the entrance out to `length` units, more of them near the axis. The grain
    (a hidden source, and its material) is named `name`, the instancer `name` + 's'; it casts no shadow."""
    rng = np.random.default_rng([seed, 55])
    src, inside, to_mouth = _shaft(entrance)
    r = entrance["radius"]
    axis = unit(inside - src)
    z = to_mouth + 2.0 * r + (length - 2.0 * r) * rng.random(count) ** 0.8
    rho = 0.85 * rng.random(count) ** 0.75 * z * r / to_mouth
    a = rng.uniform(0.0, 2.0 * np.pi, count)
    pts = kit.apply(kit.frame(src, kit.basis_from(axis)), np.stack([rho * np.cos(a), rho * np.sin(a), z], 1))
    grain = kit.uv_sphere(1.0, 8, 5).to_object(name, collection, material=kit.mat_soft(name, "#fff1d8", rough=0.7))
    kit.hide_source(grain)
    ob = kit.scatter(f"{name}s", grain, pts, np.zeros((count, 3)), rng.uniform(0.07, 0.17, count), collection)
    ob.visible_shadow = False
    return ob


def _haze(origin, direction, to_mouth, radius, length, color, strength, collection=None):
    """The dawn beam made visible: a cone of faintly glowing air from the entrance into the hollow, brightest along
    its axis and fading with distance (an emission volume: no noise, and it casts no shadow)."""
    m, N = kit.material("hive.haze")
    co = N.new("ShaderNodeTexCoord").outputs["Object"]
    xyz = N.new("ShaderNodeSeparateXYZ", inputs={0: co})
    z = xyz.outputs["Z"]
    rad = N.math("SQRT", N.math("ADD", N.math("MULTIPLY", xyz.outputs["X"], xyz.outputs["X"]),
                                N.math("MULTIPLY", xyz.outputs["Y"], xyz.outputs["Y"])))
    rho = N.math("DIVIDE", rad, N.math("MULTIPLY", z, radius / to_mouth))
    core = N.math("SUBTRACT", 1.0, N.smooth(rho, 0.0, 0.85))
    fade = N.math("SUBTRACT", 1.0, N.smooth(z, to_mouth, to_mouth + length))
    k = N.math("MULTIPLY", N.math("MULTIPLY", core, fade), strength * 0.012)
    em = N.new("ShaderNodeEmission", inputs={"Color": (*color, 1.0), "Strength": k})
    o = N.new("ShaderNodeOutputMaterial")
    N.set(o, "Volume", em.outputs[0])
    z0, z1 = to_mouth * 0.35, to_mouth + length
    g = kit.tube(np.array([[0, 0, z0], [0, 0, z1]], float), np.array([z0, z1]) * radius / to_mouth * 1.02, sides=32,
                 ref=(1, 0, 0), round_start=False, round_end=False)
    return g.to_object("hive.haze", collection, material=m, matrix=kit.frame(origin, kit.basis_from(direction)))


def hive_light(preset="glow", target=(0.0, 0.0, 0.0), normal=(0.0, -1.0, 0.0), reach=60.0, entrance=None, level=1.0,
               collection=None, blockers=None, beam=None, **overrides):
    """Light the hive. Presets (LIGHT): 'glow' the dim warm amber hive glow; 'dawn' the glow, lower, plus dawn light
    through the entrance and on the bark outside; 'afternoon' a fuller late-afternoon amber; 'dance' nearly dark,
    the comb itself glowing (emission in the wax and honey, see set_glow).

    target      the point of interest (world); normal: the direction from the viewed comb face toward the viewer
    reach       distance of the lamps from the target, in units (their power scales with its square)
    entrance    a hollow's entrance (Hollow.entrance) for the dawn shaft; without one the shaft is left out
    blockers    a collection: the back lamp is shadowed only by these objects (the combs and the bees), so in a
                hollow it shines through the wood behind them. That links the lamp's shadow, and linked lamps gave
                two different pictures from one build across fresh processes: tools/deliver.py refuses a page
                with it, so a page leaves blockers out.
    level       multiplies every lamp; overrides: any key of the preset (key=0.4, glow=0.1, seen='#000000',
                side=0.45 to bring the key from the viewer's right instead of the left, ...)
    Lamps made, by name: 'hive.key' (soft, above and to one side), 'hive.fill' (low, from the other side, no
    highlights), 'hive.back' (behind the comb: the wax lights up from inside and bees get a rim), and for dawn
    'hive.shaft' (through the tunnel), 'hive.spill' (daylight scattered in from the mouth), 'hive.bark' (on the
    trunk outside) and the glowing beam 'hive.haze' (haze=0 leaves it out, beam=its length in units; shaft_beam
    and shaft_motes draw the beam without a volume, and dust in it).
    Also sets the world (hive_world) and the comb glow. Returns {name: lamp}.
    """
    L = {**LIGHT[preset], **overrides}
    t = np.asarray(target, np.float64)
    n = unit(np.asarray(normal, np.float64))
    up = np.array([0.0, 0.0, 1.0])
    right = unit(np.cross(up, n))
    hive_world(L["ambient_color"], L["ambient"] * level, L["seen"])
    set_glow(L["glow"] * level)
    P = STUDIO * reach ** 2 * level
    side = L["side"]
    out = {}
    if L["key"]:
        out["key"] = kit.area_light("hive.key", tuple(t + reach * unit(0.8 * n + 0.5 * up + side * right)), tuple(t),
                                    reach * 0.8, P * L["key"], L["key_color"], collection=collection)
    if L["fill"]:
        out["fill"] = kit.area_light("hive.fill", tuple(t + reach * unit(0.7 * n - 0.45 * up - 1.3 * side * right)), tuple(t),
                                     reach * 1.2, P * L["fill"], L["fill_color"], collection=collection, glossy=False)
    if L["back"]:
        out["back"] = kit.area_light("hive.back", tuple(t + reach * unit(-0.8 * n + 0.35 * up - 0.65 * side * right)), tuple(t),
                                     reach * 0.7, P * L["back"], L["back_color"], collection=collection)
        if blockers is not None:
            out["back"].light_linking.blocker_collection = blockers
    if entrance is not None and L["shaft"]:
        e, o, r = np.asarray(entrance["position"]), np.asarray(entrance["out"]), entrance["radius"]
        away = 6.0 * r
        src, inside, to_mouth = _shaft(entrance)
        lamp = bpy.data.lights.new("hive.shaft", "SPOT")
        lamp.energy = STUDIO * (away * 2.2) ** 2 * 10.0 * L["shaft"] * level
        lamp.color = L["shaft_color"]
        lamp.spot_size, lamp.spot_blend = 2.0 * math.atan(1.3 * r / away), 0.3
        lamp.shadow_soft_size = r * 0.35
        ob = kit.add_object("hive.shaft", lamp, collection)
        ob.location = tuple(src)
        kit.aim(ob, tuple(inside))
        out["shaft"] = ob
        if L["haze"]:
            out["haze"] = _haze(src, unit(inside - src), to_mouth, r, beam or reach * 0.6,
                                L["shaft_color"], L["haze"] * L["shaft"] * level, collection)
        if L["spill"]:              # daylight scattered in from the mouth: it rakes the wall and the nearest comb
            sp = bpy.data.lights.new("hive.spill", "POINT")
            sp.energy = STUDIO * (6.0 * r) ** 2 * 0.8 * L["spill"] * level
            sp.color, sp.shadow_soft_size = L["shaft_color"], r
            out["spill"] = kit.add_object("hive.spill", sp, collection)
            out["spill"].location = tuple(e - o * 1.2 * r)
        if L["bark"]:
            away_b = 10.0 * r + entrance.get("wall", 0.0)
            out["bark"] = kit.area_light("hive.bark", tuple(e + np.asarray(entrance.get("side", o)) * away_b + up * 4.0 * r),
                                         tuple(e), 8.0 * r, STUDIO * away_b ** 2 * L["bark"] * level, L["shaft_color"],
                                         collection=collection)
    return out


# ------------------------------------------------------------------------------------------------- the hollow


@dataclass
class Hollow:
    """What hollow() returns."""
    name: str
    root: object
    wood: object
    sheets: list                 # Sheet objects, nearest the viewer first
    entrance: dict               # position (the inner mouth, world), out (unit vector up the tunnel to the outside),
                                 # side (unit vector straight out through the wall), radius, wall (tunnel length)
    dance_floor: dict            # sheet (index), x, z (sheet coordinates), radius, point (world)
    cavity: object = field(repr=False, default=None)     # local points (N, 3) -> signed distance, negative inside


def hollow(name="hive", collection=None, half=(85.0, 55.0), height=120.0, wall=24.0, cut=None, sheets=5,
           spacing=SPACING, first=-8.0, comb_angle=0.0, entrance_angle=38.0, entrance_height=0.5, entrance_radius=8.0, entrance_turn=0.0,
           above=60.0, below=24.0, square=5.0, flare=0.14, burls=None, states=None, seed=0, depth=DEPTH, cell_wall=0.3, mesh=2.0, far_from=3,
           matrix=None, prefix="hive", faces=(-1, 1)):
    """A hollow in the trunk of an old tree, hung with parallel comb sheets.

    Its own axes: the origin at the middle of the hollow's floor, Z up, the entrance on the -X side, a cut-away
    viewer on -Y. half = the hollow's half width and half depth (x, y); height its height; wall the thickness of
    wood around it. The walls are rough (seeded flutes and bulges), the ceiling a dome the sheets hang from.

    cut             None for the whole trunk, or a y: everything in front of the plane y = cut is removed, wood and
                    comb, and the cut face is calm dark wood (the place for words). The bark of the trunk shows
                    past the cut face's left end, and the open sky past that
    sheets          how many, or a list of dicts, nearest first, each with any of: offset (the sheet's distance
                    from the hollow's axis along the sheets' normal), span (x0, x1 along the sheet), length (how
                    far it hangs), states (a state map in the sheet's own x and z; z = 0 at the hollow's top),
                    seed, age, far, depth, bow, taper, round (how square the lower corners are; 2 a half ellipse),
                    faces
    states          the state map of every sheet that brings none of its own; default natural_map on each
    spacing, first  centre-to-centre distance (17.5 leaves the true bee space) and the nearest sheet's offset
    comb_angle      degrees the sheets are turned about Z; 0 = parallel to the cut, their -1 faces to the viewer
    entrance_*      the round entrance: degrees round the wall from -X toward +Y, height as a fraction of the
                    hollow's, radius in units; turn = degrees its tunnel is swung toward +Y from straight out
                    through the wall (so a viewer in front can look up it to the daylight)
    above, below    how far the wood is built above the hollow's top and below its floor
    square          how boxy the hollow is in section: 2 an ellipsoid, 5 a flat ceiling with round shoulders
    flare           how much wider the trunk is above the hollow than beside it (a limb's shoulder); in a
                    cut-away this keeps the sky out of the top corners
    burls           round swellings on the outside of the trunk: [(degrees round the trunk, measured like the
                    entrance, height as a fraction of the hollow's, radius)]; default six seeded ones
    mesh            step of the wood's meshing grid, in units; far_from: sheets from this index use the cheap
                    level of detail
    faces           the faces of every sheet whose cells get their contents (comb_sheet): (-1,) for a cut-away
                    seen from in front, where the far faces never show
    The dance floor is the full-depth comb nearest the entrance, a little way in (Hollow.dance_floor).
    Returns a Hollow. Objects: '<name>.wood', '<name>.comb.<k>' (sheet roots), the collection '<name>.combs'.
    """
    collection = collection or bpy.context.scene.collection
    a, b = half
    H = height
    rng = np.random.default_rng([int(seed), 31])
    ph = rng.uniform(0, 2 * np.pi, 8)
    scale = min(a, b, H / 2)
    if burls is None:
        burls = [(rng.uniform(-180, 180), rng.uniform(0.05, 1.1), rng.uniform(0.5, 0.9) * wall) for _ in range(6)]
    knobs = [(np.array([-(a + wall * 0.8) * math.cos(math.radians(ang)), (b + wall * 0.8) * math.sin(math.radians(ang)), h * H]), r)
             for ang, h, r in burls]

    def cavity(p):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        r = np.hypot(x / a, y / b)
        zz = np.abs(z - H / 2) / (H / 2)
        d = ((r ** square + zz ** square) ** (1 / square) - 1.0) * scale
        th = np.arctan2(y / b, x / a)
        return d + 1.6 * np.sin(7 * th + z / 31 + ph[0]) + 1.0 * np.sin(13 * th - z / 19 + ph[1]) \
            + 2.0 * np.sin(z / 23 + 2 * th + ph[2]) * np.sin(3 * th + ph[3])

    def outer(p):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        th = np.arctan2(y / b, x / a)
        k = 1.0 + flare * smoothstep(0.84 * H, 1.02 * H, z)       # the trunk swells where a limb leaves above
        d = (np.hypot(x / ((a + wall) * k), y / ((b + wall) * k)) - 1.0) * (min(a, b) + wall)
        d = d + 2.2 * np.sin(9 * th + z / 40 + ph[4]) + 1.1 * np.sin(17 * th - z / 27 + ph[5]) \
            + 2.5 * np.sin(z / 33 + ph[6]) * np.sin(2 * th + ph[7])
        for c, r in knobs:
            d = kit.smin(d, np.linalg.norm(p - c, axis=1) - r, 0.35 * r)
        return d

    # the entrance: its inner mouth is where a ray from the hollow's axis meets the wall; the tunnel leaves from there
    phi = math.radians(entrance_angle)
    radial = np.array([-math.cos(phi), math.sin(phi), 0.0])
    ray = np.array([0.0, 0.0, entrance_height * H])[None, :] + np.linspace(0, a + b, 800)[:, None] * radial[None, :]
    mouth = ray[np.argmax(cavity(ray) > 0)]
    turn = phi + math.radians(entrance_turn)
    e_dir = np.array([-math.cos(turn), math.sin(turn), 0.0])
    e_start = mouth - e_dir * 1.5 * entrance_radius

    def tunnel(p):
        q = p - e_start
        s = np.maximum(q @ e_dir, 0.0)
        return np.linalg.norm(q - s[:, None] * e_dir, axis=1) - entrance_radius

    def wood(p):
        d = np.maximum(outer(p), -cavity(p))
        d = kit.smax(d, -tunnel(p), 3.0)
        # a smooth maximum: a sharp one leaves the cut's edges stair-stepped by the meshing grid
        return kit.smax(d, cut - p[:, 1], 0.8 * mesh) if cut is not None else d

    wide = (1.0 + flare) * (a + wall) + 8 + max([0.0] + [r for _, r in knobs])
    lo = [-wide, (cut - mesh * 1.5) if cut is not None else -(1.0 + flare) * (b + wall) - 8, -below]
    hi = [wide, b + 8 if cut is not None else (1.0 + flare) * (b + wall) + 8, H + above]
    geo = kit.surface_nets(lambda p: wood(p.astype(np.float64)).astype(np.float32), lo, hi, mesh, project=3)
    v = geo.verts
    zone = np.where(outer(v) > -1.5, 2.0, 0.0)
    if cut is not None:
        zone = np.where(np.abs(v[:, 1] - cut) < 0.3 * mesh, 1.0, zone)
    geo.with_attr("zone", zone)
    mats = materials(prefix)
    root = kit.empty(name, collection, matrix=matrix)
    wood_ob = geo.to_object(f"{name}.wood", collection, root, mats["wood"])

    # ---- the comb sheets
    t = math.radians(comb_angle)
    ex, ey, ez = np.array([math.cos(t), math.sin(t), 0.0]), np.array([-math.sin(t), math.cos(t), 0.0]), np.array([0.0, 0.0, 1.0])
    specs = sheets if not isinstance(sheets, int) else [{} for _ in range(sheets)]
    built = []
    for k, spec in enumerate(specs):
        sr = np.random.default_rng([int(seed), 32, k])
        off = spec.get("offset", first + k * spacing)
        origin = ey * off + ez * H
        # the chord of the hollow along this sheet, a little below the ceiling
        xs = np.linspace(-(a + b), a + b, 800)
        inside = cavity(origin[None, :] + xs[:, None] * ex[None, :] - ez[None, :] * 0.3 * H) < 0
        if not inside.any():
            continue
        c0, c1 = xs[inside][0], xs[inside][-1]
        x0, x1 = spec.get("span", (c0 - 2.0, c1 + 2.0))
        length = spec.get("length", H * sr.uniform(0.5, 0.82))
        xc, wd = (x0 + x1) / 2, (x1 - x0)
        free = lobe(wd * 1.04, length, int(seed) * 100 + k, power=spec.get("round", 4.5))
        s_seed = spec.get("seed", int(seed) * 100 + k)
        s_map = spec.get("states") or states or (
            lambda x, z, m=natural_map(wd, length * 0.95, s_seed), xc=xc: m(x - xc, z + 0.06 * H))

        def clip(x, z, origin=origin):
            p = origin[None, :] + x.reshape(-1, 1) * ex[None, :] + z.reshape(-1, 1) * ez[None, :]
            ok = cavity(p) < 1.2
            if cut is not None:
                ok &= p[:, 1] > cut + 0.5
            return ok.reshape(x.shape)

        sh = comb_sheet(f"{name}.comb.{k}", collection, shape=lambda x, z, f=free, xc=xc: f(x - xc, z),
                        clip=clip, states=s_map, age=spec.get("age", 0.74), seed=s_seed,
                        depth=spec.get("depth", depth), wall=cell_wall, far=spec.get("far", k >= far_from),
                        bow=spec.get("bow", 1.2), taper=spec.get("taper", 4), bounds=(x0, x1, -length * 1.06, 0.0), parent=root,
                        matrix=kit.frame(origin, np.stack([ex, ey, ez], 1)), prefix=prefix, faces=spec.get("faces", faces))
        built.append(sh)
    kit.receivers_collection(f"{name}.combs", [s.comb for s in built])

    bpy.context.view_layer.update()
    M = np.array(root.matrix_world)
    # the dance floor: full-depth comb close to the entrance, a little way in from it
    dance, best = {}, 1e9
    spot = mouth - radial * 0.3 * a - np.array([0.0, 0.0, 0.08 * H])
    for k, sh in enumerate(built):
        ok = sh.top > 0.85 * sh.top.max()
        Ms = np.array(sh.root.matrix_world)
        pts = kit.apply(np.linalg.inv(M) @ Ms, np.stack([sh.x, np.zeros_like(sh.x), sh.z], 1))
        d = np.where(ok, np.linalg.norm(pts - spot, axis=1), 1e9)
        i = int(np.argmin(d))
        if d[i] < best:
            best = d[i]
            dance = dict(sheet=k, x=float(sh.x[i]), z=float(sh.z[i]), radius=12.0, point=sh.point(float(sh.x[i]), float(sh.z[i])))
    entrance = dict(position=kit.apply(M, mouth), out=M[:3, :3] @ e_dir, side=M[:3, :3] @ radial, radius=entrance_radius,
                    wall=wall / max(math.cos(math.radians(entrance_turn)), 0.3))
    return Hollow(name, root, wood_ob, built, entrance, dance, cavity)
