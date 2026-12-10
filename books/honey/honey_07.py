"""HONEY-07, "Clover in the clover": a bee's-eye view among the white clover, 3200 x 1600.

    storybook3d render books/honey/honey_07.py --out HONEY-07.png          (8 threads, seed 0, the module's samples)

Left page: Clover on a white clover head, her fuzz dusted with yellow pollen, caught combing it back: a middle leg
at the round yellow pellet packed on the outside of her back leg (one on each back leg, nowhere else), a front leg
stopped in the air, her face turned up to the glass. Right page: the round lens of Rafi's red-handled magnifying
glass with one giant, gentle eye in it, looking across at her; beyond it only the soft shape of the boy and the soft
garden. The bottom band of both pages is dark, soft clover leaves, kept calm for the words.

How it is staged. The camera hovers a bee's length from Clover (the plane of focus) with a lens open enough that the
garden melts. A real boy's face that far behind a real glass would melt with it, so the giant is staged twice, each
copy placed along the camera's own lines of sight (a figure scaled about the camera looks the same and only its
sharpness changes):
  the eye    Rafi's head and his glass in miniature, the glass a little in front of the plane of focus. The lens is
             real glass: his eye sits inside its focal length and is seen enlarged, a little behind the glass, close
             to the plane of focus. This head is seen only through the lens (transmission rays). A small beamed
             lamp lights it; its eye mirrors nothing, its sparkle is painted on, and its eyelid, lash line and
             lashes are finer work added here.
  the giant  Rafi at his true size, far behind, seen only beside the lens: a soft shape.
The handle leaves the picture at the right edge before his hand. The words band is the clover's own leaves: a carpet
of them at their true size close under the lens, far out of focus, in the shade of a dandelion that stands beside
them out of the picture. Every number below can be overridden for a test with --set name=value; pixel positions are
on the 3200 x 1600 canvas.

build() sets the camera and the light, then runs the stages in order: _eye (first: meshing his head is the build's
largest passing need for memory), _garden, _clover (her flower and her, and the focus on her eyes), _giant, _middle
(the middle distance) and _carpet (the words band). --set <stage>=0 leaves a stage out (STAGES); with _clover left
out the focus stays on her plane and the middle distance's heads are all the plain kind.
"""
import dataclasses
import math

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import frame, light, shading
from storybook3d.cast import bee, child, eyes, props
from storybook3d.core import Geo, apply, lin3, rot, smoothstep, unit
from storybook3d.sets import flora, garden

SIZE = (3200, 1600)
SAMPLES = 64
ADAPTIVE_THRESHOLD = 0.01
WORDS = "bottom"
SPREAD = True
STAGES = ("eye", "garden", "clover", "giant", "middle", "carpet")
UP = np.array([0.0, 0.0, 1.0])
_key = {}

# where her toes stand on the flower head (her left side; x to her left, y to her back, in units)
FEET = {"front": (1.12, -1.22), "mid": (1.62, 0.12), "hind": (1.40, 1.78)}
# clover heads in the middle distance: pixel of the head's centre, distance from the camera (units), variant
MID_HEADS = ((1840, 960, 100.0, 0), (2120, 1015, 165.0, 1), (1300, 985, 190.0, 0), (120, 890, 135.0, 1),
             (2900, 1010, 220.0, 0))
# sunlit leaves behind her, the big green umbrellas: pixel of the leaf's middle, distance, spin and tilt toward the
# camera (degrees). The first three stand just behind the plane of focus, the rest farther off.
MID_LEAVES = ((1650, 975, 42.0, 15.0, 12.0), (2900, 990, 50.0, 130.0, 12.0), (150, 985, 46.0, 250.0, 12.0),
              (1150, 1010, 90.0, 310.0, 22.0), (2250, 1030, 84.0, 200.0, 24.0), (640, 1020, 120.0, 80.0, 26.0))
# the carpet of clover leaves close under the lens, each placed by the tip of the leaflet that grows away from us:
# the tip's column and row, its depth as a share of Clover's, that leaflet's tilt up from level and its turn to the
# right of straight ahead (degrees). The far row's tips are the soft rim over the words band.
NEAR_LEAVES = ((-150, 1036, 0.47, 12.0, 8.0), (430, 1002, 0.50, 14.0, -10.0), (1000, 1044, 0.46, 11.0, 14.0),
               (1560, 992, 0.49, 13.0, -4.0), (2130, 1040, 0.47, 12.0, 10.0), (2700, 1000, 0.50, 15.0, -12.0),
               (3300, 1038, 0.46, 11.0, 6.0),
               (140, 1082, 0.39, 13.0, -16.0), (730, 1090, 0.40, 12.0, 18.0), (1290, 1078, 0.38, 14.0, -8.0),
               (1850, 1088, 0.40, 12.0, 12.0), (2420, 1080, 0.39, 13.0, -14.0), (3020, 1092, 0.40, 12.0, 4.0),
               (300, 1215, 0.30, 13.0, 20.0), (1150, 1235, 0.29, 12.0, -18.0), (2050, 1220, 0.30, 14.0, 6.0),
               (2900, 1240, 0.29, 12.0, -6.0))


# ------------------------------------------------------------------------------------------------- small helpers


def _axes(z, up=UP):
    """3x3 frame looking back along z: columns x (to the right for someone looking down -z), y (up), z."""
    z = unit(z)
    y = unit(np.asarray(up, np.float64) - z * np.dot(up, z))
    return np.stack([np.cross(y, z), y, z], 1)


def _pixels(cam, px, py, depth):
    """World points `depth` units in front of the camera on canvas pixels (px, py): frame.to_world for arrays."""
    o, f, r, u = frame.basis(cam)
    t = cam.data.sensor_width / 2.0 / cam.data.lens
    x = (np.asarray(px, np.float64) - SIZE[0] / 2) / (SIZE[0] / 2) * t
    y = (SIZE[1] / 2 - np.asarray(py, np.float64)) / (SIZE[0] / 2) * t
    d = f + r * x[..., None] + u * y[..., None]
    return o + d * np.asarray(depth, np.float64)[..., None]


def _no_subsurface(objects):
    """Skin without light travelling under it. Seen this large, subsurface scattering rims the thin edges of the
    lids pale green; seen as a blur, it shows nothing. Materials that drive it from a texture (the eyeball) keep it."""
    for ob in objects:
        for slot in ob.material_slots:
            for n in slot.material.node_tree.nodes if slot.material else ():
                if n.type == "BSDF_PRINCIPLED" and not n.inputs["Subsurface Weight"].is_linked:
                    n.inputs["Subsurface Weight"].default_value = 0.0


def _seen_by(objects, camera=True, through_glass=True, shadow=True):
    """Which rays find these objects: the camera's own, those that have passed through glass, shadow rays. They
    never show in reflections or colour the light around them."""
    for ob in objects:
        ob.visible_camera, ob.visible_transmission, ob.visible_shadow = camera, through_glass, shadow
        ob.visible_diffuse = ob.visible_glossy = False


def _mat_glow(name, color, strength):
    """An even glow of one colour that Cycles does not sample as a lamp: bounced rays that meet it bring its light
    back (the tent round Rafi's eye)."""
    m, N = kit.material(name)
    N.output(N.new("ShaderNodeEmission", inputs={"Color": color, "Strength": strength}).outputs[0])
    m.cycles.emission_sampling = "NONE"
    return m


def _mat_clear_dome(name, ior):
    """A cornea that bends what is under it and mirrors nothing (light and shadow rays pass straight through)."""
    m, N = kit.material(name)
    bend = N.new("ShaderNodeBsdfRefraction", inputs={"Color": (1, 1, 1, 1), "Roughness": 0.0, "IOR": ior})
    clear = N.new("ShaderNodeBsdfTransparent", inputs={"Color": (1, 1, 1, 1)})
    lp = N.new("ShaderNodeLightPath")
    through = N.math("MAXIMUM", lp.outputs["Is Shadow Ray"], lp.outputs["Is Diffuse Ray"])
    N.output(N.new("ShaderNodeMixShader", inputs={0: through, 1: bend.outputs[0], 2: clear.outputs[0]}).outputs[0])
    return m


def _mat_lens(name, ior, radius):
    """The magnifying lens: real glass that bends what is behind it everywhere, but mirrors only on the side away
    from the handle (its own +Y), where a lens catches the sky. A mirror of the whole garden over the eye veils it."""
    m, N = kit.material(name)
    bend = N.new("ShaderNodeBsdfRefraction", inputs={"Color": (1, 1, 1, 1), "Roughness": 0.0, "IOR": ior})
    glass = N.new("ShaderNodeBsdfGlass", inputs={"Color": (1, 1, 1, 1), "Roughness": 0.0, "IOR": ior})
    y = N.new("ShaderNodeSeparateXYZ", inputs={0: N.new("ShaderNodeTexCoord").outputs["Object"]}).outputs["Y"]
    lens = N.new("ShaderNodeMixShader", inputs={0: N.smooth(y, 0.45 * radius, 0.95 * radius), 1: bend.outputs[0],
                                                2: glass.outputs[0]})
    clear = N.new("ShaderNodeBsdfTransparent", inputs={"Color": (1, 1, 1, 1)})
    lp = N.new("ShaderNodeLightPath")
    through = N.math("MAXIMUM", lp.outputs["Is Shadow Ray"], lp.outputs["Is Diffuse Ray"])
    N.output(N.new("ShaderNodeMixShader", inputs={0: through, 1: lens.outputs[0], 2: clear.outputs[0]}).outputs[0])
    return m


def _clock(off_axis, clock):
    """A direction off_axis degrees from +Z, at `clock` degrees round it from +X toward +Y."""
    a, c = math.radians(off_axis), math.radians(clock)
    return np.array([math.sin(a) * math.cos(c), math.sin(a) * math.sin(c), math.cos(a)])


# ------------------------------------------------------------------------------------------------- the eye in the glass
# The kit's face is made to be seen across a spread. Filling a quarter of a page, the eye needs finer work round the
# lids than the kit carries, and it is added here on the built figure. Seen this close and from below, the brow stands
# about six units proud of the eye, so the cut that opens the eye shows as a deep band above it: the kit's lash line
# and lashes sit part-way up that band instead of at the eye. Here the band is painted as the eyelid, in a warm skin
# tone that deepens toward the eye; the lash line and the lashes are rebuilt where the lid meets the eyeball; the
# facets of the mesh round the opening are smoothed; and the white is taken down into the lid's shade.


def _lid_line(rig, s, t, which, radius, nudge=0.0):
    """Points (in his own space) on an eye's upper or lower lid line at opening coordinate t (-1 the outer corner,
    +1 the nose side), on the sphere of `radius` about the eye; nudge moves them off the line, in radians of
    elevation (up is positive)."""
    up, lo = rig.lids(s, t)
    return apply(rig.F["head"], rig.lid_point(s, t, (up if which == "upper" else lo) + nudge, radius))


def _round_the_lids(head, rig, s, reach=8.5, turns=10):
    """Work on the built head round one eye's opening, in place.

    The faces of the cut that opens the eye are found by where they sit on the eye's own sphere: t across the
    opening, the elevation against the lid lines, the distance r from the eye's centre. Then
      the mesh's facets along the edges of the opening, which show as a saw edge this close, are relaxed;
      the upper face of the cut (the eyelid, from the eyeball out to the brow) is painted a skin tone that deepens
        toward the eye and fades out over the edge of the cut: the soft shade of a lid.
    Returns the skin's vertices just below the lower lid's edge (a cloud to root the lower lashes on)."""
    sx = 1.0 if s == "L" else -1.0
    me = head.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    col = np.empty(n * 4, np.float32)
    me.attributes["col"].data.foreach_get("color", col)
    co, col = co.reshape(-1, 3).astype(np.float64), col.reshape(-1, 4)
    F = rig.F[f"eye_{s}"]                                                           # x his left, y up, z out of the eye
    q = (co - F[:3, 3]) @ F[:3, :3]
    r = np.linalg.norm(q, axis=1)
    pick = np.flatnonzero(r < child.EYE_R + reach)
    q, r = q[pick], r[pick]
    t = np.arctan2(-sx * q[:, 0], q[:, 2]) / child.THM
    t = np.where(t > 0, t / child.NASAL, t)
    ph = np.arcsin(np.clip(q[:, 1] / np.maximum(r, 1e-6), -1, 1))
    up, lo = rig.lids(s, np.clip(t, -1.3, 1.3))
    gap = np.maximum(np.maximum(ph - up, lo - ph), np.maximum(np.abs(t) - 1.0, 0.0) * child.THM) * r   # + outside the opening

    # relax the facets near the faces and edges of the cut: each vertex toward the mean of its neighbours
    e = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", e)
    slot = np.full(n, -1, np.int64)
    slot[pick] = np.arange(len(pick))
    e = slot[e.reshape(-1, 2)]
    e = e[(e >= 0).all(1)]
    w = (0.6 * smoothstep(1.6, 0.6, np.abs(gap)) * smoothstep(child.EYE_R + reach - 0.5, child.EYE_R + reach - 2.0, r))[:, None]
    count = np.zeros(len(pick))
    np.add.at(count, e[:, 0], 1.0)
    np.add.at(count, e[:, 1], 1.0)
    p = co[pick].copy()
    for _ in range(turns):
        mean = np.zeros_like(p)
        np.add.at(mean, e[:, 0], p[e[:, 1]])
        np.add.at(mean, e[:, 1], p[e[:, 0]])
        p = p + w * (mean / np.maximum(count, 1.0)[:, None] - p)
    co[pick] = p
    me.vertices.foreach_set("co", co.astype(np.float32).ravel())

    # the eyelid: the upper face of the cut and its rounded edge, painted by depth
    lid = smoothstep(1.5, 0.1, (ph - up) * r) * smoothstep(-0.10, 0.10, ph - 0.5 * (up + lo)) * smoothstep(1.3, 0.95, np.abs(t))
    deep = smoothstep(child.EYE_R + 5.5, child.EYE_R + 0.5, r)[:, None]
    tone = lin3("#b47250") * (1 - deep) + lin3("#7c4634") * deep
    lid = (0.9 * lid)[:, None]
    col[pick, :3] = col[pick, :3] * (1 - lid) + tone * lid
    me.attributes["col"].data.foreach_set("color", col.ravel())
    below = (lo - ph) * r
    return p[(below > 0.2) & (below < 1.0) & (r > child.EYE_R + 1.5)]


def _lash_line(rig, s, material, parent, name):
    """The dark line of the lashes' roots where the upper lid meets the eyeball, smooth along the whole lid; round
    the inner corner and a little way back along the lower lid it thins into the pink of the corner (the kit's wet
    line takes over there). It also covers the line where the mesh of the lid meets the ball."""
    r = child.EYE_R + 0.75
    close = np.array([0.94, 0.97, 0.99, 0.998])                                     # the lids close steeply at the corner
    top = _lid_line(rig, s, np.concatenate([np.linspace(-0.97, 0.90, 44), close]), "upper", r, -0.012)
    low = _lid_line(rig, s, np.concatenate([close[::-1], np.linspace(0.90, 0.62, 6)]), "lower", r, 0.012)
    path = kit.polyline(np.concatenate([top, low]), 160)
    u = np.linspace(0.0, 1.0, len(path))
    upper = smoothstep(0.0, 0.08, u) * smoothstep(0.80, 0.64, u)                    # 1 along the upper lid, 0 from the corner on
    swell = 0.75 + 0.25 * np.sin(np.pi * np.clip(u / 0.72, 0, 1))                  # fullest over the middle of the lid
    wide = 0.16 + 0.50 * upper * swell + 0.22 * smoothstep(1.0, 0.9, u) * (1 - upper)
    tube = kit.tube(path, wide, 12)
    corner = smoothstep(0.74, 0.86, tube.attrs["along"][:, None])
    col = lin3("#1c120e") * (1 - corner) + lin3("#9a5f55") * corner
    return flora.paint(tube, col).to_object(name, None, parent, material)


def _lashes(rig, s, skin_below, rng, material, parent, name, upper=30, lower=8, length=3.4):
    """Eyelashes for one eye as hair curves. `upper` of them grow from the lash line where the upper lid meets the
    eyeball: out toward the viewer first, then curling up and sweeping toward the outer corner, longer there.
    `lower` short ones grow down and out from the skin of the lower lid at the outer corner. Lengths in his units."""
    sx = 1.0 if s == "L" else -1.0
    H, F = rig.F["head"], rig.F[f"eye_{s}"]
    centre, fwd = F[:3, 3], F[:3, 2]
    up_h, out_h = H[:3, 2], H[:3, 0] * sx
    t = np.linspace(-0.90, 0.78, upper) + rng.uniform(-0.02, 0.02, upper)
    roots = _lid_line(rig, s, t, "upper", child.EYE_R + 1.0, -0.014)
    radial = unit(roots - centre)
    dirs = unit(fwd * 0.70 + radial * 0.20 + out_h * (0.28 - 0.30 * t)[:, None] - up_h * 0.05)
    bend = up_h * 0.60 + out_h * (0.30 - 0.35 * t)[:, None]
    lens = length * (0.75 + 0.25 * np.clip(1 - t ** 2, 0, 1)) * (1.0 - 0.40 * t) * rng.uniform(0.9, 1.1, upper)
    tl = np.linspace(-0.90, -0.48, lower) + rng.uniform(-0.03, 0.03, lower)
    ideal = _lid_line(rig, s, tl, "lower", child.EYE_R + child.LID + 0.3, -0.02)
    low = np.array([skin_below[np.argmin(((skin_below - q) ** 2).sum(1))] for q in ideal])
    rl = unit(low - centre)
    roots = np.concatenate([roots, low - rl * 0.08])
    dirs = np.concatenate([dirs, unit(fwd * 0.50 + rl * 0.30 - up_h * 0.55 + out_h * 0.35)])
    bend = np.concatenate([bend, np.tile(-up_h * 0.10 + out_h * 0.40, (lower, 1))])
    lens = np.concatenate([lens, length * 0.55 * rng.uniform(0.7, 1.1, lower)])
    radius = np.concatenate([np.full(upper, 0.20), np.full(lower, 0.12)])
    return kit.hair_object(name, roots, dirs, lens, rng, None, parent, material, points=9, root_radius=radius,
                           tip_radius=radius * 0.15, bend=bend, jitter=0.05)


def _grey_the_white(material, shade):
    """The white of an eye, in the lid's shade: the pale stops of the eyeball material's colour ramps are multiplied
    by `shade`. A clean white this close is the brightest thing in the picture."""
    for n in material.node_tree.nodes:
        if n.type == "VALTORGB":
            for el in n.color_ramp.elements:
                if min(el.color[:3]) > 0.4:
                    el.color = (*(np.array(el.color[:3]) * shade).tolist(), el.color[3])


# ------------------------------------------------------------------------------------------------- the hero flower


def _floret(length, width, hood=True):
    """One white clover floret: base at the origin, growing along +Z, its upper side toward +Y. A slim keel that
    swells past the middle to a blunt tip turned a little up, with the folded banner petal lying close along its
    top. Returns the keel (with 'along', 0 base .. 1 tip) and the banner (with 'uvw'; or None)."""
    n = 20
    t = np.linspace(0.0, 1.0, n)
    rise = lambda q: 0.10 * length * q ** 2.2
    swell = lambda q: 0.34 + 0.66 * np.sin(np.pi * q ** 1.3) ** 0.75
    path = np.stack([np.zeros(n), rise(t), length * t], 1)
    keel = kit.tube(path, 0.5 * width * swell(t), 14, ref=(1.0, 0.0, 0.0))
    if not hood:
        return keel, None

    def banner(u, v):
        q = 0.40 + 0.63 * u                                                         # along the keel and just past its tip
        qk = np.minimum(q, 1.0)
        s = v - 0.5
        w = 1.04 * width * flora.round_tip(u)
        ridge = rise(qk) + 0.5 * width * swell(qk) + 0.035 * width + 0.10 * width * u ** 2
        return np.stack([s * w, ridge - 0.50 * np.abs(s) * w - 0.6 * w * s ** 2, length * q], -1)

    return keel, flora.solid(kit.grid(11, 7, banner), 0.045 * width)


def _clover_ball(seed, radius=4.2, count=190, hood=True):
    """A white clover flower head for a close look, centred on the origin: a ball of many slim florets, the lowest
    ones drooping and blushed, the crown's young ones short, tight and a little green. Returns the Geo (with
    'col')."""
    rng = np.random.default_rng([707, seed])
    dirs = kit.fib_sphere(count)
    dirs = dirs[dirs[:, 2] > -0.62]
    white, cream, green = lin3("#fffaf0"), lin3("#e9edc4"), lin3("#b9d184")
    geos = []
    for d in dirs:
        low = float(smoothstep(0.1, -0.6, d[2]))
        young = float(smoothstep(0.88, 0.995, d[2]))
        dd = unit(d + np.array([0.0, 0.0, -0.9]) * low + rng.normal(size=3) * 0.08)
        length = radius * 0.64 * rng.uniform(0.93, 1.07) * (1.0 - 0.14 * young)
        width = radius * 0.165 * rng.uniform(0.9, 1.1) * (1.0 - 0.10 * young)
        keel, hood_geo = _floret(length, width, hood)
        t = keel.attrs["along"][:, None]
        blush = low * rng.uniform(0.5, 1.0)
        tip = white * (1 - 0.30 * young) + green * 0.30 * young
        col = (cream * (1 - 0.5 * young) + green * 0.5 * young) * (1 - t) + tip * t
        col = col * (1 - blush) + (lin3("#d9b3a0") * (1 - t) + lin3("#f3dfd2") * t) * blush
        base = smoothstep(0.20, 0.04, t)                                            # the little green cup it sits in
        col = col * (1 - base) + lin3("#9fbf6a") * base
        parts = [flora.paint(keel, col)]
        if hood_geo is not None:
            v = smoothstep(0.0, 0.5, hood_geo.attrs["uvw"][:, 0:1])
            hcol = (white * (1 - 0.22 * young) + green * 0.22 * young) * v + lin3("#f1ecd4") * (1 - v)
            hcol = hcol * (1 - 0.8 * blush) + lin3("#f1d9cc") * 0.8 * blush
            parts.append(flora.paint(hood_geo, hcol))
        side = UP - dd * dd[2]
        if np.linalg.norm(side) < 0.25:
            side = np.array([0.0, -1.0, 0.0]) - dd * -dd[1]
        yf = unit(side)
        R = np.stack([np.cross(yf, dd), yf, dd], 1)
        geos.append(Geo.merge(parts).transformed(kit.frame(d * radius * 0.34, R)))
    geos.append(flora.paint(kit.uv_sphere(radius * 0.5, 28, 16), lin3("#cfdc9a")))
    return Geo.merge(geos)


def _height_on(geo, xy, reach=0.34):
    """The top of a Geo above a point (x, y) of its own space: the highest vertex within `reach`."""
    d = np.hypot(geo.verts[:, 0] - xy[0], geo.verts[:, 1] - xy[1])
    near = geo.verts[d < reach, 2]
    return float(near.max()) if len(near) else float(geo.verts[np.argmin(d), 2])


def _grains(points, rng, size=(0.030, 0.058)):
    """Pollen grains: a small, slightly uneven ball at each point."""
    return Geo.merge([kit.uv_sphere(rng.uniform(*size) * rng.uniform(0.85, 1.15, 3), 8, 5).transformed(kit.frame(p))
                      for p in points])


def _stalk(height, radius=0.5, lean=(0.9, -0.6)):
    """A flower stalk from the ground up to a head centred `height` above it (the head is the origin)."""
    pts = np.array([[lean[0], lean[1], -height], [lean[0] * 0.6, lean[1] * 0.6, -height * 0.5], [0.0, 0.0, -1.2]])
    return flora.paint(kit.tube(kit.polyline(pts, 14), radius, 10), lin3("#7fae4f"))


LEAFLET = 3.2 * 2.3                    # a white clover leaflet's length: flora.white_clover_leaf's
LEAFLET_OUT = 0.15 * 2.3               # where a leaflet starts, out from the top of the stalk


def _leaflet_turn(k, tilt, turn, side_tilt):
    """The rotation of leaflet k of an open leaf (see _open_leaf)."""
    return rot("z", 120.0 * k - turn) @ rot("x", tilt if k == 0 else side_tilt)


def _open_leaf_tip(tilt, turn):
    """The tip of an open leaf's first leaflet, in the leaf's own space."""
    return _leaflet_turn(0, tilt, turn, 0.0) @ np.array([0.0, LEAFLET_OUT + LEAFLET, 0.08 * LEAFLET])


def _open_leaf(tilt, turn, tone, stalk, side_tilt=4.0):
    """A white clover leaf laid open, for close under the lens: the kit's leaflet (flora.clover_leaf's sheet and
    colours at white_clover_leaf's size, meshed finer), three of them round the top of a stalk `stalk` long. The
    first is tipped up `tilt` degrees and grows `turn` degrees to the right of +Y; the other two lie flatter
    (side_tilt), so that none rises into the lens. Own space: the top of the stalk at the origin, +Z up. Returns the
    Geo, with 'col'."""
    lf = flora.sheet(LEAFLET, 0.95 * LEAFLET, flora.round_tip, 17, 11, fold=0.18, arch=0.08)
    u, v = lf.attrs["uvw"][:, 0], lf.attrs["uvw"][:, 1]
    chevron = np.exp(-((u - (0.38 + 0.55 * np.abs(v - 0.5))) / 0.085) ** 2)
    lf = flora.paint(lf, flora.blend(flora.blend("#3f7f2a", "#5c9e38", u), "#b5d79a", chevron * 0.75) * tone)
    parts = []
    for k in range(3):
        R = _leaflet_turn(k, tilt, turn, side_tilt)
        parts.append(lf.transformed(kit.frame(R @ [0.0, LEAFLET_OUT, 0.0], R)))
    stem = kit.tube(kit.polyline(np.array([[0.6, -0.4, -stalk], [0.5, -0.3, -0.5 * stalk], [0.0, 0.0, 0.0]]), 12), 0.37, 6)
    return Geo.merge(parts + [flora.paint(stem, lin3("#6fa346"))])


def _leaf(seed):
    """One white clover leaf from the kit with the middle of its three leaflets at the origin."""
    g = flora.white_clover_leaf(np.random.default_rng([707, 30, seed]), 0)
    top = g.verts[g.verts[:, 2] > g.verts[:, 2].max() - 3.2]
    return Geo(g.verts - top.mean(0), g.quads, g.tris, dict(g.attrs))


# ------------------------------------------------------------------------------------------------- the picture


@dataclasses.dataclass
class _Shot:
    """What the stages share: the camera and the numbers it was set from, read once (build), and what a stage
    built that a later one uses."""
    cam: object                  # the camera
    eye: np.ndarray              # where it was put
    target: np.ndarray           # and what it was aimed at
    lens: float                  # mm
    heading: float               # the compass bearing it looks along, in radians
    fwd: np.ndarray              # level, along that bearing
    right: np.ndarray
    tan: float                   # the canvas's half width at depth 1
    basis: tuple                 # frame.basis(cam): position, forward, right and up, as built
    d_c: float                   # Clover's depth: the plane of focus
    glow: object                 # the painted catchlights' white
    side: str                    # the eye Rafi holds the glass to
    gaze: tuple                  # where he looks (child.make_child's gaze), the same for both of him
    glass: object = None         # the glass (_eye)

    def at(self, px, py, depth):
        """The world point `depth` in front of the camera on canvas pixel (px, py)."""
        return frame.to_world(px, py, depth, self.cam, SIZE)


def _light(g, heading):
    """The light: late morning, the sun ahead and to the right, so it reaches Clover's face over the giant's shoulder, and the render's
    settings. Not a stage: every stage is lit by it."""
    light.outdoor(g("time", "late_morning"), sun_azimuth=math.degrees(heading) + g("sun_off", 60.0),
                  sun_elevation=g("sun_elevation", 46.0), cloud_band=(g("cloud_lo", 5.0), g("cloud_hi", 26.0)),
                  cloud_seed=g("cloud_seed", 3), exposure=g("exposure", None))      # None: the preset's own
    kit.cycles_quality(diffuse=3, glossy=4, transmission=8, transparent=24, clamp_indirect=5.0)
    bpy.context.scene.cycles.debug_use_compact_bvh = bool(g("compact", 1))          # about 100 MB less at full size


def _eye(g, s):
    """The eye: Rafi's head and glass in miniature, seen only through the lens. Built first: meshing his head is the
    build's largest passing need for memory, and it is smallest while nothing else has been built."""
    coll, side, d_c, at, cam, gaze, glow = bpy.context.scene.collection, s.side, s.d_c, s.at, s.cam, s.gaze, s.glow
    cam_pos = s.basis[0]
    e2l, focal = g("eye_to_lens", 50.0), g("focal_length", 100.0)                   # in his own units
    rafi = child.make_child(coll, "summer", dict(gaze=gaze, head_follow=0.0),
                            dict(eye_open=g("rafi_eye_open", 0.92), lower_lid=g("rafi_lower_lid", 0.38),
                                 brow_raise=g("rafi_brow", 0.3), brow_inner=0.3, smile=0.5, pupil=g("rafi_pupil", 0.46)),
                            lod=g("rafi_lod", 2), name="Rafi", hair=False)
    for ob in [o for o in rafi.children_recursive if any(k in o.name for k in (".arm.", ".body", ".tee", ".shorts", ".boot"))]:
        data = ob.data
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(data)
    # his eye mirrors nothing: an eye this size full of sky and meadow goes milky. The dome over it only bends,
    # the film of tear is taken off, and the sparkle is painted on
    dome = _mat_clear_dome("h07.cornea", 1.376)
    rig = child.rig_of(rafi)
    for nm, blocks in (("Rafi.lashes", bpy.data.hair_curves), ("Rafi.lashline", bpy.data.meshes)):    # the kit's: see above
        data = bpy.data.objects[nm].data
        bpy.data.objects.remove(bpy.data.objects[nm])
        blocks.remove(data)
    skin_below = _round_the_lids(bpy.data.objects["Rafi.head"], rig, side)
    _lash_line(rig, side, kit.mat_attr_soft("h07.lash line", rough=0.6, spec=0.0), rafi, "Rafi.lash line")
    _lashes(rig, side, skin_below, np.random.default_rng([707, 21]), kit.mat_soft("h07.lash", "#140d0a", rough=0.6, spec=0.0),
            rafi, "Rafi.lashes.fine", length=g("lash", 3.4))
    _grey_the_white(bpy.data.materials["Rafi.eye"], np.array([0.47, 0.44, 0.41]) * g("white", 1.0))
    for sd in ("L", "R"):
        bpy.data.objects.remove(bpy.data.objects[f"Rafi.tear.{sd}"])
        cornea = bpy.data.objects[f"Rafi.cornea.{sd}"]
        cornea.data.materials[0] = dome
        eyes.spot(cornea, _clock(15.0, 135.0), g("sparkle_size", 3.2), glow, f"Rafi.sparkle.{sd}", 0.16)
        eyes.spot(cornea, _clock(13.0, -52.0), 0.42 * g("sparkle_size", 3.2), glow, f"Rafi.sparkle.small.{sd}", 0.16)
    him = list(rafi.children_recursive)
    E = child.frame_matrix(rafi, f"eye_{side}")                                     # his own space: the root is at the origin
    e, axis = E[:3, 3].copy(), unit(E[:3, 2])
    head_up = unit(child.frame_matrix(rafi, "head")[:3, 2])
    Ra = _axes(axis, head_up)                                                       # x his left, y up, z out along his sight
    A = kit.frame(e + axis * e2l + Ra[:, 0] * g("lens_dx", -3.0) + Ra[:, 1] * g("lens_dy", -6.0), Ra)   # the lens
    slope = math.radians(g("handle_slope", 28.0))                                   # the handle runs down to the right
    Yg = A[:3, :3] @ np.array([-math.cos(slope), math.sin(slope), 0.0])
    Zg = A[:3, 2]
    lens_units = g("lens_units", props.GLASS_LENS_R)                                # the glass's size beside his head
    sz = lens_units / props.GLASS_LENS_R
    reach = props.GLASS_HANDLE_L * sz / 2 + props.GLASS_NECK + props.GLASS_RIM + lens_units
    G = kit.frame(A[:3, 3] - Yg * reach, np.stack([np.cross(Yg, Zg), Yg, Zg], 1))
    glass = props.magnifying_glass(coll, lens_radius=lens_units, focal_length=focal, handle_length=props.GLASS_HANDLE_L * sz,
                                   handle_radius=props.GLASS_HANDLE_R * sz, name="glass", matrix=G, parent=rafi,
                                   ior=1.5)
    props.lens_object(glass).data.materials[0] = _mat_lens("h07.lens", 1.5, lens_units)
    d_l = d_c * g("lens_depth", 0.87)
    lens_at = at(g("lens_x", 2400.0), g("lens_y", 520.0), d_l)
    k = frame.size_at(d_l, g("lens_r", 400.0), cam, SIZE) / lens_units
    # the camera sits a little to the picture's right of his line of sight and below it: he looks past us, at her
    off = rot("y", g("view_yaw", 8.0)) @ rot("x", g("view_pitch", 6.0)) @ rot("z", g("view_roll", 4.0))
    Rw = _axes(cam_pos - lens_at) @ off.T
    Mr = kit.frame(lens_at, Rw * k) @ np.linalg.inv(A)
    rafi.matrix_world = kit.to_matrix(Mr)
    shading.rescale_materials(him + list(glass.children_recursive), k)
    _no_subsurface(him)
    _seen_by(him, camera=False, through_glass=True, shadow=True)
    for ob in list(glass.children_recursive) + [o for o in him if ".sparkle" in o.name]:
        ob.visible_shadow = False
    # his face is in its own shade (the sun is behind him). The light that models the eye comes from in front, a
    # little above his line of sight: from below, the eyeball throws a hard shadow up onto the lid
    eye_w, axis_w, up_w = apply(Mr, e), unit(Mr[:3, :3] @ axis), unit(Mr[:3, :3] @ head_up)
    above = math.radians(g("light_above", 6.0))
    toward = unit(axis_w * math.cos(above) + up_w * math.sin(above))
    light.lamp("Rafi.eye light", eye_w + toward * g("light_reach", 10.0), eye_w, (1.0, 0.93, 0.80), size=g("light_size", 7.0),
               sun=g("eye_light", 1.8), spread=60.0, glossy=False, specular=0.0)
    # a tent round his eye. Light that reaches his face by bouncing comes mostly off the sunlit lawn and leaves, and
    # in the shade of his lids that green on his skin reads olive. A ball that only bounced rays meet (no camera, no
    # glass, no shadow) gives them an even light instead, a little cool like open sky, so that with the warm lamp his
    # skin keeps its own colour; the lamp, the sun and the sky's direct light pass straight through it.
    tent = kit.uv_sphere(g("tent_radius", 6.0), 32, 16).to_object(
        "Rafi.tent", coll, None, _mat_glow("h07.tent", (0.72, 0.84, 1.0, 1.0), g("tent", 0.5)), matrix=kit.frame(eye_w))
    tent.visible_camera = tent.visible_transmission = tent.visible_glossy = tent.visible_shadow = False
    s.glass = glass
    _key.update({"lens": props.lens_object(glass), "Rafi's eye": bpy.data.objects[f"Rafi.cornea.{side}"]})


def _garden(g, s):
    """The garden behind: the clover patch running away from her, the flower bed far off, the hedge, the sky."""
    eye, fwd, right, target, lens, heading = s.eye, s.fwd, s.right, s.target, s.lens, s.heading
    W, H = SIZE
    ground_at = lambda ahead, side: tuple(float(v) for v in (eye + fwd * ahead + right * side)[:2])
    layout = dataclasses.replace(
        garden.Layout(), clover_patch=(*ground_at(900.0, 0.0), 1500.0),
        bed=(*ground_at(g("bed_ahead", 2300.0), g("bed_side", -250.0)), 1000.0, 400.0, 180.0 - math.degrees(heading)))
    view = garden.View(eye, target, lens=lens, aspect=W / H)
    garden.make_garden(season=g("season", "late_spring"), seed=g("seed", 1), view=view, layout=layout,
                       clear=[(*ground_at(100.0, 0.0), g("clear", 260.0))], density=g("density", 1.0),
                       near=g("near", 520.0), include=("ground", "lawn", "clover", "bed", "flowers", "hedge"))


def _clover(g, s):
    """Clover's flower head, its top on her pixel in the plane of focus, and Clover on it: turned from profile toward
    the camera, looking up and across at the eye. The lens is focused on her eyes."""
    coll, at, d_c, cam, fwd, right, tan, glow = (bpy.context.scene.collection, s.at, s.d_c, s.cam, s.fwd, s.right,
                                                 s.tan, s.glow)
    cam_pos, cam_f, cam_r, cam_u = s.basis
    W, H = SIZE
    petal, leafy = flora.shared_material("petal"), flora.shared_material("leafy")
    radius = g("head_radius", 4.2)
    ball = _clover_ball(1, radius, hood=bool(g("hood", 1)))
    ball_top = float(ball.verts[:, 2].max())
    top = at(g("clover_x", 760.0), g("clover_y", 690.0), d_c)
    centre = top - UP * ball_top
    hero = kit.empty("hero.clover", coll, matrix=kit.frame(centre))
    ball.to_object("hero.clover.flower", coll, hero, petal)
    _stalk(centre[2]).to_object("hero.clover.green", coll, hero, leafy)

    turn = math.radians(g("clover_turn", 28.0))
    facing = right * math.cos(turn) - fwd * math.sin(turn)
    S = bee.surface_basis((0.0, 0.0, 1.0), 0.0, facing)                             # her left, her back, up
    sink = g("sink", 0.04)

    def foot(which, side):
        sx = 1.0 if side == "L" else -1.0
        x, y = sx * FEET[which][0], FEET[which][1]
        p = S[:, 0] * x + S[:, 1] * y
        return ("foot", x, y, _height_on(ball, p[:2]) - ball_top + sink - 0.02)

    pose = dict(preset="perch", pitch=g("clover_pitch", 13.0), head_turn=g("head_turn", -12.0),
                head_nod=g("head_nod", -10.0), head_tilt=g("head_tilt", -5.0),
                wing_raise=g("wing_raise", 50.0), wing_sweep=g("wing_sweep", 38.0), wing_twist=g("wing_twist", -16.0),
                wing_droop=0.0, wings={}, abdomen_curl=g("abdomen_curl", -13.0), clearance=False,
                antenna_perk=g("antenna_perk", 0.0), curl_face=tuple(cam_pos),
                legs={"front.L": foot("front", "L"), "mid.L": foot("mid", "L"), "hind.L": foot("hind", "L"),
                      "hind.R": foot("hind", "R"),
                      # caught mid-comb: a front leg stopped in the air, a middle leg at the pellet on her back leg
                      "front.R": ("toe", g("paw_x", -0.95), g("paw_y", -1.70), g("paw_z", -0.80)),
                      "mid.R": ("toe", g("comb_x", -1.12), g("comb_y", 1.05), g("comb_z", -0.62))})
    face = dict(preset="startled", smile=g("smile", 0.25), mouth_open=g("mouth_open", 0.85),
                mouth_width=g("mouth_width", 0.55), blush=g("blush", 1.0), eye_size=g("eye_size", 1.1),
                brow_tilt=g("brow_tilt", 7.0))
    clover = bee.make_bee(coll, "clover", pose, face, pollen=g("pollen", 1.4), pellets=g("pellets", 1.3), seed=7,
                          lod=0, location=tuple(top - UP * sink), normal=(0.0, 0.0, 1.0), heading=tuple(facing),
                          name="Clover", fuzz_density=g("fuzz_density", 7000.0), pollen_size=g("pollen_size", 1.3),
                          design={"vein_width": 0.7, "vein_color": "#7a4a20", "vein_alpha": 0.4, "rim_alpha": 0.55})
    # the pollen she shook loose when she tumbled in: grains on the florets round her feet, a few still in the air;
    # one kind of flower on one trip, so all of it is the yellow of her own dust
    rng = np.random.default_rng([707, 9])
    r_out = np.linalg.norm(ball.verts, axis=1)
    near_top = smoothstep(0.60 * ball_top, 0.97 * ball_top, ball.verts[:, 2]) * (r_out > 0.80 * ball_top)
    pts, nrm, _ = kit.sample_surface(ball, int(g("dust_on_flower", 240)), rng, weight=near_top)
    yellow = bpy.data.materials["Clover.dust"]
    _grains(pts + nrm * 0.03, rng).to_object("hero.clover.pollen", coll, hero, yellow)
    n_air = int(g("motes", 10))
    if n_air:
        air = _pixels(cam, rng.uniform(250.0, 1420.0, n_air), rng.uniform(380.0, 930.0, n_air), d_c + rng.uniform(-5.0, 4.0, n_air))
        _grains(air, rng, (0.024, 0.040)).to_object("pollen in the air", coll, None, yellow)
    bpy.context.view_layer.update()
    corneas = bee.eye_objects(clover)
    eye_mid = np.mean([np.array(o.matrix_world.translation) for o in corneas], 0)
    focus = float((eye_mid - cam_pos) @ cam_f) + g("focus_bias", 0.2)
    # the lens radius that gives the far garden a blur `blur` pixels across
    kit.depth_of_field(cam, focus, g("blur", 70.0) * tan * focus / W)
    # a sparkle high in each eye and a small one low, painted on: the way the light falls, and the same in both
    for ob in corneas:
        Rc = np.array(ob.matrix_world)[:3, :3]
        Rc = Rc / np.linalg.norm(Rc, axis=0)
        out, see = Rc[:, 2], unit(cam_pos - np.array(ob.matrix_world.translation))
        hi = unit(0.9 * out + 0.6 * see + g("glint_up", 0.75) * cam_u + g("glint_right", 0.35) * cam_r)
        lo = unit(0.9 * out + 0.6 * see - 0.55 * cam_u - 0.30 * cam_r)
        eyes.spot(ob, hi @ Rc, g("glint", 0.17), glow, f"{ob.name}.sparkle")
        eyes.spot(ob, lo @ Rc, 0.42 * g("glint", 0.17), glow, f"{ob.name}.sparkle.small")
    _key.update({"Clover": clover, "Clover's face": corneas, "pollen pellets": bpy.data.objects["Clover.pellets"]})


def _giant(g, s):
    """The giant: Rafi at his true size far behind the glass, the soft shape beside the lens."""
    coll, at, cam, gaze = bpy.context.scene.collection, s.at, s.cam, s.gaze
    cam_pos = s.basis[0]
    far = child.make_child(coll, "summer", dict(gaze=gaze, head_follow=0.0), "gentle_smile", lod=0, name="Rafi.far")
    # no domes over his eyes: what is behind glass is found by rays he is hidden from, so through a dome his
    # own eye would not show, only the garden behind him
    for part in ("tear", "cornea"):
        for sd in ("L", "R"):
            bpy.data.objects.remove(bpy.data.objects[f"Rafi.far.{part}.{sd}"])
    Hf = child.frame_matrix(far, "head")                                        # origin at the head's centre, face toward -Y
    d_far = frame.depth_for(150.0, g("giant_px", 1250.0), cam, SIZE)
    head_at = at(g("giant_x", 2560.0), g("giant_y", 470.0), d_far)
    Rf = _axes(cam_pos - head_at)                                               # x his left, y up, z toward the camera
    Rf = np.stack([Rf[:, 0], -Rf[:, 2], Rf[:, 1]], 1) @ rot("y", g("giant_tilt", 4.0))
    far.matrix_world = kit.to_matrix(kit.frame(head_at, Rf) @ np.linalg.inv(Hf))
    giant = list(far.children_recursive)
    _seen_by(giant, camera=True, through_glass=False, shadow=True)
    _no_subsurface(giant)
    skins = []                                                                  # his materials that can take a lift
    for ob in giant:
        for slot in ob.material_slots:
            m = slot.material
            if m not in skins and any(n.type == "BSDF_PRINCIPLED" for n in m.node_tree.nodes):
                skins.append(m)
    light.shade_lift(skins, g("giant_lift", 0.28))


def _middle(g, s):
    """The middle distance: a few more clover heads and sunlit leaves, placed by pixel. The heads are the hero's
    flower again, or a plainer one (both plain when _clover is left out)."""
    coll, at, cam_r = bpy.context.scene.collection, s.at, s.basis[2]
    petal, leafy = flora.shared_material("petal"), flora.shared_material("leafy")
    radius = g("head_radius", 4.2)
    plain = kit.hide_source(_clover_ball(2, radius, count=90, hood=False).to_object("mid.clover.plain", coll, None, petal))
    hero = bpy.data.objects.get("hero.clover.flower")
    heads = ((hero or plain).data, plain.data)
    for i, (px, py, depth, which) in enumerate(MID_HEADS):
        c = at(px, py, depth)
        root = kit.empty(f"mid.clover.{i}", coll, matrix=kit.frame(c, rot("z", 67.0 * i)))
        kit.add_object(f"mid.clover.{i}.flower", heads[which], coll, root)
        _stalk(c[2], lean=(1.4, 0.9)).to_object(f"mid.clover.{i}.green", coll, root, leafy)
    for i, (px, py, depth, spin, tilt) in enumerate(MID_LEAVES):
        lf = _leaf(i)
        c = at(px, py, depth)
        R = rot(tuple(cam_r), tilt) @ rot("z", spin)
        lf.to_object(f"mid.leaf.{i}", coll, None, leafy, matrix=kit.frame(c, R))


def _carpet(g, s):
    """The words band: the leaf carpet close under the lens, and what shades it. Clover leaves at their true
    size lie open just below eye level from the lens out to a third of the way to Clover: seen across at a low angle
    and far out of focus, they fill the bottom of the picture. A dandelion stands beside them, out of the picture
    on the sun's side, its flower between the sun and the carpet, so the carpet lies in its shade and takes only the
    sky's light."""
    coll, at, d_c, eye, fwd, right, heading = bpy.context.scene.collection, s.at, s.d_c, s.eye, s.fwd, s.right, s.heading
    petal, leafy = flora.shared_material("petal"), flora.shared_material("leafy")
    Rw = np.stack([right, fwd, UP], 1)                                              # a leaf's own x, y, z in the world
    tones = np.random.default_rng([707, 31]).uniform(0.88, 1.08, len(NEAR_LEAVES))
    for i, (px, row, share, tilt, turn) in enumerate(NEAR_LEAVES):
        origin = at(px, row, d_c * share) - Rw @ _open_leaf_tip(tilt, turn)
        lf = _open_leaf(tilt, turn, float(tones[i]), float(origin[2]))               # its stalk reaches the ground
        lf.to_object(f"near.leaf.{i}", coll, None, leafy, matrix=kit.frame(origin, Rw))
    sun_dir = light.to_sun(math.degrees(heading) + g("sun_off", 60.0), g("sun_elevation", 46.0))
    shaded = eye + fwd * g("shade_ahead", 8.5) + right * g("shade_side", -0.8) + UP * -2.0     # the middle of the carpet we see
    flower_at = shaded + sun_dir * ((g("dandelion_height", 64.0) - shaded[2]) / sun_dir[2])
    fl, green, heads = flora.dandelion_parts(np.random.default_rng([707, 40]), 0, stalk=float(flower_at[2]),
                                             facing=tuple(sun_dir), leaves=0, extra=False)
    stand = kit.frame(flower_at - heads[0][0])                                      # where the plant's own origin goes
    flora.paint(fl, fl.attrs["col"][:, :3]).to_object("near.dandelion.flower", coll, None, petal, matrix=stand)
    green.to_object("near.dandelion.green", coll, None, leafy, matrix=stand)


def build(params):
    _key.clear()
    g = params.get
    on = {stage: bool(int(g(stage, 1))) for stage in STAGES}
    W, H = SIZE

    # ---- camera: level with the top of Clover's flower, the horizon's row sets its tilt
    lens = g("lens", 42.0)
    heading = math.radians(g("heading", 74.0))                                      # compass bearing it looks along
    fwd = np.array([math.sin(heading), math.cos(heading), 0.0])
    right = np.array([fwd[1], -fwd[0], 0.0])
    eye = np.array([g("cam_x", -420.0), g("cam_y", 180.0), g("cam_z", 38.8)])
    tan = 18.0 / lens
    pitch = math.atan((g("horizon", 850.0) - H / 2) / (W / 2) * tan)
    target = eye + fwd * 100.0 + UP * 100.0 * math.tan(pitch)
    cam = kit.camera("camera", tuple(eye), tuple(target), lens=lens, clip=(0.5, 200000.0))
    bpy.context.view_layer.update()
    cam_pos, cam_f, cam_r, cam_u = frame.basis(cam)

    _light(g, heading)
    d_c = frame.depth_for(1.0, g("ppu", 130.0), cam, SIZE)                          # Clover's size: pixels per unit
    side = "R"                                                                      # the eye he holds the glass to
    s = _Shot(cam, eye, target, lens, heading, fwd, right, tan, (cam_pos, cam_f, cam_r, cam_u), d_c,
              eyes.material(g("sparkle", 3.0)), side,
              (f"eye_{side}", (g("gaze_x", -80.0), g("gaze_y", -30.0), 260.0)))   # across and down, toward Clover
    for stage, make in (("eye", _eye), ("garden", _garden), ("clover", _clover), ("giant", _giant),
                        ("middle", _middle), ("carpet", _carpet)):
        if on[stage]:
            make(g, s)
        elif stage == "clover":                                                     # focus on the plane she would be in
            kit.depth_of_field(cam, d_c, g("blur", 70.0) * tan * d_c / W)


def key_objects():
    return dict(_key)
