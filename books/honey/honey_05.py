"""HONEY-05, "Secret pictures": 3200 x 1600, the words in the top band of both pages.

    tools/q .venv/bin/storybook3d render books/honey/honey_05.py --out HONEY-05.png          (8 threads, seed 0)

Mid-morning in the flower beds, at a bee's height. Left page: Clover's head and shoulders, close, in three-quarter
view from a little above, so her two big eyes on the sides of her head and the three small eyes on top all show; she
stands at the tip of a leaf, full of wonder, the curled tip of her left antenna against the sky. Auntie Marigold
hovers just behind her on her frayed wings, one antenna pointing at the flowers. Right page: a dandelion, a blue
borage flower and an orange pot marigold, each shown twice side by side: as people see it, and as a bee sees it,
glowing violet-white with a bright bullseye centre and stripes running in to the nectar.

The device for the second way of seeing. Each bee's-eye twin is seen through a window: a six-sided frame of honey
gold, a cell of the comb, opening on deep violet. Why this one:
  it is the bees' own shape. Rafi's way of seeing in this book is the round glass with the red handle (01, 07); the
    bees' is the six-sided cell, which a child meets on 02 and learns on 03. A window that is a cell says "the bees'
    picture" without a word or an arrow;
  it has an edge. The window is a cut-in with a frame all round, and what is in it ends at the frame (the twin's stalk
    is cut by it), so the twin is never a second flower standing in the bed at another scale or in another light;
  the violet inside is night to a person and the glow shows on it: on the bright garden the pale twin would wash out.
The twin is the same flower: flora.make_hero with the same seed, height, turn and size, and `ultraviolet=True` (the
borage is the kit's one star on a stalk, `stars=1`: its hero borage is otherwise a spray of many stars, and the page
shows one flower twice). It stands at the same distance as its sister, so the two are drawn at one size, a window's
width apart.

How it is staged. One level camera in the bed, 22 cm above the ground, the horizon on a row of its own (frame.Level).
Clover is 3.5 cm from the lens, Marigold 5 cm behind her, the flowers 40 to 70 cm off, and the lawn runs back to the
lavender and the hedge. That is one space in one perspective: Clover is large because she is near, and the leaf she
stands on, her shadow on it, the sharpness and the haze say so.

What is not as the kit builds it, or not as a camera would see it:
  the flowers   a lens sharp on Clover's eyes, 3.5 cm off, leaves a flower half a metre away as soft as the far hedge,
                and the secret pictures would not read. Each flower, with its window, is built on its own line of
                sight nearer and smaller in proportion (_flower, frame.Level.stand_in): a thing scaled about the
                camera has the same picture, only sharper. The cover does the same for Marigold. They stay a little
                softer than Clover (`flower_blur` pixels), so the eye still goes to her first and reads them as
                farther off.
  Marigold      the same, for her frayed wing edges (`marigold_blur` pixels). She overlaps nothing of Clover's.
  the windows   are the device above: a frame and a violet plate, real surfaces in the sun, the plate a shade lighter
                behind the flower. What a twin shows outside its frame is cut away in its materials
                (shading.seen_through): the picture inside is what the bee sees, and nothing of it hangs out below
                the frame. The frames throw no shadow: a frame is not a hood.
  the stripes   the kit's bee's-eye flowers carry their stripes in a mid violet that the flowers' own glow washes
                out. Each twin's stripes are painted again, darker, down every petal or ray from a little past half
                way out in to the bullseye (flora.nectar_guides, as GUIDES sets them for each kind). Only colour
                changes: the twin's shape is its sister's.
  the ocelli    Clover's three small eyes are drawn a little larger and wider apart than the kit's and each has its
                own catchlight (_small_eyes), so that they read as eyes on the page that counts them.
  the leaf      is built here (_leaf): the kit's leaves are made to be seen from a flower's distance.
No lamp is linked to objects: the small lamps the two bees carry are so close to them that they reach little else.

build() sets the level camera and the light and finds where Clover stands, then runs the stages in order: _leaf_stage
(the leaf under her), _clover (her head and shoulders, and the focus on her eyes), _marigold, _garden (the lawn, the
bed and the hedge; left out, a plain ground) and _flowers (the three pairs and their windows). --set <stage>=0 leaves
a stage out (STAGES); with _clover left out the focus is on her plane (build sets the depth of field once, after the
stages).

Every number below can be overridden for a test with --set name=value; pixel positions are on the 3200 x 1600 canvas.
Test aid: report=1 (peak memory after each stage).
"""
import dataclasses
import math

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import frame, light, shading
from storybook3d.cast import bee, eyes
from storybook3d.core import Geo, smoothstep, unit
from storybook3d.sets import flora, garden

SIZE = (3200, 1600)
SAMPLES = 64
ADAPTIVE_THRESHOLD = 0.01
WORDS = "top"
SPREAD = True
UP, FWD, RIGHT = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
STAGES = ("leaf", "clover", "marigold", "garden", "flowers")
_key = {}
STATS = {}     # what the last build placed (pixels, sizes, distances): for layout checks without a render

# The three pairs, down the right page like a stair. flower, window: the pixel of the flower's centre and of its
# twin's (the window's centre). The windows are three cells of one piece of comb: each is APOTHEM pixels in half
# width and shares a wall with the next, which stands one half width to the right and 1.732 half widths down.
# ppu: pixels per unit of the flower at its true size and distance (so its true distance is the camera's k / ppu).
# height: of the flower above its foot, in units. facing: the way the flower looks, in its own frame. stars: for the
# borage, one star on a stalk (flora.make_hero). front, back: how far in front of the flower's centre the frame
# stands and how far behind it the plate, in units of the flower's true size.
APOTHEM = 174.0
PAIRS = (
    dict(kind="dandelion", seed=11, flower=(2243.0, 705.0), window=(2590.0, 705.0), ppu=13.9, height=110.0,
         facing=(0.0, -0.92, 0.38), yaw=0.0, front=8.0, back=10.0),
    dict(kind="borage", stars=1, seed=12, flower=(2420.0, 1006.4), window=(2764.0, 1006.4), ppu=17.4, height=60.0,
         facing=(0.0, -0.97, -0.10), yaw=0.0, front=7.0, back=13.0),
    dict(kind="marigold", seed=13, flower=(2578.0, 1307.8), window=(2938.0, 1307.8), ppu=9.9, height=130.0,
         facing=(0.0, -0.92, 0.38), yaw=0.0, front=10.0, back=14.0),
)
CORNER = 8.0       # how round the windows' corners are: the power of the norm that draws their six-sided outline


# ------------------------------------------------------------------------------------------------- small helpers


def _mem(g, label):
    """Test aid (--set report=1): the process's peak memory so far."""
    if g("report", 0):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        print(f"memory: peak {peak:.0f} MB after {label}", flush=True)


def _proxy(name, points):
    """A handful of points as an object the layout check can measure and the render leaves out."""
    ob = Geo(np.asarray(points, np.float64)).to_object(name)
    ob.hide_render = True
    return ob


def _world(ob):
    """An object's world position, current."""
    bpy.context.view_layer.update()
    return np.array(ob.matrix_world.translation)


def _small_eyes(root, coll, view, to_sun, radius, spread, glint):
    """Clover's three small eyes (ocelli) for a page that counts them: where the kit puts them, on top of her head
    (one in front, two behind it), each a dark glossy bead `radius` across its half and `spread` times as far apart
    as the kit's, each with a small painted catchlight. The kit's own beads stay out of the render. Returns the
    beads."""
    info = bee.rig(root)
    body = info["body"]
    M = info["matrix"] @ body.H
    old = bpy.data.objects.get(f"{root.name}.ocelli")
    if old is not None:
        old.hide_render = True
    mat = bpy.data.materials[f"{root.name}.bead"]
    made = []
    for i, (x, ang) in enumerate(((0.0, 41.0 + 3.0 * (spread - 1.0)), (0.12 * spread, 31.0 - 4.0 * (spread - 1.0)),
                                  (-0.12 * spread, 31.0 - 4.0 * (spread - 1.0)))):
        z = bee.HEAD_R[2] * math.cos(math.radians(ang)) * math.sqrt(1 - (x / bee.HEAD_R[0]) ** 2)
        p = body.on_head(x, z)
        n = body.head_normal(p)
        ob = kit.uv_sphere((radius, radius, radius * 0.8), 24, 14).to_object(
            f"{root.name}.small_eye.{i}", coll, None, mat, matrix=M @ kit.frame(p + n * radius * 0.15, kit.basis_from(n)))
        made.append(ob)
    bpy.context.view_layer.update()
    white = eyes.material(glint)
    for ob in made:
        Mo = np.array(ob.matrix_world)
        Ro = Mo[:3, :3] / np.linalg.norm(Mo[:3, :3], axis=0)
        big, _ = eyes.directions(Mo[:3, 3], view.eye, to_sun)
        eyes.spot(ob, big @ Ro, radius * 0.62, white, f"{ob.name}.glint", lift=radius * 0.04)
    return made


# ------------------------------------------------------------------------------------------------- the leaf


def _leaf(rng, length, half, tip):
    """The outer end of a broad, soft leaf for a close look, in its own frame: the midrib along +X from the origin
    (toward the plant, far off the page) to the rounded tip at (length, 0, 0), +Y across, its face up (+Z). `half` is
    its half width and `tip` the length over which it rounds to its point. A sunken midrib and side veins, the
    blade a little blistered between them, the margin waved and the tip turned down; flat within a blister's
    height where a bee stands on it. Returns (the Geo with 'col', the same sheet before it was thickened, and for
    each of the sheet's vertices how far it is from the midrib toward the margin, 0 to 1: for the hairs)."""
    nu, nv = 330, 151
    ph = rng.uniform(0, 2 * math.pi, 6)
    seed = int(rng.integers(1, 2 ** 30))

    def fn(u, v):
        s = 2.0 * v - 1.0
        x = length * u
        t = np.clip((x - (length - tip)) / tip, 0.0, 1.0)
        w = half * np.maximum(1.0 - t ** 2.3, 0.0) ** 0.55
        w = np.maximum(w * (1.0 + 0.018 * np.sin(x * 4.1 + ph[0]) + 0.012 * np.sin(x * 9.7 + ph[1])), 0.03)
        y = s * w
        a = np.abs(y)
        edge = np.abs(s)
        q = (x - 0.95 * a - 0.10 * a ** 2) / 1.55 + np.where(y > 0, 0.5, 0.0)     # the side veins, alternate
        d = np.abs(q - np.round(q)) * 1.55 * 0.72                                   # distance to the nearest of them
        vein = np.exp(-(d / 0.075) ** 2) * smoothstep(0.08, 0.45, a) * smoothstep(1.0, 0.72, edge)
        rib = np.exp(-(a / (0.24 - 0.12 * t)) ** 2)
        blister = np.sin(np.pi * np.clip(d / (1.55 * 0.36), 0, 1)) * smoothstep(0.25, 0.9, a) * smoothstep(1.0, 0.8, edge)
        z = (-0.055 * rib - 0.032 * vein + 0.030 * blister
             + 0.010 * (flora.fbm(x * 2.3, y * 2.3, seed, 3) - 0.5)
             + 0.20 * np.sin(x * 1.45 + ph[2]) * edge ** 4 * (1.0 - 0.5 * t)       # the waved margin
             - 0.05 * edge ** 6                                                     # and its rolled edge
             - 0.55 * t ** 2.6)                                                     # the tip turns down
        return np.stack([x, y, z], -1)

    g = kit.grid(nu, nv, fn)
    u, v = g.attrs["uvw"][:, 0].astype(np.float64), g.attrs["uvw"][:, 1].astype(np.float64)
    x, s = length * u, 2.0 * v - 1.0
    y = g.verts[:, 1]
    a, edge = np.abs(y), np.abs(s)
    t = np.clip((x - (length - tip)) / tip, 0.0, 1.0)
    q = (x - 0.95 * a - 0.10 * a ** 2) / 1.55 + np.where(y > 0, 0.5, 0.0)
    d = np.abs(q - np.round(q)) * 1.55 * 0.72
    vein = np.exp(-(d / 0.06) ** 2) * smoothstep(0.08, 0.45, a) * smoothstep(1.0, 0.72, edge)
    rib = np.exp(-(a / (0.20 - 0.10 * t)) ** 2)
    fine = np.exp(-((np.abs((q * 5.0) - np.round(q * 5.0)) * 0.31 * 0.72) / 0.022) ** 2) * smoothstep(0.3, 0.8, a)
    mottle = flora.fbm(x * 0.9, y * 0.9, seed + 1, 4)
    col = flora.blend("#3b7a2a", "#5c9c36", mottle)
    col = flora.blend(col, "#6fae42", smoothstep(0.55, 1.0, edge) * 0.45)
    col = flora.blend(col, "#7fb650", fine * 0.22)
    col = flora.blend(col, "#a8d07c", vein * 0.62)
    col = flora.blend(col, "#c2e096", rib * 0.80)
    col = flora.blend(col, "#8cb84c", smoothstep(0.93, 1.0, edge) * 0.5)
    sheet = flora.paint(g, col)
    return flora.solid(Geo(sheet.verts.copy(), sheet.quads, sheet.tris, dict(sheet.attrs)), 0.10), sheet, edge


def _leaf_object(coll, name, F, rng, length, half, tip, hairs):
    """The leaf (_leaf) as objects, its own frame at the 4x4 matrix F: '<name>' with a soft, slightly shining blade
    that lets a little light through, and '<name>.hairs', a fringe of short hairs along its margin (`hairs` times the
    leaf's area in square units of them). Returns the blade."""
    geo, sheet, edge = _leaf(rng, length, half, tip)
    mat = kit.mat_attr_soft(f"{name}.blade", rough=0.46, translucent=0.30, spec=0.30, sheen=0.25, bump_scale=260.0,
                            bump_strength=0.08)
    ob = geo.to_object(name, coll, None, mat, matrix=F)
    if hairs > 0:
        weight = smoothstep(0.90, 1.0, edge)                                      # a fringe along the margin only
        n = int(sheet.area() * hairs)
        pts, nrm, _ = kit.sample_surface(sheet, n, rng, weight)
        lean = unit(nrm + np.array([0.45, 0.0, 0.0]))                               # they lean toward the tip
        tint = np.tile(np.array([0.50, 0.70, 0.36, 1.0]), (n, 1)) * np.append(rng.uniform(0.85, 1.1, (n, 1)).repeat(3, 1),
                                                                               np.ones((n, 1)), 1)
        h = kit.hair_object(f"{name}.hairs", pts + nrm * 0.045, lean, rng.uniform(0.07, 0.20, n), rng, coll, ob,
                            kit.mat_fuzz(f"{name}.hair", rough=0.3), points=4, root_radius=0.008, tip_radius=0.002,
                            jitter=0.35, curve_attrs={"root_col": tint, "tip_col": tint * [1.5, 1.3, 1.6, 1.0]})
        h.visible_shadow = False
    return ob


# ------------------------------------------------------------------------------------------------- the windows


def _window_materials(g):
    """The windows' two materials (made once): the frame's honey gold, a soft wax that lets light in a little way,
    and the violet of the plate, which glows faintly in its own colour so that it is one even night whatever the sun
    does."""
    gold = bpy.data.materials.get("window.gold")
    if gold is None:
        gold = kit.mat_soft("window.gold", g("gold", "#e9a425"), rough=0.30, sss=0.55, sss_radius=(1.0, 0.62, 0.22),
                            sss_scale=g("gold_sss", 0.035), coat=0.35, spec=0.5)
        night = kit.mat_attr_soft("window.night", rough=0.85, spec=0.08)
        light.shade_lift(night, g("night_lift", 0.35))
    return gold, bpy.data.materials["window.night"]


def _window(coll, name, view, px, py, apothem, d_rim, d_plate, g):
    """A window on the bee's way of seeing: a six-sided frame of honey gold round canvas pixel (px, py), `apothem`
    pixels in half width, standing d_rim from the camera, and the violet plate that closes it d_plate away, drawn so
    that from the camera it fills the frame exactly. The plate is a shade lighter in the middle, behind the
    flower. Objects '<name>.frame' and '<name>.plate'; returns the frame."""
    gold, night = _window_materials(g)
    k = view.k
    c = view.point(px, py, d_rim)
    line = shading.cell_outline(apothem * d_rim / k, power=CORNER)
    r = g("frame_width", 0.085) * apothem * d_rim / k
    path = np.stack([c[0] + line[:, 0], np.full(len(line), c[1]), c[2] + line[:, 1]], 1)
    frame_ob = kit.hoop(path, r * 0.8, r).to_object(f"{name}.frame", coll, None, gold)
    frame_ob.visible_shadow = False                # a frame, not a hood: it throws no shadow across the picture
    cp = view.point(px, py, d_plate)
    edge = shading.cell_outline(apothem * 1.03 * d_plate / k, 120, CORNER)

    def fn(u, v):
        i = np.minimum((v * 120).astype(int), 119)
        j = (i + 1) % 120
        f = (v * 120 - i)[..., None]
        p = (edge[i] * (1 - f) + edge[j] * f) * np.maximum(u, 0.002)[..., None]
        return np.stack([cp[0] + p[..., 0], np.full(u.shape, cp[1]), cp[2] + p[..., 1]], -1)

    plate = kit.grid(14, 121, fn)
    rho = plate.attrs["uvw"][:, 0]
    col = flora.blend(g("night_mid", "#4330a8"), g("night_edge", "#170d42"), smoothstep(0.15, 0.95, rho))
    ob = flora.paint(plate, col).to_object(f"{name}.plate", coll, None, night)
    ob.visible_shadow = False
    return frame_ob


# The stripes of each secret picture. lines: where they run across a petal, from -1 at one edge through 0 at its
# midrib to 1 at the other, and `width` their half width in the same measure; spokes: for a flower of many narrow
# florets, the number of evenly spaced lines round the flower instead, each made of the whole florets that lie
# along it (`width` is then half a line's width in degrees). sharp: how square a line's edge is (2 a soft bell, 8 a
# band): a petal that glows stays white wherever any of the glow is left, so only the part of a line that is fully
# dark shows, and a narrow ray needs a band. run: where along the flower's radius the lines begin and end (0 the
# centre, 1 the tips): from the dark ring of the bullseye to a little past half way out. The colour is the kit's
# flora.UV_GUIDE, darker than its ring.
GUIDES = {
    "dandelion": dict(spokes=16, width=5.5, run=(0.40, 0.82)),
    "borage": dict(lines=(-0.5, 0.0, 0.5), width=0.15, run=(0.33, 0.74)),
    "marigold": dict(lines=(0.0,), width=0.5, sharp=8.0, run=(0.42, 0.82)),
}
def _flower(coll, view, name, spec, at, d, ultraviolet):
    """One of a pair: flora.make_hero's flower of spec's kind, seed, stars, height, turn and facing, at its true size
    as it would stand k / ppu from the camera with its centre on canvas pixel `at`, built on that line of sight at
    the distance d instead, smaller in proportion (frame.Level.stand_in; see the module docstring). Returns (root,
    its scale)."""
    p, s = view.stand_in(at[0], at[1], spec["ppu"], d)
    root = flora.make_hero(spec["kind"], coll, seed=spec["seed"], name=name, ultraviolet=ultraviolet,
                           facing=spec["facing"], height=spec["height"], yaw=spec["yaw"], scale=s,
                           stars=spec.get("stars"))
    head = _world(bpy.data.objects[f"{name}.head"])
    root.location = tuple(np.array(root.location) + p - head)
    return root, s


def _pair(coll, view, spec, d, g):
    """A flower as people see it and, a window's width to its right, the same flower as a bee sees it, in its
    window. Both are at the distance d from the camera (see _flower). Returns (the flower, the twin, the frame)."""
    kind = spec["kind"]
    seen, s = _flower(coll, view, f"seen.{kind}", spec, spec["flower"], d, False)
    twin, _ = _flower(coll, view, f"secret.{kind}", spec, spec["window"], d, True)
    # the petals' subsurface light travels a set distance in the scene's units: a material of its own, rescaled
    fl = bpy.data.objects[f"seen.{kind}.flower"]
    fl.data.materials[0] = fl.data.materials[0].copy()
    fl.data.materials[0].name = f"seen.{kind}.petal"
    shading.rescale_materials([fl], s)
    STATS[f"{kind} stripes"] = flora.nectar_guides(bpy.data.objects[f"secret.{kind}.flower"],
                                                   bpy.data.objects[f"secret.{kind}.head"], **GUIDES[kind])
    wx, wy = spec["window"]
    for ob in [twin, *twin.children_recursive]:
        if ob.type in {"MESH", "CURVES"}:
            for i, m in enumerate(ob.data.materials):
                ob.data.materials[i] = shading.seen_through(m, f"{ob.name}.window", view, wx, wy, APOTHEM, CORNER)
    glow = bpy.data.materials[f"secret.{kind}.flower.window"]
    for n in glow.node_tree.nodes:
        if n.type == "MATH" and n.operation == "MULTIPLY" and n.outputs[0].links and \
                n.outputs[0].links[0].to_socket.name == "Emission Strength":
            n.inputs[1].default_value = g("glow", 2.4)
    frame_ob = _window(coll, f"window.{kind}", view, wx, wy, APOTHEM, d - spec["front"] * s, d + spec["back"] * s, g)
    return seen, twin, frame_ob


# ------------------------------------------------------------------------------------------------- the stages


@dataclasses.dataclass
class _Page:
    """What build() sets up and the stages share: the collection, the level camera, the sun's direction, Clover's
    depth, the point on the leaf under her thorax and the leaf's normal there, the far garden's blur in pixels, and
    the focus (--set focus, or 0 until _clover puts it on her eyes)."""
    coll: object
    view: frame.Level
    sun: np.ndarray
    d_c: float
    stand: np.ndarray
    normal: np.ndarray
    blur: float
    focus: float


def _leaf_stage(g, s):
    """The leaf Clover stands on: its tip in front of her, turned toward the flowers, its face tipped to the
    camera."""
    turn = math.radians(g("leaf_turn", 14.0))
    along = np.array([math.cos(turn), math.sin(turn), 0.0])
    along = unit(along - s.normal * (along @ s.normal))
    across = np.cross(s.normal, along)
    leaf_len, leaf_tip = g("leaf_length", 26.0), g("leaf_tip", 9.0)
    F = kit.frame(s.stand - along * (leaf_len - g("to_tip", 3.3)) - across * g("off_rib", -0.35),
                  np.stack([along, across, s.normal], 1))
    _leaf_object(s.coll, "leaf", F, np.random.default_rng([505, 1]), leaf_len, g("leaf_half", 4.6), leaf_tip,
                 g("leaf_hairs", 5.0))


def _clover(g, s):
    """Clover: head and shoulders, three-quarters to the camera, looking out at the flowers. Puts the focus on her
    eyes unless --set focus gave one."""
    view, coll, sun, eye, d_c = s.view, s.coll, s.sun, s.view.eye, s.d_c
    pose = bee.pose("stand", yaw=g("yaw", 58.0), pitch=g("pitch", 9.0), head_turn=g("head_turn", -18.0),
                    head_nod=g("head_nod", -6.0), head_tilt=g("head_tilt", 5.0), antenna_perk=g("antenna_perk", 11.0),
                    wing_raise=g("wing_raise", 16.0), wing_sweep=g("wing_sweep", 62.0),
                    wing_twist=g("wing_twist", 14.0), abdomen_curl=g("abdomen_curl", -6.0))
    # wonder: the mouth open in a round "oh", the eyes at their largest, and the lids (her brows) lifted until they
    # only just show at the top of them
    face = bee.expression("wonder", eye_open=g("eye_open", 0.955), eye_size=g("eye_size", 1.12), smile=g("smile", 0.42),
                          mouth_open=g("mouth_open", 1.3), mouth_width=g("mouth_width", 0.88),
                          brow_tilt=g("brow_tilt", 5.0), blush=g("blush", 1.3))
    # the tip of her left antenna is held up and out to the right of her head, against the sky, its loop flat to the
    # camera
    curl_at = view.point(g("curl_x", 1235.0), g("curl_y", 700.0), d_c - g("curl_near", 0.9))
    pose.update(antenna_target={"L": tuple(curl_at)}, curl_face=tuple(eye))
    clover = bee.make_bee(coll, "clover", pose, face, seed=7, lod=0, location=tuple(s.stand), normal=tuple(s.normal),
                          name="Clover", fuzz_density=g("fuzz_density", 7000.0),
                          design={"curl_radius": g("curl_radius", 0.30), "antenna_width": g("antenna_width", 1.2),
                                  "vein_width": 0.7, "vein_color": "#7a4a20", "vein_alpha": 0.4, "rim_alpha": 0.55})
    loop = bee.antenna_loop(clover)
    corneas = bee.eye_objects(clover)
    eyes.glints(corneas, camera=eye, light=sun, size=g("glint_size", 0.19))
    small = _small_eyes(clover, coll, view, sun, g("ocellus", 0.074), g("ocelli_spread", 1.45), g("ocellus_glint", 3.0))
    face_at = np.mean([_world(o) for o in corneas], 0)
    side = -1.0 if sun[0] > 0 else 1.0                                  # the side of the picture the sun is not on
    light.lamp("clover.rim", face_at + np.array([side * 7.0, 9.0, 6.0]), face_at, (1.0, 0.93, 0.80), size=4.0,
               sun=g("clover_rim", 2.0), spread=g("rim_spread", 80.0))
    light.lamp("clover.fill", face_at + np.array([side * 3.0, -8.0, -5.0]), face_at, (0.96, 1.0, 0.90), size=9.0,
               sun=g("clover_fill", 0.7), spread=g("fill_spread", 100.0), glossy=False, specular=0.0)
    s.focus = s.focus or float(face_at[1] - eye[1]) + g("focus_bias", -0.15)
    _key.update({"Clover's face": corneas, "Clover's three small eyes": small, "the curl": _proxy("key.curl", loop)})
    STATS["clover"] = dict(depth=round(d_c, 2), face=view.pixel(face_at)[0].round().tolist(),
                           curl=view.pixel(loop)[0].mean(0).round().tolist(),
                           curl_px=np.ptp(view.pixel(loop)[0], axis=0).round().tolist(),
                           small_eyes=[view.pixel(_world(o))[0].round().tolist() for o in small])


def _marigold(g, s):
    """Auntie Marigold: hovering just behind Clover's shoulder, one antenna pointing at the flowers. She is farther
    off than Clover (a smaller figure), and is built on her own line of sight nearer and smaller in proportion, as
    the flowers are, so that her frayed wing edges read; she overlaps nothing of Clover, so nothing shows it."""
    view, sun = s.view, s.sun
    d_m = view.depth_at_blur(s.focus or s.d_c, s.blur, g("marigold_blur", 2.2))
    at, s_m = view.stand_in(g("marigold_x", 410.0), g("marigold_y", 757.0), g("marigold_ppu", 86.0), d_m)
    m_pose = dict(yaw=g("m_yaw", 50.0), pitch=g("m_pitch", 13.0), roll=g("m_roll", -4.0),
                  head_turn=g("m_head_turn", -22.0), head_nod=g("m_head_nod", 2.0), head_tilt=g("m_head_tilt", 5.0),
                  wing_raise=g("m_wing_raise", 46.0), wing_sweep=g("m_wing_sweep", 24.0),
                  wing_twist=g("m_wing_twist", -40.0),
                  wings={"fore.L": (36.0, -6.0, 34.0), "hind.L": (20.0, -22.0, 26.0)},
                  leg_tuck=g("m_leg_tuck", 0.8), abdomen_curl=8.0)
    m_face_is = bee.expression("warm_smile", eye_open=0.9)
    m_design = {"antenna_width": g("m_antenna_width", 1.3), "vein_width": 0.8, "vein_color": "#6a4220",
                "vein_alpha": 0.55, "rim_alpha": 0.8}
    # the antenna on her far side is held out level toward the flowers; the other stays up
    where = bee.placed("marigold", m_pose, m_face_is, seed=12, location=tuple(at), scale=s_m, design=m_design)
    head_m = bee.body_point(where._asdict(), "head")
    point_at = head_m + (RIGHT * g("point_right", 1.75) + UP * g("point_up", 0.80) + FWD * g("point_back", -0.35)) * s_m
    m_pose.update(antenna_target={g("point_with", "L"): tuple(point_at)})
    marigold = bee.make_bee(s.coll, "marigold", m_pose, m_face_is, seed=12, lod=0, location=tuple(at), scale=s_m,
                            name="Marigold", fuzz_density=g("m_fuzz_density", 3400.0),
                            fuzz_width=g("m_fuzz_width", 1.4), design=m_design)
    m_corneas = bee.eye_objects(marigold)
    eyes.glints(m_corneas, camera=view.eye, light=sun, size=g("glint_size", 0.19))
    m_face = np.mean([_world(o) for o in m_corneas], 0)
    side = -1.0 if sun[0] > 0 else 1.0
    light.lamp("marigold.rim", m_face + np.array([side * 6.0, 8.0, 7.0]) * s_m, m_face, (1.0, 0.93, 0.80),
               size=4.0 * s_m, sun=g("marigold_rim", 1.6), spread=g("rim_spread", 80.0))
    wings = [bpy.data.objects[f"Marigold.wing.{k}.{sd}"] for k in ("fore", "hind") for sd in ("L", "R")]
    _key.update({"Marigold's face": m_corneas, "Marigold's frayed wings": wings,
                 "Marigold's antennae": bpy.data.objects["Marigold.antennae"]})
    STATS["auntie"] = dict(true_depth=round(view.depth(g("marigold_ppu", 86.0)), 2), built_at=round(d_m, 2),
                           scale=round(s_m, 3), face=view.pixel(m_face)[0].round().tolist())


def _garden(g, s):
    """The garden behind: the lawn back to the lavender bed (behind the left page) and the hedge; the sky above
    them."""
    view, (W, H) = s.view, SIZE
    far = g("far_edge", 20000.0)
    bed_at = view.on_ground(g("bed_x", 640.0), g("bed_depth", 3600.0))
    layout = dataclasses.replace(
        garden.Layout(), extent=(-9000.0, -1500.0, 9000.0, far),
        clover_patch=(0.0, -9000.0, 800.0),                         # behind the camera: the lawn here is mostly grass
        bed=(float(bed_at[0]), float(bed_at[1]), g("bed_half", 1250.0), g("bed_width", 520.0), g("bed_turn", 4.0)),
        tree=(-8000.0, far - 600.0), tree_faces=(0.0, 0.0), birdbath=(8000.0, far - 800.0),
        house=(15000.0, far + 9000.0))
    gview = garden.View(view.eye, view.eye + FWD * 100.0, lens=view.lens, aspect=W / H, shift_y=view.shift_y)
    garden.make_garden(season=g("season", "late_spring"), seed=g("seed", 1), view=gview, layout=layout,
                       clear=[(0.0, 600.0, g("clear", 1500.0))], density=g("density", 1.0), near=0.0,
                       include=["ground", "lawn", "clover", "bed", "flowers", "hedge"])


def _flowers(g, s):
    """The flowers, each beside its secret picture, a little beyond the plane the lens is sharp on."""
    d_f = s.view.depth_at_blur(s.focus or s.d_c, s.blur, g("flower_blur", 2.0))
    for i, spec in enumerate(PAIRS):
        spec = {**spec, **{k: g(f"{spec['kind']}_{k}", spec[k]) for k in ("ppu", "height", "front", "back")}}
        d_i = d_f * (1.0 + 0.012 * (len(PAIRS) - 1 - i))                    # the higher on the page, the farther
        seen, twin, frame_ob = _pair(s.coll, s.view, spec, d_i, g)
        kind = spec["kind"]
        _key.update({f"the {kind}": bpy.data.objects[f"seen.{kind}.flower"], f"the {kind}'s secret picture": frame_ob})
        STATS[kind] = dict(true_depth=round(s.view.depth(spec["ppu"]), 1), built_at=round(d_i, 2))


# ------------------------------------------------------------------------------------------------- the picture


def build(params):
    _key.clear()
    STATS.clear()
    g = params.get
    on = {stage: bool(int(g(stage, 1))) for stage in STAGES}
    W, H = SIZE
    view = frame.Level((0.0, 0.0, g("cam_z", 110.0)), SIZE, fov=g("fov", 48.0), horizon=g("horizon", 900.0))

    # ---- light: a sunny mid-morning, the sun over the camera's right shoulder (on the faces, on the flowers)
    band_top = math.degrees(math.atan((view.horizon - 0.30 * H) / math.hypot(view.k, W / 2)))   # the band's lowest elevation
    rig = light.outdoor(g("time", "late_morning"), sun_azimuth=g("sun_azimuth", 158.0), sun_elevation=g("sun_elevation", 46.0),
                        cloud_band=(g("cloud_lo", 1.0), g("cloud_hi", band_top - 2.0)), cloud_seed=g("cloud_seed", 2),
                        clouds=g("clouds", 0.25), ground=g("ground", "#6f7a4c"), exposure=g("exposure", None),
                        haze_density=g("haze", 2.2e-5))
    kit.cycles_quality(diffuse=3, glossy=4, transmission=8, transparent=24, clamp_indirect=5.0)
    bpy.context.scene.cycles.debug_use_compact_bvh = True                           # about 100 MB less at full size
    cam = view.camera(clip=(0.5, 200000.0))

    # ---- where Clover stands: on the leaf, her size set in pixels per unit, the leaf's face tipped to the camera
    d_c = view.depth(g("clover_ppu", 204.0))
    stand = view.point(g("clover_x", 800.0), g("clover_y", 1432.0), d_c)           # the leaf under her thorax
    tilt, lean = math.radians(g("leaf_tilt", 18.0)), math.radians(g("leaf_lean", -3.0))
    normal = unit(np.array([math.sin(lean), -math.sin(tilt), math.cos(tilt)]))
    s = _Page(bpy.context.scene.collection, view, rig.to_sun, d_c, stand, normal, g("blur", 24.0), g("focus", 0.0))
    for stage, make in (("leaf", _leaf_stage), ("clover", _clover), ("marigold", _marigold), ("garden", _garden),
                        ("flowers", _flowers)):
        if on[stage]:
            make(g, s)
        _mem(g, stage)
    if not on["garden"]:                                                            # a plain ground in its place
        kit.grid(2, 2, lambda u, v: np.stack([(u - 0.5) * 6e4, (v - 0.5) * 6e4, np.zeros_like(u)], -1)).to_object(
            "ground", material=kit.mat_soft("ground", "#5c7a3a", rough=0.95, spec=0.05))

    # ---- the lens: sharp on Clover's eyes (or, without her, on her plane), open just far enough that the far garden
    # is `blur` pixels soft
    focus = s.focus or d_c
    kit.depth_of_field(cam, focus, view.lens_radius(focus, s.blur))
    STATS["focus"] = round(focus, 2)
    print("stage:", STATS, flush=True)
    _mem(g, "the build")


def key_objects():
    return dict(_key)
