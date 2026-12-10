"""The honeybees of *Clover and the Honey Dance*: one rig, five kinds, as parameterised geometry for Blender + Cycles.

    root = make_bee(collection, kind="clover", pose="stand", expression="wonder", pollen=0.6, location=p, normal=n)
    root = make_clover(collection, pose={...}, expression={...})            # Clover, hovering (the portrait's call)

Kinds (KINDS): "clover" (the tip of her LEFT antenna curls into a loop), "marigold" (nicked, frayed wing outlines and a
worn, shiny dark patch on top of the thorax), "queen" (a longer, slimmer, tapering abdomen and a little larger),
"worker" (no marks; size, hue, fuzz and small pose details vary with the seed) and "sister" (a fresh young worker).

Units are bee units (Clover's thorax radius = 1 = 2 mm). A bee's own axes: forward = -Y, up = +Z, her LEFT = +X.

Body plan, fixed: head + thorax + abdomen in one seamless skin (a smooth union of signed-distance shapes, meshed
here), six legs from the thorax with flat, wide hind tibiae (the pollen baskets), four wings (two per side, the front
pair larger), two antennae each bent once at an elbow, two compound eyes under clear corneas, three ocelli, fuzz as
hair curves.

Pose and expression are dictionaries over DEFAULT_POSE / DEFAULT_EXPRESSION; a string names a preset from POSES /
EXPRESSIONS, and pose("sip", tongue=2.0) / expression("joy", smile=0.8) give a preset with overrides. A pose with
`ground` set stands on a surface: `location` is then the point of the surface under her thorax, `normal` the surface
normal (pass (0, 0, -1) to hang under a flower) and yaw the heading about that normal; her feet are solved onto the
plane. A flying pose (ground None) has `location` at the thorax centre and pitch / yaw / roll in the world.

Levels of detail: lod 0 is a hero (dense skin, 7,000 hairs per square unit), lod 1 a mid-distance bee (a quarter of
the hairs, thicker), lod 2 a crowd bee (three objects: one vertex-coloured mesh, wings, a hint of fuzz) that
`crowd_source()` also builds as hidden instancing sources for `storybook3d.cast.swarm`.

Objects a shot may need, by name: '<name>.cornea.L' / '.R' (origins at the eye centres: focus targets, and where
storybook3d.cast.eyes.glints paints her catchlights; lod 0 and 1), the collection '<name>.eyes' holding both corneas,
the empty '<name>.mouth', her skin '<name>.body' and its coat of fuzz '<name>.fuzz'. Paint catchlights rather than
light the eyes with a lamp linked to '<name>.eyes': linked lamps gave two different pictures from one build across
fresh processes.
Helpers for a shot: eye_objects(root), eyes_collection(root), mouth_point(root), body_point(root, part, local),
nectar_drop(collection, a, b) (the drop passed mouth to mouth), rig(root), world_matrix(root), surface_basis(normal,
yaw, heading), placed(...) (where make_bee would put a bee, without building her), stretched(rig, along) (a rig
as lengthen would leave it), antenna_loop(root) (her curl), pack_pellets(root, collection, grains) (grains bedded in
her pellets), grains(points, rng, size) (loose pollen), dust_on(head, count, rng, size) (pollen shaken onto a flower
head's crown) and feet_on(surface, basis, feet, sink, reach) (leg targets that stand her feet on a lumpy surface).
Changing a built bee, each once and in this order: bend_tail(root, start_share, angle), then lengthen(root, along)
(a laying queen; tail_tip works out where her tail will end before she is built); and milky_wings(roots) (wings that
read from a distance) and drop_fuzz(root).

Wing blur is modelled (pose wing_blur: ghost wings across the stroke); the waggle (pose waggle) is real motion blur
on the keyed root, so a shot with a waggling bee calls enable_motion_blur(). Both verify byte-identical.

Memory, measured at 3200 x 1600 without the denoiser: five lod 0 bees at 5,200 hairs per square unit peak at 1.7 GB.
A lod 0 bee is about 150,000 skin vertices and 175,000 hair strands at the default 7,000; a lod 1 bee 43,000 and
43,000; a lod 2 bee 12,000 and 5,500, and instanced copies of it cost almost nothing more. fuzz_density (with
fuzz_width to keep the coat closed) is the lever for a bee that is small in the frame.
"""
import math
from typing import NamedTuple

import bpy
import numpy as np

from .. import core as kit
from ..core import Geo, lin, lin3, rot, frame, apply, unit, smoothstep

# ------------------------------------------------------------------------------------------------- design constants

AMBER = "#e8a92c"
FACE = "#ecae33"
BELLY = "#ecb445"
CHEEK = "#e9802a"
TAWNY = "#9a6a35"
THORAX_FUZZ = "#9c5c24"       # the fuzz reads a little cooler than the skin under it, so it starts warmer
DARK = "#3b2a1a"
BALD = "#1d130c"
EYE = "#2a1a12"
EYE_GLOW = "#6b3312"
MOUTH = "#6e2f10"
TONGUE = "#a2491f"
VEIN = "#2e2015"
FUZZ_TIP = "#e9b05e"
WAX = "#f6ecc6"
NECTAR = "#f7c552"
POLLEN_YELLOW = "#ffd21f"     # the clover and apple trips
HUE_WARM, HUE_PALE = "#c5731b", "#f0c04e"

THORAX_R = (0.96, 1.0, 0.93)         # x (side), y (fore-aft), z (up)
HEAD_R = (1.06, 0.82, 0.97)
HEAD_C = (0.0, -1.38, 0.34)          # 1.38 forward, 0.34 up
NECK_PIVOT = (0.0, -0.85, 0.15)
ABDOMEN_R = (0.83, 1.70, 0.79)       # slim: a honeybee's abdomen is about twice as long as it is wide
WAIST = (0.0, 0.95, -0.08)
BANDS = ((-0.30, -0.06), (0.17, 0.40), (0.62, 0.84))   # dark bands along the abdomen axis, -1 waist .. +1 tip
QUEEN_BANDS = ((-0.42, -0.30), (-0.10, 0.03), (0.22, 0.35), (0.52, 0.64), (0.80, 0.92))

EYE_R = (0.33, 0.44, 0.21)           # half width, half height, half depth: big, for appeal
EYE_AZ, EYE_EL, EYE_ROLL = 32.0, -7.0, 5.0

CURL_R = 0.14        # radius of the loop at Clover's left antenna tip, head units

KINDS = {
    # curl: loop on the LEFT antenna tip; curl_radius its radius (head units), larger so it reads when she is small
    # on the page. antenna_width: thickness factor of both antennae and their beads. wear: nicks cut into the wing
    # outlines. bald: worn shiny patch on the thorax. queen: long tapering abdomen. size: overall scale. fuzz_len /
    # fuzz_bright: fuzz length factor and brightness shift. hue (-1 pale .. +1 deep) and value tone the amber. vary:
    # seeded variation of size, hue, value and fuzz. vein_width: thickness factor of the wing veins (not the edge
    # vein); vein_color and vein_alpha their colour and how much of it is there (1 opaque; a close look at a wing
    # wants about 0.7 width, a warm brown and 0.4); rim_alpha, when given, draws the edge vein apart at its own
    # alpha (a little above vein_alpha keeps the outline). The defaults are the near-black opaque veins. A crowd bee
    # (lod 2) takes vein_width and vein_color and leaves the two alphas out: its veins are a pixel or less.
    "clover": dict(curl=True, fuzz_bright=0.04),
    "marigold": dict(wear=1.0, bald=1.0, fuzz_len=0.9, fuzz_bright=-0.07, hue=0.25, value=0.96),
    "queen": dict(queen=1.0, size=1.13, hue=0.35),
    "worker": dict(vary=1.0),
    "sister": dict(size=0.95, fuzz_len=1.12, fuzz_bright=0.08, hue=-0.2),
}
DESIGN = dict(curl=False, curl_radius=CURL_R, antenna_width=1.0,
              wear=0.0, bald=0.0, queen=0.0, size=1.0,
              fuzz_len=1.0, fuzz_bright=0.0, hue=0.0, value=1.0, vary=0.0,
              vein_width=1.0, vein_color=VEIN, vein_alpha=1.0, rim_alpha=None)

DEFAULT_POSE = dict(
    pitch=16.0,        # nose up, degrees (relative to the surface when standing)
    yaw=0.0,           # about up (or the surface normal); positive turns her to her own left
    roll=0.0,
    head_turn=0.0,     # positive turns the head to her left
    head_nod=0.0,      # positive looks down
    head_tilt=0.0,     # positive tips the head toward her left shoulder
    wing_raise=44.0,   # forewing dihedral, degrees above level
    wing_sweep=20.0,   # forewing sweep back, degrees
    wing_twist=-12.0,  # wing pitch about its span; negative lifts the leading edge
    wing_droop=0.0,    # lowers a swept-back wing along the abdomen, degrees (wings at rest)
    wings={},          # per-wing overrides {"fore.L": (raise, sweep, twist), "hind": ...}; "hind" sets both sides
    wing_blur=0,       # 0 still wings, or the number of ghost wings spread over wing_arc (a beating blur)
    wing_arc=(-20.0, 62.0),   # forewing raise at the two ends of the stroke, degrees
    leg_tuck=0.25,     # flying: 0 dangling .. 1 folded under the body
    leg_reach=0.0,     # flying: 0 .. 1 legs stretched down and forward to land
    ground=None,       # standing: height of the thorax centre above the surface (raised if the body would touch)
    clearance=True,    # standing: False lets the abdomen go below the surface (the Queen laying into a cell)
    stride=0.0,        # standing: -1 .. 1 walking phase (one tripod of feet forward, the other back)
    step_lift=0.0,     # standing: 0 .. 1 lift of the forward tripod's feet
    legs={},           # per-leg overrides, keys "front.L" or "front" (both sides, given for the left one):
                       #   ("fk", (az, dep), (az, dep), (az, dep))  femur, tibia, foot angles
                       #   ("toe", x, y, z)                          toe at a point in her own frame
                       #   ("foot", x, y, lift)                      toe on the surface, in surface coordinates
    abdomen_curl=0.0,  # extra tail-down, degrees
    antenna_perk=0.0,  # degrees; positive lifts the antennae
    antenna_fwd=0.0,   # degrees; swings the outer segments forward and down (reaching, smelling)
    antenna_target=None,   # world point (or {"L": point, "R": point}) the antenna tips reach for
    curl_face=None,        # world point (the camera) the loop at a curled tip turns flat to, so it reads as a loop
    tongue=0.0,        # length of the straw tongue (proboscis); 0 hides it
    tongue_dir=(0.0, -0.75, -0.66),   # its direction in the head's frame (forward and down)
    tongue_target=None,    # world point the tongue tip reaches (sets length and direction)
    waggle=0.0,        # degrees either side: keys the root to swing about the head for motion blur
    wax=0.0,           # 0 .. 1 pale wax flakes under the abdomen
)
DEFAULT_EXPRESSION = dict(
    eye_open=0.92,     # upper lid: the share of the eye's height that shows to someone looking at the face,
                       # 0 closed .. 1 wide (no lid from 0.97)
    eye_size=1.0,      # scales both eyes
    smile=0.6,         # -1 a worried arc .. 0 flat .. 1 big curve
    smirk=0.0,         # -1 .. 1 lifts her left mouth corner and lowers the right
    mouth_open=0.3,    # 0 a line .. 1 wide open
    mouth_width=1.0,
    brow_tilt=0.0,     # lid tilt, degrees: positive lifts the inner ends (wonder), negative lowers them (stern)
    lower_lid=0.0,     # 0 none .. 1 a happy squint from below
    blush=1.0,         # cheek colour
)

_REST = dict(ground=1.40, pitch=4.0, abdomen_curl=-9.0, wing_raise=14.0, wing_sweep=66.0, wing_twist=0.0,
             wing_droop=10.0, wings={"hind": (8.0, 80.0, 0.0)})
_OPEN = dict(wing_raise=30.0, wing_sweep=46.0, wing_twist=-6.0, wing_droop=4.0, wings={"hind": (18.0, 66.0, -3.0)})
POSES = {
    "hover": {},
    "fly": dict(pitch=7.0, leg_tuck=0.9, abdomen_curl=5.0, wing_blur=7, wing_sweep=8.0),
    "stand": dict(_REST),
    "perch": {**_REST, **_OPEN},                                      # standing with the wings half open
    "walk": {**_REST, **_OPEN, "stride": 0.85, "step_lift": 1.0, "head_turn": 8.0, "antenna_perk": 6.0},
    "land": dict(pitch=30.0, leg_reach=1.0, wing_raise=64.0, wing_sweep=4.0, wing_twist=-30.0, abdomen_curl=20.0,
                 head_nod=16.0, antenna_perk=8.0),
    "hang": {**_REST, "pitch": 2.0, "head_nod": -8.0},                # pass normal=(0, 0, -1)
    "sip": {**_REST, "pitch": -5.0, "head_nod": 14.0, "tongue": 1.5, "antenna_fwd": 28.0},
    "comb": {**_REST, **_OPEN, "pitch": 9.0, "head_tilt": -7.0, "head_turn": 10.0,
             "legs": {"front.L": ("toe", 0.80, -1.86, -0.28), "front.R": ("toe", -0.86, -0.72, 0.46),
                      "mid.L": ("toe", 1.12, 1.05, -0.62)}},
    "waggle": {**_REST, **_OPEN, "pitch": 3.0, "waggle": 8.0, "antenna_perk": 8.0, "stride": 0.3},
    "fan": {**_REST, "pitch": -9.0, "abdomen_curl": -20.0, "head_nod": 8.0, "wing_blur": 7, "wing_sweep": 18.0,
            "wing_twist": -10.0, "wing_droop": 0.0, "wing_arc": (-8.0, 72.0), "wings": {}},
    "pass_nectar": {**_REST, "pitch": 6.0, "head_nod": -3.0, "tongue": 0.42, "tongue_dir": (0.0, -1.0, -0.2),
                    "antenna_fwd": 34.0},
    "guard": {**_REST, **_OPEN, "pitch": 13.0, "abdomen_curl": -22.0, "antenna_perk": 10.0, "antenna_fwd": 12.0,
              "legs": {"front": ("toe", 1.30, -1.78, -0.42)}},
    "build_wax": {**_REST, "pitch": -2.0, "head_nod": 24.0, "abdomen_curl": 4.0, "wax": 1.0, "antenna_fwd": 30.0,
                  "legs": {"front": ("toe", 0.30, -2.02, -0.66)}},
    "attend": {**_REST, "pitch": 3.0, "antenna_fwd": 48.0, "antenna_perk": -6.0},
    "lay": {**_REST, "pitch": 9.0, "abdomen_curl": 26.0, "clearance": False},             # the Queen lowering her abdomen into a cell
}
EXPRESSIONS = {
    # "_pose" holds small additions to head and antenna angles that belong to the expression
    "neutral": {},
    "wonder": dict(eye_open=1.0, eye_size=1.06, smile=0.55, mouth_open=0.6, mouth_width=0.8, brow_tilt=6.0,
                   _pose=dict(antenna_perk=9.0, head_tilt=4.0)),
    "concentration": dict(eye_open=0.74, smile=0.2, mouth_open=0.0, mouth_width=0.7, brow_tilt=-6.5, lower_lid=0.4,
                          _pose=dict(antenna_fwd=10.0)),
    # Warm faces lift the lower lid (a smile in the cheeks) and keep the upper lid high: a low upper lid reads
    # drowsy or smug on these big eyes, not warm.
    "pride": dict(eye_open=0.9, smile=1.0, mouth_open=0.12, lower_lid=0.44, brow_tilt=4.0, blush=1.5,
                  _pose=dict(head_nod=-7.0, antenna_perk=6.0)),
    "joy": dict(eye_open=0.86, smile=1.0, mouth_open=0.95, mouth_width=1.12, lower_lid=0.62, brow_tilt=4.0,
                blush=1.4, _pose=dict(antenna_perk=12.0, head_tilt=-5.0)),
    "nervous": dict(eye_open=0.84, eye_size=1.03, smile=-0.4, mouth_open=0.1, mouth_width=0.72, brow_tilt=12.0,
                    blush=0.6, _pose=dict(antenna_perk=-20.0, head_nod=4.0)),
    "startled": dict(eye_open=1.0, eye_size=1.13, smile=-0.05, mouth_open=0.85, mouth_width=0.5, brow_tilt=5.0,
                     blush=0.5, _pose=dict(antenna_perk=22.0, head_nod=-4.0)),
    "warm_smile": dict(eye_open=0.86, smile=0.9, smirk=0.45, mouth_open=0.1, lower_lid=0.46, brow_tilt=6.0,
                       _pose=dict(head_tilt=6.0)),
    "approving": dict(eye_open=0.84, smile=0.75, mouth_open=0.0, lower_lid=0.5, brow_tilt=5.0, blush=1.2,
                      _pose=dict(head_nod=5.0)),
}

LOD = {
    0: dict(cell=0.02, fuzz=7000.0, fuzz_w=1.0, strand=5, leg_fuzz=0.3, sides=12, eye=(48, 24), wing=(44, 12), vein=6,
            dust=320),
    1: dict(cell=0.04, fuzz=1800.0, fuzz_w=1.9, strand=4, leg_fuzz=0.0, sides=8, eye=(28, 14), wing=(28, 8), vein=4,
            dust=140),
    2: dict(cell=0.08, fuzz=230.0, fuzz_w=4.8, strand=3, leg_fuzz=0.0, sides=5, eye=(12, 8), wing=(14, 4), vein=3,
            dust=0),
}

_RIGS = {}     # root name -> what was built (for attendants, mouths and nectar drops in the same process)


def _merge(geos):
    """Geo.merge with the attributes in sorted order: core's merge collects their names in a set, whose order
    changes from process to process, and a mesh's attribute order is part of the build."""
    g = Geo.merge(geos)
    g.attrs = {k: g.attrs[k] for k in sorted(g.attrs)}
    return g


def P(fwd=0.0, up=0.0, left=0.0):
    return np.array([left, -fwd, up], np.float64)


def pose(name="hover", **over):
    """A named pose with overrides, e.g. pose("sip", tongue=2.0, head_nod=20)."""
    return {**POSES[name], **over}


def expression(name="neutral", **over):
    """A named expression with overrides, e.g. expression("joy", mouth_open=0.7)."""
    return {**EXPRESSIONS[name], **over}


def design_for(kind, seed=7, **over):
    """The design numbers of a kind; a worker's vary with the seed. `over` replaces any of them after that
    variation, so a number given is the number used. vary belongs to the kind (a bee that varies is a "worker");
    curl_radius needs a kind that curls, or curl=True; curl_radius, antenna_width and vein_width must be above 0;
    vein_alpha and rim_alpha (when given) lie in (0, 1]; vein_color is a "#rrggbb" colour. A crowd bee (lod 2)
    ignores vein_alpha and rim_alpha."""
    unknown = sorted(set(over) - set(DESIGN))
    if unknown:
        raise ValueError(f"unknown design numbers {unknown}; known: {sorted(DESIGN)}")
    if "vary" in over:
        raise ValueError('vary belongs to the kind: make a "worker" for a bee that varies')
    d = {**DESIGN, **KINDS[kind]}
    if d["vary"]:
        r = np.random.default_rng([seed, 5])
        d.update(size=d["size"] * r.uniform(0.94, 1.05), hue=r.uniform(-0.45, 0.6), value=r.uniform(0.9, 1.05),
                 fuzz_len=r.uniform(0.86, 1.1), fuzz_bright=r.uniform(-0.06, 0.05))
    d.update(over)
    if "curl_radius" in over and not d["curl"]:
        raise ValueError(f"curl_radius does nothing on a {kind} without curl=True")
    for k in ("curl_radius", "antenna_width", "vein_width"):
        if not d[k] > 0:
            raise ValueError(f"{k} must be above 0, not {d[k]}")
    _check_alpha("vein_alpha", d["vein_alpha"])
    _check_alpha("rim_alpha", d["rim_alpha"], optional=True)
    if not _is_hex(d["vein_color"]):
        raise ValueError(f'vein_color must be a "#rrggbb" colour, not {d["vein_color"]!r}')
    return d


def _check_alpha(name, value, optional=False):
    """An alpha design number lies in (0, 1]; an optional one may also be None."""
    if value is None and optional:
        return
    if value is None or not 0.0 < value <= 1.0:
        raise ValueError(f"{name} must lie in (0, 1], not {value}")


def _is_hex(c):
    """Whether c is a "#rrggbb" colour, the form core.lin reads."""
    return isinstance(c, str) and len(c) == 7 and c[0] == "#" and all(h in "0123456789abcdefABCDEF" for h in c[1:])


def _resolve(pose_spec, expr_spec, design, seed):
    e = {"preset": expr_spec} if isinstance(expr_spec, str) else dict(expr_spec or {})
    e = {**EXPRESSIONS[e.pop("preset", "neutral")], **e}
    hint = e.pop("_pose", {})
    p = {"preset": pose_spec} if isinstance(pose_spec, str) else dict(pose_spec or {})
    given = set(p) - {"preset"}
    p = {**DEFAULT_POSE, **POSES[p.pop("preset", "hover")], **p}
    for k, v in hint.items():
        p[k] = p[k] + v
    if design["vary"]:                                                              # small seeded pose details
        r = np.random.default_rng([seed, 6])
        for k, a in (("head_turn", 7.0), ("head_tilt", 4.0), ("antenna_perk", 7.0), ("head_nod", 3.0)):
            j = r.uniform(-a, a)
            if k not in given:
                p[k] = p[k] + j
    return p, {**DEFAULT_EXPRESSION, **e}


def _tone(hexcol, design):
    c = lin3(hexcol)
    h = float(np.clip(design["hue"], -1, 1))
    target = lin3(HUE_WARM) if h > 0 else lin3(HUE_PALE)
    return (c * (1 - 0.45 * abs(h)) + target * 0.45 * abs(h)) * design["value"]


def surface_basis(normal=(0, 0, 1), yaw=0.0, heading=None):
    """3x3 frame of a bee on a surface: columns are her left, her back and the surface normal. With no heading the
    zero direction is world -Y laid on the surface (world +Z on an upright surface such as a comb face, so yaw 0
    runs straight up the comb); yaw turns her to her left about the normal."""
    n = unit(normal)
    if heading is not None:
        f = np.asarray(heading, np.float64)
        f = f - n * np.dot(f, n)
    else:
        f = np.array([0.0, -1.0, 0.0]) - n * -n[1]
        if np.linalg.norm(f) < 0.3:
            f = np.array([0.0, 0.0, 1.0]) - n * n[2]
    f = rot(n, yaw) @ unit(f)
    return np.stack([np.cross(-f, n), -f, n], 1)


# ------------------------------------------------------------------------------------------------- the skin


class Body:
    """The skin as a signed-distance field, plus the frames that everything attached to it hangs from."""

    def __init__(self, pose, expr, design):
        self.pose, self.expr, self.design = pose, expr, design
        q = design["queen"]
        self.abd_r = np.array(ABDOMEN_R) * (1 - 0.05 * q, 1 + 0.62 * q, 1 - 0.05 * q)
        self.taper = 0.36 + 0.22 * q
        self.bands = QUEEN_BANDS if q > 0.5 else BANDS
        self.eye_r = np.array(EYE_R) * expr["eye_size"]
        Rh = rot("z", pose["head_turn"]) @ rot("x", pose["head_nod"]) @ rot("y", pose["head_tilt"])
        piv = np.array(NECK_PIVOT)
        self.H = frame(piv + Rh @ (np.array(HEAD_C) - piv), Rh)                    # head frame, origin at the head centre
        Ra = rot("x", -(15.0 + pose["abdomen_curl"]))
        self.A = frame(np.array(WAIST) + Ra @ np.array([0.0, self.abd_r[1] - 0.05, 0.065]), Ra)   # y toward the tail
        self.eyes = {s: self._eye_frame(s) for s in ("L", "R")}
        self.mouth_pts, self.mouth_r = self._mouth()
        self.antenna_base = {s: self.on_head(0.27 * sx, 0.56) for s, sx in (("L", 1), ("R", -1))}
        self.col = {k: _tone(v, design) for k, v in (("amber", AMBER), ("face", FACE), ("belly", BELLY),
                                                     ("tawny", TAWNY), ("thorax_fuzz", THORAX_FUZZ))}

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
        return frame(p - n * self.eye_r[2] * 0.50, R)                              # head-local eye frame: x side, y up, z out

    def _mouth(self):
        """Carving spheres along the smile, head-local: (K,3) centres and (K,) radii."""
        e = self.expr
        smile, opn = e["smile"], e["mouth_open"]
        w = (0.19 + 0.07 * abs(smile)) * e["mouth_width"]
        s = np.linspace(-1, 1, 17)
        r = 0.016 + (0.016 + 0.085 * opn) * (1 - s ** 2) ** 0.8
        z = -0.585 + 0.15 * smile * s ** 2 + 0.05 * e["smirk"] * s - (r - r[0]) * 0.85   # top edge stays on the smile line
        pts = np.array([self.on_head(w * si, zi) for si, zi in zip(s, z)])
        return pts, r

    def mouth_point(self):
        """Root-space point just in front of the middle of the mouth."""
        p = self.on_head(0.0, -0.62)
        return apply(self.H, p + self.head_normal(p) * 0.04)

    # -- distances to the named parts, in root space
    def parts(self, p):
        p = np.asarray(p, np.float32)
        hp = (p - self.H[:3, 3].astype(np.float32)) @ self.H[:3, :3].astype(np.float32)
        ap = (p - self.A[:3, 3].astype(np.float32)) @ self.A[:3, :3].astype(np.float32)
        ry = float(self.abd_r[1])
        taper = 1.0 - self.taper * smoothstep(-0.2 * ry, ry, ap[:, 1])
        apw = ap / np.stack([taper, np.ones_like(taper), taper], 1)
        d = {
            "thorax": kit.sd_ellipsoid(p, THORAX_R),
            "head": kit.sd_ellipsoid(hp, HEAD_R),
            "abdomen": kit.sd_ellipsoid(apw, self.abd_r) * 0.8,
            "waist": kit.sd_capsule(p, P(-0.78, -0.02), apply(self.A, [0, -(ry - 0.2), 0.0]), 0.26),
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
                h = kit.smax(h, -kit.sd_ellipsoid(e, self.eye_r * 1.03), 0.035)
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
        """Per-point skin attributes: base colour, band and mouth signed distances, fuzz density, the worn patch,
        part weights."""
        d, hp, ap = self.parts(p)
        p = np.asarray(p, np.float32)
        names = ("thorax", "head", "abdomen", "waist", "neck")
        D = np.stack([d[n] for n in names], 1)
        D[:, 3] += 0.02
        D[:, 4] += 0.10                                                             # the neck hides under the fuzz
        W = np.exp(-(D - D.min(1, keepdims=True)) / 0.045)
        W /= W.sum(1, keepdims=True)
        c = self.col
        face = smoothstep(0.1, 0.75, -hp[:, 1] / HEAD_R[1])[:, None]
        head_col = c["amber"] * (1 - face) + c["face"] * face
        cheek = np.exp(-(((np.abs(hp[:, 0]) - 0.62) / 0.26) ** 2 + ((hp[:, 2] + 0.52) / 0.2) ** 2))[:, None] * face
        cheek = np.clip(0.36 * self.expr["blush"] * cheek, 0, 0.9)
        head_col = head_col * (1 - cheek) + lin3(CHEEK) * cheek
        belly = smoothstep(0.1, 0.8, -ap[:, 2] / self.abd_r[2])[:, None]
        abd_col = c["amber"] * (1 - belly) + c["belly"] * belly
        col = (W[:, 0:1] * c["tawny"] + W[:, 1:2] * head_col + W[:, 2:3] * abd_col
               + (W[:, 3:4] + W[:, 4:5]) * lin3(DARK))
        ry = float(self.abd_r[1])
        t = ap[:, 1] / ry
        band = np.max([np.minimum(t - a, b - t) for a, b in self.bands], 0) * ry
        band = np.where(W[:, 2] > 0.5, band, -1.0)
        mouth = np.full(len(hp), 1e3, np.float32)
        for mc, mr in zip(self.mouth_pts, self.mouth_r):
            mouth = np.minimum(mouth, kit.sd_sphere(hp, mc, mr))
        e = np.sqrt((p[:, 0] / 0.60) ** 2 + ((p[:, 1] - 0.10) / 0.70) ** 2)
        bald = self.design["bald"] * W[:, 0] * smoothstep(1.0, 0.62, e) * smoothstep(0.25, 0.5, p[:, 2])
        fuzz = (W[:, 0] + W[:, 4]
                + W[:, 1] * smoothstep(-0.30, 0.12, hp[:, 1]) * 0.9
                + W[:, 2] * 0.75 * smoothstep(1.02, 0.8, t))
        thin = self.design["bald"] * W[:, 0] * smoothstep(1.7, 0.8, e) * smoothstep(0.0, 0.45, p[:, 2])
        fuzz = fuzz * (1.0 - 0.97 * smoothstep(0.1, 0.6, bald)) * (1.0 - 0.45 * thin)
        return dict(col=col, band=band, mouth=mouth, fuzz=fuzz, bald=bald, thin=thin, w=W, hp=hp, ap=ap)

    def colour_at(self, sh):
        """The skin colour the shader will show, from shade() output (used for hair roots)."""
        k = smoothstep(-0.02, 0.02, sh["band"])[:, None]
        return sh["col"] * (1 - k) + lin3(DARK) * k

    def bounds(self):
        lo, hi = np.full(3, 1e9), np.full(3, -1e9)
        for M, r in ((np.eye(4), THORAX_R), (self.H, HEAD_R), (self.A, self.abd_r)):
            ext = np.sqrt(((M[:3, :3] * np.asarray(r)) ** 2).sum(1)) + 0.26
            lo, hi = np.minimum(lo, M[:3, 3] - ext), np.maximum(hi, M[:3, 3] + ext)
        return lo, hi

    def lowest(self, Rb, abdomen=True):
        """Lowest height of the skin along a surface normal, for body axes Rb (3x3, body -> surface)."""
        d = kit.unit(np.random.default_rng(0).normal(size=(600, 3)))
        low = 1e9
        parts = [(np.eye(4), np.array(THORAX_R)), (self.H, np.array(HEAD_R))] + ([(self.A, self.abd_r)] if abdomen else [])
        for M, r in parts:
            low = min(low, float((apply(M, d * r) @ Rb.T)[:, 2].min()))
        return low

    def mesh(self, cell):
        lo, hi = self.bounds()
        geo = kit.surface_nets(self.field, lo, hi, cell)
        sh = self.shade(geo.verts)
        n = len(geo.verts)
        geo.attrs = {"col": np.concatenate([sh["col"], np.ones((n, 1))], 1).astype(np.float32),
                     "band": sh["band"].astype(np.float32), "mouth": sh["mouth"].astype(np.float32),
                     "bald": sh["bald"].astype(np.float32), "gloss": np.zeros(n, np.float32)}
        return geo, sh


def _instancer_tint(N, col):
    tint = N.new("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name="tint").outputs["Color"]
    mix = N.new("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY",
                inputs={"Factor_Float": 1.0, "A_Color": col, "B_Color": tint})
    return N.out(mix, "Result_Color")


def mat_skin(name="bee.skin", sss=0.8, instanced=False):
    """Body skin: colour from the 'col' attribute, crisp abdomen bands from the 'band' distance, the dark inside of
    the mouth from 'mouth', a dark polished patch where 'bald' or 'gloss' is set, warm subsurface so thin parts
    glow. instanced=True multiplies the colour by the instancer's 'tint' attribute (crowds)."""
    m, N = kit.material(name)
    wobble = N.math("MULTIPLY", N.math("SUBTRACT", N.noise(9.0, 2.0), 0.5), 0.035)
    band = N.smooth(N.math("ADD", N.attr("band"), wobble), -0.022, 0.022)
    col = N.mix(band, N.attr("col", "Color"), lin(DARK))
    col = N.mix(N.smooth(N.attr("mouth"), 0.016, 0.002), col, lin(MOUTH))
    bald = N.smooth(N.attr("bald"), 0.15, 0.6)
    col = N.mix(bald, col, lin(BALD))
    if instanced:
        col = _instancer_tint(N, col)
    if sss <= 0.0:                                                                  # without subsurface the amber turns pale:
        warm = N.new("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY",      # deepen it to match the heroes
                     inputs={"Factor_Float": 1.0, "A_Color": col, "B_Color": (0.94, 0.80, 0.62, 1.0)})
        col = N.out(warm, "Result_Color")
    shiny = N.math("MAXIMUM", bald, N.attr("gloss"))
    p = N.principled(**{"Base Color": col, "Roughness": N.math("MULTIPLY_ADD", shiny, -0.30, 0.42),
                        "Specular IOR Level": N.math("MULTIPLY_ADD", shiny, 0.4, 0.35), "Sheen Weight": 0.25,
                        "Sheen Roughness": 0.4, "Coat Weight": N.math("MULTIPLY_ADD", shiny, 0.85, 0.08),
                        "Coat Roughness": N.math("MULTIPLY_ADD", shiny, -0.17, 0.25),
                        "Subsurface Weight": N.math("MULTIPLY_ADD", shiny, -0.85 * sss, sss),
                        "Subsurface Radius": (1.0, 0.40, 0.14), "Subsurface Scale": 0.16})
    N.set(p, "Normal", N.bump(N.noise(55.0, 2.0), 0.05, 0.01))
    N.output(p)
    return m


def mat_fuzz_tinted(name):
    """Fuzz for crowds: the strand colours (root to tip) multiplied by the instancer's 'tint', on a plain soft
    surface instead of the hair shader: no light paths through the strands, which is cheaper to trace and does not
    show at that size."""
    m, N = kit.material(name)
    info = N.new("ShaderNodeHairInfo")
    t = N.math("POWER", info.outputs["Intercept"], 1.4)
    col = _instancer_tint(N, N.mix(t, N.attr("root_col", "Color"), N.attr("tip_col", "Color")))
    p = N.principled(**{"Base Color": col, "Roughness": 0.7, "Specular IOR Level": 0.2, "Sheen Weight": 0.5,
                        "Sheen Roughness": 0.5})
    N.output(p)
    return m


def mat_wing_ghost(name, alpha=0.2):
    """One of the ghost wings that make a beating blur: milky, soft-edged (fading toward its outline, read from
    'uvw'), mostly see-through."""
    m, N = kit.material(name)
    uv = N.new("ShaderNodeSeparateXYZ", inputs={0: N.attr("uvw", "Vector")})
    u, v = uv.outputs[0], uv.outputs[1]
    across = N.smooth(N.math("MULTIPLY", N.math("MULTIPLY", v, N.math("SUBTRACT", 1.0, v)), 4.0), 0.0, 0.75)
    along = N.math("MULTIPLY", N.smooth(u, 0.0, 0.2), N.smooth(u, 1.0, 0.55))
    a = N.math("MULTIPLY", N.math("MULTIPLY", across, along), alpha)
    milk = N.principled(**{"Base Color": (0.93, 0.92, 0.90, 1.0), "Roughness": 0.5, "Specular IOR Level": 0.3,
                           "Subsurface Weight": 0.0})
    tr = N.new("ShaderNodeBsdfTranslucent", inputs={"Color": (1.0, 0.98, 0.94, 1.0)})
    body = N.new("ShaderNodeMixShader", inputs={0: 0.5, 1: milk.outputs[0], 2: tr.outputs[0]})
    clear = N.new("ShaderNodeBsdfTransparent", inputs={"Color": (1, 1, 1, 1)})
    N.output(N.new("ShaderNodeMixShader", inputs={0: a, 1: clear.outputs[0], 2: body.outputs[0]}).outputs[0])
    return m


def mat_wing_far(name, alpha=0.2):
    """A crowd bee's wing: a clear sheet would vanish at a few dozen pixels, so this one is a pale, slightly milky
    film that still lets the stripes under it show."""
    m, N = kit.material(name)
    lw = N.new("ShaderNodeLayerWeight", inputs={"Blend": 0.35})
    milk = N.principled(**{"Base Color": (0.86, 0.88, 0.90, 1.0), "Roughness": 0.25, "Specular IOR Level": 0.8})
    tr = N.new("ShaderNodeBsdfTranslucent", inputs={"Color": (0.95, 0.95, 0.92, 1.0)})
    body = N.new("ShaderNodeMixShader", inputs={0: 0.35, 1: milk.outputs[0], 2: tr.outputs[0]})
    clear = N.new("ShaderNodeBsdfTransparent", inputs={"Color": (0.95, 0.96, 0.97, 1.0)})
    a = N.math("ADD", alpha, N.math("MULTIPLY", lw.outputs["Fresnel"], 0.25))
    N.output(N.new("ShaderNodeMixShader", inputs={0: a, 1: clear.outputs[0], 2: body.outputs[0]}).outputs[0])
    return m


def mat_nectar(name="nectar"):
    m, N = kit.material(name)
    p = N.principled(**{"Base Color": lin(NECTAR), "Roughness": 0.03, "IOR": 1.38, "Transmission Weight": 0.85,
                        "Specular IOR Level": 0.6, "Coat Weight": 0.5, "Coat Roughness": 0.02})
    N.set(p, "Emission Color", lin(NECTAR))
    N.set(p, "Emission Strength", 0.12)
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


def _lid_threshold(eye_open, r, up, look_from_above=10.0):
    """The upper lid's cap threshold for an eye whose height shows `eye_open` of itself to someone looking at the
    face. The eye bulges and faces a little downward and the lid rides on the bulge, so a level look at the face
    meets the eye's own axis from about ten degrees above, and a lid cut at a plain fraction of the eye's height
    looks about a third lower than its number: this solves for the edge that looks right. The lid is a shell at 1.05
    times the eye's radii, so its edge is searched on that shell while the lower rim is the eye's own: at 0 the lid's
    edge lands on the picture where the lower rim is. eye_open is clamped to 0..1."""
    eye_open = min(1.0, max(0.0, float(eye_open)))
    th = math.radians(look_from_above)
    ry, rz = float(r[1]), float(r[2])

    def seen(y, k=1.0):                                                             # height on the picture of a front point
        return k * (ry * y * math.cos(th) - rz * math.sqrt(max(0.0, 1.0 - y * y)) * math.sin(th))

    top, bottom = seen(0.9, 1.05), seen(-0.866)                                     # where the lid leaves the head; the lower rim
    target = top - (1.0 - eye_open) * (top - bottom)
    lo, hi = -0.95, 0.95
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if seen(mid, 1.05) < target else (lo, mid)
    y = 0.5 * (lo + hi)
    u = unit(up)
    return y * u[1] + math.sqrt(1.0 - y * y) * u[2]


def eye_geos(body, side, detail=(48, 24)):
    """Head-space pieces of one eye: the frame, the cornea, the dark eye under it, the lids and the lash line (the
    last two may be None). All in the eye's own frame."""
    expr = body.expr
    sx = 1.0 if side == "L" else -1.0
    r = body.eye_r
    seg, rings = detail
    cornea = kit.uv_sphere(r, seg, rings)
    eye = kit.uv_sphere(r * np.array([0.965, 0.965, 0.60]), seg, rings)
    lids, lash = [], None
    tilt = math.radians(expr["brow_tilt"]) * sx
    up = np.array([math.sin(tilt), math.cos(tilt), 0.12])
    h = _lid_threshold(expr["eye_open"], r, up)
    capseg = max(16, seg * 5 // 6)
    if expr["eye_open"] < 0.97:
        g, edge = cap(up, h, r * 1.05, max(6, rings // 2 + 2), capseg)
        lids.append(g)
        lash = kit.tube(np.concatenate([edge, edge[:1]]), 0.013, 6 if seg > 20 else 4, round_start=False, round_end=False)
    if expr["lower_lid"] > 0.01:
        g, edge = cap(np.array([0.0, -1.0, 0.1]), 0.98 - 0.55 * expr["lower_lid"], r * 1.05, max(6, rings // 2 + 2), capseg)
        lids.append(g)
    return body.H @ body.eyes[side], cornea, eye, (_merge(lids) if lids else None), lash


_STEM_STEPS, _LOOP_STEPS = 56, 29      # points on an antenna up to its tip, and on a loop of radius CURL_R
_ELBOW_SPAN = 44                       # the elbow is the sharpest bend among the stem's first 44 points


def _loop_steps(radius):
    """Points on a loop of this radius: a larger loop is drawn as finely as one of CURL_R."""
    return max(_LOOP_STEPS, round(_LOOP_STEPS * radius / CURL_R))


def antenna_path(body, side, pose, curl_radius=0.0, target=None, face=None):
    """Head-local polyline: the scape, a straight first segment rising from the face; one clear elbow (about 110
    degrees at rest); the flagellum, a longer segment angling forward and out. With a curl_radius above 0 (head
    units) the LEFT one ends in a loop of that radius beyond that, rolling up and back from the tip: in the tip's
    vertical plane, or turned flat to the head-local point `face` (unless the tip points within about 17 degrees of
    it). target (head-local) makes the tip reach for a point. Returns _STEM_STEPS points, plus _loop_steps(radius)
    for a loop."""
    sx = 1.0 if side == "L" else -1.0
    base = body.antenna_base[side] * 0.96
    perk, fwd = pose["antenna_perk"], pose["antenna_fwd"]
    d1 = unit(rot("x", -perk + 0.35 * fwd) @ np.array([0.17 * sx, -0.10, 1.0]))
    d2 = unit(rot("x", -perk + fwd) @ np.array([0.62 * sx * (1 - 0.006 * fwd), -0.70, 0.16]))
    l1, l2 = 0.72, 0.9
    if target is not None:
        t = np.asarray(target, np.float64)
        reach = np.linalg.norm(t - base)
        if reach > (l1 + l2) * 0.98:
            t = base + (t - base) * ((l1 + l2) * 0.98 / reach)
        elbow = _ik2(base, t, l1, l2, np.array([0.25 * sx, 0.0, 1.0]))
        d1, d2 = unit(elbow - base), unit(t - elbow)
    elbow = base + l1 * d1
    f = 0.05                                                                        # a tight corner: an elbow, not a curve
    pts = [base, base + 0.5 * l1 * d1, elbow - 2.5 * f * d1, elbow - f * d1, elbow + f * d2, elbow + 2.5 * f * d2]
    pts += [elbow + l2 * ti * d2 + np.array([0, 0, 0.04]) * ti ** 2 for ti in np.linspace(0.3, 1.0, 5)]    # a slight lift
    path = kit.polyline(np.array(pts), _STEM_STEPS)
    R = float(curl_radius)
    if side == "L" and R > 0.0:
        end, tan = path[-1], unit(path[-1] - path[-2])
        upv = unit(np.array([0, 0, 1.0]) - tan * tan[2])
        if face is not None:
            flat = np.cross(unit(np.asarray(face, np.float64) - end), tan)
            if np.linalg.norm(flat) > 0.3:
                flat = unit(flat)
                upv = flat if flat @ upv >= 0.0 else -flat
        c = end + R * upv
        a = np.linspace(0, math.radians(405), _loop_steps(R) + 1)[1:]
        shrink = 1.0 - 0.18 * a / a[-1]
        side_drift = np.cross(tan, upv) * (R / 4) * sx
        loop = [c + shrink_i * R * (math.sin(ai) * tan - math.cos(ai) * upv) + side_drift * (ai / a[-1])
                for ai, shrink_i in zip(a, shrink)]
        path = np.concatenate([path, np.array(loop)])
    return path


def _taper(n):
    """Where each of an antenna's n points sits along its taper, 0 at the base and 1 at the tip. A loop takes the
    stretch of the taper it takes at _LOOP_STEPS points, however many it has."""
    loop = n - _STEM_STEPS
    if loop <= 0:
        return np.linspace(0, 1, n)
    full = np.linspace(0, 1, _STEM_STEPS + _LOOP_STEPS)
    at = np.interp(np.arange(1, loop + 1) * (_LOOP_STEPS / loop), np.arange(_LOOP_STEPS + 1, dtype=np.float64),
                   full[_STEM_STEPS - 1:])
    return np.concatenate([full[:_STEM_STEPS], at])


def antennae_of(design):
    """antennae_geo's curl_radius and width for a bee of these design numbers."""
    return dict(curl_radius=design["curl_radius"] if design["curl"] else 0.0, width=design["antenna_width"])


def antennae_geo(body, pose, targets, sides=10, face=None, curl_radius=0.0, width=1.0):
    """Both antennae in head space. targets: {"L": head-local point or None, "R": ...}; face: head-local point a
    loop turns flat to; curl_radius: the loop at the left tip (0: none); width: thickness factor of the antennae
    and their beads."""
    w = width
    geos = []
    for side in ("L", "R"):
        path = antenna_path(body, side, pose, curl_radius, targets.get(side), face)
        u = _taper(len(path))
        g = kit.tube(path, (0.056 - 0.026 * u ** 0.8) * w, sides)
        tip = kit.uv_sphere(0.046 * w, max(6, sides), max(4, sides * 2 // 3)).transformed(frame(path[-1]))
        bend = np.linalg.norm(np.diff(path[:_ELBOW_SPAN], n=2, axis=0), axis=1)    # the elbow: a bead on the joint
        joint = kit.uv_sphere(0.058 * w, max(6, sides), max(4, sides * 2 // 3)).transformed(
            frame(path[1 + int(np.argmax(bend))]))
        geos += [g, tip.with_attr("along", 1.0), joint.with_attr("along", 0.4)]
    return _merge(geos)


def ocelli_geo(body, detail=(16, 10)):
    geos = []
    for x, ang in ((0.0, 41.0), (0.12, 31.0), (-0.12, 31.0)):
        z = HEAD_R[2] * math.cos(math.radians(ang)) * math.sqrt(1 - (x / HEAD_R[0]) ** 2)
        p = body.on_head(x, z)
        geos.append(kit.uv_sphere(0.058, *detail).transformed(frame(p + body.head_normal(p) * 0.012)))
    return _merge(geos)


def tongue_geo(body, length, direction, sides=8):
    """The straw tongue (proboscis) in head space: a long thin tube from under the mouth, with a slight bow."""
    p = body.on_head(0.0, -0.70)
    start = p - body.head_normal(p) * 0.05
    d = unit(direction)
    side = unit(np.cross(d, [1.0, 0.0, 0.0]))
    t = np.linspace(0, 1, 28)
    path = start + d * (length * t)[:, None] + side * (0.05 * length * np.sin(np.pi * t))[:, None]
    r = 0.058 - 0.030 * t ** 0.7
    return kit.tube(path, r, sides)


# ------------------------------------------------------------------------------------------------- legs


LEG_POSES = {
    # (azimuth toward the front, depression below level) for femur, tibia, foot: dangling, tucked, reaching to land
    "front": (((62, 48), (84, 34), (86, 76)), ((68, 66), (80, -28), (84, 42)), ((74, 30), (82, 62), (86, 30))),
    "mid": (((8, 40), (2, 82), (-22, 64)), ((0, 62), (-34, 12), (-62, 32)), ((30, 36), (26, 74), (18, 40))),
    "hind": (((-38, 30), (-72, 84), (-84, 30)), ((-52, 52), (-76, 22), (-86, 14)), ((-24, 42), (-6, 80), (-30, 44))),
}
LEG_HIPS = {"front": 0.5, "mid": 0.0, "hind": -0.5}
LEG_LEN = (0.78, 0.80, 0.48)       # femur, tibia, foot
LEG_SCALE = {"front": 0.94, "mid": 1.0, "hind": 1.14}
STANCE = {"front": (1.22, -1.30), "mid": (1.82, 0.10), "hind": (1.52, 1.86)}   # left toes on the surface (x left, y back)
TRIPOD = ("front.L", "mid.R", "hind.L")
LEGS = [(w, s) for w in ("front", "mid", "hind") for s in ("L", "R")]


def _ik2(a, c, l1, l2, pole):
    """The middle joint of a two-bone chain from a to c, bent toward pole."""
    v = c - a
    d = float(np.clip(np.linalg.norm(v), abs(l1 - l2) * 1.001 + 1e-6, (l1 + l2) * 0.999))
    dv = unit(v)
    x = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
    h = math.sqrt(max(l1 * l1 - x * x, 0.0))
    p = np.asarray(pole, np.float64) - dv * np.dot(pole, dv)
    if np.linalg.norm(p) < 1e-6:
        p = np.cross(dv, [0.0, 1.0, 0.0])
    return a + dv * x + unit(p) * h


def leg_chain(which, side, pose, Rb, ground, jitter=None):
    """Hip, knee, ankle and toe of one leg in her own frame. Rb: body axes in the surface frame (3x3); ground: the
    thorax height over the surface, or None when flying."""
    sx = 1.0 if side == "L" else -1.0
    lf, lt, lo = (np.array(LEG_LEN) * LEG_SCALE[which]).tolist()
    hip = P(LEG_HIPS[which], -0.70, sx * 0.40)
    key = f"{which}.{side}"
    spec = pose["legs"].get(key)
    if spec is None and which in pose["legs"]:
        spec = pose["legs"][which]
        if spec[0] != "fk":                                                         # given for the left leg: mirror
            spec = (spec[0], sx * spec[1], *spec[2:])
    up = np.array([0.0, 0.0, 1.0])
    if spec is None and ground is not None:
        x, y = STANCE[which]
        fwd = (1.0 if key in TRIPOD else -1.0) * pose["stride"] * 0.34
        lift = pose["step_lift"] * 0.26 if key in TRIPOD and pose["stride"] else 0.0
        j = jitter if jitter is not None else np.zeros(2)
        spec = ("foot", sx * (x + j[0]), y - fwd + j[1], lift)
    if spec is None:                                                                # flying: angles
        a, b, c = LEG_POSES[which]
        tuck, reach = pose["leg_tuck"], pose["leg_reach"]
        ang = [(a[i][0] + (b[i][0] - a[i][0]) * tuck, a[i][1] + (b[i][1] - a[i][1]) * tuck) for i in range(3)]
        spec = ("fk", *[(q[0] + (c[i][0] - q[0]) * reach, q[1] + (c[i][1] - q[1]) * reach) for i, q in enumerate(ang)])
    if spec[0] == "fk":
        def d(az, dep):
            az, dep = math.radians(az), math.radians(dep)
            return np.array([sx * math.cos(dep) * math.cos(az), -math.cos(dep) * math.sin(az), -math.sin(dep)])
        d1, d2, d3 = (d(*x) for x in spec[1:4])
        knee = hip + lf * d1
        ankle = knee + lt * d2
        return hip, knee, ankle, ankle + lo * d3
    if spec[0] == "foot":                                                           # toe on the surface
        to_body = lambda s: (np.asarray(s, np.float64) - np.array([0.0, 0.0, ground])) @ Rb
        hip_s = Rb @ hip + np.array([0.0, 0.0, ground])
        toe_s = np.array([spec[1], spec[2], spec[3] + 0.045])
        h = toe_s - hip_s
        h[2] = 0.0
        h = unit(h)
        rise = 0.15
        ankle_s = toe_s - h * math.sqrt(lo * lo - rise * rise) + np.array([0.0, 0.0, rise])
        ankle, toe = to_body(ankle_s), to_body(toe_s)
        n_b = up @ Rb
        knee = _ik2(hip, ankle, lf, lt, n_b + 0.3 * np.array([sx, 0.0, 0.0]))
        ankle = knee + lt * unit(ankle - knee)
        return hip, knee, ankle, ankle + lo * unit(toe - ankle)
    target = np.asarray(spec[1:4], np.float64)                                      # "toe": reach for a point
    knee = _ik2(hip, target, lf, lt + 0.9 * lo, np.array([sx * 0.8, -0.1, 0.6]))
    ankle = knee + lt * unit(target - knee + np.array([sx * 0.1, 0.0, 0.12]))
    return hip, knee, ankle, ankle + lo * unit(target - ankle)


def legs_geo(pose, Rb, ground, sides=12, pellets=0.0, jitter=None):
    """All six legs (one Geo) and the two pollen pellets (a Geo or None), in her own frame."""
    geos, pollen = [], []
    for li, (which, side) in enumerate(LEGS):
        sx = 1.0 if side == "L" else -1.0
        hip, knee, ankle, toe = leg_chain(which, side, pose, Rb, ground, None if jitter is None else jitter[li])
        d1, d2, d3 = unit(knee - hip), unit(ankle - knee), unit(toe - ankle)
        lf, lt, lo = (np.array(LEG_LEN) * LEG_SCALE[which]).tolist()
        f = 0.09

        def perp(a, b):
            v = b - a * np.dot(a, b)
            return unit(v) if np.linalg.norm(v) > 1e-3 else np.zeros(3)

        bow1, bow2, bow3 = -perp(d1, d2) * 0.06, perp(d2, d1 - d3) * 0.05, -perp(d3, d2) * 0.04   # soft bows, not rulers
        ctrl = np.array([hip - 0.15 * d1, hip + 0.4 * lf * d1 + bow1, knee - f * d1, knee + f * d2,
                         knee + 0.5 * lt * d2 + bow2, ankle - f * d2, ankle + f * d3, ankle + 0.55 * lo * d3 + bow3,
                         toe])
        path = kit.polyline(ctrl, 56 if sides >= 10 else (30 if sides >= 7 else 16))
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        s = np.interp(s / s[-1] * (0.15 + lf + lt + lo) - 0.15, [-0.15, 0, lf, lf + lt, lf + lt + lo],
                      [-0.15, 0, 0.9, 1.8, 2.4])                                     # femur 0-0.9, tibia 0.9-1.8, foot 1.8-2.4
        wide = np.interp(s, [-0.2, 0.0, 0.45, 0.9, 1.35, 1.8, 2.1, 2.4], [0.12, 0.12, 0.13, 0.092, 0.10, 0.074, 0.066, 0.05])
        thick = wide.copy()
        if which == "hind":                                                         # the pollen basket: a flat, wide tibia
            k = smoothstep(0.95, 1.3, s) * smoothstep(1.9, 1.7, s)
            k2 = smoothstep(1.8, 1.9, s) * smoothstep(2.3, 2.05, s)                 # and a broad first foot joint
            wide = wide + 0.115 * k + 0.04 * k2
            thick = thick - 0.02 * k
        plane_n = np.cross(d1, d2)
        flat = np.linalg.norm(plane_n) > 1e-3
        ref = np.cross(plane_n, d1) if flat else np.array([0, 0, 1.0])
        geos.append(kit.tube(path, np.stack([wide, thick], 1), sides, ref=ref))
        if which == "hind" and pellets > 0:
            out = unit(plane_n) if flat else np.array([sx, 0.0, 0.0])
            out = out * (1.0 if np.dot(out, [sx, 0, 0]) > 0 else -1.0)
            size = 0.62 + 0.5 * pellets
            c = knee + 0.58 * lt * d2 + out * 0.11 * size
            R = np.stack([np.cross(d2, out), d2, out], 1)
            seg_n = 24 if sides >= 10 else 12
            pollen.append(kit.uv_sphere(np.array([0.20, 0.28, 0.16]) * size, seg_n, seg_n * 7 // 12).transformed(frame(c, R)))
    return _merge(geos), (_merge(pollen) if pollen else None)


# ------------------------------------------------------------------------------------------------- wings


WING_VEINS = {
    # (span u, chord v) control points; v = 0 leading edge .. 1 trailing edge. The first four of the forewing and
    # the first three of the hindwing are the long veins (all a crowd bee gets).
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
WING_SIZE = {"fore": (3.0, 1.06), "hind": (2.05, 0.76)}       # length, chord
WING_HINGE = {"fore": (0.34, 0.74, 0.34), "hind": (0.02, 0.72, 0.38)}     # forward, up, left
WEAR_SEED = 4242       # Marigold's nicks are part of her design: the same cuts whatever the build seed


def wing_cuts(kind, side, wear):
    """The worn outline of an old forager's wing: functions tip(v) (fraction of the span left at chord position v)
    and trail(u) (fraction of the chord left at span position u), with V-shaped nicks and a ragged fray."""
    r = np.random.default_rng([WEAR_SEED, {"fore": 0, "hind": 1}[kind], {"L": 0, "R": 1}[side]])
    n = int(round((5 if kind == "fore" else 3) * wear))
    pos = np.sort(r.uniform(0.34, 0.86, n))                                         # clear of the tip, where the chord is short
    depth = r.uniform(0.12, 0.34, n) * wear
    width = r.uniform(0.025, 0.055, n)
    tp, td, tw = r.uniform(0.25, 0.75, 2), r.uniform(0.02, 0.05, 2) * wear, r.uniform(0.08, 0.16, 2)
    ph = r.uniform(0, 2 * np.pi, 4)

    def trail(u):
        t = np.ones_like(u)
        for p, d, w in zip(pos, depth, width):
            t = t - d * np.clip(1.0 - np.abs(u - p) / w, 0.0, 1.0)
        fray = np.abs(np.sin(29.0 * u + ph[0]) * np.sin(67.0 * u + ph[1]))
        return np.clip(t - 0.04 * wear * fray * smoothstep(0.25, 0.6, u), 0.25, 1.0)

    def tip(v):
        t = np.ones_like(v)
        for p, d, w in zip(tp, td, tw):
            t = t - d * np.clip(1.0 - np.abs(v - p) / w, 0.0, 1.0)
        fray = np.abs(np.sin(7.0 * v + ph[2]) * np.sin(17.0 * v + ph[3]))
        return t - 0.02 * wear - 0.025 * wear * fray

    return tip, trail


def wing_surface(length, chord, cuts=None):
    def fn(u, v):
        u = np.asarray(u, np.float64)
        v = np.asarray(v, np.float64)
        if cuts is not None:
            u = u * cuts[0](v)
            v = v * cuts[1](u)
        w = (1.0 - np.abs(2.0 * u ** 1.38 - 1.0) ** 2.3) ** 0.5
        w = np.maximum(w, 0.0) * (0.25 + 0.75 * smoothstep(0.0, 0.25, u)) + 0.045 * (1 - u) ** 2
        lead = chord * w * (0.34 - v) - 0.10 * chord * u ** 2
        z = 0.05 * chord * w * np.sin(np.pi * v) + 0.035 * length * u ** 2
        return np.stack([length * u, -lead, z], -1)
    return fn


def wing_matrix(kind, side, raise_deg, sweep_deg, twist_deg, droop_deg=0.0):
    hinge = P(*WING_HINGE[kind])
    R = rot("x", -droop_deg) @ rot("y", -raise_deg) @ rot("z", sweep_deg) @ rot("x", twist_deg)
    if side == "R":
        mirror = np.diag([-1.0, 1.0, 1.0])
        return frame(hinge * np.array([-1, 1, 1]), mirror @ R @ mirror)
    return frame(hinge, R)


def wing_geo(kind, side, wear=0.0, detail=(44, 12), vein_sides=6, cross_veins=True, rim=True, vein_width=1.0):
    """One wing in its own hinge frame: the membrane sheet (with 'uvw') and the veins plus outline rim. With wear
    the outline is really cut: V nicks in the trailing edge, a chewed tip, veins stopping at the cuts. vein_width
    scales the veins' thickness, not the rim's."""
    sheet, veins, edge = wing_parts(kind, side, wear, detail, vein_sides, cross_veins, rim, vein_width)
    tubes = veins + ([edge] if edge is not None else [])
    return sheet, (_merge(tubes) if tubes else None)


def wing_parts(kind, side, wear=0.0, detail=(44, 12), vein_sides=6, cross_veins=True, rim=True, vein_width=1.0):
    """wing_geo's parts kept apart: the sheet, the list of vein tubes, and the rim tube (None without rim), so that
    the rim can wear its own material."""
    length, chord = WING_SIZE[kind]
    cuts = wing_cuts(kind, side, wear) if wear > 0 else None
    fn = wing_surface(length, chord, cuts)
    fn0 = wing_surface(length, chord)
    nu, nv = (max(detail[0], 150), max(detail[1], 14)) if cuts else detail
    sheet = kit.grid(nu, nv, fn)
    veins = []
    table = WING_VEINS[kind] if cross_veins else WING_VEINS[kind][:4 if kind == "fore" else 3]
    for ctrl, r in table:
        uv = kit.polyline(np.array(ctrl, float), 28 if vein_sides > 3 else 10)
        if cuts:                                                                    # a vein ends where the wing was torn
            ok = (uv[:, 0] <= cuts[0](uv[:, 1]) - 0.01) & (uv[:, 1] <= cuts[1](uv[:, 0]) - 0.015)
            stop = len(ok) if ok.all() else int(np.argmin(ok))
            if stop < 3:
                continue
            uv = uv[:stop]
        path = fn0(uv[:, 0], uv[:, 1])
        veins.append(kit.tube(path, 0.8 * r * vein_width * (1.0 - 0.45 * np.linspace(0, 1, len(path))), vein_sides))
    edge = None
    if rim:
        k = 40 if not cuts else 260
        e = np.linspace(0, 1, k)
        edge = [np.stack([e, np.zeros(k)], 1)]
        if cuts:
            edge.append(np.stack([np.ones(24), np.linspace(0, 1, 24)], 1))
        edge.append(np.stack([e[::-1], np.ones(k)], 1))
        edge = np.concatenate(edge)
        edge = kit.tube(fn(edge[:, 0], edge[:, 1]), 0.0075 if vein_sides > 3 else 0.009, vein_sides)
    if side == "R":
        mirror = np.diag([-1.0, 1.0, 1.0])
        flip = lambda g: Geo(g.verts @ mirror, g.quads[:, ::-1], g.tris[:, ::-1])
        sheet = Geo(sheet.verts @ mirror, sheet.quads[:, ::-1], attrs=sheet.attrs)
        veins = [flip(v) for v in veins]
        edge = flip(edge) if edge is not None else None
    return sheet, veins, edge


def wing_angles(pose, kind, side):
    """(raise, sweep, twist) of one wing from the pose."""
    w = pose["wings"]
    fore = (pose["wing_raise"], pose["wing_sweep"], pose["wing_twist"])
    base = fore if kind == "fore" else (fore[0] * 0.55, fore[1] + 28.0, fore[2] * 0.7)
    return tuple(w.get(f"{kind}.{side}", w.get(kind, base)))


def wing_set(pose):
    """Every wing to draw as (kind, side, matrix, ghost): four still wings, or with wing_blur the ghost wings
    spread over the stroke."""
    out = []
    n = int(pose["wing_blur"])
    for kind in ("fore", "hind"):
        for side in ("L", "R"):
            ra, sw, tw = wing_angles(pose, kind, side)
            if n <= 0:
                out.append((kind, side, wing_matrix(kind, side, ra, sw, tw, pose["wing_droop"]), False))
                continue
            lo, hi = pose["wing_arc"]
            for i in range(n):
                t = i / max(n - 1, 1)
                a = lo + (hi - lo) * (0.5 - 0.5 * math.cos(math.pi * t))             # the wing dwells at the stroke ends
                k = 1.0 if kind == "fore" else 0.8
                twist = tw + 24.0 * math.sin(math.pi * t) * (1 if i % 2 else -1)     # down- and up-stroke pitch
                out.append((kind, side, wing_matrix(kind, side, a * k, sw + (0 if kind == "fore" else 12), twist), True))
    return out


# ------------------------------------------------------------------------------------------------- fuzz, pollen, wax


def fuzz_strands(body, geo, sh, rng, density, width, pollen=0.0, pollen_rgb=None):
    """Roots, directions, lengths, radii and colours of the body fuzz, in her own frame."""
    dz = body.design
    n = int(geo.area(sh["fuzz"]) * density)
    pts, nrm, interp = kit.sample_surface(geo, n, rng, weight=sh["fuzz"])
    s2 = body.shade(pts)
    w = s2["w"]
    thorax, head, abd = w[:, 0] + w[:, 4], w[:, 1], w[:, 2]
    length = (0.17 * thorax + 0.105 * head + 0.07 * abd) * rng.uniform(0.7, 1.25, n) * dz["fuzz_len"]
    length *= 0.3 + 0.7 * smoothstep(0.0, 0.75, s2["fuzz"])                         # shorter where the fuzz thins out
    length *= 1.0 - 0.5 * s2["thin"]
    back = np.array([0.0, 1.0, -0.15])
    comb = back - nrm * (nrm @ back)[:, None]
    lay = (0.3 * thorax + 0.85 * head + 0.9 * abd)[:, None]
    dirs = unit(nrm + lay * comb)
    root_r = width * (0.0085 * thorax + 0.0075 * head + 0.0065 * abd)
    col = body.colour_at(s2)
    col = col + (thorax[:, None] * (body.col["thorax_fuzz"] - body.col["tawny"]))
    col = col * rng.uniform(0.82, 1.12, (n, 1)) * (1.0 + dz["fuzz_bright"]) * (1.0 - 0.26 * thorax)[:, None]
    lum = col @ np.array([0.2126, 0.7152, 0.0722])
    lift = ((0.12 + 0.26 * smoothstep(0.03, 0.25, lum)) * (1.0 - 0.65 * thorax))[:, None]   # dark bands keep dark tips
    lift = np.clip(lift * (1.0 + 4.0 * dz["fuzz_bright"]), 0.0, 0.8)
    tip = col * (1 - lift) + lin3(FUZZ_TIP) * lift
    if pollen > 0 and pollen_rgb is not None:                                       # dusted tips take the pollen's colour
        k = (np.clip(pollen, 0, 1) * 0.3 * (thorax + 0.8 * head + 0.25 * abd) * rng.uniform(0.0, 1.0, n))[:, None]
        tip = tip * (1 - k) + np.asarray(pollen_rgb) * k
    return dict(roots=pts - nrm * 0.01, dirs=dirs, length=length, root_r=root_r, bend=comb * 0.35, col=col, tip=tip,
                pts=pts, nrm=nrm, s2=s2)


def fuzz_object(name, f, rng, coll, parent, material, points=5, M=None):
    roots, dirs, bend, length, rr = f["roots"], f["dirs"], f["bend"], f["length"], f["root_r"]
    if M is not None:                                                               # bake a frame (rotation, uniform scale)
        s = float(np.linalg.norm(M[:3, 0]))
        Rm = M[:3, :3] / s
        roots, dirs, bend, length, rr = apply(M, roots), dirs @ Rm.T, bend @ Rm.T, length * s, rr * s
    n = len(roots)
    return kit.hair_object(name, roots, dirs, length, rng, coll, parent, material, points=points, root_radius=rr,
                           tip_radius=rr * 0.28, bend=bend, jitter=0.28,
                           curve_attrs={"root_col": np.concatenate([f["col"], np.ones((n, 1))], 1),
                                        "tip_col": np.concatenate([f["tip"], np.ones((n, 1))], 1)})


def pollen_dust_geo(f, rng, count, size=1.0):
    """Grains caught in the fuzz: mostly on the thorax and the back of the head, a little on the abdomen."""
    pts, nrm, length, s2 = f["pts"], f["nrm"], f["length"], f["s2"]
    count = min(int(count), len(pts))
    if count <= 0:
        return None
    w = s2["w"]
    weight = (w[:, 0] + w[:, 4] + 0.8 * w[:, 1] + 0.35 * w[:, 2] * smoothstep(0.4, -0.6, s2["ap"][:, 1] / ABDOMEN_R[1]))
    weight = weight * (s2["fuzz"] > 0.2) + 1e-9
    pick = rng.choice(len(pts), size=count, replace=False, p=weight / weight.sum())
    geos = []
    for i in pick:
        r = rng.uniform(0.018, 0.036) * size
        c = pts[i] + nrm[i] * length[i] * rng.uniform(0.55, 1.0)
        geos.append(kit.uv_sphere(r * rng.uniform(0.85, 1.15, 3), 8, 5).transformed(frame(c)))
    return _merge(geos)


def wax_geo(body, amount, rng):
    """Pale wax flakes under the abdomen (where a bee's wax comes from): thin oval scales peeping out between the
    segments, the hindmost one hanging free."""
    geos = []
    ry, rz, rx = body.abd_r[1], body.abd_r[2], body.abd_r[0]
    spots = [(0.36, -0.04), (-0.36, -0.04), (0.32, 0.24), (-0.32, 0.24)][: max(1, int(round(4 * amount)))]
    for k, (x, t) in enumerate(spots):
        y = t * ry
        taper = 1.0 - body.taper * float(smoothstep(-0.2 * ry, ry, np.array(y)))
        z = -rz * taper * math.sqrt(max(0.0, 1.0 - t * t - (x / (rx * taper)) ** 2))
        hang = 0.12 if k == 0 else 0.03
        R = rot("y", (35.0 if x > 0 else -35.0)) @ rot("x", -18.0 - (30.0 if k == 0 else 0.0)) @ rot("z", rng.uniform(-25, 25))
        size = 1.25 if k == 0 else 1.0
        flake = kit.uv_sphere(np.array([0.15, 0.115, 0.012]) * size, 16, 8).transformed(frame((x, y + 0.04, z - hang), R))
        geos.append(flake)
    return _merge(geos).transformed(body.A)


# ------------------------------------------------------------------------------------------------- assembly


def _pollen_rgba(color, deepen=0.0):
    c = np.array(lin(color) if isinstance(color, str) else tuple(color)[:3] + (1.0,), np.float64)
    c[:3] = c[:3] * (1.0 - deepen * np.array([0.04, 0.16, 0.45]))                   # a packed pellet is a shade deeper
    return tuple(float(v) for v in c)


def materials(name, pollen_color=POLLEN_YELLOW, lod=0, eye_r=EYE_R, face=None):
    """The materials of one bee, by part."""
    if lod >= 2:
        return {"skin": mat_skin(f"{name}.skin", sss=0.0), "wing": mat_wing_far(f"{name}.wing"),
                "fuzz": kit.mat_fuzz(f"{name}.fuzz"), "ghost": mat_wing_ghost(f"{name}.ghost", 0.3)}
    return {
        "skin": mat_skin(f"{name}.skin"),
        "eye": kit.mat_eye(f"{name}.eye", EYE, EYE_GLOW, radii=np.array(eye_r) * (0.965, 0.965, 0.6)),
        "cornea": kit.mat_cornea(f"{name}.cornea"),
        # a lid is a thin shell: subsurface there turns it pale and green, so it is plain and a shade deeper than
        # the face, which is how the face's own subsurface renders
        "lid": kit.mat_soft(f"{name}.lid", (*(np.asarray(lin3(FACE) if face is None else face) * (0.82, 0.64, 0.46)).tolist(), 1.0),
                            rough=0.45, spec=0.3),
        "dark": kit.mat_soft(f"{name}.dark", DARK, rough=0.38, sss=0.12, sss_radius=(1.0, 0.6, 0.35), sss_scale=0.03,
                             sheen=0.25, spec=0.45, coat=0.15),
        "bead": kit.mat_soft(f"{name}.bead", EYE, rough=0.12, coat=1.0, spec=0.6),
        "tongue": kit.mat_soft(f"{name}.tongue", TONGUE, rough=0.3, sss=0.4, sss_scale=0.04, spec=0.5, coat=0.3),
        "wing": kit.mat_wing(f"{name}.wing", tint=(0.93, 0.95, 0.97, 1.0), sheen_mix=0.3, reflect=(0.07, 0.4), glow=0.16),
        "ghost": mat_wing_ghost(f"{name}.ghost", 0.22),
        "vein": mat_vein(f"{name}.vein"),
        "fuzz": kit.mat_fuzz(f"{name}.fuzz"),
        "dust": kit.mat_soft(f"{name}.dust", _pollen_rgba(pollen_color), rough=0.7, sss=0.6, sss_scale=0.03, spec=0.2),
        "pellet": kit.mat_soft(f"{name}.pellet", _pollen_rgba(pollen_color, 1.0), rough=0.75, sss=0.7, sss_scale=0.06,
                               spec=0.2, bump_scale=26.0, bump_strength=0.6),
        "wax": kit.mat_soft(f"{name}.wax", WAX, rough=0.45, sss=0.8, sss_radius=(1.0, 0.8, 0.5), sss_scale=0.05, spec=0.4),
    }


def root_matrix(pose, location=(0, 0, 0), normal=(0, 0, 1), heading=None, scale=1.0, ground=None):
    """4x4 world matrix of a bee's root (her thorax centre and own axes, times scale) for a pose and a placement.
    Also returns Rb, her body axes in the surface frame."""
    Rb = rot("x", -pose["pitch"]) @ rot("y", pose["roll"])
    if ground is None:
        return frame(location, rot("z", pose["yaw"]) @ Rb * scale), Rb
    S = surface_basis(normal, pose["yaw"], heading)
    return frame(np.asarray(location, np.float64) + S[:, 2] * ground * scale, S @ Rb * scale), Rb


def mat_vein(name, color=VEIN, alpha=1.0):
    """Wing veins: the plain opaque vein at alpha 1, else one colour with only `alpha` of it there (a ray through a
    vein meets it twice, so 0.4 reads as about 0.64)."""
    if alpha >= 1.0:
        return kit.mat_soft(name, color, rough=0.4, spec=0.4)
    m, N = kit.material(name)
    ink = N.principled(**{"Base Color": lin(color), "Roughness": 0.4, "Specular IOR Level": 0.4})
    clear = N.new("ShaderNodeBsdfTransparent", inputs={"Color": (1, 1, 1, 1)})
    N.output(N.new("ShaderNodeMixShader", inputs={0: alpha, 1: clear.outputs[0], 2: ink.outputs[0]}).outputs[0])
    return m


def _flat(geo, color, gloss=0.0):
    """Give a part the skin's attributes with one flat colour, so it can merge into a crowd bee's single mesh."""
    n = len(geo.verts)
    c = lin3(color) if isinstance(color, str) else np.asarray(color, np.float32)[:3]
    geo.attrs = {"col": np.concatenate([np.tile(c, (n, 1)), np.ones((n, 1))], 1).astype(np.float32),
                 "band": np.full(n, -1.0, np.float32), "mouth": np.full(n, 1e3, np.float32),
                 "bald": np.zeros(n, np.float32), "gloss": np.full(n, gloss, np.float32)}
    return geo


def _crowd_objects(name, coll, parent, mats, body, geo, legs, pellets, pose, design, targets, face, fuzz, rng,
                   pollen_color, L, M=None):
    """A crowd bee as three objects: one vertex-coloured mesh (skin, legs, antennae, eyes, pellets), the wings and a
    hint of fuzz. M bakes a frame into the geometry (instancing sources sit at the origin with no transform)."""
    parts = [geo, _flat(legs, DARK)]
    parts.append(_flat(antennae_geo(body, pose, targets, L["sides"], face, **antennae_of(design)).transformed(body.H),
                       DARK))
    if pellets is not None:
        parts.append(_flat(pellets, _pollen_rgba(pollen_color, 1.0)))
    for side in ("L", "R"):
        E, _, eye, lid, _ = eye_geos(body, side, L["eye"])
        parts.append(_flat(kit.uv_sphere(body.eye_r, *L["eye"]).transformed(E), EYE, 1.0))
        glint = kit.uv_sphere(0.045, 6, 4).transformed(E @ frame((-0.10, 0.17, body.eye_r[2] * 0.82)))
        parts.append(_flat(glint, (1.0, 1.0, 1.0), 1.0))                             # a painted glint: crowds get no eye light
        if lid is not None:
            parts.append(_flat(lid.transformed(E), FACE))
    if pose["tongue"] > 0:
        parts.append(_flat(tongue_geo(body, pose["tongue"], pose["tongue_dir"], 4).transformed(body.H), TONGUE, 0.6))
    wings, ghosts = [], []
    for kind, side, Mw, ghost in wing_set(pose):
        sheet, veins = wing_geo(kind, side, design["wear"], L["wing"], L["vein"], cross_veins=False, rim=not ghost,
                                vein_width=design["vein_width"])
        (ghosts if ghost else wings).append(sheet.transformed(Mw))
        if veins is not None and not ghost:
            parts.append(_flat(veins.transformed(Mw), design["vein_color"]))
    obs = []
    mesh = _merge(parts)
    bake = (lambda g: g.transformed(M)) if M is not None else (lambda g: g)
    obs.append(bake(mesh).to_object(f"{name}.body", coll, parent, mats["skin"]))
    if wings:
        obs.append(bake(_merge(wings)).to_object(f"{name}.wings", coll, parent, mats["wing"]))
    if ghosts:
        obs.append(bake(_merge(ghosts)).to_object(f"{name}.wingblur", coll, parent, mats["ghost"]))
    obs.append(fuzz_object(f"{name}.fuzz", fuzz, rng, coll, parent, mats["fuzz"], L["strand"], M))
    return obs


class Placed(NamedTuple):
    """Where make_bee puts a bee and how, worked out before she is built (placed). It has the rig's keys that
    body_point, mouth_point, world_matrix and swarm.court_layout read, so placed(...)._asdict() stands in for the
    rig of a bee not built (stretched(placed(...)._asdict(), along) for one lengthen will stretch)."""
    kind: str
    design: dict             # design_for(kind, seed, **design)
    pose: dict               # the pose resolved: presets, overrides, the seeded details
    expression: dict
    body: "Body"             # her frames (thorax, H head, A abdomen) and shapes, in her own units
    scale: float             # the scale asked for times the kind's size
    ground: object           # the thorax's height over the surface in her own units, or None flying
    matrix: np.ndarray       # 4 x 4: her own frame to the world
    Rb: np.ndarray           # 3 x 3: her body axes in the surface frame
    normal: np.ndarray       # the surface normal, unit
    location: np.ndarray     # the point of the surface under her thorax (flying: her thorax centre)


def placed(kind="worker", pose=None, expression=None, seed=7, location=(0, 0, 0), normal=(0, 0, 1), heading=None,
           scale=1.0, design=None):
    """Where make_bee would put a bee and how, without building her: a Placed. The arguments are make_bee's
    placement arguments, with the same meanings and defaults."""
    design = design_for(kind, seed, **(design or {}))
    pose, expr = _resolve(pose, expression, design, seed)
    scale = scale * design["size"]
    body = Body(pose, expr, design)
    ground = pose["ground"]
    if ground is not None:                                                          # keep the belly off the surface
        Rb0 = rot("x", -pose["pitch"]) @ rot("y", pose["roll"])
        ground = max(ground, 0.05 - body.lowest(Rb0, pose["clearance"]))
    M, Rb = root_matrix(pose, location, normal, heading, scale, ground)
    return Placed(kind, design, pose, expr, body, scale, ground, M, Rb, unit(normal),
                  np.asarray(location, np.float64))


def make_bee(collection, kind="worker", pose=None, expression=None, pollen=0.0, pollen_color=POLLEN_YELLOW,
             pellets=None, seed=7, lod=0, location=(0, 0, 0), normal=(0, 0, 1), heading=None, scale=1.0, name=None,
             cell=None, fuzz_density=None, fuzz_width=None, pollen_size=1.0, mats=None, design=None, _bake=False):
    """Build one honeybee in `collection` and return her root object (an empty at the thorax centre).

    kind: "clover", "marigold", "queen", "worker" or "sister" (see KINDS).
    pose, expression: a preset name (POSES, EXPRESSIONS), a dictionary of overrides, or a dictionary with "preset".
    pollen: 0..1 dusts her fuzz with grains of pollen_color and tints its tips; pellets (default: 0.7 when pollen >
        0) is the size, 0..1.5, of the pellet packed on the outside of each hind leg, in the same colour: one colour
        per trip. pollen_color is '#rrggbb' or a linear (r, g, b).
    seed: every random choice (hair placement; a worker's size, hue, fuzz and pose details).
    lod: 0 hero, 1 mid distance, 2 crowd (see LOD); cell, fuzz_density (hairs per square unit) and fuzz_width
        override that level's skin step and fuzz.
    location, normal, heading: where she is. Flying (pose ground None): location is her thorax centre. Standing:
        location is the point of the surface under her thorax, normal the surface normal, heading an optional
        direction to face (else pose yaw about the normal, see surface_basis).
    scale: multiplies the kind's own size (the Queen's 1.13, a worker's seeded 0.94..1.05).
    design: design numbers (DESIGN) that replace the kind's (see design_for); for example {"curl_radius": 0.4} so
        Clover's loop reads when she is small on the page.

    Objects of note: '<name>.cornea.L' / '.R' (lod 0, 1), collection '<name>.eyes', empty '<name>.mouth'.
    A pose with waggle keys the root's swing for one frame of motion blur: call enable_motion_blur() in the shot.
    """
    name = name or kind.capitalize()
    where = placed(kind, pose, expression, seed, location, normal, heading, scale, design)
    design, pose, body, scale, ground = where.design, where.pose, where.body, where.scale, where.ground
    M, Rb = where.matrix, where.Rb
    L = dict(LOD[lod])
    if cell is not None:
        L["cell"] = cell
    if fuzz_density is not None:
        L["fuzz"] = fuzz_density
    if fuzz_width is not None:
        L["fuzz_w"] = fuzz_width
    pellets = (0.7 if pollen > 0 else 0.0) if pellets is None else float(pellets)
    rng = np.random.default_rng(seed)
    Mi = np.linalg.inv(M)
    Hi = np.linalg.inv(body.H)

    def head_local(world_point):
        return apply(Hi, apply(Mi, np.asarray(world_point, np.float64)))

    at = pose["antenna_target"]
    targets = {}
    if at is not None:
        at = at if isinstance(at, dict) else {"L": at, "R": at}
        targets = {s: head_local(p) for s, p in at.items() if p is not None}
    face = head_local(pose["curl_face"]) if pose["curl_face"] is not None else None
    if pose["tongue_target"] is not None:
        p = body.on_head(0.0, -0.70)
        v = head_local(pose["tongue_target"]) - p
        pose = {**pose, "tongue": float(np.linalg.norm(v)), "tongue_dir": tuple(unit(v))}

    root = kit.empty(name, collection, matrix=None if _bake else M)
    name = root.name                                                                # Blender may have made it unique
    mats = mats or materials(name, pollen_color, lod, body.eye_r, body.col["face"])
    geo, sh = body.mesh(L["cell"])
    jit = np.random.default_rng([seed, 3]).uniform(-0.07, 0.07, (6, 2)) if design["vary"] else None
    legs, pel = legs_geo(pose, Rb, ground, L["sides"], pellets, jit)
    fuzz = fuzz_strands(body, geo, sh, rng, L["fuzz"], L["fuzz_w"], pollen, _pollen_rgba(pollen_color)[:3])
    info = dict(body=body, design=design, pose=pose, matrix=M, scale=scale, ground=ground, kind=kind, lod=lod,
                normal=where.normal, location=where.location)
    _RIGS[root.name] = info
    mouth = kit.empty(f"{name}.mouth", collection, root, frame(apply(M, body.mouth_point())) if _bake
                      else frame(body.mouth_point()))
    mouth.empty_display_size = 0.05

    if lod >= 2:
        info["objects"] = _crowd_objects(name, collection, root, mats, body, geo, legs, pel, pose, design, targets,
                                         face, fuzz, rng, pollen_color, L, M if _bake else None)
        _rigid(info["objects"])
        return root

    # No Subdivision Surface modifier here: on this 125 k-vertex skin it cost 2.4 to 5 GB of peak memory at render
    # time. The vertices already sit on the true surface (surface nets + Newton steps), so smooth shading is enough.
    geo.to_object(f"{name}.body", collection, root, mats["skin"])
    corneas = []
    for side in ("L", "R"):
        E, cornea, eye, lid, lash = eye_geos(body, side, L["eye"])
        corneas.append(cornea.to_object(f"{name}.cornea.{side}", collection, root, mats["cornea"], matrix=E))
        eye.to_object(f"{name}.eye.{side}", collection, root, mats["eye"], matrix=E)
        if lid is not None:
            ob = lid.to_object(f"{name}.lid.{side}", collection, root, mats["lid"], matrix=E)
            sol = ob.modifiers.new("thick", "SOLIDIFY")
            sol.thickness, sol.offset = 0.03, 1.0
        if lash is not None:
            lash.to_object(f"{name}.lash.{side}", collection, root, mats["dark"], matrix=E)
    kit.receivers_collection(f"{name}.eyes", corneas)
    antennae_geo(body, pose, targets, L["sides"] - 2, face, **antennae_of(design)).to_object(
        f"{name}.antennae", collection, root, mats["dark"], matrix=body.H)
    ocelli_geo(body, (16, 10) if lod == 0 else (10, 6)).to_object(f"{name}.ocelli", collection, root, mats["bead"],
                                                                 matrix=body.H)
    if pose["tongue"] > 0:
        tongue_geo(body, pose["tongue"], pose["tongue_dir"], 10 if lod == 0 else 6).to_object(
            f"{name}.tongue", collection, root, mats["tongue"], matrix=body.H)
    legs.to_object(f"{name}.legs", collection, root, mats["dark"])
    if pel is not None:
        pel.to_object(f"{name}.pellets", collection, root, mats["pellet"])
    if L["leg_fuzz"] > 0:
        r2 = np.random.default_rng([seed, 2])
        n = int(legs.area() * L["fuzz"] * L["leg_fuzz"])
        pts, nrm, interp = kit.sample_surface(legs, n, r2)
        keep = interp(legs.verts)[:, 2] < -0.8                                      # below the body fuzz only
        pts, nrm = pts[keep], nrm[keep]
        n = len(pts)
        col = np.tile(lin3(DARK), (n, 1)) * r2.uniform(0.8, 1.2, (n, 1))
        tip = col * 0.8 + lin3(TAWNY) * 0.2
        down = np.array([0.0, 0.0, -1.0])
        kit.hair_object(f"{name}.legfuzz", pts - nrm * 0.004, kit.unit(nrm + 0.9 * (down - nrm * (nrm @ down)[:, None])),
                        r2.uniform(0.02, 0.04, n), r2, collection, root, mats["fuzz"], points=4,
                        root_radius=0.006 * L["fuzz_w"], tip_radius=0.002 * L["fuzz_w"], jitter=0.3,
                        curve_attrs={"root_col": np.concatenate([col, np.ones((n, 1))], 1),
                                     "tip_col": np.concatenate([tip, np.ones((n, 1))], 1)})
    ghosts = []
    plain = design["vein_color"] == VEIN and design["vein_alpha"] == 1.0
    vein_m = mats["vein"] if plain else mat_vein(f"{name}.vein.drawn", design["vein_color"], design["vein_alpha"])
    apart = design["rim_alpha"] is not None
    rim_m = mat_vein(f"{name}.rim", design["vein_color"], design["rim_alpha"]) if apart else None
    for kind_w, side, Mw, ghost in wing_set(pose):
        sheet, veins, edge = wing_parts(kind_w, side, design["wear"], L["wing"], L["vein"], rim=not ghost,
                                        vein_width=design["vein_width"])
        if ghost:
            ghosts.append(sheet.transformed(Mw))
            continue
        ob = sheet.to_object(f"{name}.wing.{kind_w}.{side}", collection, root, mats["wing"], matrix=Mw)
        if edge is not None and not apart:
            veins, edge = veins + [edge], None
        if veins:
            _merge(veins).to_object(f"{name}.veins.{kind_w}.{side}", collection, ob, vein_m)
        if edge is not None:
            edge.to_object(f"{name}.rim.{kind_w}.{side}", collection, ob, rim_m)
    if ghosts:
        _merge(ghosts).to_object(f"{name}.wingblur", collection, root, mats["ghost"])
    fuzz_object(f"{name}.fuzz", fuzz, rng, collection, root, mats["fuzz"], L["strand"])
    dust = pollen_dust_geo(fuzz, rng, L["dust"] * pollen, pollen_size)
    if dust is not None:
        dust.to_object(f"{name}.pollen", collection, root, mats["dust"])
    if pose["wax"] > 0:
        wax_geo(body, pose["wax"], rng).to_object(f"{name}.wax", collection, root, mats["wax"])
    _rigid(root.children_recursive)
    if pose["waggle"]:
        _key_waggle(root, M, body, pose["waggle"])
    return root


def _rigid(objects):
    """Tell Cycles these objects never change shape: under motion blur (a waggle) a bee only moves as a whole, so
    there is nothing to sample inside her meshes and fuzz."""
    for ob in objects:
        ob.cycles.use_deform_motion = False                                         # every object type carries it


def _key_waggle(root, M, body, degrees):
    """Key the root at half a frame either side of the current frame, swung about her face: with motion blur on
    (enable_motion_blur) one frame smears her sideways, most at the tail, hardly at all at the face."""
    scene = bpy.context.scene
    try:
        bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    except (AttributeError, TypeError):
        pass
    pivot = apply(M, apply(body.H, [0.0, -HEAD_R[1], 0.0]))                         # the middle of her face
    axis = unit(M[:3, 2])
    f0 = scene.frame_current
    for sign in (-1.0, 1.0):
        Mk = frame(pivot) @ frame(R=rot(axis, sign * degrees)) @ frame(-pivot) @ M
        root.matrix_world = kit.to_matrix(Mk)
        for path in ("location", "rotation_euler", "scale"):
            root.keyframe_insert(data_path=path, frame=f0 + 0.5 * sign)
    root.matrix_world = kit.to_matrix(M)


def enable_motion_blur(shutter=1.0):
    """Turn on Cycles motion blur for the scene, with the shutter centred on the frame: needed for a waggle to show.
    Only keyed objects blur."""
    scene = bpy.context.scene
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = shutter
    for owner in (scene.render, scene.cycles):
        if hasattr(owner, "motion_blur_position"):
            owner.motion_blur_position = "CENTER"


def crowd_source(collection, pose="stand", seed=1, kind="worker", pollen=0.0, pollen_color=POLLEN_YELLOW, pellets=None,
                 name=None, mats=None):
    """A crowd bee (lod 2) for instancing: its objects sit at the origin with the pose's placement baked in (the
    surface point under her at the origin, the surface normal +Z, heading -Y; a flying pose has her thorax at the
    origin) and are hidden from the render. Returns the list of objects (mesh, wings, perhaps a wing blur, fuzz)."""
    name = name or f"crowd.{kind}.{seed}"
    root = make_bee(collection, kind, pose, None, pollen, pollen_color, pellets, seed, lod=2, name=name, mats=mats,
                    _bake=True)
    obs = _RIGS[root.name]["objects"]
    for ob in obs:
        ob.parent = None
        kit.hide_source(ob)
        if ob.type != "MESH" or ob.name.endswith((".wings", ".wingblur")):          # only the body casts a shadow:
            ob.visible_shadow = False                                               # see-through shadows are slow
    for ob in [root] + list(root.children):
        bpy.data.objects.remove(ob)
    return obs


def crowd_materials(name="crowd"):
    """One set of materials shared by every crowd source; colours are multiplied by the instancer's 'tint'."""
    return {"skin": mat_skin(f"{name}.skin", sss=0.0, instanced=True),       # no subsurface: it costs time, shows nothing
            "wing": mat_wing_far(f"{name}.wing"),
            "fuzz": mat_fuzz_tinted(f"{name}.fuzz"), "ghost": mat_wing_ghost(f"{name}.ghost", 0.3)}


def make_clover(collection, pose=None, expression=None, pollen=0.0, pellets=None, location=(0, 0, 0), scale=1.0,
                seed=7, name="Clover", cell=0.02, fuzz_density=7000.0, fuzz_width=1.0, pollen_size=1.0, design=None):
    """Clover, hovering unless the pose says otherwise: make_bee(kind="clover") with the portrait's arguments.
    pellets True / False (default: pollen > 0) packs a pellet on each hind leg, yellow like the dust; design
    overrides her design numbers as make_bee's does."""
    if isinstance(pellets, bool):
        pellets = 0.7 if pellets else 0.0
    return make_bee(collection, "clover", pose, expression, pollen, pellets=pellets, seed=seed, lod=0,
                    location=location, scale=scale, name=name, cell=cell, fuzz_density=fuzz_density,
                    fuzz_width=fuzz_width, pollen_size=pollen_size, design=design)


def eye_objects(root):
    """Her two cornea objects, left then right (none for a crowd bee, which has no corneas)."""
    obs = [bpy.data.objects.get(f"{root.name}.cornea.{s}") for s in ("L", "R")]
    return [o for o in obs if o is not None]


def eyes_collection(root):
    """The collection holding both corneas. (It was the receiver collection for a linked eye light; paint catchlights
    with storybook3d.cast.eyes.glints instead, since linked lamps are not deterministic across processes.)"""
    return bpy.data.collections[f"{root.name}.eyes"]


def rig(root):
    """What make_bee knows about a bee it built in this process, a dict: body (frames), design, pose, matrix (4x4
    world, as she is now), scale, ground, kind, lod, normal, location; once lengthen has stretched her, built_matrix
    (the matrix as built) and along; once bend_tail has bent her, bent (start_share, angle)."""
    return _RIGS[root.name]


def _rig_of(root):
    """A bee's rig: `root` is her root, or already a rig (a dict)."""
    return root if isinstance(root, dict) else _RIGS[root.name]


def antenna_loop(root):
    """The loop at the tip of her left antenna as world points, as she is now: the antenna's path with its loop
    (antenna_path) less the same path without it, aimed and turned as make_bee built it. For a layout check, or
    anything else that must find the curl on the canvas. An empty (0, 3) array for a bee whose design does not curl
    (antennae_of). root: her root, or a rig dict in its place (as for world_matrix)."""
    info = _rig_of(root)
    body, pose = info["body"], info["pose"]
    radius = antennae_of(info["design"])["curl_radius"]
    if radius <= 0.0:
        return np.zeros((0, 3))
    M = info["matrix"] @ body.H
    Mi = np.linalg.inv(M)
    aim = pose["antenna_target"] or {}
    aim = aim if isinstance(aim, dict) else {"L": aim, "R": aim}
    target = apply(Mi, np.asarray(aim["L"], np.float64)) if aim.get("L") is not None else None
    face = apply(Mi, np.asarray(pose["curl_face"], np.float64)) if pose["curl_face"] is not None else None
    stem = antenna_path(body, "L", pose, 0.0, target)
    full = antenna_path(body, "L", pose, radius, target, face)
    return apply(M, full[len(stem):])


def pack_pellets(root, collection, grains, seed=1, material=None):
    """Pollen packed into each of a built bee's two pellets: `grains` grains bedded all over each smooth pellet, at
    the place, size and turn legs_geo gives it, so it reads as a ball pressed together from dust. One object,
    '<name>.pellets.grains', parented to her root, in `material` (default her own '<name>.dust'). Returns it, or
    None when grains is 0 or she has no '<name>.pellets' object (no pellets, or a crowd bee, whose pellets are part
    of its one mesh). Raises ValueError when the pellets are not two equal balls or the material is missing."""
    name = root.name
    pellets = bpy.data.objects.get(f"{name}.pellets")
    if pellets is None or grains <= 0:
        return None
    if material is None:
        material = bpy.data.materials.get(f"{name}.dust")
        if material is None:
            raise ValueError(f"pack_pellets: no material {name}.dust (a bee built with shared materials?): pass one")
    co = np.empty(len(pellets.data.vertices) * 3)
    pellets.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    if len(co) == 0 or len(co) % 2:
        raise ValueError(f"pack_pellets: {pellets.name} is not two equal pellets ({len(co)} vertices)")
    half = len(co) // 2                                                             # one per hind leg, left first
    rng = np.random.default_rng([515, seed])
    geos = []
    for ball in (co[:half], co[half:]):
        c = ball.mean(0)
        axes = np.linalg.svd(ball - c, full_matrices=False)[2]                      # its long, middle and short axes
        radii = np.abs((ball - c) @ axes.T).max(0)
        for d in kit.fib_sphere(int(grains)):
            d = unit(d + rng.normal(size=3) * 0.10)
            r = rng.uniform(0.020, 0.040)
            p = c + (d * radii * rng.uniform(0.97, 1.03)) @ axes
            geos.append(kit.uv_sphere(r * rng.uniform(0.85, 1.15, 3), 8, 5).transformed(frame(p)))
    ob = Geo.merge(geos).to_object(f"{name}.pellets.grains", collection, root, material)
    ob.cycles.use_deform_motion = False
    return ob


def grains(points, rng, size):
    """Loose pollen grains, one at each point: a small ball of radius drawn from `size` (low, high), stretched by up
    to 15% along each axis so no two are alike. Every draw comes from rng. Returns one Geo; give it her
    '<name>.dust' to match her pellets. Raises ValueError for no points."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    if not len(points):
        raise ValueError("grains: no points")
    return Geo.merge([kit.uv_sphere(rng.uniform(*size) * rng.uniform(0.85, 1.15, 3), 8, 5).transformed(frame(p))
                      for p in points])


def feet_on(surface, basis, feet, sink, reach, legs=None, press=0.02):
    """Leg targets for make_bee's pose ('legs') that stand a bee's feet on a lumpy surface built as a Geo, such as a
    flower head (flora.clover_ball), when she stands over its highest point, `sink` down into it. basis: her frame
    on it (surface_basis: her left, her back and up as columns, in the surface's own space). feet: {"front": (x,
    y), "mid": ..., "hind": ...}, where each left foot goes in her own units (x out to her left, y back); a right
    foot mirrors it. Each foot is set at the height of the surface under it (core.height_on, within `reach`) and
    pressed `press` into it. legs: the legs to place, as "front.L" and so on (default all six, in LEGS order). The
    surface must be in her units: scale it as she is scaled. Returns {leg: ("foot", x, y, lift)}."""
    top = float(surface.verts[:, 2].max())
    out = {}
    for leg in legs or [f"{w}.{s}" for w, s in LEGS]:
        which, side = leg.split(".")
        sx = 1.0 if side == "L" else -1.0
        x, y = sx * feet[which][0], feet[which][1]
        p = basis[:, 0] * x + basis[:, 1] * y
        out[leg] = ("foot", x, y, kit.height_on(surface, p[:2], reach) - top + sink - press)
    return out


def dust_on(head, count, rng, size, crown=(0.55, 0.97), outer=0.8, standoff=0.03):
    """Pollen dust shaken onto the crown of a flower head (a Geo centred on its own origin, as flora.clover_ball
    builds one): `count` grains (grains, radius drawn from `size`) on its surface, `standoff` off it, none below
    crown[0] of its top's height and thickening to full at crown[1], and none on what lies within `outer` of that
    height from its centre (the core between the florets). Every draw comes from rng: the places, then the grains.
    Returns the Geo."""
    top = float(head.verts[:, 2].max())
    r_out = np.linalg.norm(head.verts, axis=1)
    weight = smoothstep(crown[0] * top, crown[1] * top, head.verts[:, 2]) * (r_out > outer * top)
    pts, nrm, _ = kit.sample_surface(head, int(count), rng, weight=weight)
    return grains(pts + nrm * standoff, rng, size)


def world_matrix(root):
    """The 4x4 matrix that maps her own frame to the world as she is now (after lengthen, the stretched one). root:
    her root, or a rig dict in its place (rig(root), placed(...)._asdict(), stretched(...))."""
    return _rig_of(root)["matrix"]


def mouth_point(root):
    """World position of the middle of her mouth, as she is now. root: her root, or a rig dict in its place (as for
    world_matrix)."""
    info = _rig_of(root)
    return apply(info["matrix"], info["body"].mouth_point())


def body_point(root, part="thorax", local=(0, 0, 0)):
    """World position of a point given in a part's own frame, as she is now: part is "thorax", "head" or "abdomen"
    (bend_tail does not move the abdomen's frame). root: her root, or a rig dict in its place (as for
    world_matrix)."""
    info = _rig_of(root)
    b = info["body"]
    F = {"thorax": np.eye(4), "head": b.H, "abdomen": b.A}[part]
    return apply(info["matrix"], apply(F, np.asarray(local, np.float64)))


def nectar_drop(collection, a, b=None, radius=0.17, name="nectar"):
    """A shining drop of nectar: at point a, or stretched a little between two mouths a and b (roots or points)."""
    pa = mouth_point(a) if isinstance(a, bpy.types.Object) else np.asarray(a, np.float64)
    if b is None:
        return kit.uv_sphere(radius, 32, 16).to_object(name, collection, None, mat_nectar(name), matrix=frame(pa))
    pb = mouth_point(b) if isinstance(b, bpy.types.Object) else np.asarray(b, np.float64)
    gap = float(np.linalg.norm(pb - pa))
    B = kit.basis_from(unit(pb - pa))
    r = (radius, radius, max(radius, min(gap * 0.5, radius * 1.5)))
    return kit.uv_sphere(r, 32, 16).to_object(name, collection, None, mat_nectar(name), matrix=frame((pa + pb) / 2, B))


# ------------------------------------------------------------------------------------------------- changing a built bee


def stretched(rig, along):
    """A bee's rig as lengthen(root, along) would leave it, without touching her: a new dict whose matrix is stretched
    along her own fore-aft axis to `along` times her length as built, about her thorax centre, with built_matrix
    (the matrix as built) and along filled in. `rig` (rig(root), or placed(...)._asdict() for a bee not built) is
    left as it is; one already stretched is stretched again from as built, as a second lengthen does."""
    built = rig.get("built_matrix", rig["matrix"])
    return {**rig, "matrix": built @ np.diag([1.0, along, 1.0, 1.0]), "built_matrix": built, "along": along}


def lengthen(root, along):
    """Stretch a built bee along her own fore-aft axis to `along` times her length as built, about her thorax centre:
    a queen's length is what has to read beside her court on a comb seen from in front. Her root's matrix and her
    rig become what stretched(rig, along) gives (the matrix as built stays in rig(root)["built_matrix"]), so
    body_point, mouth_point, world_matrix and every other reader of her rig see her as she is now. A second call
    replaces the first rather than adding to it: `along` is always relative to her as built. Bend her tail
    (bend_tail) before this. Returns her root."""
    info = _RIGS[root.name]
    info.update(stretched(info, along))
    root.matrix_world = kit.to_matrix(info["matrix"])
    return root


def bent(points, A, ry, start, angle):
    """Points (N, 3) in a bee's own frame with the end of her abdomen curved down toward her belly. A is the
    abdomen's frame (Body.A: y toward the tail, z toward her back) and ry its half length. From `start` units along
    its axis (measured from its middle, 0 <= start < ry) the axis follows an even arc that has turned `angle`
    degrees at ry; each point keeps its distance from the axis, so lengths along the axis are kept. Points before
    `start` come back where they were (to rounding). Raises ValueError for a start outside 0 .. ry."""
    P = np.asarray(points, np.float64).reshape(-1, 3)
    if not 0.0 <= start < ry:
        raise ValueError(f"bent: start {start} is outside 0 .. ry ({ry})")
    if angle == 0.0:
        return P.copy()
    q = (P - A[:3, 3]) @ A[:3, :3]
    k = math.radians(angle) / (ry - start)
    phi = k * np.clip(q[:, 1] - start, 0.0, None)
    y = start + np.sin(phi) / k + q[:, 2] * np.sin(phi)
    z = -(1.0 - np.cos(phi)) / k + q[:, 2] * np.cos(phi)
    q = np.stack([q[:, 0], np.where(phi > 0.0, y, q[:, 1]), np.where(phi > 0.0, z, q[:, 2])], 1)
    return q @ A[:3, :3].T + A[:3, 3]


def _start_share(who, start_share):
    if not 0.0 <= start_share < 1.0:
        raise ValueError(f"{who}: start_share {start_share} is outside 0 .. 1 (0 the middle of her abdomen, 1 its tip)")


def bend_tail(root, start_share, angle):
    """Curve the end of a built bee's abdomen down toward her belly by `angle` degrees at its tip, from start_share
    of the way from the middle of her abdomen to its tip (0 <= start_share < 1; see bent): her skin ('<name>.body')
    and the fuzz on it ('<name>.fuzz', if she has it). The kit's abdomen is one stiff piece; a queen laying lowers
    the end of hers into a cell while the rest lies over the comb. Once only, and before lengthen: raises
    ValueError for a bee already bent or lengthened, a start_share outside 0 .. 1 or a bee without her skin.
    Records rig(root)["bent"]. Returns the objects bent."""
    info = _RIGS[root.name]
    _start_share("bend_tail", start_share)
    if "bent" in info:
        raise ValueError(f"bend_tail: {root.name} is bent already")
    if "built_matrix" in info:
        raise ValueError(f"bend_tail: {root.name} is lengthened already: bend her tail first")
    body = info["body"]
    A, ry = body.A, float(body.abd_r[1])
    skin = bpy.data.objects.get(f"{root.name}.body")
    if skin is None or skin.type != "MESH":
        raise ValueError(f"bend_tail: {root.name} has no skin '{root.name}.body'")
    co = np.empty(len(skin.data.vertices) * 3, np.float32)
    skin.data.vertices.foreach_get("co", co)
    skin.data.vertices.foreach_set("co", bent(co, A, ry, start_share * ry, angle).astype(np.float32).ravel())
    skin.data.update()
    done = [skin]
    fuzz = bpy.data.objects.get(f"{root.name}.fuzz")
    if fuzz is not None:
        points = fuzz.data.attributes["position"].data
        co = np.empty(len(points) * 3, np.float32)
        points.foreach_get("vector", co)
        points.foreach_set("vector", bent(co, A, ry, start_share * ry, angle).astype(np.float32).ravel())
        done.append(fuzz)
    info["bent"] = (start_share, angle)
    return done


def tail_tip(placed, along=1.0, start_share=0.1, angle=0.0, sink=0.7):
    """Where the end of a standing bee's abdomen will be, worked out without building her: `placed` (a Placed, from
    placed(...) with the arguments make_bee will get) and then bend_tail(root, start_share, angle) and
    lengthen(root, along). Returns (the tip, the point `sink` units short of it along the abdomen's axis: the middle
    of what goes down into a cell when she lays), as world points; with placed's default location (0, 0, 0),
    relative to the point of the surface under her thorax. Raises ValueError for a start_share outside 0 .. 1."""
    _start_share("tail_tip", start_share)
    A, ry = placed.body.A, float(placed.body.abd_r[1])
    ends = apply(A, np.array([[0.0, ry, 0.0], [0.0, ry - sink, 0.0]]))
    if angle:
        ends = bent(ends, A, ry, start_share * ry, angle)
    tip, sunk = apply(stretched(placed._asdict(), along)["matrix"], ends)
    return tip, sunk


def milky_wings(roots, alpha=0.22, name="bee.wing.milky"):
    """Give built bees (lod 0 or 1) the crowd bee's pale, slightly milky wing film (mat_wing_far, one material named
    `name`) in place of the clear membrane, which over a lit comb a couple of hundred pixels away does not show.
    Raises ValueError, before changing anything, for a bee without wings of her own
    ('<name>.wing.<fore|hind>.<L|R>'; a crowd bee's are already milky). Returns the wing objects changed, every
    bee's in turn (their film is wings[0].data.materials[0])."""
    wings = []
    for root in roots:
        own = [bpy.data.objects.get(f"{root.name}.wing.{k}.{s}") for k in ("fore", "hind") for s in ("L", "R")]
        own = [w for w in own if w is not None and w.type == "MESH"]
        if not own:
            raise ValueError(f"milky_wings: {root.name} has no wings of her own")
        wings += own
    film = mat_wing_far(name, alpha)
    for ob in wings:
        ob.data.materials[0] = film
    return wings


def drop_fuzz(root):
    """Take a built bee's coat of fuzz ('<name>.fuzz') out of the scene: on a bee a few dozen pixels long it does not
    show and costs render time. Her legs keep theirs. Raises ValueError for a bee that has no coat. Returns her
    root."""
    ob = bpy.data.objects.get(f"{root.name}.fuzz")
    if ob is None or ob.parent != root:
        raise ValueError(f"drop_fuzz: {root.name} has no fuzz '{root.name}.fuzz'")
    bpy.data.objects.remove(ob)
    return root
