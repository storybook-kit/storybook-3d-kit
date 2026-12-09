"""The honeybee cast, side by side at true relative scale on a studio sweep: Clover, Auntie Marigold, the Queen, a
worker (a forager with yellow pollen) and the young sister. One 3200 x 1600 picture: the cast style sheet.

    tools/q .venv/bin/storybook3d render examples/bee_lineup.py --out <file.png>

--set lod=1 builds the cheaper mid-distance bees for a quick look; every other number below can be set the same way.
`stage()` (the sweep, the lights and the eye light) is shared with the other bee examples.
"""
import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d.cast import bee

SIZE = (3200, 1600)
SAMPLES = 128
WORDS = None
SPREAD = False
SWEEP = "#efe1c2"

OPEN = dict(wing_raise=50.0, wing_sweep=36.0, wing_twist=-14.0, wing_droop=0.0, wings={"hind": (30.0, 58.0, -8.0)})
CAST = [
    # name, kind, pose, expression, x of the thorax, extra arguments. Wings are held open so their outlines show
    # (Marigold's nicks); the Queen's lie back along her abdomen, which reaches well past their tips.
    ("Clover", "clover", bee.pose("perch", **OPEN), "wonder", -14.0, {}),
    ("Marigold", "marigold", bee.pose("perch", **OPEN), "warm_smile", -7.2, {}),
    ("Queen", "queen", bee.pose("stand", wing_raise=22.0, wing_sweep=58.0, wing_droop=5.0, wings={"hind": (13.0, 72.0, 0.0)}),
     dict(eye_open=0.8, smile=0.7, mouth_open=0.12), -0.1, {}),
    ("Worker", "worker", bee.pose("walk", **OPEN), "neutral", 8.4, dict(pollen=0.7, seed=11)),
    ("Sister", "sister", bee.pose("perch", **OPEN), "joy", 14.5, {}),
]
_roots = {}


def sweep(width=260.0, depth=45.0, front=-140.0, radius=40.0, height=110.0, color=SWEEP):
    """A studio cyclorama: a floor at z = 0 curving up into a back wall, one matte surface with no seam."""
    def fn(u, v):
        s = v * (depth - front + radius * np.pi / 2 + height)                       # arc length from the front edge
        flat = depth - front
        a = np.clip((s - flat) / radius, 0.0, np.pi / 2)
        y = np.where(s < flat, front + s, depth + radius * np.sin(a))
        z = np.where(s < flat, 0.0, radius * (1 - np.cos(a)) + np.maximum(s - flat - radius * np.pi / 2, 0.0))
        return np.stack([(u - 0.5) * width, y, z], -1)
    mat = kit.mat_soft("sweep", color, rough=0.85, spec=0.25)
    return kit.grid(12, 160, fn).to_object("sweep", bpy.context.scene.collection, None, mat)


def stage(g, bees, center, span, cam_height=0.21, lens=100.0, key=1.0, focus=None, floor=True):
    """Camera and lights for a row (or a grid) of bees, on the sweep's floor (floor=True) or floating before a plain
    studio backdrop. bees: the collection the bees are in (the rim and kicker light only them); center: the point
    the camera looks at; span: the width of the view in bee units. Returns the camera. The lights sit at the same
    angles as the portrait's, scaled to the view."""
    kit.look("Khronos PBR Neutral", exposure=g("exposure", 0.0))
    kit.cycles_quality(diffuse=3, glossy=4, transmission=8, transparent=32, clamp_indirect=6.0)
    wall = None
    if floor:
        kit.studio_world(SWEEP, SWEEP, light=g("world", 0.18))
        wall = kit.receivers_collection("stage.set", [sweep()])
    else:
        kit.studio_world("#f3e6c8", "#e9c98a", light=g("world", 0.2))
    c = np.asarray(center, np.float64)
    dist = span / 0.36 * (lens / 100.0)
    cam = kit.camera("camera", (c[0], c[1] - dist * np.cos(cam_height), c[2] + dist * np.sin(cam_height)), tuple(c),
                     lens=lens, clip=(1.0, 5000.0))
    kit.depth_of_field(cam, float(dist) if focus is None else focus, g("lens_radius", 0.12))
    s = span
    k = g("key", 2.6) * key * s * s
    kit.area_light("key", (c[0] - 0.75 * s, c[1] - 0.8 * s, 0.95 * s), tuple(c), 0.7 * s, k * 13.0, (1.0, 0.94, 0.84))
    kit.area_light("fill", (c[0] + 0.9 * s, c[1] - 0.7 * s, 0.25 * s), tuple(c), 0.9 * s, k * 3.3, (0.82, 0.88, 1.0),
                   glossy=False)
    kit.area_light("rim", (c[0] + 0.55 * s, c[1] + 0.9 * s, 0.75 * s), tuple(c), 0.5 * s, k * g("rim", 15.0),
                   (1.0, 0.95, 0.86), receivers=bees)
    kit.area_light("kicker", (c[0] - 0.8 * s, c[1] + 0.7 * s, 0.2 * s), tuple(c), 0.5 * s, k * g("kicker", 7.0),
                   (1.0, 0.9, 0.78), receivers=bees)
    if wall is not None:                                                            # a wash that lifts the back wall only
        kit.area_light("wash", (c[0], c[1] + 0.5 * s, 2.2 * s), (c[0], c[1] + 2.1 * s, 1.0 * s), 1.5 * s,
                       k * g("wash", 26.0), (1.0, 0.95, 0.86), receivers=wall)
    return cam


def eye_light(g, cam, roots, target):
    """One small lamp beside the lens that lights only the corneas: the second sparkle in every eye. target: the
    point the bees are round (the lamp's size and power follow its distance from the camera)."""
    corneas = [o for r in roots for o in bee.eye_objects(r)]
    eyes = kit.receivers_collection("all.eyes", corneas)
    p = np.array(cam.location)
    d = float(np.linalg.norm(np.asarray(target, np.float64) - p))
    kit.area_light("eye light", (p[0] + 0.19 * d, p[1], p[2] - 0.15 * d), tuple(target), 0.086 * d,
                   g("eye_light", 2.3) * d * d, (1.0, 0.98, 0.95), receivers=eyes)


def build(params):
    g = params.get
    lod = int(g("lod", 0))
    bees = bpy.data.collections.new("bees")
    bpy.context.scene.collection.children.link(bees)
    yaw = g("yaw", -52.0)
    for i, (name, kind, pose, expr, x, extra) in enumerate(CAST):
        extra = {"seed": 7 + i, **extra}
        _roots[name] = bee.make_bee(
            bees, kind, pose={**pose, "yaw": yaw, "head_turn": g("head_turn", 36.0)}, expression=expr, lod=lod,
            location=(x, 0.0, 0.0), name=name, fuzz_density=g("fuzz_density", 5200.0) if lod == 0 else None, **extra)
    aim = (g("aim_x", 1.2), 0.0, g("aim_z", 2.2))
    cam = stage(g, bees, aim, g("span", 37.5), cam_height=g("cam_height", 0.07))    # at their eye level: faces first
    eye_light(g, cam, list(_roots.values()), aim)


def key_objects():
    return dict(_roots)
