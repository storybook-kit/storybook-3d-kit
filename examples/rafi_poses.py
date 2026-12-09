"""Rafi's four book poses in one 3200 x 1600 picture on a studio sweep, each with its props and expression:
crouched with the glass held out (HONEY-01 and the cover), standing in the jumper holding up the apple (12),
kneeling and watching through the glass (the closing), and the glass held to one eye (07, seen here from outside).

    tools/q .venv/bin/storybook3d render examples/rafi_poses.py --out <file.png>

Every number below can be overridden for a test with --set name=value; --set only=crouch (or apple, kneel, eye)
builds one pose alone, and --set zoom=face frames its head.
"""
import math

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d.cast import child, props

SWEEP = "#e9e4d4"
SIZE = (3200, 1600)
SAMPLES = 96
WORDS = None
SPREAD = False
# label, pose, hand that holds the glass or the apple, outfit, expression, turn (degrees, + to his left)
FIGURES = (("crouch", "crouch_glass", "L", "summer", "wonder", -26.0),
           ("apple", "stand_apple", "R", "autumn", "happy_smile", 14.0),
           ("kneel", "kneel_glass", "R", "summer", "concentrating", -38.0),
           ("eye", "eye_lens", "R", "summer", "gentle_smile", -4.0))
EYE_NOD = -24.0      # the last figure lifts his head so that the lens and the eye behind it face the camera
_roots = {}


def softbox(name, toward, distance, target, size, irradiance, color, **kw):
    """An area light `distance` from the target along `toward`; its power is set from the light it should give at
    the target (W per square unit), so the look does not depend on the distance."""
    d = kit.unit(np.asarray(toward, float))
    pos = np.asarray(target, float) + d * distance
    return kit.area_light(name, tuple(pos), tuple(target), size, irradiance * math.pi * distance ** 2, color, **kw)


def sweep(color, half_width=9000.0, front=-9000.0, back=1000.0, radius=700.0, height=5000.0):
    """A photographer's sweep: floor running back into a curve and up into a wall, one sheet."""
    def fn(u, v):
        x = (u - 0.5) * 2 * half_width
        flat, arc = back - front, radius * math.pi / 2
        s = v * (flat + arc + height)
        a = np.clip((s - flat) / arc, 0.0, 1.0) * math.pi / 2
        y = np.where(s < flat, front + s, back + radius * np.sin(a))
        z = np.where(s < flat, 0.0, radius * (1 - np.cos(a))) + np.maximum(s - flat - arc, 0.0)
        return np.stack([x, y, z], -1)
    return kit.grid(4, 200, fn).to_object("sweep", material=kit.mat_soft("sweep", color, rough=0.95, spec=0.05))


def build(params):
    g = params.get
    W, H = params["width"], params["height"]
    kit.look("Khronos PBR Neutral", exposure=g("exposure", 0.0))
    kit.cycles_quality(diffuse=3, glossy=4, transmission=10, transparent=24, clamp_indirect=6.0)
    kit.studio_world(SWEEP, SWEEP, light=g("world", 0.30))
    coll = bpy.context.scene.collection
    sweep(SWEEP).visible_glossy = False            # no floor line mirrored in his eyes

    lod, spacing, only = g("lod", 1), g("spacing", 440.0), g("only", None)
    figures = [f for f in FIGURES if only in (None, f[0])]
    x0 = -spacing * (len(figures) - 1) / 2

    def make(i, lens_to=None):
        label, pose, side, outfit, expression, turn = figures[i]
        changes = {"head_nod": g("eye_nod", EYE_NOD)} if pose == "eye_lens" else {}
        return child.make_child(coll, outfit, child.named_pose(pose, side=side, **changes), g(f"{label}_expression", expression),
                                lod=lod, location=(x0 + i * spacing, 0.0, 0.0), rotation=g(f"{label}_turn", turn),
                                lens_to=lens_to, name=f"Rafi {label}")

    # the camera: a long lens looking a little down on the row; for a test, close on one figure
    zoom = g("zoom", "sheet")
    lens = 85.0
    if zoom == "sheet":
        target, width = np.array([0.0, 0.0, g("aim_z", 240.0)]), spacing * (len(FIGURES) - 1) + g("margin", 500.0)
    else:
        probe = child.Rig({**child.DEFAULT_POSE, **child.named_pose(figures[0][1], side=figures[0][2])},
                          dict(child.DEFAULT_EXPRESSION)).J["head"]              # where his head will be
        head = np.array([x0, 0.0, 0.0]) + kit.rot("z", g(f"{figures[0][0]}_turn", figures[0][5])) @ probe
        target, width = {"face": (head + [0, 0, -6.0], 230.0), "bust": (head + [0, -30.0, -80.0], 460.0),
                         "body": (np.array([head[0], -40.0, 0.5 * head[2] + 40.0]), 660.0 * W / H)}[zoom]
    yaw, rise = math.radians(g("cam_yaw", 0.0)), g("cam_rise", 200.0 if zoom == "sheet" else 0.0)
    dist = width * lens / 36.0
    cam_at = target + dist * np.array([math.sin(yaw), -math.cos(yaw), 0.0]) + [0.0, 0.0, rise]
    kit.camera("camera", tuple(cam_at), tuple(target), lens=lens, clip=(10.0, 60000.0))

    for i, (label, pose, side, outfit, expression, turn) in enumerate(figures):
        other = "L" if side == "R" else "R"
        # the crouching figure holds his glass out to the right of the frame with its face to the camera, as on
        # HONEY-01
        root = make(i, lens_to=cam_at if pose == "crouch_glass" else None)
        glass = props.magnifying_glass(coll, name=f"glass {label}")
        if pose == "stand_apple":
            child.place_in_hand(root, side, props.apple(coll, name=f"apple {label}"))
            child.place_in_hand(root, other, glass, roll=90.0)
        elif pose == "crouch_glass":
            child.place_in_hand(root, side, glass)
        else:                                      # the lens faces the eye that looks through it
            child.place_in_hand(root, side, glass, face=child.frame_matrix(root, f"eye_{side}")[:3, 3])
        _roots[label] = root

    k = g("key", 2.6)
    aim = (0.0, 0.0, 260.0)
    softbox("key", (-0.62, -0.62, 0.52), 3600.0, aim, g("key_size", 1600.0), k, (1.0, 0.94, 0.85))
    softbox("fill", (0.75, -0.62, 0.12), 3600.0, aim, 2800.0, k * g("fill", 0.32), (0.82, 0.89, 1.0), glossy=False)
    softbox("rim", (0.55, 0.72, 0.42), 3400.0, aim, 1600.0, k * g("rim", 1.5), (1.0, 0.95, 0.88))
    softbox("top", (-0.1, 0.25, 0.96), 3200.0, aim, 2600.0, k * g("top", 0.35), (1.0, 0.97, 0.92))
    eyes = [o for r in _roots.values() for o in child.eyes_collection(r).objects]
    softbox("eye light", (-0.3, -0.9, 0.36), dist * 0.8, tuple(target), dist * 0.14, g("eye_light", 0.5),
            (1.0, 0.98, 0.95), receivers=kit.receivers_collection("eyes", eyes))


def key_objects():
    return dict(_roots)
