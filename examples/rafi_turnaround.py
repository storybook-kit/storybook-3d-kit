"""Rafi's turnaround: the cast style sheet. One 3200 x 1600 picture on a studio sweep: front, three-quarter, side and
back in the summer outfit with his magnifying glass, and a three-quarter in the autumn jumper holding up the apple.

    tools/q .venv/bin/storybook3d render examples/rafi_turnaround.py --out <file.png>

Every number below can be overridden for a test with --set name=value. For a look test of one figure:
    --set only=front --set zoom=face --width 1000 --height 1000      (zoom: face, bust or body)
"""
import math

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d.cast import child, props

SWEEP = "#efe1c4"
SIZE = (3200, 1600)
SAMPLES = 96
WORDS = None
SPREAD = False
FIGURES = (("front", "summer", 0.0), ("three-quarter", "summer", 38.0), ("side", "summer", 90.0),
           ("back", "summer", 180.0), ("autumn", "autumn", -32.0))
_roots = {}


def softbox(name, toward, distance, target, size, irradiance, color, **kw):
    """An area light `distance` from the target along `toward`, with its power set from the light it should give
    at the target (W per square unit), so the look does not depend on the distance."""
    d = kit.unit(np.asarray(toward, float))
    pos = np.asarray(target, float) + d * distance
    return kit.area_light(name, tuple(pos), tuple(target), size, irradiance * math.pi * distance ** 2, color, **kw)


def sweep(color, half_width=9000.0, front=-9000.0, back=900.0, radius=700.0, height=5000.0):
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
    kit.cycles_quality(diffuse=3, glossy=4, transmission=8, transparent=24, clamp_indirect=6.0)
    kit.studio_world(SWEEP, SWEEP, light=g("world", 0.30))
    coll = bpy.context.scene.collection
    sweep(SWEEP).visible_glossy = False            # no floor line mirrored in his eyes

    lod, spacing, only = g("lod", 1), g("spacing", 335.0), g("only", None)
    figures = [f for f in FIGURES if only in (None, f[0])]
    x0 = -spacing * (len(figures) - 1) / 2
    base = None
    for i, (label, outfit, turn) in enumerate(figures):
        at = (x0 + i * spacing, 0.0, 0.0)
        if outfit == "summer" and base is not None:
            _roots[label] = child.duplicate(base, coll, at, turn, name=f"Rafi {label}")
            continue
        if outfit == "summer":
            root = base = child.make_child(coll, "summer", child.named_pose("stand_glass", side="R"),
                                           g("expression", "gentle_smile"), lod=lod, location=at, rotation=turn,
                                           name=f"Rafi {label}", seed=g("hair_seed", 11))
            child.place_in_hand(root, "R", props.magnifying_glass(coll, name=f"glass {label}"), roll=g("glass_roll", 90.0))
        else:
            root = child.make_child(coll, "autumn", child.named_pose("stand_apple", side="L"),
                                    g("autumn_expression", "happy_smile"), lod=lod, location=at, rotation=turn,
                                    name=f"Rafi {label}", seed=g("hair_seed", 11))
            child.place_in_hand(root, "R", props.magnifying_glass(coll, name=f"glass {label}"), roll=g("glass_roll", 90.0))
            child.place_in_hand(root, "L", props.apple(coll, name=f"apple {label}"))
        _roots[label] = root

    # camera: a long lens at chest height; for a test, close on one figure
    zoom = g("zoom", "sheet")
    lens = 85.0
    if zoom == "sheet":
        target, width = np.array([0.0, 0.0, g("aim_z", 268.0)]), spacing * (len(FIGURES) - 1) + g("margin", 430.0)
    else:
        first = _roots[figures[0][0]]
        head = child.frame_matrix(first, "head")[:3, 3]
        target, width = {"face": (head + [0, 0, -6.0], 215.0), "bust": (head + [0, 0, -70.0], 420.0),
                         "body": (np.array([head[0], 0.0, 275.0]), 640.0 * W / H)}[zoom]
    yaw = math.radians(g("cam_yaw", 0.0))
    dist = width * lens / 36.0
    cam_at = target + dist * np.array([math.sin(yaw), -math.cos(yaw), 0.0]) + [0.0, 0.0, g("cam_rise", 0.0)]
    kit.camera("camera", tuple(cam_at), tuple(target), lens=lens, clip=(10.0, 60000.0))

    # light: a big warm key up and to the left, a cool fill by the lens on the right, a rim from behind on the
    # right, a soft top light for the hair, and an eye light beside the key that only his eyes see
    k = g("key", 2.6)
    aim = (0.0, 0.0, 300.0)
    softbox("key", (-0.62, -0.62, 0.52), 3400.0, aim, g("key_size", 1500.0), k, (1.0, 0.94, 0.85))
    softbox("fill", (0.75, -0.62, 0.12), 3400.0, aim, 2600.0, k * g("fill", 0.30), (0.82, 0.89, 1.0), glossy=False)
    softbox("rim", (0.55, 0.72, 0.42), 3200.0, aim, 1500.0, k * g("rim", 1.5), (1.0, 0.95, 0.88))
    softbox("top", (-0.1, 0.25, 0.96), 3000.0, aim, 2400.0, k * g("top", 0.35), (1.0, 0.97, 0.92))
    eyes = [o for r in _roots.values() for o in child.eyes_collection(r).objects]
    softbox("eye light", (-0.3, -0.9, 0.36), dist * 0.8, tuple(target), dist * 0.14, g("eye_light", 0.5),
            (1.0, 0.98, 0.95), receivers=kit.receivers_collection("eyes", eyes))


def key_objects():
    return dict(_roots)
