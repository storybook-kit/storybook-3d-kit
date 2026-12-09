"""Clover's expressions, eight heads on one 3200 x 1600 sheet. Top row, left to right: wonder, concentration (tongue
out, sipping), pride, dancing joy. Bottom row: nervous, startled, Auntie Marigold's warm amused smile (on Marigold),
approving (on Marigold).

    tools/q .venv/bin/storybook3d render examples/bee_expressions.py --out <file.png>

--set only=joy renders one expression alone, filling the frame; --set lod=1 builds cheaper bees for a quick look.
"""
import bpy
import numpy as np

from storybook3d.cast import bee

from bee_lineup import stage, eye_light

SIZE = (3200, 1600)
SAMPLES = 96
WORDS = None
SPREAD = False

SHEET = [
    # expression, kind, pose overrides
    ("wonder", "clover", {}),
    ("concentration", "clover", dict(tongue=1.1, head_nod=10.0)),
    ("pride", "clover", {}),
    ("joy", "clover", dict(roll=-6.0)),
    ("nervous", "clover", {}),
    ("startled", "clover", {}),
    ("warm_smile", "marigold", {}),
    ("approving", "marigold", {}),
]
COLS, PITCH_X, PITCH_Z = 4, 6.5, 6.3
_roots = {}


def build(params):
    g = params.get
    lod = int(g("lod", 0))
    only = g("only", None)
    sheet = [s for s in SHEET if only in (None, s[0])]
    bees = bpy.data.collections.new("bees")
    bpy.context.scene.collection.children.link(bees)
    rows = (len(sheet) + COLS - 1) // COLS
    for i, (expr, kind, over) in enumerate(sheet):
        col, row = i % COLS, i // COLS
        x = (col - (min(len(sheet), COLS) - 1) / 2) * PITCH_X
        z = ((rows - 1) / 2 - row) * PITCH_Z
        pose = dict(yaw=g("yaw", -24.0), pitch=g("pitch", 8.0), head_turn=g("head_turn", 14.0), wing_raise=64.0,
                    wing_sweep=18.0, wing_twist=-50.0, leg_tuck=0.55, abdomen_curl=10.0,
                    wings={"fore.R": (48.0, -16.0, 40.0), "hind.R": (26.0, -30.0, 30.0)}, **over)   # far wings clear of the head
        _roots[expr] = bee.make_bee(bees, kind, pose, expr, pollen=0.5 if expr == "pride" else 0.0, lod=lod, seed=7,
                                    location=(x, 0.0, z), name=f"{kind}.{expr}",
                                    fuzz_density=g("fuzz_density", 4500.0) if lod == 0 else None)
    span = g("span", 9.0 if only else 26.0)
    aim = (g("aim_x", -0.5), 0.0, g("aim_z", 0.1))
    cam = stage(g, bees, aim, span, cam_height=g("cam_height", 0.0), lens=200.0, floor=False)
    eye_light(g, cam, list(_roots.values()), aim)


def key_objects():
    return dict(_roots)
