"""The honeybee poses on one 3200 x 1600 sheet, each bee on (or under) a small stand-in pad. Rows, left to right:

    hover           perch (stand)       walk            land (legs reaching)    hang under a flower, sipping (straw tongue)
    comb pollen     waggle run (blur)   fanning (blur)  nectar passed mouth to mouth (two bees and a drop)
    guard           building wax        fly             the Queen, attendants touching her with her antennae

    tools/q .venv/bin/storybook3d render examples/bee_poses.py --out <file.png>

--set only=waggle renders one pose alone, at full detail (lod 0). The sheet holds seventeen bees, so it builds them
at lod 1 with a denser coat (2,400 hairs per square unit): seventeen at lod 0 peaked at 3.0 GB without the denoiser,
over the kit's 2.5 GB. The waggle is real motion blur on a keyed root (bee.enable_motion_blur): one frame smears her
tail from side to side while her face stays readable.
"""
import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d.cast import bee, swarm

from bee_lineup import stage, eye_light

SIZE = (3200, 1600)
SAMPLES = 96
WORDS = None
SPREAD = False
PAD = "#e2b65a"

# name, column, row, builder key
SHEET = [
    ("hover", 0, 0), ("perch", 1, 0), ("walk", 2, 0), ("land", 3, 0), ("hang", 4, 0),
    ("comb", 0, 1), ("waggle", 1, 1), ("fan", 2, 1), ("pass_nectar", 3.35, 1),
    ("guard", 0, 2), ("build_wax", 1, 2), ("fly", 2, 2), ("attend", 3.05, 2),
]
PITCH_X, PITCH_Z = 9.6, 7.8
_roots = {}


def pad(center, normal=(0, 0, 1), radius=3.4, name="stand"):
    """A small stand-in surface: a wax-coloured disc whose top face passes through `center`."""
    n = kit.unit(normal)
    geo = kit.uv_sphere((radius, radius, 0.22), 48, 12)
    mat = bpy.data.materials.get("stand") or kit.mat_soft("stand", PAD, rough=0.6, sss=0.4, sss_scale=0.3, spec=0.3)
    M = kit.frame(np.asarray(center, float) - n * 0.22, kit.basis_from(n))
    return geo.to_object(name, bpy.context.scene.collection, None, mat, matrix=M)


def build(params):
    g = params.get
    only = g("only", None)
    lod = int(g("lod", 1 if only is None else 0))
    yaw = g("yaw", -50.0)
    bees = bpy.data.collections.new("bees")
    bpy.context.scene.collection.children.link(bees)
    fuzz = {} if only else dict(fuzz_density=g("fuzz_density", 2400.0), fuzz_width=g("fuzz_width", 1.7))

    def make(name, kind, pose, expr, p, **kw):
        r = bee.make_bee(bees, kind, pose, expr, lod=lod, location=p, name=name, **{**fuzz, **kw})
        _roots[name] = r
        return r

    for name, col, row in SHEET:
        if only not in (None, name):
            continue
        x, z = ((col - 2) * PITCH_X, (1 - row) * PITCH_Z) if only is None else (0.0, 0.0)
        p = np.array([x, 0.0, z - 1.6])                                              # the pad's top
        air = np.array([x, 0.0, z + 0.4])
        turn = dict(yaw=yaw, head_turn=30.0)
        if name == "hover":
            make(name, "clover", bee.pose("hover", **turn), "wonder", air)
        elif name == "fly":
            make(name, "worker", bee.pose("fly", **turn), "joy", air, seed=5, pollen=0.5)
        elif name == "land":
            pad(p)
            make(name, "clover", bee.pose("land", **turn), "concentration", p + (0.3, 0, 2.5), pollen=0.6)
        elif name == "hang":                                                        # under a pad, tongue up into its centre
            top = p + (0.0, 0.0, 4.4)
            pad(top, (0, 0, -1), radius=4.2)
            make(name, "clover", bee.pose("sip", yaw=-yaw, head_turn=-24.0, tongue_target=tuple(top + (-2.5, -2.1, -0.02))),
                 "concentration", top, normal=(0, 0, -1))
        elif name == "pass_nectar":
            pad(p + (1.6, 0, 0), radius=5.6)
            a = make("giver", "clover", bee.pose("pass_nectar", yaw=90.0, head_turn=-12.0, head_tilt=6.0),
                     dict(eye_open=0.8, smile=0.6, mouth_open=0.7), p + (-1.1, 0, 0))
            b = make("taker", "worker", bee.pose("pass_nectar", yaw=-90.0, head_turn=12.0, head_tilt=-6.0),
                     dict(eye_open=0.7, smile=0.5, mouth_open=0.6, lower_lid=0.3), p + (4.25, 0.25, 0), seed=3)
            bee.nectar_drop(bees, a, b)
        elif name == "attend":
            pad(p + (2.2, 0.8, 0), radius=7.2)
            q = make("queen", "queen", bee.pose("stand", yaw=yaw - 14.0, head_turn=24.0), dict(eye_open=0.78, smile=0.7), p + (0.4, 0, 0))
            for r in swarm.ring(bees, q, 2, seed=3, arc=(160.0, 228.0), touch=1.0, lod=lod, name="attendant", **fuzz):
                _roots[r.name] = r
        else:
            pad(p)
            expr = {"perch": "neutral", "walk": "joy", "comb": "pride", "waggle": "joy", "fan": "concentration",
                    "guard": dict(eye_open=0.85, smile=0.3, brow_tilt=-5.0), "build_wax": "concentration"}[name]
            kind = "clover" if name in ("comb", "waggle", "build_wax", "walk") else "worker"
            pollen = 0.8 if name in ("comb", "waggle") else 0.0
            make(name, kind, bee.pose(name, **turn), expr, p, pollen=pollen, seed=9)
    if only in (None, "waggle") and g("blur", 1):                                   # --set blur=0: the waggle stays sharp
        bee.enable_motion_blur()
    span = g("span", 15.0 if only else 50.0)
    aim = (g("aim_x", 1.6 if only is None else 0.5), 0.0, g("aim_z", -0.2 if only is None else 0.3))
    cam = stage(g, bees, aim, span, cam_height=g("cam_height", 0.2), lens=200.0, floor=False)
    eye_light(g, cam, list(_roots.values()), aim)


def key_objects():
    return dict(_roots)
