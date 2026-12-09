"""Clover's portrait (the comparison shot, ported to the kit). A hovering three-quarter view on a warm studio sweep, 1500 x 1500.

    tools/q .venv/bin/storybook3d render examples/clover_portrait.py --out <file.png>

Every number below can be overridden for a test with --set name=value.
"""
import bpy
import numpy as np

from storybook3d.cast import bee as clover
from storybook3d import core as kit

BACKDROP_CENTER, BACKDROP_EDGE = "#f3e6c8", "#e9c98a"
SIZE = (1500, 1500)
SAMPLES = 320
WORDS = None
SPREAD = False
_root = None


def build(params):
    g = params.get
    kit.look("Khronos PBR Neutral", exposure=g("exposure", 0.0))
    kit.cycles_quality(diffuse=3, glossy=4, transmission=8, transparent=24, clamp_indirect=6.0)
    kit.studio_world(BACKDROP_CENTER, BACKDROP_EDGE, light=g("world", 0.16))

    # body turned 30 degrees to the viewer's left, head turned back toward the lens; wide-eyed wonder, small open smile.
    # Her far (right) wings are set lower and forward so all four wings clear the head from this angle.
    global _root
    root = _root = clover.make_clover(
        bpy.context.scene.collection,
        pose=dict(yaw=g("yaw", -30.0), pitch=g("pitch", 9.0), roll=g("roll", 0.0),
                  head_turn=g("head_turn", 14.0), head_nod=g("head_nod", 2.0), head_tilt=g("head_tilt", -5.0),
                  wing_raise=g("wing_raise", 62.0), wing_sweep=g("wing_sweep", 15.0), wing_twist=g("wing_twist", -55.0),
                  wings={"fore.R": (g("fr_raise", 50.0), g("fr_sweep", -15.0), g("fr_twist", 40.0)),
                         "hind.R": (g("hr_raise", 28.0), g("hr_sweep", -30.0), g("hr_twist", 30.0))},
                  leg_tuck=g("leg_tuck", 0.45), abdomen_curl=g("abdomen_curl", 14.0),
                  antenna_perk=g("antenna_perk", 6.0)),
        expression=dict(eye_open=g("eye_open", 0.985), smile=g("smile", 0.7), mouth_open=g("mouth_open", 0.5),
                        brow_tilt=g("brow_tilt", 5.0)),
        pollen=g("pollen", 0.0),
        fuzz_density=g("fuzz_density", 7000.0),
    )

    # camera: a long lens slightly below her eye level, a whisper of depth of field focused on the near eye
    target = np.array([g("aim_x", -0.35), 0.0, g("aim_z", 0.3)])
    dist, drop = g("cam_dist", 17.5), g("cam_drop", 0.5)
    cam = kit.camera("camera", (target[0], -dist, target[2] - drop), target, lens=85.0)
    bpy.context.view_layer.update()
    near_eye = min(clover.eye_objects(root), key=lambda o: (o.matrix_world.translation - cam.location).length)
    kit.depth_of_field(cam, near_eye, g("lens_radius", 0.05))

    # light: warm key up-left, cool fill right (a quarter of the key, no reflection of its own), rim from behind
    # at 2.6 x the key, a kicker low on the other side, and an eye light beside the lens for the second sparkle
    k = g("key", 2600.0)
    kit.area_light("key", (-8.0, -6.0, 7.0), (0, -0.5, 0.2), 6.0, k * 1.15, (1.0, 0.93, 0.82))
    kit.area_light("fill", (8.0, -6.0, -0.5), (0, 0, 0), 9.0, k * g("fill", 0.24), (0.80, 0.87, 1.0), glossy=False)
    kit.area_light("rim", (5.0, 8.0, 6.5), (0, 0.5, 0.3), 4.0, k * g("rim", 2.6), (1.0, 0.95, 0.86))
    kit.area_light("kicker", (-7.0, 6.5, 1.0), (0, 0, 0), 4.0, k * g("kicker", 1.2), (1.0, 0.9, 0.78))
    eye_pos = near_eye.matrix_world.translation
    kit.area_light("eye light", (cam.location.x + 3.4, cam.location.y, cam.location.z - 2.6), tuple(eye_pos), 1.5,
                   g("eye_light", 700.0), (1.0, 0.98, 0.95), receivers=clover.eyes_collection(root))


def key_objects():
    return {"Clover": _root}
