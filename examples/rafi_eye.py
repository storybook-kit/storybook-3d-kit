"""One giant gentle eye behind the lens: Rafi as a bee sees him (HONEY-07), 3200 x 1600.

The camera sits where the bee is, in front of his magnifying glass and a little below, looking back through it. The
lens is real glass: his eye is nearer to it than its focal length, so it is seen enlarged, and the camera focuses on
that enlarged image, which leaves the rest of him soft beyond the rim.

    tools/q .venv/bin/storybook3d render examples/rafi_eye.py --out <file.png>

Every number below can be overridden for a test with --set name=value.
"""
import math

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import light
from storybook3d.cast import child, props

SIZE = (3200, 1600)
SAMPLES = 56
WORDS = None
SPREAD = False
GROUND = "#7d7a5c"            # sunlit meadow seen from below, kept muted: it lights and tints the underside of his face
_key = {}


def build(params):
    g = params.get
    kit.look("Khronos PBR Neutral", exposure=g("exposure", 0.0))
    kit.cycles_quality(diffuse=3, glossy=4, transmission=12, transparent=24, clamp_indirect=6.0)
    coll = bpy.context.scene.collection
    light.outdoor(g("time", "late_morning"), sun_azimuth=g("sun_azimuth", 215.0), ground=GROUND)

    side = "R"
    eye_to_lens, focal = g("eye_to_lens", 56.0), g("focal_length", 100.0)     # from the middle of the eyeball
    pose = child.named_pose("eye_lens", side=side)
    pose[f"hand_{side}"]["lens"] = (f"eye_{side}", (0.0, 0.0, eye_to_lens))
    rafi = child.make_child(coll, "summer", pose, g("expression", "wonder"), lod=g("lod", 2), name="Rafi")
    glass = props.magnifying_glass(coll, focal_length=focal)
    E = child.frame_matrix(rafi, f"eye_{side}")
    eye, axis = E[:3, 3], E[:3, 2]                         # the eye and the line it looks along
    child.place_in_hand(rafi, side, glass, face=eye)
    lens_at = eye + axis * eye_to_lens

    # a muted meadow far below for the bounce, nothing else: the picture is the eye
    ground = kit.grid(2, 2, lambda u, v: np.stack([(u - 0.5) * 2e4, (v - 0.5) * 2e4, np.zeros_like(u)], -1)).to_object(
        "ground", material=kit.mat_soft("ground", GROUND, rough=0.9, spec=0.1))
    # his eye mirrors lamps only: no meadow or sky greying the pupil
    ground.visible_glossy = False
    bpy.context.scene.world.cycles_visibility.glossy = False

    # the bee's place: beyond the lens on the eye's line, a little aside and below, aiming down and to the left of
    # the lens so that it sits in the upper right of the picture
    bee = g("bee_distance", 165.0)
    right = kit.unit(np.cross([0.0, 0.0, 1.0], axis))      # the picture's right (his left)
    up = np.cross(axis, right)
    cam_at = lens_at + axis * bee - right * g("shift", 14.0) - up * g("drop", 10.0)
    target = lens_at - right * g("aim_left", 34.0) - up * g("aim_down", 10.0)
    cam = kit.camera("camera", tuple(cam_at), tuple(target), lens=g("lens", 30.0), clip=(1.0, 60000.0))
    iris = eye_to_lens - 0.82 * child.EYE_R                           # the iris is in the front of the ball
    image = iris * focal / max(focal - iris, 1e-3)                    # how far behind the lens the iris appears
    kit.depth_of_field(cam, float(np.linalg.norm(lens_at - cam_at)) + image * g("focus_bias", 1.0), g("lens_radius", 4.5))

    # the face looks down into its own shade: a warm bounce from the meadow below, and a sparkle for the eye
    d = float(np.linalg.norm(cam_at - eye))
    power = lambda irradiance, dist: irradiance * math.pi * dist ** 2
    kit.area_light("bounce", tuple(eye + axis * 420.0 - up * 260.0), tuple(eye), 520.0, power(g("bounce", 1.4), 494.0),
                   (1.0, 0.93, 0.80), glossy=False)
    kit.area_light("eye light", tuple(cam_at + up * 0.26 * d - right * 0.2 * d), tuple(eye), 0.2 * d,
                   power(g("eye_light", 2.2), d), (1.0, 0.98, 0.95), receivers=child.eyes_collection(rafi))
    _key.update({"lens": props.lens_object(glass)})


def key_objects():
    return dict(_key)
