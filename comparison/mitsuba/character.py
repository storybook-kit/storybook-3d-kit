"""Picture 1: Clover's portrait, a studio three-quarter view on a warm cream sweep.

    tools/q .venv/bin/python tools/mitsuba_render.py comparison/mitsuba/character.py --out <png> --width 1500 --height 1500 --spp 256 --passes 16

--set detail=0.3 thins the fuzz for quick tests; --set view=front|side|back|top turns the camera for checks.
"""
import numpy as np
import mitsuba as mi

import geometry as g
import kit
from clover import make_clover

EXPOSURE = 1.0
WHITE = 4.0
GRADE = dict(exposure=EXPOSURE, white=WHITE, saturation=1.1)

POSE = {"yaw": -30.0, "pitch": 14.0, "head_turn": 20.0, "head_nod": 6.0, "head_tilt": -4.0,
        "leg_tuck": (0.85, 0.6, 0.5, 0.35, 0.35, 0.2), "wing_raise": 60.0, "wing_sweep": 20.0, "wing_twist": 55.0,
        "antenna_lift": 6.0, "curl_face": (0.3, 0.15, 1.0)}
EXPRESSION = {"eye_open": 0.97, "lid_tilt": 0.0, "lower_lid": 0.05, "smile": 0.75, "mouth_open": 0.45, "blush": 0.6}


def backdrop(cam_origin, cam_dir, distance, fov_deg, params):
    """An emitting card square to the camera: cream in the middle shading to pale honey at the edges, with the
    radiance chosen so the grade lands on the two given colours."""
    n = 256
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot((xx + 0.5) / n - 0.5, (yy + 0.5) / n - 0.56) / 0.5
    t = g.smoothstep(0.25, 1.25, r)[..., None]
    target = kit.lin("#f3e6c8")[None, None, :] * (1 - t) + kit.lin("#e9c98a")[None, None, :] * t
    radiance = kit.ungrade(target, **GRADE)
    half = distance * np.tan(np.radians(fov_deg / 2)) * 1.6          # larger than the frame: it also lights her edges
    centre = np.asarray(cam_origin) + np.asarray(cam_dir) * distance
    to_world = mi.ScalarTransform4f().look_at(origin=centre.tolist(), target=np.asarray(cam_origin).tolist(),
                                              up=[0, 1, 0]).scale([half, half, 1])
    # the card's UV square is 1.6 x the frame, so squeeze the gradient to keep its centre on the frame's
    tex = kit.bitmap(radiance)
    tex["to_uv"] = mi.ScalarTransform3f().translate([0.5, 0.5]).scale([1.6, -1.6]).translate([-0.5, -0.5])
    return {"type": "rectangle", "to_world": to_world, "emitter": {"type": "area", "radiance": tex},
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0, 0, 0]}}}


def studio_dome(d, key_side):
    side = g.smoothstep(-0.6, 0.9, -key_side * d[..., 0])[..., None]      # the side away from the key
    up = d[..., 1:2]
    front = g.smoothstep(-0.5, 1.0, d[..., 2])[..., None]
    cool = np.array([0.90, 0.94, 1.0]) * (0.10 + 0.42 * side) * (0.5 + 0.5 * front)
    warm = np.array([1.0, 0.80, 0.55]) * 0.40 * g.smoothstep(0.1, -0.9, up)
    return cool * g.smoothstep(-0.7, 0.3, up) + warm


def build(params):
    detail = float(params.get("detail", 1.0))
    pose = dict(POSE)
    for k in ("yaw", "pitch", "head_turn", "head_nod", "wing_raise", "wing_sweep", "wing_twist", "face_down"):
        if k in params:
            pose[k] = float(params[k])
    expr = dict(EXPRESSION)
    for k in EXPRESSION:
        if k in params:
            expr[k] = float(params[k])
    shapes = make_clover(pose=pose, expression=expr, detail=detail)
    a = shapes.anchors

    fov = float(params.get("fov", 26.0))
    target = np.array([float(params.get("tx", 0.25)), float(params.get("ty", 0.25)), float(params.get("tz", 0.0))])
    dist = 15.0
    view = params.get("view", "hero")
    offs = {"hero": (0.0, -0.09, 1.0), "front": (-0.5, 0.0, 0.87), "side": (1.0, 0.0, 0.05), "back": (0.3, 0.2, -1.0),
            "top": (0.0, 1.0, 0.15), "right": (-1.0, 0.0, 0.3)}[view]
    cam_dir = -g.unit(np.array(offs))
    origin = target - cam_dir * dist
    focus = float(np.linalg.norm(a["eye_left"] - origin))
    ks = float(params.get("key_side", 1.0))        # +1: key on the viewer's right
    scene = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": int(params.get("depth", 9)), "rr_depth": 5},
        "sensor": {
            "type": "thinlens", "fov": fov, "fov_axis": "x", "aperture_radius": float(params.get("aperture", 0.05)),
            "focus_distance": focus,
            "to_world": mi.ScalarTransform4f().look_at(origin=origin.tolist(), target=target.tolist(), up=[0, 1, 0]),
            "sampler": {"type": "multijitter"},
            "film": {"type": "hdrfilm", "width": params["width"], "height": params["height"],
                     "rfilter": {"type": "gaussian", "stddev": 0.5}, "component_format": "float32"},
        },
        "backdrop": backdrop(origin, cam_dir, dist + 16.0, fov, params),
        # key: a big round lamp up and to one side; its reflection is the catchlight in both eyes
        "key": kit.disc_light(origin=(ks * 7.5, 6.5, 7.0), target=(0, 0.3, 0.8), radius=3.0,
                              radiance=np.array([1.0, 0.93, 0.82]) * 15.0),
        # fill: a soft dome instead of a lamp, so the eyes mirror a smooth gradient and not a second lamp shape;
        # cooler and brighter on the side away from the key, warm from below
        "dome": kit.envmap(lambda d: studio_dome(d, ks)),
        # rim: behind and above on the side away from the key, several times the key, for fuzz and wing edges
        "rim": kit.softbox(origin=(-ks * 8.0, 12.5, -9.0), target=(0, 0.3, -0.8), size=(5, 5),
                           radiance=np.array([1.0, 0.92, 0.8]) * 110.0),
        "kicker": kit.softbox(origin=(ks * 11.0, 2.0, -8.0), target=(0, 0.3, -1.0), size=(4, 6),
                              radiance=np.array([1.0, 0.86, 0.7]) * 40.0),
    }
    scene.update(shapes)
    for k in str(params.get('drop', '')).split('+'):
        for name in [n for n in scene if k and k in n]:
            del scene[name]
    return scene


def combine(stack):
    return kit.robust_mean(stack)


def tonemap(img):
    return kit.grade(img, glow=0.06, **GRADE)
