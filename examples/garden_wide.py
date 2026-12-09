"""The garden, wide: a 3200 x 1600 spread from a child's eye height on a spring morning.

    tools/q .venv/bin/storybook3d render examples/garden_wide.py --out <file.png> [--scale 0.25 --samples 16]

The old apple tree stands on the left page with its entrance turned to the camera; the clover patch and the
lavender-and-borage bed lie in front; the bean row and the birdbath sit in the middle distance; the house is glimpsed
at the far right. The top 30 % is calm sky for the words, and nothing key sits in the fold strip (x 1472-1728).
Every number can be overridden for a test with --set name=value (season=autumn, time=sunset, sun_azimuth=...).
"""
import dataclasses

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import light
from storybook3d.sets import garden

SIZE = (3200, 1600)
SAMPLES = 48
WORDS = "top"
SPREAD = True
_g = None


def build(params):
    g = params.get
    global _g
    eye = np.array([g("cam_x", 0.0), g("cam_y", -2500.0), g("eye", 500.0)])          # a five-year-old's eyes: 1 m
    target = eye + np.array([g("pan", 0.0), 1000.0, 0.0])
    lens, shift = g("lens", 27.0), g("shift", 0.10)
    rig = light.outdoor(g("time", "late_morning"), sun_azimuth=g("sun_azimuth", 82.0), sun_elevation=g("sun_elevation", 30.0),
                        cloud_band=(g("cloud_lo", 1.5), g("cloud_hi", 10.5)), cloud_seed=g("cloud_seed", 2),
                        exposure=g("exposure", 0.0), clouds=g("clouds", 0.6), cloud_scale=g("cloud_scale", 0.8))
    kit.cycles_quality(diffuse=3, glossy=2, transmission=4, transparent=12, clamp_indirect=5.0)
    view = garden.View(eye, target, lens=lens, aspect=params["width"] / params["height"], shift_y=shift)
    # test aids: --set without=lawn+clover leaves parts out (to see what each costs); --set canopy=0.5 thins the crown
    without = set(str(g("without", "")).split("+")) - {""}
    # the entrance is turned a little toward the morning sun, still three quarters on to the camera
    layout = dataclasses.replace(garden.Layout(), tree_faces=(g("faces_x", 2600.0), g("faces_y", -1500.0)))
    _g = garden.make_garden(season=g("season", "spring"), seed=g("seed", 1), view=view, density=g("density", 1.0), layout=layout,
                            include=set(garden.PARTS) - without,
                            lod_distances=(g("lod_near", 2200.0), g("lod_far", 5000.0)),
                            tree=dict(detail=g("tree_detail", "far"), canopy=g("canopy", 1.0),
                                      # the hollow is a little larger than life so the entrance reads from across the lawn
                                      hollow=(g("hollow", 36.0), g("hollow", 36.0) * 1.28), entrance_radius=g("entrance_radius", 13.0)))
    if _g.tree:                                                                     # the trunk sits in its crown's shade: lift it
        light.lift(_g.tree.wood, kit.unit(eye - _g.regions["tree"].base + np.array([2500.0, 0.0, 2500.0])), g("lift", 1.3))
    cam = kit.camera("camera", tuple(eye), tuple(target), lens=lens, clip=(20.0, 200000.0))
    cam.data.shift_y = shift
    kit.depth_of_field(cam, float(g("focus", 5200.0)), g("lens_radius", 1.2))
    if g("report_memory", 0):                                                       # test aid: the peak so far, before Cycles starts
        import resource
        print(f"memory: peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.0f} MB after build, "
              f"{_g.instances} instances", flush=True)


def key_objects():
    keys = {}
    if _g.tree:
        keys["trunk"] = _g.tree.trunk
    if "garden.birdbath" in bpy.data.objects:
        keys["birdbath"] = bpy.data.objects["garden.birdbath"]
    return keys
