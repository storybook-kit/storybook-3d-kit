"""The hive in the old apple tree, cut away: a wide spread of the hollow at dawn.

    tools/q .venv/bin/storybook3d render examples/hive_cutaway.py --out <file.png>

At the far left a sliver of dawn sky and bark, the cut wall of the trunk, and the round entrance with the first
light coming in; then the hollow opens out across both pages, hung with comb sheets that step back into warm dim
amber. The top 30 % is the calm dark wood above the hollow (the words go there) and the nearest sheet's free edge
keeps to the right of the fold. A few bees stand on the comb for scale. --set name=value overrides any number.
"""
import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d.cast import bee
from storybook3d.sets import hive

SIZE = (3200, 1600)
SAMPLES = 32
ADAPTIVE_THRESHOLD = 0.02
WORDS = "top"
SPREAD = True
_key = {}


def build(params):
    g = params.get
    scene = bpy.context.scene.collection
    kit.look("Khronos PBR Neutral", exposure=g("exposure", 0.0))
    kit.cycles_quality(diffuse=3, glossy=4, transmission=8, transparent=16, clamp_indirect=4.0)

    # sheets nearest first: the first keeps to the right page; the others reach the left wall and hang lower, so
    # each shows below and beside the one in front
    hv = hive.hollow("hive", scene, half=(95.0, 58.0), height=120.0, wall=18.0, cut=g("cut", -22.0), seed=g("seed", 1),
                     first=0.0, comb_angle=g("comb_angle", -7.0), entrance_angle=g("entrance_angle", 8.0),
                     entrance_height=0.74, entrance_turn=g("entrance_turn", 36.0), depth=g("depth", hive.DEPTH),
                     sheets=[dict(span=(4.0, 110.0), length=44.0), dict(span=(-110.0, 110.0), length=58.0),
                             dict(span=(-110.0, 110.0), length=72.0), dict(span=(-110.0, 110.0), length=90.0)],
                     burls=[(2.0, 0.66, 19.0), (5.0, 0.36, 16.0), (150.0, 0.5, 18.0)],
                     far_from=int(g("far_from", 2)), mesh=g("mesh", 1.5))

    cam = kit.camera("camera", (g("cam_x", 26.0), g("cam_y", -233.0), g("cam_z", 103.0)),
                     (g("aim_x", -13.0), -22.0, g("aim_z", 106.0)), lens=g("lens", 40.0))

    # three bees for scale: one on the near sheet (right page), two on the second sheet (left page)
    poses = dict(leg_tuck=0.1, wing_raise=10.0, wing_sweep=68.0, wing_twist=-4.0, pitch=0.0, head_nod=10.0)
    spots = [("bee.a", 21, 0, (46.0, -22.0, 70.0)), ("bee.b", 22, 1, (-40.0, -30.0, -60.0)), ("bee.c", 23, 1, (-66.0, -40.0, 100.0))]
    for name, seed, k, (x, z, heading) in spots[:int(g("bees", 3))]:
        root = bee.make_clover(scene, pose=poses, seed=seed, name=name, cell=0.04, fuzz_density=g("fuzz", 1800.0),
                               fuzz_width=1.6)
        root.matrix_world = kit.to_matrix(hv.sheets[k].frame(x, z, -1, heading, lift=g("lift", 1.7)))
        _key[name] = root

    blockers = kit.receivers_collection("hive.blockers", [s.comb for s in hv.sheets] + [o for r in _key.values()
                                                                                          for o in r.children_recursive])
    # the hive glow comes from the viewer's upper right and close, so the near sheet is brightest, throws its
    # shadow on the next, and the far sheets sink into the dim; the dawn comes in from the left
    hive.hive_light(g("light", "dawn"), target=(30.0, -4.0, 96.0), normal=(0, -1, 0), reach=g("reach", 100.0),
                    entrance=hv.entrance, level=g("level", 1.0), blockers=blockers, side=g("side", 0.25))


def key_objects():
    return dict(_key)
