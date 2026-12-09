"""One comb face, every cell state: a bee's-eye three-quarter view across a hanging sheet, with bees for scale.

    tools/q .venv/bin/storybook3d render examples/hive_comb.py --out <file.png>

From the ceiling down: capped honey (pale flat lids), open honey (thick, deep amber), thin nectar, a band of pollen
in many colours, then the brood nest: eggs, curled larvae, tan domed brood caps; empty polished cells; and at the
lower edge the pale new cells still being built. Every number can be overridden with --set name=value.
"""
import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d.cast import bee
from storybook3d.sets import hive

SIZE = (2400, 1600)
SAMPLES = 48
WORDS = None
SPREAD = False
W, H = 100.0, 84.0
_bees = {}


def states():
    """Readable regions with ragged natural borders: bands from the ceiling down, then the brood nest."""
    e = hive.ellipse
    return hive.state_map([
        (hive.band(-1e6, 1e6), "empty", 0.0),
        (hive.band(-12.0, 1e6), "capped_honey", 1.2),
        (hive.band(-21.0, -12.0), {"honey": 0.94, "capped_honey": 0.06}, 1.2),
        (hive.band(-29.5, -21.0), {"nectar": 0.92, "empty": 0.08}, 1.2),
        (hive.band(-36.0, -29.5), {"pollen": 0.95, "empty": 0.05}, 1.2),
        (e(-27.0, -50.0, 15.0, 10.0), {"egg": 0.93, "empty": 0.07}, 1.0),
        (e(-27.0, -50.0, 9.5, 6.2), {"larva": 0.95, "egg": 0.05}, 0.8),
        (e(9.0, -52.0, 13.0, 10.0), {"capped_brood": 0.93, "larva": 0.07}, 1.0),
        (hive.box(27.0, 1e6, -1e6, -40.0), "construction", 2.0),
    ], seed=5)


def build(params):
    g = params.get
    scene = bpy.context.scene.collection
    kit.look("Khronos PBR Neutral", exposure=g("exposure", 0.0))
    kit.cycles_quality(diffuse=3, glossy=4, transmission=8, transparent=16, clamp_indirect=4.0)

    sheet = hive.comb_sheet("comb", scene, width=W, height=H, states=states(), seed=g("seed", 3),
                            depth=g("depth", 4.6), wall=g("wall", 0.3), age=g("age", 0.72))
    # the next sheet hangs one bee space behind, for depth
    hive.comb_sheet("comb.behind", scene, width=W + 70.0, height=H + 16.0, seed=9, far=True, depth=g("depth", 4.6),
                    matrix=kit.frame((14.0, hive.SPACING, 0.0)))
    hive.ceiling("ceiling", scene, size=(W + 160.0, 110.0), seed=2)

    # camera: in front of the eggs and larvae and above them, so it looks straight down those upward-sloping cells,
    # and turned to look across the face
    eye = np.array([g("cam_x", -50.0), g("cam_y", -100.0), g("cam_z", -28.0)])
    target = np.array([g("aim_x", 0.0), 0.0, g("aim_z", -37.0)])
    cam = kit.camera("camera", tuple(eye), tuple(target), lens=g("lens", 35.0))

    poses = dict(leg_tuck=0.1, wing_raise=10.0, wing_sweep=68.0, wing_twist=-4.0, pitch=0.0)
    spots = [("bee.a", 11, (-4.0, -25.0, 62.0)), ("bee.b", 12, (24.0, -47.0, -40.0)), ("bee.c", 13, (30.0, -9.0, 150.0))]
    for name, seed, (x, z, heading) in spots[:int(g("bees", 3))]:
        root = bee.make_clover(scene, pose=dict(poses, head_nod=12.0), seed=seed, name=name, cell=0.035,
                               fuzz_density=g("fuzz", 3000.0))
        root.matrix_world = kit.to_matrix(sheet.frame(x, z, -1, heading, lift=g("lift", 1.7)))
        _bees[name] = root
    kit.depth_of_field(cam, float(np.linalg.norm(sheet.point(-8.0, -40.0) - eye)), g("lens_radius", 0.25))

    hive.hive_light(g("light", "glow"), target=tuple(sheet.point(0.0, -38.0)), normal=(0, -1, 0), reach=g("reach", 70.0),
                    level=g("level", 1.0))


def key_objects():
    return dict(_bees)
