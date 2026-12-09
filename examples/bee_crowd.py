"""A hive-sized crowd on a flat stand-in comb face, to measure memory and time: by default 3,000 instanced house bees
asked for (about 2,900 fit), two rows of fanners, the Queen with her ring of eight attendants, and Clover and
Auntie Marigold (heroes, full detail) flying close to the camera.

    tools/q .venv/bin/storybook3d render examples/bee_crowd.py --out <file.png>

--set count=6000 changes the crowd. --set look=queen moves the camera in on the Queen's court, where the crowd bees
are at mid distance. --set queen_lod=0 --set court_lod=1 builds the court at more detail than the view needs (the
worst case for memory). --set scene=sky renders the other kind of crowd instead: a sunset sky of foragers streaming
home to an entrance (--set count=600).
"""
import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d.cast import bee, swarm

SIZE = (3200, 1600)
SAMPLES = 48
WORDS = "top"
SPREAD = True
_keys = {}


def slab(patch, color="#7d4c1c", name="stand-in comb"):
    """The stand-in surface: a flat wax-coloured board under the crowd."""
    w, h = patch.size
    geo = kit.grid(2, 2, lambda u, v: patch.point(np.stack([u * (w + 80) - 40, v * (h + 80) - 40], -1)))
    m, N = kit.material(name)
    p = N.principled(**{"Base Color": kit.lin(color), "Roughness": 0.55, "Sheen Weight": 0.3})
    N.set(p, "Normal", N.bump(N.noise(0.9, 3.0), 0.35, 0.3))
    N.output(p)
    return geo.to_object(name, bpy.context.scene.collection, None, m, smooth=False)


def build_hive(g):
    count = int(g("count", 3000))
    scene = bpy.context.scene.collection
    patch = swarm.Patch((-190.0, 0.0, -96.0), (1, 0, 0), (0, 0, 1), (380.0, 192.0))     # upright, facing the camera (-Y)
    slab(patch)
    kit.look("Khronos PBR Neutral", exposure=g("exposure", 0.0))
    kit.cycles_quality(diffuse=3, glossy=4, transmission=8, transparent=32, clamp_indirect=6.0)
    kit.studio_world("#7a4a1c", "#3a2210", light=g("world", 0.5), light_color="#c98a3a")

    queen_uv = np.array([258.0, 80.0])
    close = g("look", "all") == "queen"
    queen = bee.make_bee(scene, "queen", bee.pose("stand", yaw=g("queen_yaw", 110.0), head_turn=-14.0, abdomen_curl=-4.0),   # "lay" needs a cell under her
                         dict(eye_open=0.8, smile=0.7), location=patch.point(queen_uv), normal=patch.normal,
                         name="Queen", lod=int(g("queen_lod", 0 if close else 1)))
    court, _ = swarm.attendants(queen, n=int(g("attendants", 8)), seed=2, collection=scene,
                                lod=int(g("court_lod", 1 if close else 2)))
    fan_box = (82.0, 32.0, 132.0, 56.0)
    swarm.fanning_rows(scene, patch, rows=2, per_row=9, seed=5, heading=(0.0, 1.0), start=(88.0, 50.0))
    swarm.comb_crowd(scene, patch, count, seed=int(g("seed", 4)), spacing=g("spacing", 3.8),
                     keep_out=[(queen_uv[0] - 3.0, queen_uv[1] + 1.0, 15.0), fan_box],
                     toward=tuple(queen_uv), toward_radius=34.0)

    dist = g("cam_dist", 520.0)
    if close:                                                                       # a closer look at the court and the crowd
        q = patch.point(queen_uv)
        dist = g("cam_dist", 130.0)
        cam = kit.camera("camera", (q[0] - 20.0, -dist, q[2] + 2.0), (q[0] - 20.0, 0.0, q[2] - 4.0), lens=50.0, clip=(1.0, 5000.0))
    else:
        cam = kit.camera("camera", (0.0, -dist, 4.0), (0.0, 0.0, 0.0), lens=50.0, clip=(1.0, 5000.0))
    clover = bee.make_bee(scene, "clover", dict(yaw=-38.0, pitch=10.0, head_turn=20.0, wing_raise=58.0, wing_sweep=22.0,
                                               wing_twist=-40.0, leg_tuck=0.5, abdomen_curl=10.0), "wonder",
                          location=(-12.5, -dist + 52.0, 0.2), name="Clover", fuzz_density=g("fuzz_density", 5000.0))
    marigold = bee.make_bee(scene, "marigold", dict(yaw=40.0, pitch=12.0, head_turn=-18.0, wing_raise=52.0,
                                                   wing_sweep=26.0, wing_twist=-30.0, leg_tuck=0.4), "warm_smile",
                            location=(11.0, -dist + 78.0, -2.6), name="Marigold", fuzz_density=g("fuzz_density", 5000.0))
    _keys.update(Clover=clover, Marigold=marigold, Queen=queen)

    k = g("key", 1.0)
    kit.area_light("key", (-220.0, -330.0, 260.0), (0, 0, 0), 240.0, k * 5.5e6, (1.0, 0.90, 0.74))
    kit.area_light("glow", (260.0, -200.0, -120.0), (60, 0, 0), 300.0, k * 1.2e6, (1.0, 0.62, 0.30), glossy=False)
    heroes = kit.receivers_collection("heroes", [o for r in (clover, marigold) for o in [r] + list(r.children_recursive)])
    kit.area_light("hero rim", (30.0, -dist + 110.0, 22.0), tuple(clover.location), 18.0, k * 3.0e5, (1.0, 0.9, 0.75),
                   receivers=heroes)
    eyes = kit.receivers_collection("all.eyes", [o for r in (clover, marigold, queen) for o in bee.eye_objects(r)])
    kit.area_light("eye light", (9.0, -dist, 8.0), tuple(clover.location), 5.0, k * g("eye_light", 7.0e3), (1, 0.98, 0.95),
                   receivers=eyes)
    kit.depth_of_field(cam, float(dist) if close else 60.0, g("lens_radius", 0.02))


def build_sky(g):
    count = int(g("count", 600))
    scene = bpy.context.scene.collection
    kit.look("Khronos PBR Neutral", exposure=g("exposure", 0.0))
    kit.cycles_quality(diffuse=3, glossy=4, transmission=8, transparent=32, clamp_indirect=6.0)
    kit.sky_world(sun_elevation=5.0, sun_rotation=-70.0, strength=g("sky", 0.35), aerosol=2.5, ozone=3.0)
    entrance = np.array([-150.0, 0.0, -10.0])
    swarm.sky_stream(scene, entrance, count, seed=int(g("seed", 3)), direction=(0.8, 0.55, 0.3), length=g("length", 700.0),
                     spread=g("spread", 0.3))
    kit.camera("camera", (20.0, -300.0, -30.0), (40.0, 0.0, 70.0), lens=50.0, clip=(1.0, 5000.0))
    kit.sun_light("sun", (0.9, 0.35, 0.12), g("sun", 4.0), (1.0, 0.62, 0.34), angle_deg=4.0)


def build(params):
    g = params.get
    (build_sky if g("scene", "hive") == "sky" else build_hive)(g)


def key_objects():
    return dict(_keys)
