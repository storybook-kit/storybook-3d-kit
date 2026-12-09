"""Shot 2: the garden clearing, one 3000 x 1500 spread seen from a bee's eye height.

Left page: the foot of the old apple tree and a low branch in blossom. Right page: Clover beside a big blue
borage star. The top 30 % stays calm (sky, soft foliage), nothing key sits on the fold (x 1380-1620).

    tools/q .venv/bin/python tools/bpy_render.py comparison/blender/scene.py --out <file.png> --width 3000 --height 1500
"""
import math

import bpy
import numpy as np

import clover
import flora
import kit
from kit import Geo, frame, lin3, rot, unit

SEED = 20261207
W, H = 3000.0, 1500.0
CAM = np.array([0.0, 0.0, 34.0])          # a hand's height above the grass tips, in bee units
TILT = math.radians(-2.0)
LENS, SENSOR = 50.0, 36.0
TAN = SENSOR / 2 / LENS
FWD = np.array([0.0, math.cos(TILT), math.sin(TILT)])
UP = np.array([0.0, -math.sin(TILT), math.cos(TILT)])
RIGHT = np.array([1.0, 0.0, 0.0])
FOLD = (1380.0, 1620.0)


def to_world(px, py, depth):
    """The point `depth` in front of the camera that lands on pixel (px, py) of the 3000 x 1500 frame."""
    return (CAM + FWD * depth + RIGHT * ((px - W / 2) / (W / 2) * TAN * depth)
            + UP * ((H / 2 - py) / (W / 2) * TAN * depth))


def to_pixel(p):
    d = np.asarray(p, float) - CAM
    z = d @ FWD
    return np.stack([W / 2 + (d @ RIGHT) / z / TAN * (W / 2), H / 2 - (d @ UP) / z / TAN * (W / 2)], -1)


def on_ground(px, depth):
    p = to_world(px, H / 2, depth)
    return np.array([p[0], p[1], 0.0])


def rng_for(*key):
    return np.random.default_rng([SEED, *key])


def sources(name, builder, count, material, key):
    """Hidden source objects for instancing: `count` seeded variants of one builder."""
    out = []
    for i in range(count):
        ob = builder(rng_for(key, i)).to_object(f"{name}.{i}", material=material)
        out.append(kit.hide_source(ob))
    return out


def strew(name, srcs, points, rng, scale=(0.85, 1.25), tilt=0.12):
    """Instance the variants in `srcs` at ground points with a seeded yaw, lean and size."""
    points = np.asarray(points, float).reshape(-1, 3)
    which = rng.integers(0, len(srcs), len(points))
    eul = np.stack([rng.normal(size=len(points)) * tilt, rng.normal(size=len(points)) * tilt,
                    rng.uniform(0, 2 * math.pi, len(points))], 1)
    scl = rng.uniform(*scale, len(points))
    for i, src in enumerate(srcs):
        m = which == i
        if m.any():
            kit.scatter(f"{name}.{i}", src, points[m], eul[m], scl[m])


def lawn_points(rng, d0, d1, density, margin=1.2):
    """Seeded points on the ground inside the camera's view between two depths."""
    area = TAN * margin * (d1 ** 2 - d0 ** 2)
    n = int(area * density)
    d = np.sqrt(rng.uniform(0, 1, n) * (d1 ** 2 - d0 ** 2) + d0 ** 2)
    x = rng.uniform(-1, 1, n) * (TAN * margin * d + 12.0)
    return np.stack([x, d, np.zeros(n)], 1)


def build(params):
    g = params.get
    scene = bpy.context.scene
    kit.look("Khronos PBR Neutral", exposure=g("exposure", 0.0))

    # ---------------------------------------------------------------- light: warm sun up-left behind the camera, cool sky
    to_sun = unit([-0.74, -0.30, 0.60])
    kit.sky_world(sun_elevation=41.0, sun_rotation=g("sun_rot", 236.0), strength=g("sky", 0.115), aerosol=1.2)
    kit.sun_light("sun", to_sun, g("sun", 3.6), (1.0, 0.90, 0.72), angle_deg=4.0)
    kit.cycles_quality(diffuse=g("diffuse", 2), glossy=g("glossy", 2), transmission=g("transmission", 4),
                       transparent=g("transparent", 12), clamp_indirect=5.0, fast_gi_after=g("fast_gi", None))

    leafy = kit.mat_attr_soft("leafy", rough=0.45, translucent=0.26, vary=0.14, spec=0.35)
    lawn = kit.mat_attr_soft("lawn", rough=0.45, translucent=0.26, vary=0.16, spec=0.35, patch=(0.012, 0.22))
    petal = kit.mat_attr_soft("petal", rough=0.5, translucent=0.22, sheen=0.4, sss=0.3, sss_scale=0.4, spec=0.3)
    bark = flora.mat_bark()

    # ---------------------------------------------------------------- ground and lawn
    Geo(np.array([[-4000, -80, 0], [4000, -80, 0], [4000, 6000, 0], [-4000, 6000, 0]], float),
        [[0, 1, 2, 3]]).to_object("ground", material=flora.mat_ground(), smooth=False)
    tufts = sources("tuft", lambda r: flora.grass_tuft(r, blades=10), 6, lawn, 1)
    tall = sources("tall tuft", lambda r: flora.grass_tuft(r, blades=7, height=(20.0, 31.0), width=1.5, spread=3.0), 3, lawn, 2)
    leaves = sources("clover leaf", lambda r: flora.clover_leaf(r, stalk=r.uniform(7, 13)), 4, leafy, 3)
    r = rng_for(10)
    strew("lawn near", tufts, lawn_points(r, 66, 260, g("grass_near", 0.26)), r)
    strew("lawn mid", tufts, lawn_points(r, 260, 700, g("grass_mid", 0.10)), r, scale=(1.1, 1.7))
    strew("lawn far", tufts, lawn_points(r, 700, 1500, g("grass_far", 0.03)), r, scale=(1.8, 2.8))
    strew("clover leaves", leaves, lawn_points(r, 70, 420, 0.035), r, scale=(0.9, 1.5), tilt=0.2)
    edge = lawn_points(r, 80, 520, 0.006)
    strew("tall grass", tall, edge[np.abs(to_pixel(edge)[:, 0] - 1500) > 380], r, scale=(0.7, 1.0))
    # soft blades right in front of the lens, bottom corners only
    front = np.array([on_ground(px, d) for px, d in ((70, 30), (260, 34), (480, 27), (2760, 33), (2950, 27))])
    strew("front grass", tall, front, r, scale=(1.0, 1.12), tilt=0.05)

    # ---------------------------------------------------------------- white clover heads
    heads = sources("clover head", lambda r: flora.clover_head(r, stalk=r.uniform(15, 20)), 4, petal, 4)
    r = rng_for(11)
    hero_heads = [(430, 104), (1085, 150), (1860, 100), (2190, 132), (2830, 120), (2610, 196), (250, 176), (770, 208)]
    strew("clover heads", heads, [on_ground(px, d) for px, d in hero_heads], r, scale=(0.95, 1.1), tilt=0.06)
    far = lawn_points(r, 230, 900, 0.0011)
    px = to_pixel(far)[:, 0]
    strew("clover heads far", heads, far[(px < FOLD[0] - 60) | (px > FOLD[1] + 60)], r, scale=(0.9, 1.3))

    # ---------------------------------------------------------------- lavender and marigolds
    lav = sources("lavender", lambda r: flora.lavender_clump(r, stems=12, height=(32.0, 42.0)), 3, petal, 5)
    r = rng_for(12)
    lav_at = [(2965, 470), (1250, 620), (2880, 560), (215, 300), (60, 380), (2480, 700), (1690, 860), (1150, 760),
              (2760, 880), (930, 900)]
    strew("lavender", lav, [on_ground(px, d) for px, d in lav_at], r, scale=(0.9, 1.0), tilt=0.03)
    mar = sources("marigold", lambda r: flora.marigold(r, stalk=r.uniform(22, 28)), 3, petal, 6)
    mar_at = [(2230, 330), (2420, 400), (2950, 300), (2120, 470), (2700, 620), (1040, 520), (820, 600), (2560, 480)]
    strew("marigolds", mar, [on_ground(px, d) for px, d in mar_at], r, scale=(1.0, 1.25), tilt=0.05)

    # ---------------------------------------------------------------- the apple tree: trunk, low branch, blossom
    r = rng_for(13)
    tree_at = on_ground(395, 650)
    flora.apple_trunk(r, height=190.0, radius=34.0).to_object("apple trunk", material=bark, matrix=frame(tree_at))
    branch = np.array([tree_at + [14, -8, 58], [-121, 560, 52], [-86, 440, 46], [-57, 330, 41.5], [-40, 250, 38.5],
                       [-29, 200, 35.5], [-21, 173, 33.6]])
    branch[1:-1] += r.normal(size=(len(branch) - 2, 3)) * [3.0, 0.0, 1.6]
    limbs = [flora.limb(branch, 9.0, 0.9)]
    spurs = [(branch[-1], (0.2, -1, -0.1), 5, 3, 31), (np.array([-50.0, 236, 28.5]), (0.3, -1, 0.1), 5, 3, 32),
             (np.array([-71.0, 352, 35.5]), (0.2, -1, 0.0), 4, 2, 33), (np.array([-33.0, 214, 33.0]), (0.5, -1, 0.3), 3, 2, 34),
             (np.array([-104.0, 470, 38.0]), (0.3, -1, 0.0), 4, 2, 35)]
    limbs.append(flora.limb([branch[4] + [0, 0, -1], [-45, 246, 33], spurs[1][0]], 1.5, 0.5, 6))
    limbs.append(flora.limb([branch[3], [-64, 343, 38.5], spurs[2][0]], 1.6, 0.5, 6))
    limbs.append(flora.limb([branch[5], [-31, 207, 35], spurs[3][0]], 1.0, 0.45, 6))
    limbs.append(flora.limb([branch[2], [-96, 458, 42], spurs[4][0]], 2.0, 0.6, 6))
    Geo.merge(limbs).to_object("apple branch", material=bark)
    Geo.merge([flora.blossom_cluster(rng_for(key), blossoms=nb, buds=nd, toward=tw).transformed(frame(at))
               for at, tw, nb, nd, key in spurs]).to_object("apple blossom", material=petal)
    # ---------------------------------------------------------------- far hedge
    r = rng_for(15)
    hedge = []
    for k in range(64):                                                             # a low hedge of mixed shrubs
        d = r.uniform(1100, 1500)
        px = -250 + 3500 * (k + r.uniform(0.0, 1.0)) / 64
        tone = (("#234a22", "#5f913c"), ("#2c5a2c", "#7da548"), ("#2a5536", "#5c9458"), ("#3a6426", "#93b04e"))[k % 4]
        hedge.append(flora.bush(r, r.uniform(28, 46), tone=tone).transformed(frame(on_ground(px, d) + [0, 0, r.uniform(0, 14)])))
    for k in range(22):                                                             # round trees far behind, hazier
        d = r.uniform(2600, 3400)
        px = -200 + 3400 * (k + r.uniform(0.0, 1.0)) / 22
        hedge.append(flora.bush(r, r.uniform(70, 105), tone=("#56806a", "#9dbb8e")).transformed(
            frame(on_ground(px, d) + [0, 0, r.uniform(0, 20)])))
    Geo.merge(hedge).to_object("hedge", material=kit.mat_attr_soft("hedge", rough=0.9, spec=0.0))

    # ---------------------------------------------------------------- the hero borage and Clover
    bee_at = to_world(g("bee_px", 1925.0), g("bee_py", 800.0), 62.0)
    flower_at = to_world(g("flower_px", 2470.0), g("flower_py", 780.0), 60.0)
    hero_objs = build_borage(flower_at, unit([-0.52, -0.80, 0.30]), leafy, petal)

    root = clover.make_clover(
        scene.collection, location=bee_at,
        pose=dict(yaw=g("yaw", 64.0), pitch=g("pitch", 10.0), head_turn=g("head_turn", -20.0), head_nod=-4.0,
                  head_tilt=g("head_tilt", 5.0), wing_raise=g("wing_raise", 62.0), wing_sweep=g("wing_sweep", 24.0),
                  wing_twist=g("wing_twist", -14.0), leg_tuck=0.4, antenna_perk=8.0),
        expression=dict(eye_open=1.0, smile=0.65, mouth_open=0.6, brow_tilt=5.0),
        pollen=g("pollen", 0.9), pollen_size=1.5, fuzz_density=g("fuzz_density", 5000.0), fuzz_width=1.25)
    bee_objs = [o for o in bpy.data.objects if o.name == root.name or o.name.startswith(root.name + ".")]

    cam = kit.camera("camera", tuple(CAM), tuple(CAM + FWD * 100.0), lens=LENS, sensor=SENSOR, clip=(1.0, 20000.0))
    if g("closeup", 0):                                                             # test aid: look at the leads through a long lens
        cam.data.lens = LENS * g("closeup", 0)
        kit.aim(cam, tuple((bee_at + flower_at) / 2 if g("closeup_on", "both") == "both" else bee_at))
    bpy.context.view_layer.update()
    near_eye = min(clover.eye_objects(root), key=lambda o: (o.matrix_world.translation - cam.location).length)
    kit.depth_of_field(cam, near_eye, g("lens_radius", 0.18))

    # rim from behind for the two leads only, and an eye light by the lens
    leads = kit.receivers_collection("leads", bee_objs + hero_objs)
    mid = (bee_at + flower_at) / 2
    kit.area_light("rim", tuple(mid + [9.0, 30.0, 20.0]), tuple(mid), 14.0, g("rim", 17000.0), (1.0, 0.95, 0.85),
                   receivers=leads)
    eye = np.array(near_eye.matrix_world.translation)
    to_cam = unit(CAM - eye)
    kit.area_light("eye light", tuple(eye + (to_cam * 0.72 + np.array([-0.38, 0.0, 0.58])) * 9.0), tuple(eye), 2.6,
                   g("eye_light", 2600.0), (1.0, 0.98, 0.95), receivers=clover.eyes_collection(root))


def build_borage(flower_at, facing, leafy, petal):
    """The hero flower: an open borage star facing `facing`, on a bristly arching stem with two nodding buds and
    a leaf, rising from the ground below. Returns the objects (for light linking)."""
    r = rng_for(20)
    B = kit.basis_from(facing, x_hint=(1, 0, 0))
    M = frame(flower_at, B)
    flower, sepals = flora.borage_flower(r, size=3.15)
    base = np.array([flower_at[0] + 3.6, flower_at[1] + 3.0, 0.0])
    back = flower_at - facing * 0.5
    # the arch tops out below the calm top band of the spread (z 36 at this depth is y 470)
    stem = kit.polyline(np.array([base, base + [-0.8, 0.2, 9.0], base + [-0.6, 0.3, 19.0], base + [0.6, 0.4, 27.0],
                                  base + [1.2, 0.2, 32.5], base + [0.4, -0.2, 35.2], base + [-1.4, -0.6, 34.2]]), 48)
    node = stem[39]
    ped = kit.polyline(np.array([node, node + [-1.6, -0.6, 0.4], back - facing * 1.6 + [0, 0, 0.9], back]), 16)
    hairy = [flora.paint(kit.tube(stem, np.linspace(0.62, 0.3, len(stem)), 8), lin3("#6f9148")),
             flora.paint(kit.tube(ped, 0.2, 6), lin3("#7c8a4c")), sepals.transformed(M)]
    smooth = [flower.transformed(M)]
    for k, (off, drop) in enumerate((([-2.4, -1.0, -0.4], 3.4), ([1.5, -1.0, 0.3], 2.6), ([-1.6, 1.2, 0.9], 2.2))):
        top = stem[-1 - 3 * k]
        tip = top + np.array(off) + [0, 0, -drop * 0.2]
        hang = kit.polyline(np.array([top, top + np.array(off) * 0.6 + [0, 0, 0.2], tip]), 10)
        hairy.append(flora.paint(kit.tube(hang, 0.15, 5), lin3("#7c8a4c")))
        bud, sep = flora.borage_bud(r, 0.95 - 0.12 * k)
        Mb = frame(tip, kit.basis_from(unit([off[0] * 0.25, off[1] * 0.25, 1.0])))
        smooth.append(bud.transformed(Mb))
        hairy.append(sep.transformed(Mb))
    for k, (i, az, ln) in enumerate(((6, 150.0, 9.5), (13, 10.0, 8.5), (22, 215.0, 6.5), (30, 330.0, 4.5))):
        lf = flora.sheet(ln, ln * 0.42, flora.leaf_shape, 12, 7, fold=0.3, arch=-0.3)
        u, v = lf.attrs["uvw"][:, 0], lf.attrs["uvw"][:, 1]
        col = flora.blend(flora.blend("#4f7f36", "#6f9a44", u), "#9dbb6a", np.exp(-((v - 0.5) / 0.06) ** 2) * 0.5)
        a = math.radians(az)
        d = unit([math.cos(a), math.sin(a), 0.85])
        hairy.append(flora.place(flora.paint(Geo(lf.verts[:, [0, 2, 1]] * [1, -1, 1], lf.quads), col), stem[i], z=d,
                                 x_hint=(-math.sin(a), math.cos(a), 0)))
    hairy = Geo.merge(hairy)
    objs = [Geo.merge(smooth).to_object("borage flower", material=petal),
            hairy.to_object("borage stem", material=leafy)]
    # the white bristles borage is known for: they catch the rim light
    n = int(hairy.area() * 22.0)
    pts, nrm, _ = kit.sample_surface(hairy, n, r)
    white = np.tile(np.array([0.82, 0.86, 0.74, 1.0]), (n, 1))
    objs.append(kit.hair_object("borage bristles", pts, nrm, r.uniform(0.3, 0.6, n), r, material=kit.mat_fuzz("bristle", rough=0.3),
                                points=3, root_radius=0.013, tip_radius=0.004, jitter=0.35,
                                curve_attrs={"root_col": white, "tip_col": np.ones((n, 4))}))
    return objs
