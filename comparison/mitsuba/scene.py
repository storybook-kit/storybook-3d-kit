"""Picture 2: the garden clearing, one 3000 x 1500 spread.

    tools/q .venv/bin/python tools/mitsuba_render.py comparison/mitsuba/scene.py --out <png> --width 3000 --height 1500 --spp 36 --passes 4

Left page: the foot of the old apple tree with blossom on a low branch. Right page: Clover beside a blue borage
star. Low camera, thin-lens depth of field focused on her near eye, a procedural sun and sky.
--set detail=0.3 thins grass and fuzz for quick tests; --set layout=1 prints where the key things land.
"""
import numpy as np
import mitsuba as mi

import geometry as g
import garden
import kit
from clover import make_clover

GRADE = dict(exposure=1.0, white=4.5, saturation=1.12)
W0, H0 = 3000, 1500

CLOVER_AT = np.array([14.6, 15.2, 0.0])
CLOVER_POSE = {"yaw": -52.0, "pitch": 12.0, "head_turn": 10.0, "head_nod": 4.0, "head_tilt": 5.0,
               "leg_tuck": (0.85, 0.7, 0.5, 0.45, 0.35, 0.3), "wing_raise": 58.0, "wing_sweep": 24.0,
               "wing_twist": 50.0, "antenna_lift": 8.0, "curl_face": (0.8, 0.1, 0.6)}
CLOVER_FACE = {"eye_open": 0.98, "lid_tilt": 0.0, "lower_lid": 0.05, "smile": 0.8, "mouth_open": 0.5, "blush": 0.7}
FLOWER_AT = np.array([6.6, 13.6, -0.8])
TREE_AT = np.array([-21.8, 0.0, -10.0])
SUN = g.unit(np.array([-0.55, 0.60, 0.58]))         # toward the sun: upper left, a little behind the camera
RIM_FROM = np.array([6.0, 15.0, -21.0])            # the rim light, relative to Clover: behind, above, to the right


def material_dicts(color):
    """The garden's materials over a colour source: vertex colours for placed meshes, a baked texture for
    instanced ones."""
    return {
        "leaf": kit.thin(color, trans=0.5, roughness=0.5, sheen=0.3),
        "petal": kit.thin(color, trans=0.5, roughness=0.6, sheen=0.5),
        "solid": kit.skin(color, roughness=0.6, sheen=0.4, flatness=0.3, specular=0.3),
        "gloss": kit.glossy(color, roughness=0.35, specular=0.5, clearcoat=0.3),
        "bark": {"type": "principled", "base_color": color, "roughness": 0.9, "specular": 0.15, "sheen": 0.3},
        "ground": {"type": "diffuse", "reflectance": color},
        "foliage": kit.thin(color, trans=0.9, roughness=0.8, sheen=0.6),      # crowns glow through, like leaf masses
        "mote": {"type": "diffuse", "reflectance": kit.rgb([0.95, 0.9, 0.7])},
    }


def materials():
    return {k: mi.load_dict(v) for k, v in material_dicts(kit.vcol()).items()}


class Builder:
    """Collects merged meshes per material, and shape groups with their instances."""

    def __init__(self, mats):
        self.mats, self.merged, self.scene, self.n = mats, {}, {}, 0

    def place(self, parts, M=None):
        for k, geo in parts.items():
            if not k.startswith("_"):
                self.merged.setdefault(k, []).append(geo if M is None else geo.xf(M))

    def group(self, gid, parts):
        grp = {"type": "shapegroup"}
        for k, geo in parts.items():
            if not k.startswith("_"):
                soup, tex = g.bake_colors(geo)          # vertex colours do not survive instancing; see bake_colors
                grp[f"{gid}_{k}"] = g.to_mesh(f"{gid}_{k}", soup, material_dicts(kit.bitmap(tex))[k])
        self.scene[gid] = grp

    def instance(self, gid, M):
        self.n += 1
        self.scene[f"inst{self.n:05d}"] = {"type": "instance", "shapegroup": {"type": "ref", "id": gid},
                                           "to_world": g.to_transform(M)}

    def finish(self):
        for k, geos in self.merged.items():
            self.scene[f"merged_{k}"] = g.to_mesh(f"merged_{k}", g.merge(geos), self.mats[k])
        return self.scene


def sunsky(sun_dir, sun_scale=3.0, sky_scale=5.0, aperture=5.0, turbidity=4.0):
    """Mitsuba's own sun-and-sky emitter, stood upright (its zenith is +z; sun_direction is given in world space).
    Kept for comparison (--set sky=sunsky): it samples its sun so rarely that sunlit surfaces stay speckled."""
    return {"type": "sunsky", "sun_direction": [float(v) for v in sun_dir], "turbidity": turbidity,
            "sun_scale": sun_scale, "sky_scale": sky_scale, "sun_aperture": aperture,
            "to_world": mi.ScalarTransform4f().rotate([1, 0, 0], -90)}


SUN_RADIUS = 2.6                                     # degrees: wider than the real sun (0.27), for soft shadow edges
SUN_IRRADIANCE = np.array([1.0, 0.90, 0.74]) * 3.0   # on a surface facing the sun; a sunlit white is then about 1


def sky_light(d, sun=1.0, sky=1.0):
    """The whole daylight as one function of direction: a blue gradient, a warm haze round the sun, the sun's disc,
    and a dim green bounce from below. As one environment map it is sampled in proportion to its brightness, so
    most light samples go to the sun, where the light is."""
    up = d[..., 1:2]
    c = np.clip(d @ SUN, -1, 1)[..., None]
    ang = np.degrees(np.arccos(c))
    # the band near the horizon is what the camera sees: a clear light blue. Overhead it is deeper and dimmer, so
    # the fill on upward faces stays near a third of the sun, and cool.
    horizon, zenith = np.array([0.50, 0.78, 1.30]), np.array([0.13, 0.22, 0.46])
    t = g.smoothstep(0.03, 0.55, up)
    blue = horizon * (1 - t) + zenith * t
    haze = np.array([1.0, 0.85, 0.6]) * (0.3 * np.exp(-ang / 18.0))
    ground = np.array([0.10, 0.14, 0.06])
    below = g.smoothstep(0.02, -0.08, up)
    out = ((blue + haze) * (1 - below) + ground * below) * sky
    disc = 2 * np.pi * (1 - np.cos(np.radians(SUN_RADIUS)))
    return out + (SUN_IRRADIANCE / disc) * sun * g.smoothstep(SUN_RADIUS + 0.15, SUN_RADIUS - 0.15, ang)


def build(params):
    detail = float(params.get("detail", 1.0))
    width, height = params["width"], params["height"]
    cam = kit.Camera(origin=(0.0, 12.0, 52.0), target=(0.0, 15.6, 0.0), fov_x=42.0, width=width, height=height)
    look = params.get("look")          # a detail check: the same lens, turned to one subject, at the full picture's scale
    if look:
        at = {"clover": CLOVER_AT, "flower": FLOWER_AT, "tree": TREE_AT + (9.0, 13.0, 4.0)}[look]
        fov = 2 * np.degrees(np.arctan(np.tan(np.radians(21.0)) * width / W0))
        cam = kit.Camera(origin=(0.0, 12.0, 52.0), target=at, fov_x=fov, width=width, height=height)
    canvas = kit.Camera(origin=(0.0, 12.0, 52.0), target=(0.0, 15.6, 0.0), fov_x=42.0, width=W0, height=H0)
    mats = materials()
    b = Builder(mats)
    gh = garden.ground_height()
    report = {}

    # --- Clover ---------------------------------------------------------------------------------------------------
    clover = make_clover(pose=CLOVER_POSE, expression=CLOVER_FACE, pollen=1.0, pellets=True, xform=g.T(CLOVER_AT),
                         detail=float(params.get("fuzz", 0.55)) * min(1.0, detail * 2),
                         sparkle={"light": SUN + np.array([0.25, 0.1, 0.0]), "camera": cam.o, "size": 0.075})
    eye = clover.anchors["eye_left"]
    report["clover"] = canvas.box(np.array([CLOVER_AT + d for d in ([-3.2, -2.6, 0], [3.4, 3.6, 0], [0, 0, 3], [0, 0, -3])]))

    # --- the hero flower ------------------------------------------------------------------------------------------
    rng = np.random.default_rng(101)
    fy = float(gh(FLOWER_AT[0], FLOWER_AT[2]))
    to_bee = g.unit(clover.anchors["head"] - FLOWER_AT)
    face = g.unit(to_bee * 0.55 + np.array([0.0, 0.12, 0.8]))
    hero = garden.borage(rng, stem_height=FLOWER_AT[1] - fy, face=face)
    Mf = g.T(FLOWER_AT[0], fy, FLOWER_AT[2])
    b.place(hero, Mf)
    P, N, _ = g.scatter(hero["_bristle_on"], int(5000 * min(1, detail * 2)), rng)
    bristles = g.strands(P, N, 0.3, rng, comb=(0, -1, 0), comb_amount=0.25, jitter=0.35, curl=0.15, r_root=0.014,
                         r_tip=0.004, root_color=kit.lin("#9fbf86"), tip_color=kit.lin("#f4f8ea"))
    b.scene["hero_bristles"] = g.to_mesh("hero_bristles", bristles.xf(Mf), kit.fuzz(kit.vcol(), roughness=0.6))
    report["flower"] = canvas.box(hero["petal"].xf(Mf).V)

    # --- the apple tree -------------------------------------------------------------------------------------------
    rng = np.random.default_rng(202)
    tree, tips = garden.apple_tree(rng, branch_to=(16.5, -1.0, 7.0), branch_y=14.5)
    Mt = g.T(TREE_AT)
    b.place(tree, Mt)
    blossom_pts = []
    for k, (p, d) in enumerate(tips):
        cl = garden.blossom_cluster(np.random.default_rng([203, k]), flowers=int(rng.integers(4, 7)), buds=3, leaves=4)
        M = g.chain(Mt, g.frame_z(d, origin=p), g.S(1.25))
        b.place(cl, M)
        blossom_pts.append(g.pts(M, cl["petal"].V))
    report["blossom"] = canvas.box(np.concatenate(blossom_pts))
    report["trunk"] = canvas.box(g.pts(Mt, tree["bark"].V[tree["bark"].V[:, 1] < 30]))

    # --- ground, grass --------------------------------------------------------------------------------------------
    b.scene["ground"] = g.to_mesh("ground", garden.ground(np.random.default_rng(3)), mats["ground"])
    rng = np.random.default_rng(303)
    variants = 8
    for v in range(variants):
        b.group(f"grass{v}", garden.grass_clump(np.random.default_rng([304, v]), blades=int(rng.integers(10, 16))))
    n = int(15000 * detail)
    u = rng.random(n)
    z = 46 - 330 * u ** 1.9                                              # dense near the camera, thinning far away
    x = rng.uniform(-1, 1, n) * (40 + 0.75 * (46 - z))
    y = gh(x, z)
    for i in range(n):
        if np.hypot(x[i] - TREE_AT[0], z[i] - TREE_AT[2]) < 6.0:
            continue
        s = rng.uniform(0.75, 1.35) * (1 + 0.004 * (46 - z[i]))
        b.instance(f"grass{int(rng.integers(variants))}",
                   g.chain(g.T(x[i], y[i], z[i]), g.R("y", rng.uniform(0, 360)), g.S(s, s * rng.uniform(0.8, 1.25), s)))

    # --- white clover, lavender, marigolds ------------------------------------------------------------------------
    for v in range(4):
        b.group(f"clover{v}", garden.clover_plant(np.random.default_rng([401, v])))
        b.group(f"lav{v}", garden.lavender(np.random.default_rng([402, v])))
    for v in range(3):
        b.group(f"mari{v}", garden.marigold(np.random.default_rng([403, v])))
    rng = np.random.default_rng(404)
    spots = {
        # (x, z, scale): heads stay under the picture's middle; none on the fold (|x| < 2.2 near the focus plane)
        "clover": [(-13.5, 4, 1.0), (-9.5, -2, 1.05), (-6.5, 7, 0.95), (-4.2, 0, 1.0), (-11, -9, 1.1), (-16, -4, 1.0),
                   (3.6, 6, 0.95), (9.5, 9, 0.9), (12.5, 3, 0.95), (17.5, 7, 0.9), (20.5, 1, 1.0), (23.5, 8, 0.95),
                   (25.5, -6, 1.1), (4.5, -9, 1.1), (15, -12, 1.15), (-5, -16, 1.2), (8, -24, 1.3), (20, -22, 1.3),
                   (-13, -30, 1.4), (-28, -8, 1.1), (-31, 6, 1.0), (29, -16, 1.3)],
        "lav": [(-9.5, -27, 1.3), (-7, -31, 1.4), (-11.5, -33, 1.35), (-5.5, -36, 1.4), (-14, -38, 1.45),
                (23, -18, 1.2), (26.5, -22, 1.3), (29.5, -16, 1.2), (33, -26, 1.35), (21, -28, 1.3), (5.5, -30, 1.3),
                (9, -34, 1.4), (2.6, -36, 1.4),
                (-36, -20, 1.1), (-40, -30, 1.2), (38, -44, 1.2), (-22, -60, 1.4), (12, -62, 1.4), (46, -60, 1.4)],
        "mari": [(-7, -17, 1.0), (-3.6, -21, 1.05), (31, -11, 1.0), (27.5, -17, 1.1), (16, -34, 1.2), (-17, -47, 1.3),
                 (4, -50, 1.3), (40, -30, 1.2)],
    }
    heads = {"clover": [], "lav": [], "mari": []}
    for kind, nvar in (("clover", 4), ("lav", 4), ("mari", 3)):
        for (px, pz, sc) in spots[kind]:
            py = float(gh(px, pz))
            b.instance(f"{kind}{int(rng.integers(nvar))}", g.chain(g.T(px, py, pz), g.R("y", rng.uniform(0, 360)), g.S(sc)))
            top = {"clover": 9.5, "lav": 18.0, "mari": 13.0}[kind] * sc
            heads[kind].append((px, py + top, pz))
    for kind, pts in heads.items():
        report[f"{kind} tops"] = canvas.box(np.array(pts))

    # --- far foliage: soft shapes for the lens to melt ------------------------------------------------------------
    rng = np.random.default_rng(505)
    blobs = []
    palettes = [("#2f5e27", "#5c8f3a", "#8fb85a"), ("#2a5530", "#4c8443", "#7fae5e"), ("#3a6324", "#6f9a38", "#a9c75c"),
                ("#27502a", "#44783a", "#6ea050")]
    for i in range(34):                                                    # tree crowns far off
        zz = rng.uniform(-440, -250)
        xx = rng.uniform(-1, 1) * 340
        rad = rng.uniform(26, 66)
        yy = float(gh(xx, zz)) + rad * rng.uniform(0.1, 0.55)
        blobs.append(garden.foliage_blob(rng, rad, i, palettes[i % 4]).xf(g.T(xx, yy, zz)))
    for i in range(22):                                                    # a nearer hedge, lower and darker
        zz = rng.uniform(-210, -120)
        xx = rng.uniform(-1, 1) * 210
        rad = rng.uniform(10, 26)
        blobs.append(garden.foliage_blob(rng, rad, 40 + i, palettes[(i + 1) % 4]).xf(
            g.T(xx, float(gh(xx, zz)) + rad * 0.3, zz)))
    b.scene["far_foliage"] = g.to_mesh("far_foliage", g.merge(blobs), mats["foliage"])

    # --- motes in the air: tiny bright specks, most of them out of focus ---------------------------------------------
    rng = np.random.default_rng(606)
    motes = []
    ball = g.sphere(1.0, 4)
    for i in range(int(110 * min(1, detail * 2))):
        p = np.array([rng.uniform(-30, 34), rng.uniform(6, 30), rng.uniform(-45, 28)])
        motes.append(ball.xf(g.chain(g.T(p), g.S(rng.uniform(0.035, 0.09)))))
    b.scene["motes"] = g.to_mesh("motes", g.merge(motes), mats["mote"])

    # --- light: two layers, added by the harness ------------------------------------------------------------------
    shapes = b.finish()
    shapes.update(clover)
    for k in str(params.get("drop", "")).split("+"):
        for name in [nm for nm in shapes if k and k in nm]:
            del shapes[name]
    aperture = float(params.get("aperture", 0.6))
    depth = int(params.get("depth", 6))
    # 1. daylight: the sun and the sky as one environment map (see sky_light)
    day = {"type": "scene", "integrator": {"type": "path", "max_depth": depth, "rr_depth": 4},
           "sensor": cam.sensor(aperture=aperture, focus=eye),
           "sky": (sunsky(SUN) if params.get("sky") == "sunsky" else
                   kit.envmap(lambda d: sky_light(d, float(params.get("sun", 1.0)), float(params.get("skyl", 1.0))),
                              height=720))}
    day.update(shapes)
    # 2. the rim on her fuzz and wings from behind, the way a gap in the leaves would throw a shaft of sun: a spot
    # (a point source: nothing can hit it by chance, so it makes no fireflies), alone in its own layer, and only
    # over the part of the picture its cone reaches
    x0 = 0 if look else int(round(0.5 * width))
    rim = {"type": "scene", "integrator": {"type": "path", "max_depth": 4, "rr_depth": 3},
           "sensor": cam.sensor(aperture=aperture, focus=eye),
           "rim": {"type": "spot", "cutoff_angle": float(params.get("rim_angle", 8.0)), "beam_width": 5.0,
                   "intensity": kit.rgb(np.array([1.0, 0.9, 0.72]) * float(params.get("rim", 9000.0))),
                   "to_world": mi.ScalarTransform4f().look_at(origin=(CLOVER_AT + RIM_FROM).tolist(),
                                                              target=(CLOVER_AT + (0.0, 0.2, -0.4)).tolist(),
                                                              up=[0, 1, 0])},
           "_layer": {"spp_scale": 0.5, "crop": [x0, 0, width - x0, height]}}
    rim.update(shapes)
    if params.get("layout", 1):
        print("layout on the 3000 x 1500 canvas (x0, y0, x1, y1):")
        for k, box in report.items():
            print(f"  {k:14s} " + " ".join(f"{v:7.0f}" for v in box))
        ex, ey, _ = canvas.project(eye)
        print(f"  near eye at {ex:.0f}, {ey:.0f}; focus distance {cam.depth(eye):.1f}; instances {b.n}")
    which = params.get("layers", "both")
    return [day] if which == "day" else [rim] if which == "rim" else [day, rim]


def combine(stack):
    return kit.robust_mean(stack)


def tonemap(img):
    return kit.grade(img, glow=0.08, glow_threshold=1.2, vignette=0.12, **GRADE)
