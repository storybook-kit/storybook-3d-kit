"""HONEY cover, "Clover and the Honey Dance": the wraparound, 3200 x 1600. The front is the right half.

    tools/q .venv/bin/storybook3d render books/honey/honey_cover.py --out HONEY-cover.png          (8 threads, seed 0)

A sunny late-spring morning in the garden, seen from a bee's height just over the white clover. Front (right half):
Clover flying toward the reader, joyful, a round yellow pellet of pollen packed on the outside of each back leg, the
curled tip of her left antenna against the sky; behind her the old apple tree in pink-and-white blossom. Back (left
half): the same garden running away from the camera: Spanish lavender close by, with Auntie Marigold hovering among
it on her frayed wings and turned to watch Clover go; far off across the clover Rafi, crouched, his red-handled
magnifying glass to his eye, watching her too; the house only glimpsed behind the lavender. The top band of both
halves is open sky for the title and the words.

How it is staged. One level camera, 12 cm above the lawn, looking along +Y through a wide lens, the horizon on a row
of its own (a lens shift, so uprights stay upright). Everything is life size and stands in that one perspective:
Clover 4 cm from the lens, Marigold 11 cm, the lavender's nearest heads from 42 cm, the clover heads from the foot of
the page back to Rafi's boots, Rafi 4.3 m off, the tree 18 m off at the far hedge. The picture is laid out in canvas
pixels: each figure is given a pixel and a distance (or a size) and its place in the garden is solved from them.
Depth is carried by overlap (Clover over the tree, the lavender over the house, the clover over Rafi's boots), by
the clover heads and lavender heads growing smaller with distance, by a lens that is sharp on Clover's face and
leaves everything beyond her soft (`blur` pixels for what is far, nearly as much for the lavender), and by haze.

What is not as the kit builds it, or not as a camera would see it:
  Marigold      so close to the lens, a bee 11 cm off would be as soft as the far garden and her frayed wing edges
                would not read. She is built on her own line of sight, nearer and smaller in proportion
                (`marigold_pull`): a figure scaled about the camera has the same picture, only sharper.
  the pellets   each pollen pellet is the kit's, with grains of the same yellow bedded all over it (_packed).
  the lavender  near the camera the kit's bushes would stand up into the words band: the near plants are single
                stems placed by pixel, and the bushes behind them are smaller the nearer they stand (_lavender).
                The near stems carry a head built here (_lavender_head): the kit's, a third of a page tall, is a
                quilt of even diamonds.
  the veins     Clover's wing veins are drawn again thinner, in a warm brown that is half let through, the edge
                vein a little stronger (_fine_veins): the kit's are near-black tubes up to 5 px across here.
  the glass     Rafi's glass is `glass_scale` times the kit's, with a longer handle, so that its red reads from 4 m.
  the trunk     stands in its crown's shade; its bark is lifted a little (_lift) so it reads from across the garden.
No lamp is linked to objects: the two small lamps each bee carries are so close to her that they reach nothing else.

Every number below can be overridden for a test with --set name=value; pixel positions are on the 3200 x 1600
canvas. Test aids: only=clover, marigold, rafi or garden; without=lawn+clover (garden parts); report=1 (peak memory
by stage and the heaviest objects).
"""
import dataclasses
import math

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import light
from storybook3d.cast import bee, child, props
from storybook3d.core import Geo, apply, smoothstep, unit
from storybook3d.sets import flora, garden

SIZE = (3200, 1600)
SAMPLES = 64
ADAPTIVE_THRESHOLD = 0.01
WORDS = "top"
SPREAD = True
UP = np.array([0.0, 0.0, 1.0])
_key = {}
STATS = {}     # what the last build placed (pixels, sizes, distances): for layout checks without a render

# near lavender stems, each placed by its flower head: pixel of the head's centre, distance from the camera, turn
# (degrees). A head is 13 units long and its ears stand as long again above it: the nearer a stem, the lower its head
# sits on the page, so that no ear reaches the words band. The last two stand either side of Marigold.
NEAR_LAVENDER = ((150.0, 850.0, 210.0, 0.0), (430.0, 915.0, 230.0, 70.0), (45.0, 1005.0, 250.0, 140.0),
                 (290.0, 770.0, 270.0, 30.0), (565.0, 845.0, 300.0, 100.0), (105.0, 715.0, 330.0, 200.0),
                 (455.0, 725.0, 360.0, 250.0), (625.0, 770.0, 400.0, 310.0), (240.0, 680.0, 440.0, 20.0),
                 (695.0, 975.0, 300.0, 250.0), (985.0, 1010.0, 460.0, 80.0))


# ------------------------------------------------------------------------------------------------- the staging


class Stage:
    """The camera as plain numbers: level, looking along +Y, the horizon on a chosen row of the canvas (a lens
    shift, so uprights stay upright). Pixels are canvas pixels (y down); depth is distance along +Y from the eye."""

    def __init__(self, eye, fov, horizon):
        self.eye = np.asarray(eye, np.float64)
        self.fov, self.horizon = float(fov), float(horizon)
        self.W, self.H = SIZE
        self.k = (self.W / 2) / math.tan(math.radians(fov) / 2)                     # pixels per unit at depth 1

    @property
    def lens(self):
        return 18.0 / math.tan(math.radians(self.fov) / 2)

    @property
    def shift_y(self):
        return (self.horizon - self.H / 2) / self.W

    def at(self, px, py, depth):
        """The world point `depth` units ahead that lands on pixel (px, py)."""
        return self.eye + np.array([(px - self.W / 2) * depth / self.k, depth, (self.horizon - py) * depth / self.k])

    def pixel(self, p):
        """Canvas pixel (x, y) and depth of a world point."""
        d = np.asarray(p, np.float64) - self.eye
        return np.array([self.W / 2 + self.k * d[0] / d[1], self.horizon - self.k * d[2] / d[1]]), float(d[1])

    def pixels(self, pts):
        """Canvas pixels (N, 2) and depths (N) of world points."""
        d = np.asarray(pts, np.float64).reshape(-1, 3) - self.eye
        return np.stack([self.W / 2 + self.k * d[:, 0] / d[:, 1], self.horizon - self.k * d[:, 2] / d[:, 1]], 1), d[:, 1]

    def on_ground(self, px, depth):
        """The ground point `depth` units ahead in pixel column px."""
        return np.array([self.eye[0] + (px - self.W / 2) * depth / self.k, self.eye[1] + depth, 0.0])


# ------------------------------------------------------------------------------------------------- small helpers


def _mem(g, label):
    """Test aid (--set report=1): the process's peak memory so far."""
    if g("report", 0):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        print(f"memory: peak {peak:.0f} MB after {label}", flush=True)


def _census(g):
    """Test aid (--set report=1): the heaviest objects of the scene (vertices, curve points, instances)."""
    if not g("report", 0):
        return
    rows, seen = [], []
    for ob in bpy.context.scene.objects:
        d = ob.data
        if d is None or d.name in seen or ob.type not in {"MESH", "CURVES"}:
            continue
        seen.append(d.name)
        if ob.type == "CURVES":
            rows.append((len(d.points), f"{ob.name}: {len(d.curves)} curves, {len(d.points)} points"))
        elif any(m.type == "NODES" for m in ob.modifiers):
            rows.append((len(d.vertices), f"{ob.name}: {len(d.vertices)} instances"))
        else:
            rows.append((len(d.vertices), f"{ob.name}: {len(d.vertices)} vertices, {len(d.polygons)} faces"))
    for _, line in sorted(rows, reverse=True)[:28]:
        print("census:", line, flush=True)


def _proxy(name, points):
    """A handful of points as an object the layout check can measure and the render leaves out (a head, a hand)."""
    ob = Geo(np.asarray(points, np.float64)).to_object(name)
    ob.hide_render = True
    return ob


def _mat_glint(strength):
    """The glints' white, which shows whatever the light (made once)."""
    m = bpy.data.materials.get("cover.glint")
    if m is None:
        m, N = kit.material("cover.glint")
        white = N.new("ShaderNodeEmission", inputs={"Color": (1.0, 0.98, 0.94, 1.0), "Strength": strength})
        N.output(white.outputs[0])
        m.cycles.emission_sampling = "NONE"                                         # paint, not a lamp
    return m


def _glint(cornea, toward, size, material, name, lift=0.02):
    """A painted catchlight lying on a cornea where its surface faces `toward` (a direction in the cornea's own
    space), `size` across and `lift` clear of the surface, in the cornea's units. Returns the object, a child of the
    cornea."""
    co = np.empty(len(cornea.data.vertices) * 3)
    cornea.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    d = unit(toward)
    at = co[np.argmax(unit(co) @ d)]
    near = co[np.linalg.norm(co - at, axis=1) < 1.2 * size]
    n = np.linalg.svd(near - near.mean(0))[2][2] if len(near) >= 6 else unit(at)      # the surface's normal there
    n = n if n @ d > 0 else -n
    spot = kit.uv_sphere((0.5 * size, 0.4 * size, 0.02 * size), 24, 10)
    ob = spot.to_object(name, None, cornea, material,
                        matrix=kit.frame(at + n * lift, kit.basis_from(n, (1.0, 0.0, 0.0))))
    ob.visible_shadow = False
    return ob


def _glints(corneas, aim, size, lift, material):
    """The white glint in each eye, painted on: one high and toward the sun, a small one low on the other side, the
    same in both eyes. aim(out) gives the two directions (world) for an eye whose outward axis is `out`."""
    made = []
    for ob in corneas:
        Rc = np.array(ob.matrix_world)[:3, :3]
        Rc = Rc / np.linalg.norm(Rc, axis=0)
        hi, lo = aim(Rc[:, 2])
        made.append(_glint(ob, unit(hi) @ Rc, size, material, f"{ob.name}.glint", lift))
        made.append(_glint(ob, unit(lo) @ Rc, 0.42 * size, material, f"{ob.name}.glint.small", lift))
    return made


def _lamp(name, target, toward, size, strength, color=(1.0, 0.95, 0.88), spread=180.0, glossy=True):
    """A small lamp close to a bee: `toward` is the vector from the point it lights to the lamp, strength the light
    arriving there in the sun lamp's units. So near, and so small, that it reaches nothing else in the garden (the
    light falls off with the square of the distance), which is why no lamp here is linked to objects."""
    at = np.asarray(target, np.float64) + np.asarray(toward, np.float64)
    dist = float(np.linalg.norm(toward))
    lamp = kit.area_light(name, tuple(at), tuple(target), size, strength * math.pi * dist ** 2, color, spread=spread,
                          glossy=glossy, specular=1.0 if glossy else 0.0)
    lamp.visible_camera = False
    return lamp


def _lift(materials, amount):
    """An even lift for something that stands in shade and must still read (the trunk under its own crown): each
    material glows a little in its own colour, as a broad bounce would light it. Paint, not a lamp: Cycles never
    samples it as a light. (Nothing in this picture uses light linking, which gave one of two pictures from process
    to process.)"""
    for m in materials:
        for n in m.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                base = n.inputs["Base Color"]
                if base.is_linked:
                    m.node_tree.links.new(base.links[0].from_socket, n.inputs["Emission Color"])
                else:
                    n.inputs["Emission Color"].default_value = tuple(base.default_value)
                n.inputs["Emission Strength"].default_value = amount
        m.cycles.emission_sampling = "NONE"


def _loop_points(root):
    """The loop at the tip of Clover's left antenna as world points, for the layout check: her antenna's path with
    the loop (bee.antenna_path) less the same path without it."""
    info = bee.rig(root)
    body, pose = info["body"], info["pose"]
    M = info["matrix"] @ body.H
    Mi = np.linalg.inv(M)
    aim = pose["antenna_target"] or {}
    aim = aim if isinstance(aim, dict) else {"L": aim}
    target = apply(Mi, np.asarray(aim["L"], np.float64)) if aim.get("L") is not None else None
    face = apply(Mi, np.asarray(pose["curl_face"], np.float64)) if pose["curl_face"] is not None else None
    stem = bee.antenna_path(body, "L", pose, 0.0, target)
    full = bee.antenna_path(body, "L", pose, info["design"]["curl_radius"], target, face)
    return apply(M, full[len(stem):])


def _packed(root, coll, grains, seed):
    """Pollen packed into each of a bee's pellets: grains of her own yellow bedded all over the kit's smooth pellet
    (the same place, size and turn as bee.legs_geo gives it), so it reads as a ball pressed together from dust.
    Returns the object, or None when she carries no pellets."""
    name = root.name
    pellets = bpy.data.objects.get(f"{name}.pellets")
    if pellets is None or grains <= 0:
        return None
    co = np.empty(len(pellets.data.vertices) * 3)
    pellets.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    half = len(co) // 2                                                             # one ball per hind leg, left first
    rng = np.random.default_rng([515, seed])
    geos = []
    for ball in (co[:half], co[half:]):
        c = ball.mean(0)
        axes = np.linalg.svd(ball - c, full_matrices=False)[2]                      # its long, middle and short axes
        radii = np.abs((ball - c) @ axes.T).max(0)
        for d in flora.fib_sphere(int(grains)):
            d = unit(d + rng.normal(size=3) * 0.10)
            r = rng.uniform(0.020, 0.040)
            p = c + (d * radii * rng.uniform(0.97, 1.03)) @ axes
            geos.append(kit.uv_sphere(r * rng.uniform(0.85, 1.15, 3), 8, 5).transformed(kit.frame(p)))
    ob = Geo.merge(geos).to_object(f"{name}.pellets.grains", coll, root, bpy.data.materials[f"{name}.dust"])
    ob.cycles.use_deform_motion = False
    return ob


def _bee_light(g, key, root, sun, rim=1.0, fill=1.0):
    """The light a bee carries with her: a warm rim from behind on the side away from the sun, and the lawn's soft
    light from below in front. Returns the point lit (between her eyes)."""
    eyes = bee.eye_objects(root)
    c = np.mean([np.array(o.matrix_world.translation) for o in eyes], 0)
    s = float(np.linalg.norm(np.array(root.matrix_world)[:3, 0]))                   # her size: lamps keep their angles
    side = -1.0 if sun[0] > 0 else 1.0                                              # the side of the picture the sun is not on
    if rim > 0:
        _lamp(f"{key}.rim", c, np.array([side * 7.0, 9.0, 6.0]) * s, 4.0 * s, g(f"{key}_rim", 2.2) * rim, (1.0, 0.93, 0.80))
    if fill > 0:
        _lamp(f"{key}.fill", c, np.array([side * 3.0, -8.0, -5.0]) * s, 9.0 * s, g(f"{key}_fill", 0.8) * fill,
              (0.96, 1.0, 0.90), glossy=False)
    return c


# for the layout check: Rafi's head without the hair, in its own frame, and a hand from wrist to fingertips
HEAD_BALL = np.concatenate(
    [flora.fib_sphere(48) * child.CRANIUM_R + child.CRANIUM_C, flora.fib_sphere(32) * child.JAW_R + child.JAW_C]
    + [flora.fib_sphere(16) * (child.CHIN_R + 4.0) + child.CHIN_C, np.asarray([child.NOSE_TIP])])
HAND_BOX = np.array([[x, y, z] for x in (-11.0, 11.0) for y in (0.0, 44.0) for z in (-8.0, 14.0)])


# ------------------------------------------------------------------------------------------------- the lavender


def _mat_vein(name, color, alpha):
    """A wing vein drawn lightly: one colour, and only `alpha` of it there (a ray through a vein meets it twice)."""
    m, N = kit.material(name)
    ink = N.principled(**{"Base Color": kit.lin(color), "Roughness": 0.5, "Specular IOR Level": 0.25})
    clear = N.new("ShaderNodeBsdfTransparent", inputs={"Color": (1, 1, 1, 1)})
    N.output(N.new("ShaderNodeMixShader", inputs={0: alpha, 1: clear.outputs[0], 2: ink.outputs[0]}).outputs[0])
    return m


def _fine_veins(root, coll, thin, alpha, edge_alpha, color):
    """A bee's wing veins drawn again for a close look, as a membrane's and not a wire frame's: the kit's veins are
    near-black tubes up to 5 px across at this size. Same courses (bee.WING_VEINS on bee.wing_surface), `thin`
    times the thickness, a warm brown let through at `alpha`; the vein round the wing's edge keeps its thickness
    and is let through at `edge_alpha`, a little stronger. For unworn wings only. The kit's veins stay out of the
    render."""
    name = root.name
    inner_m, edge_m = _mat_vein(f"{name}.vein.fine", color, alpha), _mat_vein(f"{name}.vein.edge", color, edge_alpha)
    mirror = np.diag([-1.0, 1.0, 1.0])
    for kind in ("fore", "hind"):
        fn = bee.wing_surface(*bee.WING_SIZE[kind])
        inner = []
        for ctrl, r in bee.WING_VEINS[kind]:
            uv = kit.polyline(np.array(ctrl, np.float64), 28)
            inner.append(kit.tube(fn(uv[:, 0], uv[:, 1]), thin * 0.8 * r * (1.0 - 0.45 * np.linspace(0, 1, len(uv))), 6))
        e = np.linspace(0.0, 1.0, 40)
        rim = kit.tube(fn(np.concatenate([e, e[::-1]]), np.concatenate([np.zeros(40), np.ones(40)])), 0.0075, 6)
        for side in ("L", "R"):
            wing, old = (bpy.data.objects.get(f"{name}.{part}.{kind}.{side}") for part in ("wing", "veins"))
            if wing is None or old is None:
                continue
            old.hide_render = True
            for part, geo, mat in (("fine", Geo.merge(inner), inner_m), ("edge", rim, edge_m)):
                if side == "R":
                    geo = Geo(geo.verts @ mirror, geo.quads[:, ::-1], geo.tris[:, ::-1])
                ob = geo.to_object(f"{name}.veins.{kind}.{side}.{part}", coll, wing, mat)
                ob.visible_shadow = False
                ob.cycles.use_deform_motion = False


def _heart(u):
    """A lavender bract's outline: broad low down, drawn to a short point."""
    u = np.clip(u, 0, 1)
    return np.sin(np.pi * u ** 0.6) ** 0.8 * (1.0 - 0.4 * u ** 3)


def _lavender_head(rng, length=13.0, radius=3.2):
    """One flower head of Spanish lavender for a close look, its base at the origin, growing along +Z: the size of
    flora.lavender_head, whose bracts stand in even ranks and rows (a quilt of diamonds when it fills a third of the
    page). Here nothing repeats: the spike leans and is lumpy; its bracts sit on a loose spiral, each of its own
    size, turn, lean and tone, thin and a little crumpled, some standing off the head so its outline is bumpy; small
    dark flowers peep out between them; and the three to five ears on top are thin, veined, wavy-edged, crumpled
    and twisted, no two alike. Returns the Geo ('col')."""
    tau, up = 2.0 * math.pi, UP
    drift = rng.normal(size=2) * 0.06 * length
    axis = lambda t: np.array([drift[0] * t * t, drift[1] * t * t, length * t])
    girth = lambda t: radius * (0.60 + 0.40 * math.sin(math.pi * t ** 0.75)) * (1.0 - 0.15 * t)
    seed = int(rng.integers(1, 2 ** 30))
    # the body under the bracts: dark and lumpy
    core = kit.uv_sphere((radius * 0.78, radius * 0.78, length * 0.52), 22, 14)
    t = core.verts[:, 2] / length + 0.5
    lump = flora.fbm(np.arctan2(core.verts[:, 1], core.verts[:, 0]) / tau * 5.0, t * 4.0 + 2.0, seed, 3, period_x=5.0) - 0.5
    core.verts[:, :2] *= (1.0 + 0.5 * lump)[:, None]
    core.verts += np.stack([drift[0] * t * t, drift[1] * t * t, np.full(len(t), length * 0.5)], 1)
    geos = [flora.paint(core, flora.blend("#3a2266", "#6a48a8", np.clip(t + lump, 0.0, 1.0)))]
    tones = ("#5a3592", "#6c42a8", "#7d52ba", "#8c64c6", "#664282", "#9572ce")
    count = int(rng.integers(62, 80))
    for k in range(count):
        t = float(np.clip((k + rng.uniform(0.1, 0.9)) / count, 0.02, 0.97)) ** 0.9
        ang = k * 2.39996 + rng.normal() * 0.25
        out, round_ = np.array([math.cos(ang), math.sin(ang), 0.0]), np.array([-math.sin(ang), math.cos(ang), 0.0])
        size = rng.uniform(0.68, 1.30) * (0.72 + 0.42 * math.sin(math.pi * t ** 0.9))
        L, W = length * 0.26 * size, radius * 1.05 * size * rng.uniform(0.85, 1.2)
        b = flora.sheet(L, W, _heart, 6, 5, cup=rng.uniform(0.12, 0.45), fold=rng.uniform(0.0, 0.22), arch=rng.uniform(-0.3, 0.4))
        u, v = b.attrs["uvw"][:, 0], b.attrs["uvw"][:, 1]
        b.verts[:, 2] += L * 0.07 * np.sin(u * rng.uniform(4.0, 8.0) + rng.uniform(0, tau)) * (2.0 * v - 1.0)
        col = flora.blend(tones[int(rng.integers(len(tones)))], "#b096e0", u ** 1.5 * rng.uniform(0.15, 0.6))
        col = flora.blend(col, "#bda6e6", smoothstep(0.30, 0.5, np.abs(v - 0.5)) * 0.35)        # a paler, thin edge
        col = col * (0.62 + 0.38 * smoothstep(0.0, 0.5, u))[:, None] * rng.uniform(0.8, 1.2)
        if rng.random() < 0.12:
            col = flora.blend(col, "#7d7068", 0.35)                                 # an older bract going dry
        face = out + round_ * rng.normal() * 0.35
        geos.append(flora.oriented(flora.paint(b, col), axis(t) + out * girth(t) * 0.74, out * rng.uniform(0.35, 1.05) + up, face))
    for _ in range(int(rng.integers(14, 26))):                                      # the small dark flowers between them
        t, ang = rng.uniform(0.08, 0.9), rng.uniform(0, tau)
        out = np.array([math.cos(ang), math.sin(ang), 0.0])
        at, r = axis(t) + out * girth(t) * rng.uniform(1.0, 1.2), rng.uniform(0.45, 0.85)
        geos.append(flora.paint(kit.uv_sphere((r, r, r * 0.7), 8, 5).transformed(kit.frame(at)),
                                flora.blend("#1c0f3a", "#3a2470", rng.random())))
        geos.append(flora.paint(kit.uv_sphere(r * 0.5, 6, 4).transformed(kit.frame(at + out * r * 0.6 + up * r * 0.2)),
                                flora.blend("#8f6fd0", "#c2a8ee", rng.random())))
    ears = int(rng.integers(3, 6))
    for k in range(ears):
        L = rng.uniform(8.0, 12.5) * (1.0 if k < 3 else 0.7)
        wave, ph = rng.uniform(4.0, 7.0), rng.uniform(0, tau, 5)
        e = flora.sheet(L, L * rng.uniform(0.34, 0.50), lambda q: flora.obovate(q) * (1.0 + 0.10 * np.sin(q * wave * 1.7 + ph[0])),
                        16, 9, cup=rng.uniform(0.0, 0.14), fold=rng.uniform(0.04, 0.2), arch=rng.uniform(-0.2, 0.2))
        u, v = e.attrs["uvw"][:, 0], e.attrs["uvw"][:, 1]
        across = 2.0 * v - 1.0
        loose = smoothstep(0.08, 0.5, u)                                            # firm at the foot, crumpled above it
        e.verts[:, 2] += L * loose * (0.07 * np.sin(u * wave + ph[1]) * across + 0.035 * np.sin(u * 13.0 + ph[2]) * across ** 2
                                      + 0.02 * np.sin(u * 8.0 + ph[3]) * np.cos(v * 7.0 + ph[4]))
        twist = math.radians(rng.normal() * 28.0) * u                               # and turned a little along its length
        x, z = e.verts[:, 0].copy(), e.verts[:, 2].copy()
        e.verts[:, 0], e.verts[:, 2] = x * np.cos(twist) + z * np.sin(twist), z * np.cos(twist) - x * np.sin(twist)
        col = flora.blend("#8a62cc", "#dcc6f8", u ** 0.8)
        col = flora.blend(col, "#7a50bd", np.exp(-(across / 0.12) ** 2) * 0.5 * (1.0 - 0.5 * u))          # the midrib
        veins = np.exp(-(((np.abs(across) * 3.5 + 0.3 * u) % 1.0 - 0.5) / 0.14) ** 2)
        col = flora.blend(col, "#9a76d6", veins * 0.3) * rng.uniform(0.9, 1.08)
        ang = tau * (k + rng.uniform(-0.25, 0.25)) / ears
        out = np.array([math.cos(ang), math.sin(ang), 0.0])
        geos.append(flora.oriented(flora.paint(e, col), axis(0.93) + out * radius * 0.22, out * rng.uniform(0.15, 0.6) + up, -out))
    return Geo.merge(geos)


def _lavender_stem(coll, name, head, yaw, rng):
    """One stem of Spanish lavender standing on the ground with the centre of its flower head at the world point
    `head`: the stem and narrow leaves as flora.make_hero("lavender") has them, a little less even, and
    _lavender_head on top. Objects '<name>' (root), '<name>.flower', '<name>.green'. Returns the root."""
    top = float(head[2]) - 7.0                                                      # the head's base: its centre is 7 up it
    foot = rng.normal(size=2) * 0.05 * top
    path = kit.polyline(np.array([[foot[0], foot[1], 0.0], [foot[0] * 0.3 + rng.normal() * 3.0, foot[1] * 0.3 + rng.normal() * 3.0,
                                                           top * 0.5], [0.0, 0.0, top]]), 18)
    green = [flora.paint(kit.tube(path, np.linspace(1.2, 0.6, len(path)), 6), kit.lin3("#8b9a78"))]
    for j in range(12):
        i = int((0.08 + 0.62 * j / 12) * (len(path) - 1))
        for sgn in (-1.0, 1.0):
            a = j * 1.57 + rng.normal() * 0.3
            lf = flora.sheet(rng.uniform(13.0, 20.0), 2.6, flora.leaf_shape, 6, 3, fold=0.3, arch=rng.uniform(-0.3, -0.05))
            d = np.array([math.cos(a) * sgn * 0.75, math.sin(a) * sgn * 0.75, rng.uniform(0.45, 0.85)])
            green.append(flora.oriented(flora.paint(lf, flora.blend("#7f9478", "#a9b99c", rng.random())), path[i], d, (0, 0, 1)))
    lean = kit.basis_from(unit(path[-1] - path[-2])) @ kit.rot("z", rng.uniform(0.0, 360.0))
    root = kit.empty(name, coll, matrix=kit.frame((float(head[0]), float(head[1]), 0.0), kit.rot("z", yaw)))
    _lavender_head(rng).transformed(kit.frame(path[-1], lean)).to_object(f"{name}.flower", coll, root, flora.shared_material("petal"))
    Geo.merge(green).to_object(f"{name}.green", coll, root, flora.shared_material("leafy"))
    return root


def _strew(coll, key, build, variants, seed_key, x, y, depth, rand, keep, size):
    """Instance one kind of bed plant at the kept grid points (x, y, with their distance and their own random
    numbers rand(k)), a lighter mesh the farther off: build(rng, lod) makes one of `variants` plants, size holds
    the points' scales. Returns how many were placed."""
    petal = flora.shared_material("petal")
    made = 0
    for lod, (lo, hi) in enumerate(((0.0, 800.0), (800.0, 3200.0), (3200.0, 1e9))):
        m = keep & (depth >= lo) & (depth < hi)
        if not m.any():
            continue
        n = int(m.sum())
        which = np.minimum((rand(6)[m] * variants).astype(int), variants - 1)
        pos = np.stack([x[m], y[m], np.zeros(n)], 1)
        eul = np.stack([np.zeros(n), np.zeros(n), rand(7)[m] * 2 * math.pi], 1)
        for i in range(variants):
            k = which == i
            if k.any():
                src = kit.hide_source(build(np.random.default_rng([*seed_key, lod, i]), lod).to_object(
                    f"src.cover.{key}.{lod}.{i}", coll, None, petal))
                kit.scatter(f"cover.{key}.{lod}.{i}", src, pos[k], eul[k], size[m][k], coll)
                made += int(k.sum())
    return made


def _lavender(g, st, coll, L, seed=3):
    """The lavender bed, planted for this camera. Near the lens the kit's bushes (stems to 190 units) would stand
    up into the words band, so: nearer than `bush_from` units, single stems placed by pixel (NEAR_LAVENDER), each
    with a head of its own (_lavender_stem); from there back, the kit's bushes on a jittered grid inside the bed's
    oblong, each no taller than the band allows at its distance, with pot marigolds along the lawn's side and
    borage at the back. Returns the near stems' roots."""
    eye = st.eye
    stems = [_lavender_stem(coll, f"near.lavender.{i}", st.at(px, py, depth), yaw, np.random.default_rng([seed, 31, i]))
             for i, (px, py, depth, yaw) in enumerate(NEAR_LAVENDER)]
    # the bushes: how tall one may stand at a distance, from the row the band ends on
    band = SIZE[1] * 0.30 + g("band_clear", 70.0)
    tallest = lambda depth: eye[2] + (st.horizon - band) * depth / st.k
    bx, by, ba, bb, _ = L.bed
    x, y, rand = garden.cells(bx - ba * 1.1, by - ba * 1.1, bx + ba * 1.1, by + ba * 1.1, g("bush_cell", 200.0), seed * 100 + 20)
    q = garden.bed_q(L, x, y)
    _, yr = garden.bed_local(L, x, y)
    depth = y - eye[1]
    px = st.W / 2 + st.k * (x - eye[0]) / np.maximum(depth, 1.0)
    seen = (depth > g("bush_from", 450.0)) & (px > -500.0) & (px < st.W + 500.0)
    inside = (q < 0.92) & seen
    full = 222.0                                                                    # the top of a full bush's tallest ears
    size = np.clip(tallest(depth) / full, 0.0, 1.0) * (0.86 + 0.14 * rand(4))
    borage = inside & (rand(5) > 0.80) & (depth > g("borage_from", 1250.0)) & (yr > -0.2 * bb)
    lav = inside & ~borage & (size > 0.3) & (yr > -0.55 * bb)
    made = _strew(coll, "lavender", lambda r, lod: flora.spanish_lavender(r, lod, bloom=0.95), 3, (seed, 40),
                  x, y, depth, rand, lav, size)
    made += _strew(coll, "borage", flora.borage, 2, (seed, 41), x, y, depth, rand, borage, 0.85 + 0.2 * rand(4))
    # pot marigolds along the side of the bed that faces the lawn
    x, y, rand = garden.cells(bx - ba * 1.1, by - ba * 1.1, bx + ba * 1.1, by + ba * 1.1, 105.0, seed * 100 + 22)
    q = garden.bed_q(L, x, y)
    _, yr = garden.bed_local(L, x, y)
    depth = y - eye[1]
    px = st.W / 2 + st.k * (x - eye[0]) / np.maximum(depth, 1.0)
    front = ((q > 0.5) & (q < 1.0) & (yr < -0.45 * bb) & (rand(2) < 0.8) & (depth > g("marigold_from", 420.0))
             & (px > -300.0) & (px < st.W + 300.0))
    made += _strew(coll, "marigold", flora.pot_marigold, 3, (seed, 42), x, y, depth, rand, front, 0.85 + 0.3 * rand(4))
    STATS["bed plants"] = made
    return stems


# ------------------------------------------------------------------------------------------------- the picture


def build(params):
    g = params.get
    coll = bpy.context.scene.collection
    W, H = SIZE
    only = str(g("only", ""))                                                       # test aid: clover, marigold, rafi, garden
    st = Stage((0.0, 0.0, g("cam_z", 62.0)), g("fov", 62.0), g("horizon", 1090.0))
    eye = st.eye
    fwd, rt = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])

    # ---- light: a sunny morning, the sun over the camera's left shoulder (on the faces, on the blossom)
    band_top = math.degrees(math.atan((st.horizon - 0.30 * H) / math.hypot(st.k, W / 2)))    # the band's lowest elevation
    rig = light.outdoor(g("time", "late_morning"), sun_azimuth=g("sun_azimuth", 240.0), sun_elevation=g("sun_elevation", 40.0),
                        cloud_band=(g("cloud_lo", 1.5), g("cloud_hi", band_top - 2.0)), cloud_seed=g("cloud_seed", 2),
                        clouds=g("clouds", 0.4), ground=g("ground", "#6f7a4c"), exposure=g("exposure", None),
                        haze_density=g("haze", 2.6e-5))
    sun = rig.to_sun
    kit.cycles_quality(diffuse=3, glossy=4, transmission=8, transparent=24, clamp_indirect=5.0)
    bpy.context.scene.cycles.debug_use_compact_bvh = bool(g("compact", 1))          # about 100 MB less at full size
    cam = kit.camera("camera", tuple(eye), tuple(eye + fwd * 100.0), lens=st.lens, clip=(0.5, 200000.0))
    cam.data.shift_y = st.shift_y
    glint = _mat_glint(g("glint", 3.0))

    # ---- Clover: flying out of the picture toward the reader and the book's opening edge, her face to the camera
    focus = g("focus", 0.0)
    if only in ("", "clover"):
        ppu = g("clover_ppu", 148.0)
        d_c = st.k / ppu
        at = st.at(g("clover_x", 2450.0), g("clover_y", 1004.0), d_c)
        pose = dict(yaw=g("yaw", 30.0), pitch=g("pitch", 10.0), roll=g("roll", 5.0),
                    head_turn=g("head_turn", -32.0), head_nod=g("head_nod", -2.0), head_tilt=g("head_tilt", 6.0),
                    wing_raise=g("wing_raise", 58.0), wing_sweep=g("wing_sweep", 16.0), wing_twist=g("wing_twist", -48.0),
                    # her far wings lower and forward, so all four clear her head from here
                    wings={"fore.L": (g("fl_raise", 48.0), g("fl_sweep", -14.0), g("fl_twist", 40.0)),
                           "hind.L": (g("hl_raise", 26.0), g("hl_sweep", -28.0), g("hl_twist", 30.0))},
                    leg_tuck=g("leg_tuck", 0.85), abdomen_curl=g("abdomen_curl", 10.0), antenna_perk=g("antenna_perk", 4.0),
                    # the back legs hang and spread, the baskets turned out to the reader
                    legs={"hind": ("fk", (g("hf_az", -30.0), g("hf_dep", 34.0)), (g("ht_az", -58.0), g("ht_dep", 66.0)),
                                   (g("hp_az", -80.0), g("hp_dep", 34.0))),
                          # the middle ones hang under her, clear of the pellets
                          "mid": ("fk", (g("mf_az", 10.0), g("mf_dep", 50.0)), (g("mt_az", -5.0), g("mt_dep", 80.0)),
                                  (g("mp_az", -35.0), g("mp_dep", 50.0))),
                          # and the front ones are thrown up and out
                          "front": ("fk", (g("ff_az", 48.0), g("ff_dep", 42.0)), (g("ft_az", 62.0), g("ft_dep", -38.0)),
                                    (g("fp_az", 72.0), g("fp_dep", 15.0)))})
        face = dict(eye_open=g("eye_open", 0.97), eye_size=g("eye_size", 1.08), smile=g("smile", 1.0),
                    mouth_open=g("mouth_open", 0.8), mouth_width=g("mouth_width", 1.1), brow_tilt=g("brow_tilt", 5.0),
                    lower_lid=g("lower_lid", 0.3), blush=g("blush", 1.4))
        # the tip of her left antenna is held out to the picture's right, across the line of sight, against the sky
        head_c = at + np.array([0.74, -1.2, 0.5])
        curl_at = head_c + rt * g("curl_right", 1.25) + UP * g("curl_up", 1.55) + fwd * g("curl_back", -0.15)
        pose.update(antenna_target={"L": tuple(curl_at)}, curl_face=tuple(eye))   # and its loop lies flat to the camera
        clover = bee.make_bee(coll, "clover", pose, face, pollen=g("pollen", 0.6), pellets=g("pellets", 1.4), seed=7,
                              lod=0, location=tuple(at), name="Clover", fuzz_density=g("fuzz_density", 7000.0),
                              pollen_size=g("pollen_size", 1.2),
                              design={"curl_radius": g("curl_radius", 0.26), "antenna_width": g("antenna_width", 1.15)})
        loop = _loop_points(clover)
        _packed(clover, coll, g("grains", 340), 1)
        _fine_veins(clover, coll, g("vein_thin", 0.7), g("vein_alpha", 0.4), g("vein_edge_alpha", 0.55), "#7a4a20")
        bpy.context.view_layer.update()
        eyes = bee.eye_objects(clover)
        face_at = _bee_light(g, "clover", clover, sun)
        focus = focus or float(face_at[1] - eye[1]) + g("focus_bias", 0.25)
        _glints(eyes, lambda out: (0.9 * out - 0.6 * fwd + 0.7 * UP - 0.35 * rt, 0.9 * out - 0.6 * fwd - 0.55 * UP + 0.3 * rt),
                g("glint_size", 0.18), 0.02, glint)
        _key.update({"Clover": clover, "Clover's face": eyes, "the pollen pellets": bpy.data.objects["Clover.pellets"],
                     "the curl": _proxy("key.curl", loop)})
        STATS["clover"] = dict(depth=round(d_c, 2), face=st.pixel(face_at)[0].round().tolist(),
                               curl=st.pixels(loop)[0].mean(0).round().tolist(),
                               curl_px=np.ptp(st.pixels(loop)[0], axis=0).round().tolist())
    _mem(g, "Clover")

    # ---- Auntie Marigold: hovering among the lavender on the back, turned to watch Clover go
    if only in ("", "marigold"):
        d_m = g("marigold_depth", 56.0)
        at_true = st.at(g("marigold_x", 850.0), g("marigold_y", 830.0), d_m)
        # the same Marigold on the same line of sight, nearer and smaller in proportion: her picture is unchanged
        # (a figure scaled about the camera looks the same) and only her sharpness is: pull=0 is her true place
        s_m = 1.0 - g("marigold_pull", 0.9) * (1.0 - (focus or d_m) / d_m)
        at = eye + (at_true - eye) * s_m
        pose = dict(yaw=g("m_yaw", 52.0), pitch=g("m_pitch", 14.0), roll=g("m_roll", -4.0),
                    head_turn=g("m_head_turn", -24.0), head_nod=g("m_head_nod", 0.0), head_tilt=g("m_head_tilt", 5.0),
                    wing_raise=g("m_wing_raise", 60.0), wing_sweep=g("m_wing_sweep", 22.0), wing_twist=g("m_wing_twist", -40.0),
                    wings={"fore.L": (46.0, -8.0, 34.0), "hind.L": (26.0, -24.0, 26.0)},
                    leg_tuck=g("m_leg_tuck", 0.5), abdomen_curl=8.0)
        marigold = bee.make_bee(coll, "marigold", pose, bee.expression("warm_smile", eye_open=0.9), seed=12, lod=0,
                                location=tuple(at), scale=s_m, name="Marigold", fuzz_density=g("m_fuzz_density", 4500.0),
                                fuzz_width=g("m_fuzz_width", 1.25), design={"antenna_width": g("m_antenna_width", 1.3)})
        bpy.context.view_layer.update()
        m_eyes = bee.eye_objects(marigold)
        m_face = _bee_light(g, "marigold", marigold, sun)
        _glints(m_eyes, lambda out: (0.9 * out - 0.6 * fwd + 0.7 * UP - 0.35 * rt, 0.9 * out - 0.6 * fwd - 0.55 * UP + 0.3 * rt),
                g("glint_size", 0.18), 0.02, glint)                                 # in her own units: they shrink with her
        _key.update({"Marigold": marigold, "Marigold's face": m_eyes})
        STATS["marigold"] = dict(depth=d_m, scale=round(s_m, 3), face=st.pixel(m_face)[0].round().tolist(),
                                 ppu=round(st.k / d_m, 1))
        if only == "marigold":
            focus = float(m_face[1] - eye[1])
    _mem(g, "Marigold")

    # ---- Rafi, far off in the clover: crouched and still, his glass to his eye, watching Clover go
    if only in ("", "rafi"):
        side = "R"
        sc = g("glass_scale", 1.35)
        lens_r = props.GLASS_LENS_R * sc
        handle_l, handle_r = g("handle_length", 74.0), g("handle_radius", 6.4)
        reach = handle_l / 2 + props.GLASS_NECK + props.GLASS_RIM + lens_r
        rpose = child.named_pose("eye_lens", side=side, glass_reach=reach, handle_radius=handle_r)
        rface = dict(eye_open=1.0, lower_lid=0.2, brow_raise=0.45, brow_inner=0.3, smile=0.5, mouth_open=0.1, pupil=0.48)
        r_at = st.on_ground(g("rafi_x", 1300.0), g("rafi_depth", 2150.0))
        watch = st.at(g("clover_x", 2450.0), g("clover_y", 1004.0), st.k / g("clover_ppu", 148.0))
        rafi = child.make_child(coll, "summer", rpose, rface, lod=g("rafi_lod", 0), location=tuple(r_at),
                                rotation=g("rafi_turn", -12.0), name="Rafi", look_at=tuple(watch), lens_to=tuple(eye))
        glass = props.magnifying_glass(coll, lens_radius=lens_r, focal_length=100.0 * sc, handle_length=handle_l,
                                       handle_radius=handle_r)
        child.place_in_hand(rafi, side, glass)
        bpy.context.view_layer.update()
        rg = child.rig_of(rafi)
        Mr = np.array(rafi.matrix_world)
        _key.update({"Rafi's face": _proxy("key.rafi.head", apply(Mr, apply(rg.F["head"], HEAD_BALL))),
                     "Rafi's hand on the glass": _proxy("key.rafi.hand.R", apply(Mr, apply(rg.F["hand_R"], HAND_BOX))),
                     "Rafi's hand on his knee": _proxy("key.rafi.hand.L", apply(Mr, apply(rg.F["hand_L"], HAND_BOX))),
                     "Rafi's glass": glass})
        top = apply(Mr, apply(rg.F["head"], [0.0, 8.0, 100.0]))
        STATS["rafi"] = dict(head_top=st.pixel(top)[0].round().tolist(), feet=st.pixel(r_at)[0].round().tolist(),
                             lens=st.pixel(np.array(props.lens_object(glass).matrix_world.translation))[0].round().tolist())
        if only == "rafi":
            focus = float(r_at[1] - eye[1])
    _mem(g, "Rafi")

    # ---- the garden: clover from the lens back to Rafi, the lavender bed down the left, the tree at the far hedge
    if only in ("", "garden"):
        tree_at = st.on_ground(g("tree_x", 2120.0), g("tree_depth", 9000.0))
        faces = tree_at + np.array([-900.0, -3000.0, 0.0])                         # its entrance looks back down the garden
        bath_at = st.on_ground(g("bath_x", 3040.0), g("bath_depth", 5200.0))
        # the bed runs away from the camera down the left of the back page, its lawn side a line that closes on
        # the middle of the picture with distance
        bed_turn = g("bed_turn", 104.0)
        bed_at = np.array([g("bed_cx", -1060.0), g("bed_cy", 1900.0), 0.0])
        house_at = st.on_ground(g("house_x", 130.0), g("house_depth", 13200.0))
        layout = dataclasses.replace(
            garden.Layout(), extent=(-5600.0, -1500.0, 5600.0, g("far_edge", 9700.0)),
            tree=(float(tree_at[0]), float(tree_at[1])), tree_faces=(float(faces[0]), float(faces[1])),
            clover_patch=(0.0, 1300.0, g("patch_radius", 3400.0)),
            bed=(float(bed_at[0]), float(bed_at[1]), g("bed_half", 1700.0), g("bed_width", 450.0), bed_turn),
            birdbath=(float(bath_at[0]), float(bath_at[1])),
            house=(float(house_at[0]), float(house_at[1])), house_yaw=g("house_yaw", -20.0))
        view = garden.View(eye, eye + fwd * 100.0, lens=st.lens, aspect=W / H, shift_y=st.shift_y)
        without = str(g("without", "")).split("+")
        # the bed is planted here (_lavender), and the bean row is left out: from here its canes would stand as a
        # trellis right behind Clover's face
        include = [k for k in ("ground", "lawn", "clover", "flowers", "birdbath", "tree", "house", "hedge") if k not in without]
        clear = [(0.0, 0.0, g("clear", 420.0))]                                     # no dandelion right in front of the lens
        gd = garden.make_garden(season=g("season", "late_spring"), seed=g("seed", 1), view=view, layout=layout,
                                clear=clear, density=g("density", 1.0), near=0.0, include=include,
                                tree=dict(season="spring", height=g("tree_height", 1550.0), spread=g("tree_spread", 2500.0),
                                          petal_fall=0.0, canopy=g("canopy", 1.0), openness=g("openness", 0.72)))
        if gd.tree is not None:
            # the trunk and limbs sit in the crown's shade: lift them a little so they read from here
            _lift([bpy.data.materials[f"{gd.tree.name}.bark"]], g("tree_lift", 0.3))
            _key["the trunk"] = gd.tree.trunk
        if "bed" not in without:
            _lavender(g, st, coll, layout)
    else:
        kit.grid(2, 2, lambda u, v: np.stack([(u - 0.5) * 6e4, (v - 0.5) * 6e4, np.zeros_like(u)], -1)).to_object(
            "ground", material=kit.mat_soft("ground", "#5c7a3a", rough=0.95, spec=0.05))
    _mem(g, "the garden")

    # ---- the lens: sharp on Clover's face, and open just far enough that the far garden is `blur` pixels soft
    focus = focus or 18.0
    kit.depth_of_field(cam, focus, g("blur", 12.0) * focus / (2.0 * st.k))
    STATS["focus"] = round(focus, 2)
    print("stage:", STATS, flush=True)
    _mem(g, "the build")
    _census(g)


def key_objects():
    return dict(_key)
