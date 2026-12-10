"""Outdoor light by time of day (a painted sky with a sun glow, haze and clouds, a sun lamp, a soft fill, and haze
over distance), and the lamps a page aims itself.

    rig = light.outdoor("late_morning", sun_azimuth=235.0)

Presets: "early_morning", "late_morning", "midday", "sunset", "autumn_afternoon" (PRESETS; every value can be
overridden by keyword). Each call makes:
  the world   a gradient from the horizon colour to the zenith, a warm glow round the sun, a haze band at the
              horizon, and clouds from shader noise (deterministic: fixed seed offset, no time). The camera sees it
              as painted; everything else is lit by it at `sky_light` times that strength.
  '<name>.sun'    a sun lamp with the preset's colour, strength and softness (angle), in the direction given by
                  sun_azimuth (a compass bearing in degrees: 0 is +Y, 90 is +X, 180 is -Y) and the elevation.
  '<name>.fill'   a faint shadowless sun from the opposite side at the sky's colour, lifting the shadow side.
  haze        distance haze for the materials that ask for it: add_haze(material) mixes a material toward the
              horizon colour with distance from the camera (camera rays only), so far hedges and the house sit back.

Clouds and the words band: `cloud_band` = (lowest, highest) elevation in degrees where clouds may appear. A spread
keeps its words band calm by setting the highest elevation below the band (frame.ray gives the elevation of a pixel).

Lamps a page aims itself, each set by what arrives on its axis, in the sun lamp's units (sun=) or as a share of a
bright studio key (studio=, as sets.hive.LIGHT's levels):
  lamp(name, at, to, color, size=, sun= or studio=, spread=)   a soft disc lamp
  spot(name, at, to, color, sun= or studio=, cone=)             a spot lamp that lights only what is inside its cone
The two take the same arguments in the same places. spread (lamp) and cone (spot) both say how wide the light
opens, in degrees: a disc lamp's spread fades its edge, a spot's cone cuts it.
  shade_lift(targets, amount)   no lamp: something that sits in shade and must still read (a trunk under its own
                                crown) glows a little in its own colour
Neither lamp is linked to objects. Linked lamps gave two different pictures from one build across fresh processes,
and tools/deliver.py refuses a page that has any: a page keeps a lamp off what it must not light by where the lamp
stands, how wide it opens and how far it is (its light falls off with the square of the distance). lift(objects,
toward), a shadowless sun linked to the objects it lifts, is the older way to lift a trunk; pages use shade_lift.

Painted shadow, for a shadow no lamp in the scene may throw (a lamp there would light what casts it far more than
what receives it):
  shadow_share(points, lamp, radius, things)   the share of a round lamp that occluders keep from world points;
                                               occluders are anything with hides(eye, points): a Silhouette, or a
                                               comb face (sets.hive.Face)
  shade_by(material) and paint_dark(objects, share, strength)   a material darkened by a mesh attribute, and the
                                               attribute written from a share function
  shade_under(ob, point, normal)               a vertex-coloured skin darkened where it goes under a surface
"""
import math
from types import SimpleNamespace

import bpy
import numpy as np

from . import core as kit
from .core import Nodes, lin

PRESETS = {
    "early_morning": dict(
        elevation=14.0, sun_color=(1.0, 0.78, 0.55), sun_strength=4.0, sun_angle=5.0,
        sky=[(0.0, "#f8e3cb"), (0.22, "#c9dcf0"), (0.55, "#8fb8ea"), (1.0, "#5b8fd8")],
        glow="#ffd9a4", glow_amount=0.55, sky_light=0.9, fill_color=(0.72, 0.80, 1.0), fill=0.10,
        haze="#f1e5d8", haze_density=3.0e-5, clouds=0.30, cloud_lit="#fff3e2", cloud_shade="#c4c0d3", exposure=0.25),
    "late_morning": dict(
        elevation=44.0, sun_color=(1.0, 0.93, 0.80), sun_strength=3.9, sun_angle=3.0,
        sky=[(0.0, "#d9e9f7"), (0.25, "#a5c9f1"), (0.6, "#6ea5ea"), (1.0, "#3f7fd9")],
        glow="#fff3da", glow_amount=0.25, sky_light=0.85, fill_color=(0.80, 0.88, 1.0), fill=0.08,
        haze="#dfe9f4", haze_density=1.6e-5, clouds=0.35, cloud_lit="#ffffff", cloud_shade="#c6d1e3"),
    "midday": dict(
        elevation=68.0, sun_color=(1.0, 0.97, 0.90), sun_strength=4.2, sun_angle=2.5,
        sky=[(0.0, "#d2e5f8"), (0.25, "#98c1f2"), (0.6, "#5f9cec"), (1.0, "#2f72d6")],
        glow="#ffffff", glow_amount=0.15, sky_light=0.9, fill_color=(0.82, 0.90, 1.0), fill=0.12,
        haze="#dbe7f5", haze_density=1.2e-5, clouds=0.40, cloud_lit="#ffffff", cloud_shade="#c9d4e6"),
    "sunset": dict(
        elevation=5.0, sun_color=(1.0, 0.52, 0.26), sun_strength=3.8, sun_angle=9.0,
        sky=[(0.0, "#ffd08a"), (0.16, "#f4a983"), (0.42, "#c391b3"), (0.72, "#7679bd"), (1.0, "#44589f")],
        glow="#ffb45c", glow_amount=0.9, sky_light=1.1, fill_color=(0.55, 0.60, 0.95), fill=0.14,
        haze="#f1bd92", haze_density=2.5e-5, clouds=0.45, cloud_lit="#ffd2a2", cloud_shade="#8e7fb2", exposure=0.4),
    "autumn_afternoon": dict(
        elevation=24.0, sun_color=(1.0, 0.80, 0.52), sun_strength=3.8, sun_angle=4.0,
        sky=[(0.0, "#f4e5c8"), (0.22, "#cfdcea"), (0.58, "#8eb4e0"), (1.0, "#4f86cf")],
        glow="#ffe2aa", glow_amount=0.5, sky_light=0.9, fill_color=(0.78, 0.84, 1.0), fill=0.08,
        haze="#efe1c5", haze_density=2.2e-5, clouds=0.30, cloud_lit="#fff4e0", cloud_shade="#c9c4c9", exposure=0.4),
}
HAZE_GROUP = "kit.haze"
# watts per square unit of distance for a studio level of 1 (lamp(studio=1) at D units is a disc lamp of STUDIO * D**2
# watts): on the lamp's axis that is a sun lamp of strength STUDIO / pi, about 6.4
STUDIO = 20.0
# how much of the sky's colour its light on the scene keeps (the camera still sees the full colour): below 1, white
# things in shade stay a cool white instead of going blue
SKY_LIGHT_SATURATION = 0.55


def to_sun(azimuth, elevation):
    """Unit vector toward the sun for a compass bearing (0 is +Y, 90 is +X) and an elevation, both in degrees."""
    a, e = math.radians(azimuth), math.radians(elevation)
    return np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])


# ------------------------------------------------------------------------------------------------- haze over distance


def haze_group():
    """The shared node group every hazed material reads: outputs Fac (how much haze at this distance, camera rays
    only) and Color. It does nothing until outdoor() sets its density."""
    ng = bpy.data.node_groups.get(HAZE_GROUP)
    if ng:
        return ng
    ng = bpy.data.node_groups.new(HAZE_GROUP, "ShaderNodeTree")
    ng.interface.new_socket(name="Fac", in_out="OUTPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket(name="Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    N = Nodes(ng)
    out = N.new("NodeGroupOutput")
    dens = N.new("ShaderNodeValue", name="density", label="density")
    dens.outputs[0].default_value = 0.0
    most = N.new("ShaderNodeValue", name="most", label="most")
    most.outputs[0].default_value = 0.85
    col = N.new("ShaderNodeRGB", name="color", label="color")
    dist = N.new("ShaderNodeCameraData").outputs["View Distance"]
    fac = N.math("SUBTRACT", 1.0, N.math("EXPONENT", N.math("MULTIPLY", N.math("MULTIPLY", dist, dens.outputs[0]), -1.0)))
    fac = N.math("MULTIPLY", N.math("MINIMUM", fac, most.outputs[0]), N.new("ShaderNodeLightPath").outputs["Is Camera Ray"])
    ng.links.new(fac, out.inputs["Fac"])
    ng.links.new(col.outputs[0], out.inputs["Color"])
    return ng


def set_haze(color, density, most=0.85):
    """color: linear RGBA as the camera should see fully hazed distance; density per unit of distance."""
    ng = haze_group()
    ng.nodes["density"].outputs[0].default_value = density
    ng.nodes["most"].outputs[0].default_value = most
    ng.nodes["color"].outputs[0].default_value = color


def _emits(tree, seen=None):
    """Whether a node tree emits light: an Emission node, or a Principled BSDF with emission, in it or in any node
    group it uses."""
    seen = set() if seen is None else seen
    if tree.name in seen:
        return False
    seen.add(tree.name)
    for n in tree.nodes:
        if n.type == "EMISSION":
            return True
        if n.type == "BSDF_PRINCIPLED":
            s = n.inputs["Emission Strength"]
            if s.is_linked or s.default_value > 0.0:
                return True
        if n.type == "GROUP" and n.node_tree is not None and _emits(n.node_tree, seen):
            return True
    return False


def add_haze(material):
    """Make a finished material fade toward the haze colour with distance from the camera. Returns the material.

    The haze is drawn as emission, and Cycles would otherwise count every hazed triangle as a lamp to sample: a garden
    full of them then costs far more memory and time for light the haze barely gives. So a material that emitted
    nothing before is set not to be sampled as a light (emission_sampling "NONE"); its haze still shows to the camera
    and to bounced rays. A material with its own emission, in its nodes or in a node group it uses, keeps Cycles'
    default. The check sees the material as it is when hazed, so call add_haze once the material is finished."""
    tree = material.node_tree
    out = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
    if not out.inputs["Surface"].links or tree.nodes.get("kit.haze.mix"):
        return material
    if not _emits(tree):
        material.cycles.emission_sampling = "NONE"
    src = out.inputs["Surface"].links[0].from_socket
    grp = tree.nodes.new("ShaderNodeGroup")
    grp.node_tree = haze_group()
    em = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(grp.outputs["Color"], em.inputs["Color"])
    mix = tree.nodes.new("ShaderNodeMixShader")
    mix.name = "kit.haze.mix"
    tree.links.new(grp.outputs["Fac"], mix.inputs[0])
    tree.links.new(src, mix.inputs[1])
    tree.links.new(em.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], out.inputs["Surface"])
    return material


def lift(objects, toward, strength=1.0, color=(1.0, 0.95, 0.88), name="lift", collection=None):
    """A painter's lift for something that sits in shade and must still read (a trunk under its own crown): a broad
    sun lamp without shadows that lights only `objects` (a list of objects, or a collection such as a tree's
    '<name>.wood'). toward: the direction from the objects to the lamp; strength is in the sun lamp's units.
    Returns the lamp. It is a linked lamp, and linked lamps gave two different pictures from one build across fresh
    processes (HONEY-07), so tools/deliver.py refuses a page that uses it: a page uses shade_lift, which lifts with a
    little emission in the thing's own materials and links nothing."""
    coll = objects if isinstance(objects, bpy.types.Collection) else kit.receivers_collection(f"{name}.receivers", objects)
    ob = kit.sun_light(name, toward, strength, color, 40.0, collection, receivers=coll)
    ob.data.use_shadow = False
    ob.data.specular_factor = 0.0
    return ob


def _materials(targets):
    """The materials of `targets` (see shade_lift), each once, in the order first met."""
    if isinstance(targets, (bpy.types.Material, bpy.types.Object, bpy.types.Collection)):
        targets = [targets]
    out = []
    for t in targets:
        if isinstance(t, bpy.types.Material):
            found = [t]
        elif isinstance(t, bpy.types.Object):
            found = [slot.material for slot in t.material_slots if slot.material is not None]
        elif isinstance(t, bpy.types.Collection):
            found = _materials(sorted(t.all_objects, key=lambda o: o.name))
        else:
            raise TypeError(f"shade_lift: {t!r} is not a material, an object or a collection")
        for m in found:
            if m not in out:
                out.append(m)
    return out


def _feed(tree, source, socket):
    """Link `source` (an input socket) into `socket`: what is linked into it, or its own value."""
    if source.is_linked:
        tree.links.new(source.links[0].from_socket, socket)
    else:
        v = source.default_value
        socket.default_value = tuple(v)[:len(socket.default_value)] if hasattr(v, "__len__") else v


def shade_lift(targets, amount):
    """A painter's lift for something that sits in shade and must still read (a trunk under its own crown): every
    Principled BSDF in the targets' materials emits its own base colour (what is linked into its base colour, when
    something is) at `amount` times that colour, as a broad bounce of light would show it. amount, above 0: the
    emission strength, a share of the base colour; at 1.0 the thing shows its own colour as fully as a sun lamp of
    strength pi shining square on it would (0.3 is about a sun of 0.94). Paint, not a lamp: each
    material is set not to be sampled as a light (emission_sampling "NONE"), so the lift costs nothing in noise or
    memory, and nothing is linked.

    targets: a material, an object (its material slots), a collection (the materials of all its objects, its child
    collections' included, such as a tree's '<name>.wood'), or a list of these. Each material is lifted once, in the
    order first met; a collection's objects are taken by name. Every object that shares a lifted material lifts too.
    A shader that already emits (the apple tree's ember glow, or an earlier lift) keeps that and the lift is added
    to it; its own glow is then not sampled as a light either. A second call on a material adds to the first (two
    lifts of 0.2 make one of 0.4). Raises ValueError, before changing anything, for an amount not above 0 or a
    material with no Principled BSDF in its node tree (node groups are not searched). Returns the materials lifted."""
    if not amount > 0.0:
        raise ValueError(f"shade_lift: amount must be above 0, not {amount}")
    mats = _materials(targets)
    for m in mats:
        if not (m.node_tree and any(n.type == "BSDF_PRINCIPLED" for n in m.node_tree.nodes)):
            raise ValueError(f"shade_lift: material '{m.name}' has no Principled BSDF to lift")
    for m in mats:
        tree = m.node_tree
        for n in [n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"]:
            base, colour, strength = n.inputs["Base Color"], n.inputs["Emission Color"], n.inputs["Emission Strength"]
            if not strength.is_linked and strength.default_value == 0.0:
                _feed(tree, base, colour)
                strength.default_value = amount
                continue
            own, lift, both = (tree.nodes.new("ShaderNodeVectorMath") for _ in range(3))
            own.operation, lift.operation, both.operation = "SCALE", "SCALE", "ADD"
            _feed(tree, colour, own.inputs[0])
            _feed(tree, strength, own.inputs["Scale"])
            _feed(tree, base, lift.inputs[0])
            lift.inputs["Scale"].default_value = amount
            tree.links.new(own.outputs[0], both.inputs[0])
            tree.links.new(lift.outputs[0], both.inputs[1])
            tree.links.new(both.outputs[0], colour)
            for link in list(strength.links):
                tree.links.remove(link)
            strength.default_value = 1.0
        m.cycles.emission_sampling = "NONE"
    return mats


# ------------------------------------------------------------------------------------------------- lamps a page aims


def _on_axis(at, to, sun, studio, point):
    """A lamp's power in watts for what arrives at `to` on its axis (see lamp and spot); point: a point or spot
    lamp rather than a disc."""
    if (sun is None) == (studio is None):
        raise ValueError("give one of sun and studio: what arrives on the lamp's axis, in one of the two units")
    level = sun if sun is not None else studio
    if not level > 0.0:
        raise ValueError(f"what arrives on the lamp's axis must be above 0, not {level}")
    d = np.asarray(at, np.float64) - np.asarray(to, np.float64)
    dd = float(d @ d)
    if dd == 0.0:
        raise ValueError("a lamp cannot stand on the point it is aimed at")
    # a disc lamp of P watts gives on its axis what a sun lamp of P / (pi D**2) gives, a point or spot lamp what a
    # disc lamp of P / 4 gives (Cycles 5.3, measured against a sun lamp on a white plane)
    if studio is not None:
        return (4.0 * STUDIO * dd * studio) if point else (STUDIO * dd * studio)
    return (4.0 * math.pi * dd * sun) if point else (sun * math.pi * dd)


def lamp(name, at, to, color=(1.0, 1.0, 1.0), *, size, sun=None, studio=None, spread=180.0, glossy=True, specular=1.0,
         camera=False, collection=None):
    """A soft disc lamp `size` units across at `at`, aimed at `to`, set by what arrives at `to` on its axis. Give one
    of:
      sun     in the sun lamp's units: what a sun lamp of this strength gives a surface square to it (a disc lamp of
              sun * pi * D**2 watts, D units off);
      studio  a share of a bright studio key, as sets.hive.LIGHT's levels are (STUDIO * D**2 * studio watts; a level
              of 1 is a sun of about 6.4).
    spread: how wide the light opens, in degrees, above 0 and up to 180 (spot's cone is the same idea). Cycles keeps a disc lamp's power when its spread narrows, which makes it brighter on its axis by
    tan(s) / (tan(s) - s) for half the spread s (about 54 times at 27 degrees); the power is divided by that, so what
    arrives on the axis does not depend on the spread (within 4 % down to 27 degrees, measured). glossy: whether
    shiny surfaces see the lamp (its highlight and its image); specular: the lamp's specular factor; camera: whether
    the camera sees its disc (Blender's default for a lamp: no). Not linked to objects (see the module docstring).
    Returns the lamp object."""
    if not 0.0 < spread <= 180.0:
        raise ValueError(f"spread must lie in (0, 180] degrees, not {spread}")
    power = _on_axis(at, to, sun, studio, point=False)
    h = math.radians(spread) / 2.0
    gain = 1.0 if spread > 179.0 else math.tan(h) / (math.tan(h) - h)
    ob = kit.area_light(name, tuple(float(v) for v in at), tuple(float(v) for v in to), size, power / gain, color,
                        collection=collection, spread=spread, specular=specular, glossy=glossy)
    ob.visible_camera = camera
    return ob


def spot(name, at, to, color=(1.0, 1.0, 1.0), *, sun=None, studio=None, cone=30.0, blend=0.5, soft=0.0, glossy=True,
         specular=1.0, camera=False, collection=None):
    """A spot lamp at `at` aimed at `to` that lights only what is inside its cone, `cone` degrees across with its
    edge faded over the share `blend` of it (cone above 0 and up to 180, as lamp's spread; blend from 0 to 1), set by
    what arrives at `to` on its axis in the units lamp() takes: sun
    (a spot of 4 pi D**2 sun watts, D units off) or studio (4 STUDIO D**2 studio watts). A point or spot lamp of P
    watts gives on its axis what a disc lamp of P / 4 gives. soft: the lamp's radius in units (the softness of its
    shadows). glossy, specular, camera: as lamp() takes them.

    Cycles masks every ray from the lamp's sphere by its own angle to the axis, so the radius blurs the cone: at the
    distance D only what is within D tan(cone / 2) - soft of the axis gets the whole lamp, and the light ends at
    D tan(cone / 2) + soft. A lamp whose radius is as large as its cone's reach lights its target with a share of
    what was asked and spills far outside the cone. Not linked to objects (see the module docstring). Returns the
    lamp object."""
    if not 0.0 < cone <= 180.0:
        raise ValueError(f"cone must lie in (0, 180] degrees, not {cone}")
    if not 0.0 <= blend <= 1.0:
        raise ValueError(f"blend must lie in [0, 1], not {blend}")
    if soft < 0.0:
        raise ValueError(f"soft must not be below 0, not {soft}")
    ob = kit.spot_light(name, tuple(float(v) for v in at), tuple(float(v) for v in to),
                        _on_axis(at, to, sun, studio, point=True), color, cone, blend, soft, collection, specular, glossy)
    ob.visible_camera = camera
    return ob


# ------------------------------------------------------------------------------------------------- painted shadow


class Silhouette:
    """What a small thing hides, taken as flat: a raster of its skin's world points in the plane y = their mean,
    which faces an eye looking along +Y (frame.Level's camera, or a lamp beside it). cell: the raster's step in
    units; a gap of one cell between neighbouring points is closed."""

    def __init__(self, points, cell=0.5):
        p = np.asarray(points, np.float64).reshape(-1, 3)
        if not len(p):
            raise ValueError("Silhouette: no points")
        self.y, self.cell = float(p[:, 1].mean()), cell
        self.x0, self.z0 = float(p[:, 0].min()) - 2 * cell, float(p[:, 2].min()) - 2 * cell
        mask = np.zeros((int(np.ptp(p[:, 0]) / cell) + 6, int(np.ptp(p[:, 2]) / cell) + 6), bool)
        mask[((p[:, 0] - self.x0) / cell).astype(np.int64), ((p[:, 2] - self.z0) / cell).astype(np.int64)] = True
        grown = mask.copy()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            grown |= np.roll(np.roll(mask, di, 0), dj, 1)
        self.mask = grown

    def hides(self, eye, points):
        """True for the world points the thing keeps from `eye` (an eye in front of its plane, at smaller y): the
        line from the eye meets the raster before it reaches the point."""
        eye = np.asarray(eye, np.float64)
        d = np.asarray(points, np.float64).reshape(-1, 3) - eye
        t = (self.y - eye[1]) / np.maximum(d[:, 1], 1e-9)
        hit = eye + d * t[:, None]
        i = np.floor((hit[:, 0] - self.x0) / self.cell).astype(np.int64)
        j = np.floor((hit[:, 2] - self.z0) / self.cell).astype(np.int64)
        ok = (t > 0) & (t < 0.999) & (i >= 0) & (j >= 0) & (i < self.mask.shape[0]) & (j < self.mask.shape[1])
        return ok & self.mask[np.where(ok, i, 0), np.where(ok, j, 0)]


def shadow_share(points, lamp, radius, things, samples=24):
    """For world points, the share (0..1) of a round lamp that the `things` keep from them: 0 in the light, 1 in
    full shadow, between the two in the soft edge. The lamp is a disc of `radius` units round `lamp`, in the x-z
    plane (facing along Y), sampled at `samples` points of an even spiral; it is not in the scene. things: anything
    with hides(eye, points) -> bool mask (Silhouette, sets.hive.Face)."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    share = np.zeros(len(points))
    for i in range(samples):
        r, a = radius * math.sqrt((i + 0.5) / samples), i * 2.399963
        at = np.asarray(lamp, np.float64) + [r * math.cos(a), 0.0, r * math.sin(a)]
        hidden = np.zeros(len(points), bool)
        for thing in things:
            hidden |= thing.hides(at, points)
        share += hidden
    return share / samples


def shade_by(material, instancer=False, attribute="dark"):
    """Let a built material be darkened from its geometry: the share `attribute` (0 none .. 1 black) of its surface
    turns black. The attribute is a point attribute of the mesh, or with instancer=True of the points that instance
    it (core.scatter); a thing that has none stays as it was. Write it with paint_dark. Refuses a material whose
    output has nothing in its Surface."""
    tree = material.node_tree
    out = next((n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None) if tree else None
    if out is None or not out.inputs["Surface"].links:
        raise ValueError(f"shade_by: {material.name} has no surface to darken")
    surface = out.inputs["Surface"]
    share = tree.nodes.new("ShaderNodeAttribute")
    share.attribute_type, share.attribute_name = ("INSTANCER" if instancer else "GEOMETRY"), attribute
    black = tree.nodes.new("ShaderNodeBsdfDiffuse")
    black.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(share.outputs["Fac"], mix.inputs[0])
    tree.links.new(surface.links[0].from_socket, mix.inputs[1])
    tree.links.new(black.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], surface)


def paint_dark(objects, share, strength, attribute="dark"):
    """Write the darkening for shade_by into each mesh object of `objects` (for an instancer, per instance): strength
    times share(world points of its vertices), held to 0..0.9. Objects of other types and empty meshes are passed
    over. Update the view layer first if they have just been placed."""
    for ob in objects:
        if ob.type != "MESH" or not len(ob.data.vertices):
            continue
        dark = np.clip(strength * share(kit.mesh_points(ob)), 0.0, 0.9).astype(np.float32)
        ob.data.attributes.new(attribute, "FLOAT", "POINT").data.foreach_set("value", dark)


def shade_under(ob, point, normal, strength=0.8, soft=(-0.3, 1.2), attribute="col"):
    """Darken a vertex-coloured mesh (its colour attribute `attribute`, as a bee's skin) where it nears and goes under
    a surface given by a point of it and its outward normal: from soft[0] units (negative: above it) to fully at
    soft[1] units under it, where the colour is multiplied by 1 - strength. For what goes down into a hole the
    page's lamps shine straight into (a queen's abdomen laying into a cell)."""
    data = ob.data.attributes.get(attribute) if ob.type == "MESH" else None
    if data is None:
        raise ValueError(f"shade_under: {ob.name} has no colour attribute '{attribute}'")
    co = kit.mesh_points(ob)
    depth = (np.asarray(point, np.float64) - co) @ kit.unit(normal)
    keep = 1.0 - strength * kit.smoothstep(soft[0], soft[1], depth)
    col = np.empty(len(co) * 4, np.float32)
    data.data.foreach_get("color", col)
    col = col.reshape(-1, 4)
    col[:, :3] *= keep[:, None].astype(np.float32)
    data.data.foreach_set("color", col.ravel())


# ------------------------------------------------------------------------------------------------- the sky


def sky(stops, sun_dir, glow, glow_amount, ground, horizon_haze, clouds, cloud_lit, cloud_shade, cloud_band,
        cloud_seed, cloud_scale, view, light, light_saturation):
    """The painted sky as the scene's world. See outdoor() for the parameters."""
    w = bpy.data.worlds.new("sky")
    N = Nodes(w.node_tree)
    d = N.new("ShaderNodeVectorMath", operation="NORMALIZE",
              inputs={0: N.new("ShaderNodeTexCoord").outputs["Generated"]}).outputs[0]
    sep = N.new("ShaderNodeSeparateXYZ", inputs={0: d})
    z = sep.outputs["Z"]
    up = N.math("MAXIMUM", z, 0.0)
    col = N.ramp(N.math("POWER", up, 0.5), [(p, lin(c)) for p, c in stops], "EASE")
    # haze band hugging the horizon, and the ground below it
    col = N.mix(N.math("MULTIPLY", N.math("EXPONENT", N.math("MULTIPLY", up, -14.0)), 0.55), col, lin(horizon_haze))
    # glow round the sun: a broad warm wash and a tighter halo
    sd = tuple(float(v) for v in sun_dir)
    c = N.math("MAXIMUM", N.new("ShaderNodeVectorMath", operation="DOT_PRODUCT", inputs={0: d, 1: sd}).outputs["Value"], 0.0)
    g = N.math("ADD", N.math("MULTIPLY", N.math("POWER", c, 6.0), 0.5), N.math("MULTIPLY", N.math("POWER", c, 60.0), 0.9))
    col = N.mix(N.math("MULTIPLY", g, glow_amount, clamp=True), col, lin(glow))
    if clouds > 0:
        # clouds on a flat layer overhead: project the view direction onto it, so they shrink toward the horizon
        inv = N.math("DIVIDE", 1.0, N.math("ADD", up, 0.10))
        uv = N.new("ShaderNodeCombineXYZ", inputs={0: N.math("MULTIPLY", sep.outputs["X"], inv),
                                                    1: N.math("MULTIPLY", sep.outputs["Y"], inv),
                                                    2: 3.7 + 11.3 * cloud_seed})
        s = 0.55 * cloud_scale
        body = N.noise(s, 5.0, 0.55, vector=uv.outputs[0])
        off = N.new("ShaderNodeVectorMath", operation="ADD",
                    inputs={0: uv.outputs[0], 1: (sd[0] * 0.35, sd[1] * 0.35, 0.0)}).outputs[0]
        toward = N.noise(s, 5.0, 0.55, vector=off)
        broad = N.noise(s * 0.3, 1.0, 0.5, vector=uv.outputs[0])
        dens = N.math("ADD", body, N.math("MULTIPLY", N.math("SUBTRACT", broad, 0.5), 0.5))
        th = 0.66 - 0.22 * clouds
        alpha = N.smooth(dens, th, th + 0.13)
        lo, hi = (math.sin(math.radians(v)) for v in cloud_band)
        band = N.math("MULTIPLY", N.smooth(z, lo, lo + 0.035), N.math("SUBTRACT", 1.0, N.smooth(z, hi - 0.05, hi)))
        alpha = N.math("MULTIPLY", alpha, band)
        lit = N.smooth(N.math("SUBTRACT", body, toward), -0.10, 0.12)
        cc = N.mix(lit, lin(cloud_shade), lin(cloud_lit))
        cc = N.mix(N.math("MULTIPLY", N.math("EXPONENT", N.math("MULTIPLY", up, -9.0)), 0.6), cc, lin(horizon_haze))
        col = N.mix(N.math("MULTIPLY", alpha, 0.92), col, cc)
    col = N.mix(N.math("SUBTRACT", 1.0, N.smooth(z, -0.06, 0.0)), col, lin(ground))
    seen = N.new("ShaderNodeBackground", inputs={"Color": col, "Strength": view})
    # what the sky lights the scene with is paler than what the camera sees of it, so white things in shade stay
    # white (a cool white) instead of going blue
    pale = N.new("ShaderNodeHueSaturation", inputs={"Saturation": light_saturation, "Color": col}).outputs[0]
    lit_bg = N.new("ShaderNodeBackground", inputs={"Color": pale, "Strength": view * light})
    cam = N.new("ShaderNodeLightPath").outputs["Is Camera Ray"]
    mix = N.new("ShaderNodeMixShader", inputs={0: cam, 1: lit_bg.outputs[0], 2: seen.outputs[0]})
    o = N.new("ShaderNodeOutputWorld")
    N.set(o, "Surface", mix.outputs[0])
    bpy.context.scene.world = w
    return w


def outdoor(preset="late_morning", sun_azimuth=235.0, sun_elevation=None, strength=1.0, cloud_band=(3.0, 40.0),
            cloud_seed=0, cloud_scale=1.0, ground="#56683c", exposure=None, look=True, collection=None,
            name="outdoor", **overrides):
    """Set up outdoor light for a time of day and return a namespace (sun, fill, world, to_sun, values).

    preset: a key of PRESETS. sun_azimuth: compass bearing of the sun in degrees (0 is +Y, 90 is +X, 180 is -Y, 270
    is -X); sun_elevation overrides the preset's. strength scales the sun, the fill and the sky's light together.
    cloud_band: lowest and highest elevation (degrees) where clouds may show; cloud_seed picks another sky of clouds;
    cloud_scale sizes them. ground: the colour below the horizon (it lights undersides). exposure, look: the view
    transform is set to Khronos PBR Neutral unless look=False, at this exposure (None: the preset's own; the low-sun
    presets expose up a little, as a camera would).
    overrides: any preset value: elevation, sun_color, sun_strength, sun_angle (softness, degrees), sky (gradient
    stops [(0..1, '#hex')] from horizon to zenith), glow, glow_amount, sky_light (the sky's light on the scene
    relative to how bright the camera sees it), sky_light_saturation (default SKY_LIGHT_SATURATION; 1 lights the
    scene with the sky's full colour), fill_color, fill (relative to the sun), haze, haze_density (per unit), clouds
    (0 none .. 1 heavy), cloud_lit, cloud_shade.
    exposure=0.0 with sky_light_saturation=1.0 gives the light of the kit's first commit: the sky's full colour,
    and no exposure for a low sun.
    """
    v = dict(sky_light_saturation=SKY_LIGHT_SATURATION, exposure=0.0)
    v.update(PRESETS[preset])
    unknown = sorted(set(overrides) - set(v))
    if unknown:
        raise TypeError(f"outdoor(): unknown settings {unknown}")
    v.update(overrides)
    if sun_elevation is not None:
        v["elevation"] = sun_elevation
    if look:
        kit.look("Khronos PBR Neutral", exposure=v["exposure"] if exposure is None else exposure)
    sun_dir = to_sun(sun_azimuth, v["elevation"])
    world = sky(v["sky"], sun_dir, v["glow"], v["glow_amount"], ground, v["haze"], v["clouds"], v["cloud_lit"],
                v["cloud_shade"], cloud_band, cloud_seed, cloud_scale, 1.0, v["sky_light"] * strength,
                v["sky_light_saturation"])
    sun = kit.sun_light(f"{name}.sun", sun_dir, v["sun_strength"] * strength, v["sun_color"], v["sun_angle"], collection)
    fill = kit.sun_light(f"{name}.fill", to_sun(sun_azimuth + 180.0, 38.0), v["sun_strength"] * v["fill"] * strength,
                         v["fill_color"], 30.0, collection)
    fill.data.use_shadow = False
    fill.data.specular_factor = 0.0
    set_haze(lin(v["haze"]), v["haze_density"])
    return SimpleNamespace(sun=sun, fill=fill, world=world, to_sun=sun_dir, values=v)
