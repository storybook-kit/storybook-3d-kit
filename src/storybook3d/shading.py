"""Changing what is already built: materials made darker, plainer, rescaled, lifted or cut to a window, and painted
shadow.

    shading.darken(mats["wax"], (0.30, 0.21, 0.14))
    shading.shade_by(mats["wax"])                         # once the objects are placed and the view layer updated:
    shading.paint_dark(objects, lambda p: shading.shadow_share(p, lamp, 20.0, [shading.Silhouette(pts)]), 0.8)

Built materials, changed in place:
  darken(material, rgb)                 its base colour multiplied by rgb
  scale_subsurface(material, share)     less subsurface scattering, or none
  rescale_materials(objects, k)         the lengths a material keeps in scene units, for a thing built k times its size
  lift(materials, amount)               a glow in its own colour, for what sits in shade (light.shade_lift gathers
                                        the materials of objects and collections and calls it)
  shade_by(material)                    darkened by a mesh attribute that paint_dark writes
Each changes the material datablock itself, not a copy: every object that uses the material changes with it, and a
second call adds to the first. A page that builds its own materials calls each once per material; a copy would only
rename the material and duplicate it.

Cut-ins, for a picture shown inside a window on the page (a flower as a bee sees it, in a cell of comb):
  cell_outline(apothem)                 a six-sided cell's outline, its corners rounded, as points
  seen_through(material, name, view, px, py, apothem)
                                        a copy of a material that shows only inside that cell round a canvas pixel

Painted shadow, for a shadow no lamp in the scene may throw (a lamp there would light what casts it far more than
what receives it):
  Occluder                                     what hides world points from an eye: hides(eye, points) -> (N,) bool
  Silhouette(points, cell)                     a small thing taken as flat: an Occluder (as is a comb face,
                                               sets.hive.Face)
  shadow_share(points, lamp, radius, things)   the share of a round lamp the occluders keep from world points
  paint_dark(objects, share, strength)         the attribute shade_by reads, written from a share function
  shade_under(ob, point, normal)               a vertex-coloured skin darkened where it goes under a surface

Every helper that changes something returns what it changed, and refuses, before changing anything, what it cannot
change.
"""
import math
from collections.abc import Iterable
from typing import Protocol, runtime_checkable

import bpy
import numpy as np

from . import core as kit

# ------------------------------------------------------------------------------------------------- built materials


def _principled(material, who):
    nodes = [n for n in material.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"] if material.node_tree else []
    if not nodes:
        raise ValueError(f"{who}: {material.name} has no Principled BSDF")
    return nodes


def darken(material, rgb):
    """Multiply a built material's base colour by `rgb` (linear, each 0..1 to darken): a Mix node set to multiply
    goes in front of the Base Color of its first Principled BSDF, whether that colour is a number or linked. The
    material is changed in place, so every object that uses it darkens, and a second call multiplies again (two
    calls of 0.5 make 0.25). Raises ValueError for a material with no Principled BSDF. Returns the material."""
    tree = material.node_tree
    base = _principled(material, "darken")[0].inputs["Base Color"]
    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    ins = {s.identifier: s for s in mix.inputs}
    ins["Factor_Float"].default_value = 1.0
    ins["B_Color"].default_value = (*rgb, 1.0)
    if base.links:
        tree.links.new(base.links[0].from_socket, ins["A_Color"])
    else:
        ins["A_Color"].default_value = tuple(base.default_value)
    tree.links.new(next(o for o in mix.outputs if o.identifier == "Result_Color"), base)
    return material


def scale_subsurface(material, share):
    """Multiply the Subsurface Weight of every Principled BSDF in a built material by `share` (0 turns subsurface
    scattering off: it costs render time and shows nothing on a thing a few pixels across). A linked weight is
    left as it is. The material is changed in place, so every object that uses it changes, and a second call
    multiplies again. Raises ValueError for a material with no Principled BSDF. Returns the material."""
    for n in _principled(material, "scale_subsurface"):
        if not n.inputs["Subsurface Weight"].links:
            n.inputs["Subsurface Weight"].default_value *= share
    return material


def rescale_materials(objects, k):
    """Materials keep some lengths in scene units: how far light travels under the skin (Subsurface Scale) and how
    deep a bump is (Bump Distance). For a thing built at k times its size, multiply those by k in every material on
    `objects` (each material once, in the order first met), so it looks as it does at its own size. A linked
    Subsurface Scale is left as it is.

    The materials are changed in place and a second call multiplies again, so call it once per thing. Raises
    ValueError, before changing anything, for a material that an object outside `objects` also holds in a material
    slot (that object would change size too: give the thing materials of its own), and when none of the materials
    has a Bump node or a Principled BSDF with an unlinked Subsurface Scale. Returns the materials rescaled."""
    objects = list(objects)
    inside = {ob.name for ob in objects}
    mats = []
    for ob in objects:
        for slot in ob.material_slots:
            m = slot.material
            if m is not None and m.node_tree is not None and m not in mats:
                mats.append(m)
    names = {m.name for m in mats}
    for ob in bpy.data.objects:
        if ob.name in inside:
            continue
        shared = sorted({s.material.name for s in ob.material_slots if s.material is not None} & names)
        if shared:
            raise ValueError(f"rescale_materials: '{shared[0]}' is also on '{ob.name}', which is not among the objects")
    done = []
    for m in mats:
        changed = False
        for n in m.node_tree.nodes:
            if n.type == "BUMP":
                n.inputs["Distance"].default_value *= k
                changed = True
            elif n.type == "BSDF_PRINCIPLED" and not n.inputs["Subsurface Scale"].is_linked:
                n.inputs["Subsurface Scale"].default_value *= k
                changed = True
        if changed:
            done.append(m)
    if not done:
        raise ValueError("rescale_materials: no material on the objects has a bump or a subsurface scale to rescale")
    return done


def _feed(tree, source, socket):
    """Link `source` (an input socket) into `socket`: what is linked into it, or its own value."""
    if source.is_linked:
        tree.links.new(source.links[0].from_socket, socket)
    else:
        v = source.default_value
        socket.default_value = tuple(v)[:len(socket.default_value)] if hasattr(v, "__len__") else v


def lift(materials, amount, who="lift"):
    """A painter's lift for something that sits in shade and must still read: every Principled BSDF in the
    materials emits its own base colour (what is linked into its base colour, when something is) at `amount` times
    that colour, as a broad bounce of light would show it. amount, above 0: the emission strength, a share of the
    base colour; at 1.0 the thing shows its own colour as fully as a sun lamp of strength pi shining square on it
    would (0.3 is about a sun of 0.94). Paint, not a lamp: each material is set not to be sampled as a light
    (emission_sampling "NONE"), so the lift costs nothing in noise or memory, and nothing is linked.

    A shader that already emits (the apple tree's ember glow, or an earlier lift) keeps that and the lift is added
    to it; its own glow is then not sampled as a light either. Each material is changed in place, so every object
    that uses it lifts, and a second call adds to the first (two lifts of 0.2 make one of 0.4). Raises ValueError,
    before changing anything, for an amount not above 0 or a material with no Principled BSDF in its node tree (node
    groups are not searched); `who` begins the message (a caller's own name). Returns the materials, as a list.
    light.shade_lift takes objects and collections."""
    mats = list(materials)
    if not amount > 0.0:
        raise ValueError(f"{who}: amount must be above 0, not {amount}")
    for m in mats:
        if not (m.node_tree and any(n.type == "BSDF_PRINCIPLED" for n in m.node_tree.nodes)):
            raise ValueError(f"{who}: material '{m.name}' has no Principled BSDF to lift")
    for m in mats:
        tree = m.node_tree
        for n in [n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"]:
            base, colour, strength = n.inputs["Base Color"], n.inputs["Emission Color"], n.inputs["Emission Strength"]
            if not strength.is_linked and strength.default_value == 0.0:
                _feed(tree, base, colour)
                strength.default_value = amount
                continue
            own, more, both = (tree.nodes.new("ShaderNodeVectorMath") for _ in range(3))
            own.operation, more.operation, both.operation = "SCALE", "SCALE", "ADD"
            _feed(tree, colour, own.inputs[0])
            _feed(tree, strength, own.inputs["Scale"])
            _feed(tree, base, more.inputs[0])
            more.inputs["Scale"].default_value = amount
            tree.links.new(own.outputs[0], both.inputs[0])
            tree.links.new(more.outputs[0], both.inputs[1])
            tree.links.new(both.outputs[0], colour)
            for link in list(strength.links):
                tree.links.remove(link)
            strength.default_value = 1.0
        m.cycles.emission_sampling = "NONE"
    return mats


def shade_by(material, instancer=False, attribute="dark"):
    """Let a built material be darkened from its geometry: the share `attribute` (0 none .. 1 black) of its surface
    turns black. The attribute is a point attribute of the mesh, or with instancer=True of the points that instance
    it (core.scatter); a thing that has none stays as it was. Write it with paint_dark. The material is changed in
    place, for every object that uses it; a second call puts a second darkening over the first. Raises ValueError
    for a material whose output has nothing in its Surface. Returns the material."""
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
    return material


# ------------------------------------------------------------------------------------------------- cut-ins


def cell_outline(apothem, n=240, power=8.0):
    """A six-sided cell's outline, a corner up and its corners rounded: n points (x right, z up) round the origin, on
    the curve where the `power`-norm of a point's distances along the cell's three axes (0, 60 and 120 degrees) equals
    `apothem`, its half width. The higher the power, the sharper the corners. seen_through cuts the same shape."""
    th = np.arange(n) * 2.0 * math.pi / n
    r = apothem / sum(np.abs(np.cos(th - a)) ** power for a in (0.0, math.pi / 3, 2 * math.pi / 3)) ** (1.0 / power)
    return np.stack([r * np.cos(th), r * np.sin(th)], 1)


def seen_through(material, name, view, px, py, apothem, power=8.0):
    """A copy of a built material, named `name`, that shows only inside a window on the canvas: the six-sided
    opening of cell_outline(apothem, power=power), `apothem` pixels in half width round canvas pixel (px, py), as the
    level camera `view` (a frame.Level) sees it. A point is kept when the line from it to the eye crosses the canvas
    inside the opening, whatever its depth, and is clear everywhere else (no picture, no shadow): what a cut-in shows
    ends at its frame. The copy is not sampled as a lamp, so what glows in it still shows and still lights what is
    near it by bounced light. The material itself is left as it was. Raises ValueError, before copying, for a
    material whose output has nothing in its Surface. Returns the copy."""
    tree = material.node_tree
    found = next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL"), None) if tree else None
    if found is None or not found.inputs["Surface"].links:
        raise ValueError(f"seen_through: {material.name} has no surface to cut")
    m = material.copy()
    m.name = name
    t = m.node_tree
    out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL")
    src = out.inputs["Surface"].links[0].from_socket

    def math_(op, a, b=None):
        n = t.nodes.new("ShaderNodeMath")
        n.operation = op
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, bpy.types.NodeSocket):
                t.links.new(v, n.inputs[i])
            else:
                n.inputs[i].default_value = float(v)
        return n.outputs[0]

    rel = t.nodes.new("ShaderNodeVectorMath")
    rel.operation = "SUBTRACT"
    t.links.new(t.nodes.new("ShaderNodeNewGeometry").outputs["Position"], rel.inputs[0])
    rel.inputs[1].default_value = tuple(float(c) for c in view.eye)
    sep = t.nodes.new("ShaderNodeSeparateXYZ")
    t.links.new(rel.outputs[0], sep.inputs[0])
    to_canvas = math_("DIVIDE", view.k / apothem, sep.outputs["Y"])     # pixels per unit at its depth, in half widths
    qx = math_("SUBTRACT", math_("MULTIPLY", sep.outputs["X"], to_canvas), (px - view.centre) / apothem)
    qz = math_("SUBTRACT", math_("MULTIPLY", sep.outputs["Z"], to_canvas), (view.horizon - py) / apothem)
    half, rest = math_("MULTIPLY", qx, 0.5), math_("MULTIPLY", qz, math.sqrt(0.75))
    total = None
    for d in (qx, math_("ADD", half, rest), math_("SUBTRACT", rest, half)):
        p = math_("POWER", math_("ABSOLUTE", d), power)
        total = p if total is None else math_("ADD", total, p)
    inside = math_("LESS_THAN", total, 1.0)
    clear = t.nodes.new("ShaderNodeBsdfTransparent")
    mix = t.nodes.new("ShaderNodeMixShader")
    t.links.new(inside, mix.inputs[0])
    t.links.new(clear.outputs[0], mix.inputs[1])
    t.links.new(src, mix.inputs[2])
    t.links.new(mix.outputs[0], out.inputs["Surface"])
    m.cycles.emission_sampling = "NONE"
    return m


# ------------------------------------------------------------------------------------------------- painted shadow


@runtime_checkable
class Occluder(Protocol):
    """What hides world points from an eye, for shadow_share. hides(eye, points): eye a world point (3,), points
    world points (N, 3); returns an (N,) bool array, True for each point the occluder stands between it and the
    eye. The eye is in front of the occluder, on the side it faces; a point between the eye and the occluder is
    not hidden."""

    def hides(self, eye, points) -> np.ndarray:
        ...


class Silhouette:
    """What a small thing hides, taken as flat: a raster of its skin's world points in the plane y = their mean,
    which faces an eye looking along +Y (frame.Level's camera, or a lamp beside it). cell: the raster's step in
    units; a gap of one cell between neighbouring points is closed. An Occluder. Raises ValueError with no points."""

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


def shadow_share(points, lamp, radius, things: Iterable[Occluder], samples=24):
    """For world points, the share (0..1) of a round lamp that the `things` keep from them: 0 in the light, 1 in
    full shadow, between the two in the soft edge. The lamp is a disc of `radius` units round `lamp`, in the x-z
    plane (facing along Y), sampled at `samples` points of an even spiral; it is not in the scene. things:
    Occluders (Silhouette, sets.hive.Face), each with the lamp in front of it."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    things = list(things)
    share = np.zeros(len(points))
    for i in range(samples):
        r, a = radius * math.sqrt((i + 0.5) / samples), i * 2.399963
        at = np.asarray(lamp, np.float64) + [r * math.cos(a), 0.0, r * math.sin(a)]
        hidden = np.zeros(len(points), bool)
        for thing in things:
            hidden |= thing.hides(at, points)
        share += hidden
    return share / samples


def paint_dark(objects, share, strength, attribute="dark"):
    """Write the darkening for shade_by into each mesh object of `objects` (for an instancer, per instance): strength
    times share(world points of its vertices), held to 0..0.9. Objects of other types and empty meshes are passed
    over. A mesh that already has `attribute` as a float point attribute has it overwritten (a second call replaces
    the first); one of another type or domain is replaced. Update the view layer first if the objects have just
    been placed. Returns the objects painted."""
    painted = []
    for ob in objects:
        if ob.type != "MESH" or not len(ob.data.vertices):
            continue
        dark = np.clip(strength * share(kit.mesh_points(ob)), 0.0, 0.9).astype(np.float32)
        attrs = ob.data.attributes
        a = attrs.get(attribute)
        if a is not None and (a.data_type, a.domain) != ("FLOAT", "POINT"):
            attrs.remove(a)
            a = None
        if a is None:
            a = attrs.new(attribute, "FLOAT", "POINT")
        a.data.foreach_set("value", dark)
        painted.append(ob)
    return painted


def shade_under(ob, point, normal, strength=0.8, soft=(-0.3, 1.2), attribute="col"):
    """Darken a vertex-coloured mesh (its colour attribute `attribute`, as a bee's skin) where it nears and goes under
    a surface given by a point of it and its outward normal: from soft[0] units (negative: above it) to fully at
    soft[1] units under it, where the colour is multiplied by 1 - strength. For what goes down into a hole the
    page's lamps shine straight into (a queen's abdomen laying into a cell). The colours are changed in place, so a
    second call darkens again. Raises ValueError for a mesh without that attribute. Returns the object."""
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
    return ob
