"""Painted catchlights for the cast's eyes.

A real catchlight is the mirror image of a lamp or of the bright sky in the cornea. A picture-book face draws it: a
white spot high on each eye toward the light and a smaller one on the far side, the same in both eyes, so the eyes
read alive under any light. Lighting the eyes instead takes a lamp aimed at them alone, which means light linking,
and across fresh processes linked lamps gave two different pictures from one build (on one test page: 7 of 18).

    made = glints(bee.eye_objects(clover), camera=cam.location, light=sun_dir, size=0.17)
    made = glints(child.eye_objects(rafi), camera=lens_centre, light=key_dir, size=3.7, lift=0.16)

The big glint sits where a mirror highlight of the light would: on each cornea, where its surface faces halfway
between the camera and the light. When that is more than `most` degrees off the line to the camera (a light behind
or beside the face), it is drawn in to `most` degrees, so the glint stays on the eye's face. The small glint sits on
the other side of the line to the camera, `small_in` times as far from it as the big one (0.8), and `small` times as
wide (0.42). Glints cast no shadow and are an emission that
Cycles does not sample as a lamp, so they cost nothing in noise or memory.

A page that wants its glints somewhere else (from a light that is not one direction, or the same place in every
eye of a crowd) aims them itself with aimed_glints(), which takes a function of each cornea's outward axis and centre.

A cornea is a sphere about its object's origin (the bee's and the child's both are): its surface faces the
direction from the origin. Call glints() or aimed_glints() after the cast is posed and placed, as they read the
corneas' world frames.
"""
import math

import bpy
import numpy as np

from .. import core as kit
from ..core import unit

WHITE = (1.0, 0.98, 0.94)


def material(strength=3.0, color=WHITE, name=None):
    """The glints' white: an emission of `strength` seen as it is whatever the light, and not sampled as a lamp. One
    material per strength and colour, made once, named 'kit.glint.<strength>.<colour>' or `name`, and returned
    again when asked for again. Raises ValueError when a material called `name` is already made and is not an
    emission of this strength and colour."""
    if name is not None and bpy.data.materials.get(name) is not None:
        _same_glint(bpy.data.materials[name], strength, color)
    name = name or "kit.glint.{:g}.{}".format(strength, "".join(f"{c:.3f}" for c in color))
    m = bpy.data.materials.get(name)
    if m is None:
        m, N = kit.material(name)
        white = N.new("ShaderNodeEmission", inputs={"Color": (*color, 1.0), "Strength": strength})
        N.output(white.outputs[0])
        m.cycles.emission_sampling = "NONE"
    return m


def _same_glint(m, strength, color):
    """Raise ValueError unless material m is one emission of `strength` and `color` (to float32's precision)."""
    em = [n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeEmission"] if m.node_tree else []
    if len(em) != 1:
        raise ValueError(f"eyes.material: '{m.name}' is already made, and is not a glint's emission")
    have_s, have_c = em[0].inputs["Strength"].default_value, tuple(em[0].inputs["Color"].default_value)[:3]
    if abs(have_s - strength) > 1e-6 * max(1.0, abs(strength)) or any(abs(a - b) > 1e-6 for a, b in zip(have_c, color)):
        raise ValueError(f"eyes.material: '{m.name}' is already made with strength {have_s:g} and colour "
                         f"{tuple(round(c, 4) for c in have_c)}, not {strength:g} and {tuple(color)}")


def spot(cornea, toward, size, mat, name, lift=0.02):
    """One painted catchlight on `cornea` where its surface faces `toward` (a direction in the cornea's own space):
    an oval `size` across and `lift` clear of the surface, in the cornea's units, lying along the surface. Returns
    the object, a child of the cornea."""
    co = np.empty(len(cornea.data.vertices) * 3)
    cornea.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    d = unit(toward)
    at = co[np.argmax(unit(co) @ d)]
    near = co[np.linalg.norm(co - at, axis=1) < 1.2 * size]
    n = np.linalg.svd(near - near.mean(0))[2][2] if len(near) >= 6 else unit(at)     # the surface's normal there
    n = n if n @ d > 0 else -n
    oval = kit.uv_sphere((0.5 * size, 0.4 * size, 0.02 * size), 24, 10)
    ob = oval.to_object(name, None, cornea, mat, matrix=kit.frame(at + n * lift, kit.basis_from(n, (1.0, 0.0, 0.0))))
    ob.visible_shadow = False
    return ob


def directions(eye, camera, light, most=45.0, small_in=0.8):
    """The world directions, from an eye's centre, of its big and small glints: (big, small), as glints() places
    them with the same `most` and `small_in`. eye and camera are world points, light a world direction toward the
    light. See the module docstring."""
    v = unit(np.asarray(camera, np.float64) - np.asarray(eye, np.float64))
    h = unit(v + unit(np.asarray(light, np.float64)))
    side = h - (h @ v) * v
    if np.linalg.norm(side) < 1e-9:                         # the light is behind the camera: the glint high on the eye
        side = np.array([0.0, 0.0, 1.0]) - v[2] * v
        side = side if np.linalg.norm(side) > 1e-9 else np.array([1.0, 0.0, 0.0])
    side = unit(side)
    off = min(math.acos(float(np.clip(h @ v, -1.0, 1.0))), math.radians(most))
    big = math.cos(off) * v + math.sin(off) * side
    lo = small_in * off
    return big, math.cos(lo) * v - math.sin(lo) * side


def glints(corneas, camera, light, size, small=0.42, lift=0.02, strength=3.0, most=45.0, small_in=0.8):
    """A big and a small painted catchlight on each cornea (see the module docstring). corneas: cornea objects
    (bee.eye_objects or child.eye_objects); camera: the world point the eyes are seen from (the camera, or the lens
    they are seen through); light: a world direction toward the key light; size: the big glint's width in the
    cornea's units (about 0.17 for a bee, 3.7 for Rafi); lift: its height above the surface, in the same units;
    most and small_in: as directions() takes them.
    Returns the glint objects, two per cornea, named '<cornea>.glint' and '<cornea>.glint.small'."""
    bpy.context.view_layer.update()                                     # the corneas' world frames, current
    mat = material(strength)
    made = []
    for ob in corneas:
        M = np.array(ob.matrix_world)
        R = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0)
        big, lo = directions(M[:3, 3], camera, light, most, small_in)
        made.append(spot(ob, big @ R, size, mat, f"{ob.name}.glint", lift))
        made.append(spot(ob, lo @ R, small * size, mat, f"{ob.name}.glint.small", lift))
    return made


def aimed_glints(corneas, aim, size, mat, small=0.42, lift=0.02, name="glint"):
    """Two painted glints on each cornea, aimed by the caller instead of from a camera and a light (glints): aim(out,
    at) gives the world directions of the big glint and the small one, neither needing unit length, for a cornea
    whose outward axis is `out` (world, unit length) and whose centre is `at`. The small one is `small` times as
    wide. Both are in material `mat` (material()), `lift` off the surface (spot), and named '<cornea>.<name>' and
    '<cornea>.<name>.small'. Returns them, two per cornea in the corneas' order."""
    bpy.context.view_layer.update()                                     # the corneas' world frames, current
    made = []
    for ob in corneas:
        M = np.array(ob.matrix_world)
        R = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0)
        big, lo = aim(R[:, 2], M[:3, 3].copy())
        made.append(spot(ob, unit(big) @ R, size, mat, f"{ob.name}.{name}", lift))
        made.append(spot(ob, unit(lo) @ R, small * size, mat, f"{ob.name}.{name}.small", lift))
    return made
