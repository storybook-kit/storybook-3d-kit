"""The picture-book canvas: where the fold, the words and the trim are, and a check that key objects keep clear.

A spread is one 2:1 picture across two pages. Three areas must stay free of anything that matters:
  the fold strip, a band either side of the centre line (the gutter in print, the cut between pages on screen);
  the words band, a calm strip at the top (or bottom) of both pages where the text is set afterwards;
  the edge margin, inside every outer edge (the trim).
A shot names its key objects (faces, hands, the hero flower) and the words position; check() projects each object
through the scene camera and reports which areas it enters, so composition is checked by numbers, not only by eye.
"""
from dataclasses import dataclass

import bpy
import numpy as np


@dataclass(frozen=True)
class Canvas:
    width: int = 3200
    height: int = 1600
    fold: float = 0.04       # half-width of the fold strip, as a fraction of the spread's width
    margin: float = 0.04     # edge margin, as a fraction of the height
    words: float = 0.30      # depth of the words band, as a fraction of the height

    def fold_strip(self):
        c, h = self.width / 2, self.fold * self.width
        return (c - h, 0, c + h, self.height)

    def words_band(self, where="top"):
        d = self.words * self.height
        return (0, 0, self.width, d) if where == "top" else (0, self.height - d, self.width, self.height)

    def inside_margin(self):
        m = self.margin * self.height
        return (m, m, self.width - m, self.height - m)


SPREAD = Canvas()


def project(points, camera=None, canvas=SPREAD):
    """World points (N x 3) to canvas pixels (N x 2, y down) and depth in front of the camera (N)."""
    scene = bpy.context.scene
    cam = camera or scene.camera
    dg = bpy.context.evaluated_depsgraph_get()
    P = np.array(cam.calc_matrix_camera(dg, x=canvas.width, y=canvas.height))
    V = np.array(cam.matrix_world.inverted())
    pts = np.asarray(points, float).reshape(-1, 3)
    cs = np.c_[pts, np.ones(len(pts))] @ V.T
    clip = cs @ P.T
    ndc = clip[:, :2] / clip[:, 3:4]
    xy = np.c_[(ndc[:, 0] * 0.5 + 0.5) * canvas.width, (0.5 - ndc[:, 1] * 0.5) * canvas.height]
    return xy, -cs[:, 2]


def object_points(ob, depsgraph=None):
    """World-space vertices of an object (evaluated, so modifiers count), or its bounding box for non-meshes."""
    dg = depsgraph or bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    M = np.array(ev.matrix_world)
    try:
        me = ev.to_mesh()
    except RuntimeError:
        me = None
    if me is not None and len(me.vertices):
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        co = co.reshape(-1, 3)
    else:
        if me is not None:
            ev.to_mesh_clear()
        co = np.array([tuple(c) for c in ev.bound_box])
    return co @ M[:3, :3].T + M[:3, 3]


def box(obs, camera=None, canvas=SPREAD):
    """Canvas-pixel bounding box (x0, y0, x1, y1) of one object or several (children included), in front of the
    camera only; None when nothing is in front."""
    if not isinstance(obs, (list, tuple)):
        obs = [obs]
    allobs = []
    for o in obs:
        allobs.append(o)
        allobs.extend(o.children_recursive)
    pts = [object_points(o) for o in allobs if o.type in {"MESH", "CURVES", "CURVE", "SURFACE", "META"}]
    if not pts:
        return None
    xy, z = project(np.concatenate(pts), camera, canvas)
    xy = xy[z > 0]
    if not len(xy):
        return None
    return (float(xy[:, 0].min()), float(xy[:, 1].min()), float(xy[:, 0].max()), float(xy[:, 1].max()))


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def check(key_objects, words="top", camera=None, canvas=SPREAD, fold=True):
    """key_objects: {label: object or [objects]}. Returns (boxes, problems): every key object's pixel box, and one
    line per area it enters (fold strip, words band, outside the edge margin). fold=False for a single page."""
    boxes, problems = {}, []
    inner = canvas.inside_margin()
    for label, obs in key_objects.items():
        b = box(obs, camera, canvas)
        boxes[label] = None if b is None else [round(v) for v in b]
        if b is None:
            problems.append(f"{label}: not in front of the camera")
            continue
        if fold and _overlap(b, canvas.fold_strip()):
            problems.append(f"{label}: in the fold strip (x {b[0]:.0f}-{b[2]:.0f})")
        if words and _overlap(b, canvas.words_band(words)):
            problems.append(f"{label}: in the {words} words band (y {b[1]:.0f}-{b[3]:.0f})")
        if b[0] < inner[0] or b[1] < inner[1] or b[2] > inner[2] or b[3] > inner[3]:
            problems.append(f"{label}: inside the edge margin")
    return boxes, problems
