"""Compose in canvas pixels: where a pixel's ray goes, which world point lands on a pixel, where a pixel meets the ground.

A picture-book spread is planned in pixels (the words band, the fold strip, "Clover at x 2300"). These helpers turn
pixel positions into world positions for the scene camera, so a shot can say "put her 900 units in front of the
camera, on pixel (2300, 900)" and keep that true whatever the lens. Pixels are on the full canvas (y down), the same
frame `layout.check()` reports in. The camera must use a horizontal sensor fit (`core.camera` sets it).
"""
import math

import bpy
import numpy as np


def _canvas():
    r = bpy.context.scene.render
    return r.resolution_x, r.resolution_y


def basis(cam=None):
    """Camera position, forward, right and up as numpy vectors in world space."""
    cam = cam or bpy.context.scene.camera
    M = np.array(cam.matrix_world)
    R = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0)
    return M[:3, 3].copy(), -R[:, 2], R[:, 0], R[:, 1]


def _tan(cam):
    d = cam.data
    return d.sensor_width / 2.0 / d.lens


def ray(px, py, cam=None, size=None):
    """Origin and unit direction of the ray through canvas pixel (px, py)."""
    cam = cam or bpy.context.scene.camera
    W, H = size or _canvas()
    o, f, r, u = basis(cam)
    t = _tan(cam)
    sx, sy = cam.data.shift_x, cam.data.shift_y
    x = ((px - W / 2) / (W / 2) + 2 * sx) * t
    y = ((H / 2 - py) / (W / 2) + 2 * sy) * t
    d = f + r * x + u * y
    return o, d / np.linalg.norm(d)


def to_world(px, py, depth, cam=None, size=None):
    """The world point `depth` units in front of the camera (along its forward axis) that lands on pixel (px, py)."""
    cam = cam or bpy.context.scene.camera
    o, d = ray(px, py, cam, size)
    _, f, _, _ = basis(cam)
    return o + d * (depth / float(d @ f))


def on_plane(px, py, z=0.0, cam=None, size=None):
    """Where the ray through pixel (px, py) meets the horizontal plane at height z; None if it never does."""
    o, d = ray(px, py, cam, size)
    if abs(d[2]) < 1e-9:
        return None
    s = (z - o[2]) / d[2]
    return None if s <= 0 else o + d * s


def to_pixel(points, cam=None, size=None):
    """Canvas pixels (N x 2) and depths (N) of world points."""
    cam = cam or bpy.context.scene.camera
    W, H = size or _canvas()
    o, f, r, u = basis(cam)
    t = _tan(cam)
    p = np.asarray(points, float).reshape(-1, 3) - o
    z = p @ f
    x = (p @ r) / z / t - 2 * cam.data.shift_x
    y = (p @ u) / z / t - 2 * cam.data.shift_y
    return np.stack([W / 2 + x * (W / 2), H / 2 - y * (W / 2)], -1), z


def size_at(depth, pixels, cam=None, size=None):
    """World length that spans `pixels` across the canvas at `depth` in front of the camera."""
    cam = cam or bpy.context.scene.camera
    W, _ = size or _canvas()
    return pixels / (W / 2) * _tan(cam) * depth


def depth_for(world_length, pixels, cam=None, size=None):
    """Depth at which an object `world_length` long spans `pixels` across the canvas."""
    cam = cam or bpy.context.scene.camera
    W, _ = size or _canvas()
    return world_length * (W / 2) / (pixels * _tan(cam))


def lens_for(fov_deg, sensor=36.0):
    """Focal length in mm for a horizontal field of view."""
    return sensor / 2.0 / math.tan(math.radians(fov_deg) / 2.0)
