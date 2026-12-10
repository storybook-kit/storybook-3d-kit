"""Compose in canvas pixels: where a pixel's ray goes, which world point lands on a pixel, where a pixel meets the ground.

A picture-book spread is planned in pixels (the words band, the fold strip, "Clover at x 2300"). These helpers turn
pixel positions into world positions for the scene camera, so a shot can say "put her 900 units in front of the
camera, on pixel (2300, 900)" and keep that true whatever the lens. Pixels are on the full canvas (y down), the same
frame `layout.check()` reports in. The camera must use a horizontal sensor fit (`core.camera` sets it).

`Level` plans a level camera as plain numbers before anything is built: a page gives each figure a pixel and a
depth (or a size in pixels), solves where it stands from them, and makes the scene camera from the same numbers. A
figure can be built at another depth on its own line of sight, scaled to draw the same (`stand_in`), and the lens
set by how soft the far distance is to be (`lens_radius`, `depth_at_blur`).
"""
import math

import bpy
import numpy as np

from . import core as kit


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


class Level:
    """A level camera as plain numbers: the eye at `eye`, looking along +Y with +Z up, so uprights stay upright and
    every plane square to the line of sight is drawn without distortion. A lens shift puts the vanishing point (where
    the line of sight meets the canvas) on pixel (centre, horizon): `horizon` is the row the eye's level lands on.
    Pixels are on the canvas `size` (W, H), y down; depth is distance along +Y from the eye.

    Give lens (mm, on a sensor `sensor` mm wide, fitted horizontally) or fov (the horizontal field of view in
    degrees), not both. centre defaults to the canvas's middle column, horizon to its middle row. k is the pixels per
    unit at depth 1: a unit across at depth d spans k / d pixels.

        view = frame.Level((0.0, 0.0, 62.0), (3200, 1600), fov=62.0, horizon=1090.0)
        at = view.point(2450.0, 1004.0, view.depth(148.0))      # on pixel (2450, 1004), 148 pixels to the unit
        cam = view.camera(clip=(0.5, 2e5))

    The canvas is the page's own (its SIZE), not the render's: a preview at another size sees the same picture."""

    def __init__(self, eye, size, lens=None, fov=None, horizon=None, centre=None, sensor=36.0):
        if (lens is None) == (fov is None):
            raise ValueError("Level: give one of lens and fov")
        self.eye = np.asarray(eye, np.float64)
        self.W, self.H = size
        self.sensor = float(sensor)
        t = math.tan(math.radians(fov) / 2) if fov is not None else sensor / 2 / lens     # half the width at depth 1
        self.lens = float(lens) if lens is not None else sensor / 2 / t
        self.fov = float(fov) if fov is not None else math.degrees(2 * math.atan(t))
        self.k = (self.W / 2) / t
        self.horizon = self.H / 2 if horizon is None else float(horizon)
        self.centre = self.W / 2 if centre is None else float(centre)

    @property
    def shift_x(self):
        """The camera's lens shift that puts the vanishing point on column `centre`."""
        return (self.W / 2 - self.centre) / self.W

    @property
    def shift_y(self):
        """The camera's lens shift that puts the horizon on row `horizon`."""
        return (self.horizon - self.H / 2) / self.W

    def ppu(self, depth):
        """Pixels per unit at a depth."""
        return self.k / depth

    def depth(self, ppu):
        """The depth at which one unit spans `ppu` pixels."""
        return self.k / ppu

    def column(self, px, depth):
        """The world x that lands on canvas column px at a depth."""
        return self.eye[0] + (px - self.centre) * depth / self.k

    def row(self, py, depth):
        """The world z that lands on canvas row py at a depth."""
        return self.eye[2] + (self.horizon - py) * depth / self.k

    def point(self, px, py, depth):
        """The world point at `depth` that lands on pixel (px, py). Arrays broadcast: (..., 3)."""
        x, y, z = np.broadcast_arrays(self.column(px, depth), self.eye[1] + np.asarray(depth, np.float64),
                                      self.row(py, depth))
        return np.stack([x, y, z], -1)

    def stand_in(self, px, py, ppu, depth):
        """Where and at what scale to build a thing that is to look `ppu` pixels to the unit on pixel (px, py), at
        `depth` instead of its true depth k / ppu: a thing scaled about the eye draws the same picture, so built
        nearer and smaller in proportion it reads as itself, only sharper under a lens focused nearer (or built
        farther and larger, softer). Returns (the point at `depth` on the pixel, the scale, depth * ppu / k)."""
        return self.point(px, py, depth), depth * ppu / self.k

    def lens_radius(self, focus, far):
        """The lens radius, in scene units, that with the focus at depth `focus` draws the far distance `far` pixels
        soft (core.depth_of_field takes it)."""
        return far * focus / (2.0 * self.k)

    def depth_at_blur(self, focus, far, blur):
        """The depth beyond `focus` at which a lens focused there, with the far distance `far` pixels soft
        (lens_radius), draws a thing `blur` pixels soft. Raises ValueError unless 0 <= blur < far."""
        if not 0.0 <= blur < far:
            raise ValueError(f"depth_at_blur: blur {blur} must be at least 0 and less than the far distance's {far}")
        return focus / (1.0 - blur / far)

    def on_ground(self, px, depth, z=0.0):
        """The point at height z (the ground by default), `depth` ahead, in canvas column px."""
        x, y, z = np.broadcast_arrays(self.column(px, depth), self.eye[1] + np.asarray(depth, np.float64),
                                      np.asarray(z, np.float64))
        return np.stack([x, y, z], -1)

    def pixel(self, points):
        """Canvas pixels and depths of world points: (2,) and a number for one point, (N, 2) and (N) for N."""
        d = np.asarray(points, np.float64) - self.eye
        x = self.centre + self.k * d[..., 0] / d[..., 1]
        y = self.horizon - self.k * d[..., 2] / d[..., 1]
        return np.stack([x, y], -1), d[..., 1]

    def camera(self, name="camera", clip=(0.1, 5000.0), collection=None):
        """The scene camera these numbers describe (core.camera, with the lens shift), made the scene's camera."""
        cam = kit.camera(name, tuple(self.eye), tuple(self.eye + [0.0, 100.0, 0.0]), lens=self.lens, sensor=self.sensor,
                         collection=collection, clip=clip)
        cam.data.shift_x, cam.data.shift_y = self.shift_x, self.shift_y
        return cam
