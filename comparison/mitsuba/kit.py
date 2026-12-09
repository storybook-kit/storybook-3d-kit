"""Shared look kit for the Mitsuba pictures: colours, materials, lights, procedural textures and the grade.

Nothing here knows about Clover or the garden; character.py and scene.py compose these.
"""
import numpy as np
import mitsuba as mi

import geometry as g


# ----------------------------------------------------------------------------------------------------------------
# colour
# ----------------------------------------------------------------------------------------------------------------

def lin(c):
    """'#rrggbb' or an sRGB triple (0..1) -> linear RGB numpy triple."""
    if isinstance(c, str):
        c = [int(c.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb_encode(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def rgb(c, scale=1.0):
    """A Mitsuba rgb spectrum from a hex string (sRGB) or a linear triple."""
    v = lin(c) if isinstance(c, str) else np.asarray(c, dtype=np.float64)
    return {"type": "rgb", "value": [float(x) * scale for x in v]}


def vcol():
    return {"type": "mesh_attribute", "name": "vertex_color"}


def bitmap(arr, wrap="clamp", filter="bilinear"):
    """A texture from a linear float array (H, W) or (H, W, 3)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return {"type": "bitmap", "bitmap": mi.Bitmap(a), "raw": True, "wrap_mode": wrap, "filter_type": filter}


# ----------------------------------------------------------------------------------------------------------------
# seeded noise (value noise, fractal), for textures and displacement
# ----------------------------------------------------------------------------------------------------------------

def _hash3(ix, iy, iz, seed):
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + iz.astype(np.int64) * 2147483647
         + seed * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF) / float(0xFFFFFF)


def noise3(P, seed=0):
    """Smooth value noise in 0..1 at points P (..., 3)."""
    P = np.asarray(P, dtype=np.float64)
    i = np.floor(P).astype(np.int64)
    f = P - i
    f = f * f * (3 - 2 * f)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (np.where(dx, f[..., 0], 1 - f[..., 0]) * np.where(dy, f[..., 1], 1 - f[..., 1])
                     * np.where(dz, f[..., 2], 1 - f[..., 2]))
                out = out + w * _hash3(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz, seed)
    return out


def fbm3(P, seed=0, octaves=4, gain=0.5, lac=2.0):
    P = np.asarray(P, dtype=np.float64)
    a, s, tot = 1.0, 0.0, 0.0
    for o in range(octaves):
        s = s + a * noise3(P * lac ** o, seed + 17 * o)
        tot += a
        a *= gain
    return s / tot


# ----------------------------------------------------------------------------------------------------------------
# materials
# ----------------------------------------------------------------------------------------------------------------

def skin(color, roughness=0.5, sheen=0.6, flatness=0.35, specular=0.4, clearcoat=0.0, sheen_tint=0.6):
    """Soft satin surface: the principled BSDF with its fake-subsurface 'flatness' and a sheen for a velvety edge."""
    return {"type": "principled", "base_color": color if isinstance(color, dict) else rgb(color),
            "roughness": roughness, "sheen": sheen, "sheen_tint": sheen_tint, "flatness": flatness,
            "specular": specular, "clearcoat": clearcoat, "clearcoat_gloss": 0.85}


def glossy(color, roughness=0.25, specular=0.6, clearcoat=0.6):
    return {"type": "principled", "base_color": color if isinstance(color, dict) else rgb(color),
            "roughness": roughness, "specular": specular, "clearcoat": clearcoat, "clearcoat_gloss": 0.95}


def eye(color):
    """A deep glossy eye: a dark painted iris under a mirror-smooth specular layer and a clear coat, so every
    light is a clean catchlight."""
    return {"type": "principled", "base_color": color if isinstance(color, dict) else rgb(color),
            "roughness": 0.04, "specular": 1.0, "clearcoat": 1.0, "clearcoat_gloss": 1.0, "flatness": 0.0}


def thin(color, trans=0.6, roughness=0.5, sheen=0.3):
    """Leaf, petal or blade: light passes through and glows on the far side."""
    return {"type": "principledthin", "base_color": color if isinstance(color, dict) else rgb(color),
            "diff_trans": trans, "roughness": roughness, "sheen": sheen, "sheen_tint": 0.5, "eta": 1.4}


def matte(color):
    return {"type": "twosided", "material": {"type": "diffuse",
                                             "reflectance": color if isinstance(color, dict) else rgb(color)}}


def fuzz(color, roughness=0.75, sheen=1.0):
    """Hair fibres as soft matte strands with a strong sheen (they catch rim light at their edges)."""
    return {"type": "principled", "base_color": color if isinstance(color, dict) else rgb(color),
            "roughness": roughness, "sheen": sheen, "sheen_tint": 0.8, "specular": 0.2}


# ----------------------------------------------------------------------------------------------------------------
# lights
# ----------------------------------------------------------------------------------------------------------------

def softbox(origin, target, size, radiance, up=(0, 1, 0)):
    """A rectangular area light at origin facing target; size = (width, height); radiance = linear triple."""
    w, h = (size, size) if np.isscalar(size) else size
    to_world = mi.ScalarTransform4f().look_at(origin=list(map(float, origin)), target=list(map(float, target)),
                                              up=list(up)).scale([w / 2, h / 2, 1])
    return {"type": "rectangle", "to_world": to_world,
            "emitter": {"type": "area", "radiance": rgb(np.asarray(radiance, dtype=np.float64))},
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0, 0, 0]}}}


def disc_light(origin, target, radius, radiance):
    to_world = mi.ScalarTransform4f().look_at(origin=list(map(float, origin)), target=list(map(float, target)),
                                              up=[0, 1, 0.001]).scale([radius, radius, 1])
    return {"type": "disk", "to_world": to_world,
            "emitter": {"type": "area", "radiance": rgb(np.asarray(radiance, dtype=np.float64))},
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0, 0, 0]}}}


def envmap(fn, height=64, scale=1.0):
    """An environment light from a function of direction: fn(d) -> linear RGB for unit directions d (..., 3).
    (Mitsuba's lat-long layout: the top row is +y; u = 0.5 is +z, 0.25 is +x.)"""
    h, w = height, 2 * height
    v, u = np.mgrid[0:h, 0:w]
    th = (v + 0.5) / h * np.pi
    ph = ((u + 0.5) / w) * 2 * np.pi
    d = np.stack([np.sin(th) * np.sin(ph), np.cos(th), -np.sin(th) * np.cos(ph)], -1)
    img = np.ascontiguousarray(np.clip(fn(d), 0, None), dtype=np.float32)
    return {"type": "envmap", "bitmap": mi.Bitmap(img), "scale": scale}


class Camera:
    """A look-at camera that can also say where a world point lands on the canvas (for layout checks)."""

    def __init__(self, origin, target, fov_x, width, height, up=(0, 1, 0)):
        self.o = np.asarray(origin, dtype=np.float64)
        self.t = np.asarray(target, dtype=np.float64)
        self.fov, self.w, self.h, self.up = float(fov_x), int(width), int(height), up
        self.f = g.unit(self.t - self.o)
        self.r = g.unit(np.cross(self.f, up))
        self.u = np.cross(self.r, self.f)

    def depth(self, P):
        return (np.asarray(P, dtype=np.float64) - self.o) @ self.f

    def project(self, P):
        """World points (..., 3) -> pixel x, pixel y (y down), depth along the view axis."""
        d = np.asarray(P, dtype=np.float64) - self.o
        z = d @ self.f
        k = (self.w / 2) / np.tan(np.radians(self.fov / 2))
        return self.w / 2 + k * (d @ self.r) / z, self.h / 2 - k * (d @ self.u) / z, z

    def box(self, P):
        x, y, _ = self.project(P)
        return float(x.min()), float(y.min()), float(x.max()), float(y.max())

    def sensor(self, aperture=0.0, focus=None, sampler="multijitter"):
        d = {"type": "thinlens" if aperture > 0 else "perspective", "fov": self.fov, "fov_axis": "x",
             "to_world": mi.ScalarTransform4f().look_at(origin=self.o.tolist(), target=self.t.tolist(), up=list(self.up)),
             "sampler": {"type": sampler},
             "film": {"type": "hdrfilm", "width": self.w, "height": self.h,
                      "rfilter": {"type": "gaussian", "stddev": 0.5}, "component_format": "float32"}}
        if aperture > 0:
            d["aperture_radius"] = float(aperture)
            d["focus_distance"] = float(self.depth(focus))
        return d


# ----------------------------------------------------------------------------------------------------------------
# the grade: exposure, a filmic curve, a little saturation, optional glow and vignette
# ----------------------------------------------------------------------------------------------------------------

def _curve(x, white=4.0):
    """Extended Reinhard with a gentle toe: linear scene values -> 0..1 display-linear."""
    x = np.maximum(x, 0.0)
    y = x * (1 + x / (white * white)) / (1 + x)
    return y * y * (3 - 2 * y) * 0.35 + y * 0.65          # a mild S for contrast


def _blur(img, radius):
    """Three box blurs (a near-Gaussian) with edge clamping; deterministic and numpy-only."""
    r = max(1, int(round(radius)))
    out = img.astype(np.float64)
    for _ in range(3):
        for axis in (0, 1):
            pad = [(0, 0)] * out.ndim
            pad[axis] = (r + 1, r)
            c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
            n = out.shape[axis]
            hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
            lo = np.take(c, np.arange(0, n), axis=axis)
            out = (hi - lo) / (2 * r + 1)
    return out


def grade(img, exposure=1.0, white=4.0, saturation=1.08, glow=0.0, glow_radius=0.012, glow_threshold=0.9,
          vignette=0.0, despeckle=True):
    """Linear render -> sRGB-encoded picture."""
    x = np.maximum(np.asarray(img, dtype=np.float64), 0.0) * exposure
    if despeckle:
        x = _despeckle(x)
    if glow > 0:
        lum = x @ np.array([0.2126, 0.7152, 0.0722])
        bright = x * np.clip((lum - glow_threshold) / max(glow_threshold, 1e-6), 0, 4)[..., None]
        bright = np.minimum(bright, 8.0)
        r = glow_radius * max(img.shape[:2])
        x = x + glow * (0.6 * _blur(bright, r) + 0.4 * _blur(bright, r * 3))
    y = _curve(x, white)
    lum = (y @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
    y = np.clip(lum + (y - lum) * saturation, 0, 1)
    if vignette > 0:
        h, w = y.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
        y = y * (1 - vignette * np.clip(r2 / 2, 0, 1) ** 1.5)[..., None]
    return srgb_encode(y).astype(np.float32)


def robust_mean(stack, k=4.0, floor=0.04):
    """Average render passes (N, H, W, 3) with fireflies pulled in: in each pixel, a pass brighter than k times the
    median pass (plus a small floor) is scaled down to that bound before averaging. Deterministic; where the passes
    agree it is the plain mean. It loses a little energy in pixels that are honestly rare-event bright (caustics),
    which is the same trade a path-space clamp makes."""
    w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    stack = np.maximum(np.nan_to_num(np.asarray(stack, dtype=np.float32), nan=0.0, posinf=0.0), 0.0)
    lum = stack @ w
    cap = k * np.median(lum, axis=0) + floor
    scale = np.minimum(1.0, cap[None] / np.maximum(lum, 1e-9))
    out = np.zeros(stack.shape[1:], dtype=np.float32)
    for i in range(len(stack)):
        out += stack[i] * scale[i][..., None]
    return out / len(stack)


def _despeckle(x, k=6.0):
    """Clamp isolated fireflies: a pixel much brighter than every one of its eight neighbours is pulled down to
    the brightest neighbour. Leaves real highlights (which are several pixels wide) alone."""
    lum = x @ np.array([0.2126, 0.7152, 0.0722])
    p = np.pad(lum, 1, mode="edge")
    h, w = lum.shape
    nb = np.stack([p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                   if (dx, dy) != (0, 0)])
    top = nb.max(0)
    hot = lum > np.maximum(k * top, 0.5)
    scale = np.where(hot, top / np.maximum(lum, 1e-9), 1.0)
    return x * scale[..., None]


def ungrade(target_linear, exposure=1.0, white=4.0, saturation=1.08):
    """The linear scene colour that `grade` (without glow or vignette) maps to the given display-linear colour
    (array (..., 3)): lets a backdrop be specified by the colour it must end up."""
    t = np.asarray(target_linear, dtype=np.float64)
    x = t.copy()
    for _ in range(300):
        y = _curve(x * exposure, white)
        l = (y @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
        y = np.clip(l + (y - l) * saturation, 1e-6, 1)
        x = x * (1 + 0.6 * (t / y - 1))
    return x
