"""Storybook kit for Blender (bpy) + Cycles: colour, mesh builders, shader-node helpers, materials, lights, worlds.

Everything here is deterministic: geometry is built with numpy from explicit numbers or a caller's seeded generator,
and no operator that depends on UI state is used. Nothing in this module knows about Clover or the garden.
"""
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

# ------------------------------------------------------------------------------------------------- colour


def lin(hexstr, alpha=1.0):
    """'#rrggbb' (sRGB) -> linear RGBA tuple, as shader inputs expect."""
    h = hexstr.lstrip("#")
    out = []
    for i in (0, 2, 4):
        c = int(h[i:i + 2], 16) / 255.0
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return (*out, alpha)


def lin3(hexstr):
    return np.array(lin(hexstr)[:3], np.float32)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ------------------------------------------------------------------------------------------------- transforms


def rot(axis, deg):
    """3x3 rotation matrix (numpy) about 'x', 'y', 'z' or an arbitrary axis vector."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if isinstance(axis, str):
        return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]],
                         "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                         "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis], np.float64)
    u = np.asarray(axis, np.float64)
    u = u / np.linalg.norm(u)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def frame(origin=(0, 0, 0), R=None):
    """4x4 numpy matrix from an origin and a 3x3 rotation (columns are the local axes)."""
    M = np.eye(4)
    if R is not None:
        M[:3, :3] = R
    M[:3, 3] = origin
    return M


def apply(M, pts):
    pts = np.asarray(pts, np.float64)
    return pts @ M[:3, :3].T + M[:3, 3]


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def basis_from(z, x_hint=(1, 0, 0)):
    """Right-handed 3x3 basis whose third column is z and whose first is as close to x_hint as possible."""
    z = unit(z)
    x = np.asarray(x_hint, np.float64)
    x = x - z * np.dot(x, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0.0, 1.0, 0.0]) - z * z[1]
    x = unit(x)
    return np.stack([x, np.cross(z, x), z], axis=1)


def to_matrix(M):
    return Matrix([[float(v) for v in row] for row in M])


# ------------------------------------------------------------------------------------------------- geometry container


class Geo:
    """Vertices + quads + triangles + per-vertex attributes; cheap to merge and transform before becoming a mesh."""

    def __init__(self, verts, quads=None, tris=None, attrs=None):
        self.verts = np.asarray(verts, np.float64).reshape(-1, 3)
        self.quads = np.zeros((0, 4), np.int64) if quads is None else np.asarray(quads, np.int64).reshape(-1, 4)
        self.tris = np.zeros((0, 3), np.int64) if tris is None else np.asarray(tris, np.int64).reshape(-1, 3)
        self.attrs = attrs or {}

    def transformed(self, M):
        return Geo(apply(M, self.verts), self.quads, self.tris, dict(self.attrs))

    def with_attr(self, name, value):
        """Constant (float, or 3/4 components) or per-vertex attribute."""
        v = np.asarray(value, np.float32)
        if v.ndim == 0 or (v.ndim == 1 and len(v) != len(self.verts)):
            v = np.broadcast_to(v, (len(self.verts),) + v.shape).copy()
        self.attrs[name] = v
        return self

    def area(self, weight=None):
        t = self.triangles()
        v = self.verts
        a = 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
        return float((a * (np.asarray(weight)[t].mean(1) if weight is not None else 1.0)).sum())

    def triangles(self):
        q = self.quads
        return np.concatenate([self.tris, q[:, [0, 1, 2]], q[:, [0, 2, 3]]]) if len(q) else self.tris

    @staticmethod
    def merge(geos):
        geos = [g for g in geos if g is not None and len(g.verts)]
        off = np.cumsum([0] + [len(g.verts) for g in geos])
        # sorted: a set of strings iterates in a different order in each process, and a mesh's attribute order is
        # part of the build
        names = sorted(set(geos[0].attrs).intersection(*(g.attrs for g in geos)))
        return Geo(np.concatenate([g.verts for g in geos]),
                   np.concatenate([g.quads + o for g, o in zip(geos, off)]),
                   np.concatenate([g.tris + o for g, o in zip(geos, off)]),
                   {n: np.concatenate([g.attrs[n] for g in geos]) for n in names})

    def normals(self):
        """Area-weighted vertex normals."""
        t = self.triangles()
        v = self.verts
        fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        n = np.zeros_like(v)
        for k in range(3):
            np.add.at(n, t[:, k], fn)
        return unit(n)

    def to_object(self, name, collection=None, parent=None, material=None, smooth=True, matrix=None):
        me = bpy.data.meshes.new(name)
        nq, nt = len(self.quads), len(self.tris)
        me.vertices.add(len(self.verts))
        me.vertices.foreach_set("co", self.verts.astype(np.float32).ravel())
        me.loops.add(nq * 4 + nt * 3)
        me.loops.foreach_set("vertex_index", np.concatenate([self.quads.ravel(), self.tris.ravel()]).astype(np.int32))
        me.polygons.add(nq + nt)
        me.polygons.foreach_set("loop_start", np.concatenate([np.arange(nq) * 4, nq * 4 + np.arange(nt) * 3]).astype(np.int32))
        me.update(calc_edges=True)
        for n, a in self.attrs.items():
            a = np.asarray(a, np.float32)
            if a.ndim == 1:
                me.attributes.new(n, "FLOAT", "POINT").data.foreach_set("value", a)
            elif a.shape[1] == 3:
                me.attributes.new(n, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", a.ravel())
            else:
                me.attributes.new(n, "FLOAT_COLOR", "POINT").data.foreach_set("color", a.ravel())
        if smooth:
            me.shade_smooth()
        if material is not None:
            me.materials.append(material)
        return add_object(name, me, collection, parent, matrix)


def add_object(name, data, collection=None, parent=None, matrix=None):
    ob = bpy.data.objects.new(name, data)
    (collection or bpy.context.scene.collection).objects.link(ob)
    if parent is not None:
        ob.parent = parent
    if matrix is not None:
        ob.matrix_local = to_matrix(matrix) if isinstance(matrix, np.ndarray) else matrix
    return ob


def empty(name, collection=None, parent=None, matrix=None):
    return add_object(name, None, collection, parent, matrix)


def with_children(root):
    """An object and everything parented under it, at any depth: the root first."""
    return [root] + list(root.children_recursive)


def mesh_points(ob):
    """World positions (N, 3) of a mesh object's vertices, from its matrix_world: update the view layer first if it
    has just been placed or parented."""
    if ob.type != "MESH":
        raise ValueError(f"mesh_points: {ob.name} is a {ob.type} object, not a mesh")
    co = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", co)
    return apply(np.array(ob.matrix_world, np.float64), co.reshape(-1, 3))


# ------------------------------------------------------------------------------------------------- primitives


def fib_sphere(n):
    """n directions spread evenly over the unit sphere (a Fibonacci spiral, pole to pole), as an (n, 3) array."""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    a = i * math.pi * (3 - math.sqrt(5))
    return np.stack([r * np.cos(a), r * np.sin(a), z], 1)


def height_on(geo, xy, reach):
    """The top of a Geo over the point xy = (x, y) of its own space: the highest vertex within `reach` of it across
    (in x and y), or, with none that close, the height of the nearest one. Where a foot or a mouth meets a lumpy
    surface built as a Geo (a flower head)."""
    d = np.hypot(geo.verts[:, 0] - xy[0], geo.verts[:, 1] - xy[1])
    near = geo.verts[d < reach, 2]
    return float(near.max()) if len(near) else float(geo.verts[np.argmin(d), 2])


def uv_sphere(radii=1.0, segments=24, rings=12):
    r = np.broadcast_to(np.asarray(radii, np.float64), (3,))
    th = np.linspace(0, np.pi, rings + 1)[1:-1]
    ph = np.arange(segments) * 2 * np.pi / segments
    ring = np.stack([np.outer(np.sin(th), np.cos(ph)), np.outer(np.sin(th), np.sin(ph)),
                     np.repeat(np.cos(th)[:, None], segments, 1)], -1).reshape(-1, 3)
    verts = np.concatenate([[[0, 0, 1]], ring, [[0, 0, -1]]]) * r
    i = 1 + np.arange(rings - 2)[:, None] * segments + np.arange(segments)[None, :]
    j = 1 + np.arange(rings - 2)[:, None] * segments + (np.arange(segments)[None, :] + 1) % segments
    quads = np.stack([i, i + segments, j + segments, j], -1).reshape(-1, 4)
    a = 1 + np.arange(segments)
    b = 1 + (np.arange(segments) + 1) % segments
    last = len(verts) - 1
    base = 1 + (rings - 2) * segments
    tris = np.concatenate([np.stack([np.zeros_like(a), a, b], -1),
                           np.stack([np.full_like(a, last), base + (b - 1), base + (a - 1)], -1)])
    return Geo(verts, quads, tris)


def grid(nu, nv, fn):
    """Open (nu x nv) quad sheet; fn(u, v) with u, v in [0, 1] (arrays) returns (..., 3). Stores u, v as 'uvw'."""
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    P = fn(u, v).reshape(-1, 3)
    i = (np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1)[None, :]).ravel()
    quads = np.stack([i, i + nv, i + nv + 1, i + 1], -1)
    uvw = np.stack([u.ravel(), v.ravel(), np.zeros(u.size)], -1)
    return Geo(P, quads, attrs={"uvw": uvw.astype(np.float32)})


def tube(path, radius, sides=10, ref=(0, 0, 1), round_start=True, round_end=True):
    """Sweep a circle (or an ellipse) along a polyline.

    radius: scalar, (N,) or (N, 2); with two columns the first is the half-width along the frame's side axis (the
    one closest to `ref`) and the second the half-thickness. Ends are closed with a small dome. Stores the
    normalised arc length as attribute 'along'.
    """
    P = np.asarray(path, np.float64)
    n = len(P)
    R = np.asarray(radius, np.float64)
    if R.ndim == 0:
        R = np.full(n, float(R))
    if R.ndim == 1:
        R = np.stack([R, R], 1)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    T = unit(np.gradient(P, axis=0))
    # parallel-transported frame
    N = np.zeros_like(P)
    nrm = np.asarray(ref, np.float64) - T[0] * np.dot(ref, T[0])
    if np.linalg.norm(nrm) < 1e-6:
        nrm = np.cross(T[0], [1.0, 0.0, 0.0])
    N[0] = unit(nrm)
    for i in range(1, n):
        v = N[i - 1] - T[i] * np.dot(N[i - 1], T[i])
        N[i] = unit(v)
    B = np.cross(T, N)

    def dome(i, sign):
        k = 4
        t = np.linspace(0, 1, k + 1)[1:]
        pts = P[i] + sign * T[i] * (np.sin(t * np.pi / 2) * R[i].min())[:, None]
        rr = R[i][None, :] * np.cos(t * np.pi / 2)[:, None]
        return pts, np.maximum(rr, 1e-4), np.full(k, s[i])

    Pc, Rc, Sc, Nc, Bc = [P], [R], [s], [N], [B]
    if round_start:
        p, r, ss = dome(0, -1)
        Pc.insert(0, p[::-1]); Rc.insert(0, r[::-1]); Sc.insert(0, ss)
        Nc.insert(0, np.repeat(N[:1], len(p), 0)); Bc.insert(0, np.repeat(B[:1], len(p), 0))
    if round_end:
        p, r, ss = dome(n - 1, 1)
        Pc.append(p); Rc.append(r); Sc.append(ss)
        Nc.append(np.repeat(N[-1:], len(p), 0)); Bc.append(np.repeat(B[-1:], len(p), 0))
    P, R, s, N, B = (np.concatenate(a) for a in (Pc, Rc, Sc, Nc, Bc))
    m = len(P)
    ph = np.arange(sides) * 2 * np.pi / sides
    ring = (P[:, None, :] + R[:, 0, None, None] * np.cos(ph)[None, :, None] * N[:, None, :]
            + R[:, 1, None, None] * np.sin(ph)[None, :, None] * B[:, None, :])
    verts = ring.reshape(-1, 3)
    i = (np.arange(m - 1)[:, None] * sides + np.arange(sides)[None, :])
    j = (np.arange(m - 1)[:, None] * sides + (np.arange(sides)[None, :] + 1) % sides)
    quads = np.stack([i, j, j + sides, i + sides], -1).reshape(-1, 4)
    along = np.repeat(s / max(s[-1], 1e-9), sides).astype(np.float32)
    # close both ends with a fan
    c0, c1 = len(verts), len(verts) + 1
    verts = np.concatenate([verts, P[:1], P[-1:]])
    a = np.arange(sides)
    b = (a + 1) % sides
    tris = np.concatenate([np.stack([np.full(sides, c0), b, a], -1),
                           np.stack([np.full(sides, c1), (m - 1) * sides + a, (m - 1) * sides + b], -1)])
    along = np.concatenate([along, [0.0, 1.0]]).astype(np.float32)
    return Geo(verts, quads, tris, {"along": along})


def hoop(path, depth_r, plane_r, sides=16, normal=(0.0, 1.0, 0.0)):
    """A closed band swept round a closed path (n points, the last joining the first) that lies in a plane square to
    `normal`: an oval section depth_r deep along the normal and plane_r wide in the plane (a frame round a window, a
    rim). No seam and no ends; its faces point away from the path's middle."""
    P = np.asarray(path, np.float64)
    n = len(P)
    T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0))
    D = np.asarray(normal, np.float64)
    D = D / np.linalg.norm(D)
    B = np.cross(T, D)
    ph = np.arange(sides) * 2.0 * math.pi / sides
    verts = (P[:, None, :] + depth_r * np.cos(ph)[None, :, None] * D[None, None, :]
             + plane_r * np.sin(ph)[None, :, None] * B[:, None, :]).reshape(-1, 3)
    a, b = np.arange(n)[:, None], np.arange(sides)[None, :]
    i, j = a * sides + b, a * sides + (b + 1) % sides
    i2, j2 = ((a + 1) % n) * sides + b, ((a + 1) % n) * sides + (b + 1) % sides
    quads = np.stack([i, j, j2, i2], -1).reshape(-1, 4)
    q = verts[quads]
    out = np.cross(q[:, 1] - q[:, 0], q[:, 3] - q[:, 0])
    if np.sum(out * (q.mean(1) - P.mean(0))) < 0:
        quads = quads[:, ::-1]
    return Geo(verts, quads)


def polyline(points, n=32, closed=False):
    """Catmull-Rom resample of control points into n evenly parameterised points."""
    P = np.asarray(points, np.float64)
    if len(P) < 3:
        t = np.linspace(0, 1, n)[:, None]
        return P[0] * (1 - t) + P[-1] * t
    Q = np.concatenate([P[-1:], P, P[:2]]) if closed else np.concatenate([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])
    segs = len(P) if closed else len(P) - 1
    u = np.linspace(0, segs, n, endpoint=not closed)
    k = np.minimum(u.astype(int), segs - 1)
    t = (u - k)[:, None]
    p0, p1, p2, p3 = Q[k], Q[k + 1], Q[k + 2], Q[k + 3]
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


# ------------------------------------------------------------------------------------------------- signed distance fields


def sd_ellipsoid(p, r):
    r = np.asarray(r, np.float32)
    k0 = np.linalg.norm(p / r, axis=-1)
    k1 = np.linalg.norm(p / (r * r), axis=-1)
    # at the very centre the estimate is 0/0: the distance there is the smallest radius, inside
    return np.where(k0 < 1e-4, -r.min(), k0 * (k0 - 1.0) / np.maximum(k1, 1e-6))


def sd_sphere(p, c, r):
    return np.linalg.norm(p - np.asarray(c, np.float32), axis=-1) - r


def sd_capsule(p, a, b, ra, rb=None):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    rb = ra if rb is None else rb
    ba = b - a
    h = np.clip(((p - a) @ ba) / float(ba @ ba), 0.0, 1.0)
    return np.linalg.norm(p - a - h[..., None] * ba, axis=-1) - (ra + (rb - ra) * h)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def surface_nets(field, lo, hi, cell, project=3, chunk=400_000):
    """Mesh the zero set of field(points (N,3) float32) -> (N,) on a regular grid (naive surface nets), then pull the
    vertices onto the true surface with a few Newton steps. Returns a Geo of quads with outward winding."""
    lo = np.asarray(lo, np.float64)
    n = np.ceil((np.asarray(hi) - lo) / cell).astype(int) + 1
    ax = [(lo[i] + cell * np.arange(n[i])).astype(np.float32) for i in range(3)]

    def evaluate(P):
        out = np.empty(len(P), np.float32)
        for i in range(0, len(P), chunk):
            out[i:i + chunk] = field(P[i:i + chunk])
        return out

    V = np.empty(n, np.float32)
    Y, Z = np.meshgrid(ax[1], ax[2], indexing="ij")
    yz = np.stack([Y.ravel(), Z.ravel()], -1)
    for i in range(n[0]):
        V[i] = evaluate(np.concatenate([np.full((len(yz), 1), ax[0][i], np.float32), yz], 1)).reshape(n[1], n[2])

    m = n - 1
    psum = np.zeros((int(np.prod(m)), 3))
    cnt = np.zeros(int(np.prod(m)))
    crossings = []
    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis], sl1[axis] = slice(0, -1), slice(1, None)
        a, b = V[tuple(sl0)], V[tuple(sl1)]
        idx = np.argwhere((a < 0) != (b < 0))
        av, bv = a[tuple(idx.T)], b[tuple(idx.T)]
        pos = lo + idx * cell
        pos[:, axis] += (av / (av - bv)) * cell
        u, v = (axis + 1) % 3, (axis + 2) % 3
        cells = []
        for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            c = idx.copy()
            c[:, u] += du
            c[:, v] += dv
            ok = (c[:, u] >= 0) & (c[:, u] < m[u]) & (c[:, v] >= 0) & (c[:, v] < m[v])
            flat = np.where(ok, np.ravel_multi_index(np.clip(c, 0, m - 1).T, m), -1)
            np.add.at(psum, flat[ok], pos[ok])
            np.add.at(cnt, flat[ok], 1)
            cells.append(flat)
        crossings.append((np.stack(cells, 1), av < 0))
    used = np.flatnonzero(cnt > 0)
    vid = np.full(len(cnt), -1, np.int64)
    vid[used] = np.arange(len(used))
    verts = psum[used] / cnt[used, None]
    quads = []
    for cells, inside_low in crossings:
        ok = (cells >= 0).all(1)
        q = vid[cells[ok]]
        flip = ~inside_low[ok]
        q[flip] = q[flip][:, ::-1]
        quads.append(q)
    quads = np.concatenate(quads)

    h = cell * 0.25
    for _ in range(project):
        p = verts.astype(np.float32)
        f = evaluate(p)
        g = np.stack([(evaluate(p + d) - evaluate(p - d)) / (2 * h)
                      for d in (np.float32(h) * np.eye(3, dtype=np.float32))], 1)
        verts = verts - (f[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-9))
    return Geo(verts, quads)


# ------------------------------------------------------------------------------------------------- scattering, hair, instancing


def sample_surface(geo, count, rng, weight=None):
    """count points on a Geo, area-weighted (times an optional per-vertex weight). Returns points, normals and a
    function that interpolates any per-vertex array at the samples."""
    t = geo.triangles()
    v = geo.verts
    area = 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
    if weight is not None:
        area = area * np.asarray(weight)[t].mean(1)
    cdf = np.cumsum(area)
    pick = np.searchsorted(cdf, rng.random(count) * cdf[-1])
    pick = np.minimum(pick, len(t) - 1)
    r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
    bary = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    tri = t[pick]

    def interp(arr):
        a = np.asarray(arr)[tri]
        return (a * (bary[:, :, None] if a.ndim == 3 else bary)).sum(1)

    return interp(v), unit(interp(geo.normals())), interp


def hair_object(name, roots, dirs, length, rng, collection=None, parent=None, material=None, points=5,
                root_radius=0.012, tip_radius=0.003, bend=None, jitter=0.25, curve_attrs=None):
    """Hair as a native Curves object. roots (N,3); dirs (N,3) unit growth directions; length (N,) or scalar.

    bend (N,3) or None pulls the strand toward that direction along its length (a comb); jitter adds a seeded
    random lean. curve_attrs: {name: (N,) or (N,3) or (N,4)} stored per strand for the shader.
    """
    n = len(roots)
    length = np.broadcast_to(np.asarray(length, np.float64), (n,))
    d = unit(dirs + jitter * rng.normal(size=(n, 3)))
    u = np.linspace(0, 1, points)
    P = roots[:, None, :] + d[:, None, :] * (length[:, None] * u[None, :])[:, :, None]
    if bend is not None:
        P = P + np.asarray(bend)[:, None, :] * (length[:, None] * (u ** 2)[None, :])[:, :, None]
    # a little curl so strands are not ruler-straight
    side = unit(np.cross(d, rng.normal(size=(n, 3))))
    P = P + side[:, None, :] * (length[:, None] * 0.18 * rng.uniform(-1, 1, n)[:, None] * (u ** 2)[None, :])[:, :, None]
    cu = bpy.data.hair_curves.new(name)
    cu.add_curves([points] * n)
    cu.attributes["position"].data.foreach_set("vector", P.astype(np.float32).ravel())
    r0 = np.broadcast_to(np.asarray(root_radius, np.float64), (n,))[:, None]
    r1 = np.broadcast_to(np.asarray(tip_radius, np.float64), (n,))[:, None]
    rad = r0 + (r1 - r0) * (u ** 1.5)[None, :]
    (cu.attributes.get("radius") or cu.attributes.new("radius", "FLOAT", "POINT")).data.foreach_set(
        "value", rad.astype(np.float32).ravel())
    for an, av in (curve_attrs or {}).items():
        av = np.asarray(av, np.float32)
        if av.ndim == 1:
            cu.attributes.new(an, "FLOAT", "CURVE").data.foreach_set("value", av)
        elif av.shape[1] == 3:
            cu.attributes.new(an, "FLOAT_VECTOR", "CURVE").data.foreach_set("vector", av.ravel())
        else:
            cu.attributes.new(an, "FLOAT_COLOR", "CURVE").data.foreach_set("color", av.ravel())
    if material is not None:
        cu.materials.append(material)
    return add_object(name, cu, collection, parent)


def _instancer_group(source):
    """A tiny geometry-nodes tree: instance `source` on every point, with rotation and scale from attributes."""
    name = f"kit.instance.{source.name}"
    ng = bpy.data.node_groups.get(name)
    if ng:
        return ng
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = ng.nodes
    gin, gout = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    info = N.new("GeometryNodeObjectInfo")
    info.inputs["Object"].default_value = source
    info.inputs["As Instance"].default_value = True
    inst = N.new("GeometryNodeInstanceOnPoints")
    rot_a, scl_a = N.new("GeometryNodeInputNamedAttribute"), N.new("GeometryNodeInputNamedAttribute")
    rot_a.data_type = scl_a.data_type = "FLOAT_VECTOR"
    rot_a.inputs["Name"].default_value, scl_a.inputs["Name"].default_value = "inst_rot", "inst_scale"
    e2r = N.new("FunctionNodeEulerToRotation")
    L = ng.links.new
    L(gin.outputs[0], inst.inputs["Points"])
    L(info.outputs["Geometry"], inst.inputs["Instance"])
    L(rot_a.outputs[0], e2r.inputs[0])
    L(e2r.outputs[0], inst.inputs["Rotation"])
    L(scl_a.outputs[0], inst.inputs["Scale"])
    L(inst.outputs[0], gout.inputs[0])
    return ng


def scatter(name, source, positions, eulers, scales, collection=None, parent=None):
    """Instance `source` (an object, kept out of the render itself) at explicit positions / XYZ eulers (radians) /
    scales. The transforms are plain numbers computed by the caller from a seeded generator."""
    positions = np.asarray(positions, np.float32).reshape(-1, 3)
    n = len(positions)
    scales = np.asarray(scales, np.float32)
    if scales.ndim == 1:
        scales = np.repeat(scales[:, None], 3, 1)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    me.vertices.foreach_set("co", positions.ravel())
    me.attributes.new("inst_rot", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.asarray(eulers, np.float32).ravel())
    me.attributes.new("inst_scale", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", scales.ravel())
    ob = add_object(name, me, collection, parent)
    mod = ob.modifiers.new("instances", "NODES")
    mod.node_group = _instancer_group(source)
    return ob


def hide_source(ob):
    """Keep an instanced source object out of the picture."""
    ob.hide_render = True
    ob.hide_viewport = True
    return ob


def swell(instancer, factor):
    """Scale every instance of a scatter() object by `factor` about its own point (true-to-size eggs in a comb read
    as nothing on the page). A second call scales again. Raises ValueError for an object scatter() did not make.
    Returns the instancer."""
    scale = instancer.data.attributes.get("inst_scale") if instancer.type == "MESH" else None
    if scale is None:
        raise ValueError(f"swell: {instancer.name} is not an instancer made by scatter()")
    v = np.empty(len(scale.data) * 3, np.float32)
    scale.data.foreach_get("vector", v)
    scale.data.foreach_set("vector", v * factor)
    return instancer


# ------------------------------------------------------------------------------------------------- shader node helpers


class Nodes:
    """Thin wrapper to build a shader tree without socket-name guesswork."""

    def __init__(self, tree):
        self.t = tree
        tree.nodes.clear()

    def new(self, kind, **props):
        n = self.t.nodes.new(kind)
        ins = props.pop("inputs", {})
        for k, v in props.items():
            setattr(n, k, v)
        for k, v in ins.items():
            self.set(n, k, v)
        return n

    def socket(self, node, key):
        if isinstance(key, int):
            return node.inputs[key]
        for s in node.inputs:
            if s.identifier == key:
                return s
        return node.inputs[key]

    def set(self, node, key, value):
        s = self.socket(node, key)
        if isinstance(value, bpy.types.NodeSocket):
            self.t.links.new(value, s)
        elif isinstance(value, bpy.types.Node):
            self.t.links.new(value.outputs[0], s)
        else:
            s.default_value = value

    def out(self, node, key=0):
        if isinstance(key, int):
            return node.outputs[key]
        for s in node.outputs:
            if s.identifier == key:
                return s
        return node.outputs[key]

    # -- small vocabulary
    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.new("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            if v is not None:
                self.set(n, i, v)
        return n.outputs[0]

    def mix(self, fac, a, b):
        n = self.new("ShaderNodeMix", data_type="RGBA", inputs={"Factor_Float": fac, "A_Color": a, "B_Color": b})
        return self.out(n, "Result_Color")

    def smooth(self, x, lo, hi):
        n = self.new("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP",
                     inputs={"Value": x, "From Min": lo, "From Max": hi, "To Min": 0.0, "To Max": 1.0})
        return n.outputs[0]

    def attr(self, name, kind="Fac"):
        return self.new("ShaderNodeAttribute", attribute_name=name).outputs[kind]

    def ramp(self, fac, stops, interpolation="LINEAR"):
        n = self.new("ShaderNodeValToRGB", inputs={"Fac": fac})
        cr = n.color_ramp
        cr.interpolation = interpolation
        while len(cr.elements) < len(stops):
            cr.elements.new(0.5)
        for e, (pos, col) in zip(cr.elements, stops):
            e.position, e.color = pos, col
        return n.outputs[0]

    def noise(self, scale, detail=2.0, rough=0.5, vector=None, kind=0):
        n = self.new("ShaderNodeTexNoise", inputs={"Scale": scale, "Detail": detail, "Roughness": rough})
        if vector is not None:
            self.set(n, "Vector", vector)
        return n.outputs[kind]

    def bump(self, height, strength=0.3, distance=0.05):
        return self.new("ShaderNodeBump", inputs={"Height": height, "Strength": strength, "Distance": distance}).outputs[0]

    def principled(self, **inputs):
        return self.new("ShaderNodeBsdfPrincipled", inputs=inputs)

    def output(self, shader, displacement=None):
        o = self.new("ShaderNodeOutputMaterial")
        self.set(o, "Surface", shader)
        return o


def material(name):
    m = bpy.data.materials.new(name)
    return m, Nodes(m.node_tree)


# ------------------------------------------------------------------------------------------------- materials


def mat_soft(name, color, rough=0.5, sss=0.0, sss_radius=(1.0, 0.45, 0.2), sss_scale=0.2, coat=0.0, sheen=0.0,
             spec=0.5, bump_scale=None, bump_strength=0.15, emission=None):
    """A soft Principled surface: flat colour, optional subsurface glow, clear coat, velvety sheen, fine bump."""
    m, N = material(name)
    col = lin(color) if isinstance(color, str) else color
    p = N.principled(**{"Base Color": col, "Roughness": rough, "Specular IOR Level": spec, "Coat Weight": coat,
                        "Coat Roughness": 0.08, "Sheen Weight": sheen, "Sheen Roughness": 0.5,
                        "Subsurface Weight": sss, "Subsurface Radius": sss_radius, "Subsurface Scale": sss_scale})
    if bump_scale:
        N.set(p, "Normal", N.bump(N.noise(bump_scale, 3.0), bump_strength, 0.02))
    if emission:
        N.set(p, "Emission Color", lin(emission[0]) if isinstance(emission[0], str) else emission[0])
        N.set(p, "Emission Strength", emission[1])
    N.output(p)
    return m


def mat_attr_soft(name, attr="col", rough=0.5, sss=0.0, sss_radius=(1.0, 0.45, 0.2), sss_scale=0.2, sheen=0.0,
                  spec=0.4, translucent=0.0, vary=0.0, patch=None, bump_scale=None, bump_strength=0.15):
    """Like mat_soft, with the colour read from a per-vertex colour attribute; `translucent` mixes in a
    Translucent BSDF so thin sheets (petals, leaves, blades) glow when lit from behind; `vary` shifts hue and value
    per instance; `patch` = (world-space noise scale, amount) lays broad lighter and darker patches over a field
    of instances (a lawn)."""
    m, N = material(name)
    col = N.attr(attr, "Color")
    if vary or patch:
        value, hue = 1.0, 0.5
        if vary:
            info = N.new("ShaderNodeObjectInfo")
            value = N.math("ADD", 1.0 - vary, N.math("MULTIPLY", info.outputs["Random"], 2 * vary))
            hue = N.math("ADD", 0.5 - vary * 0.08, N.math("MULTIPLY", info.outputs["Random"], vary * 0.16))
        if patch:
            pos = N.new("ShaderNodeNewGeometry").outputs["Position"]
            pn = N.noise(patch[0], 2.0, 0.5, vector=pos)
            value = N.math("MULTIPLY", value, N.math("ADD", 1.0 - patch[1], N.math("MULTIPLY", pn, 2 * patch[1])))
            hue = N.math("ADD", hue, N.math("MULTIPLY", N.math("SUBTRACT", pn, 0.5), -0.06))
        hsv = N.new("ShaderNodeHueSaturation", inputs={"Color": col})
        N.set(hsv, "Value", value)
        N.set(hsv, "Hue", hue)
        col = hsv.outputs[0]
    p = N.principled(**{"Base Color": col, "Roughness": rough, "Specular IOR Level": spec, "Sheen Weight": sheen,
                        "Subsurface Weight": sss, "Subsurface Radius": sss_radius, "Subsurface Scale": sss_scale})
    if bump_scale:
        N.set(p, "Normal", N.bump(N.noise(bump_scale, 3.0), bump_strength, 0.02))
    sh = p.outputs[0]
    if translucent:
        tr = N.new("ShaderNodeBsdfTranslucent", inputs={"Color": col})
        sh = N.new("ShaderNodeMixShader", inputs={0: translucent, 1: sh, 2: tr.outputs[0]}).outputs[0]
    N.output(sh)
    return m


def mat_eye(name, dark, glow, radii=(1.0, 1.0, 1.0), glow_dir=(0.0, -1.0, 0.25), glow_strength=0.05, spread=(0.35, 1.0)):
    """The eye under the cornea: deep dark with a warm crescent of glow on the side away from the key light (the
    painted version of light gathering inside a lens). glow_dir is in the eye's own object space; radii are the
    eye's half sizes, so the crescent follows the oval."""
    m, N = material(name)
    co = N.new("ShaderNodeTexCoord").outputs["Object"]
    q = N.new("ShaderNodeVectorMath", operation="DIVIDE", inputs={0: co, 1: tuple(float(r) for r in radii)}).outputs[0]
    nrm = N.new("ShaderNodeVectorMath", operation="NORMALIZE", inputs={0: q}).outputs[0]
    d = N.new("ShaderNodeVectorMath", operation="DOT_PRODUCT", inputs={0: nrm, 1: tuple(unit(glow_dir))}).outputs["Value"]
    f = N.smooth(d, spread[0], spread[1])
    col = N.mix(f, lin(dark), lin(glow))
    p = N.principled(**{"Base Color": col, "Roughness": 0.4, "Specular IOR Level": 0.2})
    N.set(p, "Emission Color", col)
    N.set(p, "Emission Strength", N.math("MULTIPLY", f, glow_strength))
    N.output(p)
    return m


def mat_cornea(name, ior=1.42):
    """Clear dome over the eye: refracts for camera rays, lets light and shadow rays straight through so what is
    under it stays cleanly lit, and gives a sharp reflection for the catchlight."""
    m, N = material(name)
    glass = N.new("ShaderNodeBsdfGlass", inputs={"Color": (1, 1, 1, 1), "Roughness": 0.0, "IOR": ior})
    clear = N.new("ShaderNodeBsdfTransparent", inputs={"Color": (1, 1, 1, 1)})
    lp = N.new("ShaderNodeLightPath")
    through = N.math("MAXIMUM", lp.outputs["Is Shadow Ray"], lp.outputs["Is Diffuse Ray"])
    N.output(N.new("ShaderNodeMixShader", inputs={0: through, 1: glass.outputs[0], 2: clear.outputs[0]}).outputs[0])
    return m


def mat_clear_glass(name, ior=1.45, mirror=None, mirror_rise=None):
    """Clear glass that bends what is behind it for the camera's rays and lets light, shadow and diffuse rays straight
    through, so what is under or behind it stays lit: a lens, or a dome over an eye. ior: its index of refraction,
    1.45 by default (glass; an eye's cornea is about 1.376). How much of a true glass's mirror it keeps (a reflection
    of the sky can veil what is seen through it):
      neither given     none: a Refraction BSDF alone;
      mirror            that share everywhere, 0 none to 1 all (a Glass BSDF mixed in by it);
      mirror_rise       (y0, y1) in the object's own units: none where its own Y is below y0, rising smoothly to all
                        at y1, so only one side of a lens catches the sky.
    Raises ValueError when both are given, and for a mirror outside 0 to 1."""
    if mirror is not None and mirror_rise is not None:
        raise ValueError("mat_clear_glass: give mirror or mirror_rise, not both")
    if mirror is not None and not 0.0 <= mirror <= 1.0:
        raise ValueError(f"mat_clear_glass: mirror {mirror} is outside 0 to 1")
    m, N = material(name)
    bend = N.new("ShaderNodeBsdfRefraction", inputs={"Color": (1, 1, 1, 1), "Roughness": 0.0, "IOR": ior})
    seen = bend.outputs[0]
    if mirror is not None or mirror_rise is not None:
        glass = N.new("ShaderNodeBsdfGlass", inputs={"Color": (1, 1, 1, 1), "Roughness": 0.0, "IOR": ior})
        if mirror_rise is not None:
            y = N.new("ShaderNodeSeparateXYZ", inputs={0: N.new("ShaderNodeTexCoord").outputs["Object"]}).outputs["Y"]
            mirror = N.smooth(y, mirror_rise[0], mirror_rise[1])
        seen = N.new("ShaderNodeMixShader", inputs={0: mirror, 1: seen, 2: glass.outputs[0]}).outputs[0]
    clear = N.new("ShaderNodeBsdfTransparent", inputs={"Color": (1, 1, 1, 1)})
    lp = N.new("ShaderNodeLightPath")
    through = N.math("MAXIMUM", lp.outputs["Is Shadow Ray"], lp.outputs["Is Diffuse Ray"])
    N.output(N.new("ShaderNodeMixShader", inputs={0: through, 1: seen, 2: clear.outputs[0]}).outputs[0])
    return m


def mat_wing(name, tint=(0.97, 0.96, 0.94, 1.0), film=(250.0, 640.0), sheen_mix=0.2, reflect=(0.04, 0.3), glow=0.1):
    """Insect wing membrane: clear (a true transparent sheet, so what is behind it is seen untouched), a thin-film
    (soap-bubble) reflection that grows toward grazing angles and whose thickness drifts across the wing, a faint
    pastel tint following the same drift, and a little translucency so it glows when backlit. Reads 'uvw'
    (span, chord) from the mesh."""
    m, N = material(name)
    uv = N.attr("uvw", "Vector")
    drift = N.noise(2.2, 2.0, 0.55, vector=uv)
    lw = N.new("ShaderNodeLayerWeight", inputs={"Blend": 0.3})
    phase = N.math("ADD", N.math("MULTIPLY", drift, 1.7), N.math("MULTIPLY", lw.outputs["Facing"], 0.9))
    pastel = N.ramp(N.math("FRACT", phase), [(0.0, (1.0, 0.70, 0.85, 1)), (0.25, (1.0, 0.93, 0.60, 1)),
                                             (0.5, (0.60, 1.0, 0.85, 1)), (0.75, (0.64, 0.79, 1.0, 1)),
                                             (1.0, (1.0, 0.70, 0.85, 1))])
    clear = N.new("ShaderNodeBsdfTransparent", inputs={"Color": N.mix(sheen_mix, tint, pastel)})
    thick = N.math("ADD", film[0], N.math("MULTIPLY", drift, film[1] - film[0]))
    gloss = N.principled(**{"Base Color": (0, 0, 0, 1), "Roughness": 0.1, "IOR": 1.5, "Specular IOR Level": 1.0,
                            "Thin Film Thickness": thick, "Thin Film IOR": 1.33})
    k = N.math("ADD", reflect[0], N.math("MULTIPLY", lw.outputs["Fresnel"], reflect[1] - reflect[0]))
    sheet = N.new("ShaderNodeMixShader", inputs={0: k, 1: clear.outputs[0], 2: gloss.outputs[0]})
    tr = N.new("ShaderNodeBsdfTranslucent", inputs={"Color": N.mix(0.6, (1, 1, 1, 1), pastel)})
    N.output(N.new("ShaderNodeMixShader", inputs={0: glow, 1: sheet.outputs[0], 2: tr.outputs[0]}).outputs[0])
    return m


def mat_fuzz(name, rough=0.42, root_attr="root_col", tip_attr="tip_col"):
    """Hair for plush fuzz: Principled Hair, coloured per strand from two curve attributes (the colour at the root,
    normally that of the skin under it, and a paler tip) blended along the strand."""
    m, N = material(name)
    info = N.new("ShaderNodeHairInfo")
    t = N.math("POWER", info.outputs["Intercept"], 1.4)
    col = N.mix(t, N.attr(root_attr, "Color"), N.attr(tip_attr, "Color"))
    h = N.new("ShaderNodeBsdfHairPrincipled", parametrization="COLOR",
              inputs={"Color": col, "Roughness": rough, "Radial Roughness": 0.75, "Coat": 0.0, "IOR": 1.5,
                      "Random Roughness": 0.25, "Random Color": 0.1})
    N.set(h, "Random", info.outputs["Random"])
    N.output(h.outputs[0])
    return m


# ------------------------------------------------------------------------------------------------- lights and camera


def aim(ob, target, up="Y"):
    d = Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat("-Z", up).to_euler()
    return ob


def area_light(name, location, target, size, power, color=(1, 1, 1), shape="DISK", collection=None, spread=180.0,
               receivers=None, specular=1.0, diffuse=1.0, glossy=True):
    """Soft area light aimed at a point. receivers: a collection; with it the light only lights those objects.
    Linked lamps gave two different pictures from one build across fresh processes (HONEY-07: 7 of 18 runs), and
    tools/deliver.py refuses a page that has any: check a shot that links with `storybook3d repeat`."""
    L = bpy.data.lights.new(name, "AREA")
    L.shape, L.size, L.energy, L.color = shape, size, power, color
    L.spread = math.radians(spread)
    L.specular_factor, L.diffuse_factor = specular, diffuse
    ob = add_object(name, L, collection)
    ob.location = location
    aim(ob, target)
    ob.visible_glossy = glossy
    if receivers is not None:
        ob.light_linking.receiver_collection = receivers
    return ob


def spot_light(name, location, target, power, color=(1, 1, 1), cone=30.0, blend=0.5, radius=0.0, collection=None,
               specular=1.0, glossy=True):
    """A spot lamp of `power` watts at `location` aimed at `target`, lighting what lies inside its cone (`cone`
    degrees across, its edge faded over the share `blend` of it); radius: the lamp's radius (the softness of its
    shadows). Not linked to objects."""
    L = bpy.data.lights.new(name, "SPOT")
    L.energy, L.color = power, color
    L.spot_size, L.spot_blend, L.shadow_soft_size = math.radians(cone), blend, radius
    L.specular_factor = specular
    ob = add_object(name, L, collection)
    ob.location = location
    aim(ob, target)
    ob.visible_glossy = glossy
    return ob


def sun_light(name, direction_to_sun, strength, color=(1, 1, 1), angle_deg=3.0, collection=None, receivers=None):
    """A sun lamp shining from direction_to_sun. receivers: as area_light's, with the same warning."""
    L = bpy.data.lights.new(name, "SUN")
    L.energy, L.color, L.angle = strength, color, math.radians(angle_deg)
    ob = add_object(name, L, collection)
    ob.rotation_euler = (-Vector(direction_to_sun)).to_track_quat("-Z", "Y").to_euler()
    if receivers is not None:
        ob.light_linking.receiver_collection = receivers
    return ob


def camera(name, location, target, lens=50.0, sensor=36.0, collection=None, clip=(0.1, 5000.0)):
    cam = bpy.data.cameras.new(name)
    cam.lens, cam.sensor_width, cam.sensor_fit = lens, sensor, "HORIZONTAL"
    cam.clip_start, cam.clip_end = clip
    ob = add_object(name, cam, collection)
    ob.location = location
    aim(ob, target)
    bpy.context.scene.camera = ob
    return ob


def depth_of_field(cam_ob, focus, lens_radius):
    """Focus on an object (or a distance) with a physical lens radius given in scene units, independent of the
    scene's scale: the camera's millimetres are rescaled so that f / (2 N) equals lens_radius."""
    cam = cam_ob.data
    cam.dof.use_dof = True
    if isinstance(focus, (int, float)):
        cam.dof.focus_distance = focus
    else:
        cam.dof.focus_object = focus
    cam.dof.aperture_fstop = (cam.lens * 1e-3) / (2.0 * lens_radius)
    cam.dof.aperture_blades = 0


def receivers_collection(name, objects):
    c = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    for o in objects:
        if o.name not in c.objects:
            c.objects.link(o)
    return c


# ------------------------------------------------------------------------------------------------- worlds


def studio_world(center, edge, light=1.0, light_color=None, inner=0.18, outer=0.72):
    """A seamless sweep: the camera sees a radial gradient fixed to the frame (center colour -> edge colour); every
    other ray sees one even colour at `light` strength, so the backdrop also acts as a big soft fill."""
    w = bpy.data.worlds.new("studio")
    N = Nodes(w.node_tree)
    win = N.new("ShaderNodeTexCoord").outputs["Window"]
    d = N.new("ShaderNodeVectorMath", operation="DISTANCE", inputs={0: win, 1: (0.5, 0.5, 0.0)}).outputs["Value"]
    grad = N.mix(N.smooth(d, inner, outer), lin(center), lin(edge))
    seen = N.new("ShaderNodeBackground", inputs={"Color": grad, "Strength": 1.0})
    lit = N.new("ShaderNodeBackground", inputs={"Color": lin(light_color or center), "Strength": light})
    cam = N.new("ShaderNodeLightPath").outputs["Is Camera Ray"]
    mix = N.new("ShaderNodeMixShader", inputs={0: cam, 1: lit.outputs[0], 2: seen.outputs[0]})
    o = N.new("ShaderNodeOutputWorld")
    N.set(o, "Surface", mix.outputs[0])
    bpy.context.scene.world = w
    return w


def sky_world(sun_elevation=40.0, sun_rotation=0.0, strength=1.0, disc=False, air=1.0, aerosol=1.0, ozone=1.0,
              tint=None):
    """Blender's physical sky (multiple scattering) as the environment. The sun disc is off by default so a
    separate sun lamp can carry the key with its own colour and softness."""
    w = bpy.data.worlds.new("sky")
    N = Nodes(w.node_tree)
    sky = N.new("ShaderNodeTexSky", sky_type="MULTIPLE_SCATTERING", sun_disc=disc,
                sun_elevation=math.radians(sun_elevation), sun_rotation=math.radians(sun_rotation),
                air_density=air, aerosol_density=aerosol, ozone_density=ozone)
    col = sky.outputs[0]
    if tint is not None:
        col = N.out(N.new("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY",
                          inputs={"Factor_Float": 1.0, "A_Color": col, "B_Color": tint}), "Result_Color")
    bg = N.new("ShaderNodeBackground", inputs={"Color": col, "Strength": strength})
    o = N.new("ShaderNodeOutputWorld")
    N.set(o, "Surface", bg.outputs[0])
    bpy.context.scene.world = w
    return w


def look(view="Khronos PBR Neutral", look_name="None", exposure=0.0, gamma=1.0):
    vs = bpy.context.scene.view_settings
    vs.view_transform = view
    vs.look = look_name
    vs.exposure, vs.gamma = exposure, gamma


def cycles_quality(diffuse=3, glossy=4, transmission=8, transparent=24, clamp_indirect=6.0, hair="RIBBONS",
                   filter_width=1.5, fast_gi_after=None):
    """Path-length and clamp settings the scene module owns (the harness owns samples, seed, threads, denoise).
    fast_gi_after=N switches to Cycles' ambient-occlusion approximation after N bounces (big outdoor scenes)."""
    c = bpy.context.scene.cycles
    c.max_bounces = max(diffuse, glossy, transmission) + 2
    c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = diffuse, glossy, transmission
    c.transparent_max_bounces = transparent
    c.sample_clamp_indirect = clamp_indirect
    c.caustics_reflective = c.caustics_refractive = False
    c.filter_width = filter_width
    if fast_gi_after is not None:
        c.use_fast_gi, c.fast_gi_method = True, "REPLACE"
        c.ao_bounces = c.ao_bounces_render = fast_gi_after
        bpy.context.scene.world.light_settings.distance = 60.0
    bpy.context.scene.cycles_curves.shape = hair
