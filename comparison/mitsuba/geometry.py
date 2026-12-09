"""Numpy mesh builders for Mitsuba 3 (scalar variants): no modelling tool, every shape is a formula.

A `Geo` is a plain triangle mesh in numpy (positions, faces, smooth normals, optional UVs and per-vertex colour).
Builders return `Geo`s in a local frame; `Geo.xf(M)` moves them; `to_mesh` turns one into an in-memory `mi.Mesh`.

Frame used throughout: x = the character's left, y = up, z = forward. Angles are degrees.
"""
import numpy as np

F32 = np.float32


# ----------------------------------------------------------------------------------------------------------------
# small linear algebra
# ----------------------------------------------------------------------------------------------------------------

def vec(*a):
    return np.array(a if len(a) > 1 else a[0], dtype=np.float64)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def T(x, y=None, z=None):
    if y is None:
        x, y, z = x
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def S(x, y=None, z=None):
    if y is None:
        y = z = x
    return np.diag([x, y, z, 1.0])


def R(axis, deg):
    """Rotation about an axis ('x', 'y', 'z' or a vector) by deg degrees, right-handed."""
    if isinstance(axis, str):
        axis = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]
    a = unit(axis)
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    m = np.eye(4)
    m[:3, :3] = c * np.eye(3) + s * k + (1 - c) * np.outer(a, a)
    return m


def basis(x, y, z, origin=(0, 0, 0)):
    """Matrix whose columns are the given axes (taking local x, y, z to them) plus an origin."""
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, origin
    return m


def frame_z(direction, up=(0, 1, 0), origin=(0, 0, 0)):
    """Matrix taking local +z to `direction`, keeping local +y as near `up` as it can."""
    z = unit(direction)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross((1, 0, 0), z)
    x = unit(x)
    return basis(x, np.cross(z, x), z, origin)


def chain(*ms):
    out = np.eye(4)
    for m in ms:
        out = out @ m
    return out


def pts(M, P):
    P = np.asarray(P, dtype=np.float64)
    return P @ M[:3, :3].T + M[:3, 3]


def dirs(M, D):
    return np.asarray(D, dtype=np.float64) @ M[:3, :3].T


def normals_xf(M, N):
    return unit(np.asarray(N, dtype=np.float64) @ np.linalg.inv(M[:3, :3]))


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


# ----------------------------------------------------------------------------------------------------------------
# the mesh container
# ----------------------------------------------------------------------------------------------------------------

class Geo:
    __slots__ = ("V", "F", "N", "UV", "C")

    def __init__(self, V, F, N, UV=None, C=None):
        self.V = np.asarray(V, dtype=np.float64).reshape(-1, 3)
        self.F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
        self.N = np.asarray(N, dtype=np.float64).reshape(-1, 3)
        self.UV = None if UV is None else np.asarray(UV, dtype=np.float64).reshape(-1, 2)
        self.C = None if C is None else np.asarray(C, dtype=np.float64).reshape(-1, 3)

    def xf(self, M):
        flip = np.linalg.det(M[:3, :3]) < 0
        F = self.F[:, ::-1] if flip else self.F
        return Geo(pts(M, self.V), F, normals_xf(M, self.N), self.UV, self.C)

    def colored(self, C):
        C = np.asarray(C, dtype=np.float64)
        if C.ndim == 1:
            C = np.broadcast_to(C, self.V.shape)
        return Geo(self.V, self.F, self.N, self.UV, C)

    def with_uv(self, UV):
        return Geo(self.V, self.F, self.N, UV, self.C)


def merge(geos):
    geos = [g for g in geos if g is not None and len(g.V)]
    V, F, N, UV, C, off = [], [], [], [], [], 0
    any_uv = any(g.UV is not None for g in geos)
    any_c = any(g.C is not None for g in geos)
    for g in geos:
        V.append(g.V)
        N.append(g.N)
        F.append(g.F + off)
        if any_uv:
            UV.append(g.UV if g.UV is not None else np.zeros((len(g.V), 2)))
        if any_c:
            C.append(g.C if g.C is not None else np.ones((len(g.V), 3)))
        off += len(g.V)
    return Geo(np.concatenate(V), np.concatenate(F), np.concatenate(N),
               np.concatenate(UV) if any_uv else None, np.concatenate(C) if any_c else None)


def bake_colors(geo, inset=0.02):
    """Vertex colours -> (a Geo with unshared vertices and UVs, a float texture (H, W, 3)) showing the same colours.

    For instanced meshes: in Mitsuba 3.9.1 a mesh attribute read through an instance is interpolated with the
    hit point in world space against vertices in local space, which returns garbage colours (huge and negative).
    Texture coordinates survive instancing, so each triangle gets its own 2 x 2 texel block, with texels c0, c1, c2
    and c1 + c2 - c0: bilinear filtering between them is then exactly the linear blend of the three colours."""
    F = geo.F
    n = len(F)
    side = int(np.ceil(np.sqrt(n)))
    tex = np.zeros((2 * side, 2 * side, 3), dtype=np.float32)
    k = np.arange(n)
    bx, by = 2 * (k % side), 2 * (k // side)
    c0, c1, c2 = geo.C[F[:, 0]], geo.C[F[:, 1]], geo.C[F[:, 2]]
    tex[by, bx], tex[by, bx + 1], tex[by + 1, bx], tex[by + 1, bx + 1] = c0, c1, c2, c1 + c2 - c0
    size = 2.0 * side
    lo, hi = 0.5 + inset, 1.5 - inset
    uv = np.empty((n, 3, 2))
    uv[:, 0] = np.stack([bx + lo, by + lo], 1) / size
    uv[:, 1] = np.stack([bx + hi, by + lo], 1) / size
    uv[:, 2] = np.stack([bx + lo, by + hi], 1) / size
    soup = Geo(geo.V[F].reshape(-1, 3), np.arange(3 * n).reshape(-1, 3), geo.N[F].reshape(-1, 3), uv.reshape(-1, 2))
    return soup, tex


def to_mesh(name, geo, bsdf=None, emitter=None):
    """An in-memory mi.Mesh. bsdf may be a dict (loaded here) or a loaded BSDF; vertex colour becomes the
    'vertex_color' attribute (read it with {"type": "mesh_attribute", "name": "vertex_color"})."""
    import mitsuba as mi
    props = mi.Properties()
    if bsdf is not None:
        props["bsdf"] = mi.load_dict(bsdf) if isinstance(bsdf, dict) else bsdf
    if emitter is not None:
        props["emitter"] = mi.load_dict(emitter) if isinstance(emitter, dict) else emitter
    m = mi.Mesh(name, len(geo.V), len(geo.F), props, True, geo.UV is not None)
    p = mi.traverse(m)
    p["vertex_positions"] = np.ascontiguousarray(geo.V, dtype=F32).ravel()
    p["vertex_normals"] = np.ascontiguousarray(unit(geo.N), dtype=F32).ravel()
    p["faces"] = np.ascontiguousarray(geo.F, dtype=np.uint32).ravel()
    if geo.UV is not None:
        p["vertex_texcoords"] = np.ascontiguousarray(geo.UV, dtype=F32).ravel()
    p.update()
    if geo.C is not None:
        m.add_attribute("vertex_color", 3, np.ascontiguousarray(geo.C, dtype=F32).ravel())
    return m


# ----------------------------------------------------------------------------------------------------------------
# grids: every parametric surface below is a (nu, nv) grid of points
# ----------------------------------------------------------------------------------------------------------------

def grid(P, closed_v=False, uv=None, flip=False, pole0=None, pole1=None):
    """Triangulate a (nu, nv, 3) grid. closed_v: the last column repeats the first (a seam for the UVs), and
    normals are taken across it. pole0/pole1: the normal to use where the first/last row collapses to a point."""
    P = np.asarray(P, dtype=np.float64)
    nu, nv = P.shape[:2]
    du = np.empty_like(P)
    du[1:-1] = P[2:] - P[:-2]
    du[0] = P[1] - P[0]
    du[-1] = P[-1] - P[-2]
    dv = np.empty_like(P)
    dv[:, 1:-1] = P[:, 2:] - P[:, :-2]
    if closed_v:
        dv[:, 0] = dv[:, -1] = P[:, 1] - P[:, -2]
    else:
        dv[:, 0] = P[:, 1] - P[:, 0]
        dv[:, -1] = P[:, -1] - P[:, -2]
    N = np.cross(du, dv)
    ln = np.linalg.norm(N, axis=-1, keepdims=True)
    N = N / np.maximum(ln, 1e-12)
    if pole0 is not None:
        N[0] = pole0
    if pole1 is not None:
        N[-1] = pole1
    # rows next to a pole can still be degenerate: borrow from the neighbour
    bad = ln[..., 0] < 1e-10
    if bad.any() and pole0 is None and pole1 is None:
        N[bad] = (0, 1, 0)
    if flip:
        N = -N
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij")
    a = (i * nv + j).ravel()
    b = a + nv
    c = b + 1
    d = a + 1
    F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    if flip:
        F = F[:, ::-1]
    if uv is None:
        u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
        uv = np.stack([u, v], -1)
    return Geo(P.reshape(-1, 3), F, N.reshape(-1, 3), np.asarray(uv).reshape(-1, 2))


def ellipsoid(radii=(1, 1, 1), nu=64, nv=96, profile=None, power=1.0):
    """A (super)ellipsoid whose long axis is z (so stripes can run around the body). u runs tail (-z) to nose (+z),
    v around. profile(t), t in [-1, 1] along z, scales the cross-section; power < 1 squares the ends off a little,
    > 1 pinches them."""
    th = np.linspace(0, np.pi, nu)
    t = -np.cos(th)
    rho = np.sin(th) ** power
    if profile is not None:
        rho = rho * profile(t)
    ph = np.linspace(0, 2 * np.pi, nv)
    x = radii[0] * rho[:, None] * np.cos(ph)[None, :]
    y = radii[1] * rho[:, None] * np.sin(ph)[None, :]
    z = radii[2] * t[:, None] * np.ones_like(ph)[None, :]
    # du x dv with u toward +z and v counter-clockwise seen from +z points inward: flip
    return grid(np.stack([x, y, z], -1), closed_v=True, flip=True, pole0=(0, 0, 1), pole1=(0, 0, -1))


def sphere(radius=1.0, n=24):
    return ellipsoid((radius, radius, radius), nu=n, nv=2 * n)


# ----------------------------------------------------------------------------------------------------------------
# paths and tubes (legs, antennae, stems, branches)
# ----------------------------------------------------------------------------------------------------------------

def fillet(points, radius, n=7):
    """Round the corners of a polyline. Returns (path, u) where u is the position along the original polyline in
    joint units (0 at the first point, 1 at the second...), so radii given per joint can be interpolated."""
    P = np.asarray(points, dtype=np.float64)
    out, us = [P[0]], [0.0]
    for i in range(1, len(P) - 1):
        a, b = P[i] - P[i - 1], P[i + 1] - P[i]
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        d = min(radius, 0.45 * la, 0.45 * lb)
        A, B = P[i] - a / la * d, P[i] + b / lb * d
        for s in np.linspace(0, 1, n):
            out.append((1 - s) ** 2 * A + 2 * s * (1 - s) * P[i] + s * s * B)
            us.append(i - d / la * (1 - s) ** 2 + d / lb * s * s)
    out.append(P[-1])
    us.append(len(P) - 1.0)
    return np.array(out), np.array(us)


def resample(path, u=None, step=0.05):
    """Resample a polyline at even arc-length steps (linear); returns (path, u)."""
    P = np.asarray(path, dtype=np.float64)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    q = np.linspace(0, s[-1], n)
    out = np.stack([np.interp(q, s, P[:, k]) for k in range(3)], 1)
    return out, (np.interp(q, s, u) if u is not None else q / s[-1])


def catmull(points, per=8):
    """A smooth curve through the points (centripetal-ish Catmull-Rom, uniform parameter)."""
    P = np.asarray(points, dtype=np.float64)
    P = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for s in np.linspace(0, 1, per, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s * s
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * s ** 3))
    out.append(P[-2])
    return np.array(out)


def path_frames(path, ref=None):
    """Tangents and a twist-free pair of normals along a path (parallel transport). ref fixes the first normal."""
    P = np.asarray(path, dtype=np.float64)
    tan = np.empty_like(P)
    tan[1:-1] = P[2:] - P[:-2]
    tan[0] = P[1] - P[0]
    tan[-1] = P[-1] - P[-2]
    tan = unit(tan)
    ref = np.array(ref if ref is not None else (0.0, 1.0, 0.0), dtype=np.float64)
    n0 = ref - tan[0] * (ref @ tan[0])
    if np.linalg.norm(n0) < 1e-4:
        ref = np.array((1.0, 0.0, 0.0))
        n0 = ref - tan[0] * (ref @ tan[0])
    n0 = unit(n0)
    n1 = [n0]
    for i in range(1, len(P)):
        v = n1[-1] - tan[i] * (n1[-1] @ tan[i])
        n1.append(unit(v))
    n1 = np.array(n1)
    return tan, n1, np.cross(tan, n1)


def tube(path, radius, sides=14, ref=None, wide=None, caps=True, cap_rings=5):
    """A tube along a path. radius: scalar or per point. wide: optional per-point scale of the first normal axis
    (ref direction), to flatten the cross-section (pollen baskets, petals' midribs). Rounded caps."""
    P = np.asarray(path, dtype=np.float64)
    n = len(P)
    r = np.broadcast_to(np.asarray(radius, dtype=np.float64), (n,)).copy()
    w = np.ones(n) if wide is None else np.broadcast_to(np.asarray(wide, dtype=np.float64), (n,)).copy()
    tan, n1, n2 = path_frames(P, ref)
    cen, rad = P.copy(), r.copy()
    if caps:
        a = np.linspace(0, np.pi / 2, cap_rings + 1)[1:]
        head = [(P[0] - tan[0] * r[0] * np.sin(x), r[0] * np.cos(x)) for x in a[::-1]]
        tail = [(P[-1] + tan[-1] * r[-1] * np.sin(x), r[-1] * np.cos(x)) for x in a]
        cen = np.concatenate([[h[0] for h in head], P, [t[0] for t in tail]])
        rad = np.concatenate([[h[1] for h in head], r, [t[1] for t in tail]])
        k = cap_rings
        n1 = np.concatenate([np.repeat(n1[:1], k, 0), n1, np.repeat(n1[-1:], k, 0)])
        n2 = np.concatenate([np.repeat(n2[:1], k, 0), n2, np.repeat(n2[-1:], k, 0)])
        w = np.concatenate([np.repeat(w[:1], k), w, np.repeat(w[-1:], k)])
    ang = np.linspace(0, 2 * np.pi, sides + 1)
    ring = (np.cos(ang)[None, :, None] * n1[:, None, :] * w[:, None, None]
            + np.sin(ang)[None, :, None] * n2[:, None, :])
    G = cen[:, None, :] + rad[:, None, None] * ring
    return grid(G, closed_v=True, flip=True, pole0=tan[0] if caps else None, pole1=-tan[-1] if caps else None)


# ----------------------------------------------------------------------------------------------------------------
# thin sheets (wings, petals, leaves, grass blades)
# ----------------------------------------------------------------------------------------------------------------

def sheet(length, width_fn, nu=24, nv=7, bend=0.0, cup=0.0, twist=0.0, droop_fn=None, lead_fn=None):
    """A thin leaf-like sheet lying in the xz plane, growing along +z from the origin, facing +y.

    width_fn(s) gives the half-width at s in [0, 1]; bend curls it up (+) along its length (radians in total);
    cup folds the cross-section into a shallow V/U (radians); twist rotates the cross-section along the length.
    lead_fn(s) shifts the centre line sideways (asymmetric wings). UV: u along, v across."""
    s = np.linspace(0, 1, nu)
    c = np.linspace(-1, 1, nv)
    hw = np.array([width_fn(x) for x in s])
    # centre line: an arc in the yz plane
    if abs(bend) > 1e-6:
        ang = bend * s
        cz = length * np.sin(ang) / bend
        cy = length * (1 - np.cos(ang)) / bend
    else:
        ang = np.zeros_like(s)
        cz, cy = length * s, np.zeros_like(s)
    if droop_fn is not None:
        cy = cy + np.array([droop_fn(x) for x in s])
    lead = np.zeros_like(s) if lead_fn is None else np.array([lead_fn(x) for x in s])
    nrm = np.stack([np.zeros_like(s), np.cos(ang), -np.sin(ang)], 1)   # sheet normal along the centre line
    tw = twist * s
    X = (c[None, :] * hw[:, None]) * np.cos(tw)[:, None] + lead[:, None]
    lift = np.abs(c[None, :]) * hw[:, None] * np.sin(cup) + (c[None, :] * hw[:, None]) * np.sin(tw)[:, None]
    P = np.stack([X,
                  cy[:, None] + lift * nrm[:, 1][:, None],
                  cz[:, None] + lift * nrm[:, 2][:, None]], -1)
    return grid(P)


def outline_sheet(lead, trail, nv=9, camber=0.0):
    """A wing from its leading and trailing edge curves (two (n, 2) arrays of (span, chord) points with the same
    count). Lies in the xz plane: span along +x, chord along -z, facing +y. camber lifts the middle of the chord.
    UV: u = span, v = chord, both normalised to the wing's bounding box."""
    lead, trail = np.asarray(lead, dtype=np.float64), np.asarray(trail, dtype=np.float64)
    t = np.linspace(0, 1, nv)
    xy = lead[:, None, :] * (1 - t)[None, :, None] + trail[:, None, :] * t[None, :, None]
    chord = np.linalg.norm(trail - lead, axis=1)
    y = camber * chord[:, None] * np.sin(np.pi * t)[None, :]
    P = np.stack([xy[..., 0], y, -xy[..., 1]], -1)
    lo, hi = xy.reshape(-1, 2).min(0), xy.reshape(-1, 2).max(0)
    uv = (xy - lo) / (hi - lo)
    return grid(P, uv=uv, flip=False)


# ----------------------------------------------------------------------------------------------------------------
# implicit surfaces: model by adding and carving distance fields, then mesh with surface nets
# ----------------------------------------------------------------------------------------------------------------

def sd_ellipsoid(p, c, r):
    q = (p - np.asarray(c)) / np.asarray(r)
    k0 = np.linalg.norm(q, axis=-1)
    k1 = np.linalg.norm(q / np.asarray(r), axis=-1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def sd_sphere(p, c, r):
    return np.linalg.norm(p - np.asarray(c), axis=-1) - r


def sd_capsule(p, a, b, r):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    pa, ba = p - a, b - a
    h = np.clip((pa @ ba) / (ba @ ba), 0, 1)
    return np.linalg.norm(pa - h[..., None] * ba, axis=-1) - r


def smin(a, b, k):
    """Smooth union of two distances (k = blend width)."""
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def surface_nets(f, lo, hi, cell, project=2):
    """Mesh the zero level of f (negative inside) inside the box lo..hi with cells of the given size.

    Surface nets: one vertex per cell the surface crosses (the mean of its edge crossings), one quad per grid edge
    whose ends differ in sign. Vertices are then pushed onto the surface with a few Newton steps and the normals are
    the field's gradient, so the result is smooth however coarse the grid."""
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    n = np.maximum(np.ceil((hi - lo) / cell).astype(int) + 1, 3)
    ax = [lo[k] + cell * np.arange(n[k]) for k in range(3)]
    D = np.empty(tuple(n), dtype=np.float64)
    for i in range(n[0]):   # slab by slab keeps the memory flat
        yy, zz = np.meshgrid(ax[1], ax[2], indexing="ij")
        D[i] = f(np.stack([np.full_like(yy, ax[0][i]), yy, zz], -1))
    neg = D < 0
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    sl = lambda o, m: slice(o, m - 1 + o)
    cnt = np.zeros(tuple(n - 1), dtype=np.int32)
    for (i, j, k) in corners:
        cnt += neg[sl(i, n[0]), sl(j, n[1]), sl(k, n[2])]
    active = (cnt > 0) & (cnt < 8)
    idx = -np.ones(tuple(n - 1), dtype=np.int64)
    ci, cj, ck = np.nonzero(active)
    idx[ci, cj, ck] = np.arange(len(ci))
    acc = np.zeros((len(ci), 3))
    num = np.zeros(len(ci))
    base = np.stack([ax[0][ci], ax[1][cj], ax[2][ck]], 1)
    for a in range(8):
        for b in range(a + 1, 8):
            ca, cb = corners[a], corners[b]
            if sum(abs(ca[q] - cb[q]) for q in range(3)) != 1:
                continue
            da = D[ci + ca[0], cj + ca[1], ck + ca[2]]
            db = D[ci + cb[0], cj + cb[1], ck + cb[2]]
            cross = (da < 0) != (db < 0)
            t = np.where(cross, da / np.where(cross, da - db, 1.0), 0.0)
            p = (np.array(ca) + t[:, None] * (np.array(cb) - np.array(ca))) * cell
            acc += np.where(cross[:, None], p, 0.0)
            num += cross
    V = base + acc / num[:, None]
    quads = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        # grid edges along this axis whose other two coordinates are interior, so all four cells around them exist
        s0 = [slice(1, n[q] - 1) for q in range(3)]
        s1 = [slice(1, n[q] - 1) for q in range(3)]
        s0[axis], s1[axis] = slice(0, n[axis] - 1), slice(1, n[axis])
        e0, e1 = neg[tuple(s0)], neg[tuple(s1)]
        e = np.nonzero(e0 != e1)
        g = [e[q] + (0 if q == axis else 1) for q in range(3)]

        def cellidx(du, dv):
            c = [g[0], g[1], g[2]]
            c[u] = g[u] - du
            c[v] = g[v] - dv
            return idx[c[0], c[1], c[2]]

        q = np.stack([cellidx(1, 1), cellidx(0, 1), cellidx(0, 0), cellidx(1, 0)], 1)   # counter-clockwise seen from +axis
        q = np.where(e0[e][:, None], q, q[:, ::-1])                                      # outward = toward the positive side
        quads.append(q)
    Q = np.concatenate(quads)
    Q = Q[(Q >= 0).all(1)]
    F = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    e = cell * 0.25

    def grad(P):
        gx = f(P + (e, 0, 0)) - f(P - (e, 0, 0))
        gy = f(P + (0, e, 0)) - f(P - (0, e, 0))
        gz = f(P + (0, 0, e)) - f(P - (0, 0, e))
        return np.stack([gx, gy, gz], 1) / (2 * e)

    for _ in range(project):
        g = grad(V)
        V = V - (f(V) / np.maximum((g * g).sum(1), 1e-9))[:, None] * g
    return Geo(V, F, unit(grad(V)))


# ----------------------------------------------------------------------------------------------------------------
# scattering on surfaces, hair curves
# ----------------------------------------------------------------------------------------------------------------

def scatter(geo, count, rng, weight=None):
    """Area-weighted random points on a mesh. weight: optional per-vertex density (0..1). Returns positions,
    interpolated normals, and (face index, barycentrics) so any vertex attribute can be interpolated."""
    a, b, c = geo.V[geo.F[:, 0]], geo.V[geo.F[:, 1]], geo.V[geo.F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if weight is not None:
        area = area * weight[geo.F].mean(1)
    cdf = np.cumsum(area)
    f = np.searchsorted(cdf, rng.random(count) * cdf[-1])
    f = np.minimum(f, len(area) - 1)
    r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
    w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    P = (geo.V[geo.F[f]] * w[..., None]).sum(1)
    N = unit((geo.N[geo.F[f]] * w[..., None]).sum(1))
    return P, N, (f, w)


def interp(geo_attr, geo, fw):
    f, w = fw
    return (geo_attr[geo.F[f]] * w[..., None]).sum(1) if geo_attr.ndim > 1 else (geo_attr[geo.F[f]] * w).sum(1)


def strands(P, N, length, rng, comb=(0, 0, -1), comb_amount=0.5, jitter=0.35, curl=0.25, r_root=0.012, r_tip=0.004,
            gravity=0.0, root_color=(0.3, 0.2, 0.1), tip_color=(0.8, 0.6, 0.3), tint=0.08):
    """Fuzz as real geometry: one tapered three-sided strand per root, bent once, with colour running root to tip.

    (Mitsuba has B-spline curve shapes, but in the scalar variants of 3.9.1 they crash on rare rays, so hairs are
    triangles: 7 vertices and 9 faces each, smooth normals so they shade round.)
    length may be per hair. comb leans the hairs along a direction (its tangential part), jitter spreads them, curl
    bends each one, gravity drags the tips down, tint varies each hair's colour a little."""
    n = len(P)
    L = np.broadcast_to(np.asarray(length, dtype=np.float64), (n,)) * rng.uniform(0.7, 1.25, n)
    comb = np.asarray(comb, dtype=np.float64)
    tang = comb - N * (N @ comb)[:, None]
    d = unit(N + comb_amount * tang + jitter * rng.normal(size=(n, 3)))
    side = unit(np.cross(d, rng.normal(size=(n, 3))))
    bendv = side * (curl * L * rng.uniform(-1, 1, n))[:, None]
    root = P - d * (0.12 * L)[:, None]                       # start a little under the skin
    tip = P + d * L[:, None] + bendv + np.array([0, -1.0, 0]) * (gravity * L)[:, None]
    mid = root + (tip - root) * 0.5 - bendv * 0.3
    side2 = np.cross(d, side)
    ang = rng.uniform(0, 2 * np.pi, n)
    V = np.empty((n, 7, 3))
    Nn = np.empty((n, 7, 3))
    C = np.empty((n, 7, 3))
    rc = np.broadcast_to(np.asarray(root_color, dtype=np.float64), (n, 3))      # one colour, or one per hair
    tc = np.broadcast_to(np.asarray(tip_color, dtype=np.float64), (n, 3))
    shade = 1 + tint * rng.uniform(-1, 1, n)[:, None]
    r_mid = 0.7 * r_root + 0.3 * r_tip
    for k in range(3):
        a = ang + k * 2 * np.pi / 3
        radial = np.cos(a)[:, None] * side + np.sin(a)[:, None] * side2
        V[:, k] = root + radial * r_root
        V[:, 3 + k] = mid + radial * r_mid
        Nn[:, k] = Nn[:, 3 + k] = radial
        C[:, k] = rc * shade
        C[:, 3 + k] = (0.55 * rc + 0.45 * tc) * shade
    V[:, 6] = tip
    Nn[:, 6] = unit(tip - mid)
    C[:, 6] = tc * shade
    tmpl = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5], [3, 4, 6], [4, 5, 6], [5, 3, 6]])
    F = (np.arange(n)[:, None, None] * 7 + tmpl[None, :, :]).reshape(-1, 3)
    return Geo(V.reshape(-1, 3), F, Nn.reshape(-1, 3), None, C.reshape(-1, 3))


def to_transform(M):
    import mitsuba as mi
    return mi.ScalarTransform4f(np.asarray(M, dtype=np.float64).tolist())
