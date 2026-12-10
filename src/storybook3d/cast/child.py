"""Rafi, the five-year-old boy of *Clover and the Honey Dance*, as parameterised geometry for Blender + Cycles.

    root = make_child(collection, outfit="summer", pose="stand", expression="gentle_smile")

Units are bee units (1 unit = 2 mm): he stands about 550 units tall to the tip of his cowlick. His own axes:
forward = -Y, up = +Z, his LEFT = +X; the root's origin is on the ground under his pelvis.

How he is built: a posed skeleton (joint angles, plus optional reach targets for the hands) places signed-distance
shapes; the skin is their smooth union, meshed per region with sparse surface nets (head, each arm with its hand,
torso and legs). Clothes are looser shells driven by the same skeleton, meshed, trimmed at the openings and given
thickness by a Solidify modifier. Eyes are separate balls (sclera, a dished iris, a clear bulged cornea) that turn
toward a gaze point. Hair, brows and lashes are native hair curves. Everything random comes from `seed`.

The look (CAST.md): light brown skin, straight black hair with a cowlick at the crown, brown eyes, round cheeks; an
orange-and-white striped T-shirt, navy shorts, green rubber boots; in autumn a mustard knitted jumper over the tee.
"""
import math

import bpy
import numpy as np

from .. import core as kit
from ..core import Geo, lin, lin3, rot, frame, apply, unit, smoothstep, smin, smax

# ------------------------------------------------------------------------------------------------- design constants

SKIN = "#c48a5e"
SKIN_BLUSH = "#c8674f"
SKIN_LIP = "#b0604f"
SKIN_PALM = "#d39f78"
SKIN_SHADE = "#8a5536"        # lash line, creases
SKIN_RIM = "#c98272"          # the wet inner edge of the lids
HAIR = "#0d0b0a"
SCALP = "#15110e"
IRIS_DARK, IRIS_MID, IRIS_LIGHT, LIMBUS = "#2e1b0f", "#6e421f", "#a8702f", "#160c07"
SCLERA, SCLERA_EDGE = "#f3eee8", "#e2c5b8"
TEE_ORANGE, TEE_WHITE = "#f08a24", "#f7f4ee"
SHORTS = "#2f4166"
BOOT = "#4f8a3a"
JUMPER = "#d9a43a"
MOUTH_IN = "#5a1d1a"
TONGUE = "#d0706c"
TEETH = "#f4efe6"

SIDES = (("L", 1.0), ("R", -1.0))

# skeleton, rest pose (standing, arms hanging): lengths in units
ANKLE_H = 15.0                # ankle joint above the sole
SHIN, THIGH = 86.0, 92.0
HIP_X, HIP_Z = 21.0, -12.0    # hip joints in the pelvis frame
WAIST_Z, CHEST_Z = 30.0, 42.0
NECK = (0.0, 3.0, 50.0)       # neck base in the chest frame
HEAD_PIVOT = (0.0, -2.0, 22.0)   # top of the neck, in the neck frame
HEAD_C = (0.0, -8.0, 75.0)    # head centre from the pivot, in the head frame
SHOULDER = (48.0, 2.0, 34.0)  # left shoulder joint in the chest frame
UPPER, FORE = 68.0, 60.0

# head, in its own frame (origin at the head centre, face toward -Y)
CRANIUM_C, CRANIUM_R = (0.0, 8.0, 14.0), (74.0, 84.0, 72.0)
JAW_C, JAW_R = (0.0, -6.0, -27.0), (66.0, 57.0, 46.0)
CHEEK_C, CHEEK_R = (35.0, -38.5, -33.0), (26.0, 26.0, 26.0)
CHEEK_K, CHIN_K = 16.0, 24.0  # blend radii of the cheeks and the chin into the head
# soft fills that round the face, each (centre, radius, blend), mirrored left and right: the cheekbone beside the
# eye (so the far eye sits inside the outline in a three-quarter view) and the jowl between cheek and chin
FACE_FILL = (((48.0, -29.0, -9.0), 25.5, 10.0), ((22.0, -44.0, -52.0), 17.0, 14.0))
CHIN_C, CHIN_R = (0.0, -46.0, -58.0), 13.0
EYE_C, EYE_R = (34.0, -38.5, -6.0), 24.0      # left eye centre; the right is mirrored
EYE_YAW = 5.0                 # the eye sockets face a little outward
# where he looks: the eyes take the first few degrees of a gaze and the head follows for the rest (see head_follow)
EYE_EASE = (8.0, 6.0)         # how far the eyes turn (sideways, up or down, degrees) before the head starts to follow
EYE_LIMIT = (24.0, -20.0, 18.0)   # the most they turn: sideways, down, up
GAZE_NEAR = 700.0             # the nearest point the two eyes converge on, units
HEAD_LIMIT = (60.0, -36.0, 32.0)  # how far the head follows a gaze from the chest: to a side, up, down (degrees)
IRIS_R = 13.6
LID = 2.4                     # lid thickness over the ball
SOCKET = 9.5                  # how deep the socket is opened behind the lids (deeper than the iris's dish)
THM = math.asin(19.0 / 24.0)
NASAL = 0.88                  # the opening reaches this share of THM on the nose side      # half width of the eye opening, as an angle on the ball
NOSE_TIP = (0.0, -70.5, -22.0)
MOUTH_Z = -48.0
EAR_C, EAR_R = (74.0, 6.0, -10.0), (4.8, 13.0, 20.0)
WHORL_AZ, WHORL_EL = 168.0, 72.0              # the crown whorl the hair grows from (degrees; 180 = straight back)

# hand, right-hand canonical frame: origin at the wrist, +Y along the fingers, +Z out of the palm, thumb toward +X
PALM_T = 5.0
FINGERS = (                    # MCP joint (x, y), length, radius, fan (degrees, + toward the little finger)
    ((8.7, 28.5), 20.0, 3.3, -5.0),
    ((2.9, 30.0), 22.5, 3.4, -1.0),
    ((-2.9, 29.0), 20.5, 3.2, 4.0),
    ((-8.5, 26.0), 16.0, 2.9, 10.0),
)
PHALANX = (0.44, 0.31, 0.25)
GRIP_TILT = 12.0              # a held handle runs across the palm, tilted this much toward the fingers
RELAXED = ((14, 22, 14), (17, 26, 16), (21, 30, 18), (26, 34, 20))

# clothes
SLEEVE_R = (16.3, 1.6)        # the tee's short sleeve: radius at the shoulder, and how much it widens by the elbow
SLEEVE_OUT = 2.2              # how far a sleeve sits outward from the arm, so it clears the body at the armpit
LAP_HIP_FLEX = 30.0           # hip flexion (degrees) from which the thighs count as raised into a lap the top rests on

DEFAULT_POSE = dict(
    turn=0.0, lean=0.0, roll=0.0,       # pelvis: about up (+ to his left), forward, sideways (degrees)
    pelvis_height=None,                 # None: the lowest foot, knee or seat rests on the ground (z = 0)
    spine_bend=0.0, spine_side=0.0, spine_twist=0.0,    # whole spine: forward, toward his left, turning left
    head_turn=0.0, head_nod=0.0, head_tilt=0.0,         # + left, + down, + toward his left shoulder
    gaze=None,                          # point the eyes aim at, in his own space (or ("frame", point)); None: ahead
    head_follow=0.9,                    # share of a wide gaze the head takes over by turning (0: the eyes do it all);
                                        # it nods for three quarters as much, so a downward look keeps the face in view
    hip_L=(0.0, 5.0, 2.5), hip_R=(0.0, 5.0, 2.5),       # (forward, toes out, sideways)
    knee_L=0.0, knee_R=0.0,             # bend
    ankle_L=None, ankle_R=None,         # None: the foot lies flat; a number: toes up from the shin's right angle
    shoulder_L=(0.0, 11.0, 0.0), shoulder_R=(0.0, 11.0, 0.0),   # (forward, sideways, twist)
    elbow_L=10.0, elbow_R=10.0,         # bend
    hand_L=None, hand_R=None,           # dict, see Rig._arm: reach targets, orientation, what it holds, finger curl
)

DEFAULT_EXPRESSION = dict(
    eye_open=0.85,      # upper lid: 0.6 sleepy .. 0.85 relaxed .. 1.1 wide
    lower_lid=0.0,      # 0 .. 1: the lower lid pushed up by a smile
    brow_raise=0.0,     # -1 .. 1
    brow_inner=0.0,     # + lifts the inner ends (wonder), - lowers them (concentration)
    smile=0.3,          # 0 .. 1
    mouth_open=0.0,     # 0 closed .. 1
    tongue=0.0,         # 0 .. 1: the tip of the tongue at the corner of the mouth
    pupil=0.42,         # pupil radius as a share of the iris
)

EXPRESSIONS = {
    "wonder": dict(eye_open=1.1, brow_raise=0.7, brow_inner=0.5, smile=0.2, mouth_open=0.32, pupil=0.48),
    "gentle_smile": dict(eye_open=0.88, lower_lid=0.3, brow_raise=0.15, smile=0.6, pupil=0.44),
    "happy_smile": dict(eye_open=0.84, lower_lid=0.6, brow_raise=0.35, smile=1.0, mouth_open=0.75, pupil=0.44),
    "concentrating": dict(eye_open=0.78, lower_lid=0.35, brow_raise=-0.5, brow_inner=-0.7, smile=0.1, tongue=1.0,
                          pupil=0.4),
}

# ------------------------------------------------------------------------------------------------- small maths


def to_local(p, M):
    """Points (N,3) float32 into the frame M (4x4)."""
    return (p - M[:3, 3].astype(np.float32)) @ M[:3, :3].astype(np.float32)


def sd_sphere(p, c, r):
    return np.linalg.norm(p - np.asarray(c, np.float32), axis=-1) - np.float32(r)


def sd_ellipsoid(p, r):
    r = np.asarray(r, np.float32)
    k0 = np.linalg.norm(p / r, axis=-1)
    k1 = np.linalg.norm(p / (r * r), axis=-1)
    return np.where(k0 < 1e-4, -r.min(), k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)).astype(np.float32)


def sd_round_box(p, half, r):
    q = np.abs(p) - (np.asarray(half, np.float32) - np.float32(r))
    return (np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(-1), 0.0) - r).astype(np.float32)


def sd_capsule(p, a, b, ra, rb=None):
    return kit.sd_capsule(p, a, b, ra, rb).astype(np.float32)


def sd_chain(p, pts, radii):
    """A tapered tube through pts (K,3) with radii (K,): the minimum over its capsules."""
    d = np.full(len(p), 1e3, np.float32)
    for i in range(len(pts) - 1):
        d = np.minimum(d, sd_capsule(p, pts[i], pts[i + 1], radii[i], radii[i + 1]))
    return d


def gradient(field, p, h=0.05):
    p = np.asarray(p, np.float32)
    return np.stack([(field(p + d) - field(p - d)) / (2 * h) for d in (np.float32(h) * np.eye(3, dtype=np.float32))], 1)


def project(field, p, steps=4, h=0.05):
    """Pull points onto the zero set of a field with Newton steps."""
    p = np.asarray(p, np.float64).copy()
    for _ in range(steps):
        q = p.astype(np.float32)
        g = gradient(field, q, h)
        p -= field(q)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-9)
    return p


def graded_axis(lo, hi, fine, coarse, f0, f1, ramp):
    """Lattice coordinates from lo to hi whose spacing is `fine` between f0 and f1 and grows to `coarse` over the
    distance `ramp` outside that span."""
    out, x = [float(lo)], float(lo)
    while x < hi:
        away = max(f0 - x, x - f1, 0.0)
        x += fine + (coarse - fine) * min(away / ramp, 1.0)
        out.append(x)
    return np.array(out)


def mesh_field(field, lo=None, hi=None, cell=None, axes=None, block=4, lipschitz=1.6, steps=3, chunk=250_000):
    """Sparse surface nets: mesh the zero set of field((N,3) float32) -> (N,) on a lattice. The lattice is either
    the box lo..hi in cubes of side `cell`, or three arrays of coordinates (`axes`, for a lattice that is finer
    where the detail is). The field is sampled at the centres of blocks of cells first and at the lattice points
    only in blocks near the surface, so the cost follows the surface area. Vertices are pulled onto the surface
    with Newton steps. Returns a Geo of quads with outward winding."""
    if axes is None:
        lo = np.asarray(lo, np.float64)
        count = np.maximum(np.ceil((np.asarray(hi, np.float64) - lo) / (cell * block)).astype(np.int64), 1) * block + 1
        axes = [lo[i] + np.arange(count[i]) * cell for i in range(3)]
    else:
        axes = [np.asarray(a, np.float64) for a in axes]
        for i in range(3):                                           # whole blocks: extend with the last spacing
            extra = (-(len(axes[i]) - 1)) % block
            if extra:
                step = axes[i][-1] - axes[i][-2]
                axes[i] = np.concatenate([axes[i], axes[i][-1] + step * np.arange(1, extra + 1)])
    n = np.array([len(a) for a in axes], np.int64)
    nb = (n - 1) // block
    widest = max(float(np.diff(a).max()) for a in axes)
    finest = min(float(np.diff(a).min()) for a in axes)

    def evaluate(P):
        out = np.empty(len(P), np.float32)
        for i in range(0, len(P), chunk):
            out[i:i + chunk] = field(P[i:i + chunk])
        return out

    mids = [0.5 * (a[:-1:block] + a[block::block]) for a in axes]
    halves = [0.5 * (a[block::block] - a[:-1:block]) for a in axes]
    C = np.stack(np.meshgrid(*mids, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    reach = np.sqrt(sum(h ** 2 for h in np.meshgrid(*halves, indexing="ij"))).ravel()
    act = np.flatnonzero(np.abs(evaluate(C)) < lipschitz * reach + widest)
    del C, reach
    if not len(act):
        return Geo(np.zeros((0, 3)))
    bi = np.stack(np.unravel_index(act, nb), 1) * block
    s1, s2 = int(n[1] * n[2]), int(n[2])
    o = np.stack(np.meshgrid(*[np.arange(block + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    lin_i = np.unique(((bi[:, 0] * s1 + bi[:, 1] * s2 + bi[:, 2])[:, None]
                       + (o[:, 0] * s1 + o[:, 1] * s2 + o[:, 2])[None, :]).ravel())
    del bi
    ijk = np.stack([lin_i // s1, (lin_i // s2) % n[1], lin_i % n[2]], 1).astype(np.int32)
    ax32 = [a.astype(np.float32) for a in axes]
    where = lambda idx: np.stack([ax32[k][idx[:, k]] for k in range(3)], 1)
    val = evaluate(where(ijk))
    neg = val < 0
    m = n - 1
    ids, pos_all, quads = [], [], []
    for axis, stride in enumerate((s1, s2, 1)):
        nxt = lin_i + stride
        j = np.minimum(np.searchsorted(lin_i, nxt), len(lin_i) - 1)
        e = np.flatnonzero((lin_i[j] == nxt) & (ijk[:, axis] < n[axis] - 1) & (neg != neg[j]))
        av, bv = val[e], val[j[e]]
        idx = ijk[e].astype(np.int64)
        pos = where(idx)
        A = ax32[axis]
        pos[:, axis] += (av / (av - bv)) * (A[idx[:, axis] + 1] - A[idx[:, axis]])
        del nxt, j
        u, v = (axis + 1) % 3, (axis + 2) % 3
        ok = np.ones(len(e), bool)
        cs = []
        for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            c = idx.copy()
            c[:, u] += du
            c[:, v] += dv
            ok &= (c[:, u] >= 0) & (c[:, u] < m[u]) & (c[:, v] >= 0) & (c[:, v] < m[v])
            cs.append(c[:, 0] * s1 + c[:, 1] * s2 + c[:, 2])
        cs = np.stack(cs, 1)[ok]
        ids.append(cs.ravel())
        pos_all.append(np.repeat(pos[ok], 4, axis=0))
        quads.append((len(cs), ~(av[ok] < 0)))
    del ijk, lin_i, val, neg
    ids, pos_all = np.concatenate(ids), np.concatenate(pos_all)
    uniq, inv = np.unique(ids, return_inverse=True)
    del ids
    cnt = np.bincount(inv, minlength=len(uniq))
    verts = np.stack([np.bincount(inv, weights=pos_all[:, k], minlength=len(uniq)) for k in range(3)], 1) / cnt[:, None]
    del pos_all
    out, at = [], 0
    for count, flip in quads:
        q = inv[at:at + count * 4].reshape(-1, 4).copy()
        q[flip] = q[flip][:, ::-1]
        out.append(q)
        at += count * 4
    h = finest * 0.25
    for _ in range(steps):
        p = verts.astype(np.float32)
        f = evaluate(p)
        g = np.stack([(evaluate(p + d) - evaluate(p - d)) / (2 * h) for d in (np.float32(h) * np.eye(3, dtype=np.float32))], 1)
        step = f[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-9)
        ln = np.linalg.norm(step, axis=1, keepdims=True)
        verts = verts - step * np.minimum(1.0, widest / np.maximum(ln, 1e-9))    # never further than one cell
    return Geo(verts, np.concatenate(out))


def trim(geo, outer, cuts, cell):
    """Open the flat ends of a shell. cuts: [(value, where)], two functions of points (N,3) float32: value is 0
    on an end's plane and where says which part of the shell the end belongs to. A face is removed when all its
    corners lie on the plane; the new open edges are then slid along the shell onto the plane, so every opening
    ends on a clean line. Returns the trimmed Geo and, per cut, a list holding the opening's edge as vertex indices in
    order round it (empty when the cut opened nothing)."""
    q = geo.quads
    c = geo.verts[q].mean(1).astype(np.float32)
    v32 = geo.verts.astype(np.float32)
    drop = np.zeros(len(q), bool)
    for value, where in cuts:
        drop |= where(c) & (value(v32) > -0.2 * cell)[q].all(1)
    q = q[~drop]
    used = np.unique(q)
    remap = np.full(len(geo.verts), -1, np.int64)
    remap[used] = np.arange(len(used))
    verts, q = geo.verts[used].copy(), remap[q]
    nv = len(verts)
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    bv = np.unique(e[~np.isin(e[:, 0] * nv + e[:, 1], e[:, 1] * nv + e[:, 0])])       # vertices on an open edge
    by_cut = [[] for _ in cuts]
    if len(bv) and cuts:
        p = verts[bv].astype(np.float32)
        vals = np.stack([np.where(where(p), np.abs(value(p)), 1e9) for value, where in cuts])
        k, ok = vals.argmin(0), vals.min(0) < 3.0 * cell
        for j, (value, _) in enumerate(cuts):
            sel = bv[(k == j) & ok]
            if len(sel) < 8:
                continue
            P = verts[sel]
            for _ in range(5):
                P = project(value, P, 1)
                P = project(outer, P, 1)
            verts[sel] = P
            # one opening per cut: order its edge by angle about its own centre, in its own plane
            c = P.mean(0)
            axes = np.linalg.svd(P - c, full_matrices=False)[2]
            by_cut[j].append(sel[np.argsort(np.arctan2((P - c) @ axes[1], (P - c) @ axes[0]))])
    return Geo(verts, q), by_cut


def loop_tube(verts, loop, radius, sides=8, smooth=3):
    """A closed tube along an edge loop (a hem, a rim)."""
    P = verts[loop]
    for _ in range(smooth):
        P = 0.25 * np.roll(P, 1, 0) + 0.5 * P + 0.25 * np.roll(P, -1, 0)
    n = max(24, len(P) // 2)
    P = kit.polyline(P, n, closed=True)
    return kit.tube(np.concatenate([P, P[:1]]), radius, sides, round_start=False, round_end=False)


# ------------------------------------------------------------------------------------------------- the skeleton


def head_follow(yaw, pitch, follow):
    """How far the head turns and nods (degrees: + to his left, + down, as head_turn and head_nod) to follow a gaze
    `yaw` degrees to his left and `pitch` up of where his head faces. The eyes take the first EYE_EASE degrees;
    the head takes `follow` (0..1) of the rest sideways and three quarters of that up or down, so a downward look
    keeps his face in view."""
    dturn = follow * (yaw - float(np.clip(yaw, -EYE_EASE[0], EYE_EASE[0])))
    dnod = -(0.75 * follow * (pitch - float(np.clip(pitch, -EYE_EASE[1], EYE_EASE[1]))))
    return dturn, dnod


class Rig:
    """The posed skeleton, the skin and cloth distance fields built on it, and the frames a shot can refer to.

    Frames (4x4, in his own space) are in `self.F`: 'pelvis', 'waist', 'chest', 'neck', 'head', 'eye_L', 'eye_R',
    'foot_L', 'foot_R', 'hand_L', 'hand_R'. Joint positions are in `self.J`: 'hip_L', 'knee_L', 'ankle_L',
    'shoulder_L', 'elbow_L', 'wrist_L' (and _R), 'neck', 'head'.

    A pose value that names a place may be a point in his own space or ("frame", point in that frame); a direction
    likewise. hand_L / hand_R take a dict with any of:
      at       where the wrist goes            grip    where the middle of a held handle (or ball) goes
      lens     where a held magnifying glass's lens centre goes, with reach = its distance from the grip centre
      lens_face  a point the lens's face is turned to (a camera that must see into it): the handle is laid across
               that line of sight, and place_in_hand() turns the glass about its handle to match
      fingers, palm     directions of the fingers and of the palm's face
      handle, palm      direction of a held handle (toward the thumb side) and of the palm's face (without
               palm the hand carries on from the arm)
      elbow    direction the elbow leans toward
      hold     None, "handle" or "ball", with hold_radius: the fingers close until they touch it
      curl     0 open .. 1 fist when nothing is held; spread: 0 .. 1.5 fan of the fingers
    Without a reach target the arm follows shoulder_* and elbow_*.
    """

    def __init__(self, pose, expr):
        self.pose, self.expr = pose, expr
        F, J = {}, {}
        self.F, self.J = F, J
        Rp = rot("z", pose["turn"]) @ rot("x", pose["lean"]) @ rot("y", pose["roll"])

        # legs first, from a pelvis at the origin, to find the ground
        legs, low = {}, []
        for s, sx in SIDES:
            flex, splay, side = pose[f"hip_{s}"]
            hip = Rp @ np.array([sx * HIP_X, 0.0, HIP_Z])
            Rt = Rp @ rot("z", sx * splay) @ rot("y", -sx * side) @ rot("x", -flex)
            knee = hip + Rt @ np.array([0.0, 0.0, -THIGH])
            Rs = Rt @ rot("x", pose[f"knee_{s}"])
            ankle = knee + Rs @ np.array([0.0, 0.0, -SHIN])
            a = pose[f"ankle_{s}"]
            if a is None:
                fwd = np.cross(Rs[:, 0], [0.0, 0.0, 1.0])
                fwd[2] = 0.0
                fwd = unit(fwd) if np.linalg.norm(fwd) > 1e-3 else np.array([0.0, -1.0, 0.0])
                Rf = np.stack([np.cross(-fwd, [0.0, 0.0, 1.0]), -fwd, [0.0, 0.0, 1.0]], 1)
            else:
                Rf = Rs @ rot("x", -a)
            legs[s] = (hip, knee, ankle, Rt, Rs, Rf)
            sole = [ankle + Rf @ np.array([x, y, -ANKLE_H]) for x in (-12.0, 12.0) for y in (-40.0, 16.0)]
            low += [p[2] for p in sole]
            low += [knee[2] - 16.0, ankle[2] - 15.0, (ankle + Rf @ np.array([0.0, -31.0, -4.0]))[2] - 13.2]
        low.append((Rp @ np.array([0.0, 4.0, -4.0]))[2] - 34.0)
        z0 = -min(low) if pose["pelvis_height"] is None else float(pose["pelvis_height"])
        origin = np.array([0.0, 0.0, z0])
        F["pelvis"] = frame(origin, Rp)
        for s, _ in SIDES:
            hip, knee, ankle, Rt, Rs, Rf = legs[s]
            J[f"hip_{s}"], J[f"knee_{s}"], J[f"ankle_{s}"] = hip + origin, knee + origin, ankle + origin
            F[f"thigh_{s}"], F[f"shin_{s}"] = frame(hip + origin, Rt), frame(knee + origin, Rs)
            F[f"foot_{s}"] = frame(ankle + origin, Rf)

        # spine, neck, head
        half = rot("z", pose["spine_twist"] / 2) @ rot("x", pose["spine_bend"] / 2) @ rot("y", pose["spine_side"] / 2)
        Rw = Rp @ half
        F["waist"] = frame(apply(F["pelvis"], [0.0, 0.0, WAIST_Z]), Rw)
        Rc = Rw @ half
        F["chest"] = frame(apply(F["waist"], [0.0, 0.0, CHEST_Z]), Rc)
        self.eye_M = {}
        for s, sx in SIDES:
            Rz = rot("z", sx * EYE_YAW)
            self.eye_M[s] = np.stack([Rz @ [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], Rz @ [0.0, -1.0, 0.0]], 1)   # x left, y up, z out
        turn, nod = float(pose["head_turn"]), float(pose["head_nod"])
        self._place_head(turn, nod)
        # a wide gaze turns the head, from where the pose's own head_turn and head_nod put it. A gaze at something
        # placed after the head (a hand) leaves the head where the pose put it; _gaze() still aims the eyes there
        target = None if pose["gaze"] is None else self._placed_point(pose["gaze"])
        if target is not None and pose["head_follow"] > 0:
            d = unit(target - apply(F["head"], [0.0, EYE_C[1], EYE_C[2]])) @ F["head"][:3, :3]
            yaw, pitch = math.degrees(math.atan2(d[0], -d[1])), math.degrees(math.asin(np.clip(d[2], -1, 1)))
            dturn, dnod = head_follow(yaw, pitch, pose["head_follow"])
            turn = float(np.clip(turn + dturn, -HEAD_LIMIT[0], HEAD_LIMIT[0]))
            nod = float(np.clip(nod + dnod, HEAD_LIMIT[1], HEAD_LIMIT[2]))
            self._place_head(turn, nod)
        self.head_angles = (turn, nod, float(pose["head_tilt"]))
        J["neck"], J["head"] = F["neck"][:3, 3], F["head"][:3, 3]

        # arms
        self.hands = {}
        self.grip_roll = {s: 0.0 for s, _ in SIDES}     # how far a held glass is turned about its handle (degrees)
        self._hand_mirror = {}
        for s, sx in SIDES:
            J[f"shoulder_{s}"] = apply(F["chest"], np.array(SHOULDER) * [sx, 1, 1])
        for s, sx in SIDES:
            self._arm(s, sx)
        self._gaze()
        self._mouth()

    def _place_head(self, turn, nod):
        """Neck, head and eye frames for a head turn and nod (degrees, relative to the chest)."""
        F, tilt, Rc, k = self.F, self.pose["head_tilt"], self.F["chest"][:3, :3], 0.35
        Rn = Rc @ rot("z", k * turn) @ rot("x", k * nod) @ rot("y", k * tilt)
        F["neck"] = frame(apply(F["chest"], NECK), Rn)
        Rh = Rc @ rot("z", turn) @ rot("x", nod) @ rot("y", tilt)
        F["head"] = frame(apply(F["neck"], HEAD_PIVOT) + Rh @ np.array(HEAD_C), Rh)
        for s, sx in SIDES:
            F[f"eye_{s}"] = F["head"] @ frame(np.array(EYE_C) * [sx, 1, 1], self.eye_M[s])

    # -- places and directions named in a pose
    def _placed_point(self, v):
        """point(v), or None while v names a frame or joint that has not been placed yet."""
        if isinstance(v, (tuple, list)) and len(v) == 2 and isinstance(v[0], str) and v[0] not in self.F and v[0] not in self.J:
            return None
        return self.point(v)

    def point(self, v):
        if isinstance(v, (tuple, list)) and len(v) == 2 and isinstance(v[0], str):
            if v[0] in self.F:
                return apply(self.F[v[0]], np.asarray(v[1], np.float64))
            return self.J[v[0]] + np.asarray(v[1], np.float64)          # a joint: the offset is in his own axes
        return np.asarray(v, np.float64)

    def direction(self, v):
        if isinstance(v, (tuple, list)) and len(v) == 2 and isinstance(v[0], str):
            return unit(self.F[v[0]][:3, :3] @ np.asarray(v[1], np.float64))
        return unit(np.asarray(v, np.float64))

    def _gaze(self):
        """Eye rotations (each ball's local +Z is its line of sight), limited to what an eye can do."""
        self.eye_R, self.gaze_pitch = {}, {}
        g = self.pose["gaze"]
        if g is not None:
            # both eyes aim along the line to the target but never converge nearer than GAZE_NEAR: at arm's
            # length truly converged eyes read as crossed
            mid = apply(self.F["head"], [0.0, EYE_C[1], EYE_C[2]])
            if isinstance(g, (tuple, list)) and g[0] in ("eye_L", "eye_R"):       # a gaze sighted along one eye
                mid = self.F[g[0]][:3, 3]
            to = self.point(g) - mid
            far = mid + unit(to) * max(float(np.linalg.norm(to)), GAZE_NEAR)
        for s, _ in SIDES:
            E = self.F[f"eye_{s}"]
            yaw = pitch = 0.0
            if g is not None:
                d = unit(far - E[:3, 3]) @ E[:3, :3]
                yaw = float(np.clip(math.degrees(math.atan2(d[0], d[2])), -EYE_LIMIT[0], EYE_LIMIT[0]))
                pitch = float(np.clip(math.degrees(math.asin(np.clip(d[1], -1, 1))), EYE_LIMIT[1], EYE_LIMIT[2]))
            else:
                yaw = -0.6 * EYE_YAW * (1.0 if s == "L" else -1.0)   # nearly parallel, straight ahead of the head
            self.eye_R[s] = rot("y", yaw) @ rot("x", -pitch)
            self.gaze_pitch[s] = pitch
        gp = 0.5 * (self.gaze_pitch["L"] + self.gaze_pitch["R"])
        self.gaze_pitch = {"L": gp, "R": gp}

    def _arm(self, s, sx):
        pose, F, J = self.pose, self.F, self.J
        spec = dict(pose[f"hand_{s}"] or {})
        S = J[f"shoulder_{s}"]
        Rc = F["chest"][:3, :3]
        thumb = -sx                                                   # the thumb's side in the hand frame's x
        a_local = np.array([thumb * math.cos(math.radians(GRIP_TILT)), math.sin(math.radians(GRIP_TILT)), 0.0])
        hold, hr = spec.get("hold"), float(spec.get("hold_radius", 5.0))
        g_local = np.array([thumb * 0.5, 21.5, PALM_T + hr + 0.2])    # centre of what is held, hand frame
        Rh = None
        face = None
        if "handle" in spec:
            d = self.direction(spec["handle"])
            if "lens" in spec and spec.get("lens_face") is not None:
                # the lens is to face a point: lay the handle across that line of sight
                face = unit(self.point(spec["lens_face"]) - self.point(spec["lens"]))
                d = unit(d - face * (d @ face))
            if "palm" in spec:
                pn = self.direction(spec["palm"])
            else:                                                     # no palm given: the hand carries on from the arm
                reach = spec.get("lens", spec.get("grip", spec.get("at")))
                arm = unit(self.point(reach) - S) if reach is not None else Rc @ np.array([0.0, 0.0, -1.0])
                arm = arm - d * (arm @ d)
                pn = np.cross(thumb * d, unit(arm)) if np.linalg.norm(arm) > 1e-3 else Rc @ np.array([sx, 0.0, 0.0])
            pn = unit(pn - d * (pn @ d))
            BW = np.stack([d, np.cross(pn, d), pn], 1)
            BL = np.stack([a_local, np.cross([0.0, 0.0, 1.0], a_local), [0.0, 0.0, 1.0]], 1)
            Rh = BW @ BL.T
        elif "fingers" in spec:
            y = self.direction(spec["fingers"])
            pn = self.direction(spec.get("palm", (-sx, 0.0, 0.0)))
            pn = unit(pn - y * (pn @ y))
            Rh = np.stack([np.cross(y, pn), y, pn], 1)
        target = None
        if "lens" in spec and Rh is not None:
            grip = self.point(spec["lens"]) - Rh @ a_local * float(spec.get("reach", 60.0))
            target = grip - Rh @ g_local
        elif "grip" in spec and Rh is not None:
            target = self.point(spec["grip"]) - Rh @ g_local
        elif "at" in spec:
            target = self.point(spec["at"])
        if target is not None:
            v = target - S
            dist = float(np.clip(np.linalg.norm(v), abs(UPPER - FORE) + 2.0, UPPER + FORE - 0.5))
            u = unit(v)
            hint = self.direction(spec.get("elbow", (sx * 0.5, 0.5, -1.0)))
            w = hint - u * (hint @ u)
            w = unit(w) if np.linalg.norm(w) > 1e-4 else unit(np.cross(u, [1.0, 0.0, 0.0]))
            a = (UPPER ** 2 - FORE ** 2 + dist ** 2) / (2 * dist)
            E = S + a * u + math.sqrt(max(UPPER ** 2 - a * a, 0.0)) * w
            W = S + dist * u
        else:
            fwd, side, twist = pose[f"shoulder_{s}"]
            Ru = Rc @ rot("y", -sx * side) @ rot("x", -fwd) @ rot("z", sx * twist)
            E = S + Ru @ np.array([0.0, 0.0, -UPPER])
            Rf = Ru @ rot("x", -pose[f"elbow_{s}"])
            W = E + Rf @ np.array([0.0, 0.0, -FORE])
        if Rh is None:
            y = unit(W - E)
            pn = self.direction(spec["palm"]) if "palm" in spec else Rc @ np.array([-sx, 0.15, 0.0])
            pn = pn - y * (pn @ y)
            pn = unit(pn) if np.linalg.norm(pn) > 1e-4 else unit(np.cross(y, [0.0, 1.0, 0.0]))
            Rh = np.stack([np.cross(y, pn), y, pn], 1)
        J[f"elbow_{s}"], J[f"wrist_{s}"] = E, W
        F[f"hand_{s}"] = frame(W, Rh)
        # the canonical (right-hand) frame: the left hand is its mirror image in x
        self.hands[s] = Hand(hold, hr, spec.get("curl"), float(spec.get("spread", 1.0)))
        mirror = np.diag([-sx, 1.0, 1.0])                             # canonical thumb is at +x
        self.F[f"grip_{s}"] = frame(apply(F[f"hand_{s}"], g_local), Rh @ np.stack(
            [np.cross(a_local, [0.0, 0.0, 1.0]), a_local, [0.0, 0.0, 1.0]], 1))
        if face is not None:                                          # how far a held glass is turned about its handle
            n = face @ self.F[f"grip_{s}"][:3, :3]
            self.grip_roll[s] = math.degrees(math.atan2(n[0], n[2]))
        self._hand_mirror[s] = mirror

    # ------------------------------------------------------------------------------------------- torso and limbs

    def torso_d(self, p):
        F = self.F
        d = sd_ellipsoid(to_local(p, F["pelvis"]) - np.float32([0, 0, -2]), (43.0, 32.0, 30.0))
        d = smin(d, sd_ellipsoid(to_local(p, F["waist"]) - np.float32([0, -4, 4]), (40.0, 34.0, 32.0)), 14.0)
        d = smin(d, sd_ellipsoid(to_local(p, F["chest"]) - np.float32([0, 0, 6]), (39.5, 30.0, 36.0)), 14.0)
        for s, _ in SIDES:
            d = smin(d, sd_sphere(p, self.J[f"shoulder_{s}"], 14.5), 10.0)
        return d

    def arm_part(self, s, t0, t1):
        """The upper arm between fractions t0 and t1 of its length, as (a, b, ra, rb)."""
        S, E = self.J[f"shoulder_{s}"], self.J[f"elbow_{s}"]
        r = lambda t: 13.5 + (11.8 - 13.5) * t
        return S + (E - S) * t0, S + (E - S) * t1, r(t0), r(t1)

    def upper_arm_d(self, p, s, t0=0.0, t1=1.0):
        return sd_capsule(p, *self.arm_part(s, t0, t1))

    def forearm_d(self, p, s):
        return sd_capsule(p, self.J[f"elbow_{s}"], self.J[f"wrist_{s}"], 11.8, 8.6)

    def hand_d(self, p, s):
        q = to_local(p, self.F[f"hand_{s}"]) * self._hand_mirror[s].diagonal().astype(np.float32)
        far = np.linalg.norm(q - np.float32([0, 24, 0]), axis=1)
        d = far - 36.0
        near = np.flatnonzero(far < 52.0)
        if len(near):
            d[near] = self.hands[s].field(q[near])
        return d

    def arm_d(self, p, s):
        """Lower arm mesh: from the middle of the upper arm to the fingertips."""
        d = smin(self.upper_arm_d(p, s, 0.45, 1.0), self.forearm_d(p, s), 5.0)
        return smin(d, self.hand_d(p, s), 4.0)

    def leg_d(self, p, s):
        H, K, A = self.J[f"hip_{s}"], self.J[f"knee_{s}"], self.J[f"ankle_{s}"]
        Rs = self.F[f"shin_{s}"][:3, :3]
        d = sd_capsule(p, H, K, 22.0, 16.0)
        d = smin(d, sd_sphere(p, K + Rs @ np.array([0.0, -2.0, 0.0]), 15.0), 6.0)
        d = smin(d, sd_capsule(p, K, A, 14.0, 10.5), 6.0)
        d = smin(d, sd_sphere(p, K + Rs @ np.array([0.0, 4.5, -0.32 * SHIN]), 13.0), 8.0)
        d = smin(d, sd_sphere(p, K + Rs @ np.array([0.0, -8.0, 2.0]), 9.5), 6.0)          # the kneecap
        return d

    def body_field(self, p):
        """Torso, legs and the top half of each upper arm; a bite is left at the neck for the head mesh."""
        d = self.torso_d(p)
        for s, _ in SIDES:
            d = smin(d, self.upper_arm_d(p, s, 0.0, 0.5), 10.0)
            d = smin(d, self.leg_d(p, s), 12.0)
        return np.maximum(d, -(sd_sphere(p, self.J["neck"], 35.0)))

    # ------------------------------------------------------------------------------------------- the head

    def lids(self, s, t):
        """Upper and lower lid lines of an eye as elevations (radians) on the ball, for t in [-1, 1] across the
        opening (+1 at the nose side)."""
        e = self.expr
        w = np.clip(1.0 - t * t, 0.0, 1.0)
        # the lids travel with the eye: the upper one comes most of the way down with a lowered gaze, so
        # little white is left above the iris; fading to nothing at the corners, which stay where they are
        gp = self.gaze_pitch[s]
        cant = math.radians(4.0) * (-t) + math.radians(0.4 * gp)   # the outer corner sits a little higher
        drop = math.radians(0.45 * min(gp, 0.0)) * w ** 0.56
        up = cant + drop + math.radians(10.0 + 25.0 * e["eye_open"]) * w ** 0.56 * (1.0 + 0.03 * t)
        lo = cant - math.radians(30.0 - 9.0 * e["lower_lid"]) * w ** 0.72 * (1.0 - 0.03 * t)
        return up, lo

    def lid_point(self, s, t, elevation, radius):
        """Head-frame point on the sphere of `radius` about an eye at opening coordinate t and an elevation."""
        sx = 1.0 if s == "L" else -1.0
        t = np.asarray(t, np.float64)
        th = t * THM * np.where(t > 0, NASAL, 1.0)
        q = np.stack([-sx * np.sin(th) * np.cos(elevation), np.sin(elevation), np.cos(th) * np.cos(elevation)], -1)
        return (q * radius) @ self.eye_M[s].T + np.array(EYE_C) * [sx, 1, 1]

    def _mouth(self):
        """The mouth's lines in the head frame: the parting line, the lower edge when open, and the lips."""
        e = self.expr
        sm, op = e["smile"] + 0.12, e["mouth_open"]
        w = 13.0 + 7.0 * e["smile"]
        u = np.linspace(-1.0, 1.0, 13)
        x = w * u
        z = MOUTH_Z + 5.0 * sm * (u ** 2 - 0.35)
        z_low = z - op * 13.0 * (1.0 - u ** 2) ** 0.8
        y = self.face_y(x, z)
        y_low = self.face_y(x, z_low)
        b = (1.0 - u ** 2)
        self.mouth = dict(
            w=w, u=u,
            line=np.stack([x, y, z], 1),
            mid=np.stack([x, 0.5 * (y + y_low) + 0.2 + 2.5 * op * b, 0.5 * (z + z_low)], 1),
            mid_r=1.15 + op * 6.2 * b ** 0.7,
            upper=np.stack([x, y + 0.9, z + 1.5 * b ** 0.5 + 0.2], 1),
            upper_r=(1.9 * b ** 0.5 * (1.0 - 0.14 * np.exp(-(u / 0.2) ** 2)) + 0.25),
            lower=np.stack([x * 0.86, y_low + 1.4, z_low - 2.0 * b ** 0.5 - 0.2], 1),
            lower_r=2.6 * b ** 0.6 + 0.25,
            corners=np.array([[x[0] - 0.7, y[0] + 0.7, z[0]], [x[-1] + 0.7, y[-1] + 0.7, z[-1]]]),
            philtrum=((0.0, y[6] - 1.0, MOUTH_Z + 5.0),
                      (0.0, float(self.face_y(0.0, NOSE_TIP[2] - 10.0)[0]) - 0.8, NOSE_TIP[2] - 10.0)),
        )

    def face_y(self, x, z):
        """The front surface of the face (without mouth or eyes) at head-frame x, z: its y."""
        x, z = np.atleast_1d(np.asarray(x, np.float32)), np.atleast_1d(np.asarray(z, np.float32))
        lo, hi = np.full(x.shape, -110.0, np.float32), np.full(x.shape, -25.0, np.float32)
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            inside = self._head_base(np.stack([x, mid, z], -1)) < 0
            lo, hi = np.where(inside, lo, mid), np.where(inside, mid, hi)
        return 0.5 * (lo + hi).astype(np.float64)

    def _head_base(self, hp):
        e = self.expr
        d = sd_ellipsoid(hp - np.float32(CRANIUM_C), CRANIUM_R)
        jaw = np.float32(JAW_C) + np.float32([0, 0, -1.5 * e["mouth_open"]])
        d = smin(d, sd_ellipsoid(hp - jaw, JAW_R), 30.0)
        lift = e["smile"] + 0.6 * e["lower_lid"]
        for sx in (1.0, -1.0):
            c = np.float32(CHEEK_C) * np.float32([sx, 1, 1]) + np.float32([sx * 0.8 * lift, -1.0 * lift, 3.0 * lift])
            d = smin(d, sd_ellipsoid(hp - c, CHEEK_R), CHEEK_K)
            for centre, radius, blend in FACE_FILL:
                d = smin(d, sd_sphere(hp, np.float32(centre) * np.float32([sx, 1, 1]), radius), blend)
        d = smin(d, sd_sphere(hp, np.float32(CHIN_C) + np.float32([0, 0, -6.0 * e["mouth_open"]]), CHIN_R), CHIN_K)
        # nose: a short soft bridge, a button tip, two small wings
        nt = np.float32(NOSE_TIP)
        near = np.flatnonzero(np.linalg.norm(hp - (nt + np.float32([0, 3, 6])), axis=1) < 30.0)
        if len(near):
            q, h = hp[near], d[near]
            n = sd_capsule(q, nt + np.float32([0, 7.5, 19]), nt + np.float32([0, 2.5, 3]), 3.0, 5.4)
            n = smin(n, sd_sphere(q, nt, 8.0), 5.0)
            for sx in (1.0, -1.0):
                n = smin(n, sd_sphere(q, nt + np.float32([sx * 6.6, 3.8, -4.6]), 4.8), 3.5)
            h = smin(h, n, 7.0)
            for sx in (1.0, -1.0):
                h = smax(h, -sd_sphere(q, nt + np.float32([sx * 4.3, 0.4, -7.7]), 2.4), 1.7)
            d[near] = h
        return d

    def _head_eval(self, hp, aux=False):
        """Distance to the head's skin in the head frame; with aux, also the distances used to colour it."""
        e = self.expr
        d = self._head_base(hp)
        n = len(hp)
        A = dict(lip=np.full(n, 1e3, np.float32), mouth=np.full(n, 1e3, np.float32),
                 rim=np.full(n, 1e3, np.float32), upper=np.zeros(n, np.float32), corner=np.zeros(n, np.float32),
                 caruncle=np.full(n, 1e3, np.float32)) if aux else None
        for s, sx in SIDES:
            # ears
            c = np.float32(EAR_C) * np.float32([sx, 1, 1])
            near = np.flatnonzero(np.linalg.norm(hp - c, axis=1) < 30.0)
            if len(near):
                q = (hp[near] - c) @ rot("z", -sx * 26.0).astype(np.float32)
                ear = sd_ellipsoid(q, EAR_R)
                ear = smin(ear, sd_sphere(q, (0.0, -1.5, -15.0), 5.6), 3.0)
                ear = smax(ear, -sd_ellipsoid(q - np.float32([sx * 3.6, -0.5, 1.5]), (3.3, 7.6, 11.5)), 1.6)
                ear = smin(ear, sd_sphere(q, (sx * 1.2, -9.5, -3.0), 3.2), 1.5)
                ear = smin(ear, sd_capsule(q, (sx * 2.2, 0.5, 7.0), (sx * 2.0, -4.0, -4.0), 1.5, 1.3), 1.5)
                d[near] = smin(d[near], ear, 4.5)
            # eyes: a lid ball over each eye, opened along the lid lines; a crease above; the pink corner
            c = np.float32(EYE_C) * np.float32([sx, 1, 1])
            near = np.flatnonzero(np.linalg.norm(hp - c, axis=1) < EYE_R + 13.0)
            if len(near):
                q = (hp[near] - c) @ self.eye_M[s].astype(np.float32)
                r = np.linalg.norm(q, axis=1)
                h = smin(d[near], r - (EYE_R + LID), 5.0)
                t = np.arctan2(-sx * q[:, 0], q[:, 2]) / THM
                t = np.where(t > 0, t / NASAL, t)
                ph = np.arcsin(np.clip(q[:, 1] / np.maximum(r, 1e-6), -1, 1))
                up, lo = self.lids(s, np.clip(t, -1.3, 1.3))
                g = np.maximum(ph - up, lo - ph)
                side = np.maximum(np.abs(t) - 1.0, 0.0) * THM
                ap = (np.maximum(g, side) * r * 0.9).astype(np.float32)
                cut = np.maximum(np.maximum(ap, r - (EYE_R + 6.5)), np.maximum((EYE_R - SOCKET) - r, -q[:, 2]))
                h = smax(h, -cut, 0.55)
                ct = 0.9
                cl = sum(self.lids(s, np.array(ct))) * 0.5
                cp = (self.lid_point(s, ct, cl, EYE_R + 0.5) - np.array(EYE_C) * [sx, 1, 1]) @ self.eye_M[s]
                car = sd_sphere(q, cp.astype(np.float32), 1.7)
                h = smin(h, car, 0.8)
                d[near] = h
                if aux:
                    A["rim"][near] = np.maximum(ap, np.maximum((EYE_R - 0.8) - r, r - (EYE_R + 8.0)))
                    # how much a point belongs to the upper lid (1) or the lower (0), fading out at the corners
                    A["upper"][near] = smoothstep(-0.16, 0.16, ph - 0.5 * (up + lo))
                    A["corner"][near] = smoothstep(1.0, 0.72, np.abs(t))
                    A["caruncle"][near] = car
        # mouth
        m = self.mouth
        near = np.flatnonzero(np.linalg.norm(hp - np.float32([0, -58, MOUTH_Z - 2]), axis=1) < 32.0)
        if len(near):
            q, h = hp[near], d[near]
            lip = np.minimum(sd_chain(q, m["upper"], m["upper_r"]), sd_chain(q, m["lower"], m["lower_r"]))
            h = smin(h, lip, 2.6)
            h = smax(h, -sd_capsule(q, m["philtrum"][0], m["philtrum"][1], 1.4, 1.1), 3.5)
            carve = sd_chain(q, m["mid"], m["mid_r"])
            if e["mouth_open"] > 0.05:
                c0 = m["mid"][6] + np.array([0.0, 6.0, 0.0])
                carve = np.minimum(carve, sd_ellipsoid(q - c0.astype(np.float32),
                                                       (m["w"] * 0.86, 9.0, 0.8 + 6.4 * e["mouth_open"])))
            h = smax(h, -carve, 0.6)
            for c in m["corners"]:
                h = smax(h, -sd_sphere(q, c, 1.2 - 0.5 * min(e["mouth_open"] * 2, 1.0)), 1.8)
            d[near] = h
            if aux:
                A["lip"][near], A["mouth"][near] = lip, carve
        return (d, A) if aux else d

    def head_field(self, p):
        """Head, neck and the patch of chest inside the collar, in his own space."""
        hp = to_local(p, self.F["head"])
        d = self._head_eval(hp)
        top = apply(self.F["head"], [0.0, 14.0, -58.0])
        bottom = apply(self.F["chest"], np.array(NECK) + [0.0, 0.0, -14.0])
        d = smin(d, sd_capsule(p, top, bottom, 24.0, 26.0), 10.0)
        dist = np.linalg.norm(p - self.J["neck"].astype(np.float32), axis=1)
        near = np.flatnonzero(dist < 60.0)
        if len(near):
            t = np.maximum(self.torso_d(p[near]), dist[near] - 38.0)
            d[near] = smin(d[near], t, 9.0)
        return d

    def scalp_d(self, hp):
        """A plain head (skull, jaw, ears) for the hair to lie on, in the head frame."""
        d = sd_ellipsoid(hp - np.float32(CRANIUM_C), CRANIUM_R)
        d = smin(d, sd_ellipsoid(hp - np.float32(JAW_C), JAW_R), 30.0)
        for sx in (1.0, -1.0):
            q = (hp - np.float32(EAR_C) * np.float32([sx, 1, 1])) @ rot("z", -sx * 26.0).astype(np.float32)
            d = smin(d, sd_ellipsoid(q, EAR_R), 6.0)
        return d

    def hair_mask(self, hp):
        """1 where hair grows, 0 on the face and neck, with a soft hairline; head frame."""
        v = hp - np.float32(CRANIUM_C)
        az = np.degrees(np.arctan2(np.abs(v[:, 0]), -v[:, 1]))
        el = np.degrees(np.arcsin(np.clip(v[:, 2] / np.maximum(np.linalg.norm(v, axis=1), 1e-6), -1, 1)))
        line = np.interp(az, [0, 30, 50, 62, 74, 88, 104, 120, 140, 180], [31, 33, 27, 8, -6, 2, -4, -26, -42, -50])
        return smoothstep(-2.5, 2.5, el - line)

    # ------------------------------------------------------------------------------------------- clothes
    # Each garment has an uncut shell (`*_outer`), the same shell with flat ends where it opens (`*_field`, which is
    # what gets meshed) and a list of cuts [(value, where)]: value(p) is 0 on the opening's plane and grows into the
    # part that is cut away; where(p) says which part of the garment the cut belongs to.

    def _drape(self, p, amp):
        return amp * (np.sin(0.110 * p[:, 0] + 0.071 * p[:, 2] + 1.0) * np.sin(0.093 * p[:, 1] - 0.127 * p[:, 2] + 2.0)
                      + 0.5 * np.sin(0.21 * p[:, 0] - 0.17 * p[:, 1] + 0.19 * p[:, 2]))

    def along(self, p, a, b):
        """Distance of points along the line a -> b, from a."""
        a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
        return (p - a) @ ((b - a) / np.linalg.norm(b - a))

    def spine_v(self, p):
        """Height along the spine in units (the pelvis centre is 0), following its bend."""
        pz = to_local(p, self.F["pelvis"])[:, 2]
        cz = to_local(p, self.F["chest"])[:, 2] + WAIST_Z + CHEST_Z
        t = smoothstep(-12.0, 16.0, to_local(p, self.F["waist"])[:, 2])
        return pz * (1 - t) + cz * t

    def neck_hole(self, p, radius, drop=0.0):
        """> 0 inside the neck opening of a garment."""
        q = to_local(p, self.F["chest"]) - np.float32([0.0, -3.5, NECK[2] - 2.0 - drop])
        q = q @ rot("x", -20.0).astype(np.float32)
        return -sd_ellipsoid(q, (radius, radius * 1.03, 15.0))

    def hem(self, p, z, wave=0.0):
        """> 0 below the height z of the pelvis frame; wave (units) lets the edge rise and dip round the body."""
        q = to_local(p, self.F["pelvis"])
        th = np.arctan2(q[:, 0], -q[:, 1])
        return z + wave * (np.sin(3 * th + 0.8) + 0.5 * np.sin(7 * th + 2.0)) - q[:, 2]

    def top_torso_d(self, p, extra=0.0, flutes=True):
        """The body of a top (T-shirt, or the jumper with extra > 0): looser toward the hem, flaring over the hips."""
        cz = to_local(p, self.F["chest"])[:, 2]
        d = self.torso_d(p) - (3.2 + 2.8 * smoothstep(12.0, -45.0, cz) + extra)
        pp = to_local(p, self.F["pelvis"])
        barrel = sd_ellipsoid(pp - np.float32([0, -1, -4]), (49.5 + extra, 39.5 + extra, 62.0))
        d = smin(d, barrel, 8.0)
        # the cloth hangs from the chest in a few soft flutes that deepen toward the hem
        if not flutes:
            return d
        th = np.arctan2(pp[:, 0], -pp[:, 1])
        w = smoothstep(34.0, -22.0, pp[:, 2])
        if extra > 0:                              # the jumper: its ribbed hem gathers the body in
            return d - 0.9 * w * (0.6 * np.sin(4 * th + 1.9) + 0.4 * np.sin(7 * th + 0.4)) + 2.0 * smoothstep(4.0, -9.0, pp[:, 2])
        return d - 2.0 * w * (0.6 * np.sin(5 * th + 0.6) + 0.4 * np.sin(8 * th + 2.1))

    def sleeve_d(self, p, s, t0=-0.04, t1=0.80):
        """A short sleeve: a tube round the upper arm, set a little outward so it clears the body."""
        S, E = self.J[f"shoulder_{s}"], self.J[f"elbow_{s}"]
        u = unit(E - S)
        out = S - self.F["chest"][:3, 3]
        out = unit(out - u * (out @ u)) * SLEEVE_OUT
        r = lambda t: SLEEVE_R[0] + SLEEVE_R[1] * t
        return sd_capsule(p, S + (E - S) * t0 + out, S + (E - S) * t1 + out, r(t0), r(t1))

    def lap_d(self, p):
        """The thighs in their shorts where they are raised into the lap (a crouch, sitting): what a top rests on.
        None when neither hip is flexed as far as LAP_HIP_FLEX."""
        if max(self.pose["hip_L"][0], self.pose["hip_R"][0]) < LAP_HIP_FLEX:
            return None
        return np.minimum(self.shorts_leg_d(p, "L"), self.shorts_leg_d(p, "R"))

    def sleeve_end(self, p, s, t=0.58):
        return self.along(p, self.J[f"shoulder_{s}"], self.J[f"elbow_{s}"]) - t * UPPER

    def tee(self, sleeves=True, neck=25.5, hem=-22.0):
        """(field, outer, cuts) of the T-shirt."""
        # without sleeves it is the tee under the jumper: smooth, so it never shows through the knit
        def body(p):
            d = self.top_torso_d(p, extra=0.0 if sleeves else -1.5, flutes=sleeves)
            lap = self.lap_d(p)
            if lap is not None:                                    # the cloth rests on the raised thighs
                d = smax(d, -(lap - 2.0), 1.5)
            if sleeves:                                            # and gives way under each hanging sleeve
                under = np.minimum(self.sleeve_d(p, "L", 0.24), self.sleeve_d(p, "R", 0.24))
                d = smax(d, -(under - 1.2), 1.0)
            return d

        def blend(p):
            """Sleeve and body run together at the shoulder and part into a crease toward the armpit."""
            dl, dr = self.sleeve_d(p, "L"), self.sleeve_d(p, "R")
            t = np.where(dl < dr, self.along(p, self.J["shoulder_L"], self.J["elbow_L"]),
                         self.along(p, self.J["shoulder_R"], self.J["elbow_R"])) / UPPER
            return 0.7 + 8.3 * smoothstep(0.36, 0.12, t)

        parts = [(body, [(lambda p: self.neck_hole(p, neck), None), (lambda p: self.hem(p, hem, 1.3 if sleeves else 0.0), None)])]
        if sleeves:
            for s, _ in SIDES:
                parts.append((lambda p, s=s: self.sleeve_d(p, s), [(lambda p, s=s: self.sleeve_end(p, s), None)]))
        return self._garment(parts, blend if sleeves else 9.0, 0.8 if sleeves else 0.0)

    def jumper_sleeve_d(self, p, s):
        a, b, _, _ = self.arm_part(s, -0.04, 1.0)
        E, W = self.J[f"elbow_{s}"], self.J[f"wrist_{s}"]
        d = sd_capsule(p, a, b, 20.5, 17.8)
        d = smin(d, sd_capsule(p, E, E + (W - E) * 0.80, 17.8, 15.4), 4.0)
        d = smin(d, sd_capsule(p, E + (W - E) * 0.72, E + (W - E) * 1.1, 12.6, 11.6), 3.5)
        # soft rings where the sleeve bunches: at the elbow and above the cuff
        t = self.along(p, E, W)
        return d - 0.55 * np.sin(0.62 * t + 0.5 + 0.9 * np.sin(0.21 * t)) * (
            np.exp(-(t / 11.0) ** 2) + 0.8 * np.exp(-((t - 0.62 * FORE) / 9.0) ** 2))

    def cuff_end(self, p, s, t=0.97):
        return self.along(p, self.J[f"elbow_{s}"], self.J[f"wrist_{s}"]) - t * FORE

    def jumper(self, neck=29.0, hem=-11.0):
        def body(p):
            d = self.top_torso_d(p, 4.0)
            lap = self.lap_d(p)
            return d if lap is None else smax(d, -(lap - 2.5), 2.0)

        parts = [(body, [(lambda p: self.neck_hole(p, neck, 1.0), None), (lambda p: self.hem(p, hem, 0.6), None)])]
        for s, _ in SIDES:
            parts.append((lambda p, s=s: self.jumper_sleeve_d(p, s), [(lambda p, s=s: self.cuff_end(p, s), None)]))
        return self._garment(parts, 10.0, 0.6)

    def shorts_leg_d(self, p, s):
        H, K = self.J[f"hip_{s}"], self.J[f"knee_{s}"]
        return sd_capsule(p, H, H + (K - H) * 0.9, 24.6, 23.6)

    def shorts(self, length=0.68):
        parts = [(lambda p: sd_ellipsoid(to_local(p, self.F["pelvis"]) - np.float32([0, 0, -2]), (43.0, 32.0, 30.0)) - 3.2, [])]
        for s, _ in SIDES:
            end = lambda p, s=s: self.along(p, self.J[f"hip_{s}"], self.J[f"knee_{s}"]) - length * THIGH
            parts.append((lambda p, s=s: self.shorts_leg_d(p, s), [(end, None)]))
        return self._garment(parts, 9.0, 0.35)

    def boot_d(self, p, s):
        q = to_local(p, self.F[f"foot_{s}"])
        d = smin(sd_ellipsoid(q - np.float32([0, -13, -5.0]), (14.6, 31.0, 11.5)), sd_sphere(q, (0.0, -31.0, -4.0), 13.2), 6.0)
        d = smin(d, sd_sphere(q, (0.0, 6.0, -4.0), 13.6), 6.0)
        A, K = self.J[f"ankle_{s}"], self.J[f"knee_{s}"]
        d = smin(d, sd_capsule(p, A, A + (K - A) * 0.85, 14.6, 19.6), 7.0)
        d = smax(d, -(q[:, 2] + ANKLE_H), 1.2)
        # the sole: a slab a little wider than the upper
        c = np.clip(q[:, 1], -30.0, 5.0)
        rr = 15.2 + (14.0 - 15.2) * (c + 30.0) / 35.0
        plan = np.hypot(q[:, 0], q[:, 1] - c) - rr
        slab = np.maximum(plan, np.abs(q[:, 2] + ANKLE_H - 1.9) - 1.9) - 0.5
        return smin(d, slab.astype(np.float32), 0.7)

    def boot(self, s, height=0.6):
        end = lambda p: self.along(p, self.J[f"ankle_{s}"], self.J[f"knee_{s}"]) - height * SHIN
        return self._garment([(lambda p: self.boot_d(p, s), [(end, None)])], 1.0, 0.0)

    def _garment(self, parts, k, drape):
        """parts: [(distance, [(cut value, _)])]; k: the blend radius between the first part and the others, a
        number or a function of points. Returns (field, outer, cuts, part_of): the flat-ended field to mesh, the
        uncut shell, the cuts with their `where` filled in, and part_of(p) -> index of the nearest part."""
        dists = [d for d, _ in parts]
        kk = k if callable(k) else (lambda p: k)

        def part_of(p):
            return np.argmin(np.stack([d(p) for d in dists]), 0)

        def outer(p):
            d = dists[0](p)
            if len(dists) > 1:
                d = smin(d, np.min([f(p) for f in dists[1:]], 0), kk(p))
            return d + (self._drape(p, drape) if drape else 0.0)

        def field(p):
            vs = []
            wave = self._drape(p, drape) if drape else 0.0
            for f, cuts in parts:
                v = f(p) + wave
                for value, _ in cuts:
                    v = np.maximum(v, value(p))
                vs.append(v)
            return vs[0] if len(vs) == 1 else smin(vs[0], np.min(vs[1:], 0), kk(p))

        cuts = [(value, (lambda p, i=i: part_of(p) == i)) for i, (_, cs) in enumerate(parts) for value, _ in cs]
        return field, outer, cuts, part_of


# ------------------------------------------------------------------------------------------------- the hand


class Hand:
    """One hand in the canonical right-hand frame (wrist at the origin, fingers +Y, palm +Z, thumb +X): the finger
    and thumb capsules for a curl or closed onto what is held, and the distance field of the whole hand."""

    def __init__(self, hold=None, hold_radius=5.0, curl=None, spread=1.0):
        self.spread = spread
        prop = None
        if hold == "handle":
            axis = np.array([math.cos(math.radians(GRIP_TILT)), math.sin(math.radians(GRIP_TILT)), 0.0])
            centre = np.array([0.5, 21.5, PALM_T + hold_radius + 0.2])
            prop = lambda q: sd_capsule(q, centre - 60 * axis, centre + 60 * axis, hold_radius)
        elif hold == "ball":
            centre = np.array([0.5, 21.5, PALM_T + hold_radius + 0.2])
            prop = lambda q: sd_sphere(q, centre, hold_radius)
        self.fingers, self.nails = [], []
        for i, spec in enumerate(FINGERS):
            if prop is None:
                ang = RELAXED[i] if curl is None else (80.0 * curl, 100.0 * curl, 70.0 * curl)
            else:
                ang = self._close(lambda a: self._finger(spec, a), [8.0, 12.0, 8.0], (92.0, 108.0, 78.0), prop)
            self.fingers.append(self._finger(spec, ang))
            j0, j1, _, tip_r = self.fingers[-1][2]
            th = math.radians(sum(ang))
            Rz = rot("z", spec[3] * spread)
            self.nails.append((j0, j1, tip_r, Rz @ np.array([0.0, math.sin(th), -math.cos(th)]), Rz @ np.array([1.0, 0.0, 0.0])))
        opp = 1.0 if hold == "handle" else 0.5 if hold == "ball" else 0.15
        if prop is None:
            ang = (12.0, 18.0) if curl is None else (10.0 + 30.0 * curl, 15.0 + 45.0 * curl)
        else:
            others = [c for f in self.fingers[:2] for c in f]
            block = lambda q: np.minimum(prop(q), np.min([sd_capsule(q, *c) for c in others], 0))
            ang = self._close(lambda a: self._thumb(opp, a)[1:], [0.0, 5.0], (70.0, 80.0), block)
        self.thumb = self._thumb(opp, ang)

    def _finger(self, spec, angles):
        (x, y), length, r, fan = spec
        Rz = rot("z", fan * self.spread)
        J, th, caps = np.array([x, y, 0.0]), 0.0, []
        for k in range(3):
            th += math.radians(angles[k])
            J2 = J + PHALANX[k] * length * (Rz @ np.array([0.0, math.cos(th), math.sin(th)]))
            caps.append((J, J2, r * (1 - 0.06 * k), r * (1 - 0.06 * (k + 1))))
            J = J2
        return caps

    def _thumb(self, opp, angles):
        mix = lambda a, b: unit((1.0 - opp) * unit(a) + opp * unit(b))
        d0 = mix([0.80, 0.55, 0.18], [0.12, 0.10, 1.0])           # lying beside the palm .. standing up from it
        m = mix([-0.55, 0.45, 0.70], [-0.25, 1.0, 0.12])          # what it bends toward
        ax = unit(np.cross(d0, m))
        B = np.array([10.5 - opp, 6.5, 0.5 + 2.0 * opp])
        J1 = B + 9.0 * d0
        J2 = J1 + 10.5 * (rot(ax, angles[0]) @ d0)
        J3 = J2 + 9.5 * (rot(ax, angles[0] + angles[1]) @ d0)
        self._thumb_nail = (J2, J3, 3.7, -np.cross(ax, unit(J3 - J2)), ax)
        return [(B, J1, 5.4, 4.7), (J1, J2, 4.4, 4.1), (J2, J3, 4.1, 3.6)]

    @staticmethod
    def _close(chain, angles, limits, prop, step=2.0, gap=0.15):
        """Close each joint in turn, base first, until the part of the chain beyond it touches the prop."""
        angles = list(angles)
        t = np.linspace(0.2, 1.0, 5)[:, None]

        def touching(caps):
            for a, b, ra, rb in caps:
                pts = (a + (b - a) * t).astype(np.float32)
                if (prop(pts) < (ra + (rb - ra) * t[:, 0]) + gap).any():
                    return True
            return False

        for j in range(len(angles)):
            while angles[j] + step <= limits[j]:
                trial = list(angles)
                trial[j] += step
                if touching(chain(trial)[j:]):
                    break
                angles = trial
        return angles

    def nail_mask(self, q):
        """0 .. 1 over the fingernails, for points on the hand's skin."""
        m = np.zeros(len(q), np.float32)
        for a, b, r, dorsal, side in self.nails + [self._thumb_nail]:
            v = q - a.astype(np.float32)
            length = float(np.linalg.norm(b - a))
            t = (v @ ((b - a) / length).astype(np.float32)) / length
            k = (smoothstep(0.26, 0.38, t) * smoothstep(1.16, 1.04, t)
                 * smoothstep(0.80 * r, 0.62 * r, np.abs(v @ side.astype(np.float32)))
                 * smoothstep(0.30 * r, 0.55 * r, v @ dorsal.astype(np.float32)))
            m = np.maximum(m, k)
        return m

    def field(self, q):
        d = sd_round_box(q - np.float32([0.3, 15.5, 0.0]), (12.6, 14.5, PALM_T), 4.6)
        d = smin(d, sd_sphere(q, (7.5, 9.5, 2.2), 6.3), 4.0)
        f = np.full(len(q), 1e3, np.float32)
        for caps in self.fingers:
            c = np.full(len(q), 1e3, np.float32)
            for cap in caps:
                c = smin(c, sd_capsule(q, *cap), 0.9)
            f = np.minimum(f, c)
        d = smin(d, f, 2.6)
        th = np.full(len(q), 1e3, np.float32)
        for cap in self.thumb:
            th = smin(th, sd_capsule(q, *cap), 1.2)
        return smin(d, th, 3.2)


# ------------------------------------------------------------------------------------------------- materials


def _obj_coords(N):
    return N.new("ShaderNodeTexCoord").outputs["Object"]


def _multiply(N, color, value):
    """A colour scaled by a scalar socket."""
    if isinstance(color, tuple):
        color = color[:3]
    n = N.new("ShaderNodeVectorMath", operation="SCALE", inputs={0: color, "Scale": value})
    return n.outputs[0]


def mat_skin(name):
    """Skin: colour from 'col', the dark of the mouth from 'mouth', a wet edge from 'wet'; subsurface scattering."""
    m, N = kit.material(name)
    co = _obj_coords(N)
    mottle = N.math("ADD", 0.955, N.math("MULTIPLY", N.noise(0.55, 3.0, 0.55, vector=co), 0.09))
    col = N.mix(N.smooth(N.attr("mouth"), 0.7, 0.1), _multiply(N, N.attr("col", "Color"), mottle), lin(MOUTH_IN))
    wet = N.attr("wet")
    rough = N.math("SUBTRACT", 0.47, N.math("MULTIPLY", wet, 0.36))
    p = N.principled(**{"Base Color": col, "Roughness": rough, "Specular IOR Level": 0.38, "Sheen Weight": 0.12,
                        "Sheen Roughness": 0.45, "Subsurface Weight": 0.85, "Subsurface Radius": (1.0, 0.5, 0.36),
                        "Subsurface Scale": 1.3})
    pores = N.math("ADD", N.math("MULTIPLY", N.noise(13.0, 2.0, 0.6, vector=co), 0.45),
                   N.math("ADD", N.math("MULTIPLY", N.noise(4.5, 2.0, 0.6, vector=co), 0.35),
                          N.math("MULTIPLY", N.noise(1.1, 2.0, 0.5, vector=co), 0.2)))
    N.set(p, "Normal", N.bump(pores, 0.3, 0.14))
    N.output(p)
    return m


def mat_eyeball(name, pupil):
    """Sclera and iris in one: reads 'eye_uv' (x, y across the iris in iris radii; beyond 1 it is the sclera)."""
    m, N = kit.material(name)
    uv = N.attr("eye_uv", "Vector")
    r = N.new("ShaderNodeVectorMath", operation="LENGTH", inputs={0: uv}).outputs["Value"]
    dirn = N.new("ShaderNodeVectorMath", operation="NORMALIZE", inputs={0: uv}).outputs[0]
    sep = N.new("ShaderNodeSeparateXYZ", inputs={0: dirn})
    v = N.new("ShaderNodeCombineXYZ", inputs={0: N.math("MULTIPLY", sep.outputs[0], 5.0),
                                               1: N.math("MULTIPLY", sep.outputs[1], 5.0),
                                               2: N.math("MULTIPLY", r, 1.4)}).outputs[0]
    fib = N.noise(3.0, 4.0, 0.62, vector=v)
    fine = N.noise(9.0, 2.0, 0.5, vector=v)
    streak = N.math("ADD", N.math("MULTIPLY", fib, 0.75), N.math("MULTIPLY", fine, 0.25))
    base = N.ramp(r, [(0.0, lin(IRIS_LIGHT)), (pupil + 0.12, lin(IRIS_LIGHT)), (0.66, lin(IRIS_MID)),
                      (0.88, lin(IRIS_DARK)), (0.98, lin(LIMBUS))])
    gain = N.math("ADD", 0.45, N.math("MULTIPLY", N.smooth(streak, 0.25, 0.75), 1.1))
    iris = _multiply(N, base, gain)
    iris = N.mix(N.smooth(r, pupil + 0.03, pupil - 0.02), iris, (0.004, 0.003, 0.003, 1.0))
    white = N.ramp(N.math("SUBTRACT", r, 1.0), [(0.0, lin(LIMBUS)), (0.014, lin("#6b4a3a")), (0.05, lin(SCLERA)),
                                                (0.55, lin(SCLERA)), (1.0, lin(SCLERA_EDGE))])
    is_white = N.smooth(r, 0.995, 1.005)
    col = N.mix(is_white, iris, white)
    p = N.principled(**{"Base Color": col, "Roughness": N.math("ADD", 0.5, N.math("MULTIPLY", is_white, -0.15)),
                        "Specular IOR Level": 0.25, "Subsurface Weight": N.math("MULTIPLY", is_white, 0.5),
                        "Subsurface Radius": (1.0, 0.6, 0.5), "Subsurface Scale": 1.2})
    N.output(p)
    return m


def mat_wet(name, amount=0.4, rough=0.04):
    """A film of tear: clear, with a sharp reflection and no bending of what is behind it. Its reflection is
    not perfectly sharp, so lamps are sampled directly and a catchlight shows even through a magnifying glass."""
    m, N = kit.material(name)
    clear = N.new("ShaderNodeBsdfTransparent", inputs={"Color": (1, 1, 1, 1)})
    gloss = N.principled(**{"Base Color": (1, 1, 1, 1), "Metallic": 1.0, "Roughness": rough})
    N.output(N.new("ShaderNodeMixShader", inputs={0: amount, 1: clear.outputs[0], 2: gloss.outputs[0]}).outputs[0])
    return m


def mat_teeth(name, count=8.0):
    """Milk teeth: a white band with faint gaps between the teeth; reads 'uvw' (x runs along the row)."""
    m, N = kit.material(name)
    u = N.new("ShaderNodeSeparateXYZ", inputs={0: N.attr("uvw", "Vector")}).outputs[0]
    gap = N.smooth(N.math("ABSOLUTE", N.math("SUBTRACT", N.math("FRACT", N.math("MULTIPLY", u, count)), 0.5)), 0.44, 0.5)
    col = N.mix(N.math("MULTIPLY", gap, 0.55), lin(TEETH), lin("#b9a694"))
    p = N.principled(**{"Base Color": col, "Roughness": 0.22, "Specular IOR Level": 0.5, "Subsurface Weight": 0.6,
                        "Subsurface Radius": (1.0, 0.8, 0.6), "Subsurface Scale": 1.0})
    N.output(p)
    return m


def mat_hair(name, color=HAIR, rough=0.3):
    """Straight black hair: Principled Hair with a narrow highlight and a little variation from strand to strand."""
    m, N = kit.material(name)
    info = N.new("ShaderNodeHairInfo")
    h = N.new("ShaderNodeBsdfHairPrincipled", parametrization="COLOR",
              inputs={"Color": lin(color), "Roughness": rough, "Radial Roughness": 0.45, "Coat": 0.15, "IOR": 1.55,
                      "Random Roughness": 0.2, "Random Color": 0.25})
    N.set(h, "Random", info.outputs["Random"])
    N.output(h.outputs[0])
    return m


def _cloth_bump(N, co, weave, wrinkle):
    h = N.math("ADD", N.math("MULTIPLY", N.noise(weave, 2.0, 0.6, vector=co), 0.06),
               N.math("ADD", N.math("MULTIPLY", N.noise(wrinkle, 2.0, 0.45, vector=co), 1.0),
                      N.math("MULTIPLY", N.noise(wrinkle * 2.6, 3.0, 0.55, vector=co), 0.45)))
    return N.bump(h, 0.5, 1.6)


def mat_tee(name, period=17.0):
    """The striped T-shirt: 'stripe' is the length along the body or the sleeve in units; 'band' the distance from
    the neck opening, which gets a plain orange ribbed band."""
    m, N = kit.material(name)
    co = _obj_coords(N)
    s = N.math("FRACT", N.math("DIVIDE", N.attr("stripe"), period))
    edge = N.smooth(N.math("ABSOLUTE", N.math("SUBTRACT", s, 0.5)), 0.24, 0.26)
    col = N.mix(edge, lin(TEE_ORANGE), lin(TEE_WHITE))
    col = N.mix(N.smooth(N.attr("band"), 3.6, 3.2), col, lin(TEE_ORANGE))
    p = N.principled(**{"Base Color": col, "Roughness": 0.82, "Specular IOR Level": 0.22, "Sheen Weight": 0.35,
                        "Sheen Roughness": 0.5, "Subsurface Weight": 0.15, "Subsurface Radius": (1.0, 0.8, 0.6),
                        "Subsurface Scale": 0.8})
    N.set(p, "Normal", _cloth_bump(N, co, 3.2, 0.05))
    N.output(p)
    return m


def mat_cloth(name, color, weave=2.4, wrinkle=0.06, sheen=0.3):
    m, N = kit.material(name)
    co = _obj_coords(N)
    p = N.principled(**{"Base Color": lin(color), "Roughness": 0.8, "Specular IOR Level": 0.25, "Sheen Weight": sheen,
                        "Sheen Roughness": 0.5})
    N.set(p, "Normal", _cloth_bump(N, co, weave, wrinkle))
    N.output(p)
    return m


def mat_rubber(name, color):
    """Glossy rubber boots."""
    m, N = kit.material(name)
    co = _obj_coords(N)
    p = N.principled(**{"Base Color": lin(color), "Roughness": 0.3, "Specular IOR Level": 0.5, "Coat Weight": 0.7,
                        "Coat Roughness": 0.12, "Subsurface Weight": 0.12, "Subsurface Radius": (0.6, 1.0, 0.5),
                        "Subsurface Scale": 1.0})
    N.set(p, "Normal", N.bump(N.noise(0.09, 2.0, 0.5, vector=co), 0.12, 1.0))
    N.output(p)
    return m


def mat_knit(name, color, row=3.2, rib=7.0):
    """Knitted wool: 'knit' holds (stitch column, length in units) per face corner and the shader draws the V of
    each stitch as relief and shade; within `rib` units of an opening ('rib' attribute) it draws upright ribs."""
    m, N = kit.material(name)
    k = N.new("ShaderNodeSeparateXYZ", inputs={0: N.attr("knit", "Vector")})
    u, v = k.outputs[0], N.math("DIVIDE", k.outputs[1], row)
    fu = N.math("ABSOLUTE", N.math("SUBTRACT", N.math("FRACT", u), 0.5))             # 0 mid-column .. 0.5 at its edge
    vee = N.math("SINE", N.math("MULTIPLY", N.math("FRACT", N.math("ADD", v, N.math("MULTIPLY", fu, 1.7))), math.pi))
    col_profile = N.math("ADD", 0.55, N.math("MULTIPLY", N.math("COSINE", N.math("MULTIPLY", fu, 2 * math.pi)), 0.45))
    stitch = N.math("MULTIPLY", N.math("POWER", vee, 0.7), col_profile)
    ribs = N.math("ADD", 0.5, N.math("MULTIPLY", N.math("COSINE", N.math("MULTIPLY", u, math.pi)), 0.5))
    ribs = N.math("ADD", N.math("MULTIPLY", ribs, 0.8), N.math("MULTIPLY", stitch, 0.2))
    height = N.mix(N.smooth(N.attr("rib"), rib + 0.4, rib - 0.4), stitch, ribs)
    shade = N.math("ADD", 0.62, N.math("MULTIPLY", height, 0.42))
    base = _multiply(N, lin(color), shade)
    p = N.principled(**{"Base Color": base, "Roughness": 0.9, "Specular IOR Level": 0.15, "Sheen Weight": 0.7,
                        "Sheen Roughness": 0.55, "Subsurface Weight": 0.2, "Subsurface Radius": (1.0, 0.8, 0.4),
                        "Subsurface Scale": 1.0})
    co = _obj_coords(N)
    relief = N.math("ADD", height, N.math("MULTIPLY", N.noise(0.05, 2.0, 0.45, vector=co), 1.6))
    N.set(p, "Normal", N.bump(relief, 0.6, 0.9))
    N.output(p)
    return m


def materials(name, expr):
    return {
        "skin": mat_skin(f"{name}.skin"),
        "eye": mat_eyeball(f"{name}.eye", expr["pupil"]),
        "cornea": kit.mat_cornea(f"{name}.cornea", ior=1.376),
        "wet": mat_wet(f"{name}.wet"),
        "tear": mat_wet(f"{name}.tear", 0.045, 0.03),
        "hair": mat_hair(f"{name}.hair"),
        "brow": mat_hair(f"{name}.brow", "#120e0c", 0.45),
        "lash": kit.mat_soft(f"{name}.lash", "#1a1210", rough=0.6, spec=0.2),
        "teeth": mat_teeth(f"{name}.teeth"),
        "tongue": kit.mat_soft(f"{name}.tongue", TONGUE, rough=0.3, sss=0.8, sss_scale=1.0, spec=0.5),
        "tee": mat_tee(f"{name}.tee"),
        "shorts": mat_cloth(f"{name}.shorts", SHORTS, weave=2.2, wrinkle=0.07, sheen=0.25),
        "boot": mat_rubber(f"{name}.boot", BOOT),
        "jumper": mat_knit(f"{name}.jumper", JUMPER),
    }


# ------------------------------------------------------------------------------------------------- builders

LOD = {   # meshing steps (units), hair counts and widths, for a far figure, a figure in a spread, a face close-up
    0: dict(head=(1.3, 2.0), arm=1.0, body=2.2, cloth=2.0, boot=1.6, hair=9000, hair_width=2.1, brow=260, lash=0, eye=40),
    1: dict(head=(0.62, 1.8), arm=0.7, body=1.6, cloth=1.2, boot=1.2, hair=40000, hair_width=1.0, brow=800, lash=50, eye=64),
    2: dict(head=(0.34, 1.1), arm=0.5, body=1.5, cloth=1.0, boot=1.0, hair=70000, hair_width=0.72, brow=2200, lash=170, eye=128),
}


def _rgba(rgb):
    rgb = np.asarray(rgb, np.float32)
    return np.concatenate([rgb, np.ones((len(rgb), 1), np.float32)], 1)


def _mix(col, target, w):
    w = np.asarray(w, np.float32)[:, None]
    return col * (1 - w) + lin3(target) * w


def _bbox(points, pad):
    P = np.asarray(points, np.float64)
    return P.min(0) - pad, P.max(0) + pad


def corner_attr(ob, name, values):
    """A per-face-corner attribute for a mesh of quads: values (faces, 4) floats or (faces, 4, 3) vectors."""
    a = np.asarray(values, np.float32)
    if a.ndim == 2:
        ob.data.attributes.new(name, "FLOAT", "CORNER").data.foreach_set("value", a.ravel())
    else:
        ob.data.attributes.new(name, "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", a.ravel())


def curves_object(name, P, root_radius, tip_radius, collection, parent, material):
    """Hair curves from explicit points P (strands, points, 3)."""
    n, k = P.shape[:2]
    cu = bpy.data.hair_curves.new(name)
    cu.add_curves([k] * n)
    cu.attributes["position"].data.foreach_set("vector", P.astype(np.float32).ravel())
    u = np.linspace(0, 1, k)
    r0 = np.broadcast_to(np.asarray(root_radius, np.float64), (n,))[:, None]
    r1 = np.broadcast_to(np.asarray(tip_radius, np.float64), (n,))[:, None]
    rad = r0 + (r1 - r0) * (u ** 1.5)[None, :]
    (cu.attributes.get("radius") or cu.attributes.new("radius", "FLOAT", "POINT")).data.foreach_set(
        "value", rad.astype(np.float32).ravel())
    cu.materials.append(material)
    return kit.add_object(name, cu, collection, parent)


def head_geo(rig, cell):
    """The head's skin, meshed in the head's own frame on a lattice that is finest over the face. cell = (step
    over the face, step elsewhere), units."""
    fine, coarse = cell
    H = rig.F["head"]
    nk = to_local(rig.J["neck"][None, :].astype(np.float32), H)[0].astype(np.float64)
    lo, hi = np.minimum([-106.0, -102.0, -104.0], nk - 46.0), np.maximum([106.0, 114.0, 106.0], nk + 46.0)
    axes = [graded_axis(lo[0], hi[0], fine, coarse, -57.0, 57.0, 26.0),
            graded_axis(lo[1], hi[1], fine, coarse, -200.0, -30.0, 36.0),
            graded_axis(lo[2], hi[2], fine, coarse, -64.0, 28.0, 28.0)]
    R, t = H[:3, :3].astype(np.float32), H[:3, 3].astype(np.float32)
    geo = mesh_field(lambda q: rig.head_field(q @ R.T + t), axes=axes)
    geo.verts = apply(H, geo.verts)
    return geo


def build_head(name, rig, coll, root, mats, cell):
    geo = head_geo(rig, cell)
    hp = to_local(geo.verts.astype(np.float32), rig.F["head"])
    _, A = rig._head_eval(hp, aux=True)
    n = len(hp)
    col = np.tile(lin3(SKIN), (n, 1))
    g = lambda c, sig: np.exp(-(np.linalg.norm(hp - np.float32(c), axis=1) / sig) ** 2)
    for sx in (1.0, -1.0):
        col = _mix(col, SKIN_BLUSH, 0.30 * g((sx * 39.0, -59.0, -32.0), 19.0))
        col = _mix(col, SKIN_BLUSH, 0.28 * g((sx * EAR_C[0], EAR_C[1], EAR_C[2]), 17.0))
    col = _mix(col, SKIN_BLUSH, 0.22 * g(NOSE_TIP, 9.5))
    col = _mix(col, SKIN_BLUSH, 0.08 * g((0.0, -62.0, -72.0), 14.0))
    col = _mix(col, SKIN_LIP, 0.8 * smoothstep(1.5, -0.5, A["lip"]))
    edge = smoothstep(1.5, 0.3, A["rim"]) * smoothstep(-1.2, -0.2, A["rim"]) * A["corner"]
    col = _mix(col, SKIN_SHADE, 0.5 * edge * A["upper"])                      # the shade of the lashes on the upper lid
    rim = smoothstep(0.7, 0.1, np.abs(A["rim"])) * A["corner"] * (1.0 - A["upper"])
    col = _mix(col, SKIN_RIM, 0.35 * rim)
    car = smoothstep(0.7, -0.2, A["caruncle"])
    col = _mix(col, "#d58a86", 0.85 * car)
    wet = np.maximum(np.maximum(0.6 * rim, car), 0.15 * smoothstep(1.2, -0.5, A["lip"]))
    hair = rig.hair_mask(hp) * smoothstep(8.0, 3.0, np.abs(rig.scalp_d(hp)))
    col = _mix(col, SCALP, hair)
    geo.attrs = {"col": _rgba(col), "mouth": np.minimum(A["mouth"], 10.0), "wet": wet.astype(np.float32)}
    ob = geo.to_object(f"{name}.head", coll, root, mats["skin"])
    return ob, geo


def lathe_ball(radius_of, rings, segments, a0=0.0, a1=math.pi):
    """A surface of revolution about +Z given as radius(angle from +Z), closed with a pole vertex where the
    angle is 0 or pi. Returns the Geo and each vertex's angle."""
    al = np.linspace(a0, a1, rings + 1)
    top, bottom = a0 < 1e-9, a1 > math.pi - 1e-9
    ring_al = al[(1 if top else 0):(len(al) - 1 if bottom else len(al))]
    ph = np.arange(segments) * 2 * np.pi / segments
    r = radius_of(ring_al)
    V = np.stack([(r * np.sin(ring_al))[:, None] * np.cos(ph), (r * np.sin(ring_al))[:, None] * np.sin(ph),
                  np.repeat((r * np.cos(ring_al))[:, None], segments, 1)], -1).reshape(-1, 3)
    ang = np.repeat(ring_al, segments)
    m = len(ring_al)
    i = np.arange(m - 1)[:, None] * segments + np.arange(segments)[None, :]
    j = np.arange(m - 1)[:, None] * segments + (np.arange(segments)[None, :] + 1) % segments
    quads = np.stack([i, i + segments, j + segments, j], -1).reshape(-1, 4)
    tris = []
    a = np.arange(segments)
    b = (a + 1) % segments
    if top:
        V = np.concatenate([V, [[0.0, 0.0, float(radius_of(np.array([0.0]))[0])]]])
        ang = np.concatenate([ang, [0.0]])
        tris.append(np.stack([np.full(segments, len(V) - 1), a, b], -1))
    if bottom:
        V = np.concatenate([V, [[0.0, 0.0, -float(radius_of(np.array([math.pi]))[0])]]])
        ang = np.concatenate([ang, [math.pi]])
        base = (m - 1) * segments
        tris.append(np.stack([np.full(segments, len(V) - 1), base + b, base + a], -1))
    return Geo(V, quads, np.concatenate(tris) if tris else None), ang


def build_eye(name, rig, s, coll, root, mats, segments):
    """One eye: the white with a dished iris, and a clear shell over it with the cornea's bulge. Both objects have
    their origin at the eye's centre and local +Z along the line of sight."""
    M = rig.F[f"eye_{s}"] @ frame((0, 0, 0), rig.eye_R[s])
    ai = math.asin(IRIS_R / EYE_R)
    zl = EYE_R * math.cos(ai)
    rho = np.linspace(0.0, 1.0, 16)[1:]
    ph = np.arange(segments) * 2 * np.pi / segments
    dish = lambda q: zl - 2.0 * (1.0 - q * q)
    V = np.stack([(IRIS_R * rho)[:, None] * np.cos(ph), (IRIS_R * rho)[:, None] * np.sin(ph),
                  np.repeat(dish(rho)[:, None], segments, 1)], -1).reshape(-1, 3)
    V = np.concatenate([V, [[0.0, 0.0, dish(0.0)]]])
    m = len(rho)
    i = np.arange(m - 1)[:, None] * segments + np.arange(segments)[None, :]
    j = np.arange(m - 1)[:, None] * segments + (np.arange(segments)[None, :] + 1) % segments
    quads = np.stack([i, i + segments, j + segments, j], -1).reshape(-1, 4)
    a = np.arange(segments)
    tris = np.stack([np.full(segments, len(V) - 1), a, (a + 1) % segments], -1)
    iris = Geo(V, quads, tris)
    iris.with_attr("eye_uv", np.concatenate([V[:, :2] / IRIS_R, np.zeros((len(V), 1))], 1))
    white, ang = lathe_ball(lambda al: np.full(len(al), EYE_R), max(16, segments // 2), segments, a0=ai)
    rr = 1.0 + (ang - ai)
    d = unit(np.concatenate([white.verts[:, :2], np.zeros((len(ang), 1))], 1) + [1e-9, 0, 0])
    white.with_attr("eye_uv", d * rr[:, None])
    Geo.merge([iris, white]).to_object(f"{name}.eye.{s}", coll, root, mats["eye"], matrix=M)
    ac = ai * 1.32
    bulge = lambda al: EYE_R + 0.18 + 1.7 * np.where(al < ac, np.cos(0.5 * np.pi * np.minimum(al / ac, 1.0)) ** 2, 0.0)
    shell, _ = lathe_ball(bulge, max(24, segments * 2 // 3), segments)
    cornea = shell.to_object(f"{name}.cornea.{s}", coll, root, mats["cornea"], matrix=M)
    film, _ = lathe_ball(lambda al: bulge(al) + 0.08, max(24, segments * 2 // 3), segments)
    tear = film.to_object(f"{name}.tear.{s}", coll, root, mats["tear"], matrix=M)
    return cornea, tear


def build_lids(name, rig, coll, root, mats, rng, lashes, lod):
    """The dark upper lash line, the wet line along the lower lid, lashes and brows."""
    H = rig.F["head"]
    line, wet, roots, dirs, lens = [], [], [], [], []
    for s, sx in SIDES:
        tt = np.linspace(-0.95, 0.9, 48)
        up, lo = rig.lids(s, tt)
        w = np.clip(1 - tt ** 2, 0, 1)
        centre = np.array(EYE_C) * [sx, 1, 1]
        path = project(rig._head_eval, rig.lid_point(s, tt, up + 0.012, EYE_R + LID), 3)
        path = path + 0.1 * unit(path - centre)                               # just proud of the lid's edge
        line.append(kit.tube(apply(H, path), 0.05 + 0.46 * w ** 0.5 * (1.0 + 0.2 * (-tt)), 8))
        if lod >= 1:
            path = rig.lid_point(s, tt[4:-4], lo[4:-4] + 0.022, EYE_R + 0.2)
            wet.append(kit.tube(apply(H, path), 0.3, 6))
        if lashes:
            upv = np.array([0.0, 0.0, 1.0])
            out_side = np.array([sx, 0.0, 0.0])
            t = rng.uniform(-0.93, 0.85, lashes)
            u1, _ = rig.lids(s, t)
            p = rig.lid_point(s, t, u1 + 0.004, EYE_R + LID - 0.25)
            radial = unit(p - centre)
            roots.append(apply(H, p))
            dirs.append((unit(radial * 0.8 + upv * 0.5 + out_side * (0.25 - 0.3 * t)[:, None])) @ H[:3, :3].T)
            lens.append(2.4 * (0.5 + 0.5 * np.clip(1 - t ** 2, 0, 1)) * (1.0 - 0.25 * t) * rng.uniform(0.8, 1.1, lashes))
            nl = lashes // 3
            t = rng.uniform(-0.85, 0.7, nl)
            _, l1 = rig.lids(s, t)
            p = rig.lid_point(s, t, l1 - 0.004, EYE_R + LID - 0.3)
            radial = unit(p - centre)
            roots.append(apply(H, p))
            dirs.append((unit(radial * 0.85 - upv * 0.45 + out_side * (0.1 - 0.2 * t)[:, None])) @ H[:3, :3].T)
            lens.append(1.2 * rng.uniform(0.7, 1.1, nl))
    Geo.merge(line).to_object(f"{name}.lashline", coll, root, mats["lash"])
    if wet:
        Geo.merge(wet).to_object(f"{name}.wetline", coll, root, mats["wet"])
    if roots:
        roots, dirs, lens = np.concatenate(roots), np.concatenate(dirs), np.concatenate(lens)
        up_w = H[:3, :3] @ np.array([0.0, 0.0, 1.0])
        kit.hair_object(f"{name}.lashes", roots, dirs, lens, rng, coll, root, mats["brow"], points=5,
                        root_radius=0.11, tip_radius=0.02, bend=np.tile(up_w * 0.35, (len(roots), 1)), jitter=0.12)


def build_brows(name, rig, coll, root, mats, rng, count, width):
    roots, dirs, lens = brow_strands(rig, rng, count)
    kit.hair_object(f"{name}.brows", roots, dirs, lens, rng, coll, root, mats["brow"], points=4,
                    root_radius=0.2 * width, tip_radius=0.05 * width, jitter=0.1)


def brow_strands(rig, rng, count):
    """Roots, directions and lengths of the brow hairs (count per brow), in his own space."""
    e = rig.expr
    H = rig.F["head"]
    roots, dirs, lens = [], [], []

    def curve(s, sx, a, across):
        """Brow points on the skin for a in [0, 1] (nose end to temple end), in the head frame: a soft arch whose
        height follows the expression."""
        x = sx * (12.0 + 45.0 * a)
        z = (EYE_C[2] + 21.0 + 6.0 * np.sin(np.pi * a ** 0.8) + 0.5 * a + 5.0 * e["brow_raise"]
             + 5.5 * e["brow_inner"] * (1.0 - a) ** 1.5 + across)
        lo, hi = np.full(len(a), -115.0), np.full(len(a), -15.0)
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            inside = rig._head_eval(np.stack([x, mid, z], 1).astype(np.float32)) < 0
            lo, hi = np.where(inside, lo, mid), np.where(inside, mid, hi)
        return np.stack([x, 0.5 * (lo + hi), z], 1)

    for s, sx in SIDES:
        a = rng.beta(1.25, 1.35, count)
        half = 2.5 * (1.0 - 0.72 * a ** 1.4)
        across = np.clip(rng.normal(0.0, 0.5, count), -1.0, 1.0) * half
        p = curve(s, sx, a, across)
        ahead = curve(s, sx, np.minimum(a + 0.03, 1.0), across) - curve(s, sx, np.maximum(a - 0.03, 0.0), across)
        centre = np.array(EYE_C) * [sx, 1, 1]
        nrm = unit(p - centre)
        tang = unit(ahead)
        upv = np.array([0.0, 0.0, 1.0])
        rise = (np.clip(1.0 - a / 0.25, 0.0, 1.0) * 0.6 - 0.08 * a)[:, None]
        d = unit(tang + rise * upv + 0.16 * nrm)
        roots.append(apply(H, p))
        dirs.append(d @ H[:3, :3].T)
        lens.append((5.2 - 1.4 * a) * rng.uniform(0.75, 1.1, count))
    return np.concatenate(roots), np.concatenate(dirs), np.concatenate(lens)


def build_mouth(name, rig, coll, root, mats):
    """Upper teeth and tongue when the mouth is open; the tip of the tongue when he concentrates."""
    e, m, H = rig.expr, rig.mouth, rig.F["head"]
    geos = []
    if e["mouth_open"] > 0.12:
        w = m["w"]

        def fn(u, v):
            uu = (u * 2 - 1) * 0.82
            x = w * uu
            z = np.interp(uu, m["u"], m["line"][:, 2]) + 0.4 - v * (1.6 + 4.4 * e["mouth_open"])
            y = np.interp(uu, m["u"], m["line"][:, 1]) + 2.4 + 2.2 * uu ** 2 - 0.6 * np.sin(np.pi * v)
            return np.stack([x, y, z], -1)
        kit.grid(24, 5, fn).transformed(H).to_object(f"{name}.teeth", coll, root, mats["teeth"])
        c = m["mid"][6] + np.array([0.0, 6.5, -4.4 * e["mouth_open"]])
        geos.append(kit.uv_sphere((w * 0.6, 6.5, 2.0), 24, 12).transformed(H @ frame(c)))
    if e["tongue"] > 0.05:
        k = 9                                                      # toward his left corner
        c = m["line"][k] + np.array([0.0, -0.3 - 0.9 * e["tongue"], -0.5])
        geos.append(kit.uv_sphere((2.9, 3.0, 1.5), 20, 10).transformed(H @ frame(c, rot("z", 20.0))))
    if geos:
        Geo.merge(geos).to_object(f"{name}.tongue", coll, root, mats["tongue"])


def build_hair(name, rig, head_geo, coll, root, mats, rng, count, width):
    S, r0 = hair_strands(rig, head_geo, rng, count, width)
    return curves_object(f"{name}.hair", S, r0, r0 * 0.18, coll, root, mats["hair"])


def hair_strands(rig, head_geo, rng, count, width):
    """Straight black hair grown from a whorl at the crown: it lies forward into a fringe, down over the tops of
    the ears and down the back of the head, in soft locks; at the whorl a cowlick stands up and tips over.
    Returns the strands' points (strands, 9, 3) in his own space and their root radii."""
    H = rig.F["head"]
    hp_v = to_local(head_geo.verts.astype(np.float32), H)
    weight = rig.hair_mask(hp_v) * (np.abs(rig.scalp_d(hp_v)) < 3.0)
    pts, _, _ = kit.sample_surface(head_geo, count, rng, weight=weight)
    roots = to_local(pts.astype(np.float32), H).astype(np.float64)
    c0 = np.array(CRANIUM_C)
    az, el = math.radians(WHORL_AZ), math.radians(WHORL_EL)
    wd = np.array([-math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])   # toward his right
    whorl = project(rig.scalp_d, (c0 + wd * 80.0)[None, :], 6)[0]
    wn = unit(gradient(rig.scalp_d, whorl[None, :].astype(np.float32))[0])
    # a fuller tuft of roots round the whorl for the cowlick
    n_tuft = max(80, count // 20)
    ring = rng.normal(size=(n_tuft, 3)) * 6.0
    tuft_roots = project(rig.scalp_d, whorl + ring - wn * (ring @ wn)[:, None], 4)
    roots = np.concatenate([roots, tuft_roots])
    n = len(roots)
    tuft = np.linalg.norm(roots - whorl, axis=1) < 11.0

    n_guides = max(120, n // 70)
    guide_of = np.empty(n, np.int64)
    for i in range(0, n, 4000):
        d = np.linalg.norm(roots[i:i + 4000, None, :] - roots[None, :n_guides, :], axis=2)
        guide_of[i:i + 4000] = d.argmin(1)
    g_lift = rng.uniform(2.2, 7.6, n_guides)
    g_turn = rng.normal(0.0, 0.2, n_guides)
    g_len = rng.uniform(0.8, 1.08, n_guides)
    lift = g_lift[guide_of] + rng.uniform(-0.5, 0.5, n)
    turn = g_turn[guide_of] + rng.normal(0.0, 0.05, n)
    max_len = 66.0 * g_len[guide_of] * rng.uniform(0.9, 1.05, n)
    ragged = rng.normal(0.0, 3.5, n_guides)[guide_of] + rng.normal(0.0, 0.8, n)      # locks end at uneven heights

    steps, ds = 30, 2.4
    P = np.empty((n, steps + 1, 3))
    P[:, 0] = roots
    stop = np.full(n, float(steps))
    p = roots.copy()
    down = np.array([0.0, 0.0, -1.0])
    for k in range(1, steps + 1):
        q = p.astype(np.float32)
        nrm = unit(gradient(rig.scalp_d, q, 0.3))
        radial = p - whorl
        dist = np.linalg.norm(radial, axis=1, keepdims=True)
        t0 = unit(radial - nrm * (radial * nrm).sum(1, keepdims=True))
        t = t0 + 0.6 * np.exp(-dist / 26.0) * np.cross(nrm, t0)
        v = p - c0
        elev = np.degrees(np.arcsin(np.clip(v[:, 2] / np.linalg.norm(v, axis=1), -1, 1)))
        azim = np.degrees(np.arctan2(np.abs(v[:, 0]), -v[:, 1]))
        g = down - nrm * nrm[:, 2:3] * -1.0
        t = t + (0.3 + 0.9 * smoothstep(48.0, 5.0, elev))[:, None] * g
        sweep = np.array([-1.0, 0.0, 0.0]) - nrm * -nrm[:, 0:1]
        t = t + (0.42 * smoothstep(75.0, 30.0, azim) * smoothstep(70.0, 40.0, elev))[:, None] * sweep
        t = unit(t)
        t = unit(t + turn[:, None] * np.cross(nrm, t))
        p = p + t * ds
        s = k * ds
        h = 0.5 + lift * (1.0 - np.exp(-s / 9.0)) + 2.2 * (s / 64.0) ** 3
        dnow = rig.scalp_d(p.astype(np.float32))
        nrm2 = unit(gradient(rig.scalp_d, p.astype(np.float32), 0.3))
        p = p + nrm2 * (h - dnow)[:, None]
        P[:, k] = p
        tip_line = np.interp(azim, [0, 30, 50, 62, 74, 88, 104, 120, 140, 180],
                             [15, 16, 12, -2, -13, -11, -16, -34, -50, -58]) + ragged
        done = ((elev < tip_line) | (s >= max_len)) & (stop >= steps)
        stop[done] = k
    stop = np.maximum(stop, 2.0)
    K = 9
    u = np.linspace(0.0, 1.0, K)
    f = u[None, :] * stop[:, None]
    i0 = np.minimum(f.astype(int), steps - 1)
    w = (f - i0)[:, :, None]
    rows = np.arange(n)[:, None]
    S = P[rows, i0] * (1 - w) + P[rows, i0 + 1] * w

    # the cowlick: up along the scalp's normal, then tipping forward and to his left
    nt = int(tuft.sum())
    if nt:
        a0 = unit(wn + 0.12 * rng.normal(size=(nt, 3)))
        b0 = unit(np.array([0.55, -0.75, 0.1]) + 0.1 * rng.normal(size=(nt, 3)))
        b0 = unit(b0 - a0 * (a0 * b0).sum(1, keepdims=True))
        gam = math.radians(95.0)
        ln = 50.0 * rng.uniform(0.75, 1.08, nt)
        S[tuft] = roots[tuft][:, None, :] + (ln / gam)[:, None, None] * (
            np.sin(gam * u)[None, :, None] * a0[:, None, :] + (1 - np.cos(gam * u))[None, :, None] * b0[:, None, :])
    # locks: every strand leans toward its guide, more toward the tip
    G = S[guide_of]
    clump = (rng.uniform(0.4, 0.85, n) * (rng.random(n) > 0.04))[:, None, None] * (u ** 1.5)[None, :, None]
    clump[tuft] = (0.9 * u ** 0.8)[None, :, None]
    S = S + clump * (G + 0.3 * (roots - roots[guide_of])[:, None, :] - S)
    S = apply(H, S.reshape(-1, 3)).reshape(n, K, 3)
    return S, 0.34 * width * rng.uniform(0.8, 1.15, n)


def build_arm(name, rig, s, coll, root, mats, cell):
    J = rig.J
    S, E, W = J[f"shoulder_{s}"], J[f"elbow_{s}"], J[f"wrist_{s}"]
    hand_c = apply(rig.F[f"hand_{s}"], [0.0, 24.0, 0.0])
    lo, hi = _bbox([S + (E - S) * 0.45, E, W], 18.0)
    lo, hi = np.minimum(lo, hand_c - 42.0), np.maximum(hi, hand_c + 42.0)
    geo = mesh_field(lambda p: rig.arm_d(p, s), lo, hi, cell)
    q = to_local(geo.verts.astype(np.float32), rig.F[f"hand_{s}"]) * rig._hand_mirror[s].diagonal().astype(np.float32)
    palm = smoothstep(0.5, 4.0, q[:, 2]) * smoothstep(-6.0, 4.0, q[:, 1])
    col = _mix(np.tile(lin3(SKIN), (len(q), 1)), SKIN_PALM, 0.55 * palm)
    nail = rig.hands[s].nail_mask(q)
    col = _mix(col, "#e2b49d", 0.6 * nail)
    geo.attrs = {"col": _rgba(col), "mouth": np.full(len(q), 10.0, np.float32), "wet": (0.75 * nail).astype(np.float32)}
    return geo.to_object(f"{name}.arm.{s}", coll, root, mats["skin"])


def build_body(name, rig, coll, root, mats, cell):
    J = rig.J
    pts = [J[k] for k in sorted(J) if k.split("_")[0] in ("hip", "knee", "ankle", "shoulder")]
    pts += [rig.F["pelvis"][:3, 3], rig.F["chest"][:3, 3], J["neck"]]
    pts += [J[f"shoulder_{s}"] + (J[f"elbow_{s}"] - J[f"shoulder_{s}"]) * 0.5 for s, _ in SIDES]
    lo, hi = _bbox(pts, 50.0)
    geo = mesh_field(rig.body_field, lo, hi, cell)
    n = len(geo.verts)
    col = np.tile(lin3(SKIN), (n, 1))
    for s, _ in SIDES:
        k = np.exp(-(np.linalg.norm(geo.verts - (J[f"knee_{s}"] + rig.F[f"shin_{s}"][:3, :3] @ [0.0, -12.0, 0.0]), axis=1) / 13.0) ** 2)
        col = _mix(col, SKIN_BLUSH, 0.2 * k)
    geo.attrs = {"col": _rgba(col), "mouth": np.full(n, 10.0, np.float32), "wet": np.zeros(n, np.float32)}
    return geo.to_object(f"{name}.body", coll, root, mats["skin"])


def build_garment(garment, lo, hi, cell):
    """Mesh a garment's flat-ended field, remove the flat ends and tidy the edges. Returns the Geo, the edge loops
    per cut, each face's part index and each vertex's distance to the nearest opening."""
    field, outer, cuts, part_of = garment
    geo = mesh_field(field, lo, hi, cell)
    geo, loops = trim(geo, outer, cuts, cell)
    v32 = geo.verts.astype(np.float32)
    part = part_of(geo.verts[geo.quads].mean(1).astype(np.float32))
    edge = np.full(len(v32), 1e3, np.float32)
    for value, where in cuts:
        edge = np.where(where(v32), np.minimum(edge, np.abs(value(v32))), edge)
    return geo, loops, part, edge


def _solid(ob, thickness):
    mod = ob.modifiers.new("thickness", "SOLIDIFY")
    mod.thickness, mod.offset = thickness, -1.0
    return ob


def build_tee(name, rig, coll, root, mats, cell, sleeves=True):
    J = rig.J
    pts = [rig.F["pelvis"][:3, 3], rig.F["chest"][:3, 3], J["neck"]] + [J[f"shoulder_{s}"] for s, _ in SIDES]
    pts += [J[f"shoulder_{s}"] + (J[f"elbow_{s}"] - J[f"shoulder_{s}"]) * 0.8 for s, _ in SIDES]
    lo, hi = _bbox(pts, 62.0)
    geo, loops, _, _ = build_garment(rig.tee(sleeves=sleeves), lo, hi, cell)
    corners = geo.verts[geo.quads].astype(np.float32)                 # (faces, 4, 3)
    flat = corners.reshape(-1, 3)
    stripe = rig.spine_v(flat) + 26.0 + rig._drape(flat, 1.1)
    if sleeves:
        # a sleeve's stripes count down its length from the height of the shoulder, so with the arm down they
        # meet the body's; across the seam the two are blended over a few units
        body = rig.top_torso_d(flat)
        for s, _ in SIDES:
            top = float(rig.spine_v(J[f"shoulder_{s}"][None, :].astype(np.float32))[0]) + 26.0
            sl = top - rig.along(flat, J[f"shoulder_{s}"], J[f"elbow_{s}"])
            w = smoothstep(-2.5, 2.5, body - rig.sleeve_d(flat, s))
            stripe = stripe * (1 - w) + sl * w
    stripe = stripe.reshape(-1, 4)
    geo.attrs = {"band": np.full(len(geo.verts), 10.0, np.float32)}
    ob = geo.to_object(f"{name}.tee", coll, root, mats["tee"])
    corner_attr(ob, "stripe", stripe)
    _solid(ob, 1.0)
    rims = [loop_tube(geo.verts, loop, 1.9, sides=10) for loop in loops[0]]            # the orange neck rib
    if rims:
        rim = Geo.merge(rims)
        rim.attrs = {"band": np.zeros(len(rim.verts), np.float32), "stripe": np.zeros(len(rim.verts), np.float32)}
        rim.to_object(f"{name}.tee.collar", coll, root, mats["tee"])
    hems = [loop_tube(geo.verts, loop, 0.62) for loop in loops[1]]
    stripes = [(rig.spine_v(g.verts.astype(np.float32)) + 26.0 + rig._drape(g.verts.astype(np.float32), 1.1)) for g in hems]
    if sleeves:                                                     # the sleeves' hems carry the sleeves' stripes
        for i, (s, _) in enumerate(SIDES):
            top = float(rig.spine_v(J[f"shoulder_{s}"][None, :].astype(np.float32))[0]) + 26.0
            for loop in loops[2 + i]:
                g = loop_tube(geo.verts, loop, 0.55)
                hems.append(g)
                stripes.append(top - rig.along(g.verts.astype(np.float32), J[f"shoulder_{s}"], J[f"elbow_{s}"]))
    if hems:
        for g in hems:
            g.attrs = {}
        hem = Geo.merge(hems)
        hem.attrs = {"band": np.full(len(hem.verts), 10.0, np.float32),
                     "stripe": np.concatenate(stripes).astype(np.float32)}
        hem.to_object(f"{name}.tee.hem", coll, root, mats["tee"])
    return ob


def build_shorts(name, rig, coll, root, mats, cell):
    J = rig.J
    pts = [rig.F["pelvis"][:3, 3]] + [J[f"hip_{s}"] for s, _ in SIDES] + [J[f"knee_{s}"] for s, _ in SIDES]
    lo, hi = _bbox(pts, 52.0)
    geo, loops, _, _ = build_garment(rig.shorts(), lo, hi, cell)
    ob = _solid(geo.to_object(f"{name}.shorts", coll, root, mats["shorts"]), 1.2)
    rims = [loop_tube(geo.verts, loop, 0.85) for cut in loops for loop in cut]
    if rims:
        Geo.merge(rims).to_object(f"{name}.shorts.hems", coll, root, mats["shorts"])
    return ob


def build_boots(name, rig, coll, root, mats, cell):
    obs = []
    for s, _ in SIDES:
        A, K = rig.J[f"ankle_{s}"], rig.J[f"knee_{s}"]
        toe = apply(rig.F[f"foot_{s}"], [0.0, -30.0, -5.0])
        lo, hi = _bbox([A, A + (K - A) * 0.7, toe], 24.0)
        geo, loops, _, _ = build_garment(rig.boot(s), lo, hi, cell)
        obs.append(_solid(geo.to_object(f"{name}.boot.{s}", coll, root, mats["boot"]), 1.6))
        rims = [loop_tube(geo.verts, loop, 1.35) for cut in loops for loop in cut]
        if rims:
            Geo.merge(rims).to_object(f"{name}.boot.rim.{s}", coll, root, mats["boot"])
    return obs


def build_jumper(name, rig, coll, root, mats, cell, cols=(66, 30)):
    J = rig.J
    pts = [rig.F["pelvis"][:3, 3], rig.F["chest"][:3, 3], J["neck"]]
    pts += [J[f"{j}_{s}"] for s, _ in SIDES for j in ("shoulder", "elbow", "wrist")]
    lo, hi = _bbox(pts, 64.0)
    geo, loops, part, edge = build_garment(rig.jumper(), lo, hi, cell)
    corners = geo.verts[geo.quads].astype(np.float32)
    flat = corners.reshape(-1, 3)

    def wrap(theta, n_cols):
        th = theta.reshape(-1, 4)
        th = th - 2 * np.pi * np.round((th - th[:, :1]) / (2 * np.pi))
        return th / (2 * np.pi) * n_cols

    w = to_local(flat, rig.F["waist"])
    u = wrap(np.arctan2(w[:, 0], -w[:, 1]), cols[0])
    v = rig.spine_v(flat).reshape(-1, 4)
    for i, (s, _) in enumerate(SIDES):
        S, E, W = J[f"shoulder_{s}"], J[f"elbow_{s}"], J[f"wrist_{s}"]
        fore = (rig.along(flat, E, W) > 0).reshape(-1, 4).mean(1) > 0.5
        for a, b, off, sel in ((S, E, 0.0, ~fore), (E, W, UPPER, fore)):
            B = kit.basis_from(b - a, (0.0, -1.0, 0.0))
            q = (flat - a.astype(np.float32)) @ B.astype(np.float32)
            us = wrap(np.arctan2(q[:, 1], q[:, 0]), cols[1])
            m = ((part == i + 1) & sel)[:, None]
            u = np.where(m, us, u)
            v = np.where(m, (q[:, 2] + off).reshape(-1, 4), v)
    knit = np.stack([u, v, np.zeros_like(u)], -1)
    geo.attrs = {"rib": edge}
    ob = geo.to_object(f"{name}.jumper", coll, root, mats["jumper"])
    corner_attr(ob, "knit", knit)
    _solid(ob, 2.2)
    rims, rim_knit = [], []
    for k, cut in enumerate(loops):
        for loop in cut:
            g = loop_tube(geo.verts, loop, 2.1 if k == 0 else 1.7, sides=10)
            nv = len(g.verts)
            g.attrs = {}
            rims.append(g)
            rim_knit.append(np.stack([(np.arange(nv) // 10) * 0.75, (np.arange(nv) % 10) * 1.0, np.zeros(nv)], 1))
    if rims:
        ribs = Geo.merge(rims)
        ribs.attrs = {"rib": np.zeros(len(ribs.verts), np.float32),
                      "knit": np.concatenate(rim_knit).astype(np.float32)}
        ribs.to_object(f"{name}.jumper.ribs", coll, root, mats["jumper"])
    return ob


# ------------------------------------------------------------------------------------------------- poses


def named_pose(name, side="R", glass_reach=63.5, handle_radius=5.2, apple_radius=17.0, lens_face=None, **changes):
    """A named pose as a dict for make_child(pose=...). `side` is the hand that does the main thing (holds the
    glass out, holds the apple up); the other side mirrors. glass_reach is the distance from the middle of the
    glass's handle to the centre of its lens (see props.GLASS_REACH). lens_face: a point in his own space that the
    lens's face is turned to, for a camera that must see into the glass (make_child's lens_to takes a world point).
    Any pose key can be overridden by name.

      stand           arms at his sides, hands empty
      stand_glass     standing, the glass in one hand at his side
      look_glass      standing, the glass held up in front of the chest, looking down through it
      crouch_glass    crouched low and still, the glass held out to the side toward something near the ground
      stand_apple     standing, holding an apple up and out, the glass in the other hand at his side
      kneel_glass     kneeling back on his heels, watching something low in front through the glass
      eye_lens        crouched, the glass held close in front of one eye (the bee's view of him)
    """
    sx = 1.0 if side == "L" else -1.0
    o = "R" if side == "L" else "L"
    glass = dict(hold="handle", hold_radius=handle_radius, reach=glass_reach, lens_face=lens_face)
    if name == "stand":
        p = {}
    elif name == "stand_glass":
        p = {f"hand_{side}": dict(glass, handle=(sx * 0.12, -0.72, -0.68), palm=(-sx, 0.0, 0.0)),
             f"shoulder_{side}": (4.0, 13.0, 0.0), f"elbow_{side}": 24.0}
    elif name == "look_glass":
        p = {f"hand_{side}": dict(glass, lens=("chest", (sx * 34.0, -62.0, 22.0)), handle=("chest", (sx * 0.15, -0.25, 0.95)),
                                  palm=("chest", (-sx, -0.2, 0.0)), elbow=(sx * 0.6, 0.6, -1.0)),
             "head_turn": sx * 8.0, "head_nod": 6.0, "gaze": ("chest", (sx * 34.0, -62.0, 22.0))}
    elif name == "crouch_glass":
        p = {"lean": 6.0, "spine_bend": 9.0, "spine_twist": sx * 16.0,
             "hip_L": (124.0, 26.0, 0.0), "hip_R": (124.0, 26.0, 0.0), "knee_L": 150.0, "knee_R": 150.0,
             # his head goes only part of the way to the glass and his eyes the rest, so that a camera in front of
             # him still has his face
             "head_turn": sx * 22.0, "head_nod": 6.0, "head_tilt": sx * 4.0, "head_follow": 0.45,
             f"hand_{side}": dict(glass, lens=(sx * 146.0, -72.0, 100.0), handle=(sx * 0.90, -0.30, 0.30),
                                  elbow=(sx * 0.8, 0.6, -0.3)),
             f"hand_{o}": dict(at=(f"knee_{o}", (sx * 4.0, -8.0, 17.0)), fingers=(sx * 0.25, -0.85, -0.45),
                               palm=(0.0, -0.3, -1.0), elbow=(-sx * 1.0, 0.4, -0.3)),
             "gaze": (sx * 146.0, -40.0, 92.0)}             # what the glass is held over, just beyond the lens
    elif name == "stand_apple":
        p = {"spine_bend": -4.0, "spine_twist": sx * 8.0, "hip_L": (0.0, 8.0, 5.0), "hip_R": (0.0, 8.0, 5.0),
             "head_turn": sx * 32.0, "head_nod": -16.0, "head_tilt": -sx * 3.0,
             f"hand_{side}": dict(hold="ball", hold_radius=apple_radius, grip=("chest", (sx * 124.0, -76.0, 166.0)),
                                  fingers=("chest", (sx * 0.62, -0.62, 0.48)), palm=("chest", (-sx * 0.15, -0.45, 0.88)),
                                  elbow=(sx * 0.7, 0.5, -1.0)),
             f"hand_{o}": dict(glass, handle=(-sx * 0.12, -0.72, -0.68), palm=(sx, 0.0, 0.0)),
             f"shoulder_{o}": (4.0, 13.0, 0.0), f"elbow_{o}": 24.0,
             "gaze": ("chest", (sx * 124.0, -76.0, 180.0))}
    elif name == "kneel_glass":
        p = {"lean": 12.0, "spine_bend": 18.0,
             "hip_L": (82.0, 16.0, 0.0), "hip_R": (82.0, 16.0, 0.0), "knee_L": 160.0, "knee_R": 160.0,
             "ankle_L": -78.0, "ankle_R": -78.0, "head_nod": 8.0, "head_turn": sx * 6.0,
             f"hand_{side}": dict(glass, lens=(f"eye_{side}", (0.0, -10.0, 92.0)), handle=("head", (-sx * 0.28, 0.12, 0.95)),
                                  palm=("head", (-sx, -0.1, 0.0)), elbow=(sx * 0.7, 0.5, -1.0)),
             f"hand_{o}": dict(at=(f"knee_{o}", (sx * 3.0, 22.0, 21.0)), fingers=(sx * 0.2, -0.9, -0.35),
                               palm=(0.0, -0.2, -1.0), elbow=(-sx * 1.0, 0.6, -0.2)),
             "gaze": (f"eye_{side}", (0.0, -22.0, 200.0))}
    elif name == "eye_lens":
        p = {"lean": 8.0, "spine_bend": 14.0,
             "hip_L": (124.0, 26.0, 0.0), "hip_R": (124.0, 26.0, 0.0), "knee_L": 150.0, "knee_R": 150.0,
             "head_nod": 8.0, "head_turn": 0.0,
             f"hand_{side}": dict(glass, lens=(f"eye_{side}", (0.0, 0.0, 56.0)), handle=("head", (-sx * 0.42, -0.06, 0.90)),
                                  palm=("head", (-sx, -0.25, 0.0)), elbow=(sx * 0.9, 0.3, -1.0)),
             f"hand_{o}": dict(at=(f"knee_{o}", (sx * 4.0, -8.0, 17.0)), fingers=(sx * 0.25, -0.85, -0.45),
                               palm=(0.0, -0.3, -1.0), elbow=(-sx * 1.0, 0.4, -0.3)),
             "gaze": (f"eye_{side}", (0.0, 0.0, 260.0))}
    else:
        raise KeyError(f"no pose named {name!r}")
    p.update(changes)
    if lens_face is not None and not any(isinstance(h, dict) and "lens" in h for h in (p.get("hand_L"), p.get("hand_R"))):
        raise ValueError(f"named_pose({name!r}, lens_face=...): no hand in this pose holds a lens out")
    return p


# ------------------------------------------------------------------------------------------------- assembly

_RIGS = {}


def make_child(collection, outfit="summer", pose="stand", expression="gentle_smile", seed=11, lod=1, look_at=None,
               location=(0.0, 0.0, 0.0), rotation=0.0, name="Rafi", hair=True, lens_to=None, head_only=False):
    """Build Rafi in `collection` and return his root object (an empty on the ground under his pelvis; his own
    forward is -Y, `rotation` turns him about +Z in degrees, positive to his left).

    outfit      "summer": striped T-shirt, navy shorts, green boots; "autumn": the mustard jumper over the tee.
    pose        a name (see named_pose) or a dict of DEFAULT_POSE keys (see Rig for the hand targets).
    expression  "wonder", "gentle_smile", "happy_smile", "concentrating", or a dict of DEFAULT_EXPRESSION keys.
    look_at     a world point his eyes aim at (overrides the pose's gaze); his head turns for a wide gaze.
    lens_to     a world point (the camera) that the lens of a glass he holds out is turned to face, so the camera
                sees into it; place_in_hand() then sets the glass at that turn. The pose must hold a lens out (a
                hand with a `lens` target, as look_glass, crouch_glass, kneel_glass and eye_lens do), or it is a ValueError.
    lod         0 far off, 1 a figure in a spread, 2 a face close-up: meshing steps and hair counts (see LOD).
    seed        everything random (hair, brows, lashes).
    head_only   his head alone (face, eyes, lids, brows, mouth, and his hair if `hair`): no arms, body or clothes,
                for a close-up that shows only his face, so the build's time and memory go to it. The materials are
                made as for all of him, the clothes' included.

    Objects of note, by name: '<name>.cornea.L' / '.R' (origins at the eye centres: focus targets, and where
    storybook3d.cast.eyes.glints paints his catchlights), '<name>.head', '<name>.hair', and the collection
    '<name>.eyes' holding both corneas and the tear film over each (the film is what shows a real catchlight).
    Paint catchlights rather than light the eyes with a lamp linked to '<name>.eyes': linked lamps gave two
    different pictures from one build across fresh processes.
    frame_matrix(root, "grip_R") gives the world frame of what a hand holds; place_in_hand() puts a prop there.
    """
    pose = {**DEFAULT_POSE, **(named_pose(pose) if isinstance(pose, str) else (pose or {}))}
    expr = {**DEFAULT_EXPRESSION, **(EXPRESSIONS[expression] if isinstance(expression, str) else (expression or {}))}
    Mroot = frame(location, rot("z", rotation))
    if look_at is not None:
        pose["gaze"] = apply(np.linalg.inv(Mroot), np.asarray(look_at, np.float64))
    if lens_to is not None:
        lens_hands = [s for s, _ in SIDES if pose[f"hand_{s}"] and "lens" in pose[f"hand_{s}"]]
        if not lens_hands:
            raise ValueError("make_child(lens_to=...): no hand in this pose holds a lens out")
        for s in lens_hands:
            pose[f"hand_{s}"] = dict(pose[f"hand_{s}"], lens_face=apply(np.linalg.inv(Mroot), np.asarray(lens_to, np.float64)))
    L = LOD[lod]
    rig = Rig(pose, expr)
    root = kit.empty(name, collection, matrix=Mroot)
    _RIGS[root.name] = rig
    name = root.name
    mats = materials(name, expr)

    _, head_geo = build_head(name, rig, collection, root, mats, L["head"])
    eyes = [ob for s, _ in SIDES for ob in build_eye(name, rig, s, collection, root, mats, L["eye"])]
    kit.receivers_collection(f"{name}.eyes", eyes)
    build_lids(name, rig, collection, root, mats, np.random.default_rng([seed, 1]), L["lash"], lod)
    build_brows(name, rig, collection, root, mats, np.random.default_rng([seed, 2]), L["brow"], L["hair_width"])
    build_mouth(name, rig, collection, root, mats)
    if hair:
        build_hair(name, rig, head_geo, collection, root, mats, np.random.default_rng([seed, 3]), L["hair"], L["hair_width"])
    if head_only:
        return root
    for s, _ in SIDES:
        build_arm(name, rig, s, collection, root, mats, L["arm"])
    build_body(name, rig, collection, root, mats, L["body"])
    build_shorts(name, rig, collection, root, mats, L["cloth"])
    build_boots(name, rig, collection, root, mats, L["boot"])
    build_tee(name, rig, collection, root, mats, L["cloth"], sleeves=(outfit != "autumn"))
    if outfit == "autumn":
        build_jumper(name, rig, collection, root, mats, L["cloth"])
    return root


def rig_of(root):
    """The posed skeleton of a built child (frames in `.F`, joints in `.J`, in his own space)."""
    return _RIGS[root.name]


def frame_matrix(root, key):
    """World matrix (4x4 numpy) of one of his frames: 'head', 'eye_L', 'hand_R', 'grip_R' (what the right hand
    holds: origin at its centre, +Y along a held handle toward the thumb, +Z out of the palm), ..."""
    return np.array(root.matrix_basis) @ _RIGS[root.name].F[key]


def place_in_hand(root, side, prop, roll=None, face=None):
    """Parent a prop to him so that its own origin and +Y axis sit in the grip of a hand (a handle's middle and its
    direction toward the lens; a ball's centre). roll turns it about that axis in degrees; face = a world point
    turns it so its +Z (a lens's face) points as near to that point as the grip allows. Either one overrides the
    pose; with neither, the glass takes the turn the pose asked for (lens_face / lens_to), or none."""
    G = _RIGS[root.name].F[f"grip_{side}"]
    if roll is None:
        roll = _RIGS[root.name].grip_roll.get(side, 0.0)
    if face is not None:
        d = apply(np.linalg.inv(np.array(root.matrix_basis)), np.asarray(face, np.float64)) - G[:3, 3]
        d = d @ G[:3, :3]
        roll = math.degrees(math.atan2(d[0], d[2]))
    prop.parent = root
    prop.matrix_local = kit.to_matrix(G @ frame((0, 0, 0), rot("y", roll)))
    return prop


def eye_objects(root):
    """His two cornea objects, left then right (origins at the eye centres)."""
    return [bpy.data.objects[f"{root.name}.cornea.{s}"] for s in ("L", "R")]


def eyes_collection(root):
    """The collection holding both corneas and their tear films. (It was the receiver collection for a linked eye
    light; paint catchlights with storybook3d.cast.eyes.glints instead, since linked lamps are not deterministic
    across processes.)"""
    return bpy.data.collections[f"{root.name}.eyes"]


def duplicate(root, collection, location=(0.0, 0.0, 0.0), rotation=0.0, name=None):
    """A second copy of a built child that shares all his meshes and curves (an instance): for showing the same
    pose from several sides at little cost in memory. Returns the copy's root."""
    new = kit.empty(name or f"{root.name}.copy", collection, matrix=frame(location, rot("z", rotation)))
    _RIGS[new.name] = _RIGS[root.name]
    copies = {}
    for ob in root.children_recursive:
        c = ob.copy()
        c.name = ob.name.replace(root.name, new.name, 1) if ob.name.startswith(root.name) else f"{new.name}.{ob.name}"
        collection.objects.link(c)
        copies[ob] = c
    for ob, c in copies.items():                       # a copy keeps its own placement under its parent
        c.parent = copies.get(ob.parent, new)
        c.matrix_parent_inverse = ob.matrix_parent_inverse
    kit.receivers_collection(f"{new.name}.eyes", [bpy.data.objects[f"{new.name}.{part}.{s}"]
                                                  for s in ("L", "R") for part in ("cornea", "tear")])
    return new
