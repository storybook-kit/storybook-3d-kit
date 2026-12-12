"""The kit's example character: a small wind-up tin robot, invented for the kit and belonging to no book.

    root = make_robot(collection, pose="wave", expression="happy", location=(0, 0, 0), heading=-20.0)

A boxy body on two short legs, a rounded head with two glossy eyes and a little mouth, an antenna with a bulb, two
arms, rivets down the chest and a wind-up key in the back. It is about 21 units tall (42 mm, at the kit's 2 mm unit)
and stands on its ground point, facing -y before `heading` turns it about z.

Poses (POSES): "stand", "wave" (the right arm up), "walk" (phase 0..3 swings the arms and steps the legs).
Expressions (EXPRESSIONS): "calm", "happy" (a smile and a lit bulb), "surprised" (wide eyes, a round mouth).

Objects, for a shot to focus on or light-link: the root `<name>` (an empty at the ground point) and its children
`<name>.body`, `.head`, `.eye.L`, `.eye.R`, `.cornea.L`, `.cornea.R`, `.mouth`, `.antenna`, `.bulb`, `.arm.L`,
`.arm.R`, `.leg.L`, `.leg.R`, `.rivets`, `.key`. The tin parts share the material `<name>.tin`, read from the
per-vertex colour `col`, which `seed` speckles a little so two robots are never quite the same tin.
"""
import numpy as np

from .. import core as kit
from ..core import Geo, frame, lin3, rot

POSES = ("stand", "wave", "walk")
EXPRESSIONS = ("calm", "happy", "surprised")
HEIGHT = 20.65         # ground to the top of the bulb
TIN = "#5f8fb4"
PAINT = "#e2a33a"
BULB = "#f05a3c"

# eye scale, mouth (smile: -1 frown .. 1 smile, open: 0 closed .. 1 round), bulb glow
_FACE = {
    "calm": dict(eye=1.0, smile=0.15, open=0.0, glow=0.0),
    "happy": dict(eye=1.0, smile=1.0, open=0.0, glow=2.5),
    "surprised": dict(eye=1.3, smile=0.0, open=1.0, glow=1.0),
}


def rounded_box(half, power=0.25, segments=24, rings=16):
    """A box with rounded edges and corners, centred at the origin; half = (x, y, z) half sizes. power 1 is an
    ellipsoid; smaller is boxier."""
    g = kit.uv_sphere(1.0, segments, rings)
    v = np.sign(g.verts) * np.abs(g.verts) ** power
    return Geo(v * np.asarray(half, np.float64), g.quads, g.tris)


def _limb(a, b, r, sides=12):
    return kit.tube(np.linspace(np.asarray(a, np.float64), np.asarray(b, np.float64), 6), r, sides=sides)


def _speckle(geo, color, rng, amount=0.06):
    """Per-vertex colour `col`: the colour with a seeded speckle of lighter and darker tin."""
    c = lin3(color)[None, :] * (1.0 + amount * rng.standard_normal((len(geo.verts), 1)))
    return geo.with_attr("col", np.clip(np.concatenate([c, np.ones((len(c), 1))], 1), 0.0, 1.0))


def _check(name, value, allowed):
    if value not in allowed:
        raise ValueError(f"make_robot: unknown {name} {value!r}; one of {', '.join(allowed)}")


def make_robot(collection, pose="stand", expression="calm", phase=0, seed=7, location=(0, 0, 0), heading=0.0,
               scale=1.0, name="Robot", tin=TIN, paint=PAINT):
    """Build one robot in `collection` and return its root (an empty at the ground point between its feet).

    pose: one of POSES; phase (0..3) steps the walk. expression: one of EXPRESSIONS. seed: the tin's speckle.
    location: the ground point; heading: degrees about z (0 faces -y); scale: multiplies the height (HEIGHT).
    tin, paint: '#rrggbb' for the body and for the trim (feet, hands, key, mouth). Raises ValueError for an unknown
    pose or expression."""
    _check("pose", pose, POSES)
    _check("expression", expression, EXPRESSIONS)
    face = _FACE[expression]
    rng = np.random.default_rng([int(seed), 7711])
    M = frame(np.asarray(location, np.float64), rot("z", heading) * scale)
    root = kit.empty(name, collection, matrix=M)

    tin_m = kit.mat_attr_soft(f"{name}.tin", rough=0.32, spec=0.7)
    paint_m = kit.mat_soft(f"{name}.paint", paint, rough=0.4, coat=0.3)
    dark_m = kit.mat_soft(f"{name}.dark", "#2b2a30", rough=0.5)
    eye_m = kit.mat_eye(f"{name}.eye", "#16161c", "#4a6fa8", radii=(0.9, 0.5, 0.9))
    cornea_m = kit.mat_cornea(f"{name}.cornea")
    bulb_m = kit.mat_soft(f"{name}.bulb", BULB, rough=0.2, sss=0.4, emission=(BULB, face["glow"]) if face["glow"] else None)

    def part(suffix, geo, mat):
        return geo.to_object(f"{name}.{suffix}", collection, root, mat)

    ph = (int(phase) % 4) * np.pi / 2 if pose == "walk" else 0.0
    step = np.sin(ph) if pose == "walk" else 0.0

    # legs and feet: the feet stand on z = 0
    for side, x, s in (("L", 1.25, 1.0), ("R", -1.25, -1.0)):
        lift = max(0.0, s * step) * 0.8
        fwd = s * step * 0.9
        leg = _limb((x, fwd * 0.5, 6.2), (x, fwd, 1.3 + lift), 0.55)
        foot = rounded_box((0.95, 1.4, 0.55), 0.35).transformed(frame((x, fwd - 0.35, 0.55 + lift)))
        part(f"leg.{side}", Geo.merge([_speckle(leg, tin, rng), _speckle(foot, paint, rng, 0.0)]), tin_m)

    # body, and rivets down the chest
    body = rounded_box((2.9, 2.2, 3.4), 0.3).transformed(frame((0.0, 0.0, 9.4)))
    part("body", _speckle(body, tin, rng), tin_m)
    rivets = [kit.uv_sphere(0.22, 10, 6).transformed(frame((0.0, -2.17, z))) for z in (8.0, 9.4, 10.8)]
    part("rivets", Geo.merge(rivets), paint_m)

    # the wind-up key in the back
    shaft = _limb((0.0, 2.0, 9.6), (0.0, 3.6, 9.6), 0.28)
    lobes = [kit.uv_sphere((0.9, 0.18, 0.6), 14, 8).transformed(frame((sx * 0.85, 3.7, 9.6), rot("y", sx * 20.0)))
             for sx in (-1.0, 1.0)]
    part("key", Geo.merge([shaft, *lobes]), paint_m)

    # arms: from the shoulders, the right one raised to wave; a walk swings them against the legs
    for side, x, s in (("L", 3.0, 1.0), ("R", -3.0, -1.0)):
        swing = -s * step * 1.6
        if pose == "wave" and side == "R":
            hand = (x - 1.6, -0.6, 15.4)
        else:
            hand = (x + s * 0.7, swing - 0.3, 6.8)
        sh = (x, 0.0, 11.6)
        arm = _limb(sh, hand, 0.45)
        mitt = kit.uv_sphere(0.75, 14, 8).transformed(frame(hand))
        part(f"arm.{side}", Geo.merge([_speckle(arm, tin, rng), _speckle(mitt, paint, rng, 0.0)]), tin_m)

    # head on a short neck
    neck = _limb((0.0, 0.0, 12.6), (0.0, 0.0, 13.6), 0.6)
    head = rounded_box((2.5, 2.0, 2.0), 0.35).transformed(frame((0.0, 0.0, 15.5)))
    part("head", Geo.merge([_speckle(neck, tin, rng), _speckle(head, tin, rng)]), tin_m)

    # eyes: a dark lens under a clear dome on the front of the head
    e = face["eye"]
    for side, x in (("L", 1.0), ("R", -1.0)):
        at = (x, -1.82, 16.0)
        part(f"eye.{side}", kit.uv_sphere((0.55 * e, 0.3, 0.55 * e), 18, 10).transformed(frame(at)), eye_m)
        part(f"cornea.{side}", kit.uv_sphere((0.62 * e, 0.38, 0.62 * e), 18, 10).transformed(frame(at)), cornea_m)

    # mouth: a curved bar for calm and happy, a round opening for surprised
    if face["open"] > 0.0:
        mouth = kit.uv_sphere((0.42, 0.12, 0.42 * face["open"]), 14, 8).transformed(frame((0.0, -1.95, 14.45)))
    else:
        t = np.linspace(-1.0, 1.0, 9)
        mouth = kit.tube(np.stack([t * 0.75, np.full_like(t, -1.97), 14.5 - face["smile"] * 0.3 * (1.0 - t ** 2)], 1),
                         0.12, sides=8)
    part("mouth", mouth, dark_m)

    # antenna and its bulb
    part("antenna", _limb((0.0, 0.0, 17.3), (0.3, 0.0, 19.6), 0.14, 8), dark_m)
    part("bulb", kit.uv_sphere(0.55, 16, 8).transformed(frame((0.32, 0.0, 20.1))), bulb_m)
    return root
