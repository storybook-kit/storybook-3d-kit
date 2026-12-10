"""HONEY-01, "The bee on the clover": Rafi and his magnifying glass in the clover, 3200 x 1600.

    tools/q .venv/bin/storybook3d render books/honey/honey_01.py --out HONEY-01.png          (8 threads, seed 0)

Late morning, bright late-spring sun, the wildflower garden behind. Left page: Rafi crouched low in the white
clover, quite still, his free hand on his knee, his face calm and fascinated, holding his red-handled glass out to
the right page; at the far-left edge the foot of the old apple tree with its small round entrance. Right page: the
round lens, and in it one white clover head, enlarged, with Clover busy on it, her tongue in a floret, the curled
tip of her left antenna lifted against the green. Behind: Spanish lavender, borage and pot marigolds in their bed,
dandelions in the lawn, the hedge, and a calm sky over both pages for the words.

How it is staged. The picture is laid out in canvas pixels (stage()): Rafi's head and the lens are each given a
place and a size, and the camera, his reach and the turn of the glass are solved from them. The camera is level and
low (a crouching child's chest), with the horizon on a row of its own (a lens shift, so uprights stay upright). The
frame's lower edge passes above the ground at his feet: the lawn shows behind him, not under him.

Three things are not as in life, because one true perspective cannot hold a readable boy, his hand right of the
fold and a lens this large (with the kit's glass at life size the lens would be about 250 px across here):
  the glass   is the kit's, built `glass_scale` times larger: lens, rim and focal length together, the handle a
              little longer and thicker.
  the model   behind the glass stands a model of the clover head and Clover, `hero_scale` times life size, that
              only rays through the glass can see. The lens is real glass and really refracts it: the model stands
              at two thirds of the focal length, where the lens enlarges it a little under two times, upright. A
              life-size bee there would be about 55 px long. Behind the model, still inside the focal length, are
              clover leaves and a bowl of painted greens, so the far garden does not come through upside down.
              The sun stands where the model's shadow falls behind him, on lawn the frame does not show.
  the tree    is tipped a few degrees more than it leans, away from the picture, with a tall trunk, a stub of a
              crown and its entrance lower than on the other pages: trunk and fork stay out of the words band, and
              the hole sits in the picture.
The foreground clover along the bottom edge stands on longer stalks than the lawn's, its feet out of the frame.
Rafi's eyes mirror nothing and their glints are painted on, like Clover's: a brown eye that mirrors lawn and sky
goes green. Two more things differ from the kit's assets as built: the loop at the tip of Clover's left antenna has
a `curl_radius` of 0.40 units (the kit's default is 0.14), so that it reads in the glass at about 35 px, and Rafi's tee
is plain orange over the shoulders (a yoke), where its stripes would otherwise swirl round the collar in this crouch.

No lamp is linked to anything (linked lamps gave different pictures from one build). The lawn's warm light on Rafi's
shaded side, from low on the camera's left, is drawn by his own shaders and those of his glass: a disc of small
lamps that only they work out, with a ray cast to each for its shadow (_lamp_group). The apple tree's bark is lifted
by a little glow in its own colour (light.shade_lift). A lamp also shows itself to rays that have come through
glass, and the linked lamp this page used to have showed in the lens as a pale patch behind Clover: a sheet that
only such rays find keeps that patch (_lamp_seen; `fill_seen` 0 takes it away).

Every number below can be overridden for a test with --set name=value; pixel positions are on the 3200 x 1600
canvas. Test aids: only=rafi, only=hero (the glass and the model), only=garden; without=lawn+clover (garden parts);
report=1 (peak memory by stage and the heaviest objects).
"""
import dataclasses
import math

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import frame, light
from storybook3d.cast import bee, child, props
from storybook3d.core import Geo, apply, lin3, rot, smoothstep, unit
from storybook3d.sets import flora, garden

SIZE = (3200, 1600)
SAMPLES = 48
ADAPTIVE_THRESHOLD = 0.01
WORDS = "top"
SPREAD = True
UP = np.array([0.0, 0.0, 1.0])
_key = {}
STATS = {}     # what the last stage() solved: pixel places and sizes, for layout checks without a render

# where Clover's toes stand on the flower head (her left side: x to her left, y to her back, her own units)
FEET = {"front": (1.16, -1.26), "mid": (1.70, 0.10), "hind": (1.44, 1.80)}
# hero plants: kind, pixel column of the foot, distance from the camera, height, turn (degrees), facing, clear radius
UPWARD = (0.0, -0.6, 0.8)
HEROES = (("dandelion", 640.0, 1050.0, 74.0, 10.0, UPWARD, 30.0), ("dandelion", 2560.0, 1560.0, 76.0, -20.0, UPWARD, 30.0),
          ("dandelion", 1400.0, 1700.0, 66.0, 40.0, UPWARD, 30.0), ("dandelion", 420.0, 1500.0, 70.0, 0.0, UPWARD, 30.0),
          ("marigold", 2770.0, 1010.0, 138.0, 14.0, (0.0, -0.85, 0.55), 40.0),
          ("marigold", 2600.0, 1220.0, 126.0, -10.0, (0.0, -0.8, 0.6), 40.0),
          ("borage", 2985.0, 1080.0, 172.0, 28.0, (0.1, -0.85, -0.3), 45.0),
          ("lavender", 3120.0, 930.0, 196.0, 0.0, None, 20.0), ("lavender", 3168.0, 1000.0, 182.0, 40.0, None, 20.0),
          ("lavender", 3060.0, 1150.0, 204.0, 80.0, None, 20.0))
# clover in the foreground, on long stalks: (pixel column, pixel row of the head, distance from the camera)
FRONT_HEADS = ((1790, 1500, 330.0), (1935, 1556, 300.0), (2075, 1470, 380.0), (2210, 1540, 290.0), (2350, 1492, 350.0),
               (2480, 1566, 300.0), (2610, 1452, 400.0), (2740, 1530, 310.0), (2860, 1478, 370.0), (2990, 1548, 300.0),
               (3110, 1440, 410.0), (3180, 1520, 330.0), (2150, 1420, 450.0), (2420, 1410, 470.0), (2700, 1392, 480.0),
               (2950, 1404, 460.0), (40, 1530, 330.0), (190, 1478, 400.0), (330, 1556, 310.0), (470, 1500, 370.0))


# ------------------------------------------------------------------------------------------------- the staging


def glass_reach(lens_radius, handle_length):
    """From the middle of the glass's handle to the centre of its lens (see props.magnifying_glass)."""
    return handle_length / 2 + props.GLASS_NECK + props.GLASS_RIM + lens_radius


def stage(g):
    """Where everything stands, solved from where the picture wants it on the canvas: Rafi at the world's origin,
    the camera in front of him so that his head and the lens of his glass land on their pixels at their sizes.
    Returns the camera as plain numbers (frame.Level), his pose and the numbers of the glass."""
    W, H = SIZE
    turn = g("rafi_turn", -25.0)
    Mroot = kit.frame((0.0, 0.0, 0.0), rot("z", turn))
    Mi = np.linalg.inv(Mroot)
    scale = g("glass_scale", 1.82)
    lens_r = props.GLASS_LENS_R * scale
    handle_l, handle_r = g("handle_length", 68.0), g("handle_radius", 6.4)
    reach = glass_reach(lens_r, handle_l)
    fov = g("fov", 62.0)
    k = (W / 2) / math.tan(math.radians(fov) / 2)
    head_px, head_ppu = (g("head_x", 1085.0), g("head_y", 974.0)), g("head_ppu", 4.15)
    lens_px, lens_diam = (g("lens_x", 2103.0), g("lens_y", 1026.0)), g("lens_px", 452.0)
    cam_z = g("cam_z", 130.0)
    a = math.radians(g("handle_angle", 50.0))                                       # from the hand up to the lens
    base = child.named_pose("crouch_glass", side="L", glass_reach=reach, handle_radius=handle_r)
    hip = (g("hip", 140.0), 26.0, 0.0)
    base.update(lean=g("lean", 18.0), spine_bend=g("spine_bend", 36.0), spine_twist=g("spine_twist", 14.0),
                hip_L=hip, hip_R=hip, knee_L=g("knee", 157.0), knee_R=g("knee", 157.0),
                head_turn=g("head_turn", 22.0), head_nod=g("head_nod", -30.0), head_tilt=g("head_tilt", 4.0),
                head_follow=g("head_follow", 0.85))
    # his free hand lies over his knee with the fingers a little less far down its front than the kit's pose has them
    base["hand_R"] = dict(base["hand_R"], fingers=(0.25, -0.92, g("fingers_down", -0.30)))
    lens_local, st, pose, rig = np.array([220.0, -80.0, 190.0]), None, None, None
    for _ in range(4):
        hand = dict(base["hand_L"], lens=tuple(lens_local), elbow=(g("elbow_x", 0.3), g("elbow_y", 0.7), g("elbow_z", -0.6)))
        if st is not None:
            hand["lens_face"] = tuple(apply(Mi, st.eye))
            hand["handle"] = tuple(Mi[:3, :3] @ np.array([math.cos(a), 0.0, math.sin(a)]))
        # he looks at the near side of the glass: his head turns to it and his eyes stay inside what eyes can do
        gaze = lens_local + np.array([g("gaze_dx", -40.0), g("gaze_dy", -60.0), g("gaze_dz", 0.0)])
        pose = dict(base, hand_L=hand, gaze=tuple(gaze))
        rig = child.Rig({**child.DEFAULT_POSE, **pose}, dict(child.DEFAULT_EXPRESSION))
        head = apply(Mroot, rig.F["head"][:3, 3])
        depth = k / head_ppu
        horizon = head_px[1] + head_ppu * (head[2] - cam_z)
        eye = np.array([head[0] - (head_px[0] - W / 2) * depth / k, head[1] - depth, cam_z])
        st = frame.Level(eye, SIZE, fov=fov, horizon=horizon)
        lens_local = apply(Mi, st.point(lens_px[0], lens_px[1], k * 2 * lens_r / lens_diam))
    G = rig.F["grip_L"]
    lens = apply(Mroot, G[:3, 3] + reach * G[:3, 1])
    report = {name: st.pixel(apply(Mroot, p))[0].round().tolist() for name, p in (
        ("head", rig.F["head"][:3, 3]), ("head top", apply(rig.F["head"], [0.0, 8.0, 100.0])),
        ("grip", G[:3, 3]), ("lens", G[:3, 3] + reach * G[:3, 1]), ("right wrist", rig.J["wrist_R"]),
        ("left knee", rig.J["knee_L"]), ("right knee", rig.J["knee_R"]), ("left shoulder", rig.J["shoulder_L"]),
        ("left elbow", rig.J["elbow_L"]))}
    upper, fore = unit(rig.J["shoulder_L"] - rig.J["elbow_L"]), unit(rig.J["wrist_L"] - rig.J["elbow_L"])
    bend = math.degrees(math.acos(float(np.clip(upper @ fore, -1, 1))))
    report.update(lens_diameter_px=round(2 * lens_r * k / st.pixel(lens)[1]), head_ppu=round(k / st.pixel(head)[1], 2),
                  elbow=round(bend), horizon=round(st.horizon), eye=st.eye.round(1).tolist(), lens_world=lens.round(1).tolist(),
                  head_world=head.round(1).tolist(), head_angles=[round(v) for v in rig.head_angles],
                  eye_turn=[round(math.degrees(math.atan2(rig.eye_R[s][0, 2], rig.eye_R[s][2, 2]))) for s in ("L", "R")],
                  eye_pitch=round(rig.gaze_pitch["L"]),
                  face_to_camera=round(math.degrees(math.acos(float(np.clip(
                      -(Mroot[:3, :3] @ rig.F["head"][:3, 1]) @ unit(st.eye - head), -1, 1))))))
    STATS.clear()
    STATS.update(report)
    return st, pose, dict(scale=scale, lens_radius=lens_r, handle_length=handle_l, handle_radius=handle_r, reach=reach,
                          turn=turn, hands={s: apply(Mroot, apply(rig.F[f"hand_{s}"], HAND_BOX)) for s in ("L", "R")},
                          head=apply(Mroot, apply(rig.F["head"], HEAD_BALL)),
                          grip=Mroot @ G @ kit.frame((0.0, 0.0, 0.0), rot("y", rig.grip_roll["L"])))


# for the layout check: a hand from wrist to fingertips in its own frame, and his head without the hair in its own
# frame: points on the skull, the jaw, both cheeks (out to where they blend into the face), the chin and the nose
HAND_BOX = np.array([[x, y, z] for x in (-11.0, 11.0) for y in (0.0, 44.0) for z in (-8.0, 14.0)])
HEAD_BALL = np.concatenate(
    [flora.fib_sphere(48) * child.CRANIUM_R + child.CRANIUM_C, flora.fib_sphere(32) * child.JAW_R + child.JAW_C]
    + [flora.fib_sphere(32) * (np.asarray(child.CHEEK_R) + 5.0) + np.asarray(child.CHEEK_C) * [sx, 1.0, 1.0] for sx in (1.0, -1.0)]
    + [flora.fib_sphere(16) * (child.CHIN_R + 4.0) + child.CHIN_C, np.asarray([child.NOSE_TIP])])


# ------------------------------------------------------------------------------------------------- small helpers


def _only_through_glass(objects):
    """These objects are found only by rays that have passed through glass: never by the camera's own."""
    for ob in objects:
        ob.visible_camera = False
        ob.visible_transmission = True


def _rescale_materials(objects, k):
    """Materials keep some lengths in scene units (how far light travels under the skin, how deep a bump is). On a
    figure built at one size and shown at another those are multiplied by its scale."""
    done = []
    for ob in objects:
        for slot in ob.material_slots:
            m = slot.material
            if m is None or m.name in done:
                continue
            done.append(m.name)
            for n in m.node_tree.nodes:
                if n.type == "BUMP":
                    n.inputs["Distance"].default_value *= k
                elif n.type == "BSDF_PRINCIPLED" and not n.inputs["Subsurface Scale"].is_linked:
                    n.inputs["Subsurface Scale"].default_value *= k


def _mem(g, label):
    """Test aid (--set report=1): the process's peak memory so far."""
    if g("report", 0):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        print(f"memory: peak {peak:.0f} MB after {label}", flush=True)


def _census(g):
    """Test aid (--set report=1): the heaviest objects of the scene (vertices, curve points, instances)."""
    if not g("report", 0):
        return
    rows, seen = [], []
    for ob in bpy.context.scene.objects:
        d = ob.data
        if d is None or d.name in seen or ob.type not in {"MESH", "CURVES"}:
            continue
        seen.append(d.name)
        if ob.type == "CURVES":
            rows.append((len(d.points), f"{ob.name}: {len(d.curves)} curves, {len(d.points)} points"))
        elif any(m.type == "NODES" for m in ob.modifiers):
            rows.append((len(d.vertices), f"{ob.name}: {len(d.vertices)} instances"))
        else:
            rows.append((len(d.vertices), f"{ob.name}: {len(d.vertices)} vertices, {len(d.polygons)} faces"))
    for _, line in sorted(rows, reverse=True)[:28]:
        print("census:", line, flush=True)


def _camera_light_only(materials=None):
    """Haze, the painted greens and the painted glints give off their light to the camera's own rays only. Left to
    itself Cycles also lists every triangle that wears them as a lamp to be sampled (each lawn tile, the trunk, the
    hedge): slow, and heavy in memory, for no light at all. Mark them as not to be sampled as lights."""
    for m in bpy.data.materials if materials is None else materials:
        if m.node_tree is not None and (materials is not None or m.node_tree.nodes.get("kit.haze.mix") is not None):
            m.cycles.emission_sampling = "NONE"


def _proxy(name, points):
    """A handful of points as an object the layout check can measure and the render leaves out (a hand, the hole)."""
    ob = Geo(np.asarray(points, np.float64)).to_object(name)
    ob.hide_render = True
    return ob


def _mat_lens(name, ior, mirror):
    """The magnifying lens: real glass that bends what is behind it, with its mirror turned down to `mirror` (1 is
    true glass) so the sky it reflects does not veil the bee. Light and shadow rays pass straight through."""
    m, N = kit.material(name)
    bend = N.new("ShaderNodeBsdfRefraction", inputs={"Color": (1, 1, 1, 1), "Roughness": 0.0, "IOR": ior})
    glass = N.new("ShaderNodeBsdfGlass", inputs={"Color": (1, 1, 1, 1), "Roughness": 0.0, "IOR": ior})
    lens = N.new("ShaderNodeMixShader", inputs={0: mirror, 1: bend.outputs[0], 2: glass.outputs[0]})
    clear = N.new("ShaderNodeBsdfTransparent", inputs={"Color": (1, 1, 1, 1)})
    lp = N.new("ShaderNodeLightPath")
    through = N.math("MAXIMUM", lp.outputs["Is Shadow Ray"], lp.outputs["Is Diffuse Ray"])
    N.output(N.new("ShaderNodeMixShader", inputs={0: through, 1: lens.outputs[0], 2: clear.outputs[0]}).outputs[0])
    return m


def _glint(cornea, toward, size, material, name, lift=0.02):
    """A painted catchlight lying on a cornea where its surface faces `toward` (a direction in the cornea's own
    space), `size` across and `lift` clear of the surface, in the cornea's units. Returns the object, a child of the
    cornea."""
    co = np.empty(len(cornea.data.vertices) * 3)
    cornea.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    d = unit(toward)
    at = co[np.argmax(unit(co) @ d)]
    near = co[np.linalg.norm(co - at, axis=1) < 1.2 * size]
    n = np.linalg.svd(near - near.mean(0))[2][2] if len(near) >= 6 else unit(at)      # the surface's normal there
    n = n if n @ d > 0 else -n
    spot = kit.uv_sphere((0.5 * size, 0.4 * size, 0.02 * size), 24, 10)
    ob = spot.to_object(name, None, cornea, material,
                        matrix=kit.frame(at + n * lift, kit.basis_from(n, (1.0, 0.0, 0.0))))
    ob.visible_shadow = False
    return ob


def _glints(corneas, aim, size, lift, material):
    """The white glint in each eye, painted on: one high and toward the sun, a small one low on the other side, the
    same in both eyes. aim(out) gives the two directions (world) for an eye whose outward axis is `out`."""
    made = []
    for ob in corneas:
        Rc = np.array(ob.matrix_world)[:3, :3]
        Rc = Rc / np.linalg.norm(Rc, axis=0)
        hi, lo = aim(Rc[:, 2])
        made.append(_glint(ob, unit(hi) @ Rc, size, material, f"{ob.name}.glint", lift))
        made.append(_glint(ob, unit(lo) @ Rc, 0.42 * size, material, f"{ob.name}.glint.small", lift))
    return made


def _off_axis(out, toward, degrees):
    """The direction `degrees` away from the axis `out`, leaning toward `toward`."""
    t = unit(np.asarray(toward, np.float64) - out * float(np.dot(toward, out)))
    a = math.radians(degrees)
    return math.cos(a) * out + math.sin(a) * t


def _mat_glint(strength):
    """The glints' white, which shows whatever the light (made once)."""
    m = bpy.data.materials.get("h01.glint")
    if m is None:
        m, N = kit.material("h01.glint")
        white = N.new("ShaderNodeEmission", inputs={"Color": (1.0, 0.98, 0.94, 1.0), "Strength": strength})
        N.output(white.outputs[0])
    return m


def _plain_yoke(name, top):
    """His tee's stripes count height along his spine. Over the tops of his shoulders, which this camera looks down
    on while he crouches, that makes wide rings that swirl round the collar. Above `top` (units along the spine, the
    middle of an orange stripe) the shirt is left plain orange, as a yoke."""
    for part in ("tee", "tee.hem"):
        ob = bpy.data.objects.get(f"{name}.{part}")
        if ob is None or "stripe" not in ob.data.attributes:
            continue
        values = np.empty(len(ob.data.attributes["stripe"].data), np.float32)
        ob.data.attributes["stripe"].data.foreach_get("value", values)
        ob.data.attributes["stripe"].data.foreach_set("value", np.minimum(values, np.float32(top)))


def _the_glass(g, coll, gl, matrix=None):
    """Rafi's glass at this page's size, its lens's mirror turned down, and a small sleeve over the place where the
    kit's rim closes (the ring shows a seam there). Returns the glass's root and its lens."""
    glass = props.magnifying_glass(coll, lens_radius=gl["lens_radius"], focal_length=g("focal", 100.0) * gl["scale"],
                                   handle_length=gl["handle_length"], handle_radius=gl["handle_radius"], matrix=matrix)
    lens = props.lens_object(glass)
    if g("lens_mirror", 0.6) < 1.0:
        lens.data.materials[0] = _mat_lens("h01.lens", 1.5, g("lens_mirror", 0.6))
    ring = gl["lens_radius"] + 1.3
    ang = np.linspace(-0.055, 0.055, 9)
    arc = np.stack([ring * np.cos(ang), gl["reach"] + ring * np.sin(ang), np.zeros_like(ang)], 1)
    kit.tube(arc, np.tile([2.85, 2.45], (len(ang), 1)), 16, ref=(0.0, 0.0, 1.0)).to_object(
        f"{glass.name}.joint", coll, glass, bpy.data.materials[f"{glass.name}.metal"])
    return glass, lens


def _lamp_group(name, at, to, size, sun, color, shadows=True, under=0.0, points=24):
    """A broad disc lamp that the shaders of the things it lights work out for themselves, so that no lamp has to be
    linked to them (linked lamps gave different pictures from one build). Returns a node group: from a surface's
    normal, the light a matt white surface there sends back under a disc lamp `size` across at `at` that faces `to`,
    in `color`; `sun` is what a small lamp of its power would give at `to`, in the sun lamp's units (this broad one
    gives less). The disc is `points` small lamps spread evenly over it, less those under the ground, which hides
    that much of a lamp standing this low. The light falls off with distance and with both angles as a lamp's does.
    shadows: each small lamp lights only what a ray reaches it from (a Raycast node: every object stops the ray,
    whatever rays it is hidden from and whatever its material lets through); without, nothing shadows the light.
    under: for a surface that lies under a clear shell (an eye under its dome), which stops every such ray: the ray
    is cast again from this far past where it met the shell, and only what stops that one shadows the surface."""
    at, to = np.asarray(at, np.float64), np.asarray(to, np.float64)
    axis, dist = unit(to - at), float(np.linalg.norm(to - at))
    side = unit(np.cross(axis, UP))
    i = np.arange(points) + 0.5
    r, t = 0.5 * size * np.sqrt(i / points), i * (math.pi * (3.0 - math.sqrt(5.0)))    # a sunflower's even spread
    spots = at + (r * np.cos(t))[:, None] * side + (r * np.sin(t))[:, None] * np.cross(side, axis)
    ng = bpy.data.node_groups.new(name, "ShaderNodeTree")
    ng.interface.new_socket(name="Normal", in_out="INPUT", socket_type="NodeSocketVector")
    ng.interface.new_socket(name="Light", in_out="OUTPUT", socket_type="NodeSocketColor")
    N = kit.Nodes(ng)
    normal, here = N.new("NodeGroupInput").outputs["Normal"], N.new("ShaderNodeNewGeometry").outputs["Position"]
    vec = lambda op, u, v=None: N.new("ShaderNodeVectorMath", operation=op, inputs={0: u} if v is None else {0: u, 1: v})
    total = 0.0
    for spot in spots[spots[:, 2] > 0.0]:
        d = vec("SUBTRACT", tuple(spot), here).outputs[0]                             # from the surface to this lamp
        facing = N.math("MAXIMUM", vec("DOT_PRODUCT", normal, d).outputs["Value"], 0.0)
        leaving = N.math("MAXIMUM", vec("DOT_PRODUCT", d, tuple(-axis)).outputs["Value"], 0.0)
        far = vec("DOT_PRODUCT", d, d).outputs["Value"]
        one = N.math("DIVIDE", N.math("MULTIPLY", facing, leaving), N.math("MULTIPLY", far, far))
        if shadows:
            way, reach = vec("NORMALIZE", d).outputs[0], N.math("SQRT", far)
            ray = N.new("ShaderNodeRaycast", inputs={"Position": here, "Direction": way, "Length": reach})
            stopped = ray.outputs["Is Hit"]
            if under > 0.0:
                step = N.new("ShaderNodeVectorMath", operation="SCALE", inputs={0: way, "Scale": under}).outputs[0]
                past = N.new("ShaderNodeRaycast", inputs={"Position": vec("ADD", ray.outputs["Hit Position"], step).outputs[0],
                                                          "Direction": way, "Length": N.math("SUBTRACT", reach, 4.0)})
                stopped = N.math("MULTIPLY", stopped, past.outputs["Is Hit"])
            one = N.math("MULTIPLY", one, N.math("SUBTRACT", 1.0, stopped))
        total = N.math("ADD", total, one)
    light = N.new("ShaderNodeVectorMath", operation="SCALE",
                  inputs={0: tuple(color), "Scale": N.math("MULTIPLY", total, sun * dist ** 2 / (math.pi * points))})
    ng.links.new(light.outputs[0], N.new("NodeGroupOutput").inputs["Light"])
    return ng


def _lit_by(objects, group, other=None):
    """Every matt surface these objects wear (a Principled BSDF that is not all metal) shows the group's light on
    its own colour, as a glow added to what it has; none is sampled as a lamp. other: {material name: (group, share)}
    for a material that takes another group's light, or a share of it. Returns the materials lit."""
    mats = []
    for ob in sorted(objects, key=lambda o: o.name):
        mats += [sl.material for sl in ob.material_slots if sl.material is not None and sl.material not in mats]
    lit = []
    for m in mats:
        tree = m.node_tree
        its, share = (other or {}).get(m.name, (group, 1.0))
        for n in [n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"]:
            metal = n.inputs["Metallic"]
            if not metal.is_linked and metal.default_value >= 1.0:
                continue
            grp = tree.nodes.new("ShaderNodeGroup")
            grp.node_tree = its
            source = n.inputs["Normal"].links[0].from_socket if n.inputs["Normal"].is_linked else \
                tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"]
            tree.links.new(source, grp.inputs["Normal"])
            glow = tree.nodes.new("ShaderNodeVectorMath")
            glow.operation = "MULTIPLY"
            base = n.inputs["Base Color"]
            if base.is_linked:
                tree.links.new(base.links[0].from_socket, glow.inputs[0])
            else:
                glow.inputs[0].default_value = tuple(base.default_value)[:3]
            tree.links.new(grp.outputs["Light"], glow.inputs[1])
            colour, strength = n.inputs["Emission Color"], n.inputs["Emission Strength"]
            if strength.is_linked or strength.default_value != 0.0:
                raise ValueError(f"{m.name} already glows")
            tree.links.new(glow.outputs[0], colour)
            strength.default_value = share
            if m not in lit:
                lit.append(m)
        m.cycles.emission_sampling = "NONE"
    return lit


def _lamp_seen(name, at, to, size, radiance, color, coll):
    """That lamp's disc as rays that have come through glass see it. A lamp shows itself to such rays, and the one
    this page had showed in the magnifying lens: its image, thrown back by the inside of the glass, is the pale
    patch behind Clover. A sheet a hair behind the disc that glows toward `to` at `radiance` and lets every ray on
    through; only rays through glass find it, and it glows only for those that clear glass sent (not for light
    scattered through a petal or a hair); it casts no shadow and is sampled as no lamp."""
    at, to = np.asarray(at, np.float64), np.asarray(to, np.float64)
    axis = unit(to - at)
    side = unit(np.cross(axis, UP))
    a = np.linspace(0.0, 2 * math.pi, 65)[:-1]
    ring = at - axis + 0.5 * size * (np.cos(a)[:, None] * side + np.sin(a)[:, None] * np.cross(side, axis))
    k = np.arange(64)
    m, N = kit.material(name)
    toward = N.new("ShaderNodeVectorMath", operation="DOT_PRODUCT",
                   inputs={0: N.new("ShaderNodeNewGeometry").outputs["Incoming"], 1: tuple(axis)}).outputs["Value"]
    sharp = N.math("MULTIPLY", N.math("GREATER_THAN", toward, 0.0), N.new("ShaderNodeLightPath").outputs["Is Singular Ray"])
    glow = N.new("ShaderNodeEmission", inputs={"Color": (*color, 1.0), "Strength": N.math("MULTIPLY", sharp, radiance)})
    clear = N.new("ShaderNodeBsdfTransparent", inputs={"Color": (1.0, 1.0, 1.0, 1.0)})
    N.output(N.new("ShaderNodeAddShader", inputs={0: glow.outputs[0], 1: clear.outputs[0]}).outputs[0])
    m.cycles.emission_sampling = "NONE"
    ob = Geo(np.concatenate([[at - axis], ring]), None, np.stack([np.zeros(64, int), 1 + k, 1 + (k + 1) % 64], 1)).to_object(
        name, coll, None, m)
    ob.visible_camera = ob.visible_diffuse = ob.visible_glossy = ob.visible_shadow = ob.visible_volume_scatter = False
    return ob


# ------------------------------------------------------------------------------------------------- the flower in the glass


def _floret(length, width):
    """One white clover floret: base at the origin, growing along +Z, its upper side toward +Y. The keel is a slim
    tube that swells past the middle to a blunt tip turned a little up; the standard petal lies folded along its top
    and opens a little past the tip. Returns the keel (with 'along', 0 base .. 1 tip) and the standard (with 'uvw')."""
    n = 16
    t = np.linspace(0.0, 1.0, n)
    rise = lambda q: 0.11 * length * q ** 2.1
    swell = lambda q: 0.36 + 0.64 * np.sin(np.pi * q ** 1.28) ** 0.72
    keel = kit.tube(np.stack([np.zeros(n), rise(t), length * t], 1),
                    np.stack([0.5 * width * swell(t), 0.44 * width * swell(t)], 1), 12, ref=(1.0, 0.0, 0.0))

    def standard(u, v):
        q = 0.36 + 0.70 * u                                                         # along the keel and a little past its tip
        qk = np.minimum(q, 1.0)
        s = v - 0.5
        w = 1.10 * width * np.sin(np.pi * np.clip(u, 0.0, 1.0) ** 0.62) ** 0.7 * (0.8 + 0.3 * u)
        ridge = rise(qk) + 0.44 * width * swell(qk) + 0.04 * width + 0.14 * width * u ** 2
        return np.stack([s * w, ridge - 0.52 * np.abs(s) * w - 0.55 * w * s ** 2, length * q], -1)

    return keel, flora.solid(kit.grid(10, 7, standard), 0.05 * width)


def clover_ball(seed, radius=4.4, count=150):
    """A white clover flower head for a close look, centred on the origin: a ball of slim florets, the lowest ones
    older, drooping and blushed, the young ones at the crown short, tight and a little green. Returns the Geo ('col')."""
    rng = np.random.default_rng([101, seed])
    dirs = flora.fib_sphere(count)
    dirs = dirs[dirs[:, 2] > -0.6]
    white, cream, green = lin3("#fffaf0"), lin3("#eaeec6"), lin3("#bcd389")
    old_base, old_tip = lin3("#d6ae9c"), lin3("#f2dccf")
    geos = []
    for d in dirs:
        low = float(smoothstep(0.12, -0.58, d[2]))
        young = float(smoothstep(0.86, 0.995, d[2]))
        dd = unit(d + np.array([0.0, 0.0, -0.9]) * low + rng.normal(size=3) * 0.09)
        length = radius * 0.64 * rng.uniform(0.92, 1.08) * (1.0 - 0.15 * young)
        width = radius * 0.17 * rng.uniform(0.9, 1.1) * (1.0 - 0.10 * young)
        keel, std = _floret(length, width)
        t = keel.attrs["along"][:, None]
        blush = low * rng.uniform(0.5, 1.0)
        base, tip = cream * (1 - 0.5 * young) + green * 0.5 * young, white * (1 - 0.3 * young) + green * 0.3 * young
        col = base * (1 - t) + tip * t
        col = col * (1 - blush) + (old_base * (1 - t) + old_tip * t) * blush
        cup = smoothstep(0.20, 0.04, t)                                             # the little green cup it sits in
        col = col * (1 - cup) + lin3("#a2c06c") * cup
        u = smoothstep(0.0, 0.5, std.attrs["uvw"][:, 0:1])
        scol = (white * (1 - 0.22 * young) + green * 0.22 * young) * u + lin3("#f1ecd6") * (1 - u)
        scol = scol * (1 - 0.8 * blush) + lin3("#f0d8cb") * 0.8 * blush
        side = UP - dd * dd[2]
        if np.linalg.norm(side) < 0.25:
            side = np.array([0.0, -1.0, 0.0]) + dd * dd[1]
        yf = unit(side)
        R = np.stack([np.cross(yf, dd), yf, dd], 1)
        floret = Geo.merge([flora.paint(keel, col), flora.paint(std, scol)])
        geos.append(floret.transformed(kit.frame(d * radius * 0.34, R)))
    geos.append(flora.paint(kit.uv_sphere(radius * 0.5, 28, 16), lin3("#cfdc9a")))
    return Geo.merge(geos)


def _height_on(geo, xy, reach=0.36):
    """The top of a Geo over a point (x, y) of its own space: its highest vertex within `reach`."""
    d = np.hypot(geo.verts[:, 0] - xy[0], geo.verts[:, 1] - xy[1])
    near = geo.verts[d < reach, 2]
    return float(near.max()) if len(near) else float(geo.verts[np.argmin(d), 2])


def _grains(points, rng, size=(0.030, 0.056)):
    """Pollen grains: a small, slightly uneven ball at each point."""
    return Geo.merge([kit.uv_sphere(rng.uniform(*size) * rng.uniform(0.85, 1.15, 3), 8, 5).transformed(kit.frame(p))
                      for p in points])


# ------------------------------------------------------------------------------------------------- the picture


def build(params):
    g = params.get
    coll = bpy.context.scene.collection
    W, H = SIZE
    st, pose, gl = stage(g)
    print("stage:", STATS, flush=True)
    eye = st.eye
    only = str(g("only", ""))                                                       # test aid: only=rafi, hero or garden

    # ---- light: late morning, the sun over the camera's right shoulder, on his face and on the flower in the glass
    # (the clouds stay low, under the words band)
    light.outdoor(g("time", "late_morning"), sun_azimuth=g("sun_azimuth", 146.0), sun_elevation=g("sun_elevation", 40.0),
                  cloud_band=(g("cloud_lo", 2.5), g("cloud_hi", 11.5)), cloud_seed=g("cloud_seed", 2),
                  clouds=g("clouds", 0.45), ground=g("ground", "#6f7a4c"), exposure=g("exposure", None))
    kit.cycles_quality(diffuse=3, glossy=4, transmission=8, transparent=24, clamp_indirect=5.0)
    # Embree's compact structure: about 150 MB less at full size, for 5 changed pixels in 5 million and no more time
    bpy.context.scene.cycles.debug_use_compact_bvh = bool(g("compact", 1))
    cam = st.camera(clip=(5.0, 200000.0))

    # ---- Rafi, and the glass in his left hand turned to face the camera
    model = []
    if only not in ("hero", "garden"):
        face = dict(eye_open=g("eye_open", 1.02), lower_lid=g("lower_lid", 0.12), brow_raise=g("brow_raise", 0.5),
                    brow_inner=g("brow_inner", 0.35), smile=g("smile", 0.36), mouth_open=g("mouth_open", 0.16),
                    pupil=g("pupil", 0.5))
        rafi = child.make_child(coll, "summer", pose, face, lod=g("rafi_lod", 1), rotation=gl["turn"], name="Rafi",
                                lens_to=tuple(eye))
        _plain_yoke("Rafi", g("yoke", 127.5))
        glass, lens_ob = _the_glass(g, coll, gl)
        child.place_in_hand(rafi, "L", glass)
        bpy.context.view_layer.update()
        lens_at = np.array(lens_ob.matrix_world.translation)
        head_at = apply(np.array(rafi.matrix_world), child.rig_of(rafi).F["head"][:3, 3])
        # the shaded side of his face takes the lawn's warm light from the camera's left: a broad low lamp that only
        # he and what he holds are lit by, since their own shaders draw it. His eyeballs lie under their clear domes,
        # and the nap of his tee sends back a little more of a low light than a matt cloth would
        fill_at = head_at + np.array([g("fill_x", -260.0), g("fill_y", -420.0), g("fill_z", -90.0)])
        fill, fill_eyes = (_lamp_group(name, fill_at, head_at, 520.0, g("fill", 0.76), (1.0, 0.94, 0.84), under=under)
                           for name, under in (("h01.fill", 0.0), ("h01.fill.eyes", 1.5)))      # past dome and glints
        _lit_by([o for o in rafi.children_recursive if o.type in {"MESH", "CURVES"}], fill,
                {"Rafi.eye": (fill_eyes, g("fill_eyes", 1.0)), "Rafi.tee": (fill, g("fill_tee", 1.05))})
        if g("fill_seen", 1.07) > 0.0:
            _lamp_seen("h01.fill.seen", fill_at, head_at, 520.0, g("fill_seen", 1.07), (1.0, 0.94, 0.84), coll)
        # his eyes mirror nothing (a brown eye full of lawn and sky goes green and milky): the dome over each only
        # bends, the film of tear is left out, and the glints are painted on, as Clover's are: one over the pupil's
        # upper edge on the side toward us, where the lids leave both eyes open, and a small one low on the other side
        dome = _mat_lens("h01.cornea", 1.376, 0.0)
        for s in ("L", "R"):
            bpy.data.objects[f"Rafi.tear.{s}"].hide_render = True
            bpy.data.objects[f"Rafi.cornea.{s}"].data.materials[0] = dome
        see, east = unit(eye - head_at), np.array([1.0, 0.0, 0.0])
        _glints(child.eye_objects(rafi), lambda out: (_off_axis(out, 0.9 * UP + 0.6 * see, g("glint_off", 12.0)),
                                                      _off_axis(out, -0.8 * UP - 0.5 * east, 15.0)),
                g("rafi_glint_size", 3.7), 0.16, _mat_glint(g("glint", 3.0)))
        _key.update({"Rafi's face": _proxy("key.head", gl["head"]),
                     "Rafi's hand on the glass": _proxy("key.hand.L", gl["hands"]["L"]),
                     "Rafi's hand on his knee": _proxy("key.hand.R", gl["hands"]["R"]),
                     "the lens": [lens_ob, bpy.data.objects[f"{glass.name}.rim"]]})
    elif only == "hero":                                                            # test aid: the glass without the boy
        glass, lens_ob = _the_glass(g, coll, gl, gl["grip"])
        bpy.context.view_layer.update()
        lens_at = np.array(lens_ob.matrix_world.translation)
    else:
        lens_at = np.array(STATS["lens_world"])
    away = unit(lens_at - eye)

    _mem(g, "Rafi")

    # ---- behind the glass: the clover head and Clover, a model larger than life that only the glass shows
    if only not in ("rafi", "garden"):
        focal = g("focal", 100.0) * gl["scale"]
        sc = g("hero_scale", 5.8)
        radius = g("ball_radius", 4.4)
        ball = clover_ball(1, radius)
        ball_top = float(ball.verts[:, 2].max())
        # the point of the model on the lens's axis: a little above the top of the flower, so she fills the glass
        on_axis = lens_at + away * g("behind", 0.66) * focal
        top = on_axis - UP * sc * g("view_above", 1.0) + np.array([g("hero_dx", -5.0), 0.0, 0.0])
        centre = top - UP * sc * ball_top
        hero = kit.empty("hero", coll, matrix=kit.frame(centre, np.eye(3) * sc))
        petal, leafy = flora.shared_material("petal"), flora.shared_material("leafy")
        parts = [ball.to_object("hero.flower", coll, hero, petal)]
        # Clover: side on, turned a little to the camera, her left side (the curled antenna) nearest
        rt = np.array([1.0, 0.0, 0.0])
        fw = unit(np.array([away[0], away[1], 0.0]))
        turn = math.radians(g("clover_turn", 42.0))
        facing = -rt * math.cos(turn) - fw * math.sin(turn)
        S = bee.surface_basis((0.0, 0.0, 1.0), 0.0, facing)                         # her left, her back, up
        sink = g("sink", 0.05)

        def foot(which, side):
            sx = 1.0 if side == "L" else -1.0
            x, y = sx * FEET[which][0], FEET[which][1]
            p = S[:, 0] * x + S[:, 1] * y
            return ("foot", x, y, _height_on(ball, p[:2]) - ball_top + sink - 0.02)

        sip_at = S[:, 1] * -g("sip_ahead", 2.25) + S[:, 0] * g("sip_left", 0.25)      # the floret she is drinking from
        sip_at = top + sc * (sip_at + UP * (_height_on(ball, sip_at[:2]) - ball_top - 0.10))
        # her left antenna is lifted up and forward, across the camera's line of sight and a little toward the camera:
        # the loop at its tip is seen flat on, against the leaves, clear of her wing
        head_c = top + sc * (-1.38 * S[:, 1] + 1.74 * UP)
        curl_at = head_c + sc * (UP * g("curl_up", 1.25) + rt * g("curl_right", -1.05) + fw * g("curl_back", -0.35))
        bee_pose = dict(preset="sip", pitch=g("clover_pitch", -3.0), head_turn=g("clover_head_turn", 16.0),
                        head_nod=g("clover_head_nod", 8.0), head_tilt=g("clover_head_tilt", -4.0),
                        wing_raise=g("wing_raise", 34.0), wing_sweep=g("wing_sweep", 48.0), wing_twist=-8.0, wing_droop=3.0,
                        wings={"hind": (20.0, 66.0, -4.0)}, abdomen_curl=g("abdomen_curl", -6.0), clearance=False,
                        antenna_fwd=g("antenna_fwd", 10.0), antenna_perk=g("antenna_perk", 12.0),
                        tongue_target=tuple(sip_at), antenna_target={"L": tuple(curl_at)},
                        legs={f"{w}.{s}": foot(w, s) for w in ("front", "mid", "hind") for s in ("L", "R")})
        bee_face = dict(eye_open=g("clover_eye_open", 0.97), eye_size=g("clover_eye_size", 1.1),
                        smile=g("clover_smile", 0.6), mouth_open=g("clover_mouth", 0.0), mouth_width=0.8,
                        brow_tilt=g("clover_brow", 2.0), lower_lid=g("clover_lower_lid", 0.22), blush=1.2)
        # (her fuzz and skin a little coarser than a hero's: she is 300 px long here, not 900)
        clover = bee.make_bee(coll, "clover", bee_pose, bee_face, pollen=g("pollen", 0.55), pellets=g("pellets", 0.6),
                              seed=7, lod=0, location=tuple(top - UP * sc * sink), normal=(0.0, 0.0, 1.0),
                              heading=tuple(facing), scale=sc, name="Clover", fuzz_density=g("fuzz_density", 2800.0),
                              fuzz_width=g("fuzz_width", 1.55), cell=g("skin_cell", 0.03),
                              design={"curl_radius": g("curl_radius", 0.40)})
        # a little of her yellow dust on the florets she has walked over
        rng = np.random.default_rng([101, 9])
        r_out = np.linalg.norm(ball.verts, axis=1)
        near_top = smoothstep(0.55 * ball_top, 0.97 * ball_top, ball.verts[:, 2]) * (r_out > 0.8 * ball_top)
        pts, nrm, _ = kit.sample_surface(ball, int(g("dust_on_flower", 90)), rng, weight=near_top)
        parts.append(_grains(pts + nrm * 0.03, rng).to_object("hero.pollen", coll, hero,
                                                              bpy.data.materials["Clover.dust"]))
        # clover leaves close behind her, inside the focal length (farther back the lens would turn them over): the
        # green she is seen against. Life size; the lens enlarges them more than it does her
        back = lens_at + away * g("backdrop", 0.79) * focal
        leaves = []
        for i, (dx, dz, deeper, spin, tilt, size) in enumerate((
                (-17.0, 12.0, 0.0, 20.0, 58.0, 1.0), (15.0, 15.0, 2.0, 140.0, 54.0, 1.1), (0.0, 27.0, 3.0, 260.0, 62.0, 1.15),
                (-30.0, -6.0, 1.0, 80.0, 52.0, 1.0), (30.0, -4.0, 2.5, 200.0, 56.0, 1.05), (-9.0, -22.0, 0.5, 320.0, 48.0, 0.95),
                (14.0, -25.0, 1.5, 30.0, 50.0, 1.0), (-32.0, 24.0, 4.0, 170.0, 60.0, 1.2), (33.0, 27.0, 4.5, 290.0, 60.0, 1.2),
                (0.0, 2.0, 5.0, 110.0, 66.0, 1.3), (-20.0, -34.0, 3.0, 250.0, 50.0, 1.1), (24.0, -38.0, 3.5, 60.0, 50.0, 1.1))):
            lf = flora.scaled(flora.clover_leaf(np.random.default_rng([101, 20, i]), stalk=1.0, size=3.3 * size), 2.3)
            middle = lf.verts[lf.verts[:, 2] > lf.verts[:, 2].max() - 1.5].mean(0)
            lf = Geo(lf.verts - middle, lf.quads, lf.tris, dict(lf.attrs))
            R = np.stack([rt, fw, UP], 1) @ rot("x", tilt) @ rot("z", spin)          # the leaf's face tipped toward the camera
            leaves.append(lf.transformed(kit.frame(back + rt * dx + UP * dz + fw * deeper, R)))
        parts.append(Geo.merge(leaves).to_object("hero.leaves", coll, None, leafy))
        parts[-1].visible_shadow = False
        # and behind the leaves the patch itself, out of focus: a shallow bowl of sunlit and shaded greens that shows
        # its own colour whatever the light, so nothing of the far garden comes through the glass upside down
        bowl_at = lens_at + away * g("bowl", 0.86) * focal

        def bowl(u, v):
            rad, ang = 78.0 * u, 2 * np.pi * v
            x, z = rad * np.cos(ang), rad * np.sin(ang)
            return bowl_at + rt * x[..., None] + UP * z[..., None] - away * (0.0026 * rad ** 2)[..., None]

        dome = kit.grid(40, 97, bowl)
        q = (dome.verts - bowl_at) @ np.stack([rt, UP], 1)
        tone = flora.fbm(q[:, 0] / 5.5 + 40.0, q[:, 1] / 5.5 + 40.0, 77, 3)
        gap = smoothstep(0.52, 0.70, flora.fbm(q[:, 0] / 9.0 + 11.0, q[:, 1] / 9.0 + 7.0, 78, 2))
        col = flora.blend(flora.blend("#3f7d27", "#86b94a", smoothstep(0.3, 0.7, tone)), "#1f4a16", gap * 0.75)
        col = col * (0.82 + 0.30 * smoothstep(-40.0, 45.0, q[:, 1]))[:, None] * g("bowl_tone", 1.0)
        m_bowl, Nb = kit.material("h01.bowl")
        Nb.output(Nb.new("ShaderNodeEmission", inputs={"Color": Nb.attr("col", "Color"), "Strength": 1.0}).outputs[0])
        bowl_ob = flora.paint(dome, col).to_object("hero.bowl", coll, None, m_bowl)
        bowl_ob.visible_shadow = bowl_ob.visible_diffuse = bowl_ob.visible_glossy = False
        parts.append(bowl_ob)
        bpy.context.view_layer.update()
        model = [o for o in parts + list(clover.children_recursive) if o.type in {"MESH", "CURVES"}]
        _rescale_materials(list(clover.children_recursive), sc)
        # the white glint in each eye, painted on (she is seen through the glass: "the camera" is the lens)
        model += _glints(bee.eye_objects(clover), lambda out: (0.9 * out - 0.6 * away + 0.7 * UP + 0.35 * rt,
                                                                0.9 * out - 0.6 * away - 0.55 * UP - 0.3 * rt),
                         g("glint_size", 0.17), 0.02, _mat_glint(g("glint", 3.0)))
        _only_through_glass(model)
        _key.update({"Clover": clover})
        # pixels per unit of her own size, as the lens shows her (thin-lens estimate)
        behind, far = g("behind", 0.66), float(np.linalg.norm(lens_at - eye))
        STATS["clover_ppu"] = round(sc * g("lens_px", 452.0) / (2 * gl["lens_radius"]) / (1.0 - behind + behind * focal / far), 1)

    _mem(g, "the model")

    # ---- the garden: the clover patch round him, the bed behind, the tree's foot at the far-left edge
    lean = g("tree_lean", 8.0)
    if only not in ("rafi", "hero"):
        tree_depth, hole_z = g("tree_depth", 1000.0), g("hole_height", 280.0)
        hole_r, trunk_r = g("hole_radius", 13.0), g("trunk_radius", 150.0)
        axis = st.point(g("tree_axis_x", -365.0), 0.0, tree_depth)                    # the trunk's axis at the hole's height
        foot = np.array([axis[0] + hole_z * (0.07 + math.tan(math.radians(lean))), axis[1], 0.0])
        to_cam = unit(np.array([eye[0] - foot[0], eye[1] - foot[1], 0.0]))
        faces = foot + rot("z", g("hole_turn", 52.0)) @ to_cam * 1000.0             # the hole looks to the camera's right
        bed_at = st.on_ground(g("bed_x", 2250.0), g("bed_depth", 1900.0))
        bath_at = st.on_ground(g("bath_x", 2930.0), g("bath_depth", 3300.0))
        layout = dataclasses.replace(
            garden.Layout(), tree=(float(foot[0]), float(foot[1])), tree_faces=(float(faces[0]), float(faces[1])),
            clover_patch=(float(eye[0] + 150.0), float(eye[1] + 1500.0), g("patch_radius", 1500.0)),
            bed=(float(bed_at[0]), float(bed_at[1]), g("bed_half", 1250.0), g("bed_width", 420.0), g("bed_turn", 6.0)),
            birdbath=(float(bath_at[0]), float(bath_at[1])))
        view = garden.View(eye, eye + np.array([0.0, 100.0, 0.0]), lens=st.lens, aspect=W / H, shift_y=st.shift_y)
        # full-detail flowers at exact places (pixel column, distance from the camera): dandelions in the lawn, and at
        # the right edge a pot marigold, a borage and Spanish lavender standing nearer than their bed
        heroes = [dict(kind=kind, at=tuple(st.on_ground(px, d)[:2]), height=h, yaw=yaw, facing=facing, clear=clear)
                  for kind, px, d, h, yaw, facing, clear in HEROES]
        include = [k for k in ("ground", "lawn", "clover", "bed", "flowers", "hedge", "birdbath", "tree")
                   if k not in str(g("without", "")).split("+")]                    # test aid: without=lawn+clover
        # the tree: a tall trunk (its fork above the frame) with a stub of a crown and no sprays, since none of the
        # crown is ever seen; the bark meshed finely enough for its plates to show at this distance
        gd = garden.make_garden(season=g("season", "late_spring"), seed=g("seed", 1), view=view, layout=layout,
                                heroes=heroes, density=g("density", 1.0), near=0.0, include=include,
                                tree=dict(detail=(0.7, 70.0, g("bark_step", 2.5)), trunk_radius=trunk_r,
                                          trunk_height=g("trunk_height", 900.0), height=g("tree_height", 1100.0),
                                          spread=g("tree_spread", 300.0), entrance_height=hole_z,
                                          entrance_radius=hole_r, petal_fall=0.0, canopy=0.0))
        if gd.tree is not None:
            bpy.context.view_layer.update()
            # an old tree leans: tip it a little more, away from the picture, so its trunk leaves the words band
            T = kit.frame(foot) @ kit.frame((0.0, 0.0, 0.0), rot("y", -lean)) @ kit.frame(-foot)
            gd.tree.root.matrix_world = kit.to_matrix(T @ np.array(gd.tree.root.matrix_world))
            bpy.context.view_layer.update()
            E = T @ gd.tree.entrance_matrix
            ring = [apply(E, np.array([hole_r * math.cos(t), hole_r * math.sin(t), 0.0]))
                    for t in np.linspace(0, 2 * math.pi, 9)[:-1]]
            _key["the entrance"] = _proxy("key.entrance", ring)
            STATS["entrance"] = st.pixel(E[:3, 3])[0].round().tolist()
            if g("tree_lift", 0.12) > 0.0:
                light.shade_lift(gd.tree.wood, g("tree_lift", 0.12))                # the bark reads at this distance
    else:
        kit.grid(2, 2, lambda u, v: np.stack([(u - 0.5) * 6e4, (v - 0.5) * 6e4, np.zeros_like(u)], -1)).to_object(
            "ground", material=kit.mat_soft("ground", "#5c7a3a", rough=0.95, spec=0.05))

    _mem(g, "the garden")

    # ---- clover in the foreground along the bottom edge, on longer stalks than the lawn's (their feet out of frame)
    if only not in ("rafi", "hero"):
        rng = np.random.default_rng([101, 30])
        petal, leafy = flora.shared_material("petal"), flora.shared_material("leafy")
        heads, greens = [], []
        for px, py, depth in FRONT_HEADS:
            c = st.point(px, py, depth)
            hd = flora.scaled(flora.clover_head(rng, stalk=c[2] / 1.3, radius=3.6), 1.3)
            hd = hd.transformed(kit.frame((0.0, 0.0, 0.0), rot("z", rng.uniform(0, 360))))
            heads.append(hd.transformed(kit.frame(c - hd.verts[hd.verts[:, 2] > hd.verts[:, 2].max() - 6.0].mean(0))))
            for _ in range(5):                                                      # its leaves, lower, spread about it
                h = c[2] - rng.uniform(8.0, 30.0)
                lf = flora.scaled(flora.clover_leaf(rng, stalk=h / 2.3), 2.3)
                at = np.array([c[0] + rng.uniform(-26.0, 26.0), c[1] + rng.uniform(-30.0, 30.0), 0.0])
                greens.append(lf.transformed(kit.frame(at, rot("z", rng.uniform(0, 360)))))
        Geo.merge(heads).to_object("front.clover", coll, None, petal)
        Geo.merge(greens).to_object("front.leaves", coll, None, leafy)

    _camera_light_only()
    _camera_light_only([m for m in (bpy.data.materials.get("h01.bowl"), bpy.data.materials.get("h01.glint")) if m])

    # ---- focus between him and the enlarged flower; the garden behind goes a little soft
    bpy.context.view_layer.update()
    kit.depth_of_field(cam, float(g("focus", 740.0)), g("lens_radius", 0.85))
    _mem(g, "the build")
    _census(g)


def key_objects():
    return dict(_key)
