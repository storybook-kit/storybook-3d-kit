"""HONEY-02 · The hive in the apple tree: the hero interior spread of *Clover and the Honey Dance*, 3D edition.

    tools/q .venv/bin/storybook3d render books/honey/honey_02.py --out <file.png>

Early morning inside the old apple tree, as a cut-away. At the far left a sliver of dawn sky, then the bark the
cut-away leaves standing, with the small round entrance in it, its guards, and the first light going in; then the
hollow opens out across both pages into warm, dim amber, hung with upright sheets of wax comb crowded with house
bees, about two thousand of them in view. On the left page Clover hovers near the front, looking to the right with
wide-eyed wonder, the curled tip of her left antenna against pale capped honey. On the right page the Queen stands
on the nearest comb laying an egg, the end of her long abdomen lowered into a cell: twice a worker's length, inside
a loose ring of nine attendants who face her across a strip of clear comb with level heads, reach for her with
their antennae and feed her; round the ring the comb is left clear, and its cells hold eggs, white larvae, capped
brood, pollen in many colours and honey. The top band of both pages is the calm dark cut wood above the hollow: the
words go there.

Staging: one level camera whose eye is at the height of the hollow's ceiling, so that every sheet hangs from the
same line of the picture (a lens shift puts that line just under the words band, and the vanishing point on the
left page), and combs that step back from it:
  the Queen's comb (hive.comb_sheet), nearest, on the right page, with Clover in its plane on the left page: the
  plane of focus. Its free edge is cut at full depth and seen a little from the left, so its thickness shows;
  the middle comb, a third of that scale, behind Clover; then two far combs, each smaller, softer and darker, which
  show beside and below the one in front (hive.hollow; its sheets hang much further apart than real combs do);
  at the far left, in front of the hollow's cut, the bark with the entrance (trunk.bark_sliver).
What hangs in front throws a soft shadow on the combs behind (painted: shading.shadow_share from a lamp beside the
camera, for those combs alone). The crowd is instanced (cutaway.crowd) only where the camera sees it: on full-depth
comb, inside the canvas, not behind a nearer sheet, and not in or near the court; and of the far sheets' wax only
the seen part is kept (hive.thin_sheet). Positions are given in canvas pixels (3200 x 1600) and pixels per unit.

No lamp on this page is linked to particular objects (light linking does not render the same in every process):
each actor is lit apart by where its lamps stand and how wide they open (light.spot, through _spot), and what must
be darker is darkened in its material.

build() resolves the layout once (_layout), then runs the stages in order: _hollow, _bark, _court, _thin (the far
wax, once the court's comb is there to hide some of it), _clover, _crowd, then the light: _shadows (painted on the
combs and their crowd), _hive_light (the hive's glow and the far combs' lamps), _entrance_light (the beam, its motes
and the sun on the bark), _court_light and _clover_light. --set name=value overrides any number read through
`g(...)`; --set <stage>=0 leaves a stage out (STAGES: court=0 hollow=0 clover=0 is the bark alone, for a quick
look; court_light=0 and the other light stages leave out that light alone), and heroes=0 leaves out the bees built
one by one (the Queen, her court, Clover).
"""
import math
from dataclasses import dataclass, field

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import frame, light, shading
from storybook3d.cast import bee, swarm
from storybook3d.sets import cutaway, hive, trunk

SIZE = (3200, 1600)
SAMPLES = 40
ADAPTIVE_THRESHOLD = 0.02
WORDS = "top"
SPREAD = True
STAGES = ("hollow", "bark", "court", "clover", "crowd", "shadows", "hive_light", "entrance_light", "court_light",
          "clover_light")
_key = {}
# what the last build placed (the camera, the crowd counts, where the Queen and Clover stand), as plain numbers and
# tuples: for layout checks without a render. build() clears both.
STATS = {}
SPOT = math.pi / 4                                                   # calibrates this page's spot levels: see _spot


@dataclass
class _Spread:
    """What the stages share: the layout, resolved once from the parameters (_layout), and what each stage built."""
    view: object                 # the level camera (frame.Level)
    top: float                   # the hollow's ceiling: the camera's height
    cut: float                   # the y of the hollow's cut plane
    half: tuple                  # the hollow's half width and half depth
    scales: tuple                # pixels per unit on the three sheets of the hollow
    depths: list                 # their distances from the camera
    ys: list                     # their offsets in the hollow
    cut_depth: float             # the distance from the camera to the cut plane
    q_px: tuple                  # where the Queen stands on the canvas
    q_scale: float               # pixels per unit on her comb
    q_depth: float               # its distance from the camera: the plane of focus
    q_at: object                 # the point under her thorax (moved onto a cell by _court)
    c_size: float                # Clover's scale
    c_at: object                 # her thorax
    heroes: bool                 # build the Queen, her court and Clover
    faces: list = field(default_factory=list)          # the hollow's comb faces (hive.Face), nearest first
    entrance: dict = None        # the entrance in the bark (trunk.bark_sliver)
    unit: float = 1.0            # the bark's detail size
    cf: object = None            # the Queen's comb face
    queen: object = None
    clear: object = None         # where the court keeps the crowd off (swarm.court's clear: world points)
    clover: object = None
    far_bees: list = field(default_factory=list)       # the crowd's instancers on the hollow's combs
    crowd_mats: dict = field(default_factory=dict)
    n_far: int = 0
    n_near: int = 0


def _spot(name, at, to, colour, level, **kw):
    """A spot lamp (light.spot) at the level this page set for it by eye. The levels were set when a spot was taken
    to give on its axis what a disc lamp of a pi-th of its power gives; it gives what one of a quarter gives, so each
    asks for SPOT (pi / 4) of its level and the picture stays as it was set. kw: as light.spot takes them."""
    return light.spot(name, at, to, colour, studio=SPOT * level, **kw)


def _layout(g):
    """The camera and where everything stands, as plain numbers.

    The hollow is cut open along a plane that faces the camera, with three sheets stepping back in it: the middle
    comb at a third of the scale of the Queen's comb, and two far combs behind it, each smaller on the page, which
    show beside and below the one in front. (The steps are much longer than the bee space between real combs: the
    page needs the depth.) The camera's vanishing point is on the left page, so the Queen's comb on the right is
    seen a little from its left and shows its thickness. Clover hovers in the plane of the Queen's comb, so one
    focus holds them both, and is built larger, to be the size on the page she would have nearer the reader."""
    W, H = SIZE
    A, TOP, CUT = g("half_x", 240.0), g("top", 250.0), g("cut", -25.0)
    horizon, cx = g("horizon", 572.0), g("centre_px", 1300.0)
    lens = g("lens", 50.0)
    k = (W / 2) / (18.0 / lens)
    scales = (g("mid_scale", 9.5), g("far_scale", 6.6), g("back_scale", 5.4))
    depths = [k / sc for sc in scales]
    sheet_y = g("sheet_y", 45.0)
    cut_depth = depths[0] - (sheet_y - CUT)
    ys = [sheet_y + d - depths[0] for d in depths]
    B = g("half_y", 1.25 * ys[2])                                    # deep enough to be wide still at the last sheet
    wall_x = -A * math.sqrt(1.0 - (CUT / B) ** 2)                    # the inner end of the cut wall, on the left
    eye = np.array([wall_x + (cx - g("wall_px", 300.0)) / (k / cut_depth), CUT - cut_depth, TOP])
    view = frame.Level(eye, SIZE, lens=lens, horizon=horizon, centre=cx)
    q_px = (g("queen_px", 2630.0), g("queen_py", 990.0))
    q_scale = g("queen_scale", 29.0)
    q_depth = view.depth(q_scale)
    c_size = g("clover_scale", 95.0) / q_scale
    return _Spread(view=view, top=TOP, cut=CUT, half=(A, B), scales=scales, depths=depths, ys=ys, cut_depth=cut_depth,
                   q_px=q_px, q_scale=q_scale, q_depth=q_depth, q_at=view.point(q_px[0], q_px[1], q_depth),
                   c_size=c_size, c_at=view.point(g("clover_px", 1010.0), g("clover_py", 985.0), q_depth),
                   heroes=bool(int(g("heroes", 1))))


def _hollow(view, g, s):
    """The hollow and its three far sheets. The far two are built only as wide as the strip of them the camera sees,
    between the middle comb's free edge and the Queen's comb; how far each hangs is given as a canvas row (its lobed
    lower edge comes up to a fifth short of that: the first and third run off the page). The hollow's own entrance
    is put out of sight at the far end: the entrance of the picture is in the bark (_bark). Behind the Queen's comb
    a cell is twenty pixels and out of focus: no subsurface scattering in the wax, lids and stores (it costs a fifth
    of the render time and shows nothing at this size), and no cell contents on the far faces."""
    x_at = lambda px, y: view.column(px, y - view.eye[1])           # world x that lands on a canvas column at y
    a_left, a_right = g("a_left_px", 575.0), g("a_right_px", 1370.0)
    edges = [(a_left, a_right), (a_right - 60.0, 2330.0), (a_right - 110.0, 2660.0)]
    bottoms = (2000.0, g("far_bottom_px", 1260.0), 2000.0)
    bands = (g("capped_px", 252.0), 190.0, 160.0)                   # pale capped honey under the ceiling, in pixels
    nests = [(-0.6, 0.42, 0.19), (-0.6, 0.36, 0.20), (-0.74, 0.36, 0.11)]
    sheets = []
    for i, (y, sc) in enumerate(zip(s.ys, s.scales)):
        sp, ln = (x_at(edges[i][0], y), x_at(edges[i][1], y)), (bottoms[i] - view.horizon) / sc
        sheets.append(dict(offset=y, span=sp, length=ln, round=5.0, taper=2, seed=101 + i, age=0.74 - 0.04 * i,
                           states=hive.stores_map((sp[0] + sp[1]) / 2, sp[1] - sp[0], ln, 31 + i, bands[i] / sc,
                                                  nests[i])))
    hv = hive.hollow("hive", bpy.context.scene.collection, half=s.half, height=s.top, wall=g("wall", 17.0), cut=s.cut,
                     seed=int(g("seed", 1)), sheets=sheets, entrance_angle=180.0, entrance_height=0.2,
                     entrance_radius=4.0, entrance_turn=0.0, above=g("above", 70.0), square=g("square", 8.0), burls=[],
                     far_from=0, mesh=g("mesh", 3.0), faces=(-1,))
    hive.soften_wood(hive.materials("hive")["wood"])
    for m in hive.materials("hive").values():
        shading.scale_subsurface(m, g("far_sss", 0.0))
    bpy.context.view_layer.update()
    s.faces = [hive.Face(sh, 60 + i, full=0.6) for i, sh in enumerate(hv.sheets)]


def _bark(view, g, s):
    """The far left: the bark the cut-away leaves standing, with the round entrance in it and its guards. The bark
    keeps the size it was drawn at on the canvas."""
    hole_px = (g("hole_px", 226.0), g("hole_py", 846.0))
    s.unit = unit = 6.94 / view.ppu(s.cut_depth)
    _, s.entrance, on_bark = trunk.bark_sliver(
        bpy.context.scene.collection, view, s.cut, s.top, left_px=g("bark_left_px", 86.0),
        right_px=g("bark_right_px", 338.0), hole_px=hole_px, arch_px=(770.0, 566.0), bulge=g("bark_bulge", 26.0) * unit,
        hole=g("hole", 6.8) * unit, lean=(45.0 * unit, 28.0 * unit), cell=g("bark_cell", 1.0) * unit, unit=unit)
    trunk.guards(bpy.context.scene.collection, s.entrance, on_bark,
                 [(hole_px[0] - 82.0, hole_px[1] + 74.0, (0.6, 0.0, 0.8)),
                  (hole_px[0] + 26.0, hole_px[1] - 104.0, (-0.5, 0.0, 0.87))])


def _court(view, g, s):
    """The Queen's comb, near, on the right page: its top meets the ceiling line just above the horizon. Its free
    edge is a cut, not the thin lobe of new wax the kit grows there: the comb keeps its full depth right up to it,
    and since the camera looks at it a little from the left, that side shows how thick it is. Its cells are a little
    shallower than true (4.5 for 5.5 units): seen from the left as they are here, more of their floors shows, with
    the eggs and larvae on them. Old brood comb is dark, and so are its lids: on pale new wax the amber bees of the
    court would not read. The comb and its bees share their lamps, so it is this darkness that sets the bees off.

    The Queen faces the left page, a little up the comb; she stands tall, her long abdomen lies over the comb well
    past her folded wings, and its end curves down into one cell, the nearest to where it would fall. She is larger
    than her daughters (on top of the kind's own 1.13) and longer again (bee.lengthen). She and her court stand on
    the plane of the highest rims (rims differ by a few tenths of a unit between cells)."""
    scene, W = bpy.context.scene.collection, view.W
    q_px, q_scale, q_depth = s.q_px, s.q_scale, s.q_depth
    q_world = s.q_at
    rise = math.radians(g("queen_rise", 10.0))
    q_head = np.array([-math.cos(rise), 0.0, math.sin(rise)])
    q_pose = bee.pose("lay", ground=g("queen_ground", 1.9), pitch=g("queen_pitch", 6.0),
                      abdomen_curl=g("queen_curl", 10.0), head_turn=g("queen_head_turn", -6.0), head_nod=-1.0,
                      antenna_fwd=22.0, wing_sweep=76.0, wings={"hind": (8.0, 86.0, 0.0)})
    q_size, q_long = g("queen_size", 1.2), g("queen_long", 1.2)
    q_bend = (g("tail_from", 0.5), g("tail_bend", 80.0))            # where her abdomen starts to curve down, and how far
    where = bee.placed(kind="queen", pose=q_pose, normal=(0.0, -1.0, 0.0), heading=q_head, scale=q_size)
    tip, sunk = bee.tail_tip(where, q_long, *q_bend)
    top_px = g("court_top_px", 546.0)                               # the top of the wax that joins it to the wood
    cell_depth = g("court_depth", 4.5)
    origin = np.array([q_world[0], q_world[1] + cell_depth + 0.3, view.point(0.0, top_px, q_depth)[2] - 2.5])
    zq = q_world[2] - origin[2]
    left = (g("court_left_px", 2010.0) - q_px[0]) / q_scale         # the free edge, in the sheet's own x
    right = (W + 150.0 - q_px[0]) / q_scale
    drop = (g("court_bottom_px", 1640.0) - top_px) / q_scale + 2.5
    outline = hive.lobe(2.0 * (right - left) + 16.0, drop, 7, power=g("court_round", 3.2), wobble=0.05)
    xc = right + 8.0
    court = hive.comb_sheet("court", scene, shape=lambda x, z: np.ones(np.broadcast(x, z).shape, bool),
                            clip=lambda x, z: outline(x - xc, z) & (z <= 0.0), depth=cell_depth,
                            states=hive.laying_map((sunk[0], zq + sunk[2]), (tip[0] * 0.33, zq), 5), age=0.9, seed=17,
                            tilt=g("court_tilt", 5.0), taper=2, bow=0.0, wobble=0.12, far=False, attach=False,
                            bounds=(left - 1.0, right, -drop * 1.06, 0.0), matrix=kit.frame(origin), prefix="court",
                            faces=(-1,))
    hive.wax_join(court, left + 0.3, right + 6.0, 2.5, 23, scene)
    for eggs in court.contents.get("egg", []):                     # true to size they do not show
        kit.swell(eggs, g("egg_size", 1.5))
    mats = hive.materials("court")
    shading.darken(mats["wax"], (g("court_wax_r", 0.30), g("court_wax_g", 0.21), g("court_wax_b", 0.14)))
    shading.darken(mats["cap"], (g("court_cap_r", 0.60), g("court_cap_g", 0.49), g("court_cap_b", 0.37)))
    for part in ("grub", "honey", "jelly", "nectar", "pollen"):
        shading.darken(mats[part], (g("court_stores", 0.78),) * 3)
    bpy.context.view_layer.update()
    s.cf = cf = hive.Face(court, 70)

    want = np.array([sunk[0], zq + sunk[2]])
    cell = court.nearest(want[0], want[1])
    shift = np.array([court.x[cell] - want[0], court.z[cell] - want[1]])
    s.q_at = cf.flat([shift[0]], [zq + shift[1]])[0]
    if not s.heroes:
        return
    queen = bee.make_bee(scene, "queen", q_pose, dict(eye_open=0.84, smile=0.7, mouth_open=0.35, lower_lid=0.3),
                         location=s.q_at, normal=cf.normal, heading=q_head, name="Queen", scale=q_size,
                         lod=int(g("queen_lod", 0)), cell=g("queen_cell", 0.04), fuzz_density=g("queen_fuzz", 1200.0),
                         fuzz_width=g("queen_fuzz_width", 2.2))
    bee.bend_tail(queen, *q_bend)
    bee.lengthen(queen, q_long)
    bpy.context.view_layer.update()
    # the lamps of this staging shine almost straight into the cells, and would light the end of her abdomen in the
    # cell like the rest of her
    shading.shade_under(bpy.data.objects[f"{queen.name}.body"], s.q_at, cf.normal, g("cell_shade", 0.82), (-0.6, 0.8))
    court = swarm.court(scene, queen, gap=g("court_gap", 4.2), margin=g("court_margin", 2.6),
                        seed=int(g("court_seed", 3)), scale=g("court_size", 0.95), cell=0.055,
                        fuzz_density=g("court_fuzz", 430.0), fuzz_width=3.6)
    s.clear = court.clear
    bee.milky_wings(court.roots, g("court_wing", 0.22), "court.wing")
    bee.milky_wings([queen], g("queen_wing", 0.1), "queen.wing")
    s.queen = queen
    _key["Queen"] = queen
    for i, r in enumerate(court.roots):
        _key[f"attendant {i + 1}"] = r


def _thin(view, g, s):
    """The far wax: only the part of each sheet the camera can see is kept (its viewer's face, not behind a nearer
    sheet or off the canvas), with flat faces in place of sharp edges (the cells are flat-sided anyway, and sharp
    edges make the renderer split every corner)."""
    for i, f in enumerate(s.faces):
        if int(g("thin", 1)):
            hive.thin_sheet(f.sheet, cutaway.seen_cells(view, f, s.faces[:i] + ([s.cf] if s.cf is not None else [])))
        wax = f.sheet.comb.data
        wax.shade_flat()
        if wax.attributes.get("sharp_edge") is not None:
            wax.attributes.remove(wax.attributes["sharp_edge"])


def _clover(view, g, s):
    """Clover, on the left page, hovering in the plane of the Queen's comb, turned three quarters to the right."""
    c_pose = dict(yaw=g("clover_yaw", 54.0), pitch=g("clover_pitch", 13.0), roll=g("clover_roll", -3.0),
                  head_turn=g("clover_head_turn", -14.0), head_nod=-3.0, wing_raise=g("wing_raise", 54.0),
                  wing_sweep=g("wing_sweep", 27.0), wing_twist=-32.0, leg_tuck=0.42, abdomen_curl=9.0)
    s.clover = bee.make_bee(bpy.context.scene.collection, "clover", c_pose, bee.expression("wonder", mouth_open=0.7),
                            location=s.c_at, scale=s.c_size, name="Clover", lod=0, cell=g("clover_cell", 0.03),
                            fuzz_density=g("clover_fuzz", 3000.0), fuzz_width=1.4)
    shading.rescale_materials(kit.with_children(s.clover), s.c_size)
    _key["Clover"] = s.clover


def _crowd(view, g, s):
    """The house bees: one set of crowd sources. Those on the two far combs go without their hint of fuzz (it does
    not show at that size). Nobody stands behind Clover's antennae: the curl must read. Few stand on capped honey,
    and the stores show between the bees. The second comb, seen between the first and the Queen's comb, is out of
    focus and a carpet of bees on it reads as speckle: its bees stand in patches, mostly on the brood, and the cells
    show between them. Round the court the comb is left clear, so the ring reads and the eggs and larvae show."""
    scene = bpy.context.scene.collection
    s.crowd_mats = bee.crowd_materials("housebees")
    variants, weights = swarm.sources(scene, swarm.COMB_POSES, 4, "housebees", s.crowd_mats)
    bare = swarm.without_fuzz(variants)
    area = (-30.0, 500.0, view.W + 30.0, view.H + 40.0)              # nobody above the words band
    thin = {"capped_honey": g("thin_capped", 0.3), "pollen": 0.6, "honey": 0.85}
    quiet = []
    if s.clover is not None:
        bpy.context.view_layer.update()
        a, _ = view.pixel(kit.mesh_points(bpy.data.objects[f"{s.clover.name}.antennae"]))
        lo, hi = a.min(0), a.max(0)
        quiet.append((*(lo + hi) / 2, *(hi - lo) / 2 * 1.25 + g("quiet_px", 46.0)))
    gather = {"capped_honey": g("gather_capped", 0.1), "pollen": 0.5, "honey": 0.7}
    share = g("gather", 0.42)
    near = [s.cf] if s.cf is not None else []
    for i, f in enumerate(s.faces):
        front = s.faces[:i] + near
        apart = i == 1 and share < 1.0
        between = [cutaway.patches(f, share, int(g("gather_seed", 70)), g("gather_size", 13.0),
                                   on=("egg", "larva", "capped_brood"), off=("capped_honey",), pull=g("gather_pull", 0.1),
                                   within=lambda x, z, f=f, front=front: cutaway.visible(view, f, x, z, front))] if apart else []
        obs, n = cutaway.crowd(scene, view, f, variants if i == 0 else bare, weights, 40 + i, g("spacing", 2.25),
                               f"far.{i}", in_front=front, keep_out=between, thin=gather if apart else thin, quiet=quiet,
                               area=area)
        s.far_bees += obs
        s.n_far += n
        STATS[f"sheet {i}"] = n
    if s.cf is not None:
        keep = [s.clear] if s.clear is not None else []
        _, s.n_near = cutaway.crowd(scene, view, s.cf, variants, weights, 50, g("near_spacing", 4.2), "near",
                                    keep_out=keep, thin={"capped_honey": 0.5, "egg": 0.5}, inset=g("near_inset", 4.0),
                                    fill=1.3, area=area)


def _dawn(g):
    """The colour of the light from outside."""
    return g("dawn_r", 1.0), g("dawn_g", 0.82), g("dawn_b", 0.70)


def _shadows(view, g, s):
    """Shadows on the combs of the hollow, painted: as a round lamp beside the camera, a little to its right and above
    it, would throw them, the Queen's comb and Clover darken the combs behind, just to their left and below, with a
    soft edge. (A real lamp there would light the two of them ten times as much as those combs.) After _crowd: the
    crowd on those combs is darkened with them."""
    shadow = g("shadow", 0.42)
    if not s.faces or shadow <= 0.0:
        return
    bpy.context.view_layer.update()
    things = [s.cf] if s.cf is not None else []
    if s.clover is not None:
        things.append(shading.Silhouette(kit.mesh_points(bpy.data.objects[f"{s.clover.name}.body"])))
    for part, mat in sorted(hive.materials("hive").items()):
        if part != "wood":
            shading.shade_by(mat, instancer=part != "wax")
    for part in sorted(s.crowd_mats):
        shading.shade_by(s.crowd_mats[part], instancer=True)
    beside = view.eye + [g("shadow_dx", 10.0), 0.0, g("shadow_dz", 4.0)]
    size, under, reach = g("shadow_size", 2.5), g("under_ceiling", 0.3), g("under_reach", 45.0)

    def darkness(points):
        dark = shadow * shading.shadow_share(points, beside, size, things)
        # the second comb has few bees on its pale capped honey: without the ceiling's shade on that strip it would
        # be paler than the same strip of the comb in front of it, and come forward
        second = np.abs(points[:, 1] - s.ys[1]) < 15.0
        shade = under * second * kit.smoothstep(s.top - reach, s.top, points[:, 2])
        return 1.0 - (1.0 - dark) * (1.0 - shade)

    shading.paint_dark([o for f in s.faces for o in kit.with_children(f.sheet.root)] + s.far_bees, darkness, 1.0)


def _hive_light(view, g, s):
    """Light in the hollow: the dim amber glow of the hive from the upper left (hive.hive_light, with the dawn
    coming in through the entrance as its shaft lamp). The wood above the cut keeps most of that glow off the upper
    half of the combs, so a broad lamp hangs in front of them under the line of the ceiling: behind Clover and the
    Queen's comb and shining away from the camera, so it lights neither of them. Each far comb has a lamp of its own
    as well, hung in the hollow between it and the comb in front of it, lower each time: every comb back is a little
    darker and warmer."""
    target = view.point(g("light_px", 1250.0), g("light_py", 1000.0), s.depths[0] - 6.0)
    hive.hive_light("dawn", target=tuple(target), normal=(0.0, -1.0, 0.0), reach=g("reach", 240.0), entrance=s.entrance,
                    level=g("level", 1.0), side=g("side", -0.35), key=g("key", 0.19), fill=g("fill", 0.2), back=0.0,
                    ambient=g("ambient", 0.045), haze=0.0, spill=g("spill", 1.0), bark=0.0, shaft=g("shaft", 0.6),
                    shaft_color=_dawn(g))
    if not s.faces:
        return
    front_px = g("front_px", 1050.0)
    light.lamp("hollow.front", view.point(front_px, g("front_py", 900.0), g("front_depth", 300.0)),
               view.point(front_px, 1100.0, s.depths[0]), (1.0, 0.80, 0.56), size=g("front_size", 80.0),
               studio=g("front", 0.22), glossy=False)
    for i, (px, py, lamp_level, colour) in enumerate(((1700.0, 950.0, g("far_one", 0.16), (1.0, 0.76, 0.48)),
                                                      (1750.0, 1430.0, g("far_two", 0.09), (1.0, 0.70, 0.40))), 1):
        aim = view.point(px, py, s.depths[i])
        at = aim + [-40.0, -0.7 * (s.ys[i] - s.ys[i - 1]), 0.0]
        # the second comb's lamp hangs a little under the middle of what it lights, so the strip of capped honey
        # under the ceiling gets two thirds of what the brood below it gets
        at[2] = aim[2] - 10.0 if i == 1 else min(aim[2] + 55.0, s.top - 12.0)
        light.lamp(f"far.{i}", at, aim, colour, size=70.0, studio=lamp_level, glossy=False)


def _entrance_light(view, g, s):
    """The dawn at the entrance (after _bark). The kit's own haze is a volume; here the beam is drawn as a glowing
    sheet instead (hive.shaft_beam), with motes of dust in it. It runs from the entrance into the hollow and is gone
    before the first comb. Then the low sun on the bark, from the left and a little above: a pool round the
    entrance, another lower down the trunk, and a little cool sky from in front. Their cones end at the edge of the
    cut-away, so that hardly any of this light goes on into the open hollow."""
    if s.entrance is None:
        return
    scene = bpy.context.scene.collection
    dawn = _dawn(g)
    into = -np.asarray(s.entrance["out"])
    beam = g("beam", min((s.ys[0] - hive.DEPTH - 8.0 - s.entrance["position"][1]) / into[1], 40.0))
    hive.shaft_beam(s.entrance, beam, g("haze", 1.6) * g("level", 1.0) / s.unit, (1.0, 0.80, 0.56), view.eye, scene,
                    name="dawn.beam")                                               # warm in the air
    hive.shaft_motes(s.entrance, beam * 0.8, int(g("motes", 70)), 9, scene, name="dawn.mote")
    mouth, unit = s.entrance["mouth"], s.unit
    _spot("bark.sun", mouth + np.array([-95.0, -60.0, 42.0]) * unit, mouth + np.array([0.0, 0.0, -8.0]) * unit,
          dawn, g("bark_sun", 0.62), cone=22.0, soft=17.0 * unit, blend=0.8)
    low = mouth + np.array([-3.0, 0.0, -62.0]) * unit
    _spot("bark.low", low + np.array([-90.0, -70.0, 20.0]) * unit, low, dawn, g("bark_low", 0.5), cone=24.0,
          soft=17.0 * unit, blend=0.6)
    _spot("bark.sky", mouth + np.array([10.0, -120.0, -20.0]) * unit, mouth + np.array([0.0, 0.0, -30.0]) * unit,
          (0.80, 0.86, 1.0), g("bark_sky", 0.12), cone=34.0, soft=40.0 * unit, blend=0.5, glossy=False)


def _court_light(view, g, s):
    """The Queen's comb (after _court): a warm key from the upper left whose cone holds the comb and no more, a
    narrower pool inside it on the court (the eye goes there), a lamp raking down the face from above that picks out
    every back, a lamp behind that lights the wax from inside, a little fill, a small lamp on the camera's own line
    of sight (it runs straight down the cells and reaches their floors, so the eggs and the curled larvae show), and
    one more, narrower still, on the Queen."""
    if s.cf is None:
        return
    q = np.asarray(s.q_at) + np.array([2.5 * s.q_scale / 29.0, 0.0, 0.0])
    for name, d, lamp_level, colour, cone, soft, blend, gloss in (
            ("court.key", (-44.0, -70.0, 52.0), g("court_key", 0.40), (1.0, 0.87, 0.66), 32.0, 14.0, 0.5, True),
            ("court.ring", (-46.0, -64.0, 46.0), g("court_pool", 0.22), (1.0, 0.88, 0.68), 19.0, 5.0, 0.7, True),
            ("court.fill", (42.0, -70.0, -34.0), g("court_fill", 0.06), (1.0, 0.60, 0.30), 34.0, 30.0, 0.5, False),
            ("court.top", (8.0, -30.0, 72.0), g("court_top", 0.30), (1.0, 0.80, 0.54), 37.0, 12.0, 0.5, True),
            ("court.back", (24.0, 66.0, 30.0), g("court_back", 0.26), (1.0, 0.62, 0.26), 36.0, 20.0, 0.5, True)):
        _spot(name, q + d, q + [0.0, 0.0, -1.0], colour, lamp_level, cone=cone, soft=soft, blend=blend, glossy=gloss)
    _spot("court.cells", q + kit.unit(view.eye - q) * 110.0, q, (1.0, 0.86, 0.66), g("court_cells", 0.10), cone=24.0,
          soft=7.0, blend=0.5, glossy=False)
    if s.queen is not None:
        _spot("queen.key", q + [-34.0, -40.0, 58.0], q, (1.0, 0.92, 0.76), g("queen_key", 0.35), cone=12.0, soft=6.0,
              blend=0.7)


def _clover_light(view, g, s):
    """Clover (after _clover): the hive's glow on her face from the front right, the dawn behind her from the
    entrance, a glint in each eye, and a broad faint fill from below (the only one of the four that reaches the
    Queen's comb, at a twentieth of that comb's own light). The beams of the other three are cut to her: each lights
    everything within `around` units of its axis and nothing past the near edge of the Queen's comb, 34 units to her
    right. That is why the key stands in front of her and not out to her right: the more a beam comes from the side,
    the nearer its edge passes to that comb."""
    if s.clover is None:
        return
    c, c_size = np.asarray(s.c_at), s.c_size
    face = bee.body_point(s.clover, "head", (0.0, 0.0, 0.0))
    around = g("clover_around", 3.7) * c_size
    a, e = math.radians(g("clover_key_side", 35.0)), math.radians(g("clover_key_up", 28.0))
    for name, d, to, reach, lamp_level, colour, soft, within in (
            ("clover.key", (math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)), c, 21.5,
             g("clover_key", 0.45), (1.0, 0.90, 0.74), 2.5, around),
            ("clover.rim", (-22.0, 34.0, 15.0), c, 30.0, g("clover_rim", 1.6), tuple(0.5 + 0.5 * v for v in _dawn(g)),
             2.0, around),
            ("clover.eye", (9.0, -44.0, 13.0), face, 45.4, g("clover_eye", 0.14), (1.0, 0.98, 0.95), 2.5,
             2.0 * c_size)):
        reach, soft = reach * c_size, soft * c_size
        _spot(name, to + kit.unit(d) * reach, to, colour, lamp_level,
              cone=2.0 * math.degrees(math.atan((within + soft) / reach)), soft=soft, blend=0.1)
    light.lamp("clover.fill", c + np.array([-18.0, -30.0, -8.0]) * c_size, c, (1.0, 0.62, 0.32), size=30.0 * c_size,
               studio=g("clover_fill", 0.10), glossy=False)


def build(params):
    _key.clear()
    STATS.clear()
    g = params.get
    on = {stage: bool(int(g(stage, 1))) for stage in STAGES}
    kit.look("Khronos PBR Neutral", exposure=g("exposure", 0.0))
    kit.cycles_quality(diffuse=3, glossy=4, transmission=8, transparent=20, clamp_indirect=4.0)
    bpy.context.scene.cycles.debug_use_compact_bvh = bool(g("compact", 1))   # the renderer's leaner ray structure
    # every strand of fuzz is short and nearly straight: one subdivision is enough, and halves what the fuzz costs
    bpy.context.scene.cycles_curves.subdivisions = int(g("fuzz_subdivisions", 1))

    s = _layout(g)
    view = s.view
    if on["hollow"]:
        _hollow(view, g, s)
    cam = view.camera(clip=(1.0, 5000.0))
    if on["bark"]:
        _bark(view, g, s)
    if on["court"]:
        _court(view, g, s)
    _thin(view, g, s)
    if on["clover"] and s.heroes:
        _clover(view, g, s)
    if on["crowd"]:
        _crowd(view, g, s)
    rounded = lambda p: tuple(round(float(v), 2) for v in p)
    STATS.update(far=s.n_far, near=s.n_near, eye=rounded(view.eye), lens=view.lens, horizon=view.horizon,
                 centre=view.centre, queen_at=rounded(s.q_at), clover_at=rounded(s.c_at))
    print(f"honey_02: {s.n_far} house bees in view on the far sheets, {s.n_near} on the Queen's comb")

    # focus: on the plane of the Queen's comb and Clover; the combs of the hollow soften behind it
    lens_radius = g("lens_radius", 0.12)
    if lens_radius > 0.0:
        kit.depth_of_field(cam, float(s.q_depth), lens_radius)
    for stage, make in (("shadows", _shadows), ("hive_light", _hive_light), ("entrance_light", _entrance_light),
                        ("court_light", _court_light), ("clover_light", _clover_light)):
        if on[stage]:
            make(view, g, s)

    for ob in bpy.data.objects:                                           # nothing here may be light-linked
        if ob.type == "LIGHT":
            assert ob.light_linking.receiver_collection is None and ob.light_linking.blocker_collection is None, ob.name


def key_objects():
    return dict(_key)
