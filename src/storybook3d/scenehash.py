"""A deep hash of a built Blender scene, so two builds of a shot can be compared before (or without) rendering.

Position-only hashes miss the failure that matters: Blender's mesh operators (bpy.ops.mesh.primitive_*, bmesh
operators) can give the same vertices with a different edge and face-corner order from one process to the next,
which reorders Cycles' acceleration structure and changes a few pixels. This hashes, per object: transform,
parent, visibility, materials and modifiers; for meshes the vertex positions, edges, corner vertices and edges,
polygon starts and sizes, and every attribute (UV maps included); for hair curves the points, offsets and
attributes; lights, cameras and worlds by their settings; every node tree by its nodes, inputs and links; and every
image a node or an image socket uses, by its pixels, size, channels, colour space and (when it is read from a file)
its file path, so a shot that paints pixels into an image builds a different hash for different pixels.

    from storybook3d import scenehash
    digest, parts = scenehash.scene_digest()      # parts: {"object:<name>": sha256, "material:<name>": ...,
                                                  #         "image:<name>": ...}

    python -m storybook3d.scenehash <shot.py> [--set k=v ...] [--parts out.json]
"""
import hashlib
import json
import sys

import bpy
import numpy as np


def _arr(coll, attr, n, dtype, width=1):
    a = np.empty(n * width, dtype)
    if n:
        coll.foreach_get(attr, a)
    return a.tobytes()


def _value(v):
    if hasattr(v, "__len__") and not isinstance(v, str):
        try:
            return [round(float(x), 6) for x in v]
        except (TypeError, ValueError):
            return str(list(v))
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, bpy.types.ID):
        return f"ID:{v.name}"
    return v if isinstance(v, (int, bool, str, type(None))) else str(v)


def _props(block, skip=()):
    out = {}
    for p in block.bl_rna.properties:
        k = p.identifier
        if k in skip or k in ("rna_type", "name_full", "session_uid", "is_evaluated", "original", "users",
                              "is_runtime_data", "tag", "is_missing", "use_fake_user", "library_weak_reference",
                              "preview", "is_editmode", "is_embedded_data", "id_type", "asset_data", "use_nodes"):
            continue
        if p.type in ("POINTER", "COLLECTION"):
            if p.type == "POINTER":
                v = getattr(block, k, None)
                if isinstance(v, bpy.types.ID):
                    out[k] = f"ID:{v.name}"
            continue
        try:
            out[k] = _value(getattr(block, k))
        except Exception:  # some properties are unreadable in background mode
            pass
    return out


def _attributes(h, attrs):
    for a in sorted(attrs, key=lambda a: a.name):
        h.update(f"{a.name}|{a.domain}|{a.data_type}".encode())
        n = len(a.data)
        key, width = {"FLOAT": ("value", 1), "INT": ("value", 1), "BOOLEAN": ("value", 1),
                      "FLOAT_VECTOR": ("vector", 3), "FLOAT_COLOR": ("color", 4), "BYTE_COLOR": ("color", 4),
                      "FLOAT2": ("vector", 2), "INT8": ("value", 1), "INT32_2D": ("value", 2),
                      "QUATERNION": ("value", 4), "FLOAT4X4": ("value", 16)}.get(a.data_type, (None, 0))
        if key is None:
            continue
        dtype = np.int32 if a.data_type in ("INT", "INT8", "INT32_2D") else (bool if a.data_type == "BOOLEAN" else np.float32)
        h.update(_arr(a.data, key, n, dtype, width))


def _mesh(h, me):
    h.update(_arr(me.vertices, "co", len(me.vertices), np.float32, 3))
    h.update(_arr(me.edges, "vertices", len(me.edges), np.int32, 2))
    h.update(_arr(me.loops, "vertex_index", len(me.loops), np.int32))
    h.update(_arr(me.loops, "edge_index", len(me.loops), np.int32))
    h.update(_arr(me.polygons, "loop_start", len(me.polygons), np.int32))
    h.update(_arr(me.polygons, "loop_total", len(me.polygons), np.int32))
    h.update(_arr(me.polygons, "material_index", len(me.polygons), np.int32))
    _attributes(h, me.attributes)
    h.update(json.dumps([m.name if m else None for m in me.materials]).encode())


def _curves(h, cv):
    h.update(_arr(cv.points, "position", len(cv.points), np.float32, 3))
    h.update(_arr(cv.curves, "first_point_index", len(cv.curves), np.int32))
    _attributes(h, cv.attributes)
    h.update(json.dumps([m.name if m else None for m in cv.materials]).encode())


def _image(h, im):
    """An image as the renderer reads it: size, channels, float or bytes, alpha mode, colour space, the file path for
    an image read from a file, and every pixel (as float32, whatever the image stores)."""
    path = im.filepath if im.source == "FILE" else ""
    h.update(json.dumps([list(im.size), im.channels, im.is_float, im.alpha_mode, im.colorspace_settings.name,
                         im.source, path]).encode())
    px = np.empty(len(im.pixels), np.float32)                     # empty for a file that is missing
    if len(px):
        im.pixels.foreach_get(px)
    h.update(px.tobytes())


def _tree(h, nt, images):
    """Hash a node tree into h, and add every image its nodes and image sockets use to `images` ({name: image}), so
    scene_digest hashes each one once, by content."""
    for n in sorted(nt.nodes, key=lambda n: n.name):
        h.update(f"{n.name}|{n.bl_idname}".encode())
        h.update(json.dumps(_props(n, skip=("location", "location_absolute", "width", "height", "dimensions",
                                             "select", "show_options", "show_preview", "hide", "label",
                                             "color", "use_custom_color", "show_texture")), sort_keys=True,
                            default=str).encode())
        for s in list(n.inputs) + list(n.outputs):
            if hasattr(s, "default_value"):
                h.update(f"{s.identifier}={_value(s.default_value)}".encode())
                if isinstance(s.default_value, bpy.types.Image):
                    images[s.default_value.name] = s.default_value
        if getattr(n, "node_tree", None) is not None:
            h.update(f"group:{n.node_tree.name}".encode())
        if getattr(n, "image", None) is not None:
            h.update(f"image:{n.image.name}".encode())
            images[n.image.name] = n.image
    links = sorted(f"{l.from_node.name}.{l.from_socket.identifier}>{l.to_node.name}.{l.to_socket.identifier}"
                   for l in nt.links)
    h.update("\n".join(links).encode())


def scene_digest(scene=None):
    """(sha256 of the whole build, {part: sha256}) for the scene's objects, materials, node groups, world, the images
    their nodes use, and collections. A caller can print the parts to see what each datablock contributes."""
    scene = scene or bpy.context.scene
    parts, images = {}, {}

    def part(key, fn):
        h = hashlib.sha256()
        fn(h)
        parts[key] = h.hexdigest()

    for ob in sorted(scene.objects, key=lambda o: o.name):
        def f(h, ob=ob):
            h.update(f"{ob.type}|{ob.parent.name if ob.parent else ''}|{ob.data.name if ob.data else ''}".encode())
            h.update(np.array(ob.matrix_world, np.float32).tobytes())
            h.update(json.dumps([ob.hide_render, ob.visible_camera, ob.visible_shadow, ob.visible_diffuse,
                                 ob.visible_glossy, ob.visible_transmission, ob.is_holdout, ob.is_shadow_catcher,
                                 ob.instance_type, ob.instance_collection.name if ob.instance_collection else None,
                                 [s.material.name if s.material else None for s in ob.material_slots],
                                 [(m.name, m.type, getattr(getattr(m, "node_group", None), "name", None))
                                  for m in ob.modifiers]]).encode())
            ll = getattr(ob, "light_linking", None)
            if ll is not None:
                h.update(f"{getattr(ll.receiver_collection, 'name', None)}|{getattr(ll.blocker_collection, 'name', None)}".encode())
            if ob.type == "MESH":
                _mesh(h, ob.data)
            elif ob.type == "CURVES":
                _curves(h, ob.data)
            elif ob.type in ("LIGHT", "CAMERA"):
                h.update(json.dumps(_props(ob.data), sort_keys=True, default=str).encode())
                if ob.type == "CAMERA":
                    h.update(json.dumps(_props(ob.data.dof), sort_keys=True, default=str).encode())
        part(f"object:{ob.name}", f)
    for m in sorted(bpy.data.materials, key=lambda m: m.name):
        part(f"material:{m.name}", lambda h, m=m: _tree(h, m.node_tree, images) if m.node_tree else None)
    for g in sorted(bpy.data.node_groups, key=lambda g: g.name):
        part(f"nodegroup:{g.name}", lambda h, g=g: _tree(h, g, images))
    if scene.world is not None and scene.world.node_tree is not None:
        part(f"world:{scene.world.name}", lambda h: _tree(h, scene.world.node_tree, images))
    for name in sorted(images):                                     # after every tree, so all their images are known
        part(f"image:{name}", lambda h, im=images[name]: _image(h, im))
    for c in sorted(bpy.data.collections, key=lambda c: c.name):
        part(f"collection:{c.name}", lambda h, c=c: h.update(
            json.dumps(sorted(o.name for o in c.objects) + ["/"] + sorted(k.name for k in c.children)).encode()))
    top = hashlib.sha256()
    for k in sorted(parts):
        top.update(f"{k}={parts[k]}\n".encode())
    return top.hexdigest(), parts


def main(argv=None):
    import argparse

    from .cli import _value as cli_value, load_shot

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("shot")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--parts", help="write every part's hash here as JSON, to diff two builds")
    a = ap.parse_args(argv)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mod = load_shot(a.shot)
    W, H = getattr(mod, "SIZE", (3200, 1600))
    W, H = a.width or W, a.height or H
    bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y = W, H
    params = {k: cli_value(v) for k, v in (s.split("=", 1) for s in a.set)}
    params.update(width=W, height=H, samples=getattr(mod, "SAMPLES", 64))
    mod.build(params)
    digest, parts = scene_digest()
    if a.parts:
        with open(a.parts, "w") as f:
            json.dump(parts, f, indent=1, sort_keys=True)
    print(f"build sha256 {digest}  ({len(parts)} parts)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
