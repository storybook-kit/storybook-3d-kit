import bpy, math

def build(params):
    s = bpy.context.scene
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.6, location=(0, 0, 0.6), segments=64, ring_count=32)
    ball = bpy.context.object
    bpy.ops.object.shade_smooth()
    m = bpy.data.materials.new("amber"); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.81, 0.40, 0.025, 1); b.inputs["Roughness"].default_value = 0.45
    b.inputs["Subsurface Weight"].default_value = 0.6; b.inputs["Subsurface Radius"].default_value = (0.3, 0.12, 0.06)
    ball.data.materials.append(m)
    bpy.ops.mesh.primitive_plane_add(size=20)
    g = bpy.data.materials.new("grass"); g.use_nodes = True
    g.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.2, 0.4, 0.07, 1)
    bpy.context.object.data.materials.append(g)
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(50), 0, math.radians(-40)))
    bpy.context.object.data.energy = 4; bpy.context.object.data.angle = math.radians(6)
    w = bpy.data.worlds.new("sky"); w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.45, 0.65, 0.95, 1)
    s.world = w
    bpy.ops.object.camera_add(location=(0, -5, 1.4), rotation=(math.radians(82), 0, 0))
    s.camera = bpy.context.object
