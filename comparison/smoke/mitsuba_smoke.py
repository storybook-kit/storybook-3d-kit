def build(p):
    return {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 8},
        "sensor": {"type": "perspective", "fov": 35, "fov_axis": "x",
                   "to_world": __import__("mitsuba").ScalarTransform4f().look_at(origin=[0, 1.2, 5], target=[0, 0.5, 0], up=[0, 1, 0]),
                   "film": {"type": "hdrfilm", "width": p["width"], "height": p["height"], "rfilter": {"type": "gaussian"}}},
        "sun": {"type": "directional", "direction": [3, -5, -2], "irradiance": {"type": "rgb", "value": [3.0, 2.8, 2.4]}},
        "sky": {"type": "constant", "radiance": {"type": "rgb", "value": [0.45, 0.6, 0.85]}},
        "ball": {"type": "sphere", "center": [0, 0.6, 0], "radius": 0.6,
                 "bsdf": {"type": "principled", "base_color": {"type": "rgb", "value": [0.81, 0.40, 0.025]}, "roughness": 0.45}},
        "ground": {"type": "rectangle", "to_world": __import__("mitsuba").ScalarTransform4f().rotate([1, 0, 0], -90).scale(10),
                   "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.2, 0.4, 0.07]}}},
    }
