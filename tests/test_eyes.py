"""Painted catchlights: where glints() puts them on a built bee's corneas, how directions() places them, and
aimed_glints(), which puts them where the caller aims."""
import math
import unittest

import numpy as np

from storybook3d.cast import bee, eyes


def angle(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return math.degrees(math.acos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1.0, 1.0)))


class Directions(unittest.TestCase):
    def test_big_glint_halfway_between_camera_and_light(self):
        big, small = eyes.directions((0, 0, 0), camera=(0, -10, 0), light=(0, -1, 1))       # light 45 deg above
        self.assertAlmostEqual(angle(big, (0, -1, 0)), 22.5, places=6)
        self.assertAlmostEqual(angle(big, (0, -1, 1)), 22.5, places=6)
        self.assertGreater(big[2], 0.0)                                                     # high, toward the light
        self.assertLess(small[2], 0.0)                                                      # the other side
        self.assertAlmostEqual(angle(small, (0, -1, 0)), 0.8 * 22.5, places=6)

    def test_light_behind_the_face_is_drawn_in(self):
        big, _ = eyes.directions((0, 0, 0), camera=(0, -10, 0), light=(0.1, 1, 0.3), most=45.0)
        self.assertAlmostEqual(angle(big, (0, -1, 0)), 45.0, places=6)

    def test_light_from_the_camera_puts_the_glint_in_the_middle(self):
        big, small = eyes.directions((0, 0, 0), camera=(0, -10, 0), light=(0, -1, 0))
        self.assertAlmostEqual(angle(big, (0, -1, 0)), 0.0, places=6)
        self.assertTrue(np.all(np.isfinite(small)))


class Glints(unittest.TestCase):
    def test_two_glints_per_cornea_where_the_surface_faces_them(self):
        import bpy
        coll = bpy.data.collections.new("glint-test")
        bpy.context.scene.collection.children.link(coll)
        camera, light = np.array([2.0, -14.0, 4.0]), np.array([0.3, -0.5, 1.0])
        try:
            root = bee.make_bee(coll, "worker", "stand", lod=1, location=(0.4, 0.2, 0.0), heading=(0.3, -1.0, 0.0),
                                scale=1.2, name="GlintTest")
            corneas = bee.eye_objects(root)
            made = eyes.glints(corneas, camera, light, size=0.17)
            bpy.context.view_layer.update()                               # the new glints' world matrices
            self.assertEqual([o.name for o in made], [f"{c.name}{s}" for c in corneas for s in (".glint", ".glint.small")])
            for c in corneas:
                centre = np.array(c.matrix_world)[:3, 3]
                big, small = eyes.directions(centre, camera, light)
                for ob, want in ((bpy.data.objects[f"{c.name}.glint"], big),
                                 (bpy.data.objects[f"{c.name}.glint.small"], small)):
                    self.assertIs(ob.parent, c)
                    self.assertFalse(ob.visible_shadow)
                    self.assertEqual(ob.active_material.cycles.emission_sampling, "NONE")
                    at = np.array(ob.matrix_world)[:3, 3] - centre
                    self.assertLess(angle(at, want), 8.0)                 # on the cornea's mesh, so within a facet
            sizes = [max(o.dimensions) for o in made]
            self.assertAlmostEqual(sizes[1] / sizes[0], 0.42, places=2)
        finally:
            for ob in list(coll.all_objects):
                bpy.data.objects.remove(ob)
            bpy.data.collections.remove(coll)


class AimedGlints(unittest.TestCase):
    def test_glints_where_aim_points_named_and_sized(self):
        import bpy
        coll = bpy.data.collections.new("aimed-test")
        bpy.context.scene.collection.children.link(coll)
        up, seen = np.array([0.0, 0.0, 1.0]), []

        def aim(out, at):
            seen.append(at)
            return 3.0 * (out + 0.5 * up), 0.2 * (out - 0.5 * up)                # neither of unit length
        try:
            root = bee.make_bee(coll, "worker", "stand", lod=1, location=(0.4, 0.2, 0.0), heading=(0.3, -1.0, 0.0),
                                name="AimedTest")
            corneas = bee.eye_objects(root)
            white = eyes.material(3.0, name="aimed-test.white")
            made = eyes.aimed_glints(corneas, aim, 0.2, white, name="spark")
            bpy.context.view_layer.update()
            self.assertEqual([o.name for o in made],
                             [f"{c.name}{s}" for c in corneas for s in (".spark", ".spark.small")])
            for c, at in zip(corneas, seen):
                M = np.array(c.matrix_world)
                np.testing.assert_allclose(at, M[:3, 3])
                out = M[:3, 2] / np.linalg.norm(M[:3, 2])
                for ob, want in ((bpy.data.objects[f"{c.name}.spark"], out + 0.5 * up),
                                 (bpy.data.objects[f"{c.name}.spark.small"], out - 0.5 * up)):
                    self.assertIs(ob.parent, c)
                    self.assertIs(ob.active_material, white)
                    self.assertLess(angle(np.array(ob.matrix_world)[:3, 3] - M[:3, 3], want), 8.0)
            sizes = [max(o.dimensions) for o in made]
            self.assertAlmostEqual(sizes[1] / sizes[0], 0.42, places=2)
            self.assertEqual(white.cycles.emission_sampling, "NONE")
        finally:
            for ob in list(coll.all_objects):
                bpy.data.objects.remove(ob)
            bpy.data.collections.remove(coll)
            bpy.data.materials.remove(bpy.data.materials["aimed-test.white"])


class Material(unittest.TestCase):
    def tearDown(self):
        import bpy
        for m in [m for m in bpy.data.materials if m.name.startswith("material-test.")]:
            bpy.data.materials.remove(m)

    def test_a_named_white_is_made_once_and_asked_for_as_it_is(self):
        white = eyes.material(3.0, name="material-test.white")
        self.assertEqual(white.name, "material-test.white")
        self.assertIs(eyes.material(3.0, name="material-test.white"), white)
        self.assertIs(eyes.material(3.0, eyes.WHITE, "material-test.white"), white)
        for strength, color in ((5.0, eyes.WHITE), (3.0, (1.0, 0.0, 0.0))):
            with self.assertRaises(ValueError):
                eyes.material(strength, color, name="material-test.white")
        (em,) = [n for n in white.node_tree.nodes if n.bl_idname == "ShaderNodeEmission"]
        self.assertEqual(em.inputs["Strength"].default_value, 3.0)                  # left as it was

    def test_a_name_already_taken_by_another_kind_of_material_is_refused(self):
        from storybook3d import core
        core.mat_soft("material-test.skin", "#c08060")
        with self.assertRaises(ValueError):
            eyes.material(3.0, name="material-test.skin")


if __name__ == "__main__":
    unittest.main()
