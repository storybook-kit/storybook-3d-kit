"""The kit's example robot: every pose and expression builds, its parts have the names the docstring gives, it
stands on its ground point, and the same arguments build the same scene."""
import unittest

import bpy
import numpy as np

from storybook3d import core as kit
from storybook3d import scenehash
from storybook3d.example import robot

PARTS = ("body", "head", "eye.L", "eye.R", "cornea.L", "cornea.R", "mouth", "antenna", "bulb", "arm.L", "arm.R",
         "leg.L", "leg.R", "rivets", "key")


def fresh():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene.collection


def points(root):
    bpy.context.view_layer.update()
    return np.concatenate([kit.mesh_points(ob) for ob in kit.with_children(root)[1:]])


class Robot(unittest.TestCase):
    def test_every_pose_and_expression_builds_with_its_parts(self):
        for pose in robot.POSES:
            for expression in robot.EXPRESSIONS:
                for phase in (range(4) if pose == "walk" else (0,)):
                    root = robot.make_robot(fresh(), pose, expression, phase=phase, name="R")
                    names = sorted(ob.name for ob in kit.with_children(root)[1:])
                    self.assertEqual(names, sorted(f"R.{p}" for p in PARTS), (pose, expression, phase))

    def test_stands_on_its_ground_point_at_its_height(self):
        p = points(robot.make_robot(fresh(), location=(5.0, -3.0, 2.0)))
        self.assertAlmostEqual(float(p[:, 2].min()), 2.0, places=4)
        self.assertAlmostEqual(float(p[:, 2].max()), 2.0 + robot.HEIGHT, places=2)
        self.assertAlmostEqual(float(points(robot.make_robot(fresh(), scale=0.5))[:, 2].max()), robot.HEIGHT / 2, places=2)

    def test_faces_minus_y_and_turns_with_heading(self):
        eye = lambda root: kit.mesh_points(bpy.data.objects[f"{root.name}.eye.L"]).mean(0)
        a = robot.make_robot(fresh(), name="A")
        bpy.context.view_layer.update()
        self.assertLess(eye(a)[1], -1.5)
        b = robot.make_robot(fresh(), heading=90.0, name="B")
        bpy.context.view_layer.update()
        self.assertGreater(eye(b)[0], 1.5)

    def test_the_wave_raises_the_right_arm_above_the_shoulders(self):
        p = kit.mesh_points
        robot.make_robot(fresh(), "wave", name="W")
        bpy.context.view_layer.update()
        top = p(bpy.data.objects["W.body"])[:, 2].max()
        self.assertGreater(p(bpy.data.objects["W.arm.R"])[:, 2].max(), top + 2.0)
        self.assertLess(p(bpy.data.objects["W.arm.L"])[:, 2].max(), top)

    def test_the_same_arguments_build_the_same_scene_and_the_seed_changes_the_tin(self):
        def built(seed):
            robot.make_robot(fresh(), "walk", "happy", phase=1, seed=seed)
            return scenehash.scene_digest()[0]
        self.assertEqual(built(3), built(3))
        self.assertNotEqual(built(3), built(4))

    def test_unknown_names_are_refused(self):
        with self.assertRaisesRegex(ValueError, "^make_robot: unknown pose 'dance'"):
            robot.make_robot(fresh(), pose="dance")
        with self.assertRaisesRegex(ValueError, "^make_robot: unknown expression 'cross'"):
            robot.make_robot(fresh(), expression="cross")


if __name__ == "__main__":
    unittest.main()
