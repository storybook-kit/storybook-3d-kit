"""tests/shots/tiny.py with its key lamp linked to the robot, so `storybook3d build` names it (tests/test_build.py)."""
import bpy

from storybook3d import core as kit

import tiny

SIZE, SAMPLES, WORDS, SPREAD = tiny.SIZE, tiny.SAMPLES, tiny.WORDS, tiny.SPREAD


def build(params):
    tiny.build(params)
    robot = tiny.key_objects()["robot"]
    bpy.data.objects["key"].light_linking.receiver_collection = kit.receivers_collection("robot.only", [robot])


def key_objects():
    return tiny.key_objects()
