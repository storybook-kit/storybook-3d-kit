"""tests/shots/tiny.py with its key lamp linked to the bee, so `storybook3d build` names it (tests/test_build.py)."""
import bpy

from storybook3d import core as kit

import tiny

SIZE, SAMPLES, WORDS, SPREAD = tiny.SIZE, tiny.SAMPLES, tiny.WORDS, tiny.SPREAD


def build(params):
    tiny.build(params)
    bee = tiny.key_objects()["bee"]
    bpy.data.objects["key"].light_linking.receiver_collection = kit.receivers_collection("bee.only", [bee])


def key_objects():
    return tiny.key_objects()
