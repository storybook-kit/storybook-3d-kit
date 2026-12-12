"""tests/shots/tiny.py with a picture_problems hook, so render and build report a shot's own checks
(tests/test_build.py): the robot should span a third of the canvas's width, and at this size it does not."""
from storybook3d import layout

import tiny

SIZE, SAMPLES, WORDS, SPREAD = tiny.SIZE, tiny.SAMPLES, tiny.WORDS, tiny.SPREAD


def build(params):
    tiny.build(params)


def key_objects():
    return tiny.key_objects()


def picture_problems(W, H):
    x0, _, x1, _ = layout.box(tiny.key_objects()["robot"], canvas=layout.Canvas(W, H))
    return [f"robot: {x1 - x0:.0f} px wide, under a third of the {W} px canvas"] if x1 - x0 < W / 3 else []
