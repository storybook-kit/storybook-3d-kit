"""A test shot whose build fails, so `storybook3d repeat` has a run that fails (tests/test_build.py)."""
SIZE = (160, 80)


def build(params):
    raise RuntimeError("this shot fails on purpose")
