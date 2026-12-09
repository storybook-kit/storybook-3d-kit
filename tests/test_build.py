"""The round trip on a small shot (tests/shots/tiny.py), each step in a fresh process as a reader would run it:
the scene builds to the same deep hash twice, renders with a complete record, and `storybook3d verify` reproduces
the image byte for byte."""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SHOT = "tests/shots/tiny.py"
BIN = Path(sys.executable).parent


def run(*args):
    p = subprocess.run([*args], cwd=ROOT, capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": "random"})
    if p.returncode not in (0, 1):
        raise AssertionError(f"{args} exited {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p


class Build(unittest.TestCase):
    def test_same_build_in_two_processes(self):
        digests = [re.search(r"build sha256 ([0-9a-f]{64})", run(sys.executable, "-m", "storybook3d.scenehash", SHOT,
                                                                    "--set", "seed=3").stdout).group(1)
                   for _ in range(2)]
        self.assertEqual(digests[0], digests[1])

    def test_render_and_verify(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "tiny.png"
            p = run(BIN / "storybook3d", "render", SHOT, "--out", str(out), "--threads", "2")
            self.assertEqual(p.returncode, 0, p.stderr)
            with Image.open(out) as im:
                self.assertEqual(im.size, (160, 80))
            rec = json.loads(out.with_suffix(".json").read_text())
            for key in ("png_sha256", "pixels_sha256", "build_sha256", "source", "settings", "versions", "layout"):
                self.assertIn(key, rec)
            self.assertEqual(rec["source"]["path"], SHOT)
            self.assertNotIn(str(Path.home()), out.with_suffix(".json").read_text())
            self.assertEqual(rec["layout"]["problems"], [])
            p = run(BIN / "storybook3d", "verify", str(out.with_suffix(".json")))
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn("IDENTICAL", p.stdout)
            again = json.loads(out.with_suffix(".json").read_text())["verified"]
            self.assertTrue(again["identical"] and again["same_build"])


class Repeat(unittest.TestCase):
    """`storybook3d repeat` renders a shot in several new processes and says whether the images agree."""

    def test_a_reproducible_shot(self):
        p = run(BIN / "storybook3d", "repeat", SHOT, "--runs", "2", "--scale", "1", "--samples", "2", "--threads", "2")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("IDENTICAL: 2 of 2 runs", p.stdout)

    def test_a_shot_that_differs_between_processes(self):
        with tempfile.TemporaryDirectory() as d:
            p = run(BIN / "storybook3d", "repeat", "tests/shots/unstable.py", "--runs", "2", "--scale", "1",
                    "--samples", "2", "--threads", "2", "--out-dir", d)
            self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
            self.assertIn("DIFFERENT: 2 images from 2 runs", p.stdout)
            self.assertEqual(sorted(f.name for f in Path(d).glob("run*.png")), ["run1.png", "run2.png"])


if __name__ == "__main__":
    unittest.main()
