"""tools/deliver.py refuses a page whose record links lamps, or does not say whether it does, or hid objects from the
render; it delivers a record from before the command and hidden objects were recorded; and a scene script's header
gives the command the record names."""
import hashlib
import importlib.util
import io
import json
import platform
import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("deliver", ROOT / "tools" / "deliver.py")
deliver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deliver)


def page(d, **record):
    """A verified, committed 3200 x 1600 page in folder d, with `record` laid over its record."""
    buf = io.BytesIO()
    Image.new("RGB", (3200, 1600), (200, 180, 140)).save(buf, "PNG")
    png = d / "page.png"
    png.write_bytes(buf.getvalue())
    rec = {"image": "page.png", "png_sha256": hashlib.sha256(buf.getvalue()).hexdigest(), "size": [3200, 1600],
           "verified": {"identical": True}, "source": {"dirty": False}, "linked": []}
    rec.update(record)
    rec = {k: v for k, v in rec.items() if v is not None}
    path = d / "page.json"
    path.write_text(json.dumps(rec))
    return path


class LinkedLamps(unittest.TestCase):
    def refusal(self, **record):
        with tempfile.TemporaryDirectory() as d:
            problems = []
            out = deliver.deliver("HONEY-01", page(Path(d), **record), Path(d), ROOT, problems)
            self.assertIsNone(out)
            return " ".join(problems)

    def test_a_page_that_links_lamps_is_refused(self):
        said = self.refusal(linked=["eye light: lights only 'Clover.eyes'"])
        self.assertIn("links lamps", said)
        self.assertIn("Clover.eyes", said)

    def test_a_record_that_does_not_say_is_refused(self):
        self.assertIn("render it again", self.refusal(linked=None))


WHOLE = {"pixels_sha256": "0" * 64, "settings": {}, "versions": {}}     # the rest of a record deliver copies


class Hidden(unittest.TestCase):
    def test_a_page_that_hid_objects_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            problems = []
            self.assertIsNone(deliver.deliver("HONEY-01", page(Path(d), hidden=["Clover", "Clover.body"]), Path(d),
                                              ROOT, problems))
            self.assertIn("hid Clover, Clover.body", " ".join(problems))

    def test_a_record_from_before_hiding_and_cli_is_delivered(self):
        with tempfile.TemporaryDirectory() as d:
            art = Path(d) / "art"
            art.mkdir()
            problems = []
            name = deliver.deliver("HONEY-01", page(Path(d), **WHOLE), art, Path(d),
                                   problems)
            self.assertEqual((name, problems), ("HONEY-01_v1.webp", []))
            self.assertEqual(json.loads((art / "HONEY-01_v1.json").read_text())["cli"], "storybook3d")

    def test_the_delivered_record_keeps_the_command(self):
        with tempfile.TemporaryDirectory() as d:
            art = Path(d) / "art"
            art.mkdir()
            rec = page(Path(d), **WHOLE, cli="film3d", hidden=[])
            self.assertEqual(deliver.deliver("HONEY-01", rec, art, Path(d), []), "HONEY-01_v1.webp")
            self.assertEqual(json.loads((art / "HONEY-01_v1.json").read_text())["cli"], "film3d")


class SceneScript(unittest.TestCase):
    """The header of a page's scene script renders with the command its record names."""

    SHOT = "tests/shots/tiny.py"

    def header(self, commands=("film3d", "storybook3d"), problems=None, **record):
        files = [self.SHOT, "src/storybook3d/__init__.py"]
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        shown = subprocess.run(["git", "show", f"{commit}:{self.SHOT}"], cwd=ROOT, capture_output=True).stdout
        if shown != (ROOT / self.SHOT).read_bytes():
            self.skipTest(f"{self.SHOT} differs from the commit")
        pins = {"bpy": "5.3.0", "numpy": "2.5.5", "Pillow": "13.0.0"}
        python = platform.python_version()
        release = {"kit": "storybook-3d", "version": "0.1.0", "commit": commit, "python": python,
                   "platform": "darwin-arm64", "pins": pins, "wheel": "https://example.org/kit.whl",
                   "wheel_sha256": "0" * 64, "requirements": "https://example.org/req.txt",
                   "requirements_sha256": "1" * 64, "commands": ["film3d", "storybook3d"],
                   "modules": {"storybook3d/__init__.py": hashlib.sha256((ROOT / files[1]).read_bytes()).hexdigest()}}
        rec = {"source": {"path": self.SHOT, "files": files,
                          "source_sha256": deliver.sources_sha256(files, ROOT), "shot_params": {}},
               "settings": {"width": 160, "height": 80, "samples": 4, "adaptive_threshold": 0.01, "scale": 1.0,
                            "crop": None, "threads": 8, "seed": 0, "denoiser": "OpenImageDenoise CPU"},
               "versions": {"bpy": "5.3.0", "numpy": "2.5.5", "pillow": "13.0.0", "python": python},
               "master": {"size": [160, 80], "png_sha256": "2" * 64},
               "encoder": {"libwebp": "1.6.0", "quality": 92, "method": 6}, **record}
        release["commands"] = list(commands)
        found = [] if problems is None else problems
        text = deliver.script_for("HONEY-01_v1", rec, release, "Clover", "3d", found)
        if problems is None:
            self.assertEqual(found, [])
        return text

    def test_the_record_names_the_command(self):
        self.assertIn("#   .venv/bin/film3d render HONEY-01_v1.py --out HONEY-01_v1.png --threads 8 --seed 0\n",
                      self.header(cli="film3d"))

    def test_a_record_from_before_renders_with_storybook3d(self):
        self.assertIn("#   .venv/bin/storybook3d render HONEY-01_v1.py --out HONEY-01_v1.png", self.header())

    def test_a_command_the_release_does_not_install_is_refused(self):
        problems = []
        self.assertIsNone(self.header(commands=("storybook3d",), problems=problems, cli="film3d"))
        self.assertEqual(len(problems), 1)
        self.assertIn("rendered by film3d, which the release does not install", problems[0])

    def test_an_edition_names_one_command(self):
        problems = []
        self.assertEqual(deliver.edition_command([{"cli": "film3d"}, {"cli": "film3d"}], problems), "film3d")
        self.assertEqual(deliver.edition_command([{}, {"cli": "storybook3d"}], problems), "storybook3d")
        self.assertEqual(problems, [])
        self.assertIsNone(deliver.edition_command([{"cli": "film3d"}, {}], problems))
        self.assertEqual(problems, ["picks.json: the picks were rendered by film3d and storybook3d; an edition's "
                                    "toolchain.json gives one command"])

    def test_toolchain_gives_the_command(self):
        release = {k: "x" for k in ("kit", "version", "commit", "python", "platform", "wheel", "wheel_sha256",
                                    "requirements", "requirements_sha256", "pins")}
        self.assertEqual(deliver.toolchain(release, "film3d")["command"], "film3d")


if __name__ == "__main__":
    unittest.main()
