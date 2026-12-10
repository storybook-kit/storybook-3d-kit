"""The round trip on a small shot (tests/shots/tiny.py), each step in a fresh process as a reader would run it:
the scene builds to the same deep hash twice, renders with a complete record, and `storybook3d verify` reproduces
the image byte for byte."""
import argparse
import contextlib
import hashlib
import inspect
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from storybook3d import cli

ROOT = Path(__file__).resolve().parent.parent
SHOT = "tests/shots/tiny.py"
BIN = Path(sys.executable).parent


def run(*args):
    p = subprocess.run([*args], cwd=ROOT, capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": "random"})
    if p.returncode not in (0, 1):
        raise AssertionError(f"{args} exited {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p


def call(code):
    """Run `code` in a new process with storybook3d.cli imported as `cli`, as a command built on it would, and return
    what it printed last as JSON (Blender prints its log to stdout before that)."""
    p = subprocess.run([sys.executable, "-c", f"import json\nfrom storybook3d import cli\n{code}"], cwd=ROOT,
                       capture_output=True, text=True)
    if p.returncode:
        raise AssertionError(f"exited {p.returncode}\n{p.stdout}\n{p.stderr}")
    return json.loads(p.stdout.strip().splitlines()[-1])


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
            self.assertEqual(rec["layout"]["picture_problems"], [])
            self.assertEqual(rec["cli"], "storybook3d")
            s = rec["settings"]                                     # as the shot left them (kit.look)
            self.assertEqual((s["view_transform"], s["look"], s["exposure"]), ("Khronos PBR Neutral", "None", 0.0))
            p = run(BIN / "storybook3d", "verify", str(out.with_suffix(".json")))
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn("IDENTICAL", p.stdout)
            again = json.loads(out.with_suffix(".json").read_text())["verified"]
            self.assertTrue(again["identical"] and again["same_build"])

    def test_a_record_from_before_cli_and_exposure_verifies(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "tiny.png"
            self.assertEqual(run(BIN / "storybook3d", "render", SHOT, "--out", str(out), "--threads", "2").returncode, 0)
            path = out.with_suffix(".json")
            rec = json.loads(path.read_text())
            for key in ("cli", "hidden"):
                rec.pop(key, None)
            rec["settings"].pop("exposure")
            rec["layout"].pop("picture_problems")
            path.write_text(json.dumps(rec, indent=2))
            p = run(BIN / "storybook3d", "verify", str(path))
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn("IDENTICAL", p.stdout)


class BuildOnly(unittest.TestCase):
    """`storybook3d build` builds a shot as render does and reports its layout without rendering."""

    def test_reports_what_render_records(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "tiny.png"
            self.assertEqual(run(BIN / "storybook3d", "render", SHOT, "--out", str(out), "--threads", "2").returncode, 0)
            rec = json.loads(out.with_suffix(".json").read_text())
        self.assertEqual(rec["linked"], [])
        p = run(BIN / "storybook3d", "build", SHOT)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("linked:", p.stdout)
        self.assertIn(f"build sha256 {rec['build_sha256']}", p.stdout)
        for label, box in rec["layout"]["boxes"].items():
            self.assertIn(f"  {label}: {box}", p.stdout)

    def test_layout_problems_exit_1(self):
        p = run(BIN / "storybook3d", "build", SHOT, "--set", "bee_x=0")        # the bee in the fold strip
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("layout:", p.stdout)

    def test_picture_problems_exit_1(self):
        p = run(BIN / "storybook3d", "build", "tests/shots/picture.py")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("picture: bee: 11 px wide, under a third of the 160 px canvas", p.stdout)
        self.assertNotIn("layout:", p.stdout)

    def test_names_linked_lamps(self):
        p = run(BIN / "storybook3d", "build", "tests/shots/linked.py")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("linked: key: lights only 'bee.only'", p.stdout)

    def test_render_without_a_camera_exits_2(self):
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run([BIN / "storybook3d", "render", "tests/shots/nocamera.py", "--out",
                                str(Path(d) / "x.png")], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
            self.assertIn("the shot added no camera", p.stderr)
            self.assertFalse(list(Path(d).iterdir()))

    def test_no_camera_exits_2(self):
        p = subprocess.run([BIN / "storybook3d", "build", "tests/shots/nocamera.py"], cwd=ROOT, capture_output=True,
                           text=True)
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("no camera", p.stderr)


class Repeat(unittest.TestCase):
    """`storybook3d repeat` renders a shot in several new processes and says whether the images agree."""

    def test_a_reproducible_shot_with_its_parameters(self):
        with tempfile.TemporaryDirectory() as d:
            p = run(BIN / "storybook3d", "repeat", SHOT, "--runs", "2", "--threads", "2", "--set", "seed=3",
                    "--out-dir", d)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn("IDENTICAL: 2 of 2 runs", p.stdout)
            self.assertIn(d, p.stdout)
            self.assertEqual(json.loads((Path(d) / "run1.json").read_text())["source"]["shot_params"], {"seed": 3})

    def test_a_shot_that_differs_between_processes(self):
        with tempfile.TemporaryDirectory() as d:
            p = run(BIN / "storybook3d", "repeat", "tests/shots/unstable.py", "--runs", "2", "--threads", "2",
                    "--out-dir", d)
            self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
            self.assertIn("DIFFERENT: 2 different results from 2 runs", p.stdout)
            self.assertEqual(sorted(f.name for f in Path(d).glob("run*.png")), ["run1.png", "run2.png"])

    def test_a_run_that_fails(self):
        p = subprocess.run([BIN / "storybook3d", "repeat", "tests/shots/broken.py", "--runs", "2"], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("run 1 failed", p.stderr)

    def test_a_run_that_cannot_run(self):
        p = subprocess.run([BIN / "storybook3d", "repeat", "tests/shots/nocamera.py", "--runs", "2"], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("run 1 failed: storybook3d render exited 2", p.stderr)

    def test_fewer_than_two_runs_is_refused(self):
        p = subprocess.run([BIN / "storybook3d", "repeat", SHOT, "--runs", "1"], cwd=ROOT, capture_output=True,
                           text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("at least 2", p.stderr)


class Functions(unittest.TestCase):
    """render, build, verify and repeat called as functions return the record or report the commands print from."""

    def test_render_and_verify(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "picture.png"
            rec = call(f"print(json.dumps(cli.render('tests/shots/picture.py', {str(out)!r}, threads=2, "
                       "sets=['seed=3'], cli='film3d', versions={'film3d': '0.1.0'})))")
            self.assertEqual(rec, json.loads(out.with_suffix(".json").read_text()))
            self.assertEqual(rec["source"]["shot_params"], {"seed": 3})
            self.assertEqual(rec["cli"], "film3d")
            self.assertEqual(rec["versions"]["film3d"], "0.1.0")
            self.assertIn("storybook3d", rec["versions"])
            self.assertEqual(rec["layout"]["picture_problems"], ["bee: 11 px wide, under a third of the 160 px canvas"])
            again = call(f"print(json.dumps(cli.verify(record_path={str(out.with_suffix('.json'))!r})))")
            self.assertTrue(again["verified"]["identical"] and again["verified"]["same_build"])
            self.assertEqual(again, json.loads(out.with_suffix(".json").read_text()))

    def test_hide_and_verify_hides_again(self):
        with tempfile.TemporaryDirectory() as d:
            hid, whole = Path(d) / "hid.png", Path(d) / "whole.png"
            rec, plain = call(f"print(json.dumps([cli.render({SHOT!r}, {str(hid)!r}, threads=2, hide=['Clover']), "
                              f"cli.render({SHOT!r}, {str(whole)!r}, threads=2)]))")
            self.assertIn("Clover", rec["hidden"])
            self.assertTrue(all(name.startswith("Clover") for name in rec["hidden"]))
            self.assertEqual(plain["hidden"], [])
            self.assertNotEqual(rec["png_sha256"], plain["png_sha256"])
            self.assertNotEqual(rec["build_sha256"], plain["build_sha256"])    # the hash is of the scene rendered
            p = run(BIN / "storybook3d", "verify", str(hid.with_suffix(".json")))
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn("IDENTICAL", p.stdout)

    def test_a_new_process_takes_options_of_any_size(self):
        # 4 MB of hidden names, past any one argument the OS allows: they go on stdin. The shot adds no camera, so
        # the render stops at once with its own exit code (2, cannot run), which shows the options arrived.
        with tempfile.TemporaryDirectory() as d:
            code = call(f"import subprocess\nprint(cli._in_new_process(stdout=subprocess.DEVNULL, "
                        f"shot='tests/shots/nocamera.py', "
                        f"out={str(Path(d) / 'x.png')!r}, threads=2, hide=['n' * 200] * 20000))")
            self.assertEqual(code, 2)

    def test_build_and_no_camera(self):
        report = call(f"r = cli.build({SHOT!r})\n"
                      "try:\n    cli.build('tests/shots/nocamera.py')\n"
                      "except cli.CannotRun as e:\n    r['no camera'] = str(e)\n"
                      "print(json.dumps(r))")
        self.assertEqual(report["canvas"], [160, 80])
        self.assertRegex(report["build_sha256"], "^[0-9a-f]{64}$")
        self.assertEqual(report["layout"]["problems"], [])
        self.assertIn("bee", report["layout"]["boxes"])
        self.assertEqual(report["no camera"], "the shot added no camera")
        parts = report["parts"]                                     # what build_sha256 is made of, part by part
        self.assertIn("object:camera", parts)
        self.assertIn("material:floor", parts)
        top = hashlib.sha256("".join(f"{k}={parts[k]}\n" for k in sorted(parts)).encode()).hexdigest()
        self.assertEqual(top, report["build_sha256"])

    def test_versions_only_add(self):
        said = call(f"try:\n    cli.render({SHOT!r}, 'unused.png', versions={{'bpy': '0'}})\n"
                    "except ValueError as e:\n    print(json.dumps(str(e)))")
        self.assertIn("bpy", said)

    def test_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            report = call(f"print(json.dumps(cli.repeat({SHOT!r}, runs=2, threads=2, out_dir={d!r})))")
            self.assertEqual(report["out_dir"], d)
            self.assertEqual([r["runs"] for r in report["results"]], [[1, 2]])
            run1 = json.loads((Path(d) / "run1.json").read_text())
            self.assertEqual(report["results"][0]["png_sha256"], run1["png_sha256"])
            self.assertIn("at least 2", call("try:\n    cli.repeat('x.py', runs=1)\n"
                                             "except ValueError as e:\n    print(json.dumps(str(e)))"))


class RenderArgs(unittest.TestCase):
    """add_render_args and render_kwargs give a command built on storybook3d the arguments `storybook3d render` takes,
    turned into the same keyword arguments for render()."""

    FLAGS = ["examples/clover_portrait.py", "--out", "out/clover.png", "--width", "1600", "--height", "800",
             "--scale", "0.5", "--crop", "10,20,300,200", "--samples", "16", "--adaptive-threshold", "0.02",
             "--threads", "4", "--seed", "3", "--no-denoise", "--set", "lod=1", "--set", "exposure=0.3"]

    def kwargs(self, flags):
        """What `storybook3d render <flags>` passes on, and what a film3d-like parser makes of the same flags."""
        seen = {}
        with mock.patch.object(cli, "_render_command", lambda **kw: seen.update(kw) or 0):
            self.assertEqual(cli.main(["render", *flags]), 0)
        own = argparse.ArgumentParser(prog="film3d")
        r = cli.add_render_args(own.add_subparsers(dest="cmd").add_parser("render"))
        r.add_argument("--hide", action="append", default=[])
        return seen, cli.render_kwargs(own.parse_args(["render", *flags, "--hide", "Clover"]))

    def test_every_flag(self):
        theirs, ours = self.kwargs(self.FLAGS)
        self.assertEqual(ours, theirs)
        self.assertEqual(ours, {"shot": "examples/clover_portrait.py", "out": "out/clover.png", "width": 1600,
                                "height": 800, "scale": 0.5, "crop": [10, 20, 300, 200], "samples": 16,
                                "adaptive_threshold": 0.02, "threads": 4, "seed": 3, "denoise": False,
                                "sets": ["lod=1", "exposure=0.3"]})
        # every render() option but the ones a calling command passes for itself
        self.assertEqual(set(inspect.signature(cli.render).parameters) - set(ours), {"hide", "cli", "versions"})

    def test_every_argument_is_read(self):
        # render_kwargs reads each argument add_render_args adds: without any one of them it fails, so a flag added
        # to the parser and forgotten in render_kwargs cannot be dropped without notice.
        parser = cli.add_render_args(argparse.ArgumentParser())
        args = vars(parser.parse_args(self.FLAGS))
        dests = {a.dest for a in parser._actions if a.dest != "help"}
        self.assertEqual(dests, set(args))
        for dest in sorted(dests):
            with self.subTest(dest), self.assertRaises(AttributeError):
                cli.render_kwargs(argparse.Namespace(**{k: v for k, v in args.items() if k != dest}))

    def test_every_set_has_the_same_help(self):
        for command in (["render"], ["build"], ["repeat"]):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
                cli.main([*command, "--help"])
            self.assertIn("--set KEY=VALUE a shot parameter, repeatable; a value starting with { or [ is JSON, "
                          "otherwise a number, true, false, none or a string", " ".join(out.getvalue().split()))

    def test_defaults(self):
        theirs, ours = self.kwargs(["tests/shots/tiny.py", "--out", "t.png"])
        self.assertEqual(ours, theirs)
        self.assertEqual((ours["scale"], ours["threads"], ours["seed"], ours["denoise"], ours["sets"]),
                         (1.0, 8, 0, True, []))


class SetValues(unittest.TestCase):
    """--set takes JSON for a value that starts with { or [, and scalars as before."""

    def test_values(self):
        self.assertEqual(cli._params(['colors={"sky": "#a0c4e8", "steps": [1, 2]}', 'path=[[0, 0], [1, 2.5]]',
                                      "n=3", "f=0.25", "on=true", "off=none", "word=bee", "mid=a{b}c", "idx=x[1]"]),
                         {"colors": {"sky": "#a0c4e8", "steps": [1, 2]}, "path": [[0, 0], [1, 2.5]], "n": 3,
                          "f": 0.25, "on": True, "off": None, "word": "bee", "mid": "a{b}c", "idx": "x[1]"})

    def test_invalid_json_names_the_key(self):
        for kv in ('colors={"sky": "#a0c4e8",}', "path=[[0, 0], [1, 2"):
            with self.subTest(kv), self.assertRaisesRegex(ValueError, rf"^--set {kv.split('=')[0]}: .* is not JSON"):
                cli._params([kv])
        with self.assertRaisesRegex(ValueError, "key=value"):
            cli._params(["colors"])

    def test_the_functions_say_they_cannot_run(self):
        # render() and build() called with `sets` of their own raise CannotRun, which every command exits 2 for, not
        # the ValueError a failing shot would raise.
        said = call(f"out = []\n"
                    f"for f in (lambda s: cli.render({SHOT!r}, 'unused.png', sets=s), "
                    f"lambda s: cli.build({SHOT!r}, sets=s)):\n"
                    "    for s in (['colors={sky: blue}'], ['colors']):\n"
                    "        try:\n            f(s)\n"
                    "        except cli.CannotRun as e:\n            out.append(str(e))\n"
                    "print(json.dumps(out))")
        self.assertEqual(len(said), 4)
        for line in said:
            self.assertTrue(line.startswith("--set colors"), line)
        self.assertIn("is not JSON", said[0])
        self.assertIn("key=value", said[1])

    def test_the_command_stops_before_it_builds(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
            cli.main(["build", SHOT, "--set", "colors={sky: blue}"])
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("argument --set: --set colors: a value that starts with { is read as JSON", err.getvalue())

    def test_values_go_back_to_the_same_strings(self):
        params = cli._params(['d={"a": [1, {"b": null}]}', "l=[true, 0.1]", "f=1e-05", "t=false", "s=a{b}"])
        self.assertEqual(cli._params(cli._set_strings(params)), params)

    def test_the_record_keeps_them_and_verify_gives_them_again(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "tiny.png"
            p = run(BIN / "storybook3d", "render", SHOT, "--out", str(out), "--threads", "2",
                    "--set", 'extra={"a": [1, 2]}', "--set", 'tags=[1, "x"]', "--set", "note=a{b}")
            self.assertEqual(p.returncode, 0, p.stderr)
            rec = json.loads(out.with_suffix(".json").read_text())
            self.assertEqual(rec["source"]["shot_params"], {"extra": {"a": [1, 2]}, "tags": [1, "x"], "note": "a{b}"})
            p = run(BIN / "storybook3d", "verify", str(out.with_suffix(".json")))
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn("IDENTICAL", p.stdout)


if __name__ == "__main__":
    unittest.main()
