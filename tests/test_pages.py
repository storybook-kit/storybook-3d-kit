"""tools/pages.py: reading a builds file, and comparing what pages built to against it, on fake builds (no Blender)."""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("pages", ROOT / "tools" / "pages.py")
pages = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pages)

A, B = "a" * 64, "b" * 64


class Compare(unittest.TestCase):
    def test_a_match_a_difference_a_failure_and_a_page_not_built(self):
        lines, good = pages.compare({"P1": A, "P2": A, "P3": A, "P4": A},
                                    {"P1": A, "P2": B, "P3": RuntimeError("the build exited 1")})
        self.assertFalse(good)
        self.assertEqual(lines, [f"P1 ok {A[:16]}", f"P2 DIFFERS: built {B[:16]}, delivered {A[:16]}",
                                 "P3 FAILED: the build exited 1", "P4 FAILED: not built"])

    def test_every_page_matching_is_good(self):
        self.assertEqual(pages.compare({"P1": A, "P2": B}, {"P1": A, "P2": B}),
                         ([f"P1 ok {A[:16]}", f"P2 ok {B[:16]}"], True))

    def test_check_builds_every_page_and_goes_on_past_a_failure(self):
        said, asked = [], []

        def builder(shot):
            asked.append(shot)
            if shot == "two.py":
                raise RuntimeError("the build exited 1")
            return {"one.py": A, "three.py": B}[shot]
        todo = {"P1": ("one.py", A), "P2": ("two.py", A), "P3": ("three.py", B)}
        self.assertFalse(pages.check(todo, builder, said.append))
        self.assertEqual(asked, ["one.py", "two.py", "three.py"])
        self.assertEqual(said, [f"P1 ok {A[:16]}", "P2 FAILED: the build exited 1", f"P3 ok {B[:16]}"])
        self.assertTrue(pages.check({"P1": ("one.py", A)}, builder, said.append))
        self.assertFalse(pages.check({"P1": ("one.py", B)}, builder, said.append))


class Load(unittest.TestCase):
    def test_the_honey_builds_file_names_its_pages_shots(self):
        found = pages.load(ROOT / "books" / "honey" / "builds.json")
        self.assertEqual(list(found), ["HONEY-cover", "HONEY-01", "HONEY-02", "HONEY-05", "HONEY-07"])
        for shot, sha in found.values():
            self.assertTrue(shot.is_file())
            self.assertRegex(sha, r"^[0-9a-f]{64}$")
        only = pages.load(ROOT / "books" / "honey" / "builds.json", ["HONEY-07"])
        self.assertEqual(list(only), ["HONEY-07"])

    def test_a_bad_entry_a_missing_shot_or_an_unknown_page_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "p.py").write_text("")
            f = d / "builds.json"
            for data in ({"P": {"shot": "p.py", "build_sha256": "ABC"}}, {"P": {"build_sha256": A}},
                         {"P": {"shot": "gone.py", "build_sha256": A}}, [], {}):
                f.write_text(json.dumps(data))
                with self.assertRaises(pages.BuildsFileError):
                    pages.load(f)
            f.write_text(json.dumps({"P": {"shot": "p.py", "build_sha256": A}}))
            self.assertEqual(pages.load(f), {"P": (d / "p.py", A)})
            with self.assertRaises(pages.BuildsFileError):
                pages.load(f, ["Q"])
            f.write_text("{")
            with self.assertRaises(pages.BuildsFileError):
                pages.load(f)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(pages.main([str(f)]), 2)
            self.assertIn("pages:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
