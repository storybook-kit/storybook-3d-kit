"""tools/wheelcheck.py reads the modules the wheel ships from pyproject.toml's module-name, one name or a list, and
names what a wheel lacks of them and of the console scripts; tools/release.py hashes every module it ships."""
import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("wheelcheck", ROOT / "tools" / "wheelcheck.py")
wheelcheck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wheelcheck)

PROJECT = '''[project]
name = "storybook-3d"

[project.scripts]
storybook3d = "storybook3d.cli:main"
{scripts}
[tool.uv.build-backend]
{module_name}
'''


def project(d, module_name, scripts=""):
    (d / "pyproject.toml").write_text(PROJECT.format(module_name=module_name, scripts=scripts))
    return d


def wheel(d, files, scripts):
    path = d / "kit.whl"
    with zipfile.ZipFile(path, "w") as z:
        for f in files:
            z.writestr(f, "")
        z.writestr("storybook_3d-0.1.0.dist-info/entry_points.txt",
                   "[console_scripts]\n" + "".join(f"{k} = {v}\n" for k, v in scripts.items()))
    return path


class Shipped(unittest.TestCase):
    def test_this_repository(self):
        self.assertEqual(wheelcheck.shipped(ROOT), ["storybook3d"])

    def test_one_name_a_list_and_the_default(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertEqual(wheelcheck.shipped(project(d, 'module-name = "storybook3d"')), ["storybook3d"])
            self.assertEqual(wheelcheck.shipped(project(d, 'module-name = ["storybook3d", "film3d", "kit.parts"]')),
                             ["storybook3d", "film3d", "kit/parts"])
            self.assertEqual(wheelcheck.shipped(project(d, "")), ["storybook_3d"])


class Missing(unittest.TestCase):
    def test_a_wheel_without_the_second_package(self):
        with tempfile.TemporaryDirectory() as d:
            d = project(Path(d), 'module-name = ["storybook3d", "film3d"]', 'film3d = "film3d.cli:main"\n')
            whole = wheel(d, ["storybook3d/__init__.py", "film3d/__init__.py"],
                          {"storybook3d": "storybook3d.cli:main", "film3d": "film3d.cli:main"})
            self.assertEqual(wheelcheck.missing(whole, d), [])
            part = wheel(d, ["storybook3d/__init__.py"], {"storybook3d": "storybook3d.cli:main"})
            self.assertEqual(wheelcheck.missing(part, d),
                             ["film3d/__init__.py", "console script film3d = film3d.cli:main"])


if __name__ == "__main__":
    unittest.main()
