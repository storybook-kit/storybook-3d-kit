"""Static rules every source file keeps (docs/KIT.md): meshes from arrays only, no per-process randomness, no
absolute home paths, and no import of film3d from storybook3d."""
import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIRS = ("src", "examples", "docs", "books", "tests")
CODE = sorted(p for d in DIRS for p in (ROOT / d).rglob("*.py"))
TEXT = sorted(p for d in DIRS for p in (ROOT / d).rglob("*") if p.suffix in (".py", ".md"))


def dotted(node):
    """'a.b.c' for an attribute chain on a plain name, '' for anything else."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else ""


class Rules(unittest.TestCase):
    def test_found_sources(self):
        self.assertGreater(len(CODE), 20)

    def test_no_mesh_operators(self):
        # bpy.ops.mesh.* and bmesh operators can order edges and face corners differently in each process, which
        # reorders Cycles' acceleration structure and changes pixels. Geometry is built from arrays (core.Geo).
        banned = ("bpy.ops.mesh", "bpy.ops.curve", "bpy.ops.curves", "bpy.ops.object.convert", "bpy.ops.object.join",
                  "bpy.ops.object.modifier_apply", "bmesh")
        hits = []
        for p in CODE:
            for node in ast.walk(ast.parse(p.read_text(), str(p))):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                elif isinstance(node, ast.Attribute):
                    names = [dotted(node)]
                else:
                    continue
                if any(n == b or n.startswith(b + ".") for n in names for b in banned):
                    hits.append(f"{p.relative_to(ROOT)}:{node.lineno}")
        self.assertEqual(sorted(set(hits)), [])

    def test_no_process_randomness(self):
        # hash() of a string and the random module's default seed change from process to process.
        hits = []
        for p in CODE:
            for node in ast.walk(ast.parse(p.read_text(), str(p))):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "hash":
                    hits.append(f"{p.relative_to(ROOT)}:{node.lineno} hash()")
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                    if any(n == "random" or n.startswith("random.") for n in names):
                        hits.append(f"{p.relative_to(ROOT)}:{node.lineno} import random")
        self.assertEqual(hits, [])

    def test_storybook3d_never_imports_film3d(self):
        # film3d is built on storybook3d, in the same repository. Imports go one way only, so storybook3d keeps
        # working, and keeps its pictures, without film3d.
        hits = []
        for p in sorted((ROOT / "src" / "storybook3d").rglob("*.py")):
            for node in ast.walk(ast.parse(p.read_text(), str(p))):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""] if node.level == 0 else []
                elif (isinstance(node, ast.Call) and dotted(node.func) in ("__import__", "importlib.import_module")
                      and node.args and isinstance(node.args[0], ast.Constant)):
                    names = [str(node.args[0].value)]
                else:
                    continue
                if any(n == "film3d" or n.startswith("film3d.") for n in names):
                    hits.append(f"{p.relative_to(ROOT)}:{node.lineno}")
        self.assertEqual(hits, [])

    def test_no_home_paths(self):
        bad = re.compile(r"/Users/|/home/[a-z]|~/(Dev|\.local)")
        hits = [f"{p.relative_to(ROOT)}:{i}" for p in TEXT if p.name != "test_rules.py"
                for i, line in enumerate(p.read_text().splitlines(), 1) if bad.search(line)]
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
