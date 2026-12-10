"""Build the kit's wheel twice into fresh folders, check the two files are byte-identical, and check the wheel holds
every module and console script pyproject.toml says it ships.

    python tools/wheelcheck.py

tools/release.py publishes this wheel with its sha256, so a reader who builds it from the same commit must get the same
bytes. The modules are the ones uv_build's module-name names in pyproject.toml, one name or a list of names, so a
second package added beside storybook3d is checked without changing this file. Exits 0 when both builds match and
nothing is missing, 1 otherwise.
"""
import configparser
import hashlib
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def shipped(root=ROOT):
    """The modules the wheel ships, as paths inside it: [tool.uv.build-backend] module-name in pyproject.toml, which
    is one name or a list of names (dotted for a namespace package), or uv_build's default, the project's name with
    "-" as "_"."""
    pyproject = tomllib.loads((root / "pyproject.toml").read_text())
    names = pyproject.get("tool", {}).get("uv", {}).get("build-backend", {}).get("module-name")
    if names is None:
        names = pyproject["project"]["name"].replace("-", "_")
    return [n.replace(".", "/") for n in ([names] if isinstance(names, str) else names)]


def missing(wheel, root=ROOT):
    """What the wheel lacks of what pyproject.toml says it ships: each module's __init__.py, and each console script
    in [project.scripts] with its target."""
    with zipfile.ZipFile(wheel) as z:
        names = set(z.namelist())
        entry_points = next((z.read(n).decode() for n in sorted(names) if n.endswith(".dist-info/entry_points.txt")),
                            "")
    out = [f"{m}/__init__.py" for m in shipped(root) if f"{m}/__init__.py" not in names]
    ep = configparser.ConfigParser()
    ep.optionxform = str                                            # script names keep their case
    ep.read_string(entry_points)
    have = dict(ep["console_scripts"]) if ep.has_section("console_scripts") else {}
    scripts = tomllib.loads((root / "pyproject.toml").read_text())["project"].get("scripts", {})
    out += [f"console script {k} = {v}" for k, v in scripts.items() if have.get(k) != v]
    return out


def build(out):
    subprocess.run(["uv", "build", "--wheel", "-q", "--out-dir", str(out)], cwd=ROOT, check=True)
    (wheel,) = out.glob("*.whl")
    return wheel.name, hashlib.sha256(wheel.read_bytes()).hexdigest()


def main():
    with tempfile.TemporaryDirectory() as d:
        a, b = build(Path(d) / "a"), build(Path(d) / "b")
        lacks = missing(Path(d) / "a" / a[0])
    print(f"{a[1]}  {a[0]}\n{b[1]}  {b[0]}")
    if a != b:
        print("the two builds differ", file=sys.stderr)
        return 1
    if lacks:
        print(f"the wheel lacks what pyproject.toml ships: {', '.join(lacks)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
