"""Build a release of the kit: the wheel, a fully hashed requirements file, and release.json describing both.

    .venv/bin/python tools/release.py [--repo storybook-kit/storybook-3d-kit] [--allow-dirty]

Writes dist/v<version>/:
  storybook_3d-<version>-py3-none-any.whl     the kit (pure Python; the build is reproducible byte for byte)
  storybook-3d-<version>-requirements.txt     every runtime dependency, pinned, with sha256s (uv export)
  release.json                                URLs, sha256s, commit, Python, platform, pins, the commands the wheel
                                              installs ([project.scripts]), and the sha256 of every
                                              Python file of every module the wheel ships (tools/deliver.py checks
                                              page records against them)
The modules are the ones uv_build's module-name names in pyproject.toml, one name or a list of names
(tools/wheelcheck.py reads it); the release is refused when the wheel lacks one of them or a console script.
The files are uploaded as-is to the GitHub release v<version> of --repo; the URLs in release.json point there.
Refuses to build from a working tree whose kit sources differ from the commit, unless --allow-dirty (for a dry run).
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

from wheelcheck import missing, shipped

ROOT = Path(__file__).resolve().parent.parent
PINS = ("bpy", "numpy", "Pillow")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default="storybook-kit/storybook-3d-kit")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()

    dirty = git("status", "--porcelain", "--", "src", "pyproject.toml", "uv.lock")
    if dirty and not a.allow_dirty:
        sys.exit(f"the kit's sources differ from the commit; commit first:\n{dirty}")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    version = project["version"]
    out = ROOT / "dist" / f"v{version}"
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(out)], cwd=ROOT, check=True)
    wheel = out / f"storybook_3d-{version}-py3-none-any.whl"
    req = out / f"storybook-3d-{version}-requirements.txt"
    text = subprocess.run(["uv", "export", "--format", "requirements-txt", "--no-default-groups", "--no-emit-project",
                           "--no-header"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    req.write_text(text)
    lacks = missing(wheel)
    if lacks:
        sys.exit(f"the wheel lacks what pyproject.toml ships: {', '.join(lacks)}")

    modules = {}
    tops = tuple(f"{m}/" for m in shipped())
    with zipfile.ZipFile(wheel) as z:
        for n in sorted(z.namelist()):
            if n.startswith(tops) and n.endswith(".py"):
                modules[n] = hashlib.sha256(z.read(n)).hexdigest()
    base = f"https://github.com/{a.repo}/releases/download/v{version}"
    release = {
        "kit": project["name"],
        "version": version,
        "commit": git("rev-parse", "HEAD")[:12],
        "dirty": bool(dirty),
        "commands": sorted(project.get("scripts", {})),                           # the console scripts it installs
        "python": platform.python_version(),
        "platform": f"{sys.platform}-{platform.machine()}",
        "wheel": f"{base}/{wheel.name}",
        "wheel_sha256": sha256(wheel),
        "requirements": f"{base}/{req.name}",
        "requirements_sha256": sha256(req),
        "pins": {p: importlib.metadata.version(p) for p in PINS},
        "modules": modules,
    }
    (out / "release.json").write_text(json.dumps(release, indent=2) + "\n")
    print(f"{wheel.name}  {release['wheel_sha256']}")
    print(f"{req.name}  {release['requirements_sha256']}")
    print(f"release.json: commit {release['commit']}{' (DIRTY: dry run only)' if dirty else ''}, "
          f"{len(modules)} modules, {release['platform']}, Python {release['python']}")


if __name__ == "__main__":
    main()
