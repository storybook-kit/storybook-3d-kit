"""Check that delivered pages still build as they were delivered: build each page named in a builds file, each in a
new process, and compare its build_sha256 (the deep hash of the built scene, before any render) with the one the
file records for it.

    tools/q .venv/bin/python tools/pages.py [books/honey/builds.json] [PAGE-ID ...]          (make pages)

The builds file maps each page to its shot module (a path relative to the file) and the build_sha256 it was
delivered with:

    {"HONEY-01": {"shot": "honey_01.py", "build_sha256": "2adf2abd..."}, ...}

PAGE-IDs check only those pages. A page builds in about a minute and needs about a gigabyte, so this is not part of
`make verify`; run it through tools/q. Prints one line per page and exits 0 when every page matches, 1 when any page
differs or does not build, and 2 when the builds file is unreadable or names a page or shot that is not there.

The hashes are those of the machine the pages were delivered from: numpy's maths can round differently on another
CPU family, so a difference there is a new baseline before it is a fault.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHA = re.compile(r"[0-9a-f]{64}")
# a new process per page: one build leaves its scene behind, and a page must build as it does on its own
CHILD = ("import json, sys; from storybook3d import cli; "
         "json.dump({'build_sha256': cli.build(sys.argv[1])['build_sha256']}, open(sys.argv[2], 'w'))")


class BuildsFileError(ValueError):
    """The builds file cannot be read, or names a page or a shot that is not there."""


def load(path, only=()):
    """The pages of a builds file as {page: (shot path, expected build_sha256)}, in the file's order, limited to
    `only` when it names any. Raises BuildsFileError for a file that is not JSON, an entry without a shot or a
    64-digit lowercase hex build_sha256, a shot that does not exist, or a name in `only` the file does not have."""
    path = Path(path)
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise BuildsFileError(f"{path}: {e}") from e
    if not isinstance(data, dict) or not data:
        raise BuildsFileError(f"{path}: not an object of pages")
    pages = {}
    for page, entry in data.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("shot"), str) \
                or not SHA.fullmatch(str(entry.get("build_sha256", ""))):
            raise BuildsFileError(f"{path}: {page} needs a shot and a build_sha256 of 64 lowercase hex digits")
        shot = path.parent / entry["shot"]
        if not shot.is_file():
            raise BuildsFileError(f"{path}: {page}'s shot {shot} is not there")
        pages[page] = (shot, entry["build_sha256"])
    missing = [p for p in only if p not in pages]
    if missing:
        raise BuildsFileError(f"{path}: no page {', '.join(missing)}")
    return {p: v for p, v in pages.items() if not only or p in only}


def compare(expected, built):
    """One line per page: 'PAGE ok <sha>', 'PAGE DIFFERS: built <sha>, delivered <sha>' or 'PAGE FAILED: <why>'.
    expected: {page: build_sha256}; built: {page: build_sha256, or an Exception for a page that did not build}; a
    page missing from built is reported as not built. Returns (lines, whether every page matched)."""
    lines, good = [], True
    for page, want in expected.items():
        got = built.get(page)
        if isinstance(got, str) and got == want:
            lines.append(f"{page} ok {want[:16]}")
            continue
        good = False
        if isinstance(got, str):
            lines.append(f"{page} DIFFERS: built {got[:16]}, delivered {want[:16]}")
        else:
            lines.append(f"{page} FAILED: {got if got is not None else 'not built'}")
    return lines, good


def build_sha256(shot):
    """The build_sha256 of `shot` built in a new Python process (storybook3d.cli.build). Raises RuntimeError when the
    build fails; its output is above."""
    with tempfile.TemporaryDirectory(prefix="storybook3d-pages-") as d:
        out = Path(d) / "build.json"
        code = subprocess.run([sys.executable, "-c", CHILD, str(shot), str(out)], stdout=subprocess.DEVNULL).returncode
        if code != 0 or not out.is_file():
            raise RuntimeError(f"the build exited {code}")
        return json.loads(out.read_text())["build_sha256"]


def check(pages, builder=build_sha256, echo=lambda line: print(line, flush=True)):
    """Build every page of load()'s {page: (shot, build_sha256)} with builder(shot), and echo compare()'s line for it
    as it is built. A page that raises is reported and the rest still build. Returns True when every page matches."""
    built = {}
    for page, (shot, _) in pages.items():
        try:
            built[page] = builder(shot)
        except Exception as e:                                          # reported per page, the rest still run
            built[page] = e
        echo(compare({page: pages[page][1]}, built)[0][0])
    return compare({p: v[1] for p, v in pages.items()}, built)[1]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    path = argv.pop(0) if argv and argv[0].endswith(".json") else ROOT / "books" / "honey" / "builds.json"
    try:
        pages = load(path, argv)
    except BuildsFileError as e:
        print(f"pages: {e}", file=sys.stderr)
        return 2
    return 0 if check(pages) else 1


if __name__ == "__main__":
    sys.exit(main())
