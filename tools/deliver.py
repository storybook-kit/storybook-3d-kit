"""Deliver picked pages of an edition to a book repository: WebP at quality 92, a path-free record beside each, picks.json.

    python tools/deliver.py --book <books>/books/<book> --edition 3d PAGE-ID=<record.json> ... [--picks]

Each record is the JSON that `storybook3d render` (or a command built on it) wrote beside a master PNG. A page is
delivered only when:
  the master PNG still hashes to the record's png_sha256;
  the record was verified byte-identical by `storybook3d verify` (its "verified" entry);
  its sources were committed when it was rendered (source.dirty is false);
  its record's "linked" list is present and empty: no lamp's light or shadow is linked to a collection (a record
    without the key was rendered before linking was recorded, and must be rendered again);
  nothing was hidden from the render (render's hide, film3d's --hide): its record's "hidden" list is empty (a record
    without the key was rendered before render could hide anything, and hid nothing);
  the picture is 2:1 and at least 3000 x 1500.
The master is encoded with Pillow's WebP encoder (lossy, quality 92, method 6, no metadata), which must be Pillow
13.0.0 with libwebp 1.6.0 so the bytes are reproducible, and must come out at most 4,000,000 bytes.

The page is written as <PAGE-ID>_vN.webp with N one more than any version of that page in the folder or in the
book repository's git history, and <PAGE-ID>_vN.json beside it records the source (repository, path, commit, source
hash), the command that rendered it, the render settings, the versions, the verification and both hashes. Records
are refused if they contain an absolute path. Older versions of the page are removed from the folder (git history
keeps the ones committed). A page whose current version already has the same WebP bytes is left alone.

--picks writes picks.json, one entry per page in book order, once every page has a version, and with it the
scene scripts the book repository's check wants (format scene-scripts/2, runtime python): toolchain.json from
--release (the release.json that tools/release.py wrote), and <PAGE-ID>_vN.py beside each pick, which is the page's
shot module under a # header giving the exact steps that reproduce its master from the public release, with the
command its record names ("cli": storybook3d, or a command built on it such as film3d; storybook3d for a record from
before the command was recorded). Every pick of an edition must name the same command, since toolchain.json gives
one. A script is written only when the shot rendered from nothing but itself and modules identical to the release
wheel's (of every package it ships), the shot file is in the release commit as it is now, and the master was rendered
the way the header's command renders (full size, no crop, no --set, threads 8, seed 0, the shot's own SIZE, SAMPLES
and ADAPTIVE_THRESHOLD, denoised).
Afterwards the book repository's `make verify` runs.
"""
import ast
import argparse
import hashlib
import os
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import PIL
from PIL import Image, features

from storybook3d.cli import sources_sha256

PILLOW, LIBWEBP = "13.0.0", "1.6.0"
QUALITY, METHOD = 92, 6
MAX_BYTES = 4_000_000
ROOT = Path(__file__).resolve().parent.parent
RENDER_ARGS = ["--threads", "8", "--seed", "0"]
# Strings a published record or script must not hold: home folders and temporary paths, plus any extra strings
# (a data root's name, say) listed in $DELIVER_FORBIDDEN, separated by colons.
FORBIDDEN = [str(Path.home()), "/Users/", "/home/", "/private/", "/tmp/", "/var/folders",
             *[s for s in os.environ.get("DELIVER_FORBIDDEN", "").split(":") if s]]


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def page_ids(book):
    """Page ids in book order from the manuscript's headings: cover, dedication, CODE-01.., closing."""
    text = (book / "manuscript.md").read_text()
    ids = re.findall(r"^### ([A-Z]+-\d+)\b", text, re.M)
    code = ids[0].split("-")[0]
    return [f"{code}-cover", f"{code}-dedication", *ids, f"{code}-closing"]


def versions_in(art, repo, pid):
    found = set()
    for f in art.glob(f"{pid}_v*.*"):
        m = re.fullmatch(rf"{re.escape(pid)}_v(\d+)\.\w+", f.name)
        if m:
            found.add(int(m.group(1)))
    rel = art.relative_to(repo)
    log = subprocess.run(["git", "log", "--all", "--format=", "--name-only", "--", str(rel)], cwd=repo,
                         capture_output=True, text=True).stdout
    for line in log.splitlines():
        m = re.fullmatch(rf".*/{re.escape(pid)}_v(\d+)\.\w+", line.strip())
        if m:
            found.add(int(m.group(1)))
    return found


def current(art, pid):
    """The highest version of the page in the folder, as (N, webp path) or None."""
    best = None
    for f in art.glob(f"{pid}_v*.webp"):
        m = re.fullmatch(rf"{re.escape(pid)}_v(\d+)\.webp", f.name)
        if m and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), f)
    return best


def encode(png):
    im = Image.open(png)
    im.load()
    im = im.convert("RGB")
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=QUALITY, method=METHOD, lossless=False, exact=False)
    return buf.getvalue(), im.size


def deliver(pid, rec_path, art, repo, problems):
    rec = json.loads(rec_path.read_text())
    png = rec_path.parent / rec["image"]
    where = f"{pid} ({rec_path.name})"
    data = png.read_bytes()
    if sha256(data) != rec["png_sha256"]:
        problems.append(f"{where}: {png.name} no longer matches the record's png_sha256")
        return None
    if not (rec.get("verified") or {}).get("identical"):
        problems.append(f"{where}: not verified byte-identical (run storybook3d verify)")
        return None
    if rec["source"].get("dirty"):
        problems.append(f"{where}: rendered from uncommitted sources; commit and render again")
        return None
    if "linked" not in rec:
        problems.append(f"{where}: the record does not say whether lamps are linked; render it again")
        return None
    if rec["linked"]:
        problems.append(f"{where}: links lamps ({'; '.join(rec['linked'])}); across fresh processes linked lamps "
                        "gave two different pictures from one build, so a delivered page has none")
        return None
    if rec.get("hidden"):
        problems.append(f"{where}: hid {', '.join(rec['hidden'])} from the render; a delivered page shows the whole "
                        "scene, so render it again without hiding")
        return None
    w, h = rec["size"]
    if w < 3000 or h < 1500 or abs(w / h - 2) > 0.01:
        problems.append(f"{where}: {w} x {h}; a spread is 2:1, at least 3000 x 1500")
        return None
    webp, size = encode(png)
    if len(webp) > MAX_BYTES:
        problems.append(f"{where}: the WebP is {len(webp):,} bytes, over {MAX_BYTES:,}")
        return None
    cur = current(art, pid)
    if cur and sha256(cur[1].read_bytes()) == sha256(webp):
        print(f"{pid}: unchanged ({cur[1].name})")
        return cur[1].name
    n = max(versions_in(art, repo, pid), default=0) + 1
    name = f"{pid}_v{n}"
    record = {
        "format": "storybook3d-page/1",
        "page": pid,
        "file": f"{name}.webp",
        "sha256": sha256(webp),
        "bytes": len(webp),
        "size": list(size),
        "encoder": {"library": f"Pillow {PIL.__version__}", "libwebp": features.version("webp"),
                    "quality": QUALITY, "method": METHOD, "lossless": False},
        "master": {k: rec[k] for k in ("png_sha256", "pixels_sha256", "size")},
        "cli": rec.get("cli", "storybook3d"),
        "source": rec["source"],
        "settings": rec["settings"],
        "versions": rec["versions"],
        "verified": rec["verified"],
        "layout": rec.get("layout"),
    }
    text = json.dumps(record, indent=2) + "\n"
    leaks = [s for s in FORBIDDEN if s in text]
    if leaks:
        problems.append(f"{where}: the record would contain {leaks}")
        return None
    for old in art.glob(f"{pid}_v*.*"):
        old.unlink()
    (art / f"{name}.webp").write_bytes(webp)
    (art / f"{name}.json").write_text(text)
    print(f"{pid}: {name}.webp, {len(webp):,} bytes, sha256 {record['sha256'][:16]}")
    return f"{name}.webp"


def shot_constants(text):
    """SIZE, SAMPLES and ADAPTIVE_THRESHOLD as a shot module assigns them, read with ast (the module is not run)."""
    out = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("SIZE", "SAMPLES", "ADAPTIVE_THRESHOLD"):
                out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def script_for(stem, rec, release, title, edition, problems):
    """The page's shot module under its reproduction header, or None (with a line in problems) when the master
    cannot be reproduced from the release by the header's command."""
    src, s, v, cli = rec["source"], rec["settings"], rec["versions"], rec.get("cli", "storybook3d")
    files, shot = src["files"], src["path"]
    bad = lambda msg: problems.append(f"{stem}.py: {msg}")
    if cli not in release["commands"]:
        return bad(f"it was rendered by {cli}, which the release does not install (it installs "
                   f"{', '.join(release['commands'])})")
    if sources_sha256(files, ROOT) != src["source_sha256"]:
        return bad("the sources it rendered from have changed since; render again")
    shipped = {m.split("/")[0] for m in release["modules"]}         # storybook3d, and any package beside it
    in_wheel = lambda f: f.startswith("src/") and f.split("/")[1] in shipped
    extra = [f for f in files if f != shot and not in_wheel(f)]
    if extra:
        return bad(f"it imported repository files the wheel does not hold: {extra}")
    for f in files:
        if in_wheel(f) and release["modules"].get(f[4:]) != sha256((ROOT / f).read_bytes()):
            return bad(f"{f} differs from the release wheel's copy")
    text = (ROOT / shot).read_text()
    committed = subprocess.run(["git", "show", f"{release['commit']}:{shot}"], cwd=ROOT, capture_output=True).stdout
    if committed.decode(errors="replace") != text:
        return bad(f"{shot} is not in release commit {release['commit']} as it is now")
    c = shot_constants(text)
    want = {"width": c.get("SIZE", (3200, 1600))[0], "height": c.get("SIZE", (3200, 1600))[1],
            "samples": c.get("SAMPLES", 64), "adaptive_threshold": c.get("ADAPTIVE_THRESHOLD", 0.01),
            "scale": 1.0, "crop": None, "threads": 8, "seed": 0}
    off = {k: (s.get(k), w) for k, w in want.items() if s.get(k) != w}
    if off or src.get("shot_params") or not s.get("denoiser"):
        return bad(f"the master was not rendered as the header's command renders it: {off or src.get('shot_params') or 'no denoiser'}")
    pins = release["pins"]
    if (v.get("bpy"), v.get("numpy"), v.get("pillow"), v.get("python")) != (pins["bpy"], pins["numpy"], pins["Pillow"], release["python"]):
        return bad(f"rendered with {v}, the release pins {pins} on Python {release['python']}")
    wheel, req = release["wheel"].rsplit("/", 1)[1], release["requirements"].rsplit("/", 1)[1]
    W, H = rec["master"]["size"]
    pid = stem.rsplit("_v", 1)[0]
    head = [
        f"{stem}: page {pid} of the {edition} edition of \"{title}\".",
        f"Rendered with the kit {release['kit']}@{release['version']} at commit {release['commit']}, bpy {pins['bpy']}, "
        f"numpy {pins['numpy']}, Pillow {pins['Pillow']}, Python {release['python']}, on {release['platform']}.",
        f"This is {shot} from that commit, the shot module the master was rendered from.",
        "To render, put this file in a new folder and run there:",
        f"  curl -fLO {release['wheel']}",
        f"  curl -fLO {release['requirements']}",
        f"  echo '{release['wheel_sha256']}  {wheel}' | shasum -a 256 -c",
        f"  echo '{release['requirements_sha256']}  {req}' | shasum -a 256 -c",
        "  python3.13 -m venv .venv",
        f"  .venv/bin/pip install --require-hashes -r {req}",
        f"  .venv/bin/pip install --no-deps ./{wheel}",
        f"  .venv/bin/{cli} render {stem}.py --out {stem}.png {' '.join(RENDER_ARGS)}",
        f"The masters were made on {release['platform']} (Apple silicon) with Python {release['python']}. Cycles and its",
        "denoiser choose CPU kernels by instruction set, so another platform is not expected to give the same bytes.",
        f"That writes the lossless master ./{stem}.png, {W} x {H}, sha256 {rec['master']['png_sha256']},",
        f"beside its record ./{stem}.json (settings, versions, a deep hash of the built scene).",
        f"The WebP beside this file is that master through Pillow {pins['Pillow']} (libwebp {rec['encoder']['libwebp']}), "
        f"quality {rec['encoder']['quality']}, method {rec['encoder']['method']}.",
    ]
    return "".join(f"# {line}".rstrip() + "\n" for line in head) + text


def edition_command(records, problems):
    """The one command that rendered every pick of an edition (a record without "cli" is storybook3d's), or None with
    a line in problems when the picks name more than one: toolchain.json gives one command for the edition."""
    commands = sorted({rec.get("cli", "storybook3d") for rec in records})
    if len(commands) > 1:
        problems.append(f"picks.json: the picks were rendered by {' and '.join(commands)}; an edition's "
                        "toolchain.json gives one command")
        return None
    return commands[0] if commands else None


def toolchain(release, command):
    """toolchain.json for an edition whose pages `command` renders from the release."""
    if release.get("dirty"):
        raise SystemExit("release.json was built from a dirty tree (a dry run); cut the release from a commit")
    return {"format": "scene-scripts/2", "runtime": "python", "kit": release["kit"], "version": release["version"],
            "commit": release["commit"], "command": command, "python": release["python"],
            "platform": release["platform"], "wheel": release["wheel"], "wheel_sha256": release["wheel_sha256"],
            "requirements": release["requirements"], "requirements_sha256": release["requirements_sha256"],
            "pins": release["pins"], "render_args": RENDER_ARGS}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--book", required=True, type=Path)
    ap.add_argument("--edition", required=True)
    ap.add_argument("--picks", action="store_true", help="write picks.json (every page must have a version)")
    ap.add_argument("--release", type=Path, help="release.json from tools/release.py (needed with --picks)")
    ap.add_argument("pages", nargs="*", metavar="PAGE-ID=record.json")
    a = ap.parse_args()

    if PIL.__version__ != PILLOW or features.version("webp") != LIBWEBP:
        sys.exit(f"needs Pillow {PILLOW} with libwebp {LIBWEBP}; this is Pillow {PIL.__version__} with libwebp "
                 f"{features.version('webp')}")
    book = a.book.expanduser().resolve()
    repo = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=book, capture_output=True, text=True,
                               check=True).stdout.strip())
    art = book / "art" / a.edition
    art.mkdir(parents=True, exist_ok=True)
    ids = page_ids(book)
    problems = []
    for spec in a.pages:
        pid, _, path = spec.partition("=")
        if pid not in ids:
            problems.append(f"{pid} is not a page of this book")
            continue
        deliver(pid, Path(path).expanduser(), art, repo, problems)
    if a.picks:
        picks = {}
        for pid in ids:
            cur = current(art, pid)
            if cur is None:
                problems.append(f"picks.json: {pid} has no version yet")
            else:
                picks[pid] = cur[1].name
        if a.release is None:
            problems.append("--picks needs --release (the scene scripts name the release they reproduce from)")
        elif len(picks) == len(ids):
            release = json.loads(a.release.read_text())
            recs = {stem: json.loads((art / f"{stem}.json").read_text())
                    for stem in (name.rsplit(".", 1)[0] for name in picks.values())}
            command = edition_command(recs.values(), problems)
            tc = toolchain(release, command or "storybook3d")
            title = re.search(r"^# (.+)$", (book / "manuscript.md").read_text(), re.M).group(1).strip()
            scripts = {}
            for stem, rec in recs.items():
                text = script_for(stem, rec, release, title, a.edition, problems)
                if text is not None:
                    scripts[stem] = text
            if len(scripts) == len(picks) and command is not None:
                for stem, text in scripts.items():
                    (art / f"{stem}.py").write_text(text)
                (art / "toolchain.json").write_text(json.dumps(tc, indent=2) + "\n")
                (art / "picks.json").write_text(json.dumps(picks, indent=2) + "\n")
                print(f"picks.json, toolchain.json and {len(scripts)} scene scripts written")
    for p in problems:
        print(f"refused: {p}", file=sys.stderr)
    res = subprocess.run(["make", "verify"], cwd=repo, capture_output=True, text=True)
    print(f"make verify: {'passed' if res.returncode == 0 else 'FAILED'}")
    if res.returncode:
        print(res.stdout[-3000:], res.stderr[-3000:], file=sys.stderr)
    return 1 if problems or res.returncode else 0


if __name__ == "__main__":
    sys.exit(main())
