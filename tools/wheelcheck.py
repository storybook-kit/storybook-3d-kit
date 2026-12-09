"""Build the kit's wheel twice into fresh folders and check the two files are byte-identical.

    python tools/wheelcheck.py

tools/release.py publishes this wheel with its sha256, so a reader who builds it from the same commit must get the same
bytes. Exits 0 when both builds match, 1 when they differ.
"""
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build(out):
    subprocess.run(["uv", "build", "--wheel", "-q", "--out-dir", str(out)], cwd=ROOT, check=True)
    (wheel,) = out.glob("*.whl")
    return wheel.name, hashlib.sha256(wheel.read_bytes()).hexdigest()


def main():
    with tempfile.TemporaryDirectory() as d:
        a, b = build(Path(d) / "a"), build(Path(d) / "b")
    print(f"{a[1]}  {a[0]}\n{b[1]}  {b[0]}")
    if a != b:
        print("the two builds differ", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
