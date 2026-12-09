"""Canonical PNG: decode any PNG, re-encode its pixels with no metadata, and hash both.

The renderer's own PNG writer may add text chunks (dates, render times, software names).
The image a reader sees is the pixels, so every output is re-encoded here and two hashes are kept:
  pixels_sha256  sha256 of the raw 8-bit pixel rows (mode and size included), independent of any encoder;
  png_sha256     sha256 of the canonical PNG file written by this module (Pillow, fixed settings).

    python tools/canon.py <in.png> [--out <canonical.png>]   prints JSON with both hashes
"""
import argparse
import hashlib
import json
import sys

from PIL import Image

MODES = ("RGB", "RGBA")


def pixels_sha256(img):
    h = hashlib.sha256()
    h.update(f"{img.mode} {img.width}x{img.height}\n".encode())
    h.update(img.tobytes())
    return h.hexdigest()


def canonicalize(src, dst=None):
    """Re-encode src to dst (src itself when dst is None); return the hashes and the size."""
    with Image.open(src) as im:
        im.load()
        img = im.convert("RGBA" if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info else "RGB")
    if img.mode == "RGBA" and img.getextrema()[3] == (255, 255):
        img = img.convert("RGB")
    dst = dst or src
    img.save(dst, format="PNG", compress_level=9, optimize=False)
    with open(dst, "rb") as f:
        png = hashlib.sha256(f.read()).hexdigest()
    return {"png": dst, "png_sha256": png, "pixels_sha256": pixels_sha256(img), "size": [img.width, img.height], "mode": img.mode}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("--out")
    a = ap.parse_args()
    json.dump(canonicalize(a.src, a.out), sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
