"""Contact sheets and bench tables.

    python tools/sheet.py image <layout.json> --out <sheet.png>
    python tools/sheet.py table <bench dir>... [--out <table.md>]

image: rows of images scaled to a common row height, each with an optional crop and a caption under the row.
  layout.json: {"row_height": 600, "gap": 24, "background": "#f6f1e7",
                "rows": [{"label": "Blender Cycles", "images": [{"path": "...", "crop": [x, y, w, h], "label": "..."}]}]}
  A crop is in the source image's pixels; a cropped image is drawn at the row height, so a small crop is a zoom.
table: a Markdown table of bench.json records (time, peak memory, both hashes, verdict, renderer versions).
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size):
    return ImageFont.load_default(size=size)


def image_sheet(layout, out):
    rh = layout.get("row_height", 600)
    gap = layout.get("gap", 24)
    cap = max(28, rh // 14)
    f, fs = font(cap), font(int(cap * 0.75))
    rows = []
    for row in layout["rows"]:
        tiles = []
        for spec in row["images"]:
            with Image.open(Path(spec["path"]).expanduser()) as im:
                im = im.convert("RGB")
                if spec.get("crop"):
                    x, y, w, h = spec["crop"]
                    im = im.crop((x, y, x + w, y + h))
                w = round(im.width * rh / im.height)
                tiles.append((im.resize((w, rh), Image.LANCZOS), spec.get("label", "")))
        rows.append((row.get("label", ""), tiles))
    width = max(sum(t[0].width for t in tiles) + gap * (len(tiles) + 1) for _, tiles in rows)
    height = sum(rh + cap * 3 + gap for _ in rows) + gap
    sheet = Image.new("RGB", (width, height), layout.get("background", "#f6f1e7"))
    d = ImageDraw.Draw(sheet)
    y = gap
    for label, tiles in rows:
        d.text((gap, y), label, fill="#2b2118", font=f)
        y += int(cap * 1.4)
        x = gap
        for im, sub in tiles:
            sheet.paste(im, (x, y))
            if sub:
                d.text((x, y + rh + 6), sub, fill="#5a4a3a", font=fs)
            x += im.width + gap
        y += rh + int(cap * 1.6) + gap
    sheet.save(out, format="PNG", compress_level=9)
    print(f"wrote {out} ({sheet.width}x{sheet.height})")


def table(dirs):
    lines = ["| Render | Size | Run 1 | Run 2 | Peak memory | Identical | PNG sha256 | Renderer |",
             "|---|---|---|---|---|---|---|---|"]
    for d in dirs:
        rec = json.loads((Path(d).expanduser() / "bench.json").read_text())
        runs = rec["runs"]
        r = rec.get("renderer", {})
        renderer = {
            "blender-cycles": lambda: f"bpy {r.get('bpy')}, {r.get('samples')} samples, OIDN, {r.get('threads')} threads",
            "mitsuba3": lambda: f"Mitsuba {r.get('mitsuba')} {r.get('variant')}, {r.get('spp')} spp, {r.get('threads')} threads",
            "webgl": lambda: f"{r.get('browser')}, three {r.get('three')}, SwiftShader",
        }.get(r.get("toolchain"), lambda: r.get("toolchain", "?"))()
        size = "x".join(map(str, runs[0].get("size", ["?", "?"])))
        verdict = "yes" if rec["identical_png"] else ("pixels only" if rec["identical_pixels"] else "NO")
        peak = max(x["peak_tree_rss_mb"] for x in runs)
        lines.append(f"| {rec['name']} | {size} | {runs[0]['seconds']} s | {runs[1]['seconds'] if len(runs) > 1 else '-'} s "
                     f"| {peak} MB | {verdict} | `{runs[0].get('png_sha256', '-')[:16]}…` | {renderer} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("image")
    a1.add_argument("layout")
    a1.add_argument("--out", required=True)
    a2 = sub.add_parser("table")
    a2.add_argument("dirs", nargs="+")
    a2.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "image":
        image_sheet(json.loads(Path(a.layout).read_text()), a.out)
    else:
        t = table(a.dirs)
        if a.out:
            Path(a.out).write_text(t)
        sys.stdout.write(t)


if __name__ == "__main__":
    main()
