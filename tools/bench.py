"""Render the same thing N times in fresh processes; record time, peak memory and whether the images are identical.

    python tools/bench.py --name <id> --out-dir <dir> [--runs 2] [--only N] [--src <file or dir> ...] -- <command with {out}>

Each run replaces {out} in the command with <dir>/<id>/run<i>.png and starts it as a new process (its own process
group). While it runs, the resident memory of its whole process tree (Chrome's helpers included) is summed every
100 ms; the peak is reported. The output is re-encoded by tools/canon.py, and the two hashes of every run are compared.
If the command writes <out>.meta.json (renderer, versions, settings), it is merged into the record.

--only N runs just run N (each run is its own fresh process either way) and then rebuilds the record from every run
kept in the folder (run<i>.json), so a long render's runs can go through the queue as separate jobs:
    tools/q python tools/bench.py --name X --only 1 ... ; tools/q python tools/bench.py --name X --only 2 ...

Every run records the digest of the --src files as they were when it started, and the machine's load average at its
start and end. Runs whose sources differ are not compared: the record says so and the exit is 2.

Writes <dir>/<id>/bench.json and prints a one-line summary. Exit 0 when every run succeeded and all hashes match,
1 when they differ, 2 when a run failed or the runs rendered different sources.
"""
import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from canon import canonicalize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def tree_rss_kb(root_pid):
    """Sum of RSS (KiB) over root_pid and all its descendants."""
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True, check=True).stdout
    except subprocess.CalledProcessError:
        return 0
    kids, rss = {}, {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        pid, ppid, r = map(int, parts)
        kids.setdefault(ppid, []).append(pid)
        rss[pid] = r
    total, stack, seen = 0, [root_pid], set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        total += rss.get(p, 0)
        stack.extend(kids.get(p, []))
    return total


def run_once(cmd, log_path):
    start = time.monotonic()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=ROOT)
        peak = 0
        while proc.poll() is None:
            peak = max(peak, tree_rss_kb(proc.pid))
            time.sleep(0.1)
    return proc.returncode, time.monotonic() - start, peak / 1024


def src_digest(paths):
    """sha256 over the named source files (sorted, path and content), so a record names exactly what was rendered."""
    files = []
    for p in paths:
        p = (ROOT / p).resolve()
        if p.is_dir():
            files += [f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts]
        elif p.is_file():
            files.append(p)
    h = hashlib.sha256()
    for f in sorted(set(files)):
        h.update((str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else f.name).encode() + b"\0")
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest(), len(set(files))


def git_head():
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
        return head + ("+dirty" if dirty else "") if head else None
    except OSError:
        return None


def machine():
    def sysctl(k):
        return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip()
    return {
        "cpu": sysctl("machdep.cpu.brand_string"),
        "cores": int(sysctl("hw.ncpu") or 0),
        "memory_gb": round(int(sysctl("hw.memsize") or 0) / 2**30),
        "os": f"macOS {platform.mac_ver()[0]}",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--only", type=int, help="run only this run number, then rebuild the record from the runs kept")
    ap.add_argument("--src", action="append", default=[], help="source file or directory the render reads (hashed into the record)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd or not any("{out}" in c for c in cmd):
        ap.error("the command must contain {out}")

    out = Path(a.out_dir).expanduser() / a.name
    out.mkdir(parents=True, exist_ok=True)
    meta = {}
    for i in ([a.only] if a.only else range(1, a.runs + 1)):
        png = out / f"run{i}.png"
        for stale in (png, Path(str(png) + ".meta.json")):
            stale.unlink(missing_ok=True)
        argv = [c.replace("{out}", str(png)) for c in cmd]
        digest = src_digest(a.src)[0] if a.src else None
        load0 = [round(x, 1) for x in os.getloadavg()]
        code, secs, peak_mb = run_once(argv, out / f"run{i}.log")
        rec = {"run": i, "exit": code, "seconds": round(secs, 2), "peak_tree_rss_mb": round(peak_mb),
               "source_sha256": digest, "load_average": {"start": load0, "end": [round(x, 1) for x in os.getloadavg()]}}
        if code == 0 and png.exists():
            rec.update(canonicalize(str(png)))
            rec["png"] = str(png)
        (out / f"run{i}.json").write_text(json.dumps(rec, indent=2) + "\n")
        print(f"  run {i}: exit {code}, {secs:.1f} s, peak {peak_mb:.0f} MB, {rec.get('pixels_sha256', '-')[:16]}", flush=True)

    kept = [f for f in out.glob("run*.json") if f.stem[3:].isdigit()]
    runs = sorted((json.loads(f.read_text()) for f in kept), key=lambda r: r["run"])
    for r in runs:
        mp = Path(str(out / f"run{r['run']}.png") + ".meta.json")
        if mp.exists():
            meta = json.loads(mp.read_text())
    digests = {r.get("source_sha256") for r in runs}
    same_src = len(digests) == 1
    ok = bool(runs) and same_src and all(r["exit"] == 0 and "png_sha256" in r for r in runs)
    same_png = ok and len({r["png_sha256"] for r in runs}) == 1
    same_px = ok and len({r["pixels_sha256"] for r in runs}) == 1
    nfiles = src_digest(a.src)[1] if a.src else 0
    record = {
        "name": a.name,
        "command": shlex.join(cmd),
        "source_sha256": digests.pop() if same_src else None,
        "same_source_every_run": same_src,
        "source_files": nfiles,
        "git": git_head(),
        "machine": machine(),
        "runs": runs,
        "identical_png": same_png,
        "identical_pixels": same_px,
        "renderer": meta,
        "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / "bench.json").write_text(json.dumps(record, indent=2) + "\n")
    verdict = ("SOURCES DIFFER BETWEEN RUNS" if not same_src else "IDENTICAL" if same_png else
               "PIXELS SAME, PNG DIFFERS" if same_px else "DIFFERENT" if ok else "FAILED")
    print(f"{a.name}: {verdict}; " + ", ".join(f"{r['seconds']} s / {r['peak_tree_rss_mb']} MB" for r in runs)
          + (f"; png sha256 {runs[0]['png_sha256']}" if ok else ""))
    if len(runs) < 2:
        print(f"{a.name}: only {len(runs)} run kept; the determinism check needs two")
        sys.exit(0 if ok else 2)
    sys.exit(0 if same_png else (1 if ok else 2))


if __name__ == "__main__":
    main()
