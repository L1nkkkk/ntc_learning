"""Pinned EXP-012 inputs, complete workgroups and resumable CPU replay jobs."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import time

from .exp013_cache import FORMATS, PROFILES, blocks, simulate, surfaces

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "reports/exp012/data"
ASSET = ROOT / "reports/exp009/astc_binaries/stone_paving070_V4_G2_SCA8_6x6"
PINS = {
    "manifest": "4cd0671a5913cafeddacab47654c9c0ed3780b87450f1d3e9b34708279d89f32",
    "shader": "bbc39b143153402f335b7fc596e8586fcc1eafe7b2244ed7e3d097f393d958ee",
    "stone": "547795f5f46e20853d039306b5a1a5d60350000fa7d5a874442bf18f9105103d",
}
LARGE_SCENES = ("lod_0.5", "lod_1.5", "lod_2.5", "ramp", "tiled_50", "mixed_50", "random_uv")
ARCHES = ("B0", "G2")
TRACES = ("side", "width", "height", "scene", "format", "arch", "profile")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha(path.read_text(encoding="utf-8").encode())


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs():
    files = dict(manifest=ARCHIVE / "manifest.json",
                 shader=Path(__file__).with_name("exp012.comp"), stone=ASSET / "manifest.json")
    for name, f in files.items():
        if digest(f) != PINS[name]:
            raise ValueError(f"Wrong pinned {name} at {f}")
    for name, expected in read_json(files["manifest"])["sha256"].items():
        if digest(ARCHIVE / name) != expected:
            raise ValueError(f"Damaged EXP-012 input {name}")
    # Confirm real block dimensions and mip tail offsets using the Stone bitstream.
    payload = 0
    for entry in read_json(files["stone"])["mips"]:
        raw = (ASSET / entry["file"]).read_bytes()
        n = 256 >> entry["mip"]
        if (raw[:7] != bytes.fromhex("13 ab a1 5c 06 06 01") or
                [int.from_bytes(raw[j:j+3], "little") for j in (7, 10, 13)] != [n, n, 1] or
                len(raw)-16 != 16*((n+5)//6)**2):
            raise ValueError(f"Invalid ASTC level {entry['file']}")
        payload += len(raw)-16
    if payload != 16*surfaces(256, False, "astc6x6")[1]:
        raise ValueError("ASTC byte accounting mismatch")
    return read_json(ARCHIVE / "run.json")


def cases(run, smoke):
    """Keys are independent of material, modulation and the order of timed variants."""
    plan = run["protocol"]
    sizes = [(64, 32), (96, 48)] if smoke else plan["resolutions"]
    for side in (256, 1024, 4096):
        for w, h in (sizes if side == 256 else sizes[:1]):
            for name in (plan["scenes"] if side == 256 else LARGE_SCENES):
                for fmt in FORMATS:
                    if fmt != "astc4x4":  # identical addresses to BC7, emitted as an explicit alias
                        yield side, w, h, name, fmt


def progress(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    flag = os.environ.get("NTC_EXP011B_PAUSE_FILE")
    if flag and Path(flag).is_file():
        raise KeyboardInterrupt("Pause requested")


def preflight(run):
    # Independent expected values from counting wrapped X/Y block sets per tile.
    expected = {256: ((5.24676, 3.58935), (6.29401, 6.55451), (5.93031, 2.96515)),
                4096: ((36.6067, 28.5), (24.3506, 35.0963), (13.1926, 6.5963))}
    for side, table in expected.items():
        for i, pair in enumerate(table):
            scene = run["protocol"]["scenes"][f"lod_{i}.5"]
            for dual, target in zip((True, False), pair):
                stats = blocks(side, 1920, 1080, dual, "astc6x6", scene)[0]
                if abs(stats["group_blocks"]/stats["groups"] - target) > .00006:
                    raise ValueError(f"ASTC footprint regression at {side} / {i}.5 / dual={dual}")
    # Compile the remaining kernels once before starting worker threads.
    list(simulate(32, 64, 32, False, "astc6x6", (4, .5, 0)))
    progress("12 ASTC footprint checks passed; Numba cache kernels ready")


def generate(case, run):
    side, w, h, name, fmt = case
    tags = dict(zip(TRACES[:5], case))
    pattern, lod, k = run["protocol"]["scenes"][name]
    rows = []
    for arch in ARCHES:
        for r in simulate(side, w, h, arch == "B0", fmt, (int(pattern), float(lod), int(k))):
            rows.append(dict(**tags, arch=arch, **r))
    return rows


def segment(case, run, folder, fresh):
    path = folder / ("_".join(map(str, case))+".json")
    if path.is_file() and not fresh:
        obj = read_json(path)
        if obj["sha256"] != sha(canonical(obj["rows"])):
            raise ValueError(f"Corrupt trace at {path}. Rerun with --fresh.")
        return obj["rows"], True
    rows = generate(case, run)
    save_json(path, dict(rows=rows, sha256=sha(canonical(rows))))
    return rows, False


def collect(run, args):
    # Bound outstanding work so pause waits only for the jobs already running.
    version = sha(canonical([PINS, digest(Path(__file__)), digest(Path(__file__).with_name("exp013_cache.py"))]))
    folder = args.work / "segments" / version[:16]
    folder.mkdir(parents=True, exist_ok=True)
    plan = list(cases(run, args.smoke))
    queue = iter(plan)
    completed, pending = {}, {}
    started = time.monotonic()
    reused = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        while len(completed) < len(plan):
            while len(pending) < args.jobs:
                key = next(queue, None)
                if key is None:
                    break
                pending[pool.submit(segment, key, run, folder, args.fresh)] = key
            done, _ = wait(pending, timeout=8, return_when=FIRST_COMPLETED)
            if not done:
                progress(f"WAIT {len(completed)}/{len(plan)} active={list(pending.values())}")
            for future in done:
                key = pending.pop(future)
                rows, restored = future.result()
                completed[key] = rows
                reused += int(restored)
                n = len(completed)
                duration = time.monotonic()-started
                eta = duration*(len(plan)-n)/(n-reused) if n > reused else 0
                progress(f"{n}/{len(plan)} {key} saved | reused={reused} elapsed={duration:.0f}s "
                         f"rough ETA={eta:.0f}s")
    ordered = []
    for case in plan:
        rows = completed[case]
        ordered.extend(rows)
        if case[-1] == "bc7_reencoded":
            ordered.extend(dict(row, format="astc4x4") for row in rows)
    return ordered
