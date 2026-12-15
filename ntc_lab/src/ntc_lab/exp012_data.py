"""EXP-012 raw tables. No aggregation, ranking or report generation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

from .exp010 import _save
from .exp011b_inputs import MATERIALS
from .exp012_bench import LODS, check_error, plan, protocol
from .exp012_gl import FORMAT, SOFTWARE
from .exp012_models import VARIANTS

TABLES = ("models", "quality", "timings")
FILES = ("run.json", *(t + ".csv" for t in TABLES))


def digest(path):
    # Keep checks valid after a Git for Windows CRLF checkout.
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def source_hash():
    here = Path(__file__).resolve().parent
    files = [*sorted(here.glob("exp012*.py")), here / "exp012.comp", here / "exp010_train.py",
             here / "exp008_engine.py", here / "exp009_engine.py", here / "exp011.py"]
    return hashlib.sha256("".join(digest(p) for p in files).encode()).hexdigest()


def package(root, run, parts):
    root.mkdir(parents=True, exist_ok=True)
    _save(root / "run.json", run)
    for table in TABLES:
        dest = root / (table + ".csv")
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, list(parts[0][table][0]), lineterminator="\n")
            writer.writeheader()
            for part in parts:
                writer.writerows(part[table])
        tmp.replace(dest)
    manifest = dict(schema=1, sha256={p: digest(root / p) for p in FILES},
                    rows={t: sum(len(p[t]) for p in parts) for t in TABLES})
    _save(root / "manifest.json", manifest)


def _read(root, name, n):
    with (root / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != n:
        raise ValueError(f"Unexpected row count in {name}")
    return rows


def _finite(row, names):
    values = [float(row[name]) for name in names.split()]
    if not all(map(math.isfinite, values)):
        raise ValueError(f"Non-finite {names}")
    return values


def verify(root, *, smoke=False):
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if meta["schema"] != 1 or meta["sha256"] != {f: digest(root / f) for f in FILES}:
        raise ValueError("EXP-012 data checksum mismatch")
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    if run["smoke"] != smoke or run["experiment"] != "EXP-012" or run["protocol"] != protocol(smoke):
        raise ValueError("Wrong experiment, smoke flag or measurement protocol")
    gpu = run["gl"]
    if not smoke and (gpu["software"] or any(x in gpu["GL_RENDERER"].lower() for x in SOFTWARE)
                      or run["device"] != "cuda" or not run["cuda_gpu"]):
        raise ValueError("A full hardware run is required")
    fmts = gpu["formats"]
    if fmts not in (list(FORMAT), list(FORMAT)[:2]) or (len(fmts) < 3 and not gpu.get("astc_skip")):
        raise ValueError("Missing format or skip reason")
    mats = ("synthetic_mat",) if smoke else MATERIALS
    if set(run["materials"]) != set(mats):
        raise ValueError("Incomplete material set")
    expected = {(m, f, v) for m in mats for f in fmts for v in VARIANTS}
    probes = {(*k, l) for k in expected for l in LODS}
    times, orders = set(), set()
    for m in mats:
        info = run["materials"][m]
        if not smoke and (info["test_uv"] != 4096 or info["fit_uv"] != 8192 or
                          info["settings"]["size"] != 256 or info["settings"]["seed"] != 0 or
                          info["settings"]["train"]["steps"] != 1500):
            raise ValueError(f"Unexpected training or UV budget for {m}")
        if info["fit_seed"] == info["test_seed"]:
            raise ValueError("Overlapping UV seeds")
        for f in fmts:
            for suite, w, h, scene, side, cases in plan(run["protocol"], m, f):
                for r in range(run["protocol"]["repeats"]):
                    key = (m, f, suite, w, h, scene, side or info["settings"]["size"], r)
                    for pos, (v, mode) in enumerate(cases):
                        times.add((*key, v, mode))
                        orders.add((*key, pos))

    def take(keys, key):
        if key not in keys:
            raise ValueError(f"Unexpected or duplicate row {key}")
        keys.remove(key)

    def rows(name):
        return _read(root, name, meta["rows"][name])

    def tags(r):
        return r["material"], r["format"], r["variant"]

    hashes = {}
    for r in rows("models"):
        key = tags(r)
        take(expected, key)
        m, f, v = key
        info = run["materials"][m]
        bpp, b1, b3 = _finite(r, "bpp beta12 beta34")
        if ([b1, b3] != info["beta"][v] or max(abs(b1), abs(b3)) > 1 or
                (not v.endswith("_beta") and (b1 or b3))):
            raise ValueError(f"Incorrect beta {key}")
        size = info["settings"]["size"]
        params = 18*info["channels"] + 16*int(v.startswith("CSCA8")) + 4*int(v.endswith("_beta"))
        feature = int(r["feature_bytes"])
        count = 2 if v == "B0" else 1
        if (int(r["textures"]) != count or int(r["params_bytes"]) != params or feature <= 0
                or not math.isclose(bpp, 8*(feature+params)/(size*size))):
            raise ValueError(f"Invalid payload {key}")
        base = (m, f, v.removesuffix("_beta"))
        if hashes.setdefault(base, r["texture_sha256"]) != r["texture_sha256"]:
            raise ValueError(f"Different textures within a beta pair {base}")
    for r in rows("quality"):
        take(probes, (*tags(r), float(r["lod"])))
        if int(r["uv"]) != run["materials"][r["material"]]["test_uv"]:
            raise ValueError("Incorrect UV count")
        check_error(*_finite(r, "mae p99"))
        _finite(r, "max_abs psnr mse normal_deg normal_p95 albedo_psnr roughness_psnr")
    for r in rows("timings"):
        key = (r["material"], r["format"], r["suite"], int(r["width"]), int(r["height"]),
               r["scene"], int(r["side"]), int(r["repeat"]))
        take(times, (*key, r["variant"], r["mode"]))
        take(orders, (*key, int(r["order"])))
        if int(r["batch"]) != run["protocol"]["batch"] or not 1 < int(r["gpu_ns"]) < 10**10:
            raise ValueError(f"Invalid GPU timing {key}")
    if expected or probes or times or orders:
        raise ValueError(f"Incomplete tables: models={len(expected)} quality={len(probes)} timings={len(times)}")
    return meta["rows"]
