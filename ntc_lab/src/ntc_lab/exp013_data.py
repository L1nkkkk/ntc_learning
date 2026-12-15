"""Data-only artifacts and independent coverage / accounting checks."""

from __future__ import annotations

import csv
from dataclasses import asdict
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from .exp013_cache import FORMATS, PROFILES
from .exp013_fit import FEATURES, PENALTY, VARIANTS, fit, observed
from .exp013_trace import ARCHES, PINS, ROOT, TRACES, cases, digest, inputs, read_json, save_json

TABLES = ("traffic", "validation", "astc_proxy")
FILES = ("run.json", *(t+".csv" for t in TABLES), "manifest.json")


def protocol(smoke):
    sources = [Path(__file__).with_name(s) for s in (
        "exp013.py", "exp013_cache.py", "exp013_trace.py", "exp013_fit.py", "exp013_data.py")]
    sources.extend([ROOT/"run_exp013.py", ROOT/"requirements-exp013.txt"])
    return dict(experiment="EXP-013", schema=1, smoke=smoke,
                kind="fixture" if smoke else "cpu_simulation",
                inputs=PINS, source_sha256={s.name: digest(s) for s in sources},
                calibration="synthetic_fixture" if smoke else "EXP-012 db2a954, RTX 5060 Ti",
                hardware_astc_measured=False,
                profiles={n: asdict(v) for n, v in PROFILES.items()},
                formats={n: list(v) for n, v in FORMATS.items()},
                share_addresses=list(VARIANTS), model_columns=list(VARIANTS),
                regression_rows=["intercept", *FEATURES], ridge=PENALTY,
                workgroup=[8, 8], mip_alignment=256, passes=["cold", "warm"],
                external_bytes="modelled read-only L2 misses x line size")


def labels(run, smoke):
    if not smoke:
        return observed()
    # Never compare reduced-resolution traces to real high-resolution GPU labels.
    small = {}
    control = {}
    for s, w, h, name, fmt in cases(run, True):
        cell = (s, w, h, name, fmt)
        if s == 256 and fmt in ("rgba8", "bc7_reencoded"):
            small[cell] = {v: 1.02+.04*j+.01*(name == "mixed_25") for j, v in enumerate(VARIANTS)}
        if w == 64 and fmt == "rgba8" and s in (256,4096) and name in ("lod_0.5","random_uv"):
            control[cell] = {"G2": .94}
    return dict(decode=small, working_set=control)


def package(root, meta, tables):
    root.mkdir(parents=True, exist_ok=True)
    save_json(root / "run.json", meta)
    for name, rows in tables.items():
        path = root / (name+".csv")
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
    save_json(root / FILES[-1], dict(rows={k: len(v) for k,v in tables.items()},
                                      sha256={s: digest(root / s) for s in FILES[:-1]}))


def _expect(ok, key):
    if not ok:
        raise ValueError(f"EXP-013 verification failed at {key}")


@lru_cache(maxsize=256)
def horizontal(w, scene):
    """Derive level demand independently, using the fact that LOD depends only on x."""
    pat, lod, k = scene
    x = np.arange(w)
    if pat == 1:
        l = 5*((x.astype(np.float32)+.5)/np.float32(w))
    elif pat in (2,3):
        l = np.where(((x//(8 if pat == 2 else 1)) % 4) < k, 1.5, .5)
    else:
        l = np.full(w, lod)
    frac = l != np.floor(l)
    cross = frac & (np.floor(l).astype(int)%2 == 1)
    groups = cross.reshape(-1,8).sum(axis=1)
    b0 = 2*w+int(frac.sum())+int(((l > 1) & frac).sum())
    return int(cross.sum()), int((groups > 0).sum()), int(((groups > 0) & (groups < 8)).sum()), b0


def validate_traffic(rows, run, smoke):
    expected = {(*k, a, p) for k in cases(run, smoke) for a in ARCHES for p in PROFILES}
    expected.update({(*k[:4], "astc4x4", *k[5:]) for k in expected if k[4] == "bc7_reencoded"})
    shared, geometry, alias = {}, {}, {}
    for row in rows:
        key = tuple(row[k] for k in TRACES)
        _expect(key in expected, ("missing key or duplicate", key))
        expected.remove(key)
        s,w,h,name,fmt,arch,profile = key
        spec = PROFILES[profile]
        pixels, groups = w*h, w*h//64
        cross, active, mixed, b0 = horizontal(w, tuple(run["protocol"]["scenes"][name]))
        samples = h*(b0 if arch == "B0" else 2*w+2*cross)
        bw,bh,unit = FORMATS[fmt]
        levels = [s >> i for i in range(s.bit_length())]
        if arch == "B0":
            levels += levels[1:]
        n = sum(math.ceil(v/bw)*math.ceil(v/bh) for v in levels)
        eq = dict(pixels=pixels, groups=groups, taps=4*samples, bilinear=samples,
                  payload_bytes=unit*n, unit_bytes=unit, cross_pixels=cross*h,
                  cross_groups=active*h//8, mixed_groups=mixed*h//8)
        _expect(all(row[k] == value for k, value in eq.items()), ("sample plan", key))
        ub, gb = row["unique_blocks"], row["group_blocks"]
        ul, gl = row["unique_lines"], row["group_lines"]
        _expect(0 < ul <= ub <= n and ub <= gb <= row["taps"] and ul <= gl <= gb
                and gl >= groups and row["cold_l2_miss"] >= ul, ("footprint", key))
        for phase in ("cold", "warm"):
            m1, m2 = row[phase+"_l1_miss"], row[phase+"_l2_miss"]
            l1, l2 = row[phase+"_l1_hit_rate"], row[phase+"_l2_hit_rate"]
            _expect(0 <= m2 <= m1 <= gl and row[phase+"_dram_read_bytes"] == m2*spec.line
                    and l1 == 1-m1/gl and l2 == (1-m2/m1 if m1 else None), ("cache", phase, key))
        same = key[:-1]
        _expect(shared.setdefault(same, (ub,gb)) == (ub,gb), ("block identity", key))
        geom = (*same, spec.line, spec.layout)
        _expect(geometry.setdefault(geom,(ul,gl)) == (ul,gl), ("line identity", key))
        if fmt in ("astc4x4","bc7_reencoded"):
            values = {k:v for k,v in row.items() if k!="format"}
            _expect(alias.setdefault(key[:4]+key[5:], values) == values, ("BC7 / ASTC 4x4 alias", key))
    _expect(not expected, ("missing configurations", len(expected)))


def _load(root, name, counts):
    with (root / (name+".csv")).open(encoding="utf-8", newline="") as f:
        table = list(csv.DictReader(f))
    _expect(len(table) == counts[name], ("row count", name))
    return table


def verify(root, *, smoke=False):
    manifest = read_json(root / "manifest.json")
    _expect(manifest["sha256"] == {s:digest(root/s) for s in FILES[:-1]}, "checksum")
    meta = read_json(root / "run.json")
    _expect(meta["protocol"] == protocol(smoke), "protocol, code revision or smoke flag")
    run = inputs()
    counts = manifest["rows"]
    traffic = _load(root, "traffic", counts)
    for row in traffic:
        for key, val in row.items():
            if key.endswith("_hit_rate"):
                row[key] = float(val) if val else None
            elif key not in ("scene","format","arch","profile"):
                row[key] = int(val)
    validate_traffic(traffic, run, smoke)
    validation, estimates, models = fit(traffic, labels(run, smoke))
    for name, ref in (("validation", validation), ("astc_proxy", estimates)):
        table = _load(root, name, counts)
        _expect(len(table) == len(ref), ("coverage", name))
        for i, (row, truth) in enumerate(zip(table, ref)):
            _expect(row.keys() == truth.keys(), ("schema", name))
            for k, val in truth.items():
                if isinstance(val, float):
                    _expect(math.isfinite(val) and math.isclose(float(row[k]), val, abs_tol=1e-7),
                            ("calibration", name, i, k))
                else:
                    _expect(row[k] == str(val), (name, i, k))
    _expect(meta["fits"].keys() == models.keys(), "profile list")
    for profile, model in models.items():
        for key in model:
            _expect(np.allclose(meta["fits"][profile][key], model[key], rtol=1e-8, atol=1e-8),
                    ("fit weights", profile, key))
    return counts
