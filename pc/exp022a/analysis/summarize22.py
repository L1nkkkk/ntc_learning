"""Rebuild the EXP-022A tables and optional standalone report using Python 3.10+."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from math import log10
from pathlib import Path
from statistics import mean, median, quantiles

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OLD = HERE.parents[1] / "exp021b/data"
RECEIPT = "6ec9f1758dab23873d2efda254915134ff18f4ccaea9f3bf29671cd914be94c7"
TRACKS = {1: ("pull", "pan", "ground", "glint"), 4: ("ground", "glint")}
ARMS = {1: tuple(f"V{i}" for i in range(8)), 4: ("V0", "V1", "V8")}
CLOCKS = ("wall", "gpu", "cpu")
PCTS = (50, 95, 99)
ROUNDS = range(12)
PAIRS = {1: [(a, "V0") for a in ARMS[1][1:]] + [(a, "V1") for a in ARMS[1][2:]]
         + [("V4", "V2"), ("V4", "V3"), ("V6", "V4"), ("V6", "V2"), ("V7", "V6")],
         4: [("V1", "V0"), ("V8", "V0"), ("V8", "V1")]}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(obj):
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    return hashlib.sha256(blob.encode()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def read_archive():
    m = load(DATA / "manifest.json")
    require(sha(m) == RECEIPT and m["run"]["smoke"] is False, "Wrong EXP-022A archive")
    data = {k: load(DATA / (k + ".json")) for k in m["raw"]}
    require(m["raw"] == {k: sha(v) for k, v in data.items()}, "Archive checksum")
    parent = m["run"]["parent"]
    for stage in ("b4", "b3"):
        info = load(OLD / stage / "manifest.json")
        data[stage] = load(OLD / stage / "raw.json")
        require(sha(info) == parent and sha(data[stage]) == info["raw"], "Wrong " + stage)
        parent = info["parent"]
    return m["run"], data


def rates(x, y):
    """x is the candidate. Pair by round before reducing."""
    require(len(x) == len(y) and min(y) > 0, "Pair dimensions or denominator")
    d = [a - b for a, b in zip(x, y)]
    q1, mid, q3 = quantiles(d, n=4, method="inclusive")
    return dict(test_ms=median(x), base_ms=median(y), delta_ms=mid,
                q1_ms=q1, q3_ms=q3, delta_pct=median(100 * v / b for v, b in zip(d, y)),
                faster=sum(v < 0 for v in d), ties=d.count(0), n=len(d))


def viewport_runs(timings):
    require(len(timings) == 132, "Timing count")
    runs, cameras = {}, {}
    positions = defaultdict(int)
    for r in timings:
        af, arm, i = r["af"], r["arm"], r["round"]
        pos = positions[af, i]
        positions[af, i] += 1
        for k, block in r["info"]["tracks"].items():
            view = (block["view_hash"], block["path_hash"])
            require(cameras.setdefault(k, view) == view, "Changed camera path")
            require(block["effective_count"] == len(block["times"]) == 300, "Missing frames")
            row = dict(af=af, track=k, arm=arm, run=i+1, position=pos+1)
            for clock, values in zip(CLOCKS, zip(*block["times"])):
                cuts = quantiles(values, n=100, method="inclusive")
                for pct in PCTS:
                    row[f"{clock}{pct}"] = cuts[pct-1]
                if clock == "gpu":
                    row["gpu_mean"] = mean(values)
            runs[af, arm, k, i] = row
    require(len(runs) == 456, "Missing track or duplicate")
    return runs


def reduction(rows):
    return mean(median(v) for v in rows)


def drop_block(ds):
    """Sensitivity only. Omit the same forward/reverse schedule pair on all tracks."""
    require(all(len(d) == 12 for d in ds), "Need six paired blocks")
    values = [reduction([d[:j] + d[j+2:] for d in ds]) for j in range(0, 12, 2)]
    return min(values), max(values)


def viewport_tables(runs):
    table, summary = [], []
    for af, pairs in PAIRS.items():
        for test, base in pairs:
            sub = []
            ds = []
            def seq(arm, k, field):
                return [runs[af, arm, k, i][field] for i in ROUNDS]
            for k in TRACKS[af]:
                first = [a < b for a, b in zip(seq(test, k, "position"), seq(base, k, "position"))]
                require(sum(first) == 6 and all(first[i] != first[i+1] for i in range(0, 12, 2)),
                        "Unbalanced order")
                def compare(field):
                    x, y = seq(test, k, field), seq(base, k, field)
                    return rates(x, y), [a-b for a, b in zip(x, y)]
                stats, d = compare("gpu50")
                ds.append(d)
                row = dict(af=af, test=test, base=base, track=k, **stats,
                           below_010=sum(v < .1 for v in d), max_ms=max(d))
                for early, name in [(True, "first"), (False, "last")]:
                    sample = [v for v, e in zip(d, first) if e == early]
                    row[name+"_ms"] = median(sample)
                    row[name+"_wins"] = sum(v < 0 for v in sample)
                for field in ("gpu95", "gpu99", "gpu_mean", "wall50", "cpu50"):
                    out, _ = compare(field)
                    row[field+"_delta_ms"] = out["delta_ms"]
                    row[field+"_wins"] = out["faster"]
                sub.append(row)
            table.extend(sub)
            lo, hi = drop_block(ds)
            grouped = dict(af=af, test=test, base=base, omit_pair_min_ms=lo, omit_pair_max_ms=hi)
            for field in sub[0]:
                if field in ("af", "test", "base", "track"):
                    continue
                values = [x[field] for x in sub]
                if field in ("faster", "ties", "n", "below_010") or field.endswith("_wins"):
                    grouped[field] = sum(values)
                elif field == "max_ms":
                    grouped[field] = max(values)
                elif field not in ("q1_ms", "q3_ms"):
                    grouped[field] = mean(values)
            summary.append(grouped)
    return table, summary


def db(mse):
    return -10 * log10(max(mse, 1e-12))


def quality_tables(clips, old):
    previous = {r["key"]: r["arms"] for r in old}
    quality, coverage, af4 = [], [], []
    for clip in clips:
        k, af, arms = clip["track"], clip["af"], clip["arms"]
        prev = previous.get(f"native-{k}-af{af}")
        cov = arms["mask"]["coverage"]
        def total(key):
            return sum(x[key] for x in cov)
        pixels = total("target")
        record = dict(af=af, track=k, target_pct=100*pixels/(len(cov)*2560*1440),
                      zero_pct=100*total("zero")/pixels, inner01_pct=100*total("fractional01")/pixels,
                      mixed_tile_pct=100*total("mixed")/total("tiles"))
        if prev:
            for a, b in [("V0", "B0"), ("V1", "G2"), ("reference", "reference")]:
                hashes = [f["sha256"] for f in prev[b]["frames"]]
                require(hashes == arms[a]["hashes"], "Changed B4 frame")
        record["matches_b4"] = 120 if prev else None
        coverage.append(record)
        for a, r in arms.items():
            if a == "mask":
                continue
            require(len(r["hashes"]) == 120 and all(x != y for x, y in zip(r["hashes"], r["hashes"][1:])),
                    "Repeated or missing frame")
            if "frames" not in r:
                continue
            frames = r["frames"]
            require([f["reference"] for f in frames] == arms[r["against"]]["hashes"], "Pairing")
            row = dict(af=af, track=k, arm=a, against=r["against"],
                       target_db=db(mean(f["target_mse"] for f in frames)),
                       full_db=db(mean(f["mse"] for f in frames)), jod=r["jod"],
                       identical=sum(f["reference"] == f["sha256"] for f in frames))
            if a.startswith("V"):
                for b in ("V0", "V1"):
                    baseline = arms[b]
                    ref = baseline["frames"]
                    label = b.lower()
                    delta = [f["target_psnr"]-g["target_psnr"] for f, g in zip(frames, ref)]
                    row["delta_db_"+label] = row["target_db"]-db(mean(f["target_mse"] for f in ref))
                    row["delta_jod_"+label] = r["jod"]-baseline["jod"]
                    row["better_frames_"+label] = sum(v > 0 for v in delta)
                    row["worst_delta_"+label] = min(delta)
                    row["worst_index_"+label] = delta.index(min(delta))
                row["identical_v1"] = sum(x == y for x, y in zip(r["hashes"], arms["V1"]["hashes"]))
                if "vs_v1" in r:
                    row["direct_v1_db"] = db(mean(f["target_mse"] for f in r["vs_v1"]))
                    if a == "V8":
                        for i, f in enumerate(frames):
                            af4.append(dict(track=k, frame=i, delta_v1_db=f["target_psnr"]-arms["V1"]["frames"][i]["target_psnr"],
                                            delta_v0_db=f["target_psnr"]-arms["V0"]["frames"][i]["target_psnr"],
                                            direct_db=r["vs_v1"][i]["target_psnr"]))
            quality.append(row)
    return quality, coverage, af4


def rd_tables(probes, protocol):
    pairs = PAIRS[1] + [("V9", "V4")]
    timings, aggregate, numeric = [], [], []
    patterns = protocol["patterns"]
    for rec in probes:
        require(rec["half_feature"] and len(rec["timings"]) == 810, "Incomplete RD")
        name = rec["material"]
        times = {(i, j, a): ns/1e6 for i, j, a, ns in rec["timings"]}
        for j, pat in enumerate(patterns, 1):
            durations = {a: [times[i, j, a] for i in range(18)] for a in protocol["rd"]}
            for u, b in pairs:
                timings.append(dict(material=name, pattern=pat, test=u, base=b,
                                    **rates(durations[u], durations[b])))
    for u, b in pairs:
        for pat in patterns:
            subset = [r for r in timings if (r["test"], r["base"], r["pattern"]) == (u, b, pat)]
            require(len(subset) == 6, "RD material count")
            row = dict(test=u, base=b, pattern=pat)
            for key in ("test_ms", "base_ms", "delta_ms", "delta_pct", "faster", "ties", "n"):
                row[key] = (sum if key in ("faster", "ties", "n") else mean)(s[key] for s in subset)
            row["fast_materials"] = sum(s["delta_ms"] < 0 for s in subset)
            row["min_delta_ms"] = min(s["delta_ms"] for s in subset)
            row["max_delta_ms"] = max(s["delta_ms"] for s in subset)
            aggregate.append(row)
    for a in protocol["rd"]:
        rows = [(r["material"], r["arms"][a]) for r in probes]
        all_errors = [(e["peak"], e["lod"], key, e["p99"], e["mae"]) for key, r in rows for e in r["errors"]]
        require(len(all_errors) == 246 and len({r["spirv"]["sha"] for _, r in rows}) == 1, "RD grid")
        maximum, lod, name = max(all_errors)[:3]
        numeric.append(dict(arm=a, against=rows[0][1]["against"], half_ops=rows[0][1]["spirv"]["half_ops"],
                            mae=mean(e[4] for e in all_errors), max_mae=max(e[4] for e in all_errors),
                            max_p99=max(e[3] for e in all_errors), peak=maximum,
                            worst_material=name if maximum else None, worst_lod=lod if maximum else None,
                            equal_v1_materials=sum(r["arms"][a]["values_sha"] == r["arms"]["V1"]["values_sha"]
                                                   for r in probes)))
    return timings, aggregate, numeric


def memory(meta, timings, b3):
    models = {r["model"]["id"]: r["model"] for r in b3["models"]}
    rows = []
    for af, arms in ARMS.items():
        for arm in arms:
            arch = "B0" if arm == "V0" else "G2"
            items = [models[m["ids"][arch]] for m in meta["materials"].values()]
            require(all(m["grid"] == m["side"] and m["arch"] == arch for m in items), "Model identity")
            parts = {k: sum(m[k] for m in items) for k in ("bc7", "fp16", "tail")}
            samples = [r["info"] for r in timings if r["af"] == af and r["arm"] == arm]
            buffers = {sum(m["uniform_bytes"] for m in r["materials"].values()) for r in samples}
            require(len(buffers) == 1, "Changing uniforms")
            row = dict(af=af, arm=arm, **parts, payload_bytes=sum(parts.values()), runtime_uniform_bytes=buffers.pop())
            for key in ("texture_bytes", "video_bytes"):
                vals = [r[key] for r in samples]
                row[key] = int(median(vals))
                row[key+"_min"] = min(vals)
                row[key+"_max"] = max(vals)
            rows.append(row)
    return rows


def analyze():
    meta, data = read_archive()
    runs = viewport_runs(data["timings"])
    viewport, summary = viewport_tables(runs)
    quality, coverage, af4 = quality_tables(data["quality"], data["b4"]["clips"])
    detail, rd, errors = rd_tables(data["probes"], meta["protocol"])
    mem = memory(meta, data["timings"], data["b3"])
    return dict(summary=summary, viewport=viewport, runs=list(runs.values()), quality=quality,
                coverage=coverage, af4_frames=af4, rd=rd, rd_material=detail, errors=errors, memory=mem)


def render(tables):
    view = {k: tables[k] for k in ("summary", "viewport", "af4_frames", "rd", "coverage")}
    view["runs"] = [[r[k] for k in ("af", "arm", "track", "run", "gpu50", "gpu95", "gpu99", "position")]
                    for r in tables["runs"]]
    view["quality"] = [r for r in tables["quality"] if r["arm"].startswith("V")]
    template = (HERE / "viewer.html").read_text("utf8")
    payload = json.dumps(view, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return template.replace("/*DATA*/null", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--html", type=Path, help="Optional portable copy with the data embedded")
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    tables = analyze()
    for name, rows in tables.items():
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (opts.out / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in row.items()})
        print(name, len(rows))
    if opts.html:
        opts.html.parent.mkdir(parents=True, exist_ok=True)
        opts.html.write_text(render(tables), encoding="utf8")
        print(opts.html)


if __name__ == "__main__":
    main()
