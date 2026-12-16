"""Reproduce EXP-014 report tables and static figures from the committed measurements."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd

from figures import draw

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis"
sys.path.insert(0, str(ROOT.parent))
from exp013.analyze import axis_count

BC7 = "bc7_reencoded"
VARIANTS = ["B0", "G2", "G2_beta", "D1", "D1_bias"]
CASES = ["material", "format", "side", "height", "scene", "mode"]
COMPARISONS = [("G2", "B0"), ("D1", "B0"), ("D1", "G2"), ("G2_beta", "B0"),
               ("D1_bias", "B0"), ("D1_bias", "D1"), ("D1_bias", "G2_beta"), ("G2_beta", "G2")]
QUALITY = ["psnr", "normal_deg", "normal_p95", "albedo_psnr", "roughness_psnr"]


def read_archive(exp):
    data = ROOT.parent / exp / "data"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        if sha256((data / name).read_text(encoding="utf-8").encode()).hexdigest() != expected:
            raise ValueError(f"Archive checksum mismatch in {exp}/{name}")
    tables = {}
    for name, count in manifest["rows"].items():
        frame = pd.read_csv(data / f"{name}.csv")
        if len(frame) != count:
            raise ValueError(f"Row count mismatch in {exp}/{name}")
        tables[name] = frame
    run = json.loads((data / "run.json").read_text(encoding="utf-8"))
    return run, tables


def audit(run, data):
    if run["smoke"] or {k: len(v) for k, v in data.items()} != {
        "models": 45, "quality": 1845, "timings": 15432,
    }:
        raise ValueError("Expected the full dual-format EXP-014 archive")
    old, prev = read_archive("exp012")
    for mat, info in run["materials"].items():
        baseline = old["materials"][mat]
        if any(info[k] != baseline[k] for k in ["test_seed", "fit_seed", "settings"]) or (
                info["beta"] != baseline["beta"]["G2_beta"]):
            raise ValueError(f"Changed controls for {mat}")
        for v in ("B0", "G2"):
            if info["backbones"][v]["sha256"] != baseline["model_sha256"][v]:
                raise ValueError(f"Changed backbone {mat}/{v}")
    for table, cols, metrics, n in [
        ("models", [], ["texture_sha256"], 18),
        ("quality", ["lod"], ["psnr", "normal_deg", "roughness_psnr", "albedo_psnr"], 414),
    ]:
        both = data[table].merge(prev[table], on=["material", "format", "variant"] + cols,
                                 validate="one_to_one", suffixes=("", "_prev"))
        if len(both) != n or not all(both[k].equals(both[k + "_prev"]) for k in metrics):
            raise ValueError(f"EXP-012 {table} did not reproduce")
    q = data["quality"]
    endpoints = q[q.lod.mod(1).eq(0)].pivot(index=["format", "material", "lod"],
                                            columns="variant", values=QUALITY)
    for value in QUALITY:
        if not endpoints[value]["G2"].equals(endpoints[value]["G2_beta"]):
            raise ValueError(f"Beta changed integer endpoints for {value}")
    gl = q.query("backend == 'gl'")
    print("EXP-012 matched: 6 model states, 18 texture records, 414 quality records")
    print("GL maxima:", gl[["mae", "p99", "max_abs"]].max().to_dict())


def write(name, frame):
    frame.to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n", float_format="%.10g" if name == "spans" else "%.6f")
    print(name, len(frame))


def timings(raw):
    """Ratios are computed within a repeat before any reduction. No outlier exclusion."""
    t = raw.assign(us=raw.gpu_ns / raw.batch / 1000)
    cells = {}
    for suite, group in t.groupby("suite"):
        records = []
        for key, rows in group.groupby(CASES):
            x = rows.pivot(index="repeat", columns="variant", values="us").sort_index()
            if x.isna().any().any() or not (x > 0).all().all():
                raise ValueError(f"Unpaired or invalid measurements for {key}")
            result = dict(zip(CASES, key), n=len(x))
            for v in x:
                result[v + "_us"] = x[v].median()
            for v, base in COMPARISONS:
                if v not in x:
                    continue
                name = f"{v}_vs_{base}"
                p = 100 * (x[v] / x[base] - 1)
                result[name + "_pct"] = p.median()
                if suite == "working_set" and v == "D1":
                    result[name + "_wins"] = (p < 0).sum()
                    result[name + "_q25_pct"] = p.quantile(.25)
                    result[name + "_q75_pct"] = p.quantile(.75)
                    result[name + "_skip_first_pct"] = p.iloc[1:].median()
                    result[name + "_lower_quartiles_pct"] = 100 * (x[v].quantile(.25) /
                                                                   x[base].quantile(.25) - 1)
            records.append(result)
        cells[suite] = pd.DataFrame(records)
        write(suite, cells[suite])

    center = t.groupby(["suite", *CASES, "variant"]).us.transform("median")
    positions = t.assign(spike=t.us > 1.15 * center).groupby(["suite", "height", "order"])
    summary = positions.spike.agg(["size", "sum", "mean"]).reset_index()
    write("position", summary.rename(columns={"sum": "above_115pct", "mean": "fraction"}))

    trained = cells["trained"]
    trained = trained.assign(family=trained.scene.str.split("_").str[0])
    cont = trained[trained.scene != "random_uv"]
    combined = pd.concat([trained, cont.assign(family="continuous")])
    fields = [c for c in cont.columns if c.endswith("_pct")]
    grouped = combined.groupby(["format", "family"])[fields]
    summary = grouped.median()
    summary.insert(0, "conditions", grouped.size())
    write("trained_summary", summary.reset_index())
    layout = trained[trained.family.isin(["tiled", "mixed"])].copy()
    layout["cross_pct"] = layout.scene.str.split("_").str[-1].astype(int)
    layout = layout.pivot(index=["format", "material", "height", "cross_pct"],
                          columns="family", values="D1_bias_vs_D1_pct")
    layout["difference_pp"] = layout.mixed - layout.tiled
    write("bias_layout", layout.reset_index())
    print("Larger bias overhead in mixed layout")
    print(layout.difference_pp.gt(0).groupby("format").sum().to_dict())
    print("Median paired difference (pp):", layout.difference_pp.groupby("format").median().to_dict())
    bc = cont[cont.format == BC7]
    print("Trained BC7 median dispatch times in us by output height")
    print(bc.groupby("height")[[c for c in bc.columns if c.endswith("_us")]].median())
    print("Trained BC7 faster conditions:", (bc[fields] < 0).sum().to_dict())
    return cells["working_set"]


def quality(q, models):
    """There are equal material, LOD and UV counts. Average dB values, not pooled MSE."""
    by_lod = q.pivot(index=["format", "material", "lod"], columns="variant", values="psnr")
    lod = by_lod.groupby(["format", "lod"])[VARIANTS].mean()
    write("lod_psnr", lod.reset_index())
    records = []
    for keys, df in q.groupby(["format", "material", "variant"]):
        for level in range(5):
            block = df[(df.lod > level) & (df.lod <= level + 1)]
            inner = block[block.lod < level + 1]
            if len(block) != 8 or len(inner) != 7 or not block.step_gt_mse.sum() > 0:
                raise ValueError((keys, level))
            records.append(dict(format=keys[0], material=keys[1], variant=keys[2], start=level,
                                inner_psnr=inner.psnr.mean(), end_psnr=block[block.lod == level+1].psnr.item(),
                                sum_step_error=block.step_error_mse.sum(), sum_step_gt=block.step_gt_mse.sum(),
                                step_ratio=block.step_error_mse.sum() / block.step_gt_mse.sum()))
    spans = pd.DataFrame(records)
    write("spans", spans)
    cross = spans[spans.start.isin([1, 3])]
    ratio = cross.pivot(index=["format", "material", "start"], columns="variant", values="step_ratio")
    print("Cross-interval pairs with larger step ratio after beta:",
          (ratio.G2_beta > ratio.G2).groupby("format").sum().to_dict())
    print("Cross-interval mean step ratio")
    print(cross.groupby(["format", "variant"]).step_ratio.mean().unstack().round(4))
    print("Cross-interval mean PSNR")
    print(cross.groupby(["format", "variant"]).inner_psnr.mean().unstack().round(4))

    group = ["format", "variant"]
    metrics = q.groupby(group)[QUALITY].mean()
    for label, mask in {"lod0": q.lod.eq(0), "integer": q.lod.mod(1).eq(0),
                        "inner": q.lod.mod(1).ne(0),
                        "cross_inner": q.lod.mod(1).ne(0) & q.lod.astype(int).isin([1, 3])}.items():
        metrics = metrics.join(q[mask].groupby(group)[QUALITY].mean().add_prefix(label + "_"))
    metrics = metrics.join(models.groupby(group)[["feature_bytes", "params_bytes", "bpp"]].mean())
    write("quality_summary", metrics.reset_index())
    for a, b in COMPARISONS:
        gap = by_lod[a] - by_lod[b]
        print(a, b, "positive PSNR counts:", (gap > 0).groupby("format").sum().to_dict())
    return lod


def layer_ids(arch, i):
    """Open interval i..i+1. Distinct absolute mip levels, keeping B0 chains separate."""
    if arch == "B0":
        return {("A", i), ("A", i+1), ("B", max(1, i)), ("B", i+1)}
    if arch == "G2":
        start = i - i % 2
        return {("A", j) for j in range(start, i + 2 + i % 2)}
    if arch == "D1":
        return {("A", j) for j in range(i, i + 3)}
    raise ValueError(arch)


def distinct_blocks(arch, side, block, scene):
    """An address-set calculation, independent of caches. LOD depends only on x here."""
    cols = defaultdict(list)
    for x in range(1920):
        if scene == "ramp":
            i = x // 384
        elif scene in ("tiled_50", "mixed_50"):
            i = int(((x // 8 if scene == "tiled_50" else x) % 4) < 2)
        else:
            i = int(float(scene.removeprefix("lod_")))
        for key in layer_ids(arch, i):
            cols[key].append(x)
    total = 0
    for (_, level), xs in cols.items():
        n = side >> level
        total += axis_count(1920, n, block, xs) * axis_count(1080, n, block, range(1080))
    return total


def footprints(work):
    """Cross-check every analytical control against EXP-013. No random UV or timing fit."""
    _, archive = read_archive("exp013")
    replay = archive["traffic"].query("profile=='ref' and height==1080")
    lookup = replay.set_index(["format", "side", "scene", "arch"]).unique_blocks
    d1 = pd.read_csv(ROOT.parent / "exp013/analysis/d1_replay.csv")
    d1 = d1[d1.profile == "ref"].set_index("scene").unique_blocks
    records = []
    scenes = sorted(set(work.scene) - {"random_uv"})
    checks = 0
    for fmt, block, unit in (("rgba8", 1, 4), (BC7, 4, 16), ("astc6x6", 6, 16)):
        for side in (256, 1024, 4096):
            for scene in scenes:
                row = dict(format=fmt, side=side, height=1080, scene=scene)
                for arch in ("B0", "G2", "D1"):
                    count = distinct_blocks(arch, side, block, scene)
                    if arch != "D1" or (fmt == "astc6x6" and side == 4096):
                        target = d1[scene] if arch == "D1" else lookup[fmt, side, scene, arch]
                        if count != target:
                            raise ValueError(f"Block mismatch {row}/{arch}: {count} != {target}")
                        checks += 1
                    row[arch + "_unique_units"] = count
                    row[arch + "_mib"] = unit * count / 2**20
                records.append(row)
    print("EXP-013 block counts matched:", checks)
    write("footprint", pd.DataFrame(records))


def main():
    run, data = read_archive("exp014")
    audit(run, data)
    OUT.mkdir(exist_ok=True)
    work = timings(data["timings"])
    lod = quality(data["quality"], data["models"])
    footprints(work)
    draw(OUT, work, lod.loc[BC7])


if __name__ == "__main__":
    main()
