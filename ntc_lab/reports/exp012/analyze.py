"""Rebuild the derived EXP-012 tables and figures from the five archived files.

Use python analyze.py after run_exp012.py verify. Requires pandas and numpy,
but no training checkpoints, GPU or OpenGL context. Never writes to data/.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "analysis"
KEY = ["format", "material", "height", "scene"]
V = ["B0", "G2", "G2_beta", "CSCA8", "CSCA8_beta"]
PAIRS = [(v, "B0") for v in V[1:]] + [
    ("G2_beta", "G2"), ("CSCA8_beta", "G2_beta"), ("CSCA8_beta", "CSCA8"), ("CSCA8", "G2")]
FORMATS = ["rgba8", "bc7_reencoded"]


def read():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    for filename, expected in manifest["sha256"].items():
        raw = (DATA / filename).read_text(encoding="utf-8")
        if hashlib.sha256(raw.encode()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {filename}")
    run = json.loads((DATA / "run.json").read_text(encoding="utf-8"))
    if run["smoke"] or run["gl"]["software"] or run["gl"]["formats"] != FORMATS:
        raise ValueError("These figures describe the two-format hardware run only")
    t, q, m = [pd.read_csv(DATA / (name + ".csv")) for name in ("timings", "quality", "models")]
    if (len(t), len(q), len(m)) != (11506, 690, 30):
        raise ValueError("Unexpected archive size")
    t["us"] = t.gpu_ns / t.batch / 1000
    return t, q, m


def paired(wide, a, b):
    # Every row is paired *before* the repeat median. Skip only missing members
    # in sensitivity checks, never drop slow observations from the main estimate.
    return (100 * (wide[a] / wide[b] - 1)).groupby(KEY).median()


def timing(t):
    main = t[t.suite == "decode"].copy()
    wide = main.pivot(index=KEY+["repeat"], columns="variant", values="us")[V]
    if wide.isna().any().any() or not wide.groupby(KEY).size().eq(11).all():
        raise ValueError("Unpaired timing row")
    med = wide.groupby(KEY).median()
    result = med.add_suffix("_us")
    ordered = main.groupby(KEY+["variant"]).us.transform("median")
    main["slow"] = main.us > 1.15 * ordered
    print("Counts >115% of each cell median by execution position")
    print(main.groupby(["height", "order"]).slow.agg(["sum", "size", "mean"]))
    first = wide[wide.index.get_level_values("repeat") != 0]
    lower = wide.groupby(KEY).quantile(.25)
    smooth = med.index.get_level_values("scene") != "random_uv"
    print("Microseconds per full dispatch")
    print(med[smooth].groupby("height").median())
    stats = []
    for a, b in PAIRS:
        name = f"{a}_vs_{b}"
        pct = result[name+"_pct"] = paired(wide, a, b)
        diff = (wide[a]-wide[b]).groupby(KEY).median()
        x = pct[smooth]
        stats.append(dict(pair=name, median_pct=x.median(), q25_pct=x.quantile(.25),
                          q75_pct=x.quantile(.75), faster_cells=int((x < 0).sum()),
                          us1080=diff[smooth].xs(1080, level="height").median(),
                          us1440=diff[smooth].xs(1440, level="height").median(),
                          omit_first_pct=paired(first, a, b)[smooth].median(),
                          lower_quartile_ratio_pct=100*((lower[a]/lower[b])[smooth].median()-1),
                          all_cells_pct=pct.median()))
    pd.DataFrame(stats).to_csv(OUT / "comparisons.csv", index=False, float_format="%.6f")
    result.to_csv(OUT / "paired.csv", float_format="%.6f")
    print("Full decoder cases by scene, unweighted medians")
    print(result[smooth].groupby("scene").median().filter(like="_pct").round(2).to_string())
    print("Random UV cases split by format")
    print(result[~smooth].groupby("format").median().round(3).to_string())
    return result


def diagnostics(t):
    c = t[t.suite == "control"].pivot(index=["format", "scene", "repeat"],
                                        columns=["mode", "variant"], values="us")
    ctrl = c.groupby(["format", "scene"]).median()
    rel = (100*(c.div(c["full", "B0"], axis=0)-1)).groupby(["format", "scene"]).median()
    print("Control medians and paired changes from B0 full")
    print(pd.DataFrame(dict(us=ctrl.median(), pct=rel.median())))
    w = t[t.suite == "working_set"].pivot(index=["side", "scene", "mode", "repeat"],
                                           columns="variant", values="us")
    change = (100*(w.G2/w.B0-1)).groupby(["side", "scene", "mode"])
    work = w.groupby(["side", "scene", "mode"]).median().add_suffix("_us")
    work["G2_vs_B0_pct"] = change.median()
    work["faster_rounds"] = (w.G2 < w.B0).groupby(["side", "scene", "mode"]).sum()
    work.to_csv(OUT / "working_set.csv", float_format="%.6f")
    return work


def quality(q, models):
    key = ["format", "material", "lod"]
    scores = q.pivot(index=key, columns="variant", values="psnr")[V]
    lod = scores.index.get_level_values("lod")
    cross = (lod % 2) > 1
    for v in ("G2", "CSCA8"):
        if not np.allclose(scores[v][~cross], scores[v+"_beta"][~cross], atol=1e-8, rtol=0):
            raise ValueError("Beta changed the output outside the intended spans")
    for field in ("beta12", "beta34"):
        assert models.groupby(["material", "variant"])[field].nunique().max() == 1
    print("Maximum GL check errors", q[["mae", "p99", "max_abs"]].max().to_dict())
    print("Feature bytes and parameter bytes")
    print(models.groupby(["format", "variant"])[["feature_bytes", "params_bytes"]].agg(["min", "max"]))
    cross_rows = q[(q.lod % 2) > 1]
    cols = ["psnr", "normal_deg", "normal_p95", "albedo_psnr", "roughness_psnr"]
    print("Cross-span means")
    print(cross_rows.groupby(["format", "variant"])[cols].mean().round(5).to_string())
    print("Transfer only")
    print(scores[cross].drop("stone_paving070", level="material").groupby("format").mean())
    gains = scores[cross].groupby(["format", "material"]).mean()
    for a, b in PAIRS:
        gains[f"{a}_vs_{b}_db"] = gains[a]-gains[b]
    gains.to_csv(OUT / "cross_material.csv", float_format="%.6f")
    print("Cross-span wins over B0", scores[cross].gt(scores.B0[cross], axis=0).sum().to_dict())
    by_lod = scores.groupby(["format", "lod"]).mean()
    beta = (scores.G2_beta-scores.G2)[cross]
    x = beta.index.get_level_values("lod") % 1
    print("Beta gains by span position")
    print(beta.groupby([beta.index.get_level_values("format"), np.sign(x-.5)]).mean())
    curve = beta.groupby([beta.index.get_level_values("format"), x]).mean()
    return by_lod, curve


def main():
    from figures import draw
    t, q, m = read()
    OUT.mkdir(exist_ok=True)
    draw(OUT, timing(t), diagnostics(t), *quality(q, m))


if __name__ == "__main__":
    main()
