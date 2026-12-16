"""Offline EXP-015 analysis. Needs pandas and numpy, no training, GL or CUDA."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from figures import draw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "analysis"
STAGES = ["float", "u8", "bc7", "bc7_refit"]
SPECS = [("BCn", "packed")] + [(a, s) for a in ("B0", "G2") for s in STAGES]
KEY = ["material", "arch", "stage"]
FINAL = "bc7_refit"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def archive(folder, tables):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        check(digest(folder / name) == expected, f"Checksum mismatch for {folder}/{name}")
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    check(not run["smoke"], "Expected production results")
    data = {}
    for name in tables:
        frame = pd.read_csv(folder / (name + ".csv"), float_precision="round_trip")
        check(len(frame) == manifest["rows"][name], f"Incomplete {name}")
        data[name] = frame
    return run, data


def save(name, frame):
    frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
    print(name, len(frame))
    return frame


def audit(r, q, m, d, b, previous):
    check(digest(HERE / "run_exp015.py") == r["runner_sha256"], "Runner hash mismatch")
    check([len(x) for x in (m, q, d, b)] == [27, 1107, 228, 414], "Wrong archive")
    old = previous["materials"]
    check(set(r["materials"]) == set(old) == set(q.material), "Unexpected materials")
    for key, v in r["materials"].items():
        check(v["tensor_sha256"] == old[key]["settings"]["tensor_sha256"] and
              all(v[field] == old[key][field] for field in ("fit_seed", "test_seed", "channels")),
              f"EXP-014 material or UV protocol mismatch for {key}")
    check(not q.duplicated(KEY + ["lod"]).any() and not m.duplicated(KEY).any(), "Duplicate cell")
    check(q.groupby(KEY).size().eq(41).all() and set(q.lod) == set(np.arange(41)/8), "Bad LOD grid")
    check(np.allclose(-10*np.log10(q.mse.clip(lower=1e-12)), q.psnr, atol=1e-10, rtol=0), "PSNR")
    check(d.residual.abs().max() < 1e-11, "Endpoint decomposition identity failed")
    err = d.endpoint_mse - d.floor_mse - d.extra_mse
    check(err.abs().max() < 1e-11 and d.groupby(["material", "start", "attribute"]).floor_mse.nunique()
          .eq(1).all(), "Inconsistent sharing floor")
    for (material, arch), rows in m[m.arch != "BCn"].groupby(["material", "arch"]):
        x = rows.set_index("stage")
        check(x.loc[STAGES[:3], "decoder_hash"].nunique() == 1 and
              x.at["bc7", "payload_hash"] == x.at[FINAL, "payload_hash"], f"Unmatched {material}/{arch}")
    print("GL check count, peak MAE, peak p99, max absolute dB change",
          q.gl_psnr.count(), q.gl_mae.max(), q.gl_p99.max(), (q.gl_psnr-q.psnr).abs().max())


def aggregate(q, m):
    quality = q.merge(m[KEY + ["feature_bytes", "params_bytes", "bpp"]], on=KEY, validate="many_to_one")
    recs = []
    for (arch, stage) in SPECS:
        case = quality[(quality.arch == arch) & (quality.stage == stage)]
        for mat, frame in [("mean", case), *case.groupby("material")]:
            inner = frame.lod.mod(1).ne(0)
            cross = frame.lod.astype(int).isin([1, 3])
            masks = {"lod0": frame.lod.eq(0), "integer": ~inner, "inner": inner,
                     "within": inner & ~cross, "cross": inner & cross}
            rec = dict(material=mat, arch=arch, stage=stage, points=len(frame))
            for col in ("feature_bytes", "params_bytes", "bpp", "psnr", "gl_psnr", "mse",
                        "normal_ang_mean", "normal_ang_p95", "albedo_psnr", "roughness_psnr"):
                rec[col] = frame[col].mean()
            for label, mask in masks.items():
                rec[label + "_psnr"] = frame.loc[mask, "psnr"].mean()
            recs.append(rec)
    summary = save("quality_summary", pd.DataFrame(recs))
    out = summary[summary.material == "mean"].set_index(["arch", "stage"])
    print(out[["psnr", "lod0_psnr", "inner_psnr", "bpp"]].round(4).to_string())
    ps = q.pivot(index=["material", "lod"], columns=["arch", "stage"], values="psnr")
    lod = ps.groupby("lod").mean().loc[:, SPECS]
    lod.columns = [f"{a}_{s}" for a, s in lod.columns]
    for stage in STAGES:
        lod["gap_" + stage] = lod["B0_" + stage] - lod["G2_" + stage]
    save("lod", lod.reset_index())

    rows = []
    comparisons = [((a, src), (a, dest)) for a in ("B0", "G2")
                   for src, dest in [*zip(STAGES, STAGES[1:]), ("float", FINAL)]]
    comparisons += [(("B0", s), ("G2", s)) for s in STAGES] + [(("B0", FINAL), ("G2", "float"))]
    for ref, candidate in comparisons:
        delta = ps[candidate] - ps[ref]
        for mat, x in [("mean", delta), *delta.groupby(level="material")]:
            lv = x.index.get_level_values("lod")
            rows.append(dict(material=mat, reference="_".join(ref), candidate="_".join(candidate),
                             points=len(x), wins=int((x > 0).sum()), mean_db=x.mean(),
                             lod0_db=x[lv == 0].mean(), inner_db=x[lv % 1 != 0].mean(),
                             min_db=x.min(), max_db=x.max()))
    save("paired_changes", pd.DataFrame(rows))
    return lod


def endpoint_summary(q, d):
    """Compare *paired arithmetic MSEs*, not an average of PSNRs or fractions."""
    ints = q[q.lod.mod(1).eq(0)].copy()
    ints["start"] = ints.lod.astype(int) // 2 * 2
    keys = ["material", "stage", "start"]
    baseline = ints[ints.arch.isin(["B0", "G2"])].groupby(keys + ["arch"]).mse.mean().unstack()
    detail = d[d.attribute == "all"].merge(baseline.reset_index(), on=keys, validate="one_to_one")
    check(np.allclose(detail.G2, detail.endpoint_mse, rtol=1e-5, atol=1e-11), "MSE mismatch")
    rows = []
    for st in STAGES:
        frame = detail[detail.stage == st]
        for mat, s in [("all", frame), *frame.groupby("material")]:
            for start, t in [("all", s), *s.groupby("start")]:
                err, low, extra, b0 = t[["endpoint_mse", "floor_mse", "extra_mse", "B0"]].mean()
                rows.append(dict(stage=st, material=mat, start=start, pairs=len(t), b0_mse=b0,
                                 g2_mse=err, floor_mse=low, extra_mse=extra,
                                 floor_pct=100*low/err, mean_individual_pct=100*(t.floor_mse/t.endpoint_mse).mean(),
                                 floor_above_b0=int((t.floor_mse > t.B0).sum()),
                                 extra_reduction_to_match_pct=100*(err-b0)/extra))
    result = save("endpoints", pd.DataFrame(rows))
    overall = result[(result.material == "all") & (result.start == "all")].set_index("stage")
    print(overall.round(8).to_string())
    return overall


def contributions(run, q, d):
    """Add up all 41-point differences after normalizing by each material's channel count."""
    props = ["albedo", "normal", "ao", "height", "roughness", "metalness"]
    data = q[q.stage == FINAL]
    by_map = []
    for (mat, arch), x in data.groupby(["material", "arch"]):
        meta = run["materials"][mat]
        values = {}
        for p in props:
            lo, hi = meta["maps"].get(p, (0, 0))
            # An absent channel carries no *contribution* to the total. It has no PSNR.
            values[p] = x[p+"_mse"].mean() * (hi-lo) / meta["channels"] if hi > lo else 0.
        check(abs(sum(values.values()) - x.mse.mean()) < 1e-9, "Per-attribute total mismatch")
        by_map.append(dict(material=mat, arch=arch, **values))
    agg = pd.DataFrame(by_map).set_index(["material", "arch"])
    gap = agg.xs("G2", level="arch") - agg.xs("B0", level="arch")
    gap.loc["mean"] = gap.mean()
    rows = []
    for mat, v in gap.iterrows():
        for prop in props:
            scope = data if mat == "mean" else data[data.material == mat]
            sel = d[d.attribute == prop]
            if mat != "mean":
                sel = sel[sel.material == mat]
            if sel.empty:
                continue
            row = dict(material=mat, attribute=prop, materials=sel.material.nunique(),
                       delta_mse_contribution=v[prop], gap_pct=100*v[prop]/v.sum())
            for arch in ("B0", "G2"):
                row[arch + "_db"] = scope[scope.arch == arch][prop+"_psnr"].mean()
            for st in STAGES:
                sub = sel[sel.stage == st]
                row["floor_pct_" + st] = 100*sub.floor_mse.sum()/sub.endpoint_mse.sum()
            rows.append(row)
    return save("attributes", pd.DataFrame(rows))



def response(q, b):
    steps = q[q.lod.gt(0)].copy()
    steps["start"] = ((8*steps.lod-1)//8).astype(int)
    spans = steps.groupby(KEY+["start"])[["step_error_mse", "step_gt_mse"]].sum().rename(
        columns={"step_error_mse": "step_error_sum", "step_gt_mse": "step_gt_sum"})
    spans["R"] = spans.step_error_sum / spans.step_gt_sum.replace(0, np.nan)
    spans["inner_db"] = steps[steps.lod.mod(1).ne(0)].groupby(KEY+["start"]).psnr.mean()
    save("spans", spans.reset_index())
    rows = []
    for (mat, start), x in b.groupby(["material", "start"]):
        fit = x[x.split == "fit"].set_index("beta")
        test = x[x.split == "test"].set_index("policy")
        check(len(fit) == 65 and len(test) == 4, "Beta split")
        base = test.loc["zero"]
        cell = spans.loc[(mat, "G2", FINAL, start)]
        check(abs(cell.R-base.step_ratio) < .0001 and abs(cell.inner_db-base.inner_psnr) < .001,
              "Beta=0 must recover the reference response")
        for name, v in test.iterrows():
            if name in ("fit_best", "fit_cap105"):
                pool = fit if name == "fit_best" else fit[fit.step_ratio <= fit.loc[0., "step_ratio"]*1.05]
                pick = min(pool.index, key=lambda k: (-pool.at[k, "inner_psnr"], abs(k), k))
                check(v.beta == pick, "Candidate not reproduced from independent fit data")
            rows.append(dict(material=mat, start=start, policy=name, beta=v.beta,
                             fit_R=fit.at[v.beta, "step_ratio"], test_db=v.inner_psnr,
                             test_R=v.step_ratio, delta_db=v.inner_psnr-base.inner_psnr,
                             delta_R=v.step_ratio-base.step_ratio,
                             delta_R_pct=100*(v.step_ratio/base.step_ratio-1)))
    test = save("beta_test", pd.DataFrame(rows))
    stats = test.groupby("policy")[["test_db","test_R","delta_db","delta_R"]].mean()
    # The selected interpolation curve alters only 14 of 41 LOD values.
    stats["equivalent_all_41_db_gain"] = stats.delta_db * 14/41
    stats["worst_R_increase_pct"] = test.groupby("policy").delta_R_pct.max()
    stats["spans_R_above_105pct"] = test.delta_R_pct.gt(5).groupby(test.policy).sum()
    print(stats.round(6).to_string())
    save("beta_summary", stats.reset_index())


def compare_previous(q, previous):
    prior = previous[previous.variant.isin(["G2", "B0"]) & previous.format.eq("bc7_reencoded")]
    prior = prior.rename(columns={"variant": "arch", "psnr": "old_gl_psnr", "step_gt_mse": "old_gt"})
    keys = ["material", "arch", "lod"]
    matched = q[q.stage == FINAL].merge(prior[keys+["old_gl_psnr","old_gt"]], on=keys,
                                        validate="one_to_one")
    check(len(matched) == 246 and np.allclose(matched.step_gt_mse, matched.old_gt,
                                              atol=1e-14, rtol=1e-6, equal_nan=True), "Different GT steps")
    matched["delta"] = matched.gl_psnr - matched.old_gl_psnr
    rows = []
    for arch, a in matched.groupby("arch"):
        for mat, g in [("mean", a), *a.groupby("material")]:
            rows.append(dict(material=mat, arch=arch, points=len(g), improved=int(g.delta.gt(0).sum()),
                             exp014_gl_db=g.old_gl_psnr.mean(), exp015_gl_db=g.gl_psnr.mean(),
                             delta_db=g.delta.mean(), lod0_delta_db=g[g.lod == 0].delta.mean()))
    save("history", pd.DataFrame(rows))


def main():
    r, archive15 = archive(HERE / "data", ["quality", "models", "decomposition", "beta"])
    previous, archive14 = archive(ROOT / "ntc_lab/reports/exp014/data", ["quality"])
    q, m, d, b = [archive15[k] for k in ("quality", "models", "decomposition", "beta")]
    audit(r, q, m, d, b, previous)
    OUT.mkdir(exist_ok=True)
    lod = aggregate(q, m)
    overall = endpoint_summary(q, d)
    attrs = contributions(r, q, d)
    response(q, b)
    compare_previous(q, archive14["quality"])
    draw(OUT, overall, lod, attrs)


if __name__ == "__main__":
    main()
