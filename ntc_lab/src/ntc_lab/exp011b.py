"""EXP-011B: compare shared, independent and fixed cross-group weights with linear G2."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import exp011
from .exp009_infra import EXP009Config, ntc_lab_root
from .exp011b_inputs import CASE, CONTROL, MATERIALS, ensure_inputs, progress, report_waits

# Fixed before testing Ground and Metal. Never estimate these from the test sweep.
FIXED = (-0.3125, 0.0)
BETA_BYTES = {"linear": 0, "shared": 2, "independent": 4, "fixed_selective": 0}


def policies(shared, fit_curve):
    """Choose separate optima exclusively on EXP-011's fit UVs and three fit offsets."""
    grid = torch.from_numpy(fit_curve["beta"].to_numpy(copy=True))
    independent = tuple(
        exp011.best_beta(grid, torch.from_numpy(fit_curve[f"fit_{s}_{s+1}"].to_numpy(copy=True)))
        for s in exp011.STARTS
    )
    return {"linear": (0., 0.), "shared": (shared, shared),
            "independent": independent, "fixed_selective": FIXED}


def evaluate_material(args, name):
    mat, physical, fit, test, models, meta = exp011.load_pair(
        name=CASE, material=name, size=args.size, seed=args.seed, device=args.device,
        exp010_root=args.exp010_root, pbr_root=args.pbr_root)
    # A copied or relabelled directory must not silently change the experiment.
    ref = models["G2"][1]
    for label, (_, spec, _) in models.items():
        expected = ("G2", 0.) if label == "G2" else ("mean", 0.2)
        if (spec["center"], spec["alpha"]) != expected or spec["objective"] != "L3":
            raise ValueError(f"Incorrect EXP-010 variant for {name}/{label}")
        for field in ("device", "train", "joint", "quality", "fit_seed", "fit_uv"):
            if spec.get(field) != ref.get(field):
                raise ValueError(f"Mismatched EXP-010 {field} for {name}")
    role = "calibration" if name == "stone_paving070" else "transfer"
    meta.update(role=role, control=CONTROL, block=ref["block"], checkpoint_device=ref["device"],
                quality=ref.get("quality"), train=ref.get("train"), joint=ref.get("joint"),
                replay_checked=ref["device"] == args.device)
    rows, fits = [], []
    for label, (model, _, deploy) in models.items():
        progress(f"{name}/{label} fitting 65 beta candidates")
        shared, fit_curve = exp011.fit_beta(model, mat, physical, fit)
        selected = policies(shared, fit_curve)
        fits.append(fit_curve.assign(material=name, model=label, role=role))
        for i, start in enumerate(exp011.STARTS):
            progress(f"{name}/{label} testing LOD {start} -> {start+1}")
            betas = [pair[i] for pair in selected.values()]
            by_beta, _ = exp011.evaluate_betas(model, mat, physical, test, start, betas)
            if meta["replay_checked"]:
                exp011.check_replay(start, by_beta[0.], deploy, label)
            for strategy, pair in selected.items():
                rows.extend(dict(material=name, role=role, model=label, strategy=strategy, **r)
                            for r in by_beta[pair[i]])
    return pd.DataFrame(rows), pd.concat(fits, ignore_index=True), meta


def summarize(curve):
    """14 equally weighted interior points. Match G2 by material, strategy and physical LOD."""
    metrics = ["linear_db", "fitted_db", "linear_normal_deg", "fitted_normal_deg"]
    if not np.isfinite(curve[metrics].to_numpy()).all():
        raise FloatingPointError("Non-finite EXP-011B metrics")
    inner = curve[curve.lod % 1 != 0].copy()
    keys = ["material", "strategy", "lod"]
    g2 = inner[inner.model == "G2"].set_index(keys, verify_integrity=True)
    paired = g2.loc[pd.MultiIndex.from_frame(inner[keys])]
    inner["vs_linear_g2_db"] = inner.fitted_db - paired.linear_db.to_numpy()
    inner["vs_same_g2_db"] = inner.fitted_db - paired.fitted_db.to_numpy()
    inner["normal_change_deg"] = inner.fitted_normal_deg - inner.linear_normal_deg
    rows = []
    groups = inner.groupby(["material", "role", "model", "strategy"], sort=False)
    for (name, role, model, strategy), part in groups:
        if len(part) != len(exp011.STARTS) * len(exp011.TEST_T):
            raise ValueError(f"Incomplete sweep for {name}/{model}/{strategy}")
        p = part.set_index("lod", verify_integrity=True)
        row = dict(material=name, role=role, model=model, strategy=strategy,
                   beta_bytes=BETA_BYTES[strategy], linear_db=p.linear_db.mean(),
                   fitted_db=p.fitted_db.mean(), mean_gain_db=p.gain_db.mean(),
                   vs_linear_g2_db=p.vs_linear_g2_db.mean(), vs_same_g2_db=p.vs_same_g2_db.mean(),
                   worst_gain_db=p.gain_db.min(), worst_lod=p.gain_db.idxmin(),
                   normal_change_deg=p.normal_change_deg.mean())
        for s in exp011.STARTS:
            mid = p.loc[s + 0.5]
            row[f"beta_{s}_{s+1}"] = mid.beta
            row[f"gain_{s}_{s+1}_db"] = p.loc[p.start == s, "gain_db"].mean()
            row[f"gain_{s}_5_db"] = mid.gain_db
            row[f"vs_same_g2_{s}_5_db"] = mid.vs_same_g2_db
            row[f"normal_change_{s}_5_deg"] = mid.normal_change_deg
        rows.append(row)
    return pd.DataFrame(rows)


def transfer_summary(summary):
    """Do not include the material used to choose the fixed coefficient."""
    transfer = summary[summary.role == "transfer"]
    return transfer.groupby(["model", "strategy"], sort=False, as_index=False).agg(
        materials=("material", "nunique"), mean_gain_db=("mean_gain_db", "mean"),
        gain_1_5_db=("gain_1_5_db", "mean"), gain_3_5_db=("gain_3_5_db", "mean"),
        vs_linear_g2_db=("vs_linear_g2_db", "mean"), vs_same_g2_db=("vs_same_g2_db", "mean"),
        worst_gain_db=("worst_gain_db", "min"), normal_change_deg=("normal_change_deg", "mean"))


def run(args):
    with report_waits():
        return _run(args)


def _run(args):
    materials = [s.strip() for s in args.materials.split(",")]
    if len(set(materials)) != len(materials) or not set(materials) <= set(MATERIALS):
        raise ValueError(f"Choose distinct materials from {MATERIALS}")
    args.pbr_root = (args.pbr_root or EXP009Config.load().pbr_root).resolve()
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    progress(f"EXP-011B: {args.device}, {args.size}x{args.size}, seed={args.seed}, pid={os.getpid()}")
    if not ensure_inputs(args, materials):
        return 2
    if args.check:
        return 0
    curves, fits, runs = [], [], []
    for i, name in enumerate(materials, 1):
        progress(f"[{i}/{len(materials)}] {name} loading models and reference")
        curve, fit, meta = evaluate_material(args, name)
        curves.append(curve)
        fits.append(fit)
        runs.append(meta)
    progress("Computing summaries")
    curve = pd.concat(curves, ignore_index=True)
    summary = summarize(curve)
    transfer = transfer_summary(summary)
    out = args.output or ntc_lab_root() / "runs/exp011b_selective" / f"{args.size}_s{args.seed}"
    if args.output is None and len(materials) < len(MATERIALS):
        out = out / "__".join(materials)
    out.mkdir(parents=True, exist_ok=True)
    for stem, table in (("curve", curve), ("fit", pd.concat(fits)), ("summary", summary),
                        ("transfer", transfer)):
        tmp = out / f"{stem}.csv.tmp"
        table.to_csv(tmp, index=False)
        tmp.replace(out / f"{stem}.csv")
    info = dict(fixed_beta=FIXED, beta_bytes=BETA_BYTES, torch_version=torch.__version__,
                gpu=torch.cuda.get_device_name() if args.device == "cuda" else None, runs=runs)
    tmp = out / "run.json.tmp"
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(out / "run.json")
    cols = ["material", "model", "strategy", "beta_1_2", "beta_3_4", "mean_gain_db",
            "vs_same_g2_db", "worst_gain_db", "normal_change_deg"]
    print(summary[cols].round(5).to_string(index=False))
    if not transfer.empty:
        print("Transfer only (excludes Stone)")
        print(transfer.round(5).to_string(index=False))
    print(f"EXP-011B saved to {out}")
    return 0


def add_arguments(parser):
    parser.add_argument("--materials", default=",".join(MATERIALS),
                        help="comma-separated subset of " + ",".join(MATERIALS))
    parser.add_argument("--size", type=int, choices=(256, 512, 1024), default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--pbr-root", type=Path)
    parser.add_argument("--exp010-root", type=Path, default=ntc_lab_root() / "runs/exp010_csca8")
    parser.add_argument("--output", type=Path, help="directory for the four CSVs and run.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check input file availability and exit")
    mode.add_argument("--prepare-missing", action="store_true",
                      help="copy or download missing JPEGs, train missing EXP-010 models and evaluate")
    parser.set_defaults(func=run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    raise SystemExit(run(parser.parse_args()))
