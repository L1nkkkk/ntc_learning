"""EXP-001 pipeline: representation comparison at an equal storage budget.

Phases
    sweep : hyper-parameter search per (signal, model) at the primary budget, seed 0
    main  : selected hyper-parameters x all seeds at the primary budget
    rd    : selected hyper-parameters x all budgets, seed 0  (rate-distortion sweep)

Everything is archived under <output_dir>/<name>/ ; aggregated tables and figures
are copied to reports/<name>/ (committed) by the caller.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from . import runner
from .analysis import plots
from .config import ExperimentConfig, Trial
from .data import load_field
from .storage import verify_roundtrip

PHASES = ("sweep", "main", "rd", "conv", "sens")
CONV_STEP_MULT = 3


def hp_slug(hp: Mapping[str, Any]) -> str:
    return "_".join(f"{k}-{v}" for k, v in sorted(hp.items())) or "default"


def sweep_trials(cfg: ExperimentConfig) -> List[Trial]:
    trials: List[Trial] = []
    for signal in cfg.signals:
        for spec in cfg.models:
            grid = cfg.sweep.get(spec.name, {})
            keys = list(grid.keys())
            for combo in itertools.product(*[grid[k] for k in keys]):
                hp = dict(zip(keys, combo))
                trials.append(
                    Trial(
                        signal=signal,
                        model=spec.name,
                        budget=cfg.primary_budget,
                        seed=cfg.sweep_seed,
                        hp=hp,
                        train=cfg.train,
                        image_size=cfg.image_size,
                        data_seed=cfg.data_seed,
                        base_params=spec.params,
                        tag=f"hp_{hp_slug(hp)}",
                    )
                )
    return trials


def select_hp(records: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Pick, per (signal, model), the hyper-parameters with the lowest final MSE.

    If every configuration of a cell diverged, the least-bad one is kept so that
    the pipeline can continue; the cell is then reported as a failed experiment.
    """
    best: Dict[Tuple[str, str], Dict[str, Any]] = {}
    fallback: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rec in records:
        key = (rec["signal"], rec["model"])
        cur = fallback.get(key)
        if cur is None or rec["train"]["final_train_loss"] < cur["train"]["final_train_loss"]:
            fallback[key] = rec
        if rec["status"] != "ok":
            continue
        cur = best.get(key)
        if cur is None or rec["metrics"]["mse"] < cur["metrics"]["mse"]:
            best[key] = rec
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for key, rec in fallback.items():
        chosen = best.get(key, rec)
        out[key] = {
            "hp": chosen["hp"],
            "mse": chosen["metrics"]["mse"],
            "psnr": chosen["metrics"]["psnr"],
            "all_diverged": key not in best,
        }
    return out


def main_trials(cfg: ExperimentConfig, selected: Mapping[Tuple[str, str], Dict[str, Any]]) -> List[Trial]:
    trials: List[Trial] = []
    for signal in cfg.signals:
        for spec in cfg.models:
            hp = selected[(signal, spec.name)]["hp"]
            for seed in cfg.seeds:
                trials.append(
                    Trial(
                        signal=signal,
                        model=spec.name,
                        budget=cfg.primary_budget,
                        seed=seed,
                        hp=hp,
                        train=cfg.train,
                        image_size=cfg.image_size,
                        data_seed=cfg.data_seed,
                        base_params=spec.params,
                    )
                )
    return trials


def rd_trials(cfg: ExperimentConfig, selected: Mapping[Tuple[str, str], Dict[str, Any]]) -> List[Trial]:
    trials: List[Trial] = []
    for signal in cfg.signals:
        for spec in cfg.models:
            hp = selected[(signal, spec.name)]["hp"]
            for budget in cfg.budgets:
                if budget == cfg.primary_budget:
                    continue  # covered by the main phase (seed 0)
                trials.append(
                    Trial(
                        signal=signal,
                        model=spec.name,
                        budget=budget,
                        seed=cfg.seeds[0],
                        hp=hp,
                        train=cfg.train,
                        image_size=cfg.image_size,
                        data_seed=cfg.data_seed,
                        base_params=spec.params,
                    )
                )
    return trials


def conv_trials(
    cfg: ExperimentConfig, selected: Mapping[Tuple[str, str], Dict[str, Any]]
) -> List[Trial]:
    """Under-training check: selected HP at the primary budget with 3x the steps."""
    long_train = replace(cfg.train, steps=cfg.train.steps * CONV_STEP_MULT)
    trials: List[Trial] = []
    for signal in cfg.signals:
        for spec in cfg.models:
            trials.append(
                Trial(
                    signal=signal,
                    model=spec.name,
                    budget=cfg.primary_budget,
                    seed=cfg.seeds[0],
                    hp=selected[(signal, spec.name)]["hp"],
                    train=long_train,
                    image_size=cfg.image_size,
                    data_seed=cfg.data_seed,
                    base_params=spec.params,
                    tag=f"x{CONV_STEP_MULT}",
                )
            )
    return trials


def sens_trials(cfg: ExperimentConfig) -> List[Trial]:
    """Supplementary sweeps at the primary budget and the sweep seed.

    These probe knobs whose optimum landed on the edge of the balanced `sweep` grid.
    They are reported next to the main selection but never replace it.
    """
    trials: List[Trial] = []
    for signal in cfg.signals:
        for spec in cfg.models:
            grid = cfg.sensitivity.get(spec.name, {})
            if not grid:
                continue
            keys = list(grid.keys())
            for combo in itertools.product(*[grid[k] for k in keys]):
                hp = dict(zip(keys, combo))
                trials.append(
                    Trial(
                        signal=signal,
                        model=spec.name,
                        budget=cfg.primary_budget,
                        seed=cfg.sweep_seed,
                        hp=hp,
                        train=cfg.train,
                        image_size=cfg.image_size,
                        data_seed=cfg.data_seed,
                        base_params=spec.params,
                        tag=f"sens_{hp_slug(hp)}",
                    )
                )
    return trials


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("n/a" if np.isnan(v) else f"{v:.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def sens_table(
    sens_records: Sequence[Dict[str, Any]],
    selected: Mapping[Tuple[str, str], Dict[str, Any]],
) -> pd.DataFrame:
    """Best supplementary config vs the hyper-parameters chosen by the balanced sweep."""
    rows = []
    for (signal, model), chosen in sorted(selected.items()):
        recs = [r for r in sens_records if r["signal"] == signal and r["model"] == model]
        if not recs:
            continue
        best = min(recs, key=lambda r: r["metrics"]["mse"])
        rows.append(
            {
                "signal": signal,
                "model": model,
                "selected_hp": json.dumps(chosen["hp"], sort_keys=True),
                "selected_psnr": chosen["psnr"],
                "best_sens_hp": json.dumps(best["hp"], sort_keys=True),
                "best_sens_psnr": best["metrics"]["psnr"],
                "delta_psnr": best["metrics"]["psnr"] - chosen["psnr"],
                "n_sens_configs": len(recs),
            }
        )
    return pd.DataFrame(rows)


def _load_history(root: Path, phase: str, trial_id: str) -> pd.DataFrame:
    return pd.read_csv(root / phase / trial_id / "history.csv")


def build_tables(
    cfg: ExperimentConfig,
    sweep_records: Sequence[Dict[str, Any]],
    main_records: Sequence[Dict[str, Any]],
    rd_records: Sequence[Dict[str, Any]],
    conv_records: Sequence[Dict[str, Any]] = (),
    selected: Mapping[Tuple[str, str], Dict[str, Any]] = (),
    sens_records: Sequence[Dict[str, Any]] = (),
) -> Dict[str, pd.DataFrame]:
    df_main = runner.flatten(main_records)
    df_rd = runner.flatten(rd_records)
    df_sweep = runner.flatten(sweep_records) if sweep_records else pd.DataFrame()

    # 1. main results: mean +/- std over seeds
    agg = (
        df_main.groupby(["signal", "model"])
        .agg(
            psnr_mean=("psnr", "mean"),
            psnr_std=("psnr", "std"),
            ssim_mean=("ssim", "mean"),
            ssim_std=("ssim", "std"),
            mse_mean=("mse", "mean"),
            mse_std=("mse", "std"),
            scalars=("scalars", "first"),
            bpp=("bpp_theoretical_fp32", "first"),
            train_s_mean=("train_seconds", "mean"),
            n_seeds=("seed", "count"),
        )
        .reset_index()
    )
    for c in ("psnr_std", "ssim_std", "mse_std"):
        agg[c] = agg[c].fillna(0.0)

    # 2. storage accounting (seed 0, primary budget)
    seed0 = df_main[df_main["seed"] == cfg.seeds[0]]
    storage = seed0[
        [
            "signal",
            "model",
            "scalars",
            "bytes_theoretical_fp32",
            "bytes_theoretical_fp16",
            "bytes_npz_fp32",
            "bytes_npz_fp32_compressed",
            "bytes_npz_fp16",
            "bytes_torch_state_dict",
            "bytes_config_header",
            "bpp_theoretical_fp32",
            "bpp_npz_fp32",
        ]
    ].copy()
    storage["budget"] = cfg.primary_budget
    storage["deviation_pct"] = 100.0 * (storage["scalars"] - cfg.primary_budget) / cfg.primary_budget

    # 3. hyper-parameter selection (+ spread over the whole sweep grid)
    hp_rows = []
    for (s, m), v in sorted(selected.items()):
        psnrs = [
            r["metrics"]["psnr"]
            for r in sweep_records
            if r["signal"] == s and r["model"] == m and r["status"] == "ok"
        ]
        n_diverged = sum(
            1 for r in sweep_records if r["signal"] == s and r["model"] == m and r["status"] != "ok"
        )
        hp_rows.append(
            {
                "signal": s,
                "model": m,
                "hp": json.dumps(v["hp"], sort_keys=True),
                "sweep_psnr": v["psnr"],
                "sweep_mse": v["mse"],
                "grid_median_psnr": float(np.median(psnrs)) if psnrs else float("nan"),
                "grid_worst_psnr": float(np.min(psnrs)) if psnrs else float("nan"),
                "n_configs": len(psnrs),
                "n_diverged": n_diverged,
            }
        )
    hp_df = pd.DataFrame(hp_rows)

    # 4. rate-distortion (seed 0): main seed-0 rows + rd rows
    rd_all = pd.concat([seed0, df_rd], ignore_index=True) if len(df_rd) else seed0
    rd_table = rd_all[
        ["signal", "model", "budget", "scalars", "bpp_theoretical_fp32", "bpp_npz_fp32", "psnr", "ssim", "mse"]
    ].sort_values(["signal", "model", "budget"])

    # 5. convergence diagnostics of the main runs
    conv = df_main[
        [
            "signal",
            "model",
            "seed",
            "steps",
            "lr",
            "final_train_loss",
            "rel_improve_tail",
            "converged",
            "best_eval_psnr",
            "best_eval_step",
            "status",
            "train_seconds",
        ]
    ].copy()

    tables = {
        "main_summary": agg,
        "storage": storage,
        "hp_selection": hp_df,
        "rd_table": rd_table,
        "convergence": conv,
        "trials_main": df_main,
        "trials_rd": df_rd,
    }
    if len(df_sweep):
        tables["trials_sweep"] = df_sweep

    # 6. under-training check: same config with 3x the steps
    if conv_records:
        df_conv = runner.flatten(conv_records)
        base = df_main[df_main["seed"] == cfg.seeds[0]][["signal", "model", "psnr", "steps"]]
        merged = base.merge(
            df_conv[["signal", "model", "psnr", "steps", "train_seconds"]].rename(
                columns={"train_seconds": "train_seconds_x3"}
            ),
            on=["signal", "model"],
            suffixes=("_base", "_x3"),
        )
        merged["delta_psnr"] = merged["psnr_x3"] - merged["psnr_base"]
        merged["undertrained"] = merged["delta_psnr"] > 0.2
        tables["undertraining_check"] = merged
        tables["trials_conv"] = df_conv
    if sens_records:
        tables["sensitivity_check"] = sens_table(sens_records, selected)
        tables["trials_sens"] = runner.flatten(sens_records)
    return tables


def build_figures(
    cfg: ExperimentConfig,
    root: Path,
    main_records: Sequence[Dict[str, Any]],
    rd_records: Sequence[Dict[str, Any]],
    fig_dir: Path,
) -> List[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    seed0 = [r for r in main_records if r["seed"] == cfg.seeds[0]]
    models = [m.name for m in cfg.models]
    made: List[Path] = []

    for signal in cfg.signals:
        field = load_field(signal, cfg.image_size[0], cfg.image_size[1], cfg.data_seed)
        recons: Dict[str, np.ndarray] = {}
        psnrs: Dict[str, float] = {}
        histories: Dict[str, pd.DataFrame] = {}
        for model in models:
            rec = next((r for r in seed0 if r["signal"] == signal and r["model"] == model), None)
            if rec is None:
                continue
            recons[model] = np.load(root / "main" / rec["trial_id"] / "recon.npy")
            psnrs[model] = rec["metrics"]["psnr"]
            histories[model] = _load_history(root, "main", rec["trial_id"])
        if not recons:
            continue
        p = fig_dir / f"recon_{signal}.png"
        plots.reconstruction_grid(signal, field.image, recons, psnrs, p)
        made.append(p)
        p = fig_dir / f"error_{signal}.png"
        plots.error_heatmaps(signal, field.image, recons, p)
        made.append(p)
        p = fig_dir / f"spectrum_{signal}.png"
        plots.spectra(signal, field.image, recons, p)
        made.append(p)
        p = fig_dir / f"loss_{signal}.png"
        plots.loss_curves(signal, histories, p)
        made.append(p)

    p = fig_dir / "band_error.png"
    plots.band_error_bars(seed0, p)
    made.append(p)

    p = fig_dir / "seed_stats.png"
    plots.seed_stats(runner.flatten(main_records), p, metric="psnr")
    made.append(p)

    df_rd = runner.flatten(list(rd_records) + seed0)
    if len(df_rd["budget"].unique()) > 1:
        p = fig_dir / "rd_curves.png"
        plots.rd_curves(df_rd, p)
        made.append(p)
    return made


def roundtrip_check(
    cfg: ExperimentConfig, root: Path, records: Sequence[Dict[str, Any]], phase: str = "main"
) -> pd.DataFrame:
    """Rebuild every archived model from its payload file and re-run the decoder."""
    rows = []
    for rec in records:
        field = load_field(
            rec["signal"], cfg.image_size[0], cfg.image_size[1], cfg.data_seed
        )
        trial_dir = root / phase / rec["trial_id"]
        recon = torch.from_numpy(np.load(trial_dir / "recon.npy").reshape(-1, 1))
        err = verify_roundtrip(
            rec["model"],
            rec["model_config"],
            trial_dir / "payload_fp32.npz",
            field.coords(),
            recon,
        )
        rows.append(
            {
                "trial_id": rec["trial_id"],
                "signal": rec["signal"],
                "model": rec["model"],
                "max_abs_err": err,
            }
        )
    return pd.DataFrame(rows)


def publish(cfg: ExperimentConfig, dest: str | Path) -> List[Path]:
    """Copy the aggregated tables / figures of a finished run into reports/ (versioned)."""
    import shutil

    root = Path(cfg.output_dir) / cfg.name
    dest = Path(dest)
    (dest / "figures").mkdir(parents=True, exist_ok=True)
    copied: List[Path] = []
    for src in sorted((root / "figures").glob("*.png")):
        target = dest / "figures" / src.name
        shutil.copy2(src, target)
        copied.append(target)
    for name in (
        "main_summary",
        "storage",
        "hp_selection",
        "rd_table",
        "convergence",
        "undertraining_check",
        "roundtrip_check",
        "trials_main",
        "trials_rd",
        "trials_sweep",
        "trials_conv",
        "sensitivity_check",
        "trials_sens",
        "tables.md",
        "hp_selection.json",
        "env.json",
        "config.yaml",
        "failures.json",
    ):
        src = root / (name if "." in name else f"{name}.csv")
        if src.exists():
            target = dest / src.name
            shutil.copy2(src, target)
            copied.append(target)
    return copied


def run_pipeline(
    cfg: ExperimentConfig,
    phases: Sequence[str] = PHASES,
    skip_existing: bool = True,
    make_figures: bool = True,
) -> Dict[str, Any]:
    root = Path(cfg.output_dir) / cfg.name
    root.mkdir(parents=True, exist_ok=True)
    cfg.save(root / "config.yaml")
    with open(root / "env.json", "w", encoding="utf-8") as fh:
        json.dump(runner.env_info(), fh, indent=2, ensure_ascii=False)

    sweep_records: List[Dict[str, Any]] = []
    selection_path = root / "hp_selection.json"
    if "sweep" in phases:
        print(f"== phase sweep: {len(sweep_trials(cfg))} trials ==", flush=True)
        sweep_records = runner.run_trials(sweep_trials(cfg), root / "sweep", skip_existing)
        selected = select_hp(sweep_records)
        with open(selection_path, "w", encoding="utf-8") as fh:
            json.dump({f"{s}|{m}": v for (s, m), v in selected.items()}, fh, indent=2)
    else:
        if not selection_path.exists():
            raise FileNotFoundError(f"{selection_path} missing; run the sweep phase first")
        with open(selection_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        selected = {(k.split("|")[0], k.split("|")[1]): v for k, v in raw.items()}
        sweep_records = runner.load_records(root / "sweep")

    main_records: List[Dict[str, Any]] = []
    if "main" in phases:
        print(f"== phase main: {len(main_trials(cfg, selected))} trials ==", flush=True)
        main_records = runner.run_trials(main_trials(cfg, selected), root / "main", skip_existing)
    else:
        main_records = runner.load_records(root / "main")

    rd_records: List[Dict[str, Any]] = []
    if "rd" in phases:
        print(f"== phase rd: {len(rd_trials(cfg, selected))} trials ==", flush=True)
        rd_records = runner.run_trials(rd_trials(cfg, selected), root / "rd", skip_existing)
    else:
        rd_records = runner.load_records(root / "rd")

    conv_records: List[Dict[str, Any]] = []
    if "conv" in phases:
        print(f"== phase conv: {len(conv_trials(cfg, selected))} trials ==", flush=True)
        conv_records = runner.run_trials(conv_trials(cfg, selected), root / "conv", skip_existing)
    else:
        conv_records = runner.load_records(root / "conv")

    sens_records: List[Dict[str, Any]] = []
    if "sens" in phases:
        print(f"== phase sens: {len(sens_trials(cfg))} trials ==", flush=True)
        sens_records = runner.run_trials(sens_trials(cfg), root / "sens", skip_existing)
    else:
        sens_records = runner.load_records(root / "sens")

    tables = build_tables(
        cfg, sweep_records, main_records, rd_records, conv_records, selected, sens_records
    )
    if main_records:
        seed0 = [r for r in main_records if r["seed"] == cfg.seeds[0]]
        tables["roundtrip_check"] = roundtrip_check(cfg, root, seed0)
    for name, df in tables.items():
        df.to_csv(root / f"{name}.csv", index=False)

    figures: List[Path] = []
    if make_figures:
        figures = build_figures(cfg, root, main_records, rd_records, root / "figures")

    # markdown bundle for the report
    md = ["# EXP-001 generated tables", ""]
    for name in (
        "main_summary",
        "storage",
        "hp_selection",
        "rd_table",
        "convergence",
        "undertraining_check",
        "roundtrip_check",
        "sensitivity_check",
    ):
        if name in tables:
            md += [f"## {name}", "", _md_table(tables[name]), ""]
    with open(root / "tables.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))

    return {
        "root": root,
        "tables": tables,
        "figures": figures,
        "selected": selected,
        "sweep_records": sweep_records,
        "main_records": main_records,
        "rd_records": rd_records,
        "conv_records": conv_records,
        "sens_records": sens_records,
    }
