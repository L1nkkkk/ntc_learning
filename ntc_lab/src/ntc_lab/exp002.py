"""EXP-002 pipeline: signal structure, inductive bias and compression efficiency.

Phases
    codecs    traditional codecs (Fourier / DCT / Haar / db2 / bilinear grid / BC4)
              measured on *actual* payload bytes, plus the analytic cosine check
    ablation  six feature-grid capacity allocations at the same scalar budget
    rdsweep   per-budget hyper-parameter selection on the validation seed (99)
    rdmain    selected hyper-parameters x report seeds at every budget
    long      key cells retrained with 3x the steps (under-training check)
    dynamics  per-band error energy recorded *during* training

EXP-001 code, configs and archives are never modified; this module only adds
signals, codecs, models and its own output directory.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from . import runner
from .analysis import exp002_report, plots2
from .analysis.spectrum import band_error
from .codecs import CODECS, CODEC_DESCRIPTIONS, codec_rd_point
from .codecs.analytic import analytic_fourier_check
from .config import ExperimentConfig, Trial, resolve_hp
from .data import load_field
from .metrics import all_metrics
from .models import build_model
from .train import seed_everything, train_model

PHASES = ("codecs", "structure", "ablation", "rdsweep", "rdmain", "long", "dynamics")


def hp_slug(hp: Mapping[str, Any]) -> str:
    return "_".join(f"{k}-{v}" for k, v in sorted(hp.items())) or "default"


def exact_rate_table(cfg: ExperimentConfig, tol: float = 1e-6) -> pd.DataFrame:
    """Smallest payload per (signal, codec) that reproduces the image to `tol`.

    The RD sweep above always spends the whole byte budget, so a sparse signal and
    a dense one both end up with the same rate.  This table instead answers "how
    many coefficients does this signal *structurally* need", which is the quantity
    that separates a two-tone image from a real texture.
    """
    from .codecs import measure

    rows: List[Dict[str, Any]] = []
    h, w = cfg.image_size
    for signal in cfg.codec_signals:
        image = load_field(signal, h, w, cfg.data_seed).image
        for name, codec in CODECS.items():
            if not codec.supports_quant and name == "bc4":
                continue
            lo, hi = 1, max(1, codec.param_max(image))
            best = None
            best_rec = None
            while lo <= hi:
                mid = (lo + hi) // 2
                payload = codec.encode(image, mid, 32)
                rec = np.clip(codec.decode(payload), 0.0, 1.0)
                if float(np.abs(rec - image).max()) <= tol:
                    best, best_rec = mid, rec
                    hi = mid - 1
                else:
                    lo = mid + 1
            row: Dict[str, Any] = {"signal": signal, "codec": name}
            if best is None:
                row.update({"k_exact": np.nan, "bpp_exact": np.nan, "param_max": codec.param_max(image)})
            else:
                payload = codec.encode(image, best, 32)
                stats = measure(payload)
                metrics = all_metrics(image, best_rec)
                row.update(
                    {
                        "k_exact": int(best),
                        "bpp_exact": float(stats["bpp_total"]),
                        "bytes_exact": int(stats["total_bytes"]),
                        "psnr": metrics["psnr"],
                        "param_max": codec.param_max(image),
                    }
                )
            rows.append(row)
        print(f"[exact] {signal} done", flush=True)
    return pd.DataFrame(rows)


def _root(cfg: ExperimentConfig) -> Path:
    root = Path(cfg.output_dir) / cfg.name
    root.mkdir(parents=True, exist_ok=True)
    return root


# --------------------------------------------------------------------------------------
# Phase 1: traditional codecs (no training involved)
# --------------------------------------------------------------------------------------


def codec_phase(cfg: ExperimentConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    root = _root(cfg)
    out = root / "codecs"
    (out / "recon").mkdir(parents=True, exist_ok=True)
    (out / "payloads").mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    h, w = cfg.image_size

    for signal in cfg.codec_signals:
        field = load_field(signal, h, w, cfg.data_seed)
        image = field.image
        for name, codec in CODECS.items():
            bits_list = (32, 16) if codec.supports_quant else (32,)
            bpp_list = [4.0] if name == "bc4" else list(cfg.codec_budgets_bpp)
            for bpp in bpp_list:
                budget_bytes = int(round(bpp * h * w / 8.0))
                for bits in bits_list:
                    result = codec_rd_point(codec, image, budget_bytes, bits)
                    row = {
                        "signal": signal,
                        "target_bpp": float(bpp),
                        **result["row"],
                    }
                    rows.append(row)
                    if bits == 32 and abs(bpp - cfg.codec_primary_bpp) < 1e-9:
                        stem = runner.safe_dirname(f"{signal}__{name}")
                        np.save(out / "recon" / f"{stem}.npy", result["recon"])
                        payload = result["payload"]
                        np.savez(out / "payloads" / f"{stem}.npz", **payload.arrays)
                        with open(out / "payloads" / f"{stem}.json", "w", encoding="utf-8") as fh:
                            json.dump(payload.meta, fh, indent=2, ensure_ascii=False)
        print(f"[codecs] {signal}: {len(rows)} rows so far", flush=True)

    df = pd.DataFrame(rows)
    df["codec_description"] = df["codec"].map(CODEC_DESCRIPTIONS)

    analytic_rows: List[Dict[str, Any]] = []
    for signal in cfg.analytic_signals:
        field = load_field(signal, h, w, cfg.data_seed)
        detail = {}
        for k in cfg.analytic_terms:
            rep = analytic_fourier_check(field.image, int(k))
            detail[str(k)] = rep
            analytic_rows.append(
                {
                    "signal": signal,
                    "k_terms": int(k),
                    "dc": rep["dc"],
                    "frequencies": json.dumps(rep["frequencies_cycles_per_image"]),
                    "cos_amplitudes": json.dumps([t["cos"] for t in rep["terms"]]),
                    "sin_amplitudes": json.dumps([t["sin"] for t in rep["terms"]]),
                    "max_abs_err": rep["max_abs_err"],
                    "mse": rep["mse"],
                    "psnr": rep["psnr_vs_unit_peak"],
                }
            )
        with open(out / f"analytic_{signal}.json", "w", encoding="utf-8") as fh:
            json.dump(detail, fh, indent=2, ensure_ascii=False)

    return df, pd.DataFrame(analytic_rows)


# --------------------------------------------------------------------------------------
# Phase 2: feature-grid capacity allocation (Task 3)
# --------------------------------------------------------------------------------------


def ablation_trials(cfg: ExperimentConfig) -> List[Trial]:
    trials: List[Trial] = []
    for signal in cfg.ablation_signals:
        for model in cfg.ablation_models:
            hp = dict(cfg.ablation_hp.get("default", {}))
            hp.update(cfg.ablation_hp.get(model, {}))
            base = dict(cfg.model_spec(model).params)
            for seed in cfg.ablation_seeds:
                trials.append(
                    Trial(
                        signal=signal,
                        model=model,
                        budget=cfg.primary_budget,
                        seed=seed,
                        hp=hp,
                        train=cfg.train,
                        image_size=cfg.image_size,
                        data_seed=cfg.data_seed,
                        base_params=base,
                    )
                )
    return trials


# --------------------------------------------------------------------------------------
# Phase 3/4: per-budget hyper-parameter selection and the report runs (Task 4)
# --------------------------------------------------------------------------------------


def rd_cells(cfg: ExperimentConfig) -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = [(s, m) for s in cfg.rd_signals for m in cfg.rd_models]
    cells += [(s, "siren") for s in cfg.siren_signals if (s, "siren") not in cells]
    return cells


def rdsweep_trials(cfg: ExperimentConfig) -> List[Trial]:
    trials: List[Trial] = []
    for signal, model in rd_cells(cfg):
        candidates = cfg.rd_candidates.get(model, [])
        if not candidates:
            candidates = [{}]
        base = dict(cfg.model_spec(model).params)
        for budget in cfg.budgets:
            for i, hp in enumerate(candidates):
                trials.append(
                    Trial(
                        signal=signal,
                        model=model,
                        budget=budget,
                        seed=cfg.sweep_seed,
                        hp=dict(hp),
                        train=cfg.train,
                        image_size=cfg.image_size,
                        data_seed=cfg.data_seed,
                        base_params=base,
                        tag=f"cand{i}_{hp_slug(hp)}",
                    )
                )
    return trials


def select_rd(records: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    """Lowest validation-seed MSE per (signal, model, budget).

    Diverged runs are excluded; if every candidate of a cell diverged the least-bad
    one is kept and flagged, so a failure is reported instead of hidden.
    """
    best: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    fallback: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for rec in records:
        key = (rec["signal"], rec["model"], int(rec["budget"]))
        cur = fallback.get(key)
        if cur is None or rec["train"]["final_train_loss"] < cur["train"]["final_train_loss"]:
            fallback[key] = rec
        if rec["status"] != "ok":
            continue
        cur = best.get(key)
        if cur is None or rec["metrics"]["mse"] < cur["metrics"]["mse"]:
            best[key] = rec
    out: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for key, rec in fallback.items():
        chosen = best.get(key, rec)
        out[key] = {
            "hp": chosen["hp"],
            "trial_id": chosen["trial_id"],
            "val_psnr": chosen["metrics"]["psnr"],
            "val_mse": chosen["metrics"]["mse"],
            "all_diverged": key not in best,
            "n_candidates": sum(
                1
                for r in records
                if (r["signal"], r["model"], int(r["budget"])) == key
            ),
        }
    return out


def _seeds_for(cfg: ExperimentConfig, signal: str, model: str) -> List[int]:
    if model == "siren" and signal in cfg.siren_signals:
        return list(cfg.siren_seeds)
    return list(cfg.seeds)


def rdmain_trials(
    cfg: ExperimentConfig, selection: Mapping[Tuple[str, str, int], Dict[str, Any]]
) -> List[Trial]:
    trials: List[Trial] = []
    for (signal, model, budget), chosen in sorted(selection.items()):
        base = dict(cfg.model_spec(model).params)
        for seed in _seeds_for(cfg, signal, model):
            trials.append(
                Trial(
                    signal=signal,
                    model=model,
                    budget=int(budget),
                    seed=int(seed),
                    hp=chosen["hp"],
                    train=cfg.train,
                    image_size=cfg.image_size,
                    data_seed=cfg.data_seed,
                    base_params=base,
                )
            )
    return trials


def long_trials(
    cfg: ExperimentConfig, selection: Mapping[Tuple[str, str, int], Dict[str, Any]]
) -> List[Trial]:
    train_spec = replace(cfg.train, steps=int(cfg.train.steps * cfg.long_mult))
    trials: List[Trial] = []
    for cell in cfg.long_cells:
        signal, model = cell[0], cell[1]
        key = (signal, model, cfg.primary_budget)
        if key not in selection:
            raise KeyError(f"long cell {cell} has no selected hyper-parameters")
        trials.append(
            Trial(
                signal=signal,
                model=model,
                budget=cfg.primary_budget,
                seed=cfg.seeds[0],
                hp=selection[key]["hp"],
                train=train_spec,
                image_size=cfg.image_size,
                data_seed=cfg.data_seed,
                base_params=dict(cfg.model_spec(model).params),
                tag=f"x{cfg.long_mult}",
            )
        )
    return trials


# --------------------------------------------------------------------------------------
# Phase 5: spectral learning dynamics (Task 5)
# --------------------------------------------------------------------------------------


def run_dynamics(
    cfg: ExperimentConfig,
    selection: Mapping[Tuple[str, str, int], Dict[str, Any]],
    skip_existing: bool = True,
) -> Dict[Tuple[str, str], pd.DataFrame]:
    root = _root(cfg)
    out = root / "dynamics"
    out.mkdir(parents=True, exist_ok=True)
    frames: Dict[Tuple[str, str], pd.DataFrame] = {}
    h, w = cfg.image_size

    for cell in cfg.dynamics_cells:
        signal, model = cell[0], cell[1]
        cell_dir = out / runner.safe_dirname(f"{signal}__{model}")
        cell_dir.mkdir(parents=True, exist_ok=True)
        with open(cell_dir / "cell.json", "w", encoding="utf-8") as fh:
            json.dump({"signal": signal, "model": model}, fh, ensure_ascii=False)
        band_path = cell_dir / "band_history.csv"
        if skip_existing and band_path.exists():
            frames[(signal, model)] = pd.read_csv(band_path)
            print(f"[dynamics] {signal}/{model}: reusing archive", flush=True)
            continue

        key = (signal, model, cfg.primary_budget)
        if key in selection:
            hp = selection[key]["hp"]
            hp_source = "per_budget_selection"
        else:
            # e.g. highfreq_periodic x relu_mlp: the sweep only covers the SIREN cell
            # for that signal, so the dynamics cell uses the first configured candidate.
            candidates = cfg.rd_candidates.get(model, [])
            if not candidates:
                raise KeyError(f"dynamics cell {cell} has no selected hyper-parameters")
            hp = dict(candidates[0])
            hp_source = "default_candidate_0"
        field = load_field(signal, h, w, cfg.data_seed)
        coords, values = field.coords(), field.values()
        model_params, train_spec = resolve_hp(
            dict(cfg.model_spec(model).params), cfg.train, hp
        )
        model_params["seed"] = int(cfg.seeds[0])
        train_spec = replace(train_spec, eval_every=int(cfg.dynamics_eval_every))

        seed_everything(int(cfg.seeds[0]))
        net, model_cfg = build_model(model, model_params, budget=cfg.primary_budget)
        rows: List[Dict[str, Any]] = []

        def on_eval(step: int, pred: torch.Tensor) -> None:
            rec = field.reshape(pred.clamp(0.0, 1.0)).astype(np.float32)
            be = band_error(field.image, rec)
            metrics = all_metrics(field.image, rec)
            for i, label in enumerate(be["labels"]):
                rows.append(
                    {
                        "step": int(step),
                        "band": label,
                        "err_energy": float(be["err_energy"][i]),
                        "gt_energy": float(be["gt_energy"][i]),
                        "rel_db": float(be["rel_db"][i]) if be["rel_db"][i] is not None else np.nan,
                        "err_share": float(be["err_share"][i]),
                        "mse": float(metrics["mse"]),
                        "psnr": float(metrics["psnr"]),
                    }
                )

        outcome = train_model(
            net, coords, values, train_spec, seed=int(cfg.seeds[0]), on_eval=on_eval
        )
        frame = pd.DataFrame(rows)
        frame.to_csv(band_path, index=False)
        runner.history_frame(outcome.history).to_csv(cell_dir / "history.csv", index=False)
        with open(cell_dir / "metrics.json", "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "signal": signal,
                    "model": model,
                    "budget": cfg.primary_budget,
                    "seed": int(cfg.seeds[0]),
                    "hp": hp,
                    "hp_source": hp_source,
                    "model_config": model_cfg,
                    "train": outcome.diagnostics,
                    "final_band_error": band_error(
                        field.image,
                        field.reshape(
                            net(coords.to(train_spec.device)).clamp(0.0, 1.0)
                        ).astype(np.float32),
                    ),
                },
                fh,
                indent=2,
                ensure_ascii=False,
            )
        frames[(signal, model)] = frame
        print(f"[dynamics] {signal}/{model}: {len(frame)} rows", flush=True)
    return frames


# --------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------


def run_pipeline(
    cfg: ExperimentConfig,
    phases: Sequence[str] = PHASES,
    skip_existing: bool = True,
    make_figures: bool = True,
) -> Dict[str, Any]:
    root = _root(cfg)
    cfg.save(root / "config.yaml")
    with open(root / "env.json", "w", encoding="utf-8") as fh:
        json.dump(runner.env_info(), fh, indent=2, ensure_ascii=False)

    codec_df = pd.DataFrame()
    analytic_df = pd.DataFrame()
    if "codecs" in phases:
        print("== phase codecs ==", flush=True)
        codec_df, analytic_df = codec_phase(cfg)
        codec_df.to_csv(root / "codec_rd.csv", index=False)
        analytic_df.to_csv(root / "analytic_check.csv", index=False)
    else:
        if (root / "codec_rd.csv").exists():
            codec_df = pd.read_csv(root / "codec_rd.csv")
        if (root / "analytic_check.csv").exists():
            analytic_df = pd.read_csv(root / "analytic_check.csv")

    ablation_records: List[Dict[str, Any]] = []
    structure_df = pd.DataFrame()
    exact_df = pd.DataFrame()
    structure_path = root / "signal_structure.csv"
    exact_path = root / "codec_exact_rate.csv"
    if "structure" in phases:
        from .analysis.structure import describe_all

        fields = {
            name: load_field(name, *cfg.image_size, cfg.data_seed).image
            for name in cfg.codec_signals
        }
        structure_df = describe_all(fields)
        structure_df.to_csv(structure_path, index=False)
        print(f"== phase structure: {len(structure_df)} signals ==", flush=True)
        exact_df = exact_rate_table(cfg)
        exact_df.to_csv(exact_path, index=False)
        print(f"== phase structure: exact-rate table {len(exact_df)} rows ==", flush=True)
    else:
        if structure_path.exists():
            structure_df = pd.read_csv(structure_path)
        if exact_path.exists():
            exact_df = pd.read_csv(exact_path)
    if "ablation" in phases:
        trials = ablation_trials(cfg)
        print(f"== phase ablation: {len(trials)} trials ==", flush=True)
        ablation_records = runner.run_trials(trials, root / "ablation", skip_existing)
    else:
        ablation_records = runner.load_records(root / "ablation")

    selection_path = root / "rd_selection.json"
    selection: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    sweep_records: List[Dict[str, Any]] = []
    needs_selection = (
        "rdmain" in phases
        or ("long" in phases and bool(cfg.long_cells))
        or ("dynamics" in phases and bool(cfg.dynamics_cells))
    )
    if "rdsweep" in phases:
        trials = rdsweep_trials(cfg)
        print(f"== phase rdsweep: {len(trials)} trials ==", flush=True)
        sweep_records = runner.run_trials(trials, root / "rdsweep", skip_existing)
        selection = select_rd(sweep_records)
        with open(selection_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    f"{s}|{m}|{b}": v for (s, m, b), v in selection.items()
                },
                fh,
                indent=2,
                ensure_ascii=False,
            )
    elif selection_path.exists():
        with open(selection_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        for k, v in raw.items():
            s, m, b = k.split("|")
            selection[(s, m, int(b))] = v
        sweep_records = runner.load_records(root / "rdsweep")
    elif needs_selection:
        raise FileNotFoundError(f"{selection_path} missing; run the rdsweep phase first")

    rd_records: List[Dict[str, Any]] = []
    if "rdmain" in phases:
        trials = rdmain_trials(cfg, selection)
        print(f"== phase rdmain: {len(trials)} trials ==", flush=True)
        rd_records = runner.run_trials(trials, root / "rdmain", skip_existing)
    else:
        rd_records = runner.load_records(root / "rdmain")

    long_records: List[Dict[str, Any]] = []
    if "long" in phases and cfg.long_cells:
        trials = long_trials(cfg, selection)
        print(f"== phase long: {len(trials)} trials ==", flush=True)
        long_records = runner.run_trials(trials, root / "long", skip_existing)
    elif (root / "long").exists():
        long_records = runner.load_records(root / "long")

    dynamics_frames: Dict[Tuple[str, str], pd.DataFrame] = {}
    if "dynamics" in phases and cfg.dynamics_cells:
        print("== phase dynamics ==", flush=True)
        dynamics_frames = run_dynamics(cfg, selection, skip_existing)

    tables = exp002_report.build_tables(
        cfg,
        root,
        codec_df=codec_df,
        analytic_df=analytic_df,
        structure_df=structure_df,
        exact_df=exact_df,
        ablation_records=ablation_records,
        rd_records=rd_records,
        long_records=long_records,
        selection=selection,
        sweep_records=sweep_records,
    )
    for name, df in tables.items():
        df.to_csv(root / f"{name}.csv", index=False)

    figures: List[Path] = []
    if make_figures:
        figures = exp002_report.build_figures(
            cfg,
            root,
            tables=tables,
            ablation_records=ablation_records,
            rd_records=rd_records,
            dynamics_frames=dynamics_frames,
            fig_dir=root / "figures",
        )

    with open(root / "tables.md", "w", encoding="utf-8") as fh:
        fh.write(exp002_report.tables_markdown(tables))

    return {
        "root": root,
        "tables": tables,
        "figures": figures,
        "selection": selection,
        "codec_df": codec_df,
        "analytic_df": analytic_df,
        "ablation_records": ablation_records,
        "rd_records": rd_records,
        "long_records": long_records,
        "dynamics_frames": dynamics_frames,
    }


def publish(cfg: ExperimentConfig, dest: str | Path) -> List[Path]:
    root = Path(cfg.output_dir) / cfg.name
    dest = Path(dest)
    (dest / "figures").mkdir(parents=True, exist_ok=True)
    copied: List[Path] = []
    for src in sorted((root / "figures").glob("*.png")):
        target = dest / "figures" / src.name
        shutil.copy2(src, target)
        copied.append(target)
    for src in sorted(root.glob("*.csv")) + sorted(root.glob("*.json")) + [root / "tables.md", root / "config.yaml", root / "env.json"]:
        if src.exists():
            target = dest / src.name
            shutil.copy2(src, target)
            copied.append(target)
    return copied
