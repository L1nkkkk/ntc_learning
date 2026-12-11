"""EXP-002 tables and figures: rate-distortion, Pareto, ablation, dynamics, corrections."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..analysis import plots2
from ..config import ExperimentConfig
from ..runner import safe_dirname
from .spectrum import band_error


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "|" + "|".join(["---"] * len(cols)) + "|",
    ]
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


def _num_pixels(cfg: ExperimentConfig) -> int:
    return int(cfg.image_size[0] * cfg.image_size[1])


def _cfg_of(df: pd.DataFrame) -> pd.DataFrame:
    """Expand the JSON `model_config` column into typed columns."""
    if df.empty:
        return df
    cfg = df["model_config"].map(json.loads)
    out = df.copy()
    for key in (
        "levels",
        "base_res",
        "channels",
        "head_width",
        "head_depth",
        "grid_scalars",
        "head_scalars",
        "pe_scalars",
        "scalars_total",
        "finest_res",
        "grid_nyquist_cpi",
        "posenc",
        "head_activation",
    ):
        out[key] = cfg.map(lambda d, k=key: d.get(k))
    out["resolutions"] = cfg.map(lambda d: json.dumps(d.get("resolutions")))
    return out


def build_tables(
    cfg: ExperimentConfig,
    root: Path,
    *,
    codec_df: pd.DataFrame,
    analytic_df: pd.DataFrame,
    ablation_records: Sequence[Dict[str, Any]],
    rd_records: Sequence[Dict[str, Any]],
    long_records: Sequence[Dict[str, Any]],
    selection: Mapping[Tuple[str, str, int], Dict[str, Any]],
    sweep_records: Sequence[Dict[str, Any]],
    structure_df: Optional[pd.DataFrame] = None,
    exact_df: Optional[pd.DataFrame] = None,
) -> Dict[str, pd.DataFrame]:
    npx = _num_pixels(cfg)
    tables: Dict[str, pd.DataFrame] = {}

    if structure_df is not None and len(structure_df):
        tables["signal_structure"] = structure_df.copy()
    if exact_df is not None and len(exact_df):
        tables["codec_exact_rate"] = exact_df.copy()
    if len(codec_df):
        tables["codec_rd"] = codec_df.copy()
    if len(analytic_df):
        tables["analytic_check"] = analytic_df.copy()

    # --- feature grid capacity allocation -------------------------------------------------
    if ablation_records:
        ab = _cfg_of(pd.DataFrame([runner_flatten_row(r) for r in ablation_records]))
        ab["bpp_actual"] = 8.0 * (ab["bytes_npz_fp32"] + ab["bytes_config_header"]) / npx
        tables["ablation_trials"] = ab
        keep = [
            "signal",
            "model",
            "seed",
            "levels",
            "base_res",
            "channels",
            "resolutions",
            "finest_res",
            "grid_nyquist_cpi",
            "head_width",
            "head_depth",
            "grid_scalars",
            "head_scalars",
            "pe_scalars",
            "scalars",
            "bpp_theoretical_fp32",
            "bpp_actual",
            "psnr",
            "ssim",
            "status",
        ]
        tables["ablation_summary"] = ab[[c for c in keep if c in ab.columns]].sort_values(
            ["signal", "model"]
        )
        capacity = ab.groupby("model", as_index=False).agg(
            levels=("levels", "first"),
            base_res=("base_res", "first"),
            channels=("channels", "first"),
            resolutions=("resolutions", "first"),
            finest_res=("finest_res", "first"),
            grid_nyquist_cpi=("grid_nyquist_cpi", "first"),
            grid_scalars=("grid_scalars", "first"),
            head_width=("head_width", "first"),
            head_depth=("head_depth", "first"),
            head_scalars=("head_scalars", "first"),
            pe_scalars=("pe_scalars", "first"),
            scalars=("scalars", "first"),
        )
        capacity["decoder_params"] = capacity["head_scalars"]
        capacity["grid_share"] = capacity["grid_scalars"] / capacity["scalars"]
        tables["ablation_capacity"] = capacity

    # --- neural rate-distortion (mean +/- std over report seeds) --------------------------
    df = pd.DataFrame([runner_flatten_row(r) for r in rd_records]) if rd_records else pd.DataFrame()
    if len(df):
        df["bpp_actual"] = 8.0 * (df["bytes_npz_fp32"] + df["bytes_config_header"]) / npx
        df["bpp_theoretical"] = df["bpp_theoretical_fp32"]
        tables["rd_trials"] = df
        agg = (
            df.groupby(["signal", "model", "budget"])
            .agg(
                psnr_mean=("psnr", "mean"),
                psnr_std=("psnr", "std"),
                psnr_min=("psnr", "min"),
                psnr_max=("psnr", "max"),
                ssim_mean=("ssim", "mean"),
                mse_mean=("mse", "mean"),
                bpp_theoretical=("bpp_theoretical", "first"),
                bpp_actual=("bpp_actual", "first"),
                scalars=("scalars", "first"),
                bytes_npz_fp32=("bytes_npz_fp32", "first"),
                bytes_config_header=("bytes_config_header", "first"),
                n_seeds=("seed", "count"),
                train_seconds=("train_seconds", "mean"),
                best_eval_psnr=("best_eval_psnr", "mean"),
                converged=("converged", "mean"),
            )
            .reset_index()
        )
        agg["psnr_std"] = agg["psnr_std"].fillna(0.0)
        tables["rd_mean"] = agg.sort_values(["signal", "model", "budget"])

        # --- selection report --------------------------------------------------------
        val = pd.DataFrame(
            [
                {
                    "signal": s,
                    "model": m,
                    "budget": int(b),
                    "hp": json.dumps(v["hp"], sort_keys=True),
                    "hp_short": ",".join(f"{k}={v['hp'][k]}" for k in sorted(v["hp"])),
                    "val_psnr": v["val_psnr"],
                    "all_diverged": v["all_diverged"],
                    "n_candidates": v["n_candidates"],
                }
                for (s, m, b), v in selection.items()
            ]
        )
        spreads = {}
        for rec in sweep_records:
            key = (rec["signal"], rec["model"], int(rec["budget"]))
            spreads.setdefault(key, []).append(float(rec["metrics"]["psnr"]))
        val["val_spread_psnr"] = [
            max(spreads.get((r.signal, r.model, r.budget), [np.nan]))
            - min(spreads.get((r.signal, r.model, r.budget), [np.nan]))
            for r in val.itertuples()
        ]
        merged = val.merge(
            agg[["signal", "model", "budget", "psnr_mean", "psnr_std", "n_seeds"]],
            on=["signal", "model", "budget"],
            how="left",
        )
        merged["report_minus_val"] = merged["psnr_mean"] - merged["val_psnr"]
        tables["rd_selection"] = merged.sort_values(["signal", "model", "budget"])

        # --- SIREN seed study --------------------------------------------------------
        siren = df[(df["model"] == "siren") & (df["signal"].str.startswith("highfreq_periodic"))]
        if len(siren):
            tables["siren_seeds"] = siren[
                ["signal", "budget", "seed", "psnr", "mse", "ssim", "bpp_actual", "status",
                 "final_train_loss", "rel_improve_tail", "converged"]
            ].sort_values(["budget", "seed"])

    # --- under-training check ------------------------------------------------------------
    if long_records and len(df):
        lng = pd.DataFrame([runner_flatten_row(r) for r in long_records])
        base = df[(df["seed"] == cfg.seeds[0]) & (df["budget"] == cfg.primary_budget)]
        cmp = base.merge(
            lng[["signal", "model", "psnr", "steps", "train_seconds", "final_train_loss"]],
            on=["signal", "model"],
            suffixes=("_base", "_long"),
            how="inner",
        )
        cmp["delta_psnr"] = cmp["psnr_long"] - cmp["psnr_base"]
        cmp["undertrained"] = cmp["delta_psnr"] > 0.2
        tables["long_check"] = cmp[
            ["signal", "model", "steps_base", "steps_long", "psnr_base", "psnr_long",
             "delta_psnr", "undertrained", "train_seconds_long"]
        ].sort_values(["signal", "model"])

    # --- Pareto frontier over every measured method ---------------------------------------
    if len(codec_df) and "rd_mean" in tables:
        rows: List[Dict[str, Any]] = []
        for _, r in codec_df.iterrows():
            rows.append(
                {
                    "signal": r["signal"],
                    "method": r["codec"],
                    "family": "traditional",
                    "bits": int(r["bits"]),
                    "bpp": float(r["bpp_total"]),
                    "psnr": float(r["psnr"]),
                    "status": "ok",
                    "budget": np.nan,
                }
            )
        for _, r in tables["rd_mean"].iterrows():
            rows.append(
                {
                    "signal": r["signal"],
                    "method": r["model"],
                    "family": "neural",
                    "bits": 32,
                    "bpp": float(r["bpp_actual"]),
                    "psnr": float(r["psnr_mean"]),
                    "status": "ok",
                    "budget": int(r["budget"]),
                }
            )
        par = pd.DataFrame(rows)
        par["pareto"] = False
        for signal, sub in par.groupby("signal"):
            order = sub.sort_values("bpp")
            best = -np.inf
            for idx, row in order.iterrows():
                if row["psnr"] > best + 1e-9:
                    par.loc[idx, "pareto"] = True
                    best = row["psnr"]
        tables["pareto"] = par.sort_values(["signal", "bpp"])

    # --- EXP-001 fixed-HP curve vs EXP-002 per-budget selection ---------------------------
    cmp_rows = _exp001_comparison(cfg, tables)
    if cmp_rows:
        tables["exp001_comparison"] = pd.DataFrame(cmp_rows)

    # --- spectral dynamics: final state --------------------------------------------------
    dyn_rows = _dynamics_table(root)
    if dyn_rows:
        tables["band_dynamics_final"] = pd.DataFrame(dyn_rows)

    return tables


def runner_flatten_row(rec: Dict[str, Any]) -> Dict[str, Any]:
    """One archive record -> one flat row (same columns as `runner.flatten`)."""
    from .. import runner

    return runner.flatten([rec]).iloc[0].to_dict()


def _exp001_comparison(cfg: ExperimentConfig, tables: Mapping[str, pd.DataFrame]) -> List[Dict[str, Any]]:
    if "rd_selection" not in tables or "rd_mean" not in tables:
        return []
    candidates = [
        Path(cfg.output_dir).parent / "reports" / "exp001" / "rd_table.csv",
        Path(cfg.output_dir) / "exp001_representation" / "rd_table.csv",
    ]
    src = next((p for p in candidates if p.exists()), None)
    if src is None:
        return []
    old = pd.read_csv(src)
    old = old[(old["signal"] == "highfreq_periodic") & (old["model"] == "siren")]
    if old.empty:
        return []
    rows = []
    sel = tables["rd_selection"]
    sel = sel[(sel["signal"] == "highfreq_periodic") & (sel["model"] == "siren")]
    mean = tables["rd_mean"]
    mean = mean[(mean["signal"] == "highfreq_periodic") & (mean["model"] == "siren")]
    for _, r in sel.iterrows():
        m = mean[mean["budget"] == r["budget"]]
        old_row = old[old["budget"] == r["budget"]]
        rows.append(
            {
                "budget": int(r["budget"]),
                "exp001_fixed_hp_psnr": float(old_row["psnr"].iloc[0]) if len(old_row) else np.nan,
                "exp001_bpp_actual": float(old_row["bpp_npz_fp32"].iloc[0]) if len(old_row) else np.nan,
                "exp002_selected_hp": r["hp_short"],
                "exp002_val_psnr": float(r["val_psnr"]),
                "exp002_psnr_mean": float(m["psnr_mean"].iloc[0]) if len(m) else np.nan,
                "exp002_psnr_std": float(m["psnr_std"].iloc[0]) if len(m) else np.nan,
                "delta_vs_exp001": float(m["psnr_mean"].iloc[0] - old_row["psnr"].iloc[0])
                if len(m) and len(old_row)
                else np.nan,
            }
        )
    return rows


def _dynamics_table(root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    d = root / "dynamics"
    if not d.exists():
        return rows
    for cell in sorted(d.glob("*__*")):
        band_csv = cell / "band_history.csv"
        if not band_csv.exists():
            continue
        df = pd.read_csv(band_csv)
        if df.empty:
            continue
        last = df[df["step"] == df["step"].max()]
        meta_path = cell / "cell.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            signal, model = meta["signal"], meta["model"]
        else:
            signal, model = cell.name.split("__", 1)
        for _, r in last.iterrows():
            rows.append(
                {
                    "signal": signal,
                    "model": model,
                    "band": r["band"],
                    "final_rel_db": r["rel_db"],
                    "err_share": r["err_share"],
                    "gt_energy": r["gt_energy"],
                    "final_mse": r["mse"],
                }
            )
    return rows


def tables_markdown(tables: Mapping[str, pd.DataFrame]) -> str:
    md = ["# EXP-002 generated tables", ""]
    for name in (
        "signal_structure",
        "codec_exact_rate",
        "ablation_capacity",
        "ablation_summary",
        "rd_mean",
        "rd_selection",
        "long_check",
        "siren_seeds",
        "analytic_check",
        "exp001_comparison",
        "band_dynamics_final",
    ):
        if name in tables:
            md += [f"## {name}", "", _md_table(tables[name]), ""]
    return "\n".join(md)


def build_figures(
    cfg: ExperimentConfig,
    root: Path,
    *,
    tables: Mapping[str, pd.DataFrame],
    ablation_records: Sequence[Dict[str, Any]],
    rd_records: Sequence[Dict[str, Any]],
    dynamics_frames: Mapping[Tuple[str, str], pd.DataFrame],
    fig_dir: Path,
) -> List[Path]:
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    made: List[Path] = []

    if "codec_rd" in tables and "rd_mean" in tables:
        p = fig_dir / "codec_vs_neural_rd.png"
        plots2.codec_vs_neural_rd(tables["codec_rd"], tables["rd_mean"], p)
        made.append(p)
    if "pareto" in tables:
        p = fig_dir / "pareto_frontier.png"
        plots2.pareto_frontier(tables["pareto"], p)
        made.append(p)
    if "ablation_trials" in tables and len(tables["ablation_trials"]):
        ab = tables["ablation_trials"].copy()
        ab["model_config"] = ab["model_config"].map(json.loads)
        p = fig_dir / "ablation_psnr.png"
        plots2.ablation_bars(ab, p)
        made.append(p)

    for (signal, model), frame in dynamics_frames.items():
        if frame.empty:
            continue
        p = fig_dir / f"band_dynamics_{safe_dirname(signal)}__{model}.png"
        plots2.band_dynamics(signal, model, frame, p)
        made.append(p)

    if "exp001_comparison" in tables and "rd_mean" in tables:
        comp = tables["exp001_comparison"]
        mean = tables["rd_mean"]
        siren = mean[(mean["signal"] == "highfreq_periodic") & (mean["model"] == "siren")].copy()
        if len(siren) and len(comp):
            sel = tables["rd_selection"]
            sel = sel[(sel["signal"] == "highfreq_periodic") & (sel["model"] == "siren")]
            siren = siren.merge(sel[["budget", "hp_short"]], on="budget", how="left")
            fixed = pd.DataFrame(
                {
                    "bpp": comp["exp001_bpp_actual"],
                    "psnr": comp["exp001_fixed_hp_psnr"],
                }
            )
            p = fig_dir / "rd_selection_highfreq_siren.png"
            plots2.rd_selection_compare("highfreq_periodic", fixed, siren, p)
            made.append(p)

    made += _texture_figures(cfg, root, tables, rd_records, fig_dir)
    return made


def _texture_figures(
    cfg: ExperimentConfig,
    root: Path,
    tables: Mapping[str, pd.DataFrame],
    rd_records: Sequence[Dict[str, Any]],
    fig_dir: Path,
) -> List[Path]:
    from ..data import load_field
    from ..metrics import psnr as psnr_fn

    made: List[Path] = []
    if "codec_rd" not in tables:
        return made
    textures = [s for s in cfg.codec_signals if s.startswith("texture:")]
    # prefer textures that also have neural reconstructions, so each panel shows both families
    textures.sort(key=lambda s: (s not in cfg.rd_signals, s))
    textures = textures[:2]
    for i, signal in enumerate(textures):
        field = load_field(signal, *cfg.image_size, cfg.data_seed)
        items: List[Tuple[str, np.ndarray]] = []
        scores: List[float] = []
        for codec in ("dct_truncate", "wavelet_db2", "grid_bilinear"):
            path = root / "codecs" / "recon" / f"{safe_dirname(signal)}__{codec}.npy"
            if not path.exists():
                continue
            rec = np.load(path)
            items.append((codec, rec))
            scores.append(psnr_fn(field.image, rec))
        if rd_records:
            df = pd.DataFrame([runner_flatten_row(r) for r in rd_records])
            df = df[(df["signal"] == signal) & (df["budget"] == cfg.primary_budget) & (df["seed"] == cfg.seeds[0])]
            if len(df):
                best = df.sort_values("psnr", ascending=False).iloc[0]
                recon_path = root / "rdmain" / safe_dirname(str(best["trial_id"])) / "recon.npy"
                if recon_path.exists():
                    rec = np.load(recon_path)
                    items.append((str(best["model"]), rec))
                    scores.append(float(best["psnr"]))
        if not items:
            continue
        p = fig_dir / f"texture_panels_{i}.png"
        plots2.texture_panels(signal, field.image, items, p, psnrs=scores)
        made.append(p)
    return made
