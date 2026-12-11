"""EXP-003 pipeline: Multi-channel PBR material joint neural representation.

Phases
    dataset        Verify & save 256^2 / 512^2 PBR datasets + synthetic controls + manifest
    stats          Channel distributions, Pearson, MI (hist + KSG), PCA/SVD, 2D FFT, gradient corr
    baselines      Raw, BCn (High/Med/Packed via ISPC), PCA+linear, and low-res linear grid
    sweep          Per-budget independent HP selection on validation seed 99
    rdmain         Main multi-seed (0,1,2) runs for Models A(eq/prop), B, C, D across budgets & controls
    loss_ablation  uniform_channel vs equal_map loss weighting comparison & gradient diagnostics
    long           3x extended training duration verification on key cells
    spot512        512x512 resolution spot verification (neural + BCn)
    exp003c        Single-iteration exact dataflow trace + real checkpoint exports for interactive explainer
"""

from __future__ import annotations

import base64
import io
import json
import math
import shutil
import time
import traceback
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from . import runner
from .analysis import plots3
from .analysis.pbr_stats import analyze_material_statistics
from .codecs.pbr_baselines import (
    build_grid_linear_multi,
    run_bcn_baseline,
    run_pca_linear_at_budget,
    run_raw_baseline,
)
from .config import ModelSpec, TrainSpec, resolve_hp
from .data.pbr import (
    DEFAULT_PBR_ROOT,
    MaterialSet,
    load_pbr_material,
    prepare_pbr_dataset,
)
from .models.pbr_models import (
    PBR_ARCH_DESCRIPTIONS,
    build_pbr_model,
    pbr_storage_report,
    verify_pbr_roundtrip,
)
from .pbr_metrics import evaluate_pbr_reconstruction
from .pbr_train import trace_single_iteration_model_d, train_pbr_model
from .train import seed_everything

PHASES = (
    "dataset",
    "stats",
    "baselines",
    "sweep",
    "rdmain",
    "loss_ablation",
    "long",
    "spot512",
    "exp003c",
)


@dataclass
class PBRConfig:
    name: str
    description: str = ""
    pbr_root: str = "../datasets/pbr_exp003"
    primary_size: int = 256
    spot_size: int = 512
    data_seed: int = 0
    real_materials: List[str] = field(default_factory=list)
    synthetic_controls: List[str] = field(default_factory=list)
    models: List[ModelSpec] = field(default_factory=list)
    budgets_bpp: List[float] = field(default_factory=lambda: [2.0, 4.0, 8.0, 16.0, 24.0])
    primary_bpp: float = 8.0
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    sweep_seed: int = 99
    rd_materials: List[str] = field(default_factory=list)
    corr_materials: List[str] = field(default_factory=list)
    corr_budgets_bpp: List[float] = field(default_factory=lambda: [8.0])
    control_budgets_bpp: List[float] = field(default_factory=lambda: [4.0, 8.0, 16.0])
    sweep_anchors: List[str] = field(default_factory=list)
    rd_candidates: List[Dict[str, Any]] = field(default_factory=list)
    loss_ablation_materials: List[str] = field(default_factory=list)
    loss_ablation_models: List[str] = field(default_factory=list)
    long_cells: List[List[Any]] = field(default_factory=list)
    long_mult: int = 3
    spot_512_materials: List[str] = field(default_factory=list)
    spot_512_models: List[str] = field(default_factory=list)
    spot_512_bpp: float = 8.0
    explainer_materials: List[str] = field(default_factory=list)
    explainer_bpp: float = 8.0
    explainer_checkpoints: List[int] = field(default_factory=lambda: [0, 200, 600, 1500])
    trace_material: str = "stone_paving070"
    trace_bpp: float = 8.0
    train: TrainSpec = field(default_factory=TrainSpec)
    output_dir: str = "runs"

    @classmethod
    def load(cls, path: str | Path) -> "PBRConfig":
        p = Path(path)
        with open(p, "r", encoding="utf-8") as fh:
            d = yaml.safe_load(fh)
        d = dict(d)
        d["models"] = [ModelSpec(**m) for m in d.get("models", [])]
        d["train"] = TrainSpec.from_dict(d.get("train"))
        # Resolve pbr_root relative to config directory's parent (ntc_lab) if relative
        raw_root = Path(d.get("pbr_root", "../datasets/pbr_exp003"))
        if not raw_root.is_absolute():
            cand = (p.parent.parent / raw_root).resolve()
            if not cand.exists() and DEFAULT_PBR_ROOT.exists():
                cand = DEFAULT_PBR_ROOT
            d["pbr_root"] = str(cand)
        return cls(**d)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, allow_unicode=True)

    def model_spec(self, name: str) -> ModelSpec:
        for m in self.models:
            if m.name == name:
                return m
        raise KeyError(f"Model {name!r} not in config")

    def all_materials(self) -> List[str]:
        return list(self.real_materials) + list(self.synthetic_controls)


@dataclass
class PBRTrial:
    material: str
    model: str
    target_bpp: float
    seed: int
    hp: Dict[str, Any]
    train: TrainSpec
    size: int
    data_seed: int
    base_params: Dict[str, Any] = field(default_factory=dict)
    loss_scheme: str = "uniform_channel"
    tag: str = ""

    @property
    def trial_id(self) -> str:
        b_str = f"{self.target_bpp:g}"
        base = f"{self.material}__{self.model}__bpp{b_str}__s{self.seed}"
        if self.loss_scheme != "uniform_channel":
            base = f"{base}__{self.loss_scheme}"
        return f"{base}__{self.tag}" if self.tag else base


def _root(cfg: PBRConfig) -> Path:
    r = Path(cfg.output_dir) / cfg.name
    r.mkdir(parents=True, exist_ok=True)
    return r


def _hp_slug(hp: Mapping[str, Any]) -> str:
    return "_".join(f"{k}-{v}" for k, v in sorted(hp.items())) or "default"


def _budget_scalars(target_bpp: float, size: int) -> int:
    return int(round(float(target_bpp) * (size * size) / 32.0))


def _flatten_metrics(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    ov = metrics["overall"]
    pm = metrics["per_map"]
    out: Dict[str, Any] = {
        "total_mse": ov["total_mse"],
        "channel_weighted_psnr": ov["channel_weighted_psnr"],
        "macro_map_psnr": ov["macro_map_psnr"],
        "semantic_weighted_mse": ov["semantic_weighted_mse"],
        "semantic_weighted_psnr": ov["semantic_weighted_psnr"],
    }
    if "albedo" in pm:
        a = pm["albedo"]
        out.update(
            {
                "albedo_mse": a["mse"],
                "albedo_mae": a["mae"],
                "albedo_psnr": a["psnr"],
                "albedo_ssim": a["ssim"],
                "albedo_psnr_linear": a["psnr_linear"],
            }
        )
    if "normal" in pm:
        n = pm["normal"]
        out.update(
            {
                "normal_mse": n["mse"],
                "normal_psnr": n["psnr"],
                "normal_ang_mean_deg": n["ang_mean_deg"],
                "normal_ang_median_deg": n["ang_median_deg"],
                "normal_ang_p95_deg": n["ang_p95_deg"],
                "normal_norm_mean": n["norm_mean"],
                "normal_norm_max_dev": n["norm_max_dev"],
                "normal_nz_neg_frac": n["nz_neg_frac"],
            }
        )
    for mname in ("roughness", "metalness", "ao", "height"):
        if mname in pm:
            s = pm[mname]
            out.update(
                {
                    f"{mname}_mse": s["mse"],
                    f"{mname}_mae": s["mae"],
                    f"{mname}_psnr": s["psnr"],
                    f"{mname}_ssim": s["ssim"],
                }
            )
    return out


# --------------------------------------------------------------------------------------
# Trial Execution & Persistence
# --------------------------------------------------------------------------------------


def run_pbr_trial(
    trial: PBRTrial,
    out_dir: Path,
    pbr_root: Path,
    *,
    skip_existing: bool = True,
    save_recon: bool = False,
) -> Dict[str, Any]:
    tdir = Path(out_dir) / runner.safe_dirname(trial.trial_id)
    mpath = tdir / "metrics.json"
    if skip_existing and mpath.exists():
        with open(mpath, "r", encoding="utf-8") as fh:
            return json.load(fh)

    mat = load_pbr_material(trial.material, size=trial.size, pbr_root=pbr_root, seed=trial.data_seed)
    coords, values = mat.coords(), mat.values()
    model_params, train_spec = resolve_hp(trial.base_params, trial.train, trial.hp)
    model_params["seed"] = int(trial.seed)

    budget_scalars = _budget_scalars(trial.target_bpp, trial.size)
    seed_everything(trial.seed)
    model, model_cfg = build_pbr_model(trial.model, mat.maps, budget_scalars, model_params)
    outcome = train_pbr_model(
        model,
        mat,
        coords,
        values,
        train_spec,
        seed=trial.seed,
        loss_scheme=trial.loss_scheme,
        measure_grads=(trial.seed == 0),
    )

    device = torch.device(train_spec.device)
    model.eval()
    with torch.no_grad():
        pred_raw = model(coords.to(device)).cpu()
    recon_raw = mat.reshape(pred_raw).astype(np.float32)

    metrics = evaluate_pbr_reconstruction(mat, recon_raw, compute_ssim=True)
    storage = pbr_storage_report(model, model_cfg, mat.maps, mat.height, mat.width, trial.target_bpp)

    tdir.mkdir(parents=True, exist_ok=True)
    payload_path = tdir / "payload_fp32.npz"
    payload = {}
    for k, p in model.named_parameters():
        payload[k] = p.detach().cpu().to(torch.float32).numpy()
    for k, b in model.named_buffers():
        payload[k] = b.detach().cpu().to(torch.float32).numpy()
    np.savez(payload_path, **payload)

    roundtrip_err = verify_pbr_roundtrip(trial.model, model_cfg, mat.maps, str(payload_path), coords, pred_raw)
    if save_recon:
        np.save(tdir / "recon_raw.npy", recon_raw)

    # Save history CSV
    hist = outcome.history
    dense = pd.DataFrame(
        {
            "step": hist["step"],
            "lr": hist["lr"],
            "train_loss": hist["train_loss"],
            **{f"loss_{m.name}": hist[f"loss_{m.name}"] for m in mat.maps},
        }
    )
    evals = pd.DataFrame(
        {
            "step": hist["eval_step"],
            "eval_mse": hist["eval_mse"],
            "eval_channel_psnr": hist["eval_channel_psnr"],
        }
    )
    dense.merge(evals, on="step", how="outer").sort_values("step").to_csv(tdir / "history.csv", index=False)

    record: Dict[str, Any] = {
        "trial_id": trial.trial_id,
        "material": trial.material,
        "category": mat.category,
        "is_synthetic_control": mat.is_synthetic_control,
        "num_channels": mat.num_channels,
        "num_maps": len(mat.maps),
        "size": int(trial.size),
        "model": trial.model,
        "target_bpp": float(trial.target_bpp),
        "budget_scalars": int(budget_scalars),
        "seed": int(trial.seed),
        "loss_scheme": trial.loss_scheme,
        "hp": trial.hp,
        "model_config": model_cfg,
        "train_spec": asdict(train_spec),
        "status": "diverged" if outcome.diverged else "ok",
        "roundtrip_max_abs_err": float(roundtrip_err),
        "metrics": metrics,
        "storage": storage,
        "grad_diagnostics": outcome.grad_diagnostics,
        "train": {
            "seconds": float(outcome.seconds),
            "ms_per_step": float(outcome.ms_per_step),
            "diverged_step": int(outcome.diverged_step),
            **outcome.diagnostics,
        },
    }
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, ensure_ascii=False)
    return record


def run_pbr_trials(
    trials: Sequence[PBRTrial],
    out_dir: Path,
    pbr_root: Path,
    *,
    skip_existing: bool = True,
    save_recon: bool = False,
) -> List[Dict[str, Any]]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    for idx, tr in enumerate(trials):
        t0 = time.perf_counter()
        try:
            rec = run_pbr_trial(tr, out_dir, pbr_root, skip_existing=skip_existing, save_recon=save_recon)
            records.append(rec)
            ov = rec["metrics"]["overall"]
            st = rec["storage"]
            print(
                f"[{idx + 1}/{len(trials)}] {tr.trial_id}: "
                f"chPSNR={ov['channel_weighted_psnr']:.2f}dB macro={ov['macro_map_psnr']:.2f}dB "
                f"bpp={st['bpp']['actual_total']:.2f} ({rec['train']['seconds']:.1f}s)",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            failures.append({"trial_id": tr.trial_id, "error": repr(exc), "traceback": traceback.format_exc()})
            print(f"[{idx + 1}/{len(trials)}] {tr.trial_id}: FAILED {exc!r}", flush=True)
    if failures:
        with open(out_dir / "failures.json", "w", encoding="utf-8") as fh:
            json.dump(failures, fh, indent=2, ensure_ascii=False)
    return records


def load_pbr_records(out_dir: Path) -> List[Dict[str, Any]]:
    out_dir = Path(out_dir)
    if not out_dir.exists():
        return []
    out = []
    for p in sorted(out_dir.glob("*/metrics.json")):
        with open(p, "r", encoding="utf-8") as fh:
            out.append(json.load(fh))
    return out


def flatten_pbr_records(records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for r in records:
        st = r["storage"]
        tr = r["train"]
        gd = r.get("grad_diagnostics") or {}
        row: Dict[str, Any] = {
            "trial_id": r["trial_id"],
            "material": r["material"],
            "category": r["category"],
            "is_synthetic_control": bool(r["is_synthetic_control"]),
            "num_channels": int(r["num_channels"]),
            "num_maps": int(r["num_maps"]),
            "size": int(r["size"]),
            "model": r["model"],
            "target_bpp": float(r["target_bpp"]),
            "seed": int(r["seed"]),
            "loss_scheme": r["loss_scheme"],
            "status": r["status"],
            "hp": json.dumps(r["hp"], sort_keys=True),
            "precision": st["precision"],
            "scalars_grid": st["scalars"]["grid"],
            "scalars_decoder": st["scalars"]["decoder"],
            "scalars_buffers": st["scalars"]["buffers"],
            "scalars_total": st["scalars"]["total"],
            "bytes_grid_fp32": st["bytes"]["grid_fp32"],
            "bytes_decoder_fp32": st["bytes"]["decoder_fp32"],
            "bytes_buffers_fp32": st["bytes"]["buffers_fp32"],
            "bytes_theoretical_fp32": st["bytes"]["theoretical_fp32"],
            "bytes_channel_id": st["bytes"]["channel_id_bytes"],
            "bytes_config_header": st["bytes"]["config_header_bytes"],
            "bytes_metadata": st["bytes"]["metadata_total_bytes"],
            "bytes_npz_fp32": st["bytes"]["npz_fp32"],
            "bytes_actual_total": st["bytes"]["actual_total_bytes"],
            "bpp_theoretical": st["bpp"]["theoretical_fp32"],
            "bpp_npz": st["bpp"]["npz_fp32"],
            "bpp_actual": st["bpp"]["actual_total"],
            "budget_dev_pct": st["budget_deviation_theoretical_pct"],
            "roundtrip_max_abs_err": float(r.get("roundtrip_max_abs_err", 0.0)),
            "train_seconds": float(tr["seconds"]),
            "ms_per_step": float(tr["ms_per_step"]),
            "steps_run": int(tr["steps_run"]),
            "final_train_loss": float(tr["final_train_loss"]),
            "rel_improve_tail": float(tr["rel_improve_tail"]),
            "converged": bool(tr["converged"]),
            "grid_grad_cos_mean": gd.get("grid_grad_cos_mean", np.nan),
            "grid_grad_cos_min": gd.get("grid_grad_cos_min", np.nan),
            "head_grad_cos_mean": gd.get("head_grad_cos_mean", np.nan),
            "head_grad_cos_min": gd.get("head_grad_cos_min", np.nan),
        }
        row.update(_flatten_metrics(r["metrics"]))
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Phases 1-3: Dataset, Statistical Analysis, Traditional Baselines
# --------------------------------------------------------------------------------------


def dataset_phase(cfg: PBRConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pbr_root = Path(cfg.pbr_root)
    info = prepare_pbr_dataset(sizes=(cfg.primary_size, cfg.spot_size), pbr_root=pbr_root, overwrite=False)
    manifest_rows: List[Dict[str, Any]] = []
    shape_rows: List[Dict[str, Any]] = []

    for name in cfg.all_materials():
        mat = load_pbr_material(name, size=cfg.primary_size, pbr_root=pbr_root, seed=cfg.data_seed)
        manifest_rows.append(
            {
                "material": mat.name,
                "category": mat.category,
                "is_synthetic_control": mat.is_synthetic_control,
                "source": mat.source,
                "asset_id": mat.asset_id,
                "license": mat.license,
                "source_url": mat.source_url,
                "maps": ",".join(m.name for m in mat.maps),
                "num_maps": len(mat.maps),
                "num_channels": mat.num_channels,
                "tensor_shape_256": f"({mat.height}, {mat.width}, {mat.num_channels})",
                "raw_u8_kb_256": round(mat.height * mat.width * mat.num_channels / 1024.0, 2),
                "normal_post_norm_max_dev": mat.meta.get("normal_norm_stats", {}).get("post_renorm_max_dev", np.nan),
            }
        )
        for m in mat.maps:
            shape_rows.append(
                {
                    "material": mat.name,
                    "map_name": m.name,
                    "semantic": m.semantic,
                    "channels": m.num_ch,
                    "slice": f"[{m.start_ch}:{m.end_ch})",
                    "color_space": m.color_space,
                    "raw_encoding": m.raw_encoding,
                    "raw_dtype": m.raw_dtype,
                    "raw_size": f"{m.raw_size[0]}x{m.raw_size[1]}",
                    "raw_range": f"[{m.raw_min:.4f}, {m.raw_max:.4f}]",
                    "proc_256_range": f"[{m.processed_min:.4f}, {m.processed_max:.4f}]",
                    "raw_file": m.raw_file,
                }
            )
    return pd.DataFrame(manifest_rows), pd.DataFrame(shape_rows)


def stats_phase(cfg: PBRConfig) -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pbr_root = Path(cfg.pbr_root)
    root = _root(cfg)
    sdir = root / "stats"
    sdir.mkdir(parents=True, exist_ok=True)

    stats_by_name: Dict[str, Dict[str, Any]] = {}
    summary_rows: List[Dict[str, Any]] = []
    channel_rows: List[Dict[str, Any]] = []
    pca_rows: List[Dict[str, Any]] = []
    mi_rows: List[Dict[str, Any]] = []

    for sz in (cfg.primary_size, cfg.spot_size):
        mats = cfg.all_materials() if sz == cfg.primary_size else list(cfg.real_materials)
        for name in mats:
            mat = load_pbr_material(name, size=sz, pbr_root=pbr_root, seed=cfg.data_seed)
            st = analyze_material_statistics(mat, mi_bins=64)
            summary_rows.append(st["summary"])
            if sz == cfg.primary_size:
                stats_by_name[name] = st
                # Save JSON summary + matrices for reproducibility
                ser = {
                    "summary": st["summary"],
                    "channel_stats": st["channel_stats"],
                    "histograms": st["histograms"].tolist(),
                    "pearson": st["pearson"].tolist(),
                    "mi_bits": st["mi_bits"].tolist(),
                    "nmi": st["nmi"].tolist(),
                    "grad_pearson": st["grad_pearson"].tolist(),
                    "patch_std_pearson": st["patch_std_pearson"].tolist(),
                    "mi_sensitivity": st["mi_sensitivity"],
                    "mi_ksg_sample_bits": st["mi_ksg_sample_bits"],
                    "spectrum": {
                        "radial_centers": st["spectrum"]["radial_centers"].tolist(),
                        "radial_psds": st["spectrum"]["radial_psds"].tolist(),
                    },
                    "svd_raw": {
                        "singular_values": st["svd_raw"]["singular_values"].tolist(),
                        "evr": st["svd_raw"]["evr"].tolist(),
                        "cev": st["svd_raw"]["cev"].tolist(),
                        "recon_psnr": st["svd_raw"]["recon_psnr"],
                    },
                    "svd_std": {
                        "singular_values": st["svd_std"]["singular_values"].tolist(),
                        "evr": st["svd_std"]["evr"].tolist(),
                        "cev": st["svd_std"]["cev"].tolist(),
                    },
                }
                with open(sdir / f"{name}.json", "w", encoding="utf-8") as fh:
                    json.dump(ser, fh, indent=2, ensure_ascii=False)
                for cs in st["channel_stats"]:
                    channel_rows.append({"material": name, **cs})
                for k_idx, (sv_r, evr_r, cev_r, sv_s, evr_s, cev_s) in enumerate(
                    zip(
                        st["svd_raw"]["singular_values"],
                        st["svd_raw"]["evr"],
                        st["svd_raw"]["cev"],
                        st["svd_std"]["singular_values"],
                        st["svd_std"]["evr"],
                        st["svd_std"]["cev"],
                    ),
                    start=1,
                ):
                    pca_rows.append(
                        {
                            "material": name,
                            "k": k_idx,
                            "sv_raw": float(sv_r),
                            "evr_raw": float(evr_r),
                            "cev_raw": float(cev_r),
                            "pca_recon_psnr": float(st["svd_raw"]["recon_psnr"][k_idx]),
                            "sv_std": float(sv_s),
                            "evr_std": float(evr_s),
                            "cev_std": float(cev_s),
                        }
                    )
                for ms in st["mi_sensitivity"]:
                    mi_rows.append(
                        {
                            "material": name,
                            "bins": ms["bins"],
                            "mean_cross_mi_bits": ms["mean_cross_mi_bits"],
                            "ksg_mean_sample_bits": st["summary"]["mean_ksg_mi_bits_sample"],
                        }
                    )
        print(f"[stats] size={sz} done ({len(mats)} materials)", flush=True)

    return (
        stats_by_name,
        pd.DataFrame(summary_rows),
        pd.DataFrame(channel_rows),
        pd.DataFrame(pca_rows),
        pd.DataFrame(mi_rows),
    )


def baselines_phase(cfg: PBRConfig) -> pd.DataFrame:
    pbr_root = Path(cfg.pbr_root)
    root = _root(cfg)
    bdir = root / "baselines"
    bdir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    device = cfg.train.device

    for name in cfg.all_materials():
        mat = load_pbr_material(name, size=cfg.primary_size, pbr_root=pbr_root, seed=cfg.data_seed)
        coords, values = mat.coords(), mat.values()

        # 1. Raw uncompressed
        raw_res = run_raw_baseline(mat)
        rows.append(
            {
                "material": name,
                "category": mat.category,
                "is_synthetic_control": mat.is_synthetic_control,
                "size": mat.height,
                "codec": raw_res["codec"],
                "target_bpp": raw_res["target_bpp"],
                "raw_bytes": raw_res["raw_bytes"],
                "total_bytes": raw_res["total_bytes"],
                "bpp_raw": raw_res["bpp_raw"],
                "bpp_total": raw_res["bpp_total"],
                "detail": raw_res["format_plan"],
                **_flatten_metrics(raw_res["metrics"]),
            }
        )

        # 2. BCn codecs (high, medium, packed)
        for prof in ("bcn_high", "bcn_medium", "bcn_packed"):
            bres = run_bcn_baseline(mat, profile=prof)
            if prof == "bcn_medium" and name in cfg.explainer_materials:
                np.save(bdir / f"{name}__{prof}_recon.npy", bres["recon"])
            if prof == "bcn_high" and name in cfg.explainer_materials:
                np.save(bdir / f"{name}__{prof}_recon.npy", bres["recon"])
            rows.append(
                {
                    "material": name,
                    "category": mat.category,
                    "is_synthetic_control": mat.is_synthetic_control,
                    "size": mat.height,
                    "codec": bres["codec"],
                    "target_bpp": bres["target_bpp"],
                    "raw_bytes": bres["raw_bytes"],
                    "total_bytes": bres["total_bytes"],
                    "bpp_raw": bres["bpp_raw"],
                    "bpp_total": bres["bpp_total"],
                    "detail": bres["format_plan"],
                    **_flatten_metrics(bres["metrics"]),
                }
            )

        # 3. PCA + linear readout & Low-res bilinear grid + linear readout across target budgets
        for bpp in cfg.budgets_bpp:
            pres = run_pca_linear_at_budget(mat, target_bpp=bpp, quant_bits=8)
            rows.append(
                {
                    "material": name,
                    "category": mat.category,
                    "is_synthetic_control": mat.is_synthetic_control,
                    "size": mat.height,
                    "codec": pres["codec"],
                    "target_bpp": float(bpp),
                    "raw_bytes": pres["raw_bytes"],
                    "total_bytes": pres["total_bytes"],
                    "bpp_raw": pres["bpp_raw"],
                    "bpp_total": pres["bpp_total"],
                    "detail": f"res={pres['res']},k={pres['k']}",
                    **_flatten_metrics(pres["metrics"]),
                }
            )

            budget_sc = _budget_scalars(bpp, mat.height)
            seed_everything(0)
            lgrid, lcfg = build_grid_linear_multi(mat.num_channels, budget_sc, seed=0)
            lspec = replace(cfg.train, steps=1200, lr=0.015, eval_every=600)
            lout = train_pbr_model(lgrid, mat, coords, values, lspec, seed=0, measure_grads=False)
            lgrid.eval()
            with torch.no_grad():
                lpred = lgrid(coords.to(device)).cpu()
            lrecon = mat.reshape(lpred).astype(np.float32)
            lmet = evaluate_pbr_reconstruction(mat, lrecon, compute_ssim=True)
            lst = pbr_storage_report(lgrid, lcfg, mat.maps, mat.height, mat.width, bpp)
            rows.append(
                {
                    "material": name,
                    "category": mat.category,
                    "is_synthetic_control": mat.is_synthetic_control,
                    "size": mat.height,
                    "codec": "grid_linear_multi",
                    "target_bpp": float(bpp),
                    "raw_bytes": lst["bytes"]["theoretical_fp32"],
                    "total_bytes": lst["bytes"]["actual_total_bytes"],
                    "bpp_raw": lst["bpp"]["theoretical_fp32"],
                    "bpp_total": lst["bpp"]["actual_total"],
                    "detail": f"res={lcfg['res']},ch={lcfg['channels']}",
                    **_flatten_metrics(lmet),
                }
            )
        print(f"[baselines] {name} done", flush=True)

    # Also compute 512^2 BCn baselines on spot materials
    for name in cfg.spot_512_materials:
        mat512 = load_pbr_material(name, size=cfg.spot_size, pbr_root=pbr_root, seed=cfg.data_seed)
        for prof in ("bcn_high", "bcn_medium", "bcn_packed"):
            bres = run_bcn_baseline(mat512, profile=prof)
            rows.append(
                {
                    "material": name,
                    "category": mat512.category,
                    "is_synthetic_control": False,
                    "size": mat512.height,
                    "codec": bres["codec"],
                    "target_bpp": bres["target_bpp"],
                    "raw_bytes": bres["raw_bytes"],
                    "total_bytes": bres["total_bytes"],
                    "bpp_raw": bres["bpp_raw"],
                    "bpp_total": bres["bpp_total"],
                    "detail": bres["format_plan"],
                    **_flatten_metrics(bres["metrics"]),
                }
            )

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Phases 4-8: Neural Sweep, Main RD, Correlation Study, Ablations, Long & 512 Spot
# --------------------------------------------------------------------------------------


def build_sweep_trials(cfg: PBRConfig) -> List[PBRTrial]:
    trials: List[PBRTrial] = []
    for mat_name in cfg.sweep_anchors:
        for mspec in cfg.models:
            for bpp in cfg.budgets_bpp:
                for ci, hp in enumerate(cfg.rd_candidates):
                    trials.append(
                        PBRTrial(
                            material=mat_name,
                            model=mspec.name,
                            target_bpp=float(bpp),
                            seed=int(cfg.sweep_seed),
                            hp=dict(hp),
                            train=cfg.train,
                            size=cfg.primary_size,
                            data_seed=cfg.data_seed,
                            base_params=dict(mspec.params),
                            tag=f"cand{ci}_{_hp_slug(hp)}",
                        )
                    )
    return trials


def select_best_hps_per_budget(
    sweep_records: Sequence[Dict[str, Any]],
) -> Dict[Tuple[str, float], Dict[str, Any]]:
    """Select best HP candidate independently per (model, target_bpp) across anchor materials."""
    grouped: Dict[Tuple[str, float, str], List[Dict[str, Any]]] = {}
    for rec in sweep_records:
        hp_key = json.dumps(rec["hp"], sort_keys=True)
        grouped.setdefault((rec["model"], float(rec["target_bpp"]), hp_key), []).append(rec)

    selection: Dict[Tuple[str, float], Dict[str, Any]] = {}
    pairs = sorted({(k[0], k[1]) for k in grouped})
    for model, bpp in pairs:
        cands = [k for k in grouped if k[0] == model and abs(k[1] - bpp) < 1e-9]
        best_ok = None
        best_any = None
        for ck in cands:
            recs = grouped[ck]
            all_ok = all(r["status"] == "ok" for r in recs)
            mean_mse = float(np.mean([r["metrics"]["overall"]["total_mse"] for r in recs]))
            mean_psnr = float(np.mean([r["metrics"]["overall"]["channel_weighted_psnr"] for r in recs]))
            cand_summary = {
                "hp": recs[0]["hp"],
                "val_mean_mse": mean_mse,
                "val_mean_psnr": mean_psnr,
                "all_ok": all_ok,
                "n_anchors": len(recs),
            }
            if best_any is None or mean_mse < best_any["val_mean_mse"]:
                best_any = cand_summary
            if all_ok and (best_ok is None or mean_mse < best_ok["val_mean_mse"]):
                best_ok = cand_summary
        chosen = best_ok if best_ok is not None else best_any
        assert chosen is not None
        chosen["all_diverged"] = best_ok is None
        selection[(model, bpp)] = chosen
    return selection


def build_rdmain_trials(
    cfg: PBRConfig,
    selection: Mapping[Tuple[str, float], Dict[str, Any]],
) -> List[PBRTrial]:
    trials: List[PBRTrial] = []
    # Map material -> budgets list
    mat_budgets: Dict[str, List[float]] = {}
    for m in cfg.rd_materials:
        mat_budgets[m] = [float(b) for b in cfg.budgets_bpp]
    for m in cfg.corr_materials:
        cur = mat_budgets.setdefault(m, [])
        for b in cfg.corr_budgets_bpp:
            if float(b) not in cur:
                cur.append(float(b))
    for m in cfg.synthetic_controls:
        cur = mat_budgets.setdefault(m, [])
        for b in cfg.control_budgets_bpp:
            if float(b) not in cur:
                cur.append(float(b))

    for mat_name, bpps in mat_budgets.items():
        for mspec in cfg.models:
            for bpp in sorted(bpps):
                hp = selection[(mspec.name, float(bpp))]["hp"]
                for seed in cfg.seeds:
                    trials.append(
                        PBRTrial(
                            material=mat_name,
                            model=mspec.name,
                            target_bpp=float(bpp),
                            seed=int(seed),
                            hp=dict(hp),
                            train=cfg.train,
                            size=cfg.primary_size,
                            data_seed=cfg.data_seed,
                            base_params=dict(mspec.params),
                        )
                    )
    return trials


def build_loss_ablation_trials(
    cfg: PBRConfig,
    selection: Mapping[Tuple[str, float], Dict[str, Any]],
) -> List[PBRTrial]:
    trials: List[PBRTrial] = []
    bpp = float(cfg.primary_bpp)
    for mat_name in cfg.loss_ablation_materials:
        for mname in cfg.loss_ablation_models:
            mspec = cfg.model_spec(mname)
            hp = selection[(mname, bpp)]["hp"]
            for scheme in ("uniform_channel", "equal_map"):
                for seed in cfg.seeds:
                    trials.append(
                        PBRTrial(
                            material=mat_name,
                            model=mname,
                            target_bpp=bpp,
                            seed=int(seed),
                            hp=dict(hp),
                            train=cfg.train,
                            size=cfg.primary_size,
                            data_seed=cfg.data_seed,
                            base_params=dict(mspec.params),
                            loss_scheme=scheme,
                        )
                    )
    return trials


def build_long_trials(
    cfg: PBRConfig,
    selection: Mapping[Tuple[str, float], Dict[str, Any]],
) -> List[PBRTrial]:
    trials: List[PBRTrial] = []
    long_train = replace(cfg.train, steps=int(cfg.train.steps * cfg.long_mult))
    for mat_name, mname, bpp in cfg.long_cells:
        mspec = cfg.model_spec(mname)
        hp = selection[(mname, float(bpp))]["hp"]
        trials.append(
            PBRTrial(
                material=str(mat_name),
                model=str(mname),
                target_bpp=float(bpp),
                seed=int(cfg.seeds[0]),
                hp=dict(hp),
                train=long_train,
                size=cfg.primary_size,
                data_seed=cfg.data_seed,
                base_params=dict(mspec.params),
                tag=f"x{cfg.long_mult}",
            )
        )
    return trials


def build_spot512_trials(
    cfg: PBRConfig,
    selection: Mapping[Tuple[str, float], Dict[str, Any]],
) -> List[PBRTrial]:
    trials: List[PBRTrial] = []
    bpp = float(cfg.spot_512_bpp)
    # Scale samples_per_step proportionally or keep 16384 for 512^2
    spot_train = replace(cfg.train, samples_per_step=16384)
    for mat_name in cfg.spot_512_materials:
        for mname in cfg.spot_512_models:
            mspec = cfg.model_spec(mname)
            hp = selection[(mname, bpp)]["hp"]
            trials.append(
                PBRTrial(
                    material=mat_name,
                    model=mname,
                    target_bpp=bpp,
                    seed=int(cfg.seeds[0]),
                    hp=dict(hp),
                    train=spot_train,
                    size=cfg.spot_size,
                    data_seed=cfg.data_seed,
                    base_params=dict(mspec.params),
                    tag="s512",
                )
            )
    return trials


# --------------------------------------------------------------------------------------
# Phase 9: EXP-003-C Single-Step Trace & Real Checkpoint Exports for Explainer
# --------------------------------------------------------------------------------------


def _img_to_png_b64(arr_01: np.ndarray) -> str:
    u8 = np.clip(np.rint(arr_01 * 255.0), 0, 255).astype(np.uint8)
    if u8.ndim == 2:
        im = Image.fromarray(u8, mode="L")
    elif u8.shape[2] == 1:
        im = Image.fromarray(u8[..., 0], mode="L")
    else:
        im = Image.fromarray(u8[..., :3], mode="RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _f32_to_b64(arr: np.ndarray) -> str:
    raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    return base64.b64encode(raw).decode("ascii")


def _export_state_compact(model_cfg: Dict[str, Any], state_dict: Dict[str, np.ndarray], arch: str) -> Dict[str, Any]:
    if arch == "model_d":
        grids = []
        for lv in range(model_cfg["levels"]):
            g = state_dict[f"grid.grids.{lv}"]
            grids.append({"shape": list(g.shape), "data_f32_b64": _f32_to_b64(g)})
        layers = []
        li = 0
        while f"head.net.{li}.weight" in state_dict:
            w = state_dict[f"head.net.{li}.weight"]
            b = state_dict[f"head.net.{li}.bias"]
            layers.append(
                {
                    "weight_shape": list(w.shape),
                    "weight_f32_b64": _f32_to_b64(w),
                    "bias_shape": list(b.shape),
                    "bias_f32_b64": _f32_to_b64(b),
                }
            )
            li += 2  # skip ReLU index
        return {"arch": "model_d", "config": model_cfg, "grids": grids, "layers": layers}
    # model_a_prop
    branches = []
    for bi, bcfg in enumerate(model_cfg["branches"]):
        grids = []
        for lv in range(bcfg["levels"]):
            g = state_dict[f"branches.{bi}.grid.grids.{lv}"]
            grids.append({"shape": list(g.shape), "data_f32_b64": _f32_to_b64(g)})
        layers = []
        li = 0
        while f"branches.{bi}.head.net.{li}.weight" in state_dict:
            w = state_dict[f"branches.{bi}.head.net.{li}.weight"]
            b = state_dict[f"branches.{bi}.head.net.{li}.bias"]
            layers.append(
                {
                    "weight_shape": list(w.shape),
                    "weight_f32_b64": _f32_to_b64(w),
                    "bias_shape": list(b.shape),
                    "bias_f32_b64": _f32_to_b64(b),
                }
            )
            li += 2
        branches.append({"config": bcfg, "grids": grids, "layers": layers})
    return {"arch": "model_a_prop", "config": model_cfg, "branches": branches}


def exp003c_and_explainer_phase(
    cfg: PBRConfig,
    selection: Mapping[Tuple[str, float], Dict[str, Any]],
) -> Dict[str, Any]:
    """Export real multi-checkpoint Model D & Model A weights/maps + 11-step EXP-003-C trace."""
    pbr_root = Path(cfg.pbr_root)
    root = _root(cfg)
    edir = root / "exp003c"
    edir.mkdir(parents=True, exist_ok=True)
    web_dir = (Path(__file__).resolve().parents[3] / "docs" / "explainer" / "exp003_data")
    web_dir.mkdir(parents=True, exist_ok=True)

    bpp = float(cfg.explainer_bpp)
    ckpt_steps = [int(s) for s in cfg.explainer_checkpoints]
    budget_sc = _budget_scalars(bpp, cfg.primary_size)

    # 1. Exact 11-step EXP-003-C trace on trace_material at midpoint of training (step 600)
    trace_mat = load_pbr_material(cfg.trace_material, size=cfg.primary_size, pbr_root=pbr_root, seed=cfg.data_seed)
    # Pick high-gradient interesting boundary pixel (e.g. mortar-stone edge near center)
    grad_mag = np.linalg.norm(np.gradient(trace_mat.tensor[..., 0]), axis=0)
    h, w, _ = trace_mat.tensor.shape
    sub_g = grad_mag[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    py_rel, px_rel = np.unravel_index(int(np.argmax(sub_g)), sub_g.shape)
    trace_py, trace_px = int(h // 4 + py_rel), int(w // 4 + px_rel)

    hp_d = selection[("model_d", bpp)]["hp"]
    params_d, train_d = resolve_hp(dict(cfg.model_spec("model_d").params), cfg.train, hp_d)
    params_d["seed"] = 0
    seed_everything(0)
    model_trace, cfg_trace = build_pbr_model("model_d", trace_mat.maps, budget_sc, params_d)
    coords_t, vals_t = trace_mat.coords(), trace_mat.values()
    pre_train = replace(train_d, steps=600)
    train_pbr_model(model_trace, trace_mat, coords_t, vals_t, pre_train, seed=0, measure_grads=False)
    trace_doc = trace_single_iteration_model_d(
        model_trace,
        trace_mat,
        pixel_y=trace_py,
        pixel_x=trace_px,
        lr=min(float(train_d.lr), 0.001),
        grid_lr_mult=2.0,
    )
    trace_doc["pretrain_steps"] = 600
    trace_doc["step_10_note"] = "Calibrated fine-tuning lr=0.001, grid_lr_mult=2.0 (cosine-tail scale so single-pixel Adam does not overshoot converged weights)."
    trace_doc["model_config"] = cfg_trace
    with open(edir / "exp003c_trace.json", "w", encoding="utf-8") as fh:
        json.dump(trace_doc, fh, indent=2, ensure_ascii=False)

    # 2. Export real trained checkpoints (Model D + Model A_prop) for interactive webpage
    exported_mats = []
    for mat_name in cfg.explainer_materials:
        mat = load_pbr_material(mat_name, size=cfg.primary_size, pbr_root=pbr_root, seed=cfg.data_seed)
        coords, values = mat.coords(), mat.values()

        gt_pngs = {}
        for m in mat.maps:
            gt_pngs[m.name] = _img_to_png_b64(mat.tensor[..., m.start_ch : m.end_ch])

        mat_doc: Dict[str, Any] = {
            "name": mat.name,
            "category": mat.category,
            "source": mat.source,
            "asset_id": mat.asset_id,
            "license": mat.license,
            "height": mat.height,
            "width": mat.width,
            "num_channels": mat.num_channels,
            "channel_names": mat.channel_names,
            "maps": [asdict(m) for m in mat.maps],
            "gt_pngs": gt_pngs,
            "default_pixel": [trace_px, trace_py] if mat_name == cfg.trace_material else [128, 128],
            "models": {},
        }

        for arch in ("model_d", "model_a_prop"):
            hp = selection[(arch, bpp)]["hp"]
            mp, tsp = resolve_hp(dict(cfg.model_spec(arch).params), cfg.train, hp)
            mp["seed"] = 0
            seed_everything(0)
            net, mcfg = build_pbr_model(arch, mat.maps, budget_sc, mp)
            out = train_pbr_model(
                net,
                mat,
                coords,
                values,
                tsp,
                seed=0,
                checkpoint_steps=ckpt_steps,
                measure_grads=(arch == "model_d"),
            )
            ckpt_exports = {}
            for step_id in ckpt_steps:
                sd_np = out.checkpoints[step_id]
                # Load state to generate real decoded preview PNGs & exact metrics
                net_eval, _ = build_pbr_model(arch, mat.maps, None, {"resolved": mcfg, **{k: v for k, v in mp.items() if k != "resolved"}})
                net_eval.load_state_dict({k: torch.from_numpy(v) for k, v in sd_np.items()})
                net_eval.eval()
                with torch.no_grad():
                    pr = net_eval(coords).numpy()
                rec = mat.reshape(pr).astype(np.float32)
                met = evaluate_pbr_reconstruction(mat, rec, compute_ssim=False)
                recon_pngs = {
                    m.name: _img_to_png_b64(np.clip(rec[..., m.start_ch : m.end_ch], 0.0, 1.0))
                    for m in mat.maps
                }
                ckpt_exports[str(step_id)] = {
                    "step": step_id,
                    "metrics_overall": met["overall"],
                    "metrics_per_map": met["per_map"],
                    "recon_pngs": recon_pngs,
                    "weights": _export_state_compact(mcfg, sd_np, arch),
                }
            mat_doc["models"][arch] = {
                "arch": arch,
                "config": mcfg,
                "hp": hp,
                "grad_diagnostics": out.grad_diagnostics,
                "checkpoints": ckpt_exports,
            }

        # Write JS module so both file:// and http:// load without CORS taint
        js_path = web_dir / f"mat_{mat_name}.js"
        js_path.write_text(
            f"window.EXP003_MATERIALS = window.EXP003_MATERIALS || {{}};\n"
            f"window.EXP003_MATERIALS[{json.dumps(mat_name)}] = {json.dumps(mat_doc, ensure_ascii=False)};\n",
            encoding="utf-8",
        )
        exported_mats.append(mat_name)
        print(f"[exp003c] exported interactive checkpoints for {mat_name}", flush=True)

    return {"trace": trace_doc, "exported_materials": exported_mats, "web_dir": str(web_dir)}


# --------------------------------------------------------------------------------------
# Aggregation Tables, Figures, & Full Pipeline
# --------------------------------------------------------------------------------------


def build_summary_tables(
    cfg: PBRConfig,
    root: Path,
    stats_summary_df: pd.DataFrame,
    baselines_df: pd.DataFrame,
    rdmain_df: pd.DataFrame,
    loss_ablation_df: pd.DataFrame,
    long_df: pd.DataFrame,
    spot512_df: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    tables: Dict[str, pd.DataFrame] = {}

    # 1. Aggregated multi-seed RD summary
    if not rdmain_df.empty:
        num_cols = [
            "bpp_actual",
            "bpp_theoretical",
            "channel_weighted_psnr",
            "macro_map_psnr",
            "semantic_weighted_psnr",
            "albedo_psnr",
            "albedo_ssim",
            "albedo_psnr_linear",
            "normal_ang_mean_deg",
            "normal_ang_p95_deg",
            "normal_norm_max_dev",
            "normal_nz_neg_frac",
            "roughness_psnr",
            "roughness_mae",
            "ao_psnr",
            "height_psnr",
            "metalness_psnr",
            "train_seconds",
            "rel_improve_tail",
        ]
        avail = [c for c in num_cols if c in rdmain_df.columns]
        grp = rdmain_df.groupby(["material", "category", "is_synthetic_control", "model", "target_bpp"], as_index=False)
        agg_spec: Dict[str, Tuple[str, str]] = {"n_seeds": ("seed", "count"), "n_converged": ("converged", "sum")}
        for c in avail:
            agg_spec[f"{c}_mean"] = (c, "mean")
            agg_spec[f"{c}_std"] = (c, "std")
        rd_sum = grp.agg(**agg_spec)
        tables["rd_summary"] = rd_sum

        # 2. 2x2 Factorial decomposition (relative to model_a_prop)
        fact_rows: List[Dict[str, Any]] = []
        for (mat_name, bpp), sub in rd_sum.groupby(["material", "target_bpp"]):
            by_m = {row["model"]: row for _, row in sub.iterrows()}
            if not {"model_a_equal", "model_a_prop", "model_b", "model_c", "model_d"}.issubset(by_m):
                continue
            ae, ap, b, c, d = (
                by_m["model_a_equal"],
                by_m["model_a_prop"],
                by_m["model_b"],
                by_m["model_c"],
                by_m["model_d"],
            )
            fact_rows.append(
                {
                    "material": mat_name,
                    "category": ap["category"],
                    "is_synthetic_control": bool(ap["is_synthetic_control"]),
                    "target_bpp": float(bpp),
                    "psnr_a_equal": float(ae["channel_weighted_psnr_mean"]),
                    "psnr_a_prop": float(ap["channel_weighted_psnr_mean"]),
                    "psnr_b": float(b["channel_weighted_psnr_mean"]),
                    "psnr_c": float(c["channel_weighted_psnr_mean"]),
                    "psnr_d": float(d["channel_weighted_psnr_mean"]),
                    "delta_aprop_vs_aequal": float(ap["channel_weighted_psnr_mean"] - ae["channel_weighted_psnr_mean"]),
                    "delta_b_vs_aprop": float(b["channel_weighted_psnr_mean"] - ap["channel_weighted_psnr_mean"]),
                    "delta_c_vs_aprop": float(c["channel_weighted_psnr_mean"] - ap["channel_weighted_psnr_mean"]),
                    "delta_d_vs_aprop": float(d["channel_weighted_psnr_mean"] - ap["channel_weighted_psnr_mean"]),
                    "delta_d_vs_b": float(d["channel_weighted_psnr_mean"] - b["channel_weighted_psnr_mean"]),
                    "delta_d_macro_vs_aprop": float(d["macro_map_psnr_mean"] - ap["macro_map_psnr_mean"]),
                    "delta_d_albedo_psnr": float(d.get("albedo_psnr_mean", np.nan) - ap.get("albedo_psnr_mean", np.nan)),
                    "delta_d_normal_ang_deg": float(d.get("normal_ang_mean_deg_mean", np.nan) - ap.get("normal_ang_mean_deg_mean", np.nan)),
                    "delta_d_roughness_psnr": float(d.get("roughness_psnr_mean", np.nan) - ap.get("roughness_psnr_mean", np.nan)),
                }
            )
        fact_df = pd.DataFrame(fact_rows)
        tables["factorial_gains"] = fact_df

        # 3. EXP-003-B Correlation descriptors merged with factorial gains
        if not stats_summary_df.empty and not fact_df.empty:
            st256 = stats_summary_df[stats_summary_df["height"] == cfg.primary_size].copy()
            merged = fact_df.merge(st256, left_on="material", right_on="name", how="left")
            tables["corr_vs_gain"] = merged

    # 4. Long check comparison vs 1x rdmain
    if not long_df.empty and not rdmain_df.empty:
        lrows = []
        for _, lr in long_df.iterrows():
            base_match = rdmain_df[
                (rdmain_df["material"] == lr["material"])
                & (rdmain_df["model"] == lr["model"])
                & (np.isclose(rdmain_df["target_bpp"], lr["target_bpp"]))
                & (rdmain_df["seed"] == lr["seed"])
            ]
            p1 = float(base_match["channel_weighted_psnr"].iloc[0]) if not base_match.empty else np.nan
            lrows.append(
                {
                    "material": lr["material"],
                    "model": lr["model"],
                    "target_bpp": lr["target_bpp"],
                    "psnr_1x": p1,
                    "psnr_3x": float(lr["channel_weighted_psnr"]),
                    "delta_psnr": float(lr["channel_weighted_psnr"] - p1) if not np.isnan(p1) else np.nan,
                    "tail_rel_1x": float(base_match["rel_improve_tail"].iloc[0]) if not base_match.empty else np.nan,
                    "tail_rel_3x": float(lr["rel_improve_tail"]),
                }
            )
        tables["long_comparison"] = pd.DataFrame(lrows)

    # 5. 512^2 spot comparison vs 256^2
    if not spot512_df.empty and not rdmain_df.empty:
        srows = []
        for _, sr in spot512_df.iterrows():
            m256 = rdmain_df[
                (rdmain_df["material"] == sr["material"])
                & (rdmain_df["model"] == sr["model"])
                & (np.isclose(rdmain_df["target_bpp"], sr["target_bpp"]))
                & (rdmain_df["seed"] == sr["seed"])
            ]
            p256 = float(m256["channel_weighted_psnr"].iloc[0]) if not m256.empty else np.nan
            srows.append(
                {
                    "material": sr["material"],
                    "model": sr["model"],
                    "target_bpp": sr["target_bpp"],
                    "psnr_256": p256,
                    "psnr_512": float(sr["channel_weighted_psnr"]),
                    "normal_ang_256": float(m256["normal_ang_mean_deg"].iloc[0]) if not m256.empty else np.nan,
                    "normal_ang_512": float(sr["normal_ang_mean_deg"]),
                }
            )
        tables["spot512_comparison"] = pd.DataFrame(srows)

    if not loss_ablation_df.empty:
        tables["loss_ablation_summary"] = loss_ablation_df.groupby(
            ["material", "model", "loss_scheme"], as_index=False
        ).mean(numeric_only=True)

    return tables


def run_pipeline(
    cfg: PBRConfig,
    phases: Sequence[str] = PHASES,
    *,
    skip_existing: bool = True,
    make_figures: bool = True,
) -> Dict[str, Any]:
    root = _root(cfg)
    pbr_root = Path(cfg.pbr_root)
    cfg.save(root / "config.yaml")
    with open(root / "env.json", "w", encoding="utf-8") as fh:
        json.dump(runner.env_info(), fh, indent=2, ensure_ascii=False)

    manifest_df = pd.DataFrame()
    shapes_df = pd.DataFrame()
    if "dataset" in phases:
        print("== phase dataset ==", flush=True)
        manifest_df, shapes_df = dataset_phase(cfg)
        manifest_df.to_csv(root / "dataset_manifest.csv", index=False)
        shapes_df.to_csv(root / "tensor_shapes.csv", index=False)
    elif (root / "dataset_manifest.csv").exists():
        manifest_df = pd.read_csv(root / "dataset_manifest.csv")
        if (root / "tensor_shapes.csv").exists():
            shapes_df = pd.read_csv(root / "tensor_shapes.csv")

    stats_by_name: Dict[str, Dict[str, Any]] = {}
    stats_summary_df = pd.DataFrame()
    if "stats" in phases:
        print("== phase stats ==", flush=True)
        stats_by_name, stats_summary_df, ch_df, pca_df, mi_df = stats_phase(cfg)
        stats_summary_df.to_csv(root / "stats_summary.csv", index=False)
        ch_df.to_csv(root / "stats_channels.csv", index=False)
        pca_df.to_csv(root / "stats_pca.csv", index=False)
        mi_df.to_csv(root / "stats_mi_sensitivity.csv", index=False)
    elif (root / "stats_summary.csv").exists():
        stats_summary_df = pd.read_csv(root / "stats_summary.csv")
        for n in cfg.all_materials():
            sp = root / "stats" / f"{n}.json"
            if sp.exists():
                stats_by_name[n] = json.loads(sp.read_text(encoding="utf-8"))

    baselines_df = pd.DataFrame()
    if "baselines" in phases:
        print("== phase baselines ==", flush=True)
        baselines_df = baselines_phase(cfg)
        baselines_df.to_csv(root / "baselines_rd.csv", index=False)
    elif (root / "baselines_rd.csv").exists():
        baselines_df = pd.read_csv(root / "baselines_rd.csv")

    selection_path = root / "rd_selection.json"
    selection: Dict[Tuple[str, float], Dict[str, Any]] = {}
    sweep_records: List[Dict[str, Any]] = []
    if "sweep" in phases:
        trials = build_sweep_trials(cfg)
        print(f"== phase sweep: {len(trials)} trials ==", flush=True)
        sweep_records = run_pbr_trials(trials, root / "sweep", pbr_root, skip_existing=skip_existing)
        flatten_pbr_records(sweep_records).to_csv(root / "sweep_trials.csv", index=False)
        selection = select_best_hps_per_budget(sweep_records)
        with open(selection_path, "w", encoding="utf-8") as fh:
            json.dump({f"{m}|{b:g}": v for (m, b), v in selection.items()}, fh, indent=2, ensure_ascii=False)
    elif selection_path.exists():
        with open(selection_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        for k, v in raw.items():
            m, b = k.split("|")
            selection[(m, float(b))] = v
        sweep_records = load_pbr_records(root / "sweep")

    needs_sel = any(p in phases for p in ("rdmain", "loss_ablation", "long", "spot512", "exp003c"))
    if needs_sel and not selection:
        raise FileNotFoundError(f"{selection_path} missing; run sweep phase first")

    rdmain_records: List[Dict[str, Any]] = []
    if "rdmain" in phases:
        trials = build_rdmain_trials(cfg, selection)
        print(f"== phase rdmain: {len(trials)} trials ==", flush=True)
        # Save recon_raw for primary explainer visual comparison materials (seed=0, 8.0 bpp)
        rdmain_records = run_pbr_trials(trials, root / "rdmain", pbr_root, skip_existing=skip_existing, save_recon=False)
        flatten_pbr_records(rdmain_records).to_csv(root / "rdmain_trials.csv", index=False)
    else:
        rdmain_records = load_pbr_records(root / "rdmain")
    rdmain_df = flatten_pbr_records(rdmain_records)

    loss_records: List[Dict[str, Any]] = []
    if "loss_ablation" in phases:
        trials = build_loss_ablation_trials(cfg, selection)
        print(f"== phase loss_ablation: {len(trials)} trials ==", flush=True)
        loss_records = run_pbr_trials(trials, root / "loss_ablation", pbr_root, skip_existing=skip_existing)
        flatten_pbr_records(loss_records).to_csv(root / "loss_ablation_trials.csv", index=False)
    else:
        loss_records = load_pbr_records(root / "loss_ablation")
    loss_df = flatten_pbr_records(loss_records)

    long_records: List[Dict[str, Any]] = []
    if "long" in phases:
        trials = build_long_trials(cfg, selection)
        print(f"== phase long: {len(trials)} trials ==", flush=True)
        long_records = run_pbr_trials(trials, root / "long", pbr_root, skip_existing=skip_existing)
        flatten_pbr_records(long_records).to_csv(root / "long_trials.csv", index=False)
    else:
        long_records = load_pbr_records(root / "long")
    long_df = flatten_pbr_records(long_records)

    spot_records: List[Dict[str, Any]] = []
    if "spot512" in phases:
        trials = build_spot512_trials(cfg, selection)
        print(f"== phase spot512: {len(trials)} trials ==", flush=True)
        spot_records = run_pbr_trials(trials, root / "spot512", pbr_root, skip_existing=skip_existing)
        flatten_pbr_records(spot_records).to_csv(root / "spot512_trials.csv", index=False)
    else:
        spot_records = load_pbr_records(root / "spot512")
    spot_df = flatten_pbr_records(spot_records)

    exp003c_out: Dict[str, Any] = {}
    if "exp003c" in phases:
        print("== phase exp003c ==", flush=True)
        exp003c_out = exp003c_and_explainer_phase(cfg, selection)

    tables = build_summary_tables(
        cfg,
        root,
        stats_summary_df=stats_summary_df,
        baselines_df=baselines_df,
        rdmain_df=rdmain_df,
        loss_ablation_df=loss_df,
        long_df=long_df,
        spot512_df=spot_df,
    )
    for tname, df in tables.items():
        df.to_csv(root / f"{tname}.csv", index=False)

    # Export summary JS payload for interactive webpage (stats + RD curves + EXP-003-C trace)
    web_dir = Path(__file__).resolve().parents[3] / "docs" / "explainer" / "exp003_data"
    if web_dir.exists():
        def _clean_records(df_in: pd.DataFrame) -> List[Dict[str, Any]]:
            if df_in.empty:
                return []
            rows = df_in.to_dict(orient="records")
            return [
                {
                    k: (None if isinstance(v, float) and (math.isnan(v) or math.isinf(v)) else v)
                    for k, v in r.items()
                }
                for r in rows
            ]

        trace_path = root / "exp003c" / "exp003c_trace.json"
        trace_obj = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else exp003c_out.get("trace", {})
        summary_js_obj = {
            "rd_summary": _clean_records(tables.get("rd_summary", pd.DataFrame())),
            "baselines": _clean_records(baselines_df),
            "factorial_gains": _clean_records(tables.get("factorial_gains", pd.DataFrame())),
            "stats_summary": _clean_records(stats_summary_df),
            "exp003c_trace": trace_obj,
        }
        (web_dir / "summary.js").write_text(
            f"window.EXP003_SUMMARY = {json.dumps(summary_js_obj, ensure_ascii=False, allow_nan=False)};\n",
            encoding="utf-8",
        )

    figures: List[Path] = []
    if make_figures:
        fig_dir = root / "figures"
        mats_256 = {
            name: load_pbr_material(name, size=cfg.primary_size, pbr_root=pbr_root, seed=cfg.data_seed)
            for name in cfg.all_materials()
        }
        figures.append(plots3.plot_dataset_previews(list(mats_256.values()), fig_dir / "fig01_dataset_previews.png"))
        if stats_by_name:
            figures.append(plots3.plot_distributions_and_pca(stats_by_name, mats_256, fig_dir / "fig02_channel_distributions_pca.png"))
            figures.append(plots3.plot_correlation_matrices(stats_by_name, mats_256, fig_dir / "fig03_correlation_matrices.png"))
            figures.append(plots3.plot_spectra_and_mi_sensitivity(stats_by_name, mats_256, fig_dir / "fig04_spectra_and_coherence.png"))
        if "rd_summary" in tables and not baselines_df.empty:
            figures.append(
                plots3.plot_rd_curves_multi_metric(
                    tables["rd_summary"],
                    baselines_df,
                    cfg.rd_materials,
                    fig_dir / "fig05_rd_curves_arch_vs_baselines.png",
                )
            )
            figures.append(
                plots3.plot_synthetic_controls_rd(
                    tables["rd_summary"],
                    baselines_df,
                    cfg.synthetic_controls,
                    fig_dir / "fig05b_rd_curves_synthetic_controls.png",
                )
            )
        if "factorial_gains" in tables:
            sub_fact = tables["factorial_gains"][tables["factorial_gains"]["material"].isin(cfg.rd_materials)]
            if not sub_fact.empty:
                figures.append(plots3.plot_factorial_decomposition(sub_fact, fig_dir / "fig06_factorial_decomposition.png"))
        if "corr_vs_gain" in tables:
            figures.append(plots3.plot_correlation_vs_gain(tables["corr_vs_gain"], fig_dir / "fig07_correlation_vs_joint_gain.png"))
        if rdmain_records or loss_records:
            figures.append(
                plots3.plot_gradient_competition_and_loss_ablation(
                    [r for r in rdmain_records if r.get("grad_diagnostics")],
                    loss_df,
                    fig_dir / "fig08_loss_competition_and_gradients.png",
                )
            )
        # Visual reconstruction & error heatmap on stone_paving070 & composite_planks037a
        for vis_mat in ("stone_paving070", "composite_planks037a"):
            if vis_mat in mats_256:
                mobj = mats_256[vis_mat]
                coords = mobj.coords()
                recons: Dict[str, np.ndarray] = {"gt": mobj.tensor}
                bcn_path = root / "baselines" / f"{vis_mat}__bcn_medium_recon.npy"
                if bcn_path.exists():
                    recons["bcn_medium"] = np.load(bcn_path)
                for arch in ("model_a_prop", "model_b", "model_c", "model_d"):
                    tname = runner.safe_dirname(f"{vis_mat}__{arch}__bpp8__s0")
                    npz_p = root / "rdmain" / tname / "payload_fp32.npz"
                    met_p = root / "rdmain" / tname / "metrics.json"
                    if npz_p.exists() and met_p.exists():
                        mrec = json.loads(met_p.read_text(encoding="utf-8"))
                        mp, _ = resolve_hp(dict(cfg.model_spec(arch).params), cfg.train, mrec["hp"])
                        net, _ = build_pbr_model(arch, mobj.maps, None, {"resolved": mrec["model_config"], **mp})
                        with np.load(npz_p) as d:
                            net.load_state_dict({k: torch.from_numpy(d[k]) for k in d.files})
                        net.eval()
                        with torch.no_grad():
                            recons[arch] = mobj.reshape(net(coords)).astype(np.float32)
                if len(recons) > 2:
                    figures.append(
                        plots3.plot_reconstructions_and_errors(
                            mobj, recons, fig_dir / f"fig09_recon_errors_{vis_mat}.png"
                        )
                    )
        if "long_comparison" in tables or "spot512_comparison" in tables:
            figures.append(
                plots3.plot_long_and_512_spot(
                    tables.get("long_comparison", pd.DataFrame()),
                    tables.get("spot512_comparison", pd.DataFrame()),
                    fig_dir / "fig10_convergence_and_512_spot.png",
                )
            )
        trace_json = root / "exp003c" / "exp003c_trace.json"
        if trace_json.exists() and cfg.trace_material in mats_256:
            trace_obj = json.loads(trace_json.read_text(encoding="utf-8"))
            figures.append(
                plots3.plot_exp003c_trace(
                    mats_256[cfg.trace_material],
                    trace_obj,
                    fig_dir / "fig11_exp003c_single_step_trace.png",
                )
            )

    return {"root": root, "tables": tables, "figures": figures, "selection": selection}


def publish(cfg: PBRConfig, dest: str | Path) -> List[Path]:
    root = Path(cfg.output_dir) / cfg.name
    dest = Path(dest)
    (dest / "figures").mkdir(parents=True, exist_ok=True)
    copied: List[Path] = []
    for src in sorted((root / "figures").glob("*.png")):
        tgt = dest / "figures" / src.name
        shutil.copy2(src, tgt)
        copied.append(tgt)
    for src in (
        sorted(root.glob("*.csv"))
        + sorted(root.glob("*.json"))
        + [root / "config.yaml", root / "env.json"]
    ):
        if src.exists():
            tgt = dest / src.name
            shutil.copy2(src, tgt)
            copied.append(tgt)
    trace_src = root / "exp003c" / "exp003c_trace.json"
    if trace_src.exists():
        tgt = dest / "exp003c_trace.json"
        shutil.copy2(trace_src, tgt)
        copied.append(tgt)
    return copied
