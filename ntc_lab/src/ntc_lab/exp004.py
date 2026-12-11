"""EXP-004 pipeline: Fast Neural Texture Compression (FNTC) reproduction & staged compression analysis.

Phases
    dataset       Prepare/verify 256^2, 512^2, 1024^2 native 9-ch & 10-ch real PBR datasets
    discrepancy   Task 1: Blog prose vs blog shader vs official source discrepancy tests
    task1         Task 1: Base FNTC Quality & Performance across 256^2 -> 512^2 -> 1024^2
    task2         Task 2: Lightweight decoder ablation + FLOPs vs real CUDA 1024^2 inference latency
    task3         Task 3: Full closed-loop staged compression (FP32->RGBA8->ASTC4/6/8), QAT & color diagnostics
    task4         Task 4: Software-simulated bilinear/trilinear/Mip 0..4 filtering verification
    task5         Task 5: Unified Rate-Distortion curves (Direct ASTC vs EXP-003 Model D vs FNTC Q/P)
    task6         Task 6: Export real experimental assets & trace JSON for interactive FNTC explainer
"""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from . import runner
from .analysis import plots4
from .codecs.astc_codec import OfficialASTCCodec, run_astc_material_baseline
from .config import TrainSpec
from .data.pbr import (
    DEFAULT_PBR_ROOT,
    PBR_MATERIAL_SPECS,
    MaterialSet,
    load_pbr_material,
    prepare_pbr_dataset,
)
from .fntc_filtering import probe_hardware_astc_support, run_filtering_and_mipmap_suite
from .fntc_train import (
    FNTCTrainSpec,
    benchmark_fntc_inference_ms,
    trace_fntc_sample,
    train_fntc_model,
)
from .models.fntc import (
    FNTC_ACTIVATIONS,
    FNTC_STAGES,
    FNTCModel,
    evaluate_fntc_stages,
    feature_to_uint8_np,
    load_fntc_stage_and_reconstruct,
)
from .models.pbr_models import build_pbr_model, pbr_storage_report
from .pbr_metrics import evaluate_pbr_reconstruction
from .pbr_train import train_pbr_model
from .train import seed_everything

PHASES = (
    "dataset",
    "discrepancy",
    "task1",
    "task2",
    "task3",
    "task4",
    "task5",
    "task6",
)


@dataclass
class FNTCConfig:
    name: str
    description: str = ""
    pbr_root: str = "../datasets/pbr_exp003"
    output_dir: str = "runs"
    data_seed: int = 0
    materials_9ch: List[str] = field(default_factory=list)
    materials_10ch: List[str] = field(default_factory=list)
    core_materials: List[str] = field(default_factory=list)
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    seeds_1024: List[int] = field(default_factory=lambda: [0, 1])
    presets: List[str] = field(default_factory=lambda: ["quality", "performance"])
    stages: List[str] = field(default_factory=lambda: list(FNTC_STAGES))
    astc_quality: str = "medium"
    train_by_size: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    model_init_scale: float = 0.05
    qat_warmup_frac: float = 0.1
    qat_mult_start: float = 1.0
    qat_mult_end: float = 0.25
    wrap_interval: int = 16
    wrap_strength: float = 1.0
    ablation_activations: List[str] = field(default_factory=lambda: list(FNTC_ACTIVATIONS))
    model_d_budgets_bpp: List[float] = field(default_factory=lambda: [4.0, 8.0, 16.0])
    model_d_steps: int = 2500
    model_d_samples_per_step: int = 16384
    direct_astc_blocks: List[str] = field(default_factory=lambda: ["4x4", "6x6", "8x8", "10x10", "12x12"])
    explainer_materials: List[str] = field(default_factory=list)
    explainer_size: int = 512
    explainer_checkpoints: List[int] = field(default_factory=lambda: [0, 350, 1400, 3500])

    @classmethod
    def load(cls, path: str | Path) -> "FNTCConfig":
        p = Path(path)
        with open(p, "r", encoding="utf-8") as fh:
            d = dict(yaml.safe_load(fh))
        raw_root = Path(d.get("pbr_root", "../datasets/pbr_exp003"))
        if not raw_root.is_absolute():
            cand = (p.parent.parent / raw_root).resolve()
            if not cand.exists() and DEFAULT_PBR_ROOT.exists():
                cand = DEFAULT_PBR_ROOT
            d["pbr_root"] = str(cand)
        if "train_by_size" in d:
            d["train_by_size"] = {int(k): dict(v) for k, v in d["train_by_size"].items()}
        return cls(**d)

    def all_materials(self) -> List[str]:
        return list(self.materials_9ch) + list(self.materials_10ch)

    def train_spec_for_size(self, size: int, **overrides: Any) -> FNTCTrainSpec:
        raw = dict(self.train_by_size[int(size)])
        raw.update(overrides)
        return FNTCTrainSpec(**raw)


def _root(cfg: FNTCConfig) -> Path:
    r = Path(cfg.output_dir) / cfg.name
    r.mkdir(parents=True, exist_ok=True)
    return r


def _save_run_checkpoint(model: FNTCModel, out, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": model.metadata_dict(),
            "train_seconds": float(out.seconds),
            "ms_per_step": float(out.ms_per_step),
            "diagnostics": out.diagnostics,
        },
        run_dir / "model.pt",
    )


def _load_run_checkpoint(run_dir: Path, *, use_grid_sample: bool = True) -> Tuple[FNTCModel, Dict[str, Any]]:
    payload = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    meta = payload["meta"]
    model = FNTCModel(
        height=int(meta["height"]),
        width=int(meta["width"]),
        out_channels=int(meta["out_channels"]),
        preset=str(meta["preset"]),
        activation=str(meta["activation"]),
        output_clamp=str(meta.get("output_clamp", "ste_01")),
        mlp_hidden=int(meta.get("mlp_hidden", 64)),
        mlp_depth=int(meta.get("mlp_depth", 2)),
        extra_const_one=bool(meta.get("extra_const_one", False)),
        use_grid_sample=use_grid_sample,
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    return model, payload


def _train_or_load_fntc(
    cfg: FNTCConfig,
    mat: MaterialSet,
    preset: str,
    seed: int,
    run_dir: Path,
    *,
    activation: str = "hard_swish",
    qat_enable: bool = True,
    output_clamp: str = "ste_01",
    extra_const_one: bool = False,
    subpixel_enable: Optional[bool] = None,
    subpixel_mode: str = "latent_direct",
    loss_scheme: str = "uniform_channel",
    checkpoint_steps: Sequence[int] = (),
    skip_existing: bool = True,
) -> Tuple[FNTCModel, Dict[str, Any], Dict[int, Dict[str, np.ndarray]]]:
    ckpt_file = run_dir / "model.pt"
    extra_ckpts_file = run_dir / "extra_checkpoints.npz"
    if skip_existing and ckpt_file.exists() and (not checkpoint_steps or extra_ckpts_file.exists()):
        model, payload = _load_run_checkpoint(run_dir)
        ckpts: Dict[int, Dict[str, np.ndarray]] = {}
        if checkpoint_steps and extra_ckpts_file.exists():
            with np.load(extra_ckpts_file, allow_pickle=False) as zf:
                for step_id in checkpoint_steps:
                    prefix = f"s{int(step_id)}__"
                    ckpts[int(step_id)] = {
                        k[len(prefix) :]: zf[k] for k in zf.files if k.startswith(prefix)
                    }
        return model, payload, ckpts

    overrides: Dict[str, Any] = {"subpixel_mode": subpixel_mode, "loss_scheme": loss_scheme}
    if subpixel_enable is not None:
        overrides["subpixel_enable"] = bool(subpixel_enable)
    spec = cfg.train_spec_for_size(mat.height, **overrides)

    model = FNTCModel(
        height=mat.height,
        width=mat.width,
        out_channels=mat.num_channels,
        preset=preset,  # type: ignore[arg-type]
        activation=activation,
        init_scale=cfg.model_init_scale,
        qat_enable=qat_enable,
        qat_warmup_frac=cfg.qat_warmup_frac,
        qat_mult_start=cfg.qat_mult_start,
        qat_mult_end=cfg.qat_mult_end,
        wrap_interval=cfg.wrap_interval,
        wrap_strength=cfg.wrap_strength,
        output_clamp=output_clamp,  # type: ignore[arg-type]
        extra_const_one=extra_const_one,
        use_grid_sample=True,
        seed=seed,
    )
    out = train_fntc_model(model, mat, spec, seed=seed, checkpoint_steps=checkpoint_steps)
    _save_run_checkpoint(model, out, run_dir)
    if checkpoint_steps and out.checkpoints:
        flat_ckpts: Dict[str, np.ndarray] = {}
        for sid, sd in out.checkpoints.items():
            for k, v in sd.items():
                flat_ckpts[f"s{int(sid)}__{k}"] = v
        np.savez(extra_ckpts_file, **flat_ckpts)
    payload = {
        "meta": model.metadata_dict(),
        "train_seconds": float(out.seconds),
        "ms_per_step": float(out.ms_per_step),
        "diagnostics": out.diagnostics,
    }
    return model, payload, out.checkpoints


# --------------------------------------------------------------------------------------
# Phase 1: Dataset Preparation & Manifest
# --------------------------------------------------------------------------------------

def run_phase_dataset(cfg: FNTCConfig, root: Path, *, skip_existing: bool = True) -> pd.DataFrame:
    out_csv = root / "fntc_dataset_manifest.csv"
    pbr_root = Path(cfg.pbr_root)
    prepare_pbr_dataset(sizes=(256, 512, 1024), pbr_root=pbr_root, overwrite=False)
    if skip_existing and out_csv.exists():
        return pd.read_csv(out_csv)

    rows: List[Dict[str, Any]] = []
    for name in PBR_MATERIAL_SPECS.keys():
        role = (
            "primary_9ch"
            if name in cfg.materials_9ch
            else ("native_10ch_metal" if name in cfg.materials_10ch else "excluded_incomplete_8ch")
        )
        for sz in (256, 512, 1024):
            mat = load_pbr_material(name, size=sz, pbr_root=pbr_root, seed=cfg.data_seed)
            rows.append(
                {
                    "material": name,
                    "category": mat.category,
                    "role_in_exp004": role,
                    "size": sz,
                    "channels": mat.num_channels,
                    "maps": ",".join(m.name for m in mat.maps),
                    "raw_asset": mat.asset_id,
                    "source": mat.source,
                    "license": mat.license,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


# --------------------------------------------------------------------------------------
# Phase 2: Task 1 Blog vs Shader vs Source Discrepancy Verification
# --------------------------------------------------------------------------------------

def run_phase_discrepancy(cfg: FNTCConfig, root: Path, *, skip_existing: bool = True) -> pd.DataFrame:
    out_csv = root / "task1_discrepancy.csv"
    if skip_existing and out_csv.exists():
        return pd.read_csv(out_csv)

    pbr_root = Path(cfg.pbr_root)
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    rows: List[Dict[str, Any]] = []

    variants = [
        ("baseline_official", dict(activation="hard_swish", output_clamp="ste_01", extra_const_one=False, subpixel_enable=True, subpixel_mode="latent_direct", loss_scheme="uniform_channel", dequant="official")),
        ("shader_leaky_relu", dict(activation="leaky_relu", output_clamp="ste_01", extra_const_one=False, subpixel_enable=True, subpixel_mode="latent_direct", loss_scheme="uniform_channel", dequant="official")),
        ("shader_dequant_minus_half", dict(activation="hard_swish", output_clamp="ste_01", extra_const_one=False, subpixel_enable=True, subpixel_mode="latent_direct", loss_scheme="uniform_channel", dequant="shader_minus_half")),
        ("extra_const_one_tcnn_bias", dict(activation="hard_swish", output_clamp="ste_01", extra_const_one=True, subpixel_enable=True, subpixel_mode="latent_direct", loss_scheme="uniform_channel", dequant="official")),
        ("subpixel_output_bilinear", dict(activation="hard_swish", output_clamp="ste_01", extra_const_one=False, subpixel_enable=True, subpixel_mode="output_bilinear", loss_scheme="uniform_channel", dequant="official")),
        ("subpixel_off_texel_only", dict(activation="hard_swish", output_clamp="ste_01", extra_const_one=False, subpixel_enable=False, subpixel_mode="latent_direct", loss_scheme="uniform_channel", dequant="official")),
        ("source_weighted_loss_10_08_03", dict(activation="hard_swish", output_clamp="ste_01", extra_const_one=False, subpixel_enable=True, subpixel_mode="latent_direct", loss_scheme="fntc_source", dequant="official")),
        ("no_output_clamp", dict(activation="hard_swish", output_clamp="none", extra_const_one=False, subpixel_enable=True, subpixel_mode="latent_direct", loss_scheme="uniform_channel", dequant="official")),
    ]

    for mat_name in ["stone_paving070", "composite_rusty_metal"]:
        mat = load_pbr_material(mat_name, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        for preset in cfg.presets:
            for vname, vkw in variants:
                # Re-use baseline checkpoint when evaluating shader_dequant_minus_half
                run_name = "baseline_official" if vname == "shader_dequant_minus_half" else vname
                rdir = root / "discrepancy_runs" / f"{mat_name}_512_{preset}_{run_name}"
                model, payload, _ = _train_or_load_fntc(
                    cfg,
                    mat,
                    preset,
                    seed=0,
                    run_dir=rdir,
                    activation=vkw["activation"],
                    output_clamp=vkw["output_clamp"],
                    extra_const_one=vkw["extra_const_one"],
                    subpixel_enable=vkw["subpixel_enable"],
                    subpixel_mode=vkw["subpixel_mode"],
                    loss_scheme=vkw["loss_scheme"],
                    skip_existing=skip_existing,
                )
                sdir = root / "tmp_eval" / f"disc_{mat_name}_{preset}_{vname}"
                st_rows, _ = evaluate_fntc_stages(
                    model,
                    mat,
                    sdir,
                    stages=("fp32", "rgba8", "astc6x6"),
                    astc_codec=codec,
                    astc_quality=cfg.astc_quality,
                    dequant_mode=vkw["dequant"],
                    compute_ssim=True,
                    device="cuda" if torch.cuda.is_available() else "cpu",
                )
                by_s = {r["stage"]: r for r in st_rows}
                rows.append(
                    {
                        "material": mat_name,
                        "size": 512,
                        "preset": preset,
                        "variant": vname,
                        "train_seconds": float(payload["train_seconds"]),
                        "fp32_psnr": by_s["fp32"]["channel_weighted_psnr"],
                        "fp32_normal_deg": by_s["fp32"]["normal_ang_mean_deg"],
                        "rgba8_psnr": by_s["rgba8"]["channel_weighted_psnr"],
                        "rgba8_normal_deg": by_s["rgba8"]["normal_ang_mean_deg"],
                        "astc6x6_psnr": by_s["astc6x6"]["channel_weighted_psnr"],
                        "astc6x6_normal_deg": by_s["astc6x6"]["normal_ang_mean_deg"],
                        "fp32_albedo_psnr": by_s["fp32"]["albedo_psnr"],
                        "fp32_rough_psnr": by_s["fp32"]["roughness_psnr"],
                    }
                )
                shutil.rmtree(sdir, ignore_errors=True)
                print(f"[discrepancy] {mat_name} {preset} {vname}: fp32={by_s['fp32']['channel_weighted_psnr']:.2f} astc6={by_s['astc6x6']['channel_weighted_psnr']:.2f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


# --------------------------------------------------------------------------------------
# Phase 3: Task 1 Base FNTC Scaling (256^2 -> 512^2 -> 1024^2) + Task 3 Staged Compression
# --------------------------------------------------------------------------------------

def _run_dir_task1(root: Path, mat_name: str, size: int, preset: str, seed: int) -> Path:
    return root / "task1_models" / f"{mat_name}__sz{size}__{preset}__s{seed}"


def run_phase_task1_and_task3(
    cfg: FNTCConfig,
    root: Path,
    *,
    run_task3: bool = True,
    skip_existing: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    t1_csv = root / "task1_scaling_trials.csv"
    t3_trials_csv = root / "task3_staged_trials.csv"
    t3_summary_csv = root / "task3_staged_summary.csv"

    pbr_root = Path(cfg.pbr_root)
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    all_stage_rows: List[Dict[str, Any]] = []
    # Keep per-trial completion checkpoints on disk for instant resume
    per_run_cache_dir = root / "task3_stage_cache"
    per_run_cache_dir.mkdir(parents=True, exist_ok=True)

    size_seeds = [
        (256, cfg.seeds),
        (512, cfg.seeds),
        (1024, cfg.seeds_1024),
    ]

    for size, seeds in size_seeds:
        for mat_name in cfg.all_materials():
            mat = load_pbr_material(mat_name, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
            for preset in cfg.presets:
                for seed in seeds:
                    rdir = _run_dir_task1(root, mat_name, size, preset, seed)
                    model, payload, _ = _train_or_load_fntc(
                        cfg, mat, preset, seed, rdir, skip_existing=skip_existing
                    )
                    cache_json = per_run_cache_dir / f"{mat_name}__sz{size}__{preset}__s{seed}.json"
                    if skip_existing and cache_json.exists():
                        st_rows = json.loads(cache_json.read_text(encoding="utf-8"))
                    else:
                        # Keep persistent staged artifacts for representative 512^2 & 1024^2 seed 0 runs
                        keep_assets = (seed == 0) and (
                            (size == 1024 and mat_name in ("stone_paving070", "composite_rusty_metal"))
                            or (size == 512 and mat_name == "stone_paving070")
                        )
                        export_dir = (
                            (root / "staged_assets" / f"{mat_name}__sz{size}__{preset}__s{seed}")
                            if keep_assets
                            else (root / "tmp_eval" / f"{mat_name}__sz{size}__{preset}__s{seed}")
                        )
                        st_rows, _ = evaluate_fntc_stages(
                            model,
                            mat,
                            export_dir,
                            stages=cfg.stages if run_task3 else ("fp32", "rgba8", "astc6x6"),
                            astc_codec=codec,
                            astc_quality=cfg.astc_quality,
                            compute_ssim=True,
                            device=device,
                        )
                        for r in st_rows:
                            r.update(
                                {
                                    "material": mat_name,
                                    "channels": mat.num_channels,
                                    "size": size,
                                    "preset": preset,
                                    "seed": seed,
                                    "train_seconds": float(payload["train_seconds"]),
                                    "ms_per_step": float(payload["ms_per_step"]),
                                }
                            )
                        if not keep_assets:
                            shutil.rmtree(export_dir, ignore_errors=True)
                        cache_json.write_text(json.dumps(st_rows, indent=2, ensure_ascii=False), encoding="utf-8")

                    all_stage_rows.extend(st_rows)
                    by_s = {r["stage"]: r for r in st_rows}
                    print(
                        f"[task1/3] {mat_name:21s} {size}² {preset:11s} s{seed} ({payload['train_seconds']:.1f}s) | "
                        f"fp32={by_s['fp32']['channel_weighted_psnr']:.2f} "
                        f"rgba8={by_s['rgba8']['channel_weighted_psnr']:.2f} "
                        f"astc4={by_s.get('astc4x4', {}).get('channel_weighted_psnr', float('nan')):.2f} "
                        f"astc6={by_s['astc6x6']['channel_weighted_psnr']:.2f} "
                        f"astc8={by_s.get('astc8x8', {}).get('channel_weighted_psnr', float('nan')):.2f}",
                        flush=True,
                    )

    full_df = pd.DataFrame(all_stage_rows)
    full_df.to_csv(t1_csv, index=False)
    full_df.to_csv(t3_trials_csv, index=False)

    num_cols = [
        "bpp_runtime",
        "bpp_package",
        "compression_ratio_package",
        "feature_payload_bytes",
        "feature_container_bytes",
        "decoder_payload_bytes",
        "metadata_bytes",
        "latent_mse",
        "latent_psnr",
        "astc_only_latent_mse",
        "channel_weighted_psnr",
        "macro_map_psnr",
        "semantic_weighted_psnr",
        "mean_ssim",
        "albedo_psnr",
        "albedo_ssim",
        "normal_ang_mean_deg",
        "normal_ang_p95_deg",
        "roughness_psnr",
        "ao_psnr",
        "height_psnr",
        "delta_psnr_vs_fp32",
        "delta_psnr_vs_rgba8",
        "train_seconds",
    ]
    avail_cols = [c for c in num_cols if c in full_df.columns]
    sum_df = full_df.groupby(["size", "preset", "stage"], as_index=False)[avail_cols].agg(["mean", "std"])
    sum_df.columns = [f"{a}_{b}" if b else a for a, b in sum_df.columns]
    sum_df.to_csv(t3_summary_csv, index=False)

    # Extra Task 3 Diagnostics: QAT vs No-QAT & Color Mode (-cl vs srgb_gpu_decode vs -normal)
    _run_task3_diagnostics(cfg, root, skip_existing=skip_existing)
    return full_df, sum_df


def _run_task3_diagnostics(cfg: FNTCConfig, root: Path, *, skip_existing: bool = True) -> None:
    qat_csv = root / "task3_qat_ablation.csv"
    cm_csv = root / "task3_astc_colormode_diag.csv"
    pbr_root = Path(cfg.pbr_root)
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not (skip_existing and qat_csv.exists()):
        q_rows: List[Dict[str, Any]] = []
        for mat_name in ["stone_paving070", "composite_rusty_metal"]:
            mat = load_pbr_material(mat_name, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
            for preset in cfg.presets:
                for qat_flag in (True, False):
                    for seed in cfg.seeds:
                        if qat_flag:
                            rdir = _run_dir_task1(root, mat_name, 512, preset, seed)
                        else:
                            rdir = root / "task3_noqat_models" / f"{mat_name}__sz512__{preset}__s{seed}"
                        model, payload, _ = _train_or_load_fntc(
                            cfg, mat, preset, seed, rdir, qat_enable=qat_flag, skip_existing=skip_existing
                        )
                        sdir = root / "tmp_eval" / f"qat_{qat_flag}_{mat_name}_{preset}_s{seed}"
                        st_rows, _ = evaluate_fntc_stages(
                            model, mat, sdir, stages=cfg.stages, astc_codec=codec, astc_quality=cfg.astc_quality, compute_ssim=False, device=device
                        )
                        shutil.rmtree(sdir, ignore_errors=True)
                        for r in st_rows:
                            r.update({"material": mat_name, "size": 512, "preset": preset, "seed": seed, "qat_enable": qat_flag})
                            q_rows.append(r)
        pd.DataFrame(q_rows).to_csv(qat_csv, index=False)

    if not (skip_existing and cm_csv.exists()):
        cm_rows: List[Dict[str, Any]] = []
        mat = load_pbr_material("stone_paving070", size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        model, _ = _load_run_checkpoint(_run_dir_task1(root, "stone_paving070", 512, "quality", 0))
        for cm in ("linear", "srgb", "srgb_gpu_decode", "normal"):
            sdir = root / "tmp_eval" / f"cm_{cm}"
            st_rows, _ = evaluate_fntc_stages(
                model, mat, sdir, stages=("astc6x6",), astc_codec=codec, astc_quality=cfg.astc_quality, color_mode=cm, compute_ssim=True, device=device
            )
            shutil.rmtree(sdir, ignore_errors=True)
            for r in st_rows:
                r["color_mode"] = cm
                cm_rows.append(r)
        pd.DataFrame(cm_rows).to_csv(cm_csv, index=False)


# --------------------------------------------------------------------------------------
# Phase 4: Task 2 Lightweight Decoder Ablation
# --------------------------------------------------------------------------------------

def run_phase_task2(cfg: FNTCConfig, root: Path, *, skip_existing: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    trials_csv = root / "task2_ablation_trials.csv"
    sum_csv = root / "task2_ablation_summary.csv"
    if skip_existing and trials_csv.exists() and sum_csv.exists():
        return pd.read_csv(trials_csv), pd.read_csv(sum_csv)

    pbr_root = Path(cfg.pbr_root)
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows: List[Dict[str, Any]] = []

    # Benchmark 1024^2 inference latency once per (preset, activation)
    bench_cache: Dict[Tuple[str, str], Dict[str, float]] = {}

    for mat_name in cfg.core_materials:
        mat = load_pbr_material(mat_name, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        for preset in cfg.presets:
            for act in cfg.ablation_activations:
                for seed in cfg.seeds:
                    if act == "hard_swish":
                        rdir = _run_dir_task1(root, mat_name, 512, preset, seed)
                    else:
                        rdir = root / "task2_models" / f"{mat_name}__sz512__{preset}__{act}__s{seed}"
                    model, payload, _ = _train_or_load_fntc(
                        cfg, mat, preset, seed, rdir, activation=act, skip_existing=skip_existing
                    )
                    if (preset, act) not in bench_cache:
                        # Benchmark on 1024^2 target resolution
                        m_bench = FNTCModel(1024, 1024, 9, preset=preset, activation=act, use_grid_sample=True)  # type: ignore[arg-type]
                        bench_cache[(preset, act)] = benchmark_fntc_inference_ms(m_bench, eval_size=1024, device=device)

                    sdir = root / "tmp_eval" / f"t2_{mat_name}_{preset}_{act}_s{seed}"
                    st_rows, _ = evaluate_fntc_stages(
                        model, mat, sdir, stages=("fp32", "rgba8", "astc6x6"), astc_codec=codec, astc_quality=cfg.astc_quality, compute_ssim=True, device=device
                    )
                    shutil.rmtree(sdir, ignore_errors=True)
                    by_s = {r["stage"]: r for r in st_rows}
                    cstats = model.decoder.complexity_stats()
                    bstats = bench_cache[(preset, act)]

                    grid_params = int(sum(g.numel() for g in model.grids))
                    rows.append(
                        {
                            "material": mat_name,
                            "size": 512,
                            "preset": preset,
                            "activation": act,
                            "seed": seed,
                            "grid_params": grid_params,
                            "decoder_params": cstats["decoder_params"],
                            "total_params": grid_params + cstats["decoder_params"],
                            "decoder_bytes_fp32": cstats["decoder_bytes_fp32"],
                            "decoder_macs_per_texel": cstats["decoder_macs_per_texel"],
                            "decoder_act_ops_per_texel": cstats["decoder_act_ops_per_texel"],
                            "decoder_flops_per_texel": cstats["decoder_flops_per_texel"],
                            "sampler_bilinear_macs_per_texel": cstats["sampler_bilinear_macs_per_texel"],
                            "train_seconds": float(payload["train_seconds"]),
                            "ms_per_step": float(payload["ms_per_step"]),
                            "infer_1024_full_ms": bstats["full_forward_ms"],
                            "infer_1024_decoder_only_ms": bstats["decoder_only_ms"],
                            "infer_1024_mpixels_per_sec": bstats["mpixels_per_sec"],
                            "fp32_psnr": by_s["fp32"]["channel_weighted_psnr"],
                            "fp32_normal_ang_mean_deg": by_s["fp32"]["normal_ang_mean_deg"],
                            "fp32_albedo_ssim": by_s["fp32"]["albedo_ssim"],
                            "rgba8_psnr": by_s["rgba8"]["channel_weighted_psnr"],
                            "astc6x6_psnr": by_s["astc6x6"]["channel_weighted_psnr"],
                            "astc6x6_normal_ang_mean_deg": by_s["astc6x6"]["normal_ang_mean_deg"],
                            "astc6x6_normal_ang_p95_deg": by_s["astc6x6"]["normal_ang_p95_deg"],
                            "astc6x6_albedo_ssim": by_s["astc6x6"]["albedo_ssim"],
                        }
                    )
                    print(
                        f"[task2] {mat_name:21s} {preset:11s} {act:10s} s{seed} | "
                        f"params={cstats['decoder_params']:4d} flops={cstats['decoder_flops_per_texel']:5d} "
                        f"infer1024={bstats['full_forward_ms']:.2f}ms | fp32={by_s['fp32']['channel_weighted_psnr']:.2f} astc6={by_s['astc6x6']['channel_weighted_psnr']:.2f}",
                        flush=True,
                    )

    df = pd.DataFrame(rows)
    df.to_csv(trials_csv, index=False)
    sum_cols = [
        "decoder_params",
        "decoder_macs_per_texel",
        "decoder_flops_per_texel",
        "train_seconds",
        "infer_1024_full_ms",
        "infer_1024_decoder_only_ms",
        "infer_1024_mpixels_per_sec",
        "fp32_psnr",
        "fp32_normal_ang_mean_deg",
        "rgba8_psnr",
        "astc6x6_psnr",
        "astc6x6_normal_ang_mean_deg",
        "astc6x6_albedo_ssim",
    ]
    sdf = df.groupby(["preset", "activation"], as_index=False)[sum_cols].agg(["mean", "std"])
    sdf.columns = [f"{a}_{b}" if b else a for a, b in sdf.columns]
    sdf.to_csv(sum_csv, index=False)
    return df, sdf


# --------------------------------------------------------------------------------------
# Phase 5: Task 4 Filtering & Mipmap Verification (Software Simulation)
# --------------------------------------------------------------------------------------

def run_phase_task4(cfg: FNTCConfig, root: Path, *, skip_existing: bool = True) -> pd.DataFrame:
    out_csv = root / "task4_filtering_mipmap.csv"
    env_json = root / "task4_env_probe.json"
    hw_probe = probe_hardware_astc_support()
    env_json.write_text(json.dumps(hw_probe, indent=2, ensure_ascii=False), encoding="utf-8")

    if skip_existing and out_csv.exists():
        return pd.read_csv(out_csv)

    pbr_root = Path(cfg.pbr_root)
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    all_rows: List[Dict[str, Any]] = []

    for mat_name in ["stone_paving070", "composite_rusty_metal"]:
        mat = load_pbr_material(mat_name, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        # 1. Compare Affine vs Hard-Swish vs EXP-003 MLP across Quality & Performance on FP32 & ASTC6x6
        for preset in cfg.presets:
            for act in ("affine", "hard_swish", "exp003_mlp"):
                rdir = (
                    _run_dir_task1(root, mat_name, 512, preset, 0)
                    if act == "hard_swish"
                    else root / "task2_models" / f"{mat_name}__sz512__{preset}__{act}__s0"
                )
                model, _, _ = _train_or_load_fntc(
                    cfg, mat, preset, 0, rdir, activation=act, skip_existing=True
                )
                for stg in ("fp32", "rgba8", "astc6x6"):
                    if act != "hard_swish" and stg == "rgba8":
                        continue
                    suite = run_filtering_and_mipmap_suite(
                        model,
                        mat,
                        tag=f"{mat_name}_{preset}_{act}_{stg}",
                        stage=stg,
                        max_mip=4,
                        astc_codec=codec,
                        apply_clamp_before_filter=True,
                    )
                    for r in suite["rows"]:
                        r["material"] = mat_name
                        r["subpixel_trained"] = True
                        all_rows.append(r)

        # 2. Pure un-clamped affine mathematical commutativity check
        rdir_aff = root / "task2_models" / f"{mat_name}__sz512__quality__affine__s0"
        m_aff, _ = _load_run_checkpoint(rdir_aff, use_grid_sample=False)
        suite_raw = run_filtering_and_mipmap_suite(
            m_aff,
            mat,
            tag=f"{mat_name}_quality_affine_noclamp_proof",
            stage="fp32",
            max_mip=2,
            apply_clamp_before_filter=False,
        )
        for r in suite_raw["rows"]:
            r["material"] = mat_name
            r["subpixel_trained"] = True
            all_rows.append(r)

        # 3. Texel-center-only trained vs Subpixel-trained comparison
        rdir_nosub = root / "discrepancy_runs" / f"{mat_name}_512_quality_subpixel_off_texel_only"
        m_nosub, _, _ = _train_or_load_fntc(
            cfg, mat, "quality", 0, rdir_nosub, subpixel_enable=False, skip_existing=True
        )
        suite_nosub = run_filtering_and_mipmap_suite(
            m_nosub,
            mat,
            tag=f"{mat_name}_quality_hard_swish_nosubpixel",
            stage="fp32",
            max_mip=4,
            apply_clamp_before_filter=True,
        )
        for r in suite_nosub["rows"]:
            r["material"] = mat_name
            r["subpixel_trained"] = False
            all_rows.append(r)

        print(f"[task4] finished software filtering/mipmap suite for {mat_name}", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(out_csv, index=False)
    return df


# --------------------------------------------------------------------------------------
# Phase 6: Task 5 Unified Rate-Distortion Comparison
# --------------------------------------------------------------------------------------

def _write_rtxntc_status(root: Path) -> Dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[3]
    rtx_root = repo_root / "third_party" / "RTXNTC"
    ext = rtx_root / "external"
    empty_submodules = []
    if ext.exists():
        for sub in sorted(ext.iterdir()):
            if sub.is_dir() and not any(sub.iterdir()):
                empty_submodules.append(sub.name)
    status = {
        "rtxntc_available_locally": False,
        "rtxntc_source_path": str(rtx_root),
        "empty_external_submodules": empty_submodules,
        "reason": (
            "third_party/RTXNTC is source-only with empty uninitialized submodules "
            f"({', '.join(empty_submodules)}) and requires CMake build with Donut, AgilitySDK NuGet, "
            "DirectStorage, OptiX, and DXC/Slang shaders. Prebuilt ntc-cli.exe does not exist in workspace. "
            "Per scientific fidelity constraints, no unverified RTXNTC numbers are fabricated."
        ),
    }
    (root / "rtxntc_status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
    return status


def run_phase_task5(
    cfg: FNTCConfig,
    root: Path,
    *,
    skip_existing: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rd_trials_csv = root / "task5_rd_trials.csv"
    rd_sum_csv = root / "task5_rd_summary.csv"
    matched_csv = root / "task5_same_format_vs_matched_rate.csv"
    _write_rtxntc_status(root)

    if skip_existing and rd_trials_csv.exists() and rd_sum_csv.exists():
        return pd.read_csv(rd_trials_csv), pd.read_csv(rd_sum_csv)

    pbr_root = Path(cfg.pbr_root)
    rows: List[Dict[str, Any]] = []

    # 1. Direct ASTC baselines (packed & per_map across 4x4..12x12) on 512^2 and 1024^2
    for size in (512, 1024):
        for mat_name in cfg.all_materials():
            mat = load_pbr_material(mat_name, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
            for layout in ("packed", "per_map"):
                for block in cfg.direct_astc_blocks:
                    res = run_astc_material_baseline(
                        mat, block=block, layout=layout, quality=cfg.astc_quality
                    )
                    ov = res["metrics"]["overall"]
                    pm = res["metrics"]["per_map"]
                    alb = pm.get("albedo", {})
                    nrm = pm.get("normal", {})
                    ssim_vals = [float(v["ssim"]) for v in pm.values() if "ssim" in v and math.isfinite(float(v["ssim"]))]
                    rows.append(
                        {
                            "size": size,
                            "material": mat_name,
                            "seed": 0,
                            "method_family": f"direct_astc_{layout}",
                            "method_label": f"Direct ASTC {block} ({layout})",
                            "block_or_stage": block,
                            "bpp_total": res["bpp_total"],
                            "bpp_payload": res["bpp_raw"],
                            "total_bytes": res["total_bytes"],
                            "channel_weighted_psnr": ov["channel_weighted_psnr"],
                            "macro_map_psnr": ov["macro_map_psnr"],
                            "semantic_weighted_psnr": ov["semantic_weighted_psnr"],
                            "albedo_psnr": alb.get("psnr", float("nan")),
                            "albedo_ssim": alb.get("ssim", float("nan")),
                            "mean_ssim": float(np.mean(ssim_vals)) if ssim_vals else float("nan"),
                            "normal_ang_mean_deg": nrm.get("ang_mean_deg", float("nan")),
                            "normal_ang_p95_deg": nrm.get("ang_p95_deg", float("nan")),
                            "format_plan": res["format_plan"],
                        }
                    )
            print(f"[task5] Direct ASTC baselines finished for {mat_name} ({size}²)", flush=True)

    # 2. EXP-003 Model D at matched 512^2 across all 6 materials & budgets [4.0, 8.0, 16.0] bpp
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for mat_name in cfg.all_materials():
        mat = load_pbr_material(mat_name, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        coords, values = mat.coords(), mat.values()
        for target_bpp in cfg.model_d_budgets_bpp:
            for seed in cfg.seeds:
                m_dir = root / "task5_model_d" / f"{mat_name}__sz512__bpp{target_bpp:g}__s{seed}"
                m_json = m_dir / "metrics.json"
                if skip_existing and m_json.exists():
                    rec = json.loads(m_json.read_text(encoding="utf-8"))
                else:
                    budget_scalars = int(round(float(target_bpp) * (512 * 512) / 32.0))
                    seed_everything(seed)
                    model_d, model_cfg = build_pbr_model(
                        "model_d",
                        mat.maps,
                        budget_scalars,
                        {"grid_ratio": 0.75, "head_depth": 2, "grid_lr_mult": 10.0, "init_scale": 0.1, "grid_pref": "resolution", "use_grid_sample": True, "seed": seed},
                    )
                    tspec = TrainSpec(
                        optimizer="adam",
                        lr=0.01,
                        steps=int(cfg.model_d_steps),
                        samples_per_step=int(cfg.model_d_samples_per_step),
                        lr_schedule="cosine",
                        lr_min_ratio=0.01,
                        eval_every=int(cfg.model_d_steps),
                        log_every=int(cfg.model_d_steps),
                        device=device,
                    )
                    out = train_pbr_model(model_d, mat, coords, values, tspec, seed=seed, measure_grads=False)
                    model_d.eval()
                    with torch.no_grad():
                        pred = model_d(coords.to(device)).clamp(0.0, 1.0)
                    recon = mat.reshape(pred)
                    ev = evaluate_pbr_reconstruction(mat, recon, compute_ssim=True)
                    st = pbr_storage_report(model_d, model_cfg, mat.maps, 512, 512, float(target_bpp))
                    rec = {
                        "metrics": ev,
                        "storage": st,
                        "train_seconds": out.seconds,
                    }
                    m_dir.mkdir(parents=True, exist_ok=True)
                    m_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")

                ev = rec["metrics"]
                st = rec["storage"]
                ov = ev["overall"]
                pm = ev["per_map"]
                alb = pm.get("albedo", {})
                nrm = pm.get("normal", {})
                ssim_vals = [float(v["ssim"]) for v in pm.values() if "ssim" in v and math.isfinite(float(v["ssim"]))]

                # Report real FP32 packaged bytes AND explicit theoretical FP16 marker
                theo_fp32_bytes = int(st["bytes"]["theoretical_fp32"])
                theo_fp16_bytes = theo_fp32_bytes // 2
                rows.append(
                    {
                        "size": 512,
                        "material": mat_name,
                        "seed": seed,
                        "method_family": "exp003_model_d",
                        "method_label": f"EXP-003 Model D ({target_bpp:g} bpp target)",
                        "block_or_stage": f"fp32_b{target_bpp:g}",
                        "bpp_total": float(st["bpp"]["actual_total"]),
                        "bpp_payload": float(st["bpp"]["theoretical_fp32"]),
                        "total_bytes": int(st["bytes"]["actual_total_bytes"]),
                        "channel_weighted_psnr": ov["channel_weighted_psnr"],
                        "macro_map_psnr": ov["macro_map_psnr"],
                        "semantic_weighted_psnr": ov["semantic_weighted_psnr"],
                        "albedo_psnr": alb.get("psnr", float("nan")),
                        "albedo_ssim": alb.get("ssim", float("nan")),
                        "mean_ssim": float(np.mean(ssim_vals)) if ssim_vals else float("nan"),
                        "normal_ang_mean_deg": nrm.get("ang_mean_deg", float("nan")),
                        "normal_ang_p95_deg": nrm.get("ang_p95_deg", float("nan")),
                        "format_plan": "MultiRes FP32 Grid + 2-hidden ReLU MLP",
                    }
                )
                rows.append(
                    {
                        "size": 512,
                        "material": mat_name,
                        "seed": seed,
                        "method_family": "exp003_model_d_fp16",
                        "method_label": f"EXP-003 Model D FP16-equiv ({target_bpp:g})",
                        "block_or_stage": f"fp16_b{target_bpp:g}",
                        "bpp_total": 0.5 * float(st["bpp"]["theoretical_fp32"]),
                        "bpp_payload": 0.5 * float(st["bpp"]["theoretical_fp32"]),
                        "total_bytes": theo_fp16_bytes,
                        "channel_weighted_psnr": ov["channel_weighted_psnr"],
                        "macro_map_psnr": ov["macro_map_psnr"],
                        "semantic_weighted_psnr": ov["semantic_weighted_psnr"],
                        "albedo_psnr": alb.get("psnr", float("nan")),
                        "albedo_ssim": alb.get("ssim", float("nan")),
                        "mean_ssim": float(np.mean(ssim_vals)) if ssim_vals else float("nan"),
                        "normal_ang_mean_deg": nrm.get("ang_mean_deg", float("nan")),
                        "normal_ang_p95_deg": nrm.get("ang_p95_deg", float("nan")),
                        "format_plan": "Theoretical FP16 size of FP32 Model D",
                    }
                )
        print(f"[task5] EXP-003 Model D finished for {mat_name} (512²)", flush=True)

    # 3. Incorporate real FNTC Quality & Performance ASTC results from Task 3
    t3_df = pd.read_csv(root / "task3_staged_trials.csv")
    for _, r in t3_df[t3_df["size"].isin([512, 1024]) & t3_df["stage"].str.startswith("astc")].iterrows():
        stg = str(r["stage"])
        blk = {"astc4x4": "4x4", "astc6x6": "6x6", "astc8x8": "8x8"}[stg]
        preset = str(r["preset"])
        rows.append(
            {
                "size": int(r["size"]),
                "material": str(r["material"]),
                "seed": int(r["seed"]),
                "method_family": f"fntc_{preset}",
                "method_label": f"FNTC {preset.capitalize()} ASTC {blk}",
                "block_or_stage": blk,
                "bpp_total": float(r["bpp_package"]),
                "bpp_payload": float(r["bpp_feature_only"]),
                "total_bytes": int(r["total_package_bytes"]),
                "channel_weighted_psnr": float(r["channel_weighted_psnr"]),
                "macro_map_psnr": float(r["macro_map_psnr"]),
                "semantic_weighted_psnr": float(r["semantic_weighted_psnr"]),
                "albedo_psnr": float(r["albedo_psnr"]),
                "albedo_ssim": float(r["albedo_ssim"]),
                "mean_ssim": float(r["mean_ssim"]),
                "normal_ang_mean_deg": float(r["normal_ang_mean_deg"]),
                "normal_ang_p95_deg": float(r["normal_ang_p95_deg"]),
                "format_plan": f"2x4ch Latent ASTC {blk} + 8->C Hard-Swish Decoder",
            }
        )

    rd_df = pd.DataFrame(rows)
    rd_df.to_csv(rd_trials_csv, index=False)

    agg_cols = [
        "bpp_total",
        "bpp_payload",
        "channel_weighted_psnr",
        "macro_map_psnr",
        "semantic_weighted_psnr",
        "albedo_psnr",
        "albedo_ssim",
        "mean_ssim",
        "normal_ang_mean_deg",
        "normal_ang_p95_deg",
    ]
    sdf = rd_df.groupby(["size", "method_family", "method_label", "block_or_stage"], as_index=False)[agg_cols].agg(
        ["mean", "std"]
    )
    sdf.columns = [f"{a}_{b}" if b else a for a, b in sdf.columns]
    sdf.to_csv(rd_sum_csv, index=False)

    # Explicit Same-Format vs Bitrate-Matched comparison table at 512^2 & 1024^2
    matched_rows: List[Dict[str, Any]] = []
    for sz in (512, 1024):
        sub = sdf[sdf["size"] == sz].copy()
        pairs = [
            ("Same ASTC 4x4 block", "fntc_quality", "4x4", "direct_astc_packed", "4x4"),
            ("Same ASTC 6x6 block", "fntc_quality", "6x6", "direct_astc_packed", "6x6"),
            ("Same ASTC 8x8 block", "fntc_quality", "8x8", "direct_astc_packed", "8x8"),
            ("Matched ~7 bpp (Q6x6 vs Packed8x8)", "fntc_quality", "6x6", "direct_astc_packed", "8x8"),
            ("Matched ~4 bpp (Q8x8 vs Packed10x10)", "fntc_quality", "8x8", "direct_astc_packed", "10x10"),
            ("Matched ~4.4 bpp (Perf6x6 vs Packed10x10)", "fntc_performance", "6x6", "direct_astc_packed", "10x10"),
            ("Matched ~2.5 bpp (Perf8x8 vs Packed12x12)", "fntc_performance", "8x8", "direct_astc_packed", "12x12"),
        ]
        if sz == 512:
            pairs.extend(
                [
                    ("Matched ~8 bpp (Q6x6 vs Model D 8bpp)", "fntc_quality", "6x6", "exp003_model_d", "fp32_b8"),
                    ("Matched ~4 bpp (Q8x8 vs Model D 4bpp)", "fntc_quality", "8x8", "exp003_model_d", "fp32_b4"),
                    ("Matched ~16 bpp (Q4x4 vs Model D 16bpp)", "fntc_quality", "4x4", "exp003_model_d", "fp32_b16"),
                ]
            )
        for desc, f_a, b_a, f_b, b_b in pairs:
            ra = sub[(sub["method_family"] == f_a) & (sub["block_or_stage"] == b_a)]
            rb = sub[(sub["method_family"] == f_b) & (sub["block_or_stage"] == b_b)]
            if len(ra) and len(rb):
                a = ra.iloc[0]
                b = rb.iloc[0]
                matched_rows.append(
                    {
                        "size": sz,
                        "comparison": desc,
                        "method_a": a["method_label"],
                        "bpp_a": float(a["bpp_total_mean"]),
                        "psnr_a": float(a["channel_weighted_psnr_mean"]),
                        "normal_deg_a": float(a["normal_ang_mean_deg_mean"]),
                        "method_b": b["method_label"],
                        "bpp_b": float(b["bpp_total_mean"]),
                        "psnr_b": float(b["channel_weighted_psnr_mean"]),
                        "normal_deg_b": float(b["normal_ang_mean_deg_mean"]),
                        "delta_psnr_a_minus_b": float(a["channel_weighted_psnr_mean"] - b["channel_weighted_psnr_mean"]),
                        "delta_bpp_a_minus_b": float(a["bpp_total_mean"] - b["bpp_total_mean"]),
                    }
                )
    pd.DataFrame(matched_rows).to_csv(matched_csv, index=False)
    return rd_df, sdf


# --------------------------------------------------------------------------------------
# Phase 7: Task 6 Interactive FNTC Explainer Real Data Export
# --------------------------------------------------------------------------------------

def _png_b64(arr_u8: np.ndarray, mode: str = "RGB") -> str:
    buf = io.BytesIO()
    Image.fromarray(arr_u8, mode=mode).save(buf, format="PNG", compress_level=6)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _arr01_to_png_b64(arr: np.ndarray) -> str:
    arr8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    if arr8.ndim == 2:
        arr8 = np.repeat(arr8[..., None], 3, axis=-1)
    elif arr8.shape[2] == 1:
        arr8 = np.repeat(arr8, 3, axis=-1)
    return _png_b64(arr8, mode="RGB")


def run_phase_task6(cfg: FNTCConfig, root: Path, *, skip_existing: bool = True) -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    explainer_dir = repo_root / "docs" / "explainer"
    explainer_dir.mkdir(parents=True, exist_ok=True)
    out_json = explainer_dir / "fntc_data.json"
    assets_dir = explainer_dir / "fntc_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    pbr_root = Path(cfg.pbr_root)
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sz = int(cfg.explainer_size)

    # Export real visual strips + checkpoint weights/grids at preview 128^2/256^2 resolution
    # AND real staged 512^2 metrics/images for interactive page
    materials_payload: Dict[str, Any] = {}
    for mat_name in cfg.explainer_materials:
        mat = load_pbr_material(mat_name, size=sz, pbr_root=pbr_root, seed=cfg.data_seed)
        # Export GT thumbnails (256x256 PNGs inside fntc_assets/)
        gt_maps: Dict[str, str] = {}
        for m in mat.maps:
            sl = mat.tensor[..., m.start_ch : m.end_ch]
            if sl.shape[2] == 1:
                sl = np.repeat(sl, 3, axis=-1)
            im = Image.fromarray(np.clip(np.rint(sl * 255.0), 0, 255).astype(np.uint8), mode="RGB").resize((256, 256), Image.BILINEAR)
            rel_p = f"fntc_assets/{mat_name}__gt__{m.name}.png"
            im.save(explainer_dir / rel_p)
            gt_maps[m.name] = rel_p

        presets_payload: Dict[str, Any] = {}
        for preset in cfg.presets:
            ckpt_rdir = root / "task6_ckpt_models" / f"{mat_name}__sz{sz}__{preset}"
            model_final, payload, ckpts = _train_or_load_fntc(
                cfg,
                mat,
                preset,
                seed=0,
                run_dir=ckpt_rdir,
                checkpoint_steps=cfg.explainer_checkpoints,
                skip_existing=skip_existing,
            )

            # Evaluate checkpoints (0, 350, 1400, 3500)
            ckpt_entries: Dict[str, Any] = {}
            for step_id in cfg.explainer_checkpoints:
                sd = ckpts.get(int(step_id))
                m_step = FNTCModel(sz, sz, mat.num_channels, preset=preset, activation="hard_swish", use_grid_sample=False)  # type: ignore[arg-type]
                if sd is not None:
                    m_step.load_state_dict({k: torch.from_numpy(v) for k, v in sd.items()}, strict=True)
                else:
                    m_step.load_state_dict(model_final.state_dict(), strict=True)

                sdir = root / "tmp_eval" / f"t6_{mat_name}_{preset}_s{step_id}"
                stages_to_eval = cfg.stages if int(step_id) == int(cfg.explainer_checkpoints[-1]) else ("fp32", "rgba8", "astc6x6")
                st_rows, st_recons = evaluate_fntc_stages(
                    m_step, mat, sdir, stages=stages_to_eval, astc_codec=codec, astc_quality=cfg.astc_quality, compute_ssim=True, device=device
                )
                stages_dict: Dict[str, Any] = {}
                for r in st_rows:
                    stg = r["stage"]
                    recon_arr = st_recons[stg]
                    # Save preview PNGs for Albedo & Normal & Roughness
                    map_urls: Dict[str, str] = {}
                    for mp in mat.maps:
                        sl = np.clip(recon_arr[..., mp.start_ch : mp.end_ch], 0.0, 1.0)
                        if sl.shape[2] == 1:
                            sl = np.repeat(sl, 3, axis=-1)
                        im = Image.fromarray(np.clip(np.rint(sl * 255.0), 0, 255).astype(np.uint8), mode="RGB").resize((256, 256), Image.BILINEAR)
                        rp = f"fntc_assets/{mat_name}__{preset}__s{step_id}__{stg}__{mp.name}.png"
                        im.save(explainer_dir / rp)
                        map_urls[mp.name] = rp

                    # Also store downsampled 64x64 latent grids + exact decoder weights for live interactive UV sampling in JS!
                    _, [g0_rec, g1_rec], _ = load_fntc_stage_and_reconstruct(sdir / stg, astc_codec=codec, device="cpu")
                    # Save real full-res Grid 0 & Grid 1 RGBA preview images
                    g0_u8 = feature_to_uint8_np(g0_rec, m_step.quant_spec)
                    g1_u8 = feature_to_uint8_np(g1_rec, m_step.quant_spec)
                    for gname, gu8 in (("grid0", g0_u8), ("grid1", g1_u8)):
                        Image.fromarray(gu8[..., :3], mode="RGB").resize((256, 256), Image.NEAREST).save(
                            explainer_dir / f"fntc_assets/{mat_name}__{preset}__s{step_id}__{stg}__{gname}_rgb.png"
                        )
                        Image.fromarray(gu8[..., 3], mode="L").resize((256, 256), Image.NEAREST).save(
                            explainer_dir / f"fntc_assets/{mat_name}__{preset}__s{step_id}__{stg}__{gname}_a.png"
                        )

                    # Store exact 128x128 crop/patch or 64x64 float grids as base64 f32 for live UV math in browser
                    # (Wait: store exact 128x128 top-left or downsampled? Better: 128x128 center patch of full 512^2 grids + exact decoder!)
                    # Even better: downsample? No! Store exact 128x128 top-left sub-tile of full 512^2 grid0 + 64x64 of grid1 (or 64x64 for 100% EXACT integer bilinear!)
                    stages_dict[stg] = {
                        "metrics": {k: v for k, v in r.items() if k not in ("stage_dir", "per_map_json")},
                        "per_map": json.loads(r["per_map_json"]),
                        "map_urls": map_urls,
                        "grid_preview_urls": {
                            "grid0_rgb": f"fntc_assets/{mat_name}__{preset}__s{step_id}__{stg}__grid0_rgb.png",
                            "grid0_a": f"fntc_assets/{mat_name}__{preset}__s{step_id}__{stg}__grid0_a.png",
                            "grid1_rgb": f"fntc_assets/{mat_name}__{preset}__s{step_id}__{stg}__grid1_rgb.png",
                            "grid1_a": f"fntc_assets/{mat_name}__{preset}__s{step_id}__{stg}__grid1_a.png",
                        },
                        "g0_patch65_f32_b64": base64.b64encode(g0_rec[:65, :65, :].astype(np.float32).tobytes()).decode("ascii"),
                        "g1_patch_f32_b64": base64.b64encode(
                            (g1_rec[:65, :65, :] if preset == "quality" else g1_rec[:33, :33, :]).astype(np.float32).tobytes()
                        ).decode("ascii"),
                    }
                shutil.rmtree(sdir, ignore_errors=True)

                # Store exact decoder weights + single-point backprop trace at UV=(0.0625, 0.0625)
                W = m_step.decoder.linear.weight.detach().cpu().numpy().astype(np.float32)
                b = m_step.decoder.linear.bias.detach().cpu().numpy().astype(np.float32)
                tr = trace_fntc_sample(m_step, mat, 0.0625, 0.0625)
                ckpt_entries[str(step_id)] = {
                    "step": int(step_id),
                    "decoder_W": W.tolist(),
                    "decoder_b": b.tolist(),
                    "stages": stages_dict,
                    "sample_trace": tr,
                }

            presets_payload[preset] = {
                "grid0_shape": list(model_final.grid_shapes[0]),
                "grid1_shape": list(model_final.grid_shapes[1]),
                "checkpoints": ckpt_entries,
            }

        # Include Direct ASTC 6x6 baseline preview & metrics + GT 65x65 patch
        res_astc6 = run_astc_material_baseline(mat, block="6x6", layout="packed", quality=cfg.astc_quality)
        d6_urls: Dict[str, str] = {}
        for mp in mat.maps:
            sl = np.clip(res_astc6["recon"][..., mp.start_ch : mp.end_ch], 0.0, 1.0)
            if sl.shape[2] == 1:
                sl = np.repeat(sl, 3, axis=-1)
            im = Image.fromarray(np.clip(np.rint(sl * 255.0), 0, 255).astype(np.uint8), mode="RGB").resize((256, 256), Image.BILINEAR)
            rp = f"fntc_assets/{mat_name}__direct_astc6x6__{mp.name}.png"
            im.save(explainer_dir / rp)
            d6_urls[mp.name] = rp

        # Also include Mip 0..4 visual comparison assets (GT vs Method A vs Method B) for Quality ASTC 6x6 final ckpt
        m_q_final, _ = _load_run_checkpoint(root / "task6_ckpt_models" / f"{mat_name}__sz{sz}__quality", use_grid_sample=False)
        mip_suite = run_filtering_and_mipmap_suite(
            m_q_final, mat, tag=f"{mat_name}_explainer_mip", stage="astc6x6", max_mip=4, astc_codec=codec, apply_clamp_before_filter=True
        )
        mip_assets: Dict[str, Any] = {}
        for lv in range(5):
            gt_m = mip_suite["gt_mips"][lv].tensor
            a_m = mip_suite["decoded_mips_phys"][lv].tensor
            mh, mw, mc = gt_m.shape
            from .fntc_filtering import bilinear_sample_tensor_linear, _decode_latent_np
            from .models.fntc import make_texel_center_uvs
            uv_m = make_texel_center_uvs(mh, mw)
            g0_m, g1_m = mip_suite["feat_mips"][lv]
            b_m = _decode_latent_np(
                m_q_final,
                np.concatenate([bilinear_sample_tensor_linear(g0_m, uv_m), bilinear_sample_tensor_linear(g1_m, uv_m)], axis=-1),
                clamp_01=True,
            ).reshape(mh, mw, mc)
            lv_urls = {}
            for tag_v, arr_v in (("gt", gt_m), ("method_a", a_m), ("method_b", b_m)):
                alb_m = next(mp for mp in mat.maps if mp.name == "albedo")
                sl = np.clip(arr_v[..., alb_m.start_ch : alb_m.end_ch], 0.0, 1.0)
                im = Image.fromarray(np.clip(np.rint(sl * 255.0), 0, 255).astype(np.uint8), mode="RGB").resize((192, 192), Image.NEAREST)
                rp = f"fntc_assets/{mat_name}__mip{lv}__{tag_v}__albedo.png"
                im.save(explainer_dir / rp)
                lv_urls[tag_v] = rp
            mip_row = [x for x in mip_suite["rows"] if x["filter_mode"] == f"mip_{lv}"][0]
            mip_assets[str(lv)] = {"size": mh, "urls": lv_urls, "metrics": mip_row}

        gt_patch65 = base64.b64encode(mat.tensor[:65, :65, :].astype(np.float32).tobytes()).decode("ascii")
        materials_payload[mat_name] = {
            "name": mat.name,
            "category": mat.category,
            "size": sz,
            "channels": mat.num_channels,
            "channel_names": mat.channel_names,
            "maps": [{"name": m.name, "start_ch": m.start_ch, "num_ch": m.num_ch} for m in mat.maps],
            "gt_urls": gt_maps,
            "gt_patch65_f32_b64": gt_patch65,
            "direct_astc6x6": {
                "bpp_total": res_astc6["bpp_total"],
                "overall": res_astc6["metrics"]["overall"],
                "per_map": res_astc6["metrics"]["per_map"],
                "map_urls": d6_urls,
            },
            "mip_assets_quality_astc6x6": mip_assets,
            "presets": presets_payload,
        }

    # Include summarized Task 2, Task 3, Task 4, Task 5 tables for linked charts in Task 6 interactive page
    def _sanitize_json(obj: Any) -> Any:
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_json(v) for v in obj]
        return obj

    def _safe_records(csv_name: str) -> List[Dict[str, Any]]:
        p = root / csv_name
        if not p.exists():
            return []
        return json.loads(pd.read_csv(p).to_json(orient="records"))

    doc = {
        "schema": "ntc_lab_fntc_explainer_v1",
        "patch_uv_note": "g0_patch64 covers texels [0..63, 0..63] of the real 512x512 grid (UV in [0, 64/512)); g1_patch covers [0..63] (Quality) or [0..31] (Performance).",
        "materials": materials_payload,
        "task2_summary": _safe_records("task2_ablation_summary.csv"),
        "task3_summary": _safe_records("task3_staged_summary.csv"),
        "task4_filtering": _safe_records("task4_filtering_mipmap.csv"),
        "task5_rd_summary": _safe_records("task5_rd_summary.csv"),
        "task5_matched": _safe_records("task5_same_format_vs_matched_rate.csv"),
    }
    out_json.write_text(json.dumps(_sanitize_json(doc), ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[task6] exported real interactive FNTC explainer data -> {out_json}", flush=True)
    return out_json


# --------------------------------------------------------------------------------------
# Orchestrator & Publish
# --------------------------------------------------------------------------------------

def make_figures(cfg: FNTCConfig, root: Path) -> List[Path]:
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    figs: List[Path] = []
    pbr_root = Path(cfg.pbr_root)

    # Fig 1: Dataset overview
    mats = [load_pbr_material(n, size=512, pbr_root=pbr_root, seed=cfg.data_seed) for n in cfg.all_materials()]
    figs.append(plots4.plot_dataset_overview(mats, fig_dir / "fig01_fntc_dataset_overview.png"))

    # Fig 2: Task 1 Discrepancy + Scaling
    disc_p = root / "task1_discrepancy.csv"
    t1_p = root / "task1_scaling_trials.csv"
    if disc_p.exists() and t1_p.exists():
        figs.append(
            plots4.plot_task1_discrepancy_and_scaling(
                pd.read_csv(disc_p),
                pd.read_csv(t1_p),
                fig_dir / "fig02_task1_discrepancy_and_scaling.png",
            )
        )

    # Fig 3: Task 2 Decoder Ablation
    t2_p = root / "task2_ablation_trials.csv"
    if t2_p.exists():
        figs.append(plots4.plot_task2_decoder_ablation(pd.read_csv(t2_p), fig_dir / "fig03_task2_decoder_ablation.png"))

    # Fig 4: Task 3 Staged Compression
    t3_p = root / "task3_staged_trials.csv"
    qat_p = root / "task3_qat_ablation.csv"
    if t3_p.exists():
        figs.append(
            plots4.plot_task3_staged_compression(
                pd.read_csv(t3_p),
                pd.read_csv(qat_p) if qat_p.exists() else None,
                fig_dir / "fig04_task3_staged_compression.png",
            )
        )

    # Fig 5: Visual Heatmaps for stone_paving070 & composite_rusty_metal (512^2 Quality)
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for mat_name in ("stone_paving070", "composite_rusty_metal"):
        rdir = _run_dir_task1(root, mat_name, 512, "quality", 0)
        if (rdir / "model.pt").exists():
            mat = load_pbr_material(mat_name, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
            model, _ = _load_run_checkpoint(rdir)
            sdir = root / "tmp_eval" / f"fig5_{mat_name}"
            _, recons = evaluate_fntc_stages(model, mat, sdir, stages=cfg.stages, astc_codec=codec, astc_quality=cfg.astc_quality, compute_ssim=False, device=device)
            shutil.rmtree(sdir, ignore_errors=True)
            res_d6 = run_astc_material_baseline(mat, block="6x6", layout="packed", quality=cfg.astc_quality)
            g0_u8 = feature_to_uint8_np(model.grids[0].detach().cpu().numpy(), model.quant_spec)
            g1_u8 = feature_to_uint8_np(model.grids[1].detach().cpu().numpy(), model.quant_spec)
            figs.append(
                plots4.plot_task3_visual_heatmaps(
                    mat,
                    recons,
                    res_d6["recon"],
                    g0_u8,
                    g1_u8,
                    fig_dir / f"fig05_task3_visual_heatmaps_{mat_name}.png",
                )
            )

    # Fig 6: Task 4 Filtering & Mipmap
    t4_p = root / "task4_filtering_mipmap.csv"
    if t4_p.exists():
        figs.append(plots4.plot_task4_filtering_and_mipmap(pd.read_csv(t4_p), fig_dir / "fig06_task4_filtering_and_mipmap.png"))

    # Fig 7: Task 5 Rate-Distortion
    t5_p = root / "task5_rd_trials.csv"
    if t5_p.exists():
        figs.append(plots4.plot_task5_rate_distortion(pd.read_csv(t5_p), fig_dir / "fig07_task5_rate_distortion.png"))

    return figs


def run_pipeline(
    cfg: FNTCConfig,
    phases: Sequence[str] = PHASES,
    *,
    skip_existing: bool = True,
    make_figs: bool = True,
) -> Dict[str, Any]:
    root = _root(cfg)
    (root / "env.json").write_text(json.dumps(runner.env_info(), indent=2, ensure_ascii=False), encoding="utf-8")
    with open(root / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(asdict(cfg), fh, sort_keys=False, allow_unicode=True)

    phase_set = set(phases)
    if "dataset" in phase_set:
        run_phase_dataset(cfg, root, skip_existing=skip_existing)
    if "discrepancy" in phase_set:
        run_phase_discrepancy(cfg, root, skip_existing=skip_existing)
    if "task1" in phase_set or "task3" in phase_set:
        run_phase_task1_and_task3(cfg, root, run_task3=("task3" in phase_set), skip_existing=skip_existing)
    if "task2" in phase_set:
        run_phase_task2(cfg, root, skip_existing=skip_existing)
    if "task4" in phase_set:
        run_phase_task4(cfg, root, skip_existing=skip_existing)
    if "task5" in phase_set:
        run_phase_task5(cfg, root, skip_existing=skip_existing)
    if "task6" in phase_set:
        run_phase_task6(cfg, root, skip_existing=skip_existing)

    figs = make_figures(cfg, root) if make_figs else []
    return {"root": str(root), "figures": [str(f) for f in figs]}


def publish(cfg: FNTCConfig, dest: str | Path) -> List[Path]:
    root = _root(cfg)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    copied: List[Path] = []
    for fname in (
        "env.json",
        "config.yaml",
        "fntc_dataset_manifest.csv",
        "task1_discrepancy.csv",
        "task1_scaling_trials.csv",
        "task2_ablation_trials.csv",
        "task2_ablation_summary.csv",
        "task3_staged_trials.csv",
        "task3_staged_summary.csv",
        "task3_qat_ablation.csv",
        "task3_astc_colormode_diag.csv",
        "task4_env_probe.json",
        "task4_filtering_mipmap.csv",
        "rtxntc_status.json",
        "task5_rd_trials.csv",
        "task5_rd_summary.csv",
        "task5_same_format_vs_matched_rate.csv",
    ):
        src = root / fname
        if src.exists():
            dst = dest / fname
            shutil.copy2(src, dst)
            copied.append(dst)
    fig_src = root / "figures"
    if fig_src.exists():
        fig_dst = dest / "figures"
        fig_dst.mkdir(parents=True, exist_ok=True)
        for p in sorted(fig_src.glob("*.png")):
            dst = fig_dst / p.name
            shutil.copy2(p, dst)
            copied.append(dst)
    # Also publish one complete representative staged asset bundle (rgba8 + astc4x4/6x6/8x8 + decoder .npz)
    rep_src = root / "staged_assets" / "stone_paving070__sz512__quality__s0"
    if rep_src.exists():
        rep_dst = dest / "staged_assets" / "stone_paving070__sz512__quality__s0"
        for stg_dir in rep_src.iterdir():
            if stg_dir.is_dir():
                out_sd = rep_dst / stg_dir.name
                out_sd.mkdir(parents=True, exist_ok=True)
                for f in stg_dir.iterdir():
                    if f.is_file() and f.suffix in (".astc", ".png", ".npz", ".json"):
                        shutil.copy2(f, out_sd / f.name)
                        copied.append(out_sd / f.name)
    return copied
