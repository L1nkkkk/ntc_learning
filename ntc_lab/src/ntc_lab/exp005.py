"""EXP-005: Decoder-Aware ASTC Compression for Lightweight Neural Textures."""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

from .codecs.astc_aware import (
    apply_latent_basis_transform,
    compute_global_channel_weights,
    compute_local_block_metrics,
    decode_grids_with_decoder,
    encode_rgba_astc_custom,
    evaluate_local_distortion_metrics,
    export_and_eval_custom_grids,
    fine_tune_decoder_post_astc,
    select_astc_block_candidates,
    solve_affine_decoder_lstsq,
    train_fntc_astc_in_loop,
    train_fntc_regularized,
)
from .codecs.astc_codec import OfficialASTCCodec
from .codecs.astc_inspector import analyze_rgba_astc_compressibility
from .data.pbr import DEFAULT_PBR_ROOT, MaterialSet, load_pbr_material
from .fntc_jacobian import (
    analyze_astc_error_propagation,
    analyze_decoder_sensitivity,
    controlled_perturbation_experiment,
)
from .fntc_train import FNTCTrainSpec, train_fntc_model
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCModel,
    feature_to_uint8_np,
    uint8_to_feature_np,
)
from .pbr_metrics import evaluate_pbr_reconstruction

PHASES = (
    "phase1_diag",
    "phase1_baselines",
    "phase2_mech",
    "phase3_full",
    "phase_filtering",
    "phase_explainer",
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class EXP005Config:
    name: str = "exp005_decoder_aware_astc"
    description: str = ""
    pbr_root: str = str(DEFAULT_PBR_ROOT)
    exp004_root: str = str(_REPO_ROOT / "runs" / "exp004_fntc")
    output_dir: str = str(_REPO_ROOT / "runs")
    data_seed: int = 0
    phase1_materials: List[str] = field(
        default_factory=lambda: ["stone_paving070", "composite_rusty_metal", "ground_068"]
    )
    all_materials: List[str] = field(
        default_factory=lambda: [
            "ground_068", "stone_paving070", "brick_092",
            "fabric_084", "composite_rusty_metal", "metal_plates013",
        ]
    )
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    astc_quality: str = "medium"
    main_configs: List[Dict[str, Any]] = field(default_factory=list)
    ext_configs: List[Dict[str, Any]] = field(default_factory=list)
    train_by_size: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    direct_astc_blocks: List[str] = field(default_factory=lambda: ["4x4", "6x6", "8x8", "10x10", "12x12"])

    @classmethod
    def load(cls, path: str | Path) -> "EXP005Config":
        p = Path(path).resolve()
        with open(p, "r", encoding="utf-8") as fh:
            d = dict(yaml.safe_load(fh))
        raw_pbr = Path(d.get("pbr_root", "../datasets/pbr_exp003"))
        if not raw_pbr.is_absolute():
            cand = (p.parent.parent / raw_pbr).resolve()
            if not cand.exists() and DEFAULT_PBR_ROOT.exists():
                cand = DEFAULT_PBR_ROOT
            d["pbr_root"] = str(cand)
        for key in ("exp004_root", "output_dir"):
            if key in d and not Path(d[key]).is_absolute():
                d[key] = str((_REPO_ROOT / d[key]).resolve())
        if "train_by_size" in d:
            d["train_by_size"] = {int(k): dict(v) for k, v in d["train_by_size"].items()}
        return cls(**d)

    def train_spec_for_size(self, size: int, **overrides: Any) -> FNTCTrainSpec:
        raw = dict(self.train_by_size[int(size)])
        raw.update(overrides)
        return FNTCTrainSpec(**raw)


def _root(cfg: EXP005Config) -> Path:
    r = Path(cfg.output_dir) / cfg.name
    r.mkdir(parents=True, exist_ok=True)
    return r


def _load_fntc_checkpoint(ckpt_dir: Path) -> Tuple[FNTCModel, Dict[str, Any]]:
    payload = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=False)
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
        use_grid_sample=False,
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, payload


def _save_fntc_checkpoint(model: FNTCModel, out: Any, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": model.metadata_dict(),
            "train_seconds": float(getattr(out, "seconds", 0.0)),
            "ms_per_step": float(getattr(out, "ms_per_step", 0.0)),
            "diagnostics": getattr(out, "diagnostics", {}),
        },
        run_dir / "model.pt",
    )


def _get_or_train_base_fntc(
    cfg: EXP005Config,
    mat: MaterialSet,
    preset: str,
    seed: int,
    *,
    activation: str = "hard_swish",
) -> Tuple[FNTCModel, Path]:
    """Reuse EXP-004 checkpoints whenever available, else train & cache under exp005/base_models."""
    exp4 = Path(cfg.exp004_root)
    if activation == "hard_swish":
        cand4 = exp4 / "task1_models" / f"{mat.name}__sz{mat.height}__{preset}__s{seed}"
    else:
        cand4 = exp4 / "task2_models" / f"{mat.name}__sz{mat.height}__{preset}__{activation}__s{seed}"
    if (cand4 / "model.pt").exists():
        m, _ = _load_fntc_checkpoint(cand4)
        return m, cand4

    cand5 = _root(cfg) / "base_models" / f"{mat.name}__sz{mat.height}__{preset}__{activation}__s{seed}"
    if (cand5 / "model.pt").exists():
        m, _ = _load_fntc_checkpoint(cand5)
        return m, cand5

    device = "cuda" if torch.cuda.is_available() else "cpu"
    spec = cfg.train_spec_for_size(mat.height, device=device)
    model = FNTCModel(
        height=mat.height,
        width=mat.width,
        out_channels=mat.num_channels,
        preset=preset,
        activation=activation,
        use_grid_sample=True,
        seed=seed,
    )
    out = train_fntc_model(model, mat, spec, seed=seed)
    _save_fntc_checkpoint(model, out, cand5)
    return model.cpu().eval(), cand5


def _encode_decode_grid_astc(
    grid_float: np.ndarray,
    tmp_path: Path,
    *,
    block: str = "6x6",
    quality: str = "medium",
    cw: Optional[Sequence[float]] = None,
    decode_unorm8: bool = False,
    extra_args: Sequence[str] = (),
    astc_codec: Optional[OfficialASTCCodec] = None,
) -> Tuple[np.ndarray, np.ndarray, bytes]:
    qspec = DEFAULT_QUANT_SPEC
    u8 = feature_to_uint8_np(grid_float, qspec)
    exe = astc_codec.executable if astc_codec is not None else None
    encode_rgba_astc_custom(
        u8, tmp_path, block=block, quality=quality, channel_weights=cw,
        decode_unorm8=decode_unorm8, extra_args=extra_args, astcenc_path=exe,
    )
    raw = tmp_path.read_bytes()
    dec_codec = OfficialASTCCodec(block=block, quality=quality, astcenc_path=exe)
    u_dec = dec_codec.decode_bytes_to_rgba(raw, color_profile="linear")
    g_dec = uint8_to_feature_np(u_dec, qspec, dequant_mode="official")
    return g_dec, u8.astype(np.float32) / 255.0, raw


# --------------------------------------------------------------------------------------
# Phase 1A: Task 2 (ASTC Compressibility) & Task 3 (Decoder Jacobian & Error Propagation)
# --------------------------------------------------------------------------------------

def run_phase1_diag(cfg: EXP005Config, root: Path, *, skip_existing: bool = True) -> Dict[str, Any]:
    t2_csv = root / "task2_astc_compressibility.csv"
    t2_json = root / "task2_astc_detail.json"
    t3_sens_csv = root / "task3_jacobian_sensitivity.csv"
    t3_prop_csv = root / "task3_error_propagation.csv"
    t3_ctrl_csv = root / "task3_controlled_perturbation.csv"
    t3_json = root / "task3_jacobian_detail.json"

    if skip_existing and all(p.exists() for p in (t2_csv, t3_sens_csv, t3_prop_csv, t3_ctrl_csv)):
        return {
            "task2_csv": str(t2_csv),
            "task3_sens_csv": str(t3_sens_csv),
            "task3_prop_csv": str(t3_prop_csv),
            "task3_ctrl_csv": str(t3_ctrl_csv),
        }

    pbr_root = Path(cfg.pbr_root)
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    diag_astc_dir = root / "_diag_astc"
    diag_astc_dir.mkdir(parents=True, exist_ok=True)

    t2_rows: List[Dict[str, Any]] = []
    t2_details: Dict[str, Any] = {}

    t3_sens_rows: List[Dict[str, Any]] = []
    t3_prop_rows: List[Dict[str, Any]] = []
    t3_ctrl_rows: List[Dict[str, Any]] = []
    t3_details: Dict[str, Any] = {}

    for mat_name in cfg.phase1_materials:
        mat = load_pbr_material(mat_name, size=512, pbr_root=pbr_root, seed=cfg.data_seed)

        # ---- Task 2A: Ground-Truth PBR maps (Albedo RGB+1, Normal RGB+1, Packed Scalar RGB+0) ----
        gt_maps_to_probe: List[Tuple[str, np.ndarray]] = []
        albedo_ms = [m for m in mat.maps if m.name == "albedo"][0]
        normal_ms = [m for m in mat.maps if m.name == "normal"][0]
        scalars = [m for m in mat.maps if m.name not in ("albedo", "normal")][:4]
        alb_rgba = np.ones((mat.height, mat.width, 4), dtype=np.float32)
        alb_rgba[..., :3] = mat.tensor[..., albedo_ms.start_ch : albedo_ms.end_ch]
        nml_rgba = np.ones((mat.height, mat.width, 4), dtype=np.float32)
        nml_rgba[..., :3] = mat.tensor[..., normal_ms.start_ch : normal_ms.end_ch]
        scl_rgba = np.ones((mat.height, mat.width, 4), dtype=np.float32)
        for k, sm in enumerate(scalars):
            scl_rgba[..., k : k + 1] = mat.tensor[..., sm.start_ch : sm.end_ch]
        gt_maps_to_probe.extend([
            ("gt_albedo", alb_rgba),
            ("gt_normal", nml_rgba),
            ("gt_scalars_packed", scl_rgba),
        ])

        for blk in ("6x6", "8x8"):
            c_blk = OfficialASTCCodec(block=blk, quality=cfg.astc_quality, astcenc_path=codec.executable)
            for tag, arr01 in gt_maps_to_probe:
                u8 = np.clip(np.rint(arr01 * 255.0), 0, 255).astype(np.uint8)
                p = diag_astc_dir / f"{mat_name}__{tag}__{blk}.astc"
                prof = "srgb" if tag == "gt_albedo" else "linear"
                raw = c_blk.encode_rgba_to_bytes(u8, color_profile=prof)
                p.write_bytes(raw)
                dec_u8 = c_blk.decode_bytes_to_rgba(raw, color_profile=prof)
                dec01 = dec_u8.astype(np.float32) / 255.0
                rep = analyze_rgba_astc_compressibility(arr01, dec01, raw, label=f"{mat_name}:{tag}:{blk}")
                agg = rep["aggregate_stats"]
                ms = rep["astc_mode_summary"]
                t2_rows.append({
                    "material": mat_name,
                    "source": tag,
                    "preset": "gt_pbr",
                    "grid": tag,
                    "block": blk,
                    **agg,
                    "dual_plane_frac": ms["dual_plane_frac"],
                    "void_extent_frac": ms["void_extent_frac"],
                    "part_1_frac": ms["partition_fracs"].get("1", 0.0),
                    "part_2_frac": ms["partition_fracs"].get("2", 0.0),
                    "part_3_frac": ms["partition_fracs"].get("3", 0.0),
                    "part_4_frac": ms["partition_fracs"].get("4", 0.0),
                    "corr_line1_spearman": rep["predictor_correlations"]["line1_residual"]["spearman_rho"],
                    "corr_part2_spearman": rep["predictor_correlations"]["part2_residual"]["spearman_rho"],
                    "corr_wgrid_spearman": rep["predictor_correlations"]["wgrid_decim_residual"]["spearman_rho"],
                    "corr_tv_spearman": rep["predictor_correlations"]["spatial_tv"]["spearman_rho"],
                    "corr_effrank_spearman": rep["predictor_correlations"]["effective_rank"]["spearman_rho"],
                })
                t2_details[f"{mat_name}__{tag}__{blk}"] = {
                    k: v for k, v in rep.items() if k != "sample_block_rows"
                }

        # ---- Task 2B & Task 3: Quality vs Performance Hard-Swish + Decoder Variants ----
        for preset in ("quality", "performance"):
            m_hs, _ = _get_or_train_base_fntc(cfg, mat, preset, 0, activation="hard_swish")
            g0 = m_hs.grids[0].detach().numpy()
            g1 = m_hs.grids[1].detach().numpy()
            # Map latent feature [-255/512, 0.5] to [0, 1] for identical scale comparison with GT PBR!
            g0_01 = uint8_to_feature_np(feature_to_uint8_np(g0), DEFAULT_QUANT_SPEC) + 255.0 / 512.0
            g1_01 = uint8_to_feature_np(feature_to_uint8_np(g1), DEFAULT_QUANT_SPEC) + 255.0 / 512.0

            for blk in ("6x6", "8x8"):
                for gname, gf, gf_01 in (("grid0", g0, g0_01), ("grid1", g1, g1_01)):
                    p = diag_astc_dir / f"{mat_name}__{preset}__{gname}__{blk}.astc"
                    g_dec, _, raw = _encode_decode_grid_astc(gf, p, block=blk, quality=cfg.astc_quality, astc_codec=codec)
                    g_dec01 = g_dec + 255.0 / 512.0
                    rep = analyze_rgba_astc_compressibility(
                        gf_01, g_dec01, raw, label=f"{mat_name}:{preset}:{gname}:{blk}"
                    )
                    agg = rep["aggregate_stats"]
                    ms = rep["astc_mode_summary"]
                    t2_rows.append({
                        "material": mat_name,
                        "source": f"fntc_{preset}_{gname}",
                        "preset": preset,
                        "grid": gname,
                        "block": blk,
                        **agg,
                        "dual_plane_frac": ms["dual_plane_frac"],
                        "void_extent_frac": ms["void_extent_frac"],
                        "part_1_frac": ms["partition_fracs"].get("1", 0.0),
                        "part_2_frac": ms["partition_fracs"].get("2", 0.0),
                        "part_3_frac": ms["partition_fracs"].get("3", 0.0),
                        "part_4_frac": ms["partition_fracs"].get("4", 0.0),
                        "corr_line1_spearman": rep["predictor_correlations"]["line1_residual"]["spearman_rho"],
                        "corr_part2_spearman": rep["predictor_correlations"]["part2_residual"]["spearman_rho"],
                        "corr_wgrid_spearman": rep["predictor_correlations"]["wgrid_decim_residual"]["spearman_rho"],
                        "corr_tv_spearman": rep["predictor_correlations"]["spatial_tv"]["spearman_rho"],
                        "corr_effrank_spearman": rep["predictor_correlations"]["effective_rank"]["spearman_rho"],
                    })
                    t2_details[f"{mat_name}__{preset}__{gname}__{blk}"] = {
                        k: v for k, v in rep.items() if k != "sample_block_rows"
                    }

            # ---- Task 3 across Decoder Variants: affine, leaky_relu, hard_swish, exp003_mlp ----
            for act in ("affine", "leaky_relu", "hard_swish", "exp003_mlp"):
                model, _ = _get_or_train_base_fntc(cfg, mat, preset, 0, activation=act)
                mg0 = model.grids[0].detach().numpy()
                mg1 = model.grids[1].detach().numpy()

                for pmode in ("none", "clamp_01", "deployed"):
                    sens = analyze_decoder_sensitivity(
                        model.decoder, mg0, mg1, height=mat.height, width=mat.width,
                        mat=mat, postprocess_mode=pmode, sample_stride=2, device=device,
                    )
                    t3_sens_rows.append({
                        "material": mat_name,
                        "preset": preset,
                        "activation": act,
                        "postprocess_mode": pmode,
                        "frob_mean": sens["frobenius_norm"]["mean"],
                        "frob_p95": sens["frobenius_norm"]["p95"],
                        "frob_cv": sens["frobenius_norm"]["cv"],
                        "spec_mean": sens["spectral_norm"]["mean"],
                        "cond_median": sens["median_condition_number"],
                        "grid0_sens_share": sens["grid0_vs_grid1_share"][0],
                        "grid1_sens_share": sens["grid0_vs_grid1_share"][1],
                        "sv1": sens["mean_singular_values"][0],
                        "sv2": sens["mean_singular_values"][1],
                        "sv4": sens["mean_singular_values"][3],
                        "sv8": sens["mean_singular_values"][-1],
                        "ch_sens_max_min_ratio": float(
                            max(sens["input_channel_sensitivity_diag"])
                            / max(min(sens["input_channel_sensitivity_diag"]), 1e-12)
                        ),
                    })
                    if pmode == "clamp_01":
                        t3_details[f"sens__{mat_name}__{preset}__{act}"] = sens

                for blk in ("6x6", "8x8"):
                    g0_c, _, _ = _encode_decode_grid_astc(
                        mg0, diag_astc_dir / f"{mat_name}_{preset}_{act}_g0_{blk}.astc",
                        block=blk, quality=cfg.astc_quality, astc_codec=codec,
                    )
                    g1_c, _, _ = _encode_decode_grid_astc(
                        mg1, diag_astc_dir / f"{mat_name}_{preset}_{act}_g1_{blk}.astc",
                        block=blk, quality=cfg.astc_quality, astc_codec=codec,
                    )
                    prop = analyze_astc_error_propagation(
                        model.decoder, mg0, mg1, g0_c, g1_c,
                        mat=mat, postprocess_mode="clamp_01", sample_stride=2, device=device,
                    )
                    ged = prop["gt_error_decomposition"]
                    t3_prop_rows.append({
                        "material": mat_name,
                        "preset": preset,
                        "activation": act,
                        "block": blk,
                        "latent_eps_mse": prop["latent_eps_mse_mean"],
                        "true_deltaT_mse": prop["true_deltaT_mse"],
                        "taylor_1st_mse": prop["taylor_1st_order_mse"],
                        "nonlinear_res_mse": prop["nonlinear_residual_mse"],
                        "nonlinear_to_true_ratio": prop["nonlinear_to_true_ratio"],
                        "taylor_rel_err": prop["taylor_rel_error"],
                        "taylor_cosine": prop["mean_deltaT_vs_taylor_cosine"],
                        "px_corr_latent_vs_dT": prop["per_pixel_corr_latent_mse_vs_true_dT_mse"],
                        "px_corr_taylor_vs_dT": prop["per_pixel_corr_taylor_vs_true_dT_mse"],
                        "ref_gt_psnr": 10.0 * math.log10(1.0 / max(ged["ref_gt_mse"], 1e-12)),
                        "comp_gt_psnr": 10.0 * math.log10(1.0 / max(ged["comp_gt_mse"], 1e-12)),
                        "cross_term_2_r0_dT": ged["cross_term_2_r0_dT"],
                        "amplification_ratio_dT_over_eps": prop["true_deltaT_mse"] / max(prop["latent_eps_mse_mean"], 1e-15),
                    })
                    if blk == "6x6":
                        t3_details[f"prop__{mat_name}__{preset}__{act}__{blk}"] = prop
                        ctrl = controlled_perturbation_experiment(
                            model.decoder, mg0, mg1, g0_c, g1_c,
                            mat=mat, postprocess_mode="clamp_01", sample_stride=2, device=device,
                        )
                        for cond_name, cstats in ctrl["conditions"].items():
                            t3_ctrl_rows.append({
                                "material": mat_name,
                                "preset": preset,
                                "activation": act,
                                "block": blk,
                                "condition": cond_name,
                                "ref_gt_psnr": ctrl["ref_gt_psnr"],
                                **cstats,
                            })

        print(f"[phase1_diag] completed Task 2 & Task 3 diagnostics for {mat_name}", flush=True)

    pd.DataFrame(t2_rows).to_csv(t2_csv, index=False)
    t2_json.write_text(json.dumps(t2_details, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(t3_sens_rows).to_csv(t3_sens_csv, index=False)
    pd.DataFrame(t3_prop_rows).to_csv(t3_prop_csv, index=False)
    pd.DataFrame(t3_ctrl_rows).to_csv(t3_ctrl_csv, index=False)
    t3_json.write_text(json.dumps(t3_details, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "task2_csv": str(t2_csv),
        "task3_sens_csv": str(t3_sens_csv),
        "task3_prop_csv": str(t3_prop_csv),
        "task3_ctrl_csv": str(t3_ctrl_csv),
    }


# --------------------------------------------------------------------------------------
# Phase 1B: M0 vs M1 vs M4-A (+ controls) vs Small M2 Screening
# --------------------------------------------------------------------------------------

def run_phase1_baselines(cfg: EXP005Config, root: Path, *, skip_existing: bool = True) -> Dict[str, Any]:
    p1_csv = root / "phase1_m0_m1_m4a.csv"
    m2_csv = root / "phase1_m2_sweep.csv"
    if skip_existing and p1_csv.exists() and m2_csv.exists():
        return {"phase1_csv": str(p1_csv), "m2_csv": str(m2_csv)}

    pbr_root = Path(cfg.pbr_root)
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assets_root = root / "phase1_assets"
    assets_root.mkdir(parents=True, exist_ok=True)

    p1_rows: List[Dict[str, Any]] = []
    # Main configs: 512 performance 6x6, 512 performance 8x8, 512 quality 6x6
    configs = cfg.main_configs or [
        {"name": "perf_512_6x6", "size": 512, "preset": "performance", "block": "6x6"},
        {"name": "perf_512_8x8", "size": 512, "preset": "performance", "block": "8x8"},
        {"name": "qual_512_6x6", "size": 512, "preset": "quality", "block": "6x6"},
    ]

    for mat_name in cfg.phase1_materials:
        mat = load_pbr_material(mat_name, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        for cspec in configs:
            preset = str(cspec["preset"])
            blk = str(cspec["block"])
            cname = str(cspec["name"])
            for seed in cfg.seeds:
                model, _ = _get_or_train_base_fntc(cfg, mat, preset, seed, activation="hard_swish")
                g0 = model.grids[0].detach().numpy()
                g1 = model.grids[1].detach().numpy()

                # Also record pre-compression FP32 & RGBA8 reference
                pre_recon = decode_grids_with_decoder(model.decoder, g0, g1, mat.height, mat.width, device=device)
                pre_ev = evaluate_pbr_reconstruction(mat, pre_recon, compute_ssim=False)
                pre_psnr = float(pre_ev["overall"]["channel_weighted_psnr"])

                # 1. M0: Baseline official `-cl -medium`
                r_m0, _, [g0_m0, g1_m0], _ = export_and_eval_custom_grids(
                    g0, g1, model.decoder, mat,
                    assets_root / f"{mat_name}__{cname}__s{seed}" / "M0",
                    block0=blk, quality=cfg.astc_quality, preset=preset, astc_codec=codec, device=device,
                )
                p1_rows.append({
                    "material": mat_name, "config": cname, "preset": preset, "block": blk,
                    "seed": seed, "method": "M0_baseline", "pre_astc_psnr": pre_psnr, **r_m0,
                })

                # 2. M0 + decode_unorm8 flag check (matched decoding semantics for 8-bit features)
                r_u8, _, _, _ = export_and_eval_custom_grids(
                    g0, g1, model.decoder, mat,
                    assets_root / f"{mat_name}__{cname}__s{seed}" / "M0_unorm8",
                    block0=blk, quality=cfg.astc_quality, decode_unorm8=True, preset=preset,
                    astc_codec=codec, device=device,
                )
                p1_rows.append({
                    "material": mat_name, "config": cname, "preset": preset, "block": blk,
                    "seed": seed, "method": "M0_decode_unorm8", "pre_astc_psnr": pre_psnr, **r_u8,
                })

                # 3. M1: Post-ASTC Decoder Fine-Tuning (81-param Hard-Swish + Affine LS control)
                dec_m1, ft_info = fine_tune_decoder_post_astc(
                    model.decoder, g0_m0, g1_m0, mat, steps=800, seed=seed, device=device
                )
                r_m1, _, _, _ = export_and_eval_custom_grids(
                    g0, g1, dec_m1, mat,
                    assets_root / f"{mat_name}__{cname}__s{seed}" / "M1_finetune",
                    block0=blk, quality=cfg.astc_quality, preset=preset, astc_codec=codec, device=device,
                )
                # Note: M1 freezes M0's ASTC grids! (export_and_eval re-encodes identically since g0,g1 unchanged)
                p1_rows.append({
                    "material": mat_name, "config": cname, "preset": preset, "block": blk,
                    "seed": seed, "method": "M1_post_ft", "pre_astc_psnr": pre_psnr,
                    "ft_seconds": ft_info["seconds"], **r_m1,
                })

                dec_aff_ls = solve_affine_decoder_lstsq(g0_m0, g1_m0, mat)
                rec_aff = decode_grids_with_decoder(dec_aff_ls, g0_m0, g1_m0, mat.height, mat.width, device=device)
                ev_aff = evaluate_pbr_reconstruction(mat, rec_aff, compute_ssim=True)
                p1_rows.append({
                    "material": mat_name, "config": cname, "preset": preset, "block": blk,
                    "seed": seed, "method": "M1_affine_lstsq", "pre_astc_psnr": pre_psnr,
                    "channel_weighted_psnr": float(ev_aff["overall"]["channel_weighted_psnr"]),
                    "macro_map_psnr": float(ev_aff["overall"]["macro_map_psnr"]),
                    "semantic_weighted_psnr": float(ev_aff["overall"]["semantic_weighted_psnr"]),
                    "albedo_psnr": float(ev_aff["per_map"].get("albedo", {}).get("psnr", float("nan"))),
                    "albedo_ssim": float(ev_aff["per_map"].get("albedo", {}).get("ssim", float("nan"))),
                    "normal_ang_mean_deg": float(ev_aff["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
                    "normal_ang_p95_deg": float(ev_aff["per_map"].get("normal", {}).get("ang_p95_deg", float("nan"))),
                    "latent_mse": r_m0["latent_mse"],
                    "total_runtime_bytes": r_m0["total_runtime_bytes"],
                    "bpp_runtime": r_m0["bpp_runtime"],
                })

                # 4. M4-A: Global Decoder-Aware `-cw` (gamma sweep + variance/qerr/shuffled controls)
                for gamma_tag, gamma in (("gamma1.0", 1.0), ("gamma0.5", 0.5)):
                    cw_info = compute_global_channel_weights(
                        model.decoder, g0, g1, mat=mat, gamma=gamma, device=device
                    )
                    r_cw, _, [g0_cw, g1_cw], _ = export_and_eval_custom_grids(
                        g0, g1, model.decoder, mat,
                        assets_root / f"{mat_name}__{cname}__s{seed}" / f"M4A_{gamma_tag}",
                        block0=blk, quality=cfg.astc_quality,
                        cw0=cw_info["cw0"], cw1=cw_info["cw1"], preset=preset,
                        astc_codec=codec, device=device,
                    )
                    p1_rows.append({
                        "material": mat_name, "config": cname, "preset": preset, "block": blk,
                        "seed": seed, "method": f"M4A_jac_{gamma_tag}", "pre_astc_psnr": pre_psnr,
                        "cw0_json": json.dumps(cw_info["cw0"]), "cw1_json": json.dumps(cw_info["cw1"]),
                        **r_cw,
                    })
                    # M4-A + M1 check on gamma=1.0
                    if gamma == 1.0:
                        dec_cw_ft, _ = fine_tune_decoder_post_astc(
                            model.decoder, g0_cw, g1_cw, mat, steps=800, seed=seed, device=device
                        )
                        rec_cw_ft = decode_grids_with_decoder(dec_cw_ft, g0_cw, g1_cw, mat.height, mat.width, device=device)
                        ev_cw_ft = evaluate_pbr_reconstruction(mat, rec_cw_ft, compute_ssim=True)
                        p1_rows.append({
                            "material": mat_name, "config": cname, "preset": preset, "block": blk,
                            "seed": seed, "method": "M4A_jac_gamma1.0_plus_M1", "pre_astc_psnr": pre_psnr,
                            "channel_weighted_psnr": float(ev_cw_ft["overall"]["channel_weighted_psnr"]),
                            "macro_map_psnr": float(ev_cw_ft["overall"]["macro_map_psnr"]),
                            "semantic_weighted_psnr": float(ev_cw_ft["overall"]["semantic_weighted_psnr"]),
                            "albedo_psnr": float(ev_cw_ft["per_map"].get("albedo", {}).get("psnr", float("nan"))),
                            "albedo_ssim": float(ev_cw_ft["per_map"].get("albedo", {}).get("ssim", float("nan"))),
                            "normal_ang_mean_deg": float(ev_cw_ft["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
                            "normal_ang_p95_deg": float(ev_cw_ft["per_map"].get("normal", {}).get("ang_p95_deg", float("nan"))),
                            "latent_mse": r_cw["latent_mse"],
                            "total_runtime_bytes": r_cw["total_runtime_bytes"],
                            "bpp_runtime": r_cw["bpp_runtime"],
                        })

                # Control weights on seed 0 (or all seeds — ultra fast!)
                cw_ctrl_info = compute_global_channel_weights(model.decoder, g0, g1, mat=mat, gamma=1.0, device=device)
                rng = np.random.default_rng(1000 + seed)
                shuf0 = list(np.array(cw_ctrl_info["cw0"])[rng.permutation(4)])
                shuf1 = list(np.array(cw_ctrl_info["cw1"])[rng.permutation(4)])
                for ctrl_tag, cw0_c, cw1_c in (
                    ("M4A_ctrl_variance", cw_ctrl_info["var_cw0"], cw_ctrl_info["var_cw1"]),
                    ("M4A_ctrl_quant_err", cw_ctrl_info["qerr_cw0"], cw_ctrl_info["qerr_cw1"]),
                    ("M4A_ctrl_shuffled_jac", shuf0, shuf1),
                ):
                    r_ctrl, _, _, _ = export_and_eval_custom_grids(
                        g0, g1, model.decoder, mat,
                        assets_root / f"{mat_name}__{cname}__s{seed}" / ctrl_tag,
                        block0=blk, quality=cfg.astc_quality, cw0=cw0_c, cw1=cw1_c,
                        preset=preset, astc_codec=codec, device=device,
                    )
                    p1_rows.append({
                        "material": mat_name, "config": cname, "preset": preset, "block": blk,
                        "seed": seed, "method": ctrl_tag, "pre_astc_psnr": pre_psnr, **r_ctrl,
                    })
            print(f"[phase1_baselines] finished M0/M1/M4-A for {mat_name} {cname}", flush=True)

    pd.DataFrame(p1_rows).to_csv(p1_csv, index=False)

    # ---- Small M2 Feature Regularization Sweep (seed 0, 512 performance 6x6 across 3 materials) ----
    m2_rows: List[Dict[str, Any]] = []
    m2_specs = [
        ("none", 0.0),
        ("tv", 0.005), ("tv", 0.02),
        ("block_tv", 0.02), ("block_tv", 0.1),
        ("block_pca", 0.05), ("block_pca", 0.25), ("block_pca", 1.0),
        ("endpoint_fit", 0.05), ("endpoint_fit", 0.25),
    ]
    for mat_name in cfg.phase1_materials:
        mat = load_pbr_material(mat_name, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        tspec = cfg.train_spec_for_size(512, device=device)
        for reg_type, reg_w in m2_specs:
            tag = f"{reg_type}_w{reg_w}"
            rdir = root / "m2_sweep_models" / f"{mat_name}__perf_6x6__{tag}__s0"
            if reg_type == "none":
                model, _ = _get_or_train_base_fntc(cfg, mat, "performance", 0, activation="hard_swish")
                train_s = 0.0
            elif (rdir / "model.pt").exists():
                model, pl = _load_fntc_checkpoint(rdir)
                train_s = float(pl.get("train_seconds", 0.0))
            else:
                model = FNTCModel(
                    height=512, width=512, out_channels=mat.num_channels,
                    preset="performance", activation="hard_swish", use_grid_sample=True, seed=0,
                )
                out = train_fntc_regularized(
                    model, mat, tspec, reg_type=reg_type, reg_weight=reg_w, reg_block="6x6", seed=0
                )
                _save_fntc_checkpoint(model, out, rdir)
                model = model.cpu().eval()
                train_s = out.seconds

            g0 = model.grids[0].detach().numpy()
            g1 = model.grids[1].detach().numpy()
            pre_rec = decode_grids_with_decoder(model.decoder, g0, g1, 512, 512, device=device)
            pre_psnr = float(evaluate_pbr_reconstruction(mat, pre_rec, compute_ssim=False)["overall"]["channel_weighted_psnr"])

            r_m2, _, [g0_c, g1_c], _ = export_and_eval_custom_grids(
                g0, g1, model.decoder, mat,
                assets_root / f"{mat_name}__m2__{tag}",
                block0="6x6", quality=cfg.astc_quality, preset="performance", astc_codec=codec, device=device,
            )
            cw_i = compute_global_channel_weights(model.decoder, g0, g1, mat=mat, device=device)
            r_m2_cw, _, _, _ = export_and_eval_custom_grids(
                g0, g1, model.decoder, mat,
                assets_root / f"{mat_name}__m2__{tag}_cw",
                block0="6x6", quality=cfg.astc_quality, cw0=cw_i["cw0"], cw1=cw_i["cw1"],
                preset="performance", astc_codec=codec, device=device,
            )
            dec_m2_ft, _ = fine_tune_decoder_post_astc(
                model.decoder, g0_c, g1_c, mat, steps=600, seed=0, device=device
            )
            rec_m2_ft = decode_grids_with_decoder(dec_m2_ft, g0_c, g1_c, 512, 512, device=device)
            ev_m2_ft = evaluate_pbr_reconstruction(mat, rec_m2_ft, compute_ssim=False)

            m2_rows.append({
                "material": mat_name, "reg_type": reg_type, "reg_weight": reg_w, "tag": tag,
                "train_seconds": train_s, "pre_astc_psnr": pre_psnr,
                "astc_psnr": r_m2["channel_weighted_psnr"],
                "astc_cw_psnr": r_m2_cw["channel_weighted_psnr"],
                "astc_post_ft_psnr": float(ev_m2_ft["overall"]["channel_weighted_psnr"]),
                "normal_ang_mean_deg": r_m2["normal_ang_mean_deg"],
                "latent_mse": r_m2["latent_mse"],
                "latent_grid0_mse": r_m2["latent_grid0_mse"],
                "latent_grid1_mse": r_m2["latent_grid1_mse"],
            })
        print(f"[phase1_baselines] finished M2 sweep for {mat_name}", flush=True)

    pd.DataFrame(m2_rows).to_csv(m2_csv, index=False)
    return {"phase1_csv": str(p1_csv), "m2_csv": str(m2_csv)}


# --------------------------------------------------------------------------------------
# Pipeline Orchestrator
# --------------------------------------------------------------------------------------

def run_pipeline(
    cfg: EXP005Config,
    *,
    phases: Sequence[str] = ("phase1_diag", "phase1_baselines"),
    skip_existing: bool = True,
) -> Dict[str, Any]:
    from .exp005_explainer import export_exp005_explainer
    from .exp005_phases import run_phase2_mechanisms, run_phase3_full, run_phase_filtering
    from .exp005_plots import generate_exp005_figures

    root = _root(cfg)
    results: Dict[str, Any] = {"root": str(root)}
    if "phase1_diag" in phases:
        results["phase1_diag"] = run_phase1_diag(cfg, root, skip_existing=skip_existing)
    if "phase1_baselines" in phases:
        results["phase1_baselines"] = run_phase1_baselines(cfg, root, skip_existing=skip_existing)
    if "phase2_mech" in phases:
        results["phase2_mech"] = run_phase2_mechanisms(cfg, root, skip_existing=skip_existing)
    if "phase3_full" in phases:
        results["phase3_full"] = run_phase3_full(cfg, root, skip_existing=skip_existing)
    if "phase_filtering" in phases:
        results["phase_filtering"] = run_phase_filtering(cfg, root, skip_existing=skip_existing)
    if "phase_explainer" in phases:
        fig_dir = Path(__file__).resolve().parents[2] / "reports" / "exp005" / "figures"
        figs = generate_exp005_figures(root, fig_dir)
        exp_res = export_exp005_explainer(cfg, root)
        results["phase_explainer"] = {**exp_res, "figures": [str(p) for p in figs]}
    return results
