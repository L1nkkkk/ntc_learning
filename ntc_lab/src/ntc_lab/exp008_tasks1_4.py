"""EXP-008 Tasks 1-4:
- Task 1: Strict Competitive Dual-Texture Baselines (B0..B5) under matched training & Joint ASTC opt
- Task 2: Capacity Loss vs Cross-Scale Sharing Loss Isolation (A0, A0.5, A1, A2, A3, A4)
- Task 3: Fixed Even/Odd Mip Feature Role Assignment (D1 vs A1 + 1x1 boundary rule check)
- Task 4: Fixed Role + LOD-Conditioned Modulation (D1-Bias, D1-Scalar, D2 variants, D3 variants vs A2)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .codecs.astc_codec import OfficialASTCCodec
from .data.pbr import MaterialSet, load_pbr_material
from .exp005_rd_filtering import evaluate_pbr_shaded_rendering
from .exp008_engine import run_full_astc_pipeline, train_multiscale_joint
from .exp008_infra import (
    DualTexMultiscaleFNTCModel,
    EXP008Config,
    SharedMipFNTCModel,
    append_row_csv,
    build_physical_gt_mip_chain,
    exp008_reports_dir,
    exp008_root,
    get_astc_cache,
    load_completed_keys,
    log_failure_csv,
)
from .models.fntc import make_texel_center_uvs


def _eval_mip0_rendering(model: torch.nn.Module, mat: MaterialSet) -> Dict[str, float]:
    model.eval()
    dev = next(model.parameters()).device
    uv = make_texel_center_uvs(mat.height, mat.width, device=dev)
    with torch.no_grad():
        pred = model.forward_lod(uv, 0.0, mat, apply_clamp=True, normalize_normal=True)
    pred_np = pred.view(mat.height, mat.width, mat.num_channels).cpu().numpy()
    return evaluate_pbr_shaded_rendering(mat, pred_np, compute_ssim=False)


def _flatten_pipeline_record(
    *,
    task: str,
    phase: str,
    mat: MaterialSet,
    seed: int,
    arch_id: str,
    model: torch.nn.Module,
    acct: Dict[str, Any],
    train_info: Dict[str, Any],
    pipe_res: Dict[str, Any],
    with_render: bool = True,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    fp32 = pipe_res["fp32"]
    r8 = pipe_res["rgba8"]
    std = pipe_res["astc_std"]
    sr = pipe_res["astc_std_refit"]
    fin = pipe_res["astc_final"]

    rec: Dict[str, Any] = {
        "task": task,
        "phase": phase,
        "material": mat.name,
        "size": int(mat.height),
        "out_channels": int(mat.num_channels),
        "seed": int(seed),
        "arch_id": str(arch_id),
        "mip0_feature_bytes": acct["mip0_feature_bytes"],
        "full_mip_feature_bytes": acct["full_mip_feature_bytes"],
        "decoder_params": acct["decoder_params"],
        "decoder_bytes_fp16": acct["decoder_bytes_fp16"],
        "metadata_bytes": acct["metadata_bytes"],
        "total_runtime_bytes_fp16": acct["total_runtime_bytes_fp16"],
        "bpp_mip0": acct["bpp_mip0"],
        "bpp_full_mip_runtime": acct["bpp_full_mip_runtime"],
        "savings_vs_b0_pct": acct["savings_vs_b0_pct"],
        "num_allocated_mips_total": acct["num_allocated_mips_total"],
        "max_trained_mip": acct["max_trained_mip"],
        "max_evaluated_mip": acct["max_evaluated_mip"],
        "max_encoded_mip": acct["max_encoded_mip"],
        "texture_breakdown": acct["texture_breakdown"],
        "fp32_lod0_psnr": fp32["lod0_psnr"],
        "fp32_mean_int_psnr": fp32["mean_int_lod0_4_psnr"],
        "fp32_mean_cont_psnr": fp32["mean_cont_lod_psnr"],
        "rgba8_lod0_psnr": r8["lod0_psnr"],
        "rgba8_mean_int_psnr": r8["mean_int_lod0_4_psnr"],
        "astc_std_lod0_psnr": std["lod0_psnr"],
        "astc_std_refit_lod0_psnr": sr["lod0_psnr"],
        "astc_final_lod0_psnr": fin["lod0_psnr"],
        "astc_final_lod1_psnr": fin.get("lod1_psnr", float("nan")),
        "astc_final_lod2_psnr": fin.get("lod2_psnr", float("nan")),
        "astc_final_lod3_psnr": fin.get("lod3_psnr", float("nan")),
        "astc_final_lod4_psnr": fin.get("lod4_psnr", float("nan")),
        "astc_final_mean_int_psnr": fin["mean_int_lod0_4_psnr"],
        "astc_final_mean_cont_psnr": fin["mean_cont_lod_psnr"],
        "astc_final_cont0_5_psnr": fin.get("cont_lod0_5_psnr", float("nan")),
        "astc_final_cont1_5_psnr": fin.get("cont_lod1_5_psnr", float("nan")),
        "astc_final_cont2_5_psnr": fin.get("cont_lod2_5_psnr", float("nan")),
        "fp32_to_rgba8_drop": float(fp32["lod0_psnr"] - r8["lod0_psnr"]),
        "rgba8_to_astc_drop": float(r8["lod0_psnr"] - fin["lod0_psnr"]),
        "astc_final_ssim": fin.get("lod0_ssim", float("nan")),
        "astc_final_psnr_map": fin.get("lod0_psnr_map", float("nan")),
        "astc_final_psnr_semantic": fin.get("lod0_psnr_semantic", float("nan")),
        "astc_final_albedo_psnr": fin.get("lod0_albedo_psnr", float("nan")),
        "astc_final_albedo_linear_psnr": fin.get("lod0_albedo_linear_psnr", float("nan")),
        "astc_final_normal_ang_mean": fin.get("lod0_normal_ang_mean", float("nan")),
        "astc_final_normal_ang_p95": fin.get("lod0_normal_ang_p95", float("nan")),
        "astc_final_roughness_psnr": fin.get("lod0_roughness_psnr", float("nan")),
        "astc_final_ao_psnr": fin.get("lod0_ao_psnr", float("nan")),
        "astc_final_height_psnr": fin.get("lod0_height_psnr", float("nan")),
        "astc_final_metalness_psnr": fin.get("lod0_metalness_psnr", float("nan")),
        "coord_mode": pipe_res["coord_info"]["coord_mode"],
        "coord_lossless": pipe_res["coord_info"]["lossless_absorbed"],
        "coord_fp32_drift": pipe_res["coord_info"]["max_fp32_drift"],
        "train_s": train_info["train_s"],
        "offline_encode_s": pipe_res["offline_astc_encode_s"],
        "offline_select_s": pipe_res["offline_select_s"],
        "offline_refit_s": pipe_res["offline_refit_s"],
        "offline_total_s": float(train_info["train_s"] + pipe_res["offline_post_s"]),
        "astc_new_calls": pipe_res["astc_new_calls"],
    }
    if isinstance(model, SharedMipFNTCModel):
        rt = model.runtime_complexity_stats()
        rec.update({
            "decoder_macs": rt["decoder_macs_per_texel"],
            "extra_mod_ops": rt["extra_mod_ops_per_texel"],
            "int_lod_fetches": rt["int_lod_bilinear_fetches"],
            "cont_lod_fetches": rt["cont_lod_bilinear_fetches"],
        })
        if model.s_raw is not None:
            with torch.no_grad():
                scales = torch.cat([model.get_lod_scale(lv).reshape(-1) for lv in range(model.num_levels)])
            rec.update({
                "scale_min": float(scales.min().item()),
                "scale_max": float(scales.max().item()),
                "scale_mean": float(scales.mean().item()),
                "scale_std": float(scales.std().item()),
            })
    else:
        rec.update({
            "decoder_macs": 8 * mat.num_channels,
            "extra_mod_ops": 0 if model.activation == "affine" else 3 * mat.num_channels,
            "int_lod_fetches": 4 if not model.decoupled_per_lod else 2,
            "cont_lod_fetches": 4,
        })

    if with_render:
        rnd = _eval_mip0_rendering(model, mat)
        rec.update(rnd)
    if extra:
        rec.update(extra)
    return rec


def _train_params_for_size(cfg: EXP008Config, size: int) -> Dict[str, Any]:
    return dict(cfg.train_by_size.get(int(size), cfg.train_by_size[512]))


# --------------------------------------------------------------------------------------
# Task 1: Strict Competitive Dual-Texture Baselines (B0..B5)
# --------------------------------------------------------------------------------------

TASK1_SPECS: List[Dict[str, Any]] = [
    {"arch_id": "B0_Dual_1R_0.5R_6x6_6x6", "r0": 1.0, "r1": 0.5, "b0": "6x6", "b1": "6x6", "act": "affine"},
    {"arch_id": "B1_Dual_1R_0.5R_8x6_6x6", "r0": 1.0, "r1": 0.5, "b0": "8x6", "b1": "6x6", "act": "affine"},
    {"arch_id": "B2_Dual_0.75R_0.5R_6x5_6x5", "r0": 0.75, "r1": 0.5, "b0": "6x5", "b1": "6x5", "act": "affine"},
    {"arch_id": "B3_Dual_1R_0.25R_6x6_6x6", "r0": 1.0, "r1": 0.25, "b0": "6x6", "b1": "6x6", "act": "affine"},
    {"arch_id": "B4_Dual_1R_0.5R_8x5_8x6", "r0": 1.0, "r1": 0.5, "b0": "8x5", "b1": "8x6", "act": "affine"},
    {"arch_id": "B4b_Dual_1R_0.5R_6x6_8x8", "r0": 1.0, "r1": 0.5, "b0": "6x6", "b1": "8x8", "act": "affine"},
    {"arch_id": "B5_OrigFNTC_1R_0.5R_8x6_6x6", "r0": 1.0, "r1": 0.5, "b0": "8x6", "b1": "6x6", "act": "hard_swish"},
    {"arch_id": "B5b_OrigFNTC_1R_0.5R_6x6_6x6", "r0": 1.0, "r1": 0.5, "b0": "6x6", "b1": "6x6", "act": "hard_swish"},
]


def run_task1_dual_baselines(
    cfg: EXP008Config,
    *,
    materials: Sequence[str],
    size: int = 512,
    seeds: Sequence[int] = (0,),
    phase: str = "phase2",
    alt_rounds: int = 2,
    skip_existing: bool = True,
) -> pd.DataFrame:
    out_csv = exp008_reports_dir() / "task1_dual_texture_baselines.csv"
    fail_csv = exp008_reports_dir() / "failures.csv"
    done = load_completed_keys(out_csv, ["phase", "material", "size", "seed", "arch_id"]) if skip_existing else set()
    cache = get_astc_cache(cfg)
    tp = _train_params_for_size(cfg, size)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    for mat_name in materials:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        for seed in seeds:
            for sp in TASK1_SPECS:
                key = (phase, mat_name, str(size), str(seed), sp["arch_id"])
                if key in done:
                    continue
                try:
                    res0 = (max(8, int(round(size * sp["r0"]))), max(8, int(round(size * sp["r0"]))))
                    res1 = (max(8, int(round(size * sp["r1"]))), max(8, int(round(size * sp["r1"]))))
                    model = DualTexMultiscaleFNTCModel(
                        size, size, mat.num_channels, res0, res1, activation=sp["act"], seed=seed
                    )
                    tr = train_multiscale_joint(
                        model, mat, steps=tp["steps"], samples_per_step=tp["samples_per_step"],
                        lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], lr_min_ratio=tp["lr_min_ratio"],
                        seed=seed, device=dev,
                    )
                    c0 = OfficialASTCCodec(block=sp["b0"], quality=cfg.astc_quality)
                    c1 = OfficialASTCCodec(block=sp["b1"], quality=cfg.astc_quality)
                    pipe = run_full_astc_pipeline(
                        model, mat, [c0, c1], cache, coord_mode="even_odd_rot",
                        use_joint_astc=True, alt_rounds=alt_rounds, seed=seed,
                    )
                    acct = model.byte_accounting(sp["b0"], sp["b1"], max_trained_mip=model.max_mip, max_evaluated_mip=4)
                    rec = _flatten_pipeline_record(
                        task="task1_dual_baselines", phase=phase, mat=mat, seed=seed,
                        arch_id=sp["arch_id"], model=model, acct=acct, train_info=tr, pipe_res=pipe,
                    )
                    append_row_csv(out_csv, rec)
                except Exception as exc:
                    log_failure_csv(fail_csv, "task1", {"phase": phase, "material": mat_name, "size": size, "seed": seed, "arch_id": sp["arch_id"]}, exc)
    return pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()


# --------------------------------------------------------------------------------------
# Task 2: Spatial Capacity Loss vs Cross-Scale Sharing Loss Isolation
# --------------------------------------------------------------------------------------

TASK2_SPECS: List[Dict[str, Any]] = [
    {"arch_id": "A0_Dual_1R_0.5R", "kind": "dual", "decoupled": False},
    {"arch_id": "A0.5_Staggered_Decoupled", "kind": "dual", "decoupled": True},
    {"arch_id": "A1_Sliding_SharedDec", "kind": "shared", "mode": "A1_sliding"},
    {"arch_id": "A2_Sliding_IndepDec", "kind": "shared", "mode": "A2_sliding_indep"},
    {"arch_id": "A3_3Mip_SharedDec", "kind": "shared", "mode": "A3_3mip"},
    {"arch_id": "A4_3Mip_IndepDec", "kind": "shared", "mode": "A4_3mip_indep"},
]


def run_task2_capacity_isolation(
    cfg: EXP008Config,
    *,
    materials: Sequence[str],
    size: int = 256,
    seeds: Sequence[int] = (0,),
    phase: str = "phase1",
    alt_rounds: int = 2,
    skip_existing: bool = True,
) -> pd.DataFrame:
    out_csv = exp008_reports_dir() / "task2_capacity_isolation.csv"
    fail_csv = exp008_reports_dir() / "failures.csv"
    done = load_completed_keys(out_csv, ["phase", "material", "size", "seed", "arch_id"]) if skip_existing else set()
    cache = get_astc_cache(cfg)
    tp = _train_params_for_size(cfg, size)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    c6 = OfficialASTCCodec(block="6x6", quality=cfg.astc_quality)

    for mat_name in materials:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        for seed in seeds:
            for sp in TASK2_SPECS:
                key = (phase, mat_name, str(size), str(seed), sp["arch_id"])
                if key in done:
                    continue
                try:
                    if sp["kind"] == "dual":
                        model = DualTexMultiscaleFNTCModel(
                            size, size, mat.num_channels, (size, size), (max(1, size // 2), max(1, size // 2)),
                            activation="affine", decoupled_per_lod=sp["decoupled"], seed=seed,
                        )
                        codecs = [c6, c6]
                        coord_m = "even_odd_rot"
                        acct = model.byte_accounting("6x6", "6x6", max_trained_mip=model.max_mip, max_evaluated_mip=4)
                    else:
                        model = SharedMipFNTCModel(size, size, mat.num_channels, mode=sp["mode"], seed=seed)
                        codecs = [c6]
                        coord_m = "per_mip_rot" if "IndepDec" in sp["arch_id"] else "global_rot"
                        acct = model.byte_accounting("6x6", max_trained_mip=model.max_mip, max_evaluated_mip=4)

                    tr = train_multiscale_joint(
                        model, mat, steps=tp["steps"], samples_per_step=tp["samples_per_step"],
                        lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], lr_min_ratio=tp["lr_min_ratio"],
                        seed=seed, device=dev,
                    )
                    pipe = run_full_astc_pipeline(
                        model, mat, codecs, cache, coord_mode=coord_m,
                        use_joint_astc=True, alt_rounds=alt_rounds, seed=seed,
                    )
                    rec = _flatten_pipeline_record(
                        task="task2_capacity_isolation", phase=phase, mat=mat, seed=seed,
                        arch_id=sp["arch_id"], model=model, acct=acct, train_info=tr, pipe_res=pipe,
                    )
                    append_row_csv(out_csv, rec)
                except Exception as exc:
                    log_failure_csv(fail_csv, "task2", {"phase": phase, "material": mat_name, "size": size, "seed": seed, "arch_id": sp["arch_id"]}, exc)
    return pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()


# --------------------------------------------------------------------------------------
# Task 3: Fixed Even/Odd Mip Feature Role Assignment (D1 vs A1)
# --------------------------------------------------------------------------------------

TASK3_SPECS: List[Dict[str, Any]] = [
    {"arch_id": "A1_Sliding_zero", "mode": "A1_sliding", "boundary": "zero"},
    {"arch_id": "D1_FixedRole_zero", "mode": "D1_fixed", "boundary": "zero"},
    {"arch_id": "D1_FixedRole_clamp", "mode": "D1_fixed", "boundary": "clamp_last"},
]


def run_task3_fixed_role(
    cfg: EXP008Config,
    *,
    materials: Sequence[str],
    size: int = 256,
    seeds: Sequence[int] = (0,),
    phase: str = "phase1",
    alt_rounds: int = 2,
    skip_existing: bool = True,
) -> pd.DataFrame:
    out_csv = exp008_reports_dir() / "task3_fixed_role.csv"
    fail_csv = exp008_reports_dir() / "failures.csv"
    done = load_completed_keys(out_csv, ["phase", "material", "size", "seed", "arch_id"]) if skip_existing else set()
    cache = get_astc_cache(cfg)
    tp = _train_params_for_size(cfg, size)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    c6 = OfficialASTCCodec(block="6x6", quality=cfg.astc_quality)

    for mat_name in materials:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        for seed in seeds:
            for sp in TASK3_SPECS:
                key = (phase, mat_name, str(size), str(seed), sp["arch_id"])
                if key in done:
                    continue
                try:
                    model = SharedMipFNTCModel(
                        size, size, mat.num_channels, mode=sp["mode"], boundary_mode=sp["boundary"], seed=seed
                    )
                    tr = train_multiscale_joint(
                        model, mat, steps=tp["steps"], samples_per_step=tp["samples_per_step"],
                        lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], lr_min_ratio=tp["lr_min_ratio"],
                        seed=seed, device=dev,
                    )
                    coord_m = "even_odd_rot" if sp["mode"] == "D1_fixed" else "global_rot"
                    pipe = run_full_astc_pipeline(
                        model, mat, [c6], cache, coord_mode=coord_m,
                        use_joint_astc=True, alt_rounds=alt_rounds, seed=seed,
                    )
                    acct = model.byte_accounting("6x6", max_trained_mip=model.max_mip, max_evaluated_mip=4)
                    rec = _flatten_pipeline_record(
                        task="task3_fixed_role", phase=phase, mat=mat, seed=seed,
                        arch_id=sp["arch_id"], model=model, acct=acct, train_info=tr, pipe_res=pipe,
                        extra={"boundary_mode": sp["boundary"]},
                    )
                    append_row_csv(out_csv, rec)
                except Exception as exc:
                    log_failure_csv(fail_csv, "task3", {"phase": phase, "material": mat_name, "size": size, "seed": seed, "arch_id": sp["arch_id"]}, exc)
    return pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()


# --------------------------------------------------------------------------------------
# Task 4: Fixed Role + LOD-Conditioned Modulation (D1-Bias, D1-Scalar, D2, D3 vs A2)
# --------------------------------------------------------------------------------------

TASK4_SPECS: List[Dict[str, Any]] = [
    {"arch_id": "D1_Fixed", "mode": "D1_fixed", "s_param": "direct", "tanh_a": 0.75, "r_param": "full", "reg": 0.0, "coord": "even_odd_rot"},
    {"arch_id": "D1_Bias", "mode": "D1_bias", "s_param": "direct", "tanh_a": 0.75, "r_param": "full", "reg": 0.0, "coord": "even_odd_rot"},
    {"arch_id": "D1_Scalar", "mode": "D1_scalar", "s_param": "direct", "tanh_a": 0.75, "r_param": "full", "reg": 0.0, "coord": "even_odd_rot"},
    {"arch_id": "D2_direct_reg1e-3", "mode": "D2_fixed_mod", "s_param": "direct", "tanh_a": 0.75, "r_param": "full", "reg": 1e-3, "coord": "dyn_range"},
    {"arch_id": "D2_direct_reg1e-2", "mode": "D2_fixed_mod", "s_param": "direct", "tanh_a": 0.75, "r_param": "full", "reg": 1e-2, "coord": "dyn_range"},
    {"arch_id": "D2_exp_reg1e-3", "mode": "D2_fixed_mod", "s_param": "exp", "tanh_a": 0.75, "r_param": "full", "reg": 1e-3, "coord": "dyn_range"},
    {"arch_id": "D2_tanh075_reg1e-3", "mode": "D2_fixed_mod", "s_param": "tanh", "tanh_a": 0.75, "r_param": "full", "reg": 1e-3, "coord": "dyn_range"},
    {"arch_id": "D3_4x4_full", "mode": "D3_fixed_4x4", "s_param": "direct", "tanh_a": 0.75, "r_param": "full", "reg": 0.0, "coord": "per_mip_rot"},
    {"arch_id": "D3_4x4_orth", "mode": "D3_fixed_4x4", "s_param": "direct", "tanh_a": 0.75, "r_param": "orth", "reg": 0.0, "coord": "dyn_range"},
    {"arch_id": "D3_4x4_id_r1", "mode": "D3_fixed_4x4", "s_param": "direct", "tanh_a": 0.75, "r_param": "id_r1", "reg": 0.0, "coord": "dyn_range"},
    {"arch_id": "D3_4x4_id_r2", "mode": "D3_fixed_4x4", "s_param": "direct", "tanh_a": 0.75, "r_param": "id_r2", "reg": 0.0, "coord": "dyn_range"},
    {"arch_id": "A2_FullIndepDec", "mode": "A2_sliding_indep", "s_param": "direct", "tanh_a": 0.75, "r_param": "full", "reg": 0.0, "coord": "per_mip_rot"},
]


def run_task4_lod_modulation(
    cfg: EXP008Config,
    *,
    materials: Sequence[str],
    size: int = 256,
    seeds: Sequence[int] = (0,),
    phase: str = "phase1",
    alt_rounds: int = 2,
    skip_existing: bool = True,
) -> pd.DataFrame:
    out_csv = exp008_reports_dir() / "task4_lod_modulation.csv"
    fail_csv = exp008_reports_dir() / "failures.csv"
    done = load_completed_keys(out_csv, ["phase", "material", "size", "seed", "arch_id"]) if skip_existing else set()
    cache = get_astc_cache(cfg)
    tp = _train_params_for_size(cfg, size)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    c6 = OfficialASTCCodec(block="6x6", quality=cfg.astc_quality)

    for mat_name in materials:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        for seed in seeds:
            for sp in TASK4_SPECS:
                key = (phase, mat_name, str(size), str(seed), sp["arch_id"])
                if key in done:
                    continue
                try:
                    model = SharedMipFNTCModel(
                        size, size, mat.num_channels, mode=sp["mode"], s_param=sp["s_param"],
                        tanh_alpha=sp["tanh_a"], r_param=sp["r_param"], seed=seed,
                    )
                    tr = train_multiscale_joint(
                        model, mat, steps=tp["steps"], samples_per_step=tp["samples_per_step"],
                        lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], lr_mod=tp["lr_mod"],
                        lr_min_ratio=tp["lr_min_ratio"], scale_reg_lambda=sp["reg"], seed=seed, device=dev,
                    )
                    pipe = run_full_astc_pipeline(
                        model, mat, [c6], cache, coord_mode=sp["coord"],
                        use_joint_astc=True, alt_rounds=alt_rounds, seed=seed,
                    )
                    acct = model.byte_accounting("6x6", max_trained_mip=model.max_mip, max_evaluated_mip=4)
                    rec = _flatten_pipeline_record(
                        task="task4_lod_modulation", phase=phase, mat=mat, seed=seed,
                        arch_id=sp["arch_id"], model=model, acct=acct, train_info=tr, pipe_res=pipe,
                    )
                    append_row_csv(out_csv, rec)
                except Exception as exc:
                    log_failure_csv(fail_csv, "task4", {"phase": phase, "material": mat_name, "size": size, "seed": seed, "arch_id": sp["arch_id"]}, exc)
    return pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
