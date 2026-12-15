"""EXP-009 common helpers: record flattening, EXP-008 baseline loading, FP16 simulation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from .data.pbr import MaterialSet
from .exp008_infra import (
    DualTexMultiscaleFNTCModel,
    SharedMipFNTCModel,
    build_physical_gt_mip_chain_phys,
)
from .exp005_rd_filtering import evaluate_pbr_shaded_rendering
from .models.fntc import make_texel_center_uvs
from .exp009_infra import EXP009Config, SCAG2Model, make_random_uv, protocol_uv_seed, ntc_lab_root
from .exp009_eval import evaluate_protocol, predict_lod, sample_gt_lod, get_property_slices


def _train_params_for_size(cfg: EXP009Config, size: int) -> Dict[str, Any]:
    return dict(cfg.train_by_size.get(int(size), cfg.train_by_size[512]))


def _eval_mip0_rendering(model: torch.nn.Module, mat: MaterialSet) -> Dict[str, float]:
    model.eval()
    dev = next(model.parameters()).device
    uv = make_texel_center_uvs(mat.height, mat.width, device=dev)
    with torch.no_grad():
        pred = model.forward_lod(uv, 0.0, mat, apply_clamp=True, normalize_normal=True)
    pred_np = pred.view(mat.height, mat.width, mat.num_channels).cpu().numpy()
    return evaluate_pbr_shaded_rendering(mat, pred_np, compute_ssim=False)


def evaluate_protocol_for_model(
    model: torch.nn.Module,
    mat: MaterialSet,
    cfg: EXP009Config,
    *,
    uv: Optional[torch.Tensor] = None,
    include_sweep: bool = True,
) -> Dict[str, Any]:
    model.eval()
    dev = next(model.parameters()).device
    gt_phys = build_physical_gt_mip_chain_phys(mat, device=dev)
    summary, _ = evaluate_protocol(model, mat, gt_phys, cfg, uv=uv, include_sweep=include_sweep)
    return summary


def simulate_fp16_lod0_psnr(
    model: torch.nn.Module,
    mat: MaterialSet,
    *,
    lod: float = 0.0,
    uv: Optional[torch.Tensor] = None,
) -> float:
    """Round all decoder/modulation parameters to FP16 then back to FP32, evaluate LOD0 PSNR."""
    dev = next(model.parameters()).device
    if uv is None:
        uv = make_random_uv(32768, protocol_uv_seed(mat.name, 20260915, "fp16"), dev)
    saved: Dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if name.startswith("grids.") or name.startswith("aux_grids.") or name.startswith("pyr0.") or name.startswith("pyr1."):
            continue
        saved[name] = p.detach().clone()
    try:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in saved:
                    p.copy_(p.detach().to(torch.float16).to(torch.float32))
        gt_phys = build_physical_gt_mip_chain_phys(mat, device=dev)
        pred = predict_lod(model, uv, float(lod), mat)
        gt = sample_gt_lod(gt_phys, uv, float(lod), mat)
        mse = float(torch.mean((pred.clamp(0.0, 1.0) - gt) ** 2).item())
        return float(10.0 * math.log10(1.0 / max(mse, 1e-12)))
    finally:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in saved:
                    p.copy_(saved[name])


def flatten_pipeline_record(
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
    proto: Optional[Dict[str, Any]] = None,
    proto_fp32: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
    with_render: bool = True,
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
        "fp32_lod0_psnr": float(fp32["lod0_psnr"]),
        "fp32_mean_int_psnr": float(fp32["mean_int_lod0_4_psnr"]),
        "fp32_mean_cont_psnr": float(fp32["mean_cont_lod_psnr"]),
        "rgba8_lod0_psnr": float(r8["lod0_psnr"]),
        "rgba8_mean_int_psnr": float(r8["mean_int_lod0_4_psnr"]),
        "astc_std_lod0_psnr": float(std["lod0_psnr"]),
        "astc_std_refit_lod0_psnr": float(sr["lod0_psnr"]),
        "astc_final_lod0_psnr": float(fin["lod0_psnr"]),
        "astc_final_lod1_psnr": float(fin.get("lod1_psnr", float("nan"))),
        "astc_final_lod2_psnr": float(fin.get("lod2_psnr", float("nan"))),
        "astc_final_lod3_psnr": float(fin.get("lod3_psnr", float("nan"))),
        "astc_final_lod4_psnr": float(fin.get("lod4_psnr", float("nan"))),
        "astc_final_mean_int_psnr": float(fin["mean_int_lod0_4_psnr"]),
        "astc_final_mean_cont_psnr": float(fin["mean_cont_lod_psnr"]),
        "fp32_to_rgba8_drop": float(fp32["lod0_psnr"] - r8["lod0_psnr"]),
        "rgba8_to_astc_drop": float(r8["lod0_psnr"] - fin["lod0_psnr"]),
        "astc_final_ssim": float(fin.get("lod0_ssim", float("nan"))),
        "astc_final_albedo_psnr": float(fin.get("lod0_albedo_psnr", float("nan"))),
        "astc_final_albedo_linear_psnr": float(fin.get("lod0_albedo_linear_psnr", float("nan"))),
        "astc_final_normal_ang_mean": float(fin.get("lod0_normal_ang_mean", float("nan"))),
        "astc_final_normal_ang_p95": float(fin.get("lod0_normal_ang_p95", float("nan"))),
        "astc_final_roughness_psnr": float(fin.get("lod0_roughness_psnr", float("nan"))),
        "astc_final_ao_psnr": float(fin.get("lod0_ao_psnr", float("nan"))),
        "astc_final_height_psnr": float(fin.get("lod0_height_psnr", float("nan"))),
        "astc_final_metalness_psnr": float(fin.get("lod0_metalness_psnr", float("nan"))),
        "coord_mode": pipe_res["coord_info"]["coord_mode"],
        "coord_lossless": pipe_res["coord_info"]["lossless_absorbed"],
        "coord_fp32_drift": pipe_res["coord_info"]["max_fp32_drift"],
        "train_s": float(train_info["train_s"]),
        "offline_encode_s": float(pipe_res["offline_astc_encode_s"]),
        "offline_select_s": float(pipe_res["offline_select_s"]),
        "offline_refit_s": float(pipe_res["offline_refit_s"]),
        "offline_total_s": float(train_info["train_s"] + pipe_res["offline_post_s"]),
        "astc_new_calls": int(pipe_res["astc_new_calls"]),
    }
    rt = model.runtime_complexity_stats() if hasattr(model, "runtime_complexity_stats") else {}
    rec["decoder_macs"] = int(rt.get("decoder_macs_per_texel", 0))
    rec["extra_mod_ops"] = int(rt.get("extra_mod_ops_per_texel", 0))
    rec["int_lod_fetches"] = int(rt.get("int_lod_bilinear_fetches", 0))
    rec["cont_lod_fetches"] = int(rt.get("cont_lod_bilinear_fetches", 0))
    rec["cont_lod_cross_fetches"] = int(rt.get("cont_lod_cross_group_fetches", 0))
    if isinstance(model, SCAG2Model):
        sv = model.export_scale_values()
        rec["scale_kind"] = sv["scale_kind"]
        rec["bias_kind"] = sv["bias_kind"]
        rec["scale_min"] = float(sv["scale_min"])
        rec["scale_max"] = float(sv["scale_max"])
        rec["scale_mean"] = float(sv["scale_mean"])
        rec["scale_std"] = float(sv["scale_std"])
        rec["scale_values_json"] = json.dumps(sv["scale_values"])
    else:
        rec["scale_kind"] = "none"
        rec["bias_kind"] = "shared"
        rec["scale_min"] = float("nan")
        rec["scale_max"] = float("nan")
        rec["scale_mean"] = float("nan")
        rec["scale_std"] = float("nan")
        rec["scale_values_json"] = "[]"
    if proto is not None:
        for k, v in proto.items():
            rec[f"proto_{k}"] = v
    if proto_fp32 is not None:
        for k, v in proto_fp32.items():
            rec[f"fp32_proto_{k}"] = v
    if with_render:
        try:
            rec.update(_eval_mip0_rendering(model, mat))
        except Exception:
            pass
    if extra:
        rec.update(extra)
    return rec


BASELINE_SPECS: Dict[str, Dict[str, Any]] = {
    "B0_Dual_6x6_6x6": {"kind": "dual", "r0": 1.0, "r1": 0.5, "act": "affine"},
    "B1_Dual_8x6_6x6": {"kind": "dual", "r0": 1.0, "r1": 0.5, "act": "affine"},
    "D1_FixedRole_6x6": {"kind": "shared", "mode": "D1_fixed", "boundary": "zero"},
    "D1_Bias_6x6": {"kind": "shared", "mode": "D1_bias", "boundary": "clamp_last"},
    "D2_FixedMod_6x6": {"kind": "shared", "mode": "D2_fixed_mod", "boundary": "clamp_last"},
    "G2_Grouped_6x6": {"kind": "shared", "mode": "G2_grouped", "boundary": "clamp_last"},
}


def load_exp008_baseline(
    arch_id: str,
    mat: MaterialSet,
    *,
    size: int = 512,
    seed: int = 0,
    device: str = "cuda",
) -> Optional[torch.nn.Module]:
    spec = BASELINE_SPECS.get(arch_id)
    if spec is None:
        return None
    root = ntc_lab_root() / "runs" / "exp008_shared_mip" / "final_models"
    phase = "phase3" if int(size) == 512 else "phase4"
    cand_names = [
        root / f"{phase}_{mat.name}_sz{size}_{arch_id}_s{seed}.pt",
        root / f"phase3_{mat.name}_sz{size}_{arch_id}_s{seed}.pt",
        root / f"phase4_{mat.name}_sz{size}_{arch_id}_s{seed}.pt",
    ]
    ckpt = next((p for p in cand_names if p.exists()), None)
    if ckpt is None:
        return None
    if spec["kind"] == "dual":
        r0 = max(16, int(round(size * spec["r0"])))
        r1 = max(16, int(round(size * spec["r1"])))
        model: torch.nn.Module = DualTexMultiscaleFNTCModel(
            size, size, mat.num_channels, (r0, r0), (r1, r1),
            activation=spec["act"], seed=seed,
        )
    else:
        model = SharedMipFNTCModel(
            size, size, mat.num_channels,
            mode=spec["mode"], boundary_mode=spec["boundary"], seed=seed,
        )
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = model.to(dev).eval()
    return model
