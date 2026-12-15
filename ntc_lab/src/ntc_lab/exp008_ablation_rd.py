"""EXP-008 Task 8 (Full Joint Ablation E0..E8), Task 9 (Extended Multi-Scale Exploration),
and Phase 3 / Phase 4 Final Multi-Material Validation + Paired Bootstrap Statistics.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .codecs.astc_codec import OfficialASTCCodec
from .data.pbr import MaterialSet, load_pbr_material
from .exp005_rd_filtering import evaluate_pbr_shaded_rendering, render_pbr_cook_torrance
from .exp008_engine import run_full_astc_pipeline, train_multiscale_joint
from .exp008_infra import (
    DualTexMultiscaleFNTCModel,
    EXP008Config,
    SharedMipFNTCModel,
    append_row_csv,
    build_physical_gt_mip_chain,
    build_physical_gt_mip_chain_phys,
    evaluate_model_at_lod,
    exp008_reports_dir,
    exp008_root,
    get_astc_cache,
    load_completed_keys,
    log_failure_csv,
)
from .exp008_tasks1_4 import _eval_mip0_rendering, _flatten_pipeline_record, _train_params_for_size
from .models.fntc import make_texel_center_uvs


# --------------------------------------------------------------------------------------
# Task 8: Full Joint Ablation Matrix (E0..E8 + A2 + B0 + B1 + B4_strong)
# --------------------------------------------------------------------------------------

TASK8_SPECS: List[Dict[str, Any]] = [
    {"arch_id": "E0_A1_Sliding_Base", "kind": "shared", "mode": "A1_sliding", "coord": "none", "joint": False, "cont": False},
    {"arch_id": "E1_D1_FixedRole_Only", "kind": "shared", "mode": "D1_fixed", "coord": "none", "joint": False, "cont": False},
    {"arch_id": "E2_Sliding_Mod_Only", "kind": "shared", "mode": "E2_sliding_mod", "coord": "none", "joint": False, "cont": False},
    {"arch_id": "E3_D2_FixedMod_NoJoint", "kind": "shared", "mode": "D2_fixed_mod", "coord": "dyn_range", "joint": False, "cont": False},
    {"arch_id": "E4_D1_Fixed_JointASTC", "kind": "shared", "mode": "D1_fixed", "coord": "even_odd_rot", "joint": True, "cont": False},
    {"arch_id": "E5_D2_FixedMod_JointASTC", "kind": "shared", "mode": "D2_fixed_mod", "coord": "dyn_range", "joint": True, "cont": False},
    {"arch_id": "E6_D2_FixedMod_Joint_Cont", "kind": "shared", "mode": "D2_fixed_mod", "coord": "dyn_range", "joint": True, "cont": True},
    {"arch_id": "E7_E2_SlidingMod_Joint_Cont", "kind": "shared", "mode": "E2_sliding_mod", "coord": "dyn_range", "joint": True, "cont": True},
    {"arch_id": "E8_D3_Fixed4x4_Joint_Cont", "kind": "shared", "mode": "D3_fixed_4x4", "coord": "per_mip_rot", "joint": True, "cont": True},
    {"arch_id": "A2_FullIndepDec_Joint_Cont", "kind": "shared", "mode": "A2_sliding_indep", "coord": "per_mip_rot", "joint": True, "cont": True},
    {"arch_id": "B0_Dual_6x6_6x6_Joint_Cont", "kind": "dual", "b0": "6x6", "b1": "6x6", "coord": "even_odd_rot", "joint": True, "cont": True},
    {"arch_id": "B1_Dual_8x6_6x6_Joint_Cont", "kind": "dual", "b0": "8x6", "b1": "6x6", "coord": "even_odd_rot", "joint": True, "cont": True},
    {"arch_id": "B4_Dual_8x5_8x6_Joint_Cont", "kind": "dual", "b0": "8x5", "b1": "8x6", "coord": "even_odd_rot", "joint": True, "cont": True},
]


def run_task8_full_ablation(
    cfg: EXP008Config,
    *,
    materials: Sequence[str],
    size: int = 256,
    seeds: Sequence[int] = (0,),
    phase: str = "phase1",
    alt_rounds: int = 2,
    skip_existing: bool = True,
) -> pd.DataFrame:
    out_csv = exp008_reports_dir() / "task8_full_ablation.csv"
    fail_csv = exp008_reports_dir() / "failures.csv"
    done = load_completed_keys(out_csv, ["phase", "material", "size", "seed", "arch_id"]) if skip_existing else set()
    cache = get_astc_cache(cfg)
    tp = _train_params_for_size(cfg, size)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    c6 = OfficialASTCCodec(block="6x6", quality=cfg.astc_quality)

    for mat_name in materials:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        for seed in seeds:
            for sp in TASK8_SPECS:
                key = (phase, mat_name, str(size), str(seed), sp["arch_id"])
                if key in done:
                    continue
                try:
                    if sp["kind"] == "dual":
                        model = DualTexMultiscaleFNTCModel(
                            size, size, mat.num_channels, (size, size), (max(1, size // 2), max(1, size // 2)),
                            activation="affine", seed=seed,
                        )
                        codecs = [
                            OfficialASTCCodec(block=sp["b0"], quality=cfg.astc_quality),
                            OfficialASTCCodec(block=sp["b1"], quality=cfg.astc_quality),
                        ]
                        acct = model.byte_accounting(sp["b0"], sp["b1"], max_trained_mip=model.max_mip, max_evaluated_mip=4)
                    else:
                        model = SharedMipFNTCModel(size, size, mat.num_channels, mode=sp["mode"], seed=seed)
                        codecs = [c6]
                        acct = model.byte_accounting("6x6", max_trained_mip=model.max_mip, max_evaluated_mip=4)

                    tr = train_multiscale_joint(
                        model, mat, steps=tp["steps"], samples_per_step=tp["samples_per_step"],
                        lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], lr_mod=tp["lr_mod"],
                        lr_min_ratio=tp["lr_min_ratio"], cont_lod_train=sp["cont"], seed=seed, device=dev,
                    )
                    pipe = run_full_astc_pipeline(
                        model, mat, codecs, cache, coord_mode=sp["coord"],
                        use_joint_astc=sp["joint"], alt_rounds=alt_rounds if sp["joint"] else 0,
                        cont_lod_train=sp["cont"], seed=seed,
                    )
                    rec = _flatten_pipeline_record(
                        task="task8_full_ablation", phase=phase, mat=mat, seed=seed,
                        arch_id=sp["arch_id"], model=model, acct=acct, train_info=tr, pipe_res=pipe,
                        extra={
                            "ab_fixed_role": ("D1" in sp["arch_id"] or "D2" in sp["arch_id"] or "D3" in sp["arch_id"]),
                            "ab_lod_mod": ("Mod" in sp["arch_id"] or "4x4" in sp["arch_id"]),
                            "ab_joint_astc": bool(sp["joint"]),
                            "ab_cont_train": bool(sp["cont"]),
                        },
                    )
                    append_row_csv(out_csv, rec)
                except Exception as exc:
                    log_failure_csv(fail_csv, "task8", {"phase": phase, "material": mat_name, "size": size, "arch_id": sp["arch_id"]}, exc)
    return pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()


# --------------------------------------------------------------------------------------
# Task 9: Extended Multi-Scale & RD Frontier Exploration (9.1 - 9.5)
# --------------------------------------------------------------------------------------

def build_task9_specs(ref_size: int) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    # 9.1 Sampling Scales (piecewise trilinear)
    for tag, offs in (
        ("9.1_scale_0_1", (0.0, 1.0)),
        ("9.1_scale_0_2", (0.0, 2.0)),
        ("9.1_scale_0_1.25", (0.0, 1.25)),
        ("9.1_scale_0_1.5", (0.0, 1.5)),
        ("9.1_scale_0_1.75", (0.0, 1.75)),
        ("9.1_scale_0_1_2", (0.0, 1.0, 2.0)),
        ("9.1_scale_0_1_3", (0.0, 1.0, 3.0)),
        ("9.1_scale_0_2_4", (0.0, 2.0, 4.0)),
    ):
        mode = "A3_3mip" if len(offs) == 3 else "D2_fixed_mod"
        specs.append({
            "arch_id": tag, "group": "9.1_scales", "kind": "shared", "mode": mode,
            "res": ref_size, "block": "6x6", "scale_offsets": offs, "uv_phase": None,
            "learn_uv": False, "aux_grid": None, "aux_chain": None, "coord": "per_mip_rot" if mode == "D2_fixed_mod" else "global_rot",
        })

    # 9.2 UV Phase Staggering (Intel 2025 inspired)
    for tag, uv_off, learn_uv in (
        ("9.2_uv_0_0", ((0.0, 0.0), (0.0, 0.0)), False),
        ("9.2_uv_0_0.5", ((0.0, 0.0), (0.5, 0.5)), False),
        ("9.2_uv_0_0.25", ((0.0, 0.0), (0.25, 0.25)), False),
        ("9.2_uv_sym0.25", ((0.25, -0.25), (-0.25, 0.25)), False),
        ("9.2_uv_learnable", ((0.0, 0.0), (0.25, 0.25)), True),
    ):
        specs.append({
            "arch_id": tag, "group": "9.2_uv_phase", "kind": "shared", "mode": "D2_fixed_mod",
            "res": ref_size, "block": "6x6", "scale_offsets": None, "uv_phase": uv_off,
            "learn_uv": learn_uv, "aux_grid": None, "aux_chain": None, "coord": "per_mip_rot",
        })

    # 9.3 Grouped Sharing (NVIDIA NTC-style pair grouping)
    specs.append({
        "arch_id": "9.3_grouped_G2", "group": "9.3_grouped", "kind": "shared", "mode": "G2_grouped",
        "res": ref_size, "block": "6x6", "scale_offsets": None, "uv_phase": None,
        "learn_uv": False, "aux_grid": None, "aux_chain": None, "coord": "even_odd_rot",
    })

    # 9.4 Partial Sharing + Auxiliary 128^2 (or R/4) grid / chain
    aux_r = max(16, ref_size // 4)
    specs.append({
        "arch_id": "9.4_D2_aux_grid_R4", "group": "9.4_aux", "kind": "shared", "mode": "D2_fixed_mod",
        "res": ref_size, "block": "6x6", "scale_offsets": None, "uv_phase": None,
        "learn_uv": False, "aux_grid": (aux_r, aux_r), "aux_chain": None, "coord": "per_mip_rot",
    })
    specs.append({
        "arch_id": "9.4_D2_aux_chain_R4", "group": "9.4_aux", "kind": "shared", "mode": "D2_fixed_mod",
        "res": ref_size, "block": "6x6", "scale_offsets": None, "uv_phase": None,
        "learn_uv": False, "aux_grid": None, "aux_chain": (aux_r, aux_r), "coord": "per_mip_rot",
    })

    # 9.5 Lower Top Resolutions vs Matched-Budget Re-optimized Dual-Texture Baselines
    # Ratios relative to 512 so it scales seamlessly to 256 (Phase 1) and 512 (Phase 2)!
    r480 = int(round(ref_size * 480.0 / 512.0))
    r448 = int(round(ref_size * 448.0 / 512.0))
    r384 = int(round(ref_size * 384.0 / 512.0))
    r256 = max(16, ref_size // 2)

    for tag, res_t, blk in (
        ("9.5_D2_1.00R_6x6", ref_size, "6x6"),
        ("9.5_D2_0.94R_6x6", r480, "6x6"),
        ("9.5_D2_0.875R_6x6", r448, "6x6"),
        ("9.5_D2_0.75R_6x6", r384, "6x6"),
        ("9.5_D2_0.75R_6x5", r384, "6x5"),
        ("9.5_D2_0.75R_5x5", r384, "5x5"),
    ):
        specs.append({
            "arch_id": tag, "group": "9.5_rd_shared", "kind": "shared", "mode": "D2_fixed_mod",
            "res": res_t, "block": blk, "scale_offsets": None, "uv_phase": None,
            "learn_uv": False, "aux_grid": None, "aux_chain": None, "coord": "per_mip_rot",
        })

    # 9.5b Full-Resolution 1.00R G2_Grouped across ASTC block footprints (2.73 - 4.34 bpp)
    for tag, blk in (
        ("9.5_G2_1.00R_8x5", "8x5"),
        ("9.5_G2_1.00R_8x6", "8x6"),
        ("9.5_G2_1.00R_8x8", "8x8"),
    ):
        specs.append({
            "arch_id": tag, "group": "9.5_rd_g2", "kind": "shared", "mode": "G2_grouped",
            "res": ref_size, "block": blk, "scale_offsets": None, "uv_phase": None,
            "learn_uv": False, "aux_grid": None, "aux_chain": None, "coord": "even_odd_rot",
        })

    # Matched-budget Dual-Texture Pareto rivals covering ~89KB .. ~198KB
    for tag, r0, r1, b0, b1 in (
        ("9.5_Dual_1R_0.5R_6x6_6x6", ref_size, r256, "6x6", "6x6"),
        ("9.5_Dual_1R_0.5R_8x6_6x6", ref_size, r256, "8x6", "6x6"),
        ("9.5_Dual_0.75R_0.5R_6x5_6x5", r384, r256, "6x5", "6x5"),
        ("9.5_Dual_0.75R_0.5R_6x6_6x6", r384, r256, "6x6", "6x6"),
        ("9.5_Dual_1R_0.5R_8x8_8x8", ref_size, r256, "8x8", "8x8"),
        ("9.5_Dual_1R_0.5R_8x8_6x6", ref_size, r256, "8x8", "6x6"),
    ):
        specs.append({
            "arch_id": tag, "group": "9.5_rd_dual", "kind": "dual",
            "r0": r0, "r1": r1, "b0": b0, "b1": b1,
        })
    return specs


def run_task9_exploration(
    cfg: EXP008Config,
    *,
    materials: Sequence[str],
    size: int = 256,
    seed: int = 0,
    phase: str = "phase1",
    groups_filter: Optional[Sequence[str]] = None,
    alt_rounds: int = 2,
    skip_existing: bool = True,
) -> pd.DataFrame:
    out_csv = exp008_reports_dir() / "task9_rd_frontier.csv"
    fail_csv = exp008_reports_dir() / "failures.csv"
    done = load_completed_keys(out_csv, ["phase", "material", "size", "seed", "arch_id"]) if skip_existing else set()
    cache = get_astc_cache(cfg)
    tp = _train_params_for_size(cfg, size)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    specs = build_task9_specs(size)
    if groups_filter is not None:
        gset = set(groups_filter)
        specs = [s for s in specs if s["group"] in gset]

    for mat_name in materials:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        for sp in specs:
            key = (phase, mat_name, str(size), str(seed), sp["arch_id"])
            if key in done:
                continue
            try:
                if sp["kind"] == "dual":
                    model = DualTexMultiscaleFNTCModel(
                        size, size, mat.num_channels, (sp["r0"], sp["r0"]), (sp["r1"], sp["r1"]),
                        activation="affine", seed=seed,
                    )
                    codecs = [
                        OfficialASTCCodec(block=sp["b0"], quality=cfg.astc_quality),
                        OfficialASTCCodec(block=sp["b1"], quality=cfg.astc_quality),
                    ]
                    coord_m = "even_odd_rot"
                    acct = model.byte_accounting(sp["b0"], sp["b1"], max_trained_mip=model.max_mip, max_evaluated_mip=4)
                else:
                    bmode = "clamp_last" if sp["mode"] in ("D1_fixed", "D1_bias", "D1_scalar", "D2_fixed_mod", "D3_fixed_4x4", "G2_grouped") else "zero"
                    model = SharedMipFNTCModel(
                        sp["res"], sp["res"], mat.num_channels, mode=sp["mode"],
                        boundary_mode=bmode,
                        scale_offsets=sp["scale_offsets"], uv_phase_offsets=sp["uv_phase"],
                        learnable_uv_phase=sp["learn_uv"], aux_grid_res=sp["aux_grid"],
                        aux_chain_res=sp["aux_chain"], seed=seed,
                    )
                    c_main = OfficialASTCCodec(block=sp["block"], quality=cfg.astc_quality)
                    codecs = [c_main]
                    coord_m = sp["coord"]
                    acct = model.byte_accounting(
                        sp["block"], ref_height=size, ref_width=size,
                        max_trained_mip=model.max_mip, max_evaluated_mip=4,
                    )

                cont_flag = bool(sp["group"] == "9.1_scales")
                tr = train_multiscale_joint(
                    model, mat, steps=tp["steps"], samples_per_step=tp["samples_per_step"],
                    lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], lr_mod=tp["lr_mod"],
                    lr_min_ratio=tp["lr_min_ratio"], cont_lod_train=cont_flag, seed=seed, device=dev,
                )
                pipe = run_full_astc_pipeline(
                    model, mat, codecs, cache, coord_mode=coord_m,
                    use_joint_astc=True, alt_rounds=alt_rounds, cont_lod_train=cont_flag, seed=seed,
                )
                rec = _flatten_pipeline_record(
                    task="task9_exploration", phase=phase, mat=mat, seed=seed,
                    arch_id=sp["arch_id"], model=model, acct=acct, train_info=tr, pipe_res=pipe,
                    extra={"explore_group": sp["group"], "cont_train": cont_flag},
                )
                append_row_csv(out_csv, rec)
            except Exception as exc:
                log_failure_csv(fail_csv, "task9", {"phase": phase, "material": mat_name, "size": size, "arch_id": sp["arch_id"]}, exc)
    return pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()


# --------------------------------------------------------------------------------------
# Phase 3 & Phase 4 Final Multi-Material Validation + Checkpoint/Visual Export
# --------------------------------------------------------------------------------------

FINAL_CANDIDATES: List[Dict[str, Any]] = [
    {"arch_id": "B0_Dual_6x6_6x6", "kind": "dual", "b0": "6x6", "b1": "6x6", "r0": 1.0, "r1": 0.5, "act": "affine", "coord": "even_odd_rot", "cont": False},
    {"arch_id": "B1_Dual_8x6_6x6", "kind": "dual", "b0": "8x6", "b1": "6x6", "r0": 1.0, "r1": 0.5, "act": "affine", "coord": "even_odd_rot", "cont": False},
    {"arch_id": "B4_Dual_8x5_8x6", "kind": "dual", "b0": "8x5", "b1": "8x6", "r0": 1.0, "r1": 0.5, "act": "affine", "coord": "even_odd_rot", "cont": False},
    {"arch_id": "A1_Sliding_6x6", "kind": "shared", "mode": "A1_sliding", "block": "6x6", "res_mult": 1.0, "boundary": "zero", "coord": "global_rot", "cont": False},
    {"arch_id": "D1_FixedRole_6x6", "kind": "shared", "mode": "D1_fixed", "block": "6x6", "res_mult": 1.0, "boundary": "zero", "coord": "even_odd_rot", "cont": False},
    {"arch_id": "D1_Bias_6x6", "kind": "shared", "mode": "D1_bias", "block": "6x6", "res_mult": 1.0, "boundary": "clamp_last", "coord": "even_odd_rot", "cont": False},
    {"arch_id": "D2_FixedMod_6x6", "kind": "shared", "mode": "D2_fixed_mod", "block": "6x6", "res_mult": 1.0, "boundary": "clamp_last", "coord": "per_mip_rot", "cont": False},
    {"arch_id": "G2_Grouped_6x6", "kind": "shared", "mode": "G2_grouped", "block": "6x6", "res_mult": 1.0, "boundary": "clamp_last", "coord": "even_odd_rot", "cont": False},
    {"arch_id": "D3_Fixed4x4_6x6", "kind": "shared", "mode": "D3_fixed_4x4", "block": "6x6", "res_mult": 1.0, "boundary": "clamp_last", "coord": "per_mip_rot", "cont": False},
]


def _save_visual_comparison(
    mat: MaterialSet,
    models_by_name: Dict[str, torch.nn.Module],
    out_dir: Path,
) -> None:
    """Save zoomed crops and error heatmaps comparing finalists vs GT (Albedo, Normal, Specular Render)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = mat.height, mat.width
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uv = make_texel_center_uvs(h, w, device=dev)

    names = list(models_by_name.keys())
    preds: Dict[str, np.ndarray] = {}
    renders: Dict[str, np.ndarray] = {}
    gt_render = render_pbr_cook_torrance(mat, mat.tensor, view_dir=(0.0, -0.45, 0.893), light_dir=(0.0, 0.45, 0.893))

    for k, m in models_by_name.items():
        m = m.to(dev).eval()
        with torch.no_grad():
            p = m.forward_lod(uv, 0.0, mat, apply_clamp=True, normalize_normal=True).view(h, w, mat.num_channels).cpu().numpy()
        preds[k] = p
        renders[k] = render_pbr_cook_torrance(mat, p, view_dir=(0.0, -0.45, 0.893), light_dir=(0.0, 0.45, 0.893))

    # Zoomed crop centered at quarter region (most detailed 128x128 patch)
    cs = min(128, h // 2)
    y0, x0 = h // 4, w // 4
    n_cols = 1 + len(names)
    fig, axes = plt.subplots(4, n_cols, figsize=(3.2 * n_cols, 12.0), dpi=140)
    cols = [("GT", mat.tensor, gt_render)] + [(n, preds[n], renders[n]) for n in names]

    for ci, (cname, t_arr, r_arr) in enumerate(cols):
        alb = np.clip(t_arr[y0 : y0 + cs, x0 : x0 + cs, 0:3], 0.0, 1.0)
        nrm = np.clip(t_arr[y0 : y0 + cs, x0 : x0 + cs, 3:6], 0.0, 1.0)
        rnd = np.clip(r_arr[y0 : y0 + cs, x0 : x0 + cs, :], 0.0, 1.0)
        err = np.mean(np.abs(t_arr[y0 : y0 + cs, x0 : x0 + cs, :] - mat.tensor[y0 : y0 + cs, x0 : x0 + cs, :]), axis=-1)

        axes[0, ci].imshow(alb)
        axes[0, ci].set_title(f"{cname}\nAlbedo Crop", fontsize=9)
        axes[1, ci].imshow(nrm)
        axes[1, ci].set_title("Normal Crop", fontsize=9)
        axes[2, ci].imshow(rnd)
        axes[2, ci].set_title("Specular PBR", fontsize=9)
        axes[3, ci].imshow(err, cmap="inferno", vmin=0.0, vmax=0.12)
        axes[3, ci].set_title(f"Abs Error (MAE={err.mean():.4f})", fontsize=9)
        for ri in range(4):
            axes[ri, ci].axis("off")

    fig.suptitle(f"EXP-008 Qualitative Crop & Error Comparison: {mat.name} ({h}x{w})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / f"vis_{mat.name}_{h}.png", dpi=150)
    plt.close(fig)


def run_final_validation(
    cfg: EXP008Config,
    *,
    materials: Sequence[str],
    size: int = 512,
    seeds: Sequence[int] = (0, 1, 2),
    phase: str = "phase3",
    candidates: Optional[Sequence[Dict[str, Any]]] = None,
    alt_rounds: int = 2,
    save_visuals: bool = True,
    skip_existing: bool = True,
) -> pd.DataFrame:
    out_csv = exp008_reports_dir() / "final_validation.csv"
    fail_csv = exp008_reports_dir() / "failures.csv"
    done = load_completed_keys(out_csv, ["phase", "material", "size", "seed", "arch_id"]) if skip_existing else set()

    cache = get_astc_cache(cfg)
    tp = _train_params_for_size(cfg, size)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cand_list = list(candidates) if candidates is not None else FINAL_CANDIDATES
    ckpt_root = exp008_root(cfg) / "final_models"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    vis_mats = set(cfg.phase1_materials[:3])

    for mat_name in materials:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        mat_grp = "core" if mat_name in cfg.core_materials else "unseen"
        vis_models: Dict[str, torch.nn.Module] = {}

        for seed in seeds:
            for sp in cand_list:
                key = (phase, mat_name, str(size), str(seed), sp["arch_id"])
                if key in done:
                    continue
                try:
                    if sp["kind"] == "dual":
                        r0 = max(16, int(round(size * sp["r0"])))
                        r1 = max(16, int(round(size * sp["r1"])))
                        model = DualTexMultiscaleFNTCModel(
                            size, size, mat.num_channels, (r0, r0), (r1, r1),
                            activation=sp.get("act", "affine"), seed=seed,
                        )
                        codecs = [
                            OfficialASTCCodec(block=sp["b0"], quality=cfg.astc_quality),
                            OfficialASTCCodec(block=sp["b1"], quality=cfg.astc_quality),
                        ]
                        acct = model.byte_accounting(sp["b0"], sp["b1"], max_trained_mip=model.max_mip, max_evaluated_mip=4)
                    else:
                        rm = max(16, int(round(size * sp.get("res_mult", 1.0))))
                        model = SharedMipFNTCModel(
                            rm, rm, mat.num_channels, mode=sp["mode"],
                            boundary_mode=sp.get("boundary", "zero"), seed=seed,
                        )
                        codecs = [OfficialASTCCodec(block=sp["block"], quality=cfg.astc_quality)]
                        acct = model.byte_accounting(
                            sp["block"], ref_height=size, ref_width=size,
                            max_trained_mip=model.max_mip, max_evaluated_mip=4,
                        )

                    tr = train_multiscale_joint(
                        model, mat, steps=tp["steps"], samples_per_step=tp["samples_per_step"],
                        lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], lr_mod=tp["lr_mod"],
                        lr_min_ratio=tp["lr_min_ratio"], cont_lod_train=sp["cont"], seed=seed, device=dev,
                    )
                    pipe = run_full_astc_pipeline(
                        model, mat, codecs, cache, coord_mode=sp["coord"],
                        use_joint_astc=True, alt_rounds=alt_rounds, cont_lod_train=sp["cont"], seed=seed,
                    )
                    rec = _flatten_pipeline_record(
                        task="final_validation", phase=phase, mat=mat, seed=seed,
                        arch_id=sp["arch_id"], model=model, acct=acct, train_info=tr, pipe_res=pipe,
                        extra={"material_group": mat_grp},
                    )
                    append_row_csv(out_csv, rec)

                    # Save compact final state dict for seed 0
                    if seed == seeds[0]:
                        torch.save(model.state_dict(), ckpt_root / f"{phase}_{mat_name}_sz{size}_{sp['arch_id']}_s{seed}.pt")
                        if mat_name in vis_mats and sp["arch_id"] in (
                            "B0_Dual_6x6_6x6", "B1_Dual_8x6_6x6", "A1_Sliding_6x6", "D1_FixedRole_6x6", "D1_Bias_6x6", "D2_FixedMod_6x6", "G2_Grouped_6x6", "D3_Fixed4x4_6x6"
                        ):
                            vis_models[sp["arch_id"]] = model.cpu()
                except Exception as exc:
                    log_failure_csv(fail_csv, "final_val", {"phase": phase, "material": mat_name, "size": size, "seed": seed, "arch_id": sp["arch_id"]}, exc)

        if save_visuals and len(vis_models) >= 2:
            _save_visual_comparison(mat, vis_models, exp008_reports_dir() / "visualizations")

    return pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()


def compute_paired_bootstrap_summary(
    df: pd.DataFrame,
    *,
    baseline_id: str = "B1_Dual_8x6_6x6",
    reference_b0_id: str = "B0_Dual_6x6_6x6",
    n_boot: int = 10000,
    seed: int = 0,
) -> pd.DataFrame:
    """Compute paired diffs vs B1 & B0, worst-case material delta, and 10,000-sample paired bootstrap 95% CIs."""
    if df.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    keys = ["phase", "material", "size", "seed"]
    base_b1 = df[df["arch_id"] == baseline_id].set_index(keys)
    base_b0 = df[df["arch_id"] == reference_b0_id].set_index(keys)
    rows: List[Dict[str, Any]] = []

    for arch_id, grp in df.groupby("arch_id"):
        g_idx = grp.set_index(keys)
        common_b1 = g_idx.index.intersection(base_b1.index)
        common_b0 = g_idx.index.intersection(base_b0.index)

        rec: Dict[str, Any] = {
            "arch_id": str(arch_id),
            "n_runs": len(grp),
            "bpp_full_mip": float(grp["bpp_full_mip_runtime"].mean()),
            "total_bytes": float(grp["total_runtime_bytes_fp16"].mean()),
            "savings_vs_b0_pct": float(grp["savings_vs_b0_pct"].mean()),
            "lod0_psnr_mean": float(grp["astc_final_lod0_psnr"].mean()),
            "lod0_psnr_std": float(grp["astc_final_lod0_psnr"].std()),
            "mean_int_psnr": float(grp["astc_final_mean_int_psnr"].mean()),
            "mean_cont_psnr": float(grp["astc_final_mean_cont_psnr"].mean()),
            "render_mean_psnr": float(grp["render_mean_psnr"].mean()),
            "normal_ang_mean": float(grp["astc_final_normal_ang_mean"].mean()),
        }

        for ref_tag, ref_df, common in (("vs_B1", base_b1, common_b1), ("vs_B0", base_b0, common_b0)):
            if len(common) == 0:
                continue
            d_lod0 = (g_idx.loc[common, "astc_final_lod0_psnr"] - ref_df.loc[common, "astc_final_lod0_psnr"]).to_numpy()
            d_int = (g_idx.loc[common, "astc_final_mean_int_psnr"] - ref_df.loc[common, "astc_final_mean_int_psnr"]).to_numpy()
            d_cont = (g_idx.loc[common, "astc_final_mean_cont_psnr"] - ref_df.loc[common, "astc_final_mean_cont_psnr"]).to_numpy()

            # Per-material mean diff for worst-case material tracking
            mat_series = (g_idx.loc[common, "astc_final_lod0_psnr"] - ref_df.loc[common, "astc_final_lod0_psnr"]).groupby(level="material").mean()
            worst_mat = str(mat_series.idxmin())
            worst_val = float(mat_series.min())

            # Bootstrap CI over paired runs
            n_c = len(d_lod0)
            boot_means = np.empty(n_boot, dtype=np.float64)
            for bi in range(n_boot):
                idx = rng.integers(0, n_c, size=n_c)
                boot_means[bi] = float(np.mean(d_lod0[idx]))
            ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

            rec[f"delta_lod0_{ref_tag}_mean"] = float(np.mean(d_lod0))
            rec[f"delta_lod0_{ref_tag}_std"] = float(np.std(d_lod0))
            rec[f"delta_lod0_{ref_tag}_ci95_lo"] = float(ci_lo)
            rec[f"delta_lod0_{ref_tag}_ci95_hi"] = float(ci_hi)
            rec[f"delta_int_{ref_tag}_mean"] = float(np.mean(d_int))
            rec[f"delta_cont_{ref_tag}_mean"] = float(np.mean(d_cont))
            rec[f"worst_mat_{ref_tag}"] = worst_mat
            rec[f"worst_delta_{ref_tag}"] = worst_val
        rows.append(rec)

    return pd.DataFrame(rows)
