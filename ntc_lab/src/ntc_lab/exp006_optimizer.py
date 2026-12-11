"""EXP-006 Tasks 8 & 9: Automatic FNTC Optimizer (`Fast`/`Balanced`/`MaxQ`) & Extended Validation."""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .codecs.astc_aware import (
    apply_latent_basis_transform,
    compute_global_channel_weights,
    decode_grids_with_decoder,
    fine_tune_decoder_post_astc,
    train_fntc_regularized,
)
from .codecs.astc_codec import OfficialASTCCodec, expected_astc_payload_bytes
from .data.pbr import MaterialSet, load_pbr_material
from .exp005_rd_filtering import (
    collect_direct_astc_frontier,
    compute_pareto_frontier,
)
from .exp006_alternating import run_alternating_astc_decoder_opt
from .exp006_astc_block_opt import refine_legal_astc_blocks
from .exp006_baseline import (
    ASTCEncodeCache,
    EXP006Config,
    compute_unified_byte_accounting,
    evaluate_pbr_all_psnrs,
    get_or_train_m0_checkpoint,
    get_or_train_m2_checkpoint,
)
from .exp006_res_budget import FlexibleResFNTCModel
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCModel,
    _export_decoder_npz,
    uint8_to_feature_np,
)


@dataclass
class FNTCOptimizerBudget:
    """User-facing engineering specification for the automatic FNTC Optimizer (Task 9)."""

    target_bpp: Optional[float] = 4.5
    target_psnr: Optional[float] = None
    max_decoder_macs: int = 80
    max_offline_seconds: float = 120.0
    enable_full_mip_chain: bool = False
    preset: Literal["fast", "balanced", "max_quality"] = "balanced"
    astc_quality: str = "medium"


@dataclass
class FNTCOptimizationPlan:
    preset_tier: str
    grid0_scale: float
    grid1_scale: float
    block0: str
    block1: str
    decoder_type: str
    latent_transform: str
    endpoint_reg_weight: float
    candidate_strategy: str
    alternating_iters: int
    block_param_refine: bool
    expected_feature_bpp: float


def _bpp_for_res_block(s0: float, s1: float, b0: str, b1: str) -> float:
    bx0, by0 = [int(x) for x in b0.lower().split("x")]
    bx1, by1 = [int(x) for x in b1.lower().split("x")]
    return (s0 * s0) * (128.0 / float(bx0 * by0)) + (s1 * s1) * (128.0 / float(bx1 * by1))


def select_optimal_fntc_plan(
    mat: MaterialSet,
    budget: FNTCOptimizerBudget,
) -> FNTCOptimizationPlan:
    """Material-adaptive automatic configuration selector driven by spatial complexity & budget."""
    # Measure material spatial high-frequency complexity vs smoothness
    grad_e = float(np.mean(np.diff(mat.tensor, axis=0) ** 2) + np.mean(np.diff(mat.tensor, axis=1) ** 2))
    is_high_freq = grad_e > 0.0025

    tier = str(budget.preset)
    target_bpp = float(budget.target_bpp) if budget.target_bpp is not None else 4.5
    if budget.target_psnr is not None:
        # Map target quality hint to empirical target bpp bracket
        tp = float(budget.target_psnr)
        target_bpp = 2.6 if tp < 30.0 else (4.6 if tp < 33.5 else (7.3 if tp < 36.0 else 10.0))

    # Candidate resolution & asymmetric ASTC block pairs informed by Task 1 & Task 2 Pareto laws:
    # - < 2.3 bpp: (0.50R, 0.25R) with fine ASTC blocks beats full-res coarse ASTC by +0.5..+1.1 dB
    # - 2.3..10.3 bpp: (1.00R, 0.50R) & high-freq (1.00R, 0.25R) strictly dominate intermediate 0.75R grids
    # - > 10.3 bpp: upgrade Grid 1 to 0.75R / 1.00R after hitting 4x4 block limit
    if target_bpp < 2.3:
        res_pool = [(0.5, 0.25), (0.75, 0.5), (1.0, 0.5)]
    elif target_bpp <= 10.3:
        res_pool = [(1.0, 0.5), (1.0, 0.25)] if is_high_freq else [(1.0, 0.5)]
    else:
        res_pool = [(1.0, 0.75), (1.0, 1.0), (1.0, 0.5)]
    blocks = ["4x4", "5x4", "5x5", "6x5", "6x6", "8x5", "8x6", "8x8", "10x8", "12x12"]

    best_score = float("inf")
    best_cfg: Tuple[float, float, str, str, float] = (1.0, 0.5, "6x6", "6x6", 4.5)
    for s0, s1 in res_pool:
        for b0 in blocks:
            for b1 in blocks:
                bx0, by0 = [int(x) for x in b0.split("x")]
                bx1, by1 = [int(x) for x in b1.split("x")]
                # Keep Grid 0 at >= equal block density vs Grid 1 (unless smooth material near symmetric)
                if bx0 * by0 > bx1 * by1:
                    continue
                bpp_est = _bpp_for_res_block(s0, s1, b0, b1)
                if bpp_est > target_bpp + 0.15:
                    continue
                gap = max(0.0, target_bpp - bpp_est)
                grid0_share = ((s0 * s0) * (128.0 / (bx0 * by0))) / max(bpp_est, 1e-6)
                pref_share = 0.84 if is_high_freq else 0.78
                # Avoid extreme Grid 1 starvation (> 3.0x coarser block area)
                asym_pen = 0.12 * max(0.0, (bx1 * by1) / float(bx0 * by0) - 2.6)
                res_pen = 0.08 if (abs(s1 - 0.25) < 1e-6 and target_bpp >= 2.3 and target_bpp < 6.5) else 0.0
                score = gap + 0.55 * abs(grid0_share - pref_share) + asym_pen + res_pen
                if score < best_score:
                    best_score = score
                    best_cfg = (s0, s1, b0, b1, bpp_est)

    s0, s1, b0, b1, est_bpp = best_cfg
    dec_type = "hard_swish"
    if budget.max_decoder_macs < 64 and mat.num_channels * 8 > budget.max_decoder_macs:
        dec_type = "hard_swish"

    if tier == "fast" or budget.max_offline_seconds <= 15.0:
        return FNTCOptimizationPlan(
            preset_tier="fast", grid0_scale=s0, grid1_scale=s1, block0=b0, block1=b1,
            decoder_type=dec_type, latent_transform="decoder_metric_rotation",
            endpoint_reg_weight=0.05, candidate_strategy="single_jac_cw",
            alternating_iters=0, block_param_refine=False, expected_feature_bpp=est_bpp,
        )
    if tier == "balanced" or budget.max_offline_seconds <= 90.0:
        return FNTCOptimizationPlan(
            preset_tier="balanced", grid0_scale=s0, grid1_scale=s1, block0=b0, block1=b1,
            decoder_type=dec_type, latent_transform="decoder_metric_rotation",
            endpoint_reg_weight=0.05, candidate_strategy="keep_history_best",
            alternating_iters=4, block_param_refine=False, expected_feature_bpp=est_bpp,
        )
    return FNTCOptimizationPlan(
        preset_tier="max_quality", grid0_scale=s0, grid1_scale=s1, block0=b0, block1=b1,
        decoder_type=dec_type, latent_transform="givens_coord_descent",
        endpoint_reg_weight=0.05, candidate_strategy="high_error_region",
        alternating_iters=8, block_param_refine=True, expected_feature_bpp=est_bpp,
    )


def optimize_fntc_asset(
    cfg: EXP006Config,
    mat: MaterialSet,
    budget: FNTCOptimizerBudget,
    out_dir: Path,
    *,
    seed: int = 0,
    cache: Optional[ASTCEncodeCache] = None,
    plan_override: Optional[FNTCOptimizationPlan] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """End-to-end automatic FNTC Optimizer returning legal ASTC textures, decoder, metrics & storage."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_total0 = time.perf_counter()

    plan = plan_override if plan_override is not None else select_optimal_fntc_plan(mat, budget)
    codec = OfficialASTCCodec(quality=budget.astc_quality)
    if cache is None:
        cache = ASTCEncodeCache(cache_dir=out_dir.parent / "_opt_astc_cache", quality=budget.astc_quality)

    sz = mat.height
    # Reuse M2 checkpoint when on standard (1.0, 0.5) or (1.0, 1.0) grids, else train FlexibleResFNTCModel
    if abs(plan.grid0_scale - 1.0) < 1e-6 and abs(plan.grid1_scale - 0.5) < 1e-6:
        m2_mod, _ = get_or_train_m2_checkpoint(cfg, mat, "performance", "6x6", seed)
    elif abs(plan.grid0_scale - 1.0) < 1e-6 and abs(plan.grid1_scale - 1.0) < 1e-6:
        m2_mod, _ = get_or_train_m2_checkpoint(cfg, mat, "quality", "6x6", seed)
    else:
        r0 = (max(8, int(round(sz * plan.grid0_scale))), max(8, int(round(sz * plan.grid0_scale))))
        r1 = (max(8, int(round(sz * plan.grid1_scale))), max(8, int(round(sz * plan.grid1_scale))))
        spec = cfg.train_spec_for_size(sz, device=device)
        m2_mod = FlexibleResFNTCModel(sz, mat.width, mat.num_channels, r0, r1, activation="hard_swish", seed=seed)
        train_fntc_regularized(m2_mod, mat, spec, reg_type="endpoint_fit", reg_weight=plan.endpoint_reg_weight, reg_block=plan.block0, seed=seed)
        m2_mod = m2_mod.cpu().eval()

    if plan.latent_transform == "givens_coord_descent":
        from .exp006_latent_opt import optimize_latent_givens_coord_descent
        dec_d, g0_d, g1_d, _ = optimize_latent_givens_coord_descent(
            m2_mod.decoder, m2_mod.grids[0].detach().numpy(), m2_mod.grids[1].detach().numpy(),
            mat, block0=plan.block0, block1=plan.block1, cache=cache, codec=codec, device=device,
        )
    else:
        dec_d, g0_d, g1_d, _ = apply_latent_basis_transform(
            m2_mod.decoder, m2_mod.grids[0].detach().numpy(), m2_mod.grids[1].detach().numpy(),
            method="decoder_metric_rotation", mat=mat, device=device,
        )

    if plan.alternating_iters <= 0:
        # Fast tier: single-shot Jacobian -cw + quick 300-step FT
        cw_i = compute_global_channel_weights(dec_d, g0_d, g1_d, mat=mat, device=device)
        g0_a, raw0, _ = cache.encode_and_decode(g0_d, block=plan.block0, cw=cw_i["cw0"], astc_codec=codec)
        g1_a, raw1, _ = cache.encode_and_decode(g1_d, block=plan.block1, cw=cw_i["cw1"], astc_codec=codec)
        dec_best, _ = fine_tune_decoder_post_astc(dec_d, g0_a, g1_a, mat, steps=350, seed=seed, device=device)
    else:
        dec_best, alt_res = run_alternating_astc_decoder_opt(
            dec_d, g0_d, g1_d, mat, out_dir / "_alt_tmp",
            block0=plan.block0, block1=plan.block1, quality=budget.astc_quality,
            max_iters=plan.alternating_iters, record_iters=(plan.alternating_iters,),
            strategy=plan.candidate_strategy, ft_steps_per_round=400,
            patience=3, seed=seed, cache=cache, astc_codec=codec, device=device,
        )
        raw0 = Path(alt_res["p0_path"]).read_bytes()
        raw1 = Path(alt_res["p1_path"]).read_bytes()

        if plan.block_param_refine and plan.block0 == plan.block1 and abs(plan.grid0_scale - 1.0) < 1e-6:
            r0_b, r1_b, b_info = refine_legal_astc_blocks(
                dec_best, raw0, raw1, mat, block=plan.block0,
                opt_endpoints=True, opt_weights=True, opt_modes=True,
                top_k_frac=0.20, astc_codec=codec, device=device,
            )
            if b_info["accepted"]:
                raw0, raw1 = r0_b, r1_b
                c0_v = OfficialASTCCodec(block=plan.block0, quality=budget.astc_quality, astcenc_path=codec.executable)
                c1_v = OfficialASTCCodec(block=plan.block1, quality=budget.astc_quality, astcenc_path=codec.executable)
                tmp0, tmp1 = out_dir / "_v0.astc", out_dir / "_v1.astc"
                tmp0.write_bytes(raw0)
                tmp1.write_bytes(raw1)
                u0v, _ = c0_v.decode_file_to_rgba(tmp0, color_profile="linear")
                u1v, _ = c1_v.decode_file_to_rgba(tmp1, color_profile="linear")
                dec_best, _ = fine_tune_decoder_post_astc(
                    dec_best,
                    uint8_to_feature_np(u0v, DEFAULT_QUANT_SPEC, dequant_mode="official"),
                    uint8_to_feature_np(u1v, DEFAULT_QUANT_SPEC, dequant_mode="official"),
                    mat, steps=350, seed=seed + 13, device=device,
                )
                tmp0.unlink(missing_ok=True)
                tmp1.unlink(missing_ok=True)

    p0_final = out_dir / "grid0.astc"
    p1_final = out_dir / "grid1.astc"
    p0_final.write_bytes(raw0)
    p1_final.write_bytes(raw1)
    dec_path = out_dir / "decoder.npz"
    dec_bytes = _export_decoder_npz(dec_best, dec_path)

    # Independent official decode + verification
    c0_ver = OfficialASTCCodec(block=plan.block0, quality=budget.astc_quality, astcenc_path=codec.executable)
    c1_ver = OfficialASTCCodec(block=plan.block1, quality=budget.astc_quality, astcenc_path=codec.executable)
    u0_d, _ = c0_ver.decode_file_to_rgba(p0_final, color_profile="linear")
    u1_d, _ = c1_ver.decode_file_to_rgba(p1_final, color_profile="linear")
    g0_d_f = uint8_to_feature_np(u0_d, DEFAULT_QUANT_SPEC, dequant_mode="official")
    g1_d_f = uint8_to_feature_np(u1_d, DEFAULT_QUANT_SPEC, dequant_mode="official")
    recon = decode_grids_with_decoder(dec_best, g0_d_f, g1_d_f, sz, mat.width, device=device)

    ev = evaluate_pbr_all_psnrs(mat, recon, compute_ssim=True, with_render=True)
    bf = compute_unified_byte_accounting(
        astc_path0=p0_final, astc_path1=p1_final,
        decoder_stats=dec_best.complexity_stats(),
        decoder_file_bytes=dec_bytes, metadata_bytes=0,
        num_pixels=mat.num_pixels, extra_files=[dec_path],
    )
    dt_total = time.perf_counter() - t_total0
    report = {
        "material": mat.name,
        "size": sz,
        "seed": seed,
        "plan": asdict(plan),
        "total_opt_seconds": float(dt_total),
        **ev, **bf,
    }
    (out_dir / "optimizer_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def run_task8_9_extended_validation(
    cfg: EXP006Config,
    root: Path,
    *,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 8 & 9 Extended Validation (§13):
      - All 6 EXP-005 materials x 3 seeds (`0,1,2`) at `512^2` across M0, M6, and EXP-006 Balanced/MaxQ + Asymmetric RD points.
      - All 6 EXP-005 materials at `1024^2` (`seed 0`).
      - All 3 Unseen held-out materials (`wood_098`, `leather_037`, `composite_planks037a`) at `512^2` (`seeds 0,1,2`).
      - Full Direct ASTC baseline Pareto frontier across `512^2` & `1024^2` + unseen materials!
    """
    t8_dir = root / "task8_9_validation"
    t8_dir.mkdir(parents=True, exist_ok=True)
    ext_csv = t8_dir / "extended_validation_all.csv"
    preset_csv = t8_dir / "optimizer_presets_bench.csv"
    direct_csv = t8_dir / "direct_astc_all_materials.csv"

    if skip_existing and ext_csv.exists() and preset_csv.exists() and direct_csv.exists():
        return {"ext_csv": str(ext_csv), "preset_csv": str(preset_csv), "direct_csv": str(direct_csv)}

    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=root / "_astc_cache", quality=cfg.astc_quality)

    # 1) Direct ASTC baseline across all 9 materials (512^2) + 6 EXP-005 materials (1024^2)
    direct_rows: List[Dict[str, Any]] = []
    for sz, mlist in [(512, cfg.all_materials + cfg.unseen_materials), (1024, cfg.all_materials)]:
        for mn in mlist:
            mat = load_pbr_material(mn, size=sz, pbr_root=pbr_root, seed=cfg.data_seed)
            d_rows = collect_direct_astc_frontier(
                [mat], blocks=("4x4", "5x4", "5x5", "6x5", "6x6", "8x5", "8x8", "10x10", "12x12"), quality=cfg.astc_quality,
            )
            direct_rows.extend(d_rows)
    pd.DataFrame(direct_rows).to_csv(direct_csv, index=False)

    # 2) Preset Benchmark (`fast`, `balanced`, `max_quality`) across target bpps on 6+3 materials
    preset_rows: List[Dict[str, Any]] = []
    for mn in cfg.phase1_materials + cfg.unseen_materials:
        mat = load_pbr_material(mn, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        is_unseen = mn in cfg.unseen_materials
        for target_bpp in (2.5, 4.5, 7.2):
            for preset in ("fast", "balanced", "max_quality"):
                rep = optimize_fntc_asset(
                    cfg, mat, FNTCOptimizerBudget(target_bpp=target_bpp, preset=preset),
                    t8_dir / "presets" / f"{mn}_b{target_bpp}_{preset}", seed=0, cache=cache, device=device,
                )
                p_dict = rep.pop("plan")
                preset_rows.append({
                    "material_group": "unseen" if is_unseen else "core",
                    "target_bpp": target_bpp, "preset": preset,
                    "plan_res": f"{p_dict['grid0_scale']:.2f}R/{p_dict['grid1_scale']:.2f}R",
                    "plan_blocks": f"{p_dict['block0']}/{p_dict['block1']}",
                    **rep,
                })
    pd.DataFrame(preset_rows).to_csv(preset_csv, index=False)

    # 3) Main Extended Validation Matrix:
    #    - 6 core materials x 3 seeds x (512 perf_8x8, perf_6x6, qual_6x6) comparing M0 vs M6 vs EXP-006 (Balanced Alt+Asym)
    #    - 3 unseen materials x 3 seeds x (512 perf_8x8, perf_6x6) comparing M0 vs M6 vs EXP-006
    #    - 6 core materials at 1024^2 (seed 0) perf_6x6 comparing M0 vs M6 vs EXP-006
    val_rows: List[Dict[str, Any]] = []

    def _run_triplet(mat: MaterialSet, preset: str, b0: str, b1: str, seed: int, tag_group: str) -> None:
        sz = mat.height
        # M0 baseline
        m0_mod, _ = get_or_train_m0_checkpoint(cfg, mat, preset, seed)
        g0_0, g1_0 = m0_mod.grids[0].detach().numpy(), m0_mod.grids[1].detach().numpy()
        g0_0a, raw0_0, _ = cache.encode_and_decode(g0_0, block=b0, astc_codec=codec)
        g1_0a, raw1_0, _ = cache.encode_and_decode(g1_0, block=b1, astc_codec=codec)
        rec0 = decode_grids_with_decoder(m0_mod.decoder, g0_0a, g1_0a, sz, sz, device=device)
        ev0 = evaluate_pbr_all_psnrs(mat, rec0, compute_ssim=True, with_render=True)
        bf0 = compute_unified_byte_accounting(
            raw_bytes0=raw0_0, raw_bytes1=raw1_0, decoder_stats=m0_mod.decoder.complexity_stats(),
            decoder_file_bytes=m0_mod.decoder.complexity_stats()["decoder_bytes_fp32"],
            metadata_bytes=0, num_pixels=mat.num_pixels,
        )
        val_rows.append({"group": tag_group, "config": f"{preset}_{sz}_{b0}_{b1}", "method": "M0", "material": mat.name, "size": sz, "seed": seed, **ev0, **bf0})

        # M6 (iter=1 fixed candidate + FT)
        m2_mod, _ = get_or_train_m2_checkpoint(cfg, mat, preset, b0, seed)
        dec_d, g0_d, g1_d, _ = apply_latent_basis_transform(
            m2_mod.decoder, m2_mod.grids[0].detach().numpy(), m2_mod.grids[1].detach().numpy(),
            method="decoder_metric_rotation", mat=mat, device=device,
        )
        from .exp006_baseline import build_candidate_pool_for_grids, select_blocks_from_pools
        pinfo = build_candidate_pool_for_grids(
            dec_d, g0_d, g1_d, mat, block0=b0, block1=b1, quality=cfg.astc_quality,
            num_candidates=11, cache=cache, astc_codec=codec, device=device,
        )
        sel = select_blocks_from_pools(
            dec_d, g0_d, g1_d, mat, pinfo["cands0"], pinfo["cands1"],
            M_blk0=pinfo["M_blk0"], M_blk1=pinfo["M_blk1"], block0=b0, block1=b1,
            selection_mode="material_true", device=device,
        )
        dec_m6, _ = fine_tune_decoder_post_astc(dec_d, sel["g0_comp"], sel["g1_comp"], mat, steps=800, seed=seed, device=device)
        m6_dir = t8_dir / "assets" / f"{mat.name}_{sz}_{preset}_{b0}_{b1}_s{seed}" / "M6"
        m6_dir.mkdir(parents=True, exist_ok=True)
        (m6_dir / "grid0.astc").write_bytes(sel["raw0"])
        (m6_dir / "grid1.astc").write_bytes(sel["raw1"])
        dec_b6 = _export_decoder_npz(dec_m6, m6_dir / "decoder.npz")
        rec6 = decode_grids_with_decoder(dec_m6, sel["g0_comp"], sel["g1_comp"], sz, sz, device=device)
        ev6 = evaluate_pbr_all_psnrs(mat, rec6, compute_ssim=True, with_render=True)
        bf6 = compute_unified_byte_accounting(
            astc_path0=m6_dir / "grid0.astc", astc_path1=m6_dir / "grid1.astc",
            decoder_stats=dec_m6.complexity_stats(), decoder_file_bytes=dec_b6,
            metadata_bytes=0, num_pixels=mat.num_pixels, extra_files=[m6_dir / "decoder.npz"],
        )
        val_rows.append({"group": tag_group, "config": f"{preset}_{sz}_{b0}_{b1}", "method": "M6", "material": mat.name, "size": sz, "seed": seed, **ev6, **bf6})

        # EXP-006 Alternating (4 rounds keep_history_best)
        plan_e6 = FNTCOptimizationPlan(
            preset_tier="balanced",
            grid0_scale=1.0,
            grid1_scale=(1.0 if preset == "quality" else 0.5),
            block0=b0, block1=b1, decoder_type="hard_swish",
            latent_transform="decoder_metric_rotation", endpoint_reg_weight=0.05,
            candidate_strategy="keep_history_best", alternating_iters=4,
            block_param_refine=False, expected_feature_bpp=bf6["bpp_feature_only"],
        )
        rep6 = optimize_fntc_asset(
            cfg, mat, FNTCOptimizerBudget(preset="balanced"),
            t8_dir / "assets" / f"{mat.name}_{sz}_{preset}_{b0}_{b1}_s{seed}" / "EXP006",
            seed=seed, cache=cache, plan_override=plan_e6, device=device,
        )
        rep6.pop("plan", None)
        val_rows.append({"group": tag_group, "config": f"{preset}_{sz}_{b0}_{b1}", "method": "EXP006_Alt", "material": mat.name, "size": sz, "seed": seed, **rep6})

    # Core 6 materials x 3 seeds (512^2)
    for mn in cfg.all_materials:
        mat512 = load_pbr_material(mn, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        for seed in cfg.seeds:
            _run_triplet(mat512, "performance", "8x8", "8x8", seed, "core_512")
            _run_triplet(mat512, "performance", "6x6", "6x6", seed, "core_512")
            _run_triplet(mat512, "quality", "6x6", "6x6", seed, "core_512")
            # Asymmetric equal-budget partner to perf 6x6 (~4.5 bpp): 5x5 + 10x8 (~4.22 bpp)!
            _run_triplet(mat512, "performance", "5x5", "10x8", seed, "core_512_asym")

        # 1024^2 seed 0
        mat1024 = load_pbr_material(mn, size=1024, pbr_root=pbr_root, seed=cfg.data_seed)
        _run_triplet(mat1024, "performance", "6x6", "6x6", 0, "core_1024")
        pd.DataFrame(val_rows).to_csv(t8_dir / "extended_validation_partial.csv", index=False)
        print(f"[task8_9] Finished core validation (512 s0..2 + 1024) for {mn} (total rows={len(val_rows)})", flush=True)

    # Unseen 3 materials x 3 seeds (512^2)
    for mn in cfg.unseen_materials:
        mat_u = load_pbr_material(mn, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        for seed in cfg.seeds:
            _run_triplet(mat_u, "performance", "8x8", "8x8", seed, "unseen_512")
            _run_triplet(mat_u, "performance", "6x6", "6x6", seed, "unseen_512")
            _run_triplet(mat_u, "performance", "5x5", "10x8", seed, "unseen_512_asym")
        pd.DataFrame(val_rows).to_csv(t8_dir / "extended_validation_partial.csv", index=False)
        print(f"[task8_9] Finished unseen validation (512 s0..2) for {mn} (total rows={len(val_rows)})", flush=True)

    pd.DataFrame(val_rows).to_csv(ext_csv, index=False)
    return {"ext_csv": str(ext_csv), "preset_csv": str(preset_csv), "direct_csv": str(direct_csv)}
