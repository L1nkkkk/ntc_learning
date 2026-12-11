"""EXP-007 Tasks 8 & 9: E0-E5 Pipeline Matrix, Strict-Budget Optimizer, and Full 6+3 x 3-Seed Validation."""

from __future__ import annotations

import copy
import math
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .codecs.astc_aware import (
    decode_grids_with_decoder,
    fine_tune_decoder_post_astc,
    train_fntc_regularized,
)
from .codecs.astc_codec import OfficialASTCCodec
from .data.pbr import MaterialSet, load_pbr_material
from .exp005_rd_filtering import collect_direct_astc_frontier, compute_astc_mip_chain_payload_bytes
from .exp006_alternating import run_alternating_astc_decoder_opt
from .exp006_astc_block_opt import refine_legal_astc_blocks
from .exp006_baseline import (
    ASTCEncodeCache,
    build_candidate_pool_for_grids,
    compute_unified_byte_accounting,
    evaluate_pbr_all_psnrs,
    select_blocks_from_pools,
)
from .exp006_decoders import FlexibleDecoder, FlexibleDecoderFNTCModel
from .exp007_baseline import (
    EXP007Config,
    _rotate_flex_model,
    exp007_reports_dir,
    exp007_root,
    get_or_train_affine_checkpoint,
)
from .exp007_native_param import (
    ASTCNativeDualGridModel,
    LegalASTCNativeGrid,
    build_curated_legal_mode_bank,
    eval_native_model_continuous_and_legal,
    reselect_best_legal_modes_vectorized,
    train_native_dual_grid_model,
)
from .exp007_reg_losses import train_compression_aware_variant
from .exp007_semantics import SemanticFNTCModel, _encode_eval_semantic_astc, _train_semantic_model
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCDecoder,
    _export_decoder_npz,
    make_texel_center_uvs,
    sample_bilinear_repeat,
    uint8_to_feature_np,
)


# --------------------------------------------------------------------------------------
# 1. Task 8: E0..E5 Systematic Ablation Matrix (Native x Semantics x Comp-Aware Loss)
# --------------------------------------------------------------------------------------

def _eval_free_affine_with_m6_or_alt(
    model: FlexibleDecoderFNTCModel,
    mat: MaterialSet,
    out_dir: Path,
    *,
    block0: str,
    block1: str,
    opt_iters: int,
    codec: OfficialASTCCodec,
    cache: ASTCEncodeCache,
    device: str = "cuda",
) -> Tuple[Dict[str, Any], float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    g0, g1 = model.grids[0].detach().numpy(), model.grids[1].detach().numpy()
    dec_d, g0_d, g1_d = _rotate_flex_model(model.decoder, g0, g1, mat, device=device)
    dec_fd = FNTCDecoder(8, mat.num_channels, activation="affine")
    with torch.no_grad():
        dec_fd.linear.weight.copy_(dec_d.linear.weight)
        dec_fd.linear.bias.copy_(dec_d.linear.bias)

    t0 = time.perf_counter()
    if opt_iters <= 1:
        pinfo = build_candidate_pool_for_grids(
            dec_fd, g0_d, g1_d, mat, block0=block0, block1=block1,
            quality=codec.quality, num_candidates=11, cache=cache, astc_codec=codec, device=device,
        )
        sel = select_blocks_from_pools(
            dec_fd, g0_d, g1_d, mat, pinfo["cands0"], pinfo["cands1"],
            M_blk0=pinfo["M_blk0"], M_blk1=pinfo["M_blk1"], block0=block0, block1=block1,
            selection_mode="material_true", device=device,
        )
        dec_ft, _ = fine_tune_decoder_post_astc(dec_fd, sel["g0_comp"], sel["g1_comp"], mat, steps=600, seed=0, device=device)
        p0, p1 = out_dir / "grid0.astc", out_dir / "grid1.astc"
        p0.write_bytes(sel["raw0"]); p1.write_bytes(sel["raw1"])
        g0_f, g1_f = sel["g0_comp"], sel["g1_comp"]
        dec_b = _export_decoder_npz(dec_ft, out_dir / "decoder.npz")
        dec_fin = dec_ft
    else:
        dec_fin, alt_res = run_alternating_astc_decoder_opt(
            dec_fd, g0_d, g1_d, mat, out_dir,
            block0=block0, block1=block1, quality=codec.quality,
            max_iters=opt_iters, strategy="keep_history_best", ft_steps_per_round=400,
            patience=max(2, opt_iters), seed=0, cache=cache, astc_codec=codec, device=device,
        )
        p0, p1 = Path(alt_res["p0_path"]), Path(alt_res["p1_path"])
        dec_b = Path(alt_res["dec_path"]).stat().st_size
        c0_v = OfficialASTCCodec(block=block0, quality=codec.quality, astcenc_path=codec.executable)
        c1_v = OfficialASTCCodec(block=block1, quality=codec.quality, astcenc_path=codec.executable)
        u0, _ = c0_v.decode_file_to_rgba(p0, color_profile="linear")
        u1, _ = c1_v.decode_file_to_rgba(p1, color_profile="linear")
        g0_f = uint8_to_feature_np(u0, DEFAULT_QUANT_SPEC, dequant_mode="official")
        g1_f = uint8_to_feature_np(u1, DEFAULT_QUANT_SPEC, dequant_mode="official")
    opt_s = float(time.perf_counter() - t0)

    rec = decode_grids_with_decoder(dec_fin, g0_f, g1_f, mat.height, mat.width, device=device)
    ev = evaluate_pbr_all_psnrs(mat, rec, compute_ssim=True, with_render=True)
    bf = compute_unified_byte_accounting(
        astc_path0=p0, astc_path1=p1,
        decoder_stats=dec_fin.complexity_stats(),
        decoder_file_bytes=dec_b, metadata_bytes=0,
        num_pixels=mat.num_pixels, extra_files=[out_dir / "decoder.npz"],
    )
    return {**ev, **bf}, opt_s


def run_task8_e0_to_e5_matrix(
    cfg: EXP007Config,
    *,
    materials: Optional[Sequence[str]] = None,
    size: int = 512,
    block: str = "6x6",
    best_r_strategy: str = "R5_late_quant",
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 8: Compare E0..E5 (Native Block x Semantics x Comp-Aware Training) cleanly on Phase 1 trio."""
    rep_dir = exp007_reports_dir()
    out_csv = rep_dir / f"task8_e0_e5_matrix_sz{size}_{block}.csv"
    if skip_existing and out_csv.exists():
        return {"e0_e5_csv": str(out_csv)}

    mats = list(materials) if materials is not None else list(cfg.phase1_materials)
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=Path(cfg.exp006_root) / "_astc_cache", quality=cfg.astc_quality)
    run_dir = exp007_root(cfg) / f"task8_e0_e5_sz{size}_{block}"
    bx, by = [int(x) for x in block.lower().split("x")]
    bank = build_curated_legal_mode_bank(bx, by)
    rows: List[Dict[str, Any]] = []
    steps_base = int(cfg.train_spec_for_size(size).steps)

    for mn in mats:
        mat = load_pbr_material(mn, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        const_map: Dict[int, float] = {}
        for m in mat.maps:
            if m.name in ("albedo", "normal"):
                continue
            sl = mat.tensor[..., m.start_ch]
            if float(np.std(sl)) < 0.01:
                const_map[m.start_ch] = float(np.mean(sl))

        # E0: Free Grid + S0 + Orig M2 + Alt4
        m_e0, _, tr_e0 = get_or_train_affine_checkpoint(cfg, mat, "performance", block, seed=0, variant="A_affine")
        ev_e0, opt_e0 = _eval_free_affine_with_m6_or_alt(
            m_e0, mat, run_dir / f"{mn}_E0", block0=block, block1=block, opt_iters=4, codec=codec, cache=cache, device=device,
        )
        rows.append({
            "material": mn, "method": "E0_Free_S0_M2", "native_block": False, "semantics": False,
            "comp_aware_loss": "M2_endpoint_fit", "runtime_tier": "fixed_runtime",
            "train_seconds": tr_e0, "offline_opt_seconds": opt_e0, **ev_e0,
        })

        # E1: Native Block (Track C progressive -> N3 legal) + S0 + Base training
        g0_e0, g1_e0 = m_e0.grids[0].detach().numpy(), m_e0.grids[1].detach().numpy()
        dec_d0, g0_d0, g1_d0 = _rotate_flex_model(m_e0.decoder, g0_e0, g1_e0, mat, device=device)
        ng0_e1 = reselect_best_legal_modes_vectorized(LegalASTCNativeGrid.from_uniform_mode(g0_d0.shape[0], g0_d0.shape[1], bx, by, bank[0]), g0_d0, bank)
        ng1_e1 = reselect_best_legal_modes_vectorized(LegalASTCNativeGrid.from_uniform_mode(g1_d0.shape[0], g1_d0.shape[1], bx, by, bank[0]), g1_d0, bank)
        mod_e1 = ASTCNativeDualGridModel(size, size, ng0_e1, ng1_e1, dec_d0, use_quant_ste=True)
        t_n1 = time.perf_counter()
        mod_e1, ti_e1 = train_native_dual_grid_model(mod_e1, mat, steps=1200, lr_grid=0.005, seed=0, device=device)
        ev_e1 = eval_native_model_continuous_and_legal(mod_e1, mat, run_dir / f"{mn}_E1", astc_codec=codec, ft_steps_after_export=400, device=device)
        rows.append({
            "material": mn, "method": "E1_Native_S0_Base", "native_block": True, "semantics": False,
            "comp_aware_loss": "Base_STE", "runtime_tier": "fixed_runtime",
            "train_seconds": tr_e0 + ti_e1["train_seconds"], "offline_opt_seconds": float(time.perf_counter() - t_n1) - ti_e1["train_seconds"], **ev_e1,
        })

        # E2: Free Grid + Best Semantics (S1 NormalXY + S4 Const) + Orig M2
        mod_e2 = SemanticFNTCModel(mat, res0=(size, size), res1=(size // 2, size // 2), normal_mode="xy", color_mode="srgb", const_channels=const_map, seed=0)
        mod_e2, tr_e2 = _train_semantic_model(mod_e2, mat, steps=steps_base, reg_block=block, property_loss_mode="standard", seed=0, device=device)
        t_o2 = time.perf_counter()
        ev_e2 = _encode_eval_semantic_astc(mod_e2, mat, run_dir / f"{mn}_E2", block0=block, block1=block, codec=codec, cache=cache, device=device)
        rows.append({
            "material": mn, "method": "E2_Free_S1XY_M2", "native_block": False, "semantics": True,
            "comp_aware_loss": "M2_endpoint_fit", "runtime_tier": "extra_scalar_ops",
            "train_seconds": tr_e2, "offline_opt_seconds": float(time.perf_counter() - t_o2), **ev_e2,
        })

        # E3: Free Grid + S0 + New Compression-Aware Training (`best_r_strategy` from Task 5)
        mod_e3, tr3_i = train_compression_aware_variant(
            mat, strategy=best_r_strategy, block=block, decoder_variant="A_affine",
            steps=steps_base, seed=0, codec=codec, cache=cache, device=device,
        )
        ev_e3, opt_e3 = _eval_free_affine_with_m6_or_alt(
            mod_e3, mat, run_dir / f"{mn}_E3", block0=block, block1=block, opt_iters=4, codec=codec, cache=cache, device=device,
        )
        rows.append({
            "material": mn, "method": f"E3_Free_S0_{best_r_strategy}", "native_block": False, "semantics": False,
            "comp_aware_loss": best_r_strategy, "runtime_tier": "fixed_runtime",
            "train_seconds": tr3_i["train_seconds"], "offline_opt_seconds": opt_e3, **ev_e3,
        })

        # E4: Native Block + S0 + New Compression-Aware Warm-Start (`mod_e3` -> Track B/C legal N3 joint STE refine!)
        g0_e3, g1_e3 = mod_e3.grids[0].detach().numpy(), mod_e3.grids[1].detach().numpy()
        dec_d3, g0_d3, g1_d3 = _rotate_flex_model(mod_e3.decoder, g0_e3, g1_e3, mat, device=device)
        ng0_e4 = reselect_best_legal_modes_vectorized(LegalASTCNativeGrid.from_uniform_mode(g0_d3.shape[0], g0_d3.shape[1], bx, by, bank[0]), g0_d3, bank)
        ng1_e4 = reselect_best_legal_modes_vectorized(LegalASTCNativeGrid.from_uniform_mode(g1_d3.shape[0], g1_d3.shape[1], bx, by, bank[0]), g1_d3, bank)
        mod_e4 = ASTCNativeDualGridModel(size, size, ng0_e4, ng1_e4, dec_d3, use_quant_ste=True)
        t_n4 = time.perf_counter()
        mod_e4, ti_e4 = train_native_dual_grid_model(mod_e4, mat, steps=1200, lr_grid=0.005, seed=0, device=device)
        ev_e4 = eval_native_model_continuous_and_legal(mod_e4, mat, run_dir / f"{mn}_E4", astc_codec=codec, ft_steps_after_export=400, device=device)
        rows.append({
            "material": mn, "method": f"E4_Native_S0_{best_r_strategy}", "native_block": True, "semantics": False,
            "comp_aware_loss": best_r_strategy, "runtime_tier": "fixed_runtime",
            "train_seconds": tr3_i["train_seconds"] + ti_e4["train_seconds"], "offline_opt_seconds": float(time.perf_counter() - t_n4) - ti_e4["train_seconds"], **ev_e4,
        })

        # E5: Native Block + Best Semantics (S1 NormalXY + S4 Const) + Late-QAT Progressive Strategy
        mod_e5_f = SemanticFNTCModel(mat, res0=(size, size), res1=(size // 2, size // 2), normal_mode="xy", color_mode="srgb", const_channels=const_map, seed=0)
        mod_e5_f, tr_e5 = _train_semantic_model(mod_e5_f, mat, steps=steps_base, reg_block=block, property_loss_mode="standard", seed=0, device=device)
        mod_e5_f.fold_color_transform_into_affine()
        g0_e5, g1_e5 = mod_e5_f.grids[0].detach().numpy(), mod_e5_f.grids[1].detach().numpy()
        ng0_e5 = reselect_best_legal_modes_vectorized(LegalASTCNativeGrid.from_uniform_mode(g0_e5.shape[0], g0_e5.shape[1], bx, by, bank[0]), g0_e5, bank)
        ng1_e5 = reselect_best_legal_modes_vectorized(LegalASTCNativeGrid.from_uniform_mode(g1_e5.shape[0], g1_e5.shape[1], bx, by, bank[0]), g1_e5, bank)
        # Joint STE training of LegalASTCNativeGrid + Semantic Affine Decoder in semantic output space
        from .fntc_train import compute_fntc_loss_weights
        dev_t = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        ng0_e5, ng1_e5 = ng0_e5.to(dev_t), ng1_e5.to(dev_t)
        dec_e5_s = copy.deepcopy(mod_e5_f).to(dev_t)
        dec_e5_s.grids = torch.nn.ParameterList([])
        dec_e5_s.train()
        opt_e5 = torch.optim.Adam([
            {"params": list(ng0_e5.parameters()) + list(ng1_e5.parameters()), "lr": 0.006},
            {"params": list(dec_e5_s.decoder.parameters()), "lr": 0.004},
        ])
        uv_all_e5 = make_texel_center_uvs(size, size, device=dev_t)
        gt_all_e5 = torch.from_numpy(mat.tensor.astype(np.float32)).to(dev_t).reshape(-1, mat.num_channels)
        lw_e5 = compute_fntc_loss_weights(mat).to(dev_t).view(1, mat.num_channels)
        t_n5 = time.perf_counter()
        for _st in range(1000):
            opt_e5.zero_grad(set_to_none=True)
            idx_e5 = torch.randint(0, size * size, (16384,), device=dev_t)
            uv_b5 = uv_all_e5[idx_e5]
            g0_r5 = ng0_e5.reconstruct_grid(quantize_ste=True)
            g1_r5 = ng1_e5.reconstruct_grid(quantize_ste=True)
            z5 = torch.cat([
                g0_r5.reshape(-1, 4)[idx_e5],
                sample_bilinear_repeat(g1_r5, uv_b5, use_grid_sample=True),
            ], dim=-1)
            out5 = dec_e5_s.reconstruct_material_from_raw(dec_e5_s.decoder(z5))
            l5 = torch.mean(((out5 - gt_all_e5[idx_e5]) ** 2) * lw_e5)
            l5.backward()
            opt_e5.step()
            ng0_e5.post_step_clamp()
            ng1_e5.post_step_clamp()
        ti_e5_s = float(time.perf_counter() - t_n5)
        e5_dir = run_dir / f"{mn}_E5"
        e5_dir.mkdir(parents=True, exist_ok=True)
        raw0_e5, g0_l5 = ng0_e5.cpu().export_legal_astc_bytes(astc_codec=codec)
        raw1_e5, g1_l5 = ng1_e5.cpu().export_legal_astc_bytes(astc_codec=codec)
        (e5_dir / "grid0.astc").write_bytes(raw0_e5)
        (e5_dir / "grid1.astc").write_bytes(raw1_e5)
        t_o5 = time.perf_counter()
        with torch.no_grad():
            z5_f = torch.cat([
                torch.from_numpy(g0_l5).to(dev_t).reshape(-1, 4),
                sample_bilinear_repeat(torch.from_numpy(g1_l5).to(dev_t), uv_all_e5, use_grid_sample=True),
            ], dim=-1)
        opt_ft5 = torch.optim.Adam(dec_e5_s.decoder.parameters(), lr=0.005)
        for _ in range(400):
            opt_ft5.zero_grad(set_to_none=True)
            om5 = dec_e5_s.reconstruct_material_from_raw(dec_e5_s.decoder(z5_f))
            torch.mean(((om5 - gt_all_e5) ** 2) * lw_e5).backward()
            opt_ft5.step()
        dec_e5_s.eval()
        with torch.no_grad():
            rec5 = dec_e5_s.reconstruct_material_from_raw(dec_e5_s.decoder(z5_f)).reshape(size, size, mat.num_channels).cpu().numpy()
        dec_e5_p = e5_dir / "decoder.npz"
        dec5_b = _export_decoder_npz(dec_e5_s.decoder, dec_e5_p)
        ev_e5_m = evaluate_pbr_all_psnrs(mat, rec5, compute_ssim=True, with_render=True)
        ex5 = dec_e5_s.extra_runtime_ops_and_meta()
        bf_e5 = compute_unified_byte_accounting(
            astc_path0=e5_dir / "grid0.astc", astc_path1=e5_dir / "grid1.astc",
            decoder_stats=ex5, decoder_file_bytes=dec5_b,
            metadata_bytes=ex5["metadata_bytes"], num_pixels=mat.num_pixels, extra_files=[dec_e5_p],
        )
        bf_e5.update({"decoder_extra_scalar_ops": ex5["decoder_extra_scalar_ops"], "texture_fetches": 2})
        rows.append({
            "material": mn, "method": f"E5_Native_Semantics_{best_r_strategy}", "native_block": True, "semantics": True,
            "comp_aware_loss": best_r_strategy, "runtime_tier": "extra_scalar_ops",
            "train_seconds": tr_e5 + ti_e5_s, "offline_opt_seconds": float(time.perf_counter() - t_o5), **ev_e5_m, **bf_e5,
        })
        print(f"[task8 matrix] {mn}: E0={ev_e0['channel_weighted_psnr']:.3f}, E1={ev_e1['channel_weighted_psnr']:.3f}, E2={ev_e2['channel_weighted_psnr']:.3f}, E3={ev_e3['channel_weighted_psnr']:.3f}, E4={ev_e4['channel_weighted_psnr']:.3f}, E5={ev_e5_m['channel_weighted_psnr']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return {"e0_e5_csv": str(out_csv)}


# --------------------------------------------------------------------------------------
# 2. Task 8 Strict-Budget Automatic FNTC / Direct-ASTC Optimizer (No Silent Overshoot!)
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class StrictOptimizationBudget:
    max_runtime_bytes: Optional[int] = None
    max_package_bytes: Optional[int] = None
    max_mip_chain_bytes: Optional[int] = None
    max_decoder_macs: Optional[int] = None
    max_offline_seconds: Optional[float] = None
    allow_extra_scalar_ops: bool = True
    allow_single_tex: bool = True


@dataclass(frozen=True)
class OptimizerCandidateSpec:
    codec_family: str          # "Direct_ASTC_Packed" | "FNTC_1Tex_Affine" | "FNTC_2Tex_Affine"
    n_textures: int
    r0_scale: float
    r1_scale: Optional[float]
    block0: str
    block1: Optional[str]
    decoder_arch: str          # "none" | "affine" | "hard_swish"
    semantic_mode: str         # "S0" | "S4_xy_pca_const"
    param_mode: str            # "direct" | "free_m4_alt" | "native_ste"
    opt_tier: str              # "fast" | "balanced" | "max_quality"
    est_offline_seconds: float
    runtime_tier: str          # "fixed_runtime" | "reduced_fetch_alu" | "extra_scalar_ops"


def _astc_payload_bytes(w: int, h: int, block: str) -> int:
    bx, by = [int(x) for x in block.lower().split("x")]
    return math.ceil(w / bx) * math.ceil(h / by) * 16


def build_optimizer_candidate_space() -> List[OptimizerCandidateSpec]:
    """Enumerate all candidate plans across Direct ASTC, 1-Tex 4D FNTC, and 2-Tex 8D Asymmetric FNTC."""
    cands: List[OptimizerCandidateSpec] = []
    # Direct ASTC Packed candidates
    for blk in ("12x12", "10x10", "8x8", "6x6", "5x5", "4x4"):
        cands.append(OptimizerCandidateSpec("Direct_ASTC_Packed", 3, 1.0, None, blk, None, "none", "S0", "direct", "fast", 2.0, "reduced_fetch_alu"))
    # 1-Texture 4D Affine FNTC (Reduced TMU fetch + half MACs!)
    for r0, blk in ((0.50, "10x10"), (0.50, "8x8"), (0.50, "6x6"), (1.0, "12x12"), (1.0, "8x8"), (1.0, "6x6"), (1.0, "5x5")):
        cands.append(OptimizerCandidateSpec("FNTC_1Tex_Affine", 1, r0, None, blk, None, "affine", "S0", "free_m4_alt", "fast", 4.0, "reduced_fetch_alu"))
        cands.append(OptimizerCandidateSpec("FNTC_1Tex_Affine", 1, r0, None, blk, None, "affine", "S4_xy_pca_const", "free_m4_alt", "balanced", 6.0, "extra_scalar_ops"))
    # 2-Texture 8D Asymmetric FNTC (Fixed runtime arch, M4-D + Alt4/BlockOpt)
    configs_2tex = [
        (0.50, 0.25, "12x12", "12x12"),
        (0.50, 0.25, "10x10", "10x10"),
        (0.50, 0.25, "8x8", "8x8"),
        (0.50, 0.50, "10x10", "10x10"),
        (0.50, 0.25, "6x6", "6x6"),
        (0.50, 0.50, "8x8", "8x8"),
        (1.00, 0.50, "10x10", "10x10"),
        (1.00, 0.25, "8x8", "8x8"),
        (1.00, 0.50, "8x8", "10x10"),
        (1.00, 0.50, "8x8", "8x8"),
        (1.00, 0.25, "6x6", "6x6"),
        (1.00, 0.50, "6x6", "8x8"),
        (1.00, 0.50, "6x6", "6x6"),
        (1.00, 0.50, "5x5", "6x6"),
        (1.00, 0.50, "5x5", "5x5"),
        (1.00, 0.50, "5x4", "6x6"),
        (1.00, 0.50, "5x4", "5x4"),
        (1.00, 0.50, "4x4", "5x4"),
    ]
    for r0, r1, b0, b1 in configs_2tex:
        cands.append(OptimizerCandidateSpec("FNTC_2Tex_Affine", 2, r0, r1, b0, b1, "affine", "S0", "free_m4_alt", "fast", 5.0, "fixed_runtime"))
        cands.append(OptimizerCandidateSpec("FNTC_2Tex_Affine", 2, r0, r1, b0, b1, "affine", "S0", "free_m4_alt", "balanced", 12.0, "fixed_runtime"))
        cands.append(OptimizerCandidateSpec("FNTC_2Tex_Affine", 2, r0, r1, b0, b1, "affine", "S0", "free_m4_alt", "max_quality", 25.0, "fixed_runtime"))
    # Tier-3 (extra_scalar_ops): S1_NormalXY (+5 ALU ops, +0.35 dB) on primary 2-tex FNTC points
    for r0, r1, b0, b1, tier_opt, sec in (
        (0.50, 0.25, "6x6", "6x6", "fast", 6.0),
        (1.00, 0.50, "8x8", "8x8", "max_quality", 26.0),
        (1.00, 0.50, "6x6", "6x6", "max_quality", 27.0),
    ):
        cands.append(OptimizerCandidateSpec("FNTC_2Tex_Affine", 2, r0, r1, b0, b1, "affine", "S1_xy", "free_m4_alt", tier_opt, sec, "extra_scalar_ops"))
    return cands


def compute_exact_candidate_footprints(
    spec: OptimizerCandidateSpec,
    mat: MaterialSet,
) -> Dict[str, int]:
    """Compute exact runtime bytes, package bytes, mip-chain bytes, and decoder MACs BEFORE running."""
    h, w, c_out = mat.height, mat.width, mat.num_channels
    if spec.codec_family == "Direct_ASTC_Packed":
        n_tex = 2 + math.ceil(max(0, len(mat.maps) - 2) / 4)
        pay = n_tex * _astc_payload_bytes(w, h, spec.block0)
        pkg = pay + n_tex * 16
        mip = n_tex * compute_astc_mip_chain_payload_bytes(w, h, spec.block0)
        return {
            "runtime_bytes_fp16": pay, "runtime_bytes_fp32": pay,
            "package_bytes": pkg, "mip_chain_bytes": mip,
            "decoder_macs": 0, "n_textures": n_tex,
        }

    r0_h, r0_w = max(8, int(round(h * spec.r0_scale))), max(8, int(round(w * spec.r0_scale)))
    pay0 = _astc_payload_bytes(r0_w, r0_h, spec.block0)
    mip0 = compute_astc_mip_chain_payload_bytes(r0_w, r0_h, spec.block0)
    hdr_total = 16
    if spec.n_textures == 2 and spec.r1_scale is not None and spec.block1 is not None:
        r1_h, r1_w = max(8, int(round(h * spec.r1_scale))), max(8, int(round(w * spec.r1_scale)))
        pay1 = _astc_payload_bytes(r1_w, r1_h, spec.block1)
        mip1 = compute_astc_mip_chain_payload_bytes(r1_w, r1_h, spec.block1)
        hdr_total += 16
        in_dim = 8
    else:
        pay1, mip1, in_dim = 0, 0, 4

    eff_out = c_out
    meta_b = 0
    if spec.semantic_mode == "S1_xy":
        if mat.has_map("normal"):
            eff_out -= 1
    elif spec.semantic_mode == "S4_xy_pca_const":
        # -1 for normal Z, minus constant scalar channels
        if mat.has_map("normal"):
            eff_out -= 1
        n_const = sum(1 for m in mat.maps if m.name not in ("albedo", "normal") and float(np.std(mat.tensor[..., m.start_ch])) < 0.01)
        eff_out -= n_const
        meta_b = 4 + 2 * n_const
    dec_params = in_dim * eff_out + eff_out
    dec_fp16_b = dec_params * 2
    dec_fp32_b = dec_params * 4
    # Exact uncompressed decoder.npz zip+npy overhead (~540 bytes + FP32 weights, verified against disk artifacts = 858B for 8->9)
    dec_pkg_b = dec_fp32_b + 540
    return {
        "runtime_bytes_fp16": pay0 + pay1 + dec_fp16_b + meta_b,
        "runtime_bytes_fp32": pay0 + pay1 + dec_fp32_b + meta_b,
        "package_bytes": pay0 + pay1 + hdr_total + dec_pkg_b + meta_b,
        "mip_chain_bytes": mip0 + mip1 + dec_fp16_b + meta_b,
        "decoder_macs": in_dim * eff_out,
        "n_textures": spec.n_textures,
    }


def select_strict_budget_plan(
    mat: MaterialSet,
    budget: StrictOptimizationBudget,
    *,
    prefer_fntc_over_direct_tie_bpp: float = 0.0,
) -> Dict[str, Any]:
    """Select the highest-capacity feasible configuration strictly obeying ALL budget constraints.

    Explicitly returns `{"feasible": False, ...}` if no configuration satisfies every hard constraint!
    """
    cands = build_optimizer_candidate_space()
    feasible_list: List[Tuple[float, OptimizerCandidateSpec, Dict[str, int]]] = []

    for spec in cands:
        if not budget.allow_extra_scalar_ops and spec.runtime_tier == "extra_scalar_ops":
            continue
        if not budget.allow_single_tex and spec.n_textures == 1:
            continue
        fp = compute_exact_candidate_footprints(spec, mat)
        if budget.max_runtime_bytes is not None and fp["runtime_bytes_fp16"] > budget.max_runtime_bytes:
            continue
        if budget.max_package_bytes is not None and fp["package_bytes"] > budget.max_package_bytes:
            continue
        if budget.max_mip_chain_bytes is not None and fp["mip_chain_bytes"] > budget.max_mip_chain_bytes:
            continue
        if budget.max_decoder_macs is not None and fp["decoder_macs"] > budget.max_decoder_macs:
            continue
        if budget.max_offline_seconds is not None and spec.est_offline_seconds > budget.max_offline_seconds:
            continue

        # Score prioritizes FNTC bitrate density & quality at low/medium bpp, switching to Direct ASTC only above ~5 bpp
        bpp_rt = 8.0 * fp["runtime_bytes_fp16"] / float(mat.num_pixels)
        if spec.codec_family == "Direct_ASTC_Packed":
            # Direct ASTC shines at >= 5 bpp; penalized below 4.5 bpp relative to FNTC
            qual_proxy = bpp_rt * 1.15 - (1.8 if bpp_rt < 4.5 else 0.0)
        elif spec.codec_family == "FNTC_2Tex_Affine":
            tier_b = {"fast": 0.0, "balanced": 0.25, "max_quality": 0.45}[spec.opt_tier]
            sem_b = 0.30 if spec.semantic_mode == "S1_xy" else 0.0
            qual_proxy = bpp_rt * 1.35 + tier_b + sem_b + prefer_fntc_over_direct_tie_bpp
        else:
            # 1-tex 4D FNTC gets tie-break efficiency bonus at ultra-low bpp < 1.2
            qual_proxy = bpp_rt * 1.28 + (0.20 if bpp_rt < 1.2 else 0.0)

        feasible_list.append((qual_proxy, spec, fp))

    if not feasible_list:
        return {
            "feasible": False,
            "reason": "No candidate satisfies all strict constraints (runtime/package/mip/macs/offline_seconds).",
            "budget": budget.__dict__,
        }

    feasible_list.sort(key=lambda x: x[0], reverse=True)
    _, best_spec, best_fp = feasible_list[0]
    return {
        "feasible": True,
        "spec": best_spec,
        "footprints": best_fp,
        "bpp_runtime_fp16": 8.0 * best_fp["runtime_bytes_fp16"] / float(mat.num_pixels),
        "bpp_package": 8.0 * best_fp["package_bytes"] / float(mat.num_pixels),
        "bpp_mip_chain": 8.0 * best_fp["mip_chain_bytes"] / float(mat.num_pixels),
    }


def _get_or_train_reg_affine(
    cfg: EXP007Config,
    mat: MaterialSet,
    *,
    block: str,
    res_pair: Tuple[float, float],
    r_strategy: str,
    seed: int,
    codec: OfficialASTCCodec,
    cache: ASTCEncodeCache,
    device: str = "cuda",
) -> Tuple[FlexibleDecoderFNTCModel, float]:
    """Train or load cached compression-aware Affine FNTC model."""
    if r_strategy == "R1_endpoint_fit":
        mod, _, tr_s = get_or_train_affine_checkpoint(
            cfg, mat, preset="custom", block=block, seed=seed, variant="A_affine", res_pair=res_pair,
        )
        return mod, tr_s
    sz = mat.height
    cdir = exp007_root(cfg) / "models_reg"
    cdir.mkdir(parents=True, exist_ok=True)
    ckpt = cdir / f"{mat.name}__sz{sz}__{res_pair[0]:.2f}_{res_pair[1]:.2f}__blk{block}__{r_strategy}__s{seed}.pt"
    if ckpt.exists():
        st = torch.load(ckpt, map_location="cpu", weights_only=True)
        mod = FlexibleDecoderFNTCModel(sz, mat.width, mat.num_channels, variant="A_affine", preset="performance", seed=seed)
        r0 = (max(8, int(round(sz * res_pair[0]))), max(8, int(round(sz * res_pair[0]))))
        r1 = (max(8, int(round(sz * res_pair[1]))), max(8, int(round(sz * res_pair[1]))))
        gen = torch.Generator().manual_seed(int(seed))
        mod.grids = torch.nn.ParameterList([
            torch.nn.Parameter((torch.rand(r0[0], r0[1], 4, generator=gen) * 2.0 - 1.0) * 0.05),
            torch.nn.Parameter((torch.rand(r1[0], r1[1], 4, generator=gen) * 2.0 - 1.0) * 0.05),
        ])
        mod.load_state_dict(st["model"])
        return mod.cpu().eval(), float(st.get("train_seconds", 0.0))
    spec = cfg.train_spec_for_size(sz, device=device)
    mod, tr_i = train_compression_aware_variant(
        mat, strategy=r_strategy, block=block, decoder_variant="A_affine",
        res_pair=res_pair, steps=int(spec.steps), samples_per_step=int(spec.samples_per_step),
        seed=seed, codec=codec, cache=cache, device=device,
    )
    torch.save({"model": mod.state_dict(), "train_seconds": float(tr_i["train_seconds"])}, ckpt)
    return mod, float(tr_i["train_seconds"])


def execute_strict_budget_plan(
    cfg: EXP007Config,
    mat: MaterialSet,
    budget: StrictOptimizationBudget,
    out_dir: Path,
    *,
    best_r_strategy: str = "R1_endpoint_fit",
    seed: int = 0,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Select & execute a strict-budget plan end-to-end and verify real exported bytes never exceed budget."""
    plan = select_strict_budget_plan(mat, budget)
    if not plan["feasible"]:
        return plan

    spec: OptimizerCandidateSpec = plan["spec"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=Path(cfg.exp006_root) / "_astc_cache", quality=cfg.astc_quality)

    if spec.codec_family == "Direct_ASTC_Packed":
        t0 = time.perf_counter()
        d_rows = collect_direct_astc_frontier([mat], blocks=(spec.block0,), quality=cfg.astc_quality, include_thorough_blocks=())
        row = [r for r in d_rows if r["layout"] == "packed"][0]
        res = {
            "feasible": True, "spec": spec, "train_seconds": 0.0,
            "offline_opt_seconds": float(time.perf_counter() - t0),
            "runtime_tier": spec.runtime_tier,
            "total_runtime_bytes_fp16": int(row["total_runtime_bytes"]),
            "bpp_runtime_fp16": float(row["bpp_runtime"]),
            **row,
        }
        res["budget_verified"] = (
            (budget.max_runtime_bytes is None or res["total_runtime_bytes_fp16"] <= budget.max_runtime_bytes)
            and (budget.max_package_bytes is None or res["total_package_bytes"] <= budget.max_package_bytes)
            and (budget.max_mip_chain_bytes is None or res["mip_chain_payload_bytes"] <= budget.max_mip_chain_bytes)
        )
        return res

    if spec.n_textures == 1:
        const_map: Dict[int, float] = {}
        if spec.semantic_mode == "S4_xy_pca_const":
            for m in mat.maps:
                if m.name not in ("albedo", "normal") and float(np.std(mat.tensor[..., m.start_ch])) < 0.01:
                    const_map[m.start_ch] = float(np.mean(mat.tensor[..., m.start_ch]))
        r0 = (max(8, int(round(mat.height * spec.r0_scale))), max(8, int(round(mat.width * spec.r0_scale))))
        mod = SemanticFNTCModel(
            mat, res0=r0, res1=None,
            normal_mode=("xy" if spec.semantic_mode == "S4_xy_pca_const" else "xyz"),
            color_mode=("pca" if spec.semantic_mode == "S4_xy_pca_const" else "srgb"),
            const_channels=const_map, seed=seed,
        )
        mod, tr_s = _train_semantic_model(mod, mat, steps=(2500 if mat.height <= 512 else 3500), reg_block=spec.block0, seed=seed, device=device)
        t0 = time.perf_counter()
        ev = _encode_eval_semantic_astc(mod, mat, out_dir, block0=spec.block0, block1=None, codec=codec, cache=cache, device=device)
        opt_s = float(time.perf_counter() - t0)
        res = {"feasible": True, "spec": spec, "train_seconds": tr_s, "offline_opt_seconds": opt_s, "runtime_tier": spec.runtime_tier, **ev}
    else:
        assert spec.r1_scale is not None and spec.block1 is not None
        if spec.semantic_mode == "S1_xy":
            r0 = (max(8, int(round(mat.height * spec.r0_scale))), max(8, int(round(mat.width * spec.r0_scale))))
            r1 = (max(8, int(round(mat.height * spec.r1_scale))), max(8, int(round(mat.width * spec.r1_scale))))
            mod_s = SemanticFNTCModel(mat, res0=r0, res1=r1, normal_mode="xy", color_mode="srgb", seed=seed)
            mod_s, tr_s = _train_semantic_model(
                mod_s, mat, steps=(2500 if mat.height <= 512 else 3500),
                reg_block=spec.block0, property_loss_mode="standard", seed=seed, device=device,
            )
            t0 = time.perf_counter()
            ev = _encode_eval_semantic_astc(mod_s, mat, out_dir, block0=spec.block0, block1=spec.block1, codec=codec, cache=cache, device=device)
            opt_s = float(time.perf_counter() - t0)
            res = {"feasible": True, "spec": spec, "train_seconds": tr_s, "offline_opt_seconds": opt_s, "runtime_tier": spec.runtime_tier, **ev}
        else:
            m_aff, tr_s = _get_or_train_reg_affine(
                cfg, mat, block=spec.block0, res_pair=(spec.r0_scale, spec.r1_scale),
                r_strategy=best_r_strategy, seed=seed, codec=codec, cache=cache, device=device,
            )
            iters = {"fast": 1, "balanced": 2, "max_quality": 4}[spec.opt_tier]
            ev, opt_s = _eval_free_affine_with_m6_or_alt(
                m_aff, mat, out_dir, block0=spec.block0, block1=spec.block1, opt_iters=iters, codec=codec, cache=cache, device=device,
            )
            res = {"feasible": True, "spec": spec, "train_seconds": tr_s, "offline_opt_seconds": opt_s, "runtime_tier": spec.runtime_tier, **ev}

    # Final hard verification on actual serialized disk bytes!
    if budget.max_runtime_bytes is not None and res["total_runtime_bytes_fp16"] > budget.max_runtime_bytes:
        res["budget_verified"] = False
    elif budget.max_package_bytes is not None and res["total_package_bytes"] > budget.max_package_bytes:
        res["budget_verified"] = False
    elif budget.max_mip_chain_bytes is not None and res["mip_chain_payload_bytes"] > budget.max_mip_chain_bytes:
        res["budget_verified"] = False
    else:
        res["budget_verified"] = True
    return res


# --------------------------------------------------------------------------------------
# 3. Task 9: Final Full Validation (6 Core + 3 Unseen x 3 Seeds x 512^2 & 1024^2)
# --------------------------------------------------------------------------------------

def run_task9_final_validation(
    cfg: EXP007Config,
    *,
    sizes: Sequence[int] = (512, 1024),
    seeds: Optional[Sequence[int]] = None,
    best_r_strategy: str = "R5_late_quant",
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 9: Strict-budget optimizer presets across all 6 Core + 3 Unseen materials x 3 seeds x 512^2 & 1024^2."""
    rep_dir = exp007_reports_dir()
    out_csv = rep_dir / "task9_final_validation_full.csv"
    out_budget_csv = rep_dir / "task9_strict_budget_matrix.csv"
    if skip_existing and out_csv.exists() and out_budget_csv.exists():
        return {"final_csv": str(out_csv), "budget_csv": str(out_budget_csv)}

    sds = list(seeds) if seeds is not None else list(cfg.seeds)
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = exp007_root(cfg) / "task9_validation"
    rows: List[Dict[str, Any]] = []
    budget_rows: List[Dict[str, Any]] = []

    # 1) Strict-Budget Stress Test (Phase 1 trio @ 512^2 across 0.4, 0.8, 1.2, 2.5, 4.5, 7.2 bpp + Impossible Budget check!)
    for mn in cfg.phase1_materials:
        mat = load_pbr_material(mn, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        npix = mat.num_pixels
        tests = [
            ("bpp_0.40_ultra", StrictOptimizationBudget(max_runtime_bytes=int(0.40 * npix // 8), max_package_bytes=int(0.45 * npix // 8), allow_extra_scalar_ops=False)),
            ("bpp_0.80_low", StrictOptimizationBudget(max_runtime_bytes=int(0.80 * npix // 8), max_package_bytes=int(0.85 * npix // 8), allow_extra_scalar_ops=False)),
            ("bpp_1.20_1tex_cap", StrictOptimizationBudget(max_runtime_bytes=int(1.20 * npix // 8), max_decoder_macs=48, allow_extra_scalar_ops=False)),
            ("bpp_2.50_strict", StrictOptimizationBudget(max_runtime_bytes=int(2.50 * npix // 8), max_package_bytes=int(2.55 * npix // 8), allow_extra_scalar_ops=False)),
            ("bpp_4.50_strict", StrictOptimizationBudget(max_runtime_bytes=int(4.50 * npix // 8), max_package_bytes=int(4.55 * npix // 8), allow_extra_scalar_ops=False)),
            ("bpp_4.55_tier1_fixed", StrictOptimizationBudget(max_runtime_bytes=int(4.55 * npix // 8), max_package_bytes=int(4.60 * npix // 8), allow_extra_scalar_ops=False)),
            ("bpp_4.55_tier3_s1xy", StrictOptimizationBudget(max_runtime_bytes=int(4.55 * npix // 8), max_package_bytes=int(4.60 * npix // 8), allow_extra_scalar_ops=True)),
            ("bpp_7.20_strict", StrictOptimizationBudget(max_runtime_bytes=int(7.20 * npix // 8), max_package_bytes=int(7.25 * npix // 8), allow_extra_scalar_ops=False)),
            ("impossible_0.15_bpp", StrictOptimizationBudget(max_runtime_bytes=int(0.15 * npix // 8))),
        ]
        for tag, bdg in tests:
            out = execute_strict_budget_plan(
                cfg, mat, bdg, run_dir / "strict_budgets" / f"{mn}_{tag}",
                best_r_strategy=best_r_strategy, seed=0, device=device,
            )
            if out["feasible"]:
                sp = out["spec"]
                budget_rows.append({
                    "material": mn, "budget_tag": tag, "feasible": True,
                    "budget_verified": out.get("budget_verified", True),
                    "codec_family": sp.codec_family, "n_textures": sp.n_textures,
                    "blocks": f"{sp.block0}/{sp.block1 or '—'}",
                    "res_pair": f"{sp.r0_scale:.2f}R/{sp.r1_scale or 0:.2f}R",
                    "runtime_tier": sp.runtime_tier,
                    "bpp_runtime_fp16": float(out.get("bpp_runtime_fp16", out.get("bpp_runtime", 0.0))),
                    "bpp_package": float(out["bpp_package"]),
                    "channel_weighted_psnr": float(out["channel_weighted_psnr"]),
                    "normal_ang_mean_deg": float(out.get("normal_ang_mean_deg", float("nan"))),
                    "train_seconds": float(out["train_seconds"]),
                    "offline_opt_seconds": float(out["offline_opt_seconds"]),
                })
            else:
                budget_rows.append({
                    "material": mn, "budget_tag": tag, "feasible": False, "budget_verified": True,
                    "codec_family": "INFEASIBLE", "n_textures": 0, "blocks": "—", "res_pair": "—",
                    "runtime_tier": "none", "bpp_runtime_fp16": float("nan"), "bpp_package": float("nan"),
                    "channel_weighted_psnr": float("nan"), "normal_ang_mean_deg": float("nan"),
                    "train_seconds": 0.0, "offline_opt_seconds": 0.0,
                })
    pd.DataFrame(budget_rows).to_csv(out_budget_csv, index=False)

    # 2) Full Multi-Seed & Multi-Resolution Validation across all 6 Core + 3 Unseen materials
    all_mats = [(m, "core") for m in cfg.all_materials] + [(m, "unseen") for m in cfg.unseen_materials]
    for sz in sizes:
        sz_seeds = sds if sz == 512 else [0]  # 3 seeds at 512^2; seed 0 at 1024^2 regression/scale test
        for mn, grp in all_mats:
            mat = load_pbr_material(mn, size=sz, pbr_root=pbr_root, seed=cfg.data_seed)
            npix = mat.num_pixels
            # Compare 4 key operating points per (mat, sz, seed):
            #   (A) Ultra-Low 2-Tex (0.50R, 0.25R) 6x6/6x6 Affine (~1.15 bpp)
            #   (B) Low 2-Tex (1.00R, 0.50R) 8x8/8x8 Affine (~2.50 bpp)
            #   (C) Balanced 2-Tex (1.00R, 0.50R) 6x6/6x6 Affine + Alt4 (~4.52 bpp)
            #   (D) Direct ASTC 8x8 Packed (~2.0 bpp/tex -> 6.0 bpp) & 6x6 Packed (~10.7 bpp) (seed 0)
            for seed in sz_seeds:
                for pt_tag, bdg in (
                    ("EXP007_UltraLow_0.5R_0.25R_6x6", StrictOptimizationBudget(max_runtime_bytes=int(1.20 * npix // 8), allow_extra_scalar_ops=False)),
                    ("EXP007_Low_1R_0.5R_8x8", StrictOptimizationBudget(max_runtime_bytes=int(2.55 * npix // 8), allow_extra_scalar_ops=False)),
                    ("EXP007_Balanced_1R_0.5R_6x6", StrictOptimizationBudget(max_runtime_bytes=int(4.55 * npix // 8), allow_extra_scalar_ops=False)),
                ):
                    out = execute_strict_budget_plan(
                        cfg, mat, bdg, run_dir / f"sz{sz}" / f"{mn}_{pt_tag}_s{seed}",
                        best_r_strategy=best_r_strategy, seed=seed, device=device,
                    )
                    if out["feasible"]:
                        sp = out["spec"]
                        rows.append({
                            "material": mn, "material_group": grp, "size": sz, "seed": seed,
                            "point_tag": pt_tag, "codec_family": sp.codec_family,
                            "blocks": f"{sp.block0}/{sp.block1 or '—'}",
                            "res_pair": f"{sp.r0_scale:.2f}R/{sp.r1_scale or 0:.2f}R",
                            "runtime_tier": sp.runtime_tier,
                            "r_strategy": best_r_strategy,
                            "train_seconds": float(out["train_seconds"]),
                            "offline_opt_seconds": float(out["offline_opt_seconds"]),
                            **{k: v for k, v in out.items() if k not in ("feasible", "spec", "train_seconds", "offline_opt_seconds", "runtime_tier")},
                        })
            # Direct ASTC Packed/Per-map reference frontier for this (material, size)
            for dr in collect_direct_astc_frontier([mat], blocks=("12x12", "10x10", "8x8", "6x6"), quality=cfg.astc_quality):
                rows.append({
                    "material": mn, "material_group": grp, "size": sz, "seed": 0,
                    "point_tag": f"Direct_{dr['layout']}_{dr['block']}",
                    "codec_family": f"Direct_{dr['layout']}",
                    "blocks": dr["block"], "res_pair": "1.00R",
                    "runtime_tier": "direct_astc", "r_strategy": "none",
                    "train_seconds": 0.0, "offline_opt_seconds": 0.0, **dr,
                })
            print(f"[task9] Completed {grp} {mn} @ {sz}x{sz} ({len(sz_seeds)} seeds)", flush=True)
        pd.DataFrame(rows).to_csv(run_dir / "task9_partial.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return {"final_csv": str(out_csv), "budget_csv": str(out_budget_csv)}
