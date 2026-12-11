"""EXP-007 Task 6: Ultra-Low-Bitrate Representations (0.3-5.0 bpp) & 1-Tex (4D) vs 2-Tex (8D) Study."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .codecs.astc_aware import (
    compute_feature_regularization_loss,
    decode_grids_with_decoder,
    fine_tune_decoder_post_astc,
    train_fntc_regularized,
)
from .codecs.astc_codec import OfficialASTCCodec
from .data.pbr import MaterialSet, load_pbr_material
from .exp006_alternating import run_alternating_astc_decoder_opt
from .exp005_rd_filtering import collect_direct_astc_frontier
from .exp006_baseline import (
    ASTCEncodeCache,
    compute_unified_byte_accounting,
    evaluate_pbr_all_psnrs,
)
from .exp006_decoders import FlexibleDecoder, FlexibleDecoderFNTCModel
from .exp007_baseline import (
    EXP007Config,
    _rotate_flex_model,
    exp007_reports_dir,
    exp007_root,
    get_or_train_affine_checkpoint,
)
from .exp007_semantics import SemanticFNTCModel, _encode_eval_semantic_astc, _train_semantic_model
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCDecoder,
    _export_decoder_npz,
    make_texel_center_uvs,
    sample_bilinear_repeat,
    uint8_to_feature_np,
)


def _ultra_low_grid_configs() -> List[Dict[str, Any]]:
    """Curated ultra-low & low-bitrate configurations covering 0.3..5.0 bpp and 1-tex vs 2-tex."""
    return [
        # --- Regime A: 0.3 - 0.5 bpp ---
        {"tag": "2tex_0.50R_0.25R_12x12", "n_tex": 2, "r0": 0.50, "r1": 0.25, "b0": "12x12", "b1": "12x12", "regime": "0.3-0.5"},
        {"tag": "2tex_0.25R_0.125R_6x6", "n_tex": 2, "r0": 0.25, "r1": 0.125, "b0": "6x6", "b1": "6x6", "regime": "0.3-0.5"},
        {"tag": "2tex_0.50R_0.25R_10x10", "n_tex": 2, "r0": 0.50, "r1": 0.25, "b0": "10x10", "b1": "10x10", "regime": "0.3-0.5"},
        {"tag": "2tex_0.25R_0.125R_5x4", "n_tex": 2, "r0": 0.25, "r1": 0.125, "b0": "5x4", "b1": "5x4", "regime": "0.3-0.5"},
        {"tag": "1tex_0.50R_8x8", "n_tex": 1, "r0": 0.50, "r1": None, "b0": "8x8", "b1": None, "regime": "0.3-0.5"},
        {"tag": "1tex_0.50R_10x10", "n_tex": 1, "r0": 0.50, "r1": None, "b0": "10x10", "b1": None, "regime": "0.3-0.5"},
        # --- Regime B: 0.5 - 1.0 bpp ---
        {"tag": "2tex_0.50R_0.25R_8x8", "n_tex": 2, "r0": 0.50, "r1": 0.25, "b0": "8x8", "b1": "8x8", "regime": "0.5-1.0"},
        {"tag": "2tex_0.50R_0.50R_10x10", "n_tex": 2, "r0": 0.50, "r1": 0.50, "b0": "10x10", "b1": "10x10", "regime": "0.5-1.0"},
        {"tag": "2tex_1.00R_0.25R_12x12", "n_tex": 2, "r0": 1.00, "r1": 0.25, "b0": "12x12", "b1": "12x12", "regime": "0.5-1.0"},
        {"tag": "1tex_0.50R_6x6", "n_tex": 1, "r0": 0.50, "r1": None, "b0": "6x6", "b1": None, "regime": "0.5-1.0"},
        {"tag": "1tex_1.00R_12x12", "n_tex": 1, "r0": 1.00, "r1": None, "b0": "12x12", "b1": None, "regime": "0.5-1.0"},
        # --- Regime C: 1.0 - 2.5 bpp ---
        {"tag": "2tex_0.50R_0.25R_6x6", "n_tex": 2, "r0": 0.50, "r1": 0.25, "b0": "6x6", "b1": "6x6", "regime": "1.0-2.5"},
        {"tag": "2tex_0.50R_0.50R_8x8", "n_tex": 2, "r0": 0.50, "r1": 0.50, "b0": "8x8", "b1": "8x8", "regime": "1.0-2.5"},
        {"tag": "2tex_1.00R_0.25R_8x8", "n_tex": 2, "r0": 1.00, "r1": 0.25, "b0": "8x8", "b1": "8x8", "regime": "1.0-2.5"},
        {"tag": "2tex_1.00R_0.50R_10x10", "n_tex": 2, "r0": 1.00, "r1": 0.50, "b0": "10x10", "b1": "10x10", "regime": "1.0-2.5"},
        {"tag": "1tex_1.00R_8x8", "n_tex": 1, "r0": 1.00, "r1": None, "b0": "8x8", "b1": None, "regime": "1.0-2.5"},
        # --- Regime D: 2.5 - 5.0 bpp ---
        {"tag": "2tex_1.00R_0.50R_8x8", "n_tex": 2, "r0": 1.00, "r1": 0.50, "b0": "8x8", "b1": "8x8", "regime": "2.5-5.0"},
        {"tag": "2tex_1.00R_0.25R_6x6", "n_tex": 2, "r0": 1.00, "r1": 0.25, "b0": "6x6", "b1": "6x6", "regime": "2.5-5.0"},
        {"tag": "1tex_1.00R_6x6", "n_tex": 1, "r0": 1.00, "r1": None, "b0": "6x6", "b1": None, "regime": "2.5-5.0"},
        {"tag": "2tex_1.00R_0.50R_6x6", "n_tex": 2, "r0": 1.00, "r1": 0.50, "b0": "6x6", "b1": "6x6", "regime": "2.5-5.0"},
    ]


def audit_latent_channel_redundancy(
    cfg: EXP007Config,
    *,
    materials: Optional[Sequence[str]] = None,
    size: int = 512,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 6.3: Quantify 8D latent redundancy across simple vs complex materials (PCA effective rank & ablation)."""
    rep_dir = exp007_reports_dir()
    out_csv = rep_dir / f"task6_latent_dim_audit_sz{size}.csv"
    if skip_existing and out_csv.exists():
        return {"audit_csv": str(out_csv)}

    mats = list(materials) if materials is not None else list(cfg.phase1_materials) + ["metal_plates013"]
    mats = list(dict.fromkeys(mats))
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows: List[Dict[str, Any]] = []

    for mn in mats:
        mat = load_pbr_material(mn, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        m_aff, _, _ = get_or_train_affine_checkpoint(cfg, mat, "performance", "6x6", seed=0, variant="A_affine")
        g0 = m_aff.grids[0].detach().numpy()
        g1 = m_aff.grids[1].detach().numpy()
        # Sample full-res 8D latent vectors and decoder W singular values
        uv = make_texel_center_uvs(size, size)
        with torch.no_grad():
            z0 = torch.from_numpy(g0).reshape(-1, 4) if g0.shape[0] == size else sample_bilinear_repeat(torch.from_numpy(g0), uv)
            z1 = sample_bilinear_repeat(torch.from_numpy(g1), uv)
            z8 = torch.cat([z0, z1], dim=-1).numpy()  # [N, 8]
        W = m_aff.decoder.linear.weight.detach().numpy()  # [C, 8]
        z_eff = (z8 - z8.mean(axis=0, keepdims=True))
        # SVD of W * std(z) measures true output-energy contribution of each latent direction
        cov_z = np.cov(z_eff.T)
        eig_z = np.sort(np.maximum(np.linalg.eigvalsh(cov_z), 0.0))[::-1]
        p_z = eig_z / max(float(np.sum(eig_z)), 1e-12)
        eff_rank_z = float(math.exp(-np.sum(p_z * np.log(np.maximum(p_z, 1e-12)))))

        # Output energy SVD: W cov_z W^T
        cov_out = W @ cov_z @ W.T
        eig_out = np.sort(np.maximum(np.linalg.eigvalsh(cov_out), 0.0))[::-1]
        p_out = eig_out / max(float(np.sum(eig_out)), 1e-12)
        eff_rank_out = float(math.exp(-np.sum(p_out * np.log(np.maximum(p_out, 1e-12)))))
        top4_energy_frac = float(np.sum(eig_out[:4]) / max(float(np.sum(eig_out)), 1e-12))

        # Per-grid importance: fraction of ||W||_F^2 in grid0 (0..3) vs grid1 (4..7)
        w0_frac = float(np.sum(W[:, :4] ** 2) / max(float(np.sum(W ** 2)), 1e-12))
        w1_frac = float(1.0 - w0_frac)

        # Measure actual PSNR drop if grid1 is zeroed vs kept at 8D
        rec_8d = decode_grids_with_decoder(m_aff.decoder, g0, g1, size, size, device=device)
        ev_8d = evaluate_pbr_all_psnrs(mat, rec_8d, compute_ssim=False)
        rec_4d_drop = decode_grids_with_decoder(m_aff.decoder, g0, np.zeros_like(g1), size, size, device=device)
        ev_4d_drop = evaluate_pbr_all_psnrs(mat, rec_4d_drop, compute_ssim=False)

        rows.append({
            "material": mn,
            "num_channels": mat.num_channels,
            "latent_eff_rank_z": eff_rank_z,
            "output_cov_eff_rank": eff_rank_out,
            "top4_eig_energy_frac": top4_energy_frac,
            "grid0_weight_energy_frac": w0_frac,
            "grid1_weight_energy_frac": w1_frac,
            "fp32_8d_psnr": float(ev_8d["channel_weighted_psnr"]),
            "zero_grid1_no_retrain_psnr": float(ev_4d_drop["channel_weighted_psnr"]),
            "drop_if_grid1_zeroed_db": float(ev_8d["channel_weighted_psnr"] - ev_4d_drop["channel_weighted_psnr"]),
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return {"audit_csv": str(out_csv)}


def run_task6_ultralow_bitrate(
    cfg: EXP007Config,
    *,
    materials: Optional[Sequence[str]] = None,
    size: int = 512,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 6: Evaluate full 0.3-5.0 bpp RD frontier across `(R0, R1)`, ASTC block sizes, and 1-tex vs 2-tex."""
    rep_dir = exp007_reports_dir()
    out_csv = rep_dir / f"task6_ultralow_rd_sz{size}.csv"
    if skip_existing and out_csv.exists():
        return {"task6_csv": str(out_csv)}

    audit_latent_channel_redundancy(cfg, materials=materials, size=size, skip_existing=skip_existing)
    mats = list(materials) if materials is not None else list(cfg.phase1_materials)
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=Path(cfg.exp006_root) / "_astc_cache", quality=cfg.astc_quality)
    run_dir = exp007_root(cfg) / f"task6_sz{size}"
    cfgs = _ultra_low_grid_configs()
    rows: List[Dict[str, Any]] = []

    for mn in mats:
        mat = load_pbr_material(mn, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        # Direct ASTC low-bitrate reference points (including 10x10 & 12x12 packed/per-map)
        d_rows = collect_direct_astc_frontier([mat], blocks=("6x6", "8x8", "10x10", "12x12"), quality=cfg.astc_quality)
        n_packed_tex = 2 + math.ceil(max(0, len(mat.maps) - 2) / 4)
        n_permap_tex = len(mat.maps)
        for dr in d_rows:
            lay = str(dr["layout"])
            nt = n_permap_tex if lay == "per_map" else n_packed_tex
            rows.append({
                "material": mn, "size": size, "tag": f"Direct_{lay}_{dr['block']}",
                "method_family": f"Direct_{lay}", "n_tex_fetches": nt,
                "regime": ("0.3-0.5" if dr["bpp_runtime"] < 0.55 else ("0.5-1.0" if dr["bpp_runtime"] < 1.05 else ("1.0-2.5" if dr["bpp_runtime"] < 2.55 else "2.5-5.0"))),
                "res_pair": "1.00R", "block0": dr["block"], "block1": "—",
                "train_seconds": 0.0, "offline_opt_seconds": 0.0,
                **dr,
            })

        for c in cfgs:
            r0_sz = (max(8, int(round(size * c["r0"]))), max(8, int(round(size * c["r0"]))))
            if c["n_tex"] == 1:
                # 1-Texture 4D Affine FNTC (1 TMU fetch!)
                mod1 = SemanticFNTCModel(mat, res0=r0_sz, res1=None, normal_mode="xyz", color_mode="srgb", seed=0)
                mod1, tr_s = _train_semantic_model(
                    mod1, mat, steps=(2500 if size <= 512 else 3500),
                    reg_block=c["b0"], property_loss_mode="standard", seed=0, device=device,
                )
                t_o0 = time.perf_counter()
                ev1 = _encode_eval_semantic_astc(
                    mod1, mat, run_dir / f"{mn}_{c['tag']}", block0=c["b0"], block1=None,
                    codec=codec, cache=cache, device=device,
                )
                opt_s = float(time.perf_counter() - t_o0)
                rows.append({
                    "material": mn, "size": size, "tag": c["tag"],
                    "method_family": "FNTC_1Tex_4D_Affine", "n_tex_fetches": 1,
                    "regime": c["regime"], "res_pair": f"{c['r0']:.2f}R",
                    "train_seconds": tr_s, "offline_opt_seconds": opt_s,
                    **ev1,
                })
            else:
                # 2-Texture 8D Asymmetric-Res Affine FNTC + M4-D + Alt2
                assert c["r1"] is not None and c["b1"] is not None
                m_aff, _, tr_s = get_or_train_affine_checkpoint(
                    cfg, mat, preset="custom", block=c["b0"], seed=0,
                    variant="A_affine", res_pair=(c["r0"], c["r1"]),
                )
                g0, g1 = m_aff.grids[0].detach().numpy(), m_aff.grids[1].detach().numpy()
                dec_d, g0_d, g1_d = _rotate_flex_model(m_aff.decoder, g0, g1, mat, device=device)
                dec_fd = FNTCDecoder(8, mat.num_channels, activation="affine")
                with torch.no_grad():
                    dec_fd.linear.weight.copy_(dec_d.linear.weight)
                    dec_fd.linear.bias.copy_(dec_d.linear.bias)
                t_o0 = time.perf_counter()
                dec_alt, alt_res = run_alternating_astc_decoder_opt(
                    dec_fd, g0_d, g1_d, mat, run_dir / f"{mn}_{c['tag']}",
                    block0=c["b0"], block1=c["b1"], quality=cfg.astc_quality,
                    max_iters=2, strategy="keep_history_best", ft_steps_per_round=400,
                    patience=2, seed=0, cache=cache, astc_codec=codec, device=device,
                )
                opt_s = float(time.perf_counter() - t_o0)
                p0_a, p1_a = Path(alt_res["p0_path"]), Path(alt_res["p1_path"])
                dec_path = Path(alt_res["dec_path"])
                c0_v = OfficialASTCCodec(block=c["b0"], quality=cfg.astc_quality, astcenc_path=codec.executable)
                c1_v = OfficialASTCCodec(block=c["b1"], quality=cfg.astc_quality, astcenc_path=codec.executable)
                u0_v, _ = c0_v.decode_file_to_rgba(p0_a, color_profile="linear")
                u1_v, _ = c1_v.decode_file_to_rgba(p1_a, color_profile="linear")
                g0_v = uint8_to_feature_np(u0_v, DEFAULT_QUANT_SPEC, dequant_mode="official")
                g1_v = uint8_to_feature_np(u1_v, DEFAULT_QUANT_SPEC, dequant_mode="official")
                rec_v = decode_grids_with_decoder(dec_alt, g0_v, g1_v, size, size, device=device)
                ev_v = evaluate_pbr_all_psnrs(mat, rec_v, compute_ssim=True, with_render=True)
                bf_v = compute_unified_byte_accounting(
                    astc_path0=p0_a, astc_path1=p1_a,
                    decoder_stats=dec_alt.complexity_stats(),
                    decoder_file_bytes=dec_path.stat().st_size,
                    metadata_bytes=0, num_pixels=mat.num_pixels, extra_files=[dec_path],
                )
                rows.append({
                    "material": mn, "size": size, "tag": c["tag"],
                    "method_family": "FNTC_2Tex_8D_Affine", "n_tex_fetches": 2,
                    "regime": c["regime"], "res_pair": f"{c['r0']:.2f}R_{c['r1']:.3f}R",
                    "train_seconds": tr_s, "offline_opt_seconds": opt_s,
                    **ev_v, **bf_v,
                })
        print(f"[task6] Completed ultra-low-bitrate sweep for {mn} ({len(cfgs)} FNTC configs + Direct ASTC)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return {"task6_csv": str(out_csv)}
