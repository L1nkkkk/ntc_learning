"""EXP-005 Phase 2 (Mechanisms), Phase 3 (Full 6-Material RD + Ablation), and Task 8 Filtering Suite."""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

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
    train_fntc_astc_in_loop,
    train_fntc_regularized,
)
from .codecs.astc_codec import OfficialASTCCodec
from .data.pbr import MaterialSet, load_pbr_material
from .exp005_rd_filtering import (
    collect_direct_astc_frontier,
    compute_astc_mip_chain_payload_bytes,
    compute_zlib9_size,
    diagnose_mipmap_degradation_factors,
    evaluate_model_filtering_regression,
    evaluate_pbr_shaded_rendering,
)
from .fntc_jacobian import (
    analyze_decoder_sensitivity,
    controlled_perturbation_experiment,
)
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCDecoder,
    FNTCModel,
    feature_to_uint8_np,
    uint8_to_feature_np,
)
from .pbr_metrics import evaluate_pbr_reconstruction


def _extract_per_map_summary(ev: Dict[str, Any]) -> Dict[str, float]:
    per_map = ev.get("per_map", {})
    ssim_vals = [float(v["ssim"]) for v in per_map.values() if "ssim" in v and math.isfinite(float(v["ssim"]))]
    albedo_m = per_map.get("albedo", {})
    normal_m = per_map.get("normal", {})
    rough_m = per_map.get("roughness", {})
    metal_m = per_map.get("metalness", per_map.get("metallic", {}))
    ao_m = per_map.get("ao", {})
    height_m = per_map.get("height", {})
    return {
        "channel_weighted_psnr": float(ev["overall"]["channel_weighted_psnr"]),
        "macro_map_psnr": float(ev["overall"]["macro_map_psnr"]),
        "semantic_weighted_psnr": float(ev["overall"]["semantic_weighted_psnr"]),
        "mean_ssim": float(np.mean(ssim_vals)) if ssim_vals else float("nan"),
        "albedo_psnr": float(albedo_m.get("psnr", float("nan"))),
        "albedo_ssim": float(albedo_m.get("ssim", float("nan"))),
        "normal_psnr": float(normal_m.get("psnr", float("nan"))),
        "normal_ang_mean_deg": float(normal_m.get("ang_mean_deg", float("nan"))),
        "normal_ang_p95_deg": float(normal_m.get("ang_p95_deg", float("nan"))),
        "roughness_psnr": float(rough_m.get("psnr", float("nan"))),
        "metalness_psnr": float(metal_m.get("psnr", float("nan"))),
        "ao_psnr": float(ao_m.get("psnr", float("nan"))),
        "height_psnr": float(height_m.get("psnr", float("nan"))),
    }


def _eval_and_save_finetuned_on_grids(
    decoder_init: FNTCDecoder,
    g0_comp: np.ndarray,
    g1_comp: np.ndarray,
    p0_path: Path,
    p1_path: Path,
    mat: MaterialSet,
    out_dir: Path,
    *,
    block0: str,
    block1: Optional[str] = None,
    steps: int = 800,
    seed: int = 0,
    device: str = "cpu",
    with_render: bool = False,
) -> Tuple[Dict[str, Any], FNTCDecoder, np.ndarray]:
    """Freeze real `.astc` decoded grids, fine-tune 81-param decoder (`M1`), and compute full metrics/bytes."""
    from .codecs.astc_codec import expected_astc_payload_bytes

    out_dir.mkdir(parents=True, exist_ok=True)
    dec_ft, ft_info = fine_tune_decoder_post_astc(
        decoder_init, g0_comp, g1_comp, mat, steps=steps, seed=seed, device=device
    )
    recon = decode_grids_with_decoder(dec_ft, g0_comp, g1_comp, mat.height, mat.width, device=device)
    ev = evaluate_pbr_reconstruction(mat, recon, compute_ssim=True)
    summary = _extract_per_map_summary(ev)

    dec_path = out_dir / "decoder.npz"
    dec_payload_dict = {k: v.detach().cpu().numpy() for k, v in dec_ft.state_dict().items()}
    np.savez(dec_path, **dec_payload_dict)

    b1 = block1 or block0
    feat_payload = int(p0_path.stat().st_size - 16 + p1_path.stat().st_size - 16)
    exp_payload = int(
        expected_astc_payload_bytes(g0_comp.shape[1], g0_comp.shape[0], block0)
        + expected_astc_payload_bytes(g1_comp.shape[1], g1_comp.shape[0], b1)
    )
    dec_stats = dec_ft.complexity_stats()
    dec_payload = int(dec_stats["decoder_bytes_fp32"])
    dec_fp16 = int(dec_stats["decoder_bytes_fp16"])
    total_runtime = feat_payload + dec_payload
    total_package = int(p0_path.stat().st_size + p1_path.stat().st_size + dec_path.stat().st_size)
    mip_payload = (
        compute_astc_mip_chain_payload_bytes(g0_comp.shape[1], g0_comp.shape[0], block0)
        + compute_astc_mip_chain_payload_bytes(g1_comp.shape[1], g1_comp.shape[0], b1)
        + dec_payload
    )
    zlib9_bytes = compute_zlib9_size([p0_path, p1_path, dec_path])

    row: Dict[str, Any] = {
        **summary,
        "feature_payload_bytes": feat_payload,
        "decoder_payload_bytes": dec_payload,
        "decoder_payload_bytes_fp16": dec_fp16,
        "metadata_bytes": 0,
        "total_runtime_bytes": total_runtime,
        "total_package_bytes": total_package,
        "mip_chain_payload_bytes": int(mip_payload),
        "total_zlib9_bytes": int(zlib9_bytes),
        "bpp_runtime": 8.0 * float(total_runtime) / float(mat.num_pixels),
        "bpp_package": 8.0 * float(total_package) / float(mat.num_pixels),
        "bpp_mip_chain": 8.0 * float(mip_payload) / float(mat.num_pixels),
        "bpp_zlib9": 8.0 * float(zlib9_bytes) / float(mat.num_pixels),
        "all_valid_128bit": bool(feat_payload == exp_payload),
        "ft_seconds": float(ft_info["seconds"]),
        "p0_path": str(p0_path),
        "p1_path": str(p1_path),
        "dec_path": str(dec_path),
    }
    if with_render:
        row.update(evaluate_pbr_shaded_rendering(mat, recon, compute_ssim=True))
    return row, dec_ft, recon


def _asset_byte_fields(
    p0_path: Path,
    p1_path: Path,
    dec: FNTCDecoder,
    dec_path: Path,
    g0_shape: Tuple[int, int],
    g1_shape: Tuple[int, int],
    block0: str,
    block1: str,
    n_pix: int,
) -> Dict[str, Any]:
    from .codecs.astc_codec import expected_astc_payload_bytes

    feat_payload = int(p0_path.stat().st_size - 16 + p1_path.stat().st_size - 16)
    exp_payload = int(
        expected_astc_payload_bytes(g0_shape[1], g0_shape[0], block0)
        + expected_astc_payload_bytes(g1_shape[1], g1_shape[0], block1)
    )
    dec_stats = dec.complexity_stats()
    dec_fp32 = int(dec_stats["decoder_bytes_fp32"])
    dec_fp16 = int(dec_stats["decoder_bytes_fp16"])
    tot_rt = feat_payload + dec_fp32
    tot_pkg = int(p0_path.stat().st_size + p1_path.stat().st_size + (dec_path.stat().st_size if dec_path.exists() else 0))
    mip_b = (
        compute_astc_mip_chain_payload_bytes(g0_shape[1], g0_shape[0], block0)
        + compute_astc_mip_chain_payload_bytes(g1_shape[1], g1_shape[0], block1)
        + dec_fp32
    )
    z9 = compute_zlib9_size([p0_path, p1_path, dec_path])
    return {
        "feature_payload_bytes": feat_payload,
        "decoder_payload_bytes": dec_fp32,
        "decoder_payload_bytes_fp16": dec_fp16,
        "metadata_bytes": 0,
        "total_runtime_bytes": tot_rt,
        "total_package_bytes": tot_pkg,
        "mip_chain_payload_bytes": int(mip_b),
        "total_zlib9_bytes": int(z9),
        "bpp_runtime": 8.0 * float(tot_rt) / float(n_pix),
        "bpp_package": 8.0 * float(tot_pkg) / float(n_pix),
        "bpp_mip_chain": 8.0 * float(mip_b) / float(n_pix),
        "bpp_zlib9": 8.0 * float(z9) / float(n_pix),
        "all_valid_128bit": bool(feat_payload == exp_payload),
    }


def _best_m2_from_phase1(root: Path) -> Tuple[str, float]:
    """Select best M2 regularization `(reg_type, reg_weight)` balancing ASTC PSNR & Normal fidelity."""
    p = root / "phase1_m2_sweep.csv"
    if not p.exists():
        return "endpoint_fit", 0.05
    df = pd.read_csv(p)
    base_norm = float(df[df["reg_type"] == "none"]["normal_ang_mean_deg"].mean()) if len(df[df["reg_type"] == "none"]) else 5.30
    df_reg = df[df["reg_type"] != "none"]
    if len(df_reg) == 0:
        return "endpoint_fit", 0.05
    grp = df_reg.groupby(["reg_type", "reg_weight"], as_index=False)[["astc_post_ft_psnr", "normal_ang_mean_deg"]].mean()
    grp["bal_score"] = grp["astc_post_ft_psnr"] - 0.5 * np.maximum(0.0, grp["normal_ang_mean_deg"] - base_norm)
    best = grp.sort_values("bal_score", ascending=False).iloc[0]
    return str(best["reg_type"]), float(best["reg_weight"])


# --------------------------------------------------------------------------------------
# Phase 2: Mechanism Validation (M4-B, M4-C, M4-D, M3 + M0_ext, Controlled Arch Study)
# --------------------------------------------------------------------------------------

def run_phase2_mechanisms(
    cfg: Any,
    root: Path,
    *,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    from .exp005 import _get_or_train_base_fntc, _load_fntc_checkpoint, _save_fntc_checkpoint

    m4b_csv = root / "phase2_m4b_metrics.csv"
    m4c_csv = root / "phase2_m4c_candidates.csv"
    m4d_csv = root / "phase2_m4d_basis.csv"
    m3_csv = root / "phase2_m3_aitl.csv"
    ctrl_csv = root / "phase2_controlled_arch.csv"

    if skip_existing and all(p.exists() for p in (m4b_csv, m4c_csv, m4d_csv, m3_csv, ctrl_csv)):
        return {
            "m4b_csv": str(m4b_csv),
            "m4c_csv": str(m4c_csv),
            "m4d_csv": str(m4d_csv),
            "m3_csv": str(m3_csv),
            "ctrl_csv": str(ctrl_csv),
        }

    pbr_root = Path(cfg.pbr_root)
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assets_root = root / "phase2_assets"
    assets_root.mkdir(parents=True, exist_ok=True)
    configs = cfg.main_configs or [
        {"name": "perf_512_6x6", "size": 512, "preset": "performance", "block": "6x6"},
        {"name": "perf_512_8x8", "size": 512, "preset": "performance", "block": "8x8"},
        {"name": "qual_512_6x6", "size": 512, "preset": "quality", "block": "6x6"},
    ]

    m4b_rows: List[Dict[str, Any]] = []
    m4c_rows: List[Dict[str, Any]] = []
    m4d_rows: List[Dict[str, Any]] = []
    m3_rows: List[Dict[str, Any]] = []
    ctrl_rows: List[Dict[str, Any]] = []

    qspec = DEFAULT_QUANT_SPEC

    for mat_name in cfg.phase1_materials:
        mat = load_pbr_material(mat_name, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        tspec_512 = cfg.train_spec_for_size(512, device=device)

        # ---- Controlled Architecture Isolation on 512 qual_6x6 and perf_6x6 (seed 0) ----
        for preset_c in ("quality", "performance"):
            arch_list = ("affine", "leaky_relu", "hard_swish", "exp003_mlp") if preset_c == "quality" else ("affine", "leaky_relu", "hard_swish")
            models_by_arch: Dict[str, FNTCModel] = {}
            for act in arch_list:
                m_arch, _ = _get_or_train_base_fntc(cfg, mat, preset_c, 0, activation=act)
                models_by_arch[act] = m_arch
                g0_a = m_arch.grids[0].detach().numpy()
                g1_a = m_arch.grids[1].detach().numpy()

                sens = analyze_decoder_sensitivity(
                    m_arch.decoder, g0_a, g1_a, height=512, width=512, mat=mat, sample_stride=2, device=device
                )
                r_astc, _, [g0_ac, g1_ac], _ = export_and_eval_custom_grids(
                    g0_a, g1_a, m_arch.decoder, mat,
                    assets_root / f"ctrl__{mat_name}__{preset_c}__{act}",
                    block0="6x6", quality=cfg.astc_quality, preset=preset_c, astc_codec=codec, device=device,
                )
                c_exp = controlled_perturbation_experiment(
                    m_arch.decoder, g0_a, g1_a, g0_ac, g1_ac, mat=mat, sample_stride=2, device=device
                )
                # Also test fixed equal-scale isotropic latent noise (sigma=0.025) to isolate pure decoder amplification!
                rng_iso = np.random.default_rng(777)
                g0_iso = g0_a + rng_iso.normal(0.0, 0.025, size=g0_a.shape).astype(np.float32)
                g1_iso = g1_a + rng_iso.normal(0.0, 0.025, size=g1_a.shape).astype(np.float32)
                rec_iso = decode_grids_with_decoder(m_arch.decoder, g0_iso, g1_iso, 512, 512, device=device)
                ev_iso = evaluate_pbr_reconstruction(mat, rec_iso, compute_ssim=False)
                pre_rec = decode_grids_with_decoder(m_arch.decoder, g0_a, g1_a, 512, 512, device=device)
                pre_psnr = float(evaluate_pbr_reconstruction(mat, pre_rec, compute_ssim=False)["overall"]["channel_weighted_psnr"])

                ctrl_rows.append({
                    "material": mat_name, "preset": preset_c, "activation": act,
                    "pre_astc_psnr": pre_psnr,
                    "real_astc_psnr": r_astc["channel_weighted_psnr"],
                    "drop_real_astc_db": pre_psnr - r_astc["channel_weighted_psnr"],
                    "latent_eps_mse": r_astc["latent_mse"],
                    "jac_fro_mean": sens["frobenius_norm"]["mean"],
                    "jac_spec_mean": sens["spectral_norm"]["mean"],
                    "fixed_sigma025_iso_psnr": float(ev_iso["overall"]["channel_weighted_psnr"]),
                    "drop_fixed_sigma025_db": pre_psnr - float(ev_iso["overall"]["channel_weighted_psnr"]),
                    "ctrl_real_astc_sample_psnr": c_exp["conditions"]["real_astc"]["gt_psnr"],
                    "ctrl_cov_gauss_psnr": c_exp["conditions"]["matched_cov_gauss"]["gt_psnr"],
                    "ctrl_diag_gauss_psnr": c_exp["conditions"]["matched_diag_gauss"]["gt_psnr"],
                    "ctrl_iso_gauss_psnr": c_exp["conditions"]["matched_iso_gauss"]["gt_psnr"],
                    "ctrl_perm_astc_psnr": c_exp["conditions"]["permuted_channel_astc"]["gt_psnr"],
                })

            # Cross-architecture grid-noise transfer probe (Quality 6x6): apply Hard-Swish's ASTC noise to Affine?
            # Even cleaner: rescale real ASTC error delta of EXP-003 MLP onto Hard-Swish grids and vice versa
            if preset_c == "quality" and "hard_swish" in models_by_arch and "exp003_mlp" in models_by_arch:
                m_hs = models_by_arch["hard_swish"]
                m_mlp = models_by_arch["exp003_mlp"]
                g0_hs, g1_hs = m_hs.grids[0].detach().numpy(), m_hs.grids[1].detach().numpy()
                g0_mlp, g1_mlp = m_mlp.grids[0].detach().numpy(), m_mlp.grids[1].detach().numpy()
                _, _, [g0_hs_c, g1_hs_c], _ = export_and_eval_custom_grids(
                    g0_hs, g1_hs, m_hs.decoder, mat, assets_root / f"ctrl_swap_{mat_name}_hs",
                    block0="6x6", quality=cfg.astc_quality, preset="quality", astc_codec=codec, device=device,
                )
                _, _, [g0_mlp_c, g1_mlp_c], _ = export_and_eval_custom_grids(
                    g0_mlp, g1_mlp, m_mlp.decoder, mat, assets_root / f"ctrl_swap_{mat_name}_mlp",
                    block0="6x6", quality=cfg.astc_quality, preset="quality", astc_codec=codec, device=device,
                )
                eps0_hs, eps1_hs = g0_hs_c - g0_hs, g1_hs_c - g1_hs
                eps0_mlp, eps1_mlp = g0_mlp_c - g0_mlp, g1_mlp_c - g1_mlp
                # Inject MLP's larger ASTC error field into Hard-Swish decoder, and Hard-Swish's smaller error field into MLP decoder!
                rec_hs_with_mlp_noise = decode_grids_with_decoder(m_hs.decoder, g0_hs + eps0_mlp, g1_hs + eps1_mlp, 512, 512, device=device)
                rec_mlp_with_hs_noise = decode_grids_with_decoder(m_mlp.decoder, g0_mlp + eps0_hs, g1_mlp + eps1_hs, 512, 512, device=device)
                ctrl_rows.append({
                    "material": mat_name, "preset": "quality_cross_swap", "activation": "hs_dec_with_mlp_astc_noise",
                    "pre_astc_psnr": float("nan"),
                    "real_astc_psnr": float(evaluate_pbr_reconstruction(mat, rec_hs_with_mlp_noise, compute_ssim=False)["overall"]["channel_weighted_psnr"]),
                    "drop_real_astc_db": float("nan"),
                    "latent_eps_mse": float(0.5 * (np.mean(eps0_mlp**2) + np.mean(eps1_mlp**2))),
                })
                ctrl_rows.append({
                    "material": mat_name, "preset": "quality_cross_swap", "activation": "mlp_dec_with_hs_astc_noise",
                    "pre_astc_psnr": float("nan"),
                    "real_astc_psnr": float(evaluate_pbr_reconstruction(mat, rec_mlp_with_hs_noise, compute_ssim=False)["overall"]["channel_weighted_psnr"]),
                    "drop_real_astc_db": float("nan"),
                    "latent_eps_mse": float(0.5 * (np.mean(eps0_hs**2) + np.mean(eps1_hs**2))),
                })

        # ---- Main 3 Configs x 3 Seeds for M4-B, M4-C, M4-D, M3 ----
        for cspec in configs:
            preset = str(cspec["preset"])
            blk = str(cspec["block"])
            cname = str(cspec["name"])
            for seed in cfg.seeds:
                model, _ = _get_or_train_base_fntc(cfg, mat, preset, seed, activation="hard_swish")
                g0 = model.grids[0].detach().numpy()
                g1 = model.grids[1].detach().numpy()
                tag_id = f"{mat_name}__{cname}__s{seed}"

                # --- A) M4-C (11-candidate block selection + M4-B rank flips) ---
                m4c_dir = assets_root / "m4c" / tag_id
                res_m4c = select_astc_block_candidates(
                    model.decoder, g0, g1, mat, m4c_dir,
                    block=blk, quality=cfg.astc_quality, num_candidates=11,
                    selection_modes=("latent_mse", "decoder_quad", "material_true"),
                    preset=preset, astc_codec=codec, device=device,
                )
                # M4-B metric rank comparison on the generated 11 candidates
                cand_dir = m4c_dir / "_candidates"
                c_codec = OfficialASTCCodec(block=blk, quality=cfg.astc_quality)
                g0_cands, g1_cands = [], []
                for idx, tag in enumerate(res_m4c["candidate_tags_0"]):
                    u, _ = c_codec.decode_file_to_rgba(cand_dir / f"g0_c{idx}_{tag}.astc", color_profile="linear")
                    g0_cands.append(uint8_to_feature_np(u, qspec, dequant_mode="official"))
                for idx, tag in enumerate(res_m4c["candidate_tags_1"]):
                    u, _ = c_codec.decode_file_to_rgba(cand_dir / f"g1_c{idx}_{tag}.astc", color_profile="linear")
                    g1_cands.append(uint8_to_feature_np(u, qspec, dequant_mode="official"))

                m4b = evaluate_local_distortion_metrics(
                    model.decoder, g0, g1, g0_cands, g1_cands, mat=mat, block=blk, device=device
                )
                # Alternating Grid-1 M_blk shift check when Grid 0 is replaced by ASTC decoded g0
                bm_fp = compute_local_block_metrics(model.decoder, g0, g1, mat=mat, block0=blk, device=device)
                bm_alt = compute_local_block_metrics(model.decoder, g0_cands[0], g1, mat=mat, block0=blk, device=device)
                m_blk1_shift_rel = float(
                    np.linalg.norm(bm_alt["M_blk1"] - bm_fp["M_blk1"]) / max(np.linalg.norm(bm_fp["M_blk1"]), 1e-12)
                )
                m4b_rows.append({
                    "material": mat_name, "config": cname, "preset": preset, "block": blk, "seed": seed,
                    "offdiag_cross_texture_energy_frac": m4b["offdiag_cross_texture_energy_frac"],
                    "m_blk1_shift_after_g0_astc_rel": m_blk1_shift_rel,
                    "g0_rank_diff_vs_euclid_global_diag": m4b["g0_rank_diff_vs_euclid_global_diag"],
                    "g0_rank_diff_vs_euclid_local_diag": m4b["g0_rank_diff_vs_euclid_local_diag"],
                    "g0_rank_diff_vs_euclid_local_full": m4b["g0_rank_diff_vs_euclid_local_full"],
                    "g1_rank_diff_vs_euclid_global_diag": m4b["g1_rank_diff_vs_euclid_global_diag"],
                    "g1_rank_diff_vs_euclid_local_diag": m4b["g1_rank_diff_vs_euclid_local_diag"],
                    "g1_rank_diff_vs_euclid_local_full": m4b["g1_rank_diff_vs_euclid_local_full"],
                    "g0_rank_diff_local_full_vs_gdiag": m4b["g0_rank_diff_local_full_vs_gdiag"],
                    "g1_rank_diff_local_full_vs_gdiag": m4b["g1_rank_diff_local_full_vs_gdiag"],
                })

                for mname, mres in res_m4c["modes"].items():
                    row_c = {
                        "material": mat_name, "config": cname, "preset": preset, "block": blk, "seed": seed,
                        "pool_seconds": res_m4c["pool_seconds"],
                        "num_candidates": res_m4c["num_candidates"],
                        **{k: v for k, v in mres.items() if k not in ("cand_hist_g0", "cand_hist_g1", "per_map_json")},
                        "cand_hist_g0": json.dumps(mres["cand_hist_g0"]),
                        "cand_hist_g1": json.dumps(mres["cand_hist_g1"]),
                    }
                    m4c_rows.append(row_c)

                # Thorough single-encode control on seed 0
                if seed == 0:
                    thorough_codec = OfficialASTCCodec(block=blk, quality="thorough")
                    t_th = time.perf_counter()
                    r_th, _, _, _ = export_and_eval_custom_grids(
                        g0, g1, model.decoder, mat, assets_root / "m4c_thorough_ctrl" / tag_id,
                        block0=blk, quality="thorough", preset=preset, astc_codec=thorough_codec, device=device,
                    )
                    dt_th = time.perf_counter() - t_th
                    m4c_rows.append({
                        "material": mat_name, "config": cname, "preset": preset, "block": blk, "seed": seed,
                        "mode": "single_thorough_ctrl",
                        "pool_seconds": dt_th, "select_seconds": 0.0, "total_seconds": dt_th, "num_candidates": 1,
                        **{k: v for k, v in r_th.items() if k != "per_map_json"},
                    })

                # --- B) M4-D Latent Basis Transformations + Composed M4-D + M4-C + M1 ---
                for b_method in ("identity", "pca_rotation", "constrained_scaling", "decoder_metric_rotation", "small_joint_opt"):
                    dec_b, g0_b, g1_b, b_info = apply_latent_basis_transform(
                        model.decoder, g0, g1, method=b_method, mat=mat, device=device
                    )
                    b_dir = assets_root / "m4d" / tag_id / b_method
                    r_b_def, _, _, _ = export_and_eval_custom_grids(
                        g0_b, g1_b, dec_b, mat, b_dir / "default",
                        block0=blk, quality=cfg.astc_quality, preset=preset, astc_codec=codec, device=device,
                    )
                    cw_b = compute_global_channel_weights(dec_b, g0_b, g1_b, mat=mat, device=device)
                    r_b_cw, _, [g0_bcw, g1_bcw], [p0_bcw, p1_bcw] = export_and_eval_custom_grids(
                        g0_b, g1_b, dec_b, mat, b_dir / "cw",
                        block0=blk, quality=cfg.astc_quality, cw0=cw_b["cw0"], cw1=cw_b["cw1"],
                        preset=preset, astc_codec=codec, device=device,
                    )
                    # Check RGBA8 pre-ASTC quality after transform
                    g0_bu8 = uint8_to_feature_np(feature_to_uint8_np(g0_b, qspec), qspec, dequant_mode="official")
                    g1_bu8 = uint8_to_feature_np(feature_to_uint8_np(g1_b, qspec), qspec, dequant_mode="official")
                    rec_u8 = decode_grids_with_decoder(dec_b, g0_bu8, g1_bu8, 512, 512, device=device)
                    rgba8_psnr = float(evaluate_pbr_reconstruction(mat, rec_u8, compute_ssim=False)["overall"]["channel_weighted_psnr"])

                    m4d_row: Dict[str, Any] = {
                        "material": mat_name, "config": cname, "preset": preset, "block": blk, "seed": seed,
                        "basis_method": b_method,
                        "pre_quant_max_output_diff": b_info["pre_quant_max_output_diff"],
                        "cond_A0": b_info["cond_A0"],
                        "cond_A1": b_info["cond_A1"],
                        "clipped_frac_g0": b_info["clipped_frac_g0"],
                        "clipped_frac_g1": b_info["clipped_frac_g1"],
                        "rgba8_psnr": rgba8_psnr,
                        "astc_default_psnr": r_b_def["channel_weighted_psnr"],
                        "astc_default_normal_deg": r_b_def["normal_ang_mean_deg"],
                        "astc_cw_psnr": r_b_cw["channel_weighted_psnr"],
                        "astc_cw_normal_deg": r_b_cw["normal_ang_mean_deg"],
                        "astc_cw_latent_mse": r_b_cw["latent_mse"],
                    }
                    # Composed pipeline evaluation on identity and small_joint_opt (and decoder_metric_rotation)
                    if b_method in ("identity", "small_joint_opt", "decoder_metric_rotation"):
                        sel_b = select_astc_block_candidates(
                            dec_b, g0_b, g1_b, mat, b_dir / "m4c",
                            block=blk, quality=cfg.astc_quality, num_candidates=11,
                            selection_modes=("latent_mse", "decoder_quad", "material_true"),
                            preset=preset, astc_codec=codec, device=device,
                        )
                        mt = sel_b["modes"]["material_true"]
                        lm = sel_b["modes"]["latent_mse"]
                        dq = sel_b["modes"]["decoder_quad"]
                        # M1 post-FT on top of material_true ASTC grids!
                        c_dec = OfficialASTCCodec(block=blk, quality=cfg.astc_quality)
                        u0_m, _ = c_dec.decode_file_to_rgba(Path(mt["p0_path"]), color_profile="linear")
                        u1_m, _ = c_dec.decode_file_to_rgba(Path(mt["p1_path"]), color_profile="linear")
                        g0_m = uint8_to_feature_np(u0_m, qspec, dequant_mode="official")
                        g1_m = uint8_to_feature_np(u1_m, qspec, dequant_mode="official")
                        r_ft, _, _ = _eval_and_save_finetuned_on_grids(
                            dec_b, g0_m, g1_m, Path(mt["p0_path"]), Path(mt["p1_path"]),
                            mat, b_dir / "m4c_plus_m1", block0=blk, steps=800, seed=seed, device=device,
                        )
                        m4d_row.update({
                            "cand_latent_mse_psnr": lm["channel_weighted_psnr"],
                            "cand_decoder_quad_psnr": dq["channel_weighted_psnr"],
                            "cand_material_true_psnr": mt["channel_weighted_psnr"],
                            "cand_material_true_normal_deg": mt["normal_ang_mean_deg"],
                            "cand_mat_plus_m1_psnr": r_ft["channel_weighted_psnr"],
                            "cand_mat_plus_m1_normal_deg": r_ft["normal_ang_mean_deg"],
                        })
                    m4d_rows.append(m4d_row)

                # --- C) M3: ASTC-in-the-Loop STE vs Equal-Extra-Step M0_ext Control ---
                # 1. Equal extra steps control (1000 standard FNTC steps from M0, same cosine decay)
                m0_ext_dir = root / "m0_ext_models" / tag_id
                if (m0_ext_dir / "model.pt").exists():
                    m_ext, pl_ext = _load_fntc_checkpoint(m0_ext_dir)
                    t_ext_s = float(pl_ext.get("train_seconds", 0.0))
                else:
                    m_ext = copy.deepcopy(model)
                    m_ext.use_grid_sample = True
                    spec_ext = cfg.train_spec_for_size(
                        512, steps=600, lr_grid0=0.0005, lr_grid1=0.001, lr_decoder=0.0005, device=device
                    )
                    out_ext = train_fntc_regularized(
                        m_ext, mat, spec_ext, reg_type="none", reg_weight=0.0, seed=seed + 500
                    )
                    _save_fntc_checkpoint(m_ext, out_ext, m0_ext_dir)
                    m_ext = m_ext.cpu().eval()
                    t_ext_s = out_ext.seconds

                r_ext_def, _, _, _ = export_and_eval_custom_grids(
                    m_ext.grids[0].detach().numpy(), m_ext.grids[1].detach().numpy(), m_ext.decoder, mat,
                    assets_root / "m3_ctrl" / tag_id, block0=blk, quality=cfg.astc_quality,
                    preset=preset, astc_codec=codec, device=device,
                )
                m3_rows.append({
                    "material": mat_name, "config": cname, "preset": preset, "block": blk, "seed": seed,
                    "variant": "M0_ext_equal_steps_ctrl", "train_seconds": t_ext_s,
                    "mean_cache_drift_rms": 0.0, "max_cache_drift_rms": 0.0,
                    "astc_default_psnr": r_ext_def["channel_weighted_psnr"],
                    "normal_ang_mean_deg": r_ext_def["normal_ang_mean_deg"],
                    "latent_mse": r_ext_def["latent_mse"],
                })

                # 2. M3 ASTC-in-the-loop STE (600 steps, gentle LR, refresh real astcenc every 50 steps)
                m3_dir = root / "m3_aitl_models" / tag_id
                if (m3_dir / "model.pt").exists():
                    m3, pl_m3 = _load_fntc_checkpoint(m3_dir)
                    m3_diag = pl_m3.get("diagnostics", {})
                    t_m3_s = float(pl_m3.get("train_seconds", 0.0))
                else:
                    m3 = copy.deepcopy(model)
                    m3.use_grid_sample = True
                    spec_m3 = cfg.train_spec_for_size(
                        512, steps=600, lr_grid0=0.0005, lr_grid1=0.001, lr_decoder=0.0005, device=device
                    )
                    out_m3 = train_fntc_astc_in_loop(
                        m3, mat, spec_m3, block=blk, astc_quality="fast",
                        refresh_every=50, warmup_steps=50, ste_alpha_end=1.0, alternate_decoder_steps=100, seed=seed + 500,
                    )
                    _save_fntc_checkpoint(m3, out_m3, m3_dir)
                    m3 = m3.cpu().eval()
                    m3_diag = out_m3.diagnostics
                    t_m3_s = out_m3.seconds

                g0_m3, g1_m3 = m3.grids[0].detach().numpy(), m3.grids[1].detach().numpy()
                r_m3_def, _, _, _ = export_and_eval_custom_grids(
                    g0_m3, g1_m3, m3.decoder, mat, assets_root / "m3" / tag_id / "default",
                    block0=blk, quality=cfg.astc_quality, preset=preset, astc_codec=codec, device=device,
                )
                mean_drift = float(m3_diag.get("mean_cache_drift_rms", 0.0))
                max_drift = float(m3_diag.get("max_cache_drift_rms", 0.0))
                m3_rows.append({
                    "material": mat_name, "config": cname, "preset": preset, "block": blk, "seed": seed,
                    "variant": "M3_astc_in_loop_default", "train_seconds": t_m3_s,
                    "mean_cache_drift_rms": mean_drift, "max_cache_drift_rms": max_drift,
                    "astc_default_psnr": r_m3_def["channel_weighted_psnr"],
                    "normal_ang_mean_deg": r_m3_def["normal_ang_mean_deg"],
                    "latent_mse": r_m3_def["latent_mse"],
                })

                # Also check M3 + M4-D + M4-C + M1 composition in Phase 2!
                dec_m3b, g0_m3b, g1_m3b, _ = apply_latent_basis_transform(
                    m3.decoder, g0_m3, g1_m3, method="small_joint_opt", mat=mat, device=device
                )
                sel_m3 = select_astc_block_candidates(
                    dec_m3b, g0_m3b, g1_m3b, mat, assets_root / "m3" / tag_id / "m4dc",
                    block=blk, quality=cfg.astc_quality, num_candidates=11,
                    selection_modes=("decoder_quad", "material_true"),
                    preset=preset, astc_codec=codec, device=device,
                )
                mt3 = sel_m3["modes"]["material_true"]
                c_dec = OfficialASTCCodec(block=blk, quality=cfg.astc_quality)
                u0_3, _ = c_dec.decode_file_to_rgba(Path(mt3["p0_path"]), color_profile="linear")
                u1_3, _ = c_dec.decode_file_to_rgba(Path(mt3["p1_path"]), color_profile="linear")
                r_m3_full, _, _ = _eval_and_save_finetuned_on_grids(
                    dec_m3b,
                    uint8_to_feature_np(u0_3, qspec, dequant_mode="official"),
                    uint8_to_feature_np(u1_3, qspec, dequant_mode="official"),
                    Path(mt3["p0_path"]), Path(mt3["p1_path"]),
                    mat, assets_root / "m3" / tag_id / "m4dc_m1",
                    block0=blk, steps=800, seed=seed, device=device,
                )
                m3_rows.append({
                    "material": mat_name, "config": cname, "preset": preset, "block": blk, "seed": seed,
                    "variant": "M3_plus_M4DC_M1", "train_seconds": t_m3_s,
                    "mean_cache_drift_rms": mean_drift, "max_cache_drift_rms": max_drift,
                    "astc_default_psnr": r_m3_full["channel_weighted_psnr"],
                    "normal_ang_mean_deg": r_m3_full["normal_ang_mean_deg"],
                    "latent_mse": mt3["latent_mse"],
                })

            print(f"[phase2_mech] completed {mat_name} {cname}", flush=True)

    pd.DataFrame(m4b_rows).to_csv(m4b_csv, index=False)
    pd.DataFrame(m4c_rows).to_csv(m4c_csv, index=False)
    pd.DataFrame(m4d_rows).to_csv(m4d_csv, index=False)
    pd.DataFrame(m3_rows).to_csv(m3_csv, index=False)
    pd.DataFrame(ctrl_rows).to_csv(ctrl_csv, index=False)
    return {
        "m4b_csv": str(m4b_csv),
        "m4c_csv": str(m4c_csv),
        "m4d_csv": str(m4d_csv),
        "m3_csv": str(m3_csv),
        "ctrl_csv": str(ctrl_csv),
    }


# --------------------------------------------------------------------------------------
# Phase 3: Full 6-Material x 3-Seed Ablation (M0-M6), Direct ASTC Frontier, Asymmetric Bits
# --------------------------------------------------------------------------------------

def run_phase3_full(
    cfg: Any,
    root: Path,
    *,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    from .exp005 import _get_or_train_base_fntc, _load_fntc_checkpoint, _save_fntc_checkpoint

    abl_csv = root / "phase3_ablation.csv"
    dir_csv = root / "phase3_direct_astc.csv"
    asym_csv = root / "phase3_fntc_asymmetric.csv"

    if skip_existing and abl_csv.exists() and dir_csv.exists() and asym_csv.exists():
        return {"ablation_csv": str(abl_csv), "direct_astc_csv": str(dir_csv), "asymmetric_csv": str(asym_csv)}

    pbr_root = Path(cfg.pbr_root)
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assets_root = root / "phase3_assets"
    assets_root.mkdir(parents=True, exist_ok=True)
    qspec = DEFAULT_QUANT_SPEC

    best_reg_type, best_reg_w = _best_m2_from_phase1(root)
    print(f"[phase3_full] using best Phase 1 M2 regularizer: {best_reg_type} (w={best_reg_w})", flush=True)

    # ---- 1. Direct ASTC Complete Pareto Frontier (512^2 + 1024^2 across all 6 materials) ----
    if not (skip_existing and dir_csv.exists()):
        mats_512 = [load_pbr_material(m, size=512, pbr_root=pbr_root, seed=cfg.data_seed) for m in cfg.all_materials]
        mats_1024 = [load_pbr_material(m, size=1024, pbr_root=pbr_root, seed=cfg.data_seed) for m in cfg.all_materials]
        dir_rows = collect_direct_astc_frontier(
            mats_512, blocks=cfg.direct_astc_blocks, quality=cfg.astc_quality, include_thorough_blocks=("6x6", "8x8")
        )
        dir_rows.extend(
            collect_direct_astc_frontier(
                mats_1024, blocks=("4x4", "6x6", "8x8", "10x10", "12x12"), quality=cfg.astc_quality, include_thorough_blocks=("6x6",)
            )
        )
        pd.DataFrame(dir_rows).to_csv(dir_csv, index=False)
        print(f"[phase3_full] Direct ASTC frontier saved ({len(dir_rows)} rows)", flush=True)

    # ---- 2. Separate FNTC Asymmetric Grid0/Grid1 Block-Size Rate-Allocation Study (512 perf, seed 0) ----
    if not (skip_existing and asym_csv.exists()):
        asym_rows: List[Dict[str, Any]] = []
        asym_pairs = [("4x4", "8x8"), ("5x5", "8x8"), ("6x6", "8x8"), ("6x6", "10x10"), ("8x8", "6x6"), ("8x8", "10x10")]
        for mat_name in cfg.all_materials:
            mat = load_pbr_material(mat_name, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
            model, _ = _get_or_train_base_fntc(cfg, mat, "performance", 0, activation="hard_swish")
            g0, g1 = model.grids[0].detach().numpy(), model.grids[1].detach().numpy()
            for b0, b1 in asym_pairs:
                # M0 asymmetric
                r_a0, rec_a0, [g0_c, g1_c], [p0_a, p1_a] = export_and_eval_custom_grids(
                    g0, g1, model.decoder, mat,
                    assets_root / "asymmetric" / f"{mat_name}__{b0}_{b1}" / "M0",
                    block0=b0, block1=b1, quality=cfg.astc_quality, preset="performance",
                    astc_codec=codec, device=device,
                )
                ev_a0 = evaluate_pbr_reconstruction(mat, rec_a0, compute_ssim=True)
                bf0 = _asset_byte_fields(
                    p0_a, p1_a, model.decoder, assets_root / "asymmetric" / f"{mat_name}__{b0}_{b1}" / "M0" / "decoder.npz",
                    g0.shape[:2], g1.shape[:2], b0, b1, mat.num_pixels,
                )
                asym_rows.append({
                    "study": "separate_rate_allocation_asymmetric_blocks",
                    "material": mat_name, "block0": b0, "block1": b1, "method": "M0_asym",
                    **_extract_per_map_summary(ev_a0),
                    **bf0,
                })
                # M4-D + M4-A (-cw) + M1 asymmetric
                dec_ab, g0_ab, g1_ab, _ = apply_latent_basis_transform(
                    model.decoder, g0, g1, method="decoder_metric_rotation", mat=mat, device=device
                )
                cw_ab = compute_global_channel_weights(dec_ab, g0_ab, g1_ab, mat=mat, device=device)
                _, _, [g0_ac, g1_ac], [p0_b, p1_b] = export_and_eval_custom_grids(
                    g0_ab, g1_ab, dec_ab, mat,
                    assets_root / "asymmetric" / f"{mat_name}__{b0}_{b1}" / "M4DA_M1",
                    block0=b0, block1=b1, quality=cfg.astc_quality, cw0=cw_ab["cw0"], cw1=cw_ab["cw1"],
                    preset="performance", astc_codec=codec, device=device,
                )
                r_aft, _, _ = _eval_and_save_finetuned_on_grids(
                    dec_ab, g0_ac, g1_ac, p0_b, p1_b, mat,
                    assets_root / "asymmetric" / f"{mat_name}__{b0}_{b1}" / "M4DA_M1",
                    block0=b0, block1=b1, steps=800, seed=0, device=device,
                )
                asym_rows.append({
                    "study": "separate_rate_allocation_asymmetric_blocks",
                    "material": mat_name, "block0": b0, "block1": b1, "method": "M4DA_plus_M1_asym",
                    **{k: v for k, v in r_aft.items() if k not in ("p0_path", "p1_path", "dec_path")},
                })
        pd.DataFrame(asym_rows).to_csv(asym_csv, index=False)
        print(f"[phase3_full] Asymmetric block allocation saved ({len(asym_rows)} rows)", flush=True)

    # ---- 3. Full M0..M6 Ablation across 6 Materials x 3 Seeds x {main + 1024 ext} ----
    if not (skip_existing and abl_csv.exists()):
        all_configs = list(cfg.main_configs) + list(cfg.ext_configs)
        abl_rows: List[Dict[str, Any]] = []

        for cspec in all_configs:
            sz = int(cspec["size"])
            preset = str(cspec["preset"])
            blk = str(cspec["block"])
            cname = str(cspec["name"])
            tspec = cfg.train_spec_for_size(sz, device=device)

            for mat_name in cfg.all_materials:
                mat = load_pbr_material(mat_name, size=sz, pbr_root=pbr_root, seed=cfg.data_seed)
                for seed in cfg.seeds:
                    tag_id = f"{mat_name}__{cname}__s{seed}"
                    model, _ = _get_or_train_base_fntc(cfg, mat, preset, seed, activation="hard_swish")
                    g0, g1 = model.grids[0].detach().numpy(), model.grids[1].detach().numpy()

                    # Pre-ASTC reference
                    pre_rec = decode_grids_with_decoder(model.decoder, g0, g1, sz, sz, device=device)
                    pre_psnr = float(evaluate_pbr_reconstruction(mat, pre_rec, compute_ssim=False)["overall"]["channel_weighted_psnr"])

                    # --- M0: Original FNTC + standard ASTC ---
                    m0_dir = assets_root / "ablation" / tag_id / "M0"
                    r_m0, rec_m0, [g0_m0, g1_m0], [p0_m0, p1_m0] = export_and_eval_custom_grids(
                        g0, g1, model.decoder, mat, m0_dir, block0=blk, quality=cfg.astc_quality,
                        preset=preset, astc_codec=codec, device=device,
                    )
                    bf_m0 = _asset_byte_fields(p0_m0, p1_m0, model.decoder, m0_dir / "decoder.npz", g0.shape[:2], g1.shape[:2], blk, blk, mat.num_pixels)
                    rend_m0 = evaluate_pbr_shaded_rendering(mat, rec_m0, compute_ssim=True)
                    ev_m0 = evaluate_pbr_reconstruction(mat, rec_m0, compute_ssim=True)
                    abl_rows.append({
                        "material": mat_name, "size": sz, "config": cname, "preset": preset, "block": blk, "seed": seed,
                        "method": "M0", "pre_astc_psnr": pre_psnr,
                        **_extract_per_map_summary(ev_m0), **bf_m0, **rend_m0, "latent_mse": r_m0["latent_mse"],
                    })

                    # --- M1: Frozen M0 ASTC + Post-ASTC Decoder Fine-Tuning ---
                    m1_dir = assets_root / "ablation" / tag_id / "M1"
                    r_m1, _, _ = _eval_and_save_finetuned_on_grids(
                        model.decoder, g0_m0, g1_m0, p0_m0, p1_m0, mat, m1_dir,
                        block0=blk, steps=800, seed=seed, device=device, with_render=True,
                    )
                    abl_rows.append({
                        "material": mat_name, "size": sz, "config": cname, "preset": preset, "block": blk, "seed": seed,
                        "method": "M1", "pre_astc_psnr": pre_psnr, "latent_mse": r_m0["latent_mse"],
                        **{k: v for k, v in r_m1.items() if k not in ("p0_path", "p1_path", "dec_path")},
                    })

                    # --- M2: Feature Regularization (best Phase 1 reg, standard ASTC) ---
                    m2_ckpt = root / "phase3_m2_models" / f"{mat_name}__sz{sz}__{preset}__blk{blk}__s{seed}"
                    if (m2_ckpt / "model.pt").exists():
                        m2_mod, _ = _load_fntc_checkpoint(m2_ckpt)
                    else:
                        sweep_ckpt = root / "m2_sweep_models" / f"{mat_name}__perf_6x6__{best_reg_type}_w{best_reg_w}__s0"
                        if sz == 512 and preset == "performance" and blk == "6x6" and seed == 0 and (sweep_ckpt / "model.pt").exists():
                            m2_mod, _ = _load_fntc_checkpoint(sweep_ckpt)
                        else:
                            m2_mod = FNTCModel(
                                height=sz, width=sz, out_channels=mat.num_channels,
                                preset=preset, activation="hard_swish", use_grid_sample=True, seed=seed,
                            )
                            out_m2 = train_fntc_regularized(
                                m2_mod, mat, tspec, reg_type=best_reg_type, reg_weight=best_reg_w, reg_block=blk, seed=seed
                            )
                            _save_fntc_checkpoint(m2_mod, out_m2, m2_ckpt)
                            m2_mod = m2_mod.cpu().eval()
                    g0_m2, g1_m2 = m2_mod.grids[0].detach().numpy(), m2_mod.grids[1].detach().numpy()
                    pre_rec_m2 = decode_grids_with_decoder(m2_mod.decoder, g0_m2, g1_m2, sz, sz, device=device)
                    pre_psnr_m2 = float(evaluate_pbr_reconstruction(mat, pre_rec_m2, compute_ssim=False)["overall"]["channel_weighted_psnr"])
                    m2_dir = assets_root / "ablation" / tag_id / "M2"
                    r_m2, rec_m2, _, [p0_m2, p1_m2] = export_and_eval_custom_grids(
                        g0_m2, g1_m2, m2_mod.decoder, mat, m2_dir, block0=blk, quality=cfg.astc_quality,
                        preset=preset, astc_codec=codec, device=device,
                    )
                    bf_m2 = _asset_byte_fields(p0_m2, p1_m2, m2_mod.decoder, m2_dir / "decoder.npz", g0_m2.shape[:2], g1_m2.shape[:2], blk, blk, mat.num_pixels)
                    rend_m2 = evaluate_pbr_shaded_rendering(mat, rec_m2, compute_ssim=True)
                    ev_m2 = evaluate_pbr_reconstruction(mat, rec_m2, compute_ssim=True)
                    abl_rows.append({
                        "material": mat_name, "size": sz, "config": cname, "preset": preset, "block": blk, "seed": seed,
                        "method": "M2", "pre_astc_psnr": pre_psnr_m2,
                        **_extract_per_map_summary(ev_m2), **bf_m2, **rend_m2, "latent_mse": r_m2["latent_mse"],
                    })

                    # --- M3: ASTC-in-the-Loop STE (gentle 600 steps from M0, fresh final encode) ---
                    m3_ckpt = root / "m3_aitl_models" / tag_id
                    if (m3_ckpt / "model.pt").exists():
                        m3_mod, _ = _load_fntc_checkpoint(m3_ckpt)
                    else:
                        m3_mod = copy.deepcopy(model)
                        m3_mod.use_grid_sample = True
                        spec_m3 = cfg.train_spec_for_size(
                            sz, steps=600, lr_grid0=0.0005, lr_grid1=0.001, lr_decoder=0.0005, device=device
                        )
                        out_m3 = train_fntc_astc_in_loop(
                            m3_mod, mat, spec_m3, block=blk, astc_quality="fast",
                            refresh_every=50, warmup_steps=50, ste_alpha_end=1.0, alternate_decoder_steps=100, seed=seed + 500,
                        )
                        _save_fntc_checkpoint(m3_mod, out_m3, m3_ckpt)
                        m3_mod = m3_mod.cpu().eval()
                    g0_m3, g1_m3 = m3_mod.grids[0].detach().numpy(), m3_mod.grids[1].detach().numpy()
                    pre_rec_m3 = decode_grids_with_decoder(m3_mod.decoder, g0_m3, g1_m3, sz, sz, device=device)
                    pre_psnr_m3 = float(evaluate_pbr_reconstruction(mat, pre_rec_m3, compute_ssim=False)["overall"]["channel_weighted_psnr"])
                    m3_dir = assets_root / "ablation" / tag_id / "M3"
                    r_m3, rec_m3, _, [p0_m3, p1_m3] = export_and_eval_custom_grids(
                        g0_m3, g1_m3, m3_mod.decoder, mat, m3_dir, block0=blk, quality=cfg.astc_quality,
                        preset=preset, astc_codec=codec, device=device,
                    )
                    bf_m3 = _asset_byte_fields(p0_m3, p1_m3, m3_mod.decoder, m3_dir / "decoder.npz", g0_m3.shape[:2], g1_m3.shape[:2], blk, blk, mat.num_pixels)
                    rend_m3 = evaluate_pbr_shaded_rendering(mat, rec_m3, compute_ssim=True)
                    ev_m3 = evaluate_pbr_reconstruction(mat, rec_m3, compute_ssim=True)
                    abl_rows.append({
                        "material": mat_name, "size": sz, "config": cname, "preset": preset, "block": blk, "seed": seed,
                        "method": "M3", "pre_astc_psnr": pre_psnr_m3,
                        **_extract_per_map_summary(ev_m3), **bf_m3, **rend_m3, "latent_mse": r_m3["latent_mse"],
                    })

                    # --- M4C_only: Decoder-Aware ASTC Block Candidate Selection (no basis transform) ---
                    sel_m4c = select_astc_block_candidates(
                        model.decoder, g0, g1, mat, assets_root / "ablation" / tag_id / "M4C_only",
                        block=blk, quality=cfg.astc_quality, num_candidates=11,
                        selection_modes=("material_true",), preset=preset, astc_codec=codec, device=device,
                    )
                    mt_only = sel_m4c["modes"]["material_true"]
                    c_blk = OfficialASTCCodec(block=blk, quality=cfg.astc_quality)
                    u0_4c, _ = c_blk.decode_file_to_rgba(Path(mt_only["p0_path"]), color_profile="linear")
                    u1_4c, _ = c_blk.decode_file_to_rgba(Path(mt_only["p1_path"]), color_profile="linear")
                    rec_m4c = decode_grids_with_decoder(
                        model.decoder,
                        uint8_to_feature_np(u0_4c, qspec, dequant_mode="official"),
                        uint8_to_feature_np(u1_4c, qspec, dequant_mode="official"),
                        sz, sz, device=device,
                    )
                    bf_4c = _asset_byte_fields(Path(mt_only["p0_path"]), Path(mt_only["p1_path"]), model.decoder, Path(mt_only["dec_path"]), g0.shape[:2], g1.shape[:2], blk, blk, mat.num_pixels)
                    rend_4c = evaluate_pbr_shaded_rendering(mat, rec_m4c, compute_ssim=True)
                    ev_4c = evaluate_pbr_reconstruction(mat, rec_m4c, compute_ssim=True)
                    abl_rows.append({
                        "material": mat_name, "size": sz, "config": cname, "preset": preset, "block": blk, "seed": seed,
                        "method": "M4_cand_only", "pre_astc_psnr": pre_psnr,
                        **_extract_per_map_summary(ev_4c), **bf_4c, **rend_4c, "latent_mse": mt_only["latent_mse"],
                    })

                    # --- M4: Decoder-Aware Basis Transform (M4-D eigenbasis) + Candidate Selection (M4-C) ---
                    dec_m4, g0_m4, g1_m4, _ = apply_latent_basis_transform(
                        model.decoder, g0, g1, method="decoder_metric_rotation", mat=mat, device=device
                    )
                    sel_m4 = select_astc_block_candidates(
                        dec_m4, g0_m4, g1_m4, mat, assets_root / "ablation" / tag_id / "M4",
                        block=blk, quality=cfg.astc_quality, num_candidates=11,
                        selection_modes=("material_true",), preset=preset, astc_codec=codec, device=device,
                    )
                    mt4 = sel_m4["modes"]["material_true"]
                    u0_4, _ = c_blk.decode_file_to_rgba(Path(mt4["p0_path"]), color_profile="linear")
                    u1_4, _ = c_blk.decode_file_to_rgba(Path(mt4["p1_path"]), color_profile="linear")
                    g0_4d = uint8_to_feature_np(u0_4, qspec, dequant_mode="official")
                    g1_4d = uint8_to_feature_np(u1_4, qspec, dequant_mode="official")
                    rec_m4 = decode_grids_with_decoder(dec_m4, g0_4d, g1_4d, sz, sz, device=device)
                    bf_m4 = _asset_byte_fields(Path(mt4["p0_path"]), Path(mt4["p1_path"]), dec_m4, Path(mt4["dec_path"]), g0.shape[:2], g1.shape[:2], blk, blk, mat.num_pixels)
                    rend_m4 = evaluate_pbr_shaded_rendering(mat, rec_m4, compute_ssim=True)
                    ev_m4 = evaluate_pbr_reconstruction(mat, rec_m4, compute_ssim=True)
                    abl_rows.append({
                        "material": mat_name, "size": sz, "config": cname, "preset": preset, "block": blk, "seed": seed,
                        "method": "M4", "pre_astc_psnr": pre_psnr,
                        **_extract_per_map_summary(ev_m4), **bf_m4, **rend_m4, "latent_mse": mt4["latent_mse"],
                    })

                    # --- M4+M1: Decoder-Aware ASTC + Post-ASTC Decoder FT (no Feature Opt) ---
                    r_m41, _, _ = _eval_and_save_finetuned_on_grids(
                        dec_m4, g0_4d, g1_4d, Path(mt4["p0_path"]), Path(mt4["p1_path"]),
                        mat, assets_root / "ablation" / tag_id / "M4_plus_M1",
                        block0=blk, steps=800, seed=seed, device=device, with_render=True,
                    )
                    abl_rows.append({
                        "material": mat_name, "size": sz, "config": cname, "preset": preset, "block": blk, "seed": seed,
                        "method": "M4_plus_M1", "pre_astc_psnr": pre_psnr, "latent_mse": mt4["latent_mse"],
                        **{k: v for k, v in r_m41.items() if k not in ("p0_path", "p1_path", "dec_path")},
                    })

                    # --- M5: Feature Opt (M2 endpoint_fit) + Decoder-Aware ASTC (M4-D eigenbasis + M4-C) ---
                    dec_m5, g0_m5, g1_m5, _ = apply_latent_basis_transform(
                        m2_mod.decoder, g0_m2, g1_m2, method="decoder_metric_rotation", mat=mat, device=device
                    )
                    sel_m5 = select_astc_block_candidates(
                        dec_m5, g0_m5, g1_m5, mat, assets_root / "ablation" / tag_id / "M5",
                        block=blk, quality=cfg.astc_quality, num_candidates=11,
                        selection_modes=("material_true",), preset=preset, astc_codec=codec, device=device,
                    )
                    mt5 = sel_m5["modes"]["material_true"]
                    u0_5, _ = c_blk.decode_file_to_rgba(Path(mt5["p0_path"]), color_profile="linear")
                    u1_5, _ = c_blk.decode_file_to_rgba(Path(mt5["p1_path"]), color_profile="linear")
                    g0_5d = uint8_to_feature_np(u0_5, qspec, dequant_mode="official")
                    g1_5d = uint8_to_feature_np(u1_5, qspec, dequant_mode="official")
                    rec_m5 = decode_grids_with_decoder(dec_m5, g0_5d, g1_5d, sz, sz, device=device)
                    bf_m5 = _asset_byte_fields(Path(mt5["p0_path"]), Path(mt5["p1_path"]), dec_m5, Path(mt5["dec_path"]), g0_m2.shape[:2], g1_m2.shape[:2], blk, blk, mat.num_pixels)
                    rend_m5 = evaluate_pbr_shaded_rendering(mat, rec_m5, compute_ssim=True)
                    ev_m5 = evaluate_pbr_reconstruction(mat, rec_m5, compute_ssim=True)
                    abl_rows.append({
                        "material": mat_name, "size": sz, "config": cname, "preset": preset, "block": blk, "seed": seed,
                        "method": "M5", "pre_astc_psnr": pre_psnr_m2,
                        **_extract_per_map_summary(ev_m5), **bf_m5, **rend_m5, "latent_mse": mt5["latent_mse"],
                    })

                    # --- M6: Full Joint (M2 Feature Opt + M4-D + M4-C + M1 Post-ASTC Decoder FT) ---
                    r_m6, _, _ = _eval_and_save_finetuned_on_grids(
                        dec_m5, g0_5d, g1_5d, Path(mt5["p0_path"]), Path(mt5["p1_path"]),
                        mat, assets_root / "ablation" / tag_id / "M6",
                        block0=blk, steps=800, seed=seed, device=device, with_render=True,
                    )
                    abl_rows.append({
                        "material": mat_name, "size": sz, "config": cname, "preset": preset, "block": blk, "seed": seed,
                        "method": "M6", "pre_astc_psnr": pre_psnr_m2, "latent_mse": mt5["latent_mse"],
                        **{k: v for k, v in r_m6.items() if k not in ("p0_path", "p1_path", "dec_path")},
                    })

                print(f"[phase3_full] completed {cname} / {mat_name} (3 seeds)", flush=True)
                pd.DataFrame(abl_rows).to_csv(root / "phase3_ablation_partial.csv", index=False)

        pd.DataFrame(abl_rows).to_csv(abl_csv, index=False)
        partial_p = root / "phase3_ablation_partial.csv"
        if partial_p.exists():
            partial_p.unlink()

    return {"ablation_csv": str(abl_csv), "direct_astc_csv": str(dir_csv), "asymmetric_csv": str(asym_csv)}


# --------------------------------------------------------------------------------------
# Task 8: Filtering & Mipmap Regression Validation
# --------------------------------------------------------------------------------------

def run_phase_filtering(
    cfg: Any,
    root: Path,
    *,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    from .exp005 import _get_or_train_base_fntc, _load_fntc_checkpoint

    filt_csv = root / "phase3_filtering_regression.csv"
    fact_csv = root / "phase3_filtering_factors.csv"
    if skip_existing and filt_csv.exists() and fact_csv.exists():
        return {"filtering_csv": str(filt_csv), "factors_csv": str(fact_csv)}

    pbr_root = Path(cfg.pbr_root)
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    filt_rows: List[Dict[str, Any]] = []
    fact_rows: List[Dict[str, Any]] = []

    for mat_name in cfg.phase1_materials:
        mat = load_pbr_material(mat_name, size=512, pbr_root=pbr_root, seed=cfg.data_seed)
        m_aff_q, _ = _get_or_train_base_fntc(cfg, mat, "quality", 0, activation="affine")
        m_hs_q, _ = _get_or_train_base_fntc(cfg, mat, "quality", 0, activation="hard_swish")
        m_hs_p, _ = _get_or_train_base_fntc(cfg, mat, "performance", 0, activation="hard_swish")
        fact_rows.extend(diagnose_mipmap_degradation_factors(m_aff_q, m_hs_q, m_hs_p, mat))

        for preset, cname, m_base in (("performance", "perf_512_6x6", m_hs_p), ("quality", "qual_512_6x6", m_hs_q)):
            g0, g1 = m_base.grids[0].detach().numpy(), m_base.grids[1].detach().numpy()
            # 1. M0
            filt_rows.extend(
                evaluate_model_filtering_regression(
                    m_base.decoder, g0, g1, mat, method_tag="M0", block="6x6", preset=preset,
                    astc_quality=cfg.astc_quality, astc_codec=codec,
                )
            )
            # 2. M1 (fine-tuned decoder loaded from phase1 or quick FT)
            c_blk = OfficialASTCCodec(block="6x6", quality=cfg.astc_quality)
            m0_p0 = root / "phase3_assets" / "ablation" / f"{mat_name}__{cname}__s0" / "M0" / "grid0.astc"
            m0_p1 = root / "phase3_assets" / "ablation" / f"{mat_name}__{cname}__s0" / "M0" / "grid1.astc"
            if m0_p0.exists() and m0_p1.exists():
                u0_m, _ = c_blk.decode_file_to_rgba(m0_p0, color_profile="linear")
                u1_m, _ = c_blk.decode_file_to_rgba(m0_p1, color_profile="linear")
                dec_m1, _ = fine_tune_decoder_post_astc(
                    m_base.decoder,
                    uint8_to_feature_np(u0_m, DEFAULT_QUANT_SPEC, dequant_mode="official"),
                    uint8_to_feature_np(u1_m, DEFAULT_QUANT_SPEC, dequant_mode="official"),
                    mat, steps=800, seed=0, device=device,
                )
                filt_rows.extend(
                    evaluate_model_filtering_regression(
                        dec_m1, g0, g1, mat, method_tag="M1", block="6x6", preset=preset,
                        astc_quality=cfg.astc_quality, astc_codec=codec,
                    )
                )
            # 3. M4 (M4-D eigenbasis + -cw weights)
            dec_m4, g0_m4, g1_m4, _ = apply_latent_basis_transform(
                m_base.decoder, g0, g1, method="decoder_metric_rotation", mat=mat, device=device
            )
            cw4 = compute_global_channel_weights(dec_m4, g0_m4, g1_m4, mat=mat, device=device)
            filt_rows.extend(
                evaluate_model_filtering_regression(
                    dec_m4, g0_m4, g1_m4, mat, method_tag="M4_basis_cw", block="6x6", preset=preset,
                    cw0=cw4["cw0"], cw1=cw4["cw1"], astc_quality=cfg.astc_quality, astc_codec=codec,
                )
            )
            # 4. M6 (M2 + M4 + M1 joint checkpoint if present)
            best_reg_type, best_reg_w = _best_m2_from_phase1(root)
            m2_ckpt = root / "phase3_m2_models" / f"{mat_name}__sz512__{preset}__blk6x6__s0"
            m2_sweep = root / "m2_sweep_models" / f"{mat_name}__perf_6x6__{best_reg_type}_w{best_reg_w}__s0"
            m2_src = m2_ckpt if (m2_ckpt / "model.pt").exists() else m2_sweep
            if (m2_src / "model.pt").exists() and (preset == "performance" or (m2_ckpt / "model.pt").exists()):
                m2_mod, _ = _load_fntc_checkpoint(m2_src)
                g0_2, g1_2 = m2_mod.grids[0].detach().numpy(), m2_mod.grids[1].detach().numpy()
                dec_m6, g0_m6, g1_m6, _ = apply_latent_basis_transform(
                    m2_mod.decoder, g0_2, g1_2, method="decoder_metric_rotation", mat=mat, device=device
                )
                cw6 = compute_global_channel_weights(dec_m6, g0_m6, g1_m6, mat=mat, device=device)
                # Load M6 fine-tuned decoder if already exported under phase3_assets
                m6_dec_p = root / "phase3_assets" / "ablation" / f"{mat_name}__{cname}__s0" / "M6" / "decoder.npz"
                if m6_dec_p.exists():
                    npz = np.load(m6_dec_p)
                    sd = {k: torch.from_numpy(npz[k]) for k in npz.files}
                    dec_m6.load_state_dict(sd, strict=True)
                filt_rows.extend(
                    evaluate_model_filtering_regression(
                        dec_m6, g0_m6, g1_m6, mat, method_tag="M6_joint", block="6x6", preset=preset,
                        cw0=cw6["cw0"], cw1=cw6["cw1"], astc_quality=cfg.astc_quality, astc_codec=codec,
                    )
                )
        print(f"[phase_filtering] finished filtering & factor decomposition for {mat_name}", flush=True)

    pd.DataFrame(filt_rows).to_csv(filt_csv, index=False)
    pd.DataFrame(fact_rows).to_csv(fact_csv, index=False)
    return {"filtering_csv": str(filt_csv), "factors_csv": str(fact_csv)}
