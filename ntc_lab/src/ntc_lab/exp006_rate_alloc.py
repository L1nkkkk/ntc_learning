"""EXP-006 Task 1: Asymmetric ASTC Bitrate Allocation & Adaptive Predictor."""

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
    apply_latent_basis_transform,
    compute_global_channel_weights,
    compute_local_block_metrics,
    decode_grids_with_decoder,
    fine_tune_decoder_post_astc,
)
from .codecs.astc_codec import OfficialASTCCodec
from .codecs.astc_inspector import analyze_rgba_astc_compressibility
from .data.pbr import MaterialSet, load_pbr_material
from .exp005_rd_filtering import compute_pareto_frontier
from .exp006_baseline import (
    ASTCEncodeCache,
    EXP006Config,
    build_candidate_pool_for_grids,
    compute_unified_byte_accounting,
    evaluate_pbr_all_psnrs,
    get_or_train_m0_checkpoint,
    get_or_train_m2_checkpoint,
    select_blocks_from_pools,
)
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    _export_decoder_npz,
    uint8_to_feature_np,
)


def bitrate_bracket_label(bpp: float) -> str:
    if bpp < 1.5:
        return "<1.5"
    if bpp < 3.0:
        return "1.5-3.0"
    if bpp < 5.0:
        return "3.0-5.0"
    if bpp < 8.0:
        return "5.0-8.0"
    if bpp <= 16.0:
        return "8.0-16.0"
    return ">16.0"


def _compute_grid_feature_stats(
    decoder: Any,
    g0: np.ndarray,
    g1: np.ndarray,
    mat: MaterialSet,
    device: str = "cuda",
) -> Dict[str, float]:
    """Compute material/feature/Jacobian statistics for adaptive `(b0, b1)` prediction."""
    cw_info = compute_global_channel_weights(decoder, g0, g1, mat=mat, device=device)
    M8 = np.array(cw_info["M_global_8x8"], dtype=np.float64)
    tr0 = float(np.trace(M8[:4, :4]))
    tr1 = float(np.trace(M8[4:, 4:]))
    # High-frequency spatial gradient energy of Grid 0 vs Grid 1
    hf0 = float(
        np.mean(np.diff(g0, axis=0) ** 2) + np.mean(np.diff(g0, axis=1) ** 2)
    )
    hf1 = float(
        np.mean(np.diff(g1, axis=0) ** 2) + np.mean(np.diff(g1, axis=1) ** 2)
    )
    var0 = float(np.var(g0))
    var1 = float(np.var(g1))
    # Target material high-frequency spatial energy
    mat_hf = float(
        np.mean(np.diff(mat.tensor, axis=0) ** 2) + np.mean(np.diff(mat.tensor, axis=1) ** 2)
    )
    return {
        "tr_M0": tr0,
        "tr_M1": tr1,
        "tr_ratio_01": tr0 / max(tr1, 1e-12),
        "hf0": hf0,
        "hf1": hf1,
        "hf_ratio_01": hf0 / max(hf1, 1e-12),
        "var0": var0,
        "var1": var1,
        "mat_hf": mat_hf,
        "weighted_sens_ratio_01": (tr0 * hf0) / max(tr1 * hf1, 1e-12),
    }


def run_task1_rate_allocation(
    cfg: EXP006Config,
    root: Path,
    *,
    materials: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = (0,),
    size: int = 512,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 1: 14x14 Asymmetric ASTC block search, M6 Pareto polish, and Adaptive Predictor."""
    t1_dir = root / "task1_rate_alloc"
    t1_dir.mkdir(parents=True, exist_ok=True)
    sweep_csv = t1_dir / "rate_alloc_14x14_sweep.csv"
    m6_csv = t1_dir / "rate_alloc_pareto_m6.csv"
    adapt_csv = t1_dir / "rate_alloc_adaptive_comparison.csv"
    fstats_csv = t1_dir / "rate_alloc_feature_stats.csv"

    if skip_existing and sweep_csv.exists() and m6_csv.exists() and adapt_csv.exists():
        return {
            "sweep_csv": str(sweep_csv),
            "m6_csv": str(m6_csv),
            "adaptive_csv": str(adapt_csv),
            "feature_stats_csv": str(fstats_csv),
        }

    mats = list(materials) if materials is not None else list(cfg.all_materials)
    blocks = list(cfg.all_14_astc_blocks)
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=root / "_astc_cache", quality=cfg.astc_quality)

    sweep_rows: List[Dict[str, Any]] = []
    fstat_rows: List[Dict[str, Any]] = []

    # Cache transformed models per (mat, seed, variant) for fast Stage 1B M6 polish
    model_cache: Dict[Tuple[str, int, str], Dict[str, Any]] = {}

    if skip_existing and sweep_csv.exists() and fstats_csv.exists():
        df_sweep = pd.read_csv(sweep_csv)
        df_fstats = pd.read_csv(fstats_csv)
        fstat_rows = df_fstats.to_dict("records")
        for mat_name in mats:
            mat = load_pbr_material(mat_name, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
            for seed in seeds:
                m2_mod, _ = get_or_train_m2_checkpoint(cfg, mat, "performance", "6x6", seed)
                dec_m4d, g0_m4d, g1_m4d, _ = apply_latent_basis_transform(
                    m2_mod.decoder, m2_mod.grids[0].detach().numpy(), m2_mod.grids[1].detach().numpy(),
                    method="decoder_metric_rotation", mat=mat, device=device,
                )
                model_cache[(mat_name, seed, "M2_M4D")] = {"dec": dec_m4d, "g0": g0_m4d, "g1": g1_m4d}
        print(f"[task1] Loaded existing Stage 1A sweep ({len(df_sweep)} rows) and rebuilt M2_M4D cache.", flush=True)
    else:
        for mat_name in mats:
            mat = load_pbr_material(mat_name, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
            for seed in seeds:
                m0_mod, _ = get_or_train_m0_checkpoint(cfg, mat, "performance", seed)
                # Reuse M2 endpoint_fit trained at 6x6 (universal across block sizes in Stage 1A)
                m2_mod, _ = get_or_train_m2_checkpoint(cfg, mat, "performance", "6x6", seed)

                g0_0, g1_0 = m0_mod.grids[0].detach().numpy(), m0_mod.grids[1].detach().numpy()
                g0_2, g1_2 = m2_mod.grids[0].detach().numpy(), m2_mod.grids[1].detach().numpy()
                dec_m4d, g0_m4d, g1_m4d, _ = apply_latent_basis_transform(
                    m2_mod.decoder, g0_2, g1_2, method="decoder_metric_rotation", mat=mat, device=device
                )

                fstats = _compute_grid_feature_stats(dec_m4d, g0_m4d, g1_m4d, mat, device=device)
                fstat_rows.append({"material": mat_name, "seed": seed, "size": size, **fstats})

                model_cache[(mat_name, seed, "M0")] = {"dec": m0_mod.decoder, "g0": g0_0, "g1": g1_0}
                model_cache[(mat_name, seed, "M2_M4D")] = {"dec": dec_m4d, "g0": g0_m4d, "g1": g1_m4d}

                for variant, bundle in [("M0", model_cache[(mat_name, seed, "M0")]), ("M2_M4D", model_cache[(mat_name, seed, "M2_M4D")])]:
                    dec = bundle["dec"]
                    g0_f, g1_f = bundle["g0"], bundle["g1"]

                    # Compute global channel weights once for M2_M4D (default uniform for M0)
                    if variant == "M2_M4D":
                        cw_info = compute_global_channel_weights(dec, g0_f, g1_f, mat=mat, device=device)
                        cw0, cw1 = cw_info["cw0"], cw_info["cw1"]
                    else:
                        cw0, cw1 = None, None

                    # Encode ONLY 14 times for Grid 0 and 14 times for Grid 1!
                    enc0: Dict[str, Tuple[np.ndarray, bytes, float]] = {}
                    enc1: Dict[str, Tuple[np.ndarray, bytes, float]] = {}
                    for b in blocks:
                        enc0[b] = cache.encode_and_decode(g0_f, block=b, cw=cw0, astc_codec=codec)
                        enc1[b] = cache.encode_and_decode(g1_f, block=b, cw=cw1, astc_codec=codec)

                    dec_stats = dec.complexity_stats()
                    for b0 in blocks:
                        g0_d, raw0, dt0 = enc0[b0]
                        for b1 in blocks:
                            g1_d, raw1, dt1 = enc1[b1]
                            rec = decode_grids_with_decoder(dec, g0_d, g1_d, size, size, device=device)
                            ev = evaluate_pbr_all_psnrs(mat, rec, compute_ssim=False, with_render=False)
                            bf = compute_unified_byte_accounting(
                                raw_bytes0=raw0, raw_bytes1=raw1,
                                decoder_stats=dec_stats,
                                decoder_file_bytes=dec_stats["decoder_bytes_fp32"],
                                metadata_bytes=0, num_pixels=mat.num_pixels,
                            )
                            sweep_rows.append({
                                "material": mat_name, "seed": seed, "size": size,
                                "variant": variant, "block0": b0, "block1": b1,
                                "is_symmetric": bool(b0 == b1),
                                "bracket": bitrate_bracket_label(bf["bpp_runtime"]),
                                "encode_s_uncached": float(dt0 + dt1),
                                **ev, **bf,
                            })
                print(f"[task1] 14x14 sweep finished for {mat_name} seed={seed} (cache hits={cache.hits}, misses={cache.misses})", flush=True)

        df_sweep = pd.DataFrame(sweep_rows)
        df_sweep.to_csv(sweep_csv, index=False)
        df_fstats = pd.DataFrame(fstat_rows)
        df_fstats.to_csv(fstats_csv, index=False)

    # ------------------------------------------------------------------
    # Stage 1B: Full M6 (M4-C asymmetric 11-cand + M1 800-step FT) on
    # Pareto-frontier pairs + symmetric baselines across all 4 brackets!
    # ------------------------------------------------------------------
    df_m2d_mean = (
        df_sweep[df_sweep["variant"] == "M2_M4D"]
        .groupby(["block0", "block1", "is_symmetric"], as_index=False)
        .agg({"bpp_runtime": "mean", "channel_weighted_psnr": "mean"})
    )
    pareto_rows = compute_pareto_frontier(
        df_m2d_mean.to_dict("records"), x_key="bpp_runtime", y_key="channel_weighted_psnr"
    )
    selected_pairs: List[Tuple[str, str]] = [
        (str(r["block0"]), str(r["block1"])) for r in pareto_rows
    ]
    # Ensure symmetric baselines are also included for direct equal-rate comparison
    for sym_b in ["12x12", "10x8", "8x8", "6x6", "5x5", "4x4"]:
        if (sym_b, sym_b) not in selected_pairs:
            selected_pairs.append((sym_b, sym_b))

    m6_rows: List[Dict[str, Any]] = []
    assets_dir = t1_dir / "pareto_m6_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    if skip_existing and m6_csv.exists():
        df_m6 = pd.read_csv(m6_csv)
        print(f"[task1] Loaded existing Stage 1B M6 Pareto polish ({len(df_m6)} rows).", flush=True)
    else:
        for mat_name in mats:
            mat = load_pbr_material(mat_name, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
            for seed in seeds:
                bundle = model_cache[(mat_name, seed, "M2_M4D")]
                dec_base, g0_f, g1_f = bundle["dec"], bundle["g0"], bundle["g1"]

                # Cache per-block candidate pools across the 14 blocks so pairs sharing b0 or b1 reuse candidates!
                pool0_by_b: Dict[str, Tuple[List[Dict[str, Any]], np.ndarray]] = {}
                pool1_by_b: Dict[str, Tuple[List[Dict[str, Any]], np.ndarray]] = {}
                for b0, b1 in selected_pairs:
                    if b0 not in pool0_by_b or b1 not in pool1_by_b:
                        pinfo = build_candidate_pool_for_grids(
                            dec_base, g0_f, g1_f, mat, block0=b0, block1=b1,
                            quality=cfg.astc_quality, num_candidates=11, cache=cache,
                            astc_codec=codec, device=device,
                        )
                        if b0 not in pool0_by_b:
                            pool0_by_b[b0] = (pinfo["cands0"], pinfo["M_blk0"])
                        if b1 not in pool1_by_b:
                            pool1_by_b[b1] = (pinfo["cands1"], pinfo["M_blk1"])

                for b0, b1 in selected_pairs:
                    t_pair0 = time.perf_counter()
                    cands0, mb0 = pool0_by_b[b0]
                    cands1, mb1 = pool1_by_b[b1]
                    sel = select_blocks_from_pools(
                        dec_base, g0_f, g1_f, mat, cands0, cands1,
                        M_blk0=mb0, M_blk1=mb1, block0=b0, block1=b1,
                        selection_mode="material_true", device=device,
                    )
                    dec_ft, ft_info = fine_tune_decoder_post_astc(
                        dec_base, sel["g0_comp"], sel["g1_comp"], mat,
                        steps=800, seed=seed, device=device,
                    )
                    # Independent astcenc decode verification
                    pair_dir = assets_dir / f"{mat_name}__s{seed}__{b0}_{b1}"
                    pair_dir.mkdir(parents=True, exist_ok=True)
                    p0 = pair_dir / "grid0.astc"
                    p1 = pair_dir / "grid1.astc"
                    p0.write_bytes(sel["raw0"])
                    p1.write_bytes(sel["raw1"])
                    dec_path = pair_dir / "decoder.npz"
                    dec_file_bytes = _export_decoder_npz(dec_ft, dec_path)

                    c0_ver = OfficialASTCCodec(block=b0, quality=cfg.astc_quality, astcenc_path=codec.executable)
                    c1_ver = OfficialASTCCodec(block=b1, quality=cfg.astc_quality, astcenc_path=codec.executable)
                    u0_ver, _ = c0_ver.decode_file_to_rgba(p0, color_profile="linear")
                    u1_ver, _ = c1_ver.decode_file_to_rgba(p1, color_profile="linear")
                    g0_ver = uint8_to_feature_np(u0_ver, DEFAULT_QUANT_SPEC, dequant_mode="official")
                    g1_ver = uint8_to_feature_np(u1_ver, DEFAULT_QUANT_SPEC, dequant_mode="official")

                    rec_ft = decode_grids_with_decoder(dec_ft, g0_ver, g1_ver, size, size, device=device)
                    ev = evaluate_pbr_all_psnrs(mat, rec_ft, compute_ssim=True, with_render=True)
                    bf = compute_unified_byte_accounting(
                        astc_path0=p0, astc_path1=p1,
                        decoder_stats=dec_ft.complexity_stats(),
                        decoder_file_bytes=dec_file_bytes,
                        metadata_bytes=0, num_pixels=mat.num_pixels,
                        extra_files=[dec_path],
                    )
                    m6_rows.append({
                        "material": mat_name, "seed": seed, "size": size,
                        "method": "M6_Asym", "block0": b0, "block1": b1,
                        "is_symmetric": bool(b0 == b1),
                        "bracket": bitrate_bracket_label(bf["bpp_runtime"]),
                        "total_seconds": float(time.perf_counter() - t_pair0),
                        **ev, **bf,
                    })
                print(f"[task1] Full M6 Pareto polish finished for {mat_name} seed={seed} ({len(selected_pairs)} pairs)", flush=True)

        df_m6 = pd.DataFrame(m6_rows)
        df_m6.to_csv(m6_csv, index=False)

    # ------------------------------------------------------------------
    # Stage 1C: Adaptive Configuration Comparison (§3.3)
    # Unified Fixed vs Oracle Per-Material vs Feature+Jacobian Predictor
    # ------------------------------------------------------------------
    df_fstats = pd.DataFrame(fstat_rows)
    adapt_rows: List[Dict[str, Any]] = []
    sub = df_sweep[df_sweep["variant"] == "M2_M4D"].copy()

    budgets = [
        ("1.5-3.0", 2.0, 3.0),
        ("3.0-5.0", 3.5, 5.0),
        ("5.0-8.0", 5.5, 8.0),
        ("8.0-16.0", 8.0, 10.5),  # max reachable on (1.0R, 0.5R) is ~10.01 bpp
    ]

    for b_name, b_lo, b_hi in budgets:
        elig = sub[(sub["bpp_runtime"] >= b_lo - 0.5) & (sub["bpp_runtime"] <= b_hi)]
        if elig.empty:
            continue
        # 1) Unified fixed best across all materials
        unified_grp = elig.groupby(["block0", "block1"], as_index=False)["channel_weighted_psnr"].mean()
        u_best = unified_grp.sort_values("channel_weighted_psnr", ascending=False).iloc[0]
        u_b0, u_b1 = str(u_best["block0"]), str(u_best["block1"])

        # Symmetric closest inside bracket
        elig_sym = elig[elig["is_symmetric"]]
        sym_b = None
        if not elig_sym.empty:
            s_best = elig_sym.groupby(["block0", "block1"], as_index=False)["channel_weighted_psnr"].mean().sort_values("channel_weighted_psnr", ascending=False).iloc[0]
            sym_b = (str(s_best["block0"]), str(s_best["block1"]))

        for test_mat in mats:
            m_elig = elig[elig["material"] == test_mat]
            # Unified
            u_row = m_elig[(m_elig["block0"] == u_b0) & (m_elig["block1"] == u_b1)]
            u_psnr = float(u_row["channel_weighted_psnr"].mean())
            u_bpp = float(u_row["bpp_runtime"].mean())

            # Oracle per-material
            o_grp = m_elig.groupby(["block0", "block1"], as_index=False).agg({"channel_weighted_psnr": "mean", "bpp_runtime": "mean"})
            o_best = o_grp.sort_values("channel_weighted_psnr", ascending=False).iloc[0]
            o_b0, o_b1 = str(o_best["block0"]), str(o_best["block1"])
            o_psnr = float(o_best["channel_weighted_psnr"])
            o_bpp = float(o_best["bpp_runtime"])

            # Symmetric baseline
            if sym_b is not None:
                s_row = m_elig[(m_elig["block0"] == sym_b[0]) & (m_elig["block1"] == sym_b[1])]
                s_psnr = float(s_row["channel_weighted_psnr"].mean())
            else:
                s_psnr = float("nan")

            # Feature+Jacobian Leave-One-Material-Out (LOMO) Predictor:
            # Predict optimal Grid0-to-Grid1 bpp share r0 = bpp0/(bpp0+bpp1) from log(tr_ratio_01) & log(hf_ratio_01)
            train_mats = [m for m in mats if m != test_mat]
            X_tr, y_tr = [], []
            for tm in train_mats:
                tm_elig = elig[elig["material"] == tm]
                tm_o = tm_elig.groupby(["block0", "block1"], as_index=False)["channel_weighted_psnr"].mean().sort_values("channel_weighted_psnr", ascending=False).iloc[0]
                bx0, by0 = [int(x) for x in str(tm_o["block0"]).split("x")]
                bx1, by1 = [int(x) for x in str(tm_o["block1"]).split("x")]
                bpp0 = 128.0 / float(bx0 * by0)
                bpp1 = 0.25 * 128.0 / float(bx1 * by1)
                r0_opt = bpp0 / (bpp0 + bpp1)
                fs = df_fstats[df_fstats["material"] == tm].iloc[0]
                X_tr.append([1.0, math.log(max(fs["tr_ratio_01"], 1e-6)), math.log(max(fs["hf_ratio_01"], 1e-6))])
                y_tr.append(r0_opt)
            X_tr_a = np.array(X_tr, dtype=np.float64)
            y_tr_a = np.array(y_tr, dtype=np.float64)
            beta, *_ = np.linalg.lstsq(X_tr_a, y_tr_a, rcond=None)
            fs_te = df_fstats[df_fstats["material"] == test_mat].iloc[0]
            x_te = np.array([1.0, math.log(max(fs_te["tr_ratio_01"], 1e-6)), math.log(max(fs_te["hf_ratio_01"], 1e-6))], dtype=np.float64)
            r0_pred = float(np.clip(x_te @ beta, 0.55, 0.96))

            # Pick candidate in m_elig near top bpp window (b_hi - 0.5 .. b_hi) closest to predicted split r0_pred
            top_elig = m_elig[m_elig["bpp_runtime"] >= b_hi - 0.7]
            if top_elig.empty:
                top_elig = m_elig
            best_pred_row = None
            best_dist = float("inf")
            for _, cand_r in top_elig.iterrows():
                bx0, by0 = [int(x) for x in str(cand_r["block0"]).split("x")]
                bx1, by1 = [int(x) for x in str(cand_r["block1"]).split("x")]
                bpp0 = 128.0 / float(bx0 * by0)
                bpp1 = 0.25 * 128.0 / float(bx1 * by1)
                r0_c = bpp0 / (bpp0 + bpp1)
                dist = abs(r0_c - r0_pred) + 0.05 * max(0.0, b_hi - float(cand_r["bpp_runtime"]))
                if dist < best_dist:
                    best_dist = dist
                    best_pred_row = cand_r
            p_b0, p_b1 = str(best_pred_row["block0"]), str(best_pred_row["block1"])
            p_row = m_elig[(m_elig["block0"] == p_b0) & (m_elig["block1"] == p_b1)]
            p_psnr = float(p_row["channel_weighted_psnr"].mean())
            p_bpp = float(p_row["bpp_runtime"].mean())

            adapt_rows.append({
                "bracket": b_name, "material": test_mat,
                "sym_pair": f"{sym_b[0]}/{sym_b[1]}" if sym_b else "none", "sym_psnr": s_psnr,
                "unified_pair": f"{u_b0}/{u_b1}", "unified_psnr": u_psnr, "unified_bpp": u_bpp,
                "predicted_pair": f"{p_b0}/{p_b1}", "predicted_psnr": p_psnr, "predicted_bpp": p_bpp,
                "oracle_pair": f"{o_b0}/{o_b1}", "oracle_psnr": o_psnr, "oracle_bpp": o_bpp,
                "gain_unified_vs_sym": u_psnr - s_psnr if math.isfinite(s_psnr) else float("nan"),
                "gain_oracle_vs_unified": o_psnr - u_psnr,
                "gain_pred_vs_unified": p_psnr - u_psnr,
            })

    df_adapt = pd.DataFrame(adapt_rows)
    df_adapt.to_csv(adapt_csv, index=False)
    print(
        f"[task1] Adaptive summary: avg gain unified_vs_sym={df_adapt['gain_unified_vs_sym'].mean():+.3f} dB, "
        f"oracle_vs_unified={df_adapt['gain_oracle_vs_unified'].mean():+.3f} dB, "
        f"pred_vs_unified={df_adapt['gain_pred_vs_unified'].mean():+.3f} dB",
        flush=True,
    )
    return {
        "sweep_csv": str(sweep_csv),
        "m6_csv": str(m6_csv),
        "adaptive_csv": str(adapt_csv),
        "feature_stats_csv": str(fstats_csv),
    }
