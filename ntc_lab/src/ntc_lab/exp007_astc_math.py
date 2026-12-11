"""EXP-007 Task 1: Mathematical & Empirical Decomposition of ASTC as a Local Function Representation."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .codecs.astc_aware import decode_grids_with_decoder
from .codecs.astc_codec import OfficialASTCCodec
from .codecs.astc_inspector import (
    _COLOR_UNQUANT_TABLES,
    _WEIGHT_UNSCRAMBLE_UNQUANT,
    extract_astc_block_payloads,
    get_decimation_table_2d,
    get_partition_map_2d,
)
from .data.pbr import MaterialSet, load_pbr_material
from .exp006_astc_block_opt import (
    _get_infill_matrix,
    decode_editable_block_u8,
    parse_editable_block_128bit,
)
from .exp006_baseline import ASTCEncodeCache
from .exp006_decoders import FlexibleDecoder
from .exp007_baseline import (
    EXP007Config,
    exp007_reports_dir,
    exp007_root,
    get_or_train_affine_checkpoint,
)
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    feature_to_uint8_np,
    make_texel_center_uvs,
    sample_bilinear_repeat,
    uint8_to_feature_np,
)


def _best_rank1_segment(patch: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit optimal 1D segment `e0 + w(e1 - e0)` (`w in [0,1]`) on `[N, 4]` float patch via PCA1."""
    mu = patch.mean(axis=0)
    xc = patch - mu
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    d = vt[0]
    proj = xc @ d
    lo, hi = float(proj.min()), float(proj.max())
    span = max(hi - lo, 1e-8)
    e0 = mu + lo * d
    e1 = mu + hi * d
    w = np.clip((proj - lo) / span, 0.0, 1.0)
    recon = e0[None, :] + w[:, None] * (e1 - e0)[None, :]
    return e0, e1, w, recon


def _best_dual_plane_approx(patch: np.ndarray) -> Tuple[np.ndarray, int]:
    """Fit optimal axis-aligned 2-plane subspace `e0 + w1 d + w2 e_c` over `plane2_comp in 0..3`."""
    best_mse = float("inf")
    best_rec = patch
    best_comp = 0
    for comp in range(4):
        others = [c for c in range(4) if c != comp]
        sub = patch[:, others]
        mu = sub.mean(axis=0)
        xc = sub - mu
        _, _, vt = np.linalg.svd(xc, full_matrices=False)
        d3 = vt[0]
        proj = xc @ d3
        lo, hi = float(proj.min()), float(proj.max())
        span = max(hi - lo, 1e-8)
        w1 = np.clip((proj - lo) / span, 0.0, 1.0)
        rec3 = (mu + lo * d3)[None, :] + w1[:, None] * ((hi - lo) * d3)[None, :]
        rec = np.empty_like(patch)
        rec[:, others] = rec3
        # Plane 2 gives independent 1D segment along comp
        c_lo, c_hi = float(patch[:, comp].min()), float(patch[:, comp].max())
        rec[:, comp] = np.clip(patch[:, comp], c_lo, c_hi)
        mse = float(np.mean((rec - patch) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_rec = rec
            best_comp = comp
    return best_rec, best_comp


def _best_2part_approx(patch: np.ndarray) -> np.ndarray:
    """Fit 2-partition 1D-segment approximation via k-means(2) + per-partition PCA1."""
    if patch.shape[0] < 4:
        return _best_rank1_segment(patch)[3]
    mu = patch.mean(axis=0)
    xc = patch - mu
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    proj = xc @ vt[0]
    c0 = patch[proj <= 0].mean(axis=0) if np.any(proj <= 0) else patch[0]
    c1 = patch[proj > 0].mean(axis=0) if np.any(proj > 0) else patch[-1]
    labels = np.zeros(patch.shape[0], dtype=np.int32)
    for _ in range(4):
        d0 = np.sum((patch - c0[None, :]) ** 2, axis=1)
        d1 = np.sum((patch - c1[None, :]) ** 2, axis=1)
        labels = (d1 < d0).astype(np.int32)
        if np.any(labels == 0):
            c0 = patch[labels == 0].mean(axis=0)
        if np.any(labels == 1):
            c1 = patch[labels == 1].mean(axis=0)
    rec = np.empty_like(patch)
    for p in (0, 1):
        m = labels == p
        if np.sum(m) <= 1:
            rec[m] = patch[m]
        else:
            rec[m] = _best_rank1_segment(patch[m])[3]
    return rec


def analyze_astc_block_math_and_affine(
    cfg: EXP007Config,
    *,
    materials: Optional[Sequence[str]] = None,
    blocks: Sequence[str] = ("4x4", "6x6", "8x8", "12x12"),
    size: int = 512,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 1: Quantify ASTC block subspace approximations, integer rounding gap, and Affine commutation."""
    rep_dir = exp007_reports_dir()
    decomp_csv = rep_dir / "task1_astc_math_decomposition.csv"
    affine_csv = rep_dir / "task1_affine_two_grid_rank.csv"
    if skip_existing and decomp_csv.exists() and affine_csv.exists():
        return {"decomp_csv": str(decomp_csv), "affine_csv": str(affine_csv)}

    mats = list(materials) if materials is not None else list(cfg.phase1_materials)
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=Path(cfg.exp006_root) / "_astc_cache", quality=cfg.astc_quality)
    qspec = DEFAULT_QUANT_SPEC

    decomp_rows: List[Dict[str, Any]] = []
    affine_rows: List[Dict[str, Any]] = []

    for mn in mats:
        mat = load_pbr_material(mn, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        # Load trained A_affine model (6x6 perf) so Task 1 directly measures real trained feature grids
        model, _, _ = get_or_train_affine_checkpoint(cfg, mat, "performance", "6x6", seed=0, variant="A_affine")
        g0 = model.grids[0].detach().numpy()
        g1 = model.grids[1].detach().numpy()
        dec = model.decoder.eval()

        # Verify Affine Decoder commutation D((1-w)E0 + wE1) == (1-w)D(E0) + wD(E1) before & after clamp
        W = dec.linear.weight.detach().numpy()  # [C, 8]
        b = dec.linear.bias.detach().numpy()    # [C]
        rng = np.random.default_rng(42)
        e0_t = rng.uniform(-0.45, 0.45, size=(512, 8)).astype(np.float32)
        e1_t = rng.uniform(-0.45, 0.45, size=(512, 8)).astype(np.float32)
        wt_t = rng.uniform(0.0, 1.0, size=(512, 1)).astype(np.float32)
        with torch.no_grad():
            z_mix = torch.from_numpy((1.0 - wt_t) * e0_t + wt_t * e1_t)
            lhs_raw = dec(z_mix).numpy()
            rhs_raw = (1.0 - wt_t) * dec(torch.from_numpy(e0_t)).numpy() + wt_t * dec(torch.from_numpy(e1_t)).numpy()
            pre_clamp_comm_err = float(np.max(np.abs(lhs_raw - rhs_raw)))
            lhs_clamp = np.clip(lhs_raw, 0.0, 1.0)
            rhs_clamp = (1.0 - wt_t) * np.clip(dec(torch.from_numpy(e0_t)).numpy(), 0.0, 1.0) + wt_t * np.clip(dec(torch.from_numpy(e1_t)).numpy(), 0.0, 1.0)
            post_clamp_comm_mae = float(np.mean(np.abs(lhs_clamp - rhs_clamp)))

        # Real grid quantization check
        u0_ref = feature_to_uint8_np(g0, qspec)
        g0_u8 = uint8_to_feature_np(u0_ref, qspec, dequant_mode="official")

        for blk in blocks:
            bx, by = [int(x) for x in blk.lower().split("x")]
            nby, nbx = math.ceil(size / by), math.ceil(size / bx)

            # Encode real ASTC via astcenc and parse block distribution
            g0_astc, raw0, _ = cache.encode_and_decode(g0, block=blk, astc_codec=codec)
            g1_astc, raw1, _ = cache.encode_and_decode(g1, block=blk, astc_codec=codec)
            _, blks0 = extract_astc_block_payloads(raw0)

            n_1p_sp, n_1p_dp, n_2p, n_3p, n_4p, n_ve = 0, 0, 0, 0, 0, 0
            py_vs_astcenc_maxdiff = 0
            mse_1p_sp, mse_decim, mse_quant_infill, mse_int_round = [], [], [], []
            mse_dual_plane, mse_2part, mse_real_astc = [], [], []
            eff_ranks_g0, var_top1, var_top2 = [], [], []
            eff_ranks_mat, var_mat_top1, var_mat_top2 = [], [], []

            # Also evaluate material-space local subspace over each Grid 0 block footprint
            rec_fp32 = decode_grids_with_decoder(dec, g0, g1, size, size, device=device)

            # Choose a representative realistic decimation size for `blk`
            xw_d, yw_d = max(2, min(bx, max(2, bx - 1))), max(2, min(by, max(2, by - 1)))
            if bx == 4 and by == 4:
                xw_d, yw_d = 3, 3
            elif bx == 6 and by == 6:
                xw_d, yw_d = 5, 5
            elif bx == 8 and by == 8:
                xw_d, yw_d = 6, 6
            elif bx == 12 and by == 12:
                xw_d, yw_d = 6, 6
            W_infill_int = _get_infill_matrix(bx, by, xw_d, yw_d)  # [bx*by, xw*yw]
            W_infill_f = W_infill_int.astype(np.float64) / 16.0
            # Least squares projection matrix from texels to control grid weights
            W_pinv = np.linalg.pinv(W_infill_f)

            sample_stride = 1 if (nbx * nby <= 4096) else 2
            for byi in range(0, nby, sample_stride):
                ys, ye = byi * by, min(size, (byi + 1) * by)
                ph = ye - ys
                for bxi in range(0, nbx, sample_stride):
                    xs, xe = bxi * bx, min(size, (bxi + 1) * bx)
                    pw = xe - xs

                    # Real parsed ASTC stats on all sampled blocks
                    ed = parse_editable_block_128bit(bytes(blks0[byi, bxi]), bx, by)
                    if ed is not None:
                        if ed.is_void_extent:
                            n_ve += 1
                        elif ed.part_count == 1:
                            if ed.is_dual_plane:
                                n_1p_dp += 1
                            else:
                                n_1p_sp += 1
                        elif ed.part_count == 2:
                            n_2p += 1
                        elif ed.part_count == 3:
                            n_3p += 1
                        else:
                            n_4p += 1
                        py_u8 = decode_editable_block_u8(ed)[:ph, :pw]
                        ref_u8 = feature_to_uint8_np(g0_astc[ys:ye, xs:xe], qspec)
                        py_vs_astcenc_maxdiff = max(py_vs_astcenc_maxdiff, int(np.max(np.abs(py_u8.astype(np.int32) - ref_u8.astype(np.int32)))))

                    patch = g0_u8[ys:ye, xs:xe].reshape(-1, 4).astype(np.float64)
                    patch_astc = g0_astc[ys:ye, xs:xe].reshape(-1, 4).astype(np.float64)
                    mse_real_astc.append(float(np.mean((patch - patch_astc) ** 2)))

                    # SVD spectrum of free Grid 0 block
                    xc = patch - patch.mean(axis=0)
                    svals = np.linalg.svd(xc, compute_uv=False)
                    sv2 = svals ** 2
                    tot_v = float(np.sum(sv2)) + 1e-12
                    var_top1.append(float(sv2[0] / tot_v))
                    var_top2.append(float(np.sum(sv2[:2]) / tot_v))
                    p_norm = sv2 / tot_v
                    p_nz = p_norm[p_norm > 1e-12]
                    eff_ranks_g0.append(float(np.exp(-np.sum(p_nz * np.log(p_nz)))))

                    # Material-space block SVD on `rec_fp32`
                    mpatch = rec_fp32[ys:ye, xs:xe].reshape(-1, mat.num_channels).astype(np.float64)
                    mc = mpatch - mpatch.mean(axis=0)
                    msvals = np.linalg.svd(mc, compute_uv=False)
                    msv2 = msvals ** 2
                    mtot = float(np.sum(msv2)) + 1e-12
                    var_mat_top1.append(float(msv2[0] / mtot))
                    var_mat_top2.append(float(np.sum(msv2[:2]) / mtot))
                    mp_n = msv2 / mtot
                    mp_nz = mp_n[mp_n > 1e-12]
                    eff_ranks_mat.append(float(np.exp(-np.sum(mp_nz * np.log(mp_nz)))))

                    if ph != by or pw != bx:
                        continue  # skip truncated edge block for exact W_infill shape

                    # Stage 1: Continuous 1-part single-plane (full weights)
                    e0_c, e1_c, w_c, r1 = _best_rank1_segment(patch)
                    mse_1p_sp.append(float(np.mean((r1 - patch) ** 2)))

                    # Stage 2: + Weight grid decimation (xw_d x yw_d)
                    w_ctrl = np.clip(W_pinv @ w_c, 0.0, 1.0)
                    w_inf = np.clip(W_infill_f @ w_ctrl, 0.0, 1.0)
                    r2 = e0_c[None, :] + w_inf[:, None] * (e1_c - e0_c)[None, :]
                    mse_decim.append(float(np.mean((r2 - patch) ** 2)))

                    # Stage 3: + BISE endpoint (c_qm=14, 64 levels) & weight (w_qm=3, 5 levels) quant
                    ctab = np.array(_COLOR_UNQUANT_TABLES[14], dtype=np.float64)
                    wtab = np.array(_WEIGHT_UNSCRAMBLE_UNQUANT[3], dtype=np.float64)
                    e0_u8 = np.clip(np.round((e0_c - qspec.quant_min) * 256.0), 0.0, 255.0)
                    e1_u8 = np.clip(np.round((e1_c - qspec.quant_min) * 256.0), 0.0, 255.0)
                    e0_q = np.array([ctab[np.argmin(np.abs(ctab - v))] for v in e0_u8])
                    e1_q = np.array([ctab[np.argmin(np.abs(ctab - v))] for v in e1_u8])
                    w_ctrl_64 = np.array([wtab[np.argmin(np.abs(wtab - v * 64.0))] for v in w_ctrl], dtype=np.int32)
                    w_inf_f = ((W_infill_int @ w_ctrl_64) + 8) >> 4
                    r3_u8 = (e0_q[None, :] * (64.0 - w_inf_f[:, None]) + e1_q[None, :] * w_inf_f[:, None]) / 64.0
                    r3 = (r3_u8 / 256.0 + qspec.quant_min)
                    mse_quant_infill.append(float(np.mean((r3 - patch) ** 2)))

                    # Stage 4: + ASTC exact integer lerp & >> 6 / >> 8 truncation
                    c0_16 = e0_q.astype(np.int32) * 257
                    c1_16 = e1_q.astype(np.int32) * 257
                    col16 = ((c0_16[None, :] * (64 - w_inf_f[:, None])) + (c1_16[None, :] * w_inf_f[:, None]) + 32) >> 6
                    r4_u8 = ((col16 >> 8) & 0xFF).astype(np.float64)
                    r4 = r4_u8 / 256.0 + qspec.quant_min
                    mse_int_round.append(float(np.mean((r4 - patch) ** 2)))

                    # Stage 5: Dual-plane & 2-part upper-bound recoveries
                    r_dp, _ = _best_dual_plane_approx(patch)
                    r_2p = _best_2part_approx(patch)
                    mse_dual_plane.append(float(np.mean((r_dp - patch) ** 2)))
                    mse_2part.append(float(np.mean((r_2p - patch) ** 2)))

            tot_parsed = max(1, n_1p_sp + n_1p_dp + n_2p + n_3p + n_4p + n_ve)
            decomp_rows.append({
                "material": mn, "block": blk, "bx": bx, "by": by,
                "bpp_grid0": 128.0 / float(bx * by),
                "decim_grid": f"{xw_d}x{yw_d}",
                "py_vs_astcenc_maxdiff_u8": py_vs_astcenc_maxdiff,
                "frac_1p_sp": n_1p_sp / tot_parsed,
                "frac_1p_dp": n_1p_dp / tot_parsed,
                "frac_2p": n_2p / tot_parsed,
                "frac_3p_4p": (n_3p + n_4p) / tot_parsed,
                "frac_void_extent": n_ve / tot_parsed,
                "rmse_cont_1p_sp": math.sqrt(float(np.mean(mse_1p_sp))),
                "rmse_decim_infill": math.sqrt(float(np.mean(mse_decim))),
                "rmse_quant_bise": math.sqrt(float(np.mean(mse_quant_infill))),
                "rmse_int_round": math.sqrt(float(np.mean(mse_int_round))),
                "rmse_cont_dual_plane": math.sqrt(float(np.mean(mse_dual_plane))),
                "rmse_cont_2part": math.sqrt(float(np.mean(mse_2part))),
                "rmse_real_astcenc": math.sqrt(float(np.mean(mse_real_astc))),
                "g0_effective_rank": float(np.mean(eff_ranks_g0)),
                "g0_var_top1": float(np.mean(var_top1)),
                "g0_var_top2": float(np.mean(var_top2)),
                "mat_effective_rank": float(np.mean(eff_ranks_mat)),
                "mat_var_top1": float(np.mean(var_mat_top1)),
                "mat_var_top2": float(np.mean(var_mat_top2)),
            })

            # Compare material PSNR with G0-only vs G0+G1 under real ASTC
            rec_both = decode_grids_with_decoder(dec, g0_astc, g1_astc, size, size, device=device)
            rec_g0_only = decode_grids_with_decoder(dec, g0_astc, np.zeros_like(g1_astc), size, size, device=device)
            psnr_both = float(-10.0 * math.log10(max(float(np.mean((rec_both - mat.tensor) ** 2)), 1e-12)))
            psnr_g0_only = float(-10.0 * math.log10(max(float(np.mean((rec_g0_only - mat.tensor) ** 2)), 1e-12)))

            # Check W0 vs W1 Frobenius norms & subspace alignment cos(theta_i)
            W0, W1 = W[:, :4], W[:, 4:]
            _, s0, _ = np.linalg.svd(W0, full_matrices=False)
            _, s1, _ = np.linalg.svd(W1, full_matrices=False)
            # Principal angles between col(W0) and col(W1) in R^C
            q0, _ = np.linalg.qr(W0)
            q1, _ = np.linalg.qr(W1)
            cos_pa = np.clip(np.linalg.svd(q0.T @ q1, compute_uv=False), 0.0, 1.0)
            affine_rows.append({
                "material": mn, "block": blk,
                "pre_clamp_comm_max_err": pre_clamp_comm_err,
                "post_clamp_comm_mae": post_clamp_comm_mae,
                "W0_frob": float(np.linalg.norm(W0, ord="fro")),
                "W1_frob": float(np.linalg.norm(W1, ord="fro")),
                "W0_sv_max": float(s0[0]), "W1_sv_max": float(s1[0]),
                "col_W0_W1_mean_cos_angle": float(np.mean(cos_pa)),
                "psnr_astc_g0_only": psnr_g0_only,
                "psnr_astc_g0_plus_g1": psnr_both,
                "g1_contribution_db": psnr_both - psnr_g0_only,
            })

    df_dec = pd.DataFrame(decomp_rows)
    df_aff = pd.DataFrame(affine_rows)
    df_dec.to_csv(decomp_csv, index=False)
    df_aff.to_csv(affine_csv, index=False)
    print(f"[task1] Completed ASTC math & Affine analysis ({len(df_dec)} block rows).", flush=True)
    return {"decomp_csv": str(decomp_csv), "affine_csv": str(affine_csv)}
