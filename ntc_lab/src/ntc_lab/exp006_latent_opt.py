"""EXP-006 Task 3: Latent Space Basis Transformation Isolation & Real-ASTC Search."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .codecs.astc_aware import (
    _fit_safe_box_affine,
    compute_global_channel_weights,
    compute_local_block_metrics,
    decode_grids_with_decoder,
)
from .codecs.astc_codec import OfficialASTCCodec
from .data.pbr import MaterialSet, load_pbr_material
from .exp006_baseline import (
    ASTCEncodeCache,
    EXP006Config,
    compute_unified_byte_accounting,
    evaluate_pbr_all_psnrs,
    get_or_train_m2_checkpoint,
)
from .models.fntc import DEFAULT_QUANT_SPEC, FNTCDecoder, _export_decoder_npz, feature_to_uint8_np


def _compensate_decoder(
    decoder: FNTCDecoder,
    A0: np.ndarray,
    c0: np.ndarray,
    A1: np.ndarray,
    c1: np.ndarray,
) -> Tuple[FNTCDecoder, float]:
    """Apply `W' = W A^-1`, `b' = b - W' c` preserving exact pre-quantization linear output."""
    dec_new = copy.deepcopy(decoder).cpu()
    assert dec_new.linear is not None
    W = dec_new.linear.weight.detach().numpy()[:, :8].astype(np.float64)
    if dec_new.extra_const_one:
        w_c = dec_new.linear.weight.detach().numpy()[:, 8].astype(np.float64)
        b_e = dec_new.extra_bias.detach().numpy().astype(np.float64) if dec_new.extra_bias is not None else np.zeros(dec_new.out_dim)
        b = w_c + b_e
    else:
        b = dec_new.linear.bias.detach().numpy().astype(np.float64) if dec_new.linear.bias is not None else np.zeros(dec_new.out_dim)

    A_inv = np.zeros((8, 8), dtype=np.float64)
    A_inv[:4, :4] = np.linalg.inv(A0)
    A_inv[4:, 4:] = np.linalg.inv(A1)
    c8 = np.concatenate([c0, c1], axis=0)
    W_new = W @ A_inv
    b_new = b - W_new @ c8
    with torch.no_grad():
        dec_new.linear.weight[:, :8].copy_(torch.from_numpy(W_new.astype(np.float32)))
        if dec_new.extra_const_one:
            dec_new.linear.weight[:, 8].zero_()
            if dec_new.extra_bias is not None:
                dec_new.extra_bias.copy_(torch.from_numpy(b_new.astype(np.float32)))
        elif dec_new.linear.bias is not None:
            dec_new.linear.bias.copy_(torch.from_numpy(b_new.astype(np.float32)))
    max_abs_w = float(np.max(np.abs(W_new)))
    return dec_new, max_abs_w


def _fit_isotropic_box_affine(
    grid: np.ndarray,
    R4: np.ndarray,
    *,
    allow_scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit `z' = s_iso * R4 (z - mu) + c_mid` (single uniform scale -> NO per-channel range refill!)."""
    qspec = DEFAULT_QUANT_SPEC
    X = grid.reshape(-1, 4).astype(np.float64)
    mu = X.mean(axis=0)
    Y = (X - mu) @ R4.T
    lo = Y.min(axis=0)
    hi = Y.max(axis=0)
    target_span = float(qspec.quant_max - qspec.quant_min) * 0.996
    max_span = float(np.max(np.maximum(hi - lo, 1e-6)))
    s_iso = (target_span / max_span) if allow_scale else 1.0
    # Only shrink isotropically if rotation corners exceed quant box when allow_scale=False
    if not allow_scale and max_span > target_span:
        s_iso = target_span / max_span
    s_diag = np.full(4, s_iso, dtype=np.float64)
    c_mid = 0.5 * (qspec.quant_min + qspec.quant_max) - 0.5 * s_diag * (lo + hi)
    A = np.diag(s_diag) @ R4
    c = c_mid - A @ mu
    Y_final = X @ A.T + c[None, :]
    clip_frac = float(np.mean((Y_final < qspec.quant_min) | (Y_final > qspec.quant_max)))
    Y_final = np.clip(Y_final, qspec.quant_min, qspec.quant_max)
    return A, c, Y_final.reshape(grid.shape).astype(np.float32), clip_frac


def _fit_shift_only(grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Pure channel translation `z' = z + c` centering min/max midpoint inside quant box."""
    qspec = DEFAULT_QUANT_SPEC
    X = grid.reshape(-1, 4).astype(np.float64)
    lo = X.min(axis=0)
    hi = X.max(axis=0)
    c = 0.5 * (qspec.quant_min + qspec.quant_max) - 0.5 * (lo + hi)
    A = np.eye(4, dtype=np.float64)
    Y = X + c[None, :]
    clip_frac = float(np.mean((Y < qspec.quant_min) | (Y > qspec.quant_max)))
    Y = np.clip(Y, qspec.quant_min, qspec.quant_max)
    return A, c, Y.reshape(grid.shape).astype(np.float32), clip_frac


def _givens_matrix_4d(angles: Sequence[float]) -> np.ndarray:
    """Product of the 6 4D Givens plane rotations `(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)`."""
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    R = np.eye(4, dtype=np.float64)
    for (i, j), th in zip(pairs, angles):
        c, s = math.cos(float(th)), math.sin(float(th))
        G = np.eye(4, dtype=np.float64)
        G[i, i] = c
        G[i, j] = -s
        G[j, i] = s
        G[j, j] = c
        R = G @ R
    return R


def _eval_transform_full(
    dec_orig: FNTCDecoder,
    g0_orig: np.ndarray,
    g1_orig: np.ndarray,
    mat: MaterialSet,
    A0: np.ndarray,
    c0: np.ndarray,
    g0_xfm: np.ndarray,
    clip0: float,
    A1: np.ndarray,
    c1: np.ndarray,
    g1_xfm: np.ndarray,
    clip1: float,
    *,
    block0: str,
    block1: str,
    cache: ASTCEncodeCache,
    codec: OfficialASTCCodec,
    work_dir: Path,
    use_cw: bool = True,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Evaluate exact pre-quant diff, RGBA8 error, real ASTC error, FP16 decoder precision & zlib-9 size."""
    h, w = mat.height, mat.width
    dec_new, max_abs_w = _compensate_decoder(dec_orig, A0, c0, A1, c1)

    # 1) Pre-quantization equivalence
    out_orig = decode_grids_with_decoder(dec_orig, g0_orig, g1_orig, h, w, device=device)
    out_xfm = decode_grids_with_decoder(dec_new, g0_xfm, g1_xfm, h, w, device=device)
    pre_quant_diff = float(np.max(np.abs(out_orig - out_xfm)))

    # 2) RGBA8-only error (before ASTC)
    qspec = DEFAULT_QUANT_SPEC
    u0 = feature_to_uint8_np(g0_xfm, qspec)
    u1 = feature_to_uint8_np(g1_xfm, qspec)
    from .models.fntc import uint8_to_feature_np
    g0_u8 = uint8_to_feature_np(u0, qspec, dequant_mode="official")
    g1_u8 = uint8_to_feature_np(u1, qspec, dequant_mode="official")
    rec_u8 = decode_grids_with_decoder(dec_new, g0_u8, g1_u8, h, w, device=device)
    ev_u8 = evaluate_pbr_all_psnrs(mat, rec_u8, compute_ssim=False)

    # 3) Real ASTC encoding (with or without M_global -cw)
    if use_cw:
        cw_info = compute_global_channel_weights(dec_new, g0_xfm, g1_xfm, mat=mat, device=device)
        cw0, cw1 = cw_info["cw0"], cw_info["cw1"]
    else:
        cw0, cw1 = None, None
    g0_astc, raw0, _ = cache.encode_and_decode(g0_xfm, block=block0, cw=cw0, astc_codec=codec)
    g1_astc, raw1, _ = cache.encode_and_decode(g1_xfm, block=block1, cw=cw1, astc_codec=codec)

    lat_mse0 = float(np.mean((g0_xfm - g0_astc) ** 2))
    lat_mse1 = float(np.mean((g1_xfm - g1_astc) ** 2))
    lat_mse = float((lat_mse0 * g0_xfm.size + lat_mse1 * g1_xfm.size) / float(g0_xfm.size + g1_xfm.size))

    rec_astc = decode_grids_with_decoder(dec_new, g0_astc, g1_astc, h, w, device=device)
    ev_astc = evaluate_pbr_all_psnrs(mat, rec_astc, compute_ssim=True)

    # 4) FP16 Decoder precision check
    dec_fp16 = copy.deepcopy(dec_new).cpu()
    with torch.no_grad():
        for p in dec_fp16.parameters():
            p.copy_(p.half().float())
    rec_fp16 = decode_grids_with_decoder(dec_fp16, g0_astc, g1_astc, h, w, device=device)
    ev_fp16 = evaluate_pbr_all_psnrs(mat, rec_fp16, compute_ssim=False)

    work_dir.mkdir(parents=True, exist_ok=True)
    dec_path = work_dir / "decoder.npz"
    dec_bytes = _export_decoder_npz(dec_new, dec_path)
    bf = compute_unified_byte_accounting(
        raw_bytes0=raw0, raw_bytes1=raw1,
        decoder_stats=dec_new.complexity_stats(),
        decoder_file_bytes=dec_bytes,
        metadata_bytes=0, num_pixels=mat.num_pixels,
        extra_files=[dec_path],
    )

    return {
        "pre_quant_max_diff": pre_quant_diff,
        "cond_A0": float(np.linalg.cond(A0)),
        "cond_A1": float(np.linalg.cond(A1)),
        "clipped_frac_g0": float(clip0),
        "clipped_frac_g1": float(clip1),
        "max_abs_W_prime": max_abs_w,
        "rgba8_psnr": float(ev_u8["channel_weighted_psnr"]),
        "latent_astc_mse": lat_mse,
        "fp16_decoder_psnr": float(ev_fp16["channel_weighted_psnr"]),
        "fp16_delta_db": float(ev_fp16["channel_weighted_psnr"] - ev_astc["channel_weighted_psnr"]),
        "fp32_unquant_psnr": float(evaluate_pbr_all_psnrs(mat, out_orig, compute_ssim=False)["channel_weighted_psnr"]),
        **ev_astc,
        **bf,
    }


def _compute_surrogate_scores(
    dec: FNTCDecoder,
    g0: np.ndarray,
    g1: np.ndarray,
    mat: MaterialSet,
    block0: str,
    block1: str,
    device: str = "cuda",
) -> Dict[str, float]:
    """Compute 5 differentiable/fast surrogate metrics for correlation analysis (§5.2)."""
    from .codecs.astc_aware import compute_feature_regularization_loss
    bm = compute_local_block_metrics(dec, g0, g1, mat=mat, block0=block0, block1=block1, device=device)
    M8 = np.array(bm["M_global_8x8"], dtype=np.float64)
    qspec = DEFAULT_QUANT_SPEC
    span_target = float(qspec.quant_max - qspec.quant_min)

    def _grid_surr(g: np.ndarray, M_sub: np.ndarray, blk: str) -> Tuple[float, float, float, float]:
        bx, by = [int(x) for x in blk.split("x")]
        X = g.reshape(-1, 4).astype(np.float64)
        span = np.maximum(X.max(axis=0) - X.min(axis=0), 1e-6)
        dyn_util = float(np.mean(span / span_target))
        # Decoder-aware quadratic quantization bound ~ sum_c (span_c)^2 * M_cc
        dq = float(np.sum((span ** 2) * np.maximum(np.diag(M_sub), 0.0)))
        # Line-1 endpoint residual via torch helper
        tg = torch.from_numpy(g.astype(np.float32))
        ep_res = float(compute_feature_regularization_loss([tg], reg_type="endpoint_fit", block_size=(bx, by)).item())
        # Average intra-block off-diagonal correlation
        gh, gw, _ = g.shape
        cov_off = 0.0
        cnt = 0
        for byi in range(0, gh // by, max(1, (gh // by) // 8)):
            for bxi in range(0, gw // bx, max(1, (gw // bx) // 8)):
                blk_v = g[byi * by:(byi + 1) * by, bxi * bx:(bxi + 1) * bx].reshape(-1, 4)
                c = np.cov(blk_v.T)
                off = np.sum(np.abs(c)) - np.sum(np.abs(np.diag(c)))
                cov_off += float(off)
                cnt += 1
        return ep_res, dq, cov_off / max(1, cnt), dyn_util

    ep0, dq0, co0, du0 = _grid_surr(g0, M8[:4, :4], block0)
    ep1, dq1, co1, du1 = _grid_surr(g1, M8[4:, 4:], block1)
    return {
        "surr_endpoint_fit": 0.5 * (ep0 + ep1),
        "surr_decoder_quad": dq0 + dq1,
        "surr_block_cov_offdiag": 0.5 * (co0 + co1),
        "surr_dyn_range_util": 0.5 * (du0 + du1),
        "surr_combined": (dq0 + dq1) + 0.1 * (ep0 + ep1),
    }


def run_task3_latent_optimization(
    cfg: EXP006Config,
    root: Path,
    *,
    materials: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = (0,),
    block: str = "6x6",
    size: int = 512,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 3: 9-way Mechanism Isolation + Real-ASTC Latent Transform Search + Surrogate Correlation."""
    t3_dir = root / "task3_latent_opt"
    t3_dir.mkdir(parents=True, exist_ok=True)
    mech_csv = t3_dir / "latent_mechanism_isolation.csv"
    search_csv = t3_dir / "latent_search_optimizers.csv"
    corr_csv = t3_dir / "latent_surrogate_correlations.csv"

    if skip_existing and mech_csv.exists() and search_csv.exists() and corr_csv.exists():
        return {"mech_csv": str(mech_csv), "search_csv": str(search_csv), "corr_csv": str(corr_csv)}

    mats = list(materials) if materials is not None else list(cfg.all_materials)
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=root / "_astc_cache", quality=cfg.astc_quality)

    mech_rows: List[Dict[str, Any]] = []
    search_rows: List[Dict[str, Any]] = []
    corr_samples: List[Dict[str, Any]] = []

    for mat_name in mats:
        mat = load_pbr_material(mat_name, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        for seed in seeds:
            m2_mod, _ = get_or_train_m2_checkpoint(cfg, mat, "performance", block, seed)
            dec0 = m2_mod.decoder
            g0 = m2_mod.grids[0].detach().numpy().copy()
            g1 = m2_mod.grids[1].detach().numpy().copy()
            cw_info = compute_global_channel_weights(dec0, g0, g1, mat=mat, device=device)
            M8 = np.array(cw_info["M_global_8x8"], dtype=np.float64)

            def _pca_R(grid: np.ndarray) -> np.ndarray:
                X = grid.reshape(-1, 4).astype(np.float64)
                Xc = X - X.mean(axis=0, keepdims=True)
                _, evecs = np.linalg.eigh((Xc.T @ Xc) / float(X.shape[0]))
                R = evecs[:, ::-1].T
                if np.linalg.det(R) < 0:
                    R[0] *= -1.0
                return R

            def _metric_R(M_sub: np.ndarray) -> np.ndarray:
                _, evecs = np.linalg.eigh(M_sub)
                R = evecs[:, ::-1].T
                if np.linalg.det(R) < 0:
                    R[0] *= -1.0
                return R

            def _whitened_A_R(grid: np.ndarray, M_sub: np.ndarray, max_cond: float = 3.5) -> np.ndarray:
                # True non-orthogonal invertible linear transform: oblique mix + sensitivity scaling + metric eigenbasis
                evals, evecs = np.linalg.eigh(M_sub)
                evals = np.maximum(evals, 1e-8)
                s = np.power(evals / np.max(evals), 0.25)
                s = np.clip(s, 1.0 / math.sqrt(max_cond), 1.0)
                R = evecs[:, ::-1].T
                if np.linalg.det(R) < 0:
                    R[0] *= -1.0
                R_mix = _givens_matrix_4d(np.array([0.25, -0.20, 0.15, -0.15, 0.20, -0.10]))
                return R_mix @ np.diag(s[::-1]) @ R

            R0_pca, R1_pca = _pca_R(g0), _pca_R(g1)
            R0_met, R1_met = _metric_R(M8[:4, :4]), _metric_R(M8[4:, 4:])
            rng = np.random.default_rng(1000 + seed)
            Q0_rand, _ = np.linalg.qr(rng.standard_normal((4, 4)))
            Q1_rand, _ = np.linalg.qr(rng.standard_normal((4, 4)))
            if np.linalg.det(Q0_rand) < 0:
                Q0_rand[:, 0] *= -1.0
            if np.linalg.det(Q1_rand) < 0:
                Q1_rand[:, 0] *= -1.0
            L0_gen, L1_gen = _whitened_A_R(g0, M8[:4, :4]), _whitened_A_R(g1, M8[4:, 4:])

            # 9-way mechanism isolation (§5.1)
            configs_9: List[Tuple[str, Any, Any]] = [
                ("1_identity", (np.eye(4), np.zeros(4), g0.copy(), 0.0), (np.eye(4), np.zeros(4), g1.copy(), 0.0)),
                ("2_shift_only", _fit_shift_only(g0), _fit_shift_only(g1)),
                ("3_range_scale_only", _fit_safe_box_affine(g0, np.eye(4)), _fit_safe_box_affine(g1, np.eye(4))),
                ("4_pca_rot_only", _fit_isotropic_box_affine(g0, R0_pca, allow_scale=True), _fit_isotropic_box_affine(g1, R1_pca, allow_scale=True)),
                ("5_pca_rot_plus_scale", _fit_safe_box_affine(g0, R0_pca), _fit_safe_box_affine(g1, R1_pca)),
                ("6_metric_rot_only", _fit_isotropic_box_affine(g0, R0_met, allow_scale=True), _fit_isotropic_box_affine(g1, R1_met, allow_scale=True)),
                ("7_metric_rot_plus_scale", _fit_safe_box_affine(g0, R0_met), _fit_safe_box_affine(g1, R1_met)),
                ("8_random_orth_plus_scale", _fit_safe_box_affine(g0, Q0_rand.T), _fit_safe_box_affine(g1, Q1_rand.T)),
                ("9_general_invertible_linear", _fit_safe_box_affine(g0, L0_gen), _fit_safe_box_affine(g1, L1_gen)),
            ]

            for mname, (A0, c0, g0x, cl0), (A1, c1, g1x, cl1) in configs_9:
                res = _eval_transform_full(
                    dec0, g0, g1, mat, A0, c0, g0x, cl0, A1, c1, g1x, cl1,
                    block0=block, block1=block, cache=cache, codec=codec,
                    work_dir=t3_dir / "mech_assets" / f"{mat_name}_s{seed}" / mname,
                    use_cw=True, device=device,
                )
                dec_tmp, _ = _compensate_decoder(dec0, A0, c0, A1, c1)
                surr = _compute_surrogate_scores(dec_tmp, g0x, g1x, mat, block, block, device=device)
                row = {"material": mat_name, "seed": seed, "block": block, "mechanism": mname, **res, **surr}
                mech_rows.append(row)
                corr_samples.append({
                    "material": mat_name, "seed": seed, "source": mname,
                    "real_astc_psnr": res["channel_weighted_psnr"], **surr,
                })

            # ------------------------------------------------------------------
            # Stage 3B: Search Better Latent Transforms starting from Metric Rot+Scale
            # ------------------------------------------------------------------
            def _eval_params(theta14: np.ndarray, *, clip_max: float = 0.01) -> Tuple[float, Dict[str, Any]]:
                """Evaluate 12 Givens angles + 2 clip percentiles (real ASTC!)."""
                R0_p = _givens_matrix_4d(theta14[:6]) @ R0_met
                R1_p = _givens_matrix_4d(theta14[6:12]) @ R1_met
                cp0 = float(np.clip(theta14[12], 0.0, 0.5))
                cp1 = float(np.clip(theta14[13], 0.0, 0.5))
                A0, c0, g0x, cl0 = _fit_safe_box_affine(g0, R0_p, clip_percentile=cp0)
                A1, c1, g1x, cl1 = _fit_safe_box_affine(g1, R1_p, clip_percentile=cp1)
                if np.linalg.cond(A0) > 5.0 or np.linalg.cond(A1) > 5.0 or cl0 > clip_max or cl1 > clip_max:
                    return -1e6, {}
                dec_p, max_w = _compensate_decoder(dec0, A0, c0, A1, c1)
                if max_w > 100.0:
                    return -1e6, {}
                # Fast evaluation with cached ASTC + cw
                cw_i = compute_global_channel_weights(dec_p, g0x, g1x, mat=mat, device=device)
                g0_d, raw0, _ = cache.encode_and_decode(g0x, block=block, cw=cw_i["cw0"], astc_codec=codec)
                g1_d, raw1, _ = cache.encode_and_decode(g1x, block=block, cw=cw_i["cw1"], astc_codec=codec)
                rec = np.clip(decode_grids_with_decoder(dec_p, g0_d, g1_d, size, size, device=device), 0.0, 1.0)
                mse = float(np.mean((rec - mat.tensor) ** 2))
                psnr = float(-10.0 * math.log10(max(mse, 1e-12)))
                return psnr, {"A0": A0, "c0": c0, "g0x": g0x, "cl0": cl0, "A1": A1, "c1": c1, "g1x": g1x, "cl1": cl1}

            init_th = np.zeros(14, dtype=np.float64)
            base_psnr, base_pkg = _eval_params(init_th)

            # 1) Cayley surrogate Adam (fast surrogate optimization -> evaluate real ASTC)
            t_s = time.perf_counter()
            dev_t = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
            X0t = torch.from_numpy((g0.reshape(-1, 4) - g0.reshape(-1, 4).mean(axis=0)).astype(np.float32)).to(dev_t)
            X1t = torch.from_numpy((g1.reshape(-1, 4) - g1.reshape(-1, 4).mean(axis=0)).astype(np.float32)).to(dev_t)
            M0t = torch.from_numpy(M8[:4, :4].astype(np.float32)).to(dev_t)
            M1t = torch.from_numpy(M8[4:, 4:].astype(np.float32)).to(dev_t)
            R0b = torch.from_numpy(R0_met.astype(np.float32)).to(dev_t)
            R1b = torch.from_numpy(R1_met.astype(np.float32)).to(dev_t)
            S0 = nn.Parameter(torch.zeros((4, 4), dtype=torch.float32, device=dev_t))
            S1 = nn.Parameter(torch.zeros((4, 4), dtype=torch.float32, device=dev_t))
            opt_c = torch.optim.Adam([S0, S1], lr=0.04)
            eye4 = torch.eye(4, dtype=torch.float32, device=dev_t)
            for _ in range(100):
                opt_c.zero_grad()
                K0, K1 = S0 - S0.t(), S1 - S1.t()
                Q0 = torch.linalg.solve(eye4 + K0, eye4 - K0) @ R0b
                Q1 = torch.linalg.solve(eye4 + K1, eye4 - K1) @ R1b
                Y0, Y1 = X0t @ Q0.t(), X1t @ Q1.t()
                sp0 = (Y0.max(dim=0).values - Y0.min(dim=0).values).clamp_min(1e-4)
                sp1 = (Y1.max(dim=0).values - Y1.min(dim=0).values).clamp_min(1e-4)
                M0p = Q0 @ M0t @ Q0.t()
                M1p = Q1 @ M1t @ Q1.t()
                loss_c = torch.sum((sp0 ** 2) * torch.diag(M0p).clamp_min(0.0)) + torch.sum((sp1 ** 2) * torch.diag(M1p).clamp_min(0.0))
                loss_c.backward()
                opt_c.step()
            with torch.no_grad():
                K0, K1 = S0 - S0.t(), S1 - S1.t()
                R0_cay = (torch.linalg.solve(eye4 + K0, eye4 - K0) @ R0b).cpu().numpy().astype(np.float64)
                R1_cay = (torch.linalg.solve(eye4 + K1, eye4 - K1) @ R1b).cpu().numpy().astype(np.float64)
            dt_cay = time.perf_counter() - t_s
            A0c, c0c, g0c, cl0c = _fit_safe_box_affine(g0, R0_cay)
            A1c, c1c, g1c, cl1c = _fit_safe_box_affine(g1, R1_cay)
            res_cay = _eval_transform_full(
                dec0, g0, g1, mat, A0c, c0c, g0c, cl0c, A1c, c1c, g1c, cl1c,
                block0=block, block1=block, cache=cache, codec=codec,
                work_dir=t3_dir / "search_assets" / f"{mat_name}_s{seed}" / "cayley_surrogate",
                use_cw=True, device=device,
            )
            search_rows.append({"material": mat_name, "seed": seed, "optimizer": "cayley_surrogate", "search_seconds": dt_cay, **res_cay})

            # 2) Givens Coordinate Descent on real ASTC
            t_s = time.perf_counter()
            th_cd = init_th.copy()
            best_cd, pkg_cd = base_psnr, base_pkg
            for step_rad in (0.18, 0.06):
                for j in range(14):
                    delta = step_rad if j < 12 else (0.10 if step_rad > 0.1 else 0.04)
                    for sign in (+1.0, -1.0):
                        cand = th_cd.copy()
                        cand[j] += sign * delta
                        p_val, p_pkg = _eval_params(cand)
                        if p_val > best_cd + 1e-4:
                            best_cd = p_val
                            th_cd = cand
                            pkg_cd = p_pkg
            dt_cd = time.perf_counter() - t_s
            res_cd = _eval_transform_full(
                dec0, g0, g1, mat,
                pkg_cd["A0"], pkg_cd["c0"], pkg_cd["g0x"], pkg_cd["cl0"],
                pkg_cd["A1"], pkg_cd["c1"], pkg_cd["g1x"], pkg_cd["cl1"],
                block0=block, block1=block, cache=cache, codec=codec,
                work_dir=t3_dir / "search_assets" / f"{mat_name}_s{seed}" / "givens_coord",
                use_cw=True, device=device,
            )
            search_rows.append({"material": mat_name, "seed": seed, "optimizer": "givens_coord_descent", "search_seconds": dt_cd, **res_cd})

            # 3) Random Search on real ASTC (24 trials)
            t_s = time.perf_counter()
            best_rs, pkg_rs = base_psnr, base_pkg
            for _ in range(24):
                cand = init_th.copy()
                cand[:12] += rng.normal(0.0, 0.25, size=12)
                cand[12:] = rng.uniform(0.0, 0.25, size=2)
                p_val, p_pkg = _eval_params(cand)
                if p_val > -1e5:
                    dec_t, _ = _compensate_decoder(dec0, p_pkg["A0"], p_pkg["c0"], p_pkg["A1"], p_pkg["c1"])
                    surr_t = _compute_surrogate_scores(dec_t, p_pkg["g0x"], p_pkg["g1x"], mat, block, block, device=device)
                    corr_samples.append({"material": mat_name, "seed": seed, "source": "random_search", "real_astc_psnr": p_val, **surr_t})
                if p_val > best_rs + 1e-4:
                    best_rs = p_val
                    pkg_rs = p_pkg
            dt_rs = time.perf_counter() - t_s
            res_rs = _eval_transform_full(
                dec0, g0, g1, mat,
                pkg_rs["A0"], pkg_rs["c0"], pkg_rs["g0x"], pkg_rs["cl0"],
                pkg_rs["A1"], pkg_rs["c1"], pkg_rs["g1x"], pkg_rs["cl1"],
                block0=block, block1=block, cache=cache, codec=codec,
                work_dir=t3_dir / "search_assets" / f"{mat_name}_s{seed}" / "random_search",
                use_cw=True, device=device,
            )
            search_rows.append({"material": mat_name, "seed": seed, "optimizer": "random_search_real", "search_seconds": dt_rs, **res_rs})

            # 4) (1+6)-ES black-box optimizer on real ASTC (4 gens x 6 offspring = 24 evals)
            t_s = time.perf_counter()
            th_es = init_th.copy()
            best_es, pkg_es = base_psnr, base_pkg
            sigma = np.array([0.16] * 12 + [0.08, 0.08], dtype=np.float64)
            for _gen in range(4):
                improved = False
                for _k in range(6):
                    cand = th_es + rng.normal(0.0, 1.0, size=14) * sigma
                    p_val, p_pkg = _eval_params(cand)
                    if p_val > best_es + 1e-4:
                        best_es = p_val
                        th_es = cand
                        pkg_es = p_pkg
                        improved = True
                sigma *= (1.1 if improved else 0.7)
            dt_es = time.perf_counter() - t_s
            res_es = _eval_transform_full(
                dec0, g0, g1, mat,
                pkg_es["A0"], pkg_es["c0"], pkg_es["g0x"], pkg_es["cl0"],
                pkg_es["A1"], pkg_es["c1"], pkg_es["g1x"], pkg_es["cl1"],
                block0=block, block1=block, cache=cache, codec=codec,
                work_dir=t3_dir / "search_assets" / f"{mat_name}_s{seed}" / "es_real",
                use_cw=True, device=device,
            )
            search_rows.append({"material": mat_name, "seed": seed, "optimizer": "es_real_astc", "search_seconds": dt_es, **res_es})
            print(
                f"[task3] {mat_name} s{seed}: MetricRot+Scale={base_psnr:.3f} -> Cayley={res_cay['channel_weighted_psnr']:.3f}, "
                f"GivensCD={res_cd['channel_weighted_psnr']:.3f}, ES={res_es['channel_weighted_psnr']:.3f}",
                flush=True,
            )

    pd.DataFrame(mech_rows).to_csv(mech_csv, index=False)
    pd.DataFrame(search_rows).to_csv(search_csv, index=False)

    # Surrogate-vs-real Spearman correlation per material & overall
    df_corr = pd.DataFrame(corr_samples)
    surr_cols = ["surr_endpoint_fit", "surr_decoder_quad", "surr_block_cov_offdiag", "surr_dyn_range_util", "surr_combined"]
    corr_rows: List[Dict[str, Any]] = []
    for col in surr_cols:
        # Within-material rank correlations averaged
        rhos = []
        for (m, s), grp in df_corr.groupby(["material", "seed"]):
            if len(grp) >= 4:
                r = grp["real_astc_psnr"].corr(grp[col], method="spearman")
                if math.isfinite(float(r)):
                    rhos.append(float(r))
        corr_rows.append({
            "surrogate": col,
            "mean_within_mat_spearman": float(np.mean(rhos)) if rhos else float("nan"),
            "num_groups": len(rhos),
            "total_samples": len(df_corr),
        })
    pd.DataFrame(corr_rows).to_csv(corr_csv, index=False)
    return {"mech_csv": str(mech_csv), "search_csv": str(search_csv), "corr_csv": str(corr_csv)}


def optimize_latent_givens_coord_descent(
    dec0: FNTCDecoder,
    g0: np.ndarray,
    g1: np.ndarray,
    mat: MaterialSet,
    *,
    block0: str = "6x6",
    block1: str = "6x6",
    cache: ASTCEncodeCache,
    codec: OfficialASTCCodec,
    step_rads: Sequence[float] = (0.18, 0.06),
    device: str = "cuda",
) -> Tuple[FNTCDecoder, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Standalone Task 3 Givens+Clip real-ASTC latent basis refinement starting from MetricRot+Scale."""
    t0 = time.perf_counter()
    h, w = mat.height, mat.width
    cw_info = compute_global_channel_weights(dec0, g0, g1, mat=mat, device=device)
    M8 = np.array(cw_info["M_global_8x8"], dtype=np.float64)

    def _metric_R(M_sub: np.ndarray) -> np.ndarray:
        _, evecs = np.linalg.eigh(M_sub)
        R = evecs[:, ::-1].T
        if np.linalg.det(R) < 0:
            R[0] *= -1.0
        return R

    R0_met, R1_met = _metric_R(M8[:4, :4]), _metric_R(M8[4:, 4:])

    def _eval(theta14: np.ndarray) -> Tuple[float, Dict[str, Any]]:
        R0_p = _givens_matrix_4d(theta14[:6]) @ R0_met
        R1_p = _givens_matrix_4d(theta14[6:12]) @ R1_met
        cp0 = float(np.clip(theta14[12], 0.0, 0.5))
        cp1 = float(np.clip(theta14[13], 0.0, 0.5))
        A0, c0, g0x, cl0 = _fit_safe_box_affine(g0, R0_p, clip_percentile=cp0)
        A1, c1, g1x, cl1 = _fit_safe_box_affine(g1, R1_p, clip_percentile=cp1)
        if np.linalg.cond(A0) > 5.0 or np.linalg.cond(A1) > 5.0 or cl0 > 0.01 or cl1 > 0.01:
            return -1e6, {}
        dec_p, max_w = _compensate_decoder(dec0, A0, c0, A1, c1)
        if max_w > 100.0:
            return -1e6, {}
        cw_i = compute_global_channel_weights(dec_p, g0x, g1x, mat=mat, device=device)
        g0_d, _, _ = cache.encode_and_decode(g0x, block=block0, cw=cw_i["cw0"], astc_codec=codec)
        g1_d, _, _ = cache.encode_and_decode(g1x, block=block1, cw=cw_i["cw1"], astc_codec=codec)
        rec = np.clip(decode_grids_with_decoder(dec_p, g0_d, g1_d, h, w, device=device), 0.0, 1.0)
        mse = float(np.mean((rec - mat.tensor) ** 2))
        return float(-10.0 * math.log10(max(mse, 1e-12))), {"dec": dec_p, "g0": g0x, "g1": g1x}

    th = np.zeros(14, dtype=np.float64)
    best_p, best_pkg = _eval(th)
    init_p = best_p
    for sr in step_rads:
        for j in range(14):
            delta = sr if j < 12 else (0.10 if sr > 0.1 else 0.04)
            for sign in (+1.0, -1.0):
                cand = th.copy()
                cand[j] += sign * delta
                pv, ppkg = _eval(cand)
                if pv > best_p + 1e-4:
                    best_p, th, best_pkg = pv, cand, ppkg

    return (
        best_pkg["dec"],
        best_pkg["g0"],
        best_pkg["g1"],
        {"psnr_init": init_p, "psnr_after": best_p, "seconds": float(time.perf_counter() - t0)},
    )
