"""EXP-008 Task 5: Cross-Mip Role Conflict, Semantic Specialization, Latent Redundancy & High-Freq Rank.

Implements:
  - 5.1 Gradient Conflict across shared physical mips (raw cosine, M^{-1}-whitened cosine,
        output-space Jacobian cosine, per-channel, per-ASTC-block, training stage dynamics,
        and causal single-LOD step intervention negative-transfer test)
  - 5.2 Decoder Semantic Specialization (W_A vs W_B norms, output variance, leave-one-out drop, Jacobian ratio)
  - 5.3 Cross-Mip Latent Redundancy on equal-res Dual-Texture grids (CCA, principal angles, whitened SVD, cond residual)
  - 5.4 High-Frequency Residual Effective Rank via exact sparse bilinear operator U (2-scale & 3-scale joint!)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from .data.pbr import MaterialSet, load_pbr_material
from .exp008_engine import compute_joint_mip_sensitivity_metric, train_multiscale_joint
from .exp008_infra import (
    DualTexMultiscaleFNTCModel,
    EXP008Config,
    SharedMipFNTCModel,
    append_row_csv,
    apply_decoder_postprocess,
    build_physical_gt_mip_chain,
    build_physical_gt_mip_chain_phys,
    compute_fntc_loss_weights,
    evaluate_model_at_lod,
    exp008_reports_dir,
    load_completed_keys,
    log_failure_csv,
)
from .models.fntc import make_texel_center_uvs


# --------------------------------------------------------------------------------------
# 5.1 Gradient Conflict & Negative Transfer Intervention
# --------------------------------------------------------------------------------------

def _compute_mip_loss_grad(
    model: SharedMipFNTCModel,
    mat: MaterialSet,
    gt_raw_chain: Sequence[torch.Tensor],
    lod_int: int,
    mip_idx: int,
    lw_norm: torch.Tensor,
) -> Tuple[torch.Tensor, float]:
    """Compute exact full-grid gradient `dL_{lod_int} / dG_{mip_idx}` and scalar loss `L_{lod_int}`."""
    dev = next(model.parameters()).device
    mh, mw, _ = gt_raw_chain[lod_int].shape
    uv = make_texel_center_uvs(mh, mw, device=dev)
    gt = gt_raw_chain[lod_int].reshape(-1, mat.num_channels)

    model.zero_grad(set_to_none=True)
    old_qat = model.qat_enable
    model.qat_enable = False
    raw = model.decode_integer_lod_raw(uv, lod_int)
    pred = apply_decoder_postprocess(raw, mat, apply_clamp=True, normalize_normal=True, ste_clamp=True)
    loss = torch.mean(((pred - gt) ** 2) * lw_norm)
    grad = torch.autograd.grad(loss, model.grids[mip_idx], retain_graph=False, allow_unused=True)[0]
    model.qat_enable = old_qat
    if grad is None:
        grad = torch.zeros_like(model.grids[mip_idx])
    return grad.detach().clone(), float(loss.item())


def _safe_cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float:
    na = float(torch.linalg.norm(a).item())
    nb = float(torch.linalg.norm(b).item())
    if na < eps or nb < eps:
        return 0.0
    return float(torch.sum(a * b).item() / (na * nb))


@torch.no_grad()
def _eval_lod_loss_val(
    model: SharedMipFNTCModel,
    mat: MaterialSet,
    gt_raw_chain: Sequence[torch.Tensor],
    lod_int: int,
    lw_norm: torch.Tensor,
) -> float:
    dev = next(model.parameters()).device
    mh, mw, _ = gt_raw_chain[lod_int].shape
    uv = make_texel_center_uvs(mh, mw, device=dev)
    gt = gt_raw_chain[lod_int].reshape(-1, mat.num_channels)
    old_qat = model.qat_enable
    model.qat_enable = False
    pred = model.forward_lod(uv, float(lod_int), mat, apply_clamp=True, normalize_normal=True)
    model.qat_enable = old_qat
    return float(torch.mean(((pred - gt) ** 2) * lw_norm).item())


def measure_gradient_conflict_snapshot(
    model: SharedMipFNTCModel,
    mat: MaterialSet,
    gt_raw_chain: Sequence[torch.Tensor],
    lw_norm: torch.Tensor,
    *,
    stage_label: str,
    step: int,
    arch_id: str,
    phase: str,
    seed: int,
    mips_to_check: Sequence[int] = (1, 2, 3),
    block_size: int = 6,
) -> List[Dict[str, Any]]:
    """Measure gradient conflict & single-LOD causal step negative transfer on shared physical mips."""
    dev = next(model.parameters()).device
    rows: List[Dict[str, Any]] = []

    for j in mips_to_check:
        if j >= model.num_levels:
            continue
        affected = [lv for lv in model.affected_lods_for_mip(j) if lv < model.num_levels]
        if len(affected) < 2:
            continue
        # Compare adjacent pair referencing G_j (e.g. for G1: LOD 0 vs LOD 1; for G2: LOD 1 vs LOD 2)
        li, lk = affected[0], affected[1]
        gi, loss_i0 = _compute_mip_loss_grad(model, mat, gt_raw_chain, li, j, lw_norm)
        gk, loss_k0 = _compute_mip_loss_grad(model, mat, gt_raw_chain, lk, j, lw_norm)

        cos_global = _safe_cosine(gi, gk)
        norm_i = float(torch.linalg.norm(gi).item())
        norm_k = float(torch.linalg.norm(gk).item())
        norm_ratio = norm_i / max(norm_k, 1e-12)

        # Per-channel cosines
        ch_cos = [_safe_cosine(gi[..., c], gk[..., c]) for c in range(4)]

        # Output-space Jacobian conflict: compare J_{i,j} g_i vs J_{k,j} g_k in R^C
        Ji = model.effective_jacobian_for_lod_mip(li, j)
        Jk = model.effective_jacobian_for_lod_mip(lk, j)
        cos_output_space = float("nan")
        cos_whitened = float("nan")
        if Ji is not None and Jk is not None:
            out_gi = torch.matmul(gi, Ji.t())
            out_gk = torch.matmul(gk, Jk.t())
            cos_output_space = _safe_cosine(out_gi, out_gk)
            M_j = torch.from_numpy(compute_joint_mip_sensitivity_metric(model, mat, j)).to(dev).float()
            M_inv = torch.linalg.inv(M_j + 1e-5 * torch.eye(4, device=dev))
            gi_M_gk = float(torch.sum(gi * torch.matmul(gk, M_inv)).item())
            ni_M = math.sqrt(max(float(torch.sum(gi * torch.matmul(gi, M_inv)).item()), 1e-12))
            nk_M = math.sqrt(max(float(torch.sum(gk * torch.matmul(gk, M_inv)).item()), 1e-12))
            cos_whitened = gi_M_gk / (ni_M * nk_M)

        # Per-ASTC-block (bx x by) cosine statistics
        gh, gw, _ = gi.shape
        nby = max(1, gh // block_size)
        nbx = max(1, gw // block_size)
        crop_h, crop_w = nby * block_size, nbx * block_size
        if crop_h >= block_size and crop_w >= block_size:
            bi = gi[:crop_h, :crop_w, :].view(nby, block_size, nbx, block_size, 4).permute(0, 2, 1, 3, 4).reshape(-1, block_size * block_size * 4)
            bk = gk[:crop_h, :crop_w, :].view(nby, block_size, nbx, block_size, 4).permute(0, 2, 1, 3, 4).reshape(-1, block_size * block_size * 4)
        else:
            bi = gi.reshape(1, -1)
            bk = gk.reshape(1, -1)
        nb_i = torch.linalg.norm(bi, dim=1)
        nb_k = torch.linalg.norm(bk, dim=1)
        valid = (nb_i > 1e-10) & (nb_k > 1e-10)
        if valid.any():
            blk_cos = (torch.sum(bi[valid] * bk[valid], dim=1) / (nb_i[valid] * nb_k[valid])).cpu().numpy()
            blk_mean = float(np.mean(blk_cos))
            blk_median = float(np.median(blk_cos))
            blk_neg_frac = float(np.mean(blk_cos < 0.0))
        else:
            blk_mean, blk_median, blk_neg_frac = 0.0, 0.0, 0.0

        # Causal single-LOD intervention test: step ONLY along g_i, measure delta L_k (and vice versa)
        eps_step = 0.02 * math.sqrt(float(gi.numel()))
        with torch.no_grad():
            g_saved = model.grids[j].detach().clone()
            # Step along -g_i
            if norm_i > 1e-12:
                model.grids[j].copy_(torch.clamp(g_saved - (eps_step / norm_i) * gi, -0.5, 0.5))
            loss_i_after_i = _eval_lod_loss_val(model, mat, gt_raw_chain, li, lw_norm)
            loss_k_after_i = _eval_lod_loss_val(model, mat, gt_raw_chain, lk, lw_norm)
            # Step along -g_k
            if norm_k > 1e-12:
                model.grids[j].copy_(torch.clamp(g_saved - (eps_step / norm_k) * gk, -0.5, 0.5))
            loss_i_after_k = _eval_lod_loss_val(model, mat, gt_raw_chain, li, lw_norm)
            loss_k_after_k = _eval_lod_loss_val(model, mat, gt_raw_chain, lk, lw_norm)
            model.grids[j].copy_(g_saved)

        rows.append({
            "phase": phase,
            "material": mat.name,
            "size": int(mat.height),
            "seed": int(seed),
            "arch_id": arch_id,
            "stage": stage_label,
            "step": int(step),
            "mip_idx": int(j),
            "lod_i": int(li),
            "lod_k": int(lk),
            "cos_global": cos_global,
            "cos_output_space": cos_output_space,
            "cos_whitened": cos_whitened,
            "blk_cos_mean": blk_mean,
            "blk_cos_median": blk_median,
            "blk_neg_frac": blk_neg_frac,
            "grad_norm_i": norm_i,
            "grad_norm_k": norm_k,
            "grad_norm_ratio": norm_ratio,
            "cos_ch0": ch_cos[0],
            "cos_ch1": ch_cos[1],
            "cos_ch2": ch_cos[2],
            "cos_ch3": ch_cos[3],
            "interv_step_i_delta_Li": float(loss_i_after_i - loss_i0),
            "interv_step_i_delta_Lk": float(loss_k_after_i - loss_k0),
            "interv_step_k_delta_Li": float(loss_i_after_k - loss_i0),
            "interv_step_k_delta_Lk": float(loss_k_after_k - loss_k0),
            "neg_transfer_i_to_k": bool((loss_k_after_i - loss_k0) > 0.0),
            "neg_transfer_k_to_i": bool((loss_i_after_k - loss_i0) > 0.0),
        })
    return rows


# --------------------------------------------------------------------------------------
# 5.2 Decoder Semantic Specialization Analysis
# --------------------------------------------------------------------------------------

@torch.no_grad()
def analyze_decoder_semantics(
    model: SharedMipFNTCModel,
    mat: MaterialSet,
    gt_raw_chain: Sequence[torch.Tensor],
    gt_phys_chain: Sequence[torch.Tensor],
    *,
    phase: str,
    arch_id: str,
    seed: int,
) -> List[Dict[str, Any]]:
    """Quantify semantic role specialization between Branch A (0:4) and Branch B (4:8)."""
    dev = next(model.parameters()).device
    rows: List[Dict[str, Any]] = []
    if model.W is None:
        return rows  # Independent decoder has separate W_l per LOD

    for lv in (0, 1, 2):
        if lv >= model.num_levels:
            continue
        mh, mw, _ = gt_raw_chain[lv].shape
        uv = make_texel_center_uvs(mh, mw, device=dev)
        feats = model.sample_branch_features_integer(uv, lv)
        if model.mode in ("D2_fixed_mod", "E2_sliding_mod"):
            s_l = model.get_lod_scale(lv)
            assert s_l is not None
            feats = [f * s_l[bi].unsqueeze(0) for bi, f in enumerate(feats)]
        elif model.mode == "D3_fixed_4x4":
            R_l = model.get_lod_4x4(lv)
            assert R_l is not None
            feats = [torch.matmul(f, R_l[bi].t()) for bi, f in enumerate(feats)]

        JA = model.effective_jacobian_for_lod_mip(lv, model.branch_indices(lv)[0])
        JB = model.effective_jacobian_for_lod_mip(lv, model.branch_indices(lv)[1])
        # Direct branch outputs
        out_A = torch.matmul(feats[0], model.W[:, 0:4].t())  # [N, C]
        out_B = torch.matmul(feats[1], model.W[:, 4:8].t())
        bias = model.b if model.b is not None else model.b_indep[lv]

        full_ev = evaluate_model_at_lod(model, mat, gt_raw_chain, gt_phys_chain, float(lv))

        # Leave-one-branch-out quality drop
        gt_np = gt_raw_chain[lv].cpu().numpy()
        pred_noA = apply_decoder_postprocess(out_B + bias, mat).view(mh, mw, mat.num_channels).cpu().numpy()
        pred_noB = apply_decoder_postprocess(out_A + bias, mat).view(mh, mw, mat.num_channels).cpu().numpy()
        mse_noA = float(np.mean((gt_np - pred_noA) ** 2))
        mse_noB = float(np.mean((gt_np - pred_noB) ** 2))
        psnr_noA = 10.0 * math.log10(1.0 / max(mse_noA, 1e-12))
        psnr_noB = 10.0 * math.log10(1.0 / max(mse_noB, 1e-12))

        for m in mat.maps:
            s, e = m.start_ch, m.end_ch
            var_A = float(torch.var(out_A[:, s:e], dim=0).sum().item())
            var_B = float(torch.var(out_B[:, s:e], dim=0).sum().item())
            jnorm_A = float(torch.linalg.norm(JA[s:e, :]).item()) if JA is not None else float("nan")
            jnorm_B = float(torch.linalg.norm(JB[s:e, :]).item()) if JB is not None else float("nan")
            rows.append({
                "phase": phase,
                "material": mat.name,
                "size": int(mat.height),
                "seed": int(seed),
                "arch_id": arch_id,
                "lod": int(lv),
                "map_name": m.name,
                "full_lod_psnr": full_ev["psnr_channel"],
                "drop_psnr_remove_A": float(full_ev["psnr_channel"] - psnr_noA),
                "drop_psnr_remove_B": float(full_ev["psnr_channel"] - psnr_noB),
                "var_contrib_A": var_A,
                "var_contrib_B": var_B,
                "var_share_A": var_A / max(var_A + var_B, 1e-12),
                "jac_norm_A": jnorm_A,
                "jac_norm_B": jnorm_B,
                "jac_share_A": jnorm_A / max(jnorm_A + jnorm_B, 1e-12),
            })
    return rows


# --------------------------------------------------------------------------------------
# 5.3 Cross-Mip Latent Redundancy (CCA, Principal Angles, Whitened SVD, Conditional R^2)
# --------------------------------------------------------------------------------------

def analyze_dual_latent_redundancy(
    dual_model: DualTexMultiscaleFNTCModel,
    mat: MaterialSet,
    *,
    phase: str,
    arch_id: str,
    seed: int,
) -> List[Dict[str, Any]]:
    """Analyze equal-resolution feature grids between Texture 0 and Texture 1 (basis-invariant!)."""
    rows: List[Dict[str, Any]] = []
    # Find equal-resolution pairs (e.g. G0 mip 1 vs G1 mip 0 at 256^2, G0 mip 2 vs G1 mip 1 at 128^2)
    for lv0, g0 in enumerate(dual_model.pyr0):
        for lv1, g1 in enumerate(dual_model.pyr1):
            if g0.shape[:2] != g1.shape[:2] or g0.shape[0] < 16:
                continue
            X = g0.detach().cpu().numpy().reshape(-1, 4).astype(np.float64)
            Y = g1.detach().cpu().numpy().reshape(-1, 4).astype(np.float64)
            Xc = X - X.mean(axis=0, keepdims=True)
            Yc = Y - Y.mean(axis=0, keepdims=True)
            n = float(X.shape[0])

            # Whiten X and Y via SVD (handles rank deficiency safely)
            Ux, Sx, _ = np.linalg.svd(Xc, full_matrices=False)
            Uy, Sy, _ = np.linalg.svd(Yc, full_matrices=False)
            # Principal angles & CCA canonical correlations = singular values of Ux^T @ Uy!
            cca_corrs = np.clip(np.linalg.svd(Ux.T @ Uy, compute_uv=False), 0.0, 1.0)
            angles_deg = np.degrees(np.arccos(cca_corrs))

            # Whitened joint spectrum of [Ux * sqrt(n), Uy * sqrt(n)] -> singular values show joint redundancy
            joint_s = np.linalg.svd(np.hstack([Ux, Uy]), compute_uv=False)
            p_js = (joint_s ** 2) / max(float(np.sum(joint_s ** 2)), 1e-12)
            joint_eff_rank = float(np.exp(-np.sum(p_js * np.log(np.clip(p_js, 1e-12, None)))))

            # Basis-invariant conditional linear prediction residual: min_A ||Y_c - X_c A||^2 / ||Y_c||^2
            A_xy, _, _, _ = np.linalg.lstsq(Xc, Yc, rcond=None)
            res_y_given_x = float(np.sum((Yc - Xc @ A_xy) ** 2) / max(float(np.sum(Yc ** 2)), 1e-12))
            A_yx, _, _, _ = np.linalg.lstsq(Yc, Xc, rcond=None)
            res_x_given_y = float(np.sum((Xc - Yc @ A_yx) ** 2) / max(float(np.sum(Xc ** 2)), 1e-12))

            rows.append({
                "phase": phase,
                "material": mat.name,
                "size": int(mat.height),
                "seed": int(seed),
                "arch_id": arch_id,
                "g0_mip": int(lv0),
                "g1_mip": int(lv1),
                "grid_res": int(g0.shape[0]),
                "cca_1": float(cca_corrs[0]),
                "cca_2": float(cca_corrs[1]),
                "cca_3": float(cca_corrs[2]),
                "cca_4": float(cca_corrs[3]),
                "cca_mean": float(np.mean(cca_corrs)),
                "principal_angle_min_deg": float(angles_deg[0]),
                "principal_angle_mean_deg": float(np.mean(angles_deg)),
                "joint_whitened_eff_rank": joint_eff_rank,
                "unexplained_var_g1_given_g0": res_y_given_x,
                "unexplained_var_g0_given_g1": res_x_given_y,
                "explained_r2_g1_from_g0": 1.0 - res_y_given_x,
                "explained_r2_g0_from_g1": 1.0 - res_x_given_y,
            })
    return rows


# --------------------------------------------------------------------------------------
# 5.4 High-Frequency Residual Effective Rank via Sparse Bilinear Operator U
# --------------------------------------------------------------------------------------

def build_sparse_bilinear_upsample_matrix(
    coarse_h: int,
    coarse_w: int,
    fine_h: int,
    fine_w: int,
) -> sp.csr_matrix:
    """Exact sparse matrix U matching texel-center circular-repeat `sample_bilinear_repeat`."""
    ys = (np.arange(fine_h, dtype=np.float64) + 0.5) / float(fine_h)
    xs = (np.arange(fine_w, dtype=np.float64) + 0.5) / float(fine_w)
    pos_x = xs * float(coarse_w) - 0.5
    pos_y = ys * float(coarse_h) - 0.5

    ix0 = np.floor(pos_x).astype(np.int64)
    iy0 = np.floor(pos_y).astype(np.int64)
    fx = pos_x - ix0
    fy = pos_y - iy0

    x0 = ix0 % coarse_w
    x1 = (ix0 + 1) % coarse_w
    y0 = iy0 % coarse_h
    y1 = (iy0 + 1) % coarse_h

    # Grid of fine row indices [fine_h, fine_w]
    yy, xx = np.meshgrid(np.arange(fine_h, dtype=np.int64), np.arange(fine_w, dtype=np.int64), indexing="ij")
    rows_f = (yy * fine_w + xx).ravel()

    y0g, x0g = y0[yy], x0[xx]
    y1g, x1g = y1[yy], x1[xx]
    fxg, fyg = fx[xx], fy[yy]

    c00 = (y0g * coarse_w + x0g).ravel()
    c10 = (y0g * coarse_w + x1g).ravel()
    c01 = (y1g * coarse_w + x0g).ravel()
    c11 = (y1g * coarse_w + x1g).ravel()

    w00 = ((1.0 - fxg) * (1.0 - fyg)).ravel()
    w10 = (fxg * (1.0 - fyg)).ravel()
    w01 = ((1.0 - fxg) * fyg).ravel()
    w11 = (fxg * fyg).ravel()

    all_r = np.concatenate([rows_f, rows_f, rows_f, rows_f])
    all_c = np.concatenate([c00, c10, c01, c11])
    all_v = np.concatenate([w00, w10, w01, w11])
    return sp.csr_matrix((all_v, (all_r, all_c)), shape=(fine_h * fine_w, coarse_h * coarse_w))


def compute_high_freq_residual_rank(
    mat: MaterialSet,
    *,
    phase: str,
    use_3mip_joint: bool = True,
) -> List[Dict[str, Any]]:
    """Compute exact P_U = U U^+ projection residual `R = (I - P_U) Y` and 4D Eckart-Young lower bound."""
    h, w, c = mat.height, mat.width, mat.num_channels
    Y = mat.tensor.astype(np.float64).reshape(h * w, c)
    Y_energy = float(np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2))

    U1 = build_sparse_bilinear_upsample_matrix(max(1, h // 2), max(1, w // 2), h, w)
    configs = [("2scale_H_over_2", U1)]
    if use_3mip_joint and h >= 8 and w >= 8:
        U2 = build_sparse_bilinear_upsample_matrix(max(1, h // 4), max(1, w // 4), h, w)
        configs.append(("3scale_H_over_2_and_4", sp.hstack([U1, U2], format="csr")))

    rows: List[Dict[str, Any]] = []
    for tag, U in configs:
        # Solve normal equations (U^T U + eps I) X = U^T Y cleanly for all C channels
        UtU = (U.T @ U).tocsc() + 1e-10 * sp.eye(U.shape[1], format="csc")
        UtY = U.T @ Y
        X_opt = spla.spsolve(UtU, UtY)
        R = Y - U @ X_opt

        res_energy = float(np.sum(R ** 2))
        cov_R = R.T @ R
        eigvals = np.linalg.eigvalsh(cov_R)[::-1]
        eigvals = np.clip(eigvals, 0.0, None)
        tot_ev = max(float(np.sum(eigvals)), 1e-12)
        p_ev = eigvals / tot_ev
        eff_rank = float(np.exp(-np.sum(p_ev * np.log(np.clip(p_ev, 1e-12, None)))))
        top4_frac = float(np.sum(eigvals[:4]) / tot_ev)
        tail_mse = float(np.sum(eigvals[4:]) / float(h * w * c)) if c > 4 else 0.0
        psnr_4d_ub = 10.0 * math.log10(1.0 / max(tail_mse, 1e-12)) if tail_mse > 0 else float("inf")

        per_map_share: Dict[str, float] = {}
        for m in mat.maps:
            m_e = float(np.sum(R[:, m.start_ch : m.end_ch] ** 2))
            per_map_share[f"res_share_{m.name}"] = m_e / max(res_energy, 1e-12)

        rec = {
            "phase": phase,
            "material": mat.name,
            "size": int(h),
            "out_channels": int(c),
            "subspace": tag,
            "high_freq_energy_frac": res_energy / max(Y_energy, 1e-12),
            "residual_mse_total": res_energy / float(h * w * c),
            "top4_energy_frac": top4_frac,
            "effective_rank": eff_rank,
            "best_4d_approx_mse": tail_mse,
            "best_4d_psnr_upper_bound": psnr_4d_ub,
        }
        for k in range(min(c, 9)):
            rec[f"pca_eig_{k}"] = float(eigvals[k])
        rec.update(per_map_share)
        rows.append(rec)
    return rows


# --------------------------------------------------------------------------------------
# Task 5 Orchestrator
# --------------------------------------------------------------------------------------

def run_task5_diagnostics(
    cfg: EXP008Config,
    *,
    materials: Sequence[str],
    size: int = 256,
    seed: int = 0,
    phase: str = "phase1",
    skip_existing: bool = True,
) -> Dict[str, pd.DataFrame]:
    rep_dir = exp008_reports_dir()
    csv_conf = rep_dir / "task5_gradient_conflict.csv"
    csv_sem = rep_dir / "task5_decoder_semantics.csv"
    csv_red = rep_dir / "task5_latent_redundancy.csv"
    csv_rank = rep_dir / "task5_frequency_rank.csv"
    fail_csv = rep_dir / "failures.csv"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tp = dict(cfg.train_by_size.get(int(size), cfg.train_by_size[512]))
    steps = int(tp["steps"])
    snap_steps = [max(10, int(0.1 * steps)), max(20, int(0.5 * steps)), max(30, int(0.9 * steps))]
    snap_labels = {snap_steps[0]: "early_10pct", snap_steps[1]: "mid_50pct", snap_steps[2]: "late_90pct"}

    done_conf = load_completed_keys(csv_conf, ["phase", "material", "size", "seed", "arch_id", "stage"]) if skip_existing else set()
    done_red = load_completed_keys(csv_red, ["phase", "material", "size", "seed", "arch_id"]) if skip_existing else set()
    done_rank = load_completed_keys(csv_rank, ["phase", "material", "size", "subspace"]) if skip_existing else set()

    arch_list = [
        ("A1_sliding", "A1_sliding"),
        ("A2_sliding_indep", "A2_sliding_indep"),
        ("D1_fixed", "D1_fixed"),
        ("D2_fixed_mod", "D2_fixed_mod"),
        ("D3_fixed_4x4", "D3_fixed_4x4"),
    ]

    for mat_name in materials:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        # 5.4 Frequency rank
        if (phase, mat_name, str(size), "2scale_H_over_2") not in done_rank:
            try:
                for r in compute_high_freq_residual_rank(mat, phase=phase, use_3mip_joint=True):
                    append_row_csv(csv_rank, r)
            except Exception as exc:
                log_failure_csv(fail_csv, "task5_rank", {"material": mat_name, "size": size}, exc)

        # 5.3 Latent redundancy on DualTex B0
        if (phase, mat_name, str(size), str(seed), "B0_Dual_6x6") not in done_red:
            try:
                m_b0 = DualTexMultiscaleFNTCModel(size, size, mat.num_channels, (size, size), (max(1, size // 2), max(1, size // 2)), activation="affine", seed=seed)
                train_multiscale_joint(
                    m_b0, mat, steps=steps, samples_per_step=tp["samples_per_step"],
                    lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], seed=seed, device=dev,
                )
                for r in analyze_dual_latent_redundancy(m_b0, mat, phase=phase, arch_id="B0_Dual_6x6", seed=seed):
                    append_row_csv(csv_red, r)
            except Exception as exc:
                log_failure_csv(fail_csv, "task5_red", {"material": mat_name, "size": size}, exc)

        # 5.1 & 5.2 Shared-Mip Gradient Conflict & Semantic Specialization
        for arch_id, mode in arch_list:
            need_run = any((phase, mat_name, str(size), str(seed), arch_id, lbl) not in done_conf for lbl in snap_labels.values())
            if not need_run:
                continue
            try:
                m = SharedMipFNTCModel(size, size, mat.num_channels, mode=mode, seed=seed)
                def _hook(step_i: int, mod: SharedMipFNTCModel, mt: MaterialSet, graw: Sequence[torch.Tensor], gphys: Sequence[torch.Tensor], lwn: torch.Tensor) -> None:
                    lbl = snap_labels[step_i]
                    snaps = measure_gradient_conflict_snapshot(
                        mod, mt, graw, lwn, stage_label=lbl, step=step_i, arch_id=arch_id, phase=phase, seed=seed
                    )
                    for row in snaps:
                        append_row_csv(csv_conf, row)

                train_multiscale_joint(
                    m, mat, steps=steps, samples_per_step=tp["samples_per_step"],
                    lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], lr_mod=tp["lr_mod"],
                    seed=seed, device=dev, conflict_hook=_hook, conflict_steps=snap_steps,
                )
                dev_t = next(m.parameters()).device
                gt_r = build_physical_gt_mip_chain(mat, device=dev_t)
                gt_p = build_physical_gt_mip_chain_phys(mat, device=dev_t)
                for row in analyze_decoder_semantics(m, mat, gt_r, gt_p, phase=phase, arch_id=arch_id, seed=seed):
                    append_row_csv(csv_sem, row)
            except Exception as exc:
                log_failure_csv(fail_csv, "task5_conf", {"material": mat_name, "size": size, "arch_id": arch_id}, exc)

    return {
        "gradient_conflict": pd.read_csv(csv_conf) if csv_conf.exists() else pd.DataFrame(),
        "decoder_semantics": pd.read_csv(csv_sem) if csv_sem.exists() else pd.DataFrame(),
        "latent_redundancy": pd.read_csv(csv_red) if csv_red.exists() else pd.DataFrame(),
        "frequency_rank": pd.read_csv(csv_rank) if csv_rank.exists() else pd.DataFrame(),
    }
