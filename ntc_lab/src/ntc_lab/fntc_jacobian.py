"""Exact Decoder Jacobian, sensitivity metrics, and real ASTC error propagation (Task 3).

Supports:
  - Single-layer FNTC decoders (`affine`, `leaky_relu`, `hard_gelu`, `hard_swish`)
  - Multi-layer EXP-003 MLP reference (`exp003_mlp`)
  - Exact deployment post-processing chain rule:
      1. `none`: raw `D_theta(z)`
      2. `clamp_01`: `[0, 1]` output clipping mask
      3. `deployed`: `[0, 1]` clipping + tangent-space NormalGL unit-normalization
         (`J_norm(n) = (I - n_hat n_hat^T) / ||n||`)
  - Real ASTC perturbation propagation (`z = S(G)`, `eps = S(C(G)) - S(G)`):
      first-order Taylor `J_D(z) eps` vs true `Delta T`, higher-order nonlinear residual,
      and the total-reconstruction cross term `2 (D(z) - T_gt)^T Lambda Delta T`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .data.pbr import MaterialSet
from .models.fntc import (
    FNTCDecoder,
    FNTCModel,
    make_texel_center_uvs,
    sample_bilinear_repeat,
)

PostprocessMode = Literal["none", "clamp_01", "deployed"]


def _get_normal_slice(mat_or_maps: Any) -> Optional[Tuple[int, int]]:
    maps = mat_or_maps.maps if hasattr(mat_or_maps, "maps") else mat_or_maps
    if maps is None:
        return None
    for m in maps:
        name = m["name"] if isinstance(m, dict) else m.name
        if name == "normal":
            s = int(m["start_ch"] if isinstance(m, dict) else m.start_ch)
            n = int(m["num_ch"] if isinstance(m, dict) else m.num_ch)
            return (s, s + n)
    return None


@torch.no_grad()
def forward_with_postprocess(
    decoder: FNTCDecoder,
    z: torch.Tensor,
    *,
    postprocess_mode: PostprocessMode = "none",
    normal_slice: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Evaluate `decoder(z)` with optional `[0, 1]` clamp and NormalGL unit normalization."""
    y = decoder(z)
    if postprocess_mode == "none":
        return y
    y = y.clamp(0.0, 1.0)
    if postprocess_mode == "deployed" and normal_slice is not None:
        s0, s1 = int(normal_slice[0]), int(normal_slice[1])
        if s1 - s0 == 3:
            n_vec = y[:, s0:s1] * 2.0 - 1.0
            n_norm = torch.linalg.norm(n_vec, dim=-1, keepdim=True).clamp_min(1e-8)
            n_unit = n_vec / n_norm
            y = y.clone()
            y[:, s0:s1] = 0.5 * (n_unit + 1.0)
    return y


@torch.no_grad()
def compute_decoder_jacobian(
    decoder: FNTCDecoder,
    z: torch.Tensor,
    *,
    postprocess_mode: PostprocessMode = "none",
    normal_slice: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Exact analytical Jacobian `J_D(z)` of shape `[N, C_out, D_in]` matching `decoder` & post-proc."""
    z_f = z.float()
    n = z_f.shape[0]

    if decoder.activation == "exp003_mlp":
        assert decoder.net is not None
        x = z_f
        J: Optional[torch.Tensor] = None
        for mod in decoder.net:
            if isinstance(mod, nn.Linear):
                W = mod.weight.float()  # [O, I]
                x = torch.nn.functional.linear(x, W, mod.bias.float() if mod.bias is not None else None)
                if J is None:
                    J = W.unsqueeze(0).expand(n, -1, -1).contiguous()
                else:
                    J = torch.einsum("oi,nid->nod", W, J)
            elif isinstance(mod, nn.ReLU):
                mask = (x > 0.0).to(x.dtype)
                x = torch.relu(x)
                assert J is not None
                J = J * mask.unsqueeze(-1)
            else:
                raise TypeError(f"Unsupported layer {type(mod)} in exp003_mlp Jacobian")
        assert J is not None
        y_raw = x
    else:
        assert decoder.linear is not None
        W_full = decoder.linear.weight.float()  # [C_out, 8 or 9]
        W = W_full[:, : decoder.in_dim]  # drop extra_const_one column
        h = decoder.forward_linear(z_f)
        act = decoder.activation
        if act == "affine":
            d_sigma = torch.ones_like(h)
            y_raw = h
        elif act == "leaky_relu":
            d_sigma = torch.where(h >= 0.0, torch.ones_like(h), torch.full_like(h, 0.01))
            y_raw = torch.nn.functional.leaky_relu(h, negative_slope=0.01)
        elif act == "hard_gelu":
            # sigma(h) = h * clamp((h + 1.5)/3, 0, 1)
            d_sigma = torch.where(
                h <= -1.5,
                torch.zeros_like(h),
                torch.where(h >= 1.5, torch.ones_like(h), (2.0 * h + 1.5) / 3.0),
            )
            y_raw = h * torch.clamp((h + 1.5) / 3.0, 0.0, 1.0)
        elif act == "hard_swish":
            # sigma(h) = h * clamp(h + 3, 0, 6) / 6
            d_sigma = torch.where(
                h <= -3.0,
                torch.zeros_like(h),
                torch.where(h >= 3.0, torch.ones_like(h), (2.0 * h + 3.0) / 6.0),
            )
            y_raw = h * torch.clamp(h + 3.0, 0.0, 6.0) / 6.0
        else:
            raise ValueError(f"Unsupported activation {act!r}")
        J = d_sigma.unsqueeze(-1) * W.unsqueeze(0)  # [N, C_out, D_in]

    if postprocess_mode == "none":
        return J

    # [0, 1] clamp gate
    clamp_gate = ((y_raw > 0.0) & (y_raw < 1.0)).to(J.dtype)
    J = J * clamp_gate.unsqueeze(-1)

    if postprocess_mode == "deployed" and normal_slice is not None:
        s0, s1 = int(normal_slice[0]), int(normal_slice[1])
        if s1 - s0 == 3:
            y_clamped = y_raw.clamp(0.0, 1.0)
            n_vec = y_clamped[:, s0:s1] * 2.0 - 1.0  # [N, 3]
            n_norm = torch.linalg.norm(n_vec, dim=-1, keepdim=True).clamp_min(1e-8)
            n_unit = n_vec / n_norm  # [N, 3]
            eye3 = torch.eye(3, dtype=J.dtype, device=J.device).unsqueeze(0)
            # d((n_unit+1)/2) / d(y_clamped) = (I - n_unit n_unit^T) / ||n_vec||
            J_norm = (eye3 - n_unit.unsqueeze(-1) * n_unit.unsqueeze(-2)) / n_norm.unsqueeze(-1)
            J = J.clone()
            J[:, s0:s1, :] = torch.bmm(J_norm, J[:, s0:s1, :])

    return J


@torch.no_grad()
def compute_metric_tensor(
    J: torch.Tensor,
    lambda_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute `M(z) = J(z)^T diag(lambda) J(z)` of shape `[N, 8, 8]`."""
    if lambda_weights is None:
        return torch.bmm(J.transpose(1, 2), J)
    lw = lambda_weights.to(device=J.device, dtype=J.dtype).view(1, -1, 1)
    return torch.bmm(J.transpose(1, 2), J * lw)


@torch.no_grad()
def sample_latent_from_grids(
    g0: np.ndarray | torch.Tensor,
    g1: np.ndarray | torch.Tensor,
    uv: torch.Tensor,
) -> torch.Tensor:
    dev = uv.device
    t0 = g0.to(dev) if isinstance(g0, torch.Tensor) else torch.from_numpy(g0.astype(np.float32)).to(dev)
    t1 = g1.to(dev) if isinstance(g1, torch.Tensor) else torch.from_numpy(g1.astype(np.float32)).to(dev)
    z0 = sample_bilinear_repeat(t0, uv)
    z1 = sample_bilinear_repeat(t1, uv)
    return torch.cat([z0, z1], dim=-1)


@torch.no_grad()
def analyze_decoder_sensitivity(
    decoder: FNTCDecoder,
    g0: np.ndarray,
    g1: np.ndarray,
    *,
    height: int,
    width: int,
    mat: Optional[MaterialSet] = None,
    lambda_weights: Optional[torch.Tensor] = None,
    postprocess_mode: PostprocessMode = "none",
    sample_stride: int = 1,
    device: str = "cpu",
    chunk_size: int = 16384,
) -> Dict[str, Any]:
    """Measure Jacobian norms, singular spectrum, per-input/output sensitivity across UV."""
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    dec = decoder.to(dev).eval()
    normal_slice = _get_normal_slice(mat) if mat is not None else None
    uv = make_texel_center_uvs(height, width, device=dev)
    if sample_stride > 1:
        uv_grid = uv.reshape(height, width, 2)[::sample_stride, ::sample_stride].reshape(-1, 2)
    else:
        uv_grid = uv

    z_all = sample_latent_from_grids(g0, g1, uv_grid)
    n_pts = z_all.shape[0]
    lw = (
        lambda_weights.to(dev, dtype=torch.float32)
        if lambda_weights is not None
        else torch.ones(dec.out_dim, device=dev, dtype=torch.float32)
    )

    frob_sq_list: List[torch.Tensor] = []
    spec_list: List[torch.Tensor] = []
    svals_list: List[torch.Tensor] = []
    M_sum = torch.zeros((8, 8), dtype=torch.float64, device=dev)
    out_sens_sum = torch.zeros(dec.out_dim, dtype=torch.float64, device=dev)

    for start in range(0, n_pts, chunk_size):
        zc = z_all[start : start + chunk_size]
        Jc = compute_decoder_jacobian(
            dec, zc, postprocess_mode=postprocess_mode, normal_slice=normal_slice
        )
        # Weight rows by sqrt(lambda) for singular values & metric
        Jc_w = Jc * torch.sqrt(lw.clamp_min(0.0)).view(1, -1, 1)
        Mc = torch.bmm(Jc_w.transpose(1, 2), Jc_w)
        M_sum += Mc.sum(dim=0, dtype=torch.float64)

        frob_sq = torch.sum(Jc_w * Jc_w, dim=(1, 2))
        frob_sq_list.append(frob_sq.cpu())
        svals = torch.linalg.svdvals(Jc_w)  # [B, min(C, 8)]
        svals_list.append(svals.cpu())
        spec_list.append(svals[:, 0].cpu())
        out_sens_sum += torch.sum(Jc * Jc, dim=(0, 2), dtype=torch.float64)

    frob_arr = torch.sqrt(torch.cat(frob_sq_list, dim=0)).numpy()
    spec_arr = torch.cat(spec_list, dim=0).numpy()
    svals_arr = torch.cat(svals_list, dim=0).numpy()  # [N, min(C, 8)]

    M_global = (M_sum / float(n_pts)).cpu().numpy()
    eigvals_M, eigvecs_M = np.linalg.eigh(M_global)
    order = np.argsort(eigvals_M)[::-1]
    eigvals_M = eigvals_M[order]
    eigvecs_M = eigvecs_M[:, order]

    in_diag = np.diag(M_global)
    in_sens = np.maximum(in_diag, 0.0)
    out_sens = (out_sens_sum / float(n_pts)).cpu().numpy()

    mean_svals = svals_arr.mean(axis=0)
    cond_vals = svals_arr[:, 0] / np.maximum(svals_arr[:, -1], 1e-8)

    # Spatial sensitivity summary if sampled on full grid
    spatial_frob_stats = {
        "mean": float(np.mean(frob_arr)),
        "std": float(np.std(frob_arr)),
        "p5": float(np.percentile(frob_arr, 5)),
        "p50": float(np.percentile(frob_arr, 50)),
        "p95": float(np.percentile(frob_arr, 95)),
        "cv": float(np.std(frob_arr) / max(float(np.mean(frob_arr)), 1e-12)),
    }

    return {
        "activation": dec.activation,
        "postprocess_mode": postprocess_mode,
        "num_uv_samples": int(n_pts),
        "frobenius_norm": spatial_frob_stats,
        "spectral_norm": {
            "mean": float(np.mean(spec_arr)),
            "std": float(np.std(spec_arr)),
            "p95": float(np.percentile(spec_arr, 95)),
        },
        "mean_singular_values": mean_svals.tolist(),
        "mean_condition_number": float(np.mean(cond_vals)),
        "median_condition_number": float(np.median(cond_vals)),
        "M_global_8x8": M_global.tolist(),
        "M_global_eigenvalues": eigvals_M.tolist(),
        "input_channel_sensitivity_diag": in_sens.tolist(),
        "input_channel_sensitivity_norm": (in_sens / max(float(np.mean(in_sens)), 1e-12)).tolist(),
        "grid0_vs_grid1_share": [
            float(np.sum(in_sens[:4]) / max(float(np.sum(in_sens)), 1e-12)),
            float(np.sum(in_sens[4:]) / max(float(np.sum(in_sens)), 1e-12)),
        ],
        "output_channel_sensitivity": out_sens.tolist(),
        "output_channel_names": list(mat.channel_names) if mat is not None else [f"ch{i}" for i in range(dec.out_dim)],
    }


@torch.no_grad()
def analyze_astc_error_propagation(
    decoder: FNTCDecoder,
    g0_ref: np.ndarray,
    g1_ref: np.ndarray,
    g0_comp: np.ndarray,
    g1_comp: np.ndarray,
    *,
    mat: MaterialSet,
    lambda_weights: Optional[torch.Tensor] = None,
    postprocess_mode: PostprocessMode = "clamp_01",
    sample_stride: int = 1,
    device: str = "cpu",
    chunk_size: int = 16384,
) -> Dict[str, Any]:
    """Compare real ASTC latent error `eps` against exact `Delta T`, Taylor `J eps`, and `T_gt` cross terms."""
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    dec = decoder.to(dev).eval()
    h, w, c_out = mat.height, mat.width, mat.num_channels
    normal_slice = _get_normal_slice(mat)
    lw = (
        lambda_weights.to(dev, dtype=torch.float32)
        if lambda_weights is not None
        else torch.ones(c_out, device=dev, dtype=torch.float32)
    )

    uv = make_texel_center_uvs(h, w, device=dev)
    gt = torch.from_numpy(mat.tensor.astype(np.float32)).to(dev).reshape(h * w, c_out)
    if sample_stride > 1:
        uv = uv.reshape(h, w, 2)[::sample_stride, ::sample_stride].reshape(-1, 2)
        gt = gt.reshape(h, w, c_out)[::sample_stride, ::sample_stride].reshape(-1, c_out)

    z_ref = sample_latent_from_grids(g0_ref, g1_ref, uv)
    z_cmp = sample_latent_from_grids(g0_comp, g1_comp, uv)
    eps = z_cmp - z_ref  # [N, 8]
    n_pts = z_ref.shape[0]

    eps_np = eps.cpu().numpy().astype(np.float64)
    eps_cov = np.cov(eps_np, rowvar=False)
    eps_corr = np.corrcoef(eps_np, rowvar=False)
    eps_ch_mse = np.mean(eps_np ** 2, axis=0)

    # Evaluate true vs 1st-order Taylor across chunks
    sq_true_diff: List[torch.Tensor] = []
    sq_lin_pred: List[torch.Tensor] = []
    sq_quad_form: List[torch.Tensor] = []
    sq_nonlin_res: List[torch.Tensor] = []
    tot_ref_err: List[torch.Tensor] = []
    tot_cmp_err: List[torch.Tensor] = []
    cross_term_list: List[torch.Tensor] = []
    cos_sim_list: List[torch.Tensor] = []
    per_ch_true_mse = torch.zeros(c_out, dtype=torch.float64, device=dev)
    per_ch_lin_mse = torch.zeros(c_out, dtype=torch.float64, device=dev)

    for s in range(0, n_pts, chunk_size):
        zr = z_ref[s : s + chunk_size]
        zc = z_cmp[s : s + chunk_size]
        ep = eps[s : s + chunk_size]
        tg = gt[s : s + chunk_size]

        yr = forward_with_postprocess(dec, zr, postprocess_mode=postprocess_mode, normal_slice=normal_slice)
        yc = forward_with_postprocess(dec, zc, postprocess_mode=postprocess_mode, normal_slice=normal_slice)
        dT = yc - yr  # [B, C]
        Jc = compute_decoder_jacobian(dec, zr, postprocess_mode=postprocess_mode, normal_slice=normal_slice)
        dT_lin = torch.bmm(Jc, ep.unsqueeze(-1)).squeeze(-1)  # [B, C]
        nonlin = dT - dT_lin

        w_scale = lw.view(1, -1) / float(torch.sum(lw))
        sq_true_diff.append(torch.sum(w_scale * (dT ** 2), dim=1).cpu())
        sq_lin_pred.append(torch.sum(w_scale * (dT_lin ** 2), dim=1).cpu())
        sq_nonlin_res.append(torch.sum(w_scale * (nonlin ** 2), dim=1).cpu())

        # Weighted quadratic eps^T M eps / sum(lw)
        M_c = compute_metric_tensor(Jc, lw / float(torch.sum(lw)))
        q_val = torch.einsum("bi,bij,bj->b", ep, M_c, ep)
        sq_quad_form.append(q_val.cpu())

        # Total GT reconstruction decomposition: ||yc - tg||^2 = ||yr - tg||^2 + 2(yr - tg)^T dT + ||dT||^2
        r0 = yr - tg
        rc = yc - tg
        tot_ref_err.append(torch.sum(w_scale * (r0 ** 2), dim=1).cpu())
        tot_cmp_err.append(torch.sum(w_scale * (rc ** 2), dim=1).cpu())
        cross_term_list.append((2.0 * torch.sum(w_scale * r0 * dT, dim=1)).cpu())

        num = torch.sum(dT * dT_lin, dim=1)
        den = (torch.linalg.norm(dT, dim=1) * torch.linalg.norm(dT_lin, dim=1)).clamp_min(1e-12)
        cos_sim_list.append((num / den).cpu())

        per_ch_true_mse += torch.sum(dT * dT, dim=0, dtype=torch.float64)
        per_ch_lin_mse += torch.sum(dT_lin * dT_lin, dim=0, dtype=torch.float64)

    dT_mse_arr = torch.cat(sq_true_diff).numpy()
    lin_mse_arr = torch.cat(sq_lin_pred).numpy()
    quad_arr = torch.cat(sq_quad_form).numpy()
    nonlin_arr = torch.cat(sq_nonlin_res).numpy()
    ref_err_arr = torch.cat(tot_ref_err).numpy()
    cmp_err_arr = torch.cat(tot_cmp_err).numpy()
    cross_arr = torch.cat(cross_term_list).numpy()
    cos_arr = torch.cat(cos_sim_list).numpy()
    eps_sq_arr = np.mean(eps_np ** 2, axis=1)

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        if np.std(a) <= 1e-15 or np.std(b) <= 1e-15:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    mean_true_dT_mse = float(np.mean(dT_mse_arr))
    mean_lin_mse = float(np.mean(lin_mse_arr))
    mean_nonlin_mse = float(np.mean(nonlin_arr))

    return {
        "postprocess_mode": postprocess_mode,
        "num_samples": int(n_pts),
        "latent_eps_mse_mean": float(np.mean(eps_sq_arr)),
        "latent_eps_per_channel_mse": eps_ch_mse.tolist(),
        "latent_eps_cov_8x8": eps_cov.tolist(),
        "latent_eps_corr_8x8": np.nan_to_num(eps_corr, nan=0.0).tolist(),
        "true_deltaT_mse": mean_true_dT_mse,
        "taylor_1st_order_mse": mean_lin_mse,
        "quadratic_form_mean": float(np.mean(quad_arr)),
        "nonlinear_residual_mse": mean_nonlin_mse,
        "nonlinear_to_true_ratio": float(mean_nonlin_mse / max(mean_true_dT_mse, 1e-15)),
        "taylor_rel_error": float(abs(mean_lin_mse - mean_true_dT_mse) / max(mean_true_dT_mse, 1e-15)),
        "mean_deltaT_vs_taylor_cosine": float(np.mean(cos_arr)),
        "per_pixel_corr_latent_mse_vs_true_dT_mse": _safe_corr(eps_sq_arr, dT_mse_arr),
        "per_pixel_corr_taylor_vs_true_dT_mse": _safe_corr(lin_mse_arr, dT_mse_arr),
        "gt_error_decomposition": {
            "ref_gt_mse": float(np.mean(ref_err_arr)),
            "comp_gt_mse": float(np.mean(cmp_err_arr)),
            "delta_gt_mse": float(np.mean(cmp_err_arr) - np.mean(ref_err_arr)),
            "true_deltaT_mse": mean_true_dT_mse,
            "cross_term_2_r0_dT": float(np.mean(cross_arr)),
        },
        "per_channel_true_dT_mse": (per_ch_true_mse / float(n_pts)).cpu().numpy().tolist(),
        "per_channel_taylor_mse": (per_ch_lin_mse / float(n_pts)).cpu().numpy().tolist(),
    }


@torch.no_grad()
def controlled_perturbation_experiment(
    decoder: FNTCDecoder,
    g0_ref: np.ndarray,
    g1_ref: np.ndarray,
    g0_comp: np.ndarray,
    g1_comp: np.ndarray,
    *,
    mat: MaterialSet,
    postprocess_mode: PostprocessMode = "clamp_01",
    sample_stride: int = 2,
    seed: int = 42,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Compare real ASTC perturbation vs matched-energy isotropic & covariance-matched noise."""
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    dec = decoder.to(dev).eval()
    h, w, c_out = mat.height, mat.width, mat.num_channels
    normal_slice = _get_normal_slice(mat)

    uv = make_texel_center_uvs(h, w, device=dev)
    gt = torch.from_numpy(mat.tensor.astype(np.float32)).to(dev).reshape(h * w, c_out)
    if sample_stride > 1:
        uv = uv.reshape(h, w, 2)[::sample_stride, ::sample_stride].reshape(-1, 2)
        gt = gt.reshape(h, w, c_out)[::sample_stride, ::sample_stride].reshape(-1, c_out)

    z_ref = sample_latent_from_grids(g0_ref, g1_ref, uv)
    z_cmp = sample_latent_from_grids(g0_comp, g1_comp, uv)
    eps_astc = z_cmp - z_ref
    n_pts = z_ref.shape[0]
    target_var_total = float(torch.mean(eps_astc ** 2).item())

    rng = np.random.default_rng(seed)
    # 1. Isotropic Gaussian with identical mean squared norm per latent channel
    iso_np = rng.normal(0.0, math.sqrt(max(target_var_total, 1e-18)), size=(n_pts, 8)).astype(np.float32)
    # Match exact total energy
    iso_scale = math.sqrt(target_var_total / max(float(np.mean(iso_np ** 2)), 1e-18))
    eps_iso = torch.from_numpy(iso_np * iso_scale).to(dev)

    # 2. Per-channel diagonal variance matched Gaussian
    ch_std = torch.sqrt(torch.mean(eps_astc ** 2, dim=0).clamp_min(1e-18)).cpu().numpy()
    diag_np = (rng.normal(0.0, 1.0, size=(n_pts, 8)) * ch_std[None, :]).astype(np.float32)
    diag_scale = math.sqrt(target_var_total / max(float(np.mean(diag_np ** 2)), 1e-18))
    eps_diag = torch.from_numpy(diag_np * diag_scale).to(dev)

    # 3. Full 8x8 covariance matched Gaussian (Cholesky)
    eps_np = eps_astc.cpu().numpy().astype(np.float64)
    cov8 = np.cov(eps_np, rowvar=False) + 1e-12 * np.eye(8)
    L = np.linalg.cholesky(cov8)
    cov_np = (rng.normal(0.0, 1.0, size=(n_pts, 8)) @ L.T).astype(np.float32)
    cov_scale = math.sqrt(target_var_total / max(float(np.mean(cov_np ** 2)), 1e-18))
    eps_cov = torch.from_numpy(cov_np * cov_scale).to(dev)

    # 4. Channel-swapped ASTC error (permuted across the 8 latent dims, preserving exact marginal error magnitude)
    perm = rng.permutation(8)
    eps_perm = eps_astc[:, torch.from_numpy(perm).to(dev)]

    y_ref = forward_with_postprocess(dec, z_ref, postprocess_mode=postprocess_mode, normal_slice=normal_slice)
    ref_gt_mse = float(torch.mean((y_ref - gt) ** 2).item())

    out: Dict[str, Any] = {
        "activation": dec.activation,
        "target_latent_mse": target_var_total,
        "ref_gt_mse": ref_gt_mse,
        "ref_gt_psnr": float(10.0 * math.log10(1.0 / max(ref_gt_mse, 1e-12))),
        "conditions": {},
    }
    for name, ep in (
        ("real_astc", eps_astc),
        ("matched_iso_gauss", eps_iso),
        ("matched_diag_gauss", eps_diag),
        ("matched_cov_gauss", eps_cov),
        ("permuted_channel_astc", eps_perm),
    ):
        y_p = forward_with_postprocess(dec, z_ref + ep, postprocess_mode=postprocess_mode, normal_slice=normal_slice)
        dT_mse = float(torch.mean((y_p - y_ref) ** 2).item())
        gt_mse = float(torch.mean((y_p - gt) ** 2).item())
        out["conditions"][name] = {
            "latent_mse": float(torch.mean(ep ** 2).item()),
            "deltaT_mse": dT_mse,
            "gt_mse": gt_mse,
            "gt_psnr": float(10.0 * math.log10(1.0 / max(gt_mse, 1e-12))),
            "psnr_drop_vs_ref": float(10.0 * math.log10(1.0 / max(ref_gt_mse, 1e-12)) - 10.0 * math.log10(1.0 / max(gt_mse, 1e-12))),
        }
    return out
