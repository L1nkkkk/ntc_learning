"""Per-semantic PBR evaluation metrics & multi-channel losses (§7).

Explicitly guards against masking single-map failures inside one aggregate PSNR:
  - Albedo: MSE, PSNR, SSIM (both sRGB primary and Linear light)
  - Normal: Mean / Median / P95 angular error (deg), raw vector norm stats (mean/std/max dev,
            fraction with flipped n_z <= 0), plus RGB MSE / PSNR
  - Scalar maps (Roughness, Metallic, AO, Height, attr_*): MSE, MAE, PSNR, SSIM
  - Aggregates: channel_weighted_psnr (paper Eq. 1), macro_map_psnr, semantic_weighted_psnr
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .data.pbr import MaterialSet, srgb_to_linear
from .metrics import mse as mse_2d, psnr as psnr_2d, ssim as ssim_2d


def normal_metrics(
    target_enc: np.ndarray,
    pred_enc_raw: np.ndarray,
) -> Dict[str, float]:
    """Evaluate tangent-space NormalGL [H, W, 3] encoded in [0, 1]^3 as (n + 1)/2.

    `pred_enc_raw` is evaluated BEFORE clamping/renormalization for norm statistics,
    and AFTER clamping & unit renormalization for angular error (as done in a shader).
    """
    n_gt = target_enc.astype(np.float64) * 2.0 - 1.0
    n_gt_len = np.linalg.norm(n_gt, axis=-1, keepdims=True)
    n_gt = n_gt / np.maximum(n_gt_len, 1e-8)

    n_raw = pred_enc_raw.astype(np.float64) * 2.0 - 1.0
    raw_norms = np.linalg.norm(n_raw, axis=-1)
    nz_neg_frac = float(np.mean(n_raw[..., 2] <= 0.0))

    n_unit = n_raw / np.maximum(raw_norms[..., None], 1e-8)
    dots = np.clip(np.sum(n_gt * n_unit, axis=-1), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dots))

    # RGB MSE/PSNR on [0, 1]-clamped prediction
    pred_clamped = np.clip(pred_enc_raw, 0.0, 1.0)
    rgb_mse = float(np.mean((target_enc.astype(np.float64) - pred_clamped.astype(np.float64)) ** 2))
    rgb_psnr = float("inf") if rgb_mse <= 0.0 else float(10.0 * math.log10(1.0 / rgb_mse))

    return {
        "mse": rgb_mse,
        "psnr": rgb_psnr,
        "mae": float(np.mean(np.abs(target_enc.astype(np.float64) - pred_clamped.astype(np.float64)))),
        "ang_mean_deg": float(np.mean(angles_deg)),
        "ang_median_deg": float(np.median(angles_deg)),
        "ang_p95_deg": float(np.percentile(angles_deg, 95)),
        "norm_mean": float(np.mean(raw_norms)),
        "norm_std": float(np.std(raw_norms)),
        "norm_min": float(np.min(raw_norms)),
        "norm_max": float(np.max(raw_norms)),
        "norm_max_dev": float(np.max(np.abs(raw_norms - 1.0))),
        "nz_neg_frac": nz_neg_frac,
    }


def evaluate_pbr_reconstruction(
    mat: MaterialSet,
    pred_raw: np.ndarray,
    compute_ssim: bool = True,
) -> Dict[str, Any]:
    """Evaluate [H, W, C] reconstruction against ground truth `mat.tensor`.

    `pred_raw` should be un-clamped network output (or decoded codec output) in [H, W, C].
    Non-normal channels are clamped to [0, 1] when measuring MSE/PSNR/SSIM; normal channels
    also inspect raw predicted vector norm before unit normalization.
    """
    target = mat.tensor.astype(np.float64)
    pred_raw64 = pred_raw.astype(np.float64)
    pred_clamped = np.clip(pred_raw64, 0.0, 1.0)

    per_map: Dict[str, Dict[str, float]] = {}
    per_channel: List[Dict[str, float]] = []

    for ch in range(mat.num_channels):
        gt_c = target[..., ch]
        pr_c = pred_clamped[..., ch]
        m = mse_2d(gt_c, pr_c)
        p = psnr_2d(gt_c, pr_c)
        mae_c = float(np.mean(np.abs(gt_c - pr_c)))
        per_channel.append(
            {
                "index": ch,
                "name": mat.channel_names[ch],
                "mse": m,
                "mae": mae_c,
                "psnr": p,
            }
        )

    map_psnrs: List[float] = []
    scalar_mses: List[float] = []

    for mspec in mat.maps:
        gt_m = target[..., mspec.start_ch : mspec.end_ch]
        pr_m_raw = pred_raw64[..., mspec.start_ch : mspec.end_ch]
        pr_m = pred_clamped[..., mspec.start_ch : mspec.end_ch]

        if mspec.name == "normal":
            nm = normal_metrics(gt_m, pr_m_raw)
            per_map["normal"] = nm
            map_psnrs.append(nm["psnr"])
        elif mspec.name == "albedo" and mspec.num_ch == 3:
            m_srgb = float(np.mean((gt_m - pr_m) ** 2))
            p_srgb = float("inf") if m_srgb <= 0.0 else float(10.0 * math.log10(1.0 / m_srgb))
            mae_srgb = float(np.mean(np.abs(gt_m - pr_m)))
            ssim_val = (
                float(np.mean([ssim_2d(gt_m[..., k], pr_m[..., k]) for k in range(3)]))
                if compute_ssim
                else float("nan")
            )
            gt_lin = srgb_to_linear(gt_m)
            pr_lin = srgb_to_linear(pr_m)
            m_lin = float(np.mean((gt_lin - pr_lin) ** 2))
            p_lin = float("inf") if m_lin <= 0.0 else float(10.0 * math.log10(1.0 / m_lin))
            per_map["albedo"] = {
                "mse": m_srgb,
                "mae": mae_srgb,
                "psnr": p_srgb,
                "ssim": ssim_val,
                "mse_linear": m_lin,
                "psnr_linear": p_lin,
            }
            map_psnrs.append(p_srgb)
        else:
            m_s = float(np.mean((gt_m - pr_m) ** 2))
            p_s = float("inf") if m_s <= 0.0 else float(10.0 * math.log10(1.0 / m_s))
            mae_s = float(np.mean(np.abs(gt_m - pr_m)))
            ssim_s = (
                float(np.mean([ssim_2d(gt_m[..., k], pr_m[..., k]) for k in range(mspec.num_ch)]))
                if compute_ssim
                else float("nan")
            )
            per_map[mspec.name] = {"mse": m_s, "mae": mae_s, "psnr": p_s, "ssim": ssim_s}
            map_psnrs.append(p_s)
            scalar_mses.append(m_s)

    # Channel-weighted (uniform MSE over all C channels, NTC paper Eq. 1)
    total_mse = float(np.mean((target - pred_clamped) ** 2))
    channel_weighted_psnr = float("inf") if total_mse <= 0.0 else float(10.0 * math.log10(1.0 / total_mse))

    # Macro average over maps (each semantic map weighted equally)
    macro_map_psnr = float(np.mean(map_psnrs)) if map_psnrs else float("nan")

    # Explicit semantic-weighted MSE: 0.35 Albedo + 0.35 Normal (or split if no normal) + 0.30 Scalars
    albedo_mse = per_map["albedo"]["mse"] if "albedo" in per_map else 0.0
    mean_scalar_mse = float(np.mean(scalar_mses)) if scalar_mses else 0.0
    if "normal" in per_map:
        sem_mse = 0.35 * albedo_mse + 0.35 * per_map["normal"]["mse"] + 0.30 * mean_scalar_mse
    else:
        sem_mse = 0.50 * albedo_mse + 0.50 * mean_scalar_mse
    semantic_weighted_psnr = float("inf") if sem_mse <= 0.0 else float(10.0 * math.log10(1.0 / sem_mse))

    return {
        "overall": {
            "total_mse": total_mse,
            "channel_weighted_psnr": channel_weighted_psnr,
            "macro_map_psnr": macro_map_psnr,
            "semantic_weighted_mse": float(sem_mse),
            "semantic_weighted_psnr": semantic_weighted_psnr,
        },
        "per_map": per_map,
        "per_channel": per_channel,
    }


def compute_map_loss_weights(
    mat: MaterialSet,
    scheme: str = "uniform_channel",
) -> torch.Tensor:
    """Return [C] per-channel weights for weighted L2 loss."""
    c = mat.num_channels
    if scheme == "uniform_channel":
        return torch.ones(c, dtype=torch.float32)
    if scheme == "equal_map":
        # Each texture map contributes 1/M total loss weight (1-ch map gets 3x per-channel weight vs 3-ch map)
        w = torch.zeros(c, dtype=torch.float32)
        m_count = len(mat.maps)
        for m in mat.maps:
            w[m.start_ch : m.end_ch] = (float(c) / float(m_count)) / float(m.num_ch)
        return w
    raise ValueError(f"Unknown loss weight scheme {scheme!r}")
