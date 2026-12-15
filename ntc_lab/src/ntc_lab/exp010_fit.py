"""Fit the EXP-010 frozen control and score all variants on held-out UVs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize
from torch.nn import functional as F

from .exp008_infra import apply_decoder_postprocess as post
from .exp009_eval import get_property_slices, metrics_from_preds, predict_lod, sample_gt_lod
from .exp009_infra import make_random_uv, protocol_uv_seed
from .exp010_model import CenteredSCA8


@dataclass
class Samples:
    seed: int
    uv: torch.Tensor
    integer: torch.Tensor
    half: torch.Tensor

    @classmethod
    def make(cls, mat, physical, *, tag, seed, count, half_count=None):
        """Pairs share UVs. The pilot scored the half LODs on a prefix of the test set."""
        n = count if half_count is None else half_count
        if not 0 < n <= count or len(physical) < 6:
            raise ValueError("Need at least six LODs and 0 < half_count <= count")
        key = protocol_uv_seed(mat.name, seed, tag)
        uv = make_random_uv(count, key, physical[0].device)
        integer = torch.stack([sample_gt_lod(physical, uv, j, mat) for j in range(6)])
        half = torch.stack([sample_gt_lod(physical, uv[:n], j + 0.5, mat) for j in range(5)])
        return cls(key, uv, integer, half)


def fit_frozen(model: CenteredSCA8, mat, samples: Samples, loss: str, maxiter: int) -> dict:
    """Only optimize u and, for the learned control, the eight shared center values."""
    if loss not in ("delta", "balanced") or samples.half.shape[1] != len(samples.uv):
        raise ValueError("Expected delta or balanced, and paired fit UVs for every LOD")
    model.eval()
    model.requires_grad_(False)
    model.refresh_center_(initialize=True)
    grids = model._effective_grids()
    # [3 groups, UV count, 8]. Reuse the exact hardware-coordinate sampler.
    x = torch.stack([
        torch.cat([model._sample_phys_mip(grids, g + i, samples.uv, i) for i in (0, 1)], -1)
        for g in (0, 2, 4)
    ]).double()
    w, b = model.W.double(), model.b.double()
    even_raw = F.linear(x, w, b)
    even = post(even_raw, mat)
    odd_gt = samples.integer[1::2].double()
    mid_gt = samples.half.double()
    change = samples.integer[::2].double() - odd_gt
    energy = change.square().sum()
    if loss == "delta" and energy.item() < 1e-10:
        raise ValueError("Undefined E_delta for a flat target")
    centers = torch.stack([model.center_at(g) for g in range(3)]).double().unsqueeze(1)
    start = np.zeros(8)
    bounds = [(0., 1.)] * 8
    if model.center_kind == "learned":
        start = np.r_[start, centers[0, 0].cpu().numpy()]
        spec = model.quant_spec
        bounds += [(spec.quant_min, spec.quant_max)] * 8

    def objective(v):
        p = torch.tensor(v, dtype=x.dtype, device=x.device, requires_grad=True)
        mu = p[8:] if model.center_kind == "learned" else centers
        odd_raw = F.linear(x - model.alpha * p[:8] * (x - mu), w, b)
        odd = post(odd_raw, mat)
        if loss == "delta":
            cost = (even - odd - change).square().sum() / energy
        else:
            # Average PSNR weights each of the 3 odd and 5 half LODs equally.
            # Interpolate raw endpoints BEFORE clamping and renormalizing normals.
            raw = torch.stack((even_raw, odd_raw), dim=1).flatten(0, 1)
            mid = post((raw[:-1] + raw[1:]) * 0.5, mat)
            mse = torch.cat([(odd - odd_gt).square().mean((1, 2)),
                             (mid - mid_gt).square().mean((1, 2))])
            cost = mse.clamp_min(1e-12).log().mean()
        grad, = torch.autograd.grad(cost, p)
        return cost.item(), grad.cpu().numpy()

    result = minimize(objective, start, method="L-BFGS-B", jac=True, bounds=bounds,
                      options=dict(maxiter=maxiter, ftol=1e-13, gtol=1e-8, maxls=45))
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise FloatingPointError(f"Invalid fit: {result.message}")
    model.sca_raw.copy_(model.sca_raw.new_tensor(result.x[:8]))
    if model.center_kind == "learned":
        model.sca_center[0].copy_(model.sca_raw.new_tensor(result.x[8:]))
    return dict(fit_ok=bool(result.success), fit_steps=int(result.nit),
                fit_cost=float(result.fun), fit_status=str(result.message))


@torch.no_grad()
def evaluate(model, mat, test: Samples) -> dict:
    """EXP-009 PSNR / E_delta, plus a DC/AC split of the pair residual."""
    model.eval()
    slices = get_property_slices(mat)
    psnr, angle, integer = [], [], []
    for j in range(11):
        whole = j % 2 == 0
        gt = (test.integer if whole else test.half)[j // 2]
        pred = predict_lod(model, test.uv[:len(gt)], j / 2, mat)
        metric = metrics_from_preds(pred, gt, mat, slices)
        psnr.append(metric["psnr_channel"])
        if whole:
            integer.append(pred)
        else:
            angle.append(metric["normal_ang_mean"])
    if not np.isfinite(psnr).all():
        raise FloatingPointError("Non-finite PSNR")
    pred = torch.stack(integer)
    delta = test.integer[::2] - test.integer[1::2]
    error = (pred[::2] - pred[1::2]) - delta

    def ratio(err, target):
        den = target.square().sum().item()
        return err.square().sum().item() / den if den >= 1e-10 else None

    row = {f"psnr_{i // 2}{'_5' if i % 2 else ''}": v for i, v in enumerate(psnr)}
    row.update(lod0_psnr=psnr[0], odd_psnr=float(np.mean(psnr[2::4])),
               half_psnr=float(np.mean(psnr[1::2])), intra_half_psnr=float(np.mean(psnr[1::4])),
               cross_half_psnr=float(np.mean(psnr[3::4])), half_normal_deg=float(np.mean(angle)),
               mean_int_psnr=float(np.mean(psnr[::2])), mean_cont_psnr=float(np.mean(psnr)),
               edelta=ratio(error, delta))
    # Project the error onto a constant per pair and material channel.
    dc = error.mean(dim=1, keepdim=True)
    row["edelta_dc"] = ratio(dc.expand_as(error), delta)
    row["edelta_ac"] = ratio(error - dc, delta)
    for i in range(3):
        row[f"edelta_{2*i}_{2*i+1}"] = ratio(error[i], delta[i])
    for name, (start, end) in slices.items():
        row[f"edelta_{name}"] = ratio(error[..., start:end], delta[..., start:end])
    return row
