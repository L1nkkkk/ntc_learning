"""EXP-009 Task 0 Evaluation Protocol (Section 5).

Implements:
  - 131,072 uniform random UVs (same batch for all architectures / all LODs)
  - Integer LOD 0..5 + continuous LOD list
  - E_delta scale response error per PBR property
  - Error decomposition: endpoint MSE = common MSE + 0.25 * scale-diff MSE
  - Continuous LOD sweep (t = 0,0.125,...,1), dense sweep, worst LOD,
    intra/cross group stats, boundary jumps, random continuous LODs and tail check.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .exp008_infra import sample_physical_gt_trilinear, srgb_to_linear_torch
from .exp009_infra import EXP009Config, make_random_uv, protocol_uv_seed


def get_property_slices(mat) -> Dict[str, Tuple[int, int]]:
    out: Dict[str, Tuple[int, int]] = {}
    for m in mat.maps:
        key = "metalness" if m.name in ("metalness", "metallic") else m.name
        out[key] = (int(m.start_ch), int(m.end_ch))
    return out


def _psnr(mse: float) -> float:
    return float(10.0 * math.log10(1.0 / max(float(mse), 1e-12)))


@torch.no_grad()
def predict_lod(model: torch.nn.Module, uv: torch.Tensor, lod: float, mat, chunk_size: int = 32768) -> torch.Tensor:
    chunks = []
    n = uv.shape[0]
    for i in range(0, n, chunk_size):
        out = model.forward_lod(uv[i:i + chunk_size], float(lod), mat, apply_clamp=True, normalize_normal=True)
        chunks.append(out)
    return torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]


@torch.no_grad()
def sample_gt_lod(gt_phys_chain: Sequence[torch.Tensor], uv: torch.Tensor, lod: float, mat, chunk_size: int = 32768) -> torch.Tensor:
    chunks = []
    n = uv.shape[0]
    for i in range(0, n, chunk_size):
        chunks.append(sample_physical_gt_trilinear(gt_phys_chain, uv[i:i + chunk_size], float(lod), mat))
    return torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]


def metrics_from_preds(pred: torch.Tensor, gt: torch.Tensor, mat, prop_slices: Dict[str, Tuple[int, int]]) -> Dict[str, float]:
    pred_c = torch.clamp(pred, 0.0, 1.0)
    gt_c = gt
    mse_all = float(torch.mean((pred_c - gt_c) ** 2).item())
    out: Dict[str, float] = {
        "psnr_channel": _psnr(mse_all),
        "mse_channel": mse_all,
    }
    for name, (s, e) in prop_slices.items():
        mse_p = float(torch.mean((pred_c[:, s:e] - gt_c[:, s:e]) ** 2).item())
        out[f"{name}_psnr"] = _psnr(mse_p)
        out[f"{name}_mse"] = mse_p
        if name == "albedo":
            p_lin = srgb_to_linear_torch(pred_c[:, s:e])
            g_lin = srgb_to_linear_torch(torch.clamp(gt_c[:, s:e], 0.0, 1.0))
            mse_lin = float(torch.mean((p_lin - g_lin) ** 2).item())
            out["albedo_linear_psnr"] = _psnr(mse_lin)
            out["albedo_linear_mse"] = mse_lin
        if name == "normal":
            n_p = pred[:, s:e] * 2.0 - 1.0
            n_g = gt_c[:, s:e] * 2.0 - 1.0
            n_p = n_p / torch.clamp(torch.linalg.norm(n_p, dim=-1, keepdim=True), min=1e-6)
            n_g = n_g / torch.clamp(torch.linalg.norm(n_g, dim=-1, keepdim=True), min=1e-6)
            cos = torch.clamp(torch.sum(n_p * n_g, dim=-1), -1.0, 1.0)
            ang = torch.rad2deg(torch.acos(cos))
            out["normal_ang_mean"] = float(ang.mean().item())
            out["normal_ang_p95"] = float(torch.quantile(ang, 0.95).item())
    return out


def compute_e_delta_from_preds(
    pred_l: torch.Tensor,
    pred_l1: torch.Tensor,
    gt_l: torch.Tensor,
    gt_l1: torch.Tensor,
    prop_slices: Dict[str, Tuple[int, int]],
) -> Dict[str, float]:
    d_gt = gt_l - gt_l1
    d_pr = pred_l - pred_l1
    diff = d_pr - d_gt
    out: Dict[str, float] = {}
    groups: List[Tuple[str, Optional[Tuple[int, int]]]] = [("all", None)] + list(prop_slices.items())
    for name, sl in groups:
        if sl is None:
            dg = d_gt
            df = diff
        else:
            s, e = sl
            dg = d_gt[:, s:e]
            df = diff[:, s:e]
        num = float(torch.sum(df ** 2).item())
        den = float(torch.sum(dg ** 2).item())
        n_el = float(df.numel())
        rmse = math.sqrt(num / max(n_el, 1.0))
        out[f"num_{name}"] = num
        out[f"den_{name}"] = den
        out[f"edelta_{name}_rmse"] = float(rmse)
        if den < 1e-10:
            out[f"edelta_{name}"] = float("nan")
            out[f"edelta_{name}_unstable"] = 1.0
        else:
            out[f"edelta_{name}"] = float(num / den)
            out[f"edelta_{name}_unstable"] = 0.0
    return out


def compute_error_decomposition(
    pred_l: torch.Tensor,
    pred_l1: torch.Tensor,
    gt_l: torch.Tensor,
    gt_l1: torch.Tensor,
) -> Dict[str, float]:
    ep = 0.5 * (float(torch.mean((pred_l - gt_l) ** 2).item()) + float(torch.mean((pred_l1 - gt_l1) ** 2).item()))
    common = float(torch.mean(((0.5 * (pred_l + pred_l1)) - (0.5 * (gt_l + gt_l1))) ** 2).item())
    scale_m = float(torch.mean(((pred_l - pred_l1) - (gt_l - gt_l1)) ** 2).item())
    return {
        "endpoint_mse": ep,
        "common_mse": common,
        "scale_diff_mse": scale_m,
        "identity_residual": float(abs(ep - (common + 0.25 * scale_m))),
    }


def evaluate_protocol(
    model: torch.nn.Module,
    mat,
    gt_phys_chain: Sequence[torch.Tensor],
    cfg: EXP009Config,
    *,
    uv: Optional[torch.Tensor] = None,
    chunk_size: int = 32768,
    include_sweep: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run the full EXP-009 Task 0 protocol and return (summary_row, details)."""
    model.eval()
    dev = next(model.parameters()).device
    ep = cfg.eval_protocol
    max_mip = len(gt_phys_chain) - 1
    n_uv = int(ep.get("random_uv_count", 131072))
    base_seed = int(ep.get("random_uv_seed", 20260915))
    uv_seed = protocol_uv_seed(mat.name, base_seed, "test")
    if uv is None:
        uv = make_random_uv(n_uv, uv_seed, dev)
    prop_slices = get_property_slices(mat)
    int_lods = list(range(0, min(5, max_mip) + 1))
    cont_lods = [float(x) for x in ep.get("continuous_lods", [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]) if float(x) <= max_mip + 1e-6]
    pairs = [(int(a), int(b)) for a, b in ep.get("e_delta_pairs", [[0, 1], [2, 3], [4, 5]]) if int(b) <= max_mip]
    pair_lods = sorted(set(l for p in pairs for l in p))

    metrics_cache: Dict[float, Dict[str, float]] = {}
    pred_cache: Dict[int, torch.Tensor] = {}
    gt_cache: Dict[int, torch.Tensor] = {}
    for lv in pair_lods:
        pred = predict_lod(model, uv, float(lv), mat, chunk_size=chunk_size)
        gt = sample_gt_lod(gt_phys_chain, uv, float(lv), mat, chunk_size=chunk_size)
        pred_cache[lv] = pred
        gt_cache[lv] = gt
        metrics_cache[float(lv)] = metrics_from_preds(pred, gt, mat, prop_slices)

    def get_metrics(lod: float) -> Dict[str, float]:
        key = round(float(lod), 6)
        if key in metrics_cache:
            return metrics_cache[key]
        pred = predict_lod(model, uv, float(lod), mat, chunk_size=chunk_size)
        gt = sample_gt_lod(gt_phys_chain, uv, float(lod), mat, chunk_size=chunk_size)
        m = metrics_from_preds(pred, gt, mat, prop_slices)
        metrics_cache[key] = m
        return m

    summary: Dict[str, Any] = {
        "eval_uv_count": int(uv.shape[0]),
        "eval_uv_seed": int(uv_seed),
        "max_mip": int(max_mip),
    }
    for lv in int_lods:
        m = get_metrics(float(lv))
        summary[f"int_lod{lv}_psnr"] = float(m["psnr_channel"])
    m0 = get_metrics(0.0)
    summary["lod0_psnr"] = float(m0["psnr_channel"])
    for key in ("albedo_psnr", "albedo_linear_psnr", "normal_psnr", "normal_ang_mean", "normal_ang_p95", "roughness_psnr", "ao_psnr", "height_psnr", "metalness_psnr"):
        summary[f"lod0_{key}"] = float(m0.get(key, float("nan")))
    summary["mean_int_psnr"] = float(np.mean([get_metrics(float(lv))["psnr_channel"] for lv in int_lods]))
    for key in ("albedo_psnr", "albedo_linear_psnr", "normal_ang_mean", "roughness_psnr", "ao_psnr", "height_psnr", "metalness_psnr"):
        vals = [get_metrics(float(lv)).get(key, float("nan")) for lv in int_lods]
        vals = [v for v in vals if np.isfinite(v)]
        summary[f"mean_int_{key}"] = float(np.mean(vals)) if vals else float("nan")
    cont_vals = []
    for lf in cont_lods:
        m = get_metrics(lf)
        tag = str(lf).replace(".", "_")
        summary[f"cont_lod{tag}_psnr"] = float(m["psnr_channel"])
        cont_vals.append(float(m["psnr_channel"]))
    summary["mean_cont_psnr"] = float(np.mean(cont_vals)) if cont_vals else float("nan")

    # E_delta and error decomposition per adjacent pair
    agg_num: Dict[str, float] = {}
    agg_den: Dict[str, float] = {}
    keys_all = ["all"] + list(prop_slices.keys())
    for k in keys_all:
        agg_num[k] = 0.0
        agg_den[k] = 0.0
    for pi, (l0, l1) in enumerate(pairs):
        ed = compute_e_delta_from_preds(pred_cache[l0], pred_cache[l1], gt_cache[l0], gt_cache[l1], prop_slices)
        summary[f"edelta_pair{pi}_all"] = float(ed["edelta_all"])
        for k in keys_all:
            summary[f"edelta_pair{pi}_{k}"] = float(ed[f"edelta_{k}"])
            summary[f"edelta_pair{pi}_{k}_rmse"] = float(ed[f"edelta_{k}_rmse"])
            summary[f"edelta_pair{pi}_{k}_unstable"] = float(ed[f"edelta_{k}_unstable"])
            agg_num[k] += float(ed[f"num_{k}"])
            agg_den[k] += float(ed[f"den_{k}"])
        dec = compute_error_decomposition(pred_cache[l0], pred_cache[l1], gt_cache[l0], gt_cache[l1])
        for dk, dv in dec.items():
            summary[f"decomp_pair{pi}_{dk}"] = float(dv)
    for k in keys_all:
        den = agg_den[k]
        summary[f"edelta_overall_{k}"] = float(agg_num[k] / den) if den >= 1e-10 else float("nan")
        summary[f"edelta_overall_{k}_rmse"] = float(math.sqrt(agg_num[k] / max(1.0, float(uv.shape[0] * len(pairs))))) if den >= 1e-10 else float("nan")
        summary[f"edelta_overall_{k}_unstable"] = float(den < 1e-10)

    details: Dict[str, Any] = {"metrics_cache": metrics_cache}
    if include_sweep:
        max_sweep = min(float(ep.get("sweep_max_lod", 5.0)), float(max_mip))
        t_values = [float(t) for t in ep.get("sweep_t_values", [0.0, 0.125, 0.25, 0.5, 0.75, 0.875, 1.0])]
        sweep_lods: List[float] = []
        n_int = int(math.floor(max_sweep))
        for i in range(n_int):
            for tv in t_values:
                lod = float(i) + tv
                if lod <= max_sweep + 1e-9:
                    sweep_lods.append(lod)
        if not sweep_lods or sweep_lods[-1] < max_sweep - 1e-6:
            sweep_lods.append(max_sweep)
        sweep_lods = sorted(set(round(x, 6) for x in sweep_lods))
        sweep_rows = []
        for lod in sweep_lods:
            m = get_metrics(lod)
            kind = "integer" if abs(lod - round(lod)) < 1e-6 else ("intra" if int(math.floor(lod)) % 2 == 0 else "cross")
            sweep_rows.append({"lod": float(lod), "psnr": float(m["psnr_channel"]), "kind": kind})
        details["sweep_rows"] = sweep_rows
        intra_vals = [r["psnr"] for r in sweep_rows if r["kind"] == "intra"]
        cross_vals = [r["psnr"] for r in sweep_rows if r["kind"] == "cross"]
        summary["sweep_intra_psnr"] = float(np.mean(intra_vals)) if intra_vals else float("nan")
        summary["sweep_cross_psnr"] = float(np.mean(cross_vals)) if cross_vals else float("nan")
        summary["sweep_mean_psnr"] = float(np.mean([r["psnr"] for r in sweep_rows]))
        worst_idx = int(np.argmin([r["psnr"] for r in sweep_rows]))
        summary["worst_lod"] = float(sweep_rows[worst_idx]["lod"])
        summary["worst_lod_psnr"] = float(sweep_rows[worst_idx]["psnr"])

        dense_points = int(ep.get("dense_sweep_points", 61))
        dense_lods = [float(x) for x in np.linspace(0.0, max_sweep, dense_points)]
        dense_rows = []
        for lod in dense_lods:
            m = get_metrics(lod)
            dense_rows.append({"lod": float(lod), "psnr": float(m["psnr_channel"])})
        details["dense_rows"] = dense_rows
        dense_psnr = np.array([r["psnr"] for r in dense_rows], dtype=np.float64)
        step = float(dense_lods[1] - dense_lods[0]) if len(dense_lods) > 1 else 1.0
        if len(dense_psnr) > 1:
            diffs = np.abs(np.diff(dense_psnr))
            summary["max_abs_d1_psnr"] = float(diffs.max())
            summary["max_abs_slope_per_lod"] = float(diffs.max() / max(step, 1e-9))
            summary["mean_abs_d2_psnr"] = float(np.max(np.abs(np.diff(dense_psnr, n=2)))) if len(dense_psnr) > 2 else float("nan")
        else:
            summary["max_abs_d1_psnr"] = 0.0
            summary["max_abs_slope_per_lod"] = 0.0
            summary["mean_abs_d2_psnr"] = 0.0
        # Group boundary jumps at odd integer l = 1,3,5...
        boundary_deltas = []
        delta_lod = 0.02
        for lv in range(1, int(math.floor(max_sweep)) + 1, 2):
            if lv - delta_lod >= 0.0 and lv + delta_lod <= max_sweep:
                m_lo = get_metrics(lv - delta_lod)
                m_hi = get_metrics(lv + delta_lod)
                boundary_deltas.append(abs(m_hi["psnr_channel"] - m_lo["psnr_channel"]))
        summary["boundary_jump_mean"] = float(np.mean(boundary_deltas)) if boundary_deltas else 0.0
        summary["boundary_jump_max"] = float(np.max(boundary_deltas)) if boundary_deltas else 0.0
        int_psnr = [get_metrics(float(lv))["psnr_channel"] for lv in int_lods]
        summary["int_to_int_max_jump"] = float(np.max(np.abs(np.diff(int_psnr)))) if len(int_psnr) > 1 else 0.0
        # Random continuous LODs
        n_rc = int(ep.get("random_cont_count", 8))
        rng = np.random.default_rng(protocol_uv_seed(mat.name, base_seed, "random_cont"))
        rc_lods = [float(x) for x in rng.uniform(0.0, max_sweep, size=n_rc)]
        rc_psnrs = [float(get_metrics(x)["psnr_channel"]) for x in rc_lods]
        summary["random_cont_psnr_mean"] = float(np.mean(rc_psnrs)) if rc_psnrs else float("nan")
        summary["random_cont_psnr_worst"] = float(np.min(rc_psnrs)) if rc_psnrs else float("nan")
        details["random_cont"] = [{"lod": float(l), "psnr": float(p)} for l, p in zip(rc_lods, rc_psnrs)]

    if max_mip > 5:
        mt = get_metrics(float(max_mip))
        summary["tail_mip_lod"] = float(max_mip)
        summary["tail_mip_psnr"] = float(mt["psnr_channel"])
    else:
        summary["tail_mip_lod"] = float(max_mip)
        summary["tail_mip_psnr"] = float(get_metrics(float(max_mip))["psnr_channel"])
    return summary, details
