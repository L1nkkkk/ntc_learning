"""EXP-009 Task 1: Cross-Scale Residual Dimensionality Analysis (PCA/SVD)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .data.pbr import load_pbr_material
from .exp008_infra import build_physical_gt_mip_chain_phys
from .exp009_infra import EXP009Config, exp009_reports_dir, make_random_uv, protocol_uv_seed
from .exp009_eval import get_property_slices, sample_gt_lod


NORMAL_WEIGHTS = (1.0, 1.5, 2.0, 4.0)
GROUPS = (0, 1, 2)


def _group_pca(D: np.ndarray, prop_slices: Dict[str, Tuple[int, int]], normal_weight: float = 1.0, k_max: int = 8) -> Dict[str, Any]:
    """PCA/SVD of residual matrix D [N, C] (rows=samples, cols=channels)."""
    D = np.asarray(D, dtype=np.float64)
    n, c = D.shape
    total_raw = float(np.sum(D ** 2))
    mean_v = D.mean(axis=0)
    dc_frac = float(np.sum(mean_v ** 2) * n / total_raw) if total_raw > 1e-20 else float("nan")
    Dc = D - mean_v[None, :]
    wcol = np.ones(c, dtype=np.float64)
    if normal_weight != 1.0 and "normal" in prop_slices:
        s, e = prop_slices["normal"]
        wcol[s:e] = math.sqrt(float(normal_weight))
    Dw = Dc * wcol[None, :]
    gram = Dw.T @ Dw  # [C, C]
    vals, vecs = np.linalg.eigh(gram)
    order = np.argsort(vals)[::-1]
    vals = np.clip(vals[order], 0.0, None)
    vecs = vecs[:, order]
    total = float(vals.sum())
    cum = np.cumsum(vals) / max(total, 1e-30)
    k_avail = min(k_max, c)
    var_ratios = [float(cum[i]) if i < k_avail else 1.0 for i in range(k_max)]
    basis = vecs[:, :k_avail]  # [C, k]
    col_total = np.sum(Dw ** 2, axis=0)  # [C]
    k4 = min(4, k_avail)
    k8 = min(8, k_avail)
    V4 = basis[:, :k4]
    V8 = basis[:, :k8]
    recon4 = (Dw @ V4) @ V4.T
    recon8 = (Dw @ V8) @ V8.T
    col_e4 = np.sum(recon4 ** 2, axis=0)
    col_e8 = np.sum(recon8 ** 2, axis=0)
    prop_explained: Dict[str, Dict[str, float]] = {}
    energy_share: Dict[str, float] = {}
    total_centered = float(np.sum(Dc ** 2))
    for name, (s, e) in prop_slices.items():
        e_total = float(col_total[s:e].sum())
        e_share = float(np.sum(Dc[:, s:e] ** 2) / total_centered) if total_centered > 1e-20 else float("nan")
        if e_total > 1e-20:
            exp4 = float(col_e4[s:e].sum() / e_total)
            exp8 = float(col_e8[s:e].sum() / e_total)
        else:
            exp4 = float("nan")
            exp8 = float("nan")
        prop_explained[name] = {"top4": exp4, "top8": exp8}
        energy_share[name] = e_share
    return {
        "dc_bias_fraction": dc_frac,
        "var_ratios": var_ratios,
        "basis": basis,
        "prop_explained": prop_explained,
        "energy_share": energy_share,
    }


def _subspace_similarity(B1: np.ndarray, B2: np.ndarray, k: int) -> Dict[str, float]:
    a = B1[:, :k]
    b = B2[:, :k]
    m = a.T @ b
    sv = np.linalg.svd(m, compute_uv=False)
    sv = np.clip(sv, 0.0, 1.0)
    ang = np.degrees(np.arccos(sv))
    return {
        "min_angle_deg": float(ang.min()),
        "mean_angle_deg": float(ang.mean()),
        "mean_cos": float(sv.mean()),
    }


def run_task1_residual_pca(
    cfg: EXP009Config,
    *,
    materials: Optional[Sequence[str]] = None,
    size: int = 512,
    n_uv: Optional[int] = None,
) -> pd.DataFrame:
    rpt = exp009_reports_dir()
    mats = list(materials) if materials else list(cfg.all_materials)
    n_uv = int(n_uv if n_uv is not None else cfg.eval_protocol.get("random_uv_count", 131072))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    var_rows: List[Dict[str, Any]] = []
    prop_rows: List[Dict[str, Any]] = []
    dc_rows: List[Dict[str, Any]] = []
    sim_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for mat_name in mats:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        gt = build_physical_gt_mip_chain_phys(mat, device=dev)
        max_mip = len(gt) - 1
        uv_seed = protocol_uv_seed(mat_name, int(cfg.eval_protocol.get("random_uv_seed", 20260915)), "pca")
        uv = make_random_uv(n_uv, uv_seed, dev)
        props = get_property_slices(mat)
        D_list: List[np.ndarray] = []
        for g in GROUPS:
            l0, l1 = 2 * g, 2 * g + 1
            if l1 > max_mip:
                D_list.append(np.zeros((1, mat.num_channels), dtype=np.float64))
                continue
            y0 = sample_gt_lod(gt, uv, float(l0), mat).cpu().numpy().astype(np.float64)
            y1 = sample_gt_lod(gt, uv, float(l1), mat).cpu().numpy().astype(np.float64)
            D_list.append(y0 - y1)
        bases_w1: Dict[int, np.ndarray] = {}
        for nw in NORMAL_WEIGHTS:
            for g in GROUPS:
                st = _group_pca(D_list[g], props, normal_weight=nw, k_max=8)
                for k in range(1, 9):
                    var_rows.append({
                        "material": mat_name, "size": int(size), "group": int(g), "normal_weight": float(nw),
                        "k": int(k), "cum_explained": float(st["var_ratios"][k - 1]),
                    })
                dc_rows.append({
                    "material": mat_name, "size": int(size), "group": int(g), "normal_weight": float(nw),
                    "dc_bias_fraction": float(st["dc_bias_fraction"]),
                })
                for pname, pe in st["prop_explained"].items():
                    prop_rows.append({
                        "material": mat_name, "size": int(size), "group": int(g), "normal_weight": float(nw),
                        "property": pname, "energy_share": float(st["energy_share"].get(pname, float("nan"))),
                        "explained_top4": float(pe["top4"]), "explained_top8": float(pe["top8"]),
                    })
                summary_rows.append({
                    "material": mat_name, "size": int(size), "group": int(g), "normal_weight": float(nw),
                    "top1": float(st["var_ratios"][0]), "top2": float(st["var_ratios"][1]),
                    "top3": float(st["var_ratios"][2]), "top4": float(st["var_ratios"][3]),
                    "top8": float(st["var_ratios"][7]),
                    "dc_bias_fraction": float(st["dc_bias_fraction"]),
                    "normal_explained_top4": float(st["prop_explained"].get("normal", {}).get("top4", float("nan"))),
                    "albedo_explained_top4": float(st["prop_explained"].get("albedo", {}).get("top4", float("nan"))),
                })
                if nw == 1.0:
                    bases_w1[g] = st["basis"]
            # Joint over all three groups after per-group demeaning
            Dc_groups = [D - D.mean(axis=0, keepdims=True) if D.shape[0] > 0 else D for D in D_list]
            D_joint = np.concatenate(Dc_groups, axis=0)
            st_j = _group_pca(D_joint, props, normal_weight=nw, k_max=8)
            for k in range(1, 9):
                var_rows.append({
                    "material": mat_name, "size": int(size), "group": "joint", "normal_weight": float(nw),
                    "k": int(k), "cum_explained": float(st_j["var_ratios"][k - 1]),
                })
            dc_rows.append({
                "material": mat_name, "size": int(size), "group": "joint", "normal_weight": float(nw),
                "dc_bias_fraction": float(st_j["dc_bias_fraction"]),
            })
            for pname, pe in st_j["prop_explained"].items():
                prop_rows.append({
                    "material": mat_name, "size": int(size), "group": "joint", "normal_weight": float(nw),
                    "property": pname, "energy_share": float(st_j["energy_share"].get(pname, float("nan"))),
                    "explained_top4": float(pe["top4"]), "explained_top8": float(pe["top8"]),
                })
            summary_rows.append({
                "material": mat_name, "size": int(size), "group": "joint", "normal_weight": float(nw),
                "top1": float(st_j["var_ratios"][0]), "top2": float(st_j["var_ratios"][1]),
                "top3": float(st_j["var_ratios"][2]), "top4": float(st_j["var_ratios"][3]),
                "top8": float(st_j["var_ratios"][7]),
                "dc_bias_fraction": float(st_j["dc_bias_fraction"]),
                "normal_explained_top4": float(st_j["prop_explained"].get("normal", {}).get("top4", float("nan"))),
                "albedo_explained_top4": float(st_j["prop_explained"].get("albedo", {}).get("top4", float("nan"))),
            })
        for ga in GROUPS:
            for gb in GROUPS:
                if ga >= gb:
                    continue
                for k in (4, 8):
                    sim = _subspace_similarity(bases_w1[ga], bases_w1[gb], k)
                    sim_rows.append({
                        "material": mat_name, "size": int(size),
                        "group_a": int(ga), "group_b": int(gb), "top_k": int(k),
                        **sim,
                    })

    var_df = pd.DataFrame(var_rows)
    prop_df = pd.DataFrame(prop_rows)
    dc_df = pd.DataFrame(dc_rows)
    sim_df = pd.DataFrame(sim_rows)
    sum_df = pd.DataFrame(summary_rows)
    var_df.to_csv(rpt / "task1_residual_pca_variance.csv", index=False)
    prop_df.to_csv(rpt / "task1_residual_pca_properties.csv", index=False)
    dc_df.to_csv(rpt / "task1_residual_pca_dc_bias.csv", index=False)
    sim_df.to_csv(rpt / "task1_subspace_similarity.csv", index=False)
    sum_df.to_csv(rpt / "task1_residual_pca_summary.csv", index=False)
    return sum_df
