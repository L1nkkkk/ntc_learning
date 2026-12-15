"""EXP-009 Task 4: High/Low Frequency Role & Feature Analysis."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .codecs.astc_codec import OfficialASTCCodec
from .data.pbr import load_pbr_material
from .exp008_infra import (
    append_row_csv,
    build_physical_gt_mip_chain_phys,
    encode_pyramid_astc,
    load_completed_keys,
)
from .exp009_infra import (
    EXP009Config,
    SCAG2Model,
    exp009_reports_dir,
    exp009_root,
    get_astc_cache,
    make_random_uv,
    protocol_uv_seed,
)
from .exp009_eval import get_property_slices, predict_lod, sample_gt_lod


def _load_preastc_grids(path: Path) -> Optional[List[np.ndarray]]:
    if not path.exists():
        return None
    try:
        z = np.load(path)
        keys = sorted(z.files, key=lambda s: int(s[1:]) if s.startswith("g") and s[1:].isdigit() else 999)
        return [z[k] for k in keys]
    except Exception:
        return None


def _gradient_conflict(model: SCAG2Model, mat, gt_phys, uv: torch.Tensor) -> Dict[int, float]:
    """Per latent channel cosine similarity between even-LOD0 and odd-LOD1 gradients on group0 grids."""
    dev = next(model.parameters()).device
    out: Dict[int, float] = {i: float("nan") for i in range(8)}
    if model.num_levels < 2:
        return out
    model.zero_grad(set_to_none=True)
    gt0 = sample_gt_lod(gt_phys, uv, 0.0, mat)
    gt1 = sample_gt_lod(gt_phys, uv, 1.0, mat)
    with torch.enable_grad():
        pred0 = model.forward_lod(uv, 0.0, mat, apply_clamp=True, normalize_normal=True)
        loss0 = torch.mean((pred0 - gt0) ** 2)
        g0 = torch.autograd.grad(loss0, [model.grids[0], model.grids[1]], retain_graph=True, allow_unused=True)
        pred1 = model.forward_lod(uv, 1.0, mat, apply_clamp=True, normalize_normal=True)
        loss1 = torch.mean((pred1 - gt1) ** 2)
        g1 = torch.autograd.grad(loss1, [model.grids[0], model.grids[1]], retain_graph=False, allow_unused=True)
    for gi in range(2):
        ge = g0[gi]
        go = g1[gi]
        if ge is None or go is None:
            continue
        for ch in range(4):
            a = ge[:, :, ch].reshape(-1)
            b = go[:, :, ch].reshape(-1)
            denom = float(torch.linalg.norm(a).item() * torch.linalg.norm(b).item())
            latent = 4 * gi + ch
            out[latent] = float(torch.dot(a, b).item() / denom) if denom > 1e-12 else float("nan")
    return out


def _modulation_change(model: SCAG2Model, mat, uv: torch.Tensor) -> Dict[str, float]:
    res: Dict[str, float] = {
        "mod_change_mean_abs": 0.0,
        "mod_change_albedo_abs": float("nan"),
        "mod_change_normal_abs": float("nan"),
        "mod_change_roughness_abs": float("nan"),
        "mod_change_ao_abs": float("nan"),
        "mod_change_height_abs": float("nan"),
        "mod_change_metalness_abs": float("nan"),
        "mod_change_lod1_psnr_scaled": float("nan"),
        "mod_change_lod1_psnr_noscale": float("nan"),
        "mod_change_lod1_psnr_delta": float("nan"),
    }
    if model.sca_raw is None:
        return res
    dev = next(model.parameters()).device
    gt_phys = build_physical_gt_mip_chain_phys(mat, device=dev)
    gt1 = sample_gt_lod(gt_phys, uv, 1.0, mat)
    with torch.no_grad():
        p_scaled = predict_lod(model, uv, 1.0, mat)
        raw_bak = model.sca_raw.detach().clone()
        model.sca_raw.zero_()
        p_noscale = predict_lod(model, uv, 1.0, mat)
        model.sca_raw.copy_(raw_bak)
    diff = (p_scaled - p_noscale).abs()
    res["mod_change_mean_abs"] = float(diff.mean().item())
    props = get_property_slices(mat)
    for name, (s, e) in props.items():
        res[f"mod_change_{name}_abs"] = float(diff[:, s:e].mean().item())
    mse_s = float(torch.mean((p_scaled.clamp(0, 1) - gt1) ** 2).item())
    mse_n = float(torch.mean((p_noscale.clamp(0, 1) - gt1) ** 2).item())
    ps_s = 10.0 * math.log10(1.0 / max(mse_s, 1e-12))
    ps_n = 10.0 * math.log10(1.0 / max(mse_n, 1e-12))
    res["mod_change_lod1_psnr_scaled"] = float(ps_s)
    res["mod_change_lod1_psnr_noscale"] = float(ps_n)
    res["mod_change_lod1_psnr_delta"] = float(ps_s - ps_n)
    return res


def analyze_model_task4(
    model: SCAG2Model,
    mat,
    cfg: EXP009Config,
    *,
    arch_id: str,
    seed: int,
    preastc_grids: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, Any]:
    dev = next(model.parameters()).device
    size = mat.height
    props = get_property_slices(mat)
    scale_rows: List[Dict[str, Any]] = []
    stat_rows: List[Dict[str, Any]] = []
    contrib_rows: List[Dict[str, Any]] = []
    fft_rows: List[Dict[str, Any]] = []
    qspec = model.quant_spec

    # Scale values per LOD and latent channel
    lod_max = min(model.max_mip, 5)
    for lv in range(lod_max + 1):
        sv = model.get_sca_vector(lv).detach().cpu().numpy()
        for ch in range(8):
            scale_rows.append({
                "arch_id": arch_id, "material": mat.name, "size": int(size), "seed": int(seed),
                "lod": int(lv), "group": int(lv // 2), "latent_channel": int(ch),
                "scale": float(sv[ch]), "scale_kind": model.scale_kind,
            })
    pergroup_scales = None
    if model.scale_kind == "pergroup8" and model.sca_raw is not None:
        pergroup_scales = model._scale_from_raw(model.sca_raw).detach().cpu().tolist()

    # ASTC decode error relative to pre-ASTC grids (if available)
    astc_err_by_ch: Dict[Tuple[int, int], float] = {}
    if preastc_grids is not None and len(preastc_grids) == len(model.grids):
        try:
            codec = OfficialASTCCodec(block="6x6", quality=cfg.astc_quality)
            cache = get_astc_cache(cfg)
            dec, _, _ = encode_pyramid_astc([g.copy() for g in preastc_grids], codec, cache, quant_spec=qspec)
            for j, (src, dst) in enumerate(zip(preastc_grids, dec)):
                err = (np.asarray(dst, dtype=np.float64) - np.asarray(src, dtype=np.float64)) ** 2
                for ch in range(4):
                    astc_err_by_ch[(j, ch)] = float(math.sqrt(float(err[:, :, ch].mean())))
        except Exception:
            pass

    # Channel statistics + property contribution + RGBA8 quant error
    latent_contrib: Dict[Tuple[int, str], float] = {}
    per_prop_totals: Dict[str, float] = {k: 0.0 for k in props}
    for grp in (0, 1):
        mip_idxs = [j for j in range(grp, model.num_levels, 2)]
        if not mip_idxs:
            continue
        rep_j = mip_idxs[0] if mip_idxs[0] < model.num_levels else 0
        rep_grid = model.grids[rep_j].detach().cpu().numpy()
        for ch in range(4):
            latent = 4 * grp + ch
            vals = np.concatenate([model.grids[j][:, :, ch].detach().cpu().numpy().reshape(-1) for j in mip_idxs])
            mean = float(vals.mean())
            var = float(vals.var())
            rms = float(np.sqrt(np.mean(vals ** 2)))
            wcol = model.W[:, latent].detach().cpu().numpy()
            wnorm = float(np.linalg.norm(wcol))
            rgba_err = []
            for j in mip_idxs:
                g_np = model.grids[j].detach().cpu().numpy()
                # RGBA8 round-trip error
                q = np.round((g_np + 0.5) * 255.0).clip(0, 255) / 255.0 - 0.5
                rgba_err.append(float(np.sqrt(np.mean((q[:, :, ch] - g_np[:, :, ch]) ** 2))))
            rgba_e = float(np.mean(rgba_err))
            astc_e = float(np.mean([astc_err_by_ch[(j, ch)] for j in mip_idxs if (j, ch) in astc_err_by_ch])) if astc_err_by_ch else float("nan")
            row: Dict[str, Any] = {
                "arch_id": arch_id, "material": mat.name, "size": int(size), "seed": int(seed),
                "latent_channel": int(latent), "branch": int(grp), "channel_in_branch": int(ch),
                "rms": rms, "var": var, "mean": mean, "decoder_weight_norm": wnorm,
                "rgba8_quant_rms": rgba_e, "astc_quant_rms": astc_e,
                "pergroup_scales_json": json.dumps(pergroup_scales) if pergroup_scales is not None else "",
            }
            for pname, (s, e) in props.items():
                contrib = var * float(np.sum(wcol[s:e] ** 2))
                latent_contrib[(latent, pname)] = contrib
                per_prop_totals[pname] += contrib
                row[f"contrib_raw_{pname}"] = contrib
            # FFT of representative mip grid
            g2d = rep_grid[:, :, ch].astype(np.float64)
            H, W = g2d.shape
            f = np.fft.fft2(g2d)
            power = np.abs(f) ** 2
            fy = np.fft.fftfreq(H) * 2.0
            fx = np.fft.fftfreq(W) * 2.0
            rr = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
            total_p = float(power.sum())
            hf_frac = float(power[rr > 0.5].sum() / total_p) if total_p > 1e-20 else float("nan")
            row["fft_hf_frac"] = hf_frac
            edge = np.linspace(0.0, 1.0, 9)
            for bi in range(8):
                lo, hi = edge[bi], edge[bi + 1]
                mask = (rr >= lo) & (rr < hi) if bi < 7 else (rr >= lo) & (rr <= hi + 1e-9)
                e_bin = float(power[mask].sum() / total_p) if total_p > 1e-20 else float("nan")
                fft_rows.append({
                    "arch_id": arch_id, "material": mat.name, "size": int(size), "seed": int(seed),
                    "latent_channel": int(latent), "rep_mip": int(rep_j), "bin": int(bi),
                    "r_lo": float(lo), "r_hi": float(hi), "energy_frac": e_bin,
                })
            stat_rows.append(row)

    for latent in range(8):
        for pname in props:
            c_raw = latent_contrib.get((latent, pname), 0.0)
            tot = per_prop_totals.get(pname, 0.0)
            contrib_rows.append({
                "arch_id": arch_id, "material": mat.name, "size": int(size), "seed": int(seed),
                "latent_channel": int(latent), "property": pname,
                "contribution_raw": float(c_raw), "contribution_norm": float(c_raw / tot) if tot > 1e-20 else float("nan"),
            })

    # Cross-scale gradient conflict
    uv_grad = make_random_uv(2048, protocol_uv_seed(mat.name, 777, "grad"), dev)
    gt_phys = build_physical_gt_mip_chain_phys(mat, device=dev)
    conflict = _gradient_conflict(model, mat, gt_phys, uv_grad)
    for row in stat_rows:
        row["gradient_conflict_cos"] = float(conflict.get(int(row["latent_channel"]), float("nan")))

    # Modulation change
    uv_mod = make_random_uv(32768, protocol_uv_seed(mat.name, 888, "mod"), dev)
    mod_change = _modulation_change(model, mat, uv_mod)

    return {
        "scale_rows": scale_rows,
        "stat_rows": stat_rows,
        "contrib_rows": contrib_rows,
        "fft_rows": fft_rows,
        "mod_change": mod_change,
    }


def run_task4_feature_analysis(
    cfg: EXP009Config,
    *,
    materials: Sequence[str],
    size: int = 256,
    seeds: Sequence[int] = (0,),
    variants: Sequence[str] = ("V4_G2_SCA8", "V5_G2_SCA8_Bias", "V6_G2_PerGroup8", "V8_G2_SharedGain"),
    model_tag: str = "task2",
    skip_existing: bool = True,
) -> pd.DataFrame:
    rpt = exp009_reports_dir()
    scale_csv = rpt / "task4_channel_scale.csv"
    stat_csv = rpt / "task4_channel_stats.csv"
    contrib_csv = rpt / "task4_property_contribution.csv"
    fft_csv = rpt / "task4_fft_radial.csv"
    mod_csv = rpt / "task4_modulation_change.csv"
    done = load_completed_keys(stat_csv, ["arch_id", "material", "size", "seed"]) if skip_existing else set()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = exp009_root(cfg) / "models"

    for mat_name in materials:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        for seed in seeds:
            for variant in variants:
                arch_id = f"{variant}|{model_tag}"
                key = (arch_id, mat_name, str(size), str(seed))
                if key in done:
                    continue
                ckpt = model_dir / f"{model_tag}_{mat_name}_sz{size}_{variant}_s{seed}.pt"
                if not ckpt.exists():
                    print(f"[task4] missing checkpoint {ckpt}")
                    continue
                model = SCAG2Model(size, size, mat.num_channels, variant=variant, boundary_mode="clamp_last", seed=seed)
                model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
                model = model.to(dev).eval()
                pre_path = ckpt.with_suffix(".preastc.npz")
                pre_grids = _load_preastc_grids(pre_path)
                res = analyze_model_task4(model, mat, cfg, arch_id=arch_id, seed=seed, preastc_grids=pre_grids)
                for row in res["scale_rows"]:
                    append_row_csv(scale_csv, row)
                for row in res["stat_rows"]:
                    append_row_csv(stat_csv, row)
                for row in res["contrib_rows"]:
                    append_row_csv(contrib_csv, row)
                for row in res["fft_rows"]:
                    append_row_csv(fft_csv, row)
                mrow = {"arch_id": arch_id, "variant": variant, "material": mat_name, "size": int(size), "seed": int(seed)}
                mrow.update(res["mod_change"])
                append_row_csv(mod_csv, mrow)
    return pd.read_csv(stat_csv) if stat_csv.exists() else pd.DataFrame()


def run_task4_highpass_ablation(
    cfg: EXP009Config,
    *,
    materials: Sequence[str],
    size: int = 256,
    seeds: Sequence[int] = (0,),
    variant: str = "V4_G2_SCA8",
    lambdas: Sequence[float] = (0.0, 0.001, 0.01),
    skip_existing: bool = True,
) -> pd.DataFrame:
    from .exp009_engine import train_sca_joint
    from .exp009_common import _train_params_for_size, evaluate_protocol_for_model

    out_csv = exp009_reports_dir() / "task4_highpass_ablation.csv"
    done = load_completed_keys(out_csv, ["material", "size", "seed", "variant", "highpass_reg_lambda"]) if skip_existing else set()
    tp = _train_params_for_size(cfg, size)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for mat_name in materials:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        for seed in seeds:
            for lam in lambdas:
                key = (mat_name, str(size), str(seed), variant, f"{float(lam):.6g}")
                if key in done:
                    continue
                model = SCAG2Model(size, size, mat.num_channels, variant=variant, boundary_mode="clamp_last", seed=seed)
                tr = train_sca_joint(
                    model, mat, steps=tp["steps"], samples_per_step=tp["samples_per_step"],
                    lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], lr_mod=tp["lr_mod"],
                    lr_min_ratio=tp["lr_min_ratio"], objective="L0", highpass_reg_lambda=float(lam),
                    seed=seed, device=dev,
                )
                proto = evaluate_protocol_for_model(model, mat, cfg, include_sweep=False)
                sv = model.export_scale_values()
                rec = {
                    "material": mat_name, "size": int(size), "seed": int(seed), "variant": variant,
                    "highpass_reg_lambda": float(lam), "train_s": float(tr["train_s"]),
                    "final_loss": float(tr["final_loss"]),
                    "fp32_lod0_psnr": float(proto["lod0_psnr"]),
                    "fp32_mean_int_psnr": float(proto["mean_int_psnr"]),
                    "fp32_mean_cont_psnr": float(proto["mean_cont_psnr"]),
                    "edelta_overall_all": float(proto.get("edelta_overall_all", float("nan"))),
                    "scale_min": float(sv["scale_min"]), "scale_max": float(sv["scale_max"]),
                    "scale_mean": float(sv["scale_mean"]), "scale_values_json": json.dumps(sv["scale_values"]),
                }
                append_row_csv(out_csv, rec)
    return pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
