"""EXP-009 Task 7: Dynamic Rendering, Temporal Error and Visual Comparisons."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .data.pbr import load_pbr_material, srgb_to_linear
from .exp005_rd_filtering import render_pbr_cook_torrance
from .exp008_infra import (
    append_row_csv,
    build_physical_gt_mip_chain_phys,
    evaluate_model_anisotropic,
    make_sub_material,
    sample_physical_gt_trilinear,
    load_completed_keys,
)
from .exp009_infra import (
    EXP009Config,
    SCAG2Model,
    exp009_reports_dir,
    exp009_root,
)
from .exp009_common import load_exp008_baseline, evaluate_protocol_for_model
from .exp009_eval import get_property_slices


def _psnr(mse: float) -> float:
    return float(10.0 * math.log10(1.0 / max(float(mse), 1e-12)))


def _load_task2_model(cfg: EXP009Config, mat, variant: str, size: int, seed: int = 0) -> Optional[torch.nn.Module]:
    p = exp009_root(cfg) / "models" / f"task2_{mat.name}_sz{size}_{variant}_s{seed}.pt"
    if not p.exists():
        return None
    model = SCAG2Model(size, size, mat.num_channels, variant=variant, boundary_mode="clamp_last", seed=seed)
    try:
        model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True), strict=True)
    except Exception:
        return None
    return model


def _build_frame(index: int, n_frames: int, res: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    yy, xx = torch.meshgrid(
        torch.arange(res, device=device, dtype=torch.float32),
        torch.arange(res, device=device, dtype=torch.float32),
        indexing="ij",
    )
    u = (xx + 0.5) / float(res)
    v = (yy + 0.5) / float(res)
    phase_len = max(1, n_frames // 3)
    phase = min(2, index // phase_len)
    tp = float(index - phase * phase_len) / max(1.0, float(phase_len - 1))
    if phase == 0:
        scale = 1.0 + 0.6 * tp
        off_u, off_v = 0.0, 0.0
        lod_base = 0.4 + 0.9 * tp
    elif phase == 1:
        scale = 1.6 - 0.85 * tp
        off_u, off_v = 0.01 * tp, 0.008 * tp
        lod_base = 0.8 + 0.9 * tp
    else:
        scale = 1.0
        off_u, off_v = 0.03 * tp, 0.02 * tp
        lod_base = 0.5 + 2.6 * tp
    u_s = torch.remainder(0.5 + (u - 0.5) / scale + off_u, 1.0)
    v_s = torch.remainder(0.5 + (v - 0.5) / scale + off_v, 1.0)
    uv = torch.stack([u_s.reshape(-1), v_s.reshape(-1)], dim=-1).contiguous()
    lod = (lod_base + 0.35 * (v - 0.5) + 0.15 * torch.sin(2.0 * math.pi * u)).reshape(-1).clamp(0.0, 4.5).contiguous()
    return uv, lod


def run_task7_dynamic_rendering(
    cfg: EXP009Config,
    *,
    material: str = "stone_paving070",
    model_size: int = 512,
    material_size: int = 512,
    screen_res: int = 160,
    still_res: int = 256,
    n_frames: int = 18,
    seed: int = 0,
) -> pd.DataFrame:
    rpt = exp009_reports_dir()
    vis_dir = rpt / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mat = load_pbr_material(material, size=material_size, pbr_root=cfg.pbr_root)
    gt_phys = build_physical_gt_mip_chain_phys(mat, device=device)

    models: Dict[str, torch.nn.Module] = {}
    b0 = load_exp008_baseline("B0_Dual_6x6_6x6", mat, size=512, seed=0, device=str(device)) if material_size == 512 else None
    if b0 is not None:
        models["B0_Dual_6x6_6x6"] = b0.eval()
    g2b = load_exp008_baseline("G2_Grouped_6x6", mat, size=512, seed=0, device=str(device)) if material_size == 512 else None
    if g2b is not None:
        models["G2_Grouped_6x6(EXP008)"] = g2b.eval()
    for variant in ("V0_G2_Original", "V4_G2_SCA8", "V5_G2_SCA8_Bias", "V8_G2_SharedGain"):
        m = _load_task2_model(cfg, mat, variant, model_size, seed=seed)
        if m is not None:
            models[variant] = m.to(device).eval()
    if not models:
        raise RuntimeError(f"No Task-7 models available for {material} size={model_size}")
    names = list(models.keys())

    # Static protocol + anisotropic reference metrics
    static_summaries: Dict[str, Dict[str, Any]] = {}
    aniso_metrics: Dict[str, Dict[str, float]] = {}
    for name, m in models.items():
        static_summaries[name] = evaluate_protocol_for_model(m, mat, cfg, include_sweep=True)
        try:
            an = evaluate_model_anisotropic(m, mat, gt_phys, base_lod=1.0, aniso_ratio=2.0, angle_deg=30.0, eval_res=64)
            aniso_metrics[name] = an
        except Exception:
            aniso_metrics[name] = {"psnr_channel": float("nan"), "normal_ang_mean": float("nan")}

    frame_rows: List[Dict[str, Any]] = []
    video_gt: List[np.ndarray] = []
    video_pred: Dict[str, List[np.ndarray]] = {n: [] for n in names}
    temporal_mse_acc: Dict[str, List[float]] = {n: [] for n in names}
    prev_pred: Dict[str, Optional[torch.Tensor]] = {n: None for n in names}
    prev_gt: Optional[torch.Tensor] = None
    dynamic_acc: Dict[str, Dict[str, List[float]]] = {
        n: {"psnr": [], "normal_ang": [], "albedo_lin": [], "roughness": [], "render": [], "specular": [], "lod_mean": []} for n in names
    }
    props = get_property_slices(mat)

    for fi in range(int(n_frames)):
        uv, lod = _build_frame(fi, n_frames, screen_res, device)
        gt_raw = sample_physical_gt_trilinear(gt_phys, uv, lod, mat)
        gt_np = gt_raw.view(screen_res, screen_res, mat.num_channels).cpu().numpy()
        gt_lin_alb = None
        render_gt_main = render_pbr_cook_torrance(mat, gt_np, view_dir=(0.0, 0.0, 1.0), light_dir=(0.25 + 0.25 * math.cos(2 * math.pi * fi / max(1, n_frames)), 0.35, 0.869))
        render_gt_spec = render_pbr_cook_torrance(mat, gt_np, view_dir=(0.0, -0.45, 0.893), light_dir=(0.0, 0.45, 0.893))
        sub_mat_gt = make_sub_material(mat, gt_np)
        if "albedo" in props:
            s, e = props["albedo"]
            gt_lin_alb = srgb_to_linear(np.clip(gt_np[..., s:e], 0, 1))
        if fi == min(int(n_frames) // 2, int(n_frames) - 1):
            video_gt.append(np.clip(gt_np[..., 0:3], 0.0, 1.0))
            still_gt_np = gt_np.copy()
            still_uv, still_lod = uv, lod
        else:
            if screen_res <= 192:
                video_gt.append(np.clip(gt_np[..., 0:3], 0.0, 1.0))
        for name in names:
            m = models[name]
            with torch.no_grad():
                pred = m.forward_lod(uv, lod, mat, apply_clamp=True, normalize_normal=True)
            pred_np = pred.view(screen_res, screen_res, mat.num_channels).cpu().numpy()
            mse = float(np.mean((np.clip(pred_np, 0, 1) - gt_np) ** 2))
            psnr_v = _psnr(mse)
            # property metrics
            normal_ang = float("nan")
            if "normal" in props:
                s, e = props["normal"]
                npv = pred_np[..., s:e] * 2.0 - 1.0
                ngv = gt_np[..., s:e] * 2.0 - 1.0
                npv = npv / np.maximum(np.linalg.norm(npv, axis=-1, keepdims=True), 1e-6)
                ngv = ngv / np.maximum(np.linalg.norm(ngv, axis=-1, keepdims=True), 1e-6)
                ang = np.degrees(np.arccos(np.clip(np.sum(npv * ngv, axis=-1), -1.0, 1.0)))
                normal_ang = float(np.mean(ang))
            albedo_lin = float("nan")
            if "albedo" in props and gt_lin_alb is not None:
                s, e = props["albedo"]
                pl = srgb_to_linear(np.clip(pred_np[..., s:e], 0, 1))
                albedo_lin = _psnr(float(np.mean((pl - gt_lin_alb) ** 2)))
            rough_psnr = float("nan")
            if "roughness" in props:
                s, e = props["roughness"]
                rough_psnr = _psnr(float(np.mean((np.clip(pred_np[..., s:e], 0, 1) - gt_np[..., s:e]) ** 2)))
            render_pred = render_pbr_cook_torrance(mat, pred_np, view_dir=(0.0, 0.0, 1.0), light_dir=(0.25 + 0.25 * math.cos(2 * math.pi * fi / max(1, n_frames)), 0.35, 0.869))
            spec_pred = render_pbr_cook_torrance(mat, pred_np, view_dir=(0.0, -0.45, 0.893), light_dir=(0.0, 0.45, 0.893))
            render_p = _psnr(float(np.mean((render_pred - render_gt_main) ** 2)))
            spec_p = _psnr(float(np.mean((spec_pred - render_gt_spec) ** 2)))
            t_mse = float("nan")
            if prev_gt is not None and prev_pred[name] is not None:
                d_pred = pred.detach() - prev_pred[name]
                d_gt = gt_raw - prev_gt
                t_mse = float(torch.mean((d_pred - d_gt) ** 2).item())
                temporal_mse_acc[name].append(t_mse)
            prev_pred[name] = pred.detach()
            if screen_res <= 192:
                video_pred[name].append(np.clip(pred_np[..., 0:3], 0.0, 1.0))
            frame_rows.append({
                "arch_id": name, "material": material, "frame": int(fi),
                "lod_mean": float(lod.mean().item()), "psnr": psnr_v, "normal_ang": normal_ang,
                "albedo_linear_psnr": albedo_lin, "roughness_psnr": rough_psnr,
                "render_psnr": render_p, "specular_render_psnr": spec_p, "temporal_mse": t_mse,
            })
            dynamic_acc[name]["psnr"].append(psnr_v)
            dynamic_acc[name]["normal_ang"].append(normal_ang)
            dynamic_acc[name]["albedo_lin"].append(albedo_lin)
            dynamic_acc[name]["roughness"].append(rough_psnr)
            dynamic_acc[name]["render"].append(render_p)
            dynamic_acc[name]["specular"].append(spec_p)
            dynamic_acc[name]["lod_mean"].append(float(lod.mean().item()))
        prev_gt = gt_raw.detach()

    summary_rows: List[Dict[str, Any]] = []
    for name in names:
        st = static_summaries[name]
        an = aniso_metrics[name]
        tmses = temporal_mse_acc[name]
        tm = float(np.mean(tmses)) if tmses else float("nan")
        row: Dict[str, Any] = {
            "arch_id": name, "material": material, "model_size": int(model_size), "material_size": int(material_size),
            "frame_count": int(n_frames),
            "lod0_psnr_random_uv": float(st["lod0_psnr"]),
            "mean_integer_psnr": float(st["mean_int_psnr"]),
            "mean_continuous_psnr": float(st["mean_cont_psnr"]),
            "worst_lod": float(st.get("worst_lod", float("nan"))),
            "worst_lod_psnr": float(st.get("worst_lod_psnr", float("nan"))),
            "edelta_overall_all": float(st.get("edelta_overall_all", float("nan"))),
            "lod_boundary_error": float(st.get("boundary_jump_mean", float("nan"))),
            "normal_ang_mean_lod0": float(st.get("lod0_normal_ang_mean", float("nan"))),
            "normal_ang_p95_lod0": float(st.get("lod0_normal_ang_p95", float("nan"))),
            "albedo_linear_psnr_lod0": float(st.get("lod0_albedo_linear_psnr", float("nan"))),
            "roughness_psnr_lod0": float(st.get("lod0_roughness_psnr", float("nan"))),
            "dynamic_mean_psnr": float(np.mean(dynamic_acc[name]["psnr"])),
            "dynamic_min_psnr": float(np.min(dynamic_acc[name]["psnr"])),
            "dynamic_mean_normal_ang": float(np.nanmean(dynamic_acc[name]["normal_ang"])),
            "dynamic_mean_albedo_linear_psnr": float(np.nanmean(dynamic_acc[name]["albedo_lin"])),
            "dynamic_mean_roughness_psnr": float(np.nanmean(dynamic_acc[name]["roughness"])),
            "dynamic_render_mean_psnr": float(np.mean(dynamic_acc[name]["render"])),
            "dynamic_render_min_psnr": float(np.min(dynamic_acc[name]["render"])),
            "dynamic_specular_render_mean_psnr": float(np.mean(dynamic_acc[name]["specular"])),
            "temporal_error_mse": tm,
            "temporal_error_psnr": _psnr(tm) if np.isfinite(tm) else float("nan"),
            "aniso_psnr": float(an.get("psnr_channel", float("nan"))),
            "aniso_normal_ang_mean": float(an.get("normal_ang_mean", float("nan"))),
        }
        summary_rows.append(row)
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(rpt / "task7_dynamic_metrics.csv", index=False)
    pd.DataFrame(frame_rows).to_csv(rpt / "task7_dynamic_frames.csv", index=False)

    # Still comparison figure at higher resolution
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fi_s = min(int(n_frames) // 2, int(n_frames) - 1)
        uv_s, lod_s = _build_frame(fi_s, n_frames, still_res, device)
        gt_s = sample_physical_gt_trilinear(gt_phys, uv_s, lod_s, mat).view(still_res, still_res, mat.num_channels).cpu().numpy()
        alb_sl = props.get("albedo", (0, 3))
        nrm_sl = props.get("normal", (3, 6))
        cols = [("GT", gt_s)]
        for name in names:
            with torch.no_grad():
                pr = models[name].forward_lod(uv_s, lod_s, mat, apply_clamp=True, normalize_normal=True)
            cols.append((name, pr.view(still_res, still_res, mat.num_channels).cpu().numpy()))
        ncol = len(cols)
        fig, axes = plt.subplots(4, ncol, figsize=(3.0 * ncol, 11.0), dpi=130)
        if ncol == 1:
            axes = np.array(axes).reshape(4, 1)
        for ci, (cname, arr) in enumerate(cols):
            alb = np.clip(arr[..., alb_sl[0]:alb_sl[1]], 0, 1)
            nrm = np.clip(arr[..., nrm_sl[0]:nrm_sl[1]], 0, 1)
            rnd = render_pbr_cook_torrance(mat, arr, view_dir=(0.0, 0.0, 1.0), light_dir=(0.3, 0.35, 0.86))
            err = np.mean(np.abs(np.clip(arr, 0, 1) - gt_s), axis=-1)
            axes[0, ci].imshow(alb); axes[0, ci].set_title(f"{cname}\nAlbedo", fontsize=9)
            axes[1, ci].imshow(nrm); axes[1, ci].set_title("Normal", fontsize=9)
            axes[2, ci].imshow(rnd); axes[2, ci].set_title("PBR Render", fontsize=9)
            axes[3, ci].imshow(err, cmap="inferno", vmin=0.0, vmax=0.15); axes[3, ci].set_title(f"AbsError MAE={err.mean():.4f}", fontsize=9)
            for ri in range(4):
                axes[ri, ci].axis("off")
        fig.suptitle(f"EXP-009 Dynamic Frame {fi_s} Comparison: {material}", fontsize=12)
        fig.tight_layout()
        fig.savefig(vis_dir / f"compare_{material}_dynamic.png", dpi=150)
        plt.close(fig)
    except Exception as exc:
        print("[task7] still figure failed", exc)

    # Motion comparison GIF (and optional MP4)
    try:
        from PIL import Image
        strips: List[Image.Image] = []
        n_vf = min(len(video_gt), min(len(video_pred[n]) for n in names) if names else 0)
        for fi in range(n_vf):
            panels = [video_gt[fi]] + [video_pred[n][fi] for n in names]
            strip = np.concatenate([np.uint8(np.clip(p, 0.0, 1.0) * 255.0) for p in panels], axis=1)
            im = Image.fromarray(strip)
            top = Image.new("RGB", (im.width, im.height + 16), (32, 32, 32))
            top.paste(im, (0, 16))
            strips.append(top)
        if strips:
            gif_path = vis_dir / f"dynamic_compare_{material}.gif"
            strips[0].save(gif_path, save_all=True, append_images=strips[1:], duration=130, loop=0)
            try:
                import imageio.v2 as imageio
                mp4_path = vis_dir / f"dynamic_compare_{material}.mp4"
                imageio.mimsave(str(mp4_path), [np.array(im.convert("RGB")) for im in strips], fps=8)
            except Exception as exc:
                (vis_dir / f"video_mp4_note_{material}.txt").write_text(f"MP4 write failed: {exc}\nGIF fallback written.\n", encoding="utf-8")
    except Exception as exc:
        print("[task7] video failed", exc)
    return sum_df
