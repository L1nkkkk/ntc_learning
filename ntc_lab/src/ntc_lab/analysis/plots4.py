"""Publication-quality plots for EXP-004 (FNTC Reproduction & Staged Compression)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data.pbr import MaterialSet


def _save(fig, path: str | Path, rect=(0.0, 0.0, 1.0, 0.95)) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _preview_slice(arr: np.ndarray, start_ch: int, num_ch: int) -> np.ndarray:
    sl = np.clip(arr[..., start_ch : start_ch + num_ch], 0.0, 1.0)
    if num_ch == 1:
        return np.repeat(sl, 3, axis=-1)
    return sl[..., :3]


def plot_dataset_overview(materials: Sequence[MaterialSet], path: str | Path) -> Path:
    cols = ["albedo", "normal", "roughness", "ao", "height", "metalness"]
    fig, axes = plt.subplots(len(materials), len(cols), figsize=(12.5, 2.0 * len(materials)), squeeze=False)
    for r, mat in enumerate(materials):
        for c_idx, cname in enumerate(cols):
            ax = axes[r, c_idx]
            m = next((x for x in mat.maps if x.name == cname), None)
            if m is None:
                ax.text(0.5, 0.5, "N/A\n(not in raw)", ha="center", va="center", fontsize=8, color="#666")
                ax.set_facecolor("#f3f4f6")
            else:
                img = _preview_slice(mat.tensor, m.start_ch, m.num_ch)
                ax.imshow(img)
            if r == 0:
                ax.set_title(cname.capitalize(), fontsize=9.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"{mat.name}\n({mat.num_channels} ch)", fontsize=8.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("EXP-004 Real PBR Materials (True Native 9-ch & 10-ch Sets, Zero Fabricated Channels)", fontsize=11.5, fontweight="bold")
    return _save(fig, path)


def plot_task1_discrepancy_and_scaling(
    disc_df: pd.DataFrame,
    task1_df: pd.DataFrame,
    path: str | Path,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left: Discrepancy variants vs baseline on ASTC 6x6 & FP32
    if len(disc_df) > 0:
        sub = disc_df.groupby("variant", as_index=False)[["fp32_psnr", "astc6x6_psnr"]].mean()
        sub = sub.sort_values("astc6x6_psnr", ascending=True)
        y = np.arange(len(sub))
        h = 0.36
        ax1.barh(y - h / 2, sub["fp32_psnr"], height=h, label="FP32", color="#4C72B0")
        ax1.barh(y + h / 2, sub["astc6x6_psnr"], height=h, label="ASTC 6x6 (closed-loop)", color="#DD8452")
        ax1.set_yticks(y)
        ax1.set_yticklabels(sub["variant"], fontsize=8.5)
        ax1.set_xlabel("Channel-Weighted PSNR (dB)")
        ax1.set_xlim(0, max(54.0, float(sub["fp32_psnr"].max()) + 4.0))
        ax1.set_title("Task 1: Blog / Shader / Source Discrepancy Verification", fontsize=10, fontweight="bold")
        ax1.grid(axis="x", alpha=0.3)
        ax1.legend(fontsize=8.2, loc="lower right", framealpha=0.92)

    # Right: 256^2 -> 512^2 -> 1024^2 scaling (Quality vs Performance, FP32 / RGBA8 / ASTC 6x6)
    if len(task1_df) > 0:
        g = task1_df.groupby(["size", "preset", "stage"], as_index=False)["channel_weighted_psnr"].mean()
        styles = {
            ("quality", "fp32"): ("-o", "#1f77b4", "Quality FP32"),
            ("quality", "rgba8"): ("--s", "#2b8cbe", "Quality RGBA8"),
            ("quality", "astc6x6"): ("-^", "#08519c", "Quality ASTC 6x6"),
            ("performance", "fp32"): ("-o", "#d95f02", "Perf FP32"),
            ("performance", "rgba8"): ("--s", "#fe9929", "Perf RGBA8"),
            ("performance", "astc6x6"): ("-^", "#993404", "Perf ASTC 6x6"),
        }
        for (preset, stage), (fmt, col, lbl) in styles.items():
            s = g[(g["preset"] == preset) & (g["stage"] == stage)].sort_values("size")
            if len(s) > 0:
                ax2.plot(s["size"], s["channel_weighted_psnr"], fmt, color=col, label=lbl, linewidth=1.8, markersize=6)
        ax2.set_xticks(sorted(g["size"].unique()))
        ax2.set_xticklabels([f"{int(x)}²" for x in sorted(g["size"].unique())])
        ax2.set_xlabel("Texture Resolution")
        ax2.set_ylabel("Mean Channel-Weighted PSNR (dB)")
        ax2.set_title("Task 1: Resolution Scaling (256² → 512² → 1024²)", fontsize=10, fontweight="bold")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=8, ncol=2)

    fig.suptitle("EXP-004 Task 1: FNTC Base Reproduction & Implementation Variants", fontsize=11.5, fontweight="bold")
    return _save(fig, path)


def plot_task2_decoder_ablation(ablation_df: pd.DataFrame, path: str | Path) -> Path:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.6))
    order = ["affine", "leaky_relu", "hard_gelu", "hard_swish", "exp003_mlp"]
    labels = ["Affine\n(8→9)", "LeakyReLU\n(8→9)", "Hard-GELU\n(8→9)", "Hard-Swish\n(8→9)", "EXP-003 MLP\n(8→64→64→9)"]
    colors = ["#7f7f7f", "#55A868", "#4C72B0", "#C44E52", "#8172B3"]

    g = ablation_df.groupby(["preset", "activation"], as_index=False).mean(numeric_only=True)
    x = np.arange(len(order))
    w = 0.36

    for ax, col_q, col_p, title, ylab in [
        (ax1, "fp32_psnr", "astc6x6_psnr", "Quality vs Nonlinearity (512²)", "Channel-Weighted PSNR (dB)"),
    ]:
        q_sub = g[g["preset"] == "quality"].set_index("activation")
        vals_fp = [float(q_sub.loc[k, "fp32_psnr"]) if k in q_sub.index else np.nan for k in order]
        vals_as = [float(q_sub.loc[k, "astc6x6_psnr"]) if k in q_sub.index else np.nan for k in order]
        ax.bar(x - w / 2, vals_fp, width=w, label="Quality FP32", color="#4C72B0")
        ax.bar(x + w / 2, vals_as, width=w, label="Quality ASTC 6x6", color="#DD8452")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    # Panel 2: Theoretical FLOPs vs Real CUDA 1024^2 Inference Latency (Quality preset)
    q_sub = g[g["preset"] == "quality"].set_index("activation")
    flops = [float(q_sub.loc[k, "decoder_flops_per_texel"]) if k in q_sub.index else np.nan for k in order]
    ms_full = [float(q_sub.loc[k, "infer_1024_full_ms"]) if k in q_sub.index else np.nan for k in order]
    ms_dec = [float(q_sub.loc[k, "infer_1024_decoder_only_ms"]) if k in q_sub.index else np.nan for k in order]

    ax2_twin = ax2.twinx()
    b1 = ax2.bar(x - 0.18, flops, width=0.34, color="#9ecae1", label="Theoretical Decoder FLOPs/texel")
    l1 = ax2_twin.plot(x + 0.12, ms_full, "-o", color="#C44E52", linewidth=2.0, label="Real CUDA 1024² Full Forward (ms)")
    l2 = ax2_twin.plot(x + 0.12, ms_dec, "--s", color="#DD8452", linewidth=1.6, label="Real CUDA 1024² Decoder-Only (ms)")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Theoretical Decoder FLOPs / texel (log)")
    ax2_twin.set_ylabel("Measured RTX 5060 Latency (ms)")
    ax2.set_title("Theoretical FLOPs ≠ Real GPU Latency", fontsize=9.8, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    lines = [b1] + l1 + l2
    lbls = [h.get_label() for h in lines]
    ax2.legend(lines, lbls, fontsize=7.2, loc="upper left")

    # Panel 3: Normal Mean Angular Error (lower is better) for Quality vs Performance
    p_sub = g[g["preset"] == "performance"].set_index("activation")
    ang_q = [float(q_sub.loc[k, "astc6x6_normal_ang_mean_deg"]) if k in q_sub.index else np.nan for k in order]
    ang_p = [float(p_sub.loc[k, "astc6x6_normal_ang_mean_deg"]) if k in p_sub.index else np.nan for k in order]
    ax3.bar(x - w / 2, ang_q, width=w, label="Quality ASTC 6x6", color="#55A868")
    ax3.bar(x + w / 2, ang_p, width=w, label="Perf ASTC 6x6", color="#C44E52")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8)
    ax3.set_ylabel("Normal Mean Angular Error (° ↓)")
    ax3.set_title("Normal Error Across Decoders (ASTC 6x6)", fontsize=9.8, fontweight="bold")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=8)

    fig.suptitle("EXP-004 Task 2: Lightweight Decoder Ablation (Same Feature Grids & Training Budget)", fontsize=11.5, fontweight="bold")
    return _save(fig, path)


def plot_task3_staged_compression(
    stages_df: pd.DataFrame,
    qat_df: Optional[pd.DataFrame],
    path: str | Path,
) -> Path:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.6))
    stage_order = ["fp32", "rgba8", "astc4x4", "astc6x6", "astc8x8"]
    stage_labels = ["FP32", "RGBA8", "ASTC 4×4", "ASTC 6×6", "ASTC 8×8"]
    x = np.arange(len(stage_order))

    # Filter 1024^2 primary if available, else max size
    max_sz = int(stages_df["size"].max())
    sub = stages_df[stages_df["size"] == max_sz]
    g = sub.groupby(["preset", "stage"], as_index=False).mean(numeric_only=True)

    for preset, col, mk, lbl in [
        ("quality", "#1f77b4", "-o", f"Quality ({max_sz}²)"),
        ("performance", "#d95f02", "-s", f"Performance ({max_sz}²)"),
    ]:
        p = g[g["preset"] == preset].set_index("stage")
        ys = [float(p.loc[s, "channel_weighted_psnr"]) if s in p.index else np.nan for s in stage_order]
        ax1.plot(x, ys, mk, color=col, linewidth=2.0, markersize=6, label=lbl)

    if qat_df is not None and len(qat_df) > 0:
        q_core = qat_df[qat_df["preset"] == "quality"]
        for qflag, ls, col, qlbl in [
            (True, ":o", "#55A868", "Core-2 512² With-QAT (Quality)"),
            (False, "--^", "#7f7f7f", "Core-2 512² No-QAT (Quality)"),
        ]:
            qg = q_core[q_core["qat_enable"] == qflag].groupby("stage", as_index=False)["channel_weighted_psnr"].mean().set_index("stage")
            ys_q = [float(qg.loc[s, "channel_weighted_psnr"]) if s in qg.index else np.nan for s in stage_order]
            if any(np.isfinite(ys_q)):
                ax1.plot(x, ys_q, ls, color=col, linewidth=1.5, markersize=5, label=qlbl)

    ax1.set_xticks(x)
    ax1.set_xticklabels(stage_labels, fontsize=8.5)
    ax1.set_ylabel("Channel-Weighted PSNR (dB)")
    ax1.set_title(f"Staged Degradation ({max_sz}² Closed-Loop Reload)", fontsize=9.8, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.3, loc="upper right", framealpha=0.92)

    # Panel 2: Distortion attribution: ΔPSNR from RGBA8 quantization vs ΔPSNR from ASTC
    q_p = g[g["preset"] == "quality"].set_index("stage")
    p_p = g[g["preset"] == "performance"].set_index("stage")
    astc_stages = ["astc4x4", "astc6x6", "astc8x8"]
    ax2_x = np.arange(len(astc_stages))
    if "rgba8" in q_p.index:
        dq_rgba = abs(float(q_p.loc["rgba8", "delta_psnr_vs_fp32"]))
        dq_astc = [abs(float(q_p.loc[s, "delta_psnr_vs_rgba8"])) for s in astc_stages]
        dp_rgba = abs(float(p_p.loc["rgba8", "delta_psnr_vs_fp32"]))
        dp_astc = [abs(float(p_p.loc[s, "delta_psnr_vs_rgba8"])) for s in astc_stages]
        w = 0.35
        ax2.bar(ax2_x - w / 2, [dq_rgba] * 3, width=w, color="#4C72B0", label="Quality: RGBA8 drop")
        ax2.bar(ax2_x - w / 2, dq_astc, bottom=[dq_rgba] * 3, width=w, color="#C44E52", label="Quality: ASTC drop")
        ax2.bar(ax2_x + w / 2, [dp_rgba] * 3, width=w, color="#9ecae1", label="Perf: RGBA8 drop")
        ax2.bar(ax2_x + w / 2, dp_astc, bottom=[dp_rgba] * 3, width=w, color="#fdae6b", label="Perf: ASTC drop")
        ax2.set_xticks(ax2_x)
        ax2.set_xticklabels(["ASTC 4×4", "ASTC 6×6", "ASTC 8×8"], fontsize=8.5)
        ax2.set_ylabel("Cumulative PSNR Loss vs FP32 (dB)")
        ax2.set_title("Distortion Breakdown: RGBA8 vs ASTC", fontsize=9.8, fontweight="bold")
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend(fontsize=7.3)

    # Panel 3: Exact Storage bpp & Compression Ratio vs Raw U8
    q_bpps = [float(q_p.loc[s, "bpp_package"]) if s in q_p.index else np.nan for s in stage_order]
    p_bpps = [float(p_p.loc[s, "bpp_package"]) if s in p_p.index else np.nan for s in stage_order]
    w = 0.36
    ax3.bar(x - w / 2, q_bpps, width=w, label="Quality bpp", color="#1f77b4")
    ax3.bar(x + w / 2, p_bpps, width=w, label="Performance bpp", color="#d95f02")
    ax3.set_yscale("log")
    ax3.set_xticks(x)
    ax3.set_xticklabels(stage_labels, fontsize=8.5)
    ax3.set_ylabel("Total Package Bitrate (bpp, log)")
    ax3.set_title("Actual Serialized Asset Bitrate", fontsize=9.8, fontweight="bold")
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(fontsize=8)

    fig.suptitle("EXP-004 Task 3: Full Staged Compression Closed-Loop (FP32 → RGBA8 → ASTC)", fontsize=11.5, fontweight="bold")
    return _save(fig, path)


def plot_task3_visual_heatmaps(
    mat: MaterialSet,
    stage_recons: Mapping[str, np.ndarray],
    direct_astc6x6_recon: Optional[np.ndarray],
    grid0_u8: np.ndarray,
    grid1_u8: np.ndarray,
    path: str | Path,
) -> Path:
    """Visual reconstructions + 8x amplified error heatmaps + real 4-ch feature textures."""
    cols: List[Tuple[str, Optional[np.ndarray]]] = [("GT", mat.tensor)]
    if direct_astc6x6_recon is not None:
        cols.append(("Direct ASTC 6×6", direct_astc6x6_recon))
    for k, lbl in [
        ("fp32", "FNTC FP32"),
        ("rgba8", "FNTC RGBA8"),
        ("astc4x4", "FNTC ASTC 4×4"),
        ("astc6x6", "FNTC ASTC 6×6"),
        ("astc8x8", "FNTC ASTC 8×8"),
    ]:
        if k in stage_recons:
            cols.append((lbl, stage_recons[k]))

    ncols = len(cols)
    # Rows: 0 Albedo, 1 Albedo Error x8, 2 Normal, 3 Normal Angular Err (0..30 deg), 4 Roughness, 5 Latent Grid Preview
    fig, axes = plt.subplots(6, ncols, figsize=(2.15 * ncols, 12.2), squeeze=False)
    alb_m = next(m for m in mat.maps if m.name == "albedo")
    nrm_m = next(m for m in mat.maps if m.name == "normal")
    rgh_m = next(m for m in mat.maps if m.name == "roughness")

    gt_alb = mat.tensor[..., alb_m.start_ch : alb_m.end_ch]
    gt_nrm_v = mat.tensor[..., nrm_m.start_ch : nrm_m.end_ch] * 2.0 - 1.0
    gt_nrm_v = gt_nrm_v / np.maximum(np.linalg.norm(gt_nrm_v, axis=-1, keepdims=True), 1e-8)

    for c_idx, (title, arr) in enumerate(cols):
        assert arr is not None
        pr_c = np.clip(arr, 0.0, 1.0)
        alb = pr_c[..., alb_m.start_ch : alb_m.end_ch]
        nrm_vis = pr_c[..., nrm_m.start_ch : nrm_m.end_ch]
        rgh = pr_c[..., rgh_m.start_ch]

        axes[0, c_idx].imshow(alb)
        axes[0, c_idx].set_title(title, fontsize=9, fontweight="bold")

        alb_err = np.mean(np.abs(alb - gt_alb), axis=-1)
        axes[1, c_idx].imshow(np.clip(alb_err * 8.0, 0.0, 1.0), cmap="inferno", vmin=0.0, vmax=1.0)

        axes[2, c_idx].imshow(nrm_vis)

        nv = nrm_vis * 2.0 - 1.0
        nv = nv / np.maximum(np.linalg.norm(nv, axis=-1, keepdims=True), 1e-8)
        ang = np.degrees(np.arccos(np.clip(np.sum(nv * gt_nrm_v, axis=-1), -1.0, 1.0)))
        axes[3, c_idx].imshow(np.clip(ang / 25.0, 0.0, 1.0), cmap="magma", vmin=0.0, vmax=1.0)

        axes[4, c_idx].imshow(rgh, cmap="gray", vmin=0.0, vmax=1.0)

        # Row 5: Latent feature visualizations in first columns
        ax5 = axes[5, c_idx]
        if c_idx == 0:
            ax5.imshow(grid0_u8[..., :3])
            ax5.set_xlabel("Grid 0 (Ch 0-2 RGB)", fontsize=7.5)
        elif c_idx == 1:
            ax5.imshow(grid0_u8[..., 3], cmap="viridis")
            ax5.set_xlabel("Grid 0 (Ch 3 Alpha)", fontsize=7.5)
        elif c_idx == 2:
            ax5.imshow(grid1_u8[..., :3])
            ax5.set_xlabel("Grid 1 (Ch 4-6 RGB)", fontsize=7.5)
        elif c_idx == 3:
            ax5.imshow(grid1_u8[..., 3], cmap="viridis")
            ax5.set_xlabel("Grid 1 (Ch 7 Alpha)", fontsize=7.5)
        else:
            rgh_err = np.abs(rgh - mat.tensor[..., rgh_m.start_ch]) * 8.0
            ax5.imshow(np.clip(rgh_err, 0.0, 1.0), cmap="inferno", vmin=0.0, vmax=1.0)
            ax5.set_xlabel("Roughness Err ×8", fontsize=7.5)

    row_labels = [
        "Albedo",
        "Albedo |Err|×8",
        "NormalGL",
        "Normal Err (0–25°)",
        "Roughness",
        "Latent / Rough Err",
    ]
    for r, rl in enumerate(row_labels):
        axes[r, 0].set_ylabel(rl, fontsize=8.5, fontweight="bold")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"EXP-004 Staged Reconstruction & Error Heatmaps — {mat.name} ({mat.height}²)", fontsize=11.5, fontweight="bold")
    return _save(fig, path)


def plot_task4_filtering_and_mipmap(filt_df: pd.DataFrame, path: str | Path) -> Path:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel 1: Bilinear sub-texel Method A vs Method B divergence & GT quality
    sub_b = filt_df[(filt_df["filter_mode"] == "bilinear_subtexel") & (filt_df["stage"] == "fp32")]
    if len(sub_b) > 0:
        g1 = sub_b.groupby(["preset", "activation"], as_index=False)[["ab_psnr", "ab_normal_ang_mean_deg", "b_minus_a_psnr"]].mean()
        labels = [f"{r['preset'][:4].upper()}\n{r['activation']}" for _, r in g1.iterrows()]
        x = np.arange(len(labels))
        ax1.bar(x, g1["ab_normal_ang_mean_deg"], color=["#4C72B0" if "aff" in l else "#DD8452" if "sw" in l else "#C44E52" for l in labels])
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=7.8)
        ax1.set_ylabel("Normal Angular Diff |A - B| (°)")
        ax1.set_title("Bilinear Sub-texel: Method A vs B Divergence", fontsize=9.5, fontweight="bold")
        ax1.grid(axis="y", alpha=0.3)

    # Panel 2: Multi-Mip PSNR (Mip 0..4) Method A vs Method B for Quality Hard-Swish across FP32 / ASTC 6x6
    mip_rows = filt_df[filt_df["filter_mode"].str.startswith("mip_")].copy()
    if len(mip_rows) > 0:
        mip_rows["mip_lv"] = mip_rows["lod"].astype(int)
        for (preset, act, stg, sub_tr), grp in mip_rows.groupby(["preset", "activation", "stage", "subpixel_trained"]):
            if preset == "quality" and act in ("hard_swish", "exp003_mlp") and sub_tr:
                gm = grp.groupby("mip_lv", as_index=False)[["method_a_psnr_vs_gt", "method_b_psnr_vs_gt"]].mean()
                col = "#1f77b4" if act == "hard_swish" else "#C44E52"
                ls = "-" if stg == "fp32" else "--"
                ax2.plot(gm["mip_lv"], gm["method_a_psnr_vs_gt"], ls + "o", color=col, alpha=0.55, label=f"A {act} ({stg})")
                ax2.plot(gm["mip_lv"], gm["method_b_psnr_vs_gt"], ls + "^", color=col, linewidth=2.0, label=f"B {act} ({stg})")
        ax2.set_xticks([0, 1, 2, 3, 4])
        ax2.set_ylim(29, 68)
        ax2.set_xlabel("Mip Level")
        ax2.set_ylabel("PSNR vs Physical GT Mip (dB)")
        ax2.set_title("Mipmap Pyramid: Decode-First (A) vs Latent-Filter (B)", fontsize=9.5, fontweight="bold")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=6.8, ncol=2, loc="upper left", framealpha=0.92)

    # Panel 3: Trilinear LOD 0.5 / 1.5 / 2.5 Method B - Method A PSNR gap
    tri_rows = filt_df[filt_df["filter_mode"].str.startswith("trilinear_")].copy()
    if len(tri_rows) > 0:
        tri_sub = tri_rows[tri_rows["stage"] == "fp32"].groupby(["preset", "activation", "lod"], as_index=False)["b_minus_a_psnr"].mean()
        for (preset, act), grp in tri_sub.groupby(["preset", "activation"]):
            grp = grp.sort_values("lod")
            ax3.plot(grp["lod"], grp["b_minus_a_psnr"], "-o", label=f"{preset} {act}")
        ax3.axhline(0.0, color="#333", linewidth=0.9, linestyle="--")
        ax3.set_xticks([0.5, 1.5, 2.5])
        ax3.set_xlabel("Trilinear Fractional LOD")
        ax3.set_ylabel("PSNR(Method B) − PSNR(Method A) (dB)")
        ax3.set_title("Trilinear Filtering: Method B − Method A (Software Sim)", fontsize=9.5, fontweight="bold")
        ax3.grid(True, alpha=0.3)
        ax3.legend(fontsize=7.5)

    fig.suptitle("EXP-004 Task 4: Software-Simulated Texture Filtering & Mipmap Verification", fontsize=11.5, fontweight="bold")
    return _save(fig, path)


def plot_task5_rate_distortion(rd_df: pd.DataFrame, path: str | Path) -> Path:
    sizes_avail = [s for s in (512, 1024) if (rd_df["size"] == s).any()]
    nrows = max(1, len(sizes_avail))
    fig, axes = plt.subplots(nrows, 3, figsize=(15.5, 4.5 * nrows), squeeze=False)

    styles = {
        "direct_astc_packed": ("-o", "#2ca02c", "Direct ASTC (packed)"),
        "direct_astc_per_map": ("--s", "#98df8a", "Direct ASTC (per-map)"),
        "exp003_model_d": ("-D", "#9467bd", "EXP-003 Model D (FP32)"),
        "exp003_model_d_fp16": (":D", "#c5b0d5", "EXP-003 Model D (FP16-equiv)"),
        "fntc_quality": ("-^", "#1f77b4", "FNTC Quality (ASTC 4/6/8)"),
        "fntc_performance": ("-v", "#d95f02", "FNTC Performance (ASTC 4/6/8)"),
    }

    for r_idx, sz in enumerate(sizes_avail):
        sub_sz = rd_df[rd_df["size"] == sz]
        g = sub_sz.groupby(["method_family", "method_label", "block_or_stage"], as_index=False)[
            ["bpp_total", "channel_weighted_psnr", "normal_ang_mean_deg", "albedo_ssim"]
        ].mean()
        for c_idx, (ycol, ylab, ttl) in enumerate([
            ("channel_weighted_psnr", "Channel-Weighted PSNR (dB ↑)", f"{sz}² Rate-Distortion: Overall PSNR"),
            ("normal_ang_mean_deg", "Normal Mean Angular Error (° ↓)", f"{sz}² Rate-Distortion: Normal Fidelity"),
            ("albedo_ssim", "Albedo SSIM (↑)", f"{sz}² Rate-Distortion: Albedo SSIM"),
        ]):
            ax = axes[r_idx, c_idx]
            for fam, (fmt, col, lbl) in styles.items():
                sub = g[g["method_family"] == fam].sort_values("bpp_total")
                if len(sub) > 0:
                    ax.plot(sub["bpp_total"], sub[ycol], fmt, color=col, linewidth=1.9, markersize=5.5, label=lbl)
                    for _, row in sub.iterrows():
                        short = str(row["block_or_stage"])
                        if fam in ("fntc_quality", "fntc_performance", "direct_astc_packed"):
                            ax.annotate(short, (row["bpp_total"], row[ycol]), textcoords="offset points", xytext=(3, 4), fontsize=7, color=col)
            ax.set_xlabel("Actual Encoded Asset Bitrate (bpp)")
            ax.set_ylabel(ylab)
            ax.set_title(ttl, fontsize=9.8, fontweight="bold")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7.2)

    fig.suptitle("EXP-004 Task 5: Unified Rate-Distortion Comparison (Matched Material Resolution & Packaged Bytes)", fontsize=11.5, fontweight="bold")
    return _save(fig, path)
