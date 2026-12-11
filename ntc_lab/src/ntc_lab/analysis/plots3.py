"""Publication-quality plots for EXP-003 (Multi-Channel PBR Neural Compression)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data.pbr import MaterialSet

ARCH_COLORS = {
    "model_a_equal": "#7f7f7f",
    "model_a_prop": "#4C72B0",
    "model_b": "#55A868",
    "model_c": "#DD8452",
    "model_d": "#C44E52",
}

ARCH_LABELS = {
    "model_a_equal": "Model A (equal)",
    "model_a_prop": "Model A (prop)",
    "model_b": "Model B (shared grid)",
    "model_c": "Model C (shared MLP)",
    "model_d": "Model D (joint NTC)",
}

BASELINE_COLORS = {
    "bcn_high": "#1f77b4",
    "bcn_medium": "#17becf",
    "bcn_packed": "#9467bd",
    "pca_linear_u8": "#8c564b",
    "pca_linear_u32": "#bcbd22",
    "grid_linear_multi": "#e377c2",
    "raw_uncompressed_u8": "#222222",
}


def _save(fig, path: str | Path, rect=(0.0, 0.0, 1.0, 0.95)) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _to_rgb_preview(mat: MaterialSet, map_name: str) -> Optional[np.ndarray]:
    m = next((x for x in mat.maps if x.name == map_name), None)
    if m is None:
        return None
    arr = np.clip(mat.tensor[..., m.start_ch : m.end_ch], 0.0, 1.0)
    if arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=-1)
    return arr[..., :3]


def plot_dataset_previews(
    materials: Sequence[MaterialSet],
    path: str | Path,
) -> Path:
    """Contact sheet of all materials (Real PBR + Synthetic Controls)."""
    n_mats = len(materials)
    cols = ["albedo", "normal", "roughness", "ao", "height", "metalness"]
    # For synthetic controls (attr_0..5), display first 5 attributes if standard names absent
    has_standard = any(any(m.name == "albedo" for m in mat.maps) for mat in materials)
    max_cols = 6 if has_standard else 6
    fig, axes = plt.subplots(n_mats, max_cols, figsize=(2.1 * max_cols, 1.9 * n_mats), squeeze=False)

    for r, mat in enumerate(materials):
        if mat.is_synthetic_control:
            # Show up to 6 scalar attributes
            for c_idx in range(max_cols):
                ax = axes[r, c_idx]
                if c_idx < len(mat.maps):
                    ms = mat.maps[c_idx]
                    sl = np.clip(mat.tensor[..., ms.start_ch], 0.0, 1.0)
                    ax.imshow(sl, cmap="viridis", vmin=0.0, vmax=1.0)
                    if r == 0 or materials[r - 1].is_synthetic_control is False:
                        ax.set_title(ms.name, fontsize=8)
                else:
                    ax.set_facecolor("#eeeeee")
                ax.set_xticks([])
                ax.set_yticks([])
        else:
            for c_idx, cname in enumerate(cols):
                ax = axes[r, c_idx]
                rgb = _to_rgb_preview(mat, cname)
                if rgb is not None:
                    ax.imshow(rgb)
                else:
                    ax.text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=8, color="#888888")
                    ax.set_facecolor("#f3f4f6")
                if r == 0:
                    ax.set_title(cname.capitalize(), fontsize=9, fontweight="bold")
                ax.set_xticks([])
                ax.set_yticks([])
        axes[r, 0].set_ylabel(
            f"{mat.name}\n({mat.category}, {mat.num_channels}ch)",
            fontsize=7.5,
            rotation=0,
            ha="right",
            va="center",
            labelpad=6,
        )

    fig.suptitle("EXP-003 PBR Material Dataset & Synthetic Controls (256x256, Unified NormalGL)", fontsize=12)
    return _save(fig, path, rect=(0.08, 0.0, 1.0, 0.96))


def plot_distributions_and_pca(
    stats_by_name: Mapping[str, Dict[str, Any]],
    materials: Mapping[str, MaterialSet],
    path: str | Path,
) -> Path:
    """Histograms of selected real materials + SVD cumulative explained variance + rank-k PSNR."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))

    # Panel (0,0): Channel distributions for stone_paving070 (preserving physical [0,1] range)
    ax = axes[0, 0]
    rep = "stone_paving070" if "stone_paving070" in stats_by_name else next(iter(stats_by_name))
    st = stats_by_name[rep]
    hists = np.asarray(st["histograms"], dtype=float)
    centers = np.linspace(1.0 / 64.0, 1.0 - 1.0 / 64.0, 32)
    mat = materials[rep]
    for i, ch_name in enumerate(mat.channel_names):
        if i in (0, 3, 5, 6, 7, 8) or i < 6:
            ax.plot(centers, hists[i], lw=1.4, label=ch_name)
    ax.set_title(f"{rep}: Channel Histograms (Physical [0, 1], No Min-Max Stretch)", fontsize=9.5)
    ax.set_xlabel("Physical Channel Value")
    ax.set_ylabel("Pixel Fraction")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)

    # Panel (0,1): Dynamic range & std across all materials
    ax = axes[0, 1]
    names = list(stats_by_name.keys())
    x = np.arange(len(names))
    rank95_raw = [stats_by_name[n]["summary"]["pca_eff_rank_95_raw"] for n in names]
    rank95_std = [stats_by_name[n]["summary"]["pca_eff_rank_95_std"] for n in names]
    n_chs = [stats_by_name[n]["summary"]["num_channels"] for n in names]
    w = 0.28
    ax.bar(x - w, n_chs, width=w, color="#cfd8dc", label="Total Channels C")
    ax.bar(x, rank95_raw, width=w, color="#4C72B0", label="PCA 95% Rank (Centered)")
    ax.bar(x + w, rank95_std, width=w, color="#DD8452", label="PCA 95% Rank (Standardized)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=32, ha="right", fontsize=7.5)
    ax.set_ylabel("Effective Rank / Channels")
    ax.set_title("Effective Linear Dimensionality for 95% Variance", fontsize=9.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5)

    # Panel (1,0): SVD Cumulative Explained Variance curves (standardized)
    ax = axes[1, 0]
    for n in names:
        cev = np.asarray(stats_by_name[n]["svd_std"]["cev"], dtype=float)
        ks = np.arange(1, len(cev) + 1)
        is_ctrl = n.startswith("ctrl_")
        ax.plot(ks, cev * 100.0, "--" if is_ctrl else "-o", ms=3, lw=1.5, label=n)
    ax.axhline(95.0, color="#666666", ls=":", lw=1.0)
    ax.set_xlabel("Number of Principal Components k")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_title("Standardized PCA Cumulative Explained Variance", fontsize=9.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.5, ncol=2)

    # Panel (1,1): Linear PCA Reconstruction PSNR vs k
    ax = axes[1, 1]
    for n in names:
        rdict = stats_by_name[n]["svd_raw"]["recon_psnr"]
        ks = sorted(int(k) for k in rdict.keys())
        ps = [min(float(rdict[k] if k in rdict else rdict[str(k)]), 65.0) for k in ks]
        is_ctrl = n.startswith("ctrl_")
        ax.plot(ks, ps, "--" if is_ctrl else "-s", ms=3, lw=1.5, label=n)
    ax.set_xlabel("Subspace Rank k")
    ax.set_ylabel("Linear PCA Reconstruction PSNR (dB, capped@65)")
    ax.set_title("Linear Rank-k Reconstruction Quality (No Spatial Downsampling)", fontsize=9.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.5, ncol=2)

    fig.suptitle("EXP-003 §3: Channel Distributions, PCA/SVD Rank & Explained Variance", fontsize=12)
    return _save(fig, path)


def plot_correlation_matrices(
    stats_by_name: Mapping[str, Dict[str, Any]],
    materials: Mapping[str, MaterialSet],
    path: str | Path,
) -> Path:
    """Compare Pearson |r|, Mutual Information (bits), and Sobel Gradient |r| on key materials."""
    focus = [
        n
        for n in ("stone_paving070", "composite_planks037a", "ctrl_high_corr", "ctrl_nonlinear_rel", "ctrl_indep_matched")
        if n in stats_by_name
    ]
    nrows = len(focus)
    fig, axes = plt.subplots(nrows, 3, figsize=(12.2, 3.3 * nrows), squeeze=False)

    for r, name in enumerate(focus):
        st = stats_by_name[name]
        cnames = materials[name].channel_names
        mats_info = [
            (np.abs(np.asarray(st["pearson"], dtype=float)), "Pearson |r|", "Blues", 0.0, 1.0),
            (np.asarray(st["mi_bits"], dtype=float), "Mutual Info (bits, MM)", "Oranges", 0.0, max(2.5, float(np.max(st["mi_bits"])))),
            (np.abs(np.asarray(st["grad_pearson"], dtype=float)), "Sobel Gradient |r|", "Greens", 0.0, 1.0),
        ]
        for c_idx, (m2d, title, cmap, vmin, vmax) in enumerate(mats_info):
            ax = axes[r, c_idx]
            im = ax.imshow(m2d, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_xticks(range(len(cnames)))
            ax.set_yticks(range(len(cnames)))
            ax.set_xticklabels(cnames, rotation=45, ha="right", fontsize=6.5)
            ax.set_yticklabels(cnames, fontsize=6.5)
            if r == 0:
                ax.set_title(title, fontsize=10, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(name, fontsize=8.5, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    fig.suptitle("EXP-003 §3: Linear (Pearson) vs Nonlinear (MI) vs Local Spatial Gradient Correlations", fontsize=12)
    return _save(fig, path)


def plot_spectra_and_mi_sensitivity(
    stats_by_name: Mapping[str, Dict[str, Any]],
    materials: Mapping[str, MaterialSet],
    path: str | Path,
) -> Path:
    """2D radial PSDs, cross-map coherence vs Pearson, and MI discretization sensitivity."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))

    # (0,0) Radial PSD per map on stone_paving070
    ax = axes[0, 0]
    rep = "stone_paving070" if "stone_paving070" in stats_by_name else next(iter(stats_by_name))
    st = stats_by_name[rep]
    freqs = np.asarray(st["spectrum"]["radial_centers"], dtype=float)
    psds = np.asarray(st["spectrum"]["radial_psds"], dtype=float)
    mat = materials[rep]
    for mspec in mat.maps:
        mean_psd = psds[mspec.start_ch : mspec.end_ch].mean(axis=0)
        ax.loglog(freqs[1:], np.maximum(mean_psd[1:], 1e-12), lw=1.6, label=mspec.name)
    ax.set_xlabel("Spatial Frequency Radius (cycles / image)")
    ax.set_ylabel("Mean 2D Power Spectral Density")
    ax.set_title(f"{rep}: 2D Radial PSD by Material Map", fontsize=9.5)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8)

    # (0,1) High-freq >16 cpi share across real materials
    ax = axes[0, 1]
    reals = [n for n in stats_by_name if not n.startswith("ctrl_")]
    y_pos = np.arange(len(reals))
    hf16 = [stats_by_name[n]["summary"]["mean_hf16_share"] * 100.0 for n in reals]
    hf32 = [stats_by_name[n]["summary"]["mean_hf32_share"] * 100.0 for n in reals]
    ax.barh(y_pos - 0.18, hf16, height=0.35, color="#4C72B0", label=">16 cpi energy (%)")
    ax.barh(y_pos + 0.18, hf32, height=0.35, color="#C44E52", label=">32 cpi energy (%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(reals, fontsize=8)
    ax.set_xlabel("High-Frequency Energy Share (%)")
    ax.set_title("Spatial Complexity (High-Frequency Spectrum Share)", fontsize=9.5)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8)

    # (1,0) Cross-map metrics comparison across all 12 materials
    ax = axes[1, 0]
    names = list(stats_by_name.keys())
    x = np.arange(len(names))
    r_cross = [stats_by_name[n]["summary"]["mean_abs_pearson_cross_map"] for n in names]
    g_cross = [stats_by_name[n]["summary"]["mean_grad_pearson_cross_map"] for n in names]
    coh_cross = [stats_by_name[n]["summary"]["mean_spectral_coherence_cross_map"] for n in names]
    ax.plot(x, r_cross, "-o", label="Mean |Pearson r| (cross-map)")
    ax.plot(x, g_cross, "-s", label="Mean |Grad r| (cross-map)")
    ax.plot(x, coh_cross, "-^", label="Mean Spectral Coherence")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7.2)
    ax.set_ylabel("Correlation / Coherence [0, 1]")
    ax.set_title("Cross-Map Linear vs Local Gradient vs Spectral Coherence", fontsize=9.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)

    # (1,1) MI binning sensitivity & KSG comparison
    ax = axes[1, 1]
    b32 = [next(d["mean_cross_mi_bits"] for d in stats_by_name[n]["mi_sensitivity"] if d["bins"] == 32) for n in names]
    b64 = [next(d["mean_cross_mi_bits"] for d in stats_by_name[n]["mi_sensitivity"] if d["bins"] == 64) for n in names]
    b128 = [next(d["mean_cross_mi_bits"] for d in stats_by_name[n]["mi_sensitivity"] if d["bins"] == 128) for n in names]
    ksg = [stats_by_name[n]["summary"]["mean_ksg_mi_bits_sample"] for n in names]
    ax.plot(x, b32, "-o", ms=4, label="Hist MI (32 bins, MM)")
    ax.plot(x, b64, "-s", ms=4, label="Hist MI (64 bins, MM)")
    ax.plot(x, b128, "-^", ms=4, label="Hist MI (128 bins, MM)")
    ax.plot(x, ksg, "--d", ms=4, color="#222222", label="KSG kNN (k=5, top-6 pairs)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7.2)
    ax.set_ylabel("Mutual Information (bits)")
    ax.set_title("MI Estimator Sensitivity (Discretization Bins vs KSG kNN)", fontsize=9.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)

    fig.suptitle("EXP-003 §3: 2D Frequency Spectra, Cross-Spectral Coherence & MI Verification", fontsize=12)
    return _save(fig, path)


def plot_rd_curves_multi_metric(
    neural_summary: pd.DataFrame,
    baselines_df: pd.DataFrame,
    materials: Sequence[str],
    path: str | Path,
) -> Path:
    """EXP-003-A: RD curves across architectures & baselines on multi-semantic metrics."""
    metric_rows = [
        ("channel_weighted_psnr", "Channel-Weighted PSNR (dB)", "higher"),
        ("albedo_psnr", "Albedo PSNR (dB)", "higher"),
        ("normal_ang_mean_deg", "Normal Mean Angular Err (deg)", "lower"),
        ("roughness_psnr", "Roughness PSNR (dB)", "higher"),
    ]
    nrows = len(metric_rows)
    ncols = len(materials)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.7 * ncols, 3.0 * nrows), squeeze=False)

    for c_idx, mat_name in enumerate(materials):
        neu_m = neural_summary[neural_summary["material"] == mat_name]
        bas_m = baselines_df[baselines_df["material"] == mat_name]
        for r_idx, (col, ylabel, _) in enumerate(metric_rows):
            ax = axes[r_idx, c_idx]
            mean_col = f"{col}_mean" if f"{col}_mean" in neu_m.columns else col
            std_col = f"{col}_std" if f"{col}_std" in neu_m.columns else None
            if mean_col not in neu_m.columns and col not in bas_m.columns:
                continue
            # Baselines
            for codec in ("bcn_high", "bcn_medium", "bcn_packed", "pca_linear_u8", "grid_linear_multi"):
                sub = bas_m[bas_m["codec"] == codec].sort_values("bpp_total")
                if sub.empty or col not in sub.columns:
                    continue
                vals = sub[col].to_numpy(dtype=float)
                if np.all(np.isnan(vals)):
                    continue
                if codec.startswith("bcn_"):
                    ax.scatter(
                        sub["bpp_total"],
                        vals,
                        marker="D",
                        s=38,
                        color=BASELINE_COLORS[codec],
                        edgecolor="black",
                        linewidth=0.5,
                        zorder=5,
                        label=codec if (r_idx == 0 and c_idx == 0) else None,
                    )
                else:
                    ax.plot(
                        sub["bpp_total"],
                        vals,
                        "--",
                        lw=1.3,
                        color=BASELINE_COLORS[codec],
                        alpha=0.85,
                        label=codec if (r_idx == 0 and c_idx == 0) else None,
                    )
            # Neural architectures
            if mean_col in neu_m.columns:
                for arch in ("model_a_equal", "model_a_prop", "model_b", "model_c", "model_d"):
                    sub = neu_m[neu_m["model"] == arch].sort_values("bpp_actual_mean")
                    if sub.empty:
                        continue
                    y = sub[mean_col].to_numpy(dtype=float)
                    yerr = sub[std_col].fillna(0.0).to_numpy(dtype=float) if std_col else None
                    ax.errorbar(
                        sub["bpp_actual_mean"],
                        y,
                        yerr=yerr,
                        fmt="-o",
                        ms=4,
                        capsize=2,
                        lw=1.6,
                        color=ARCH_COLORS[arch],
                        label=ARCH_LABELS[arch] if (r_idx == 0 and c_idx == 0) else None,
                    )
            ax.set_xscale("log", base=2)
            ax.grid(alpha=0.25, which="both")
            if r_idx == 0:
                ax.set_title(mat_name, fontsize=9.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(ylabel, fontsize=8)
            if r_idx == nrows - 1:
                ax.set_xlabel("Actual Payload Rate (bpp, total)", fontsize=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=5, fontsize=7.5)
    fig.suptitle("EXP-003-A: Multi-Semantic Rate-Distortion Curves (Neural Models vs Traditional Baselines)", fontsize=12, y=0.99)
    return _save(fig, path, rect=(0.0, 0.0, 1.0, 0.91))


def plot_factorial_decomposition(
    factorial_df: pd.DataFrame,
    path: str | Path,
) -> Path:
    """2x2 Factorial decomposition: Grid sharing vs MLP sharing vs Joint gain across budgets."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    budgets = sorted(factorial_df["target_bpp"].unique())
    x = np.arange(len(budgets))

    # Panel 0: Overall channel PSNR deltas vs Model A_prop
    ax = axes[0]
    grp = factorial_df.groupby("target_bpp", as_index=False).mean(numeric_only=True)
    ax.plot(x, grp["delta_b_vs_aprop"], "-o", color="#55A868", lw=2, label="Grid Sharing (B - A_prop)")
    ax.plot(x, grp["delta_c_vs_aprop"], "-s", color="#DD8452", lw=2, label="MLP Sharing (C - A_prop)")
    ax.plot(x, grp["delta_d_vs_aprop"], "-^", color="#C44E52", lw=2.2, label="Joint NTC (D - A_prop)")
    ax.plot(x, grp["delta_aprop_vs_aequal"], "--d", color="#4C72B0", lw=1.5, label="Budget Alloc (A_prop - A_equal)")
    ax.axhline(0.0, color="#333333", lw=1.0, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b:g}" for b in budgets])
    ax.set_xlabel("Target Budget (bpp)")
    ax.set_ylabel("Channel-Weighted PSNR Gain (dB)")
    ax.set_title("Factorial Gain vs Independent A_prop (Mean over RD Mats)", fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2)

    # Panel 1: Per-material Joint Gain (D - A_prop) across budgets
    ax = axes[1]
    for mat_name in sorted(factorial_df["material"].unique()):
        sub = factorial_df[factorial_df["material"] == mat_name].sort_values("target_bpp")
        ax.plot(range(len(sub)), sub["delta_d_vs_aprop"], "-o", lw=1.6, label=mat_name)
    ax.axhline(0.0, color="#333333", lw=1.0, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b:g}" for b in budgets])
    ax.set_xlabel("Target Budget (bpp)")
    ax.set_ylabel("Delta PSNR: Model D - Model A_prop (dB)")
    ax.set_title("Per-Material Joint Representation Gain", fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2)

    # Panel 2: Per-semantic map delta at 8.0 bpp (Model D - Model A_prop)
    ax = axes[2]
    at8 = factorial_df[np.isclose(factorial_df["target_bpp"], 8.0)]
    if at8.empty:
        at8 = factorial_df
    mats = list(at8["material"])
    y = np.arange(len(mats))
    h = 0.25
    ax.barh(y - h, at8["delta_d_albedo_psnr"], height=h, color="#4C72B0", label="Albedo dPSNR")
    ax.barh(y, -at8["delta_d_normal_ang_deg"], height=h, color="#55A868", label="Normal (-dDeg)")
    ax.barh(y + h, at8["delta_d_roughness_psnr"], height=h, color="#DD8452", label="Roughness dPSNR")
    ax.axvline(0.0, color="#333333", lw=1.0, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels(mats, fontsize=7.5)
    ax.set_xlabel("Improvement (Positive = Model D better)")
    ax.set_title("Per-Map Trade-off at 8.0 bpp (D vs A_prop)", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=7.2)

    fig.suptitle("EXP-003-A: Isolating Feature Grid Sharing vs MLP Weight Sharing", fontsize=12)
    return _save(fig, path)


def plot_correlation_vs_gain(
    corr_gain_df: pd.DataFrame,
    path: str | Path,
) -> Path:
    """EXP-003-B: Statistical descriptors vs joint compression gain across real & control sets."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
    predictors = [
        ("mean_abs_pearson_cross_map", "Mean Cross-Map |Pearson r|"),
        ("mean_mi_bits_cross_map", "Mean Cross-Map Mutual Information (bits)"),
        ("mean_grad_pearson_cross_map", "Mean Cross-Map Sobel Gradient |r|"),
        ("pca_cev_std_k3", "PCA Cumulative Variance @ k=3 (Standardized)"),
    ]
    sub8 = corr_gain_df[np.isclose(corr_gain_df["target_bpp"], 8.0)].copy()
    if sub8.empty:
        sub8 = corr_gain_df.copy()

    for ax, (col, xlabel) in zip(axes.ravel(), predictors):
        reals = sub8[~sub8["is_synthetic_control"]]
        ctrls = sub8[sub8["is_synthetic_control"]]
        ax.scatter(
            reals[col],
            reals["delta_d_vs_aprop"],
            s=65,
            c="#4C72B0",
            edgecolor="black",
            lw=0.6,
            label="Real PBR (9)",
            zorder=4,
        )
        ax.scatter(
            ctrls[col],
            ctrls["delta_d_vs_aprop"],
            s=95,
            marker="^",
            c="#C44E52",
            edgecolor="black",
            lw=0.6,
            label="Synthetic Controls (3)",
            zorder=5,
        )
        for _, row in sub8.iterrows():
            ax.annotate(
                row["material"],
                (row[col], row["delta_d_vs_aprop"]),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=6.5,
                alpha=0.85,
            )
        ax.axhline(0.0, color="#555555", ls=":", lw=1.0)
        # Fit simple linear correlation on real + all for diagnostic annotation
        if len(sub8) >= 3 and np.std(sub8[col]) > 1e-9:
            r_all = float(np.corrcoef(sub8[col], sub8["delta_d_vs_aprop"])[0, 1])
            r_real = float(np.corrcoef(reals[col], reals["delta_d_vs_aprop"])[0, 1]) if len(reals) >= 3 and np.std(reals[col]) > 1e-9 else float("nan")
            ax.set_title(f"r_all = {r_all:+.2f} | r_real = {r_real:+.2f}", fontsize=9.5)
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.set_ylabel("Joint Gain: Model D - Model A_prop (dB @ 8 bpp)", fontsize=8)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5)

    fig.suptitle("EXP-003-B: Does Channel Statistical Correlation Predict Joint Compression Gain?", fontsize=12)
    return _save(fig, path)


def plot_gradient_competition_and_loss_ablation(
    grad_records: Sequence[Dict[str, Any]],
    loss_ablation_df: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Visualize gradient norms/cosine similarity on shared params & loss weighting ablation."""
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))

    # Panel 0: Per-map gradient norm on Model D (stone_paving070 @ 8 bpp)
    ax = axes[0]
    rec = next((r for r in grad_records if r["material"] == "stone_paving070" and r["model"] == "model_d"), grad_records[0] if grad_records else None)
    if rec and rec.get("grad_diagnostics"):
        gd = rec["grad_diagnostics"]
        maps = gd["map_names"]
        g_grid = [gd["per_map"][m]["grad_norm_grid"] for m in maps]
        g_head = [gd["per_map"][m]["grad_norm_head"] for m in maps]
        x = np.arange(len(maps))
        ax.bar(x - 0.18, g_grid, width=0.35, color="#4C72B0", label="Shared Grid ||grad||")
        ax.bar(x + 0.18, g_head, width=0.35, color="#C44E52", label="Shared MLP ||grad||")
        ax.set_xticks(x)
        ax.set_xticklabels(maps, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Gradient L2 Norm at End of Training")
        ax.set_title(f"{rec['material']} Model D: Per-Map Gradient Scale", fontsize=9)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7.5)

        # Panel 1: Pairwise gradient cosine similarity matrix on shared MLP
        ax2 = axes[1]
        cmat = np.asarray(gd["head_grad_cosine_matrix"], dtype=float)
        im = ax2.imshow(cmat, cmap="coolwarm", vmin=-1.0, vmax=1.0)
        ax2.set_xticks(range(len(maps)))
        ax2.set_yticks(range(len(maps)))
        ax2.set_xticklabels(maps, rotation=25, ha="right", fontsize=8)
        ax2.set_yticklabels(maps, fontsize=8)
        for i in range(len(maps)):
            for j in range(len(maps)):
                ax2.text(j, i, f"{cmat[i, j]:+.2f}", ha="center", va="center", fontsize=7.5)
        ax2.set_title("Shared MLP Pairwise Gradient Cosine", fontsize=9)
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)

    # Panel 2: Loss scheme ablation (uniform_channel vs equal_map)
    ax3 = axes[2]
    if not loss_ablation_df.empty:
        piv = loss_ablation_df.groupby(["loss_scheme", "model"], as_index=False).mean(numeric_only=True)
        models = ["model_a_prop", "model_b", "model_d"]
        x = np.arange(len(models))
        u_alb = [piv[(piv["loss_scheme"] == "uniform_channel") & (piv["model"] == m)]["albedo_psnr"].mean() for m in models]
        e_alb = [piv[(piv["loss_scheme"] == "equal_map") & (piv["model"] == m)]["albedo_psnr"].mean() for m in models]
        u_rgh = [piv[(piv["loss_scheme"] == "uniform_channel") & (piv["model"] == m)]["roughness_psnr"].mean() for m in models]
        e_rgh = [piv[(piv["loss_scheme"] == "equal_map") & (piv["model"] == m)]["roughness_psnr"].mean() for m in models]
        ax3.plot(x, u_alb, "-o", color="#4C72B0", label="Albedo (uniform_ch)")
        ax3.plot(x, e_alb, "--o", color="#4C72B0", label="Albedo (equal_map)")
        ax3.plot(x, u_rgh, "-s", color="#DD8452", label="Roughness (uniform_ch)")
        ax3.plot(x, e_rgh, "--s", color="#DD8452", label="Roughness (equal_map)")
        ax3.set_xticks(x)
        ax3.set_xticklabels(["A_prop", "B", "D"])
        ax3.set_ylabel("PSNR (dB)")
        ax3.set_title("Loss Weighting Ablation (8.0 bpp)", fontsize=9)
        ax3.grid(alpha=0.25)
        ax3.legend(fontsize=7)

    fig.suptitle("EXP-003 §7: Multi-Channel Gradient Competition & Loss Weighting Ablation", fontsize=12)
    return _save(fig, path)


def plot_reconstructions_and_errors(
    mat: MaterialSet,
    recons: Mapping[str, np.ndarray],
    path: str | Path,
) -> Path:
    """Visual comparison of GT vs BCn vs Model A/B/C/D and per-channel error heatmaps."""
    methods = [m for m in ("gt", "bcn_medium", "model_a_prop", "model_b", "model_c", "model_d") if m in recons]
    ncols = len(methods)
    # Rows: Albedo RGB, Albedo Err (5x), Normal RGB, Normal Angular Err (deg), Roughness, Roughness Err (5x)
    fig, axes = plt.subplots(6, ncols, figsize=(2.35 * ncols, 12.2), squeeze=False)
    gt = mat.tensor
    alb_m = next((m for m in mat.maps if m.name == "albedo"), None)
    nrm_m = next((m for m in mat.maps if m.name == "normal"), None)
    rgh_m = next((m for m in mat.maps if m.name == "roughness"), None)

    for c_idx, meth in enumerate(methods):
        rec = recons[meth]
        axes[0, c_idx].set_title(meth, fontsize=9, fontweight="bold")
        if alb_m is not None:
            gt_a = gt[..., alb_m.start_ch : alb_m.end_ch]
            pr_a = np.clip(rec[..., alb_m.start_ch : alb_m.end_ch], 0.0, 1.0)
            axes[0, c_idx].imshow(pr_a)
            err_a = np.mean(np.abs(gt_a - pr_a), axis=-1)
            axes[1, c_idx].imshow(err_a, cmap="inferno", vmin=0.0, vmax=0.12)
        if nrm_m is not None:
            gt_n = gt[..., nrm_m.start_ch : nrm_m.end_ch] * 2.0 - 1.0
            pr_n_raw = rec[..., nrm_m.start_ch : nrm_m.end_ch] * 2.0 - 1.0
            pr_n = pr_n_raw / np.maximum(np.linalg.norm(pr_n_raw, axis=-1, keepdims=True), 1e-8)
            gt_n = gt_n / np.maximum(np.linalg.norm(gt_n, axis=-1, keepdims=True), 1e-8)
            axes[2, c_idx].imshow(np.clip((pr_n + 1.0) * 0.5, 0.0, 1.0))
            ang = np.degrees(np.arccos(np.clip(np.sum(gt_n * pr_n, axis=-1), -1.0, 1.0)))
            axes[3, c_idx].imshow(ang, cmap="magma", vmin=0.0, vmax=15.0)
        if rgh_m is not None:
            gt_r = gt[..., rgh_m.start_ch]
            pr_r = np.clip(rec[..., rgh_m.start_ch], 0.0, 1.0)
            axes[4, c_idx].imshow(pr_r, cmap="gray", vmin=0.0, vmax=1.0)
            axes[5, c_idx].imshow(np.abs(gt_r - pr_r), cmap="inferno", vmin=0.0, vmax=0.12)
        for r_idx in range(6):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    row_labels = ["Albedo", "|Albedo Err|\n[0..0.12]", "NormalGL", "Normal Ang Err\n[0..15 deg]", "Roughness", "|Rough Err|\n[0..0.12]"]
    for r_idx, rlab in enumerate(row_labels):
        axes[r_idx, 0].set_ylabel(rlab, fontsize=8, rotation=0, ha="right", va="center", labelpad=5)

    fig.suptitle(f"EXP-003 Reconstructions & Per-Map Error Heatmaps ({mat.name} @ 8.0 bpp neural)", fontsize=12)
    return _save(fig, path, rect=(0.08, 0.0, 1.0, 0.96))


def plot_long_and_512_spot(
    long_df: pd.DataFrame,
    spot_df: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Plot 3x extended training verification and 256^2 vs 512^2 spot comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    ax = axes[0]
    if not long_df.empty:
        labels = [f"{r['material']}\n{r['model']}" for _, r in long_df.iterrows()]
        x = np.arange(len(labels))
        w = 0.35
        ax.bar(x - w / 2, long_df["psnr_1x"], width=w, color="#4C72B0", label="Standard (1x steps)")
        ax.bar(x + w / 2, long_df["psnr_3x"], width=w, color="#C44E52", label="Extended (3x steps)")
        for i, d in enumerate(long_df["delta_psnr"]):
            ax.text(i, max(long_df["psnr_1x"].iloc[i], long_df["psnr_3x"].iloc[i]) + 0.3, f"{d:+.2f}", ha="center", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.5)
        ax.set_ylabel("Channel-Weighted PSNR (dB)")
        ax.set_title("Extended Training Check (1x vs 3x Steps @ 8.0 bpp)", fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)

    ax = axes[1]
    if not spot_df.empty:
        labels = [f"{r['material']}\n{r['model']}" for _, r in spot_df.iterrows()]
        x = np.arange(len(labels))
        w = 0.35
        ax.bar(x - w / 2, spot_df["psnr_256"], width=w, color="#55A868", label="256x256 (8.0 bpp)")
        ax.bar(x + w / 2, spot_df["psnr_512"], width=w, color="#DD8452", label="512x512 (8.0 bpp)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.5)
        ax.set_ylabel("Channel-Weighted PSNR (dB)")
        ax.set_title("Resolution Spot Verification (256^2 vs 512^2 @ 8.0 bpp)", fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("EXP-003 §2 & §6: Convergence Duration & 512x512 Resolution Verification", fontsize=12)
    return _save(fig, path)


def plot_exp003c_trace(
    mat: MaterialSet,
    trace: Dict[str, Any],
    path: str | Path,
) -> Path:
    """Visualize EXP-003-C single-pixel training iteration dataflow & parameter updates."""
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2))
    sp = trace["sample_pixel"]
    px, py = sp["px"], sp["py"]

    # (0,0) Sample pixel location on Albedo
    ax = axes[0, 0]
    alb = _to_rgb_preview(mat, "albedo")
    if alb is not None:
        ax.imshow(alb)
    ax.scatter([px], [py], s=110, marker="+", color="#00ffff", lw=2)
    ax.set_title(f"1. Sample Pixel ({px}, {py}), UV=({sp['u']:.4f}, {sp['v']:.4f})", fontsize=9.5)
    ax.set_xticks([])
    ax.set_yticks([])

    # (0,1) Target vs Pred Before vs Pred After across channels
    ax = axes[0, 1]
    cnames = trace["channel_names"]
    x = np.arange(len(cnames))
    tgt = np.asarray(trace["step_1_target_channels"])
    p_bef = np.asarray(trace["step_7_pred_before"])
    p_aft = np.asarray(trace["step_11_pred_after"])
    ax.plot(x, tgt, "ko-", lw=1.5, ms=5, label="Target GT")
    ax.plot(x, p_bef, "b^--", lw=1.3, ms=5, label="Pred Before Step")
    ax.plot(x, p_aft, "rs:", lw=1.3, ms=5, label="Pred After 1 Adam Step")
    ax.set_xticks(x)
    ax.set_xticklabels(cnames, rotation=30, ha="right", fontsize=7.5)
    ax.set_ylabel("Channel Value")
    ax.set_title(f"7 & 11. Prediction Update (Loss {trace['step_8_total_loss_before']:.5f} -> {trace['step_11_total_loss_after']:.5f})", fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)

    # (1,0) Per-map latent gradients dL_map / dz (shows shared feature interaction!)
    ax = axes[1, 0]
    gz_maps = trace["step_9_grad_latent_by_map"]
    z_dim = len(trace["step_5_interpolated_latent"])
    zx = np.arange(z_dim)
    for mname, vec in gz_maps.items():
        ax.plot(zx, vec, "-o", ms=3.5, lw=1.3, label=mname)
    ax.axhline(0.0, color="#333333", lw=0.8, ls=":")
    ax.set_xlabel("Latent Vector Dimension d")
    ax.set_ylabel("dL_map / dz_d")
    ax.set_title("9. Per-Map Gradients Backpropagating into Shared Latent Vector z", fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)

    # (1,1) Bilinear weights & corner gradient norms (finest level) — proves dL/dG_ij = w_ij * dL/dz
    ax = axes[1, 1]
    finest = trace["step_2_to_4_grid_levels"][-1]
    wdict = finest["bilinear_weights"]
    cgrads = finest["corner_gradients"]
    deltas = finest["corner_deltas"]
    corners = ["v00", "v10", "v01", "v11"]
    wvals = [wdict[f"w{c[1:]}"] for c in corners]
    gnorms = [float(np.linalg.norm(cgrads[f"g{c[1:]}"])) for c in corners]
    dnorm = float(np.linalg.norm(deltas["v00"]))
    cx = np.arange(4)
    ax.bar(cx - 0.18, wvals, width=0.35, color="#4C72B0", label="Bilinear Weight w_ij")
    ax2 = ax.twinx()
    ax2.bar(cx + 0.18, gnorms, width=0.35, color="#C44E52", label="||dL/dG_ij||_2")
    ax.set_xticks(cx)
    ax.set_xticklabels([f"{c}\n({finest['corners']['i' + c[1] + 'x']},{finest['corners']['i' + c[2] + 'y']})" for c in corners], fontsize=8)
    ax.set_ylabel("Bilinear Interpolation Weight", color="#4C72B0")
    ax2.set_ylabel("Corner Gradient Norm ||dL/dG_ij||_2", color="#C44E52")
    ax.set_title(f"4 & 10. Finest Grid (Res={finest['resolution']}) Weights vs ||Grad|| (Adam Δ={dnorm:.4f})", fontsize=8.8)
    ax.grid(axis="y", alpha=0.2)

    fig.suptitle("EXP-003-C: Exact Single-Iteration Forward, Loss, Autodiff & Adam Update Trace", fontsize=12)
    return _save(fig, path)


def plot_synthetic_controls_rd(
    neural_summary: pd.DataFrame,
    baselines_df: pd.DataFrame,
    controls: Sequence[str],
    path: str | Path,
) -> Path:
    """EXP-003-B: Rate-distortion comparison on the 3 synthetic control groups."""
    fig, axes = plt.subplots(2, len(controls), figsize=(4.2 * len(controls), 6.2), squeeze=False)
    metric_rows = [
        ("channel_weighted_psnr", "Channel-Weighted PSNR (dB)"),
        ("albedo_psnr", "Base Albedo PSNR (dB)"),
    ]
    for c_idx, mat_name in enumerate(controls):
        neu_m = neural_summary[neural_summary["material"] == mat_name]
        bas_m = baselines_df[baselines_df["material"] == mat_name]
        for r_idx, (col, ylabel) in enumerate(metric_rows):
            ax = axes[r_idx, c_idx]
            for codec in ("pca_linear_u8", "grid_linear_multi"):
                sub = bas_m[bas_m["codec"] == codec].sort_values("bpp_total")
                if not sub.empty and col in sub.columns:
                    ax.plot(sub["bpp_total"], sub[col], "--", lw=1.3, color=BASELINE_COLORS[codec], label=codec if (r_idx == 0 and c_idx == 0) else None)
            mean_col = f"{col}_mean"
            std_col = f"{col}_std"
            for arch in ("model_a_equal", "model_a_prop", "model_b", "model_c", "model_d"):
                sub = neu_m[neu_m["model"] == arch].sort_values("bpp_actual_mean")
                if sub.empty or mean_col not in sub.columns:
                    continue
                ax.errorbar(
                    sub["bpp_actual_mean"],
                    sub[mean_col],
                    yerr=sub[std_col].fillna(0.0) if std_col in sub.columns else None,
                    fmt="-o", ms=4, capsize=2, lw=1.6,
                    color=ARCH_COLORS[arch],
                    label=ARCH_LABELS[arch] if (r_idx == 0 and c_idx == 0) else None,
                )
            ax.set_xscale("log", base=2)
            ax.grid(alpha=0.25, which="both")
            if r_idx == 0:
                ax.set_title(mat_name, fontsize=9.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(ylabel, fontsize=8.5)
            if r_idx == 1:
                ax.set_xlabel("Actual Payload Rate (bpp, total)", fontsize=8.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=4, fontsize=7.5)
    fig.suptitle("EXP-003-B: Synthetic Controls (High Linear Corr vs Pure Nonlinear MI vs Independent)", fontsize=11.5, y=0.99)
    return _save(fig, path, rect=(0.0, 0.0, 1.0, 0.90))
