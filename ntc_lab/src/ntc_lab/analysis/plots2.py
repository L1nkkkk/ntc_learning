"""Figures for EXP-002: codec vs neural RD, Pareto frontiers, ablation, band dynamics."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CODEC_COLORS = {
    "fourier_sparse": "#4C72B0",
    "dct_truncate": "#DD8452",
    "wavelet_haar": "#55A868",
    "wavelet_db2": "#64B5CD",
    "grid_bilinear": "#8172B3",
    "bc4": "#8C564B",
    "fourier_analytic": "#E377C2",
}

MODEL_COLORS = {
    "relu_mlp": "#4C72B0",
    "fourier_mlp": "#DD8452",
    "siren": "#55A868",
    "feature_grid": "#C44E52",
    "grid_single_highres": "#C44E52",
    "grid_single_channel": "#E17C7F",
    "grid_multires": "#8C564B",
    "grid_uv_pe": "#8172B3",
    "grid_fourier_pe": "#9467BD",
    "grid_sine_head": "#17BECF",
}


def _save(fig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _panels(n: int, width: float = 4.2, height: float = 3.4):
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, height * nrows), squeeze=False)
    return fig, axes.ravel()


def codec_vs_neural_rd(
    codec_df: pd.DataFrame,
    neural_df: pd.DataFrame,
    path: str | Path,
    x_codec: str = "bpp_total",
    x_neural: str = "bpp_actual",
) -> None:
    """PSNR vs bytes actually written, one panel per signal."""
    signals = sorted(codec_df["signal"].unique())
    fig, axes = _panels(len(signals))
    for ax, signal in zip(axes, signals):
        sub = codec_df[codec_df["signal"] == signal]
        for codec in sorted(sub["codec"].unique()):
            for bits, style in ((32, "-o"), (16, "--s")):
                m = sub[(sub["codec"] == codec) & (sub["bits"] == bits)].sort_values(x_codec)
                if m.empty:
                    continue
                ax.plot(
                    m[x_codec],
                    m["psnr"],
                    style,
                    ms=3.5,
                    lw=1.2,
                    color=CODEC_COLORS.get(codec),
                    label=codec if bits == 32 else None,
                    alpha=1.0 if bits == 32 else 0.55,
                )
        neu = neural_df[neural_df["signal"] == signal]
        for model in sorted(neu["model"].unique()):
            m = neu[neu["model"] == model]
            ax.errorbar(
                m[x_neural],
                m["psnr_mean"],
                yerr=m["psnr_std"].fillna(0.0) if "psnr_std" in m else None,
                fmt="*",
                ms=9,
                capsize=2,
                color=MODEL_COLORS.get(model),
                markeredgecolor="black",
                markeredgewidth=0.3,
                label=f"{model} (neural)",
                zorder=5,
            )
        ax.set_xscale("log", base=2)
        ax.set_xlabel("bits per pixel (actual payload, incl. header)")
        ax.set_ylabel("PSNR (dB)")
        ax.set_title(signal, fontsize=9)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=5.5, loc="lower right")
    for ax in axes[len(signals) :]:
        ax.axis("off")
    fig.suptitle("EXP-002: traditional codecs (lines, fp32 solid / int16 dashed) vs neural expressions (stars)")
    _save(fig, path)


def pareto_frontier(
    df: pd.DataFrame,
    path: str | Path,
    x_col: str = "bpp",
    y_col: str = "psnr",
    group_col: str = "method",
) -> None:
    """All measured points, the upper-left Pareto staircase, and failures marked with X."""
    signals = sorted(df["signal"].unique())
    fig, axes = _panels(len(signals))
    for ax, signal in zip(axes, signals):
        sub = df[df["signal"] == signal].copy()
        failures = sub[sub.get("status", "ok") != "ok"]
        sub = sub[sub.get("status", "ok") == "ok"]
        for method in sorted(sub[group_col].unique()):
            m = sub[sub[group_col] == method]
            color = CODEC_COLORS.get(method) or MODEL_COLORS.get(method) or "#777777"
            is_neural = method in MODEL_COLORS
            ax.scatter(
                m[x_col],
                m[y_col],
                s=60 if is_neural else 16,
                marker="*" if is_neural else "o",
                color=color,
                alpha=0.85,
                label=method,
                edgecolor="black" if is_neural else "none",
                linewidth=0.3,
                zorder=4 if is_neural else 2,
            )
        if len(failures):
            ax.scatter(
                failures[x_col],
                failures[y_col],
                marker="x",
                s=40,
                color="black",
                label="failed / diverged",
                zorder=5,
            )
        pts = sub[[x_col, y_col]].to_numpy(dtype=float)
        pts = pts[np.isfinite(pts).all(axis=1)]
        pts = pts[np.argsort(pts[:, 0])]
        frontier: List[Tuple[float, float]] = []
        best = -np.inf
        for x, y in pts:
            if y > best + 1e-9:
                frontier.append((x, y))
                best = y
        if frontier:
            fx, fy = zip(*frontier)
            ax.step(fx, fy, where="post", color="black", lw=1.4, label="Pareto frontier")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("bits per pixel (actual payload)")
        ax.set_ylabel("PSNR (dB)")
        ax.set_title(signal, fontsize=9)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=5.0, loc="lower right")
    for ax in axes[len(signals) :]:
        ax.axis("off")
    fig.suptitle("EXP-002: Pareto frontier over all measured methods (failures kept visible)")
    _save(fig, path)


def ablation_bars(df: pd.DataFrame, path: str | Path) -> None:
    """PSNR per grid variant per signal, with the realised configuration in the label."""
    signals = sorted(df["signal"].unique())
    variants = sorted(df["model"].unique())
    fig, axes = _panels(len(signals), width=4.6, height=3.4)
    for ax, signal in zip(axes, signals):
        sub = df[df["signal"] == signal]
        vals, errs, labels = [], [], []
        for v in variants:
            m = sub[sub["model"] == v]
            vals.append(float(m["psnr"].mean()))
            errs.append(float(m["psnr"].std(ddof=1)) if len(m) > 1 else 0.0)
            cfg = m["model_config"].iloc[0] if len(m) else {}
            labels.append(
                f"{v.replace('grid_', '')}\nL{cfg.get('levels', '?')} r{cfg.get('base_res', '?')}"
                f" C{cfg.get('channels', '?')} h{cfg.get('head_width', '?')}"
            )
        ax.bar(range(len(variants)), vals, yerr=errs, capsize=3,
               color=[MODEL_COLORS.get(v, "#888888") for v in variants])
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels(labels, fontsize=5.5)
        ax.set_ylabel("PSNR (dB)")
        ax.set_title(signal, fontsize=9)
        ax.grid(alpha=0.3, axis="y")
    for ax in axes[len(signals) :]:
        ax.axis("off")
    fig.suptitle("EXP-002: feature-grid capacity allocation at the same scalar budget (L=levels, r=base res, C=channels, h=head width)")
    _save(fig, path)


def band_dynamics(
    signal: str,
    model: str,
    band_df: pd.DataFrame,
    path: str | Path,
    gt_share: Mapping[str, float] | None = None,
) -> None:
    """Absolute per-band error energy, relative error (informative bands only), total MSE.

    The relative panel is restricted to bands whose target energy is at least 0.1% of
    the total: dividing by a ~zero band energy produces meaningless +250 dB curves
    that would hide the bands that actually matter.
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.2))
    bands = list(dict.fromkeys(band_df["band"].tolist()))
    cmap = plt.get_cmap("viridis", len(bands))
    last = band_df[band_df["step"] == band_df["step"].max()]
    gt = dict(zip(last["band"], last["gt_energy"]))
    total_gt = sum(gt.values()) or 1.0
    share = {b: float(gt.get(b, 0.0)) / total_gt for b in bands}

    for i, band in enumerate(bands):
        m = band_df[band_df["band"] == band].sort_values("step")
        ax1.semilogy(
            m["step"],
            np.maximum(m["err_energy"], 1e-12),
            color=cmap(i),
            lw=1.3,
            label=band,
        )
        if share[band] >= 1e-3:
            ax2.plot(
                m["step"],
                m["rel_db"],
                color=cmap(i),
                lw=1.4,
                label=f"{band} cpi ({100 * share[band]:.1f}% of gt energy)",
            )
    ax1.set_xlabel("training step")
    ax1.set_ylabel("absolute error energy (log)")
    ax1.set_title("per-band absolute error energy")
    ax1.grid(alpha=0.3, which="both")
    ax1.legend(fontsize=5.8, ncol=2)

    ax2.set_xlabel("training step")
    ax2.set_ylabel("10 log10(E_err / E_gt)  (dB)")
    ax2.set_title("relative error, bands with >=0.1% target energy")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=6)

    curve = band_df.groupby("step", as_index=False)["mse"].first()
    ax3.semilogy(curve["step"], np.maximum(curve["mse"], 1e-12), color="#333333", lw=1.5)
    ax3.set_xlabel("training step")
    ax3.set_ylabel("total MSE (log)")
    ax3.set_title("total reconstruction MSE")
    ax3.grid(alpha=0.3, which="both")
    fig.suptitle(f"EXP-002: spectral learning dynamics, {signal} / {model}")
    _save(fig, path)


def texture_panels(
    signal: str,
    gt: np.ndarray,
    items: Sequence[Tuple[str, np.ndarray]],
    path: str | Path,
    psnrs: Sequence[float] | None = None,
) -> None:
    """Ground truth, reconstructions and |error| heat maps for one texture."""
    n = len(items)
    fig, axes = plt.subplots(2, n + 1, figsize=(2.9 * (n + 1), 5.8), squeeze=False)
    axes[0][0].imshow(gt, cmap="gray", vmin=0, vmax=1)
    axes[0][0].set_title("ground truth", fontsize=8)
    axes[1][0].axis("off")
    vmax = max(float(np.abs(gt - rec).max()) for _, rec in items)
    im = None
    for j, (label, rec) in enumerate(items, start=1):
        axes[0][j].imshow(rec, cmap="gray", vmin=0, vmax=1)
        title = label if psnrs is None else f"{label}\n{psnrs[j - 1]:.2f} dB"
        axes[0][j].set_title(title, fontsize=7)
        im = axes[1][j].imshow(np.abs(gt - rec), cmap="inferno", vmin=0.0, vmax=vmax)
        axes[1][j].set_title(f"|err| mean {np.abs(gt - rec).mean():.4f}", fontsize=7)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"EXP-002: {signal} -- reconstructions and error heat maps (shared error scale {vmax:.3f})")
    if im is not None:
        fig.colorbar(im, ax=axes[1, :].tolist(), fraction=0.02, pad=0.01)
    _save(fig, path)


def rd_selection_compare(
    signal: str,
    fixed: pd.DataFrame,
    selected: pd.DataFrame,
    path: str | Path,
    model: str = "siren",
) -> None:
    """Fixed hyper-parameters (EXP-001 style) vs per-budget selection (EXP-002)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    f = fixed.sort_values("bpp")
    ax.plot(f["bpp"], f["psnr"], "-o", color="#999999", label="fixed HP (EXP-001 design)")
    m = selected[selected["model"] == model].sort_values("budget")
    ax.errorbar(
        m["bpp_actual"],
        m["psnr_mean"],
        yerr=m["psnr_std"].fillna(0.0),
        fmt="-s",
        color=MODEL_COLORS.get(model, "#C44E52"),
        capsize=3,
        label="per-budget HP selection (mean +/- std over seeds)",
    )
    for _, row in m.iterrows():
        ax.annotate(
            row["hp_short"],
            (row["bpp_actual"], row["psnr_mean"]),
            fontsize=5.5,
            xytext=(3, 3),
            textcoords="offset points",
        )
    ax.set_xscale("log", base=2)
    ax.set_xlabel("bits per pixel (actual payload)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title(f"{signal}: does re-selecting hyper-parameters per budget fix the non-monotonic curve?")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    _save(fig, path)
