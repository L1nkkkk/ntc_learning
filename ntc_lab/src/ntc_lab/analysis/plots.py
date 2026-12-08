"""Figure generation (matplotlib, Agg backend, English labels to avoid font issues)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .spectrum import spectrum_db

MODEL_COLORS = {
    "relu_mlp": "#4C72B0",
    "fourier_mlp": "#DD8452",
    "siren": "#55A868",
    "feature_grid": "#C44E52",
}


def _save(fig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # the top 4% is reserved for the suptitle so that it never collides with the axes
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def reconstruction_grid(
    signal: str,
    gt: np.ndarray,
    recons: Mapping[str, np.ndarray],
    psnrs: Mapping[str, float],
    path: str | Path,
) -> None:
    names = list(recons.keys())
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(3.0 * (len(names) + 1), 3.2))
    axes[0].imshow(gt, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("ground truth")
    for ax, name in zip(axes[1:], names):
        ax.imshow(recons[name], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{name}\nPSNR {psnrs[name]:.2f} dB")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{signal}: reconstruction (seed 0, primary budget)")
    _save(fig, path)


def error_heatmaps(
    signal: str, gt: np.ndarray, recons: Mapping[str, np.ndarray], path: str | Path
) -> None:
    names = list(recons.keys())
    errs = {k: np.abs(gt - recons[k]) for k in names}
    vmax = max(float(e.max()) for e in errs.values())
    fig, axes = plt.subplots(1, len(names), figsize=(3.0 * len(names), 3.2))
    im = None
    for ax, name in zip(axes, names):
        im = ax.imshow(errs[name], cmap="inferno", vmin=0.0, vmax=vmax)
        ax.set_title(f"{name}\nmean |err| {errs[name].mean():.4f}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{signal}: |GT - reconstruction| (shared colour scale, max {vmax:.3f})")
    if im is not None:
        fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    _save(fig, path)


def spectra(
    signal: str, gt: np.ndarray, recons: Mapping[str, np.ndarray], path: str | Path
) -> None:
    names = list(recons.keys())
    panels = [("ground truth", gt)] + [(k, recons[k]) for k in names]
    maps = [spectrum_db(img) for _, img in panels]
    vmax = max(float(m.max()) for m in maps)
    vmin = vmax - 80.0
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.2))
    im = None
    for ax, (title, _), m in zip(axes, panels, maps):
        im = ax.imshow(m, cmap="magma", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{signal}: log-magnitude spectrum (dB re. peak, DC removed)")
    if im is not None:
        fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    _save(fig, path)


def loss_curves(
    signal: str,
    histories: Mapping[str, Mapping[str, Sequence[float]]],
    path: str | Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for name, hist in histories.items():
        step = np.asarray(hist["step"], dtype=float)
        loss = np.asarray(hist["train_loss"], dtype=float)
        keep = np.isfinite(loss)
        ax.semilogy(
            step[keep],
            np.maximum(loss[keep], 1e-12),
            label=name,
            color=MODEL_COLORS.get(name),
        )
    ax.set_xlabel("step")
    ax.set_ylabel("training MSE (log scale)")
    ax.set_title(f"{signal}: training loss (seed 0, primary budget)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    _save(fig, path)


def rd_curves(df, path: str | Path, x_col: str = "bpp_theoretical_fp32") -> None:
    """Rate-distortion: PSNR vs bits per pixel, one panel per signal."""
    signals = sorted(df["signal"].unique())
    ncols = 2
    nrows = int(np.ceil(len(signals) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 4.2 * nrows), squeeze=False)
    for ax, signal in zip(axes.ravel(), signals):
        sub = df[df["signal"] == signal]
        for model in sorted(sub["model"].unique()):
            m = sub[sub["model"] == model].sort_values(x_col)
            ax.plot(
                m[x_col],
                m["psnr"],
                marker="o",
                label=model,
                color=MODEL_COLORS.get(model),
            )
        ax.set_xscale("log", base=2)
        ax.set_xlabel("bits per pixel (theoretical fp32)")
        ax.set_ylabel("PSNR (dB)")
        ax.set_title(signal)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    for ax in axes.ravel()[len(signals) :]:
        ax.axis("off")
    fig.suptitle("Rate-distortion (seed 0)")
    _save(fig, path)


def seed_stats(df, path: str | Path, metric: str = "psnr") -> None:
    """Grouped bars: mean +/- std over seeds, per signal and model."""
    signals = sorted(df["signal"].unique())
    models = sorted(df["model"].unique())
    fig, axes = plt.subplots(1, len(signals), figsize=(4.0 * len(signals), 3.6), squeeze=False)
    for ax, signal in zip(axes.ravel(), signals):
        sub = df[df["signal"] == signal]
        means, stds = [], []
        for model in models:
            vals = sub[sub["model"] == model][metric].to_numpy(dtype=float)
            means.append(vals.mean())
            stds.append(vals.std(ddof=1) if len(vals) > 1 else 0.0)
        ax.bar(
            range(len(models)),
            means,
            yerr=stds,
            capsize=4,
            color=[MODEL_COLORS.get(m) for m in models],
        )
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(metric.upper())
        ax.set_title(signal)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle(f"{metric.upper()} over seeds (mean +/- std)")
    _save(fig, path)


def band_error_bars(records: Iterable[dict], path: str | Path) -> None:
    """Where the reconstruction error lives in frequency, one panel per signal.

    Bars are each model's share of its own total error energy per radial band (they sum
    to 100%).  The black step line is the ground truth's own energy share, so a bar far
    above the line means "this band is over-represented in the error".  The per-band
    error/GT ratio in dB stays in `metrics.json` but is *not* plotted: it divides by a
    band energy that is ~0 for signals with no content there, so it is unbounded.
    """
    records = list(records)
    signals = sorted({r["signal"] for r in records})
    models = sorted({r["model"] for r in records})
    ncols = 1 if len(signals) <= 2 else 2
    nrows = int(np.ceil(len(signals) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.4 * ncols, 3.8 * nrows), squeeze=False
    )
    for ax, signal in zip(axes.ravel(), signals):
        labels = None
        width = 0.8 / max(1, len(models))
        for i, model in enumerate(models):
            rec = next(
                (r for r in records if r["signal"] == signal and r["model"] == model), None
            )
            if rec is None:
                continue
            be = rec["band_error"]
            labels = be["labels"]
            vals = [100.0 * v for v in be["err_share"]]
            xs = np.arange(len(vals)) + i * width
            ax.bar(xs, vals, width=width, label=model, color=MODEL_COLORS.get(model))
            if i == 0:
                gt = np.asarray(be["gt_energy"], dtype=float)
                total = float(gt.sum())
                if total > 0:
                    ax.step(
                        np.arange(len(gt)) + 0.4 - width / 2,
                        100.0 * gt / total,
                        where="mid",
                        color="black",
                        lw=1.4,
                        marker="o",
                        ms=3,
                        label="ground truth energy",
                    )
        ax.set_xticks(np.arange(len(labels or [])) + 0.4 - width / 2)
        ax.set_xticklabels(labels or [], fontsize=8)
        ax.set_xlabel("radial frequency band (cycles / image)")
        ax.set_ylabel("share of total energy (%)")
        ax.set_title(signal)
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
    for ax in axes.ravel()[len(signals) :]:
        ax.axis("off")
    fig.suptitle("Spectral distribution of the reconstruction error (seed 0, primary budget)")
    _save(fig, path)
