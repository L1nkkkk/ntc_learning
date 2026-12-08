"""2D FFT spectral analysis: log-magnitude spectra and per-band error energies.

Radial frequency is measured in cycles per image: for a W x H image the bin
(kx, ky) has radial frequency sqrt(kx^2 + ky^2) with kx in [-W/2, W/2).
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

# Band edges are placed away from the test frequencies (32 cycles for the periodic
# signal, 62 for the mixture) so that leakage across an edge cannot decide a result.
# The last edge is beyond the largest radial frequency, so the bands together cover
# the whole spectrum (Parseval check in `band_error`).
DEFAULT_BAND_EDGES = (0.0, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0, 1.0e9)


def spectrum_magnitude(image: np.ndarray, remove_dc: bool = True) -> np.ndarray:
    """fftshifted magnitude spectrum of an image (DC removed for display by default)."""
    a = np.asarray(image, dtype=np.float64)
    if remove_dc:
        a = a - a.mean()
    return np.abs(np.fft.fftshift(np.fft.fft2(a)))


def spectrum_db(image: np.ndarray, remove_dc: bool = True, floor_db: float = -80.0) -> np.ndarray:
    """Magnitude spectrum in dB relative to the strongest bin (floored)."""
    mag = spectrum_magnitude(image, remove_dc)
    ref = max(float(mag.max()), 1e-12)
    return np.maximum(20.0 * np.log10(np.maximum(mag, 1e-12) / ref), floor_db)


def radial_frequency(height: int, width: int) -> np.ndarray:
    """Radial frequency (cycles per image) of every fftshifted bin."""
    ky = np.fft.fftshift(np.fft.fftfreq(height)) * height
    kx = np.fft.fftshift(np.fft.fftfreq(width)) * width
    return np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)


def band_energy(
    image: np.ndarray, edges: Sequence[float] = DEFAULT_BAND_EDGES
) -> np.ndarray:
    """Energy of the DFT inside each radial band (DC included, full spectrum)."""
    f = np.abs(np.fft.fftshift(np.fft.fft2(np.asarray(image, dtype=np.float64)))) ** 2
    r = radial_frequency(*image.shape)
    out = np.zeros(len(edges) - 1, dtype=np.float64)
    for i in range(len(edges) - 1):
        mask = (r >= edges[i]) & (r < edges[i + 1])
        out[i] = f[mask].sum()
    return out


def band_error(
    gt: np.ndarray,
    rec: np.ndarray,
    edges: Sequence[float] = DEFAULT_BAND_EDGES,
) -> Dict[str, object]:
    """Per-band energy of the reconstruction error relative to the ground truth.

    rel_db[b]    = 10 log10( E_err[b] / E_gt[b] )   (None where the band carries no energy)
    err_share[b] = E_err[b] / sum_b E_err[b]
    parseval     = sum_b E_err[b] / (H*W * sum(err^2))  -> 1 when the bands tile the spectrum
    """
    err = np.asarray(gt, dtype=np.float64) - np.asarray(rec, dtype=np.float64)
    e_gt = band_energy(gt, edges)
    e_err = band_energy(err, edges)
    total = float(e_err.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_db = np.where(e_gt > 0, 10.0 * np.log10(e_err / np.maximum(e_gt, 1e-30)), np.nan)
    max_freq = float(radial_frequency(*gt.shape).max())
    labels = [f"{edges[i]:g}-{edges[i + 1]:g}" for i in range(len(edges) - 1)]
    if edges[-1] >= max_freq:
        labels[-1] = f"{edges[-2]:g}+"
    denom = float(err.size * np.sum(err**2))
    return {
        "edges": list(edges),
        "labels": labels,
        "gt_energy": e_gt.tolist(),
        "err_energy": e_err.tolist(),
        "rel_db": [None if np.isnan(v) else float(v) for v in rel_db],
        "err_share": (e_err / total).tolist() if total > 0 else [0.0] * len(e_err),
        "parseval": total / denom if denom > 0 else None,
    }
