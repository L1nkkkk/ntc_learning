"""Signal-structure descriptors used to separate frequency, sparsity, locality, randomness.

Four properties are measured independently, because they are easy to confuse:

    spatial frequency   spectral centroid and the energy share per radial band
    spectral sparsity   how many DFT bins are needed for 99% / 99.9% of the AC energy
    locality            how concentrated each band's energy is in space
    randomness          spectral flatness (geometric / arithmetic mean of the power)

Locality is measured *per band* on the band-pass image (FFT mask -> inverse
transform -> tile energy), not by comparing per-tile spectra: a 32x32 tile cannot
represent frequencies above 16 cycles/image, so per-tile band shares are not
comparable with the global ones.  `locality` is the band-energy-weighted mean of
`max_tile_share`, rescaled so 0 means "uniform over tiles" and 1 means "all in one
tile".  A pure tone is stationary (locality ~0); a ripple confined to a disc is not.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .spectrum import DEFAULT_BAND_EDGES, radial_frequency


def _band_mask(radius: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (radius >= lo) & (radius < hi)


def _band_pass(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero-phase band-pass: multiply the spectrum by the (centred) mask, invert."""
    spectrum = np.fft.fft2(image) * np.fft.ifftshift(mask.astype(np.float64))
    return np.real(np.fft.ifft2(spectrum))


def _tile_share(band_image: np.ndarray, tiles: int) -> float:
    """Largest share of the band's energy that falls in one of `tiles**2` tiles."""
    h, w = band_image.shape
    th, tw = h // tiles, w // tiles
    energy = np.array(
        [
            float((band_image[ty * th : (ty + 1) * th, tx * tw : (tx + 1) * tw] ** 2).sum())
            for ty in range(tiles)
            for tx in range(tiles)
        ]
    )
    total = energy.sum()
    if total <= 0:
        return 0.0
    return float(energy.max() / total)


def describe_signal(image: np.ndarray, tiles: int = 8) -> Dict[str, object]:
    a = np.asarray(image, dtype=np.float64)
    ac = a - a.mean()
    h, w = a.shape
    power = np.abs(np.fft.fftshift(np.fft.fft2(ac))) ** 2
    radius = radial_frequency(h, w)
    labels = [f"{DEFAULT_BAND_EDGES[i]:g}-{DEFAULT_BAND_EDGES[i + 1]:g}" for i in range(len(DEFAULT_BAND_EDGES) - 1)]
    labels[-1] = f"{DEFAULT_BAND_EDGES[-2]:g}+"

    shares: List[float] = []
    locality: List[float] = []
    area: List[float] = []
    for i in range(len(DEFAULT_BAND_EDGES) - 1):
        mask = _band_mask(radius, DEFAULT_BAND_EDGES[i], DEFAULT_BAND_EDGES[i + 1])
        e = float(power[mask].sum())
        if e <= 0:
            shares.append(0.0)
            locality.append(0.0)
            area.append(0.0)
            continue
        band_image = _band_pass(ac, mask)
        th, tw = h // tiles, w // tiles
        tile_e = np.array(
            [
                float((band_image[ty * th : (ty + 1) * th, tx * tw : (tx + 1) * tw] ** 2).sum())
                for ty in range(tiles)
                for tx in range(tiles)
            ]
        )
        total = tile_e.sum()
        shares.append(e / max(float(power.sum()), 1e-30))
        locality.append(float(tile_e.max() / total) if total > 0 else 0.0)
        area.append(float((tile_e > 0.1 * tile_e.max()).mean()) if total > 0 else 0.0)

    shares_arr = np.array(shares)
    uniform = 1.0 / (tiles**2)
    loc_arr = np.array(locality)
    # rescale: 0 = spread evenly over tiles, 1 = all energy in one tile
    loc_norm = np.clip((loc_arr - uniform) / (1.0 - uniform), 0.0, 1.0)
    weights = shares_arr / max(shares_arr.sum(), 1e-30)
    band_locality = float((weights * loc_norm).sum())

    flat = power.ravel()
    flat = flat[flat > 0]
    flatness = float(np.exp(np.mean(np.log(flat))) / np.mean(flat)) if flat.size else 0.0

    order = np.sort(power.ravel())[::-1]
    cum = np.cumsum(order)
    k99 = int(np.searchsorted(cum, 0.99 * cum[-1]) + 1)
    k999 = int(np.searchsorted(cum, 0.999 * cum[-1]) + 1)

    non_dc = radius > 0
    p_nz = power[non_dc]
    peak = float(radius[non_dc][np.argmax(p_nz)])
    centroid = float((p_nz * radius[non_dc]).sum() / p_nz.sum()) if p_nz.sum() > 0 else 0.0

    row: Dict[str, object] = {
        "std": float(a.std()),
        "peak_cpi": peak,
        "centroid_cpi": centroid,
        "spectral_flatness": flatness,
        "fourier_k99": k99,
        "fourier_k99_frac": k99 / (h * w),
        "fourier_k999_frac": k999 / (h * w),
        "high_band_share": float(shares_arr[4:].sum()),
        "band_locality": band_locality,
        "band_locality_max": float(loc_norm.max()),
        "high_band_locality": float(loc_norm[4:].max()) if loc_norm.size > 4 else 0.0,
        "high_band_area_frac": float(np.mean(area[4:])) if len(area) > 4 else 0.0,
    }
    for label, share in zip(labels, shares):
        row[f"band_{label}"] = float(share)
    return row


def describe_all(fields: Dict[str, np.ndarray]) -> "object":
    import pandas as pd

    rows = []
    for name, image in fields.items():
        row = {"signal": name}
        row.update(describe_signal(image))
        rows.append(row)
    return pd.DataFrame(rows)
