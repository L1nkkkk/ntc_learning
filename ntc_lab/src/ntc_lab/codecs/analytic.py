"""Analytic sinusoid baseline: DC + k cosine/sine terms at explicit frequencies.

Motivation (EXP-002): `highfreq_periodic` is, by construction,

    0.5 + 0.5 sin(2*pi*32u) sin(2*pi*32v)
  = 0.5 + 0.25 cos(2*pi*(32u - 32v)) - 0.25 cos(2*pi*(32u + 32v)),

i.e. a constant plus exactly *two* cosine terms.  If the fitted amplitudes come
out as +-0.25 with zero sine part and the residual is at float32 precision, the
claim "3 terms reconstruct the target signal" is verified, not assumed.  The
payload of this codec is not smaller per term than `fourier_sparse`; its point is
to make the closed-form statement testable and to give an absolute lower bound on
the rate needed for that signal.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .base import Codec, Payload, dequantize, quantize
from .spectral import _fft_freqs


def _uv_grids(height: int, width: int) -> Tuple[np.ndarray, np.ndarray]:
    v, u = np.meshgrid(
        (np.arange(height) + 0.5) / height,
        (np.arange(width) + 0.5) / width,
        indexing="ij",
    )
    return u, v


def design_matrix(height: int, width: int, freqs: Sequence[Tuple[float, float]]) -> np.ndarray:
    u, v = _uv_grids(height, width)
    cols = [np.ones(height * width, dtype=np.float64)]
    for fy, fx in freqs:
        arg = 2.0 * np.pi * (fy * v + fx * u)
        cols.append(np.cos(arg).ravel())
        cols.append(np.sin(arg).ravel())
    return np.stack(cols, axis=1)


def fit_sinusoids(image: np.ndarray, freqs: Sequence[Tuple[float, float]]) -> Dict[str, Any]:
    """Least-squares fit of DC + sum_k [a_k cos + b_k sin] at *fixed* frequencies."""
    h, w = image.shape
    a = design_matrix(h, w, freqs)
    rhs = image.ravel().astype(np.float64)
    coef, *_ = np.linalg.lstsq(a, rhs, rcond=None)
    recon = (a @ coef).reshape(h, w)
    resid = image.astype(np.float64) - recon
    terms = [
        {"fy": float(fy), "fx": float(fx), "cos": float(coef[1 + 2 * i]), "sin": float(coef[2 + 2 * i])}
        for i, (fy, fx) in enumerate(freqs)
    ]
    return {
        "dc": float(coef[0]),
        "terms": terms,
        "recon": recon,
        "max_abs_err": float(np.abs(resid).max()),
        "mse": float(np.mean(resid**2)),
        "payload_values": 1 + 4 * len(freqs),  # dc + (fy, fx, a, b) per term
    }


def top_frequencies(image: np.ndarray, k: int) -> List[Tuple[int, int]]:
    """The k strongest canonical DFT bins (DC excluded), as (fy, fx) cycles/image."""
    h, w = image.shape
    spectrum = np.fft.fft2(image.astype(np.float64))
    ky, kx = _fft_freqs(h), _fft_freqs(w)
    canonical = (ky[:, None] > 0) | ((ky[:, None] == 0) & (kx[None, :] > 0))
    canonical[h // 2, :] = True
    iy, ix = np.nonzero(canonical)
    mag = np.abs(spectrum[iy, ix])
    order = np.argsort(-mag, kind="stable")[:k]
    return [(int(ky[iy[i]]), int(kx[ix[i]])) for i in order]


class AnalyticSines(Codec):
    """DC + k cosine/sine terms; the frequencies are stored as int16 pairs."""

    name = "fourier_analytic"
    param_name = "k"
    notes = "per term: 2 x int16 frequency + 2 floats (cos, sin); DC once"

    def param_max(self, image: np.ndarray) -> int:
        return 16

    def encode(self, image: np.ndarray, param: int, bits: int = 32) -> Payload:
        k = max(1, min(int(param), self.param_max(image)))
        freqs = top_frequencies(image, k)
        fill = fit_sinusoids(image, freqs)
        fy = np.array([f[0] for f in freqs], dtype=np.int16)
        fx = np.array([f[1] for f in freqs], dtype=np.int16)
        amps = np.array([[t["cos"], t["sin"]] for t in fill["terms"]], dtype=np.float64)
        q, qmeta = quantize(amps.ravel(), bits)
        dc_q, dc_meta = quantize(np.array([fill["dc"]]), bits)
        meta = self.meta(
            image,
            k,
            bits,
            quant=qmeta["quant"],
            scale=qmeta.get("scale"),
            dc_scale=dc_meta.get("scale"),
            index_dtype="int16",
        )
        return Payload(
            arrays={
                "fy": fy,
                "fx": fx,
                "amp": q.reshape(k, 2),
                "dc": dc_q,
            },
            meta=meta,
        )

    def decode(self, payload: Payload) -> np.ndarray:
        from .base import dequantize

        meta = payload.meta
        h, w = meta["shape"]
        fy = payload.arrays["fy"].astype(np.float64)
        fx = payload.arrays["fx"].astype(np.float64)
        amp = dequantize(payload.arrays["amp"].ravel(), meta).reshape(-1, 2)
        dc = float(dequantize(payload.arrays["dc"], {"quant": meta["quant"], "scale": meta.get("dc_scale", 1.0)})[0])
        u, v = _uv_grids(h, w)
        out = np.full((h, w), dc, dtype=np.float64)
        for (f_y, f_x), (ca, sa) in zip(zip(fy, fx), amp):
            arg = 2.0 * np.pi * (f_y * v + f_x * u)
            out += ca * np.cos(arg) + sa * np.sin(arg)
        return out


def analytic_fourier_check(image: np.ndarray, k: int = 2) -> Dict[str, Any]:
    """Verify the closed-form claim on `highfreq_periodic` (or any single-tone image)."""
    freqs = top_frequencies(image, k)
    fill = fit_sinusoids(image, freqs)
    peak = float(image.max() - image.min())
    mse = fill["mse"]
    psnr = float("inf") if mse <= 0 else float(10.0 * np.log10(peak**2 / mse))
    return {
        "k": k,
        "frequencies_cycles_per_image": freqs,
        "dc": fill["dc"],
        "terms": fill["terms"],
        "max_abs_err": fill["max_abs_err"],
        "mse": mse,
        "psnr_vs_unit_peak": psnr,
        "n_stored_values": fill["payload_values"],
    }
