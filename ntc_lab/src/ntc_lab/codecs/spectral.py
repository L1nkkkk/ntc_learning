"""Spectral codecs: sparse 2D Fourier, truncated 2D DCT, truncated wavelets."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.fft import dctn, idctn

from .base import Codec, Payload, dequantize, quantize


def image_digest(image: np.ndarray) -> str:
    a = np.ascontiguousarray(image, dtype=np.float32)
    return hashlib.blake2b(a.tobytes(), digest_size=8).hexdigest()


def _fft_freqs(n: int) -> np.ndarray:
    """Signed FFT bin frequencies in the numpy ordering, as integers."""
    return np.concatenate([np.arange(0, (n + 1) // 2), np.arange(-(n // 2), 0)]).astype(np.int64)


class _CachedCodec(Codec):
    """One-entry transform cache: the RD search re-encodes the same image ~14 times."""

    def __init__(self) -> None:
        self._digest: str | None = None
        self._cache: Any = None

    def _transformed(self, image: np.ndarray):
        digest = image_digest(image)
        if digest != self._digest:
            self._cache = self._transform(image)
            self._digest = digest
        return self._cache

    def _transform(self, image: np.ndarray):
        raise NotImplementedError


class SparseFourier(_CachedCodec):
    """Keep the k largest DFT bins of the canonical half plane.

    A real image has X[ky,kx] = conj(X[-ky,-kx]), so only the canonical half plane
    is a candidate set; the decoder restores the conjugate bins analytically.  Bins
    are stored as (iy, ix) int16 indices, coefficients as float32 re/im (or int16
    with a stored scale).  Frequency is therefore *part of the payload*: this is
    what separates a Fourier codec from a DCT codec at equal coefficient count.
    """

    name = "fourier_sparse"
    param_name = "k"
    notes = "indices: 2 x int16 per coefficient; values: 2 floats (re, im)"

    def _transform(self, image: np.ndarray):
        h, w = image.shape
        spectrum = np.fft.fft2(image.astype(np.float64))
        ky, kx = _fft_freqs(h), _fft_freqs(w)
        canonical = (ky[:, None] > 0) | ((ky[:, None] == 0) & (kx[None, :] >= 0))
        canonical[h // 2, :] = True  # Nyquist row: conjugate partners live in the same row
        if w % 2 == 0:
            canonical[0, w // 2] = True  # self-conjugate Nyquist column at ky = 0
        iy, ix = np.nonzero(canonical)
        values = spectrum[iy, ix]
        order = np.argsort(-np.abs(values), kind="stable")
        return spectrum, iy, ix, values, order

    def param_max(self, image: np.ndarray) -> int:
        return int(self._transformed(image)[1].size)

    def encode(self, image: np.ndarray, param: int, bits: int = 32) -> Payload:
        spectrum, iy, ix, values, order = self._transformed(image)
        k = max(1, min(int(param), order.size))
        sel = np.sort(order[:k])
        coeff = values[sel]
        qr, qmeta_r = quantize(coeff.real, bits)
        qi, qmeta_i = quantize(coeff.imag, bits)
        meta = self.meta(
            image,
            k,
            bits,
            quant=qmeta_r["quant"],
            scale_real=qmeta_r.get("scale"),
            scale_imag=qmeta_i.get("scale"),
            index_dtype="int16",
        )
        arrays = {
            "iy": iy[sel].astype(np.int16),
            "ix": ix[sel].astype(np.int16),
            "re": qr,
            "im": qi,
        }
        return Payload(arrays=arrays, meta=meta)

    def decode(self, payload: Payload) -> np.ndarray:
        meta = payload.meta
        h, w = meta["shape"]
        iy = payload.arrays["iy"].astype(np.int64)
        ix = payload.arrays["ix"].astype(np.int64)
        re = dequantize(payload.arrays["re"], {"quant": meta["quant"], "scale": meta.get("scale_real", 1.0)})
        im = dequantize(payload.arrays["im"], {"quant": meta["quant"], "scale": meta.get("scale_imag", 1.0)})
        coeff = re + 1j * im
        spectrum = np.zeros((h, w), dtype=np.complex128)
        spectrum[iy, ix] = coeff
        spectrum[(-iy) % h, (-ix) % w] = np.conj(coeff)
        spectrum[0, 0] = spectrum[0, 0].real  # DC is real for a real image
        return np.real(np.fft.ifft2(spectrum))


class DCTTruncate(_CachedCodec):
    """Keep the k largest orthonormal DCT-II coefficients (flat index, uint16)."""

    name = "dct_truncate"
    param_name = "k"
    notes = "index: uint16 flat position; value: 1 float"

    def _transform(self, image: np.ndarray):
        coeff = dctn(image.astype(np.float64), type=2, norm="ortho")
        if coeff.size > 65536:
            raise ValueError("DCT codec stores uint16 flat indices; image must be <= 65536 pixels")
        flat = coeff.ravel()
        order = np.argsort(-np.abs(flat), kind="stable")
        return flat, order

    def param_max(self, image: np.ndarray) -> int:
        return int(self._transformed(image)[0].size)

    def encode(self, image: np.ndarray, param: int, bits: int = 32) -> Payload:
        flat, order = self._transformed(image)
        k = max(1, min(int(param), order.size))
        sel = np.sort(order[:k])
        q, qmeta = quantize(flat[sel], bits)
        meta = self.meta(image, k, bits, quant=qmeta["quant"], scale=qmeta.get("scale"), index_dtype="uint16")
        return Payload(
            arrays={"idx": sel.astype(np.uint16), "val": q},
            meta=meta,
        )

    def decode(self, payload: Payload) -> np.ndarray:
        meta = payload.meta
        h, w = meta["shape"]
        flat = np.zeros(h * w, dtype=np.float64)
        idx = payload.arrays["idx"].astype(np.int64)
        flat[idx] = dequantize(payload.arrays["val"], meta)
        return idctn(flat.reshape(h, w), type=2, norm="ortho")


def _wavelet_filters(kind: str) -> Tuple[np.ndarray, np.ndarray]:
    if kind == "haar":
        lo = np.array([0.7071067811865476, 0.7071067811865476])
    elif kind == "db2":
        lo = np.array(
            [0.4829629131445341, 0.8365163037378079, 0.2241438680420134, -0.1294095225512604]
        )
    else:
        raise ValueError(f"unknown wavelet {kind!r}")
    hi = np.array([(-1.0) ** k * lo[len(lo) - 1 - k] for k in range(len(lo))])
    return lo, hi


def _analysis_along(a: np.ndarray, axis: int, lo: np.ndarray, hi: np.ndarray):
    a = np.moveaxis(a, axis, 0)
    n = a.shape[0]
    m = n // 2
    taps = len(lo)
    idx = (2 * np.arange(m)[:, None] + np.arange(taps)[None, :]) % n
    low = np.tensordot(a[idx], lo, axes=([1], [0]))
    high = np.tensordot(a[idx], hi, axes=([1], [0]))
    return np.moveaxis(low, 0, axis), np.moveaxis(high, 0, axis)


def _synthesis_along(low: np.ndarray, high: np.ndarray, axis: int, lo: np.ndarray, hi: np.ndarray):
    low = np.moveaxis(low, axis, 0)
    high = np.moveaxis(high, axis, 0)
    m = low.shape[0]
    n = 2 * m
    out = np.zeros((n,) + low.shape[1:], dtype=np.float64)
    for k in range(len(lo)):
        pos = (2 * np.arange(m) + k) % n
        out[pos] += low * lo[k] + high * hi[k]
    return np.moveaxis(out, 0, axis)


def _dwt2(a: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    low_x, high_x = _analysis_along(a, 1, lo, hi)
    ll, lh = _analysis_along(low_x, 0, lo, hi)
    hl, hh = _analysis_along(high_x, 0, lo, hi)
    return ll, (lh, hl, hh)


def _idwt2(ll: np.ndarray, bands, lo: np.ndarray, hi: np.ndarray):
    lh, hl, hh = bands
    low_x = _synthesis_along(ll, lh, 0, lo, hi)
    high_x = _synthesis_along(hl, hh, 0, lo, hi)
    return _synthesis_along(low_x, high_x, 1, lo, hi)


def _layout(h: int, w: int, levels: int):
    """Band shapes of the flat layout: [LL, coarsest bands..., finest bands...]."""
    band_shapes = []
    for _ in range(levels):
        h, w = h // 2, w // 2
        band_shapes.append((h, w))
    parts = [(h, w)]  # final LL
    for shape in reversed(band_shapes):
        parts.extend([shape, shape, shape])
    return parts


class WaveletTruncate(_CachedCodec):
    """Keep the k largest 2D wavelet coefficients (orthonormal, periodic extension).

    Haar and Daubechies-4 are both orthonormal, so with k = H*W the round trip is
    exact to machine precision (asserted in the tests).  The coefficient layout is
    one flat vector: coarsest LL first, then per level (LH, HL, HH).
    """

    def __init__(self, kind: str = "haar", levels: int = 4) -> None:
        super().__init__()
        self.kind = kind
        self.levels = int(levels)
        self.name = f"wavelet_{kind}"
        self.param_name = "k"
        self.notes = "index: uint16 flat subband position; value: 1 float"

    def _transform(self, image: np.ndarray):
        lo, hi = _wavelet_filters(self.kind)
        ll = image.astype(np.float64)
        bands = []
        for _ in range(self.levels):
            ll, b = _dwt2(ll, lo, hi)
            bands.append(b)
        parts = [ll.ravel()]
        for b in reversed(bands):
            parts.extend([x.ravel() for x in b])
        flat = np.concatenate(parts)
        order = np.argsort(-np.abs(flat), kind="stable")
        return flat, order

    def param_max(self, image: np.ndarray) -> int:
        return int(self._transform(image)[0].size)

    def encode(self, image: np.ndarray, param: int, bits: int = 32) -> Payload:
        flat, order = self._transform(image)
        k = max(1, min(int(param), order.size))
        sel = np.sort(order[:k])
        q, qmeta = quantize(flat[sel], bits)
        meta = self.meta(
            image,
            k,
            bits,
            quant=qmeta["quant"],
            scale=qmeta.get("scale"),
            wavelet=self.kind,
            levels=self.levels,
            index_dtype="uint16",
        )
        return Payload(arrays={"idx": sel.astype(np.uint16), "val": q}, meta=meta)

    def decode(self, payload: Payload) -> np.ndarray:
        meta = payload.meta
        h, w = meta["shape"]
        levels = int(meta["levels"])
        flat = np.zeros(h * w, dtype=np.float64)
        idx = payload.arrays["idx"].astype(np.int64)
        flat[idx] = dequantize(payload.arrays["val"], meta)
        shapes = _layout(h, w, levels)
        ll_h, ll_w = shapes[0]
        ll = flat[: ll_h * ll_w].reshape(ll_h, ll_w)
        pos = ll_h * ll_w
        groups = []  # coarsest -> finest
        for bh, bw in shapes[1:]:
            groups.append(flat[pos : pos + bh * bw].reshape(bh, bw))
            pos += bh * bw
        lo, hi = _wavelet_filters(meta["wavelet"])
        out = ll
        for start in range(0, len(groups), 3):
            out = _idwt2(out, tuple(groups[start : start + 3]), lo, hi)
        return out
