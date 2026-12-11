"""Spatial codecs: low-resolution grid + bilinear upsampling, and BC4 block compression."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from PIL import Image

from .base import Codec, Payload, dequantize, quantize


class LowResBilinear(Codec):
    """Sample a res x res texel grid (area average) and decode with bilinear filtering.

    This is the "mip level / coarse texel grid" baseline: no indices are stored,
    only res^2 values, which makes it byte-for-byte comparable with a neural
    feature grid of the same resolution.
    """

    name = "grid_bilinear"
    param_name = "res"
    notes = "value grid only (res^2 floats); decoder = bilinear filter"

    def param_max(self, image: np.ndarray) -> int:
        return int(min(image.shape))

    @staticmethod
    def _down(image: np.ndarray, res: int) -> np.ndarray:
        img = Image.fromarray(np.ascontiguousarray(image, dtype=np.float32), mode="F")
        return np.asarray(img.resize((res, res), Image.BOX), dtype=np.float64)

    @staticmethod
    def _up(grid: np.ndarray, height: int, width: int) -> np.ndarray:
        img = Image.fromarray(np.ascontiguousarray(grid, dtype=np.float32), mode="F")
        return np.asarray(img.resize((width, height), Image.BILINEAR), dtype=np.float64)

    def encode(self, image: np.ndarray, param: int, bits: int = 32) -> Payload:
        res = max(1, min(int(param), self.param_max(image)))
        grid = self._down(image, res)
        q, qmeta = quantize(grid.ravel(), bits)
        meta = self.meta(
            image, res, bits, quant=qmeta["quant"], scale=qmeta.get("scale"), dtype="area->bilinear"
        )
        return Payload(arrays={"grid": q.reshape(res, res)}, meta=meta)

    def decode(self, payload: Payload) -> np.ndarray:
        meta = payload.meta
        h, w = meta["shape"]
        res = int(meta["res"])
        grid = dequantize(payload.arrays["grid"].ravel(), meta).reshape(res, res)
        return self._up(grid, h, w)


# --------------------------------------------------------------------------------------
# BC4 / DXT5-alpha block compression: 8 bytes per 4x4 block = 4.0 bpp, fixed rate.
# Layout: [a0, a1, 16 x 3-bit indices packed little-endian].  Standard 8-value
# palette when a0 > a1.  This is the same block format used for single-channel
# masks in GPU texture pipelines, so it is a meaningful "engine native" reference.
# --------------------------------------------------------------------------------------


def _palette_bc4(a0: int, a1: int) -> np.ndarray:
    p = np.zeros(8, dtype=np.float64)
    p[0] = a0 / 255.0
    p[1] = a1 / 255.0
    if a0 > a1:
        for i in range(2, 8):
            p[i] = ((8 - i) * a0 + (i - 1) * a1) / 7.0 / 255.0
    else:
        for i in range(2, 6):
            p[i] = ((6 - i) * a0 + (i - 1) * a1) / 5.0 / 255.0
        p[6] = 0.0
        p[7] = 1.0
    return p


def _encode_block(block: np.ndarray) -> bytes:
    a0 = int(round(float(block.max()) * 255.0))
    a1 = int(round(float(block.min()) * 255.0))
    if a0 < a1:
        a0, a1 = a1, a0
    palette = _palette_bc4(a0, a1)
    if a0 == a1:
        idx = np.zeros(16, dtype=np.int64)
    else:
        d = np.abs(block.reshape(16, 1) - palette.reshape(1, 8))
        idx = d.argmin(axis=1)
    out = bytearray(8)
    out[0] = a0
    out[1] = a1
    acc = 0
    nbits = 0
    pos = 2
    for v in idx:
        acc |= int(v) << nbits
        nbits += 3
        while nbits >= 8:
            out[pos] = acc & 0xFF
            pos += 1
            acc >>= 8
            nbits -= 8
    return bytes(out)


def _decode_block(data: bytes) -> np.ndarray:
    a0, a1 = data[0], data[1]
    palette = _palette_bc4(a0, a1)
    idx = np.zeros(16, dtype=np.int64)
    acc = 0
    nbits = 0
    pos = 2
    for i in range(16):
        while nbits < 3:
            acc |= data[pos] << nbits
            pos += 1
            nbits += 8
        idx[i] = acc & 0x7
        acc >>= 3
        nbits -= 3
    return palette[idx].reshape(4, 4)


class BC4(Codec):
    """Fixed-rate BC4: 4.0 bpp, no rate parameter (single RD point)."""

    name = "bc4"
    param_name = "res"
    supports_quant = False
    notes = "8 bytes per 4x4 block, endpoints uint8 + 16 x 3-bit indices"

    def param_max(self, image: np.ndarray) -> int:
        return 1

    def encode(self, image: np.ndarray, param: int = 1, bits: int = 32) -> Payload:
        h, w = image.shape
        if h % 4 or w % 4:
            raise ValueError("BC4 needs a multiple-of-4 image size")
        blocks: List[bytes] = []
        for by in range(0, h, 4):
            for bx in range(0, w, 4):
                blocks.append(_encode_block(image[by : by + 4, bx : bx + 4]))
        payload = np.frombuffer(b"".join(blocks), dtype=np.uint8).reshape(len(blocks), 8)
        meta = self.meta(image, 1, 32, block="4x4", bytes_per_block=8, bpp_fixed=4.0)
        return Payload(arrays={"blocks": payload}, meta=meta)

    def decode(self, payload: Payload) -> np.ndarray:
        meta = payload.meta
        h, w = meta["shape"]
        blocks = payload.arrays["blocks"]
        out = np.zeros((h, w), dtype=np.float64)
        i = 0
        for by in range(0, h, 4):
            for bx in range(0, w, 4):
                out[by : by + 4, bx : bx + 4] = _decode_block(bytes(blocks[i]))
                i += 1
        return out


def bc4_rate_report(image: np.ndarray) -> Dict[str, float]:
    """Convenience: the fixed rate of BC4 for this image size, in bpp."""
    h, w = image.shape
    return {"bpp_fixed": 8.0 * 8 * (h // 4) * (w // 4) / (h * w)}
