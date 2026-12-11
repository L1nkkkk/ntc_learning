"""Traditional / analytic codecs with honest payload accounting.

Every codec returns a `Payload`: the arrays that a decoder would read from disk
plus the metadata (coefficient count, quantisation scale, normalisation, shape,
parameters) that the decoder also needs.  `measure` writes the payload to a real
`.npz` file and reports

    total_bytes = size(npz) + len(json header)

so index arrays, quantisation parameters and container overhead are all counted.
That is the same accounting used for the neural payloads in `ntc_lab.storage`, so
the two families can be compared on bytes actually written.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import numpy as np


@dataclass
class Payload:
    arrays: Dict[str, np.ndarray] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)


def header_bytes(meta: Dict[str, Any]) -> int:
    return len(json.dumps(meta, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def measure(payload: Payload, tmpdir: str | None = None) -> Dict[str, Any]:
    """Write the payload to disk and report the bytes a decoder must read."""
    arrays = {k: np.ascontiguousarray(v) for k, v in payload.arrays.items()}
    own = tmpdir is None
    tmp = tmpdir or tempfile.mkdtemp(prefix="codec_")
    try:
        path = os.path.join(tmp, "payload.npz")
        np.savez(path, **arrays)
        payload_bytes = os.path.getsize(path)
        path_c = os.path.join(tmp, "payload_c.npz")
        np.savez_compressed(path_c, **arrays)
        compressed_bytes = os.path.getsize(path_c)
    finally:
        if own:
            for name in ("payload.npz", "payload_c.npz"):
                p = os.path.join(tmp, name)
                if os.path.exists(p):
                    os.remove(p)
            os.rmdir(tmp)
    head = header_bytes(payload.meta)
    num_pixels = int(np.prod(payload.meta["shape"]))
    total = payload_bytes + head
    return {
        "payload_bytes": int(payload_bytes),
        "payload_bytes_compressed": int(compressed_bytes),
        "header_bytes": int(head),
        "total_bytes": int(total),
        "num_pixels": num_pixels,
        "bpp_total": 8.0 * total / num_pixels,
        "bpp_payload": 8.0 * payload_bytes / num_pixels,
    }


def quantize(values: np.ndarray, bits: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Symmetric uniform quantisation; the scale is stored in the metadata."""
    if bits >= 32:
        return values.astype(np.float32), {"quant": "fp32", "bits": 32}
    qmax = float(2 ** (int(bits) - 1) - 1)
    vmax = float(np.abs(values).max()) if values.size else 0.0
    scale = vmax / qmax if vmax > 0 else 1.0
    q = np.rint(values / scale).clip(-qmax, qmax).astype(np.int16)
    return q, {"quant": f"int{int(bits)}", "bits": int(bits), "scale": float(scale)}


def dequantize(stored: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    if meta.get("quant") == "fp32":
        return stored.astype(np.float64)
    return stored.astype(np.float64) * float(meta["scale"])


class Codec:
    """Interface: one image -> payload -> image, with a monotone size parameter."""

    name: str = ""
    param_name: str = "param"
    supports_quant: bool = True
    notes: str = ""

    def param_max(self, image: np.ndarray) -> int:
        raise NotImplementedError

    def encode(self, image: np.ndarray, param: int, bits: int = 32) -> Payload:
        raise NotImplementedError

    def decode(self, payload: Payload) -> np.ndarray:
        raise NotImplementedError

    def meta(self, image: np.ndarray, param: int, bits: int, **extra: Any) -> Dict[str, Any]:
        info = {
            "codec": self.name,
            "shape": [int(image.shape[0]), int(image.shape[1])],
            self.param_name: int(param),
            "value_range": [0, 1],
        }
        info.update(extra)
        return info
