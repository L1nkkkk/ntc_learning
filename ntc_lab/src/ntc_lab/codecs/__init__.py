"""Traditional codecs for EXP-002: sparse spectral, truncated transforms, block/grid baselines."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from .analytic import AnalyticSines, analytic_fourier_check, fit_sinusoids, top_frequencies
from .base import Codec, Payload, dequantize, measure, quantize
from .spatial import BC4, LowResBilinear
from .spectral import DCTTruncate, SparseFourier, WaveletTruncate

CODECS: Dict[str, Codec] = {
    codec.name: codec
    for codec in (
        SparseFourier(),
        DCTTruncate(),
        WaveletTruncate("haar"),
        WaveletTruncate("db2"),
        LowResBilinear(),
        BC4(),
        AnalyticSines(),
    )
}

CODEC_DESCRIPTIONS = {
    "fourier_sparse": "稀疏二维 Fourier：保留幅值最大的 k 个 DFT 频点（含频点索引）",
    "dct_truncate": "二维 DCT-II 系数截断：保留幅值最大的 k 个系数（含位置索引）",
    "wavelet_haar": "Haar 小波（4 级，周期延拓）系数截断",
    "wavelet_db2": "Daubechies-4 小波（4 级，周期延拓）系数截断",
    "grid_bilinear": "低分辨率网格 + 双线性插值（无索引，只有 res² 个值）",
    "bc4": "BC4 块压缩（4x4 块，8 字节/块，固定 4 bpp）",
    "fourier_analytic": "解析正弦基线：DC + k 个余弦项（频率显式存储）",
}


def encode_at_budget(
    codec: Codec, image: np.ndarray, budget_bytes: int, bits: int = 32
) -> Tuple[Payload, Dict[str, Any], int]:
    """Largest monotone parameter whose *measured* payload fits `budget_bytes`."""
    lo, hi = 1, max(1, codec.param_max(image))
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        payload = codec.encode(image, mid, bits)
        stats = measure(payload)
        if stats["total_bytes"] <= budget_bytes:
            best = (payload, stats, mid)
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        payload = codec.encode(image, 1, bits)
        best = (payload, measure(payload), 1)
    return best


def codec_rd_point(
    codec: Codec, image: np.ndarray, budget_bytes: int, bits: int = 32
) -> Dict[str, Any]:
    """Encode at a byte budget, decode, and return the full row for the RD table."""
    from ..metrics import all_metrics

    payload, stats, param = encode_at_budget(codec, image, budget_bytes, bits)
    recon = np.clip(codec.decode(payload), 0.0, 1.0)
    metrics = all_metrics(image, recon)
    row: Dict[str, Any] = {
        "codec": codec.name,
        "target_bytes": int(budget_bytes),
        "param": int(param),
        "bits": int(bits),
        **stats,
        **metrics,
    }
    return {"row": row, "payload": payload, "recon": recon}


__all__ = [
    "CODECS",
    "CODEC_DESCRIPTIONS",
    "Codec",
    "Payload",
    "measure",
    "quantize",
    "dequantize",
    "encode_at_budget",
    "codec_rd_point",
    "analytic_fourier_check",
    "fit_sinusoids",
    "top_frequencies",
]
