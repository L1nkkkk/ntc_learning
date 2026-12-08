"""Synthetic 256x256 grayscale test signals (float32, values in [0, 1]).

Coordinate convention used everywhere in the platform:
    u = (col + 0.5) / W,  v = (row + 0.5) / H      (pixel centres, in [0, 1])
    x = 2u - 1,           y = 2v - 1                (model input, in [-1, 1]^2)
`u` runs left->right, `v` runs top->bottom.
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np

from ..registry import Registry

SIGNALS: Registry[np.ndarray] = Registry("signal")

SignalFn = Callable[..., np.ndarray]


def pixel_grid(height: int, width: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (u, v) pixel-centre coordinate grids of shape [H, W]."""
    v, u = np.meshgrid(
        (np.arange(height) + 0.5) / height,
        (np.arange(width) + 0.5) / width,
        indexing="ij",
    )
    return u.astype(np.float64), v.astype(np.float64)


def minmax(a: np.ndarray) -> np.ndarray:
    """Affine rescale to exactly [0, 1] (applied to every signal, see REPORT)."""
    lo, hi = float(a.min()), float(a.max())
    return ((a - lo) / (hi - lo)).astype(np.float32)


@SIGNALS.register("smooth_lowfreq")
def smooth_lowfreq(height: int = 256, width: int = 256, seed: int = 0) -> np.ndarray:
    """Two low-frequency sinusoid products plus two Gaussian bumps (band-limited)."""
    u, v = pixel_grid(height, width)
    x, y = 2.0 * u - 1.0, 2.0 * v - 1.0
    f = (
        0.5
        + 0.30 * np.sin(np.pi * 1.0 * x + 0.3) * np.cos(np.pi * 0.8 * y - 0.2)
        + 0.20 * np.exp(-((x - 0.25) ** 2 + (y + 0.30) ** 2) / 0.12)
        + 0.10 * np.exp(-((x + 0.55) ** 2 + (y - 0.45) ** 2) / 0.05)
    )
    return minmax(f)


@SIGNALS.register("highfreq_periodic")
def highfreq_periodic(
    height: int = 256, width: int = 256, seed: int = 0, period_px: int = 8
) -> np.ndarray:
    """Product of two sinusoids with an 8-pixel period (32 cycles per image)."""
    u, v = pixel_grid(height, width)
    fx = width / period_px
    fy = height / period_px
    f = 0.5 + 0.5 * np.sin(2.0 * np.pi * fx * u) * np.sin(2.0 * np.pi * fy * v)
    return minmax(f)


@SIGNALS.register("multifreq_mix")
def multifreq_mix(height: int = 256, width: int = 256, seed: int = 0) -> np.ndarray:
    """Sum of 8 plane waves spanning 1..~62 cycles per image, amplitude decays with frequency."""
    u, v = pixel_grid(height, width)
    rng = np.random.default_rng(seed)
    # (fx, fy) in cycles per image
    freqs = [(1, 0), (0, 2), (3, 2), (5, -4), (8, 8), (16, -12), (32, 24), (48, 40)]
    amps = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15]
    f = np.zeros_like(u)
    for (fx, fy), amp in zip(freqs, amps):
        phase = rng.uniform(0.0, 2.0 * np.pi)
        f += amp * np.sin(2.0 * np.pi * (fx * u + fy * v) + phase)
    return minmax(f)


@SIGNALS.register("random_noise")
def random_noise(height: int = 256, width: int = 256, seed: int = 0) -> np.ndarray:
    """i.i.d. uniform white noise with a fixed seed (flat spectrum up to Nyquist)."""
    rng = np.random.default_rng(seed)
    return minmax(rng.uniform(0.0, 1.0, size=(height, width)))


SIGNAL_DESCRIPTIONS: Dict[str, str] = {
    "smooth_lowfreq": "平滑低频信号（低频正弦乘积 + 两个高斯包）",
    "highfreq_periodic": "高频周期信号（8 像素周期，32 周期/图）",
    "multifreq_mix": "多频混合信号（1~62 周期/图的 8 个平面波叠加）",
    "random_noise": "固定随机种子的均匀白噪声（频谱平坦至 Nyquist）",
}


def make_signal(name: str, height: int = 256, width: int = 256, seed: int = 0) -> np.ndarray:
    return SIGNALS.get(name)(height=height, width=width, seed=seed)
