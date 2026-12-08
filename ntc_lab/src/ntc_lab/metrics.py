"""Image quality metrics on float images in [0, 1] (single channel).

    MSE  = mean((a - b)^2)
    PSNR = 10 * log10(1 / MSE)                      (peak = 1.0)
    SSIM = Wang et al. 2004, 11x11 Gaussian window (sigma = 1.5), 'valid' support,
           C1 = 0.01^2, C2 = 0.03^2, mean over the SSIM map.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a: np.ndarray, b: np.ndarray, peak: float = 1.0) -> float:
    err = mse(a, b)
    if err <= 0.0:
        return float("inf")
    return float(10.0 * math.log10(peak**2 / err))


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float64) - (size - 1) / 2.0
    g = torch.exp(-(coords**2) / (2.0 * sigma**2))
    return g / g.sum()


def _filter(t: torch.Tensor, win: torch.Tensor) -> torch.Tensor:
    size = win.numel()
    t = F.conv2d(t, win.view(1, 1, 1, size))
    t = F.conv2d(t, win.view(1, 1, size, 1))
    return t


def ssim_map(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> np.ndarray:
    """Return the SSIM map (valid region, borders cropped by the window)."""
    win = _gaussian_window()
    x = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).view(1, 1, *a.shape)
    y = torch.from_numpy(np.ascontiguousarray(b, dtype=np.float64)).view(1, 1, *b.shape)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_x, mu_y = _filter(x, win), _filter(y, win)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x2 = _filter(x * x, win) - mu_x2
    sigma_y2 = _filter(y * y, win) - mu_y2
    sigma_xy = _filter(x * y, win) - mu_xy
    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return (num / den).squeeze().numpy()


def ssim(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    return float(ssim_map(a, b, data_range).mean())


def all_metrics(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    return {"mse": mse(a, b), "psnr": psnr(a, b), "ssim": ssim(a, b)}
