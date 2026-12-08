"""Fourier features (Tancik et al. 2020) + ReLU MLP.

    gamma(x) = [sin(2*pi*B x), cos(2*pi*B x)] in R^{2m},  B in R^{m x 2}, B_ij ~ N(0, sigma^2)

B is a fixed (non-trainable) buffer but it *is* part of the stored payload, so the
budget solver counts it.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from .base import MODEL_REGISTRY, MLP
from .budget import solve_width


class FourierEncoding(nn.Module):
    def __init__(self, num_freqs: int, sigma: float, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(int(seed))
        b = torch.randn(num_freqs, 2, generator=gen) * float(sigma)
        self.register_buffer("B", b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = (2.0 * math.pi) * (x @ self.B.t())  # [N, 2] @ [2, m] -> [N, m]
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)  # [N, 2m]


class FourierMLP(nn.Module):
    def __init__(self, num_freqs: int, sigma: float, width: int, depth: int, seed: int = 0) -> None:
        super().__init__()
        self.encoding = FourierEncoding(num_freqs, sigma, seed)
        self.mlp = MLP(2 * num_freqs, width, depth, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.encoding(x))


@MODEL_REGISTRY.register("fourier_mlp")
def build_fourier_mlp(
    params: Dict[str, Any], budget: Optional[int] = None
) -> Tuple[nn.Module, Dict[str, Any]]:
    num_freqs = int(params.get("num_freqs", 32))
    sigma = float(params.get("sigma", 10.0))
    depth = int(params.get("depth", 3))
    seed = int(params.get("seed", 0))
    width = params.get("width")
    if width is None:
        if budget is None:
            raise ValueError("fourier_mlp needs either `width` or a budget")
        width, _ = solve_width(
            lambda w: FourierMLP(num_freqs, sigma, w, depth, seed), budget
        )
    model = FourierMLP(num_freqs, sigma, int(width), depth, seed)
    return model, {
        "num_freqs": num_freqs,
        "sigma": sigma,
        "depth": depth,
        "width": int(width),
        "seed": seed,
    }
