"""SIREN (Sitzmann et al. 2020): MLP with sine activations and the SIREN initialisation.

    h_1 = sin(omega_0 (W_1 x + b_1))
    h_l = sin(omega_0 (W_l h_{l-1} + b_l)),  l >= 2
    y   = W_out h_L + b_out                    (linear head)

    W_1 ~ U(-1/d_in, 1/d_in);  W_l ~ U(-sqrt(6/d_in)/omega_0, +sqrt(6/d_in)/omega_0)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from .base import MODEL_REGISTRY
from .budget import solve_width


class SineLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, omega_0: float, is_first: bool = False):
        super().__init__()
        self.omega_0 = float(omega_0)
        self.linear = nn.Linear(in_features, out_features)
        with torch.no_grad():
            bound = 1.0 / in_features if is_first else math.sqrt(6.0 / in_features) / self.omega_0
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class Siren(nn.Module):
    def __init__(self, width: int, depth: int, omega_0: float = 30.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [SineLayer(2, width, omega_0, is_first=True)]
        for _ in range(depth - 1):
            layers.append(SineLayer(width, width, omega_0))
        head = nn.Linear(width, 1)
        with torch.no_grad():
            bound = math.sqrt(6.0 / width) / float(omega_0)
            head.weight.uniform_(-bound, bound)
        layers.append(head)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@MODEL_REGISTRY.register("siren")
def build_siren(
    params: Dict[str, Any], budget: Optional[int] = None
) -> Tuple[nn.Module, Dict[str, Any]]:
    omega_0 = float(params.get("omega0", 30.0))
    depth = int(params.get("depth", 3))
    width = params.get("width")
    if width is None:
        if budget is None:
            raise ValueError("siren needs either `width` or a budget")
        width, _ = solve_width(lambda w: Siren(w, depth, omega_0), budget)
    model = Siren(int(width), depth, omega_0)
    return model, {"omega0": omega_0, "depth": depth, "width": int(width)}
