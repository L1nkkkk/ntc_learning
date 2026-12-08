"""Shared building blocks and the model registry."""

from __future__ import annotations

import torch.nn as nn

from ..registry import Registry

MODEL_REGISTRY: Registry = Registry("model")


def count_storage_scalars(model: nn.Module) -> int:
    """Number of scalars that must be kept to evaluate the model.

    Counts every trainable parameter *and* every registered buffer (e.g. the
    Fourier frequency matrix), because all of them are needed at decode time.
    """
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n += sum(b.numel() for b in model.buffers())
    return int(n)


class MLP(nn.Module):
    """ReLU MLP:  h_l = ReLU(h_{l-1} W_l^T + b_l),  y = h_L W_out^T + b_out.

    in_dim -> [width] x depth (hidden layers) -> out_dim
    """

    def __init__(self, in_dim: int, width: int, depth: int, out_dim: int = 1) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
