"""Model zoo: every model is registered under a name and built from (params, budget)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch.nn as nn

from . import fourier, grid, mlp, siren  # noqa: F401  (import registers the builders)
from .base import MODEL_REGISTRY, MLP, count_storage_scalars
from .budget import solve_grid_config, solve_width

MODEL_DESCRIPTIONS = {
    "relu_mlp": "普通 ReLU 坐标 MLP",
    "fourier_mlp": "Fourier Features + ReLU MLP",
    "siren": "SIREN（正弦激活 + SIREN 初始化）",
    "feature_grid": "可学习 Feature Grid + ReLU MLP",
}


def build_model(
    name: str, params: Dict[str, Any], budget: Optional[int] = None
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Return (model, resolved_config). `budget` is the storage budget in scalars."""
    return MODEL_REGISTRY.get(name)(params, budget)


__all__ = [
    "MODEL_REGISTRY",
    "MODEL_DESCRIPTIONS",
    "MLP",
    "build_model",
    "count_storage_scalars",
    "solve_width",
    "solve_grid_config",
]
