"""Model zoo: every model is registered under a name and built from (params, budget)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch.nn as nn

from . import fourier, grid, grid_variants, mlp, siren  # noqa: F401  (import registers the builders)
from .base import MODEL_REGISTRY, MLP, count_storage_scalars
from .budget import solve_grid_config, solve_width

MODEL_DESCRIPTIONS = {
    "relu_mlp": "普通 ReLU 坐标 MLP",
    "fourier_mlp": "Fourier Features + ReLU MLP",
    "siren": "SIREN（正弦激活 + SIREN 初始化）",
    "feature_grid": "可学习 Feature Grid + ReLU MLP",
    "grid_single_highres": "单层高分辨率单通道 Grid + ReLU 解码器",
    "grid_single_channel": "单层多通道 Grid（分辨率换通道）+ ReLU 解码器",
    "grid_multires": "强制 3 层多分辨率 Grid + ReLU 解码器",
    "grid_uv_pe": "单层高分辨率 Grid + 原始 UV 位置输入 + ReLU 解码器",
    "grid_fourier_pe": "单层高分辨率 Grid + Fourier Features + ReLU 解码器",
    "grid_sine_head": "单层高分辨率 Grid + 正弦激活解码器",
    "grid_multires_linear": "多分辨率 Grid + 线性解码器（Nyquist 上限对照）",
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
