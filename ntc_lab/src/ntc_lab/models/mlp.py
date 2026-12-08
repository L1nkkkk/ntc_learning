"""Plain ReLU coordinate MLP."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch.nn as nn

from .base import MODEL_REGISTRY, MLP
from .budget import solve_width


@MODEL_REGISTRY.register("relu_mlp")
def build_relu_mlp(
    params: Dict[str, Any], budget: Optional[int] = None
) -> Tuple[nn.Module, Dict[str, Any]]:
    depth = int(params.get("depth", 3))
    width = params.get("width")
    if width is None:
        if budget is None:
            raise ValueError("relu_mlp needs either `width` or a budget")
        width, _ = solve_width(lambda w: MLP(2, w, depth, 1), budget)
    model = MLP(2, int(width), depth, 1)
    return model, {"depth": depth, "width": int(width)}
