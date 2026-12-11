"""Learnable multi-resolution feature grid + small ReLU MLP head.

For level l with resolution G_l the grid is a learnable tensor F_l in R^{G_l x G_l x C}.
Coordinates x in [-1, 1]^2 are mapped to continuous grid coordinates

    g = (x + 1) / 2 * (G_l - 1),   i0 = floor(g) (clamped to G_l - 2),   f = g - i0

and the feature is the bilinear interpolation

    F[i0y, i0x] (1-fx)(1-fy) + F[i0y, i1x] fx (1-fy)
  + F[i1y, i0x] (1-fx) fy    + F[i1y, i1x] fx fy          ->  [N, C]

Levels are concatenated -> [N, L*C] and decoded by the MLP head.

Implementation note. The four corner gathers use ``index_select`` on a flattened
grid rather than ``F.grid_sample``: grid_sample is ~5x faster on this GPU, but its
CUDA backward uses atomics and is *not* bitwise deterministic, which breaks run-to-run
reproducibility of the loss trace (measured drift 5e-8 after 400 steps). index_select
is bitwise deterministic and gives the exact same values as advanced indexing
(measured max |diff| = 0.0) while being ~1.7x faster than ``grid[iy0, ix0]`` gathers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import MODEL_REGISTRY, MLP
from .budget import grid_scalars, solve_grid_config, solve_width


class FeatureGrid2D(nn.Module):
    def __init__(
        self,
        levels: int,
        base_res: int,
        channels: int,
        per_level_scale: float = 2.0,
        init_scale: float = 0.1,
        seed: int = 0,
        use_grid_sample: bool = False,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(int(seed))
        grids: List[nn.Parameter] = []
        for level in range(levels):
            res = int(round(base_res * per_level_scale**level))
            g = (torch.rand(res, res, channels, generator=gen) * 2.0 - 1.0) * float(init_scale)
            grids.append(nn.Parameter(g))
        self.grids = nn.ParameterList(grids)
        self.resolutions = [int(g.shape[0]) for g in grids]
        self.channels = int(channels)
        self.use_grid_sample = bool(use_grid_sample)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        if self.use_grid_sample:
            grid_xy = coords.view(1, 1, -1, 2)
            feats = []
            for grid in self.grids:
                g4 = grid.permute(2, 0, 1).unsqueeze(0)
                out = F.grid_sample(
                    g4, grid_xy, mode="bilinear", padding_mode="border", align_corners=True
                )
                feats.append(out.squeeze(0).squeeze(1).t())
            return torch.cat(feats, dim=-1)
        feats = []
        for grid in self.grids:
            res = grid.shape[0]
            flat = grid.reshape(-1, self.channels)
            g = (coords + 1.0) * 0.5 * (res - 1)
            g = g.clamp(0.0, res - 1.0)
            i0 = torch.floor(g).long().clamp(max=res - 2)
            f = g - i0.to(g.dtype)
            base = i0[:, 1] * res + i0[:, 0]
            fx, fy = f[:, 0:1], f[:, 1:2]
            v00 = flat.index_select(0, base)
            v10 = flat.index_select(0, base + 1)
            v01 = flat.index_select(0, base + res)
            v11 = flat.index_select(0, base + res + 1)
            feats.append(
                v00 * (1.0 - fx) * (1.0 - fy)
                + v10 * fx * (1.0 - fy)
                + v01 * (1.0 - fx) * fy
                + v11 * fx * fy
            )
        return torch.cat(feats, dim=-1)


class FeatureGridMLP(nn.Module):
    def __init__(
        self,
        levels: int,
        base_res: int,
        channels: int,
        head_width: int,
        head_depth: int = 1,
        per_level_scale: float = 2.0,
        init_scale: float = 0.1,
        seed: int = 0,
        grid_lr_mult: float = 1.0,
    ) -> None:
        super().__init__()
        self.grid = FeatureGrid2D(levels, base_res, channels, per_level_scale, init_scale, seed)
        self.head = MLP(levels * channels, head_width, head_depth, 1)
        self.grid_lr_mult = float(grid_lr_mult)

    def param_groups_spec(self):
        """(parameters, lr multiplier) pairs; the grid may use its own learning rate."""
        return [
            (list(self.grid.parameters()), self.grid_lr_mult),
            (list(self.head.parameters()), 1.0),
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.grid(x))


@MODEL_REGISTRY.register("feature_grid")
def build_feature_grid(
    params: Dict[str, Any], budget: Optional[int] = None
) -> Tuple[nn.Module, Dict[str, Any]]:
    per_level_scale = float(params.get("per_level_scale", 2.0))
    init_scale = float(params.get("init_scale", 0.1))
    head_depth = int(params.get("head_depth", 1))
    seed = int(params.get("seed", 0))
    grid_lr_mult = float(params.get("grid_lr_mult", 1.0))
    explicit = all(k in params for k in ("levels", "base_res", "channels"))
    if explicit:
        levels = int(params["levels"])
        base_res = int(params["base_res"])
        channels = int(params["channels"])
        grid_n = grid_scalars(levels, base_res, channels, per_level_scale)
        head_width = params.get("head_width")
        if head_width is None:
            if budget is None:
                raise ValueError("feature_grid needs `head_width` or a budget")
            head_width, _ = solve_width(
                lambda w: MLP(levels * channels, w, head_depth, 1), budget - grid_n
            )
        cfg = {
            "levels": levels,
            "base_res": base_res,
            "channels": channels,
            "head_width": int(head_width),
            "head_depth": head_depth,
            "per_level_scale": per_level_scale,
            "grid_scalars": grid_n,
            "finest_res": int(round(base_res * per_level_scale ** (levels - 1))),
        }
    else:
        if budget is None:
            raise ValueError("feature_grid needs a budget (or explicit levels/base_res/channels)")
        grid_ratio = float(params.get("grid_ratio", 0.75))
        cfg = solve_grid_config(
            budget,
            grid_ratio=grid_ratio,
            per_level_scale=per_level_scale,
            head_depth=head_depth,
            pref=str(params.get("grid_pref", "resolution")),
            min_channels=int(params.get("grid_min_channels", 2)),
        )
    model = FeatureGridMLP(
        cfg["levels"],
        cfg["base_res"],
        cfg["channels"],
        cfg["head_width"],
        head_depth,
        per_level_scale,
        init_scale,
        seed,
        grid_lr_mult,
    )
    cfg = dict(cfg)
    cfg.update(
        {
            "init_scale": init_scale,
            "seed": seed,
            "grid_ratio": params.get("grid_ratio"),
            "grid_pref": params.get("grid_pref", "resolution"),
            "grid_lr_mult": grid_lr_mult,
        }
    )
    return model, cfg
