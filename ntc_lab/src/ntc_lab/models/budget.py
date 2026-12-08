"""Budget solvers: pick the free width so that every model lands on the same storage budget.

`budget` is always a number of stored scalars (float32 by default), counting
learnable features, network weights and any positional-encoding tensor.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import torch.nn as nn

from .base import MLP, count_storage_scalars


def solve_width(
    make: Callable[[int], nn.Module],
    budget: int,
    w_min: int = 4,
    w_max: int = 1024,
) -> Tuple[int, int]:
    """Largest width w whose model fits in `budget` scalars.

    The parameter count is monotone non-decreasing in w, so a binary search is exact.
    Returns (width, scalars).
    """
    lo, hi, best_w, best_n = w_min, w_max, None, -1
    while lo <= hi:
        mid = (lo + hi) // 2
        n = count_storage_scalars(make(mid))
        if n <= budget:
            best_w, best_n = mid, n
            lo = mid + 1
        else:
            hi = mid - 1
    if best_w is None:
        raise ValueError(f"budget {budget} too small for width >= {w_min}")
    return best_w, best_n


GRID_LEVELS = (1, 2, 3)
GRID_BASE_RES = (4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128)
GRID_CHANNELS = (1, 2, 3, 4, 6, 8, 12, 16)


def grid_scalars(levels: int, base_res: int, channels: int, per_level_scale: float = 2.0) -> int:
    return sum(int(round(base_res * per_level_scale**l)) ** 2 * channels for l in range(levels))


def solve_grid_config(
    budget: int,
    grid_ratio: float = 0.75,
    per_level_scale: float = 2.0,
    head_depth: int = 1,
    min_head_width: int = 4,
    pref: str = "resolution",
    min_channels: int = 2,
) -> Dict[str, int]:
    """Split `budget` between a multi-resolution feature grid and a small MLP head.

    `grid_ratio` is the share of the budget targeted for the grid.  Among all
    (levels, base_res, channels) triples that fit the target (and have at least
    `min_channels` channels) the winner is chosen by `pref`:

    * "resolution": finest level first, then more levels, then more channels
      (maximises the spatial bandwidth the grid can represent);
    * "channels": most grid scalars first, then more levels, then more channels.

    The remaining budget is spent on the head width (largest width that fits).
    """
    target = int(round(grid_ratio * budget))
    candidates: List[Tuple[int, int, int, int, int]] = []
    for levels in GRID_LEVELS:
        for base in GRID_BASE_RES:
            for ch in GRID_CHANNELS:
                if ch < min_channels:
                    continue
                n = grid_scalars(levels, base, ch, per_level_scale)
                if n > target:
                    continue
                finest = int(round(base * per_level_scale ** (levels - 1)))
                candidates.append((n, levels, ch, base, finest))
    if not candidates:
        raise ValueError(f"budget {budget} too small for any grid configuration")
    if pref == "channels":
        key = lambda c: (c[0], c[1], c[2], c[3])
    elif pref == "resolution":
        key = lambda c: (c[4], c[1], c[2], c[0])
    else:
        raise ValueError(f"unknown grid pref {pref!r}")
    candidates.sort(key=key, reverse=True)
    for n, levels, ch, base, finest in candidates:
        remaining = budget - n
        try:
            width, head_n = solve_width(
                lambda w: MLP(levels * ch, w, head_depth, 1), remaining, w_min=min_head_width
            )
        except ValueError:
            continue
        return {
            "levels": levels,
            "base_res": base,
            "channels": ch,
            "head_width": width,
            "head_depth": head_depth,
            "per_level_scale": per_level_scale,
            "grid_scalars": n,
            "head_scalars": head_n,
            "finest_res": finest,
        }
    raise ValueError(f"budget {budget} leaves no room for the grid head")
