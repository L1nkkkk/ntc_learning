"""Feature-grid capacity-allocation variants for EXP-002 Task 3.

Seven models share one skeleton (bilinear learnable grid -> decoder) and differ
only in *how the storage budget is spent*:

    grid_single_highres   one level, C = 1, resolution pushed as high as the budget allows
    grid_single_channel   one level, C > 1 (default 4), so resolution buys channels instead
    grid_multires         levels = 3 forced, C = 1 (same budget spread over scales)
    grid_uv_pe            same grid as grid_single_highres + raw (x, y) appended (0 params)
    grid_fourier_pe       same grid + fixed Fourier features of (x, y) (2m stored scalars)
    grid_sine_head        same grid + sine-activated decoder (SIREN-style head)
    grid_multires_linear  multi-resolution grid + *linear* decoder (control: strictly
                          band-limited by the finest grid, so it isolates the effect
                          of decoder nonlinearity on the grid-Nyquist question)

Why this matters: a bilinear grid at resolution G has Nyquist G/2 cycles per image,
but the decoder is nonlinear, so the *composite* function is not band-limited to
G/2.  Variants 4-6 add positional information or periodic inductive bias to the
decoder and therefore test whether the grid's Nyquist frequency is a hard limit
(it is not, mathematically) or a practical one (it may be, empirically).

Every builder records the *realised* levels / resolutions / channels / head width
and the exact scalar split in its `model_config`, and fills the budget with the
same solver as EXP-001 (binary search on head width), so the six variants are
always at the same measured storage.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .base import MODEL_REGISTRY, MLP, count_storage_scalars
from .budget import grid_scalars, solve_width
from .grid import FeatureGrid2D
from .siren import SineLayer


class SineHead(nn.Module):
    """SIREN-style decoder: sin(omega0 * Linear) layers, linear output."""

    def __init__(self, in_dim: int, width: int, depth: int, omega0: float = 30.0) -> None:
        super().__init__()
        layers: List[nn.Module] = [SineLayer(in_dim, width, omega0, is_first=True)]
        for _ in range(depth - 1):
            layers.append(SineLayer(width, width, omega0))
        head = nn.Linear(width, 1)
        with torch.no_grad():
            bound = math.sqrt(6.0 / width) / float(omega0)
            head.weight.uniform_(-bound, bound)
        layers.append(head)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GridVariant(nn.Module):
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
        posenc: str = "none",
        posenc_freqs: int = 0,
        posenc_sigma: float = 4.0,
        head_activation: str = "relu",
        omega0: float = 30.0,
        grid_lr_mult: float = 1.0,
    ) -> None:
        super().__init__()
        self.grid = FeatureGrid2D(levels, base_res, channels, per_level_scale, init_scale, seed)
        in_dim = levels * channels
        self.posenc = posenc
        if posenc == "uv":
            in_dim += 2
        elif posenc == "fourier":
            gen = torch.Generator().manual_seed(int(seed))
            b = torch.randn(int(posenc_freqs), 2, generator=gen) * float(posenc_sigma)
            self.register_buffer("B", b)
            in_dim += 2 * int(posenc_freqs)
        elif posenc != "none":
            raise ValueError(f"unknown posenc {posenc!r}")
        if head_activation == "relu":
            self.head = MLP(in_dim, head_width, head_depth, 1)
        elif head_activation == "sine":
            self.head = SineHead(in_dim, head_width, head_depth, omega0)
        elif head_activation == "linear":
            # Control: a purely linear decoder cannot create frequencies that the
            # interpolated features do not already contain, so it *is* band-limited
            # by the grid Nyquist.  Comparing it with the ReLU head isolates the
            # contribution of decoder nonlinearity.
            self.head = nn.Linear(in_dim, 1)
        else:
            raise ValueError(f"unknown head activation {head_activation!r}")
        self.grid_lr_mult = float(grid_lr_mult)

    def param_groups_spec(self):
        return [
            (list(self.grid.parameters()), self.grid_lr_mult),
            (list(self.head.parameters()), 1.0),
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [self.grid(x)]
        if self.posenc == "uv":
            feats.append(x)
        elif self.posenc == "fourier":
            proj = (2.0 * math.pi) * (x @ self.B.t())
            feats.append(torch.sin(proj))
            feats.append(torch.cos(proj))
        return self.head(torch.cat(feats, dim=-1))


def _make(
    levels: int,
    base_res: int,
    channels: int,
    head_width: int,
    head_depth: int,
    per_level_scale: float,
    init_scale: float,
    seed: int,
    posenc: str,
    posenc_freqs: int,
    posenc_sigma: float,
    head_activation: str,
    omega0: float,
    grid_lr_mult: float,
) -> GridVariant:
    return GridVariant(
        levels,
        base_res,
        channels,
        head_width,
        head_depth,
        per_level_scale,
        init_scale,
        seed,
        posenc,
        posenc_freqs,
        posenc_sigma,
        head_activation,
        omega0,
        grid_lr_mult,
    )


def _resolutions(levels: int, base_res: int, per_level_scale: float) -> List[int]:
    return [int(round(base_res * per_level_scale**l)) for l in range(levels)]


def _solve(
    budget: int,
    *,
    levels_range: Tuple[int, ...],
    channels: int,
    grid_ratio: float,
    head_depth: int,
    per_level_scale: float,
    init_scale: float,
    seed: int,
    posenc: str = "none",
    posenc_freqs: int = 0,
    posenc_sigma: float = 4.0,
    head_activation: str = "relu",
    omega0: float = 30.0,
    grid_lr_mult: float = 1.0,
    min_head_width: int = 8,
) -> Dict[str, Any]:
    """Pick (levels, base_res) with the finest top level inside the grid share.

    Ties are broken by more grid scalars, then more channels.  The head width is
    then the largest that fits in the remaining budget, exactly as in EXP-001.
    """
    target = int(round(float(grid_ratio) * budget))
    candidates: List[Tuple[Tuple[int, int, int], int, int, int]] = []
    for levels in levels_range:
        for base_res in range(4, 171):
            n = grid_scalars(levels, base_res, channels, per_level_scale)
            if n > target:
                break
            finest = int(round(base_res * per_level_scale ** (levels - 1)))
            candidates.append(((finest, n, levels), levels, base_res, n))
    if not candidates:
        raise ValueError(f"budget {budget} too small for any grid configuration")
    pe_scalars = 2 * int(posenc_freqs) if posenc == "fourier" else 0
    if head_activation == "linear":
        # no free head width: take the largest grid whose features + 1 linear layer fit
        best = None
        for key, levels, base_res, grid_n in candidates:
            in_dim = levels * channels + (2 if posenc == "uv" else 0)
            in_dim += 2 * int(posenc_freqs) if posenc == "fourier" else 0
            total = grid_n + pe_scalars + in_dim + 1
            if total <= budget and (best is None or key > best[0]):
                best = (key, levels, base_res, grid_n, total)
        if best is None:
            raise ValueError(f"budget {budget} too small for a linear-decoder grid")
        _, levels, base_res, grid_n, total = best
        cfg = {
            "levels": levels,
            "base_res": base_res,
            "channels": channels,
            "head_width": 0,
            "head_depth": 0,
            "per_level_scale": per_level_scale,
            "grid_scalars": int(grid_n),
            "head_scalars": int(total - grid_n - pe_scalars),
            "pe_scalars": int(pe_scalars),
            "finest_res": int(round(base_res * per_level_scale ** (levels - 1))),
            "resolutions": _resolutions(levels, base_res, per_level_scale),
            "grid_nyquist_cpi": float(round(base_res * per_level_scale ** (levels - 1)) / 2.0),
            "grid_ratio_target": float(grid_ratio),
            "posenc": posenc,
            "posenc_freqs": int(posenc_freqs),
            "posenc_sigma": float(posenc_sigma),
            "head_activation": head_activation,
            "omega0": None,
        }
        return cfg
    # Finest level first; fall back to smaller grids when the decoder would be starved.
    candidates.sort(key=lambda c: c[0], reverse=True)
    chosen = None
    last_exc: Exception | None = None
    for _, levels, base_res, grid_n in candidates:
        try:
            # solve_width counts the whole model (grid + positional encoding + head),
            # so the total budget is passed, not the remaining one.
            width, total = solve_width(
                lambda w: _make(
                    levels, base_res, channels, w, head_depth, per_level_scale, init_scale,
                    seed, posenc, posenc_freqs, posenc_sigma, head_activation, omega0, grid_lr_mult,
                ),
                budget,
                w_min=min_head_width,
            )
        except ValueError as exc:
            last_exc = exc
            continue
        chosen = (levels, base_res, grid_n, width, total - grid_n - pe_scalars)
        break
    if chosen is None:
        raise ValueError(f"budget {budget} leaves no room for the decoder: {last_exc}")
    levels, base_res, grid_n, width, head_n = chosen
    pe_scalars = 2 * int(posenc_freqs) if posenc == "fourier" else 0
    cfg = {
        "levels": levels,
        "base_res": base_res,
        "channels": channels,
        "head_width": int(width),
        "head_depth": head_depth,
        "per_level_scale": per_level_scale,
        "grid_scalars": int(grid_n),
        "head_scalars": int(head_n),
        "pe_scalars": int(pe_scalars),
        "finest_res": int(round(base_res * per_level_scale ** (levels - 1))),
        "resolutions": _resolutions(levels, base_res, per_level_scale),
        "grid_nyquist_cpi": float(round(base_res * per_level_scale ** (levels - 1)) / 2.0),
        "grid_ratio_target": float(grid_ratio),
        "posenc": posenc,
        "posenc_freqs": int(posenc_freqs),
        "posenc_sigma": float(posenc_sigma),
        "head_activation": head_activation,
        "omega0": float(omega0) if head_activation == "sine" else None,
    }
    return cfg


_VARIANT_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "grid_single_highres": {"levels_range": (1,), "channels": 1},
    "grid_single_channel": {"levels_range": (1,), "channels": 4},
    "grid_multires": {"levels_range": (3,), "channels": 1},
    "grid_uv_pe": {"levels_range": (1,), "channels": 1, "posenc": "uv"},
    "grid_fourier_pe": {
        "levels_range": (1,),
        "channels": 1,
        "posenc": "fourier",
        "posenc_freqs": 8,
        "posenc_sigma": 8.0,
    },
    "grid_sine_head": {"levels_range": (1,), "channels": 1, "head_activation": "sine"},
    "grid_multires_linear": {"levels_range": (3,), "channels": 1, "head_activation": "linear"},
}


def _build(variant: str, params: Dict[str, Any], budget: Optional[int]) -> Tuple[nn.Module, Dict[str, Any]]:
    defaults = _VARIANT_DEFAULTS[variant]
    head_depth = int(params.get("head_depth", 1))
    per_level_scale = float(params.get("per_level_scale", 2.0))
    init_scale = float(params.get("init_scale", 0.1))
    seed = int(params.get("seed", 0))
    grid_lr_mult = float(params.get("grid_lr_mult", 1.0))
    posenc = str(params.get("posenc", defaults.get("posenc", "none")))
    posenc_freqs = int(params.get("posenc_freqs", defaults.get("posenc_freqs", 16)))
    posenc_sigma = float(params.get("posenc_sigma", defaults.get("posenc_sigma", 4.0)))
    head_activation = str(params.get("head_activation", defaults.get("head_activation", "relu")))
    omega0 = float(params.get("omega0") or 30.0)
    if head_activation == "linear":
        head_depth = 0
    channels = int(params.get("channels", defaults["channels"]))
    levels_range = tuple(params.get("levels_range", defaults["levels_range"]))

    explicit = all(k in params for k in ("levels", "base_res", "channels", "head_width"))
    if explicit:
        cfg = {
            "levels": int(params["levels"]),
            "base_res": int(params["base_res"]),
            "channels": int(params["channels"]),
            "head_width": int(params["head_width"]),
            "head_depth": head_depth,
            "per_level_scale": per_level_scale,
            "grid_scalars": grid_scalars(
                int(params["levels"]), int(params["base_res"]), int(params["channels"]), per_level_scale
            ),
            "pe_scalars": 2 * posenc_freqs if posenc == "fourier" else 0,
            "finest_res": int(round(int(params["base_res"]) * per_level_scale ** (int(params["levels"]) - 1))),
            "resolutions": _resolutions(int(params["levels"]), int(params["base_res"]), per_level_scale),
            "posenc": posenc,
            "posenc_freqs": posenc_freqs,
            "posenc_sigma": posenc_sigma,
            "head_activation": head_activation,
            "omega0": omega0 if head_activation == "sine" else None,
        }
    else:
        if budget is None:
            raise ValueError(f"{variant} needs a budget or explicit levels/base_res/channels/head_width")
        cfg = _solve(
            budget,
            levels_range=levels_range,
            channels=channels,
            grid_ratio=float(params.get("grid_ratio", 0.9)),
            head_depth=head_depth,
            per_level_scale=per_level_scale,
            init_scale=init_scale,
            seed=seed,
            posenc=posenc,
            posenc_freqs=posenc_freqs,
            posenc_sigma=posenc_sigma,
            head_activation=head_activation,
            omega0=omega0,
            grid_lr_mult=grid_lr_mult,
        )
    model = _make(
        cfg["levels"], cfg["base_res"], cfg["channels"], cfg["head_width"], head_depth,
        per_level_scale, init_scale, seed, cfg["posenc"], posenc_freqs, posenc_sigma,
        head_activation, omega0, grid_lr_mult,
    )
    total = count_storage_scalars(model)
    cfg.update(
        {
            "head_scalars": int(total - cfg["grid_scalars"] - cfg["pe_scalars"]),
            "scalars_total": int(total),
            "init_scale": init_scale,
            "seed": seed,
            "grid_lr_mult": grid_lr_mult,
            "variant": variant,
        }
    )
    return model, cfg


@MODEL_REGISTRY.register("grid_single_highres")
def build_grid_single_highres(params: Dict[str, Any], budget: Optional[int] = None):
    return _build("grid_single_highres", params, budget)


@MODEL_REGISTRY.register("grid_single_channel")
def build_grid_single_channel(params: Dict[str, Any], budget: Optional[int] = None):
    return _build("grid_single_channel", params, budget)


@MODEL_REGISTRY.register("grid_multires")
def build_grid_multires(params: Dict[str, Any], budget: Optional[int] = None):
    return _build("grid_multires", params, budget)


@MODEL_REGISTRY.register("grid_uv_pe")
def build_grid_uv_pe(params: Dict[str, Any], budget: Optional[int] = None):
    return _build("grid_uv_pe", params, budget)


@MODEL_REGISTRY.register("grid_fourier_pe")
def build_grid_fourier_pe(params: Dict[str, Any], budget: Optional[int] = None):
    return _build("grid_fourier_pe", params, budget)


@MODEL_REGISTRY.register("grid_sine_head")
def build_grid_sine_head(params: Dict[str, Any], budget: Optional[int] = None):
    return _build("grid_sine_head", params, budget)


@MODEL_REGISTRY.register("grid_multires_linear")
def build_grid_multires_linear(params: Dict[str, Any], budget: Optional[int] = None):
    return _build("grid_multires_linear", params, budget)
