"""Four foundational multi-channel neural architectures (Models A, B, C, D) for EXP-003.

2x2 Factorial Design isolating spatial feature sharing vs decoder weight sharing:
  - Model A (`pbr_model_a_equal`, `pbr_model_a_prop`):
      Independent Feature Grid + Independent MLP per texture map.
      Supports equal per-map budget (`a_equal`) and channel-proportional budget (`a_prop`).
  - Model B (`pbr_model_b`):
      Shared Feature Grid + Independent MLP per texture map.
  - Model C (`pbr_model_c`):
      Independent Feature Grids per map + Shared Conditional MLP (with explicit map ID conditioning).
  - Model D (`pbr_model_d`):
      Shared Feature Grid + Shared Multi-Output MLP (`UV -> Grid -> Latent -> MLP -> All Channels`).

All models store weights/grids in fp32 (no QAT / low-bit quantization in EXP-003) and count every
trainable parameter and registered buffer identically via `count_storage_scalars`.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..data.pbr import MapSpec
from .base import MLP, MODEL_REGISTRY, count_storage_scalars
from .budget import grid_scalars, solve_width
from .grid import FeatureGrid2D

_BASE_RES_CANDIDATES = (4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 112, 128)
_LEVEL_CANDIDATES = (1, 2, 3)
_CHANNEL_CANDIDATES = (2, 3, 4, 6, 8, 12, 16, 1)


def _solve_single_grid_spec(
    target_grid_scalars: int,
    *,
    levels_candidates: Sequence[int] = _LEVEL_CANDIDATES,
    channels_candidates: Sequence[int] = _CHANNEL_CANDIDATES,
    per_level_scale: float = 2.0,
    min_channels: int = 2,
    pref: str = "resolution",
) -> List[Tuple[int, int, int, int, int]]:
    """Return sorted list of feasible (n_scalars, levels, base_res, ch, finest) <= target."""
    cands: List[Tuple[int, int, int, int, int]] = []
    for lv in levels_candidates:
        for base in _BASE_RES_CANDIDATES:
            for ch in channels_candidates:
                if ch < min_channels:
                    continue
                n = grid_scalars(lv, base, ch, per_level_scale)
                if n > target_grid_scalars:
                    continue
                finest = int(round(base * per_level_scale ** (lv - 1)))
                cands.append((n, lv, base, ch, finest))
    if not cands and min_channels > 1:
        return _solve_single_grid_spec(
            target_grid_scalars,
            levels_candidates=levels_candidates,
            channels_candidates=(1, 2, 3, 4),
            per_level_scale=per_level_scale,
            min_channels=1,
            pref=pref,
        )
    if pref == "channels":
        cands.sort(key=lambda c: (c[0], c[1], c[3], c[4]), reverse=True)
    else:
        cands.sort(key=lambda c: (c[4], c[1], c[3], c[0]), reverse=True)
    return cands


class _SingleMapBranch(nn.Module):
    def __init__(
        self,
        levels: int,
        base_res: int,
        channels: int,
        head_width: int,
        head_depth: int,
        out_ch: int,
        per_level_scale: float = 2.0,
        init_scale: float = 0.1,
        seed: int = 0,
        use_grid_sample: bool = False,
    ) -> None:
        super().__init__()
        self.grid = FeatureGrid2D(
            levels, base_res, channels, per_level_scale, init_scale, seed, use_grid_sample=use_grid_sample
        )
        self.head = MLP(levels * channels, head_width, head_depth, out_ch)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.head(self.grid(coords))


class PBRModelA(nn.Module):
    """Model A: Completely independent Feature Grid + MLP per texture map."""

    arch_name = "model_a"

    def __init__(
        self,
        map_specs: Sequence[Dict[str, Any]],
        branch_cfgs: Sequence[Dict[str, Any]],
        init_scale: float = 0.1,
        seed: int = 0,
        grid_lr_mult: float = 10.0,
        use_grid_sample: bool = False,
    ) -> None:
        super().__init__()
        self.map_specs = list(map_specs)
        self.branch_cfgs = list(branch_cfgs)
        self.grid_lr_mult = float(grid_lr_mult)
        branches: List[_SingleMapBranch] = []
        for idx, (ms, bc) in enumerate(zip(self.map_specs, self.branch_cfgs)):
            branches.append(
                _SingleMapBranch(
                    levels=bc["levels"],
                    base_res=bc["base_res"],
                    channels=bc["channels"],
                    head_width=bc["head_width"],
                    head_depth=bc["head_depth"],
                    out_ch=int(ms["num_ch"]),
                    per_level_scale=float(bc.get("per_level_scale", 2.0)),
                    init_scale=init_scale,
                    seed=int(seed) + 17 * idx,
                    use_grid_sample=use_grid_sample,
                )
            )
        self.branches = nn.ModuleList(branches)

    def param_groups_spec(self):
        grid_params = []
        head_params = []
        for b in self.branches:
            grid_params.extend(b.grid.parameters())
            head_params.extend(b.head.parameters())
        return [(grid_params, self.grid_lr_mult), (head_params, 1.0)]

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return torch.cat([b(coords) for b in self.branches], dim=-1)


class PBRModelB(nn.Module):
    """Model B: Shared Feature Grid + Independent per-map MLP decoders."""

    arch_name = "model_b"

    def __init__(
        self,
        map_specs: Sequence[Dict[str, Any]],
        levels: int,
        base_res: int,
        channels: int,
        head_widths: Sequence[int],
        head_depth: int,
        per_level_scale: float = 2.0,
        init_scale: float = 0.1,
        seed: int = 0,
        grid_lr_mult: float = 10.0,
        use_grid_sample: bool = False,
    ) -> None:
        super().__init__()
        self.map_specs = list(map_specs)
        self.grid_lr_mult = float(grid_lr_mult)
        self.grid = FeatureGrid2D(
            levels, base_res, channels, per_level_scale, init_scale, seed, use_grid_sample=use_grid_sample
        )
        in_dim = levels * channels
        self.heads = nn.ModuleList(
            [MLP(in_dim, int(w), head_depth, int(ms["num_ch"])) for ms, w in zip(self.map_specs, head_widths)]
        )

    def param_groups_spec(self):
        head_params = []
        for h in self.heads:
            head_params.extend(h.parameters())
        return [(list(self.grid.parameters()), self.grid_lr_mult), (head_params, 1.0)]

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        z = self.grid(coords)
        return torch.cat([h(z) for h in self.heads], dim=-1)


class PBRModelC(nn.Module):
    """Model C: Independent per-map Feature Grids + Shared Conditional MLP decoder.

    Each map `m` evaluates its own private grid `grids[m](coords)`, concatenates an explicit
    one-hot map condition vector `cond_bank[m]` of size M, and passes through ONE shared MLP.
    """

    arch_name = "model_c"

    def __init__(
        self,
        map_specs: Sequence[Dict[str, Any]],
        grid_cfgs: Sequence[Dict[str, Any]],
        head_width: int,
        head_depth: int,
        per_level_scale: float = 2.0,
        init_scale: float = 0.1,
        seed: int = 0,
        grid_lr_mult: float = 10.0,
        use_grid_sample: bool = False,
    ) -> None:
        super().__init__()
        self.map_specs = list(map_specs)
        self.grid_lr_mult = float(grid_lr_mult)
        m_count = len(self.map_specs)
        max_ch = max(int(ms["num_ch"]) for ms in self.map_specs)
        grids: List[FeatureGrid2D] = []
        for idx, gc in enumerate(grid_cfgs):
            grids.append(
                FeatureGrid2D(
                    gc["levels"],
                    gc["base_res"],
                    gc["channels"],
                    per_level_scale,
                    init_scale,
                    seed=int(seed) + 17 * idx,
                    use_grid_sample=use_grid_sample,
                )
            )
        self.grids = nn.ModuleList(grids)
        feat_dim = grid_cfgs[0]["levels"] * grid_cfgs[0]["channels"]
        # Explicit registered condition matrix so its storage is accounted transparently.
        self.register_buffer("cond_bank", torch.eye(m_count, dtype=torch.float32))
        self.head = MLP(feat_dim + m_count, int(head_width), int(head_depth), max_ch)

    def param_groups_spec(self):
        grid_params = []
        for g in self.grids:
            grid_params.extend(g.parameters())
        return [(grid_params, self.grid_lr_mult), (list(self.head.parameters()), 1.0)]

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        n = coords.shape[0]
        m_cnt = len(self.grids)
        inputs: List[torch.Tensor] = []
        for idx, grid in enumerate(self.grids):
            z = grid(coords)
            cond = self.cond_bank[idx].unsqueeze(0).expand(n, -1)
            inputs.append(torch.cat([z, cond], dim=-1))
        y_all = self.head(torch.cat(inputs, dim=0)).view(m_cnt, n, -1)
        outs = [y_all[idx, :, : int(ms["num_ch"])] for idx, ms in enumerate(self.map_specs)]
        return torch.cat(outs, dim=-1)


class PBRModelD(nn.Module):
    """Model D: Shared Feature Grid + Shared Multi-Output MLP (`UV -> Grid -> Latent -> MLP -> All Channels`)."""

    arch_name = "model_d"

    def __init__(
        self,
        map_specs: Sequence[Dict[str, Any]],
        levels: int,
        base_res: int,
        channels: int,
        head_width: int,
        head_depth: int,
        per_level_scale: float = 2.0,
        init_scale: float = 0.1,
        seed: int = 0,
        grid_lr_mult: float = 10.0,
        use_grid_sample: bool = False,
    ) -> None:
        super().__init__()
        self.map_specs = list(map_specs)
        self.grid_lr_mult = float(grid_lr_mult)
        total_ch = sum(int(ms["num_ch"]) for ms in self.map_specs)
        self.grid = FeatureGrid2D(
            levels, base_res, channels, per_level_scale, init_scale, seed, use_grid_sample=use_grid_sample
        )
        self.head = MLP(levels * channels, int(head_width), int(head_depth), total_ch)

    def param_groups_spec(self):
        return [(list(self.grid.parameters()), self.grid_lr_mult), (list(self.head.parameters()), 1.0)]

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.head(self.grid(coords))


# --------------------------------------------------------------------------------------
# Budget Allocation & Builders (All fitting exact scalar budget <= B)
# --------------------------------------------------------------------------------------

def _allocate_sub_budgets(
    map_specs: Sequence[Dict[str, Any]],
    total_budget: int,
    scheme: str,
) -> List[int]:
    """Allocate integer scalar budgets summing to <= total_budget."""
    m = len(map_specs)
    if scheme == "equal":
        base = total_budget // m
        rem = total_budget - base * m
        # Give any integer remainder to larger-channel maps first
        order = sorted(range(m), key=lambda i: (-int(map_specs[i]["num_ch"]), i))
        out = [base] * m
        for i in order[:rem]:
            out[i] += 1
        return out
    if scheme == "prop":
        total_ch = sum(int(ms["num_ch"]) for ms in map_specs)
        raw = [total_budget * int(ms["num_ch"]) / total_ch for ms in map_specs]
        out = [int(math.floor(x)) for x in raw]
        rem = total_budget - sum(out)
        fracs = sorted(range(m), key=lambda i: -(raw[i] - out[i]))
        for i in fracs[:rem]:
            out[i] += 1
        return out
    raise ValueError(f"Unknown allocation scheme {scheme!r}")


import math


def _solve_branch(
    out_ch: int,
    budget: int,
    grid_ratio: float,
    head_depth: int,
    per_level_scale: float,
    min_head_width: int = 4,
    pref: str = "resolution",
) -> Dict[str, Any]:
    target_g = max(16, int(round(grid_ratio * budget)))
    cands = _solve_single_grid_spec(target_g, per_level_scale=per_level_scale, min_channels=2, pref=pref)
    if not cands:
        cands = _solve_single_grid_spec(budget - 32, per_level_scale=per_level_scale, min_channels=1, pref=pref)
    for grid_n, lv, base, ch, finest in cands:
        rem = budget - grid_n
        if rem <= 0:
            continue
        try:
            w, head_n = solve_width(
                lambda width: MLP(lv * ch, width, head_depth, out_ch),
                rem,
                w_min=min_head_width,
                w_max=1024,
            )
            return {
                "levels": lv,
                "base_res": base,
                "channels": ch,
                "head_width": int(w),
                "head_depth": int(head_depth),
                "per_level_scale": float(per_level_scale),
                "grid_scalars": int(grid_n),
                "head_scalars": int(head_n),
                "finest_res": int(finest),
            }
        except ValueError:
            continue
    raise ValueError(f"Branch budget {budget} too small for out_ch={out_ch}, head_depth={head_depth}")


def _heads_pack_module(in_dim: int, width: int, depth: int, out_chs: Sequence[int]) -> nn.Module:
    return nn.ModuleList([MLP(in_dim, width, depth, ch) for ch in out_chs])


def build_pbr_model(
    arch: str,
    map_specs: Sequence[MapSpec | Dict[str, Any]],
    budget_scalars: Optional[int],
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Build Model A (`model_a_equal`, `model_a_prop`), B (`model_b`), C (`model_c`), or D (`model_d`)."""
    params = dict(params or {})
    ms_dicts = [asdict(m) if isinstance(m, MapSpec) else dict(m) for m in map_specs]
    grid_ratio = float(params.get("grid_ratio", 0.75))
    head_depth = int(params.get("head_depth", 2))
    per_level_scale = float(params.get("per_level_scale", 2.0))
    init_scale = float(params.get("init_scale", 0.1))
    seed = int(params.get("seed", 0))
    grid_lr_mult = float(params.get("grid_lr_mult", 10.0))
    pref = str(params.get("grid_pref", "resolution"))
    min_channels = int(params.get("min_channels", 2))
    use_grid_sample = bool(params.get("use_grid_sample", False))

    # Support explicit rebuild from saved model_config (for payload roundtrip verification)
    if budget_scalars is None and "resolved" in params:
        rcfg = params["resolved"]
        ugs = bool(rcfg.get("use_grid_sample", use_grid_sample))
        if arch in ("model_a_equal", "model_a_prop"):
            m = PBRModelA(ms_dicts, rcfg["branches"], init_scale, seed, grid_lr_mult, use_grid_sample=ugs)
        elif arch == "model_b":
            m = PBRModelB(
                ms_dicts,
                rcfg["levels"],
                rcfg["base_res"],
                rcfg["channels"],
                rcfg["head_widths"],
                rcfg["head_depth"],
                per_level_scale,
                init_scale,
                seed,
                grid_lr_mult,
                use_grid_sample=ugs,
            )
        elif arch == "model_c":
            m = PBRModelC(
                ms_dicts,
                rcfg["grids"],
                rcfg["head_width"],
                rcfg["head_depth"],
                per_level_scale,
                init_scale,
                seed,
                grid_lr_mult,
                use_grid_sample=ugs,
            )
        elif arch == "model_d":
            m = PBRModelD(
                ms_dicts,
                rcfg["levels"],
                rcfg["base_res"],
                rcfg["channels"],
                rcfg["head_width"],
                rcfg["head_depth"],
                per_level_scale,
                init_scale,
                seed,
                grid_lr_mult,
                use_grid_sample=ugs,
            )
        else:
            raise KeyError(f"Unknown PBR arch {arch!r}")
        return m, rcfg

    if budget_scalars is None:
        raise ValueError("budget_scalars is required unless params['resolved'] is supplied")
    B = int(budget_scalars)

    if arch in ("model_a_equal", "model_a_prop"):
        scheme = "equal" if arch == "model_a_equal" else "prop"
        sub_budgets = _allocate_sub_budgets(ms_dicts, B, scheme)
        branch_cfgs = [
            _solve_branch(
                int(ms["num_ch"]),
                sub_b,
                grid_ratio=grid_ratio,
                head_depth=head_depth,
                per_level_scale=per_level_scale,
                min_head_width=4,
                pref=pref,
            )
            for ms, sub_b in zip(ms_dicts, sub_budgets)
        ]
        model = PBRModelA(ms_dicts, branch_cfgs, init_scale, seed, grid_lr_mult, use_grid_sample=use_grid_sample)
        rcfg = {
            "arch": arch,
            "alloc_scheme": scheme,
            "branches": branch_cfgs,
            "grid_scalars": int(sum(bc["grid_scalars"] for bc in branch_cfgs)),
            "head_scalars": int(sum(bc["head_scalars"] for bc in branch_cfgs)),
            "buffer_scalars": 0,
            "scalars_total": count_storage_scalars(model),
            "grid_ratio": grid_ratio,
            "head_depth": head_depth,
            "per_level_scale": per_level_scale,
            "init_scale": init_scale,
            "grid_lr_mult": grid_lr_mult,
            "use_grid_sample": use_grid_sample,
            "seed": seed,
            "precision": "fp32",
        }
        return model, rcfg

    if arch == "model_b":
        out_chs = [int(ms["num_ch"]) for ms in ms_dicts]
        cands = _solve_single_grid_spec(
            int(round(grid_ratio * B)),
            per_level_scale=per_level_scale,
            min_channels=min_channels,
            pref=pref,
        )
        chosen = None
        for grid_n, lv, base, ch, finest in cands:
            rem = B - grid_n
            if rem <= 0:
                continue
            try:
                w, head_n = solve_width(
                    lambda width: _heads_pack_module(lv * ch, width, head_depth, out_chs),
                    rem,
                    w_min=4,
                    w_max=512,
                )
            except ValueError:
                continue
            chosen = (grid_n, lv, base, ch, finest, w, head_n)
            break
        if chosen is None:
            raise ValueError(f"model_b budget {B} too small for M={len(ms_dicts)} heads")
        grid_n, lv, base, ch, finest, w, head_n = chosen
        head_widths = [int(w)] * len(ms_dicts)
        model = PBRModelB(
            ms_dicts,
            lv,
            base,
            ch,
            head_widths,
            head_depth,
            per_level_scale,
            init_scale,
            seed,
            grid_lr_mult,
            use_grid_sample=use_grid_sample,
        )
        rcfg = {
            "arch": arch,
            "levels": int(lv),
            "base_res": int(base),
            "channels": int(ch),
            "finest_res": int(finest),
            "head_widths": head_widths,
            "head_depth": int(head_depth),
            "per_level_scale": float(per_level_scale),
            "grid_scalars": int(grid_n),
            "head_scalars": int(head_n),
            "buffer_scalars": 0,
            "scalars_total": count_storage_scalars(model),
            "grid_ratio": grid_ratio,
            "init_scale": init_scale,
            "grid_lr_mult": grid_lr_mult,
            "use_grid_sample": use_grid_sample,
            "seed": seed,
            "precision": "fp32",
        }
        return model, rcfg

    if arch == "model_c":
        m_count = len(ms_dicts)
        max_ch = max(int(ms["num_ch"]) for ms in ms_dicts)
        cond_scalars = m_count * m_count
        alloc_scheme = str(params.get("alloc_scheme", "prop"))
        target_grid_total = max(m_count * 16, int(round(grid_ratio * (B - cond_scalars))))
        grid_budgets = _allocate_sub_budgets(ms_dicts, target_grid_total, alloc_scheme)

        # Shared (levels, channels) across private grids so feat_dim matches shared conditional MLP
        chosen = None
        min_grid_b = min(grid_budgets)
        base_cands = _solve_single_grid_spec(
            min_grid_b, per_level_scale=per_level_scale, min_channels=min_channels, pref=pref
        )
        # Try (lv, ch) combinations sorted by finest potential across maps
        seen_lc = set()
        lc_pairs: List[Tuple[int, int]] = []
        for _, lv, _, ch, _ in base_cands:
            if (lv, ch) not in seen_lc:
                seen_lc.add((lv, ch))
                lc_pairs.append((lv, ch))
        for lv, ch in lc_pairs:
            grid_cfgs: List[Dict[str, Any]] = []
            ok = True
            for gb in grid_budgets:
                best_base = None
                for base in _BASE_RES_CANDIDATES:
                    gn = grid_scalars(lv, base, ch, per_level_scale)
                    if gn <= gb:
                        best_base = (base, gn, int(round(base * per_level_scale ** (lv - 1))))
                if best_base is None:
                    ok = False
                    break
                grid_cfgs.append(
                    {
                        "levels": int(lv),
                        "base_res": int(best_base[0]),
                        "channels": int(ch),
                        "grid_scalars": int(best_base[1]),
                        "finest_res": int(best_base[2]),
                    }
                )
            if not ok:
                continue
            grid_n = sum(g["grid_scalars"] for g in grid_cfgs)
            rem = B - grid_n - cond_scalars
            if rem <= 0:
                continue
            try:
                w, head_n = solve_width(
                    lambda width: MLP(lv * ch + m_count, width, head_depth, max_ch),
                    rem,
                    w_min=4,
                    w_max=1024,
                )
            except ValueError:
                continue
            chosen = (grid_cfgs, grid_n, w, head_n)
            break
        if chosen is None:
            raise ValueError(f"model_c budget {B} too small for M={m_count} private grids")
        grid_cfgs, grid_n, w, head_n = chosen
        model = PBRModelC(
            ms_dicts,
            grid_cfgs,
            int(w),
            head_depth,
            per_level_scale,
            init_scale,
            seed,
            grid_lr_mult,
            use_grid_sample=use_grid_sample,
        )
        rcfg = {
            "arch": arch,
            "alloc_scheme": alloc_scheme,
            "grids": grid_cfgs,
            "head_width": int(w),
            "head_depth": int(head_depth),
            "cond_dim": int(m_count),
            "per_level_scale": float(per_level_scale),
            "grid_scalars": int(grid_n),
            "head_scalars": int(head_n),
            "buffer_scalars": int(cond_scalars),
            "scalars_total": count_storage_scalars(model),
            "grid_ratio": grid_ratio,
            "init_scale": init_scale,
            "grid_lr_mult": grid_lr_mult,
            "use_grid_sample": use_grid_sample,
            "seed": seed,
            "precision": "fp32",
        }
        return model, rcfg

    if arch == "model_d":
        total_ch = sum(int(ms["num_ch"]) for ms in ms_dicts)
        cands = _solve_single_grid_spec(
            int(round(grid_ratio * B)),
            per_level_scale=per_level_scale,
            min_channels=min_channels,
            pref=pref,
        )
        chosen = None
        for grid_n, lv, base, ch, finest in cands:
            rem = B - grid_n
            if rem <= 0:
                continue
            try:
                w, head_n = solve_width(
                    lambda width: MLP(lv * ch, width, head_depth, total_ch),
                    rem,
                    w_min=4,
                    w_max=1024,
                )
            except ValueError:
                continue
            chosen = (grid_n, lv, base, ch, finest, w, head_n)
            break
        if chosen is None:
            raise ValueError(f"model_d budget {B} too small")
        grid_n, lv, base, ch, finest, w, head_n = chosen
        model = PBRModelD(
            ms_dicts,
            lv,
            base,
            ch,
            int(w),
            head_depth,
            per_level_scale,
            init_scale,
            seed,
            grid_lr_mult,
            use_grid_sample=use_grid_sample,
        )
        rcfg = {
            "arch": arch,
            "levels": int(lv),
            "base_res": int(base),
            "channels": int(ch),
            "finest_res": int(finest),
            "head_width": int(w),
            "head_depth": int(head_depth),
            "out_channels": int(total_ch),
            "per_level_scale": float(per_level_scale),
            "grid_scalars": int(grid_n),
            "head_scalars": int(head_n),
            "buffer_scalars": 0,
            "scalars_total": count_storage_scalars(model),
            "grid_ratio": grid_ratio,
            "init_scale": init_scale,
            "grid_lr_mult": grid_lr_mult,
            "use_grid_sample": use_grid_sample,
            "seed": seed,
            "precision": "fp32",
        }
        return model, rcfg

    raise KeyError(f"Unknown PBR arch {arch!r}")


def pbr_storage_report(
    model: nn.Module,
    model_config: Dict[str, Any],
    map_specs: Sequence[MapSpec | Dict[str, Any]],
    height: int,
    width: int,
    target_bpp: float,
) -> Dict[str, Any]:
    """Full EXP-003 §6 byte accounting: grid, decoder, buffers, channel IDs, config, actual payload."""
    num_pixels = int(height * width)
    ms_dicts = [asdict(m) if isinstance(m, MapSpec) else dict(m) for m in map_specs]

    grid_scalars_cnt = 0
    decoder_scalars_cnt = 0
    buffer_scalars_cnt = 0
    payload: Dict[str, np.ndarray] = {}

    for name, p in model.named_parameters():
        arr = p.detach().cpu().to(torch.float32).numpy()
        payload[name] = arr
        if "grid" in name:
            grid_scalars_cnt += int(arr.size)
        else:
            decoder_scalars_cnt += int(arr.size)
    for name, b in model.named_buffers():
        arr = b.detach().cpu().to(torch.float32).numpy()
        payload[name] = arr
        buffer_scalars_cnt += int(arr.size)

    total_scalars = grid_scalars_cnt + decoder_scalars_cnt + buffer_scalars_cnt
    # Channel/map semantic descriptor metadata + model config JSON
    channel_id_meta = [
        {"name": m["name"], "start_ch": m["start_ch"], "num_ch": m["num_ch"], "color_space": m["color_space"]}
        for m in ms_dicts
    ]
    channel_id_bytes = len(json.dumps(channel_id_meta, sort_keys=True).encode("utf-8"))
    config_header_bytes = len(json.dumps(model_config, sort_keys=True).encode("utf-8"))
    metadata_total_bytes = channel_id_bytes + config_header_bytes

    with tempfile.TemporaryDirectory() as tmp:
        p_raw = os.path.join(tmp, "payload_fp32.npz")
        np.savez(p_raw, **payload)
        npz_fp32_bytes = int(os.path.getsize(p_raw))

        p_cmp = os.path.join(tmp, "payload_fp32_compressed.npz")
        np.savez_compressed(p_cmp, **payload)
        npz_fp32_cmp_bytes = int(os.path.getsize(p_cmp))

    theo_fp32_bytes = 4 * total_scalars
    actual_total_bytes = npz_fp32_bytes + metadata_total_bytes
    target_bytes = int(round(float(target_bpp) * num_pixels / 8.0))

    return {
        "precision": "fp32",
        "num_pixels": num_pixels,
        "target_bpp": float(target_bpp),
        "target_bytes_theoretical": target_bytes,
        "scalars": {
            "grid": int(grid_scalars_cnt),
            "decoder": int(decoder_scalars_cnt),
            "buffers": int(buffer_scalars_cnt),
            "total": int(total_scalars),
        },
        "bytes": {
            "grid_fp32": int(4 * grid_scalars_cnt),
            "decoder_fp32": int(4 * decoder_scalars_cnt),
            "buffers_fp32": int(4 * buffer_scalars_cnt),
            "theoretical_fp32": int(theo_fp32_bytes),
            "channel_id_bytes": int(channel_id_bytes),
            "config_header_bytes": int(config_header_bytes),
            "metadata_total_bytes": int(metadata_total_bytes),
            "npz_fp32": int(npz_fp32_bytes),
            "npz_fp32_compressed": int(npz_fp32_cmp_bytes),
            "actual_total_bytes": int(actual_total_bytes),
        },
        "bpp": {
            "theoretical_fp32": 8.0 * theo_fp32_bytes / num_pixels,
            "npz_fp32": 8.0 * npz_fp32_bytes / num_pixels,
            "actual_total": 8.0 * actual_total_bytes / num_pixels,
        },
        "budget_deviation_theoretical_pct": 100.0 * (theo_fp32_bytes - target_bytes) / max(1, target_bytes),
    }


def verify_pbr_roundtrip(
    arch: str,
    model_config: Dict[str, Any],
    map_specs: Sequence[MapSpec | Dict[str, Any]],
    payload_path: str,
    coords: torch.Tensor,
    expected_raw: torch.Tensor,
) -> float:
    model, _ = build_pbr_model(arch, map_specs, budget_scalars=None, params={"resolved": model_config})
    with np.load(payload_path) as data:
        state = {k: torch.from_numpy(data[k]) for k in data.files}
    model.load_state_dict(state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    with torch.no_grad():
        out = model(coords.to(device)).cpu()
    return float((out - expected_raw.cpu()).abs().max().item())


PBR_ARCH_DESCRIPTIONS = {
    "model_a_equal": "Model A (独立网格 + 独立 MLP，各贴图均分预算)",
    "model_a_prop": "Model A (独立网格 + 独立 MLP，按通道数比例分配预算)",
    "model_b": "Model B (共享 Feature Grid + 各贴图独立 MLP)",
    "model_c": "Model C (各贴图独立 Feature Grid + 共享条件 MLP)",
    "model_d": "Model D (共享 Feature Grid + 共享多输出 MLP)",
}

