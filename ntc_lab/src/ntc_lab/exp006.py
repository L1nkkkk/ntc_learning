"""EXP-006: Systematic Rate-Distortion Optimization for FNTC."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence

from .exp006_alternating import run_task4_alternating
from .exp006_baseline import EXP006Config, exp006_root, run_task0_verify_baseline
from .exp006_latent_opt import run_task3_latent_optimization
from .exp006_rate_alloc import run_task1_rate_allocation

PHASES = (
    "task0_baseline",
    "phase1_rate",
    "phase1_latent",
    "phase1_alt",
    "phase2_res",
    "phase2_decoders",
    "phase3_block_opt",
    "phase4_multiscale",
    "phase4_ext_val",
    "phase4_figures",
)


def run_pipeline(
    cfg: EXP006Config,
    *,
    phases: Sequence[str] = PHASES,
    materials: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    root = exp006_root(cfg)
    mats = list(materials) if materials is not None else list(cfg.phase1_materials)
    seed_list = list(seeds) if seeds is not None else [0]
    summary: Dict[str, Any] = {"root": str(root), "phases": {}}

    for phase in phases:
        if phase == "task0_baseline":
            summary["phases"][phase] = run_task0_verify_baseline(cfg, root, skip_existing=skip_existing)
        elif phase == "phase1_rate":
            summary["phases"][phase] = run_task1_rate_allocation(
                cfg, root, materials=mats, seeds=seed_list, size=512, skip_existing=skip_existing
            )
        elif phase == "phase1_latent":
            summary["phases"][phase] = run_task3_latent_optimization(
                cfg, root, materials=mats, seeds=seed_list, block="6x6", size=512, skip_existing=skip_existing
            )
        elif phase == "phase1_alt":
            summary["phases"][phase] = run_task4_alternating(
                cfg, root, materials=mats, seeds=seed_list, block="6x6", size=512, skip_existing=skip_existing
            )
        elif phase == "phase2_res":
            from .exp006_res_budget import run_task2_resolution_budget
            summary["phases"][phase] = run_task2_resolution_budget(
                cfg, root, materials=mats, seeds=seed_list, size=512, skip_existing=skip_existing
            )
        elif phase == "phase2_decoders":
            from .exp006_decoders import run_task6_decoders
            summary["phases"][phase] = run_task6_decoders(
                cfg, root, materials=mats, seeds=seed_list, size=512, skip_existing=skip_existing
            )
        elif phase == "phase3_block_opt":
            from .exp006_astc_block_opt import run_task5_block_opt
            summary["phases"][phase] = run_task5_block_opt(
                cfg, root, materials=mats, seeds=seed_list, size=512, skip_existing=skip_existing
            )
        elif phase == "phase4_multiscale":
            from .exp006_multiscale import run_task7_multiscale
            summary["phases"][phase] = run_task7_multiscale(
                cfg, root, materials=mats, seeds=seed_list, size=512, skip_existing=skip_existing
            )
        elif phase == "phase4_ext_val":
            from .exp006_optimizer import run_task8_9_extended_validation
            summary["phases"][phase] = run_task8_9_extended_validation(
                cfg, root, skip_existing=skip_existing
            )
        elif phase == "phase4_figures":
            from .exp006_plots import run_exp006_plots_and_explainer
            summary["phases"][phase] = run_exp006_plots_and_explainer(cfg, root)
        else:
            raise ValueError(f"Unknown EXP-006 phase {phase!r}")
    return summary
