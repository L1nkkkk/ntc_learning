"""EXP-007: Compression-Native FNTC Orchestrator."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from .exp007_astc_math import analyze_astc_block_math_and_affine
from .exp007_baseline import (
    EXP007Config,
    audit_exp006_errata,
    exp007_root,
    run_task0_affine_and_baselines,
)
from .exp007_multiscale import run_task7_multiscale_native
from .exp007_native_param import (
    run_task2_native_ablation_small,
    run_task3_training_tracks,
    verify_native_param_legality,
)
from .exp007_optimizer import run_task8_e0_to_e5_matrix, run_task9_final_validation
from .exp007_reg_losses import run_task5_compression_objectives
from .exp007_semantics import run_task4_semantic_experiments
from .exp007_ultralow_bitrate import run_task6_ultralow_bitrate

PHASES = (
    "phase1_errata",
    "phase1_affine_baseline",
    "phase1_math",
    "phase1_legality",
    "phase1_native_small",
    "phase2_tracks_512",
    "phase3_semantics",
    "phase3_objectives",
    "phase3_ultralow",
    "phase4_multiscale",
    "phase4_e0_e5",
    "phase4_validation",
    "phase4_plots_explainer",
)


def run_pipeline(
    cfg: EXP007Config,
    *,
    phases: Sequence[str] = PHASES,
    materials: Optional[Sequence[str]] = None,
    seeds: Optional[Sequence[int]] = None,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    root = exp007_root(cfg)
    mats = list(materials) if materials is not None else None
    sds = list(seeds) if seeds is not None else None
    summary: Dict[str, Any] = {"root": str(root), "phases": {}}

    for ph in phases:
        if ph == "phase1_errata":
            summary["phases"][ph] = audit_exp006_errata(cfg, skip_existing=skip_existing)
        elif ph == "phase1_affine_baseline":
            summary["phases"][ph] = run_task0_affine_and_baselines(cfg, materials=mats, seeds=sds, skip_existing=skip_existing)
        elif ph == "phase1_math":
            summary["phases"][ph] = analyze_astc_block_math_and_affine(cfg, materials=mats, skip_existing=skip_existing)
        elif ph == "phase1_legality":
            summary["phases"][ph] = verify_native_param_legality(cfg, skip_existing=skip_existing)
        elif ph == "phase1_native_small":
            r2 = run_task2_native_ablation_small(cfg, materials=mats, size=256, block="6x6", skip_existing=skip_existing)
            r3 = run_task3_training_tracks(cfg, materials=mats, size=256, block="6x6", skip_existing=skip_existing)
            summary["phases"][ph] = {**r2, **r3}
        elif ph == "phase2_tracks_512":
            summary["phases"][ph] = run_task3_training_tracks(cfg, materials=mats, size=512, block="6x6", skip_existing=skip_existing)
        elif ph == "phase3_semantics":
            summary["phases"][ph] = run_task4_semantic_experiments(cfg, materials=mats, size=512, skip_existing=skip_existing)
        elif ph == "phase3_objectives":
            summary["phases"][ph] = run_task5_compression_objectives(cfg, materials=mats, size=512, block="6x6", skip_existing=skip_existing)
        elif ph == "phase3_ultralow":
            summary["phases"][ph] = run_task6_ultralow_bitrate(cfg, materials=mats, size=512, skip_existing=skip_existing)
        elif ph == "phase4_multiscale":
            summary["phases"][ph] = run_task7_multiscale_native(cfg, materials=mats, size=512, block="6x6", skip_existing=skip_existing)
        elif ph == "phase4_e0_e5":
            summary["phases"][ph] = run_task8_e0_to_e5_matrix(cfg, materials=mats, size=512, block="6x6", skip_existing=skip_existing)
        elif ph == "phase4_validation":
            summary["phases"][ph] = run_task9_final_validation(cfg, seeds=sds, skip_existing=skip_existing)
        elif ph == "phase4_plots_explainer":
            from .exp007_plots import generate_exp007_figures
            from .exp007_explainer import build_exp007_explainer
            summary["phases"][ph] = {
                **generate_exp007_figures(cfg),
                **build_exp007_explainer(cfg),
            }
        else:
            raise ValueError(f"Unknown EXP-007 phase {ph!r}")
    return summary
