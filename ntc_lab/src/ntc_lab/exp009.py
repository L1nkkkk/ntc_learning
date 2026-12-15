"""EXP-009 Unified Phased Pipeline Entry Point."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .exp009_infra import EXP009Config, exp009_reports_dir, exp009_root, load_exp009_config
from .exp009_tasks0_1 import run_task0_eval_protocol
from .exp009_task1 import run_task1_residual_pca
from .exp009_tasks2_3 import run_task2_architecture_ablation, run_task3_training_objectives, build_task3_specs
from .exp009_task4 import run_task4_feature_analysis, run_task4_highpass_ablation
from .exp009_task5 import run_task5_astc_and_blocks
from .exp009_benchmark import run_task6_benchmark
from .exp009_task7 import run_task7_dynamic_rendering
from .exp009_plots import generate_exp009_figures

PHASES = ("phase1", "phase2", "phase3", "phase4", "benchmark", "figures")
ALL_TASKS = ("0", "1", "2", "3", "4", "4h", "5", "6", "7", "final")


def run_pipeline(
    cfg: EXP009Config,
    *,
    phases: Sequence[str] = ("phase1",),
    tasks: Optional[Sequence[str]] = None,
    materials: Optional[Sequence[str]] = None,
    seeds: Optional[Sequence[int]] = None,
    size_override: Optional[int] = None,
    variants: Optional[Sequence[str]] = None,
    task3_kinds: Sequence[str] = ("main", "lambda", "attr"),
    task3_specs: Optional[Sequence[str]] = None,
    task4_variants: Sequence[str] = ("V4_G2_SCA8", "V5_G2_SCA8_Bias", "V6_G2_PerGroup8", "V8_G2_SharedGain"),
    alt_rounds: int = 2,
    benchmark_repeats: int = 5,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"root": str(exp009_root(cfg)), "reports_dir": str(exp009_reports_dir()), "phases": {}}
    explicit_tasks = set(str(t).strip() for t in tasks) if tasks is not None else None

    for phase in phases:
        if phase == "figures":
            figs = generate_exp009_figures()
            summary["phases"]["figures"] = [str(p) for p in figs]
            continue
        if phase == "phase1":
            ph_mats = list(materials) if materials else list(cfg.phase1_materials)
            sz = int(size_override) if size_override else 256
            sds = list(seeds) if seeds else [0]
            ph_tasks = {"2", "3", "4", "7"} if explicit_tasks is None else explicit_tasks
        elif phase == "phase2":
            ph_mats = list(materials) if materials else list(cfg.core_materials)
            sz = int(size_override) if size_override else 512
            sds = list(seeds) if seeds else [0]
            ph_tasks = {"0", "1", "5", "6", "7"} if explicit_tasks is None else explicit_tasks
        elif phase == "phase3":
            ph_mats = list(materials) if materials else list(cfg.all_materials)
            sz = int(size_override) if size_override else 512
            sds = list(seeds) if seeds else list(cfg.seeds)
            ph_tasks = {"final"} if explicit_tasks is None else explicit_tasks
        elif phase == "phase4":
            ph_mats = list(materials) if materials else list(cfg.phase1_materials[:3])
            sz = int(size_override) if size_override else 1024
            sds = list(seeds) if seeds else [0]
            ph_tasks = {"final"} if explicit_tasks is None else explicit_tasks
        elif phase == "benchmark":
            ph_mats = list(materials) if materials else []
            sz = int(size_override) if size_override else 512
            sds = list(seeds) if seeds else [0]
            ph_tasks = {"6"} if explicit_tasks is None else explicit_tasks
        else:
            raise ValueError(f"Unknown phase {phase!r}; valid: {PHASES}")

        res: Dict[str, Any] = {"size": sz, "materials": ph_mats, "seeds": sds, "tasks_run": sorted(ph_tasks)}
        if "0" in ph_tasks:
            m0 = list(materials) if materials else None
            df0 = run_task0_eval_protocol(cfg, materials=m0, size=(int(size_override) if size_override else 512), seed=sds[0], skip_existing=skip_existing)
            res["task0_rows"] = len(df0)
        if "1" in ph_tasks:
            m1 = list(materials) if materials else list(cfg.all_materials)
            df1 = run_task1_residual_pca(cfg, materials=m1, size=(int(size_override) if size_override else 512))
            res["task1_rows"] = len(df1)
        if "2" in ph_tasks:
            df2 = run_task2_architecture_ablation(
                cfg, materials=ph_mats, size=sz, seeds=sds, phase=phase,
                variants=variants, alt_rounds=max(1, alt_rounds), skip_existing=skip_existing,
            )
            res["task2_rows"] = len(df2)
        if "3" in ph_tasks:
            df3 = run_task3_training_objectives(
                cfg, materials=ph_mats, size=sz, seeds=sds, phase=phase,
                variants=variants if variants else ("V4_G2_SCA8",),
                kinds=tuple(task3_kinds), spec_filter=task3_specs,
                alt_rounds=max(1, alt_rounds), skip_existing=skip_existing,
            )
            res["task3_rows"] = len(df3)
        if "4" in ph_tasks:
            m4 = list(materials) if materials else ph_mats
            df4 = run_task4_feature_analysis(
                cfg, materials=m4, size=sz, seeds=sds,
                variants=variants if variants else tuple(task4_variants), model_tag="task2", skip_existing=skip_existing,
            )
            res["task4_rows"] = len(df4)
        if "4h" in ph_tasks:
            m4 = list(materials) if materials else ph_mats
            df4h = run_task4_highpass_ablation(
                cfg, materials=m4[:2], size=sz, seeds=sds, variant="V4_G2_SCA8", skip_existing=skip_existing,
            )
            res["task4h_rows"] = len(df4h)
        if "5" in ph_tasks:
            df5 = run_task5_astc_and_blocks(
                cfg, materials=ph_mats, size=sz, seeds=sds, phase=phase,
                variants=variants if variants else ("V4_G2_SCA8",),
                alt_rounds=max(1, alt_rounds), skip_existing=skip_existing,
            )
            res["task5_rows"] = len(df5)
        if "6" in ph_tasks:
            df6 = run_task6_benchmark(cfg, repeats=int(benchmark_repeats), skip_existing=skip_existing)
            res["task6_rows"] = len(df6)
        if "7" in ph_tasks:
            try:
                mat7 = (list(materials)[0] if materials else (ph_mats[0] if ph_mats else "stone_paving070"))
                df7 = run_task7_dynamic_rendering(cfg, material=mat7, model_size=sz, material_size=512)
                res["task7_rows"] = len(df7)
            except Exception as exc:
                res["task7_error"] = str(exc)
        if "final" in ph_tasks:
            fin_vars = variants if variants else ("V0_G2_Original", "V4_G2_SCA8", "V5_G2_SCA8_Bias", "V8_G2_SharedGain")
            dff = run_task2_architecture_ablation(
                cfg, materials=ph_mats, size=sz, seeds=sds, phase=phase,
                variants=fin_vars, alt_rounds=max(1, alt_rounds), skip_existing=skip_existing,
            )
            res["final_rows"] = len(dff)
        summary["phases"][phase] = res
    if "figures" in phases:
        pass
    return summary
