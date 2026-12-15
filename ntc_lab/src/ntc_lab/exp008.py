"""EXP-008 Unified Phased Pipeline Entry Point."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .exp008_ablation_rd import (
    FINAL_CANDIDATES,
    compute_paired_bootstrap_summary,
    run_final_validation,
    run_task8_full_ablation,
    run_task9_exploration,
)
from .exp008_conflict_diag import run_task5_diagnostics
from .exp008_cont_joint import run_task6_continuous_lod, run_task7_joint_astc
from .exp008_infra import EXP008Config, exp008_reports_dir, exp008_root, run_task0_baseline_audit
from .exp008_plots import generate_exp008_figures
from .exp008_tasks1_4 import (
    run_task1_dual_baselines,
    run_task2_capacity_isolation,
    run_task3_fixed_role,
    run_task4_lod_modulation,
)

PHASES = ("phase1", "phase2", "phase3", "phase4", "figures")
ALL_TASKS = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "final")


def run_pipeline(
    cfg: EXP008Config,
    *,
    phases: Sequence[str] = ("phase1",),
    tasks: Optional[Sequence[str]] = None,
    materials: Optional[Sequence[str]] = None,
    seeds: Optional[Sequence[int]] = None,
    size_override: Optional[int] = None,
    task9_groups: Optional[Sequence[str]] = None,
    alt_rounds: int = 2,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    task_set = set(str(t).strip() for t in (tasks if tasks is not None else ALL_TASKS))
    summary: Dict[str, Any] = {"root": str(exp008_root(cfg)), "reports_dir": str(exp008_reports_dir()), "phases": {}}

    for phase in phases:
        if phase == "figures":
            figs = generate_exp008_figures()
            summary["phases"]["figures"] = [str(p) for p in figs]
            continue

        if phase == "phase1":
            mats = list(materials) if materials else list(cfg.phase1_materials)
            sz = int(size_override) if size_override else 256
            sds = list(seeds) if seeds else [0]
            ph_tasks = task_set & {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"}
        elif phase == "phase2":
            mats = list(materials) if materials else list(cfg.core_materials)
            sz = int(size_override) if size_override else 512
            sds = list(seeds) if seeds else [0]
            # Screen core baselines + capacity + fixed-role + mod + joint + full ablation + RD frontier
            ph_tasks = task_set & {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"}
        elif phase == "phase3":
            mats = list(materials) if materials else list(cfg.all_materials)
            sz = int(size_override) if size_override else 512
            sds = list(seeds) if seeds else list(cfg.seeds)
            ph_tasks = {"final"} if "final" in task_set or tasks is None else (task_set & {"final"})
        elif phase == "phase4":
            mats = list(materials) if materials else list(cfg.phase1_materials[:3])
            sz = int(size_override) if size_override else 1024
            sds = list(seeds) if seeds else [0]
            ph_tasks = {"final"}
        else:
            raise ValueError(f"Unknown phase {phase!r}; valid: {PHASES}")

        ph_res: Dict[str, Any] = {"size": sz, "materials": mats, "seeds": sds, "tasks_run": sorted(ph_tasks)}

        if "0" in ph_tasks:
            df0 = run_task0_baseline_audit(cfg)
            ph_res["task0_rows"] = len(df0)
        if "1" in ph_tasks:
            df1 = run_task1_dual_baselines(cfg, materials=mats, size=sz, seeds=sds, phase=phase, alt_rounds=alt_rounds, skip_existing=skip_existing)
            ph_res["task1_rows"] = len(df1)
        if "2" in ph_tasks:
            df2 = run_task2_capacity_isolation(cfg, materials=mats, size=sz, seeds=sds, phase=phase, alt_rounds=alt_rounds, skip_existing=skip_existing)
            ph_res["task2_rows"] = len(df2)
        if "3" in ph_tasks:
            df3 = run_task3_fixed_role(cfg, materials=mats, size=sz, seeds=sds, phase=phase, alt_rounds=alt_rounds, skip_existing=skip_existing)
            ph_res["task3_rows"] = len(df3)
        if "4" in ph_tasks:
            df4 = run_task4_lod_modulation(cfg, materials=mats, size=sz, seeds=sds, phase=phase, alt_rounds=alt_rounds, skip_existing=skip_existing)
            ph_res["task4_rows"] = len(df4)
        if "5" in ph_tasks:
            d5 = run_task5_diagnostics(cfg, materials=mats, size=sz, seed=sds[0], phase=phase, skip_existing=skip_existing)
            ph_res["task5_rows"] = {k: len(v) for k, v in d5.items()}
        if "6" in ph_tasks:
            df6 = run_task6_continuous_lod(cfg, materials=mats, size=sz, seed=sds[0], phase=phase, alt_rounds=alt_rounds, skip_existing=skip_existing)
            ph_res["task6_rows"] = len(df6)
        if "7" in ph_tasks:
            df7 = run_task7_joint_astc(cfg, materials=mats, size=sz, seed=sds[0], phase=phase, skip_existing=skip_existing)
            ph_res["task7_rows"] = len(df7)
        if "8" in ph_tasks:
            df8 = run_task8_full_ablation(cfg, materials=mats, size=sz, seeds=sds, phase=phase, alt_rounds=alt_rounds, skip_existing=skip_existing)
            ph_res["task8_rows"] = len(df8)
        if "9" in ph_tasks:
            df9 = run_task9_exploration(
                cfg, materials=mats, size=sz, seed=sds[0], phase=phase,
                groups_filter=task9_groups, alt_rounds=alt_rounds, skip_existing=skip_existing,
            )
            ph_res["task9_rows"] = len(df9)
        if "final" in ph_tasks:
            cands = (
                [c for c in FINAL_CANDIDATES if c["arch_id"] in ("B0_Dual_6x6_6x6", "B1_Dual_8x6_6x6", "D1_FixedRole_6x6", "D1_Bias_6x6", "D2_FixedMod_6x6", "G2_Grouped_6x6")]
                if phase == "phase4"
                else FINAL_CANDIDATES
            )
            dff = run_final_validation(
                cfg, materials=mats, size=sz, seeds=sds, phase=phase,
                candidates=cands, alt_rounds=alt_rounds, save_visuals=True, skip_existing=skip_existing,
            )
            ph_res["final_rows"] = len(dff)
            if not dff.empty:
                boot = compute_paired_bootstrap_summary(dff[dff["phase"] == phase])
                boot.to_csv(exp008_reports_dir() / f"summary_bootstrap_{phase}.csv", index=False)

        summary["phases"][phase] = ph_res

    summary["figures"] = [str(p) for p in generate_exp008_figures()]
    return summary
