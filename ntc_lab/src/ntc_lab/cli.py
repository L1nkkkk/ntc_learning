"""Command line interface: `ntc-lab <command>`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from . import envcheck, exp001, exp002, exp003, exp004, exp005, exp006, exp007, exp008, exp009, runner
from .config import ExperimentConfig, Trial


def _cmd_env(args: argparse.Namespace) -> int:
    report = envcheck.write_report(args.out)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["cuda_training_check"].get("ok") else 1


def _cmd_exp001(args: argparse.Namespace) -> int:
    cfg = ExperimentConfig.load(args.config)
    phases = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    unknown = set(phases) - set(exp001.PHASES)
    if unknown:
        raise SystemExit(f"unknown phases {sorted(unknown)}; valid: {exp001.PHASES}")
    result = exp001.run_pipeline(
        cfg, phases=phases, skip_existing=not args.force, make_figures=not args.no_figures
    )
    print(f"artifacts: {result['root']}")
    print(f"figures: {[str(p) for p in result['figures']]}")
    return 0


def _cmd_exp002(args: argparse.Namespace) -> int:
    cfg = ExperimentConfig.load(args.config)
    phases = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    unknown = set(phases) - set(exp002.PHASES)
    if unknown:
        raise SystemExit(f"unknown phases {sorted(unknown)}; valid: {exp002.PHASES}")
    result = exp002.run_pipeline(
        cfg, phases=phases, skip_existing=not args.force, make_figures=not args.no_figures
    )
    print(f"artifacts: {result['root']}")
    print(f"figures: {[str(p) for p in result['figures']]}")
    return 0


def _cmd_exp003(args: argparse.Namespace) -> int:
    cfg = exp003.PBRConfig.load(args.config)
    phases = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    unknown = set(phases) - set(exp003.PHASES)
    if unknown:
        raise SystemExit(f"unknown phases {sorted(unknown)}; valid: {exp003.PHASES}")
    result = exp003.run_pipeline(
        cfg, phases=phases, skip_existing=not args.force, make_figures=not args.no_figures
    )
    print(f"artifacts: {result['root']}")
    print(f"figures: {[str(p) for p in result['figures']]}")
    return 0


def _cmd_exp004(args: argparse.Namespace) -> int:
    cfg = exp004.FNTCConfig.load(args.config)
    phases = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    unknown = set(phases) - set(exp004.PHASES)
    if unknown:
        raise SystemExit(f"unknown phases {sorted(unknown)}; valid: {exp004.PHASES}")
    result = exp004.run_pipeline(
        cfg, phases=phases, skip_existing=not args.force, make_figs=not args.no_figures
    )
    print(f"artifacts: {result['root']}")
    print(f"figures: {result['figures']}")
    return 0


def _cmd_exp005(args: argparse.Namespace) -> int:
    cfg = exp005.EXP005Config.load(args.config)
    phases = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    unknown = set(phases) - set(exp005.PHASES)
    if unknown:
        raise SystemExit(f"unknown phases {sorted(unknown)}; valid: {exp005.PHASES}")
    result = exp005.run_pipeline(
        cfg, phases=phases, skip_existing=not args.force
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _cmd_exp006(args: argparse.Namespace) -> int:
    cfg = exp006.EXP006Config.load(args.config)
    phases = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    unknown = set(phases) - set(exp006.PHASES)
    if unknown:
        raise SystemExit(f"unknown phases {sorted(unknown)}; valid: {exp006.PHASES}")
    mats = [m.strip() for m in args.materials.split(",") if m.strip()] if args.materials else None
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else None
    result = exp006.run_pipeline(
        cfg, phases=phases, materials=mats, seeds=seeds, skip_existing=not args.force
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _cmd_exp007(args: argparse.Namespace) -> int:
    cfg = exp007.EXP007Config.load(args.config)
    phases = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    unknown = set(phases) - set(exp007.PHASES)
    if unknown:
        raise SystemExit(f"unknown phases {sorted(unknown)}; valid: {exp007.PHASES}")
    mats = [m.strip() for m in args.materials.split(",") if m.strip()] if args.materials else None
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else None
    result = exp007.run_pipeline(
        cfg, phases=phases, materials=mats, seeds=seeds, skip_existing=not args.force
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _cmd_exp008(args: argparse.Namespace) -> int:
    cfg = exp008.EXP008Config.load(args.config)
    phases = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    unknown = set(phases) - set(exp008.PHASES)
    if unknown:
        raise SystemExit(f"unknown phases {sorted(unknown)}; valid: {exp008.PHASES}")
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    mats = [m.strip() for m in args.materials.split(",") if m.strip()] if args.materials else None
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else None
    t9_groups = [g.strip() for g in args.task9_groups.split(",") if g.strip()] if getattr(args, "task9_groups", "") else None
    result = exp008.run_pipeline(
        cfg,
        phases=phases,
        tasks=tasks,
        materials=mats,
        seeds=seeds,
        size_override=args.size if args.size > 0 else None,
        task9_groups=t9_groups,
        alt_rounds=args.alt_rounds,
        skip_existing=not args.force,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _cmd_exp009(args: argparse.Namespace) -> int:
    cfg = exp009.EXP009Config.load(args.config)
    phases = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    unknown = set(phases) - set(exp009.PHASES)
    if unknown:
        raise SystemExit(f"unknown phases {sorted(unknown)}; valid: {exp009.PHASES}")
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    mats = [m.strip() for m in args.materials.split(",") if m.strip()] if args.materials else None
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else None
    variants = [v.strip() for v in args.variants.split(",") if v.strip()] if getattr(args, "variants", "") else None
    t3_kinds = tuple(k.strip() for k in args.task3_kinds.split(",") if k.strip()) if getattr(args, "task3_kinds", "") else ("main", "lambda", "attr")
    t3_specs = [s.strip() for s in args.task3_specs.split(",") if s.strip()] if getattr(args, "task3_specs", "") else None
    result = exp009.run_pipeline(
        cfg,
        phases=phases,
        tasks=tasks,
        materials=mats,
        seeds=seeds,
        size_override=args.size if args.size > 0 else None,
        variants=variants,
        task3_kinds=t3_kinds,
        task3_specs=t3_specs,
        alt_rounds=args.alt_rounds,
        benchmark_repeats=args.benchmark_repeats,
        skip_existing=not args.force,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _cmd_trial(args: argparse.Namespace) -> int:
    cfg = ExperimentConfig.load(args.config)
    spec = cfg.model_spec(args.model)
    hp = json.loads(args.hp)
    trial = Trial(
        signal=args.signal,
        model=args.model,
        budget=args.budget,
        seed=args.seed,
        hp=hp,
        train=cfg.train,
        image_size=cfg.image_size,
        data_seed=cfg.data_seed,
        base_params=spec.params,
    )
    out = Path(cfg.output_dir) / cfg.name / "debug"
    records = runner.run_trials([trial], out, skip_existing=False)
    print(json.dumps(records[0]["metrics"], indent=2))
    print(json.dumps(records[0]["storage"], indent=2))
    return 0


def _cmd_publish(args: argparse.Namespace) -> int:
    if args.exp == "exp004":
        cfg4 = exp004.FNTCConfig.load(args.config)
        copied = exp004.publish(cfg4, args.dest)
        print(f"copied {len(copied)} files to {args.dest}")
        return 0
    if args.exp == "exp003":
        cfg3 = exp003.PBRConfig.load(args.config)
        copied = exp003.publish(cfg3, args.dest)
        print(f"copied {len(copied)} files to {args.dest}")
        return 0
    cfg = ExperimentConfig.load(args.config)
    module = exp002 if args.exp == "exp002" else exp001
    copied = module.publish(cfg, args.dest)
    print(f"copied {len(copied)} files to {args.dest}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="ntc-lab", description="NTC-Lab research platform")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("env", help="detect the environment and verify CUDA training")
    p.add_argument("--out", default="reports/env/env_report.json")
    p.set_defaults(func=_cmd_env)

    p = sub.add_parser("exp001", help="run the EXP-001 pipeline")
    p.add_argument("--config", required=True)
    p.add_argument("--phases", default="sweep,main,rd")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--force", action="store_true", help="ignore archived results")
    p.set_defaults(func=_cmd_exp001)

    p = sub.add_parser("exp002", help="run the EXP-002 pipeline (codecs / ablation / RD / dynamics)")
    p.add_argument("--config", required=True)
    p.add_argument("--phases", default="codecs,ablation,rdsweep,rdmain,long,dynamics")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--force", action="store_true", help="ignore archived results")
    p.set_defaults(func=_cmd_exp002)

    p = sub.add_parser("exp003", help="run the EXP-003 multi-channel PBR pipeline")
    p.add_argument("--config", required=True)
    p.add_argument("--phases", default=",".join(exp003.PHASES))
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--force", action="store_true", help="ignore archived results")
    p.set_defaults(func=_cmd_exp003)

    p = sub.add_parser("exp004", help="run the EXP-004 FNTC reproduction & staged compression pipeline")
    p.add_argument("--config", required=True)
    p.add_argument("--phases", default=",".join(exp004.PHASES))
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--force", action="store_true", help="ignore archived results")
    p.set_defaults(func=_cmd_exp004)

    p = sub.add_parser("exp005", help="run the EXP-005 Decoder-Aware ASTC research pipeline")
    p.add_argument("--config", required=True)
    p.add_argument("--phases", default="phase1_diag,phase1_baselines")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--force", action="store_true", help="ignore archived results")
    p.set_defaults(func=_cmd_exp005)

    p = sub.add_parser("exp006", help="run the EXP-006 systematic FNTC rate-distortion optimization pipeline")
    p.add_argument("--config", required=True)
    p.add_argument("--phases", default="task0_baseline,phase1_rate,phase1_latent,phase1_alt")
    p.add_argument("--materials", default="", help="comma-separated materials override (default: phase1_materials)")
    p.add_argument("--seeds", default="", help="comma-separated seeds override (default: 0)")
    p.add_argument("--force", action="store_true", help="ignore archived results")
    p.set_defaults(func=_cmd_exp006)

    p = sub.add_parser("exp007", help="run the EXP-007 compression-native FNTC pipeline")
    p.add_argument("--config", required=True)
    p.add_argument("--phases", default=",".join(exp007.PHASES))
    p.add_argument("--materials", default="", help="comma-separated materials override")
    p.add_argument("--seeds", default="", help="comma-separated seeds override")
    p.add_argument("--force", action="store_true", help="ignore archived results")
    p.set_defaults(func=_cmd_exp007)

    p = sub.add_parser("exp008", help="run the EXP-008 cross-mip sharing, fixed-role & joint ASTC pipeline")
    p.add_argument("--config", required=True)
    p.add_argument("--phases", default="phase1")
    p.add_argument("--tasks", default="", help="comma-separated task IDs (0..9,final)")
    p.add_argument("--materials", default="", help="comma-separated materials override")
    p.add_argument("--seeds", default="", help="comma-separated seeds override")
    p.add_argument("--size", type=int, default=0, help="optional texture resolution override")
    p.add_argument("--task9-groups", default="", help="optional comma-separated Task 9 explore_group filter")
    p.add_argument("--alt-rounds", type=int, default=2, help="joint ASTC alternating rounds")
    p.add_argument("--force", action="store_true", help="ignore archived results")
    p.set_defaults(func=_cmd_exp008)

    p = sub.add_parser("exp009", help="run the EXP-009 FNTC-G2-SCA shared channel attenuation pipeline")
    p.add_argument("--config", required=True)
    p.add_argument("--phases", default="phase1")
    p.add_argument("--tasks", default="", help="comma-separated task IDs (0,1,2,3,4,4h,5,6,7,final)")
    p.add_argument("--materials", default="", help="comma-separated materials override")
    p.add_argument("--seeds", default="", help="comma-separated seeds override")
    p.add_argument("--size", type=int, default=0, help="optional texture resolution override")
    p.add_argument("--variants", default="", help="comma-separated SCA variants override")
    p.add_argument("--task3-kinds", default="", help="comma-separated Task 3 kinds (main,lambda,attr)")
    p.add_argument("--task3-specs", default="", help="comma-separated Task 3 spec IDs filter")
    p.add_argument("--alt-rounds", type=int, default=2, help="joint ASTC alternating rounds")
    p.add_argument("--benchmark-repeats", type=int, default=5, help="Task 6 repeat count")
    p.add_argument("--force", action="store_true", help="ignore archived results")
    p.set_defaults(func=_cmd_exp009)

    from .exp010 import add_arguments as add_exp010_arguments
    add_exp010_arguments(sub.add_parser("exp010", help="EXP-010 centered SCA8 ablations"))

    from .exp011 import add_arguments as add_exp011_arguments
    add_exp011_arguments(sub.add_parser("exp011", help="probe cross-group LOD errors on existing EXP-010 models"))

    from .exp011b import add_arguments as add_exp011b_arguments
    add_exp011b_arguments(sub.add_parser("exp011b", help="compare four cross-group interpolation policies"))

    p = sub.add_parser("trial", help="run one trial (debugging)")
    p.add_argument("--config", required=True)
    p.add_argument("--signal", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hp", default="{}")
    p.set_defaults(func=_cmd_trial)

    p = sub.add_parser("publish", help="copy aggregated tables/figures into reports/")
    p.add_argument("--config", required=True)
    p.add_argument("--dest", default="reports/exp001")
    p.add_argument("--exp", default="exp001", choices=["exp001", "exp002", "exp003", "exp004"])
    p.set_defaults(func=_cmd_publish)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
