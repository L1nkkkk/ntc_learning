"""Command line interface: `ntc-lab <command>`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from . import envcheck, exp001, runner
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
    cfg = ExperimentConfig.load(args.config)
    copied = exp001.publish(cfg, args.dest)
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
    p.set_defaults(func=_cmd_publish)

    args = parser.parse_args(argv)
    return int(args.func(args))

if __name__ == "__main__":
    raise SystemExit(main())
