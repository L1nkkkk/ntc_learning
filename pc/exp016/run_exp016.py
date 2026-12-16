"""PC EXP-016. Run from the repository root with ntc_lab's Python."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
JOB = ROOT / "pc/runs/exp016/job"
sys.path[:0] = [str(HERE), str(ROOT/"pc/exp015"), str(ROOT/"ntc_lab/src"), str(ROOT/"ntc_lab")]
import run_exp011b as jobs


def configure():
    jobs.ROOT = HERE
    jobs.EXPERIMENT, jobs.LABEL = "exp016", "PC EXP-016"
    jobs.JOBS, jobs.CURRENT = JOB, JOB/"current.json"


def add_arguments(parser):
    parser.add_argument("--prepare-missing", action="store_true", help="recover missing source images by SHA-256")
    parser.add_argument("--pbr-root", type=Path)
    parser.add_argument("--smoke", action="store_true", help="synthetic test in the ignored work directory")


def run(args):
    import collect016
    configure()  # importing EXP-015 also configures the shared job module
    return collect016.run(args)


def main(argv):
    configure()
    if argv[:1] == ["_worker"]:
        sys.modules["ntc_lab.exp016"] = sys.modules[__name__]
        return jobs.worker(argv[1], argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "smoke", "run", "verify", "start", "status", "pause"])
    add_arguments(parser)
    args = parser.parse_args(argv)
    if args.action == "start":
        if args.pbr_root is not None:
            args.pbr_root = args.pbr_root.resolve()
        return jobs.start((["--smoke"] if args.smoke else []) +
                          (["--prepare-missing"] if args.prepare_missing else []) +
                          (["--pbr-root", str(args.pbr_root)] if args.pbr_root else []))
    if args.action in ("status", "pause"):
        return jobs.status(pause=args.action == "pause")
    if args.action == "verify":
        if args.smoke:
            parser.error("verify accepts formal data only")
        from records016 import DEST, verify
        print("VERIFIED", verify(DEST, False))
        return 0
    with jobs.job_lock() as acquired:
        if not acquired:
            parser.error("A worker is active. Use status.")
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
