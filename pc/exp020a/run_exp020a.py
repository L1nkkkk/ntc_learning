"""PC EXP-020A + 017AB. Run from the repository root with ntc_lab's Python."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
JOB = ROOT / "pc/runs/exp020a/job"
sys.path[:0] = [str(HERE), str(ROOT/"pc/exp020"), str(ROOT/"pc/exp017"), str(ROOT/"pc/exp018"), str(ROOT/"pc/exp019b"), str(ROOT/"pc/exp019a"), str(ROOT/"pc/exp016"), str(ROOT/"pc/exp015"), str(ROOT/"ntc_lab/src"), str(ROOT/"ntc_lab")]
import run_exp011b as jobs


def configure():
    jobs.ROOT = HERE
    jobs.EXPERIMENT, jobs.LABEL = "exp020a", "PC EXP-020A + 017AB"
    jobs.JOBS, jobs.CURRENT = JOB, JOB/"current.json"


def add_arguments(parser):
    parser.add_argument("--prepare-missing", action="store_true", help="recover missing source images by SHA-256")
    parser.add_argument("--pbr-root", type=Path)
    parser.add_argument("--cache018", type=Path, help="EXP-018 full folder or its exact session subfolder")
    parser.add_argument("--smoke", action="store_true", help="synthetic test in the ignored work directory")


def run(args):
    import batch020
    configure()  # importing EXP-015 also configures the shared job module
    return batch020.run(args)


def main(argv):
    configure()
    if argv[:1] == ["_worker"]:
        sys.modules["ntc_lab.exp020a"] = sys.modules[__name__]
        return jobs.worker(argv[1], argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["launch", "check", "smoke", "run", "verify", "start", "status", "pause"])
    add_arguments(parser)
    args = parser.parse_args(argv)
    if args.smoke and args.action not in ("start","run"):
        parser.error("--smoke is available only with start/run")
    if args.action == "launch":
        with jobs.job_lock() as free:
            if not free:
                print("Existing task active. Use status.")
                return 0
        if (HERE/"data").is_dir() and any((HERE/"data").iterdir()):
            return main(["verify"])
        inputs = ["--prepare-missing"]
        if args.pbr_root:
            inputs += ["--pbr-root", str(args.pbr_root.resolve())]
        if args.cache018:
            inputs += ["--cache018", str(args.cache018.resolve())]
        # Independent processes close the preflight GL contexts before training.
        for cmd in (["-m", "pytest", "-q", str(HERE/"test_exp020a.py")],
                    ["-u", __file__, "check", *inputs], ["-u", __file__, "smoke"]):
            print("Preflight:", *cmd, flush=True)
            rc = subprocess.call([sys.executable, *cmd], cwd=ROOT)
            if rc:
                return rc
        return jobs.start(inputs)
    if args.action == "start":
        if args.cache018 is not None:
            args.cache018 = args.cache018.resolve()
        if args.pbr_root is not None:
            args.pbr_root = args.pbr_root.resolve()
        return jobs.start((["--cache018", str(args.cache018)] if args.cache018 else []) +
                          (["--smoke"] if args.smoke else []) +
                          (["--prepare-missing"] if args.prepare_missing else []) +
                          (["--pbr-root", str(args.pbr_root)] if args.pbr_root else []))
    if args.action in ("status", "pause"):
        return jobs.status(pause=args.action == "pause")
    if args.action == "verify":
        if args.smoke:
            parser.error("verify accepts formal data only")
        from records020 import DEST, verify
        print("VERIFIED", verify(DEST, False))
        return 0
    with jobs.job_lock() as acquired:
        if not acquired:
            parser.error("A worker is active. Use status.")
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
