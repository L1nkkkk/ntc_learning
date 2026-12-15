"""EXP-013. Replay addresses on CPU and export audited tables only."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import shutil
import subprocess
import time

import numba
import numpy as np

from .exp013_data import FILES, labels, package, protocol, verify
from .exp013_fit import fit
from .exp013_trace import ROOT, collect, inputs, preflight, progress


def add_arguments(parser):
    parser.add_argument("--work", type=Path, default=ROOT / "runs/exp013_cache")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/exp013")
    parser.add_argument("--jobs", type=int, choices=(1,2,3,4), default=2)
    parser.add_argument("--fresh", action="store_true", help="do not reuse saved trace segments")
    parser.add_argument("--smoke", action="store_true", help="use tiny screen sizes and synthetic labels")


def _head():
    try:
        return subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(args):
    if args.smoke:
        args.work = args.work / "smoke"
    start = time.monotonic()
    utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    progress(f"EXP-013 CPU, {args.jobs} jobs. Checking archived GPU data, shader and Stone ASTC files")
    archive = inputs()
    data = labels(archive, args.smoke)
    progress("Compiling CPU cache kernels and checking 256 / 4096 footprints")
    preflight(archive)
    if getattr(args, "action", "") == "check":
        progress("CHECK PASSED. No training, GPU or ASTC driver required.")
        return 0
    traffic = collect(archive, args)
    progress(f"Simulated {len(traffic)} traffic rows. Fitting and testing held-out cells")
    validation, estimates, fits = fit(traffic, data)
    info = dict(protocol=protocol(args.smoke), fits=fits, head=_head(), started_utc=utc,
                elapsed_s=round(time.monotonic()-start, 3), jobs=args.jobs,
                system=platform.system(), python=platform.python_version(),
                numpy=np.__version__, numba=numba.__version__, reference_gl=archive["gl"])
    stage = args.work / "validated"
    package(stage, info, dict(traffic=traffic, validation=validation, astc_proxy=estimates))
    counts = verify(stage, smoke=args.smoke)
    if args.smoke:
        progress(f"SMOKE ONLY passed {counts} in {stage}")
        return 0
    progress(f"Verified {counts}. Copying the five data files")
    dest = args.output / "data"
    dest.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        tmp = dest / (filename+".tmp")
        shutil.copyfile(stage / filename, tmp)
        tmp.replace(dest / filename)
    verify(dest)
    progress(f"VERIFIED {dest} in {time.monotonic()-start:.1f}s")
    return 0


def foreground(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "smoke", "verify", "run"))
    add_arguments(parser)
    args = parser.parse_args(argv)
    if args.action == "verify":
        print("VERIFIED", verify(args.output / "data"))
        return 0
    args.smoke = args.action == "smoke" or args.smoke
    return run(args)
