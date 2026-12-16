"""EXP-014 D1 GPU and quality data collection. Reporting is a separate step."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
import time
from uuid import uuid4

import torch

from .exp009_infra import EXP009Config
from .exp010 import _save
from .exp011b_inputs import MATERIALS, progress, report_waits
from .exp012 import _head, _preflight, _utc
from .exp012_data import FILES, package
from .exp012_gl import FORMAT
from .exp014_bench import collect, protocol
from .exp014_data import check_material, signature, source_hash, verify
from .exp014_gl import ASTC, Device, check_d1
from .exp014_models import ROOT, prepare


def add_arguments(parser):
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--prepare-missing", action="store_true", help="restore missing material images")
    parser.add_argument("--pbr-root", type=Path)
    parser.add_argument("--exp010-root", type=Path, default=ROOT / "runs/exp010_csca8")
    parser.add_argument("--exp012-root", type=Path, default=ROOT / "runs/exp012_gpu")
    parser.add_argument("--work", type=Path, default=ROOT / "runs/exp014_gpu")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/exp014")
    parser.add_argument("--fresh", action="store_true", help="remeasure, keeping training checkpoints")
    parser.add_argument("--smoke", action="store_true", help="tiny synthetic run, never published")


def segment(path, key, fresh, compute):
    if not fresh and path.is_file():
        wrapped = json.loads(path.read_text(encoding="utf-8"))
        record = wrapped["record"]
        if record["segment"]["key"] != key or signature(record) != wrapped["sha256"]:
            raise ValueError(f"Invalid segment at {path}. Re-run with --fresh.")
        progress(f"Restored {path.name}")
        return record
    record = compute()
    _save(path, dict(record=record, sha256=signature(record)))
    progress(f"Saved {path.name}")
    return record


def _collect(args, gpu, tools):
    start = time.monotonic()
    names = ("synthetic_mat",) if args.smoke else MATERIALS
    common = dict(experiment="EXP-014", smoke=args.smoke, device=args.device,
                  cuda_gpu=None if args.smoke else torch.cuda.get_device_name(),
                  gl=gpu.info, tools=tools, source_sha256=source_hash(), protocol=protocol(args.smoke),
                  system=platform.system(), python=platform.python_version())
    run = dict(**common, head=_head(), started_utc=_utc(), materials={}, segments=[])
    session = uuid4().hex
    cache = args.work / "measurements"
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, name in enumerate(names, 1):
        progress(f"Material {i}/{len(names)} {name} | matching and preparing L3 backbones")
        prepared = prepare(args, name)
        meta = prepared[-1]
        check_material(name, meta, args.smoke)
        run["materials"][name] = meta
        for fmt in FORMAT:
            key = signature([common, meta, fmt])
            path = cache / f"{name}_{fmt}_{key[:16]}.json"

            def measure():
                info = dict(material=name, format=fmt, key=key, session=session, start_utc=_utc())
                rows = collect(gpu, common["protocol"], prepared, fmt)
                info.update(end_utc=_utc(), working_sets=rows.pop("working_sets"))
                return dict(segment=info, data=rows)

            record = segment(path, key, args.fresh, measure)
            run["segments"].append(record["segment"])
            parts.append(record["data"])
        del prepared
    run.update(finished_utc=_utc(), invocation_seconds=round(time.monotonic()-start, 3))
    stage = args.work / "validated"
    package(stage, run, parts)
    counts = verify(stage, smoke=args.smoke)
    if args.smoke:
        progress(f"SMOKE ONLY passed {counts} in {stage}")
        return 0
    progress(f"Validated {counts}. Publishing local raw data")
    dest = args.output / "data"
    dest.mkdir(parents=True, exist_ok=True)
    for filename in (*FILES, "manifest.json"):
        tmp = dest / (filename + ".tmp")
        shutil.copyfile(stage / filename, tmp)
        tmp.replace(dest / filename)
    verify(dest)
    progress(f"VERIFIED {dest}")
    return 0


def run(args):
    if args.smoke:
        args.work = args.work / "smoke"
        args.device = "cpu"
        torch.set_num_threads(min(4, torch.get_num_threads()))
    args.pbr_root = (args.pbr_root or EXP009Config.load().pbr_root).resolve()
    with report_waits():
        progress("EXP-014 initializing OpenGL 4.3 compute")
        gpu = Device(smoke=args.smoke)
        try:
            tools = _preflight(gpu, args.smoke)
            check_d1(gpu)
            if ASTC not in gpu.info["formats"]:
                progress("ASTC quality via astcenc and reference decoder only, no ASTC timing")
            if getattr(args, "action", "") == "check":
                progress("CHECK PASSED")
                return 0
            return _collect(args, gpu, tools)
        finally:
            gpu.close()


def foreground(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "verify", "smoke", "run"))
    add_arguments(parser)
    args = parser.parse_args(argv)
    if args.action == "verify":
        print("VERIFIED", verify(args.output / "data"))
        return 0
    args.smoke = args.action == "smoke" or args.smoke
    return run(args)
