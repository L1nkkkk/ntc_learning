"""EXP-012 native decode benchmark. The local job only produces validated raw data."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess
from uuid import uuid4

import numpy as np
import torch

from .codecs.astc_codec import OfficialASTCCodec
from .exp009_infra import EXP009Config, SCAG2Model, ntc_lab_root
from .exp010 import _save
from .exp011b_inputs import MATERIALS, ensure_inputs, progress, report_waits
from .exp012_bench import collect, protocol
from .exp012_data import FILES, package, source_hash, verify
from .exp012_gl import GL, Texture
from .exp012_models import Variant, prepare

ROOT = ntc_lab_root()


def add_arguments(parser):
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--prepare-missing", action="store_true")
    parser.add_argument("--pbr-root", type=Path)
    parser.add_argument("--exp010-root", type=Path, default=ROOT / "runs/exp010_csca8")
    parser.add_argument("--work", type=Path, default=ROOT / "runs/exp012_gpu")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/exp012")
    parser.add_argument("--fresh", action="store_true", help="remeasure timings, keep trained models")
    parser.add_argument("--smoke", action="store_true", help="isolated synthetic test, no publishable data")
    parser.set_defaults(size=256, seed=0)


def _preflight(gpu, smoke):
    if not smoke:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check the ntc_lab CUDA PyTorch environment.")
        if "nvidia" not in gpu.info["GL_VENDOR"].lower():
            raise RuntimeError("GL is not using the NVIDIA GPU. Select the discrete GPU for Python.")
        torch.zeros(1, device="cuda").add_(1)
        torch.cuda.synchronize()
    codec = OfficialASTCCodec(block="6x6", quality="medium")
    tools = {name: version(name) for name in ["torch", "moderngl", "glcontext", "PyOpenGL", "ispc-texcomp"]}
    tools["astcenc"] = codec.version_string().splitlines()[0]
    progress(f"GL {gpu.info['GL_RENDERER']} | {gpu.info['GL_VERSION']} | {tools}")
    if "astc_skip" in gpu.info:
        progress(gpu.info["astc_skip"] + ", skipping ASTC sampling")
    # Exercise the actual driver, sampler, shader, byte readback and 64-bit timestamps
    # before downloading images or starting any expensive training.
    m = SCAG2Model(32, 32, 9, variant="V0_G2_Original")
    v = Variant("G2", m)
    rng = np.random.default_rng(21)
    probes = rng.random((128, 4), dtype=np.float32)
    chain = [rng.integers(0, 256, (s, s, 4), dtype=np.uint8) for s in (8, 4, 2, 1)]
    for fmt in gpu.info["formats"]:
        tex = Texture(gpu, chain, fmt)
        try:
            gpu.mark(0)
            result = gpu.check(v, [tex], probes)
            gpu.mark(1)
            gpu.elapsed(0)  # validation only, never exported as a measurement
            if not np.isfinite(result).all() or np.ptp(result[:, :3]) < 1.e-6:
                raise RuntimeError(f"Failed GL preflight for {fmt}")
            progress(f"Preflight passed for {fmt}")
        finally:
            tex.close()
    return tools


def _head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _collect(args, gpu, tools):
    names = ("synthetic_mat",) if args.smoke else MATERIALS
    if not args.smoke and not ensure_inputs(args, names):
        return 2
    common = dict(experiment="EXP-012", smoke=args.smoke, device=args.device,
                  cuda_gpu=None if args.smoke else torch.cuda.get_device_name(),
                  gl=gpu.info, tools=tools, shader_protocol_sha256=source_hash(),
                  protocol=protocol(args.smoke), system=platform.system(), python=platform.python_version())
    run = dict(**common, head=_head(), started_utc=_utc(), materials={}, segments=[])
    session = uuid4().hex
    parts = []
    cache = args.work / "measurements"
    cache.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names, 1):
        progress(f"Material {i}/{len(names)} {name} | preparing trained backbones")
        prepared = prepare(args, name)
        meta = prepared[-1]
        run["materials"][name] = meta
        for fmt in gpu.info["formats"]:
            marker = json.dumps([common, meta, fmt], sort_keys=True, allow_nan=False)
            key = sha256(marker.encode()).hexdigest()
            path = cache / f"{name}_{fmt}_{key[:16]}.json"
            if path.exists() and not args.fresh:
                record = json.loads(path.read_text(encoding="utf-8"))
                if record["segment"]["key"] != key:
                    raise RuntimeError(f"Invalid measurement cache at {path}")
                progress(f"Restored {name}/{fmt} measurements")
            else:
                segment = dict(material=name, format=fmt, key=key, session=session, start_utc=_utc())
                data = collect(gpu, common["protocol"], prepared, fmt)
                segment["end_utc"] = _utc()
                record = dict(segment=segment, data=data)
                _save(path, record)
                progress(f"Saved {name}/{fmt} measurements")
            parts.append(record["data"])
            run["segments"].append(record["segment"])
        del prepared
    run["finished_utc"] = _utc()
    stage = args.work / "validated"
    package(stage, run, parts)
    counts = verify(stage, smoke=args.smoke)
    if args.smoke:
        progress(f"SMOKE ONLY passed {counts} at {stage}")
        return 0
    progress(f"Validated {counts}, publishing raw data locally")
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
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    args.pbr_root = (args.pbr_root or EXP009Config.load().pbr_root).resolve()
    with report_waits():
        progress("EXP-012 initializing desktop OpenGL 4.3 compute")
        gpu = GL(smoke=args.smoke)
        try:
            tools = _preflight(gpu, args.smoke)
            if getattr(args, "action", None) == "check":
                return 0
            return _collect(args, gpu, tools)
        finally:
            gpu.close()


def foreground(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "verify", "smoke"])
    add_arguments(parser)
    args = parser.parse_args(argv)
    if args.action == "verify":
        print("VERIFIED", verify(args.output / "data"))
        return 0
    args.smoke = args.action == "smoke"
    return run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    raise SystemExit(run(parser.parse_args()))
