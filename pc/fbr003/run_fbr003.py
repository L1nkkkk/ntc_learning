"""FBR-003 full Windows queue. Use status, check, smoke, all, verify-all. See AGENT_PROMPT.md."""

import argparse
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import threading
import time

from plan3 import (
    WORK,
    PC,
    PACKAGE,
    CASES,
    TARGETS,
    REUSE,
    SEEDS,
    STEPS,
    MAIN,
    fit,
    m,
    d,
    c,
    prev,
    torch,
    gpu,
    L,
    describe,
    signature,
    read,
    put,
    require,
    code,
    source,
    prior,
    environment,
    material_hash,
    archives,
)
import pipeline3 as flow
import runtime3 as rt

STAGES = ("quality", "validation", "mobility", "benchmark")
ACTIONS = (
    "status",
    "check",
    "smoke",
    "run",
    "validate",
    "mobility",
    "bench",
    "all",
    "verify",
    "verify-all",
    "dev",
)


def platform_check(arg, work, emit):
    require(platform.system() == "Windows" and torch.cuda.is_available(), "Windows CUDA required")
    device = torch.cuda.get_device_name()
    require("5060 ti" in device.lower(), "select RTX 5060 Ti as CUDA:0")
    require(
        torch.version.cuda == "12.8" and str(torch.__version__).startswith("2.9.1"),
        "use the original PyTorch 2.9.1 + cu128 environment",
    )
    versions = environment()
    require(versions["python"].startswith("3.12."), "use original Python 3.12")
    for k, v in archives()[1]["spec"]["packages"].items():
        require(versions["packages"][k] == v, f"need original {k} {v} from FBR-001")
    drivers = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], timeout=30, text=True
        )
        .strip()
        .splitlines()
    )
    require(bool(drivers), "NVIDIA driver metadata")
    materials = {}
    for name in TARGETS:
        emit("checking 1K source " + name)
        materials[name] = material_hash(source(name, arg.assets, pinned=True))
    hashes = {}
    for key in REUSE:
        emit("checking original P " + key)
        hashes[key] = fit.fingerprint(*prior(arg.source, key))
    space = shutil.disk_usage(work).free / 1024**3
    emit(f"{device} available work disk {space:.1f} GiB. Plan 40 GiB for a fresh full run.")
    if arg.action == "check":
        try:
            rt.n.preflight(arg.models28)
            rt.n._assets(arg.assets)
            emit("21 original EXP-028 controls and complete Sponza cache present")
        except (ValueError, OSError, KeyError) as e:
            emit("BENCH DEPENDENCY MISSING. Other phases remain runnable. " + str(e))
    return dict(
        device="cuda",
        os="Windows",
        gpu=device,
        vram=torch.cuda.get_device_properties(0).total_memory,
        torch=str(torch.__version__),
        drivers=drivers,
        materials=materials,
        protocol=signature(describe()),
        reused=hashes,
        **versions,
    )


def gate(work, spec, stage, write=False):
    doc = dict(stage=stage, experiment="FBR-003", spec=signature(spec))
    path = work / (stage + ".json")
    if write:
        flow.frozen(path, doc)
    require(path.is_file() and read(path) == doc, "run " + stage + " first in the same FBR-003 work root")


def smoke(root, arg, emit, dev=False):
    key = "floor-1703"
    phys = source("floor", arg.assets, pinned=not dev)
    folder = flow.loc(root, key, 2048)
    state, info = flow.train_origin(root, arg, key, phys, emit, True)
    # Check a populated segment and a moving base, including its shared-layer diagnostics.
    physical = fit.data_device(phys, arg.device)
    for dist in (6, 2, 1):
        pair, s = flow.train.extend(
            root / f"trial-{dist}", key, state, physical, arg.device, 4096, dist, emit, True
        )
        flow.audit.check_seg(s, key, info["P"]["final"], 4096, dist, True)
        loc = root / f"trial-{dist}"
        mob = flow.cache(
            loc / "mobile.json", s["final"], lambda: flow.me.mobile_export(loc, pair, dist, emit)
        )
        x = flow.me.mobile_eval(loc, pair, mob, dist, phys, "val", True)
        require(set(x) == {"float", "zero", "half", "full"}, "mobile smoke")
        blob = flow.checked(loc / "full.bin", mob["full"]["fp"]["sha"])
        flow.moving3.run(loc / "gpu", arg.exe, blob, dist, dev)
    bank, evaluate = flow.export(root, arg, key, 2048, state, phys, emit, True)
    require(set(bank["outputs"]) == set(MAIN), "smoke recipes")
    flow.audit.summaries(evaluate("val"))
    fps = flow.payloads(bank)
    fast = flow.checked(folder / "fast.bin", fps["fast"])
    timing = flow.cache(
        root / "timing.json",
        fps,
        lambda: flow.me.time_encoders(state[0], fast, phys, bank["outputs"], emit, True),
    )
    rt.check_timing(timing, fps, True)
    row = rt.one(root, arg, key, 2048, "floor", phys, "five_safe", fps, root / "vulkan", emit, True)
    rt.check_one("floor", row, "five_safe", fps, material_hash(phys), True, True)
    if not dev:
        require(
            all("5060 ti" in r["device"]["gpu"].lower() for r in row["gpu"].values()),
            "smoke must run on native RTX 5060 Ti Vulkan",
        )
    emit(f"checked {len(MAIN)} exports, raw and post Vulkan, offline filtering, paired timing")


def status(arg):
    f = arg.work / "status.json"
    print(f.read_text(encoding="utf8") if f.exists() else "No previous task at " + str(arg.work))
    print("pause flag", (arg.work / "pause").exists())
    for k in STAGES:
        dest = PACKAGE / k
        print(
            k,
            sum(1 for _ in dest.glob("*.json.gz")),
            "parts",
            "manifest present" if (dest / "manifest.json").exists() else "unsealed",
        )
    for f in arg.work.glob("full/*/cases"):
        print(
            str(f), sum(1 for _ in f.glob("*/*/codec.json")), "of", len(CASES) * len(STEPS), "codec banks"
        )
    print("Saved status can be stale after a termination. Check the live PID and progress.log.")


def verify_all(complete, emit):
    ready = [k for k in STAGES if (PACKAGE / k / "manifest.json").exists()]
    require("quality" in ready and (not complete or tuple(ready) == STAGES), "missing sealed phases")
    q, link, traces = flow.verify_quality(PACKAGE / "quality", emit)
    emit("VERIFIED quality " + q["receipt"])
    if "validation" in ready:
        v = rt.verify_validation(PACKAGE / "validation", q, link, emit)
        emit("VERIFIED validation " + v["receipt"])
    if "mobility" in ready:
        u = flow.verify_mobility(PACKAGE / "mobility", q, traces)
        emit("VERIFIED mobility " + u["receipt"])
    if "benchmark" in ready:
        require("validation" in ready, "no linked validation")
        z = rt.verify_benchmark(PACKAGE / "benchmark", q, link, v)
        emit("VERIFIED benchmark " + z["receipt"])
    if complete:
        require({p.name for p in PACKAGE.iterdir()} == set(STAGES) | {"screens"}, "unexpected data file")
        emit("ALL FOUR PHASES VERIFIED")
    else:
        emit("Verified sealed phases only. Unsealed parts cannot be submitted.")


def execute(arg, emit):
    require(__debug__, "run without Python -O")
    work = arg.work
    dev = arg.action == "dev"
    arg.device = "cpu" if dev else "cuda"
    fit.configure(arg.device)
    arg.exe = gpu.executable(arg.godot)
    if dev:
        smoke(work / "dev" / code()[:16], arg, emit, True)
        emit("DEV PASSED (no formal gate or data)")
        return
    spec = platform_check(arg, work, emit)
    session = signature(spec)[:16]
    if arg.action == "check":
        gate(work, spec, "check", True)
        emit(f"CHECK PASSED session {session}")
        return
    gate(work, spec, "check")
    if arg.action == "smoke":
        smoke(work / "smoke" / session, arg, emit)
        gate(work, spec, "smoke", True)
        emit("SMOKE PASSED")
        return
    gate(work, spec, "smoke")
    if arg.action in ("all", "bench") and not (PACKAGE / "benchmark" / "manifest.json").exists():
        try:
            rt.n.preflight(arg.models28)
            rt.n._assets(arg.assets)
        except (ValueError, OSError, KeyError) as error:
            emit(f"Benchmark inputs unavailable: {error}. Use run, validate and mobility independently.")
            raise
    root = work / "full" / session
    flow.frozen(work / "formal.json", dict(session=session, spec=spec))
    emit(f"formal {session}, 21 x 3 profiles, 3 checkpoints x {len(MAIN)} deployments")
    if arg.action in ("run", "all"):
        q, link, traces = flow.quality(root, arg, spec, emit)
    else:
        q, link, traces = flow.verify_quality(PACKAGE / "quality", emit)
        require(q["spec"] == spec, "different hardware, assets or code")
    if arg.action in ("validate", "all"):
        v = rt.validate(root, arg, q, link, traces, emit)
    if arg.action in ("mobility", "all"):
        flow.mobility(root, arg, q, traces, emit)
    if arg.action in ("bench", "all"):
        if arg.action == "bench":
            v = rt.verify_validation(PACKAGE / "validation", q, link, emit)
        rt.benchmark(root, arg, q, link, v, emit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--assets", type=Path, default=PC / "runs/exp025/assets")
    parser.add_argument("--source", type=Path, default=PC / "runs/fbr001")
    parser.add_argument("--models28", type=Path, default=PC / "runs/exp028")
    parser.add_argument("--godot", type=Path)
    arg = parser.parse_args()
    for field in ("work", "assets", "source", "models28"):
        setattr(arg, field, getattr(arg, field).resolve())
    if arg.action == "status":
        status(arg)
        return
    if arg.action in ("verify", "verify-all"):
        verify_all(arg.action == "verify-all", lambda msg: print(msg, flush=True))
        return
    work = arg.work
    require(
        not work.is_relative_to(PACKAGE) and not PACKAGE.is_relative_to(work),
        "use a separate work directory",
    )
    work.mkdir(parents=True, exist_ok=True)
    with prev.old.exclusive(work):
        mon = prev.Monitor(work, arg.action)
        t = threading.Thread(target=mon.beat, daemon=True)
        t.start()
        try:
            mon.write("starting")
            execute(arg, mon.write)
            mon.write("done", "complete")
        except KeyboardInterrupt:
            mon.write("paused, rerun the same command to resume", "paused")
            raise
        except BaseException as exc:
            mon.write(f"{type(exc).__name__}: {exc}", "failed")
            raise
        finally:
            mon.done.set()
            t.join()


if __name__ == "__main__":
    main()
