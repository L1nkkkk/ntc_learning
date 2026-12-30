"""BCNet single-chain 21x3 Windows queue. See AGENT_PROMPT.md."""

import argparse
from pathlib import Path
import platform
import shutil
import subprocess
import threading

import plan4 as cfg
import tune4
from plan3 import (
    fit,
    torch,
    gpu,
    material_hash,
    source,
    require,
    environment,
    signature,
    read,
    TARGETS,
    CASES,
    prev,
    SHA,
)
import exports4 as ex
import pipeline4 as flow
import runtime4 as rt


def platform_check(arg, emit):
    require(platform.system() == "Windows" and torch.cuda.is_available(), "Windows CUDA required")
    gpu_name = torch.cuda.get_device_name()
    require("5060 ti" in gpu_name.lower(), "select the original RTX 5060 Ti as CUDA:0")
    drv = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], timeout=30, text=True
        )
        .strip()
        .splitlines()
    )
    env = environment()
    require(
        env["packages"] == cfg.upstream()["spec"]["packages"], "use the exact FBR-003 Python packages"
    )
    materials = {}
    for i, name in enumerate(TARGETS, 1):
        emit(f"source {i}/21 {name}")
        materials[name] = material_hash(source(name, arg.assets, pinned=True))
    spec = dict(
        device="cuda",
        os=platform.system(),
        gpu=gpu_name,
        torch=str(torch.__version__),
        vram=torch.cuda.get_device_properties(0).total_memory,
        drivers=drv,
        materials=materials,
        protocol=signature(cfg.protocol()),
        **env,
    )
    flow.hardware(spec)
    free = shutil.disk_usage(arg.work).free / 2**30
    emit(f"{gpu_name}, disk free {free:.1f} GiB. Allow 55 GiB in a fresh work directory.")
    if arg.action == "check":
        for k in CASES:
            cfg.historical(k)
        try:
            rt.n.preflight(arg.models28)
            rt.n._assets(arg.assets)
            emit("EXP-028 controls and full Sponza scene ready")
        except (ValueError, KeyError, OSError) as e:
            emit("BENCH INPUTS MISSING. Quality and validation remain runnable. " + str(e))
    spec["acceleration"] = tune4.qualify(arg, spec, emit)
    flow.runtime(spec)
    return spec


def smoke(root, arg, emit, dev=False, *, engine="eager"):
    """Same 1K layouts, all seven train trajectories, all codecs. No test can create a formal part."""
    key = "floor-1703"
    phys = source("floor", arg.assets, pinned=not dev)
    tiny = dict(materials={"floor": material_hash(phys)}, acceleration=dict(selected=engine))
    seal = dict(winner=cfg.FALLBACK, protocol="smoke")
    item = flow.run_case(root, key, phys, arg.device, emit, seal, True, engine=engine)
    _, fps = flow.check_case(key, item, tiny, seal, True)
    require(len(fps) == len(cfg.LABELS), "missing smoke outputs")
    rt.one(root, arg, key, phys, cfg.FALLBACK, {k: v["sha"] for k, v in fps.items()}, emit, True, dev)
    emit(f"smoke verified {len(fps)} deployments plus F6/SBR native probes")


def verify(all_phases, emit):
    stages = [k for k in cfg.PHASES if (cfg.PACKAGE / k / "manifest.json").is_file()]
    require(
        stages
        and stages == list(cfg.PHASES[: len(stages)])
        and (not all_phases or len(stages) == len(cfg.PHASES)),
        "missing or unsealed phases",
    )
    q, link = flow.verify_quality(cfg.PACKAGE / "quality", emit)
    emit("VERIFIED quality " + q["receipt"])
    if "validation" in stages:
        v = rt.verify_validation(cfg.PACKAGE / "validation", q, link, emit)
        emit("VERIFIED validation " + v["receipt"])
    if "benchmark" in stages:
        b = rt.verify_benchmark(cfg.PACKAGE / "benchmark", q, link, v)
        emit("VERIFIED benchmark " + b["receipt"])
    if all_phases:
        require(
            {x.name for x in cfg.PACKAGE.iterdir()} == set(cfg.PHASES) | {"screens"}, "unexpected paths"
        )
        emit("ALL THREE PHASES VERIFIED")
    else:
        emit("Verified sealed phases only. Never submit unsealed parts.")


def status(arg):
    file = arg.work / "status.json"
    print(file.read_text("utf8") if file.exists() else "No previous status")
    print("pause", (arg.work / "pause").exists())
    selected = arg.work / "acceleration.json"
    if selected.exists():
        data = read(selected)
        name = data["selected"]
        print("training engine", name, "selection receipt", data["receipt"])
        if name != "eager":
            ratio = tune4.speed(data["confirmations"][name]["pairs"], tune4.FINAL)
            print(
                f"training-only pilot {ratio:.3f}x, projected {tune4.hours(data):.2f}h excluding encoding and validation"
            )
    else:
        print("no accelerator selected yet")
    for key in cfg.PHASES:
        path = cfg.PACKAGE / key
        print(
            key,
            sum(1 for _ in path.glob("*.json.gz")),
            "parts",
            "sealed" if (path / "manifest.json").is_file() else "unsealed",
        )
    for root in arg.work.glob("full/*/cases"):
        print(
            root,
            len(list(root.glob("*/*/fit.json"))),
            "/",
            len(cfg.TRAIN) * len(CASES),
            "local endpoints",
        )
    print("Check process and progress.log before restarting. A killed process can leave stale status.")


def gate(arg, spec, name, write=False):
    path = arg.work / (name + ".json")
    identity = dict(experiment="FBR-004", name=name, session=signature(spec))
    if write:
        flow.frozen(path, identity)
    require(path.is_file() and read(path) == identity, "run " + name + " in this work directory first")


def execute(arg, emit):
    dev = arg.action == "dev"
    arg.device = "cpu" if dev else "cuda"
    fit.configure(arg.device)
    arg.exe = gpu.executable(arg.godot)
    if dev:
        smoke(arg.work / "dev" / cfg.code()[:16], arg, emit, True)
        emit("DEV PASSED, no formal gates or data")
        return
    spec = platform_check(arg, emit)
    sid = signature(spec)[:16]
    if arg.action == "check":
        gate(arg, spec, "check", True)
        emit("CHECK PASSED " + sid)
        return
    gate(arg, spec, "check")
    if arg.action == "smoke":
        flag = arg.work / "smoke.json"
        if not flag.exists():
            smoke(arg.work / "smoke" / sid, arg, emit, engine=spec["acceleration"]["selected"])
            gate(arg, spec, "smoke", True)
        gate(arg, spec, "smoke")
        emit("SMOKE PASSED " + sid)
        return
    gate(arg, spec, "smoke")
    root = arg.work / "full" / sid
    flow.frozen(arg.work / "formal.json", dict(spec=spec, session=sid))
    emit(f"FBR-004 {sid} 21x3, 7 x 9000 steps/cell, {len(cfg.LABELS)} deployments/cell")
    if arg.action in ("run", "all"):
        q, link = flow.quality(root, arg, spec, emit)
    else:
        q, link = flow.verify_quality(cfg.PACKAGE / "quality", emit)
        require(spec == q["spec"], "runtime mismatch")
    if arg.action in ("validate", "all"):
        v = rt.validate(root, arg, q, link, emit)
    if arg.action in ("bench", "all"):
        if arg.action == "bench":
            v = rt.verify_validation(cfg.PACKAGE / "validation", q, link, emit)
        rt.benchmark(root, arg, q, link, v, emit)


def main():
    require(__debug__, "run without Python -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action",
        choices=(
            "status",
            "check",
            "smoke",
            "run",
            "validate",
            "bench",
            "all",
            "verify",
            "verify-all",
            "dev",
        ),
    )
    cli.add_argument("--work", type=Path, default=cfg.WORK)
    cli.add_argument("--assets", type=Path, default=cfg.PC / "runs/exp025/assets")
    cli.add_argument("--models28", type=Path, default=cfg.PC / "runs/exp028")
    cli.add_argument("--godot", type=Path)
    arg = cli.parse_args()
    for field in ("work", "assets", "models28"):
        setattr(arg, field, getattr(arg, field).resolve())
    if arg.action == "status":
        status(arg)
        return
    if arg.action in ("verify", "verify-all"):
        verify(arg.action == "verify-all", lambda msg: print(msg, flush=True))
        return
    require(
        not (arg.work.is_relative_to(cfg.HERE) or cfg.HERE.is_relative_to(arg.work)),
        "use a separate working directory",
    )
    arg.work.mkdir(parents=True, exist_ok=True)
    with prev.old.exclusive(arg.work):
        mon = prev.Monitor(arg.work, arg.action)
        thread = threading.Thread(target=mon.beat, daemon=True)
        thread.start()
        try:
            mon.write("starting")
            execute(arg, mon.write)
            mon.write("done", "complete")
        except KeyboardInterrupt:
            mon.write("paused, resume with the same command", "paused")
            raise
        except BaseException as exc:
            mon.write(f"{type(exc).__name__}: {exc}", "failed")
            raise
        finally:
            mon.done.set()
            thread.join()


if __name__ == "__main__":
    main()
