"""FBR-005 / 21 Sponza pairs, 1024², seed 1701, no retraining of historical controls."""
import argparse
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import traceback

from common5 import PC, HERE, ARMS, SHA, p, torch, read, require, put, signature
import score5 as sc
import pipeline5 as flow
import learn5


def run_pilot(assets, work, emit):
    """Never continue with a CUDA context that saw a failed capture."""
    dst = work / "pilot.json"
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "_pilot",
           "--work", str(work), "--assets", str(assets)]
    emit("Checking CUDA Graph in a separate process against eager on both arms")
    with (work / "pilot.log").open("wb") as stream:
        rc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    if rc:
        emit(f"Pilot exited {rc}. Using eager on both arms. See {work/'pilot.log'}")
        return {"engine": "eager", "fallback": rc, "log_sha": SHA((work/"pilot.log").read_bytes())}
    result = read(dst)
    emit(f"Pilot engine {result['engine']} (eager/graph, short training windows {result['ratio']:.3f})")
    return result


def runtime():
    require(platform.system() == "Windows" and torch.cuda.is_available(),
            "formal runs require Windows CUDA; dev is a local CPU smoke only")
    dev = torch.cuda.get_device_properties(0)
    require("5060 ti" in dev.name.lower(), "select the original RTX 5060 Ti as CUDA:0")
    env = p.environment()
    require(env["packages"] == sc.history()["packages"] and env["cuda"] == sc.history()["cuda"],
            f"use FBR-004 Python environment; found {env['packages']}")
    drivers = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        timeout=30, text=True).strip().splitlines()
    return dict(os=platform.system(), protocol=signature(sc.protocol()), device="cuda", gpu=dev.name,
                drivers=drivers, vram=dev.total_memory, **env)


def prepare(arg, emit):
    spec = runtime()
    f = arg.work / "environment.json"
    if f.exists():
        found = read(f)
        require(found.pop("receipt") == signature(found), "bad environment receipt")
        for k, v in spec.items():
            require(found[k] == v, f"runtime changed: {k}. Preserve the current work directory.")
        flow.verify_platform(found)
        return found
    emit(f"{spec['gpu']} {spec['vram']/2**30:.1f} GiB; {shutil.disk_usage(arg.work).free/2**30:.1f} GiB disk free")
    expected_uv = sc.history()["acceleration"]["confirmations"]["graph_tiles"]["pairs"]["float"]
    require(learn5._uv_identity(False)[0] == expected_uv["candidate"]["evidence"]["uv"],
            "training UV stream differs from the 9,000-step FBR-004 run")
    materials = {}
    for i, name in enumerate(p.TARGETS, 1):
        emit(f"preflight source {i}/21 {name}")
        digests = p.material_hash(p.source(name, arg.assets))
        require(digests == sc.history()["materials"][name], f"physical mip drift vs FBR-004: {name}")
        materials[name] = digests
    spec.update(materials=materials, acceleration=run_pilot(arg.assets, arg.work, emit))
    flow.verify_platform(spec)
    flow.frozen(f, flow.receipt(spec))
    return spec


def smoke(root, spec, assets, emit, dev=False):
    gpu = "cpu" if dev else "cuda"
    path = root / "smoke.json"
    if not path.exists():
        phys = p.source("floor", assets)
        if dev:
            spec["materials"] = {"floor": p.material_hash(phys)}
        row = flow.case(root, spec, "floor", phys, gpu, True, emit)
        put(path, flow.receipt(dict(spec=spec, row=row)))
    pack = read(path)
    require(pack.pop("receipt") == signature(pack), "bad smoke receipt")
    if dev:
        spec["materials"] = pack["spec"]["materials"]
    require(pack["spec"] == spec, "smoke context changed")
    links = {"floor": flow.check_case(pack["row"], spec, "floor", True)}
    blobs = flow.models(root, links)
    emit(f"SMOKE PASSED {gpu}, 2 fits / 6 BC7 exports / 81 LOD; no formal samples")
    return blobs, links


def verify_probe(arg, root, spec, emit):
    import native5

    torch.cuda.empty_cache()
    exe = p.gpu.executable(arg.godot)
    local = root / "native-probe" / sc.native_code()[:16]
    smoke_models, smoke_links = smoke(arg.work / "smoke", spec, arg.assets, emit)
    path = local / "checked.json"
    previous = read(path) if path.exists() else {}
    if previous.get("code") != sc.native_code():
        emit("Vulkan probe before Sponza replay")
        result, images = native5.run(local, smoke_models, arg.assets, exe, arg.models28, arg.fbr4, True, emit)
        require(not images, "smoke never captures formal images")
        native5.verify_log(result, smoke_links, True)
        put(path, dict(code=sc.native_code(), log=result))
    else:
        native5.verify_log(previous["log"], smoke_links, True)
    emit("VULKAN PROBE PASSED")
    return exe


def early_probe(arg, root, spec, emit):
    # Training uses no Godot context. Defer rendering failures until its own phase.
    try:
        verify_probe(arg, root, spec, emit)
    except Exception as exc:
        path = arg.work / "probe_failure.log"
        path.write_text(traceback.format_exc(), encoding="utf8")
        emit(f"Native smoke deferred: {exc}. See {path}. Training will continue.")


def verify(emit, all_required=False):
    q, links = flow.verify_quality(emit)
    if all_required or (flow.BENCH / "manifest.json").is_file():
        flow.verify_native(q, links, emit)
        emit("ALL VERIFIED")
    else:
        emit("Only quality sealed. Native benchmark not yet verified.")


def status(work):
    for key in ("status", "environment"):
        path = work / (key + ".json")
        if path.exists():
            obj = read(path)
            print(key, obj if key == "status" else obj["acceleration"]["engine"])
    print("Paused:", (work / "pause").is_file(), "  work:", work)
    print("local floating endpoints", len(list((work / "full/cases").glob("*/*/fit.json"))), "/42")
    for folder in (flow.QUALITY, flow.BENCH):
        print(folder.name, len(list(folder.glob("*.json.gz"))), "parts,",
              "sealed" if (folder / "manifest.json").exists() else "not sealed")
    print("Check the recorded PID and progress.log before restarting. A stale status is not a live process.")


def execute(arg, emit):
    if arg.action == "dev":
        p.fit.configure("cpu")
        spec = dict(device="cpu", acceleration={"engine":"eager"}, protocol=signature(sc.protocol()))
        smoke(arg.work / "dev" / sc.code()[:16], spec, arg.assets, emit, True)
        emit("DEV ONLY: no GPU measurements, no formal records")
        return
    if arg.action in ("run", "all", "bench") and (flow.QUALITY / "manifest.json").is_file():
        if arg.action == "run" or (flow.BENCH / "manifest.json").is_file():
            verify(emit, arg.action != "run")
            return
    p.fit.configure("cuda")
    if arg.action == "bench":
        require((flow.QUALITY / "manifest.json").is_file(), "bench needs a sealed quality phase")
    if (flow.QUALITY / "manifest.json").is_file():
        require((arg.work / "environment.json").is_file(), "use the work directory of the original fits")
    spec = prepare(arg, emit)
    emit("CHECK PASSED engine=" + spec["acceleration"]["engine"] + " session=" + signature(spec)[:16])
    if arg.action == "check":
        return
    root = arg.work / "full"
    if not (flow.QUALITY / "manifest.json").is_file():
        smoke(arg.work / "smoke", spec, arg.assets, emit)
        if arg.action == "smoke":
            return
        if arg.action == "all":
            early_probe(arg, root, spec, emit)
        emit("21 pairs x 2 arms x 9000 steps. No old model will be trained.")
        q, links = flow.quality(root, spec, arg.assets, emit)
    else:
        if arg.action == "smoke":
            smoke(arg.work / "smoke", spec, arg.assets, emit)
            return
        q, links = flow.verify_quality(emit)
        require(q["spec"] == spec, "wrong quality folder")
    if arg.action in ("bench", "all"):
        # Preserve the independently verifiable training receipt even if Godot fails.
        emit("Quality sealed. Entering native phase; bench can resume without new fits.")
        exe = verify_probe(arg, root, q["spec"], emit)
        flow.native(root, q, links, arg, exe, emit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "smoke", "run", "bench", "all", "status",
                                           "verify", "verify-all", "dev", "_pilot"))
    parser.add_argument("--work", type=Path, default=PC / "runs/fbr005")
    parser.add_argument("--assets", type=Path, default=PC / "runs/exp025/assets")
    parser.add_argument("--models28", type=Path, default=PC / "runs/exp028")
    parser.add_argument("--fbr4", type=Path, default=PC / "runs/fbr004-fast")
    parser.add_argument("--godot", type=Path)
    arg = parser.parse_args()
    for option in ("work", "assets", "models28", "fbr4", "godot"):
        value = getattr(arg, option)
        if value is not None:
            setattr(arg, option, value.resolve())
    if arg.action == "status":
        status(arg.work)
        return
    if arg.action in ("verify", "verify-all"):
        verify(lambda msg: print(msg, flush=True), arg.action == "verify-all")
        return
    require(not (arg.work.is_relative_to(HERE) or HERE.is_relative_to(arg.work)), "separate work directory required")
    arg.work.mkdir(parents=True, exist_ok=True)
    if arg.action == "_pilot":
        p.fit.configure("cuda")
        put(arg.work / "pilot.json", learn5.qualify(p.source("floor", arg.assets), "cuda"))
        return
    # File locks are released by the OS after failures. The run.lock file itself is persistent.
    with p.prev.old.exclusive(arg.work):
        mon = p.prev.Monitor(arg.work, arg.action)
        thread = threading.Thread(target=mon.beat, daemon=True)
        thread.start()
        try:
            mon.write("starting")
            execute(arg, mon.write)
            mon.write("done", "complete")
        except KeyboardInterrupt:
            mon.write("paused, invoke the same command to resume", "paused")
            raise
        except BaseException as error:
            mon.write(f"{type(error).__name__}: {error}", "failed")
            raise
        finally:
            mon.done.set()
            thread.join()


if __name__ == "__main__":
    main()
