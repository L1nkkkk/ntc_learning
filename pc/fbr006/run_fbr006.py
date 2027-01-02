"""FBR-006 runner: paired 1-fetch single-chain training, BC7 deployment, 81-LOD evaluation & GLSL export."""

import argparse
import csv
import gc
import math
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from common6 import (
    ARMS, HERE, L, PC, PILOT5, SEED, SHA, atomic, c, p, put, read, require,
    shader_core, signature, torch,
)
import deploy6
import learn6
from pipeline3 import checked, frozen, load_piece, receipt, write_piece
import score6 as sc


def parse_materials(raw):
    if raw == "pilot5":
        return list(PILOT5)
    if raw == "all":
        return list(p.TARGETS)
    names = [x.strip() for x in raw.split(",") if x.strip()]
    require(names and all(n in p.TARGETS for n in names), f"unknown material in {raw}")
    return names


def parse_arms(raw):
    arms = [x.strip() for x in raw.split(",") if x.strip()]
    require(arms and all(a in ARMS for a in arms), f"unknown arm in {raw}")
    return arms


def arm_order(arms, idx):
    """Rotate arm execution order per material to balance thermal/order drift."""
    shift = idx % len(arms)
    return list(arms[shift:]) + list(arms[:shift])


def run_pilot(assets, work, arms, loss_mode, nl_reg, block_reg, emit):
    dst = work / "pilot.json"
    cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()), "_pilot",
        "--work", str(work), "--assets", str(assets),
        "--arms", ",".join(arms), "--loss", loss_mode,
        "--nl-reg", str(nl_reg), "--block-reg", str(block_reg),
    ]
    emit("Qualifying CUDA Graph parity against eager on selected arms")
    with (work / "pilot.log").open("wb") as stream:
        rc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    if rc:
        emit(f"Pilot exited {rc}; falling back to eager. See {work / 'pilot.log'}")
        return {"engine": "eager", "fallback": rc, "log_sha": SHA((work / "pilot.log").read_bytes())}
    result = read(dst)
    emit(f"Pilot engine={result['engine']} (eager/graph={result['ratio']:.3f}x)")
    return result


def prepare(arg, materials, arms, emit):
    is_cuda = arg.device == "cuda"
    require(not is_cuda or torch.cuda.is_available(), "CUDA requested but unavailable")
    p.fit.configure(arg.device)
    proto = sc.protocol(materials, arms, arg.loss, arg.codec, arg.nl_reg, arg.block_reg)
    env = p.environment()
    dev = torch.cuda.get_device_properties(0) if is_cuda else None
    spec = dict(
        os=platform.system(),
        protocol=signature(proto),
        device=arg.device,
        gpu=dev.name if is_cuda else "cpu",
        vram=dev.total_memory if is_cuda else 0,
        **env,
    )
    f = arg.work / "environment.json"
    if f.exists():
        found = read(f)
        require(found.pop("receipt") == signature(found), "bad environment receipt")
        for k, v in spec.items():
            require(found[k] == v, f"environment/protocol changed on key '{k}'. Use a fresh --work directory.")
        return found

    if is_cuda:
        emit(f"{spec['gpu']} {spec['vram']/2**30:.1f} GiB; {shutil.disk_usage(arg.work).free/2**30:.1f} GiB free")
    mat_hashes = {}
    for i, name in enumerate(materials, 1):
        emit(f"preflight {i}/{len(materials)} {name}")
        mat_hashes[name] = p.material_hash(p.source(name, arg.assets))
    accel = (
        {"engine": "eager"}
        if (not is_cuda or arg.eager)
        else run_pilot(arg.assets, arg.work, arms, arg.loss, arg.nl_reg, arg.block_reg, emit)
    )
    spec.update(materials=mat_hashes, acceleration=accel)
    frozen(f, receipt(spec))
    return spec


def _local_blobs(folder, record):
    blobs = {}
    for tag, fp in record["outputs"].items():
        payload = checked(folder / (tag + ".bin"), fp["sha"])
        require(fp == c.fingerprints(payload, L), f"bad {tag} BC7 chain")
        blobs[tag] = payload
    return blobs


def run_case(root, spec, name, phys, arms, arg, smoke, emit):
    require(p.material_hash(phys) == spec["materials"][name], "material fingerprint mismatch: " + name)
    folder = root / "cases" / name
    session = signature(spec)
    frozen(folder / "identity.json", dict(session=session, name=name, smoke=smoke))
    order = arm_order(arms, list(p.TARGETS).index(name))
    item = dict(name=name, session=session, smoke=smoke, order=order, seed=SEED, arms={})
    engine = spec["acceleration"]["engine"]

    for arm in order:
        loc = folder / arm
        emit(f"{name}/{arm} training begin (loss={arg.loss}, nl_reg={arg.nl_reg}, block_reg={arg.block_reg})")
        grid, head, fit = learn6.train(
            loc, arm, phys, arg.device, engine, smoke, emit,
            loss_mode=arg.loss, nl_reg=arg.nl_reg, block_reg=arg.block_reg,
        )
        export = loc / "export.json"
        if not export.is_file():
            blobs, log = deploy6.deploy(arm, grid, head, phys, arg.device, smoke, emit, codec=arg.codec)
            for tag, blob in blobs.items():
                atomic(loc / (tag + ".bin"), blob)
            put(export, receipt(dict(parent=fit["final"], record=log)))
        info = read(export)
        require(info.pop("receipt") == signature(info) and info["parent"] == fit["final"], "export mismatch")
        log = info["record"]
        deploy6.verify_log(log, arm, smoke)
        blobs = _local_blobs(loc, log)

        score_path = loc / "scores.json"
        if not score_path.exists():
            t0 = perf_counter()
            values = sc.curves(phys, arm, grid, head, blobs, smoke, emit)
            put(score_path, receipt(dict(deployment=signature(info), curves=values, seconds=perf_counter() - t0)))
        res = read(score_path)
        require(res.pop("receipt") == signature(res) and res["deployment"] == signature(info), "score mismatch")
        sc.verify_curves(res["curves"])

        item["arms"][arm] = dict(
            arm=arm,
            training=fit,
            deployment=log,
            parent=fit["final"],
            curves=res["curves"],
            eval_s=res["seconds"],
        )
        emit(f"{name}/{arm} done: train={fit['seconds']:.1f}s, bc7={log['seconds']:.1f}s, eval={res['seconds']:.1f}s")
        del grid, head, blobs
        gc.collect()
    return item


def write_summary_csv(path, summary, materials, arms):
    cols = [
        "material", "arm", "val_float_q35", "val_u8_q35", "val_direct_q35",
        "val_selected_q35", "val_refit_q35", "hold_l0", "hold_q02", "hold_q25",
        "hold_q35", "hold_l4", "hold_far", "l0_normal_p95", "l0_color_rmse",
        "l0_roughness_rmse", "val_u8_mse_e6", "val_refit_add_mse_e6", "val_bc7_drop_db",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for name in materials:
            for arm in arms:
                s = summary["by_material"][name][arm]
                w.writerow([
                    name, arm, s["val_float_q35"], s["val_u8_q35"], s["val_direct_q35"],
                    s["val_selected_q35"], s["val_refit_q35"], s["l0"], s["q02"], s["q25"],
                    s["q35"], s["l4"], s["far"], s["l0_normal_p95"], s["l0_color_rmse"],
                    s["l0_roughness_rmse"], s["val_u8_mse_e6"], s["val_refit_add_mse_e6"],
                    s["val_bc7_drop_db"],
                ])


def export_shaders(folder, arms):
    folder.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        atomic(folder / f"{arm}.glsl", shader_core(arm).encode("utf-8"))


def run_quality(arg, materials, arms, emit):
    spec = prepare(arg, materials, arms, emit)
    root = arg.work / "full"
    out_dir = arg.work / "quality"
    out_dir.mkdir(parents=True, exist_ok=True)
    parts, records, costs = {}, {}, []

    for i, name in enumerate(materials, 1):
        gz = out_dir / (name + ".json.gz")
        emit(f"material {i}/{len(materials)} {name}")
        if gz.is_file():
            parts[name] = SHA(gz.read_bytes())
            row = load_piece(out_dir, name, parts[name])
            require(row["session"] == signature(spec) and set(row["arms"]) == set(arms), "cached material mismatch")
            emit(f"{name} verified cached archive")
        else:
            t0 = perf_counter()
            phys = p.source(name, arg.assets)
            row = run_case(root, spec, name, phys, arms, arg, False, emit)
            del phys
            parts[name] = write_piece(out_dir, name, row)
            elapsed = perf_counter() - t0
            costs.append(elapsed)
            eta = sum(costs) / len(costs) * (len(materials) - i) / 60.0
            emit(f"{name} archived in {elapsed:.1f}s (remaining ~{eta:.1f} min)")
        records[name] = row

    summary = sc.summarize_paired(records, arms)
    proto = sc.protocol(materials, arms, arg.loss, arg.codec, arg.nl_reg, arg.block_reg)
    doc = receipt(dict(phase="quality", protocol=proto, spec=spec, parts=parts, paired=summary))
    frozen(out_dir / "manifest.json", doc)
    write_summary_csv(arg.work / "summary.csv", summary, materials, arms)
    export_shaders(arg.work / "shaders", arms)
    emit("\n" + sc.format_table(summary, arms))
    emit(f"\nSealed quality manifest: {out_dir / 'manifest.json'}")
    emit(f"Summary CSV: {arg.work / 'summary.csv'}")


def run_smoke(arg, arms, emit, dev=False):
    arg.device = "cpu" if dev else arg.device
    p.fit.configure(arg.device)
    phys = p.source("floor", arg.assets)
    proto = sc.protocol(["floor"], arms, arg.loss, arg.codec, arg.nl_reg, arg.block_reg)
    spec = dict(
        os=platform.system(),
        protocol=signature(proto),
        device=arg.device,
        gpu="cpu" if dev else torch.cuda.get_device_name(0),
        materials={"floor": p.material_hash(phys)},
        acceleration={"engine": "eager"},
    )
    root = arg.work / ("dev" if dev else "smoke") / signature(proto)[:16]
    row = run_case(root, spec, "floor", phys, arms, arg, True, emit)
    summary = sc.summarize_paired({"floor": row}, arms)
    export_shaders(root / "shaders", arms)
    emit("\n" + sc.format_table(summary, arms))
    emit(f"SMOKE PASSED ({arg.device}, {len(arms)} arms, 81 LODs)")


def verify_work(work, emit):
    qdir = work / "quality"
    doc = read(qdir / "manifest.json")
    r = doc.pop("receipt")
    require(r == signature(doc) and doc["phase"] == "quality", "invalid quality manifest receipt")
    arms = doc["protocol"]["arms"]
    materials = doc["protocol"]["materials"]
    records = {}
    for name in materials:
        row = load_piece(qdir, name, doc["parts"][name])
        for arm in arms:
            learn6.verify_log(row["arms"][arm]["training"], arm, False)
            deploy6.verify_log(row["arms"][arm]["deployment"], arm, False)
            sc.verify_curves(row["arms"][arm]["curves"])
        records[name] = row
    recomputed = sc.summarize_paired(records, arms)
    require(p.close_scores(recomputed, doc["paired"]), "summary mismatch")
    emit(sc.format_table(recomputed, arms))
    emit(f"VERIFIED {len(materials)} materials x {len(arms)} arms; receipt={r[:16]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dev", "smoke", "check", "run", "status", "verify", "_pilot"))
    parser.add_argument("--work", type=Path, default=PC / "runs/fbr006")
    parser.add_argument("--assets", type=Path, default=PC / "runs/exp025/assets")
    parser.add_argument("--materials", default="pilot5", help="'pilot5', 'all', or comma-separated names")
    parser.add_argument("--arms", default=",".join(ARMS), help="comma-separated arms from " + ",".join(ARMS))
    parser.add_argument("--loss", choices=learn6.LOSS_MODES, default="post", help="raw or late-stage post_torch")
    parser.add_argument("--codec", choices=deploy6.CODECS, default="plane", help="fast5 (5) or plane (18 candidates)")
    parser.add_argument("--nl-reg", type=float, default=1e-4, help="L2 regularization on nonlinear residual")
    parser.add_argument("--block-reg", type=float, default=0.0, help="optional 4x4 BC7 3+1 block low-rank regularizer")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--eager", action="store_true", help="skip CUDA Graph and force eager execution")
    arg = parser.parse_args()

    arg.work = arg.work.resolve()
    arg.assets = arg.assets.resolve()
    materials = parse_materials(arg.materials)
    arms = parse_arms(arg.arms)
    emit = lambda msg: print(msg, flush=True)

    if arg.action == "status":
        qdir = arg.work / "quality"
        fits = len(list((arg.work / "full/cases").glob("*/*/fit.json"))) if (arg.work / "full/cases").exists() else 0
        print(f"work: {arg.work}")
        print(f"completed fits: {fits} / {len(materials) * len(arms)}")
        print(f"archived materials: {len(list(qdir.glob('*.json.gz'))) if qdir.exists() else 0} / {len(materials)}")
        print(f"manifest sealed: {(qdir / 'manifest.json').is_file()}")
        return
    if arg.action == "verify":
        verify_work(arg.work, emit)
        return

    require(not (arg.work.is_relative_to(HERE) or HERE.is_relative_to(arg.work)), "separate --work dir required")
    arg.work.mkdir(parents=True, exist_ok=True)

    if arg.action == "_pilot":
        p.fit.configure("cuda")
        res = learn6.qualify(p.source("floor", arg.assets), "cuda", arms, arg.loss, arg.nl_reg, arg.block_reg)
        put(arg.work / "pilot.json", res)
        return
    if arg.action == "dev":
        run_smoke(arg, arms, emit, dev=True)
        return
    if arg.action == "smoke":
        run_smoke(arg, arms, emit, dev=False)
        return
    if arg.action == "check":
        spec = prepare(arg, materials, arms, emit)
        emit(f"CHECK PASSED engine={spec['acceleration']['engine']} materials={len(materials)} arms={arms}")
        return
    run_quality(arg, materials, arms, emit)


if __name__ == "__main__":
    main()
