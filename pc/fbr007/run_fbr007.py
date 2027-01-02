"""FBR-007 runner: controlled ablation of PBR Relighting + Shading-Aware BC7/adj + Cascaded Color->ORM + ADMM."""

import argparse
import csv
import gc
import gzip
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from common7 import (
    ARCHS, DIAG5, HERE, L, PC, PILOT5, SEED, SHA, atomic, c, p, put, read, require,
    shader_core, signature, torch,
)
import deploy7
import learn7
from pipeline3 import checked, frozen, receipt, write_piece
import score7 as sc

# Controlled ablation arms:
#   res4_base  : FBR-006 control (pure_res4 + post2n 2x normal + plane, no adj, no ADMM)
#   res4_pbr   : Direction A only (pure_res4 + IBL+Sun GGX PBR relighting + Shading-Aware plane + adj)
#   casc4_pbr  : Direction A + B (Color-Conditioned casc4 + PBR relighting + Shading-Aware plane + adj)
#   casc4_admm : Direction A + B + Real-BC7 Proximal ADMM (2 rounds, warm-started from casc4_pbr base!)
#   casc8_pbr  : Wide Mobile-FP16 Cascaded (h1=8, hm=4) + PBR + plane + adj
#   casc8_admm : Wide Mobile-FP16 Cascaded + PBR + ADMM + plane + adj
ARM_SPECS = {
    "pure_pbr": dict(arch="pure", loss_mode="pbr", pbr_weight=1.0, use_adj=True, use_admm=False),
    "pure_admm": dict(arch="pure", loss_mode="pbr", pbr_weight=1.0, use_adj=True, use_admm=True, base_from="pure_pbr"),
    "res4_base": dict(arch="pure_res4", loss_mode="post2n", pbr_weight=0.0, use_adj=False, use_admm=False),
    "res4_pbr": dict(arch="pure_res4", loss_mode="pbr", pbr_weight=1.0, use_adj=True, use_admm=False),
    "res4_admm": dict(arch="pure_res4", loss_mode="pbr", pbr_weight=1.0, use_adj=True, use_admm=True, base_from="res4_pbr"),
    "casc4_pbr": dict(arch="casc4", loss_mode="pbr", pbr_weight=1.0, use_adj=True, use_admm=False),
    "casc4_admm": dict(arch="casc4", loss_mode="pbr", pbr_weight=1.0, use_adj=True, use_admm=True, base_from="casc4_pbr"),
    "casc8_pbr": dict(arch="casc8", loss_mode="pbr", pbr_weight=1.0, use_adj=True, use_admm=False),
    "casc8_admm": dict(arch="casc8", loss_mode="pbr", pbr_weight=1.0, use_adj=True, use_admm=True, base_from="casc8_pbr"),
    "gmix2_pbr": dict(arch="gated_mix2", loss_mode="pbr", pbr_weight=1.0, use_adj=True, use_admm=False),
    "gmix2_admm": dict(arch="gated_mix2", loss_mode="pbr", pbr_weight=1.0, use_adj=True, use_admm=True, base_from="gmix2_pbr"),
    "gmix3_pbr": dict(arch="gated_mix3", loss_mode="pbr", pbr_weight=1.0, use_adj=True, use_admm=False),
    "gmix3_admm": dict(arch="gated_mix3", loss_mode="pbr", pbr_weight=1.0, use_adj=True, use_admm=True, base_from="gmix3_pbr"),
}
DEFAULT_ARMS = ("res4_base", "res4_pbr", "casc4_pbr", "casc4_admm")


def parse_materials(raw):
    if raw == "diag5":
        return list(DIAG5)
    if raw == "pilot5":
        return list(PILOT5)
    if raw == "all":
        return list(p.TARGETS)
    names = [x.strip() for x in raw.split(",") if x.strip()]
    require(names and all(n in p.TARGETS for n in names), f"unknown material in {raw}")
    return names


def parse_arms(raw):
    arms = [x.strip() for x in raw.split(",") if x.strip()]
    require(arms and all(a in ARM_SPECS for a in arms), f"unknown arm in {raw}; choices={list(ARM_SPECS)}")
    return arms


def run_pilot(assets, work, arms, nl_reg, emit):
    dst = work / "pilot.json"
    arches = sorted({ARM_SPECS[a]["arch"] for a in arms})
    cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()), "_pilot",
        "--work", str(work), "--assets", str(assets),
        "--arches", ",".join(arches), "--nl-reg", str(nl_reg),
    ]
    emit(f"Qualifying CUDA Graph parity against eager on arches={arches}")
    with (work / "pilot.log").open("wb") as stream:
        rc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    if rc:
        emit(f"Pilot exited {rc}; falling back to eager. See {work / 'pilot.log'}")
        return {"engine": "eager", "fallback": rc, "log_sha": SHA((work / "pilot.log").read_bytes())}
    result = read(dst)
    emit(f"Pilot engine={result['engine']} (eager/graph={result['ratio']:.3f}x)")
    return result


def prepare(arg, materials, arms, emit):
    f = arg.work / "environment.json"
    if f.is_file():
        return read(f)
    is_cuda = torch.device(arg.device).type == "cuda"
    spec = dict(
        experiment="FBR-007",
        code=sc.code(),
        seed=SEED,
        materials_order=list(materials),
        arms=list(arms),
        arm_specs={a: ARM_SPECS[a] for a in arms},
        codec=arg.codec,
        nl_reg=float(arg.nl_reg),
        device=arg.device,
        gpu=torch.cuda.get_device_name(arg.device) if is_cuda else "cpu",
        torch=torch.__version__,
        cuda=torch.version.cuda,
        python=platform.python_version(),
        layout=L.describe(),
    )
    mat_hashes = {}
    for i, name in enumerate(materials, 1):
        emit(f"preflight {i}/{len(materials)} {name}")
        mat_hashes[name] = p.material_hash(p.source(name, arg.assets))
    accel = (
        {"engine": "eager"}
        if (not is_cuda or arg.eager)
        else run_pilot(arg.assets, arg.work, arms, arg.nl_reg, emit)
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
    item = dict(name=name, session=session, smoke=smoke, order=list(arms), seed=SEED, arms={})
    engine = spec["acceleration"]["engine"]

    base_cache = {}
    for arm in arms:
        cfg = ARM_SPECS[arm]
        arch = cfg["arch"]
        loss_mode = cfg["loss_mode"]
        pbr_w = cfg["pbr_weight"]
        use_adj = cfg["use_adj"]
        use_admm = cfg["use_admm"]
        loc = folder / arm

        # Paired warm-start: ADMM arm reuses the exact trained base model when its parent arm ran.
        parent = cfg.get("base_from")
        if use_admm and parent and parent in base_cache:
            base_g, base_h, fit = base_cache[parent]
            emit(f"{name}/{arm} reusing exact base fit from {parent} for paired ADMM")
        else:
            emit(f"{name}/{arm} base training (arch={arch}, loss={loss_mode}, pbr_w={pbr_w})")
            base_g, base_h, fit = learn7.train(
                loc / "base" if use_admm else loc,
                arch, phys, arg.device, engine, smoke, emit,
                loss_mode=loss_mode, pbr_weight=pbr_w, nl_reg=arg.nl_reg,
            )
            base_cache[arm] = (base_g, base_h, fit)

        admm_info = None
        if use_admm:
            emit(f"{name}/{arm} starting Real-BC7 Proximal ADMM refinement")
            def _proj(z_in, h_in, _r_idx, _arch=arch, _lm=loss_mode, _pw=pbr_w):
                return deploy7.project_bc7(
                    _arch, z_in, h_in, phys, arg.device, smoke,
                    codec=arg.codec, loss_mode=_lm, pbr_weight=_pw,
                )
            grid, head, admm_info = learn7.admm_refine(
                loc, arch, base_g, base_h, phys, arg.device, engine, smoke, _proj, emit,
                loss_mode=loss_mode, pbr_weight=pbr_w, nl_reg=arg.nl_reg,
            )
            parent_fp = admm_info["final"]
        else:
            grid, head = base_g, base_h
            parent_fp = fit["final"]

        export = loc / "export.json"
        if not export.is_file():
            emit(f"{name}/{arm} deploying BC7 (codec={arg.codec}, adj={use_adj})")
            blobs, record = deploy7.deploy(
                arch, grid, head, phys, arg.device, smoke, emit,
                codec=arg.codec, loss_mode=loss_mode, pbr_weight=pbr_w, use_adj=use_adj,
            )
            for tag, blob in blobs.items():
                atomic(loc / (tag + ".bin"), blob)
            frozen(export, receipt(dict(parent=parent_fp, record=record)))
        else:
            saved = read(export)
            require(saved["parent"] == parent_fp, f"stale export for {name}/{arm}")
            record = saved["record"]
            blobs = _local_blobs(loc, record)

        emit(f"{name}/{arm} evaluating 81-LOD G-buffer + Cook-Torrance GGX Relight + FP16 audit")
        curves = sc.curves(phys, arch, grid, head, blobs, smoke, emit)
        item["arms"][arm] = dict(fit=fit, admm=admm_info, deploy=record, curves=curves)
        del blobs, grid, head
        gc.collect()
        if torch.device(arg.device).type == "cuda":
            torch.cuda.empty_cache()
    return item


def export_shaders(work, arms):
    sdir = work / "shaders"
    sdir.mkdir(parents=True, exist_ok=True)
    for arch in sorted({ARM_SPECS[a]["arch"] for a in arms}):
        atomic(sdir / f"{arch}.glsl", shader_core(arch).encode("utf-8"))


def write_summary_csv(path, summary, arms):
    cols = [
        "material", "arm", "l0", "q02", "q25", "q35", "far",
        "l0_normal_p95", "l0_color_rmse", "l0_roughness_rmse", "l0_metallic_rmse",
        "relit_q35", "relit_l0", "val_u8_q35", "val_selected_q35", "val_adj_q35", "val_refit_q35",
        "val_refit_add_mse_e6", "val_bc7_drop_db", "val_adj_gain_db", "fp16_q35_drop_db",
    ]
    rows = []
    for mat, row in summary["by_material"].items():
        for arm in arms:
            entry = row[arm]
            rows.append([mat, arm] + [f"{entry[k]:.6f}" for k in cols[2:]])
    buf = [",".join(cols)] + [",".join(r) for r in rows]
    atomic(path, ("\n".join(buf) + "\n").encode("utf-8"))


def run(arg, smoke, emit):
    materials = parse_materials(arg.materials)
    arms = parse_arms(arg.arms)
    arm_arches = {a: ARM_SPECS[a]["arch"] for a in arms}
    arg.work.mkdir(parents=True, exist_ok=True)
    spec = prepare(arg, materials, arms, emit)
    root = arg.work / ("smoke" if smoke else "full")
    records = {}
    t0 = perf_counter()

    rec_dir = root / "records"
    rec_dir.mkdir(parents=True, exist_ok=True)
    for idx, name in enumerate(materials, 1):
        piece = rec_dir / f"{name}.json.gz"
        if piece.is_file():
            emit(f"skip completed material {idx}/{len(materials)}: {name}")
            records[name] = json.loads(gzip.decompress(piece.read_bytes()))
            continue
        emit(f"=== material {idx}/{len(materials)}: {name} ===")
        phys = p.source(name, arg.assets)
        row = run_case(root, spec, name, phys, arms, arg, smoke, emit)
        write_piece(rec_dir, name, row)
        records[name] = row
        del phys
        gc.collect()

    summary = sc.summarize_paired(records, arms, arm_arches)
    table = sc.format_table(summary, arms, arm_arches)
    emit("\n" + table + "\n")
    export_shaders(arg.work, arms)
    write_summary_csv(arg.work / ("smoke_summary.csv" if smoke else "summary.csv"), summary, arms)

    out_dir = arg.work / ("smoke_quality" if smoke else "quality")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        experiment="FBR-007",
        smoke=bool(smoke),
        seconds=perf_counter() - t0,
        spec=spec,
        materials=list(materials),
        arms=list(arms),
        arm_arches=arm_arches,
        summary=summary,
        table=table,
    )
    sealed = receipt(manifest)
    put(out_dir / "manifest.json", sealed)
    emit(f"Sealed FBR-007 manifest -> {out_dir / 'manifest.json'} (receipt={sealed['receipt'][:16]})")
    return sealed


def main():
    ap = argparse.ArgumentParser(description="FBR-007: PBR Relighting + Color-Conditioned Cascaded + Real-BC7 ADMM")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("--work", type=Path, default=PC / "runs/fbr007")
        sp.add_argument("--assets", type=Path, default=PC / "runs/exp025/assets")
        sp.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        sp.add_argument("--materials", default="diag5", help="diag5, pilot5, all, or comma-separated names")
        sp.add_argument("--arms", default=",".join(DEFAULT_ARMS))
        sp.add_argument("--codec", default="plane", choices=deploy7.CODECS)
        sp.add_argument("--nl-reg", type=float, default=1e-4)
        sp.add_argument("--eager", action="store_true")

    for name in ("run", "smoke"):
        add_common(sub.add_parser(name))

    pp = sub.add_parser("_pilot")
    pp.add_argument("--work", type=Path, required=True)
    pp.add_argument("--assets", type=Path, required=True)
    pp.add_argument("--arches", default="pure_res4,casc4")
    pp.add_argument("--nl-reg", type=float, default=1e-4)

    args = ap.parse_args()
    if args.cmd == "_pilot":
        arches = [a.strip() for a in args.arches.split(",") if a.strip()]
        phys = p.source(DIAG5[0], args.assets)
        res = learn7.qualify(phys, "cuda", arches=arches, loss_mode="pbr", pbr_weight=1.0, nl_reg=args.nl_reg)
        put(args.work / "pilot.json", res)
        return
    run(args, smoke=(args.cmd == "smoke"), emit=lambda msg: print(msg, flush=True))


if __name__ == "__main__":
    main()
