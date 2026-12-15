"""EXP-010 C-SCA8. Run via 'ntc-lab exp010' from ntc_lab."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import pandas as pd
import torch
import yaml

from .data.pbr import load_pbr_material
from .exp008_infra import build_physical_gt_mip_chain_phys
from .exp009_infra import EXP009Config, SCAG2Model, ntc_lab_root
from .exp010_fit import Samples, evaluate, fit_frozen
from .exp010_model import CENTERS, CenteredSCA8
from .exp010_train import load_backbone, make_control, train_joint

METRICS = ["lod0_psnr", "odd_psnr", "half_psnr", "intra_half_psnr", "cross_half_psnr",
           "mean_cont_psnr", "edelta", "edelta_dc", "edelta_ac", "edelta_normal", "half_normal_deg"]


def add_arguments(parser):
    parser.add_argument("--config", type=Path, default=ntc_lab_root() / "configs/exp010_csca8.yaml")
    parser.add_argument("--phase", choices=("frozen", "joint", "both"), default="frozen")
    parser.add_argument("--materials", help="comma-separated material names")
    parser.add_argument("--seeds", help="comma-separated training seeds")
    parser.add_argument("--size", type=int, choices=(256, 512, 1024))
    parser.add_argument("--centers", help="comma-separated subset of zero,mean,learned,group")
    parser.add_argument("--alphas", help="comma-separated attenuation limits in (0,1]")
    parser.add_argument("--fit-loss", choices=("delta", "balanced"), help="default: both objectives")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--pbr-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, help="EXP-009 Task 2 models folder")
    parser.add_argument("--require-checkpoints", action="store_true", help="never train missing V4 sources")
    parser.add_argument("--smoke", action="store_true", help="32x32 synthetic fixture, short training, real ASTC")
    parser.add_argument("--plan", action="store_true", help="print jobs without training or loading data")
    parser.add_argument("--force", action="store_true", help="repeat completed variants")
    parser.set_defaults(func=run)


def _list(value, defaults, cast=str):
    items = [cast(i.strip()) for i in value.split(",")] if value is not None else list(defaults)
    if not items or "" in items or len(set(items)) != len(items):
        raise ValueError(f"Empty or duplicate choices: {items}")
    return items


def _save(path, value):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _source_file(folder, name, size, seed):
    return folder / f"task2_{name}_sz{size}_V4_G2_SCA8_s{seed}.pt"


def _cases(phase, losses, centers, alphas, joint):
    yield "G2", "identity" if phase == "frozen" else joint["objective"], 0.
    for loss, center, alpha in itertools.product(
        losses if phase == "frozen" else [joint["objective"]], centers, alphas
    ):
        yield center, loss, alpha


@torch.no_grad()
def _score(model, mat, test, output, info):
    """Score one variant in place, finishing with its deployed parameters."""
    payload = model.byte_accounting("6x6")["full_mip_feature_bytes"]
    rows = []
    modulated = isinstance(model, CenteredSCA8)

    def measure(precision, weight_bytes, mod_bytes):
        total = payload + weight_bytes * (model.W.numel() + model.b.numel()) + mod_bytes
        rows.append(dict(**info, precision=precision, mod_bytes=mod_bytes, texture_bytes=payload,
                         total_bytes=total, bpp=8 * total / mat.num_pixels, **evaluate(model, mat, test)))

    packed = model.pack_modulation() if modulated else b""
    measure("fp32", 4, len(packed) * 4)
    if modulated:
        scale = model.get_sca_vector(1)
        (output / "modulation.bin").write_bytes(packed)
        model.load_modulation_(packed)
        measure("u8", 4, len(packed))
        # Same quantized center and FP32 W/b. Only change the scale coding.
        # Simulate an absolute UNORM8 scale, including rounding at its bounds.
        direct = (scale * 255).round() / 255
        model.sca_raw.copy_((1 - direct) / model.alpha)
        measure("direct_u8", 4, len(packed))
        model.load_modulation_(packed)
    model.W.copy_(model.W.half().float())
    model.b.copy_(model.b.half().float())
    if modulated and model.center_kind == "zero":
        # Existing SCA8 deployment budget: eight FP16 gains, no center.
        model.sca_raw.copy_((1 - scale.half().float()) / model.alpha)
        measure("scale16", 2, 16)
        model.load_modulation_(packed)
    measure("deploy", 2, len(packed))
    return rows


def _report(root, rows):
    table = pd.DataFrame(rows)
    keys = ["phase", "material", "size", "seed"]
    # Match reference by W/b precision, not by modulation format.
    table["ref"] = table.precision.replace({"u8": "fp32", "direct_u8": "fp32", "scale16": "deploy"})
    for col in METRICS:
        table[col] = pd.to_numeric(table[col])
    baseline = table[table.center == "G2"].set_index(keys + ["ref"])
    pairs = table.set_index(keys + ["ref"])
    for metric in METRICS:
        pairs["vs_g2_" + metric] = pairs[metric] - baseline[metric].reindex(pairs.index).to_numpy()
    results = pairs.reset_index().drop(columns="ref")
    results.to_csv(root / "results.csv", index=False)
    for phase, subset in results.groupby("phase"):
        subset.to_csv(root / f"{phase}_results.csv", index=False)
    groups = ["phase", "size", "center", "objective", "alpha", "precision"]
    columns = ["bpp", *METRICS, *["vs_g2_" + k for k in METRICS]]
    summary = results.groupby(groups)
    means = summary[columns].mean()
    means.insert(0, "runs", summary.size())
    if "fit_ok" in results:
        means["fit_warnings"] = summary["fit_ok"].apply(lambda s: (s == False).sum())
    means.to_csv(root / "summary.csv")


def run(args, *, write_report=True, progress=None):
    root = ntc_lab_root()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = EXP009Config.load(root / cfg["base_config"])
    size = args.size or cfg["size"]
    materials = _list(args.materials, cfg["materials"])
    seeds = _list(args.seeds, cfg["seeds"], int)
    centers = _list(args.centers, cfg["centers"])
    alphas = _list(args.alphas, cfg["alphas"], float)
    losses = [args.fit_loss] if args.fit_loss else cfg["fit_losses"]
    joint = dict(cfg["joint"])
    if not set(centers) <= set(CENTERS) or not all(0 < a <= 1 for a in alphas):
        raise ValueError(f"Expected centers in {CENTERS} and 0 < alpha <= 1")
    if not losses or not set(losses) <= {"balanced", "delta"}:
        raise ValueError("Unknown fit loss")
    if joint["objective"] != "L3" or joint["lambda_delta"] <= 0 or joint["alt_rounds"] < 0 or joint["refit_steps"] < 1:
        raise ValueError("Joint runs require L3, positive lambda_delta/refit_steps and nonnegative rounds")
    train = {k: v for k, v in base.train_by_size[size].items() if k != "eval_every"}
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pbr = args.pbr_root or base.pbr_root
    sources = args.checkpoint_dir or base.output_dir / "exp009_shared_sca/models"
    out = args.output or root / cfg["output_dir"]
    ep = base.eval_protocol
    nfit, ntest, nhalf = cfg["fit_uv"], ep["random_uv_count"], cfg["half_test_uv"]
    quality = base.astc_quality
    if args.smoke:
        size, materials, seeds = 32, ["synthetic_mat"], [0]
        nfit, ntest, nhalf, quality = 128, 512, 256, "fastest"
        train.update(steps=6, samples_per_step=512)
        joint.update(refit_steps=3, alt_rounds=1)
        out = out / "smoke"
        if args.alphas is None:
            alphas = [0.4]
    phases = ("frozen", "joint") if args.phase == "both" else (args.phase,)
    jobs = {phase: list(_cases(phase, losses, centers, alphas, joint)) for phase in phases}
    total = len(materials) * len(seeds) * sum(map(len, jobs.values()))
    print(f"EXP-010: {total} cases, {device}, {size}x{size}, output {out}", flush=True)
    for phase, cases in jobs.items():
        print(f"{phase} per material/seed: {len(cases)}")
    if args.plan:
        for name, seed in itertools.product(materials, seeds):
            print(name, seed, end=" ")
            if "frozen" in jobs:
                src = _source_file(sources, name, size, seed)
                print(src, "found" if src.is_file() else "missing", end="")
            print()
        return 0
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    out.mkdir(parents=True, exist_ok=True)
    rows, completed = [], 0
    for name, seed in itertools.product(materials, seeds):
        if progress:
            progress(f"{name}: preparing material and UV samples")
        if args.smoke:
            from .exp009_tasks0_1 import _make_tiny_material
            mat = _make_tiny_material(size, seed)
        else:
            mat = load_pbr_material(name, size=size, pbr_root=pbr)
        physical = build_physical_gt_mip_chain_phys(mat, device=torch.device(device))
        test = Samples.make(mat, physical, tag="test", seed=ep["test_uv_seed"], count=ntest, half_count=nhalf)
        fit = Samples.make(mat, physical, tag="fit", seed=ep["fit_uv_seed"], count=nfit)
        if fit.seed == test.seed:
            raise ValueError("Fit and test UV seeds must be distinct")
        settings = dict(size=size, material=name, seed=seed, device=device, quality=quality, train=train,
                        fit_seed=fit.seed, test_seed=test.seed, fit_uv=nfit, test_uv=ntest, half_uv=nhalf,
                        tensor_sha256=hashlib.sha256(mat.tensor.tobytes()).hexdigest(), block="6x6")
        folder = out / f"{name}_{size}_s{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        cache = out / "astc_cache"
        source = None
        for phase in phases:
            context = dict(settings, phase=phase)
            if phase == "frozen":
                src = _source_file(sources, name, size, seed)
                if not src.is_file():
                    if args.require_checkpoints:
                        raise FileNotFoundError(f"Missing EXP-009 checkpoint: {src}")
                    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
                    src = folder / f"rebuilt_v4_{key}.pt"
                    if not src.exists() or args.force:
                        print(f"Rebuilding V4 for {name}, seed {seed}", flush=True)
                        _save(src, make_control(mat, seed, train, cache, quality, device, smoke=args.smoke))
                source = torch.load(src, weights_only=True, map_location="cpu")
                context.update(source=str(src), source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                               maxiter=cfg["maxiter"])
            else:
                context["joint"] = joint
            for center, loss, alpha in jobs[phase]:
                completed += 1
                dest = folder / phase / f"{loss}_{center}_{alpha}"
                dest.mkdir(parents=True, exist_ok=True)
                spec = dict(context, center=center, objective=loss, alpha=alpha)
                result = dest / "result.json"
                print(f"[{completed}/{total}] {name} seed={seed} {phase} {dest.name}", flush=True)
                files = [result]
                if phase == "joint":
                    files.append(dest / "model.pt")
                if center != "G2":
                    files.append(dest / "modulation.bin")
                if all(path.is_file() for path in files) and not args.force:
                    saved = json.loads(result.read_text(encoding="utf-8"))
                    if saved["spec"] != spec:
                        raise RuntimeError(f"Settings changed at {dest}. Use --force or another --output.")
                    rows.extend(saved["rows"])
                    if progress:
                        progress(f"{name}/{dest.name} already complete, reusing")
                    continue
                if center == "G2":
                    model = SCAG2Model(size, size, mat.num_channels, variant="V0_G2_Original", seed=seed)
                else:
                    model = CenteredSCA8(size, mat.num_channels, center=center, alpha=alpha, seed=seed)
                model.to(device)
                info = dict(phase=phase, material=name, size=size, seed=seed, center=center,
                            objective=loss, alpha=alpha)
                trace = []
                resume_path = dest / "exp011b_resume.pt" if progress and phase == "joint" else None
                if phase == "frozen":
                    load_backbone(model, source)
                    if center != "G2":
                        info.update(fit_frozen(model, mat, fit, loss, cfg["maxiter"]))
                        if not info["fit_ok"]:
                            print(f"Fit warning: {info['fit_status']}", flush=True)
                else:
                    def report(message):
                        progress(f"[{completed}/{total}] {name}/{dest.name} {message}")

                    trace = train_joint(model, mat, physical, train=train, joint=joint, seed=seed,
                                        device=device, quality=quality, cache_dir=cache, spec=spec,
                                        resume_path=resume_path, progress=report if progress else None)
                    _save(dest / "model.pt", model.state_dict())
                params = model.export_scale_values()
                if center != "G2":
                    params.update(center=model.sca_center.detach().cpu().tolist(),
                                  u=model.sca_raw.detach().cpu().tolist())
                info["min_scale"] = params["scale_min"]
                if progress:
                    progress(f"{name}/{dest.name} computing deployment metrics")
                scores = _score(model, mat, test, dest, info)
                _save(result, dict(spec=spec, params=params, stages=trace, rows=scores))
                if resume_path is not None:
                    resume_path.unlink(missing_ok=True)
                    progress(f"{name}/{dest.name} saved result.json")
                rows.extend(scores)
    # A later experiment may request just a few missing checkpoints. In that
    # case keep the original full-sweep CSVs intact.
    if write_report:
        _report(out, rows)
        print(f"Saved {len(rows)} rows to {out / 'results.csv'} and grouped means to summary.csv")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    raise SystemExit(run(parser.parse_args()))
