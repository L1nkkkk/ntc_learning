"""EXP-011: measure cross-group residuals and fit a single interpolation weight.

This is an offline diagnostic on EXP-010 deploy checkpoints. No training or ASTC
encoding. The physical reference is always sampled at the original screen LOD.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from .data.pbr import load_pbr_material
from .exp008_infra import apply_decoder_postprocess as post, build_physical_gt_mip_chain_phys
from .exp009_eval import get_property_slices, metrics_from_preds, sample_gt_lod
from .exp009_infra import EXP009Config, SCAG2Model, make_random_uv, ntc_lab_root, protocol_uv_seed
from .exp010_model import CenteredSCA8
from .exp010_train import load_backbone

STARTS = (1, 3)
FIT_T = (0.25, 0.5, 0.75)
TEST_T = tuple(i / 8 for i in range(1, 8))


def weight(t, beta):
    """Monotone for |beta| <= 1. Used ONLY between odd and even LODs."""
    return t + beta * t * (1.0 - t)


def endpoints(model, uv, start):
    return tuple(model.decode_integer_lod_raw(uv, j) for j in (start, start + 1))


def midpoint_terms(left_error, right_error, mid_error):
    """Exact MSE accounting in output space, including non-affine effects."""
    a, b, mid = left_error.double(), right_error.double(), mid_error.double()
    endpoint = 0.25 * (a.square().mean() + b.square().mean())
    cross = 0.5 * (a * b).mean()
    actual = mid.square().mean()
    # Correlation removes each channel's mean. The MSE cross term above must not.
    ac, bc = a - a.mean(0), b - b.mean(0)
    norm = (ac.square().sum() * bc.square().sum()).sqrt().item()
    return dict(endpoint_mse_term=endpoint.item(), cross_mse_term=cross.item(),
                nonlinear_remainder=(actual - endpoint - cross).item(), midpoint_mse=actual.item(),
                centered_corr=(ac * bc).sum().item() / norm if norm > 0 else None)


def best_beta(grid, scores):
    """Break exact ties in favor of the smallest change, in particular beta=0."""
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite EXP-011 fit score")
    ties = grid[scores == scores.max()]
    return ties[ties.abs().argmin()].item()


@torch.no_grad()
def fit_beta(model, mat, physical, uv):
    """Select one shared beta using only fit UVs, with equal weight per interior LOD."""
    grid = torch.linspace(-1, 1, 65, device=uv.device)
    by_span = []
    for start in STARTS:
        left, right = endpoints(model, uv, start)
        scores = []
        for t in FIT_T:
            gt = sample_gt_lod(physical, uv, start + t, mat)
            chunks = []
            for beta in grid.split(8):
                w = weight(t, beta[:, None, None])
                pred = post(torch.lerp(left, right, w), mat)
                mse = (pred - gt).square().mean((1, 2))
                chunks.append(-10 * mse.clamp_min(1e-12).log10())
            scores.append(torch.cat(chunks))
        by_span.append(torch.stack(scores).mean(0))
    shared = torch.stack(by_span).mean(0)
    curve = pd.DataFrame(dict(beta=grid.cpu().numpy(), fit_psnr=shared.cpu().numpy(),
                              **{f"fit_{s}_{s+1}": y.cpu().numpy() for s, y in zip(STARTS, by_span)}))
    return best_beta(grid, shared), curve


@torch.no_grad()
def evaluate_betas(model, mat, physical, uv, start, betas):
    """Reuse the same native predictions, reference and endpoints for all weights."""
    left, right = endpoints(model, uv, start)
    slices = get_property_slices(mat)
    errors, rows = {}, {beta: [] for beta in betas}
    for t in (0., *TEST_T, 1.):
        lod = start + t
        gt = sample_gt_lod(physical, uv, lod, mat)
        native = model.decode_continuous_lod_raw(uv, lod)
        linear = torch.lerp(left, right, t)
        # The affine identity holds before clamping and normal renormalization.
        torch.testing.assert_close(linear, native, atol=2e-5, rtol=2e-5)
        ref = post(native, mat)
        before = metrics_from_preds(ref, gt, mat, slices)
        if t in (0., 0.5, 1.):
            errors[t] = ref - gt
        for beta, values in rows.items():
            w = weight(t, beta)
            # Zero means no change to the native shader path, including rounding.
            if beta == 0:
                after = before
            else:
                fitted = post(torch.lerp(left, right, w), mat)
                if t in (0., 1.):
                    torch.testing.assert_close(ref, fitted, atol=0, rtol=0)
                after = metrics_from_preds(fitted, gt, mat, slices)
            values.append(dict(start=start, lod=lod, beta=beta, weight=w,
                               linear_db=before["psnr_channel"], fitted_db=after["psnr_channel"],
                               gain_db=after["psnr_channel"] - before["psnr_channel"],
                               linear_normal_deg=before["normal_ang_mean"],
                               fitted_normal_deg=after["normal_ang_mean"]))
    terms = []
    for prop, (lo, hi) in {"all": (0, mat.num_channels), **slices}.items():
        stats = midpoint_terms(*(errors[t][:, lo:hi] for t in (0., 1., 0.5)))
        terms.append(dict(lod=start + 0.5, property=prop, **stats))
    return rows, terms


def evaluate_span(model, mat, physical, uv, start, beta):
    rows, terms = evaluate_betas(model, mat, physical, uv, start, [beta])
    return rows[beta], terms


@torch.no_grad()
def load_deploy(folder, mat, device, source=None):
    """Restore the exact EXP-010 deploy simulation: decoded grids, FP16 W/b and packed U8."""
    record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    spec = record["spec"]
    if spec["material"] != mat.name or spec["tensor_sha256"] != hashlib.sha256(mat.tensor.tobytes()).hexdigest():
        raise ValueError(f"Material does not match EXP-010: {folder}")
    if spec["center"] == "G2":
        model = SCAG2Model(mat.height, mat.width, mat.num_channels, variant="V0_G2_Original")
    else:
        model = CenteredSCA8(mat.height, mat.num_channels, center=spec["center"], alpha=spec["alpha"])
    if spec["phase"] == "joint":
        state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    else:
        path = source or Path(spec["source"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["source_sha256"]:
            raise ValueError(f"Frozen backbone differs from EXP-010: {path}")
        load_backbone(model, torch.load(path, map_location="cpu", weights_only=True))
    if isinstance(model, CenteredSCA8):
        model.load_modulation_((folder / "modulation.bin").read_bytes())
    for p in (model.W, model.b):
        p.copy_(p.half().float())
    deploy = next(row for row in record["rows"] if row["precision"] == "deploy")
    return model.to(device).eval().requires_grad_(False), spec, deploy


def summarize(curve):
    # A gain over C-SCA8 itself and a gain over G2 are different comparisons.
    g2 = curve[curve.model == "G2"].set_index("lod")
    rows = []
    for (label, start), span in curve.groupby(["model", "start"], sort=False):
        inner = span[(span.lod > start) & (span.lod < start + 1)]
        mid = inner[inner.lod == start + 0.5].iloc[0]
        ref = g2.loc[mid.lod]
        rows.append(dict(model=label, lod=mid.lod, beta=mid.beta, linear_db=mid.linear_db,
                         fitted_db=mid.fitted_db, gain_db=mid.gain_db,
                         initial_gap_db=mid.linear_db - ref.linear_db,
                         vs_linear_g2_db=mid.fitted_db - ref.linear_db,
                         vs_fitted_g2_db=mid.fitted_db - ref.fitted_db,
                         interior_gain_db=inner.gain_db.mean(), worst_gain_db=inner.gain_db.min(),
                         normal_change_deg=mid.fitted_normal_deg - mid.linear_normal_deg))
    return pd.DataFrame(rows)


def load_pair(*, name, material, size, seed, device, exp010_root, pbr_root, source=None):
    """Replay matched EXP-010 models and recreate the two EXP-011 UV streams."""
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("--case must name one EXP-010 case directory")
    joint = name.startswith("L3_")
    phase = "joint" if joint else "frozen"
    control = "L3_G2_0.0" if joint else "identity_G2_0.0"
    if name == control:
        raise ValueError("Choose a modulated case. G2 is already included.")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    key = f"{material}_{size}_s{seed}"
    root = exp010_root / key / phase
    for tag in (control, name):
        if not (root / tag / "result.json").is_file():
            raise FileNotFoundError(f"Missing local EXP-010 run: {root / tag}. "
                                    "Set --exp010-root to the existing runs/exp010_csca8 folder.")
    mat = load_pbr_material(material, size=size, pbr_root=pbr_root or EXP009Config.load().pbr_root)
    physical = build_physical_gt_mip_chain_phys(mat, device=torch.device(device))
    models = {}
    fit_seed = protocol_uv_seed(mat.name, 20260911, "exp011-fit")
    fit = make_random_uv(8192, fit_seed, device)
    meta = dict(material=material, size=size, seed=seed, phase=phase,
                case=name, device=device, fit_t=FIT_T, test_t=TEST_T, fit_uv=len(fit), fit_seed=fit_seed)
    for label, tag in (("G2", control), (name, name)):
        model, spec, deploy = load_deploy(root / tag, mat, device, source)
        if (spec["phase"], spec["size"], spec["seed"]) != (phase, size, seed):
            raise ValueError(f"Inconsistent EXP-010 spec in {root / tag}")
        if fit_seed in (spec["fit_seed"], spec["test_seed"]):
            raise ValueError("Fit/test UV seed collision")
        if label == "G2":
            # Generate the entire original stream first to preserve CUDA RNG parity.
            test = make_random_uv(spec["test_uv"], spec["test_seed"], device)[:spec["half_uv"]]
            meta.update(test_seed=spec["test_seed"], test_uv=len(test),
                        tensor_sha256=spec["tensor_sha256"])
            reference = spec
        else:
            for field in ("test_seed", "test_uv", "half_uv", "block", "source_sha256"):
                if spec.get(field) != reference.get(field):
                    raise ValueError(f"Mismatched EXP-010 {field}")
        if spec["device"] != device:
            print(f"{label}: device changed, UV stream may differ from EXP-010")
        models[label] = (model, spec, deploy)
    return mat, physical, fit, test, models, meta


def check_replay(start, curve, deploy, label):
    prev = deploy[f"psnr_{start}_5"]
    mid = next(row for row in curve if row["lod"] == start + 0.5)
    if not abs(mid["linear_db"] - prev) <= 0.001:
        raise ValueError(f"EXP-010 deploy PSNR mismatch at LOD {start + 0.5} for {label}")


def run(args):
    mat, physical, fit, test, models, meta = load_pair(
        name=args.case, material=args.material, size=args.size, seed=args.seed, device=args.device,
        exp010_root=args.exp010_root, pbr_root=args.pbr_root, source=args.source)
    rows, diagnostics, fits = [], [], []
    for label, (model, spec, deploy) in models.items():
        beta, fit_curve = fit_beta(model, mat, physical, fit)
        fits.append(fit_curve.assign(model=label))
        for start in STARTS:
            curve, terms = evaluate_span(model, mat, physical, test, start, beta)
            if spec["device"] == meta["device"]:
                check_replay(start, curve, deploy, label)
            rows.extend(dict(model=label, **r) for r in curve)
            diagnostics.extend(dict(model=label, **r) for r in terms)
    curve = pd.DataFrame(rows)
    summary = summarize(curve)
    terms = pd.DataFrame(diagnostics).set_index(["lod", "property"])
    ref_terms = terms[terms.model == "G2"].reindex(terms.index)
    for field in ("endpoint_mse_term", "cross_mse_term", "nonlinear_remainder", "midpoint_mse"):
        terms["delta_" + field] = terms[field] - ref_terms[field]
    key = f"{args.material}_{args.size}_s{args.seed}"
    out = args.output / key / meta["phase"] / args.case
    out.mkdir(parents=True, exist_ok=True)
    for filename, table in (("summary", summary), ("curve", curve), ("fit", pd.concat(fits)),
                            ("decomposition", terms.reset_index())):
        table.to_csv(out / f"{filename}.csv", index=False)
    (out / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(summary.round(5).to_string(index=False))
    print(f"EXP-011 saved to {out}")
    return 0


def add_arguments(parser):
    parser.add_argument("--material", default="stone_paving070")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--case", default="L3_mean_0.2", help="EXP-010 case, e.g. balanced_learned_0.4")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--pbr-root", type=Path)
    parser.add_argument("--exp010-root", type=Path, default=ntc_lab_root() / "runs/exp010_csca8")
    parser.add_argument("--source", type=Path, help="original V4 .pt if a frozen run was moved")
    parser.add_argument("--output", type=Path, default=ntc_lab_root() / "runs/exp011_cross_group")
    parser.set_defaults(func=run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    raise SystemExit(run(parser.parse_args()))
