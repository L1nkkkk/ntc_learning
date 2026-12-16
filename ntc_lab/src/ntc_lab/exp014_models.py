"""Matched L3 models for EXP-014. Previous checkpoints are read-only inputs."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

import torch

from . import exp011
from .data.pbr import load_pbr_material
from .exp008_infra import SharedMipFNTCModel, build_physical_gt_mip_chain_phys
from .exp009_eval import get_property_slices
from .exp009_infra import EXP009Config, SCAG2Model, make_random_uv, ntc_lab_root, protocol_uv_seed
from .exp010 import _save
from .exp010_train import train_joint
from .exp011b import policies
from .exp011b_inputs import CONTROL, _missing_images, _restore_image, progress
from .exp012_models import DualL3, Variant, fingerprint

ROOT = ntc_lab_root()
BACKBONES = ("B0", "G2", "D1", "D1_bias")
VARIANTS = ("B0", "G2", "D1", "D1_bias", "G2_beta")
STAGES = ("pre_astc", "standard_astc", "refit_0", "blocks_1", "refit_1")


class FixedRole(SharedMipFNTCModel):
    def export_scale_values(self):
        # EXP-010 stage logger requests this field for every single-chain model.
        return {"scale_values": None}


@dataclass
class Candidate(Variant):
    @property
    def params_bytes(self):
        bias = self.model.b_indep if self.name == "D1_bias" else self.model.b
        return 2 * (self.model.W.numel() + bias.numel()) + 4 * int(self.name == "G2_beta")


def make_model(label, n, channels):
    if label == "B0":
        return DualL3(n, n, channels, (n, n), (n // 2, n // 2), activation="affine", seed=0)
    if label == "G2":
        return SCAG2Model(n, n, channels, variant="V0_G2_Original", seed=0)
    if label not in ("D1", "D1_bias"):
        raise ValueError(label)
    return FixedRole(n, n, channels, mode="D1_fixed" if label == "D1" else "D1_bias",
                     boundary_mode="clamp_last", seed=0)


def budget(smoke):
    if smoke:
        train = dict(steps=4, samples_per_step=512)
    else:
        train = {k: v for k, v in EXP009Config.load().train_by_size[256].items() if k != "eval_every"}
    return dict(size=32 if smoke else 256, seed=0, device="cpu" if smoke else "cuda",
                block="6x6", quality="fastest" if smoke else "medium", train=train,
                joint=dict(objective="L3", lambda_delta=.5, alt_rounds=1, refit_steps=2 if smoke else 250))


def _material(args, name):
    if args.smoke:
        from .exp009_tasks0_1 import _make_tiny_material
        return _make_tiny_material(32)
    entry = json.loads((ROOT / "configs/exp011b_assets.json").read_text(encoding="utf-8"))[name]
    missing = _missing_images(args.pbr_root, 256, name, entry)
    if missing and not args.prepare_missing:
        raise FileNotFoundError(f"Missing {missing[0]}. Use --prepare-missing.")
    for dest in missing:
        _restore_image(entry, dest)
    return load_pbr_material(name, size=256, pbr_root=args.pbr_root)


def _prior(args, spec, label):
    """Accept only matching EXP-012 B0 / EXP-010 G2. A new machine needs neither."""
    name = spec["material"]
    if label == "B0":
        path = args.exp012_root / name / "B0/trained.pt"
        if path.is_file():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["spec"] == dict(spec, schema=1, backbone=label):
                return saved["model"], saved["stages"], "EXP-012"
    if label == "G2":
        folder = args.exp010_root / f"{name}_256_s0/joint" / CONTROL
        if (folder / "model.pt").is_file() and (folder / "result.json").is_file():
            saved = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            required = dict(spec, phase="joint", center="G2", objective="L3", alpha=0.)
            if all(saved["spec"].get(k) == v for k, v in required.items()):
                state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
                return state, saved["stages"], "EXP-010"
    return None


def _train_or_restore(args, label, mat, physical, spec):
    model = make_model(label, mat.width, mat.num_channels).to(args.device)
    settings = dict(spec, backbone=label, schema="EXP-014.1")
    folder = args.work / "models" / mat.name / label
    folder.mkdir(parents=True, exist_ok=True)
    final, resume = folder / "trained.pt", folder / "resume.pt"
    log = f"{mat.name}/{label}"
    if final.is_file():
        saved = torch.load(final, map_location="cpu", weights_only=True)
        if saved["spec"] != settings:
            raise ValueError(f"Training settings changed at {final}. Choose a different --work.")
        state, stages, origin = saved["model"], saved["stages"], saved["origin"]
        progress(f"{log} restored local checkpoint")
    else:
        prior = None if args.smoke or resume.exists() else _prior(args, spec, label)
        if prior:
            state, stages, origin = prior
            progress(f"{log} matching {origin} checkpoint")
        else:
            origin = "EXP-014"
            stages = train_joint(model, mat, physical, train=spec["train"], joint=spec["joint"],
                                 seed=0, device=args.device, quality=spec["quality"],
                                 cache_dir=args.work / "astc_cache", spec=settings, resume_path=resume,
                                 progress=lambda msg: progress(f"{log} {msg}"))
            state = model.state_dict()
    model.load_state_dict(state, strict=True)
    if [s["stage"] for s in stages] != list(STAGES):
        raise ValueError(f"Incomplete stages for {log}")
    if not final.exists():
        _save(final, dict(spec=settings, model=state, stages=stages, origin=origin))
        resume.unlink(missing_ok=True)
    model.to(args.device).eval().requires_grad_(False)
    bias = model.b_indep if label == "D1_bias" else model.b
    for param in (model.W, bias):
        param.copy_(param.half().float())
    return model, dict(origin=origin, stages=stages, sha256=fingerprint(model))


def prepare(args, name):
    mat = _material(args, name)
    if mat.name != name or get_property_slices(mat)["normal"] != (3, 6):
        raise ValueError(f"Unexpected material or channel order for {name}")
    spec = dict(budget(args.smoke), material=name, tensor_sha256=sha256(mat.tensor.tobytes()).hexdigest())
    physical = build_physical_gt_mip_chain_phys(mat, device=torch.device(args.device))
    variants, records = {}, {}
    for label in BACKBONES:
        model, records[label] = _train_or_restore(args, label, mat, physical, spec)
        variants[label] = Candidate(label, model)
    # Recreate the EXP-012 fit and test streams, including the full CUDA draw before slicing.
    fit_seed = protocol_uv_seed(name, 20260911, "exp011-fit")
    test_seed = protocol_uv_seed(name, 20260915, "test")
    fit = make_random_uv(128 if args.smoke else 8192, fit_seed, args.device)
    test = make_random_uv(128 if args.smoke else 131072, test_seed, args.device)[:4096]
    model = variants["G2"].model
    beta = policies(*exp011.fit_beta(model, mat, physical, fit))["independent"]
    variants["G2_beta"] = Candidate("G2_beta", model, beta)
    meta = dict(settings=spec, channels=mat.num_channels, backbones=records, beta=list(beta),
                fit_seed=fit_seed, test_seed=test_seed, fit_uv=len(fit), test_uv=len(test))
    if test.is_cuda:
        torch.cuda.synchronize()
    return mat, physical, test, variants, meta
