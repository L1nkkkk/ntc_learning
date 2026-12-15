"""Prepare matched L3 backbones once, independently fit beta, export deployment inputs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch

from . import exp011
from .exp008_infra import DualTexMultiscaleFNTCModel, build_physical_gt_mip_chain_phys
from .exp009_eval import get_property_slices
from .exp009_infra import EXP009Config, SCAG2Model, make_random_uv
from .exp010 import _save
from .exp010_model import CenteredSCA8
from .exp010_train import train_joint
from .exp011b import policies
from .exp011b_inputs import CASE, progress
from .models.fntc import feature_to_uint8_np

VARIANTS = ("B0", "G2", "G2_beta", "CSCA8", "CSCA8_beta")


class DualL3(DualTexMultiscaleFNTCModel):
    """Use the EXP-008 native dual forward in the EXP-009/010 L3 training loop."""

    def _effective_grids(self):
        return self._effective_pyr(self.pyr0) + self._effective_pyr(self.pyr1)

    def decode_integer_lod_raw(self, uv, lod_int, *, eff_grids=None):
        return self.decode_continuous_lod_raw(uv, float(lod_int), eff_grids=eff_grids)

    def decode_continuous_lod_raw(self, uv, lod_screen, *, eff_grids=None, eff0=None, eff1=None):
        if eff_grids is not None:
            n = len(self.pyr0)
            eff0, eff1 = eff_grids[:n], eff_grids[n:]
        return super().decode_continuous_lod_raw(uv, lod_screen, eff0=eff0, eff1=eff1)


@dataclass
class Variant:
    name: str
    model: torch.nn.Module
    beta: tuple[float, float] = (0., 0.)

    def adjusted_lod(self, lod):
        i = int(lod)
        return i + exp011.weight(lod - i, self.beta[i // 2]) if i in exp011.STARTS else lod

    @property
    def params_bytes(self):
        m = self.model
        return (2 * (m.W.numel() + m.b.numel())
                + (len(m.pack_modulation()) if isinstance(m, CenteredSCA8) else 0)
                + (4 if self.name.endswith("_beta") else 0))


def pyramids(model):
    grids = model.export_pyrs_np() if isinstance(model, DualL3) else [model.export_grids_np()]
    return [[feature_to_uint8_np(g) for g in chain] for chain in grids]


def fingerprint(model):
    digest = hashlib.sha256()
    for key, t in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(t.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _backbone(model, label, mat, physical, spec, work):
    folder = work / mat.name / label
    folder.mkdir(parents=True, exist_ok=True)
    final, resume = folder / "trained.pt", folder / "resume.pt"
    settings = dict(spec, backbone=label, schema=1)
    if final.is_file():
        saved = torch.load(final, map_location="cpu", weights_only=True)
        if saved["spec"] != settings:
            raise ValueError(f"Different training settings at {final}. Use a new --work.")
        model.load_state_dict(saved["model"])
        progress(f"{mat.name}/{label} reusing trained.pt")
    else:
        trace = train_joint(model, mat, physical, train=spec["train"], joint=spec["joint"],
                            seed=spec["seed"], device=spec["device"], quality=spec["quality"],
                            cache_dir=work / "astc_cache", spec=settings, resume_path=resume,
                            progress=lambda msg: progress(f"{mat.name}/{label} {msg}"))
        saved = dict(spec=settings, model=model.state_dict(), stages=trace)
        _save(final, saved)
        resume.unlink(missing_ok=True)
    model.training_stages = saved.get("stages", [])
    model.to(spec["device"]).eval().requires_grad_(False)
    if isinstance(model, CenteredSCA8):
        model.load_modulation_(model.pack_modulation())
    for p in (model.W, model.b):
        p.copy_(p.half().float())
    return model


def _fixture(args):
    from .exp009_tasks0_1 import _make_tiny_material
    mat = _make_tiny_material(32)
    physical = build_physical_gt_mip_chain_phys(mat, device=torch.device("cpu"))
    spec = dict(size=32, material=mat.name, seed=0, device="cpu", quality="fastest",
                train=dict(steps=4, samples_per_step=512), block="6x6",
                joint=dict(objective="L3", lambda_delta=.5, alt_rounds=1, refit_steps=2))
    fit, test = (make_random_uv(128, s, "cpu") for s in (72, 73))
    g2 = SCAG2Model(32, 32, mat.num_channels, variant="V0_G2_Original")
    sca = CenteredSCA8(32, mat.num_channels, center="mean", alpha=.2)
    models = {label: _backbone(m, label, mat, physical, spec, args.work)
              for label, m in (("G2", g2), ("CSCA8", sca))}
    return mat, physical, fit, test, models, spec, dict(fit_seed=72, test_seed=73)


def _restore(args, name):
    mat, physical, fit, test, pair, meta = exp011.load_pair(
        name=CASE, material=name, size=args.size, seed=args.seed, device=args.device,
        exp010_root=args.exp010_root, pbr_root=args.pbr_root)
    ref = pair["G2"][1]
    expected = EXP009Config.load()
    train = {k: v for k, v in expected.train_by_size[args.size].items() if k != "eval_every"}
    if (ref["train"] != train or ref["quality"] != expected.astc_quality or ref["block"] != "6x6"
            or ref["joint"] != dict(objective="L3", lambda_delta=.5, alt_rounds=1, refit_steps=250)
            or ref["device"] != args.device or len(test) < 4096):
        raise ValueError("Expected full EXP-010 L3 budget on the selected device. Check --exp010-root.")
    for label, (_, spec, _) in pair.items():
        kind = ("G2", 0.) if label == "G2" else ("mean", .2)
        if (spec["center"], spec["alpha"]) != kind or spec["objective"] != "L3":
            raise ValueError(f"Wrong EXP-010 variant for {label}")
        for key in ("train", "quality", "joint", "device", "fit_seed", "fit_uv"):
            if spec[key] != ref[key]:
                raise ValueError(f"Mismatched {key} between EXP-010 models")
    settings = {k: ref[k] for k in ("size", "seed", "material", "device", "quality", "train",
                                     "joint", "block", "tensor_sha256")}
    return mat, physical, fit, test[:4096], {"G2": pair["G2"][0], "CSCA8": pair[CASE][0]}, settings, meta


def prepare(args, name):
    mat, physical, fit, test, models, spec, meta = _fixture(args) if args.smoke else _restore(args, name)
    if get_property_slices(mat)["normal"] != (3, 6):
        raise ValueError("EXP-012 shader expects encoded normal XYZ at channels 3..5")
    n = mat.width
    b0 = DualL3(n, n, mat.num_channels, (n, n), (n // 2, n // 2), activation="affine", seed=spec["seed"])
    variants = [Variant("B0", _backbone(b0, "B0", mat, physical, spec, args.work))]
    for key, model in models.items():
        progress(f"{name}/{key} fitting independent beta on {len(fit)} fit UVs")
        beta = policies(*exp011.fit_beta(model, mat, physical, fit))["independent"]
        variants.extend([Variant(key, model), Variant(key + "_beta", model, beta)])
    meta.update(settings=spec, channels=mat.num_channels, test_uv=len(test), fit_uv=len(fit),
                b0_stages=variants[0].model.training_stages,
                csca8_scale=models["CSCA8"].get_sca_vector(1).tolist(),
                csca8_center=models["CSCA8"].center_at(0).tolist(),
                model_sha256={v.name: fingerprint(v.model) for v in variants},
                beta={v.name: list(v.beta) for v in variants})
    if test.is_cuda:
        torch.cuda.synchronize()
    return mat, physical, test, variants, meta
