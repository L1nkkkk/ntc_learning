"""EXP-010 training. Keep the historical Task 2 control separate from L3 refits."""

from __future__ import annotations

from pathlib import Path

import torch

from .codecs.astc_codec import OfficialASTCCodec
from .exp006_baseline import ASTCEncodeCache
from .exp008_engine import run_full_astc_pipeline, select_blocks_joint_multilod
from .exp008_infra import DualTexMultiscaleFNTCModel, build_physical_gt_mip_chain, encode_pyramid_astc
from .exp009_engine import train_sca_joint
from .exp009_infra import SCAG2Model
from .exp010_model import CenteredSCA8


def make_control(mat, seed, train, cache_dir: Path, quality, device, *, smoke=False):
    """Rebuild one missing V4 Task 2 source, without writing to EXP-009."""
    codec = OfficialASTCCodec(block="6x6", quality=quality)
    cache = ASTCEncodeCache(cache_dir, quality=quality)
    model = SCAG2Model(mat.height, mat.width, mat.num_channels, variant="V4_G2_SCA8", seed=seed)
    train_sca_joint(model, mat, seed=seed, device=device, objective="L0", **train)
    run_full_astc_pipeline(model, mat, [codec], cache, coord_mode="none",
                           use_joint_astc=True, alt_rounds=1, cont_lod_train=False,
                           refit_steps=2 if smoke else 250, seed=seed)
    return model.cpu().state_dict()


def load_backbone(model, source):
    """Read an EXP-009 Task 2 V4 state, discarding only its old gain."""
    state = dict(source)
    raw = state.pop("sca_raw")
    if raw.shape != (8,):
        raise ValueError("Expected an EXP-009 V4 SCA8 checkpoint")
    for field in ("sca_raw", "sca_center"):
        if getattr(model, field, None) is not None:
            state[field] = getattr(model, field).detach()
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    if isinstance(model, CenteredSCA8):
        model.refresh_center_(initialize=True)


def train_joint(model, mat, physical, *, train, joint, seed, device, quality, cache_dir,
                resume_path=None, spec=None, progress=None):
    """Train, encode and alternate block selection and refits. Recovery is opt-in."""
    codec = OfficialASTCCodec(block="6x6", quality=quality)
    cache = ASTCEncodeCache(cache_dir, quality=quality)
    raw = build_physical_gt_mip_chain(mat, device=torch.device(device))
    report = progress or (lambda message: None)
    dual = isinstance(model, DualTexMultiscaleFNTCModel)
    split = len(model.pyr0) if dual else None
    trace, source, pending = [], [], None
    if resume_path is not None and resume_path.is_file():
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        if saved["spec"] != spec or saved["version"] != 1:
            raise ValueError(f"Resume settings differ at {resume_path}. Choose a new --exp010-root.")
        model.load_state_dict(saved["model"])
        model.eval()
        trace, pending = saved["trace"], saved["pending"]
        source = [grid.numpy() for grid in saved["source"]]
        previous = trace[-1]["stage"] if trace else "initialization"
        report(f"Restored {resume_path.name} after {previous}")
    done = {r["stage"] for r in trace}

    def save(training=None):
        if resume_path is None:
            return
        tmp = resume_path.with_suffix(".tmp")
        # Keep the original pre-ASTC grids for subsequent candidate generation.
        torch.save(dict(version=1, spec=spec, model=model.state_dict(), trace=trace,
                        source=[torch.from_numpy(g) for g in source], pending=training), tmp)
        tmp.replace(resume_path)

    def record(stage, **info):
        scale = None if dual else model.export_scale_values()["scale_values"]
        trace.append(dict(stage=stage, scale=scale, **info))
        save()
        report(f"{stage} complete")

    def train_stage(stage, stage_seed):
        nonlocal pending
        refit = stage != "pre_astc"
        params = dict(train)
        if refit:
            params.update(steps=joint["refit_steps"], lr_decoder=0.004)
        total = params["steps"]
        if pending and pending["stage"] != stage:
            raise ValueError(f"Unexpected stage in {resume_path}")
        state = pending["state"] if pending else None
        pending = None
        report(f"{stage} starting at step {state['step'] if state else 0}/{total}")

        def checkpoint(s):
            save(dict(stage=stage, state=s))
            remaining = s["elapsed"] * (total - s["step"]) / s["step"]
            report(f"{stage} saved step {s['step']}/{total} loss={s['loss']:.6g} "
                   f"stage ETA ~{remaining:.0f}s")

        return train_sca_joint(
            model, mat, **params, objective=joint["objective"], lambda_delta=joint["lambda_delta"],
            seed=stage_seed, device=device, enable_qat=not refit,
            resume=state, checkpoint=checkpoint if resume_path is not None else None,
        )

    if "pre_astc" not in done:
        info = train_stage("pre_astc", seed)
        if dual:
            p0, p1 = model.export_pyrs_np()
            source = p0 + p1
        else:
            source = model.export_grids_np()
        record("pre_astc", **info)
    if "standard_astc" not in done:
        report(f"Encoding {len(source)} ASTC levels with {codec.executable.name}")
        encoded = [encode_pyramid_astc(pyr, codec, cache, quant_spec=model.quant_spec,
                                       progress=progress)
                   for pyr in ([source[:split], source[split:]] if dual else [source])]
        if dual:
            model.load_pyrs_np(encoded[0][0], encoded[1][0])
        else:
            model.load_grids_np(encoded[0][0])
        record("standard_astc", feature_bytes=sum(meta["net_payload_bytes"] for _, _, meta in encoded))
    for grids in ((model.pyr0, model.pyr1) if dual else (model.grids,)):
        grids.requires_grad_(False)

    for rnd in range(joint["alt_rounds"] + 1):
        stage = f"refit_{rnd}"
        if stage in done:
            continue
        if rnd and f"blocks_{rnd}" not in done:
            report(f"Selecting ASTC blocks, round {rnd}/{joint['alt_rounds']}")
            selection = select_blocks_joint_multilod(
                model, mat, raw, physical, [codec, codec] if dual else [codec], cache,
                source_grids=(source[:split], source[split:]) if dual else source,
                include_cont_in_selection=True, progress=progress,
            )
            record(f"blocks_{rnd}", swaps=int(selection["blocks_swapped"]))
        # Keep the center constant during each block search so the affine
        # Jacobian remains exact. Refresh from the accepted grids before refit.
        if isinstance(model, CenteredSCA8) and not pending:
            model.refresh_center_()
        info = train_stage(stage, seed + 91 + rnd)
        record(stage, **info)
    model.eval()
    return trace
