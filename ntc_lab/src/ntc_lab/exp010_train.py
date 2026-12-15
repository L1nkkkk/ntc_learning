"""EXP-010 training. Keep the historical Task 2 control separate from L3 refits."""

from __future__ import annotations

from pathlib import Path

import torch

from .codecs.astc_codec import OfficialASTCCodec
from .exp006_baseline import ASTCEncodeCache
from .exp008_engine import run_full_astc_pipeline, select_blocks_joint_multilod
from .exp008_infra import build_physical_gt_mip_chain, encode_pyramid_astc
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


def train_joint(model, mat, physical, *, train, joint, seed, device, quality, cache_dir):
    """Train from scratch, encode, then alternate block selection and decoder-only refits."""
    codec = OfficialASTCCodec(block="6x6", quality=quality)
    cache = ASTCEncodeCache(cache_dir, quality=quality)
    raw = build_physical_gt_mip_chain(mat, device=torch.device(device))
    trace = []

    def record(stage, **info):
        trace.append(dict(stage=stage, scale=model.export_scale_values()["scale_values"], **info))

    def train_stage(refit, stage_seed):
        params = dict(train)
        if refit:
            params.update(steps=joint["refit_steps"], lr_decoder=0.004)
        return train_sca_joint(
            model, mat, **params, objective=joint["objective"], lambda_delta=joint["lambda_delta"],
            seed=stage_seed, device=device, enable_qat=not refit,
        )

    info = train_stage(False, seed)
    record("pre_astc", **info)
    source = [g.copy() for g in model.export_grids_np()]
    decoded, _, meta = encode_pyramid_astc(source, codec, cache, quant_spec=model.quant_spec)
    model.load_grids_np(decoded)
    model.grids.requires_grad_(False)
    record("standard_astc", feature_bytes=meta["net_payload_bytes"])

    for rnd in range(joint["alt_rounds"] + 1):
        if rnd:
            selection = select_blocks_joint_multilod(
                model, mat, raw, physical, [codec], cache, source_grids=source,
                include_cont_in_selection=True,
            )
            record(f"blocks_{rnd}", swaps=int(selection["blocks_swapped"]))
        # Keep the center constant during each block search so the affine
        # Jacobian remains exact. Refresh from the accepted grids before refit.
        if isinstance(model, CenteredSCA8):
            model.refresh_center_()
        info = train_stage(True, seed + 91 + rnd)
        record(f"refit_{rnd}", **info)
    model.eval()
    return trace
