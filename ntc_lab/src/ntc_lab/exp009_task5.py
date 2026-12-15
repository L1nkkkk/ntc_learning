"""EXP-009 Task 5: Joint ASTC Compression Stages, Block Search and Dual Baselines."""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .codecs.astc_codec import OfficialASTCCodec, parse_astc_header
from .data.pbr import load_pbr_material
from .exp008_engine import run_full_astc_pipeline, train_multiscale_joint
from .exp008_infra import (
    DualTexMultiscaleFNTCModel,
    append_row_csv,
    encode_pyramid_astc,
    load_completed_keys,
    log_failure_csv,
)
from .exp009_infra import (
    EXP009Config,
    SCAG2Model,
    exp009_reports_dir,
    exp009_root,
    get_astc_cache,
)
from .exp009_engine import train_sca_joint
from .exp009_common import (
    _train_params_for_size,
    evaluate_protocol_for_model,
    flatten_pipeline_record,
    simulate_fp16_lod0_psnr,
)


def export_astc_binaries_from_grids(
    pre_grids: Sequence[np.ndarray],
    *,
    codec: OfficialASTCCodec,
    cache,
    quant_spec,
    out_dir: Path,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dec, raw_blobs, enc_meta = encode_pyramid_astc([np.asarray(g, dtype=np.float32).copy() for g in pre_grids], codec, cache, quant_spec=quant_spec)
    manifest: Dict[str, Any] = dict(meta)
    manifest["block"] = codec.block
    manifest["quality"] = codec.quality
    manifest["num_mips"] = len(raw_blobs)
    manifest["total_astc_file_bytes"] = int(sum(len(b) for b in raw_blobs))
    manifest["mips"] = []
    for i, blob in enumerate(raw_blobs):
        p = out_dir / f"mip_{i:02d}.astc"
        p.write_bytes(blob)
        hdr = parse_astc_header(blob)
        manifest["mips"].append({
            "mip": i, "file": p.name, "width": hdr.width, "height": hdr.height,
            "block": hdr.block, "payload_bytes": hdr.payload_bytes, "file_bytes": hdr.file_bytes,
        })
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def run_task5_astc_and_blocks(
    cfg: EXP009Config,
    *,
    materials: Sequence[str],
    size: int = 256,
    seeds: Sequence[int] = (0,),
    phase: str = "phase2",
    variants: Sequence[str] = ("V4_G2_SCA8",),
    blocks: Sequence[str] = ("6x6", "8x5", "8x6", "8x8"),
    include_dual: bool = True,
    dual_blocks: Optional[Sequence[Tuple[str, str]]] = None,
    alt_rounds: int = 2,
    export_binaries: bool = True,
    skip_existing: bool = True,
) -> pd.DataFrame:
    out_csv = exp009_reports_dir() / "task5_block_search.csv"
    fail_csv = exp009_reports_dir() / "failures.csv"
    done = load_completed_keys(out_csv, ["phase", "material", "size", "seed", "arch_id"]) if skip_existing else set()
    cache = get_astc_cache(cfg)
    tp = _train_params_for_size(cfg, size)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dual_pairs = list(dual_blocks) if dual_blocks is not None else [
        ("6x6", "6x6"), ("8x6", "6x6"), ("8x8", "6x6"), ("8x8", "8x6"), ("8x8", "8x8"),
    ]
    exported = False

    for mat_name in materials:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        g2_ref = SCAG2Model(size, size, mat.num_channels, variant="V0_G2_Original").byte_accounting(
            "6x6", ref_height=size, ref_width=size, max_trained_mip=0, max_evaluated_mip=0
        )
        g2_ref_bytes = int(g2_ref["total_runtime_bytes_fp16"])
        for seed in seeds:
            for variant in variants:
                base_model = SCAG2Model(size, size, mat.num_channels, variant=variant, boundary_mode="clamp_last", seed=seed)
                try:
                    tr = train_sca_joint(
                        base_model, mat, steps=tp["steps"], samples_per_step=tp["samples_per_step"],
                        lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], lr_mod=tp["lr_mod"],
                        lr_min_ratio=tp["lr_min_ratio"], objective="L0", seed=seed, device=dev,
                    )
                    base_state = copy.deepcopy(base_model.state_dict())
                    pre_grids = base_model.export_grids_np()
                    proto_fp32 = evaluate_protocol_for_model(base_model, mat, cfg, include_sweep=False)
                except Exception as exc:
                    log_failure_csv(fail_csv, "task5_train", {"phase": phase, "material": mat_name, "size": size, "seed": seed, "variant": variant}, exc)
                    continue
                for block in blocks:
                    arch_id = f"{variant}_{block}"
                    key = (phase, mat_name, str(size), str(seed), arch_id)
                    if key in done:
                        continue
                    try:
                        model = SCAG2Model(size, size, mat.num_channels, variant=variant, boundary_mode="clamp_last", seed=seed)
                        model.load_state_dict(copy.deepcopy(base_state), strict=True)
                        acct = model.byte_accounting(block, ref_height=size, ref_width=size, max_trained_mip=model.max_mip, max_evaluated_mip=min(4, model.max_mip))
                        codec = OfficialASTCCodec(block=block, quality=cfg.astc_quality)
                        pipe = run_full_astc_pipeline(
                            model, mat, [codec], cache, coord_mode="none",
                            use_joint_astc=True, alt_rounds=alt_rounds, cont_lod_train=False, seed=seed,
                        )
                        proto_final = evaluate_protocol_for_model(model, mat, cfg, include_sweep=False)
                        fp16_psnr = simulate_fp16_lod0_psnr(model, mat)
                        rec = flatten_pipeline_record(
                            task="task5_block_search", phase=phase, mat=mat, seed=seed,
                            arch_id=arch_id, model=model, acct=acct,
                            train_info=tr, pipe_res=pipe,
                            proto=proto_final, proto_fp32=proto_fp32,
                            extra={
                                "kind": "sca_sca", "variant": variant, "block": block,
                                "fp16_deploy_lod0_psnr": float(fp16_psnr),
                                "fp16_deploy_drop": float(pipe["astc_final"]["lod0_psnr"] - fp16_psnr),
                                "savings_vs_g2_pct": float(100.0 * (1.0 - acct["total_runtime_bytes_fp16"] / max(1, g2_ref_bytes))),
                            },
                        )
                        append_row_csv(out_csv, rec)
                        if export_binaries and not exported:
                            out_dir = exp009_reports_dir() / "astc_binaries" / f"{mat_name}_{variant}_{block}"
                            export_astc_binaries_from_grids(
                                pre_grids, codec=codec, cache=cache, quant_spec=model.quant_spec,
                                out_dir=out_dir,
                                meta={"material": mat_name, "variant": variant, "size": int(size), "seed": int(seed)},
                            )
                            exported = True
                    except Exception as exc:
                        log_failure_csv(fail_csv, "task5_sca", {"phase": phase, "material": mat_name, "size": size, "seed": seed, "arch_id": arch_id}, exc)

            if include_dual:
                state_d = None
                try:
                    base_dual = DualTexMultiscaleFNTCModel(
                        size, size, mat.num_channels, (size, size), (max(1, size // 2), max(1, size // 2)),
                        activation="affine", seed=seed,
                    )
                    tr_d = train_multiscale_joint(
                        base_dual, mat, steps=tp["steps"], samples_per_step=tp["samples_per_step"],
                        lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], lr_mod=tp["lr_mod"],
                        lr_min_ratio=tp["lr_min_ratio"], seed=seed, device=dev,
                    )
                    state_d = copy.deepcopy(base_dual.state_dict())
                    proto_d_fp32 = evaluate_protocol_for_model(base_dual, mat, cfg, include_sweep=False)
                except Exception as exc:
                    log_failure_csv(fail_csv, "task5_dual_train", {"phase": phase, "material": mat_name, "size": size, "seed": seed}, exc)
                    state_d = None
                if state_d is not None:
                    for b0, b1 in dual_pairs:
                        arch_id = f"Dual_{b0}_{b1}"
                        key = (phase, mat_name, str(size), str(seed), arch_id)
                        if key in done:
                            continue
                        try:
                            model_d = DualTexMultiscaleFNTCModel(
                                size, size, mat.num_channels, (size, size), (max(1, size // 2), max(1, size // 2)),
                                activation="affine", seed=seed,
                            )
                            model_d.load_state_dict(copy.deepcopy(state_d), strict=True)
                            c0 = OfficialASTCCodec(block=b0, quality=cfg.astc_quality)
                            c1 = OfficialASTCCodec(block=b1, quality=cfg.astc_quality)
                            acct_d = model_d.byte_accounting(b0, b1, max_trained_mip=model_d.max_mip, max_evaluated_mip=min(4, model_d.max_mip))
                            pipe_d = run_full_astc_pipeline(
                                model_d, mat, [c0, c1], cache, coord_mode="even_odd_rot",
                                use_joint_astc=True, alt_rounds=alt_rounds, cont_lod_train=False, seed=seed,
                            )
                            proto_d = evaluate_protocol_for_model(model_d, mat, cfg, include_sweep=False)
                            fp16_d = simulate_fp16_lod0_psnr(model_d, mat)
                            rec_d = flatten_pipeline_record(
                                task="task5_block_search", phase=phase, mat=mat, seed=seed,
                                arch_id=arch_id, model=model_d, acct=acct_d,
                                train_info=tr_d, pipe_res=pipe_d,
                                proto=proto_d, proto_fp32=proto_d_fp32,
                                extra={
                                    "kind": "dual", "variant": f"Dual_{b0}_{b1}", "block": f"{b0}/{b1}",
                                    "fp16_deploy_lod0_psnr": float(fp16_d),
                                    "fp16_deploy_drop": float(pipe_d["astc_final"]["lod0_psnr"] - fp16_d),
                                    "savings_vs_g2_pct": float(100.0 * (1.0 - acct_d["total_runtime_bytes_fp16"] / max(1, g2_ref_bytes))),
                                },
                            )
                            append_row_csv(out_csv, rec_d)
                        except Exception as exc:
                            log_failure_csv(fail_csv, "task5_dual", {"phase": phase, "material": mat_name, "size": size, "seed": seed, "arch_id": arch_id}, exc)
    return pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
