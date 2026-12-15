"""EXP-009 Task 2 (Architecture Ablation V0..V8) and Task 3 (Training Objectives)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from .codecs.astc_codec import OfficialASTCCodec
from .data.pbr import load_pbr_material
from .exp008_engine import run_full_astc_pipeline
from .exp008_infra import append_row_csv, load_completed_keys, log_failure_csv
from .exp009_infra import (
    EXP009Config,
    SCAG2Model,
    VARIANT_SPECS,
    exp009_reports_dir,
    exp009_root,
    get_astc_cache,
)
from .exp009_engine import train_sca_joint
from .exp009_common import _train_params_for_size, evaluate_protocol_for_model, flatten_pipeline_record


def _model_ckpt_path(cfg: EXP009Config, tag: str, mat_name: str, size: int, variant: str, seed: int, spec_id: str = "") -> Any:
    d = exp009_root(cfg) / "models"
    d.mkdir(parents=True, exist_ok=True)
    mid = f"{variant}" if not spec_id else f"{variant}_{spec_id}"
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in mid)
    return d / f"{tag}_{mat_name}_sz{size}_{safe}_s{seed}.pt"


def run_task2_architecture_ablation(
    cfg: EXP009Config,
    *,
    materials: Sequence[str],
    size: int = 256,
    seeds: Sequence[int] = (0,),
    phase: str = "phase1",
    variants: Optional[Sequence[str]] = None,
    block: str = "6x6",
    use_joint_astc: bool = True,
    alt_rounds: int = 1,
    skip_existing: bool = True,
) -> pd.DataFrame:
    out_csv = exp009_reports_dir() / "task2_architecture_ablation.csv"
    fail_csv = exp009_reports_dir() / "failures.csv"
    done = load_completed_keys(out_csv, ["phase", "material", "size", "seed", "variant"]) if skip_existing else set()
    cache = get_astc_cache(cfg)
    tp = _train_params_for_size(cfg, size)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vars_list = list(variants) if variants else list(VARIANT_SPECS.keys())

    for mat_name in materials:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        for seed in seeds:
            for variant in vars_list:
                key = (phase, mat_name, str(size), str(seed), variant)
                if key in done:
                    continue
                try:
                    model = SCAG2Model(size, size, mat.num_channels, variant=variant, boundary_mode="clamp_last", seed=seed)
                    acct = model.byte_accounting(block, ref_height=size, ref_width=size, max_trained_mip=model.max_mip, max_evaluated_mip=min(4, model.max_mip))
                    tr = train_sca_joint(
                        model, mat,
                        steps=tp["steps"], samples_per_step=tp["samples_per_step"],
                        lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], lr_mod=tp["lr_mod"],
                        lr_min_ratio=tp["lr_min_ratio"], objective="L0", seed=seed, device=dev,
                    )
                    proto_fp32 = evaluate_protocol_for_model(model, mat, cfg)
                    pre_grids_np = model.export_grids_np()
                    codec = OfficialASTCCodec(block=block, quality=cfg.astc_quality)
                    pipe = run_full_astc_pipeline(
                        model, mat, [codec], cache, coord_mode="none",
                        use_joint_astc=use_joint_astc, alt_rounds=alt_rounds if use_joint_astc else 0,
                        cont_lod_train=False, seed=seed,
                    )
                    proto_final = evaluate_protocol_for_model(model, mat, cfg)
                    rec = flatten_pipeline_record(
                        task="task2_architecture_ablation", phase=phase, mat=mat, seed=seed,
                        arch_id=variant, model=model, acct=acct, train_info=tr, pipe_res=pipe,
                        proto=proto_final, proto_fp32=proto_fp32,
                        extra={"variant": variant, "variant_desc": str(VARIANT_SPECS[variant].get("desc", "")), "block": block},
                    )
                    append_row_csv(out_csv, rec)
                    ckpt_path = _model_ckpt_path(cfg, "task2", mat_name, size, variant, seed)
                    torch.save(model.state_dict(), ckpt_path)
                    np.savez(ckpt_path.with_suffix(".preastc.npz"), **{f"g{i}": g for i, g in enumerate(pre_grids_np)})
                except Exception as exc:
                    log_failure_csv(fail_csv, "task2", {"phase": phase, "material": mat_name, "size": size, "seed": seed, "variant": variant}, exc)
    return pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()


def build_task3_specs(kinds: Sequence[str] = ("main", "lambda", "attr")) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    if "main" in kinds:
        specs.extend([
            {"spec_id": "L0", "kind": "main", "objective": "L0", "lambda_delta": 0.0, "attribute_weighting": None, "loss_scheme": "fntc_source"},
            {"spec_id": "L1", "kind": "main", "objective": "L1", "lambda_delta": 0.0, "attribute_weighting": None, "loss_scheme": "fntc_source"},
            {"spec_id": "L2", "kind": "main", "objective": "L2", "lambda_delta": 0.0, "attribute_weighting": None, "loss_scheme": "fntc_source"},
            {"spec_id": "L3_lam0.5", "kind": "main", "objective": "L3", "lambda_delta": 0.5, "attribute_weighting": None, "loss_scheme": "fntc_source"},
        ])
    if "lambda" in kinds:
        for lam in (0.1, 0.25, 0.5, 1.0):
            specs.append({
                "spec_id": f"L3_lam{lam:g}", "kind": "lambda", "objective": "L3", "lambda_delta": float(lam),
                "attribute_weighting": None, "loss_scheme": "fntc_source",
            })
    if "attr" in kinds:
        specs.extend([
            {"spec_id": "attr_normal1.5_rough1.2", "kind": "attr", "objective": "L0", "lambda_delta": 0.0, "attribute_weighting": {"normal": 1.5, "roughness": 1.2}, "loss_scheme": "fntc_source"},
            {"spec_id": "attr_normal2.0", "kind": "attr", "objective": "L0", "lambda_delta": 0.0, "attribute_weighting": {"normal": 2.0}, "loss_scheme": "fntc_source"},
            {"spec_id": "attr_normal4.0", "kind": "attr", "objective": "L0", "lambda_delta": 0.0, "attribute_weighting": {"normal": 4.0}, "loss_scheme": "fntc_source"},
            {"spec_id": "attr_uniform_loss", "kind": "attr", "objective": "L0", "lambda_delta": 0.0, "attribute_weighting": None, "loss_scheme": "uniform_channel"},
        ])
    # De-duplicate by spec_id (prefer main entry)
    seen = set()
    out: List[Dict[str, Any]] = []
    for s in specs:
        if s["spec_id"] in seen:
            continue
        seen.add(s["spec_id"])
        out.append(s)
    return out


def run_task3_training_objectives(
    cfg: EXP009Config,
    *,
    materials: Sequence[str],
    size: int = 256,
    seeds: Sequence[int] = (0,),
    phase: str = "phase1",
    variants: Sequence[str] = ("V4_G2_SCA8",),
    kinds: Sequence[str] = ("main", "lambda", "attr"),
    spec_filter: Optional[Sequence[str]] = None,
    block: str = "6x6",
    use_astc_pipeline: bool = True,
    alt_rounds: int = 1,
    skip_existing: bool = True,
) -> pd.DataFrame:
    out_csv = exp009_reports_dir() / "task3_training_objectives.csv"
    fail_csv = exp009_reports_dir() / "failures.csv"
    done = load_completed_keys(out_csv, ["phase", "material", "size", "seed", "variant", "spec_id"]) if skip_existing else set()
    cache = get_astc_cache(cfg)
    tp = _train_params_for_size(cfg, size)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    specs = build_task3_specs(kinds)
    if spec_filter is not None:
        fs = set(spec_filter)
        specs = [s for s in specs if s["spec_id"] in fs]

    for mat_name in materials:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        for seed in seeds:
            for variant in variants:
                for sp in specs:
                    key = (phase, mat_name, str(size), str(seed), variant, sp["spec_id"])
                    if key in done:
                        continue
                    try:
                        model = SCAG2Model(size, size, mat.num_channels, variant=variant, boundary_mode="clamp_last", seed=seed)
                        acct = model.byte_accounting(block, ref_height=size, ref_width=size, max_trained_mip=model.max_mip, max_evaluated_mip=min(4, model.max_mip))
                        tr = train_sca_joint(
                            model, mat,
                            steps=tp["steps"], samples_per_step=tp["samples_per_step"],
                            lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], lr_mod=tp["lr_mod"],
                            lr_min_ratio=tp["lr_min_ratio"],
                            objective=sp["objective"], lambda_delta=sp["lambda_delta"],
                            attribute_weighting=sp["attribute_weighting"], loss_scheme=sp["loss_scheme"],
                            seed=seed, device=dev,
                        )
                        proto_fp32 = evaluate_protocol_for_model(model, mat, cfg)
                        if use_astc_pipeline:
                            codec = OfficialASTCCodec(block=block, quality=cfg.astc_quality)
                            pipe = run_full_astc_pipeline(
                                model, mat, [codec], cache, coord_mode="none",
                                use_joint_astc=True, alt_rounds=alt_rounds, cont_lod_train=False, seed=seed,
                            )
                            proto_final = evaluate_protocol_for_model(model, mat, cfg)
                        else:
                            pipe = None
                            proto_final = None
                        if pipe is not None:
                            rec = flatten_pipeline_record(
                                task="task3_training_objectives", phase=phase, mat=mat, seed=seed,
                                arch_id=f"{variant}|{sp['spec_id']}", model=model, acct=acct, train_info=tr,
                                pipe_res=pipe, proto=proto_final, proto_fp32=proto_fp32,
                                extra={
                                    "variant": variant, "spec_id": sp["spec_id"], "objective_kind": sp["kind"],
                                    "objective": sp["objective"], "lambda_delta": float(sp["lambda_delta"]),
                                    "attribute_weighting": str(sp["attribute_weighting"]),
                                    "loss_scheme": sp["loss_scheme"], "block": block,
                                },
                            )
                        else:
                            rec = {
                                "task": "task3_training_objectives", "phase": phase, "material": mat_name,
                                "size": int(size), "out_channels": int(mat.num_channels), "seed": int(seed),
                                "arch_id": f"{variant}|{sp['spec_id']}", "variant": variant,
                                "spec_id": sp["spec_id"], "objective_kind": sp["kind"],
                                "objective": sp["objective"], "lambda_delta": float(sp["lambda_delta"]),
                                "attribute_weighting": str(sp["attribute_weighting"]),
                                "loss_scheme": sp["loss_scheme"], "train_s": float(tr["train_s"]),
                                "final_loss": float(tr["final_loss"]),
                            }
                            for k, v in proto_fp32.items():
                                rec[f"fp32_proto_{k}"] = v
                            rec.update(model.export_scale_values())
                        append_row_csv(out_csv, rec)
                        torch.save(model.state_dict(), _model_ckpt_path(cfg, "task3", mat_name, size, variant, seed, sp["spec_id"]))
                    except Exception as exc:
                        log_failure_csv(fail_csv, "task3", {"phase": phase, "material": mat_name, "size": size, "seed": seed, "variant": variant, "spec_id": sp["spec_id"]}, exc)
    return pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
