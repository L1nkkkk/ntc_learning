"""EXP-009 Task 0 (Baseline Audit & Evaluation Protocol)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .data.pbr import MapSpec, MaterialSet, load_pbr_material
from .exp008_infra import (
    SharedMipFNTCModel,
    append_row_csv,
    build_physical_gt_mip_chain_phys,
    load_completed_keys,
)
from .exp009_infra import (
    EXP009Config,
    SCAG2Model,
    exp009_reports_dir,
    make_random_uv,
    protocol_uv_seed,
)
from .exp009_eval import (
    compute_e_delta_from_preds,
    compute_error_decomposition,
    evaluate_protocol,
    get_property_slices,
    predict_lod,
    sample_gt_lod,
)
from .exp009_common import BASELINE_SPECS, load_exp008_baseline


VARIANT_NAMES = [
    "V0_G2_Original", "V1_G2_Bias", "V2_G2_Scalar", "V3_G2_SCA4",
    "V4_G2_SCA8", "V5_G2_SCA8_Bias", "V6_G2_PerGroup8", "V7_G2_Full", "V8_G2_SharedGain",
]


def _make_tiny_material(size: int = 32, seed: int = 0) -> MaterialSet:
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0, 1, size, endpoint=False), np.linspace(0, 1, size, endpoint=False), indexing="ij")
    alb = np.stack([
        0.5 + 0.4 * np.sin(2 * np.pi * xx * 2.0),
        0.5 + 0.4 * np.cos(2 * np.pi * yy * 3.0),
        0.3 + 0.3 * np.sin(2 * np.pi * (xx + yy)),
    ], axis=-1)
    nx = 0.35 * np.sin(2 * np.pi * xx * 4.0)
    ny = 0.35 * np.cos(2 * np.pi * yy * 4.0)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.05, 1.0))
    nrm = 0.5 * (np.stack([nx, ny, nz], axis=-1) + 1.0)
    rough = 0.2 + 0.6 * ((xx * 2 + yy) % 1.0)[..., None]
    ao = 0.7 + 0.25 * np.cos(2 * np.pi * xx)[..., None]
    height = rng.uniform(0.1, 0.9, size=(size, size, 1))
    tensor = np.clip(np.concatenate([alb, nrm, rough, ao, height], axis=-1), 0.0, 1.0).astype(np.float32)
    maps = [
        MapSpec(name="albedo", semantic="albedo", start_ch=0, num_ch=3, color_space="sRGB"),
        MapSpec(name="normal", semantic="normal_gl", start_ch=3, num_ch=3, color_space="Linear"),
        MapSpec(name="roughness", semantic="roughness", start_ch=6, num_ch=1, color_space="Linear"),
        MapSpec(name="ao", semantic="ao", start_ch=7, num_ch=1, color_space="Linear"),
        MapSpec(name="height", semantic="height", start_ch=8, num_ch=1, color_space="Linear"),
    ]
    return MaterialSet(
        name="synthetic_mat", category="synthetic", source="unit_test", asset_id="synth_0",
        license="MIT", source_url="local", tensor=tensor, maps=maps,
        channel_names=["albedo_r", "albedo_g", "albedo_b", "normal_x", "normal_y", "normal_z", "roughness", "ao", "height"],
    )


def run_task0_eval_protocol(
    cfg: EXP009Config,
    *,
    materials: Optional[Sequence[str]] = None,
    size: int = 512,
    seed: int = 0,
    skip_existing: bool = True,
) -> pd.DataFrame:
    """Task 0: audit EXP-008 baselines and evaluate them under the new random-UV protocol."""
    rpt = exp009_reports_dir()
    out_csv = rpt / "task0_eval_protocol.csv"
    audit_csv = rpt / "task0_baseline_audit.csv"
    checks_csv = rpt / "task0_protocol_checks.csv"
    mats = list(materials) if materials else list(cfg.all_materials)
    done = load_completed_keys(out_csv, ["arch_id", "material", "size", "seed"]) if skip_existing else set()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    check_rows: List[Dict[str, Any]] = []
    tiny = _make_tiny_material(32, 0)
    gt_tiny = build_physical_gt_mip_chain_phys(tiny, device=dev)
    uv_seed = protocol_uv_seed(tiny.name, int(cfg.eval_protocol.get("random_uv_seed", 20260915)), "check")
    uv = make_random_uv(2048, uv_seed, dev)
    v0 = SCAG2Model(32, 32, tiny.num_channels, variant="V0_G2_Original", seed=3).to(dev).eval()
    p0 = predict_lod(v0, uv, 0.0, tiny)
    p1 = predict_lod(v0, uv, 1.0, tiny)
    g0 = sample_gt_lod(gt_tiny, uv, 0.0, tiny)
    g1 = sample_gt_lod(gt_tiny, uv, 1.0, tiny)
    ed = compute_e_delta_from_preds(p0, p1, g0, g1, get_property_slices(tiny))
    check_rows.append({"check": "G2_original_E_delta_group0_all", "value": float(ed["edelta_all"]), "expected": "approx 1.0", "pass": bool(abs(ed["edelta_all"] - 1.0) < 1e-5)})
    dec = compute_error_decomposition(p0, p1, g0, g1)
    check_rows.append({"check": "error_decomposition_identity_residual", "value": float(dec["identity_residual"]), "expected": "<1e-5", "pass": bool(dec["identity_residual"] < 1e-5)})
    max_equiv = 0.0
    for var in VARIANT_NAMES:
        m = SCAG2Model(32, 32, 9, variant=var, seed=7).to(dev)
        if m.sca_raw is not None:
            with torch.no_grad():
                m.sca_raw.copy_(torch.randn_like(m.sca_raw) * 0.1)
        m.eval()
        uv2 = make_random_uv(256, 99, dev)
        with torch.no_grad():
            for lf in (0.25, 0.5, 0.75, 1.25, 1.5, 1.75):
                l0 = int(math.floor(lf))
                t = lf - l0
                a = m.decode_integer_lod_raw(uv2, l0)
                b = m.decode_integer_lod_raw(uv2, l0 + 1)
                c = m.decode_continuous_lod_raw(uv2, lf)
                max_equiv = max(max_equiv, float((c - ((1 - t) * a + t * b)).abs().max().item()))
    check_rows.append({"check": "continuous_endpoint_algebra_max_abs_err", "value": float(max_equiv), "expected": "<1e-5", "pass": bool(max_equiv < 1e-5)})
    v4 = SCAG2Model(32, 32, 9, variant="V4_G2_SCA8", boundary_mode="clamp_last", seed=11)
    with torch.no_grad():
        v4.sca_raw.zero_()
    g2 = SharedMipFNTCModel(32, 32, 9, mode="G2_grouped", boundary_mode="clamp_last", seed=11)
    g2.load_state_dict({k: v for k, v in v4.state_dict().items() if k in g2.state_dict()}, strict=True)
    v4 = v4.to(dev).eval()
    g2 = g2.to(dev).eval()
    uv2 = make_random_uv(256, 101, dev)
    with torch.no_grad():
        deg_err = 0.0
        for lf in (0.0, 0.5, 1.0, 1.5, 2.0):
            deg_err = max(deg_err, float((v4.decode_continuous_lod_raw(uv2, lf) - g2.decode_continuous_lod_raw(uv2, lf)).abs().max().item()))
    check_rows.append({"check": "SCA8_scale1_degrades_to_G2_max_abs_err", "value": float(deg_err), "expected": "<1e-6", "pass": bool(deg_err < 1e-6)})
    for var, want_params, want_bytes in (("V4_G2_SCA8", 89, 178), ("V5_G2_SCA8_Bias", 170, 340)):
        m = SCAG2Model(512, 512, 9, variant=var)
        acct = m.byte_accounting("6x6", ref_height=512, ref_width=512)
        check_rows.append({"check": f"{var}_decoder_params", "value": float(acct["decoder_params"]), "expected": str(want_params), "pass": bool(acct["decoder_params"] == want_params)})
        check_rows.append({"check": f"{var}_decoder_bytes_fp16", "value": float(acct["decoder_bytes_fp16"]), "expected": str(want_bytes), "pass": bool(acct["decoder_bytes_fp16"] == want_bytes)})
        check_rows.append({"check": f"{var}_total_bytes_512_6x6", "value": float(acct["total_runtime_bytes_fp16"]), "expected": str(158432 + want_bytes), "pass": bool(acct["total_runtime_bytes_fp16"] == 158432 + want_bytes)})
    checks_df = pd.DataFrame(check_rows)
    checks_df.to_csv(checks_csv, index=False)

    old_df = None
    old_path = exp009_reports_dir().parent / "exp008" / "final_validation.csv"
    if old_path.exists():
        try:
            old_df = pd.read_csv(old_path)
        except Exception:
            old_df = None
    old_lookup: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
    if old_df is not None and not old_df.empty:
        for _, r in old_df.iterrows():
            if str(r.get("phase", "")) == "phase3":
                old_lookup[(str(r["arch_id"]), str(r["material"]), int(r["size"]), int(r["seed"]))] = r.to_dict()

    for mat_name in mats:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        for arch_id in BASELINE_SPECS.keys():
            key = (arch_id, mat_name, str(size), str(seed))
            if key in done:
                continue
            try:
                model = load_exp008_baseline(arch_id, mat, size=size, seed=seed, device=str(dev))
                if model is None:
                    continue
                summary = evaluate_protocol(model, mat, build_physical_gt_mip_chain_phys(mat, device=dev), cfg)[0]
                rec: Dict[str, Any] = {"task": "task0_eval_protocol", "arch_id": arch_id, "material": mat_name, "size": int(size), "seed": int(seed)}
                rec.update(summary)
                old = old_lookup.get((arch_id, mat_name, int(size), int(seed)))
                if old is not None:
                    for ok in (
                        "astc_final_lod0_psnr", "astc_final_mean_int_psnr", "astc_final_mean_cont_psnr",
                        "astc_final_normal_ang_mean", "render_mean_psnr", "total_runtime_bytes_fp16",
                        "bpp_full_mip_runtime", "savings_vs_b0_pct",
                    ):
                        rec[f"old_exp008_{ok}"] = old.get(ok, np.nan)
                append_row_csv(out_csv, rec)
            except Exception as exc:
                print("task0 eval failed", arch_id, mat_name, exc)

    df = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    audit_rows: List[Dict[str, Any]] = []
    v4 = SCAG2Model(512, 512, 9, variant="V4_G2_SCA8")
    a4 = v4.byte_accounting("6x6", ref_height=512, ref_width=512)
    audit_rows.append({"audit_category": "0.1_byte_accounting", "item": "V4_G2_SCA8_512_9ch_6x6", "value": a4["total_runtime_bytes_fp16"], "bpp": a4["bpp_full_mip_runtime"], "savings_vs_b0_pct": a4["savings_vs_b0_pct"], "notes": "W(72)+b(9)+scale(8)=89 params = 178B FP16; full mip chain 158432B", "status": "PASS" if a4["total_runtime_bytes_fp16"] == 158610 else "CHECK"})
    v5 = SCAG2Model(512, 512, 9, variant="V5_G2_SCA8_Bias")
    a5 = v5.byte_accounting("6x6", ref_height=512, ref_width=512)
    audit_rows.append({"audit_category": "0.1_byte_accounting", "item": "V5_G2_SCA8_Bias_512_9ch_6x6", "value": a5["total_runtime_bytes_fp16"], "bpp": a5["bpp_full_mip_runtime"], "savings_vs_b0_pct": a5["savings_vs_b0_pct"], "notes": "W(72)+b_per_lod(90)+scale(8)=170 params = 340B FP16", "status": "PASS" if a5["total_runtime_bytes_fp16"] == 158772 else "CHECK"})
    for _, cr in checks_df.iterrows():
        audit_rows.append({"audit_category": "0.2_eval_protocol_checks", "item": str(cr["check"]), "value": float(cr["value"]), "bpp": float("nan"), "savings_vs_b0_pct": float("nan"), "notes": f"expected {cr['expected']}", "status": "PASS" if bool(cr["pass"]) else "FAIL"})
    if not df.empty:
        for arch_id, grp in df.groupby("arch_id"):
            old_mean = float(grp["old_exp008_astc_final_lod0_psnr"].mean()) if "old_exp008_astc_final_lod0_psnr" in grp.columns else float("nan")
            audit_rows.append({"audit_category": "0.3_baseline_new_protocol", "item": str(arch_id), "value": float(grp["lod0_psnr"].mean()), "bpp": float(grp["mean_int_psnr"].mean()), "savings_vs_b0_pct": float(grp["mean_cont_psnr"].mean()), "notes": f"n={len(grp)} mean_new_protocol_lod0/mean_int/mean_cont; old_mean_lod0={old_mean:.4f}", "status": "EVALUATED"})
    audit_rows.append({"audit_category": "0.4_baseline_source", "item": "EXP-008 final_models", "value": len(df), "bpp": float("nan"), "savings_vs_b0_pct": float("nan"), "notes": "Baselines loaded from runs/exp008_shared_mip/final_models (seed 0, 512^2); EXP-008 historical CSV preserved.", "status": "OK"})
    pd.DataFrame(audit_rows).to_csv(audit_csv, index=False)
    return df
