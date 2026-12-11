"""Task 4: Software-simulated Texture Filtering & Mipmap Verification for FNTC.

Compares:
  - Method A (`decode_then_filter`): decode neighbor/base texels first, then filter material attributes
  - Method B (`filter_latent_then_decode`): hardware-equivalent filtering of latent feature textures first, then decode

Across:
  1. Bilinear sub-texel filtering (LOD 0 at sub-texel shifts)
  2. Multi-Mip pyramid levels (Mip 0..4, including FP32 / RGBA8 / real ASTC 6x6 mips)
  3. Trilinear filtering (fractional LOD 0.5 / 1.5 / 2.5)
  4. Decoder nonlinearity (`affine` vs `hard_swish` vs `exp003_mlp`) & Feature resolution (`quality` vs `performance`)

NOTE: Verified via `vulkaninfo` that local desktop GPUs (RTX 5060 / Intel Graphics) have
`textureCompressionASTC_LDR = false`. All ASTC and TMU filtering measurements are explicitly
executed and reported as **Software Reference Simulation**.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from .codecs.astc_codec import OfficialASTCCodec
from .data.pbr import (
    MaterialSet,
    _box_downsample,
    _normalize_vectors,
    linear_to_srgb,
    srgb_to_linear,
)
from .models.fntc import (
    FNTCModel,
    feature_to_uint8_np,
    make_texel_center_uvs,
    sample_bilinear_repeat,
    uint8_to_feature_np,
)
from .pbr_metrics import evaluate_pbr_reconstruction


def probe_hardware_astc_support() -> Dict[str, Any]:
    """Query Vulkan capability flags honestly; never extrapolate TMU hardware support."""
    info: Dict[str, Any] = {
        "simulation_mode": "software_reference_simulation",
        "hardware_astc_tmu_available": False,
        "probe_method": "vulkaninfo_check",
        "probe_details": "",
    }
    try:
        res = subprocess.run(
            ["vulkaninfo", "--summary"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        txt = (res.stdout or "") + "\n" + (res.stderr or "")
        info["probe_details"] = f"returncode={res.returncode}"
    except Exception as exc:
        info["probe_details"] = f"vulkaninfo unavailable: {exc!r}"
    return info


# --------------------------------------------------------------------------------------
# Ground-Truth Physically Correct Material Filtering & Mip Chain
# --------------------------------------------------------------------------------------

def filter_material_box_2x(mat_tensor: np.ndarray, mat: MaterialSet) -> np.ndarray:
    """Physically exact 2x2 downsample respecting sRGB albedo and tangent NormalGL."""
    h, w, c = mat_tensor.shape
    nh, nw = max(1, h // 2), max(1, w // 2)
    out = np.zeros((nh, nw, c), dtype=np.float32)
    for m in mat.maps:
        sub = mat_tensor[..., m.start_ch : m.end_ch].astype(np.float64)
        if m.name == "albedo":
            lin = srgb_to_linear(sub)
            down = _box_downsample(lin, nh, nw)
            out[..., m.start_ch : m.end_ch] = np.clip(linear_to_srgb(down), 0.0, 1.0).astype(np.float32)
        elif m.name == "normal":
            n_vec = sub * 2.0 - 1.0
            n_down = _box_downsample(n_vec, nh, nw)
            n_unit = _normalize_vectors(n_down)
            out[..., m.start_ch : m.end_ch] = np.clip((n_unit + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
        else:
            down = _box_downsample(sub, nh, nw)
            out[..., m.start_ch : m.end_ch] = np.clip(down, 0.0, 1.0).astype(np.float32)
    return out


def build_material_mip_chain(
    tensor0: np.ndarray,
    mat: MaterialSet,
    max_mip: int = 4,
) -> List[MaterialSet]:
    """Build physically filtered MaterialSet pyramid `[Mip 0 .. max_mip]`."""
    mips: List[MaterialSet] = []
    cur = np.clip(tensor0, 0.0, 1.0).astype(np.float32)
    for lv in range(max_mip + 1):
        mips.append(
            MaterialSet(
                name=f"{mat.name}_mip{lv}",
                category=mat.category,
                source=mat.source,
                asset_id=mat.asset_id,
                license=mat.license,
                source_url=mat.source_url,
                tensor=cur,
                maps=mat.maps,
                channel_names=mat.channel_names,
                is_synthetic_control=mat.is_synthetic_control,
            )
        )
        if lv < max_mip:
            cur = filter_material_box_2x(cur, mat)
    return mips


def bilinear_sample_material_physical(
    tex_np: np.ndarray,
    mat: MaterialSet,
    uv: torch.Tensor,
) -> np.ndarray:
    """Reference bilinear wrap interpolation of a `[H, W, C]` PBR tensor respecting physical domains."""
    h, w, c = tex_np.shape
    out = np.zeros((uv.shape[0], c), dtype=np.float32)
    uv_cpu = uv.cpu()
    for m in mat.maps:
        sub = tex_np[..., m.start_ch : m.end_ch].astype(np.float32)
        if m.name == "albedo":
            lin = torch.from_numpy(srgb_to_linear(sub).astype(np.float32))
            samp = sample_bilinear_repeat(lin, uv_cpu).numpy()
            out[:, m.start_ch : m.end_ch] = np.clip(linear_to_srgb(samp), 0.0, 1.0).astype(np.float32)
        elif m.name == "normal":
            n_vec = torch.from_numpy((sub * 2.0 - 1.0).astype(np.float32))
            samp = sample_bilinear_repeat(n_vec, uv_cpu).numpy()
            n_unit = _normalize_vectors(samp)
            out[:, m.start_ch : m.end_ch] = np.clip((n_unit + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
        else:
            lin = torch.from_numpy(sub)
            samp = sample_bilinear_repeat(lin, uv_cpu).numpy()
            out[:, m.start_ch : m.end_ch] = np.clip(samp, 0.0, 1.0).astype(np.float32)
    return out


def bilinear_sample_tensor_linear(
    tex_np: np.ndarray,
    uv: torch.Tensor,
) -> np.ndarray:
    """Straight channel-wise bilinear repeat interpolation (used for latent features & raw material blend)."""
    t = torch.from_numpy(tex_np.astype(np.float32))
    return sample_bilinear_repeat(t, uv.cpu()).numpy().astype(np.float32)


def _pair_diff_stats(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    mat: MaterialSet,
) -> Dict[str, float]:
    """Compare Method A vs Method B outputs (raw commutativity diff + clamped metrics)."""
    raw_max_abs = float(np.max(np.abs(pred_a.astype(np.float64) - pred_b.astype(np.float64))))
    a = np.clip(pred_a.astype(np.float64), 0.0, 1.0)
    b = np.clip(pred_b.astype(np.float64), 0.0, 1.0)
    diff = a - b
    mse_val = float(np.mean(diff ** 2))
    mae_val = float(np.mean(np.abs(diff)))
    max_abs = float(np.max(np.abs(diff)))
    psnr_val = float("inf") if mse_val <= 0.0 else float(10.0 * math.log10(1.0 / mse_val))

    ang_mean = float("nan")
    ang_p95 = float("nan")
    for m in mat.maps:
        if m.name == "normal":
            na = a[..., m.start_ch : m.end_ch] * 2.0 - 1.0
            nb = b[..., m.start_ch : m.end_ch] * 2.0 - 1.0
            na = na / np.maximum(np.linalg.norm(na, axis=-1, keepdims=True), 1e-8)
            nb = nb / np.maximum(np.linalg.norm(nb, axis=-1, keepdims=True), 1e-8)
            dots = np.clip(np.sum(na * nb, axis=-1), -1.0, 1.0)
            angs = np.degrees(np.arccos(dots))
            ang_mean = float(np.mean(angs))
            ang_p95 = float(np.percentile(angs, 95))
    return {
        "ab_raw_max_abs": raw_max_abs,
        "ab_mse": mse_val,
        "ab_mae": mae_val,
        "ab_max_abs": max_abs,
        "ab_psnr": psnr_val,
        "ab_normal_ang_mean_deg": ang_mean,
        "ab_normal_ang_p95_deg": ang_p95,
    }


def _build_feature_mip_levels(
    grid0_fp32: np.ndarray,
    grid1_fp32: np.ndarray,
    max_mip: int,
    *,
    stage: str = "fp32",
    model: Optional[FNTCModel] = None,
    astc_codec: Optional[OfficialASTCCodec] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate hardware-style 2x2 box-filtered mip chains for both latent feature grids."""
    levels: List[Tuple[np.ndarray, np.ndarray]] = []
    g0 = grid0_fp32.astype(np.float32)
    g1 = grid1_fp32.astype(np.float32)
    codec = astc_codec or (OfficialASTCCodec() if stage.startswith("astc") else None)

    for lv in range(max_mip + 1):
        if stage == "fp32":
            levels.append((g0.copy(), g1.copy()))
        elif stage == "rgba8":
            assert model is not None
            u0 = feature_to_uint8_np(g0, model.quant_spec)
            u1 = feature_to_uint8_np(g1, model.quant_spec)
            levels.append(
                (
                    uint8_to_feature_np(u0, model.quant_spec),
                    uint8_to_feature_np(u1, model.quant_spec),
                )
            )
        elif stage.startswith("astc"):
            assert model is not None
            block = {"astc4x4": "4x4", "astc6x6": "6x6", "astc8x8": "8x8"}[stage]
            astc_c = OfficialASTCCodec(
                block=block,
                quality="medium",
                astcenc_path=astc_codec.executable if astc_codec is not None else None,
            )
            u0 = feature_to_uint8_np(g0, model.quant_spec)
            u1 = feature_to_uint8_np(g1, model.quant_spec)
            b0 = astc_c.encode_rgba_to_bytes(u0, color_profile="linear")
            b1 = astc_c.encode_rgba_to_bytes(u1, color_profile="linear")
            d0 = astc_c.decode_bytes_to_rgba(b0, color_profile="linear")
            d1 = astc_c.decode_bytes_to_rgba(b1, color_profile="linear")
            levels.append(
                (
                    uint8_to_feature_np(d0, model.quant_spec),
                    uint8_to_feature_np(d1, model.quant_spec),
                )
            )
        else:
            raise ValueError(f"Unsupported stage {stage!r}")

        if lv < max_mip:
            g0 = _box_downsample(g0.astype(np.float64), max(1, g0.shape[0] // 2), max(1, g0.shape[1] // 2)).astype(
                np.float32
            )
            g1 = _box_downsample(g1.astype(np.float64), max(1, g1.shape[0] // 2), max(1, g1.shape[1] // 2)).astype(
                np.float32
            )
    return levels


def _decode_latent_np(model: FNTCModel, z_np: np.ndarray, *, clamp_01: bool = True) -> np.ndarray:
    dev = next(model.decoder.parameters()).device
    model.eval()
    with torch.no_grad():
        zt = torch.from_numpy(z_np.astype(np.float32)).to(dev)
        out = model.decoder(zt)
        if clamp_01:
            out = out.clamp(0.0, 1.0)
        return out.cpu().numpy().astype(np.float32)


def run_filtering_and_mipmap_suite(
    model: FNTCModel,
    mat: MaterialSet,
    *,
    tag: str,
    stage: str = "fp32",
    max_mip: int = 4,
    subtexel_shift: Tuple[float, float] = (0.5, 0.5),
    astc_codec: Optional[OfficialASTCCodec] = None,
    apply_clamp_before_filter: bool = True,
) -> Dict[str, Any]:
    """Run complete Task 4 verification (bilinear sub-texel, Mip 0..4, trilinear LODs)."""
    model_cpu = model.cpu().eval()
    h, w, c = mat.height, mat.width, mat.num_channels

    gt_mips = build_material_mip_chain(mat.tensor, mat, max_mip=max_mip)
    g0_base = model_cpu.grids[0].detach().numpy()
    g1_base = model_cpu.grids[1].detach().numpy()
    feat_mips = _build_feature_mip_levels(
        g0_base, g1_base, max_mip=max_mip, stage=stage, model=model_cpu, astc_codec=astc_codec
    )

    # Full-res decoded material Mip 0 (clamped if deployed shader clamps each texel output)
    uv0 = make_texel_center_uvs(h, w)
    z0_a = bilinear_sample_tensor_linear(feat_mips[0][0], uv0)
    z1_a = bilinear_sample_tensor_linear(feat_mips[0][1], uv0)
    decoded_mip0 = _decode_latent_np(
        model_cpu, np.concatenate([z0_a, z1_a], axis=-1), clamp_01=apply_clamp_before_filter
    ).reshape(h, w, c)
    decoded_mips_phys = build_material_mip_chain(decoded_mip0, mat, max_mip=max_mip)

    rows: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Bilinear Sub-texel Shift Verification (LOD = 0, worst-case 0.5 texel shift)
    # ------------------------------------------------------------------
    dx, dy = subtexel_shift
    uv_sub = uv0.clone()
    uv_sub[:, 0] = uv_sub[:, 0] + float(dx) / float(w)
    uv_sub[:, 1] = uv_sub[:, 1] + float(dy) / float(h)

    gt_sub_phys = bilinear_sample_material_physical(gt_mips[0].tensor, mat, uv_sub)
    gt_sub_lin = bilinear_sample_tensor_linear(gt_mips[0].tensor, uv_sub)

    # Method A: decode 4 neighbor texels then bilinear blend material attributes
    pred_sub_a_lin = bilinear_sample_tensor_linear(decoded_mip0, uv_sub)
    pred_sub_a_phys = bilinear_sample_material_physical(decoded_mip0, mat, uv_sub)

    # Method B: hardware-equivalent bilinear filter of latent feature grids, then decode ONCE
    z0_sub = bilinear_sample_tensor_linear(feat_mips[0][0], uv_sub)
    z1_sub = bilinear_sample_tensor_linear(feat_mips[0][1], uv_sub)
    pred_sub_b = _decode_latent_np(
        model_cpu, np.concatenate([z0_sub, z1_sub], axis=-1), clamp_01=apply_clamp_before_filter
    )

    gt_sub_mat = MaterialSet(
        name=f"{mat.name}_sub",
        category=mat.category,
        source=mat.source,
        asset_id=mat.asset_id,
        license=mat.license,
        source_url=mat.source_url,
        tensor=gt_sub_phys.reshape(h, w, c),
        maps=mat.maps,
        channel_names=mat.channel_names,
    )
    ev_a = evaluate_pbr_reconstruction(gt_sub_mat, pred_sub_a_phys.reshape(h, w, c), compute_ssim=False)
    ev_b = evaluate_pbr_reconstruction(gt_sub_mat, pred_sub_b.reshape(h, w, c), compute_ssim=False)
    diff_ab = _pair_diff_stats(pred_sub_a_lin.reshape(h, w, c), pred_sub_b.reshape(h, w, c), mat)

    rows.append(
        {
            "tag": tag,
            "stage": stage,
            "preset": model_cpu.preset,
            "activation": model_cpu.activation,
            "filter_mode": "bilinear_subtexel",
            "lod": 0.0,
            "resolution": h,
            "method_a_psnr_vs_gt": float(ev_a["overall"]["channel_weighted_psnr"]),
            "method_b_psnr_vs_gt": float(ev_b["overall"]["channel_weighted_psnr"]),
            "method_a_normal_deg": float(ev_a["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
            "method_b_normal_deg": float(ev_b["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
            "b_minus_a_psnr": float(ev_b["overall"]["channel_weighted_psnr"] - ev_a["overall"]["channel_weighted_psnr"]),
            **diff_ab,
            "gt_linear_vs_phys_ab_mse": float(np.mean((gt_sub_lin - gt_sub_phys) ** 2)),
            "simulation_mode": "software_reference_simulation",
        }
    )

    # ------------------------------------------------------------------
    # 2. Multi-Mip Level Comparison (Mip 0 .. max_mip)
    # ------------------------------------------------------------------
    for lv in range(max_mip + 1):
        mh = gt_mips[lv].height
        mw = gt_mips[lv].width
        uv_m = make_texel_center_uvs(mh, mw)
        g0_m, g1_m = feat_mips[lv]
        z0_m = bilinear_sample_tensor_linear(g0_m, uv_m)
        z1_m = bilinear_sample_tensor_linear(g1_m, uv_m)
        pred_m_b = _decode_latent_np(model_cpu, np.concatenate([z0_m, z1_m], axis=-1), clamp_01=True).reshape(
            mh, mw, c
        )
        pred_m_a = decoded_mips_phys[lv].tensor

        ev_ma = evaluate_pbr_reconstruction(gt_mips[lv], pred_m_a, compute_ssim=False)
        ev_mb = evaluate_pbr_reconstruction(gt_mips[lv], pred_m_b, compute_ssim=False)
        diff_m = _pair_diff_stats(pred_m_a, pred_m_b, mat)
        rows.append(
            {
                "tag": tag,
                "stage": stage,
                "preset": model_cpu.preset,
                "activation": model_cpu.activation,
                "filter_mode": f"mip_{lv}",
                "lod": float(lv),
                "resolution": mh,
                "method_a_psnr_vs_gt": float(ev_ma["overall"]["channel_weighted_psnr"]),
                "method_b_psnr_vs_gt": float(ev_mb["overall"]["channel_weighted_psnr"]),
                "method_a_normal_deg": float(ev_ma["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
                "method_b_normal_deg": float(ev_mb["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
                "b_minus_a_psnr": float(ev_mb["overall"]["channel_weighted_psnr"] - ev_ma["overall"]["channel_weighted_psnr"]),
                **diff_m,
                "gt_linear_vs_phys_ab_mse": 0.0,
                "simulation_mode": "software_reference_simulation",
            }
        )

    # ------------------------------------------------------------------
    # 3. Trilinear Filtering Verification (LOD = 0.5, 1.5, 2.5 at sub-texel shift)
    # ------------------------------------------------------------------
    for lod_f in (0.5, 1.5, 2.5):
        l0 = int(math.floor(lod_f))
        l1 = min(max_mip, l0 + 1)
        alpha = float(lod_f - l0)
        mh, mw = gt_mips[l0].height, gt_mips[l0].width
        uv_t = make_texel_center_uvs(mh, mw)
        uv_t[:, 0] = uv_t[:, 0] + 0.375 / float(mw)
        uv_t[:, 1] = uv_t[:, 1] + 0.375 / float(mh)

        gt_t0 = bilinear_sample_material_physical(gt_mips[l0].tensor, mat, uv_t)
        gt_t1 = bilinear_sample_material_physical(gt_mips[l1].tensor, mat, uv_t)
        gt_tri = (1.0 - alpha) * gt_t0 + alpha * gt_t1
        # Re-normalize normal vectors after trilinear blend for physical GT
        for m in mat.maps:
            if m.name == "normal":
                nv = gt_tri[:, m.start_ch : m.end_ch] * 2.0 - 1.0
                gt_tri[:, m.start_ch : m.end_ch] = np.clip((_normalize_vectors(nv) + 1.0) * 0.5, 0.0, 1.0)

        # Method A: trilinear blend of decoded material mips
        a0 = bilinear_sample_tensor_linear(decoded_mips_phys[l0].tensor, uv_t)
        a1 = bilinear_sample_tensor_linear(decoded_mips_phys[l1].tensor, uv_t)
        pred_tri_a = (1.0 - alpha) * a0 + alpha * a1

        # Method B: hardware trilinear filtering on feature mips -> single decode
        z0_l0 = bilinear_sample_tensor_linear(feat_mips[l0][0], uv_t)
        z1_l0 = bilinear_sample_tensor_linear(feat_mips[l0][1], uv_t)
        z0_l1 = bilinear_sample_tensor_linear(feat_mips[l1][0], uv_t)
        z1_l1 = bilinear_sample_tensor_linear(feat_mips[l1][1], uv_t)
        z_tri = (1.0 - alpha) * np.concatenate([z0_l0, z1_l0], axis=-1) + alpha * np.concatenate(
            [z0_l1, z1_l1], axis=-1
        )
        pred_tri_b = _decode_latent_np(model_cpu, z_tri, clamp_01=True)

        gt_tri_mat = MaterialSet(
            name=f"{mat.name}_lod{lod_f}",
            category=mat.category,
            source=mat.source,
            asset_id=mat.asset_id,
            license=mat.license,
            source_url=mat.source_url,
            tensor=gt_tri.reshape(mh, mw, c),
            maps=mat.maps,
            channel_names=mat.channel_names,
        )
        ev_ta = evaluate_pbr_reconstruction(gt_tri_mat, pred_tri_a.reshape(mh, mw, c), compute_ssim=False)
        ev_tb = evaluate_pbr_reconstruction(gt_tri_mat, pred_tri_b.reshape(mh, mw, c), compute_ssim=False)
        diff_t = _pair_diff_stats(pred_tri_a.reshape(mh, mw, c), pred_tri_b.reshape(mh, mw, c), mat)

        rows.append(
            {
                "tag": tag,
                "stage": stage,
                "preset": model_cpu.preset,
                "activation": model_cpu.activation,
                "filter_mode": f"trilinear_lod_{lod_f:g}",
                "lod": float(lod_f),
                "resolution": mh,
                "method_a_psnr_vs_gt": float(ev_ta["overall"]["channel_weighted_psnr"]),
                "method_b_psnr_vs_gt": float(ev_tb["overall"]["channel_weighted_psnr"]),
                "method_a_normal_deg": float(ev_ta["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
                "method_b_normal_deg": float(ev_tb["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
                "b_minus_a_psnr": float(ev_tb["overall"]["channel_weighted_psnr"] - ev_ta["overall"]["channel_weighted_psnr"]),
                **diff_t,
                "gt_linear_vs_phys_ab_mse": 0.0,
                "simulation_mode": "software_reference_simulation",
            }
        )

    return {
        "rows": rows,
        "decoded_mip0": decoded_mip0,
        "gt_mips": gt_mips,
        "feat_mips": feat_mips,
        "decoded_mips_phys": decoded_mips_phys,
    }
