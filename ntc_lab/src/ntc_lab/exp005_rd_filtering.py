"""EXP-005 Task 7 (Fair RD, Direct ASTC Pareto Frontier, Byte Accounting) & Task 8 (Mip/Filtering Regression)."""

from __future__ import annotations

import copy
import json
import math
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .codecs.astc_aware import (
    decode_grids_with_decoder,
    export_and_eval_custom_grids,
)
from .codecs.astc_codec import (
    OfficialASTCCodec,
    _encode_decode_astc_map,
    expected_astc_payload_bytes,
    parse_astc_block,
    run_astc_material_baseline,
)
from .data.pbr import MaterialSet, _box_downsample, _normalize_vectors, linear_to_srgb, srgb_to_linear
from .fntc_filtering import (
    _build_feature_mip_levels,
    _decode_latent_np,
    bilinear_sample_material_physical,
    bilinear_sample_tensor_linear,
    build_material_mip_chain,
)
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCDecoder,
    FNTCModel,
    feature_to_uint8_np,
    make_texel_center_uvs,
    uint8_to_feature_np,
)
from .pbr_metrics import evaluate_pbr_reconstruction


# --------------------------------------------------------------------------------------
# 1. Unified Exact Byte Accounting (Payload, Decoder, Metadata, Mip Chain, Zlib-9)
# --------------------------------------------------------------------------------------

def compute_astc_mip_chain_payload_bytes(width: int, height: int, block: str) -> int:
    """Exact GPU byte sum of ASTC 128-bit mip chain from Mip 0 down to 1x1."""
    bx, by = parse_astc_block(block)
    total = 0
    w, h = int(width), int(height)
    while True:
        total += math.ceil(w / bx) * math.ceil(h / by) * 16
        if w == 1 and h == 1:
            break
        w = max(1, w // 2)
        h = max(1, h // 2)
    return int(total)


def compute_zlib9_size(file_paths: Sequence[Path]) -> int:
    """Lossless secondary compression package size (zlib level 9 over concatenated asset files)."""
    blob = b"".join(Path(p).read_bytes() for p in file_paths if Path(p).exists())
    return len(zlib.compress(blob, level=9))


def compute_pareto_frontier(
    rows: Sequence[Dict[str, Any]],
    *,
    x_key: str = "bpp_runtime",
    y_key: str = "channel_weighted_psnr",
) -> List[Dict[str, Any]]:
    """Return non-dominated upper-left Pareto frontier points (lower x, higher y)."""
    pts = sorted(
        [dict(r) for r in rows if math.isfinite(float(r[x_key])) and math.isfinite(float(r[y_key]))],
        key=lambda r: (float(r[x_key]), -float(r[y_key])),
    )
    frontier: List[Dict[str, Any]] = []
    best_y = -float("inf")
    for p in pts:
        yv = float(p[y_key])
        if yv > best_y + 1e-9:
            frontier.append(p)
            best_y = yv
    return frontier


# --------------------------------------------------------------------------------------
# 2. Direct ASTC Complete Pareto Frontier (Square + Rectangular + Mixed Per-Map + Quality)
# --------------------------------------------------------------------------------------

MIXED_DIRECT_PLANS: List[Dict[str, str]] = [
    {"name": "mixed_4_4_8", "albedo": "4x4", "normal": "4x4", "scalars": "8x8"},
    {"name": "mixed_6_4_8", "albedo": "6x6", "normal": "4x4", "scalars": "8x8"},
    {"name": "mixed_6_4_10", "albedo": "6x6", "normal": "4x4", "scalars": "10x10"},
    {"name": "mixed_6_6_10", "albedo": "6x6", "normal": "6x6", "scalars": "10x10"},
    {"name": "mixed_8_6_10", "albedo": "8x8", "normal": "6x6", "scalars": "10x10"},
    {"name": "mixed_8_6_12", "albedo": "8x8", "normal": "6x6", "scalars": "12x12"},
    {"name": "mixed_8_8_12", "albedo": "8x8", "normal": "8x8", "scalars": "12x12"},
]


def run_direct_astc_mixed_baseline(
    mat: MaterialSet,
    *,
    plan: Dict[str, str],
    quality: str = "medium",
    astcenc_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compress PBR maps using per-map heterogeneous ASTC block sizes (packed scalars)."""
    h, w, c = mat.tensor.shape
    n_pix = h * w
    recon = np.zeros_like(mat.tensor, dtype=np.float32)
    raw_payload = 0
    total_file = 0
    mip_payload = 0
    zlib_blobs: List[bytes] = []

    scalar_maps = [m for m in mat.maps if m.name not in ("albedo", "normal")]

    for m in mat.maps:
        if m.name not in ("albedo", "normal"):
            continue
        blk = plan[m.name]
        codec = OfficialASTCCodec(block=blk, quality=quality, astcenc_path=astcenc_path)
        sl = mat.tensor[..., m.start_ch : m.end_ch]
        prof = "srgb" if m.name == "albedo" else "linear"
        rgba = np.full((h, w, 4), 255, dtype=np.uint8)
        rgba[..., : m.num_ch] = np.clip(np.rint(sl * 255.0), 0, 255).astype(np.uint8)
        raw_b = codec.encode_rgba_to_bytes(rgba, color_profile=prof)
        dec_u8 = codec.decode_bytes_to_rgba(raw_b, color_profile=prof)
        dec_f = dec_u8[..., : m.num_ch].astype(np.float32) / 255.0
        if m.name == "normal":
            n = dec_f.astype(np.float64) * 2.0 - 1.0
            n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
            dec_f = np.clip((n + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
        recon[..., m.start_ch : m.end_ch] = dec_f
        raw_payload += len(raw_b) - 16
        total_file += len(raw_b)
        mip_payload += compute_astc_mip_chain_payload_bytes(w, h, blk)
        zlib_blobs.append(raw_b)

    # Packed scalars under `plan["scalars"]`
    s_blk = plan["scalars"]
    s_codec = OfficialASTCCodec(block=s_blk, quality=quality, astcenc_path=astcenc_path)
    idx = 0
    while idx < len(scalar_maps):
        grp = scalar_maps[idx : idx + 4]
        packed = np.concatenate([mat.tensor[..., m.start_ch : m.end_ch] for m in grp], axis=-1)
        rgba = np.full((h, w, 4), 255, dtype=np.uint8)
        rgba[..., : packed.shape[-1]] = np.clip(np.rint(packed * 255.0), 0, 255).astype(np.uint8)
        raw_b = s_codec.encode_rgba_to_bytes(rgba, color_profile="linear")
        dec_u8 = s_codec.decode_bytes_to_rgba(raw_b, color_profile="linear")
        dec_f = dec_u8[..., : packed.shape[-1]].astype(np.float32) / 255.0
        for k, gm in enumerate(grp):
            recon[..., gm.start_ch : gm.end_ch] = dec_f[..., k : k + 1]
        raw_payload += len(raw_b) - 16
        total_file += len(raw_b)
        mip_payload += compute_astc_mip_chain_payload_bytes(w, h, s_blk)
        zlib_blobs.append(raw_b)
        idx += 4

    ev = evaluate_pbr_reconstruction(mat, recon, compute_ssim=True)
    zlib_bytes = len(zlib.compress(b"".join(zlib_blobs), level=9))
    albedo_m = ev["per_map"].get("albedo", {})
    normal_m = ev["per_map"].get("normal", {})
    return {
        "material": mat.name,
        "size": mat.height,
        "codec": f"direct_astc_{plan['name']}",
        "layout": "mixed_packed",
        "block": f"A:{plan['albedo']}/N:{plan['normal']}/S:{plan['scalars']}",
        "quality": quality,
        "feature_payload_bytes": int(raw_payload),
        "decoder_payload_bytes": 0,
        "metadata_bytes": int(total_file - raw_payload),
        "total_runtime_bytes": int(raw_payload),
        "total_package_bytes": int(total_file),
        "mip_chain_payload_bytes": int(mip_payload),
        "total_zlib9_bytes": int(zlib_bytes),
        "bpp_runtime": 8.0 * float(raw_payload) / float(n_pix),
        "bpp_package": 8.0 * float(total_file) / float(n_pix),
        "bpp_mip_chain": 8.0 * float(mip_payload) / float(n_pix),
        "bpp_zlib9": 8.0 * float(zlib_bytes) / float(n_pix),
        "channel_weighted_psnr": float(ev["overall"]["channel_weighted_psnr"]),
        "macro_map_psnr": float(ev["overall"]["macro_map_psnr"]),
        "semantic_weighted_psnr": float(ev["overall"]["semantic_weighted_psnr"]),
        "albedo_psnr": float(albedo_m.get("psnr", float("nan"))),
        "albedo_ssim": float(albedo_m.get("ssim", float("nan"))),
        "normal_psnr": float(normal_m.get("psnr", float("nan"))),
        "normal_ang_mean_deg": float(normal_m.get("ang_mean_deg", float("nan"))),
        "normal_ang_p95_deg": float(normal_m.get("ang_p95_deg", float("nan"))),
    }


def collect_direct_astc_frontier(
    materials: Sequence[MaterialSet],
    *,
    blocks: Sequence[str],
    quality: str = "medium",
    include_thorough_blocks: Sequence[str] = ("6x6", "8x8"),
    astcenc_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Build complete Direct ASTC Packed + Per-Map + Rectangular + Mixed + Thorough baselines."""
    rows: List[Dict[str, Any]] = []
    for mat in materials:
        h, w = mat.height, mat.width
        n_pix = h * w
        n_packed_tex = 2 + math.ceil(max(0, len(mat.maps) - 2) / 4)
        n_permap_tex = len(mat.maps)

        for blk in blocks:
            for layout, n_tex in (("packed", n_packed_tex), ("per_map", n_permap_tex)):
                res = run_astc_material_baseline(
                    mat, block=blk, layout=layout, quality=quality, astcenc_path=astcenc_path
                )
                ev = res["metrics"]
                albedo_m = ev["per_map"].get("albedo", {})
                normal_m = ev["per_map"].get("normal", {})
                mip_b = n_tex * compute_astc_mip_chain_payload_bytes(w, h, blk)
                rows.append({
                    "material": mat.name,
                    "size": h,
                    "codec": res["codec"],
                    "layout": layout,
                    "block": blk,
                    "quality": quality,
                    "feature_payload_bytes": res["raw_bytes"],
                    "decoder_payload_bytes": 0,
                    "metadata_bytes": res["header_bytes"],
                    "total_runtime_bytes": res["raw_bytes"],
                    "total_package_bytes": res["total_bytes"],
                    "mip_chain_payload_bytes": int(mip_b),
                    "total_zlib9_bytes": int(res["total_bytes"]),
                    "bpp_runtime": res["bpp_raw"],
                    "bpp_package": res["bpp_total"],
                    "bpp_mip_chain": 8.0 * float(mip_b) / float(n_pix),
                    "bpp_zlib9": res["bpp_total"],
                    "channel_weighted_psnr": float(ev["overall"]["channel_weighted_psnr"]),
                    "macro_map_psnr": float(ev["overall"]["macro_map_psnr"]),
                    "semantic_weighted_psnr": float(ev["overall"]["semantic_weighted_psnr"]),
                    "albedo_psnr": float(albedo_m.get("psnr", float("nan"))),
                    "albedo_ssim": float(albedo_m.get("ssim", float("nan"))),
                    "normal_psnr": float(normal_m.get("psnr", float("nan"))),
                    "normal_ang_mean_deg": float(normal_m.get("ang_mean_deg", float("nan"))),
                    "normal_ang_p95_deg": float(normal_m.get("ang_p95_deg", float("nan"))),
                })

        for blk_t in include_thorough_blocks:
            res_t = run_astc_material_baseline(
                mat, block=blk_t, layout="packed", quality="thorough", astcenc_path=astcenc_path
            )
            ev = res_t["metrics"]
            albedo_m = ev["per_map"].get("albedo", {})
            normal_m = ev["per_map"].get("normal", {})
            mip_b = n_packed_tex * compute_astc_mip_chain_payload_bytes(w, h, blk_t)
            rows.append({
                "material": mat.name,
                "size": h,
                "codec": f"astc_{blk_t}_packed_thorough",
                "layout": "packed_thorough",
                "block": blk_t,
                "quality": "thorough",
                "feature_payload_bytes": res_t["raw_bytes"],
                "decoder_payload_bytes": 0,
                "metadata_bytes": res_t["header_bytes"],
                "total_runtime_bytes": res_t["raw_bytes"],
                "total_package_bytes": res_t["total_bytes"],
                "mip_chain_payload_bytes": int(mip_b),
                "total_zlib9_bytes": int(res_t["total_bytes"]),
                "bpp_runtime": res_t["bpp_raw"],
                "bpp_package": res_t["bpp_total"],
                "bpp_mip_chain": 8.0 * float(mip_b) / float(n_pix),
                "bpp_zlib9": res_t["bpp_total"],
                "channel_weighted_psnr": float(ev["overall"]["channel_weighted_psnr"]),
                "macro_map_psnr": float(ev["overall"]["macro_map_psnr"]),
                "semantic_weighted_psnr": float(ev["overall"]["semantic_weighted_psnr"]),
                "albedo_psnr": float(albedo_m.get("psnr", float("nan"))),
                "albedo_ssim": float(albedo_m.get("ssim", float("nan"))),
                "normal_psnr": float(normal_m.get("psnr", float("nan"))),
                "normal_ang_mean_deg": float(normal_m.get("ang_mean_deg", float("nan"))),
                "normal_ang_p95_deg": float(normal_m.get("ang_p95_deg", float("nan"))),
            })

        for plan in MIXED_DIRECT_PLANS:
            rows.append(
                run_direct_astc_mixed_baseline(mat, plan=plan, quality=quality, astcenc_path=astcenc_path)
            )

    return rows


# --------------------------------------------------------------------------------------
# 3. Task 8: Mip 1-4 & Filtering Regression + Root-Cause Decomposition
# --------------------------------------------------------------------------------------

def evaluate_model_filtering_regression(
    decoder: FNTCDecoder,
    g0_fp32: np.ndarray,
    g1_fp32: np.ndarray,
    mat: MaterialSet,
    *,
    method_tag: str,
    block: str = "6x6",
    preset: str = "performance",
    cw0: Optional[Sequence[float]] = None,
    cw1: Optional[Sequence[float]] = None,
    astc_quality: str = "medium",
    max_mip: int = 4,
    astc_codec: Optional[OfficialASTCCodec] = None,
) -> List[Dict[str, Any]]:
    """Verify Mip 0..4, subpixel bilinear (+0.5/+0.5 and +0.25/+0.33), and trilinear LODs under real ASTC."""
    dec_cpu = copy.deepcopy(decoder).cpu().eval()
    h, w, c = mat.height, mat.width, mat.num_channels
    qspec = DEFAULT_QUANT_SPEC
    exe = astc_codec.executable if astc_codec is not None else None
    codec_astc = OfficialASTCCodec(block=block, quality=astc_quality, astcenc_path=exe)

    # Build GT physical mip pyramid
    gt_mips = build_material_mip_chain(mat.tensor, mat, max_mip=max_mip)

    # Build hardware-style box-filtered latent mip chains & compress EACH mip level with real ASTC
    from .codecs.astc_aware import encode_rgba_astc_custom
    import tempfile

    feat_mips_astc: List[Tuple[np.ndarray, np.ndarray]] = []
    feat_mips_fp32: List[Tuple[np.ndarray, np.ndarray]] = []
    cur_g0 = g0_fp32.astype(np.float32)
    cur_g1 = g1_fp32.astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        for lv in range(max_mip + 1):
            feat_mips_fp32.append((cur_g0.copy(), cur_g1.copy()))
            u0 = feature_to_uint8_np(cur_g0, qspec)
            u1 = feature_to_uint8_np(cur_g1, qspec)
            p0 = Path(tmp) / f"g0_m{lv}.astc"
            p1 = Path(tmp) / f"g1_m{lv}.astc"
            encode_rgba_astc_custom(u0, p0, block=block, quality=astc_quality, channel_weights=cw0, astcenc_path=exe)
            encode_rgba_astc_custom(u1, p1, block=block, quality=astc_quality, channel_weights=cw1, astcenc_path=exe)
            d0, _ = codec_astc.decode_file_to_rgba(p0, color_profile="linear")
            d1, _ = codec_astc.decode_file_to_rgba(p1, color_profile="linear")
            feat_mips_astc.append(
                (
                    uint8_to_feature_np(d0, qspec, dequant_mode="official"),
                    uint8_to_feature_np(d1, qspec, dequant_mode="official"),
                )
            )
            if lv < max_mip:
                cur_g0 = _box_downsample(cur_g0.astype(np.float64), max(1, cur_g0.shape[0] // 2), max(1, cur_g0.shape[1] // 2)).astype(np.float32)
                cur_g1 = _box_downsample(cur_g1.astype(np.float64), max(1, cur_g1.shape[0] // 2), max(1, cur_g1.shape[1] // 2)).astype(np.float32)

    def _decode_uv(g0_m: np.ndarray, g1_m: np.ndarray, uv: torch.Tensor) -> np.ndarray:
        z0 = bilinear_sample_tensor_linear(g0_m, uv)
        z1 = bilinear_sample_tensor_linear(g1_m, uv)
        z = np.concatenate([z0, z1], axis=-1)
        with torch.no_grad():
            out = dec_cpu(torch.from_numpy(z.astype(np.float32))).clamp(0.0, 1.0).numpy().astype(np.float32)
        return out

    rows: List[Dict[str, Any]] = []
    uv0 = make_texel_center_uvs(h, w)

    # 1. Texel-center Mip 0
    pred_m0 = _decode_uv(feat_mips_astc[0][0], feat_mips_astc[0][1], uv0).reshape(h, w, c)
    ev_m0 = evaluate_pbr_reconstruction(gt_mips[0], pred_m0, compute_ssim=False)
    decoded_mips_phys = build_material_mip_chain(pred_m0, mat, max_mip=max_mip)

    rows.append({
        "material": mat.name,
        "preset": preset,
        "block": block,
        "method": method_tag,
        "mode": "texel_center_mip0",
        "lod": 0.0,
        "method_b_psnr": float(ev_m0["overall"]["channel_weighted_psnr"]),
        "method_a_psnr": float(ev_m0["overall"]["channel_weighted_psnr"]),
        "b_minus_a_psnr": 0.0,
        "method_b_normal_deg": float(ev_m0["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
        "latent_std_ratio_vs_mip0": 1.0,
        "simulation_mode": "software_reference_simulation_no_hw_astc",
    })

    # 2. Subpixel bilinear shifts
    for stag, (dx, dy) in (("subpixel_0.5_0.5", (0.5, 0.5)), ("subpixel_0.25_0.33", (0.25, 0.33))):
        uv_s = uv0.clone()
        uv_s[:, 0] += float(dx) / float(w)
        uv_s[:, 1] += float(dy) / float(h)
        gt_s = bilinear_sample_material_physical(gt_mips[0].tensor, mat, uv_s).reshape(h, w, c)
        pred_a = bilinear_sample_material_physical(pred_m0, mat, uv_s).reshape(h, w, c)
        pred_b = _decode_uv(feat_mips_astc[0][0], feat_mips_astc[0][1], uv_s).reshape(h, w, c)
        gt_s_mat = MaterialSet(
            name=mat.name, category=mat.category, source=mat.source, asset_id=mat.asset_id,
            license=mat.license, source_url=mat.source_url, tensor=gt_s, maps=mat.maps, channel_names=mat.channel_names,
        )
        ev_a = evaluate_pbr_reconstruction(gt_s_mat, pred_a, compute_ssim=False)
        ev_b = evaluate_pbr_reconstruction(gt_s_mat, pred_b, compute_ssim=False)
        rows.append({
            "material": mat.name,
            "preset": preset,
            "block": block,
            "method": method_tag,
            "mode": stag,
            "lod": 0.0,
            "method_b_psnr": float(ev_b["overall"]["channel_weighted_psnr"]),
            "method_a_psnr": float(ev_a["overall"]["channel_weighted_psnr"]),
            "b_minus_a_psnr": float(ev_b["overall"]["channel_weighted_psnr"] - ev_a["overall"]["channel_weighted_psnr"]),
            "method_b_normal_deg": float(ev_b["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
            "latent_std_ratio_vs_mip0": 1.0,
            "simulation_mode": "software_reference_simulation_no_hw_astc",
        })

    # 3. Mip 1..max_mip
    z0_base = np.concatenate([
        bilinear_sample_tensor_linear(feat_mips_astc[0][0], uv0),
        bilinear_sample_tensor_linear(feat_mips_astc[0][1], uv0),
    ], axis=-1)
    std0 = float(np.std(z0_base))
    for lv in range(1, max_mip + 1):
        mh, mw = gt_mips[lv].height, gt_mips[lv].width
        uv_m = make_texel_center_uvs(mh, mw)
        g0_m, g1_m = feat_mips_astc[lv]
        z_m = np.concatenate([
            bilinear_sample_tensor_linear(g0_m, uv_m),
            bilinear_sample_tensor_linear(g1_m, uv_m),
        ], axis=-1)
        std_m = float(np.std(z_m))
        pred_b = _decode_uv(g0_m, g1_m, uv_m).reshape(mh, mw, c)
        pred_a = decoded_mips_phys[lv].tensor
        ev_a = evaluate_pbr_reconstruction(gt_mips[lv], pred_a, compute_ssim=False)
        ev_b = evaluate_pbr_reconstruction(gt_mips[lv], pred_b, compute_ssim=False)
        rows.append({
            "material": mat.name,
            "preset": preset,
            "block": block,
            "method": method_tag,
            "mode": f"mip_{lv}",
            "lod": float(lv),
            "method_b_psnr": float(ev_b["overall"]["channel_weighted_psnr"]),
            "method_a_psnr": float(ev_a["overall"]["channel_weighted_psnr"]),
            "b_minus_a_psnr": float(ev_b["overall"]["channel_weighted_psnr"] - ev_a["overall"]["channel_weighted_psnr"]),
            "method_b_normal_deg": float(ev_b["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
            "latent_std_ratio_vs_mip0": std_m / max(std0, 1e-8),
            "simulation_mode": "software_reference_simulation_no_hw_astc",
        })

    # 4. Trilinear LOD 0.5, 1.5, 2.5
    for lod_f in (0.5, 1.5, 2.5):
        l0 = int(math.floor(lod_f))
        l1 = min(max_mip, l0 + 1)
        alpha = float(lod_f - l0)
        mh, mw = gt_mips[l0].height, gt_mips[l0].width
        uv_t = make_texel_center_uvs(mh, mw)
        uv_t[:, 0] += 0.375 / float(mw)
        uv_t[:, 1] += 0.375 / float(mh)
        gt_t0 = bilinear_sample_material_physical(gt_mips[l0].tensor, mat, uv_t)
        gt_t1 = bilinear_sample_material_physical(gt_mips[l1].tensor, mat, uv_t)
        gt_tri = (1.0 - alpha) * gt_t0 + alpha * gt_t1
        for m in mat.maps:
            if m.name == "normal":
                nv = gt_tri[:, m.start_ch : m.end_ch] * 2.0 - 1.0
                gt_tri[:, m.start_ch : m.end_ch] = np.clip((_normalize_vectors(nv) + 1.0) * 0.5, 0.0, 1.0)
        a0 = bilinear_sample_material_physical(decoded_mips_phys[l0].tensor, mat, uv_t)
        a1 = bilinear_sample_material_physical(decoded_mips_phys[l1].tensor, mat, uv_t)
        pred_a = (1.0 - alpha) * a0 + alpha * a1

        z_l0 = np.concatenate([
            bilinear_sample_tensor_linear(feat_mips_astc[l0][0], uv_t),
            bilinear_sample_tensor_linear(feat_mips_astc[l0][1], uv_t),
        ], axis=-1)
        z_l1 = np.concatenate([
            bilinear_sample_tensor_linear(feat_mips_astc[l1][0], uv_t),
            bilinear_sample_tensor_linear(feat_mips_astc[l1][1], uv_t),
        ], axis=-1)
        z_tri = (1.0 - alpha) * z_l0 + alpha * z_l1
        with torch.no_grad():
            pred_b = dec_cpu(torch.from_numpy(z_tri.astype(np.float32))).clamp(0.0, 1.0).numpy().reshape(mh, mw, c)

        gt_tri_mat = MaterialSet(
            name=mat.name, category=mat.category, source=mat.source, asset_id=mat.asset_id,
            license=mat.license, source_url=mat.source_url, tensor=gt_tri.reshape(mh, mw, c),
            maps=mat.maps, channel_names=mat.channel_names,
        )
        ev_a = evaluate_pbr_reconstruction(gt_tri_mat, pred_a.reshape(mh, mw, c), compute_ssim=False)
        ev_b = evaluate_pbr_reconstruction(gt_tri_mat, pred_b, compute_ssim=False)
        rows.append({
            "material": mat.name,
            "preset": preset,
            "block": block,
            "method": method_tag,
            "mode": f"trilinear_lod_{lod_f:g}",
            "lod": float(lod_f),
            "method_b_psnr": float(ev_b["overall"]["channel_weighted_psnr"]),
            "method_a_psnr": float(ev_a["overall"]["channel_weighted_psnr"]),
            "b_minus_a_psnr": float(ev_b["overall"]["channel_weighted_psnr"] - ev_a["overall"]["channel_weighted_psnr"]),
            "method_b_normal_deg": float(ev_b["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
            "latent_std_ratio_vs_mip0": float(np.std(z_tri) / max(std0, 1e-8)),
            "simulation_mode": "software_reference_simulation_no_hw_astc",
        })

    return rows


def diagnose_mipmap_degradation_factors(
    model_aff_q: FNTCModel,
    model_hs_q: FNTCModel,
    model_hs_p: FNTCModel,
    mat: MaterialSet,
) -> List[Dict[str, Any]]:
    """Task 8 root-cause decomposition separating 6 potential causes of Mip 1..4 degradation."""
    h, w, c = mat.height, mat.width, mat.num_channels
    gt_phys_mips = build_material_mip_chain(mat.tensor, mat, max_mip=4)

    # Also build naive linear-sRGB/unnormalized GT mips to measure physical color-space mismatch
    gt_lin_mips = [mat.tensor.copy()]
    cur = mat.tensor.astype(np.float64)
    for _ in range(4):
        cur = _box_downsample(cur, max(1, cur.shape[0] // 2), max(1, cur.shape[1] // 2))
        gt_lin_mips.append(cur.astype(np.float32))

    def _eval_variant(m: FNTCModel, label: str, *, clamp: bool, lod_shift_g1: int = 0, use_linear_gt: bool = False) -> List[Dict[str, Any]]:
        m_cpu = copy.deepcopy(m).cpu().eval()
        g0 = m_cpu.grids[0].detach().numpy()
        g1 = m_cpu.grids[1].detach().numpy()
        fm0, fm1 = [g0.copy()], [g1.copy()]
        for _ in range(4):
            fm0.append(_box_downsample(fm0[-1].astype(np.float64), max(1, fm0[-1].shape[0] // 2), max(1, fm0[-1].shape[1] // 2)).astype(np.float32))
            fm1.append(_box_downsample(fm1[-1].astype(np.float64), max(1, fm1[-1].shape[0] // 2), max(1, fm1[-1].shape[1] // 2)).astype(np.float32))

        uv0 = make_texel_center_uvs(h, w)
        z0 = np.concatenate([bilinear_sample_tensor_linear(fm0[0], uv0), bilinear_sample_tensor_linear(fm1[0], uv0)], axis=-1)
        pred0 = _decode_latent_np(m_cpu, z0, clamp_01=clamp).reshape(h, w, c)

        out_rows = []
        for lv in range(5):
            mh, mw = gt_phys_mips[lv].height, gt_phys_mips[lv].width
            uv_m = make_texel_center_uvs(mh, mw)
            lv1 = min(4, max(0, lv + lod_shift_g1))
            z_m = np.concatenate([
                bilinear_sample_tensor_linear(fm0[lv], uv_m),
                bilinear_sample_tensor_linear(fm1[lv1], uv_m),
            ], axis=-1)
            pred_b = _decode_latent_np(m_cpu, z_m, clamp_01=clamp).reshape(mh, mw, c)

            # Method A: filter decoded Mip 0 linearly (or physically)
            pred_a_lin = pred0.astype(np.float64)
            for _ in range(lv):
                pred_a_lin = _box_downsample(pred_a_lin, max(1, pred_a_lin.shape[0] // 2), max(1, pred_a_lin.shape[1] // 2))
            pred_a_lin = pred_a_lin.astype(np.float32)

            gt_ref = gt_lin_mips[lv] if use_linear_gt else gt_phys_mips[lv].tensor
            mse_b = float(np.mean((np.clip(pred_b, 0.0, 1.0) - gt_ref) ** 2))
            mse_a = float(np.mean((np.clip(pred_a_lin, 0.0, 1.0) - gt_ref) ** 2))
            ab_mse = float(np.mean((pred_b - pred_a_lin) ** 2))
            out_rows.append({
                "material": mat.name,
                "factor_probe": label,
                "mip": lv,
                "psnr_b_vs_gt": 10.0 * math.log10(1.0 / max(mse_b, 1e-12)),
                "psnr_a_lin_vs_gt": 10.0 * math.log10(1.0 / max(mse_a, 1e-12)),
                "b_minus_a_lin_db": 10.0 * math.log10(1.0 / max(mse_b, 1e-12)) - 10.0 * math.log10(1.0 / max(mse_a, 1e-12)),
                "commutativity_ab_mse": ab_mse,
                "latent_std": float(np.std(z_m)),
            })
        return out_rows

    all_r: List[Dict[str, Any]] = []
    # 1. Pure linear affine, un-clamped, linear GT (isolates ONLY Grid 1 / quality equal-res commutativity!)
    all_r.extend(_eval_variant(model_aff_q, "1_qual_affine_noclamp_vs_lin_gt", clamp=False, use_linear_gt=True))
    # 2. Quality affine with [0,1] clamp + physical sRGB/normal GT
    all_r.extend(_eval_variant(model_aff_q, "2_qual_affine_clamp_vs_phys_gt", clamp=True, use_linear_gt=False))
    # 3. Quality hard_swish (adds decoder nonlinearity)
    all_r.extend(_eval_variant(model_hs_q, "3_qual_hard_swish_vs_phys_gt", clamp=True, use_linear_gt=False))
    # 4. Performance hard_swish (adds half-res Grid 1 bilinear phase/support mismatch!)
    all_r.extend(_eval_variant(model_hs_p, "4_perf_hard_swish_vs_phys_gt", clamp=True, use_linear_gt=False))
    # 5. Performance hard_swish with off-by-1 LOD mismatch on Grid 1 (demonstrates explicit LOD bug!)
    all_r.extend(_eval_variant(model_hs_p, "5_perf_hard_swish_g1_lod_offby1", clamp=True, lod_shift_g1=1, use_linear_gt=False))
    return all_r


# --------------------------------------------------------------------------------------
# 4. Task 7 Supplement: Cook-Torrance PBR Shaded Rendering Error Across View/Light/Roughness
# --------------------------------------------------------------------------------------

def render_pbr_cook_torrance(
    mat: MaterialSet,
    tensor_raw: np.ndarray,
    *,
    view_dir: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    light_dir: Tuple[float, float, float] = (0.35, 0.35, 0.869),
    light_intensity: float = 2.6,
    ambient: float = 0.08,
) -> np.ndarray:
    """Evaluate physically-based Cook-Torrance GGX shaded sRGB image [H, W, 3] in [0, 1]."""
    t = np.clip(tensor_raw.astype(np.float64), 0.0, 1.0)
    h, w, _ = t.shape

    def _get_map(name: str, default: float) -> np.ndarray:
        for m in mat.maps:
            if m.name == name:
                return t[..., m.start_ch : m.end_ch]
        return np.full((h, w, 1), default, dtype=np.float64)

    albedo_lin = srgb_to_linear(_get_map("albedo", 0.5))
    n_enc = _get_map("normal", 0.5)
    if n_enc.shape[-1] == 3:
        N = n_enc * 2.0 - 1.0
        N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-8)
    else:
        N = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (h, w, 3)).copy()
    rough = np.clip(_get_map("roughness", 0.5)[..., 0], 0.045, 1.0)
    metal = np.clip(_get_map("metalness", 0.0)[..., 0], 0.0, 1.0)
    ao = np.clip(_get_map("ao", 1.0)[..., 0], 0.0, 1.0)

    V = np.array(view_dir, dtype=np.float64)
    V = V / max(np.linalg.norm(V), 1e-8)
    L = np.array(light_dir, dtype=np.float64)
    L = L / max(np.linalg.norm(L), 1e-8)
    Hvec = V + L
    Hvec = Hvec / max(np.linalg.norm(Hvec), 1e-8)

    NdotL = np.clip(np.sum(N * L[None, None, :], axis=-1), 0.0, 1.0)
    NdotV = np.clip(np.sum(N * V[None, None, :], axis=-1), 1e-4, 1.0)
    NdotH = np.clip(np.sum(N * Hvec[None, None, :], axis=-1), 0.0, 1.0)
    VdotH = np.clip(np.sum(V * Hvec), 0.0, 1.0)

    alpha = rough * rough
    a2 = alpha * alpha
    denom_d = (NdotH * NdotH) * (a2 - 1.0) + 1.0
    D = a2 / np.maximum(math.pi * denom_d * denom_d, 1e-8)

    k = ((rough + 1.0) ** 2) / 8.0
    G_v = NdotV / np.maximum(NdotV * (1.0 - k) + k, 1e-6)
    G_l = NdotL / np.maximum(NdotL * (1.0 - k) + k, 1e-6)
    G = G_v * G_l

    F0 = 0.04 * (1.0 - metal[..., None]) + albedo_lin * metal[..., None]
    F = F0 + (1.0 - F0) * ((1.0 - VdotH) ** 5)

    spec = (D * G)[..., None] * F / np.maximum(4.0 * NdotV[..., None] * NdotL[..., None], 1e-4)
    kd = (1.0 - F) * (1.0 - metal[..., None])
    diff = kd * albedo_lin / math.pi

    hdr = (diff + spec) * (light_intensity * NdotL[..., None]) + ambient * albedo_lin * ao[..., None]
    ldr_lin = hdr / (1.0 + hdr)
    return np.clip(linear_to_srgb(ldr_lin), 0.0, 1.0).astype(np.float32)


def evaluate_pbr_shaded_rendering(
    mat: MaterialSet,
    pred_raw: np.ndarray,
    *,
    compute_ssim: bool = True,
) -> Dict[str, float]:
    """Compare shaded PBR appearance against GT across frontal, grazing oblique, and specular views."""
    from .metrics import psnr as psnr_2d, ssim as ssim_2d

    scenes = {
        "frontal": ((0.0, 0.0, 1.0), (0.25, 0.25, 0.935)),
        "grazing": ((0.65, 0.0, 0.76), (-0.75, 0.35, 0.56)),
        "specular": ((0.0, -0.45, 0.893), (0.0, 0.45, 0.893)),
    }
    out: Dict[str, float] = {}
    psnrs: List[float] = []
    ssims: List[float] = []
    for tag, (vd, ld) in scenes.items():
        gt_img = render_pbr_cook_torrance(mat, mat.tensor, view_dir=vd, light_dir=ld)
        pr_img = render_pbr_cook_torrance(mat, pred_raw, view_dir=vd, light_dir=ld)
        p = float(psnr_2d(gt_img, pr_img))
        out[f"render_{tag}_psnr"] = p
        psnrs.append(p)
        if compute_ssim:
            s = float(np.mean([ssim_2d(gt_img[..., k], pr_img[..., k]) for k in range(3)]))
            out[f"render_{tag}_ssim"] = s
            ssims.append(s)
    out["render_mean_psnr"] = float(np.mean(psnrs))
    if ssims:
        out["render_mean_ssim"] = float(np.mean(ssims))
    return out

