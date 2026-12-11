"""Traditional & linear multi-channel compression baselines for EXP-003 (§5).

Includes:
  - `raw_uncompressed`: 8-bit/ch raw baseline (8 * C bpp)
  - `bcn_high`:   BC7 (Albedo, 8 bpp) + BC5 (Normal XY -> reconstruct Z, 8 bpp) + BC4 (Scalars, 4 bpp)
  - `bcn_medium`: BC1 (Albedo, 4 bpp) + BC5 (Normal XY, 8 bpp) + BC4 (Scalars, 4 bpp)
  - `bcn_packed`: BC7 (Albedo, 8 bpp) + BC5 (Normal XY, 8 bpp) + BC7-packed triplets of scalars
  - `pca_linear`: SVD/PCA spatial basis + low-dim latent maps (spatial downsampling + k components)
  - `grid_linear_multi`: Low-resolution multi-channel bilinear grid + linear decoder (trained at budget)
"""

from __future__ import annotations

import json
import math
import os
import struct
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import ispc_texcomp
import numpy as np
import texture2ddecoder
import torch
import torch.nn as nn

from ..data.pbr import MaterialSet
from ..pbr_metrics import evaluate_pbr_reconstruction


def _pad4(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    ph, pw = (-h) % 4, (-w) % 4
    if ph == 0 and pw == 0:
        return arr
    pad_width = ((0, ph), (0, pw)) + ((0, 0),) * (arr.ndim - 2)
    return np.pad(arr, pad_width, mode="edge")


def _encode_bcn_map(img_float: np.ndarray, fmt: str) -> Tuple[bytes, int, int]:
    """Encode HxWxC float in [0, 1] using real ISPC BC1/BC4/BC5/BC7; returns (blocks, header_bytes, raw_bytes)."""
    h, w = img_float.shape[:2]
    u8 = np.clip(np.rint(img_float * 255.0), 0, 255).astype(np.uint8)
    if u8.ndim == 2:
        u8 = u8[..., None]
    padded = _pad4(u8)
    ph, pw = padded.shape[:2]

    if fmt == "BC1":
        if padded.shape[2] == 3:
            rgba = np.concatenate([padded, np.full((ph, pw, 1), 255, dtype=np.uint8)], axis=-1)
        else:
            rgba = padded[..., :4]
        surf = ispc_texcomp.RGBASurface(np.ascontiguousarray(rgba).tobytes(), pw, ph, pw * 4)
        blocks = ispc_texcomp.compress_blocks_bc1(surf)
        # Note: ispc_texcomp's Python wrapper allocates 16 B/block instead of 8 B/block for BC1
        # (trailing half contains uninitialized padding); real DDS/BC1 uses 8 B per 4x4 block.
        expected_bytes = (ph // 4) * (pw // 4) * 8
        blocks = blocks[:expected_bytes]
        header_bytes = 128
    elif fmt == "BC7":
        if padded.shape[2] == 3:
            rgba = np.concatenate([padded, np.full((ph, pw, 1), 255, dtype=np.uint8)], axis=-1)
        else:
            rgba = padded[..., :4]
        surf = ispc_texcomp.RGBASurface(np.ascontiguousarray(rgba).tobytes(), pw, ph, pw * 4)
        settings = ispc_texcomp.BC7EncSettings.from_profile("basic")
        blocks = ispc_texcomp.compress_blocks_bc7(surf, settings)
        header_bytes = 148
    elif fmt == "BC4":
        r = np.ascontiguousarray(padded[..., :1])
        surf = ispc_texcomp.RGBASurface(r.tobytes(), pw, ph, pw)
        blocks = ispc_texcomp.compress_blocks_bc4(surf)
        header_bytes = 148
    elif fmt == "BC5":
        rg = np.ascontiguousarray(padded[..., :2])
        surf = ispc_texcomp.RGBASurface(rg.tobytes(), pw, ph, pw * 2)
        blocks = ispc_texcomp.compress_blocks_bc5(surf)
        header_bytes = 148
    else:
        raise ValueError(f"Unsupported BC format {fmt!r}")
    return blocks, header_bytes, len(blocks)


def _decode_bcn_map(blocks: bytes, width: int, height: int, fmt: str) -> np.ndarray:
    """Decode BC1/BC4/BC5/BC7 blocks back to float32 RGBA in [0, 1]."""
    fn = getattr(texture2ddecoder, f"decode_{fmt.lower()}")
    raw_bgra = fn(blocks, width, height)
    rgba = np.frombuffer(raw_bgra, dtype=np.uint8).reshape(height, width, 4)[..., [2, 1, 0, 3]].copy()
    return rgba.astype(np.float32) / 255.0


def _reconstruct_normal_from_xy(xy_01: np.ndarray) -> np.ndarray:
    """Reconstruct unit tangent-space NormalGL [H, W, 3] in [0, 1] from BC5-decoded (x, y) in [0, 1]^2."""
    nx = xy_01[..., 0].astype(np.float64) * 2.0 - 1.0
    ny = xy_01[..., 1].astype(np.float64) * 2.0 - 1.0
    nz2 = np.maximum(0.0, 1.0 - nx * nx - ny * ny)
    nz = np.sqrt(nz2)
    n = np.stack([nx, ny, nz], axis=-1)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n_unit = n / np.maximum(norm, 1e-8)
    return np.clip((n_unit + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)


def run_raw_baseline(mat: MaterialSet) -> Dict[str, Any]:
    h, w, c = mat.tensor.shape
    n_pix = h * w
    u8 = np.clip(np.rint(mat.tensor * 255.0), 0, 255).astype(np.uint8)
    recon = u8.astype(np.float32) / 255.0
    # Re-normalize reconstructed normal if quantized to 8-bit
    for m in mat.maps:
        if m.name == "normal":
            n = recon[..., m.start_ch : m.end_ch] * 2.0 - 1.0
            n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
            recon[..., m.start_ch : m.end_ch] = (n + 1.0) * 0.5
    metrics = evaluate_pbr_reconstruction(mat, recon)
    raw_bytes_u8 = n_pix * c
    raw_bytes_fp32 = n_pix * c * 4
    return {
        "codec": "raw_uncompressed_u8",
        "target_bpp": float(8 * c),
        "raw_bytes": int(raw_bytes_u8),
        "total_bytes": int(raw_bytes_u8),
        "raw_bytes_fp32": int(raw_bytes_fp32),
        "bpp_raw": float(8 * c),
        "bpp_total": float(8 * c),
        "format_plan": "UNORM8 raw",
        "metrics": metrics,
        "recon": recon,
    }


def run_bcn_baseline(mat: MaterialSet, profile: str = "bcn_high") -> Dict[str, Any]:
    """Encode & decode every texture map in `mat` with real hardware BCn codecs."""
    h, w, c = mat.tensor.shape
    n_pix = h * w
    recon = np.zeros_like(mat.tensor, dtype=np.float32)
    raw_block_bytes = 0
    dds_header_bytes = 0
    plan_parts: List[str] = []

    if profile not in ("bcn_high", "bcn_medium", "bcn_packed"):
        raise ValueError(f"Unknown BCn profile {profile!r}")

    albedo_fmt = "BC1" if profile == "bcn_medium" else "BC7"
    scalar_maps = [m for m in mat.maps if m.name not in ("albedo", "normal")]

    # Handle albedo & normal
    for m in mat.maps:
        sl = mat.tensor[..., m.start_ch : m.end_ch]
        if m.name == "albedo":
            blocks, hdr, bsize = _encode_bcn_map(sl, albedo_fmt)
            dec = _decode_bcn_map(blocks, w, h, albedo_fmt)
            recon[..., m.start_ch : m.end_ch] = dec[..., :3]
            raw_block_bytes += bsize
            dds_header_bytes += hdr
            plan_parts.append(f"albedo:{albedo_fmt}")
        elif m.name == "normal":
            # BC5 stores Tangent X, Y; Z is reconstructed on decode
            blocks, hdr, bsize = _encode_bcn_map(sl[..., :2], "BC5")
            dec = _decode_bcn_map(blocks, w, h, "BC5")
            recon[..., m.start_ch : m.end_ch] = _reconstruct_normal_from_xy(dec[..., :2])
            raw_block_bytes += bsize
            dds_header_bytes += hdr
            plan_parts.append("normal:BC5")

    # Handle scalar maps
    if profile == "bcn_packed" and len(scalar_maps) >= 3:
        # Pack groups of 3 scalars into BC7 RGB (8 bpp total for 3 maps), remainder via BC4
        idx = 0
        while idx + 3 <= len(scalar_maps):
            grp = scalar_maps[idx : idx + 3]
            rgb = np.concatenate([mat.tensor[..., m.start_ch : m.end_ch] for m in grp], axis=-1)
            blocks, hdr, bsize = _encode_bcn_map(rgb, "BC7")
            dec = _decode_bcn_map(blocks, w, h, "BC7")
            for k, gm in enumerate(grp):
                recon[..., gm.start_ch : gm.end_ch] = dec[..., k : k + 1]
            raw_block_bytes += bsize
            dds_header_bytes += hdr
            plan_parts.append(f"pack({','.join(g.name for g in grp)}):BC7")
            idx += 3
        while idx < len(scalar_maps):
            sm = scalar_maps[idx]
            sl = mat.tensor[..., sm.start_ch : sm.end_ch]
            blocks, hdr, bsize = _encode_bcn_map(sl, "BC4")
            dec = _decode_bcn_map(blocks, w, h, "BC4")
            recon[..., sm.start_ch : sm.end_ch] = dec[..., :1]
            raw_block_bytes += bsize
            dds_header_bytes += hdr
            plan_parts.append(f"{sm.name}:BC4")
            idx += 1
    else:
        for sm in scalar_maps:
            sl = mat.tensor[..., sm.start_ch : sm.end_ch]
            blocks, hdr, bsize = _encode_bcn_map(sl, "BC4")
            dec = _decode_bcn_map(blocks, w, h, "BC4")
            recon[..., sm.start_ch : sm.end_ch] = dec[..., :1]
            raw_block_bytes += bsize
            dds_header_bytes += hdr
            plan_parts.append(f"{sm.name}:BC4")

    total_bytes = raw_block_bytes + dds_header_bytes
    metrics = evaluate_pbr_reconstruction(mat, recon)
    return {
        "codec": profile,
        "target_bpp": float(8.0 * raw_block_bytes / n_pix),
        "raw_bytes": int(raw_block_bytes),
        "header_bytes": int(dds_header_bytes),
        "total_bytes": int(total_bytes),
        "bpp_raw": float(8.0 * raw_block_bytes / n_pix),
        "bpp_total": float(8.0 * total_bytes / n_pix),
        "format_plan": " + ".join(plan_parts),
        "metrics": metrics,
        "recon": recon,
    }


def _measure_npz_bytes(arrays: Dict[str, np.ndarray], meta: Dict[str, Any]) -> Tuple[int, int, int]:
    hdr = len(json.dumps(meta, sort_keys=True).encode("utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "payload.npz")
        np.savez(p, **arrays)
        npz_bytes = int(os.path.getsize(p))
    raw_bytes = sum(int(a.nbytes) for a in arrays.values())
    return raw_bytes, npz_bytes, npz_bytes + hdr


def run_pca_linear_at_budget(
    mat: MaterialSet,
    target_bpp: float,
    quant_bits: int = 8,
) -> Dict[str, Any]:
    """PCA + low-dim spatial latent map (downsampled if needed) + linear basis decoding."""
    from PIL import Image

    h, w, c = mat.tensor.shape
    n_pix = h * w
    target_bytes = int(round(float(target_bpp) * n_pix / 8.0))

    # Fit SVD on full-res centered material
    flat = mat.tensor.astype(np.float64).reshape(n_pix, c)
    mean_vec = flat.mean(axis=0)
    centered = flat - mean_vec[None, :]
    _, _, vt = np.linalg.svd(centered, full_matrices=False)  # vt: [C, C]

    best: Optional[Dict[str, Any]] = None
    # Search spatial latent resolutions & component counts k that fit target_bytes
    res_candidates = sorted({r for r in (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512) if r <= h})
    for res in res_candidates:
        # Downsample each channel via area average before projecting onto PCA basis
        if res == h:
            img_ds = mat.tensor.astype(np.float64)
        else:
            ds_ch = []
            for ci in range(c):
                im = Image.fromarray(np.ascontiguousarray(mat.tensor[..., ci], dtype=np.float32), mode="F")
                ds_ch.append(np.asarray(im.resize((res, res), Image.BOX), dtype=np.float64))
            img_ds = np.stack(ds_ch, axis=-1)

        proj_full = (img_ds.reshape(res * res, c) - mean_vec[None, :]) @ vt.T  # [res^2, C]
        for k in range(1, c + 1):
            latent = proj_full[:, :k].reshape(res, res, k)
            basis = vt[:k, :].astype(np.float32)  # [k, C]
            mu32 = mean_vec.astype(np.float32)

            if quant_bits == 8:
                lo = latent.min(axis=(0, 1), keepdims=True).astype(np.float32)
                hi = latent.max(axis=(0, 1), keepdims=True).astype(np.float32)
                scale = np.maximum(hi - lo, 1e-8).astype(np.float32)
                q = np.clip(np.rint((latent - lo) / scale * 255.0), 0, 255).astype(np.uint8)
                arrays = {"q": q, "lo": lo.ravel(), "scale": scale.ravel(), "basis": basis, "mean": mu32}
                latent_dec = (q.astype(np.float32) / 255.0) * scale + lo
            else:
                q = latent.astype(np.float32)
                arrays = {"z": q, "basis": basis, "mean": mu32}
                latent_dec = q

            raw_bytes, npz_bytes, total_bytes = _measure_npz_bytes(
                arrays, {"codec": "pca_linear", "res": res, "k": k, "bits": quant_bits}
            )
            if total_bytes <= target_bytes:
                # Upsample latent channels bilinearly & apply linear decoder
                if res == h:
                    lat_up = latent_dec.reshape(n_pix, k)
                else:
                    up_ch = []
                    for ki in range(k):
                        im = Image.fromarray(np.ascontiguousarray(latent_dec[..., ki], dtype=np.float32), mode="F")
                        up_ch.append(np.asarray(im.resize((w, h), Image.BILINEAR), dtype=np.float64))
                    lat_up = np.stack(up_ch, axis=-1).reshape(n_pix, k)
                recon = (lat_up @ basis + mu32[None, :]).reshape(h, w, c).astype(np.float32)
                metrics = evaluate_pbr_reconstruction(mat, recon)
                score = metrics["overall"]["channel_weighted_psnr"]
                if best is None or score > best["metrics"]["overall"]["channel_weighted_psnr"]:
                    best = {
                        "codec": f"pca_linear_u{quant_bits}",
                        "target_bpp": float(target_bpp),
                        "res": int(res),
                        "k": int(k),
                        "bits": int(quant_bits),
                        "raw_bytes": int(raw_bytes),
                        "npz_bytes": int(npz_bytes),
                        "total_bytes": int(total_bytes),
                        "bpp_raw": float(8.0 * raw_bytes / n_pix),
                        "bpp_total": float(8.0 * total_bytes / n_pix),
                        "metrics": metrics,
                        "recon": recon,
                    }
    if best is None:
        # Fallback smallest configuration if target_bpp is tiny
        res, k = 8, 1
        im_ds = [
            np.asarray(
                Image.fromarray(np.ascontiguousarray(mat.tensor[..., ci], dtype=np.float32), mode="F").resize(
                    (res, res), Image.BOX
                ),
                dtype=np.float64,
            )
            for ci in range(c)
        ]
        lat = ((np.stack(im_ds, axis=-1).reshape(res * res, c) - mean_vec[None, :]) @ vt[:1, :].T).reshape(res, res, 1)
        basis = vt[:1, :].astype(np.float32)
        mu32 = mean_vec.astype(np.float32)
        arrays = {"z": lat.astype(np.float32), "basis": basis, "mean": mu32}
        raw_bytes, npz_bytes, total_bytes = _measure_npz_bytes(arrays, {"codec": "pca_linear", "res": res, "k": 1})
        up = np.asarray(
            Image.fromarray(np.ascontiguousarray(lat[..., 0], dtype=np.float32), mode="F").resize((w, h), Image.BILINEAR),
            dtype=np.float64,
        ).reshape(n_pix, 1)
        recon = (up @ basis + mu32[None, :]).reshape(h, w, c).astype(np.float32)
        best = {
            "codec": f"pca_linear_u{quant_bits}",
            "target_bpp": float(target_bpp),
            "res": res,
            "k": 1,
            "bits": int(quant_bits),
            "raw_bytes": int(raw_bytes),
            "npz_bytes": int(npz_bytes),
            "total_bytes": int(total_bytes),
            "bpp_raw": float(8.0 * raw_bytes / n_pix),
            "bpp_total": float(8.0 * total_bytes / n_pix),
            "metrics": evaluate_pbr_reconstruction(mat, recon),
            "recon": recon,
        }
    return best


class _LowResLinearGridModel(nn.Module):
    """Low-resolution bilinear FeatureGrid2D + pure linear readout Wz + b (no MLP nonlinearity)."""

    def __init__(self, res: int, channels: int, out_ch: int, seed: int = 0) -> None:
        super().__init__()
        from ..models.grid import FeatureGrid2D

        self.grid = FeatureGrid2D(levels=1, base_res=res, channels=channels, per_level_scale=2.0, init_scale=0.1, seed=seed)
        self.linear = nn.Linear(channels, out_ch)
        self.grid_lr_mult = 10.0

    def param_groups_spec(self):
        return [(list(self.grid.parameters()), self.grid_lr_mult), (list(self.linear.parameters()), 1.0)]

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.linear(self.grid(coords))


def build_grid_linear_multi(
    num_out_channels: int,
    budget_scalars: int,
    seed: int = 0,
    prefer_channels: int = 4,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Build largest low-res bilinear grid + linear decoder fitting `budget_scalars` (fp32)."""
    best = None
    for ch in (prefer_channels, 6, 8, 3, 2, 1):
        head_scalars = ch * num_out_channels + num_out_channels
        if head_scalars >= budget_scalars:
            continue
        rem = budget_scalars - head_scalars
        res = int(math.floor(math.sqrt(rem / ch)))
        if res < 4:
            continue
        total = res * res * ch + head_scalars
        key = (res * ch, res, total)
        if best is None or key > best[0]:
            best = (key, res, ch, total)
    if best is None:
        raise ValueError(f"budget_scalars={budget_scalars} too small for linear grid")
    _, res, ch, total = best
    model = _LowResLinearGridModel(res, ch, num_out_channels, seed=seed)
    cfg = {
        "arch": "grid_linear_multi",
        "res": int(res),
        "channels": int(ch),
        "out_channels": int(num_out_channels),
        "grid_scalars": int(res * res * ch),
        "head_scalars": int(ch * num_out_channels + num_out_channels),
        "scalars_total": int(total),
        "precision": "fp32",
    }
    return model, cfg
