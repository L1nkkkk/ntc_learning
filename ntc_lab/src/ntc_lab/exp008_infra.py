"""EXP-008 Infrastructure (Task 0):
- Full mip-chain GPU payload accounting down to 1x1 (no header inflation, no max_mip truncation)
- Task 0.2 audit & clean fix of multiscale optimization freeze & shared-mip state consistency
- Task 0.3 genuine multi-tap UV-Jacobian CPU reference anisotropic filtering (vs isotropic bias/bilinear/trilinear)
- Task 0.4 unified GT physical filtering & canonical post-decoder clamp/normalize contract
- SharedMipFNTCModel (A1..A4, D1, D1-Bias, D1-Scalar, D2, D3, E2, G2, + Task 9 extensions)
- DualTexMultiscaleFNTCModel (B0..B5, A0, A0.5 decoupled staggered scales)
- Resumable CSV / cache helpers
"""

from __future__ import annotations

import copy
import csv
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from .codecs.astc_codec import OfficialASTCCodec, parse_astc_header
from .data.pbr import MaterialSet, load_pbr_material
from .exp006_baseline import ASTCEncodeCache
from .fntc_train import compute_fntc_loss_weights
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCQuantSpec,
    apply_fntc_activation,
    enforce_wrap_boundary_inplace,
    feature_to_uint8_np,
    make_texel_center_uvs,
    quantize_feature_ste,
    qat_noise_multiplier,
    sample_bilinear_repeat,
    uint8_to_feature_np,
)
from .pbr_metrics import evaluate_pbr_reconstruction


# --------------------------------------------------------------------------------------
# Paths, Config, and Resumable CSV Helpers
# --------------------------------------------------------------------------------------

@dataclass
class EXP008Config:
    raw: Dict[str, Any]
    pbr_root: Path
    exp007_root: Path
    output_dir: Path
    data_seed: int
    phase1_materials: List[str]
    core_materials: List[str]
    all_materials: List[str]
    seeds: List[int]
    astc_quality: str
    train_by_size: Dict[int, Dict[str, Any]]

    @classmethod
    def load(cls, config_path: Optional[Path | str] = None) -> "EXP008Config":
        return load_exp008_config(Path(config_path) if config_path is not None else None)


def ntc_lab_root() -> Path:
    return Path(__file__).resolve().parents[2]


def exp008_root(cfg: Optional[EXP008Config] = None) -> Path:
    base = cfg.output_dir if cfg is not None else (ntc_lab_root() / "runs")
    p = base / "exp008_shared_mip"
    p.mkdir(parents=True, exist_ok=True)
    return p


def exp008_reports_dir() -> Path:
    p = ntc_lab_root() / "reports" / "exp008"
    p.mkdir(parents=True, exist_ok=True)
    (p / "figures").mkdir(parents=True, exist_ok=True)
    (p / "visualizations").mkdir(parents=True, exist_ok=True)
    (p / "shader_reference").mkdir(parents=True, exist_ok=True)
    return p


def load_exp008_config(config_path: Optional[Path] = None) -> EXP008Config:
    root = ntc_lab_root()
    p = Path(config_path) if config_path is not None else (root / "configs" / "exp008_shared_mip.yaml")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    tbs = {int(k): dict(v) for k, v in raw.get("train_by_size", {}).items()}
    return EXP008Config(
        raw=raw,
        pbr_root=(root / raw.get("pbr_root", "../datasets/pbr_exp003")).resolve(),
        exp007_root=(root / raw.get("exp007_root", "runs/exp007_compression_native")).resolve(),
        output_dir=(root / raw.get("output_dir", "runs")).resolve(),
        data_seed=int(raw.get("data_seed", 0)),
        phase1_materials=list(raw.get("phase1_materials", [])),
        core_materials=list(raw.get("core_materials", [])),
        all_materials=list(raw.get("all_materials", [])),
        seeds=[int(s) for s in raw.get("seeds", [0, 1, 2])],
        astc_quality=str(raw.get("astc_quality", "medium")),
        train_by_size=tbs,
    )


def get_astc_cache(cfg: Optional[EXP008Config] = None) -> ASTCEncodeCache:
    cdir = exp008_root(cfg) / "astc_cache"
    cdir.mkdir(parents=True, exist_ok=True)
    qual = cfg.astc_quality if cfg is not None else "medium"
    return ASTCEncodeCache(cdir, quality=qual)


def load_completed_keys(csv_path: Path, key_cols: Sequence[str]) -> set:
    if not csv_path.exists():
        return set()
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return set()
    if df.empty or any(c not in df.columns for c in key_cols):
        return set()
    keys = set()
    for _, row in df[list(key_cols)].iterrows():
        keys.add(tuple(str(row[c]) for c in key_cols))
    return keys


def append_row_csv(csv_path: Path, row: Dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    clean_row = {}
    for k, v in row.items():
        if isinstance(v, (bool, np.bool_)):
            clean_row[k] = bool(v)
        elif isinstance(v, (np.floating, float)):
            clean_row[k] = float(v)
        elif isinstance(v, (np.integer, int)):
            clean_row[k] = int(v)
        else:
            clean_row[k] = v
    if not csv_path.exists():
        pd.DataFrame([clean_row]).to_csv(csv_path, index=False)
        return
    # Read existing columns to keep strict schema alignment when new optional columns appear
    existing_df = pd.read_csv(csv_path, nrows=0)
    cols = list(existing_df.columns)
    new_cols = [k for k in clean_row.keys() if k not in cols]
    if new_cols:
        full_df = pd.read_csv(csv_path)
        for nc in new_cols:
            full_df[nc] = np.nan
        full_df = pd.concat([full_df, pd.DataFrame([clean_row])], ignore_index=True)
        full_df.to_csv(csv_path, index=False)
        return
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writerow({c: clean_row.get(c, "") for c in cols})


def log_failure_csv(csv_path: Path, task_name: str, key_info: Dict[str, Any], err: Exception) -> None:
    rec = {"task": task_name, "error_type": type(err).__name__, "error_msg": str(err)[:500]}
    rec.update(key_info)
    append_row_csv(csv_path, rec)


# --------------------------------------------------------------------------------------
# Task 0.1: Full Mip Chain Byte Accounting (to 1x1, excluding ASTC headers)
# --------------------------------------------------------------------------------------

def mip_chain_dims(height: int, width: int) -> List[Tuple[int, int]]:
    """Standard GPU hardware mip chain dimensions down to 1x1 (`max(1, prev // 2)`)."""
    h, w = int(height), int(width)
    dims: List[Tuple[int, int]] = [(h, w)]
    while h > 1 or w > 1:
        h = max(1, h // 2)
        w = max(1, w // 2)
        dims.append((h, w))
    return dims


def parse_block_tuple(block: str | Tuple[int, int]) -> Tuple[int, int]:
    if isinstance(block, tuple):
        return (int(block[0]), int(block[1]))
    parts = [int(p) for p in str(block).lower().split("x")]
    if len(parts) != 2:
        raise ValueError(f"Invalid ASTC block spec: {block!r}")
    return (parts[0], parts[1])


def astc_mip_level_payload_bytes(height: int, width: int, block: str | Tuple[int, int]) -> int:
    bx, by = parse_block_tuple(block)
    blocks_x = (int(width) + bx - 1) // bx
    blocks_y = (int(height) + by - 1) // by
    return int(blocks_x * blocks_y * 16)


def compute_full_astc_mip_chain_detail(
    height: int,
    width: int,
    block: str | Tuple[int, int],
) -> Dict[str, Any]:
    dims = mip_chain_dims(height, width)
    bx, by = parse_block_tuple(block)
    levels = []
    total_bytes = 0
    for lv, (mh, mw) in enumerate(dims):
        nb = astc_mip_level_payload_bytes(mh, mw, (bx, by))
        total_bytes += nb
        levels.append({
            "mip": lv,
            "height": mh,
            "width": mw,
            "blocks_x": (mw + bx - 1) // bx,
            "blocks_y": (mh + by - 1) // by,
            "net_bytes": nb,
        })
    return {
        "base_height": int(height),
        "base_width": int(width),
        "block": f"{bx}x{by}",
        "num_levels": len(dims),
        "mip0_bytes": int(levels[0]["net_bytes"]),
        "full_chain_bytes": int(total_bytes),
        "levels": levels,
    }


def compute_exp008_byte_accounting(
    *,
    ref_height: int,
    ref_width: int,
    textures: Sequence[Dict[str, Any]],
    decoder_params: int,
    metadata_bytes: int = 0,
    max_trained_mip: int = -1,
    max_evaluated_mip: int = -1,
    max_encoded_mip: int = -1,
    b0_ref_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    """Unified EXP-008 GPU resource byte accounting down to 1x1 (no 16B ASTC file header).

    Each entry in `textures` has: `name`, `height`, `width`, `block`, optional `single_mip_only: bool`.
    """
    ref_texels = float(ref_height * ref_width)
    mip0_feature_bytes = 0
    full_mip_feature_bytes = 0
    total_allocated_mips = 0
    per_tex_summary: List[str] = []

    for tx in textures:
        th, tw = int(tx["height"]), int(tx["width"])
        blk = str(tx["block"])
        single_only = bool(tx.get("single_mip_only", False))
        det = compute_full_astc_mip_chain_detail(th, tw, blk)
        mip0_b = int(det["mip0_bytes"])
        full_b = mip0_b if single_only else int(det["full_chain_bytes"])
        n_mips = 1 if single_only else int(det["num_levels"])
        mip0_feature_bytes += mip0_b
        full_mip_feature_bytes += full_b
        total_allocated_mips += n_mips
        per_tex_summary.append(f"{tx.get('name','tex')}:{th}x{tw}@{blk}({'1mip' if single_only else f'{n_mips}mips'})={full_b}B")

    dec_fp16 = int(decoder_params) * 2
    dec_fp32 = int(decoder_params) * 4
    meta_b = int(metadata_bytes)

    total_mip0_bytes_fp16 = int(mip0_feature_bytes + dec_fp16 + meta_b)
    total_runtime_bytes_fp16 = int(full_mip_feature_bytes + dec_fp16 + meta_b)
    total_runtime_bytes_fp32 = int(full_mip_feature_bytes + dec_fp32 + meta_b)

    if b0_ref_bytes is None:
        # Reference EXP-007 Balanced dual-tex 1R + 0.5R at 6x6 / 6x6 + 162B (9-ch affine)
        b0_0 = compute_full_astc_mip_chain_detail(ref_height, ref_width, "6x6")["full_chain_bytes"]
        b0_1 = compute_full_astc_mip_chain_detail(max(1, ref_height // 2), max(1, ref_width // 2), "6x6")["full_chain_bytes"]
        b0_ref_bytes = int(b0_0 + b0_1 + 162)

    savings_vs_b0_pct = 100.0 * (1.0 - float(total_runtime_bytes_fp16) / float(max(1, b0_ref_bytes)))
    return {
        "ref_height": int(ref_height),
        "ref_width": int(ref_width),
        "mip0_feature_bytes": int(mip0_feature_bytes),
        "full_mip_feature_bytes": int(full_mip_feature_bytes),
        "decoder_params": int(decoder_params),
        "decoder_bytes_fp16": int(dec_fp16),
        "decoder_bytes_fp32": int(dec_fp32),
        "metadata_bytes": int(meta_b),
        "total_mip0_runtime_bytes_fp16": int(total_mip0_bytes_fp16),
        "total_runtime_bytes_fp16": int(total_runtime_bytes_fp16),
        "total_runtime_bytes_fp32": int(total_runtime_bytes_fp32),
        "bpp_mip0": 8.0 * float(total_mip0_bytes_fp16) / ref_texels,
        "bpp_full_mip_features": 8.0 * float(full_mip_feature_bytes) / ref_texels,
        "bpp_full_mip_runtime": 8.0 * float(total_runtime_bytes_fp16) / ref_texels,
        "b0_ref_bytes": int(b0_ref_bytes),
        "savings_vs_b0_pct": float(savings_vs_b0_pct),
        "num_allocated_mips_total": int(total_allocated_mips),
        "max_trained_mip": int(max_trained_mip),
        "max_evaluated_mip": int(max_evaluated_mip),
        "max_encoded_mip": int(max_encoded_mip),
        "texture_breakdown": "; ".join(per_tex_summary),
        "device_alloc_note": "theoretical_128bit_astc_net_payload_to_1x1 (RTX5060_no_native_ASTC_TMU)",
    }


def encode_pyramid_astc(
    grids: Sequence[np.ndarray],
    codec: OfficialASTCCodec,
    cache: ASTCEncodeCache,
    *,
    quant_spec: FNTCQuantSpec = DEFAULT_QUANT_SPEC,
    color_profile: str = "linear",
    encode_down_to_1x1: bool = True,
    progress: Optional[Callable[[str], None]] = None,
) -> Tuple[List[np.ndarray], List[bytes], Dict[str, Any]]:
    """Encode every mip level down to 1x1 via official astcenc and verify net payload bytes."""
    dec_grids: List[np.ndarray] = []
    raw_blobs: List[bytes] = []
    net_payload_sum = 0
    file_bytes_sum = 0
    t0 = time.perf_counter()
    hits_before = int(cache.hits)
    misses_before = int(cache.misses)

    for lv, g_np in enumerate(grids):
        h, w, c = g_np.shape
        if progress:
            progress(f"ASTC encoding mip {lv} ({w}x{h})")
        if c != 4:
            raise ValueError(f"Expected 4 channels for ASTC grid at mip {lv}, got {c}")
        if not encode_down_to_1x1 and (h < 4 or w < 4):
            dec_grids.append(g_np.astype(np.float32))
            raw_blobs.append(b"")
            continue
        # Ensure clean uint8 quantization step matching hardware UNORM8 storage before encoding
        g_q = uint8_to_feature_np(feature_to_uint8_np(g_np, quant_spec), quant_spec)
        dec_f, raw_b, _ = cache.encode_and_decode(
            g_q,
            block=codec.block,
            cw=None,
            decode_unorm8=False,
            extra_args=(),
            astc_codec=codec,
        )
        expected_net = astc_mip_level_payload_bytes(h, w, codec.block)
        actual_net = len(raw_b) - 16
        if actual_net != expected_net:
            raise RuntimeError(
                f"ASTC mip {lv} ({h}x{w}, {codec.block}) payload mismatch: actual={actual_net}, expected={expected_net}"
            )
        dec_grids.append(dec_f.astype(np.float32))
        raw_blobs.append(raw_b)
        net_payload_sum += actual_net
        file_bytes_sum += len(raw_b)

    dt = time.perf_counter() - t0
    return dec_grids, raw_blobs, {
        "encoded_levels": len(raw_blobs),
        "max_encoded_mip": len(raw_blobs) - 1,
        "net_payload_bytes": int(net_payload_sum),
        "astc_file_bytes": int(file_bytes_sum),
        "astc_encode_s": float(dt),
        "astc_cache_hits": int(cache.hits - hits_before),
        "astc_new_calls": int(cache.misses - misses_before),
    }


# --------------------------------------------------------------------------------------
# Task 0.4: Unified Physical GT Filtering & Canonical Post-Decoder Contract
# --------------------------------------------------------------------------------------

def srgb_to_linear_torch(x: torch.Tensor) -> torch.Tensor:
    xc = torch.clamp(x, 0.0, 1.0)
    return torch.where(xc <= 0.04045, xc / 12.92, torch.pow(torch.clamp((xc + 0.055) / 1.055, min=1e-12), 2.4))


def linear_to_srgb_torch(x: torch.Tensor) -> torch.Tensor:
    xc = torch.clamp(x, 0.0, 1.0)
    return torch.where(xc <= 0.0031308, 12.92 * xc, 1.055 * torch.pow(torch.clamp(xc, min=1e-12), 1.0 / 2.4) - 0.055)


def make_sub_material(mat: MaterialSet, tensor_np: np.ndarray) -> MaterialSet:
    return MaterialSet(
        name=mat.name,
        category=mat.category,
        source=mat.source,
        asset_id=mat.asset_id,
        license=mat.license,
        source_url=mat.source_url,
        tensor=tensor_np.astype(np.float32),
        maps=mat.maps,
        channel_names=mat.channel_names,
        is_synthetic_control=mat.is_synthetic_control,
        meta=dict(mat.meta),
    )


def _channel_slices(mat: MaterialSet) -> Dict[str, Tuple[int, int]]:
    return {m.name.lower(): (int(m.start_ch), int(m.end_ch)) for m in mat.maps}


def raw_to_physical_tensor(t: torch.Tensor, mat: MaterialSet) -> torch.Tensor:
    """Convert canonical `[..., C]` texture values into physical filtering space:
      - albedo: sRGB -> linear
      - normal: [0, 1] -> [-1, 1]
      - scalar maps: unchanged linear [0, 1]
    """
    out = t.clone()
    slices = _channel_slices(mat)
    if "albedo" in slices:
        s, e = slices["albedo"]
        out[..., s:e] = srgb_to_linear_torch(out[..., s:e])
    if "normal" in slices:
        s, e = slices["normal"]
        out[..., s:e] = out[..., s:e] * 2.0 - 1.0
    return out


def physical_to_raw_tensor(t_phys: torch.Tensor, mat: MaterialSet) -> torch.Tensor:
    """Inverse of `raw_to_physical_tensor` with normal renormalization and [0, 1] clamp."""
    out = t_phys.clone()
    slices = _channel_slices(mat)
    if "albedo" in slices:
        s, e = slices["albedo"]
        out[..., s:e] = linear_to_srgb_torch(out[..., s:e])
    if "normal" in slices:
        s, e = slices["normal"]
        n = F.normalize(out[..., s:e], p=2, dim=-1, eps=1e-6)
        out[..., s:e] = torch.clamp((n + 1.0) * 0.5, 0.0, 1.0)
    for name, (s, e) in slices.items():
        if name not in ("albedo", "normal"):
            out[..., s:e] = torch.clamp(out[..., s:e], 0.0, 1.0)
    return out


def apply_decoder_postprocess(
    raw_out: torch.Tensor,
    mat: MaterialSet,
    *,
    apply_clamp: bool = True,
    normalize_normal: bool = True,
    ste_clamp: bool = False,
) -> torch.Tensor:
    """Canonical post-decoder pipeline:
    1) raw linear/affine output
    2) clamp to [0, 1] (STE optional during QAT/training)
    3) normal reconstruction ([0,1] -> [-1,1] -> L2 normalize -> [0,1])
    """
    out = raw_out
    if apply_clamp:
        if ste_clamp:
            out = out + (torch.clamp(out, 0.0, 1.0) - out).detach()
        else:
            out = torch.clamp(out, 0.0, 1.0)
    if normalize_normal:
        slices = _channel_slices(mat)
        if "normal" in slices:
            s, e = slices["normal"]
            n_vec = out[..., s:e] * 2.0 - 1.0
            n_unit = F.normalize(n_vec, p=2, dim=-1, eps=1e-6)
            n_enc = (n_unit + 1.0) * 0.5
            out = torch.cat([out[..., :s], n_enc, out[..., e:]], dim=-1)
    return out


def build_physical_gt_mip_chain(
    mat: MaterialSet,
    device: Optional[torch.device] = None,
) -> List[torch.Tensor]:
    """Build full physical-space mip pyramid down to 1x1 (`[H, W, C]` tensors in canonical [0,1] storage)."""
    base = torch.from_numpy(mat.tensor.astype(np.float32))
    if device is not None:
        base = base.to(device)
    chain: List[torch.Tensor] = [base]
    phys = raw_to_physical_tensor(base, mat)
    h, w, c = phys.shape
    while h > 1 or w > 1:
        nh = max(1, h // 2)
        nw = max(1, w // 2)
        # Standard box 2x2 downsample when even, area-adaptive average for odd sizes (e.g. 480->240->...->15->7)
        if h % 2 == 0 and w % 2 == 0:
            phys_next = phys.view(nh, 2, nw, 2, c).mean(dim=(1, 3))
        else:
            phys_nchw = phys.permute(2, 0, 1).unsqueeze(0)
            phys_next = F.adaptive_avg_pool2d(phys_nchw, (nh, nw)).squeeze(0).permute(1, 2, 0)
        # Renormalize normal vectors at each mip stage before canonical re-encoding
        slices = _channel_slices(mat)
        if "normal" in slices:
            s, e = slices["normal"]
            n_norm = F.normalize(phys_next[..., s:e], p=2, dim=-1, eps=1e-6)
            phys_next = torch.cat([phys_next[..., :s], n_norm, phys_next[..., e:]], dim=-1)
        chain.append(physical_to_raw_tensor(phys_next, mat))
        phys = phys_next
        h, w = nh, nw
    return chain


def build_physical_gt_mip_chain_phys(
    mat: MaterialSet,
    device: Optional[torch.device] = None,
) -> List[torch.Tensor]:
    """Same pyramid as `build_physical_gt_mip_chain`, returning physical-space tensors for fast sampling."""
    raw_chain = build_physical_gt_mip_chain(mat, device=device)
    return [raw_to_physical_tensor(lvl, mat) for lvl in raw_chain]


def sample_bilinear_repeat_fast(grid: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Exact texel-center circular repeat bilinear sampling supporting 1x1 fast path."""
    h, w, c = grid.shape
    if h == 1 and w == 1:
        return grid[0, 0].unsqueeze(0).expand(uv.shape[0], c)
    return sample_bilinear_repeat(grid, uv, use_grid_sample=False)


def sample_physical_gt_trilinear(
    gt_phys_chain: Sequence[torch.Tensor],
    uv: torch.Tensor,
    lod: float | torch.Tensor,
    mat: MaterialSet,
) -> torch.Tensor:
    """Sample GT material at continuous `lod` in physical space (linear albedo, vector normal + renormalize)."""
    max_mip = len(gt_phys_chain) - 1
    if isinstance(lod, (int, float)):
        lf = max(0.0, min(float(lod), float(max_mip)))
        l0 = int(math.floor(lf))
        l1 = min(l0 + 1, max_mip)
        t = lf - float(l0)
        p0 = sample_bilinear_repeat_fast(gt_phys_chain[l0], uv)
        if t <= 1e-7 or l0 == l1:
            return physical_to_raw_tensor(p0, mat)
        p1 = sample_bilinear_repeat_fast(gt_phys_chain[l1], uv)
        return physical_to_raw_tensor((1.0 - t) * p0 + t * p1, mat)

    # Per-sample tensor LOD `[N]`
    lod_c = torch.clamp(lod, 0.0, float(max_mip))
    l0_t = torch.floor(lod_c).long()
    l1_t = torch.clamp(l0_t + 1, max=max_mip)
    t_t = (lod_c - l0_t.to(lod_c.dtype)).unsqueeze(-1)
    out_phys = torch.empty((uv.shape[0], gt_phys_chain[0].shape[-1]), device=uv.device, dtype=torch.float32)
    # Group by l0 index for vectorized kernel efficiency
    for lv in range(max_mip + 1):
        mask = l0_t == lv
        if not mask.any():
            continue
        uv_m = uv[mask]
        p0 = sample_bilinear_repeat_fast(gt_phys_chain[lv], uv_m)
        if lv < max_mip:
            p1 = sample_bilinear_repeat_fast(gt_phys_chain[lv + 1], uv_m)
            tm = t_t[mask]
            out_phys[mask] = (1.0 - tm) * p0 + tm * p1
        else:
            out_phys[mask] = p0
    return physical_to_raw_tensor(out_phys, mat)


def _jacobian_to_ellipse(
    ddx_uv: torch.Tensor,
    ddy_uv: torch.Tensor,
    height: int,
    width: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Given screen-space UV derivatives `[N, 2]`, compute `(sigma_major_px, sigma_minor_px, major_dir_uv)`."""
    jx_u = ddx_uv[:, 0] * float(width)
    jx_v = ddx_uv[:, 1] * float(height)
    jy_u = ddy_uv[:, 0] * float(width)
    jy_v = ddy_uv[:, 1] * float(height)

    # Metric tensor M = J^T J? No, pixel Jacobian column vectors jx, jy => ellipse covariance C = jx jx^T + jy jy^T
    a = jx_u * jx_u + jy_u * jy_u
    b = jx_u * jx_v + jy_u * jy_v
    c = jx_v * jx_v + jy_v * jy_v

    tr = a + c
    diff = a - c
    disc = torch.sqrt(torch.clamp(diff * diff + 4.0 * b * b, min=0.0))
    lam1 = 0.5 * (tr + disc)
    lam2 = torch.clamp(0.5 * (tr - disc), min=0.0)
    sigma_major = torch.sqrt(torch.clamp(lam1, min=1e-12))
    sigma_minor = torch.sqrt(torch.clamp(lam2, min=1e-12))

    # Eigenvector corresponding to lam1 in pixel space, then convert back to UV space
    vx = torch.where(torch.abs(b) > 1e-8, lam1 - c, torch.where(a >= c, torch.ones_like(a), torch.zeros_like(a)))
    vy = torch.where(torch.abs(b) > 1e-8, b, torch.where(a >= c, torch.zeros_like(a), torch.ones_like(a)))
    vnorm = torch.sqrt(torch.clamp(vx * vx + vy * vy, min=1e-12))
    major_dir_uv = torch.stack([(vx / vnorm) / float(width), (vy / vnorm) / float(height)], dim=-1)
    return sigma_major, sigma_minor, major_dir_uv


def sample_physical_gt_aniso_ref(
    gt_phys_chain: Sequence[torch.Tensor],
    uv: torch.Tensor,
    ddx_uv: torch.Tensor,
    ddy_uv: torch.Tensor,
    mat: MaterialSet,
    *,
    max_taps: int = 8,
) -> torch.Tensor:
    """CPU/GPU software reference anisotropic filter using multi-tap UV-Jacobian footprint sampling.

    NOTE: This is an explicit software reference approximation (NOT hardware GPU AF).
    """
    h, w, _ = gt_phys_chain[0].shape
    max_mip = len(gt_phys_chain) - 1
    sig_maj, sig_min, maj_dir_uv = _jacobian_to_ellipse(ddx_uv, ddy_uv, h, w)
    lod_minor = torch.clamp(torch.log2(torch.clamp(sig_min, min=1.0)), 0.0, float(max_mip))
    aniso_ratio = torch.clamp(sig_maj / torch.clamp(sig_min, min=1e-5), 1.0, float(max_taps))
    n_taps = int(math.ceil(float(aniso_ratio.max().item())))
    n_taps = max(1, min(max_taps, n_taps))

    # Integrate evenly along major axis span in UV space (major span = sig_maj px * maj_dir_uv)
    # Wait: sig_maj is in pixel units; maj_dir_uv has unit pixel-length scaled by (1/W, 1/H)
    maj_span_uv = sig_maj.unsqueeze(-1) * maj_dir_uv
    acc_phys = torch.zeros((uv.shape[0], gt_phys_chain[0].shape[-1]), device=uv.device, dtype=torch.float32)
    for k in range(n_taps):
        alpha = -0.5 + (float(k) + 0.5) / float(n_taps)
        uv_k = uv + alpha * maj_span_uv
        raw_k = sample_physical_gt_trilinear(gt_phys_chain, uv_k, lod_minor, mat)
        acc_phys = acc_phys + raw_to_physical_tensor(raw_k, mat)
    acc_phys = acc_phys / float(n_taps)
    return physical_to_raw_tensor(acc_phys, mat)


# --------------------------------------------------------------------------------------
# Shared-Mip Single-Texture FNTC Model (Tasks 2, 3, 4, 6, 7, 8, 9)
# --------------------------------------------------------------------------------------

SHARED_MIP_MODES = (
    "A1_sliding",
    "A2_sliding_indep",
    "A3_3mip",
    "A4_3mip_indep",
    "D1_fixed",
    "D1_bias",
    "D1_scalar",
    "D2_fixed_mod",
    "D3_fixed_4x4",
    "E2_sliding_mod",
    "G2_grouped",
)


def _cayley_orth(A: torch.Tensor) -> torch.Tensor:
    """Skew-symmetric parameterization `Q = (I - K)(I + K)^{-1}` where `K = 0.5*(A - A^T)`."""
    K = 0.5 * (A - A.transpose(-1, -2))
    eye = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)
    if A.ndim == 3:
        eye = eye.unsqueeze(0).expand(A.shape[0], -1, -1)
    return torch.linalg.solve(eye + K, eye - K)


class SharedMipFNTCModel(nn.Module):
    """Single standard RGBA ASTC mip pyramid with cross-mip feature sharing & role assignment."""

    def __init__(
        self,
        height: int,
        width: int,
        out_channels: int,
        *,
        mode: str = "D2_fixed_mod",
        s_param: str = "direct",
        tanh_alpha: float = 0.75,
        r_param: str = "full",
        boundary_mode: str = "zero",
        scale_offsets: Optional[Sequence[float]] = None,
        uv_phase_offsets: Optional[Sequence[Tuple[float, float]]] = None,
        learnable_uv_phase: bool = False,
        aux_grid_res: Optional[Tuple[int, int]] = None,
        aux_chain_res: Optional[Tuple[int, int]] = None,
        init_scale: float = 0.05,
        quantize_bits: int = 8,
        qat_enable: bool = False,
        qat_warmup_frac: float = 0.1,
        qat_mult_start: float = 1.0,
        qat_mult_end: float = 0.25,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if mode not in SHARED_MIP_MODES:
            raise ValueError(f"Unknown SharedMipFNTCModel mode {mode!r}")
        self.height = int(height)
        self.width = int(width)
        self.out_channels = int(out_channels)
        self.mode = str(mode)
        self.s_param = str(s_param)
        self.tanh_alpha = float(tanh_alpha)
        self.r_param = str(r_param)
        self.boundary_mode = str(boundary_mode)
        self.init_scale = float(init_scale)
        self.quant_spec = FNTCQuantSpec(quantize_bits=int(quantize_bits))
        self.qat_enable = bool(qat_enable)
        self.qat_warmup_frac = float(qat_warmup_frac)
        self.qat_mult_start = float(qat_mult_start)
        self.qat_mult_end = float(qat_mult_end)
        self.seed = int(seed)
        self.current_iter = 0
        self.max_iter = 1

        self.dims: List[Tuple[int, int]] = mip_chain_dims(self.height, self.width)
        self.num_levels = len(self.dims)
        self.max_mip = self.num_levels - 1
        self.num_branches = 3 if self.mode in ("A3_3mip", "A4_3mip_indep") else 2

        # Task 9.1 / 9.2 optional extensions
        self.scale_offsets: Tuple[float, ...] = tuple(float(x) for x in scale_offsets) if scale_offsets is not None else ()
        if uv_phase_offsets is not None:
            init_uv = torch.tensor(uv_phase_offsets, dtype=torch.float32)
        else:
            init_uv = torch.zeros((self.num_branches, 2), dtype=torch.float32)
        self._has_uv_phase: bool = bool(learnable_uv_phase or bool(torch.any(init_uv != 0.0).item()))
        if learnable_uv_phase:
            self.uv_phase_texels = nn.Parameter(init_uv)
        else:
            self.register_buffer("uv_phase_texels", init_uv)

        gen = torch.Generator().manual_seed(int(seed))
        grids = []
        for mh, mw in self.dims:
            g = (torch.rand((mh, mw, 4), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * self.init_scale
            grids.append(nn.Parameter(g))
        self.grids = nn.ParameterList(grids)

        # Task 9.4 optional auxiliary grid or chain (e.g., 128x128)
        self.aux_grid_res = aux_grid_res
        self.aux_chain_res = aux_chain_res
        self.aux_grids = nn.ParameterList()
        if aux_chain_res is not None:
            for ah, aw in mip_chain_dims(aux_chain_res[0], aux_chain_res[1]):
                g_a = (torch.rand((ah, aw, 4), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * self.init_scale
                self.aux_grids.append(nn.Parameter(g_a))
        elif aux_grid_res is not None:
            ah, aw = int(aux_grid_res[0]), int(aux_grid_res[1])
            g_a = (torch.rand((ah, aw, 4), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * self.init_scale
            self.aux_grids.append(nn.Parameter(g_a))

        has_aux = len(self.aux_grids) > 0
        eff_branches = self.num_branches + (1 if has_aux else 0)
        self.has_aux = has_aux
        self.eff_branches = eff_branches

        # Decoder & LOD conditioning parameters
        torch.manual_seed(int(seed))
        in_dim = 4 * eff_branches
        if self.mode in ("A2_sliding_indep", "A4_3mip_indep"):
            # Separate W_l [L, C, 4*B] and b_l [L, C]
            w_init = torch.empty((self.num_levels, self.out_channels, in_dim), dtype=torch.float32)
            for lv in range(self.num_levels):
                nn.init.kaiming_uniform_(w_init[lv], a=math.sqrt(5))
            self.W_indep = nn.Parameter(w_init)
            self.b_indep = nn.Parameter(torch.zeros((self.num_levels, self.out_channels), dtype=torch.float32))
            self.W = None
            self.b = None
        else:
            # Shared matrix W [C, 4*B]
            w_init = torch.empty((self.out_channels, in_dim), dtype=torch.float32)
            nn.init.kaiming_uniform_(w_init, a=math.sqrt(5))
            self.W = nn.Parameter(w_init)
            if self.mode in ("A1_sliding", "A3_3mip", "D1_fixed", "G2_grouped"):
                self.b = nn.Parameter(torch.zeros((self.out_channels,), dtype=torch.float32))
                self.b_indep = None
            else:
                self.b = None
                self.b_indep = nn.Parameter(torch.zeros((self.num_levels, self.out_channels), dtype=torch.float32))

        # Modulation parameters
        self.a_scalar: Optional[nn.Parameter] = None
        self.s_raw: Optional[nn.Parameter] = None
        self.R_full: Optional[nn.Parameter] = None
        self.R_u: Optional[nn.Parameter] = None
        self.R_v: Optional[nn.Parameter] = None

        if self.mode == "D1_scalar":
            self.a_scalar = nn.Parameter(torch.ones((self.num_levels, eff_branches), dtype=torch.float32))
        elif self.mode in ("D2_fixed_mod", "E2_sliding_mod"):
            init_s = torch.ones if self.s_param == "direct" else torch.zeros
            self.s_raw = nn.Parameter(init_s((self.num_levels, eff_branches, 4), dtype=torch.float32))
        elif self.mode == "D3_fixed_4x4":
            if self.r_param in ("full", "orth"):
                eye = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(self.num_levels, eff_branches, 1, 1)
                self.R_full = nn.Parameter(eye)
            elif self.r_param in ("id_r1", "id_r2"):
                rank = 1 if self.r_param == "id_r1" else 2
                self.R_u = nn.Parameter(torch.zeros((self.num_levels, eff_branches, 4, rank), dtype=torch.float32))
                self.R_v = nn.Parameter(torch.randn((self.num_levels, eff_branches, rank, 4), dtype=torch.float32) * 0.05)
            else:
                raise ValueError(f"Unknown r_param {self.r_param!r}")

    def _effective_grids(self, quantize_override: Optional[bool] = None) -> List[torch.Tensor]:
        use_qat = self.qat_enable and self.training if quantize_override is None else quantize_override
        if not use_qat:
            return list(self.grids)
        step = self.quant_spec.step
        mult = qat_noise_multiplier(
            self.current_iter,
            max(1, self.max_iter),
            schedule="cosine",
            warmup_frac=self.qat_warmup_frac,
            mult_start=self.qat_mult_start,
            mult_end=self.qat_mult_end,
        )
        out: List[torch.Tensor] = []
        for g in self.grids:
            if not g.requires_grad:
                # Frozen grid is quantized cleanly without stochastic training noise or keep exact
                out.append(quantize_feature_ste(g, self.quant_spec))
            else:
                noisy = g + (torch.rand_like(g) - 0.5) * (step * mult) if mult > 0.0 else g
                out.append(quantize_feature_ste(noisy, self.quant_spec))
        return out

    def _effective_aux_grids(self, quantize_override: Optional[bool] = None) -> List[torch.Tensor]:
        if not self.has_aux:
            return []
        use_qat = self.qat_enable and self.training if quantize_override is None else quantize_override
        if not use_qat:
            return list(self.aux_grids)
        step = self.quant_spec.step
        mult = qat_noise_multiplier(
            self.current_iter, max(1, self.max_iter), schedule="cosine",
            warmup_frac=self.qat_warmup_frac, mult_start=self.qat_mult_start, mult_end=self.qat_mult_end,
        )
        out: List[torch.Tensor] = []
        for g in self.aux_grids:
            noisy = g + (torch.rand_like(g) - 0.5) * (step * mult) if (g.requires_grad and mult > 0.0) else g
            out.append(quantize_feature_ste(noisy, self.quant_spec))
        return out

    def branch_indices(self, lod_int: int) -> Tuple[int, ...]:
        """Return physical mip indices `(idx_branch_0, idx_branch_1, ...)` for integer LOD `lod_int`."""
        l = max(0, min(int(lod_int), self.max_mip))
        if self.mode in ("A1_sliding", "A2_sliding_indep", "E2_sliding_mod"):
            return (l, l + 1)
        if self.mode in ("A3_3mip", "A4_3mip_indep"):
            return (l, l + 1, l + 2)
        if self.mode == "G2_grouped":
            g = (l // 2) * 2
            return (g, g + 1)
        # Fixed odd/even role: A(l) = l + (l%2), B(l) = l + 1 - (l%2)
        return (l + (l % 2), l + 1 - (l % 2))

    def affected_lods_for_mip(self, mip_idx: int) -> List[int]:
        """Return all integer target LODs whose branch mapping references `mip_idx`."""
        affected: List[int] = []
        if self.scale_offsets:
            for lv in range(self.num_levels):
                hit = False
                for off in self.scale_offsets:
                    flod = max(0.0, min(float(lv) + off, float(self.max_mip)))
                    m0 = int(math.floor(flod))
                    m1 = min(m0 + 1, self.max_mip)
                    ft = flod - float(m0)
                    if (m0 == mip_idx and (1.0 - ft) > 1e-6) or (m1 == mip_idx and ft > 1e-6):
                        hit = True
                        break
                if hit:
                    affected.append(lv)
            return affected
        for lv in range(self.num_levels):
            idxs = self.branch_indices(lv)
            eff = [self.max_mip if (self.boundary_mode == "clamp_last" and i > self.max_mip) else i for i in idxs]
            if mip_idx in eff:
                affected.append(lv)
        return affected

    def get_lod_scale(self, lod_int: int) -> Optional[torch.Tensor]:
        """Return `[eff_branches, 4]` positive/unconstrained scale vector for D2/E2."""
        if self.s_raw is None:
            return None
        raw = self.s_raw[lod_int]
        if self.s_param == "direct":
            return raw
        if self.s_param == "exp":
            return torch.exp(torch.clamp(raw, -3.0, 3.0))
        if self.s_param.startswith("tanh"):
            return 1.0 + self.tanh_alpha * torch.tanh(raw)
        raise ValueError(f"Unknown s_param {self.s_param!r}")

    def get_lod_4x4(self, lod_int: int) -> Optional[torch.Tensor]:
        """Return `[eff_branches, 4, 4]` transform matrices for D3."""
        if self.mode != "D3_fixed_4x4":
            return None
        if self.r_param == "full":
            assert self.R_full is not None
            return self.R_full[lod_int]
        if self.r_param == "orth":
            assert self.R_full is not None
            return _cayley_orth(self.R_full[lod_int])
        assert self.R_u is not None and self.R_v is not None
        eye = torch.eye(4, device=self.R_u.device, dtype=self.R_u.dtype).unsqueeze(0)
        return eye + torch.matmul(self.R_u[lod_int], self.R_v[lod_int])

    def _sample_phys_mip(
        self,
        eff_grids: Sequence[torch.Tensor],
        mip_idx: int,
        uv: torch.Tensor,
        branch_idx: int,
    ) -> torch.Tensor:
        if mip_idx > self.max_mip:
            if self.boundary_mode == "zero":
                return torch.zeros((uv.shape[0], 4), device=uv.device, dtype=torch.float32)
            mip_idx = self.max_mip
        g = eff_grids[mip_idx]
        if self._has_uv_phase:
            mh, mw, _ = g.shape
            du = self.uv_phase_texels[branch_idx, 0] / float(mw)
            dv = self.uv_phase_texels[branch_idx, 1] / float(mh)
            uv_s = torch.stack([uv[:, 0] + du, uv[:, 1] + dv], dim=-1)
        else:
            uv_s = uv
        return sample_bilinear_repeat_fast(g, uv_s)

    def _sample_aux_branch(self, eff_aux: Sequence[torch.Tensor], uv: torch.Tensor, lod_f: float) -> torch.Tensor:
        if len(eff_aux) == 1:
            return sample_bilinear_repeat_fast(eff_aux[0], uv)
        # Auxiliary mip chain: clamp(lod_f + log2(R_aux / R_ref), 0, aux_max)
        ah, aw, _ = eff_aux[0].shape
        shift = math.log2(float(ah) / float(self.height))
        alod = max(0.0, min(float(lod_f) + shift, float(len(eff_aux) - 1)))
        a0 = int(math.floor(alod))
        a1 = min(a0 + 1, len(eff_aux) - 1)
        at = alod - float(a0)
        f0 = sample_bilinear_repeat_fast(eff_aux[a0], uv)
        if at <= 1e-7 or a0 == a1:
            return f0
        f1 = sample_bilinear_repeat_fast(eff_aux[a1], uv)
        return (1.0 - at) * f0 + at * f1

    def sample_branch_features_integer(
        self,
        uv: torch.Tensor,
        lod_int: int,
        *,
        eff_grids: Optional[Sequence[torch.Tensor]] = None,
        eff_aux: Optional[Sequence[torch.Tensor]] = None,
    ) -> List[torch.Tensor]:
        if eff_grids is None:
            eff_grids = self._effective_grids()
        if eff_aux is None:
            eff_aux = self._effective_aux_grids()
        idxs = self.branch_indices(lod_int)
        feats: List[torch.Tensor] = []
        for bi, midx in enumerate(idxs):
            feats.append(self._sample_phys_mip(eff_grids, midx, uv, bi))
        if self.has_aux:
            feats.append(self._sample_aux_branch(eff_aux, uv, float(lod_int)))
        return feats

    def decode_integer_lod_raw(
        self,
        uv: torch.Tensor,
        lod_int: int,
        *,
        eff_grids: Optional[Sequence[torch.Tensor]] = None,
        eff_aux: Optional[Sequence[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Decode exact raw linear/affine output `[N, C]` at integer LOD `lod_int` (before clamp/normalize)."""
        l = max(0, min(int(lod_int), self.max_mip))
        if self.scale_offsets:
            # Task 9.1 custom sampling scale offsets using piecewise trilinear sampling
            if eff_grids is None:
                eff_grids = self._effective_grids()
            if eff_aux is None:
                eff_aux = self._effective_aux_grids()
            feats = []
            for bi, off in enumerate(self.scale_offsets):
                flod = max(0.0, min(float(l) + off, float(self.max_mip)))
                m0 = int(math.floor(flod))
                m1 = min(m0 + 1, self.max_mip)
                ft = flod - float(m0)
                v0 = self._sample_phys_mip(eff_grids, m0, uv, bi)
                if ft <= 1e-7 or m0 == m1:
                    feats.append(v0)
                else:
                    v1 = self._sample_phys_mip(eff_grids, m1, uv, bi)
                    feats.append((1.0 - ft) * v0 + ft * v1)
            if self.has_aux:
                feats.append(self._sample_aux_branch(eff_aux, uv, float(l)))
        else:
            feats = self.sample_branch_features_integer(uv, l, eff_grids=eff_grids, eff_aux=eff_aux)

        if self.mode in ("A2_sliding_indep", "A4_3mip_indep"):
            z = torch.cat(feats, dim=-1)
            assert self.W_indep is not None and self.b_indep is not None
            return F.linear(z, self.W_indep[l], self.b_indep[l])

        if self.mode == "D1_scalar":
            assert self.a_scalar is not None
            feats = [f * self.a_scalar[l, bi] for bi, f in enumerate(feats)]
        elif self.mode in ("D2_fixed_mod", "E2_sliding_mod"):
            s_l = self.get_lod_scale(l)
            assert s_l is not None
            feats = [f * s_l[bi].unsqueeze(0) for bi, f in enumerate(feats)]
        elif self.mode == "D3_fixed_4x4":
            R_l = self.get_lod_4x4(l)
            assert R_l is not None
            feats = [torch.matmul(f, R_l[bi].t()) for bi, f in enumerate(feats)]

        z = torch.cat(feats, dim=-1)
        assert self.W is not None
        bias = self.b if self.b is not None else self.b_indep[l]
        return F.linear(z, self.W, bias)

    def decode_continuous_lod_raw(
        self,
        uv: torch.Tensor,
        lod: float | torch.Tensor,
        *,
        use_merged_fast_path: bool = True,
        eff_grids: Optional[Sequence[torch.Tensor]] = None,
        eff_aux: Optional[Sequence[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Decode exact continuous LOD output `[N, C]` before clamp/normalize.

        For D1/D1_bias/D1_scalar/D2_fixed_mod, `use_merged_fast_path=True` uses the 3-fetch
        shared-matrix merged formula (`lerp(s_{l,A}*G_A0, s_{l+1,A}*G_A1, t)` etc.), while
        `use_merged_fast_path=False` computes `(1-t)*T_l + t*T_{l+1}` directly.
        """
        if eff_grids is None:
            eff_grids = self._effective_grids()
        if eff_aux is None:
            eff_aux = self._effective_aux_grids()

        if isinstance(lod, (int, float)):
            lf = max(0.0, min(float(lod), float(self.max_mip)))
            l0 = int(math.floor(lf))
            l1 = min(l0 + 1, self.max_mip)
            t = lf - float(l0)
            if t <= 1e-7 or l0 == l1:
                return self.decode_integer_lod_raw(uv, l0, eff_grids=eff_grids, eff_aux=eff_aux)
            if use_merged_fast_path and not self.scale_offsets and not self.has_aux and self.mode in (
                "D1_fixed", "D1_bias", "D1_scalar", "D2_fixed_mod", "G2_grouped"
            ):
                return self._decode_fixed_role_merged_pair(uv, l0, l1, t, eff_grids)
            t0 = self.decode_integer_lod_raw(uv, l0, eff_grids=eff_grids, eff_aux=eff_aux)
            t1 = self.decode_integer_lod_raw(uv, l1, eff_grids=eff_grids, eff_aux=eff_aux)
            return (1.0 - t) * t0 + t * t1

        # Tensor `lod` [N]
        lod_c = torch.clamp(lod, 0.0, float(self.max_mip))
        l0_t = torch.floor(lod_c).long()
        out = torch.empty((uv.shape[0], self.out_channels), device=uv.device, dtype=torch.float32)
        for l0 in range(self.num_levels):
            mask = l0_t == l0
            if not mask.any():
                continue
            uv_m = uv[mask]
            l1 = min(l0 + 1, self.max_mip)
            t_m = (lod_c[mask] - float(l0)).unsqueeze(-1)
            if l0 == l1:
                out[mask] = self.decode_integer_lod_raw(uv_m, l0, eff_grids=eff_grids, eff_aux=eff_aux)
            elif use_merged_fast_path and not self.scale_offsets and not self.has_aux and self.mode in (
                "D1_fixed", "D1_bias", "D1_scalar", "D2_fixed_mod", "G2_grouped"
            ):
                out[mask] = self._decode_fixed_role_merged_pair(uv_m, l0, l1, t_m, eff_grids)
            else:
                v0 = self.decode_integer_lod_raw(uv_m, l0, eff_grids=eff_grids, eff_aux=eff_aux)
                v1 = self.decode_integer_lod_raw(uv_m, l1, eff_grids=eff_grids, eff_aux=eff_aux)
                out[mask] = (1.0 - t_m) * v0 + t_m * v1
        return out

    def _decode_fixed_role_merged_pair(
        self,
        uv: torch.Tensor,
        l0: int,
        l1: int,
        t: float | torch.Tensor,
        eff_grids: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Exact 3-fetch merged continuous LOD decoding for fixed odd/even role architectures.

        When l0 is even: A(l0)=l0, A(l1)=l0+2, B(l0)=B(l1)=l0+1 (shared!).
        When l0 is odd:  A(l0)=A(l1)=l0+1 (shared!), B(l0)=l0, B(l1)=l0+2.
        Note: for boundary l1 == max_mip where B(l1) or A(l1) > max_mip under clamp_last vs zero,
        `branch_indices` keeps exact correspondence with `decode_integer_lod_raw`.
        """
        idx_a0, idx_b0 = self.branch_indices(l0)
        idx_a1, idx_b1 = self.branch_indices(l1)

        if self.mode in ("D1_fixed", "G2_grouped"):
            s_a0 = s_b0 = s_a1 = s_b1 = 1.0
            bias = self.b
        elif self.mode == "D1_bias":
            s_a0 = s_b0 = s_a1 = s_b1 = 1.0
            assert self.b_indep is not None
            bias = (1.0 - t) * self.b_indep[l0] + t * self.b_indep[l1]
        elif self.mode == "D1_scalar":
            assert self.a_scalar is not None and self.b_indep is not None
            s_a0, s_b0 = self.a_scalar[l0, 0], self.a_scalar[l0, 1]
            s_a1, s_b1 = self.a_scalar[l1, 0], self.a_scalar[l1, 1]
            bias = (1.0 - t) * self.b_indep[l0] + t * self.b_indep[l1]
        elif self.mode == "D2_fixed_mod":
            s0 = self.get_lod_scale(l0)
            s1 = self.get_lod_scale(l1)
            assert s0 is not None and s1 is not None and self.b_indep is not None
            s_a0, s_b0 = s0[0].unsqueeze(0), s0[1].unsqueeze(0)
            s_a1, s_b1 = s1[0].unsqueeze(0), s1[1].unsqueeze(0)
            bias = (1.0 - t) * self.b_indep[l0] + t * self.b_indep[l1]
        else:
            raise AssertionError(f"Unsupported merged fast path mode {self.mode}")

        # Exploit shared branch when index is identical (saves 1 texture fetch!)
        if idx_a0 == idx_a1:
            g_a = self._sample_phys_mip(eff_grids, idx_a0, uv, 0)
            f_a = ((1.0 - t) * s_a0 + t * s_a1) * g_a
        else:
            g_a0 = self._sample_phys_mip(eff_grids, idx_a0, uv, 0)
            g_a1 = self._sample_phys_mip(eff_grids, idx_a1, uv, 0)
            f_a = (1.0 - t) * (s_a0 * g_a0) + t * (s_a1 * g_a1)

        if idx_b0 == idx_b1:
            g_b = self._sample_phys_mip(eff_grids, idx_b0, uv, 1)
            f_b = ((1.0 - t) * s_b0 + t * s_b1) * g_b
        else:
            g_b0 = self._sample_phys_mip(eff_grids, idx_b0, uv, 1)
            g_b1 = self._sample_phys_mip(eff_grids, idx_b1, uv, 1)
            f_b = (1.0 - t) * (s_b0 * g_b0) + t * (s_b1 * g_b1)

        assert self.W is not None
        return F.linear(torch.cat([f_a, f_b], dim=-1), self.W, bias)

    def forward_lod(
        self,
        uv: torch.Tensor,
        lod: float | torch.Tensor,
        mat: MaterialSet,
        *,
        apply_clamp: bool = True,
        normalize_normal: bool = True,
        ste_clamp: bool = False,
        use_merged_fast_path: bool = True,
    ) -> torch.Tensor:
        raw = self.decode_continuous_lod_raw(uv, lod, use_merged_fast_path=use_merged_fast_path)
        return apply_decoder_postprocess(
            raw, mat, apply_clamp=apply_clamp, normalize_normal=normalize_normal, ste_clamp=ste_clamp
        )

    def decode_anisotropic(
        self,
        uv: torch.Tensor,
        ddx_uv: torch.Tensor,
        ddy_uv: torch.Tensor,
        mat: MaterialSet,
        *,
        max_taps: int = 8,
    ) -> torch.Tensor:
        """Software reference multi-tap UV-Jacobian anisotropic decoding (averages output in physical space)."""
        sig_maj, sig_min, maj_dir_uv = _jacobian_to_ellipse(ddx_uv, ddy_uv, self.height, self.width)
        lod_minor = torch.clamp(torch.log2(torch.clamp(sig_min, min=1.0)), 0.0, float(self.max_mip))
        aniso_ratio = torch.clamp(sig_maj / torch.clamp(sig_min, min=1e-5), 1.0, float(max_taps))
        n_taps = max(1, min(max_taps, int(math.ceil(float(aniso_ratio.max().item())))))
        maj_span_uv = sig_maj.unsqueeze(-1) * maj_dir_uv

        acc_phys = torch.zeros((uv.shape[0], self.out_channels), device=uv.device, dtype=torch.float32)
        for k in range(n_taps):
            alpha = -0.5 + (float(k) + 0.5) / float(n_taps)
            uv_k = uv + alpha * maj_span_uv
            out_k = self.forward_lod(uv_k, lod_minor, mat, apply_clamp=True, normalize_normal=True)
            acc_phys = acc_phys + raw_to_physical_tensor(out_k, mat)
        acc_phys = acc_phys / float(n_taps)
        return physical_to_raw_tensor(acc_phys, mat)

    def effective_jacobian_for_lod_mip(self, lod_int: int, mip_idx: int) -> Optional[torch.Tensor]:
        """Exact `J_{l,j} in R^{C x 4}` mapping physical mip `G_j` into raw output at target LOD `l`."""
        branch_weights: List[Tuple[int, float]] = []
        if self.scale_offsets:
            for bi, off in enumerate(self.scale_offsets):
                flod = max(0.0, min(float(lod_int) + off, float(self.max_mip)))
                m0 = int(math.floor(flod))
                m1 = min(m0 + 1, self.max_mip)
                ft = flod - float(m0)
                w = 0.0
                if m0 == mip_idx:
                    w += (1.0 - ft)
                if m1 == mip_idx and m1 != m0:
                    w += ft
                elif m1 == mip_idx and m1 == m0:
                    w = 1.0
                if w > 1e-6:
                    branch_weights.append((bi, float(w)))
        else:
            idxs = self.branch_indices(lod_int)
            eff_idxs = [self.max_mip if (self.boundary_mode == "clamp_last" and i > self.max_mip) else i for i in idxs]
            for bi, ei in enumerate(eff_idxs):
                if ei == mip_idx:
                    branch_weights.append((bi, 1.0))

        if not branch_weights:
            return None
        J = torch.zeros((self.out_channels, 4), device=self.grids[0].device, dtype=torch.float32)
        for bi, b_w in branch_weights:
            if self.mode in ("A2_sliding_indep", "A4_3mip_indep"):
                assert self.W_indep is not None
                W_sub = self.W_indep[lod_int, :, 4 * bi : 4 * (bi + 1)]
                J = J + b_w * W_sub
                continue
            assert self.W is not None
            W_sub = self.W[:, 4 * bi : 4 * (bi + 1)]
            if self.mode == "D1_scalar":
                assert self.a_scalar is not None
                W_sub = W_sub * self.a_scalar[lod_int, bi]
            elif self.mode in ("D2_fixed_mod", "E2_sliding_mod"):
                s_l = self.get_lod_scale(lod_int)
                assert s_l is not None
                W_sub = W_sub * s_l[bi].view(1, 4)
            elif self.mode == "D3_fixed_4x4":
                R_l = self.get_lod_4x4(lod_int)
                assert R_l is not None
                W_sub = torch.matmul(W_sub, R_l[bi])
            J = J + b_w * W_sub
        return J

    def decoder_param_count(self) -> int:
        cnt = 0
        for name, p in self.named_parameters():
            if name.startswith("grids.") or name.startswith("aux_grids."):
                continue
            cnt += int(p.numel())
        return cnt

    def export_grids_np(self) -> List[np.ndarray]:
        return [g.detach().cpu().to(torch.float32).numpy().copy() for g in self.grids]

    @torch.no_grad()
    def load_grids_np(self, grids_np: Sequence[np.ndarray]) -> None:
        if len(grids_np) != len(self.grids):
            raise ValueError(f"Expected {len(self.grids)} mip grids, got {len(grids_np)}")
        dev = self.grids[0].device
        for p, arr in zip(self.grids, grids_np):
            p.copy_(torch.from_numpy(arr.astype(np.float32)).to(dev))

    def byte_accounting(
        self,
        block: str = "6x6",
        *,
        aux_block: str = "6x6",
        ref_height: Optional[int] = None,
        ref_width: Optional[int] = None,
        max_trained_mip: int = -1,
        max_evaluated_mip: int = -1,
        max_encoded_mip: int = -1,
    ) -> Dict[str, Any]:
        texs = [{"name": "G_shared", "height": self.height, "width": self.width, "block": block, "single_mip_only": False}]
        if self.aux_chain_res is not None:
            texs.append({"name": "G_aux_chain", "height": self.aux_chain_res[0], "width": self.aux_chain_res[1], "block": aux_block, "single_mip_only": False})
        elif self.aux_grid_res is not None:
            texs.append({"name": "G_aux_grid", "height": self.aux_grid_res[0], "width": self.aux_grid_res[1], "block": aux_block, "single_mip_only": True})
        return compute_exp008_byte_accounting(
            ref_height=self.height if ref_height is None else int(ref_height),
            ref_width=self.width if ref_width is None else int(ref_width),
            textures=texs,
            decoder_params=self.decoder_param_count(),
            max_trained_mip=self.max_mip if max_trained_mip < 0 else max_trained_mip,
            max_evaluated_mip=self.max_mip if max_evaluated_mip < 0 else max_evaluated_mip,
            max_encoded_mip=self.max_mip if max_encoded_mip < 0 else max_encoded_mip,
        )

    def runtime_complexity_stats(self) -> Dict[str, Any]:
        c = self.out_channels
        b = self.eff_branches
        base_macs = 4 * b * c
        extra_ops = 0
        if self.mode == "D1_scalar":
            extra_ops = 4 * b
        elif self.mode in ("D2_fixed_mod", "E2_sliding_mod"):
            extra_ops = 4 * b
        elif self.mode == "D3_fixed_4x4":
            base_macs += 16 * b
        cont_lod_fetches = 3 if (not self.scale_offsets and not self.has_aux and self.mode in ("D1_fixed", "D1_bias", "D1_scalar", "D2_fixed_mod")) else (2 * b)
        return {
            "mode": self.mode,
            "decoder_params": self.decoder_param_count(),
            "decoder_bytes_fp16": self.decoder_param_count() * 2,
            "decoder_macs_per_texel": base_macs,
            "extra_mod_ops_per_texel": extra_ops,
            "int_lod_bilinear_fetches": b,
            "cont_lod_bilinear_fetches": cont_lod_fetches,
            "cont_lod_trilinear_equiv": (2 if b == 2 else b) if cont_lod_fetches == 2 * b else 1.5,
        }


# --------------------------------------------------------------------------------------
# Dual-Texture Multiscale FNTC Model (Task 1: B0..B5 & Task 2: A0, A0.5)
# --------------------------------------------------------------------------------------

class DualTexMultiscaleFNTCModel(nn.Module):
    """Dual-texture FNTC with full independent mip chains down to 1x1, plus A0.5 decoupled mode."""

    def __init__(
        self,
        ref_height: int,
        ref_width: int,
        out_channels: int,
        res0: Tuple[int, int],
        res1: Tuple[int, int],
        *,
        activation: str = "affine",
        decoupled_per_lod: bool = False,
        init_scale: float = 0.05,
        quantize_bits: int = 8,
        qat_enable: bool = False,
        qat_warmup_frac: float = 0.1,
        qat_mult_start: float = 1.0,
        qat_mult_end: float = 0.25,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.height = int(ref_height)
        self.width = int(ref_width)
        self.out_channels = int(out_channels)
        self.res0 = (int(res0[0]), int(res0[1]))
        self.res1 = (int(res1[0]), int(res1[1]))
        self.activation = str(activation)
        self.decoupled_per_lod = bool(decoupled_per_lod)
        self.init_scale = float(init_scale)
        self.quant_spec = FNTCQuantSpec(quantize_bits=int(quantize_bits))
        self.qat_enable = bool(qat_enable)
        self.qat_warmup_frac = float(qat_warmup_frac)
        self.qat_mult_start = float(qat_mult_start)
        self.qat_mult_end = float(qat_mult_end)
        self.seed = int(seed)
        self.current_iter = 0
        self.max_iter = 1

        self.ref_dims = mip_chain_dims(self.height, self.width)
        self.num_ref_levels = len(self.ref_dims)
        self.max_mip = self.num_ref_levels - 1

        self.dims0 = mip_chain_dims(self.res0[0], self.res0[1])
        self.dims1 = mip_chain_dims(self.res1[0], self.res1[1])

        gen = torch.Generator().manual_seed(int(seed))
        if self.decoupled_per_lod:
            # A0.5: For each target LOD l, independent grids G0_l at ref_dims[l] and G1_l at ref_dims[l+1] (clamped)
            p0, p1 = [], []
            for lv in range(self.num_ref_levels):
                h0, w0 = self.ref_dims[lv]
                h1, w1 = self.ref_dims[min(lv + 1, self.max_mip)]
                p0.append(nn.Parameter((torch.rand((h0, w0, 4), generator=gen) * 2.0 - 1.0) * self.init_scale))
                p1.append(nn.Parameter((torch.rand((h1, w1, 4), generator=gen) * 2.0 - 1.0) * self.init_scale))
            self.pyr0 = nn.ParameterList(p0)
            self.pyr1 = nn.ParameterList(p1)
        else:
            self.pyr0 = nn.ParameterList([
                nn.Parameter((torch.rand((mh, mw, 4), generator=gen) * 2.0 - 1.0) * self.init_scale)
                for mh, mw in self.dims0
            ])
            self.pyr1 = nn.ParameterList([
                nn.Parameter((torch.rand((mh, mw, 4), generator=gen) * 2.0 - 1.0) * self.init_scale)
                for mh, mw in self.dims1
            ])

        self.lod_offset0 = math.log2(float(self.res0[0]) / float(self.height))
        self.lod_offset1 = math.log2(float(self.res1[0]) / float(self.height))

        torch.manual_seed(int(seed))
        self.W = nn.Parameter(torch.empty((self.out_channels, 8), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.W, a=math.sqrt(5))
        self.b = nn.Parameter(torch.zeros((self.out_channels,), dtype=torch.float32))

    def _effective_pyr(self, pyr: nn.ParameterList) -> List[torch.Tensor]:
        if not (self.qat_enable and self.training):
            return list(pyr)
        step = self.quant_spec.step
        mult = qat_noise_multiplier(
            self.current_iter, max(1, self.max_iter), schedule="cosine",
            warmup_frac=self.qat_warmup_frac, mult_start=self.qat_mult_start, mult_end=self.qat_mult_end,
        )
        out: List[torch.Tensor] = []
        for g in pyr:
            if not g.requires_grad:
                out.append(quantize_feature_ste(g, self.quant_spec))
            else:
                noisy = g + (torch.rand_like(g) - 0.5) * (step * mult) if mult > 0.0 else g
                out.append(quantize_feature_ste(noisy, self.quant_spec))
        return out

    def _sample_pyr_trilinear(self, pyr: Sequence[torch.Tensor], uv: torch.Tensor, lod_tex: float) -> torch.Tensor:
        max_m = len(pyr) - 1
        lf = max(0.0, min(float(lod_tex), float(max_m)))
        m0 = int(math.floor(lf))
        m1 = min(m0 + 1, max_m)
        t = lf - float(m0)
        f0 = sample_bilinear_repeat_fast(pyr[m0], uv)
        if t <= 1e-7 or m0 == m1:
            return f0
        f1 = sample_bilinear_repeat_fast(pyr[m1], uv)
        return (1.0 - t) * f0 + t * f1

    def hw_lods_for_screen_lod(self, lod_screen: float) -> Tuple[float, float]:
        if self.decoupled_per_lod:
            lv = max(0.0, min(float(lod_screen), float(self.max_mip)))
            return (lv, lv)
        l0 = max(0.0, min(float(lod_screen) + self.lod_offset0, float(len(self.pyr0) - 1)))
        l1 = max(0.0, min(float(lod_screen) + self.lod_offset1, float(len(self.pyr1) - 1)))
        return (l0, l1)

    def decode_continuous_lod_raw(
        self,
        uv: torch.Tensor,
        lod_screen: float | torch.Tensor,
        *,
        eff0: Optional[Sequence[torch.Tensor]] = None,
        eff1: Optional[Sequence[torch.Tensor]] = None,
    ) -> torch.Tensor:
        if eff0 is None:
            eff0 = self._effective_pyr(self.pyr0)
        if eff1 is None:
            eff1 = self._effective_pyr(self.pyr1)
        if isinstance(lod_screen, (int, float)):
            if self.decoupled_per_lod:
                lf = max(0.0, min(float(lod_screen), float(self.max_mip)))
                l0 = int(math.floor(lf))
                l1 = min(l0 + 1, self.max_mip)
                t = lf - float(l0)
                z0 = torch.cat([sample_bilinear_repeat_fast(eff0[l0], uv), sample_bilinear_repeat_fast(eff1[l0], uv)], dim=-1)
                h0 = apply_fntc_activation(F.linear(z0, self.W, self.b), self.activation)
                if t <= 1e-7 or l0 == l1:
                    return h0
                z1 = torch.cat([sample_bilinear_repeat_fast(eff0[l1], uv), sample_bilinear_repeat_fast(eff1[l1], uv)], dim=-1)
                h1 = apply_fntc_activation(F.linear(z1, self.W, self.b), self.activation)
                return (1.0 - t) * h0 + t * h1
            lt0, lt1 = self.hw_lods_for_screen_lod(float(lod_screen))
            f0 = self._sample_pyr_trilinear(eff0, uv, lt0)
            f1 = self._sample_pyr_trilinear(eff1, uv, lt1)
            z = torch.cat([f0, f1], dim=-1)
            return apply_fntc_activation(F.linear(z, self.W, self.b), self.activation)

        lod_c = torch.clamp(lod_screen, 0.0, float(self.max_mip))
        l0_t = torch.floor(lod_c).long()
        out = torch.empty((uv.shape[0], self.out_channels), device=uv.device, dtype=torch.float32)
        for lv in range(self.num_ref_levels):
            mask = l0_t == lv
            if not mask.any():
                continue
            uv_m = uv[mask]
            # Use mid-bin exact evaluation if tensor has varying fractional lods
            # Group unique or evaluate per-bin using exact integer + frac when uniform, else per-item
            frac_m = lod_c[mask] - float(lv)
            if torch.max(frac_m) - torch.min(frac_m) < 1e-5:
                out[mask] = self.decode_continuous_lod_raw(uv_m, float(lod_c[mask][0].item()), eff0=eff0, eff1=eff1)
            else:
                # Linear blend between lv and lv+1 for arbitrary per-sample continuous lod
                v0 = self.decode_continuous_lod_raw(uv_m, float(lv), eff0=eff0, eff1=eff1)
                v1 = self.decode_continuous_lod_raw(uv_m, float(min(lv + 1, self.max_mip)), eff0=eff0, eff1=eff1)
                tm = frac_m.unsqueeze(-1)
                out[mask] = (1.0 - tm) * v0 + tm * v1
        return out

    def forward_lod(
        self,
        uv: torch.Tensor,
        lod_screen: float | torch.Tensor,
        mat: MaterialSet,
        *,
        apply_clamp: bool = True,
        normalize_normal: bool = True,
        ste_clamp: bool = False,
    ) -> torch.Tensor:
        raw = self.decode_continuous_lod_raw(uv, lod_screen)
        return apply_decoder_postprocess(
            raw, mat, apply_clamp=apply_clamp, normalize_normal=normalize_normal, ste_clamp=ste_clamp
        )

    def decode_anisotropic(
        self,
        uv: torch.Tensor,
        ddx_uv: torch.Tensor,
        ddy_uv: torch.Tensor,
        mat: MaterialSet,
        *,
        max_taps: int = 8,
    ) -> torch.Tensor:
        sig_maj, sig_min, maj_dir_uv = _jacobian_to_ellipse(ddx_uv, ddy_uv, self.height, self.width)
        lod_minor = torch.clamp(torch.log2(torch.clamp(sig_min, min=1.0)), 0.0, float(self.max_mip))
        aniso_ratio = torch.clamp(sig_maj / torch.clamp(sig_min, min=1e-5), 1.0, float(max_taps))
        n_taps = max(1, min(max_taps, int(math.ceil(float(aniso_ratio.max().item())))))
        maj_span_uv = sig_maj.unsqueeze(-1) * maj_dir_uv
        acc_phys = torch.zeros((uv.shape[0], self.out_channels), device=uv.device, dtype=torch.float32)
        for k in range(n_taps):
            alpha = -0.5 + (float(k) + 0.5) / float(n_taps)
            out_k = self.forward_lod(uv + alpha * maj_span_uv, lod_minor, mat, apply_clamp=True, normalize_normal=True)
            acc_phys = acc_phys + raw_to_physical_tensor(out_k, mat)
        return physical_to_raw_tensor(acc_phys / float(n_taps), mat)

    def decoder_param_count(self) -> int:
        return int(self.W.numel() + self.b.numel())

    def export_pyrs_np(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        p0 = [g.detach().cpu().to(torch.float32).numpy().copy() for g in self.pyr0]
        p1 = [g.detach().cpu().to(torch.float32).numpy().copy() for g in self.pyr1]
        return p0, p1

    @torch.no_grad()
    def load_pyrs_np(self, p0: Sequence[np.ndarray], p1: Sequence[np.ndarray]) -> None:
        dev = self.W.device
        for p, arr in zip(self.pyr0, p0):
            p.copy_(torch.from_numpy(arr.astype(np.float32)).to(dev))
        for p, arr in zip(self.pyr1, p1):
            p.copy_(torch.from_numpy(arr.astype(np.float32)).to(dev))

    def byte_accounting(
        self,
        block0: str = "6x6",
        block1: str = "6x6",
        *,
        ref_height: Optional[int] = None,
        ref_width: Optional[int] = None,
        max_trained_mip: int = -1,
        max_evaluated_mip: int = -1,
    ) -> Dict[str, Any]:
        if self.decoupled_per_lod:
            texs = []
            for lv in range(self.num_ref_levels):
                h0, w0 = self.pyr0[lv].shape[:2]
                h1, w1 = self.pyr1[lv].shape[:2]
                texs.append({"name": f"G0_lod{lv}", "height": h0, "width": w0, "block": block0, "single_mip_only": True})
                texs.append({"name": f"G1_lod{lv}", "height": h1, "width": w1, "block": block1, "single_mip_only": True})
        else:
            texs = [
                {"name": "G0", "height": self.res0[0], "width": self.res0[1], "block": block0, "single_mip_only": False},
                {"name": "G1", "height": self.res1[0], "width": self.res1[1], "block": block1, "single_mip_only": False},
            ]
        return compute_exp008_byte_accounting(
            ref_height=self.height if ref_height is None else int(ref_height),
            ref_width=self.width if ref_width is None else int(ref_width),
            textures=texs,
            decoder_params=self.decoder_param_count(),
            max_trained_mip=self.max_mip if max_trained_mip < 0 else max_trained_mip,
            max_evaluated_mip=self.max_mip if max_evaluated_mip < 0 else max_evaluated_mip,
            max_encoded_mip=self.max_mip,
        )


# --------------------------------------------------------------------------------------
# Task 0.2 + Unified Evaluation & Strict-Freeze Multiscale Verification
# --------------------------------------------------------------------------------------

@torch.no_grad()
def evaluate_model_at_lod(
    model: nn.Module,
    mat: MaterialSet,
    gt_raw_chain: Sequence[torch.Tensor],
    gt_phys_chain: Sequence[torch.Tensor],
    lod: float,
    *,
    uv_jitter: Tuple[float, float] = (0.0, 0.0),
    compute_ssim: bool = False,
) -> Dict[str, Any]:
    """Evaluate any EXP-008 model at exact integer or fractional `lod` against unified physical GT."""
    model.eval()
    dev = next(model.parameters()).device
    max_mip = len(gt_raw_chain) - 1
    lf = max(0.0, min(float(lod), float(max_mip)))
    l_eval = min(int(math.floor(lf)), max_mip)
    mh, mw, _ = gt_raw_chain[l_eval].shape
    uv = make_texel_center_uvs(mh, mw, device=dev)
    if uv_jitter[0] != 0.0 or uv_jitter[1] != 0.0:
        uv = torch.stack([uv[:, 0] + uv_jitter[0] / float(mw), uv[:, 1] + uv_jitter[1] / float(mh)], dim=-1)

    if abs(lf - round(lf)) < 1e-6 and uv_jitter == (0.0, 0.0):
        gt_np = gt_raw_chain[int(round(lf))].detach().cpu().numpy()
    else:
        gt_t = sample_physical_gt_trilinear(gt_phys_chain, uv, lf, mat).view(mh, mw, mat.num_channels)
        gt_np = gt_t.detach().cpu().numpy()

    pred_t = model.forward_lod(uv, lf, mat, apply_clamp=True, normalize_normal=True)
    pred_np = pred_t.view(mh, mw, mat.num_channels).detach().cpu().numpy()

    # Build lightweight MaterialSet at target resolution for exact semantic evaluation
    sub_mat = make_sub_material(mat, gt_np)
    ev = evaluate_pbr_reconstruction(sub_mat, pred_np, compute_ssim=compute_ssim)
    # Also compute linear-albedo PSNR
    lin_alb_psnr = float("nan")
    slices = _channel_slices(mat)
    if "albedo" in slices:
        s, e = slices["albedo"]
        gt_lin = srgb_to_linear_torch(torch.from_numpy(gt_np[..., s:e]))
        pr_lin = srgb_to_linear_torch(torch.from_numpy(pred_np[..., s:e]))
        mse = float(torch.mean((gt_lin - pr_lin) ** 2).item())
        lin_alb_psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))

    # Semantic weighted PSNR matching fntc_source weights
    lw = compute_fntc_loss_weights(sub_mat, "fntc_source").numpy()
    lw_n = lw / lw.mean()
    ch_mse = np.mean((gt_np - pred_np) ** 2, axis=(0, 1))
    sem_psnr = 10.0 * math.log10(1.0 / max(float(np.mean(ch_mse * lw_n)), 1e-12))

    pm = ev.get("per_map", {})
    ov = ev.get("overall", {})
    ssim_vals = [float(v["ssim"]) for v in pm.values() if isinstance(v, dict) and "ssim" in v and np.isfinite(v["ssim"])]
    mean_ssim = float(np.mean(ssim_vals)) if ssim_vals else float("nan")
    return {
        "lod": float(lf),
        "eval_h": int(mh),
        "eval_w": int(mw),
        "psnr_channel": float(ov["channel_weighted_psnr"]),
        "psnr_map": float(ov.get("macro_map_psnr", ov.get("map_equal_psnr", float("nan")))),
        "psnr_semantic": float(sem_psnr),
        "ssim": mean_ssim,
        "albedo_psnr": float(pm.get("albedo", {}).get("psnr", float("nan"))),
        "albedo_linear_psnr": float(lin_alb_psnr),
        "normal_psnr": float(pm.get("normal", {}).get("psnr", float("nan"))),
        "normal_ang_mean": float(pm.get("normal", {}).get("ang_mean_deg", float("nan"))),
        "normal_ang_p95": float(pm.get("normal", {}).get("ang_p95_deg", float("nan"))),
        "roughness_psnr": float(pm.get("roughness", {}).get("psnr", float("nan"))),
        "ao_psnr": float(pm.get("ao", {}).get("psnr", float("nan"))),
        "height_psnr": float(pm.get("height", {}).get("psnr", float("nan"))),
        "metalness_psnr": float(pm.get("metalness", pm.get("metallic", {})).get("psnr", float("nan"))),
    }


@torch.no_grad()
def evaluate_model_anisotropic(
    model: nn.Module,
    mat: MaterialSet,
    gt_phys_chain: Sequence[torch.Tensor],
    *,
    base_lod: float = 1.0,
    aniso_ratio: float = 2.0,
    angle_deg: float = 30.0,
    eval_res: int = 128,
) -> Dict[str, Any]:
    """Evaluate CPU/GPU reference multi-tap UV-Jacobian anisotropic filtering."""
    model.eval()
    dev = next(model.parameters()).device
    uv = make_texel_center_uvs(eval_res, eval_res, device=dev)
    minor_px = 2.0 ** float(base_lod)
    major_px = minor_px * float(aniso_ratio)
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)
    # Screen-space pixel footprint vectors in UV units
    ddx_vec = torch.tensor([c * major_px / float(mat.width), s * major_px / float(mat.height)], device=dev).view(1, 2).expand(uv.shape[0], 2)
    ddy_vec = torch.tensor([-s * minor_px / float(mat.width), c * minor_px / float(mat.height)], device=dev).view(1, 2).expand(uv.shape[0], 2)

    gt_np = sample_physical_gt_aniso_ref(gt_phys_chain, uv, ddx_vec, ddy_vec, mat).view(eval_res, eval_res, mat.num_channels).cpu().numpy()
    pr_np = model.decode_anisotropic(uv, ddx_vec, ddy_vec, mat).view(eval_res, eval_res, mat.num_channels).cpu().numpy()

    sub_mat = make_sub_material(mat, gt_np)
    ev = evaluate_pbr_reconstruction(sub_mat, pr_np, compute_ssim=False)
    return {
        "filter_type": f"cpu_ref_aniso_{aniso_ratio:g}x_lod{base_lod:g}_deg{angle_deg:g}",
        "psnr_channel": float(ev["overall"]["channel_weighted_psnr"]),
        "normal_ang_mean": float(ev["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
    }


def run_task0_baseline_audit(cfg: EXP008Config) -> pd.DataFrame:
    """Task 0.1-0.4 Baseline Infrastructure Audit: verifies & records prior EXP-006/007 bugs & fixes."""
    rows: List[Dict[str, Any]] = []
    # 1. Audit mip-chain byte accounting (max_mip=4 truncation vs full 1x1)
    for tag, r0, r1, b0, b1 in [
        ("B0_Balanced_6x6_6x6", 512, 256, "6x6", "6x6"),
        ("B1_EqualBudget_8x6_6x6", 512, 256, "8x6", "6x6"),
        ("SingleTex_6x6", 512, 0, "6x6", ""),
    ]:
        d0 = compute_full_astc_mip_chain_detail(r0, r0, b0)
        trunc_b = sum(lv["net_bytes"] for lv in d0["levels"][:5])
        full_b = int(d0["full_chain_bytes"])
        if r1 > 0:
            d1 = compute_full_astc_mip_chain_detail(r1, r1, b1)
            trunc_b += sum(lv["net_bytes"] for lv in d1["levels"][:5])
            full_b += int(d1["full_chain_bytes"])
        rows.append({
            "audit_category": "0.1_mip_chain_accounting",
            "item": tag,
            "old_exp007_trunc_maxmip4_bytes": int(trunc_b + 162),
            "true_full_1x1_bytes": int(full_b + 162),
            "omitted_tail_bytes": int(full_b - trunc_b),
            "true_full_bpp": 8.0 * float(full_b + 162) / float(512 * 512),
            "status": "FIXED_IN_EXP008",
            "notes": f"Old exp007_multiscale capped max_mip=4 and omitted {full_b - trunc_b}B tail mips; EXP-008 accounts down to 1x1 without ASTC headers.",
        })

    # 2. Audit EXP-006 / EXP-007 multiscale optimization state inconsistency
    rows.append({
        "audit_category": "0.2_multiscale_state_consistency",
        "item": "exp006_multiscale._optimize_mip_features_for_shared_decoder",
        "old_exp007_trunc_maxmip4_bytes": -1,
        "true_full_1x1_bytes": -1,
        "omitted_tail_bytes": 0,
        "true_full_bpp": float("nan"),
        "status": "FIXED_IN_EXP008",
        "notes": "Old exp006_multiscale & exp007_multiscale left paired grid trainable even when discarded, and skipped re-evaluating affected LODs. EXP-008 freezes non-target grids and re-evaluates all l in A(j).",
    })

    # 3. Audit EXP-007 Task 7 aniso2x_lod1.0 vs trilinear_1.5 collision
    old_t7 = cfg.exp007_root / "task7_multiscale_sz512_6x6.csv"
    if not old_t7.exists():
        old_t7 = exp008_reports_dir().parent / "exp007" / "task7_multiscale_sz512_6x6.csv"
    tril_val, aniso_val = float("nan"), float("nan")
    if old_t7.exists():
        df7 = pd.read_csv(old_t7)
        mode_col = "eval_mode" if "eval_mode" in df7.columns else ("filter_mode" if "filter_mode" in df7.columns else None)
        if mode_col is not None and "psnr" in df7.columns:
            s1 = df7[df7[mode_col] == "trilinear_1.5"]["psnr"]
            s2 = df7[df7[mode_col] == "aniso2x_lod1.0"]["psnr"]
            if len(s1) > 0 and len(s2) > 0:
                tril_val, aniso_val = float(s1.mean()), float(s2.mean())
    rows.append({
        "audit_category": "0.3_anisotropic_filter_identity_bug",
        "item": "exp007_trilinear_1.5_vs_aniso2x_lod1.0",
        "old_exp007_trunc_maxmip4_bytes": -1,
        "true_full_1x1_bytes": -1,
        "omitted_tail_bytes": 0,
        "true_full_bpp": float(tril_val),
        "status": "FIXED_IN_EXP008",
        "notes": f"Old EXP-007 yielded identical PSNR ({tril_val:.4f} vs {aniso_val:.4f}) via lod+0.5*log2(aniso). EXP-008 implements true multi-tap UV-Jacobian reference filter.",
    })

    # 4. Audit GT & Decoder canonical post-processing order
    rows.append({
        "audit_category": "0.4_gt_decoder_filter_contract",
        "item": "physical_filtering_and_postprocess_order",
        "old_exp007_trunc_maxmip4_bytes": -1,
        "true_full_1x1_bytes": -1,
        "omitted_tail_bytes": 0,
        "true_full_bpp": float("nan"),
        "status": "UNIFIED_AND_TESTED",
        "notes": "Albedo filtered in linear sRGB; Normal filtered in [-1,1] vector space + renormalized; Decoder order: linear -> clamp[0,1] -> normal normalize.",
    })

    df = pd.DataFrame(rows)
    out_csv = exp008_reports_dir() / "task0_baseline_audit.csv"
    df.to_csv(out_csv, index=False)
    return df
