"""Decoder-aware ASTC encoding, post-compression fine-tuning, feature regularization,
ASTC-in-the-loop training, block candidate recombination, and invertible latent transforms (EXP-005).

Implements:
  - Extended `astcenc` encoding with `-cw r g b a`, `-decode_unorm8`, and search/partition/2-plane options
  - M1: Post-ASTC decoder fine-tuning (`fine_tune_decoder_post_astc`, plus closed-form `solve_affine_decoder_lstsq`)
  - M2: Feature regularization losses (`tv`, `block_tv`, `block_pca`, `endpoint_fit`)
  - M3: ASTC-in-the-loop STE training (`train_fntc_astc_in_loop`) with cache drift tracking & fresh final encode
  - M4-A: Global decoder-aware channel weights (`compute_global_channel_weights`, baselines, shuffled control)
  - M4-B: Local block-aware decoder metric `M_block` with exact UV + bilinear footprint mapping
  - M4-C: Decoder-aware valid 128-bit ASTC block candidate selection + equal-budget MSE baseline
  - M4-D: Per-grid invertible 4x4 latent basis transformations (`identity`, `pca_rotation`,
          `constrained_scaling`, `decoder_metric_rotation`, `small_joint_opt`)
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from ..data.pbr import MaterialSet
from ..fntc_jacobian import (
    PostprocessMode,
    _get_normal_slice,
    compute_decoder_jacobian,
    compute_metric_tensor,
    sample_latent_from_grids,
)
from ..fntc_train import FNTCTrainOutcome, FNTCTrainSpec, compute_fntc_loss_weights
from ..models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCDecoder,
    FNTCModel,
    FNTCQuantSpec,
    _export_decoder_npz,
    _load_decoder_from_npz,
    feature_to_uint8_np,
    make_texel_center_uvs,
    quantize_feature_ste,
    quantize_feature_tensor,
    sample_bilinear_repeat,
    uint8_to_feature_np,
)
from ..pbr_metrics import evaluate_pbr_reconstruction
from ..train import seed_everything
from .astc_codec import ASTCHeader, OfficialASTCCodec, astcenc_timeout, parse_astc_header
from .astc_inspector import assemble_astc_bytes, extract_astc_block_payloads


# --------------------------------------------------------------------------------------
# 0. Extended Official `astcenc` Encode/Decode with Custom Channel Weights & Options
# --------------------------------------------------------------------------------------

def encode_rgba_astc_custom(
    rgba_u8: np.ndarray,
    out_astc_path: Path,
    *,
    block: str = "6x6",
    quality: str = "medium",
    channel_weights: Optional[Sequence[float]] = None,
    decode_unorm8: bool = False,
    extra_args: Sequence[str] = (),
    astcenc_path: Optional[Path] = None,
) -> Tuple[ASTCHeader, float]:
    """Encode uint8 `[H, W, 4]` via official `astcenc -cl` with optional `-cw` and flags."""
    if rgba_u8.dtype != np.uint8 or rgba_u8.ndim != 3 or rgba_u8.shape[2] != 4:
        raise ValueError(f"Expected uint8 [H, W, 4], got dtype={rgba_u8.dtype}, shape={rgba_u8.shape}")
    codec = OfficialASTCCodec(block=block, quality=quality, astcenc_path=astcenc_path)
    out_astc_path = Path(out_astc_path)
    out_astc_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        in_png = Path(tmp) / "in_rgba.png"
        Image.fromarray(rgba_u8, mode="RGBA").save(in_png, format="PNG")
        cmd: List[str] = [
            str(codec.executable),
            "-cl",
            str(in_png),
            str(out_astc_path),
            codec.block,
            f"-{codec.quality}" if not str(codec.quality).replace(".", "", 1).isdigit() else str(codec.quality),
            "-silent",
        ]
        if channel_weights is not None:
            if len(channel_weights) != 4:
                raise ValueError(f"channel_weights must have 4 entries, got {channel_weights}")
            cmd.extend(["-cw"] + [f"{float(w):.8g}" for w in channel_weights])
        if decode_unorm8:
            cmd.append("-decode_unorm8")
        cmd.extend(str(x) for x in extra_args)

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=astcenc_timeout())
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"astcenc custom encode failed (rc={proc.returncode}): cmd={' '.join(cmd)}\n"
                f"stdout={proc.stdout}\nstderr={proc.stderr}"
            )
    raw = out_astc_path.read_bytes()
    return parse_astc_header(raw), dt


def export_and_eval_custom_grids(
    g0_float: np.ndarray,
    g1_float: np.ndarray,
    decoder: FNTCDecoder,
    mat: MaterialSet,
    out_dir: Path,
    *,
    block0: str = "6x6",
    block1: Optional[str] = None,
    quality: str = "medium",
    cw0: Optional[Sequence[float]] = None,
    cw1: Optional[Sequence[float]] = None,
    decode_unorm8: bool = False,
    extra_args0: Sequence[str] = (),
    extra_args1: Sequence[str] = (),
    preset: str = "performance",
    astc_codec: Optional[OfficialASTCCodec] = None,
    compute_ssim: bool = True,
    device: str = "cpu",
) -> Tuple[Dict[str, Any], np.ndarray, List[np.ndarray], List[Path]]:
    """Quantize `[g0, g1]`, ASTC encode via real `astcenc -cl`, reload from disk, decode & evaluate."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b0 = block0
    b1 = block1 or block0
    qspec = DEFAULT_QUANT_SPEC

    u0 = feature_to_uint8_np(g0_float, qspec)
    u1 = feature_to_uint8_np(g1_float, qspec)
    p0 = out_dir / "grid0.astc"
    p1 = out_dir / "grid1.astc"

    exe = astc_codec.executable if astc_codec is not None else None
    h0, t0 = encode_rgba_astc_custom(
        u0, p0, block=b0, quality=quality, channel_weights=cw0,
        decode_unorm8=decode_unorm8, extra_args=extra_args0, astcenc_path=exe,
    )
    h1, t1 = encode_rgba_astc_custom(
        u1, p1, block=b1, quality=quality, channel_weights=cw1,
        decode_unorm8=decode_unorm8, extra_args=extra_args1, astcenc_path=exe,
    )

    dec_path = out_dir / "decoder.npz"
    dec_file_bytes = _export_decoder_npz(decoder, dec_path)
    dec_stats = decoder.complexity_stats()

    codec_dec = OfficialASTCCodec(block=b0, quality=quality, astcenc_path=exe)
    u0_dec, _ = codec_dec.decode_file_to_rgba(p0, color_profile="linear")
    u1_dec, _ = codec_dec.decode_file_to_rgba(p1, color_profile="linear")
    g0_dec = uint8_to_feature_np(u0_dec, qspec, dequant_mode="official")
    g1_dec = uint8_to_feature_np(u1_dec, qspec, dequant_mode="official")

    recon = decode_grids_with_decoder(decoder, g0_dec, g1_dec, mat.height, mat.width, device=device)
    ev = evaluate_pbr_reconstruction(mat, recon, compute_ssim=compute_ssim)

    e0_mse = float(np.mean((g0_float.astype(np.float64) - g0_dec.astype(np.float64)) ** 2))
    e1_mse = float(np.mean((g1_float.astype(np.float64) - g1_dec.astype(np.float64)) ** 2))
    comb_latent_mse = float(
        (e0_mse * g0_float.size + e1_mse * g1_float.size) / float(g0_float.size + g1_float.size)
    )

    meta = {
        "height": mat.height,
        "width": mat.width,
        "out_channels": mat.num_channels,
        "preset": preset,
        "activation": decoder.activation,
        "block0": b0,
        "block1": b1,
        "quality": quality,
        "cw0": list(cw0) if cw0 is not None else [1.0, 1.0, 1.0, 1.0],
        "cw1": list(cw1) if cw1 is not None else [1.0, 1.0, 1.0, 1.0],
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    feat_payload = int(h0.payload_bytes + h1.payload_bytes)
    feat_container = int(h0.file_bytes + h1.file_bytes)
    dec_payload = int(dec_stats["decoder_bytes_fp32"])
    meta_bytes = int(meta_path.stat().st_size)
    total_runtime = feat_payload + dec_payload
    total_package = feat_container + dec_file_bytes + meta_bytes

    albedo_m = ev["per_map"].get("albedo", {})
    normal_m = ev["per_map"].get("normal", {})
    rough_m = ev["per_map"].get("roughness", {})
    ao_m = ev["per_map"].get("ao", {})
    height_m = ev["per_map"].get("height", {})
    ssim_vals = [float(v["ssim"]) for v in ev["per_map"].values() if "ssim" in v and math.isfinite(float(v["ssim"]))]

    row = {
        "channel_weighted_psnr": float(ev["overall"]["channel_weighted_psnr"]),
        "macro_map_psnr": float(ev["overall"]["macro_map_psnr"]),
        "semantic_weighted_psnr": float(ev["overall"]["semantic_weighted_psnr"]),
        "total_mse": float(ev["overall"]["total_mse"]),
        "mean_ssim": float(np.mean(ssim_vals)) if ssim_vals else float("nan"),
        "albedo_psnr": float(albedo_m.get("psnr", float("nan"))),
        "albedo_ssim": float(albedo_m.get("ssim", float("nan"))),
        "normal_psnr": float(normal_m.get("psnr", float("nan"))),
        "normal_ang_mean_deg": float(normal_m.get("ang_mean_deg", float("nan"))),
        "normal_ang_p95_deg": float(normal_m.get("ang_p95_deg", float("nan"))),
        "roughness_psnr": float(rough_m.get("psnr", float("nan"))),
        "ao_psnr": float(ao_m.get("psnr", float("nan"))),
        "height_psnr": float(height_m.get("psnr", float("nan"))),
        "latent_mse": comb_latent_mse,
        "latent_psnr": float("inf") if comb_latent_mse <= 0 else float(10.0 * math.log10(1.0 / comb_latent_mse)),
        "latent_grid0_mse": e0_mse,
        "latent_grid1_mse": e1_mse,
        "feature_payload_bytes": feat_payload,
        "feature_container_bytes": feat_container,
        "decoder_payload_bytes": dec_payload,
        "decoder_file_bytes": dec_file_bytes,
        "metadata_bytes": meta_bytes,
        "total_runtime_bytes": total_runtime,
        "total_package_bytes": total_package,
        "bpp_runtime": 8.0 * float(total_runtime) / float(mat.num_pixels),
        "bpp_package": 8.0 * float(total_package) / float(mat.num_pixels),
        "encode_seconds": float(t0 + t1),
        "per_map_json": json.dumps(ev["per_map"], ensure_ascii=False),
    }
    return row, recon, [g0_dec, g1_dec], [p0, p1]


@torch.no_grad()
def decode_grids_with_decoder(
    decoder: FNTCDecoder,
    g0: np.ndarray,
    g1: np.ndarray,
    height: int,
    width: int,
    *,
    device: str = "cpu",
    chunk_size: int = 32768,
) -> np.ndarray:
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    dec = copy.deepcopy(decoder).to(dev).eval()
    t_g0 = torch.from_numpy(g0.astype(np.float32)).to(dev)
    t_g1 = torch.from_numpy(g1.astype(np.float32)).to(dev)
    uv_all = make_texel_center_uvs(height, width, device=dev)
    if g0.shape[0] == height and g0.shape[1] == width:
        z0 = t_g0.reshape(-1, 4)
    else:
        z0 = sample_bilinear_repeat(t_g0, uv_all)
    if g1.shape[0] == height and g1.shape[1] == width:
        z1 = t_g1.reshape(-1, 4)
    else:
        z1 = sample_bilinear_repeat(t_g1, uv_all)
    z_all = torch.cat([z0, z1], dim=-1)
    chunks = [dec(z_all[s : s + chunk_size]).cpu() for s in range(0, z_all.shape[0], chunk_size)]
    return torch.cat(chunks, dim=0).reshape(height, width, dec.out_dim).numpy().astype(np.float32)


# --------------------------------------------------------------------------------------
# 1. M1: Post-ASTC Decoder Fine-Tuning & Closed-Form Affine Least Squares Control
# --------------------------------------------------------------------------------------

def solve_affine_decoder_lstsq(
    g0_comp: np.ndarray,
    g1_comp: np.ndarray,
    mat: MaterialSet,
    *,
    loss_scheme: str = "uniform_channel",
) -> FNTCDecoder:
    """Closed-form weighted least-squares 8->C Affine decoder on frozen compressed grids."""
    h, w, c_out = mat.height, mat.width, mat.num_channels
    uv = make_texel_center_uvs(h, w, device=torch.device("cpu"))
    z = sample_latent_from_grids(g0_comp, g1_comp, uv).numpy().astype(np.float64)
    X = np.concatenate([z, np.ones((z.shape[0], 1), dtype=np.float64)], axis=1)  # [N, 9]
    Y = mat.tensor.reshape(h * w, c_out).astype(np.float64)
    # Solve (X^T X + eps I) Theta = X^T Y
    XtX = X.T @ X + 1e-8 * np.eye(9, dtype=np.float64)
    Theta = np.linalg.solve(XtX, X.T @ Y)  # [9, C]
    dec = FNTCDecoder(in_dim=8, out_dim=c_out, activation="affine", seed=0)
    assert dec.linear is not None
    with torch.no_grad():
        dec.linear.weight.copy_(torch.from_numpy(Theta[:8, :].T.astype(np.float32)))
        if dec.linear.bias is not None:
            dec.linear.bias.copy_(torch.from_numpy(Theta[8, :].astype(np.float32)))
    return dec


def fine_tune_decoder_post_astc(
    decoder_init: FNTCDecoder,
    g0_comp: np.ndarray,
    g1_comp: np.ndarray,
    mat: MaterialSet,
    *,
    steps: int = 800,
    samples_per_step: int = 16384,
    lr: float = 0.005,
    subpixel_enable: bool = True,
    subpixel_ratio: float = 0.5,
    loss_scheme: str = "uniform_channel",
    output_clamp: str = "ste_01",
    seed: int = 0,
    device: str = "cuda",
) -> Tuple[FNTCDecoder, Dict[str, Any]]:
    """Freeze real ASTC-decoded `[g0_comp, g1_comp]` and optimize only the decoder parameters."""
    seed_everything(seed)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    dec = copy.deepcopy(decoder_init).to(dev)
    dec.train()

    h, w, c_out = mat.height, mat.width, mat.num_channels
    t_g0 = torch.from_numpy(g0_comp.astype(np.float32)).to(dev)
    t_g1 = torch.from_numpy(g1_comp.astype(np.float32)).to(dev)
    gt_tex = torch.from_numpy(mat.tensor.astype(np.float32)).to(dev)
    gt_flat = gt_tex.reshape(h * w, c_out)
    uv_centers = make_texel_center_uvs(h, w, device=dev)

    loss_w = compute_fntc_loss_weights(mat, loss_scheme).to(dev)
    loss_w = loss_w / loss_w.mean()

    # Precompute texel-center latent z for ultra-fast optimization
    with torch.no_grad():
        z_centers = torch.cat(
            [
                t_g0.reshape(-1, 4) if (t_g0.shape[0] == h and t_g0.shape[1] == w) else sample_bilinear_repeat(t_g0, uv_centers),
                t_g1.reshape(-1, 4) if (t_g1.shape[0] == h and t_g1.shape[1] == w) else sample_bilinear_repeat(t_g1, uv_centers),
            ],
            dim=-1,
        )

    opt = torch.optim.Adam(dec.parameters(), lr=float(lr))
    gen = torch.Generator(device=dev).manual_seed(int(seed) + 991)
    n_pix = h * w
    bs = int(samples_per_step)
    n_sub = int(round(bs * float(subpixel_ratio))) if subpixel_enable else 0
    n_ctr = max(0, bs - n_sub)

    t0 = time.perf_counter()
    losses: List[float] = []
    for step_idx in range(1, int(steps) + 1):
        t_prog = float(step_idx - 1) / float(max(1, int(steps) - 1))
        lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * t_prog))
        for pg in opt.param_groups:
            pg["lr"] = float(lr) * lr_mult

        opt.zero_grad(set_to_none=True)
        z_parts: List[torch.Tensor] = []
        y_parts: List[torch.Tensor] = []
        if n_ctr > 0:
            idx_c = torch.randint(0, n_pix, (n_ctr,), generator=gen, device=dev)
            z_parts.append(z_centers.index_select(0, idx_c))
            y_parts.append(gt_flat.index_select(0, idx_c))
        if n_sub > 0:
            idx_s = torch.randint(0, n_pix, (n_sub,), generator=gen, device=dev)
            uv_base = uv_centers.index_select(0, idx_s)
            jit = (torch.rand((n_sub, 2), generator=gen, device=dev) * 2.0 - 1.0) * 0.5
            scale_uv = torch.tensor([1.0 / float(w), 1.0 / float(h)], device=dev)
            uv_s = uv_base + jit * scale_uv
            with torch.no_grad():
                z_s = torch.cat(
                    [sample_bilinear_repeat(t_g0, uv_s), sample_bilinear_repeat(t_g1, uv_s)], dim=-1
                )
                y_s = sample_bilinear_repeat(gt_tex, uv_s)
            z_parts.append(z_s)
            y_parts.append(y_s)

        z_b = torch.cat(z_parts, dim=0) if len(z_parts) > 1 else z_parts[0]
        y_b = torch.cat(y_parts, dim=0) if len(y_parts) > 1 else y_parts[0]
        pred = dec(z_b)
        if output_clamp == "ste_01":
            pred = pred.clamp(0.0, 1.0).detach() + (pred - pred.detach())
        loss = (loss_w.view(1, -1) * ((pred - y_b) ** 2)).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    dt = time.perf_counter() - t0
    dec = dec.cpu().eval()
    return dec, {
        "steps": int(steps),
        "seconds": float(dt),
        "initial_loss": losses[0] if losses else float("nan"),
        "final_loss": losses[-1] if losses else float("nan"),
    }


# --------------------------------------------------------------------------------------
# 2. M2: Differentiable Feature Regularization Proxies (TV, Block-TV, Block-PCA, Endpoint)
# --------------------------------------------------------------------------------------

def compute_feature_regularization_loss(
    grids: Sequence[torch.Tensor],
    *,
    reg_type: Literal["none", "tv", "block_tv", "block_pca", "endpoint_fit"] = "none",
    block_size: Tuple[int, int] = (6, 6),
    pca_rank: int = 1,
) -> torch.Tensor:
    """Compute structural regularization proxy loss on `[g0, g1]`."""
    if reg_type == "none":
        return grids[0].new_zeros(())
    bx, by = int(block_size[0]), int(block_size[1])
    total = grids[0].new_zeros(())
    count = 0

    for g in grids:
        gh, gw, gc = g.shape
        if reg_type == "tv":
            dx = torch.mean(torch.abs(g[:, 1:, :] - g[:, :-1, :])) if gw > 1 else 0.0
            dy = torch.mean(torch.abs(g[1:, :, :] - g[:-1, :, :])) if gh > 1 else 0.0
            total = total + 0.5 * (dx + dy)
            count += 1
            continue

        # Crop to whole blocks
        nby, nbx = gh // by, gw // bx
        if nby == 0 or nbx == 0:
            continue
        gcrop = g[: nby * by, : nbx * bx, :].reshape(nby, by, nbx, bx, gc)

        if reg_type == "block_tv":
            dx = torch.mean((gcrop[:, :, :, 1:, :] - gcrop[:, :, :, :-1, :]) ** 2) if bx > 1 else 0.0
            dy = torch.mean((gcrop[:, 1:, :, :, :] - gcrop[:, :-1, :, :, :]) ** 2) if by > 1 else 0.0
            total = total + 0.5 * (dx + dy)
            count += 1
        elif reg_type in ("block_pca", "endpoint_fit"):
            # Flatten each block to [n_blocks, by*bx, 4]
            blocks = gcrop.permute(0, 2, 1, 3, 4).reshape(nby * nbx, by * bx, gc)
            bc = blocks - blocks.mean(dim=1, keepdim=True)
            # Symmetric 4x4 covariance per block: faster & differentiable vs full SVD
            cov = torch.bmm(bc.transpose(1, 2), bc) / float(by * bx)
            # Eigenvalues sorted ascending
            evals = torch.linalg.eigvalsh(cov).clamp_min(0.0)  # [B, 4] ascending
            k_drop = max(1, min(3, 4 - int(pca_rank))) if reg_type == "block_pca" else 3
            # Sum of smallest (4 - rank) eigenvalues = exact orthogonal projection MSE onto best rank-k subspace!
            res_mse = torch.mean(evals[:, :k_drop].sum(dim=1) / float(gc))
            if reg_type == "endpoint_fit":
                # Also penalize within-block spatial variance perpendicular to smooth weight-grid infill
                dx_b = torch.mean((gcrop[:, :, :, 1:, :] - gcrop[:, :, :, :-1, :]) ** 2) if bx > 1 else 0.0
                dy_b = torch.mean((gcrop[:, 1:, :, :, :] - gcrop[:, :-1, :, :, :]) ** 2) if by > 1 else 0.0
                total = total + res_mse + 0.25 * 0.5 * (dx_b + dy_b)
            else:
                total = total + res_mse
            count += 1
        else:
            raise ValueError(f"Unknown reg_type {reg_type!r}")

    return total / float(max(1, count))


def train_fntc_regularized(
    model: FNTCModel,
    mat: MaterialSet,
    spec: FNTCTrainSpec,
    *,
    reg_type: Literal["none", "tv", "block_tv", "block_pca", "endpoint_fit"] = "none",
    reg_weight: float = 0.0,
    reg_block: str = "6x6",
    reg_pca_rank: int = 1,
    seed: int = 0,
) -> FNTCTrainOutcome:
    """Train FNTC model with optional structural feature regularization (M2) or baseline M0_ext."""
    seed_everything(seed)
    device = torch.device(spec.device if (torch.cuda.is_available() or spec.device == "cpu") else "cpu")
    model = model.to(device)
    model.max_iter = max(1, int(spec.steps))

    bx, by = [int(x) for x in reg_block.lower().split("x")]
    h, w, c = mat.height, mat.width, mat.num_channels
    gt_tex = torch.from_numpy(mat.tensor.astype(np.float32)).to(device)
    gt_flat = gt_tex.reshape(h * w, c)
    gt_padded = torch.nn.functional.pad(
        gt_tex.permute(2, 0, 1).unsqueeze(0), (1, 1, 1, 1), mode="circular"
    )
    gt_scale = gt_padded.new_tensor((float(w), float(h)))
    uv_centers = make_texel_center_uvs(h, w, device=device)
    loss_w = compute_fntc_loss_weights(mat, spec.loss_scheme).to(device)
    loss_w_norm = loss_w / loss_w.mean()

    base_lrs = [float(spec.lr_grid0), float(spec.lr_grid1), float(spec.lr_decoder)]
    opt = torch.optim.Adam(
        [
            {"params": [model.grids[0]], "lr": base_lrs[0]},
            {"params": [model.grids[1]], "lr": base_lrs[1]},
            {"params": list(model.decoder.parameters()), "lr": base_lrs[2]},
        ],
        betas=(0.9, 0.999),
    )

    gen = torch.Generator(device=device).manual_seed(int(seed) + 1337)
    n_pix = h * w
    bs = int(spec.samples_per_step)
    n_sub = int(round(bs * float(spec.subpixel_ratio))) if spec.subpixel_enable else 0
    n_ctr = max(0, bs - n_sub)

    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    history: Dict[str, List[float]] = {"step": [], "train_loss": [], "reg_loss": []}
    for step_idx in range(1, int(spec.steps) + 1):
        model.current_iter = step_idx - 1
        t_prog = float(step_idx - 1) / float(max(1, int(spec.steps) - 1))
        lr_mult = float(spec.lr_min_ratio) + (1.0 - float(spec.lr_min_ratio)) * 0.5 * (
            1.0 + math.cos(math.pi * t_prog)
        )
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * lr_mult

        opt.zero_grad(set_to_none=True)
        uv_parts: List[torch.Tensor] = []
        y_parts: List[torch.Tensor] = []
        if n_ctr > 0:
            idx_c = torch.randint(0, n_pix, (n_ctr,), generator=gen, device=device)
            uv_parts.append(uv_centers.index_select(0, idx_c))
            y_parts.append(gt_flat.index_select(0, idx_c))
        if n_sub > 0:
            idx_s = torch.randint(0, n_pix, (n_sub,), generator=gen, device=device)
            uv_base = uv_centers.index_select(0, idx_s)
            jit = (torch.rand((n_sub, 2), generator=gen, device=dev if False else device) * 2.0 - 1.0) * float(
                spec.subpixel_jitter
            )
            scale_uv = torch.tensor([1.0 / float(w), 1.0 / float(h)], device=device)
            uv_s = uv_base + jit * scale_uv
            if device.type == "cuda":
                uv_sw = torch.remainder(uv_s, 1.0)
                gs_g = (2.0 * (uv_sw * gt_scale + 1.0) / (gt_scale + 2.0) - 1.0).view(1, 1, -1, 2)
                y_s = torch.nn.functional.grid_sample(
                    gt_padded, gs_g, mode="bilinear", align_corners=False
                ).squeeze(0).squeeze(1).t()
            else:
                y_s = sample_bilinear_repeat(gt_tex, uv_s)
            uv_parts.append(uv_s)
            y_parts.append(y_s)

        uv_batch = torch.cat(uv_parts, dim=0) if len(uv_parts) > 1 else uv_parts[0]
        target = torch.cat(y_parts, dim=0) if len(y_parts) > 1 else y_parts[0]
        pred = model(uv_batch)
        recon_loss = (loss_w_norm.view(1, -1) * ((pred - target) ** 2)).mean()

        if reg_type != "none" and reg_weight > 0.0:
            reg_loss = compute_feature_regularization_loss(
                [model.grids[0], model.grids[1]],
                reg_type=reg_type,
                block_size=(bx, by),
                pca_rank=reg_pca_rank,
            )
            loss = recon_loss + float(reg_weight) * reg_loss
        else:
            reg_loss = recon_loss.new_zeros(())
            loss = recon_loss

        loss.backward()
        opt.step()
        model.post_step_clamp(step_idx)

        if step_idx % int(spec.log_every) == 0 or step_idx == int(spec.steps):
            history["step"].append(int(step_idx))
            history["train_loss"].append(float(recon_loss.item()))
            history["reg_loss"].append(float(reg_loss.item()))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    return FNTCTrainOutcome(
        history=history,
        seconds=float(dt),
        ms_per_step=1000.0 * dt / float(max(1, int(spec.steps))),
        diagnostics={"reg_type": reg_type, "reg_weight": float(reg_weight), "reg_block": reg_block},
    )


# --------------------------------------------------------------------------------------
# 3. M3: ASTC-in-the-Loop Training (Real Periodic astcenc Roundtrip + STE + Drift Log)
# --------------------------------------------------------------------------------------

def _run_real_astc_roundtrip_pair(
    g0: torch.Tensor,
    g1: torch.Tensor,
    *,
    block: str,
    quality: str,
    cw0: Optional[Sequence[float]] = None,
    cw1: Optional[Sequence[float]] = None,
    exe: Optional[Path] = None,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Run real `astcenc -cl` & `-dl` roundtrip and return `[g0_astc, g1_astc]` on `g0.device`."""
    qspec = DEFAULT_QUANT_SPEC
    u0 = feature_to_uint8_np(g0.detach().cpu().numpy(), qspec)
    u1 = feature_to_uint8_np(g1.detach().cpu().numpy(), qspec)
    codec = OfficialASTCCodec(block=block, quality=quality, astcenc_path=exe)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        p0 = Path(tmp) / "g0.astc"
        p1 = Path(tmp) / "g1.astc"
        encode_rgba_astc_custom(u0, p0, block=block, quality=quality, channel_weights=cw0, astcenc_path=exe)
        encode_rgba_astc_custom(u1, p1, block=block, quality=quality, channel_weights=cw1, astcenc_path=exe)
        u0_d, _ = codec.decode_file_to_rgba(p0, color_profile="linear")
        u1_d, _ = codec.decode_file_to_rgba(p1, color_profile="linear")
    g0_d = torch.from_numpy(uint8_to_feature_np(u0_d, qspec, dequant_mode="official")).to(g0.device)
    g1_d = torch.from_numpy(uint8_to_feature_np(u1_d, qspec, dequant_mode="official")).to(g1.device)
    return g0_d, g1_d, time.perf_counter() - t0


def train_fntc_astc_in_loop(
    model: FNTCModel,
    mat: MaterialSet,
    spec: FNTCTrainSpec,
    *,
    block: str = "6x6",
    astc_quality: str = "fast",
    refresh_every: int = 100,
    warmup_steps: int = 200,
    ste_alpha_end: float = 1.0,
    alternate_decoder_steps: int = 0,
    use_decoder_cw: bool = False,
    seed: int = 0,
) -> FNTCTrainOutcome:
    """Periodic real `astcenc` roundtrip + residual STE training (M3) with strict drift tracking."""
    seed_everything(seed)
    device = torch.device(spec.device if (torch.cuda.is_available() or spec.device == "cpu") else "cpu")
    model = model.to(device)
    model.max_iter = max(1, int(spec.steps))

    h, w, c = mat.height, mat.width, mat.num_channels
    gt_tex = torch.from_numpy(mat.tensor.astype(np.float32)).to(device)
    gt_flat = gt_tex.reshape(h * w, c)
    gt_padded = torch.nn.functional.pad(
        gt_tex.permute(2, 0, 1).unsqueeze(0), (1, 1, 1, 1), mode="circular"
    )
    gt_scale = gt_padded.new_tensor((float(w), float(h)))
    uv_centers = make_texel_center_uvs(h, w, device=device)
    loss_w = compute_fntc_loss_weights(mat, spec.loss_scheme).to(device)
    loss_w_norm = loss_w / loss_w.mean()

    base_lrs = [float(spec.lr_grid0), float(spec.lr_grid1), float(spec.lr_decoder)]
    opt = torch.optim.Adam(
        [
            {"params": [model.grids[0]], "lr": base_lrs[0]},
            {"params": [model.grids[1]], "lr": base_lrs[1]},
            {"params": list(model.decoder.parameters()), "lr": base_lrs[2]},
        ],
        betas=(0.9, 0.999),
    )

    gen = torch.Generator(device=device).manual_seed(int(seed) + 2333)
    n_pix = h * w
    bs = int(spec.samples_per_step)
    n_sub = int(round(bs * float(spec.subpixel_ratio))) if spec.subpixel_enable else 0
    n_ctr = max(0, bs - n_sub)

    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    g0_snap: Optional[torch.Tensor] = None
    g1_snap: Optional[torch.Tensor] = None
    g0_comp: Optional[torch.Tensor] = None
    g1_comp: Optional[torch.Tensor] = None
    astc_rt_seconds = 0.0
    drift_history: List[float] = []
    history: Dict[str, List[float]] = {"step": [], "train_loss": [], "cache_drift_rms": []}

    for step_idx in range(1, int(spec.steps) + 1):
        model.current_iter = step_idx - 1
        t_prog = float(step_idx - 1) / float(max(1, int(spec.steps) - 1))
        lr_mult = float(spec.lr_min_ratio) + (1.0 - float(spec.lr_min_ratio)) * 0.5 * (
            1.0 + math.cos(math.pi * t_prog)
        )
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * lr_mult

        # Refresh cached real ASTC compression residual every `refresh_every` steps after warmup
        if step_idx > warmup_steps and (
            g0_comp is None or ((step_idx - warmup_steps - 1) % max(1, int(refresh_every)) == 0)
        ):
            with torch.no_grad():
                if g0_snap is not None:
                    d0 = float(torch.mean((model.grids[0] - g0_snap) ** 2).item())
                    d1 = float(torch.mean((model.grids[1] - g1_snap) ** 2).item())
                    drift_history.append(math.sqrt(0.5 * (d0 + d1)))
                cw0 = cw1 = None
                if use_decoder_cw:
                    cw_pair = compute_global_channel_weights(
                        model.decoder, model.grids[0].detach().cpu().numpy(),
                        model.grids[1].detach().cpu().numpy(), mat=mat, device=str(device),
                    )
                    cw0, cw1 = cw_pair["cw0"], cw_pair["cw1"]
                g0_snap = quantize_feature_tensor(model.grids[0], model.quant_spec).detach().clone()
                g1_snap = quantize_feature_tensor(model.grids[1], model.quant_spec).detach().clone()
                g0_comp, g1_comp, dt_rt = _run_real_astc_roundtrip_pair(
                    g0_snap, g1_snap, block=block, quality=astc_quality, cw0=cw0, cw1=cw1
                )
                astc_rt_seconds += dt_rt

        opt.zero_grad(set_to_none=True)
        # Apply STE through quantization + cached real ASTC compression residual:
        # g_eff = g + (g_comp - g_snap).detach() -> straight-through gradient d(g_eff)/dg = I
        g0_q = quantize_feature_ste(model.grids[0], model.quant_spec)
        g1_q = quantize_feature_ste(model.grids[1], model.quant_spec)
        if g0_comp is not None and g0_snap is not None and g1_comp is not None and g1_snap is not None:
            alpha = float(ste_alpha_end) * min(1.0, float(step_idx - warmup_steps) / max(1.0, float(warmup_steps)))
            g0_eff = g0_q + alpha * (g0_comp - g0_snap).detach()
            g1_eff = g1_q + alpha * (g1_comp - g1_snap).detach()
        else:
            g0_eff, g1_eff = g0_q, g1_q

        # Optional alternating freeze of grids when refining decoder on real compressed residual
        freeze_grids = alternate_decoder_steps > 0 and (step_idx > int(spec.steps) - alternate_decoder_steps)
        if freeze_grids:
            g0_eff = g0_comp.detach() if g0_comp is not None else g0_q.detach()
            g1_eff = g1_comp.detach() if g1_comp is not None else g1_q.detach()

        uv_parts: List[torch.Tensor] = []
        y_parts: List[torch.Tensor] = []
        if n_ctr > 0:
            idx_c = torch.randint(0, n_pix, (n_ctr,), generator=gen, device=device)
            uv_parts.append(uv_centers.index_select(0, idx_c))
            y_parts.append(gt_flat.index_select(0, idx_c))
        if n_sub > 0:
            idx_s = torch.randint(0, n_pix, (n_sub,), generator=gen, device=device)
            uv_base = uv_centers.index_select(0, idx_s)
            jit = (torch.rand((n_sub, 2), generator=gen, device=device) * 2.0 - 1.0) * float(
                spec.subpixel_jitter
            )
            scale_uv = torch.tensor([1.0 / float(w), 1.0 / float(h)], device=device)
            uv_s = uv_base + jit * scale_uv
            if device.type == "cuda":
                uv_sw = torch.remainder(uv_s, 1.0)
                gs_g = (2.0 * (uv_sw * gt_scale + 1.0) / (gt_scale + 2.0) - 1.0).view(1, 1, -1, 2)
                y_s = torch.nn.functional.grid_sample(
                    gt_padded, gs_g, mode="bilinear", align_corners=False
                ).squeeze(0).squeeze(1).t()
            else:
                y_s = sample_bilinear_repeat(gt_tex, uv_s)
            uv_parts.append(uv_s)
            y_parts.append(y_s)

        uv_batch = torch.cat(uv_parts, dim=0) if len(uv_parts) > 1 else uv_parts[0]
        target = torch.cat(y_parts, dim=0) if len(y_parts) > 1 else y_parts[0]

        use_gs = model.use_grid_sample and g0_eff.is_cuda
        z0 = sample_bilinear_repeat(g0_eff, uv_batch, use_grid_sample=use_gs)
        z1 = sample_bilinear_repeat(g1_eff, uv_batch, use_grid_sample=use_gs)
        pred = model.decode_latent(torch.cat([z0, z1], dim=-1))
        loss = (loss_w_norm.view(1, -1) * ((pred - target) ** 2)).mean()
        loss.backward()
        opt.step()
        model.post_step_clamp(step_idx)

        if step_idx % int(spec.log_every) == 0 or step_idx == int(spec.steps):
            cur_drift = 0.0
            if g0_snap is not None and g1_snap is not None:
                d0 = float(torch.mean((model.grids[0] - g0_snap) ** 2).item())
                d1 = float(torch.mean((model.grids[1] - g1_snap) ** 2).item())
                cur_drift = math.sqrt(0.5 * (d0 + d1))
            history["step"].append(int(step_idx))
            history["train_loss"].append(float(loss.item()))
            history["cache_drift_rms"].append(cur_drift)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_dt = time.perf_counter() - t0
    return FNTCTrainOutcome(
        history=history,
        seconds=float(total_dt),
        ms_per_step=1000.0 * total_dt / float(max(1, int(spec.steps))),
        diagnostics={
            "astc_block": block,
            "astc_quality_loop": astc_quality,
            "refresh_every": int(refresh_every),
            "astc_rt_seconds": float(astc_rt_seconds),
            "mean_cache_drift_rms": float(np.mean(drift_history)) if drift_history else 0.0,
            "max_cache_drift_rms": float(np.max(drift_history)) if drift_history else 0.0,
        },
    )


# --------------------------------------------------------------------------------------
# 4. M4-A: Global Decoder-Aware Channel Weights & Baseline Controls
# --------------------------------------------------------------------------------------

def _normalize_and_clamp_cw4(
    raw4: np.ndarray,
    *,
    gamma: float = 1.0,
    min_ratio: float = 0.02,
    max_ratio: float = 50.0,
) -> List[float]:
    w = np.maximum(np.asarray(raw4, dtype=np.float64), 1e-12)
    if gamma != 1.0:
        w = np.power(w, float(gamma))
    w = w / max(float(np.mean(w)), 1e-12)
    w = np.clip(w, float(min_ratio), float(max_ratio))
    w = w / max(float(np.mean(w)), 1e-12)
    return [float(x) for x in w]


@torch.no_grad()
def compute_global_channel_weights(
    decoder: FNTCDecoder,
    g0: np.ndarray,
    g1: np.ndarray,
    *,
    mat: Optional[MaterialSet] = None,
    lambda_weights: Optional[torch.Tensor] = None,
    postprocess_mode: PostprocessMode = "clamp_01",
    gamma: float = 1.0,
    min_ratio: float = 0.02,
    max_ratio: float = 50.0,
    sample_stride: int = 2,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Compute `M_global = E_z[J_D(z)^T Lambda J_D(z)]` and extract 4-ch `-cw` weights."""
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    dec = copy.deepcopy(decoder).to(dev).eval()
    h = mat.height if mat is not None else g0.shape[0]
    w = mat.width if mat is not None else g0.shape[1]
    normal_slice = _get_normal_slice(mat) if mat is not None else None

    uv = make_texel_center_uvs(h, w, device=dev)
    if sample_stride > 1:
        uv = uv.reshape(h, w, 2)[::sample_stride, ::sample_stride].reshape(-1, 2)
    z = sample_latent_from_grids(g0, g1, uv)
    lw = (
        lambda_weights.to(dev, dtype=torch.float32)
        if lambda_weights is not None
        else torch.ones(dec.out_dim, device=dev, dtype=torch.float32)
    )

    M_sum = torch.zeros((8, 8), dtype=torch.float64, device=dev)
    for s in range(0, z.shape[0], 16384):
        zc = z[s : s + 16384]
        Jc = compute_decoder_jacobian(dec, zc, postprocess_mode=postprocess_mode, normal_slice=normal_slice)
        Mc = compute_metric_tensor(Jc, lw)
        M_sum += Mc.sum(dim=0, dtype=torch.float64)
    M_global = (M_sum / float(z.shape[0])).cpu().numpy()
    diag8 = np.maximum(np.diag(M_global), 1e-12)

    cw0 = _normalize_and_clamp_cw4(diag8[:4], gamma=gamma, min_ratio=min_ratio, max_ratio=max_ratio)
    cw1 = _normalize_and_clamp_cw4(diag8[4:], gamma=gamma, min_ratio=min_ratio, max_ratio=max_ratio)

    # Alternative control weights:
    var0 = np.var(g0.reshape(-1, 4).astype(np.float64), axis=0)
    var1 = np.var(g1.reshape(-1, 4).astype(np.float64), axis=0)

    qspec = DEFAULT_QUANT_SPEC
    g0_q = uint8_to_feature_np(feature_to_uint8_np(g0, qspec), qspec).astype(np.float64)
    g1_q = uint8_to_feature_np(feature_to_uint8_np(g1, qspec), qspec).astype(np.float64)
    qerr0 = np.mean((g0.astype(np.float64) - g0_q) ** 2, axis=(0, 1))
    qerr1 = np.mean((g1.astype(np.float64) - g1_q) ** 2, axis=(0, 1))

    return {
        "M_global_8x8": M_global.tolist(),
        "diag8_raw": diag8.tolist(),
        "cw0": cw0,
        "cw1": cw1,
        "var_cw0": _normalize_and_clamp_cw4(var0, gamma=gamma, min_ratio=min_ratio, max_ratio=max_ratio),
        "var_cw1": _normalize_and_clamp_cw4(var1, gamma=gamma, min_ratio=min_ratio, max_ratio=max_ratio),
        "qerr_cw0": _normalize_and_clamp_cw4(qerr0, gamma=gamma, min_ratio=min_ratio, max_ratio=max_ratio),
        "qerr_cw1": _normalize_and_clamp_cw4(qerr1, gamma=gamma, min_ratio=min_ratio, max_ratio=max_ratio),
    }


# --------------------------------------------------------------------------------------
# 5. M4-B: Local Block-Aware Decoder Metric with Exact UV + Bilinear Footprint Mapping
# --------------------------------------------------------------------------------------

@torch.no_grad()
def compute_local_block_metrics(
    decoder: FNTCDecoder,
    g0: np.ndarray,
    g1: np.ndarray,
    *,
    mat: MaterialSet,
    block0: str = "6x6",
    block1: Optional[str] = None,
    lambda_weights: Optional[torch.Tensor] = None,
    postprocess_mode: PostprocessMode = "clamp_01",
    device: str = "cpu",
) -> Dict[str, Any]:
    """Build exact block-level 4x4 & 8x8 metrics `M_block` weighted by bilinear footprint support."""
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    dec = copy.deepcopy(decoder).to(dev).eval()
    h, w = mat.height, mat.width
    b1_str = block1 or block0
    bx0, by0 = [int(x) for x in block0.lower().split("x")]
    bx1, by1 = [int(x) for x in b1_str.lower().split("x")]
    normal_slice = _get_normal_slice(mat)
    lw = (
        lambda_weights.to(dev, dtype=torch.float32)
        if lambda_weights is not None
        else torch.ones(dec.out_dim, device=dev, dtype=torch.float32)
    )

    uv = make_texel_center_uvs(h, w, device=dev)
    z = sample_latent_from_grids(g0, g1, uv)
    M_pix = torch.zeros((h * w, 8, 8), dtype=torch.float32, device="cpu")
    for s in range(0, h * w, 16384):
        zc = z[s : s + 16384]
        Jc = compute_decoder_jacobian(dec, zc, postprocess_mode=postprocess_mode, normal_slice=normal_slice)
        Mc = compute_metric_tensor(Jc, lw)
        M_pix[s : s + 16384] = Mc.cpu()
    M_pix_np = M_pix.numpy().reshape(h, w, 8, 8)  # [H, W, 8, 8]

    # Measure cross-texture 8x8 off-diagonal energy ratio
    M00 = M_pix_np[..., :4, :4]
    M11 = M_pix_np[..., 4:, 4:]
    M01 = M_pix_np[..., :4, 4:]
    norm_full_sq = float(np.mean(np.sum(M_pix_np ** 2, axis=(-2, -1))))
    norm_off_sq = float(np.mean(2.0 * np.sum(M01 ** 2, axis=(-2, -1))))
    offdiag_energy_frac = norm_off_sq / max(norm_full_sq, 1e-12)

    # Map every material texel (y, x) to Grid 0 & Grid 1 bilinear corner weights so half-res Grid 1
    # blocks receive exact bilinear support weights across adjacent output pixels!
    def _aggregate_grid_block_metrics(
        gh: int, gw: int, bx: int, by: int, slice_idx: slice
    ) -> np.ndarray:
        nbx = math.ceil(gw / bx)
        nby = math.ceil(gh / by)
        M_texel = np.zeros((gh, gw, 4, 4), dtype=np.float64)
        w_texel = np.zeros((gh, gw), dtype=np.float64)
        if gh == h and gw == w:
            M_texel[...] = M_pix_np[..., slice_idx, slice_idx]
            w_texel[...] = 1.0
        else:
            # Exact bilinear scatter-add from material pixels [h, w] onto [gh, gw] texels
            xs = (np.arange(w, dtype=np.float64) + 0.5) / float(w)
            ys = (np.arange(h, dtype=np.float64) + 0.5) / float(h)
            pos_x = xs * gw - 0.5
            pos_y = ys * gh - 0.5
            ix0 = np.floor(pos_x).astype(np.int64)
            iy0 = np.floor(pos_y).astype(np.int64)
            fx = pos_x - ix0
            fy = pos_y - iy0
            x0, x1 = ix0 % gw, (ix0 + 1) % gw
            y0, y1 = iy0 % gh, (iy0 + 1) % gh
            M_sub = M_pix_np[..., slice_idx, slice_idx].astype(np.float64)
            for oy, fy_w in ((y0, 1.0 - fy), (y1, fy)):
                for ox, fx_w in ((x0, 1.0 - fx), (x1, fx)):
                    wt = fy_w[:, None] * fx_w[None, :]  # [h, w]
                    # For small grids, np.add.at is exact for repeat-wrap boundaries
                    np.add.at(M_texel, (oy[:, None], ox[None, :]), M_sub * (wt[..., None, None] ** 2))
                    np.add.at(w_texel, (oy[:, None], ox[None, :]), wt ** 2)

        M_blk = np.zeros((nby, nbx, 4, 4), dtype=np.float64)
        for byi in range(nby):
            y_s, y_e = byi * by, min(gh, (byi + 1) * by)
            for bxi in range(nbx):
                x_s, x_e = bxi * bx, min(gw, (bxi + 1) * bx)
                wsum = float(np.sum(w_texel[y_s:y_e, x_s:x_e]))
                if wsum > 1e-12:
                    M_blk[byi, bxi] = np.sum(M_texel[y_s:y_e, x_s:x_e], axis=(0, 1)) / wsum
                else:
                    M_blk[byi, bxi] = np.mean(M_sub, axis=(0, 1)) if gh != h else np.eye(4)
        return M_blk

    M_blk0 = _aggregate_grid_block_metrics(g0.shape[0], g0.shape[1], bx0, by0, slice(0, 4))
    M_blk1 = _aggregate_grid_block_metrics(g1.shape[0], g1.shape[1], bx1, by1, slice(4, 8))

    return {
        "M_pix_8x8": M_pix_np,
        "M_blk0": M_blk0,
        "M_blk1": M_blk1,
        "M_global_8x8": np.mean(M_pix_np, axis=(0, 1)),
        "offdiag_cross_texture_energy_frac": float(offdiag_energy_frac),
    }


def evaluate_local_distortion_metrics(
    decoder: FNTCDecoder,
    g0_ref: np.ndarray,
    g1_ref: np.ndarray,
    g0_cand_list: Sequence[np.ndarray],
    g1_cand_list: Sequence[np.ndarray],
    *,
    mat: MaterialSet,
    block: str = "6x6",
    device: str = "cpu",
) -> Dict[str, Any]:
    """M4-B analysis: compare Euclidean vs Global Diag vs Local Diag vs Full Quadratic ranking."""
    bm = compute_local_block_metrics(decoder, g0_ref, g1_ref, mat=mat, block0=block, device=device)
    M_glob = bm["M_global_8x8"]
    diag_g0 = np.diag(M_glob[:4, :4])
    diag_g1 = np.diag(M_glob[4:, 4:])
    M_blk0 = bm["M_blk0"]
    M_blk1 = bm["M_blk1"]
    bx, by = [int(x) for x in block.lower().split("x")]

    def _score_grid(ref: np.ndarray, dec: np.ndarray, M_blk: np.ndarray, diag_g: np.ndarray) -> Dict[str, np.ndarray]:
        gh, gw, _ = ref.shape
        nby, nbx = M_blk.shape[:2]
        err = (dec.astype(np.float64) - ref.astype(np.float64))
        s_euclid = np.zeros((nby, nbx), dtype=np.float64)
        s_gdiag = np.zeros((nby, nbx), dtype=np.float64)
        s_ldiag = np.zeros((nby, nbx), dtype=np.float64)
        s_lfull = np.zeros((nby, nbx), dtype=np.float64)
        for byi in range(nby):
            y_s, y_e = byi * by, min(gh, (byi + 1) * by)
            for bxi in range(nbx):
                x_s, x_e = bxi * bx, min(gw, (bxi + 1) * bx)
                e = err[y_s:y_e, x_s:x_e].reshape(-1, 4)  # [K, 4]
                M_b = M_blk[byi, bxi]
                s_euclid[byi, bxi] = float(np.mean(np.sum(e * e, axis=1)))
                s_gdiag[byi, bxi] = float(np.mean(np.sum((e * e) * diag_g[None, :], axis=1)))
                s_ldiag[byi, bxi] = float(np.mean(np.sum((e * e) * np.diag(M_b)[None, :], axis=1)))
                s_lfull[byi, bxi] = float(np.mean(np.einsum("ki,ij,kj->k", e, M_b, e)))
        return {"euclid": s_euclid, "global_diag": s_gdiag, "local_diag": s_ldiag, "local_full": s_lfull}

    scores_g0 = [_score_grid(g0_ref, gc, M_blk0, diag_g0) for gc in g0_cand_list]
    scores_g1 = [_score_grid(g1_ref, gc, M_blk1, diag_g1) for gc in g1_cand_list]

    # Check how often candidate ranking flips relative to Euclidean MSE (and across metrics)
    n_c = len(g0_cand_list)
    best_euclid_g0 = np.argmin(np.stack([s["euclid"] for s in scores_g0], axis=0), axis=0)
    best_euclid_g1 = np.argmin(np.stack([s["euclid"] for s in scores_g1], axis=0), axis=0)
    best_gdiag_g0 = np.argmin(np.stack([s["global_diag"] for s in scores_g0], axis=0), axis=0)
    best_gdiag_g1 = np.argmin(np.stack([s["global_diag"] for s in scores_g1], axis=0), axis=0)
    flip_rates = {}
    for k in ("global_diag", "local_diag", "local_full"):
        best_k0 = np.argmin(np.stack([s[k] for s in scores_g0], axis=0), axis=0)
        best_k1 = np.argmin(np.stack([s[k] for s in scores_g1], axis=0), axis=0)
        flip_rates[f"g0_rank_diff_vs_euclid_{k}"] = float(np.mean(best_k0 != best_euclid_g0))
        flip_rates[f"g1_rank_diff_vs_euclid_{k}"] = float(np.mean(best_k1 != best_euclid_g1))
    flip_rates["g0_rank_diff_local_full_vs_gdiag"] = float(
        np.mean(np.argmin(np.stack([s["local_full"] for s in scores_g0], axis=0), axis=0) != best_gdiag_g0)
    )
    flip_rates["g1_rank_diff_local_full_vs_gdiag"] = float(
        np.mean(np.argmin(np.stack([s["local_full"] for s in scores_g1], axis=0), axis=0) != best_gdiag_g1)
    )
    return {
        "offdiag_cross_texture_energy_frac": bm["offdiag_cross_texture_energy_frac"],
        "num_candidates": n_c,
        **flip_rates,
        "scores_g0": scores_g0,
        "scores_g1": scores_g1,
    }


# --------------------------------------------------------------------------------------
# 6. M4-C: Decoder-Aware Valid 128-bit ASTC Block Candidate Selection
# --------------------------------------------------------------------------------------

def _kmeans_4d_cw_prototypes(
    M_blk: np.ndarray,
    k: int = 3,
    seed: int = 0,
) -> List[List[float]]:
    """Cluster local block Jacobian sensitivity diagonals into `k` representative `-cw` vectors."""
    diags = np.maximum(np.diagonal(M_blk, axis1=-2, axis2=-1).reshape(-1, 4), 1e-12)  # [N_blk, 4]
    norms = diags / np.maximum(diags.mean(axis=1, keepdims=True), 1e-12)
    if norms.shape[0] <= k:
        return [_normalize_and_clamp_cw4(norms[i % norms.shape[0]]) for i in range(k)]
    rng = np.random.default_rng(seed)
    idx = rng.choice(norms.shape[0], size=k, replace=False)
    centers = norms[idx].copy()
    for _ in range(10):
        dists = np.sum((norms[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        assign = np.argmin(dists, axis=1)
        for ci in range(k):
            mask = assign == ci
            if np.any(mask):
                centers[ci] = norms[mask].mean(axis=0)
    return [_normalize_and_clamp_cw4(centers[i], min_ratio=0.03, max_ratio=35.0) for i in range(k)]


def build_astc_candidate_configs(
    cw0: Sequence[float],
    cw1: Sequence[float],
    M_global: np.ndarray,
    *,
    M_blk0: Optional[np.ndarray] = None,
    M_blk1: Optional[np.ndarray] = None,
    num_candidates: int = 10,
    quality: str = "medium",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Construct diverse legal `astcenc` candidate encoding configs for Grid 0 and Grid 1."""
    def _make_list(
        cw_base: Sequence[float],
        M_sub: np.ndarray,
        M_blk_sub: Optional[np.ndarray],
    ) -> List[Dict[str, Any]]:
        evals, evecs = np.linalg.eigh(M_sub)
        top_vec = np.abs(evecs[:, -1])
        top2_vec = np.sqrt(np.maximum(0.0, evals[-1] * evecs[:, -1] ** 2 + evals[-2] * evecs[:, -2] ** 2))
        cw_top1 = _normalize_and_clamp_cw4(top_vec + 0.05, min_ratio=0.04, max_ratio=25.0)
        cw_top2 = _normalize_and_clamp_cw4(top2_vec + 0.05, min_ratio=0.04, max_ratio=25.0)
        cw_sqrt = _normalize_and_clamp_cw4(cw_base, gamma=0.5, min_ratio=0.05, max_ratio=20.0)
        cw_sharp = _normalize_and_clamp_cw4(cw_base, gamma=1.5, min_ratio=0.01, max_ratio=80.0)

        pool = [
            {"tag": "default_uniform", "cw": [1.0, 1.0, 1.0, 1.0], "decode_unorm8": False, "extra": []},
            {"tag": "jac_diag", "cw": list(cw_base), "decode_unorm8": False, "extra": []},
            {"tag": "jac_diag_unorm8", "cw": list(cw_base), "decode_unorm8": True, "extra": []},
            {"tag": "jac_sqrt_2plane", "cw": cw_sqrt, "decode_unorm8": False, "extra": ["-2planelimitcorrelation", "0.99"]},
            {"tag": "jac_sharp_1plane", "cw": cw_sharp, "decode_unorm8": False, "extra": ["-2planelimitcorrelation", "0.0"]},
            {"tag": "jac_top1_vec", "cw": cw_top1, "decode_unorm8": False, "extra": []},
            {"tag": "jac_top2_vec_unorm8", "cw": cw_top2, "decode_unorm8": True, "extra": ["-2planelimitcorrelation", "0.98"]},
            {"tag": "jac_diag_4part", "cw": list(cw_base), "decode_unorm8": False, "extra": ["-partitioncountlimit", "4"]},
        ]
        if M_blk_sub is not None:
            for ci, c_proto in enumerate(_kmeans_4d_cw_prototypes(M_blk_sub, k=3)):
                pool.append({"tag": f"local_km{ci}", "cw": c_proto, "decode_unorm8": False, "extra": []})
        else:
            pool.extend([
                {"tag": "uniform_2plane", "cw": [1.0, 1.0, 1.0, 1.0], "decode_unorm8": False, "extra": ["-2planelimitcorrelation", "0.99"]},
                {"tag": "uniform_4part", "cw": [1.0, 1.0, 1.0, 1.0], "decode_unorm8": True, "extra": ["-partitioncountlimit", "4"]},
            ])
        return pool[: max(1, int(num_candidates))]

    return _make_list(cw0, M_global[:4, :4], M_blk0), _make_list(cw1, M_global[4:, 4:], M_blk1)


def select_astc_block_candidates(
    decoder: FNTCDecoder,
    g0_float: np.ndarray,
    g1_float: np.ndarray,
    mat: MaterialSet,
    out_dir: Path,
    *,
    block: str = "6x6",
    quality: str = "medium",
    num_candidates: int = 10,
    selection_modes: Sequence[str] = ("latent_mse", "decoder_quad", "material_true"),
    preset: str = "performance",
    astc_codec: Optional[OfficialASTCCodec] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Generate K candidate ASTC streams per grid and run fair equal-candidate block selection.

    Guarantees:
      - Zero extra runtime bytes / metadata.
      - Standard 16B header + `128-bit/block` `.astc` validated by independent `astcenc -dl`.
      - Equal candidate pool & equal-budget `latent_mse` baseline compared directly against
        `decoder_quad` (M_block quadratic) and `material_true` (checkerboard true output error).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qspec = DEFAULT_QUANT_SPEC
    exe = astc_codec.executable if astc_codec is not None else None
    codec_dec = OfficialASTCCodec(block=block, quality=quality, astcenc_path=exe)
    bx, by = [int(x) for x in block.lower().split("x")]

    u0 = feature_to_uint8_np(g0_float, qspec)
    u1 = feature_to_uint8_np(g1_float, qspec)

    # Compute exact local M_block metrics FIRST so local sensitivity prototypes enter the pool
    bm = compute_local_block_metrics(
        decoder, g0_float, g1_float, mat=mat, block0=block, block1=block, device=device
    )
    M_blk0 = bm["M_blk0"]
    M_blk1 = bm["M_blk1"]
    M_glob = np.array(bm["M_global_8x8"], dtype=np.float64)
    diag8 = np.maximum(np.diag(M_glob), 1e-12)
    cw0 = _normalize_and_clamp_cw4(diag8[:4])
    cw1 = _normalize_and_clamp_cw4(diag8[4:])
    cfgs0, cfgs1 = build_astc_candidate_configs(
        cw0, cw1, M_glob, M_blk0=M_blk0, M_blk1=M_blk1, num_candidates=num_candidates, quality=quality
    )

    cand_dir = out_dir / "_candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)

    t_pool_start = time.perf_counter()
    cands0: List[Dict[str, Any]] = []
    cands1: List[Dict[str, Any]] = []

    for idx, cfg in enumerate(cfgs0):
        p = cand_dir / f"g0_c{idx}_{cfg['tag']}.astc"
        hdr, dt = encode_rgba_astc_custom(
            u0, p, block=block, quality=quality, channel_weights=cfg["cw"],
            decode_unorm8=cfg["decode_unorm8"], extra_args=cfg["extra"], astcenc_path=exe,
        )
        u_d, _ = codec_dec.decode_file_to_rgba(p, color_profile="linear")
        g_d = uint8_to_feature_np(u_d, qspec, dequant_mode="official")
        _, raw_blks = extract_astc_block_payloads(p.read_bytes())
        cands0.append({"cfg": cfg, "hdr": hdr, "blocks": raw_blks, "grid": g_d, "encode_s": dt})

    for idx, cfg in enumerate(cfgs1):
        p = cand_dir / f"g1_c{idx}_{cfg['tag']}.astc"
        hdr, dt = encode_rgba_astc_custom(
            u1, p, block=block, quality=quality, channel_weights=cfg["cw"],
            decode_unorm8=cfg["decode_unorm8"], extra_args=cfg["extra"], astcenc_path=exe,
        )
        u_d, _ = codec_dec.decode_file_to_rgba(p, color_profile="linear")
        g_d = uint8_to_feature_np(u_d, qspec, dequant_mode="official")
        _, raw_blks = extract_astc_block_payloads(p.read_bytes())
        cands1.append({"cfg": cfg, "hdr": hdr, "blocks": raw_blks, "grid": g_d, "encode_s": dt})
    pool_seconds = time.perf_counter() - t_pool_start

    hdr0 = cands0[0]["hdr"]
    hdr1 = cands1[0]["hdr"]

    results: Dict[str, Any] = {
        "pool_seconds": float(pool_seconds),
        "num_candidates": int(len(cands0)),
        "candidate_tags_0": [c["cfg"]["tag"] for c in cands0],
        "candidate_tags_1": [c["cfg"]["tag"] for c in cands1],
        "modes": {},
    }

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    dec_dev = copy.deepcopy(decoder).to(dev).eval()
    gt_t = torch.from_numpy(mat.tensor.astype(np.float32)).to(dev)
    h, w = mat.height, mat.width

    def _finalize_and_eval(mode_name: str, sel0: np.ndarray, sel1: np.ndarray, select_s: float) -> Dict[str, Any]:
        mdir = out_dir / mode_name
        mdir.mkdir(parents=True, exist_ok=True)
        nby0, nbx0 = sel0.shape
        nby1, nbx1 = sel1.shape
        out_blk0 = np.empty_like(cands0[0]["blocks"])
        out_blk1 = np.empty_like(cands1[0]["blocks"])
        for byi in range(nby0):
            for bxi in range(nbx0):
                out_blk0[byi, bxi] = cands0[int(sel0[byi, bxi])]["blocks"][byi, bxi]
        for byi in range(nby1):
            for bxi in range(nbx1):
                out_blk1[byi, bxi] = cands1[int(sel1[byi, bxi])]["blocks"][byi, bxi]

        p0 = mdir / "grid0.astc"
        p1 = mdir / "grid1.astc"
        p0.write_bytes(assemble_astc_bytes(hdr0, out_blk0))
        p1.write_bytes(assemble_astc_bytes(hdr1, out_blk1))

        # Independent decode via official astcenc-avx2.exe
        u0_dec, _ = codec_dec.decode_file_to_rgba(p0, color_profile="linear")
        u1_dec, _ = codec_dec.decode_file_to_rgba(p1, color_profile="linear")
        g0_dec = uint8_to_feature_np(u0_dec, qspec, dequant_mode="official")
        g1_dec = uint8_to_feature_np(u1_dec, qspec, dequant_mode="official")

        recon = decode_grids_with_decoder(decoder, g0_dec, g1_dec, h, w, device=device)
        ev = evaluate_pbr_reconstruction(mat, recon, compute_ssim=True)

        dec_path = mdir / "decoder.npz"
        dec_file_bytes = _export_decoder_npz(decoder, dec_path)
        dec_payload = int(decoder.complexity_stats()["decoder_bytes_fp32"])
        feat_payload = int(hdr0.payload_bytes + hdr1.payload_bytes)
        total_runtime = feat_payload + dec_payload

        hist0 = {cands0[i]["cfg"]["tag"]: int(np.sum(sel0 == i)) for i in range(len(cands0))}
        hist1 = {cands1[i]["cfg"]["tag"]: int(np.sum(sel1 == i)) for i in range(len(cands1))}
        normal_m = ev["per_map"].get("normal", {})
        albedo_m = ev["per_map"].get("albedo", {})
        rough_m = ev["per_map"].get("roughness", {})
        metal_m = ev["per_map"].get("metalness", ev["per_map"].get("metallic", {}))
        ao_m = ev["per_map"].get("ao", {})
        height_m = ev["per_map"].get("height", {})
        ssim_vals = [float(v["ssim"]) for v in ev["per_map"].values() if "ssim" in v and math.isfinite(float(v["ssim"]))]
        e0_mse = float(np.mean((g0_float - g0_dec) ** 2))
        e1_mse = float(np.mean((g1_float - g1_dec) ** 2))
        comb_latent_mse = float((e0_mse * g0_float.size + e1_mse * g1_float.size) / float(g0_float.size + g1_float.size))
        total_package = int(p0.stat().st_size + p1.stat().st_size + dec_file_bytes)
        expected_f_bytes = int(16 + hdr0.payload_bytes + 16 + hdr1.payload_bytes)
        actual_f_bytes = int(p0.stat().st_size + p1.stat().st_size)
        return {
            "mode": mode_name,
            "channel_weighted_psnr": float(ev["overall"]["channel_weighted_psnr"]),
            "macro_map_psnr": float(ev["overall"]["macro_map_psnr"]),
            "semantic_weighted_psnr": float(ev["overall"]["semantic_weighted_psnr"]),
            "mean_ssim": float(np.mean(ssim_vals)) if ssim_vals else float("nan"),
            "albedo_psnr": float(albedo_m.get("psnr", float("nan"))),
            "albedo_ssim": float(albedo_m.get("ssim", float("nan"))),
            "normal_psnr": float(normal_m.get("psnr", float("nan"))),
            "normal_ang_mean_deg": float(normal_m.get("ang_mean_deg", float("nan"))),
            "normal_ang_p95_deg": float(normal_m.get("ang_p95_deg", float("nan"))),
            "roughness_psnr": float(rough_m.get("psnr", float("nan"))),
            "metalness_psnr": float(metal_m.get("psnr", float("nan"))),
            "ao_psnr": float(ao_m.get("psnr", float("nan"))),
            "height_psnr": float(height_m.get("psnr", float("nan"))),
            "latent_mse": comb_latent_mse,
            "latent_grid0_mse": e0_mse,
            "latent_grid1_mse": e1_mse,
            "feature_payload_bytes": feat_payload,
            "decoder_payload_bytes": dec_payload,
            "decoder_payload_bytes_fp16": int(decoder.complexity_stats()["decoder_bytes_fp16"]),
            "metadata_bytes": 0,
            "total_runtime_bytes": int(total_runtime),
            "total_package_bytes": int(total_package),
            "bpp_runtime": 8.0 * float(total_runtime) / float(mat.num_pixels),
            "bpp_package": 8.0 * float(total_package) / float(mat.num_pixels),
            "select_seconds": float(select_s),
            "total_seconds": float(pool_seconds + select_s),
            "all_valid_128bit": bool(actual_f_bytes == expected_f_bytes),
            "cand_hist_g0": hist0,
            "cand_hist_g1": hist1,
            "p0_path": str(p0),
            "p1_path": str(p1),
            "dec_path": str(dec_path),
            "per_map_json": json.dumps(ev["per_map"], ensure_ascii=False),
        }

    # Evaluate individual single-candidate baseline (index 0 = default uniform, index 1 = global jac_diag)
    nby0, nbx0 = M_blk0.shape[:2]
    nby1, nbx1 = M_blk1.shape[:2]
    results["modes"]["single_default"] = _finalize_and_eval(
        "single_default",
        np.zeros((nby0, nbx0), dtype=np.int32),
        np.zeros((nby1, nbx1), dtype=np.int32),
        0.0,
    )
    if len(cands0) > 1:
        results["modes"]["single_jac_diag"] = _finalize_and_eval(
            "single_jac_diag",
            np.ones((nby0, nbx0), dtype=np.int32),
            np.ones((nby1, nbx1), dtype=np.int32),
            0.0,
        )

    for mode in selection_modes:
        t_sel0 = time.perf_counter()
        if mode in ("latent_mse", "decoder_quad"):
            def _pick_grid(g_ref: np.ndarray, cands: List[Dict[str, Any]], M_b: np.ndarray) -> np.ndarray:
                gh, gw, _ = g_ref.shape
                nby_g, nbx_g = M_b.shape[:2]
                scores = np.zeros((len(cands), nby_g, nbx_g), dtype=np.float64)
                for ci, c in enumerate(cands):
                    err = c["grid"].astype(np.float64) - g_ref.astype(np.float64)
                    for byi in range(nby_g):
                        ys, ye = byi * by, min(gh, (byi + 1) * by)
                        for bxi in range(nbx_g):
                            xs, xe = bxi * bx, min(gw, (bxi + 1) * bx)
                            e = err[ys:ye, xs:xe].reshape(-1, 4)
                            if mode == "latent_mse":
                                scores[ci, byi, bxi] = float(np.mean(np.sum(e * e, axis=1)))
                            else:
                                scores[ci, byi, bxi] = float(np.mean(np.einsum("ki,ij,kj->k", e, M_b[byi, bxi], e)))
                return np.argmin(scores, axis=0).astype(np.int32)

            sel0 = _pick_grid(g0_float, cands0, M_blk0)
            sel1 = _pick_grid(g1_float, cands1, M_blk1)

        elif mode == "material_true":
            # Alternating Grid0 / Grid1 checkerboard optimization respecting exact bilinear border coupling!
            # Start from decoder_quad initialization (warm-start)
            def _init_quad(g_ref: np.ndarray, cands: List[Dict[str, Any]], M_b: np.ndarray) -> np.ndarray:
                gh, gw, _ = g_ref.shape
                nby_g, nbx_g = M_b.shape[:2]
                sc = np.zeros((len(cands), nby_g, nbx_g), dtype=np.float64)
                for ci, c in enumerate(cands):
                    err = c["grid"].astype(np.float64) - g_ref.astype(np.float64)
                    for byi in range(nby_g):
                        ys, ye = byi * by, min(gh, (byi + 1) * by)
                        for bxi in range(nbx_g):
                            xs, xe = bxi * bx, min(gw, (bxi + 1) * bx)
                            e = err[ys:ye, xs:xe].reshape(-1, 4)
                            sc[ci, byi, bxi] = float(np.mean(np.einsum("ki,ij,kj->k", e, M_b[byi, bxi], e)))
                return np.argmin(sc, axis=0).astype(np.int32)

            sel0 = _init_quad(g0_float, cands0, M_blk0)
            sel1 = _init_quad(g1_float, cands1, M_blk1)

            def _compose_grid(sel: np.ndarray, cands: List[Dict[str, Any]], gh: int, gw: int) -> np.ndarray:
                out = np.empty((gh, gw, 4), dtype=np.float32)
                nby_g, nbx_g = sel.shape
                for byi in range(nby_g):
                    ys, ye = byi * by, min(gh, (byi + 1) * by)
                    for bxi in range(nbx_g):
                        xs, xe = bxi * bx, min(gw, (bxi + 1) * bx)
                        out[ys:ye, xs:xe] = cands[int(sel[byi, bxi])]["grid"][ys:ye, xs:xe]
                return out

            g0_cur = _compose_grid(sel0, cands0, g0_float.shape[0], g0_float.shape[1])
            g1_cur = _compose_grid(sel1, cands1, g1_float.shape[0], g1_float.shape[1])

            # Precompute decoded candidate images [K, H, W, C] against fixed other grid with 2-phase
            # checkerboard block updates (only patches sharing bilinear support interact!)
            with torch.no_grad():
                # 1) Optimize Grid 0 (direct texel-aligned when full-res, or checkerboard if resampled)
                #    Full-res Grid0 has zero cross-block coupling at texel centers; for general support we
                #    evaluate per-candidate full-frame output error over each block's exact material ROI.
                t_g1_cur = torch.from_numpy(g1_cur).to(dev)
                uv_all = make_texel_center_uvs(h, w, device=dev)
                z1_cur = (
                    t_g1_cur.reshape(-1, 4)
                    if (g1_cur.shape[0] == h and g1_cur.shape[1] == w)
                    else sample_bilinear_repeat(t_g1_cur, uv_all)
                )
                gt_flat = gt_t.reshape(h * w, mat.num_channels)

                # Pass 1: Grid 0 block selection under true material MSE
                err_c0 = np.zeros((len(cands0), nby0, nbx0), dtype=np.float64)
                for ci, c in enumerate(cands0):
                    t_g0c = torch.from_numpy(c["grid"]).to(dev)
                    z0c = (
                        t_g0c.reshape(-1, 4)
                        if (t_g0c.shape[0] == h and t_g0c.shape[1] == w)
                        else sample_bilinear_repeat(t_g0c, uv_all)
                    )
                    zc = torch.cat([z0c, z1_cur], dim=-1)
                    pred_c = dec_dev(zc).clamp(0.0, 1.0)
                    px_err = torch.mean((pred_c - gt_flat) ** 2, dim=-1).reshape(h, w).cpu().numpy()
                    for byi in range(nby0):
                        ys, ye = byi * by, min(h, (byi + 1) * by)
                        for bxi in range(nbx0):
                            xs, xe = bxi * bx, min(w, (bxi + 1) * bx)
                            err_c0[ci, byi, bxi] = float(np.mean(px_err[ys:ye, xs:xe]))
                sel0 = np.argmin(err_c0, axis=0).astype(np.int32)
                g0_cur = _compose_grid(sel0, cands0, g0_float.shape[0], g0_float.shape[1])

                # Pass 2: Grid 1 block selection with 2x2 checkerboard passes to capture cross-block bilinear coupling!
                t_g0_cur = torch.from_numpy(g0_cur).to(dev)
                z0_cur = (
                    t_g0_cur.reshape(-1, 4)
                    if (g0_cur.shape[0] == h and g0_cur.shape[1] == w)
                    else sample_bilinear_repeat(t_g0_cur, uv_all)
                )
                scale_y = h / float(g1_cur.shape[0])
                scale_x = w / float(g1_cur.shape[1])

                # Evaluate 4 checkerboard phases (par_y in {0,1}, par_x in {0,1}) where active blocks
                # do not share a 1-texel bilinear border!
                for par_y in (0, 1):
                    for par_x in (0, 1):
                        best_err_phase = np.full((nby1, nbx1), float("inf"), dtype=np.float64)
                        best_ci_phase = sel1.copy()
                        for ci, c in enumerate(cands1):
                            # Build patched grid where ONLY (byi%2==par_y and bxi%2==par_x) blocks take candidate ci
                            g1_trial = g1_cur.copy()
                            for byi in range(par_y, nby1, 2):
                                ys, ye = byi * by, min(g1_cur.shape[0], (byi + 1) * by)
                                for bxi in range(par_x, nbx1, 2):
                                    xs, xe = bxi * bx, min(g1_cur.shape[1], (bxi + 1) * bx)
                                    g1_trial[ys:ye, xs:xe] = c["grid"][ys:ye, xs:xe]
                            t_g1t = torch.from_numpy(g1_trial).to(dev)
                            z1t = (
                                t_g1t.reshape(-1, 4)
                                if (g1_trial.shape[0] == h and g1_trial.shape[1] == w)
                                else sample_bilinear_repeat(t_g1t, uv_all)
                            )
                            pred_t = dec_dev(torch.cat([z0_cur, z1t], dim=-1)).clamp(0.0, 1.0)
                            px_err = torch.mean((pred_t - gt_flat) ** 2, dim=-1).reshape(h, w).cpu().numpy()

                            # Score each active block over its exact UV material footprint (+1 texel halo)
                            pad_out = max(1, int(math.ceil(scale_y)))
                            for byi in range(par_y, nby1, 2):
                                my_s = max(0, int(math.floor(byi * by * scale_y)) - pad_out)
                                my_e = min(h, int(math.ceil((byi + 1) * by * scale_y)) + pad_out)
                                for bxi in range(par_x, nbx1, 2):
                                    mx_s = max(0, int(math.floor(bxi * bx * scale_x)) - pad_out)
                                    mx_e = min(w, int(math.ceil((bxi + 1) * bx * scale_x)) + pad_out)
                                    val = float(np.mean(px_err[my_s:my_e, mx_s:mx_e]))
                                    if val < best_err_phase[byi, bxi]:
                                        best_err_phase[byi, bxi] = val
                                        best_ci_phase[byi, bxi] = ci
                        for byi in range(par_y, nby1, 2):
                            for bxi in range(par_x, nbx1, 2):
                                sel1[byi, bxi] = best_ci_phase[byi, bxi]
                        g1_cur = _compose_grid(sel1, cands1, g1_float.shape[0], g1_float.shape[1])

                # Pass 3: re-pick Grid 0 given updated Grid 1
                t_g1_cur = torch.from_numpy(g1_cur).to(dev)
                z1_cur = (
                    t_g1_cur.reshape(-1, 4)
                    if (g1_cur.shape[0] == h and g1_cur.shape[1] == w)
                    else sample_bilinear_repeat(t_g1_cur, uv_all)
                )
                err_c0_2 = np.zeros((len(cands0), nby0, nbx0), dtype=np.float64)
                for ci, c in enumerate(cands0):
                    t_g0c = torch.from_numpy(c["grid"]).to(dev)
                    z0c = (
                        t_g0c.reshape(-1, 4)
                        if (t_g0c.shape[0] == h and t_g0c.shape[1] == w)
                        else sample_bilinear_repeat(t_g0c, uv_all)
                    )
                    pred_c = dec_dev(torch.cat([z0c, z1_cur], dim=-1)).clamp(0.0, 1.0)
                    px_err = torch.mean((pred_c - gt_flat) ** 2, dim=-1).reshape(h, w).cpu().numpy()
                    for byi in range(nby0):
                        ys, ye = byi * by, min(h, (byi + 1) * by)
                        for bxi in range(nbx0):
                            xs, xe = bxi * bx, min(w, (bxi + 1) * bx)
                            err_c0_2[ci, byi, bxi] = float(np.mean(px_err[ys:ye, xs:xe]))
                sel0 = np.argmin(err_c0_2, axis=0).astype(np.int32)
        else:
            raise ValueError(f"Unknown selection mode {mode!r}")

        dt_sel = time.perf_counter() - t_sel0
        results["modes"][mode] = _finalize_and_eval(mode, sel0, sel1, dt_sel)

    return results


# --------------------------------------------------------------------------------------
# 7. M4-D: Per-Grid Invertible 4x4 Latent Basis Transformation (Exploratory)
# --------------------------------------------------------------------------------------

def _fit_safe_box_affine(
    grid: np.ndarray,
    R4: np.ndarray,
    *,
    qspec: FNTCQuantSpec = DEFAULT_QUANT_SPEC,
    clip_percentile: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute `z' = s_diag (R4 (z - mu)) + c_mid` guaranteed to map into `[quant_min, quant_max]`."""
    X = grid.reshape(-1, 4).astype(np.float64)
    mu = X.mean(axis=0)  # [4]
    Y = (X - mu) @ R4.T  # [N, 4]
    if clip_percentile > 0.0:
        lo = np.percentile(Y, clip_percentile, axis=0)
        hi = np.percentile(Y, 100.0 - clip_percentile, axis=0)
    else:
        lo = Y.min(axis=0)
        hi = Y.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    target_span = float(qspec.quant_max - qspec.quant_min) * 0.996  # tiny margin for ASTC rounding
    scale = target_span / span
    # Check actual clipping fraction if any
    s_diag = scale
    c_mid = 0.5 * (qspec.quant_min + qspec.quant_max) - 0.5 * s_diag * (lo + hi)
    A = np.diag(s_diag) @ R4  # [4, 4] invertible
    c = c_mid - A @ mu        # [4]
    Y_final = X @ A.T + c[None, :]
    clipped_frac = float(np.mean((Y_final < qspec.quant_min) | (Y_final > qspec.quant_max)))
    Y_final = np.clip(Y_final, qspec.quant_min, qspec.quant_max)
    return A, c, Y_final.reshape(grid.shape).astype(np.float32), clipped_frac


def apply_latent_basis_transform(
    decoder: FNTCDecoder,
    g0: np.ndarray,
    g1: np.ndarray,
    *,
    method: Literal[
        "identity", "pca_rotation", "constrained_scaling", "decoder_metric_rotation", "small_joint_opt"
    ] = "identity",
    mat: Optional[MaterialSet] = None,
    device: str = "cpu",
) -> Tuple[FNTCDecoder, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Transform `g0`, `g1` independently via 4x4 invertible affine maps and compensate decoder `(W, b)`."""
    if decoder.activation == "exp003_mlp" or decoder.linear is None:
        raise ValueError("M4-D invertible basis transform requires single-layer linear FNTC decoder")

    qspec = DEFAULT_QUANT_SPEC
    if method == "identity":
        return copy.deepcopy(decoder), g0.copy(), g1.copy(), {
            "method": "identity",
            "pre_quant_max_output_diff": 0.0,
            "cond_A0": 1.0,
            "cond_A1": 1.0,
            "clipped_frac_g0": 0.0,
            "clipped_frac_g1": 0.0,
        }

    def _get_R(grid: np.ndarray, M_sub: Optional[np.ndarray]) -> np.ndarray:
        X = grid.reshape(-1, 4).astype(np.float64)
        Xc = X - X.mean(axis=0, keepdims=True)
        if method == "constrained_scaling":
            return np.eye(4, dtype=np.float64)
        if method == "pca_rotation":
            cov = (Xc.T @ Xc) / float(X.shape[0])
            evals, evecs = np.linalg.eigh(cov)
            R = evecs[:, ::-1].T  # rows are principal directions
            if np.linalg.det(R) < 0:
                R[0] *= -1.0
            return R
        if method in ("decoder_metric_rotation", "small_joint_opt"):
            assert M_sub is not None
            # Eigenbasis of local/global metric M_sub aligns independent ASTC quantization axes
            # with orthogonal decoder-sensitivity eigenvectors!
            evals, evecs = np.linalg.eigh(M_sub)
            R = evecs[:, ::-1].T
            if np.linalg.det(R) < 0:
                R[0] *= -1.0
            return R
        raise ValueError(f"Unknown M4-D method {method!r}")

    M_glob = None
    if method in ("decoder_metric_rotation", "small_joint_opt"):
        cw_info = compute_global_channel_weights(decoder, g0, g1, mat=mat, device=device)
        M_glob = np.array(cw_info["M_global_8x8"], dtype=np.float64)

    R0 = _get_R(g0, M_glob[:4, :4] if M_glob is not None else None)
    R1 = _get_R(g1, M_glob[4:, 4:] if M_glob is not None else None)

    if method == "small_joint_opt":
        # Tiny gradient optimization of two 4x4 Cayley orthogonal matrices + log-scales to balance
        # per-channel range vs M_global sensitivity
        opt_dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        M8 = M_glob if M_glob is not None else np.eye(8)
        X0 = g0.reshape(-1, 4).astype(np.float64)
        X1 = g1.reshape(-1, 4).astype(np.float64)
        mu0, mu1 = X0.mean(axis=0), X1.mean(axis=0)
        tX0 = torch.from_numpy((X0 - mu0).astype(np.float32)).to(opt_dev)
        tX1 = torch.from_numpy((X1 - mu1).astype(np.float32)).to(opt_dev)
        tM0 = torch.from_numpy(M8[:4, :4].astype(np.float32)).to(opt_dev)
        tM1 = torch.from_numpy(M8[4:, 4:].astype(np.float32)).to(opt_dev)

        S0 = nn.Parameter(torch.zeros((4, 4), dtype=torch.float32, device=opt_dev))
        S1 = nn.Parameter(torch.zeros((4, 4), dtype=torch.float32, device=opt_dev))
        tR0_base = torch.from_numpy(R0.astype(np.float32)).to(opt_dev)
        tR1_base = torch.from_numpy(R1.astype(np.float32)).to(opt_dev)
        opt = torch.optim.Adam([S0, S1], lr=0.05)
        eye4 = torch.eye(4, dtype=torch.float32, device=opt_dev)
        for _ in range(120):
            opt.zero_grad()
            K0 = S0 - S0.t()
            K1 = S1 - S1.t()
            Q0 = torch.linalg.solve(eye4 + K0, eye4 - K0) @ tR0_base
            Q1 = torch.linalg.solve(eye4 + K1, eye4 - K1) @ tR1_base
            Y0 = tX0 @ Q0.t()
            Y1 = tX1 @ Q1.t()
            sp0 = (Y0.max(dim=0).values - Y0.min(dim=0).values).clamp_min(1e-4)
            sp1 = (Y1.max(dim=0).values - Y1.min(dim=0).values).clamp_min(1e-4)
            M0p = Q0 @ tM0 @ Q0.t()
            M1p = Q1 @ tM1 @ Q1.t()
            loss = torch.sum((sp0 ** 2) * torch.diag(M0p).clamp_min(0.0)) + torch.sum(
                (sp1 ** 2) * torch.diag(M1p).clamp_min(0.0)
            )
            loss.backward()
            opt.step()
        with torch.no_grad():
            K0, K1 = S0 - S0.t(), S1 - S1.t()
            R0 = (torch.linalg.solve(eye4 + K0, eye4 - K0) @ tR0_base).detach().cpu().numpy().astype(np.float64)
            R1 = (torch.linalg.solve(eye4 + K1, eye4 - K1) @ tR1_base).detach().cpu().numpy().astype(np.float64)

    A0, c0, g0_new, clip0 = _fit_safe_box_affine(g0, R0, qspec=qspec)
    A1, c1, g1_new, clip1 = _fit_safe_box_affine(g1, R1, qspec=qspec)

    dec_new = copy.deepcopy(decoder).cpu()
    assert dec_new.linear is not None
    W = dec_new.linear.weight.detach().numpy()[:, :8].astype(np.float64)
    if dec_new.extra_const_one:
        w_const = dec_new.linear.weight.detach().numpy()[:, 8].astype(np.float64)
        b_extra = (
            dec_new.extra_bias.detach().numpy().astype(np.float64)
            if dec_new.extra_bias is not None
            else np.zeros(dec_new.out_dim, dtype=np.float64)
        )
        b = w_const + b_extra
    else:
        b = (
            dec_new.linear.bias.detach().numpy().astype(np.float64)
            if dec_new.linear.bias is not None
            else np.zeros(dec_new.out_dim, dtype=np.float64)
        )

    A0_inv = np.linalg.inv(A0)
    A1_inv = np.linalg.inv(A1)
    A_inv = np.zeros((8, 8), dtype=np.float64)
    A_inv[:4, :4] = A0_inv
    A_inv[4:, 4:] = A1_inv
    c8 = np.concatenate([c0, c1], axis=0)

    W_new = W @ A_inv
    b_new = b - W_new @ c8
    with torch.no_grad():
        dec_new.linear.weight[:, :8].copy_(torch.from_numpy(W_new.astype(np.float32)))
        if dec_new.extra_const_one:
            dec_new.linear.weight[:, 8].zero_()
            if dec_new.extra_bias is not None:
                dec_new.extra_bias.copy_(torch.from_numpy(b_new.astype(np.float32)))
        elif dec_new.linear.bias is not None:
            dec_new.linear.bias.copy_(torch.from_numpy(b_new.astype(np.float32)))

    # Verify exact pre-quantization equivalence on full image
    h = mat.height if mat is not None else g0.shape[0]
    w = mat.width if mat is not None else g0.shape[1]
    out_orig = decode_grids_with_decoder(decoder, g0, g1, h, w, device="cpu")
    out_xfm = decode_grids_with_decoder(dec_new, g0_new, g1_new, h, w, device="cpu")
    pre_quant_diff = float(np.max(np.abs(out_orig - out_xfm)))

    return dec_new, g0_new, g1_new, {
        "method": method,
        "pre_quant_max_output_diff": pre_quant_diff,
        "cond_A0": float(np.linalg.cond(A0)),
        "cond_A1": float(np.linalg.cond(A1)),
        "clipped_frac_g0": float(clip0),
        "clipped_frac_g1": float(clip1),
        "A0": A0.tolist(),
        "c0": c0.tolist(),
        "A1": A1.tolist(),
        "c1": c1.tolist(),
    }
