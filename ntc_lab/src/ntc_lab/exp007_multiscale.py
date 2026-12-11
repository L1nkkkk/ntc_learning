"""EXP-007 Task 7: Generalized Implicit Hardware LOD (`lod1 = lod0 + log2(R1/R0)`) & Multi-Scale ASTC-Native Training."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .codecs.astc_aware import (
    compute_feature_regularization_loss,
    decode_grids_with_decoder,
    fine_tune_decoder_post_astc,
)
from .codecs.astc_codec import OfficialASTCCodec
from .data.pbr import MaterialSet, load_pbr_material
from .exp005_rd_filtering import (
    _normalize_vectors,
    bilinear_sample_material_physical,
    bilinear_sample_tensor_linear,
    build_material_mip_chain,
    compute_astc_mip_chain_payload_bytes,
    evaluate_pbr_shaded_rendering,
)
from .exp006_baseline import (
    ASTCEncodeCache,
    build_candidate_pool_for_grids,
    evaluate_pbr_all_psnrs,
    select_blocks_from_pools,
)
from .exp006_decoders import FlexibleDecoder, FlexibleDecoderFNTCModel
from .exp006_multiscale import _downsample_grid_torch_2x, _optimize_mip_features_for_shared_decoder
from .exp007_baseline import (
    EXP007Config,
    _rotate_flex_model,
    exp007_reports_dir,
    exp007_root,
    get_or_train_affine_checkpoint,
)
from .exp007_native_param import (
    ASTCNativeDualGridModel,
    LegalASTCNativeGrid,
    build_curated_legal_mode_bank,
    reselect_best_legal_modes_vectorized,
)
from .fntc_train import compute_fntc_loss_weights
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCDecoder,
    _export_decoder_npz,
    make_texel_center_uvs,
    sample_bilinear_repeat,
    uint8_to_feature_np,
)
from .pbr_metrics import evaluate_pbr_reconstruction


# --------------------------------------------------------------------------------------
# 1. Exact Generalized GPU Hardware Implicit LOD Formula (Arbitrary R0, R1, Anisotropy)
# --------------------------------------------------------------------------------------

def compute_hw_lod_general(
    lod_screen: float,
    *,
    ref_size: int,
    tex_size: int,
    max_mip_tex: int,
    uv_aniso_ratio: float = 1.0,
) -> float:
    """Exact GPU hardware TMU implicit LOD mapping for arbitrary texture resolution `tex_size`.

    Given screen-space Jacobian `|du/dx| = 2^lod_screen / ref_size` (adjusted by UV derivative scaling):
        lod_raw = lod_screen + log2(tex_size / ref_size) + 0.5 * log2(uv_aniso_ratio)
        lod_clamped = clamp(lod_raw, 0.0, float(max_mip_tex))

    Crucially, for non-half pairs like `(1.00R, 0.25R)`, `lod1_raw = lod0_raw + log2(R1/R0) = lod0_raw - 2.0`,
    NOT a fixed `-1.0` offset!
    """
    lod_raw = float(lod_screen) + math.log2(max(float(tex_size), 1.0) / max(float(ref_size), 1.0)) + 0.5 * math.log2(max(float(uv_aniso_ratio), 1e-6))
    return float(max(0.0, min(float(max_mip_tex), lod_raw)))


def _sample_trilinear_pyramid_torch(
    pyr: Sequence[torch.Tensor],
    uv: torch.Tensor,
    lod_val: float,
) -> torch.Tensor:
    l0 = int(math.floor(lod_val))
    l1 = min(len(pyr) - 1, l0 + 1)
    a = float(lod_val - l0)
    z0 = sample_bilinear_repeat(pyr[l0], uv, use_grid_sample=pyr[l0].is_cuda)
    if l1 == l0 or a <= 1e-6:
        return z0
    z1 = sample_bilinear_repeat(pyr[l1], uv, use_grid_sample=pyr[l1].is_cuda)
    return (1.0 - a) * z0 + a * z1


def _sample_trilinear_pyramid_np(
    pyr: Sequence[np.ndarray],
    uv: torch.Tensor,
    lod_val: float,
) -> np.ndarray:
    l0 = int(math.floor(lod_val))
    l1 = min(len(pyr) - 1, l0 + 1)
    a = float(lod_val - l0)
    z0 = bilinear_sample_tensor_linear(pyr[l0], uv)
    if l1 == l0 or a <= 1e-6:
        return z0
    z1 = bilinear_sample_tensor_linear(pyr[l1], uv)
    return (1.0 - a) * z0 + a * z1


# --------------------------------------------------------------------------------------
# 2. Multi-Scale Trainers (Free Grid Affine vs ASTC-Native N3 Mip 0 Joint Training)
# --------------------------------------------------------------------------------------

def train_multiscale_affine_general(
    cfg: EXP007Config,
    mat: MaterialSet,
    *,
    res_pair: Tuple[float, float] = (1.0, 0.5),
    block: str = "6x6",
    seed: int = 0,
    max_mip: int = 4,
    use_astc_native_mip0: bool = False,
    mip_weights: Sequence[float] = (1.0, 0.35, 0.25, 0.15, 0.10),
    device: str = "cuda",
) -> Tuple[Any, float]:
    """Multi-scale joint training with exact `lod1 = lod0 + log2(R1/R0)` + trilinear + grazing UV derivatives.

    Supports both Free Feature Grid (`FlexibleDecoderFNTCModel`) and `LegalASTCNativeGrid` (`N3`) at Mip 0!
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(int(seed))
    sz = mat.height
    spec = cfg.train_spec_for_size(sz, device=str(dev))
    bx, by = [int(x) for x in block.lower().split("x")]

    if use_astc_native_mip0:
        # Warm-start from trained Affine checkpoint -> reselect curated modes -> ASTC-Native multi-scale refine!
        m_aff, _, t_warm = get_or_train_affine_checkpoint(
            cfg, mat, preset="custom", block=block, seed=seed, variant="A_affine", res_pair=res_pair,
        )
        bank = build_curated_legal_mode_bank(bx, by)
        g0_w = m_aff.grids[0].detach().numpy()
        g1_w = m_aff.grids[1].detach().numpy()
        ng0 = reselect_best_legal_modes_vectorized(
            LegalASTCNativeGrid.from_uniform_mode(g0_w.shape[0], g0_w.shape[1], bx, by, bank[0]),
            g0_w, bank,
        )
        ng1 = reselect_best_legal_modes_vectorized(
            LegalASTCNativeGrid.from_uniform_mode(g1_w.shape[0], g1_w.shape[1], bx, by, bank[0]),
            g1_w, bank,
        )
        model: nn.Module = ASTCNativeDualGridModel(sz, mat.width, ng0, ng1, copy.deepcopy(m_aff.decoder), use_quant_ste=True).to(dev)
        steps = max(900, int(spec.steps) // 2)
        grid_params = list(model.grid0.parameters()) + list(model.grid1.parameters())
        dec_params = list(model.decoder.parameters())
    else:
        r0 = (max(8, int(round(sz * res_pair[0]))), max(8, int(round(sz * res_pair[0]))))
        r1 = (max(8, int(round(sz * res_pair[1]))), max(8, int(round(sz * res_pair[1]))))
        model = FlexibleDecoderFNTCModel(sz, mat.width, mat.num_channels, variant="A_affine", preset="performance", seed=seed)
        gen_init = torch.Generator().manual_seed(int(seed))
        model.grids = nn.ParameterList([
            nn.Parameter((torch.rand(r0[0], r0[1], 4, generator=gen_init) * 2.0 - 1.0) * 0.05),
            nn.Parameter((torch.rand(r1[0], r1[1], 4, generator=gen_init) * 2.0 - 1.0) * 0.05),
        ])
        model = model.to(dev)
        steps = int(spec.steps)
        model.max_iter = steps
        grid_params = list(model.grids.parameters())
        dec_params = list(model.decoder.parameters())
        t_warm = 0.0

    gt_mips = build_material_mip_chain(mat.tensor, mat, max_mip=max_mip)
    gt_mip_t = [torch.from_numpy(m.tensor.astype(np.float32)).to(dev) for m in gt_mips]
    uv_mips = [make_texel_center_uvs(m.height, m.width, device=dev) for m in gt_mips]
    lw = compute_fntc_loss_weights(mat).to(dev).view(1, mat.num_channels)

    opt = torch.optim.Adam([
        {"params": grid_params, "lr": 0.008 if not use_astc_native_mip0 else 0.006},
        {"params": dec_params, "lr": 0.004},
    ])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0003)
    gen = torch.Generator(device=dev).manual_seed(int(seed) + 771)

    t0 = time.perf_counter()
    model.train()
    for step_idx in range(steps):
        if hasattr(model, "current_iter"):
            model.current_iter = step_idx
        opt.zero_grad(set_to_none=True)

        if use_astc_native_mip0:
            g0_eff, g1_eff = model.reconstruct_grids()
        else:
            g0_eff, g1_eff = model._effective_grids()

        r0_sz = g0_eff.shape[0]
        r1_sz = g1_eff.shape[0]
        pyr0 = [g0_eff]
        pyr1 = [g1_eff]
        while pyr0[-1].shape[0] > 4 and len(pyr0) <= max_mip:
            pyr0.append(_downsample_grid_torch_2x(pyr0[-1]))
        while pyr1[-1].shape[0] > 4 and len(pyr1) <= max_mip:
            pyr1.append(_downsample_grid_torch_2x(pyr1[-1]))

        total_loss = g0_eff.new_zeros(())
        # Mip 0 centers + subpixel jitter (note: if r0_sz < sz, lod0_raw is clamped to 0.0)
        n0 = int(spec.samples_per_step) // 2
        idx0 = torch.randint(0, sz * sz, (n0,), generator=gen, device=dev)
        uv0_c = uv_mips[0].index_select(0, idx0)
        jit = (torch.rand((n0, 2), generator=gen, device=dev) * 2.0 - 1.0) * (0.5 / float(sz))
        uv0_s = torch.remainder(uv0_c + jit, 1.0)
        uv0_b = torch.cat([uv0_c, uv0_s], dim=0)
        y0_c = gt_mip_t[0].reshape(-1, mat.num_channels).index_select(0, idx0)
        y0_s = sample_bilinear_repeat(gt_mip_t[0], uv0_s, use_grid_sample=True)
        y0_b = torch.cat([y0_c, y0_s], dim=0)
        z0_b = torch.cat([
            sample_bilinear_repeat(pyr0[0], uv0_b, use_grid_sample=True),
            sample_bilinear_repeat(pyr1[0], uv0_b, use_grid_sample=True),
        ], dim=-1)
        p0 = model.decoder(z0_b).clamp(0.0, 1.0) if not use_astc_native_mip0 else model.decoder(z0_b)
        p0_b = p0.clamp(0.0, 1.0)
        total_loss = total_loss + float(mip_weights[0]) * torch.mean(((p0 + (p0_b - p0).detach() - y0_b) ** 2) * lw)

        # Mip 1..max_mip under GENERALIZED implicit LOD formula
        for lv in range(1, max_mip + 1):
            gt_m = gt_mip_t[lv]
            mh, mw = gt_m.shape[:2]
            uv_m = uv_mips[lv]
            if mh * mw > 4096:
                idx_m = torch.randint(0, mh * mw, (4096,), generator=gen, device=dev)
                uv_mb = uv_m.index_select(0, idx_m)
                ym_b = gt_m.reshape(-1, mat.num_channels).index_select(0, idx_m)
            else:
                uv_mb = uv_m
                ym_b = gt_m.reshape(-1, mat.num_channels)

            lod0 = compute_hw_lod_general(float(lv), ref_size=sz, tex_size=r0_sz, max_mip_tex=len(pyr0) - 1)
            lod1 = compute_hw_lod_general(float(lv), ref_size=sz, tex_size=r1_sz, max_mip_tex=len(pyr1) - 1)
            zm0 = _sample_trilinear_pyramid_torch(pyr0, uv_mb, lod0)
            zm1 = _sample_trilinear_pyramid_torch(pyr1, uv_mb, lod1)
            pm = model.decoder(torch.cat([zm0, zm1], dim=-1))
            pm_b = pm.clamp(0.0, 1.0)
            total_loss = total_loss + float(mip_weights[lv]) * torch.mean(((pm + (pm_b - pm).detach() - ym_b) ** 2) * lw)

        # Continuous random trilinear + varied UV derivative (including grazing aniso=1.0..2.0)
        lod_r = float(torch.rand((), generator=gen, device=dev).item() * 2.5)
        aniso = 1.0 + float(torch.rand((), generator=gen, device=dev).item())  # 1.0..2.0
        lod0_t = compute_hw_lod_general(lod_r, ref_size=sz, tex_size=r0_sz, max_mip_tex=len(pyr0) - 1, uv_aniso_ratio=aniso)
        lod1_t = compute_hw_lod_general(lod_r, ref_size=sz, tex_size=r1_sz, max_mip_tex=len(pyr1) - 1, uv_aniso_ratio=aniso)
        lod_gt = min(float(max_mip), lod_r + 0.5 * math.log2(aniso))
        idx_t = torch.randint(0, sz * sz, (2048,), generator=gen, device=dev)
        uv_t = uv_mips[0].index_select(0, idx_t)
        zt0 = _sample_trilinear_pyramid_torch(pyr0, uv_t, lod0_t)
        zt1 = _sample_trilinear_pyramid_torch(pyr1, uv_t, lod1_t)
        pt = model.decoder(torch.cat([zt0, zt1], dim=-1))
        pt_b = pt.clamp(0.0, 1.0)
        yt = _sample_trilinear_pyramid_torch(gt_mip_t, uv_t, lod_gt)
        total_loss = total_loss + 0.15 * torch.mean(((pt + (pt_b - pt).detach() - yt) ** 2) * lw)

        if not use_astc_native_mip0:
            reg = compute_feature_regularization_loss([model.grids[0], model.grids[1]], reg_type="endpoint_fit", block_size=(bx, by))
            loss = total_loss + 0.05 * reg
        else:
            loss = total_loss

        loss.backward()
        opt.step()
        sch.step()
        if hasattr(model, "post_step_clamp"):
            try:
                model.post_step_clamp(step_idx)
            except TypeError:
                model.post_step_clamp()

    return model.cpu().eval(), float(time.perf_counter() - t0 + t_warm)


# --------------------------------------------------------------------------------------
# 3. Generalized Mip-Chain Builder & Real ASTC Evaluation Suite
# --------------------------------------------------------------------------------------

def _encode_mip_grid_astc(
    grid: np.ndarray,
    *,
    block: str,
    codec: OfficialASTCCodec,
    cache: ASTCEncodeCache,
    cw: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bytes]:
    if grid.shape[0] < 4 or grid.shape[1] < 4:
        return grid.astype(np.float32), b""
    g_a, raw_b, _ = cache.encode_and_decode(grid, block=block, cw=cw, astc_codec=codec)
    return g_a, raw_b


def evaluate_multiscale_real_astc_general(
    decoder: Any,
    pyr0_astc: Sequence[np.ndarray],
    pyr1_astc: Sequence[np.ndarray],
    raw0_bytes: Sequence[bytes],
    raw1_bytes: Sequence[bytes],
    mat: MaterialSet,
    *,
    method_tag: str,
    res_pair: Tuple[float, float],
    block: str,
    max_mip: int = 4,
) -> List[Dict[str, Any]]:
    """Evaluate generalized hardware LOD across Mip 0..4, subpixel, trilinear, grazing aniso UV, and shaded views."""
    dec_cpu = copy.deepcopy(decoder).cpu().eval()
    gt_mips = build_material_mip_chain(mat.tensor, mat, max_mip=max_mip)
    h, w, c = mat.height, mat.width, mat.num_channels
    r0_sz = pyr0_astc[0].shape[0]
    r1_sz = pyr1_astc[0].shape[0]

    # Exact full mip-chain payload bytes (all ASTC mips down to 4x4 + FP16 decoder)
    mip_payload_b = sum(max(0, len(rb) - 16) for rb in raw0_bytes) + sum(max(0, len(rb) - 16) for rb in raw1_bytes)
    dec_fp16_b = dec_cpu.complexity_stats()["decoder_bytes_fp16"] if hasattr(dec_cpu, "complexity_stats") else (8 * c + c) * 2
    total_mip_b = mip_payload_b + dec_fp16_b
    bpp_mip_chain = 8.0 * float(total_mip_b) / float(h * w)

    def _dec_at_lod(uv: torch.Tensor, lod_screen: float, aniso: float = 1.0) -> np.ndarray:
        l0 = compute_hw_lod_general(lod_screen, ref_size=w, tex_size=r0_sz, max_mip_tex=len(pyr0_astc) - 1, uv_aniso_ratio=aniso)
        l1 = compute_hw_lod_general(lod_screen, ref_size=w, tex_size=r1_sz, max_mip_tex=len(pyr1_astc) - 1, uv_aniso_ratio=aniso)
        z0 = _sample_trilinear_pyramid_np(pyr0_astc, uv, l0)
        z1 = _sample_trilinear_pyramid_np(pyr1_astc, uv, l1)
        z = np.concatenate([z0, z1], axis=-1).astype(np.float32)
        with torch.no_grad():
            return dec_cpu(torch.from_numpy(z)).clamp(0.0, 1.0).numpy().astype(np.float32)

    rows: List[Dict[str, Any]] = []
    uv0 = make_texel_center_uvs(h, w)
    pred_m0 = _dec_at_lod(uv0, 0.0).reshape(h, w, c)
    sh0 = evaluate_pbr_shaded_rendering(mat, pred_m0, compute_ssim=False)

    # Mip 0..4
    for lv in range(0, max_mip + 1):
        mh, mw = gt_mips[lv].height, gt_mips[lv].width
        uv_m = make_texel_center_uvs(mh, mw)
        pred_m = _dec_at_lod(uv_m, float(lv)).reshape(mh, mw, c)
        ev_m = evaluate_pbr_reconstruction(gt_mips[lv], pred_m, compute_ssim=False)
        rows.append({
            "material": mat.name, "method": method_tag, "res_pair": f"{res_pair[0]:.2f}R_{res_pair[1]:.2f}R",
            "block": block, "eval_mode": f"mip_{lv}", "lod_screen": float(lv),
            "lod0_hw": compute_hw_lod_general(float(lv), ref_size=w, tex_size=r0_sz, max_mip_tex=len(pyr0_astc) - 1),
            "lod1_hw": compute_hw_lod_general(float(lv), ref_size=w, tex_size=r1_sz, max_mip_tex=len(pyr1_astc) - 1),
            "psnr": float(ev_m["overall"]["channel_weighted_psnr"]),
            "normal_ang_deg": float(ev_m["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
            "normal_p95_deg": float(ev_m["per_map"].get("normal", {}).get("ang_p95_deg", float("nan"))),
            "render_frontal_psnr": sh0["render_frontal_psnr"] if lv == 0 else float("nan"),
            "render_grazing_psnr": sh0["render_grazing_psnr"] if lv == 0 else float("nan"),
            "render_specular_psnr": sh0["render_specular_psnr"] if lv == 0 else float("nan"),
            "bpp_mip_chain": bpp_mip_chain,
            "mip_chain_bytes": int(total_mip_b),
        })

    # Subpixel shifts (0.5, 0.5) & (0.25, 0.33)
    for stag, (dx, dy) in (("subpixel_0.5_0.5", (0.5, 0.5)), ("subpixel_0.25_0.33", (0.25, 0.33))):
        uv_s = uv0.clone()
        uv_s[:, 0] += dx / float(w)
        uv_s[:, 1] += dy / float(h)
        gt_s = bilinear_sample_material_physical(gt_mips[0].tensor, mat, uv_s).reshape(h, w, c)
        gt_s_mat = MaterialSet(
            name=mat.name, category=mat.category, source=mat.source, asset_id=mat.asset_id,
            license=mat.license, source_url=mat.source_url, tensor=gt_s, maps=mat.maps, channel_names=mat.channel_names,
        )
        pred_s = _dec_at_lod(uv_s, 0.0).reshape(h, w, c)
        ev_s = evaluate_pbr_reconstruction(gt_s_mat, pred_s, compute_ssim=False)
        rows.append({
            "material": mat.name, "method": method_tag, "res_pair": f"{res_pair[0]:.2f}R_{res_pair[1]:.2f}R",
            "block": block, "eval_mode": stag, "lod_screen": 0.0,
            "lod0_hw": 0.0, "lod1_hw": 0.0,
            "psnr": float(ev_s["overall"]["channel_weighted_psnr"]),
            "normal_ang_deg": float(ev_s["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
            "normal_p95_deg": float(ev_s["per_map"].get("normal", {}).get("ang_p95_deg", float("nan"))),
            "render_frontal_psnr": float("nan"), "render_grazing_psnr": float("nan"), "render_specular_psnr": float("nan"),
            "bpp_mip_chain": bpp_mip_chain, "mip_chain_bytes": int(total_mip_b),
        })

    # Trilinear LOD 0.5, 1.5, 2.5 + Grazing Anisotropic UV Derivative (aniso=2.0 -> +0.5 LOD shift)
    for stag, lod_f, aniso_f in (
        ("trilinear_0.5", 0.5, 1.0),
        ("trilinear_1.5", 1.5, 1.0),
        ("trilinear_2.5", 2.5, 1.0),
        ("aniso2x_lod1.0", 1.0, 2.0),
    ):
        lod_gt = min(float(max_mip), lod_f + 0.5 * math.log2(aniso_f))
        l0_0 = int(math.floor(lod_gt))
        l0_1 = min(max_mip, l0_0 + 1)
        a_gt = lod_gt - l0_0
        mh, mw = gt_mips[l0_0].height, gt_mips[l0_0].width
        uv_t = make_texel_center_uvs(mh, mw)
        uv_t[:, 0] += 0.375 / float(mw)
        uv_t[:, 1] += 0.375 / float(mh)
        gt_tri = (1.0 - a_gt) * bilinear_sample_material_physical(gt_mips[l0_0].tensor, mat, uv_t) + a_gt * bilinear_sample_material_physical(gt_mips[l0_1].tensor, mat, uv_t)
        for mp in mat.maps:
            if mp.name == "normal":
                nv = gt_tri[:, mp.start_ch : mp.end_ch] * 2.0 - 1.0
                gt_tri[:, mp.start_ch : mp.end_ch] = np.clip((_normalize_vectors(nv) + 1.0) * 0.5, 0.0, 1.0)
        gt_tri_mat = MaterialSet(
            name=mat.name, category=mat.category, source=mat.source, asset_id=mat.asset_id,
            license=mat.license, source_url=mat.source_url, tensor=gt_tri.reshape(mh, mw, c),
            maps=mat.maps, channel_names=mat.channel_names,
        )
        pred_t = _dec_at_lod(uv_t, lod_f, aniso=aniso_f).reshape(mh, mw, c)
        ev_t = evaluate_pbr_reconstruction(gt_tri_mat, pred_t, compute_ssim=False)
        rows.append({
            "material": mat.name, "method": method_tag, "res_pair": f"{res_pair[0]:.2f}R_{res_pair[1]:.2f}R",
            "block": block, "eval_mode": stag, "lod_screen": lod_f,
            "lod0_hw": compute_hw_lod_general(lod_f, ref_size=w, tex_size=r0_sz, max_mip_tex=len(pyr0_astc) - 1, uv_aniso_ratio=aniso_f),
            "lod1_hw": compute_hw_lod_general(lod_f, ref_size=w, tex_size=r1_sz, max_mip_tex=len(pyr1_astc) - 1, uv_aniso_ratio=aniso_f),
            "psnr": float(ev_t["overall"]["channel_weighted_psnr"]),
            "normal_ang_deg": float(ev_t["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
            "normal_p95_deg": float(ev_t["per_map"].get("normal", {}).get("ang_p95_deg", float("nan"))),
            "render_frontal_psnr": float("nan"), "render_grazing_psnr": float("nan"), "render_specular_psnr": float("nan"),
            "bpp_mip_chain": bpp_mip_chain, "mip_chain_bytes": int(total_mip_b),
        })

    return rows


# --------------------------------------------------------------------------------------
# 4. Task 7 Full Benchmark Entry Point
# --------------------------------------------------------------------------------------

def run_task7_multiscale_native(
    cfg: EXP007Config,
    *,
    materials: Optional[Sequence[str]] = None,
    size: int = 512,
    block: str = "6x6",
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 7: Evaluate arbitrary-ratio LOD + ASTC-Native multi-scale across Mip0Only / Downsample / PerMipOpt / NativeJoint."""
    rep_dir = exp007_reports_dir()
    out_csv = rep_dir / f"task7_multiscale_sz{size}_{block}.csv"
    if skip_existing and out_csv.exists():
        return {"task7_csv": str(out_csv)}

    mats = list(materials) if materials is not None else list(cfg.phase1_materials)
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=Path(cfg.exp006_root) / "_astc_cache", quality=cfg.astc_quality)
    run_dir = exp007_root(cfg) / f"task7_sz{size}_{block}"
    run_dir.mkdir(parents=True, exist_ok=True)
    max_mip = 4
    rows: List[Dict[str, Any]] = []

    def _build_pyr_np(g: np.ndarray, m_lv: int) -> List[np.ndarray]:
        out = [g.astype(np.float32)]
        cur = torch.from_numpy(out[0])
        for _ in range(m_lv):
            cur = _downsample_grid_torch_2x(cur)
            out.append(cur.numpy().astype(np.float32))
        return out

    # Test standard (1.00R, 0.50R) AND non-lag-1 (1.00R, 0.25R) + (0.50R, 0.25R)
    res_pairs = ((1.0, 0.5), (1.0, 0.25), (0.5, 0.25))

    for mn in mats:
        mat = load_pbr_material(mn, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        gt_mips = build_material_mip_chain(mat.tensor, mat, max_mip=max_mip)

        for rp in res_pairs:
            # Strategy 1: Mip0-Only Affine -> Downsample -> Encode Mips independently
            m0_aff, _, tr0_s = get_or_train_affine_checkpoint(
                cfg, mat, preset="custom", block=block, seed=0, variant="A_affine", res_pair=rp,
            )
            dec0_d, g0_0, g1_0 = _rotate_flex_model(m0_aff.decoder, m0_aff.grids[0].detach().numpy(), m0_aff.grids[1].detach().numpy(), mat, device=device)
            p0_m0 = [_encode_mip_grid_astc(g, block=block, codec=codec, cache=cache) for g in _build_pyr_np(g0_0, max_mip)]
            p1_m0 = [_encode_mip_grid_astc(g, block=block, codec=codec, cache=cache) for g in _build_pyr_np(g1_0, max_mip)]
            rows.extend(evaluate_multiscale_real_astc_general(
                dec0_d, [x[0] for x in p0_m0], [x[0] for x in p1_m0], [x[1] for x in p0_m0], [x[1] for x in p1_m0],
                mat, method_tag="1_Mip0Only_MipGen", res_pair=rp, block=block, max_mip=max_mip,
            ))

            # Strategy 2: Multiscale Joint Free-Grid Affine -> Downsample -> Encode Mips independently
            ms_aff, tr_ms_s = train_multiscale_affine_general(cfg, mat, res_pair=rp, block=block, seed=0, use_astc_native_mip0=False, device=device)
            dec_ms, g0_ms, g1_ms = _rotate_flex_model(ms_aff.decoder, ms_aff.grids[0].detach().numpy(), ms_aff.grids[1].detach().numpy(), mat, device=device)
            p0_ms = [_encode_mip_grid_astc(g, block=block, codec=codec, cache=cache) for g in _build_pyr_np(g0_ms, max_mip)]
            p1_ms = [_encode_mip_grid_astc(g, block=block, codec=codec, cache=cache) for g in _build_pyr_np(g1_ms, max_mip)]
            rows.extend(evaluate_multiscale_real_astc_general(
                dec_ms, [x[0] for x in p0_ms], [x[0] for x in p1_ms], [x[1] for x in p0_ms], [x[1] for x in p1_ms],
                mat, method_tag="2_Multiscale_DownsampleASTC", res_pair=rp, block=block, max_mip=max_mip,
            ))

            # Strategy 3: Per-Mip Joint Feature + M6 ASTC Candidate Selection (Shared Decoder)
            dec_fd = FNTCDecoder(8, mat.num_channels, activation="affine")
            with torch.no_grad():
                dec_fd.linear.weight.copy_(dec_ms.linear.weight)
                dec_fd.linear.bias.copy_(dec_ms.linear.bias)
            pyr0_init = _build_pyr_np(g0_ms, max_mip)
            pyr1_init = _build_pyr_np(g1_ms, max_mip)
            p0_opt: List[Tuple[np.ndarray, bytes]] = [_encode_mip_grid_astc(g, block=block, codec=codec, cache=cache) for g in pyr0_init]
            p1_opt: List[Tuple[np.ndarray, bytes]] = [_encode_mip_grid_astc(g, block=block, codec=codec, cache=cache) for g in pyr1_init]

            # Mip 0: M6 candidate selection on ASTC blocks
            pool = build_candidate_pool_for_grids(
                dec_fd, pyr0_init[0], pyr1_init[0], mat, block0=block, block1=block,
                quality=cfg.astc_quality, num_candidates=7, cache=cache, astc_codec=codec, device=device,
            )
            sel = select_blocks_from_pools(
                dec_fd, pyr0_init[0], pyr1_init[0], mat, pool["cands0"], pool["cands1"],
                M_blk0=pool["M_blk0"], M_blk1=pool["M_blk1"], block0=block, block1=block,
                selection_mode="material_true", device=device,
            )
            p0_opt[0] = (sel["g0_comp"], sel["raw0"])
            p1_opt[0] = (sel["g1_comp"], sel["raw1"])

            # Optimize each higher grid mip level against the screen mip that hits it under exact hardware LOD
            opt_lv0_done = {0}
            opt_lv1_done = {0}
            for lv in range(1, max_mip + 1):
                lv0_hw = int(round(compute_hw_lod_general(float(lv), ref_size=size, tex_size=pyr0_init[0].shape[0], max_mip_tex=len(pyr0_init) - 1)))
                lv1_hw = int(round(compute_hw_lod_general(float(lv), ref_size=size, tex_size=pyr1_init[0].shape[0], max_mip_tex=len(pyr1_init) - 1)))
                if lv0_hw in opt_lv0_done and lv1_hw in opt_lv1_done:
                    continue
                g0_l, g1_l = _optimize_mip_features_for_shared_decoder(
                    dec_fd, pyr0_init[lv0_hw], p1_opt[lv1_hw][0],
                    gt_mips[lv], steps=220, device=device,
                )
                if lv0_hw not in opt_lv0_done:
                    p0_opt[lv0_hw] = _encode_mip_grid_astc(g0_l, block=block, codec=codec, cache=cache)
                    opt_lv0_done.add(lv0_hw)
                if lv1_hw not in opt_lv1_done:
                    p1_opt[lv1_hw] = _encode_mip_grid_astc(g1_l, block=block, codec=codec, cache=cache)
                    opt_lv1_done.add(lv1_hw)
            # Jointly fine-tune shared decoder on Mip 0 ASTC
            dec_s3, _ = fine_tune_decoder_post_astc(dec_fd, p0_opt[0][0], p1_opt[0][0], mat, steps=400, seed=0, device=device)
            rows.extend(evaluate_multiscale_real_astc_general(
                dec_s3, [x[0] for x in p0_opt], [x[0] for x in p1_opt], [x[1] for x in p0_opt], [x[1] for x in p1_opt],
                mat, method_tag="3_PerMip_ASTC_SharedDec", res_pair=rp, block=block, max_mip=max_mip,
            ))

            # Strategy 4 (only on primary 1.00R_0.50R & 0.50R_0.25R): ASTC-Native N3 Joint Multi-Scale Training
            if rp in ((1.0, 0.5), (0.5, 0.25)):
                ms_nat, _ = train_multiscale_affine_general(
                    cfg, mat, res_pair=rp, block=block, seed=0, use_astc_native_mip0=True, device=device
                )
                raw0_n, g0_n = ms_nat.grid0.export_legal_astc_bytes(astc_codec=codec)
                raw1_n, g1_n = ms_nat.grid1.export_legal_astc_bytes(astc_codec=codec)
                dec_nat, _ = fine_tune_decoder_post_astc(ms_nat.decoder, g0_n, g1_n, mat, steps=400, seed=0, device=device)
                p0_nat = [(g0_n, raw0_n)] + [_encode_mip_grid_astc(g, block=block, codec=codec, cache=cache) for g in _build_pyr_np(g0_n, max_mip)[1:]]
                p1_nat = [(g1_n, raw1_n)] + [_encode_mip_grid_astc(g, block=block, codec=codec, cache=cache) for g in _build_pyr_np(g1_n, max_mip)[1:]]
                rows.extend(evaluate_multiscale_real_astc_general(
                    dec_nat, [x[0] for x in p0_nat], [x[0] for x in p1_nat], [x[1] for x in p0_nat], [x[1] for x in p1_nat],
                    mat, method_tag="4_Multiscale_ASTCNative_Joint", res_pair=rp, block=block, max_mip=max_mip,
                ))
        print(f"[task7] Completed arbitrary-ratio multiscale & ASTC-native study for {mn} @ {size}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return {"task7_csv": str(out_csv)}
