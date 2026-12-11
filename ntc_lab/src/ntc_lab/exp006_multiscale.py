"""EXP-006 Task 7: Multi-Scale Training, Hardware Implicit LOD Alignment & Per-Mip ASTC Optimization."""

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
    apply_latent_basis_transform,
    compute_feature_regularization_loss,
    compute_global_channel_weights,
    decode_grids_with_decoder,
    fine_tune_decoder_post_astc,
)
from .codecs.astc_codec import OfficialASTCCodec
from .data.pbr import MaterialSet, load_pbr_material
from .exp005_rd_filtering import (
    _box_downsample,
    _normalize_vectors,
    bilinear_sample_material_physical,
    bilinear_sample_tensor_linear,
    build_material_mip_chain,
    compute_astc_mip_chain_payload_bytes,
)
from .exp006_baseline import (
    ASTCEncodeCache,
    EXP006Config,
    build_candidate_pool_for_grids,
    evaluate_pbr_all_psnrs,
    get_or_train_m2_checkpoint,
    select_blocks_from_pools,
)
from .fntc_train import compute_fntc_loss_weights
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCModel,
    make_texel_center_uvs,
    sample_bilinear_repeat,
)
from .pbr_metrics import evaluate_pbr_reconstruction
from .train import seed_everything


def _downsample_grid_torch_2x(g: torch.Tensor) -> torch.Tensor:
    """Differentiable 2x2 hardware-style box downsample `[H, W, 4] -> [H/2, W/2, 4]`."""
    gh, gw, c = g.shape
    if gh < 2 or gw < 2:
        return g
    x = g.permute(2, 0, 1).unsqueeze(0)
    y = F.avg_pool2d(x, kernel_size=2, stride=2)
    return y.squeeze(0).permute(1, 2, 0).contiguous()


def _train_multiscale_fntc(
    cfg: EXP006Config,
    mat: MaterialSet,
    *,
    preset: str = "performance",
    block: str = "6x6",
    seed: int = 0,
    max_mip: int = 4,
    mip_weights: Sequence[float] = (1.0, 0.35, 0.25, 0.15, 0.10),
    device: str = "cuda",
) -> Tuple[FNTCModel, float]:
    """§9.1 Multi-scale joint training `L_mip0 + sum lambda_l L_mip_l` + trilinear LOD using
    exact hardware implicit LOD mapping `(lod0 = l, lod1 = max(0, l - 1))` for Performance!
    """
    seed_everything(seed)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    sz = mat.height
    spec = cfg.train_spec_for_size(sz, device=str(dev))

    model = FNTCModel(
        height=sz, width=mat.width, out_channels=mat.num_channels,
        preset=preset, activation="hard_swish", use_grid_sample=True, seed=seed,
    ).to(dev)
    model.max_iter = int(spec.steps)

    gt_mips = build_material_mip_chain(mat.tensor, mat, max_mip=max_mip)
    gt_mip_tensors = [torch.from_numpy(m.tensor.astype(np.float32)).to(dev) for m in gt_mips]
    uv_mips = [make_texel_center_uvs(m.height, m.width, device=dev) for m in gt_mips]
    loss_w = compute_fntc_loss_weights(mat, spec.loss_scheme).to(dev)
    loss_w = loss_w / loss_w.mean()

    base_lrs = [float(spec.lr_grid0), float(spec.lr_grid1), float(spec.lr_decoder)]
    opt = torch.optim.Adam([
        {"params": [model.grids[0]], "lr": base_lrs[0]},
        {"params": [model.grids[1]], "lr": base_lrs[1]},
        {"params": list(model.decoder.parameters()), "lr": base_lrs[2]},
    ])
    gen = torch.Generator(device=dev).manual_seed(int(seed) + 4041)
    bx, by = [int(x) for x in block.lower().split("x")]
    t0 = time.perf_counter()

    model.train()
    for step_idx in range(1, int(spec.steps) + 1):
        model.current_iter = step_idx - 1
        t_prog = float(step_idx - 1) / float(max(1, int(spec.steps) - 1))
        lr_mult = float(spec.lr_min_ratio) + (1.0 - float(spec.lr_min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * t_prog))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * lr_mult

        opt.zero_grad(set_to_none=True)
        g0_eff, g1_eff = model._effective_grids()

        # Build differentiable mip pyramids for Grid 0 & Grid 1
        pyr0 = [g0_eff]
        pyr1 = [g1_eff]
        for _ in range(max_mip):
            pyr0.append(_downsample_grid_torch_2x(pyr0[-1]))
            pyr1.append(_downsample_grid_torch_2x(pyr1[-1]))

        total_loss = g0_eff.new_zeros(())
        # Mip 0 sampled batch (centers + subpixel jitter)
        n0 = int(spec.samples_per_step) // 2
        idx0 = torch.randint(0, sz * sz, (n0,), generator=gen, device=dev)
        uv0_c = uv_mips[0].index_select(0, idx0)
        jit = (torch.rand((n0, 2), generator=gen, device=dev) * 2.0 - 1.0) * 0.5
        uv0_s = uv0_c + jit / float(sz)
        uv0_b = torch.cat([uv0_c, uv0_s], dim=0)
        y0_c = gt_mip_tensors[0].reshape(-1, mat.num_channels).index_select(0, idx0)
        y0_s = sample_bilinear_repeat(gt_mip_tensors[0], uv0_s, use_grid_sample=True)
        y0_b = torch.cat([y0_c, y0_s], dim=0)
        z0_b = torch.cat([
            sample_bilinear_repeat(pyr0[0], uv0_b, use_grid_sample=True),
            sample_bilinear_repeat(pyr1[0], uv0_b, use_grid_sample=True),
        ], dim=-1)
        p0 = model.decode_latent(z0_b)
        l_m0 = (loss_w.view(1, -1) * ((p0 - y0_b) ** 2)).mean()
        total_loss = total_loss + float(mip_weights[0]) * l_m0

        # Mip 1..max_mip under hardware implicit LOD: grid1 lags by 1 mip when half-res!
        lag1 = 1 if (g1_eff.shape[0] < g0_eff.shape[0]) else 0
        for lv in range(1, max_mip + 1):
            gt_m = gt_mip_tensors[lv]
            mh, mw = gt_m.shape[:2]
            uv_m = uv_mips[lv]
            if mh * mw > 4096:
                idx_m = torch.randint(0, mh * mw, (4096,), generator=gen, device=dev)
                uv_mb = uv_m.index_select(0, idx_m)
                ym_b = gt_m.reshape(-1, mat.num_channels).index_select(0, idx_m)
            else:
                uv_mb = uv_m
                ym_b = gt_m.reshape(-1, mat.num_channels)
            lv1 = max(0, lv - lag1)
            zm = torch.cat([
                sample_bilinear_repeat(pyr0[lv], uv_mb, use_grid_sample=True),
                sample_bilinear_repeat(pyr1[lv1], uv_mb, use_grid_sample=True),
            ], dim=-1)
            pm = model.decode_latent(zm)
            total_loss = total_loss + float(mip_weights[lv]) * (loss_w.view(1, -1) * ((pm - ym_b) ** 2)).mean()

        # Random trilinear LOD sample in [0.0, 2.5] matching implicit hardware derivatives
        lod_r = float(torch.rand((), generator=gen, device=dev).item() * 2.5)
        l0_0 = int(math.floor(lod_r))
        l0_1 = min(max_mip, l0_0 + 1)
        a0 = lod_r - l0_0
        lod_1 = max(0.0, lod_r - float(lag1))
        l1_0 = int(math.floor(lod_1))
        l1_1 = min(max_mip, l1_0 + 1)
        a1 = lod_1 - l1_0
        n_tri = 2048
        idx_t = torch.randint(0, sz * sz, (n_tri,), generator=gen, device=dev)
        uv_t = uv_mips[0].index_select(0, idx_t)
        z_t0 = (1.0 - a0) * sample_bilinear_repeat(pyr0[l0_0], uv_t, use_grid_sample=True) + a0 * sample_bilinear_repeat(pyr0[l0_1], uv_t, use_grid_sample=True)
        z_t1 = (1.0 - a1) * sample_bilinear_repeat(pyr1[l1_0], uv_t, use_grid_sample=True) + a1 * sample_bilinear_repeat(pyr1[l1_1], uv_t, use_grid_sample=True)
        pt = model.decode_latent(torch.cat([z_t0, z_t1], dim=-1))
        yt = (1.0 - a0) * sample_bilinear_repeat(gt_mip_tensors[l0_0], uv_t, use_grid_sample=True) + a0 * sample_bilinear_repeat(gt_mip_tensors[l0_1], uv_t, use_grid_sample=True)
        total_loss = total_loss + 0.15 * (loss_w.view(1, -1) * ((pt - yt) ** 2)).mean()

        # Endpoint-fit regularization on Mip 0 grids so ASTC compressibility remains high
        reg = compute_feature_regularization_loss([model.grids[0], model.grids[1]], reg_type="endpoint_fit", block_size=(bx, by))
        loss = total_loss + 0.05 * reg
        loss.backward()
        opt.step()
        model.post_step_clamp(step_idx)

    return model.cpu().eval(), float(time.perf_counter() - t0)


def _optimize_mip_features_for_shared_decoder(
    decoder: Any,
    g0_init: np.ndarray,
    g1_init: np.ndarray,
    gt_mip: MaterialSet,
    *,
    steps: int = 350,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray]:
    """Optimize a single mip level's `(g0_l, g1_l)` against its physical GT mip under a frozen shared decoder."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    dec_d = copy.deepcopy(decoder).to(dev).eval()
    for p in dec_d.parameters():
        p.requires_grad_(False)
    qspec = DEFAULT_QUANT_SPEC

    p_g0 = nn.Parameter(torch.from_numpy(g0_init.astype(np.float32)).to(dev))
    p_g1 = nn.Parameter(torch.from_numpy(g1_init.astype(np.float32)).to(dev))
    opt = torch.optim.Adam([p_g0, p_g1], lr=0.01)

    mh, mw, c = gt_mip.height, gt_mip.width, gt_mip.num_channels
    uv_m = make_texel_center_uvs(mh, mw, device=dev)
    gt_t = torch.from_numpy(gt_mip.tensor.astype(np.float32)).to(dev).reshape(mh * mw, c)

    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        z0 = p_g0.reshape(-1, 4) if (p_g0.shape[0] == mh and p_g0.shape[1] == mw) else sample_bilinear_repeat(p_g0, uv_m)
        z1 = p_g1.reshape(-1, 4) if (p_g1.shape[0] == mh and p_g1.shape[1] == mw) else sample_bilinear_repeat(p_g1, uv_m)
        pred = dec_d(torch.cat([z0, z1], dim=-1)).clamp(0.0, 1.0)
        loss = ((pred - gt_t) ** 2).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            p_g0.clamp_(qspec.quant_min, qspec.quant_max)
            p_g1.clamp_(qspec.quant_min, qspec.quant_max)

    return p_g0.detach().cpu().numpy().astype(np.float32), p_g1.detach().cpu().numpy().astype(np.float32)


def _evaluate_lod_suite_real_astc(
    decoder: Any,
    pyr0_astc: Sequence[np.ndarray],
    pyr1_astc: Sequence[np.ndarray],
    mat: MaterialSet,
    *,
    lod_mode: str,  # "hw_implicit" or "same_index"
    method_tag: str,
    block: str,
    max_mip: int = 4,
) -> List[Dict[str, Any]]:
    """Evaluate real ASTC mip chain across Mip 0..4, subpixel shifts, and trilinear LOD 0.5/1.5/2.5."""
    dec_cpu = copy.deepcopy(decoder).cpu().eval()
    gt_mips = build_material_mip_chain(mat.tensor, mat, max_mip=max_mip)
    h, w, c = mat.height, mat.width, mat.num_channels
    lag1 = 1 if (lod_mode == "hw_implicit" and pyr1_astc[0].shape[0] < pyr0_astc[0].shape[0]) else 0

    def _dec(g0_m: np.ndarray, g1_m: np.ndarray, uv: torch.Tensor) -> np.ndarray:
        z = np.concatenate([bilinear_sample_tensor_linear(g0_m, uv), bilinear_sample_tensor_linear(g1_m, uv)], axis=-1)
        with torch.no_grad():
            return dec_cpu(torch.from_numpy(z.astype(np.float32))).clamp(0.0, 1.0).numpy().astype(np.float32)

    rows: List[Dict[str, Any]] = []
    uv0 = make_texel_center_uvs(h, w)
    pred_m0 = _dec(pyr0_astc[0], pyr1_astc[0], uv0).reshape(h, w, c)
    decoded_mips_phys = build_material_mip_chain(pred_m0, mat, max_mip=max_mip)

    ev0 = evaluate_pbr_reconstruction(gt_mips[0], pred_m0, compute_ssim=False)
    rows.append({
        "material": mat.name, "method": method_tag, "lod_mode": lod_mode, "block": block,
        "eval_mode": "mip_0", "lod": 0.0,
        "psnr": float(ev0["overall"]["channel_weighted_psnr"]),
        "albedo_linear_psnr": float(ev0["per_map"].get("albedo", {}).get("psnr_linear", float("nan"))),
        "normal_ang_deg": float(ev0["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
        "phys_ref_psnr": float(ev0["overall"]["channel_weighted_psnr"]),
    })

    # Subpixel shifts
    for stag, (dx, dy) in (("subpixel_0.5_0.5", (0.5, 0.5)), ("subpixel_0.25_0.33", (0.25, 0.33))):
        uv_s = uv0.clone()
        uv_s[:, 0] += dx / float(w)
        uv_s[:, 1] += dy / float(h)
        gt_s = bilinear_sample_material_physical(gt_mips[0].tensor, mat, uv_s).reshape(h, w, c)
        gt_s_mat = MaterialSet(
            name=mat.name, category=mat.category, source=mat.source, asset_id=mat.asset_id,
            license=mat.license, source_url=mat.source_url, tensor=gt_s, maps=mat.maps, channel_names=mat.channel_names,
        )
        pred_b = _dec(pyr0_astc[0], pyr1_astc[0], uv_s).reshape(h, w, c)
        ev_b = evaluate_pbr_reconstruction(gt_s_mat, pred_b, compute_ssim=False)
        rows.append({
            "material": mat.name, "method": method_tag, "lod_mode": lod_mode, "block": block,
            "eval_mode": stag, "lod": 0.0,
            "psnr": float(ev_b["overall"]["channel_weighted_psnr"]),
            "albedo_linear_psnr": float(ev_b["per_map"].get("albedo", {}).get("psnr_linear", float("nan"))),
            "normal_ang_deg": float(ev_b["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
            "phys_ref_psnr": float(evaluate_pbr_reconstruction(gt_s_mat, bilinear_sample_material_physical(pred_m0, mat, uv_s).reshape(h, w, c), compute_ssim=False)["overall"]["channel_weighted_psnr"]),
        })

    # Mips 1..max_mip
    for lv in range(1, max_mip + 1):
        mh, mw = gt_mips[lv].height, gt_mips[lv].width
        uv_m = make_texel_center_uvs(mh, mw)
        lv1 = max(0, lv - lag1)
        pred_b = _dec(pyr0_astc[lv], pyr1_astc[lv1], uv_m).reshape(mh, mw, c)
        ev_b = evaluate_pbr_reconstruction(gt_mips[lv], pred_b, compute_ssim=False)
        ev_a = evaluate_pbr_reconstruction(gt_mips[lv], decoded_mips_phys[lv].tensor, compute_ssim=False)
        rows.append({
            "material": mat.name, "method": method_tag, "lod_mode": lod_mode, "block": block,
            "eval_mode": f"mip_{lv}", "lod": float(lv),
            "psnr": float(ev_b["overall"]["channel_weighted_psnr"]),
            "albedo_linear_psnr": float(ev_b["per_map"].get("albedo", {}).get("psnr_linear", float("nan"))),
            "normal_ang_deg": float(ev_b["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
            "phys_ref_psnr": float(ev_a["overall"]["channel_weighted_psnr"]),
        })

    # Trilinear LOD 0.5, 1.5, 2.5
    for lod_f in (0.5, 1.5, 2.5):
        l0_0 = int(math.floor(lod_f))
        l0_1 = min(max_mip, l0_0 + 1)
        a0 = float(lod_f - l0_0)
        lod1 = max(0.0, lod_f - float(lag1))
        l1_0 = int(math.floor(lod1))
        l1_1 = min(max_mip, l1_0 + 1)
        a1 = float(lod1 - l1_0)

        mh, mw = gt_mips[l0_0].height, gt_mips[l0_0].width
        uv_t = make_texel_center_uvs(mh, mw)
        uv_t[:, 0] += 0.375 / float(mw)
        uv_t[:, 1] += 0.375 / float(mh)
        gt_tri = (1.0 - a0) * bilinear_sample_material_physical(gt_mips[l0_0].tensor, mat, uv_t) + a0 * bilinear_sample_material_physical(gt_mips[l0_1].tensor, mat, uv_t)
        for mp in mat.maps:
            if mp.name == "normal":
                nv = gt_tri[:, mp.start_ch : mp.end_ch] * 2.0 - 1.0
                gt_tri[:, mp.start_ch : mp.end_ch] = np.clip((_normalize_vectors(nv) + 1.0) * 0.5, 0.0, 1.0)
        gt_tri_mat = MaterialSet(
            name=mat.name, category=mat.category, source=mat.source, asset_id=mat.asset_id,
            license=mat.license, source_url=mat.source_url, tensor=gt_tri.reshape(mh, mw, c),
            maps=mat.maps, channel_names=mat.channel_names,
        )
        z_t0 = (1.0 - a0) * bilinear_sample_tensor_linear(pyr0_astc[l0_0], uv_t) + a0 * bilinear_sample_tensor_linear(pyr0_astc[l0_1], uv_t)
        z_t1 = (1.0 - a1) * bilinear_sample_tensor_linear(pyr1_astc[l1_0], uv_t) + a1 * bilinear_sample_tensor_linear(pyr1_astc[l1_1], uv_t)
        with torch.no_grad():
            pred_b = dec_cpu(torch.from_numpy(np.concatenate([z_t0, z_t1], axis=-1).astype(np.float32))).clamp(0.0, 1.0).numpy().reshape(mh, mw, c)
        pred_a = (1.0 - a0) * bilinear_sample_material_physical(decoded_mips_phys[l0_0].tensor, mat, uv_t) + a0 * bilinear_sample_material_physical(decoded_mips_phys[l0_1].tensor, mat, uv_t)
        ev_b = evaluate_pbr_reconstruction(gt_tri_mat, pred_b, compute_ssim=False)
        ev_a = evaluate_pbr_reconstruction(gt_tri_mat, pred_a.reshape(mh, mw, c), compute_ssim=False)
        rows.append({
            "material": mat.name, "method": method_tag, "lod_mode": lod_mode, "block": block,
            "eval_mode": f"trilinear_{lod_f:g}", "lod": float(lod_f),
            "psnr": float(ev_b["overall"]["channel_weighted_psnr"]),
            "albedo_linear_psnr": float(ev_b["per_map"].get("albedo", {}).get("psnr_linear", float("nan"))),
            "normal_ang_deg": float(ev_b["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
            "phys_ref_psnr": float(ev_a["overall"]["channel_weighted_psnr"]),
        })
    return rows


def run_task7_multiscale(
    cfg: EXP006Config,
    root: Path,
    *,
    materials: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = (0,),
    block: str = "6x6",
    size: int = 512,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 7: Systematic Mip & Filtering Fix across M6 baseline, HW implicit LOD, Multi-scale training, and Per-Mip ASTC opt."""
    t7_dir = root / "task7_multiscale"
    t7_dir.mkdir(parents=True, exist_ok=True)
    out_csv = t7_dir / "multiscale_filtering.csv"
    if skip_existing and out_csv.exists():
        return {"multiscale_csv": str(out_csv)}

    mats = list(materials) if materials is not None else list(cfg.phase1_materials)
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=root / "_astc_cache", quality=cfg.astc_quality)
    max_mip = 4
    rows: List[Dict[str, Any]] = []

    def _compress_pyramid(dec: Any, g0: np.ndarray, g1: np.ndarray, cw0: Sequence[float], cw1: Sequence[float]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        p0_list, p1_list = [], []
        c0, c1 = g0.astype(np.float32), g1.astype(np.float32)
        for lv in range(max_mip + 1):
            g0a, _, _ = cache.encode_and_decode(c0, block=block, cw=cw0, astc_codec=codec)
            g1a, _, _ = cache.encode_and_decode(c1, block=block, cw=cw1, astc_codec=codec)
            p0_list.append(g0a)
            p1_list.append(g1a)
            if lv < max_mip:
                c0 = _box_downsample(c0.astype(np.float64), max(1, c0.shape[0] // 2), max(1, c0.shape[1] // 2)).astype(np.float32)
                c1 = _box_downsample(c1.astype(np.float64), max(1, c1.shape[0] // 2), max(1, c1.shape[1] // 2)).astype(np.float32)
        return p0_list, p1_list

    for mat_name in mats:
        mat = load_pbr_material(mat_name, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        gt_mips = build_material_mip_chain(mat.tensor, mat, max_mip=max_mip)
        for seed in seeds:
            # 1) Baseline M6 (trained Mip 0 only -> M4-D -> M4-C -> M1)
            m2_mod, _ = get_or_train_m2_checkpoint(cfg, mat, "performance", block, seed)
            dec_b, g0_b, g1_b, _ = apply_latent_basis_transform(
                m2_mod.decoder, m2_mod.grids[0].detach().numpy(), m2_mod.grids[1].detach().numpy(),
                method="decoder_metric_rotation", mat=mat, device=device,
            )
            pinfo_b = build_candidate_pool_for_grids(
                dec_b, g0_b, g1_b, mat, block0=block, block1=block,
                quality=cfg.astc_quality, num_candidates=11, cache=cache, astc_codec=codec, device=device,
            )
            sel_b = select_blocks_from_pools(
                dec_b, g0_b, g1_b, mat, pinfo_b["cands0"], pinfo_b["cands1"],
                M_blk0=pinfo_b["M_blk0"], M_blk1=pinfo_b["M_blk1"],
                block0=block, block1=block, selection_mode="material_true", device=device,
            )
            dec_m6, _ = fine_tune_decoder_post_astc(dec_b, sel_b["g0_comp"], sel_b["g1_comp"], mat, steps=800, seed=seed, device=device)
            cw_b = compute_global_channel_weights(dec_m6, g0_b, g1_b, mat=mat, device=device)
            pyr0_b, pyr1_b = _compress_pyramid(dec_m6, g0_b, g1_b, cw_b["cw0"], cw_b["cw1"])
            # Replace mip 0 with M4-C block-selected Mip 0!
            pyr0_b[0], pyr1_b[0] = sel_b["g0_comp"], sel_b["g1_comp"]

            rows.extend(_evaluate_lod_suite_real_astc(dec_m6, pyr0_b, pyr1_b, mat, lod_mode="same_index", method_tag="1_M6_SameIndexLOD", block=block))
            rows.extend(_evaluate_lod_suite_real_astc(dec_m6, pyr0_b, pyr1_b, mat, lod_mode="hw_implicit", method_tag="2_M6_HWImplicitLOD", block=block))

            # 2) Multi-Scale Joint Training (Mip 0..4 + trilinear + HW implicit LOD) -> M4-D -> M4-C -> M1
            ms_mod, _ = _train_multiscale_fntc(cfg, mat, preset="performance", block=block, seed=seed, max_mip=max_mip, device=device)
            dec_ms, g0_ms, g1_ms, _ = apply_latent_basis_transform(
                ms_mod.decoder, ms_mod.grids[0].detach().numpy(), ms_mod.grids[1].detach().numpy(),
                method="decoder_metric_rotation", mat=mat, device=device,
            )
            pinfo_ms = build_candidate_pool_for_grids(
                dec_ms, g0_ms, g1_ms, mat, block0=block, block1=block,
                quality=cfg.astc_quality, num_candidates=11, cache=cache, astc_codec=codec, device=device,
            )
            sel_ms = select_blocks_from_pools(
                dec_ms, g0_ms, g1_ms, mat, pinfo_ms["cands0"], pinfo_ms["cands1"],
                M_blk0=pinfo_ms["M_blk0"], M_blk1=pinfo_ms["M_blk1"],
                block0=block, block1=block, selection_mode="material_true", device=device,
            )
            dec_ms_ft, _ = fine_tune_decoder_post_astc(dec_ms, sel_ms["g0_comp"], sel_ms["g1_comp"], mat, steps=800, seed=seed, device=device)
            cw_ms = compute_global_channel_weights(dec_ms_ft, g0_ms, g1_ms, mat=mat, device=device)
            pyr0_ms, pyr1_ms = _compress_pyramid(dec_ms_ft, g0_ms, g1_ms, cw_ms["cw0"], cw_ms["cw1"])
            pyr0_ms[0], pyr1_ms[0] = sel_ms["g0_comp"], sel_ms["g1_comp"]

            rows.extend(_evaluate_lod_suite_real_astc(dec_ms_ft, pyr0_ms, pyr1_ms, mat, lod_mode="hw_implicit", method_tag="3_MultiScaleJoint_HWLOD", block=block))

            # 3) Shared Decoder + Per-Mip Feature Optimization + Per-Mip ASTC Block Selection
            pyr0_pm = [sel_ms["g0_comp"]]
            pyr1_pm = [sel_ms["g1_comp"]]
            cur0_f = g0_ms.copy()
            cur1_f = g1_ms.copy()
            # Keep raw optimized float grids at each mip: under HW implicit LOD, mip lv of grid0 pairs with mip max(0, lv-1) of grid1;
            # specifically grid0[lv] and grid1[lv-1] (for lv>=1) are co-optimized; grid1[0] is fixed to optimized Mip 0/1 anchor!
            for lv in range(1, max_mip + 1):
                cur0_f = _box_downsample(cur0_f.astype(np.float64), max(1, cur0_f.shape[0] // 2), max(1, cur0_f.shape[1] // 2)).astype(np.float32)
                g1_pair = pyr1_pm[lv - 1]
                g0_opt, _ = _optimize_mip_features_for_shared_decoder(
                    dec_ms_ft, cur0_f, g1_pair, gt_mips[lv], steps=300, device=device
                )
                # Optimize g1[lv] wrt gt_mips[min(max_mip, lv + 1)] (its exact HW implicit LOD consumer!)
                g1_box = _box_downsample(cur1_f.astype(np.float64), max(1, cur1_f.shape[0] // 2), max(1, cur1_f.shape[1] // 2)).astype(np.float32)
                cur1_f = g1_box
                g0_next_ref = _box_downsample(g0_opt.astype(np.float64), max(1, g0_opt.shape[0] // 2), max(1, g0_opt.shape[1] // 2)).astype(np.float32)
                tgt_mip_for_g1 = gt_mips[min(max_mip, lv + 1)]
                _, g1_opt = _optimize_mip_features_for_shared_decoder(
                    dec_ms_ft, g0_next_ref, g1_box, tgt_mip_for_g1, steps=200, device=device
                )
                # ASTC M4-C block selection directly on Mip lv!
                pi_m = build_candidate_pool_for_grids(
                    dec_ms_ft, g0_opt, g1_pair, gt_mips[lv], block0=block, block1=block,
                    quality=cfg.astc_quality, num_candidates=7, cache=cache, astc_codec=codec, device=device,
                )
                sel_m = select_blocks_from_pools(
                    dec_ms_ft, g0_opt, g1_pair, gt_mips[lv], pi_m["cands0"], pi_m["cands1"],
                    M_blk0=pi_m["M_blk0"], M_blk1=pi_m["M_blk1"],
                    block0=block, block1=block, selection_mode="material_true", device=device,
                )
                pyr0_pm.append(sel_m["g0_comp"])
                g1_a_lv, _, _ = cache.encode_and_decode(g1_opt, block=block, cw=cw_ms["cw1"], astc_codec=codec)
                pyr1_pm.append(g1_a_lv)

            rows.extend(_evaluate_lod_suite_real_astc(dec_ms_ft, pyr0_pm, pyr1_pm, mat, lod_mode="hw_implicit", method_tag="4_PerMipASTCOpt_HWLOD", block=block))
            print(f"[task7] Finished Mip/Filtering suite for {mat_name} seed={seed}", flush=True)

    df = pd.DataFrame(rows)
    mip_bytes = compute_astc_mip_chain_payload_bytes(size, size, block) + compute_astc_mip_chain_payload_bytes(size // 2, size // 2, block)
    df["mip_chain_payload_bytes"] = int(mip_bytes)
    df["bpp_mip_chain"] = 8.0 * float(mip_bytes) / float(size * size)
    df.to_csv(out_csv, index=False)
    return {"multiscale_csv": str(out_csv)}
