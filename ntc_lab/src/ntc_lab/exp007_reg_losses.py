"""EXP-007 Task 5: Compression-Aware Training Objectives (R0-R5)."""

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

from .codecs.astc_aware import (
    apply_latent_basis_transform,
    compute_feature_regularization_loss,
    decode_grids_with_decoder,
    fine_tune_decoder_post_astc,
)
from .codecs.astc_codec import OfficialASTCCodec
from .data.pbr import MaterialSet, load_pbr_material
from .exp006_alternating import run_alternating_astc_decoder_opt
from .exp006_astc_block_opt import _get_infill_matrix
from .exp006_baseline import ASTCEncodeCache, compute_unified_byte_accounting, evaluate_pbr_all_psnrs
from .exp006_decoders import FlexibleDecoder, FlexibleDecoderFNTCModel, _compute_flex_metrics
from .exp007_baseline import EXP007Config, _rotate_flex_model, exp007_reports_dir, exp007_root
from .fntc_train import compute_fntc_loss_weights
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCDecoder,
    enforce_wrap_boundary_inplace,
    feature_to_uint8_np,
    make_texel_center_uvs,
    qat_noise_multiplier,
    quantize_feature_ste,
    sample_bilinear_repeat,
    uint8_to_feature_np,
)


def _project_grid_infill(
    grid: torch.Tensor,
    bx: int,
    by: int,
    infill_pinv_proj: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project every `(by, bx)` block of `grid` onto ASTC 1-line + decimated infill subspace; return `(diff, proj_grid)`."""
    gh, gw, _ = grid.shape
    nh = gh // by
    nw = gw // bx
    if nh == 0 or nw == 0:
        return torch.zeros_like(grid), grid
    cropped = grid[: nh * by, : nw * bx, :]
    patches = cropped.view(nh, by, nw, bx, 4).permute(0, 2, 1, 3, 4).reshape(nh * nw, by * bx, 4)
    mu = patches.mean(dim=1, keepdim=True)
    xc = patches - mu
    v = torch.ones((patches.shape[0], 4, 1), device=grid.device, dtype=grid.dtype)
    v = v / (torch.linalg.norm(v, dim=1, keepdim=True) + 1e-8)
    cov = torch.bmm(xc.transpose(1, 2), xc)
    for _ in range(5):
        v = torch.bmm(cov, v)
        v = v / (torch.linalg.norm(v, dim=1, keepdim=True) + 1e-8)
    proj = torch.bmm(xc, v).squeeze(-1)
    proj_decim = torch.matmul(proj, infill_pinv_proj.t())
    recon = mu + proj_decim.unsqueeze(-1) * v.transpose(1, 2)
    diff = patches - recon
    proj_full = grid.clone()
    proj_full[: nh * by, : nw * bx, :] = recon.view(nh, nw, by, bx, 4).permute(0, 2, 1, 3, 4).reshape(nh * by, nw * bx, 4)
    return diff, proj_full


def _infill_aware_block_loss(
    grid: torch.Tensor,
    bx: int,
    by: int,
    infill_pinv_proj: torch.Tensor,
    metric_4x4: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """R1 / R4: Block 1-line projection + ASTC decimated weight infill residual under optional 4x4 metric M."""
    gh, gw, _ = grid.shape
    if gh // by == 0 or gw // bx == 0:
        return torch.zeros((), device=grid.device, dtype=grid.dtype)
    diff, _ = _project_grid_infill(grid, bx, by, infill_pinv_proj)
    if metric_4x4 is None:
        return torch.mean(diff * diff)
    Md = torch.matmul(diff, metric_4x4)
    return torch.mean(torch.sum(diff * Md, dim=-1))


@torch.no_grad()
def _rescale_and_compensate_model(
    model: FlexibleDecoderFNTCModel,
    *,
    clip_quantile: float = 0.0,
) -> None:
    """R2 exact range refilling + optional quantile outlier clipping, absorbing scales into Affine/Linear W & b."""
    qspec = model.quant_spec
    target_lo = qspec.quant_min * 0.96
    target_hi = qspec.quant_max * 0.96
    W = model.decoder.linear.weight
    b = model.decoder.linear.bias
    for gi, g in enumerate(model.grids):
        c0 = 4 * gi
        flat = g.view(-1, 4)
        if clip_quantile > 0.0:
            ql = torch.quantile(flat, clip_quantile, dim=0)
            qh = torch.quantile(flat, 1.0 - clip_quantile, dim=0)
        else:
            ql = flat.min(dim=0).values
            qh = flat.max(dim=0).values
        flat.clamp_(ql, qh)
        span = (qh - ql).clamp_min(1e-4)
        scale = (target_hi - target_lo) / span  # >1 expands feature into [-0.48, 0.48]
        shift = target_lo - ql * scale
        # g_new = g * scale + shift  => g = (g_new - shift) / scale
        g.mul_(scale.view(1, 1, 4)).add_(shift.view(1, 1, 4))
        g.clamp_(qspec.quant_min, qspec.quant_max)
        # Compensate linear layer: W_old @ g + b_old = (W_old / scale) @ g_new + (b_old - W_old @ (shift/scale))
        W_sl = W[:, c0 : c0 + 4]
        b.sub_(torch.matmul(W_sl, shift / scale))
        W_sl.div_(scale.view(1, 4))


def train_compression_aware_variant(
    mat: MaterialSet,
    *,
    strategy: str,
    block: str = "6x6",
    decoder_variant: str = "A_affine",
    res_pair: Optional[Tuple[float, float]] = None,
    steps: int = 2500,
    samples_per_step: int = 16384,
    seed: int = 0,
    codec: OfficialASTCCodec,
    cache: ASTCEncodeCache,
    device: str = "cuda",
) -> Tuple[FlexibleDecoderFNTCModel, Dict[str, Any]]:
    """Train one Task 5 compression-aware strategy (`R0..R5`) and return trained model + diagnostics."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(int(seed))
    h, w, c_out = mat.height, mat.width, mat.num_channels
    model = FlexibleDecoderFNTCModel(h, w, c_out, variant=decoder_variant, preset="performance", seed=seed)
    if res_pair is not None:
        r0 = (max(8, int(round(h * res_pair[0]))), max(8, int(round(w * res_pair[0]))))
        r1 = (max(8, int(round(h * res_pair[1]))), max(8, int(round(w * res_pair[1]))))
        gen = torch.Generator().manual_seed(int(seed))
        model.grids = nn.ParameterList([
            nn.Parameter((torch.rand(r0[0], r0[1], 4, generator=gen) * 2.0 - 1.0) * 0.05),
            nn.Parameter((torch.rand(r1[0], r1[1], 4, generator=gen) * 2.0 - 1.0) * 0.05),
        ])
    model = model.to(dev)
    model.train()
    model.max_iter = steps

    gt_all = torch.from_numpy(mat.tensor.astype(np.float32)).to(dev).reshape(h * w, c_out)
    uv_all = make_texel_center_uvs(h, w, device=dev)
    lw = compute_fntc_loss_weights(mat).to(dev).view(1, c_out)

    bx, by = [int(x) for x in block.lower().split("x")]
    xw_d, yw_d = max(2, bx - 1), max(2, by - 1)
    W_inf = _get_infill_matrix(bx, by, xw_d, yw_d).astype(np.float32) / 16.0
    P_inf = W_inf @ np.linalg.pinv(W_inf)  # orthogonal projection onto decimated weight space
    infill_proj_t = torch.from_numpy(P_inf.astype(np.float32)).to(dev)

    # Optional learnable range scale for R2_learnable_scale
    learn_scale = nn.Parameter(torch.ones((8,), device=dev)) if strategy == "R2_learnable_scale" else None
    params = [
        {"params": model.grids.parameters(), "lr": 0.008},
        {"params": model.decoder.parameters(), "lr": 0.005},
    ]
    if learn_scale is not None:
        params.append({"params": [learn_scale], "lr": 0.005})
    opt = torch.optim.Adam(params)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0004)

    # Caches for R3 perturbations (real ASTC error / channel cov / spatial correlated)
    cached_eps0: Optional[torch.Tensor] = None
    cached_eps1: Optional[torch.Tensor] = None
    cov0_chol: Optional[torch.Tensor] = None
    cov1_chol: Optional[torch.Tensor] = None
    astc_sigma0 = 0.015
    astc_sigma1 = 0.015
    staleness_drifts: List[float] = []
    robust_drifts: List[float] = []
    refresh_every = 400

    t0 = time.perf_counter()
    for step in range(steps):
        model.current_iter = step

        # Refresh periodic real ASTC error cache if needed (R3_real_astc_periodic / R3_cov_matched)
        if strategy in ("R3_real_astc_periodic", "R3_cov_matched", "R3_block_spatial_corr") and (step % refresh_every == 0):
            with torch.no_grad():
                g0_cur = model.grids[0].detach().cpu().numpy()
                g1_cur = model.grids[1].detach().cpu().numpy()
                g0_a, _, _ = cache.encode_and_decode(g0_cur, block=block, astc_codec=codec)
                g1_a, _, _ = cache.encode_and_decode(g1_cur, block=block, astc_codec=codec)
                e0_new = torch.from_numpy((g0_a - g0_cur).astype(np.float32)).to(dev)
                e1_new = torch.from_numpy((g1_a - g1_cur).astype(np.float32)).to(dev)
                if cached_eps0 is not None:
                    staleness_drifts.append(float(torch.sqrt(torch.mean((e0_new - cached_eps0) ** 2)).item()))
                cached_eps0, cached_eps1 = e0_new, e1_new
                astc_sigma0 = max(1e-4, float(torch.std(e0_new).item()))
                astc_sigma1 = max(1e-4, float(torch.std(e1_new).item()))
                if strategy == "R3_cov_matched":
                    c0 = torch.cov(e0_new.reshape(-1, 4).t()) + 1e-6 * torch.eye(4, device=dev)
                    c1 = torch.cov(e1_new.reshape(-1, 4).t()) + 1e-6 * torch.eye(4, device=dev)
                    cov0_chol = torch.linalg.cholesky(c0)
                    cov1_chol = torch.linalg.cholesky(c1)

        # R2 periodic rescaling / quantile clipping
        if strategy == "R2_per_ch_norm" and step > 200 and (step % 300 == 0):
            _rescale_and_compensate_model(model, clip_quantile=0.0)
        elif strategy == "R2_outlier_clip" and step > 400 and (step % 300 == 0):
            _rescale_and_compensate_model(model, clip_quantile=0.0025)

        opt.zero_grad(set_to_none=True)
        idx = torch.randint(0, h * w, (samples_per_step,), device=dev) if h * w > samples_per_step else slice(None)
        uv = uv_all[idx]
        tgt = gt_all[idx]

        # Build effective perturbed grids according to R3 / R5 schedule
        g0, g1 = model.grids[0], model.grids[1]
        use_gs = g0.is_cuda

        # R5 schedules control QAT onset and effective quant step
        if strategy == "R5_late_quant" and step < int(0.6 * steps):
            g0_eff, g1_eff = g0, g1
        elif strategy == "R5_gradual_quant_bits":
            bits = 10 if step < steps // 3 else (8 if step < (2 * steps) // 3 else 7)
            from .models.fntc import FNTCQuantSpec
            qs_cur = FNTCQuantSpec(quantize_bits=bits)
            g0_eff = quantize_feature_ste(g0 + (torch.rand_like(g0) - 0.5) * qs_cur.step, qs_cur)
            g1_eff = quantize_feature_ste(g1 + (torch.rand_like(g1) - 0.5) * qs_cur.step, qs_cur)
        else:
            g0_eff, g1_eff = model._effective_grids()

        # Apply R3 perturbation (after half warmup so grids stabilize first)
        g0_pert, g1_pert = g0_eff, g1_eff
        if step >= 150:
            if strategy == "R3_iso_gauss":
                g0_pert = g0_eff + torch.randn_like(g0_eff) * astc_sigma0
                g1_pert = g1_eff + torch.randn_like(g1_eff) * astc_sigma1
            elif strategy == "R3_real_astc_periodic" and cached_eps0 is not None:
                # Inject detached real ASTC error residual `z + eps_astc`!
                g0_pert = g0 + cached_eps0.detach()
                g1_pert = g1 + cached_eps1.detach()
            elif strategy == "R3_cov_matched" and cov0_chol is not None and cov1_chol is not None:
                n0 = torch.randn_like(g0_eff).reshape(-1, 4) @ cov0_chol.t()
                n1 = torch.randn_like(g1_eff).reshape(-1, 4) @ cov1_chol.t()
                g0_pert = g0_eff + n0.reshape_as(g0_eff)
                g1_pert = g1_eff + n1.reshape_as(g1_eff)
            elif strategy == "R3_block_spatial_corr":
                # Shared block endpoint shift + low-freq intra-block noise
                nh0, nw0 = math.ceil(g0.shape[0] / by), math.ceil(g0.shape[1] / bx)
                b_noise0 = torch.randn((nh0, nw0, 1, 1, 4), device=dev) * (astc_sigma0 * 0.85)
                b_noise0 = b_noise0.expand(-1, -1, by, bx, -1).reshape(nh0 * by, nw0 * bx, 4)[: g0.shape[0], : g0.shape[1]]
                g0_pert = g0_eff + b_noise0 + torch.randn_like(g0_eff) * (astc_sigma0 * 0.4)
                g1_pert = g1_eff + torch.randn_like(g1_eff) * astc_sigma1

        if learn_scale is not None:
            sc0 = torch.clamp(learn_scale[:4], 0.25, 4.0).view(1, 1, 4)
            sc1 = torch.clamp(learn_scale[4:], 0.25, 4.0).view(1, 1, 4)
            z0 = sample_bilinear_repeat(g0_pert, uv, use_grid_sample=use_gs) / sc0.view(1, 4)
            z1 = sample_bilinear_repeat(g1_pert, uv, use_grid_sample=use_gs) / sc1.view(1, 4)
        else:
            z0 = sample_bilinear_repeat(g0_pert, uv, use_grid_sample=use_gs)
            z1 = sample_bilinear_repeat(g1_pert, uv, use_grid_sample=use_gs)

        pred = model.decoder(torch.cat([z0, z1], dim=-1))
        pred_b = pred.clamp(0.0, 1.0)
        pred_ste = pred + (pred_b - pred).detach()
        loss = torch.mean(((pred_ste - tgt) ** 2) * lw)

        if (step % 200 == 0) and strategy.startswith("R3_"):
            with torch.no_grad():
                z_clean = torch.cat([
                    sample_bilinear_repeat(g0_eff, uv, use_grid_sample=use_gs),
                    sample_bilinear_repeat(g1_eff, uv, use_grid_sample=use_gs),
                ], dim=-1)
                pred_clean = model.decoder(z_clean).clamp(0.0, 1.0)
                robust_drifts.append(float(torch.sqrt(torch.mean((pred_b - pred_clean) ** 2)).item()))

        # Structural / Range / Decoder-aware block regularizers
        reg_w = 0.05
        if strategy == "R5_ramp_up":
            reg_w = 0.05 * min(1.0, (step + 1) / float(max(1, int(0.7 * steps))))
        elif strategy == "R5_alt_freeze":
            reg_w = 0.05

        if strategy in ("R1_endpoint_fit", "R5_fixed", "R5_ramp_up", "R5_late_quant", "R5_gradual_quant_bits", "R5_alt_freeze", "R2_per_ch_norm", "R2_outlier_clip"):
            reg = compute_feature_regularization_loss([g0, g1], reg_type="endpoint_fit", block_size=(bx, by))
            loss = loss + reg_w * reg
        elif strategy == "R1_infill_fit":
            reg = _infill_aware_block_loss(g0, bx, by, infill_proj_t) + _infill_aware_block_loss(g1, bx, by, infill_proj_t)
            loss = loss + reg_w * reg
        elif strategy == "R2_quantile_range":
            reg = compute_feature_regularization_loss([g0, g1], reg_type="endpoint_fit", block_size=(bx, by))
            # Encourage q99 - q01 to fill 90% of [-0.5, +0.5] without saturating
            q_pen = torch.zeros((), device=dev)
            for g in (g0, g1):
                q99 = torch.quantile(g.reshape(-1, 4), 0.99, dim=0)
                q01 = torch.quantile(g.reshape(-1, 4), 0.01, dim=0)
                q_pen = q_pen + torch.mean((0.90 - (q99 - q01)).clamp_min(0.0) ** 2)
            loss = loss + reg_w * reg + 0.02 * q_pen
        elif strategy == "R4_ch_weighted_ep":
            W = model.decoder.linear.weight.detach()  # [C, 8]
            M_8 = (W * lw.view(-1, 1)).t() @ W
            m0_diag = torch.diag(torch.diag(M_8[:4, :4]).clamp(0.05, 8.0))
            m1_diag = torch.diag(torch.diag(M_8[4:, 4:]).clamp(0.05, 8.0))
            reg = _infill_aware_block_loss(g0, bx, by, infill_proj_t, m0_diag) + _infill_aware_block_loss(g1, bx, by, infill_proj_t, m1_diag)
            loss = loss + 0.025 * reg
        elif strategy == "R4_full_quad_ep":
            # Exact constant Affine metric M = W^T diag(lambda) W (normalized so trace matches R1)
            W = model.decoder.linear.weight.detach()
            M_8 = (W * lw.view(-1, 1)).t() @ W
            M0 = M_8[:4, :4] / (torch.trace(M_8[:4, :4]).clamp_min(1e-4) / 4.0)
            M1 = M_8[4:, 4:] / (torch.trace(M_8[4:, 4:]).clamp_min(1e-4) / 4.0)
            reg = _infill_aware_block_loss(g0, bx, by, infill_proj_t, M0) + _infill_aware_block_loss(g1, bx, by, infill_proj_t, M1)
            loss = loss + 0.05 * reg
        elif strategy == "R4_bilinear_coupled_mat":
            # Direct material-space penalty between GT and bilinear-coupled ASTC block-infill-projected decode!
            d0, g0_proj = _project_grid_infill(g0, bx, by, infill_proj_t)
            d1, g1_proj = _project_grid_infill(g1, bx, by, infill_proj_t)
            reg = torch.mean(d0 * d0) + torch.mean(d1 * d1)
            z_p = torch.cat([
                sample_bilinear_repeat(g0_proj, uv, use_grid_sample=use_gs),
                sample_bilinear_repeat(g1_proj, uv, use_grid_sample=use_gs),
            ], dim=-1)
            pred_p = model.decoder(z_p).clamp(0.0, 1.0)
            loss = loss + 0.02 * reg + 0.25 * torch.mean(((pred_p - tgt) ** 2) * lw)

        loss.backward()
        if strategy == "R5_alt_freeze" and ((step // 250) % 2 == 1):
            for p in model.grids.parameters():
                if p.grad is not None:
                    p.grad.zero_()
        opt.step()
        sch.step()
        model.post_step_clamp(step)

    model = model.cpu().eval()
    if learn_scale is not None:
        with torch.no_grad():
            sc = torch.clamp(learn_scale.detach().cpu(), 0.25, 4.0)
            model.decoder.linear.weight.div_(sc.view(1, 8))

    train_s = float(time.perf_counter() - t0)
    return model, {
        "train_seconds": train_s,
        "astc_staleness_rmse": float(np.mean(staleness_drifts)) if staleness_drifts else float("nan"),
        "robust_output_drift_rmse": float(np.mean(robust_drifts)) if robust_drifts else float("nan"),
    }


def run_task5_compression_objectives(
    cfg: EXP007Config,
    *,
    materials: Optional[Sequence[str]] = None,
    size: int = 512,
    block: str = "6x6",
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 5: Systematic evaluation of R0..R5 compression-aware training objectives on Phase 1 trio."""
    rep_dir = exp007_reports_dir()
    out_csv = rep_dir / f"task5_objectives_sz{size}_{block}.csv"
    if skip_existing and out_csv.exists():
        return {"task5_csv": str(out_csv)}

    mats = list(materials) if materials is not None else list(cfg.phase1_materials)
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=Path(cfg.exp006_root) / "_astc_cache", quality=cfg.astc_quality)
    run_dir = exp007_root(cfg) / f"task5_sz{size}_{block}"

    strategies = (
        "R0_material_only",
        "R1_endpoint_fit",
        "R1_infill_fit",
        "R2_per_ch_norm",
        "R2_learnable_scale",
        "R2_quantile_range",
        "R2_outlier_clip",
        "R3_iso_gauss",
        "R3_real_astc_periodic",
        "R3_cov_matched",
        "R3_block_spatial_corr",
        "R4_ch_weighted_ep",
        "R4_full_quad_ep",
        "R4_bilinear_coupled_mat",
        "R5_ramp_up",
        "R5_late_quant",
        "R5_gradual_quant_bits",
        "R5_alt_freeze",
    )

    rows: List[Dict[str, Any]] = []
    steps = 2500 if size <= 512 else 3500
    for mn in mats:
        mat = load_pbr_material(mn, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        for strat in strategies:
            mod, tr_info = train_compression_aware_variant(
                mat, strategy=strat, block=block, decoder_variant="A_affine",
                steps=steps, seed=0, codec=codec, cache=cache, device=device,
            )
            g0, g1 = mod.grids[0].detach().numpy(), mod.grids[1].detach().numpy()
            rec_fp32 = decode_grids_with_decoder(mod.decoder, g0, g1, size, size, device=device)
            ev_fp32 = evaluate_pbr_all_psnrs(mat, rec_fp32, compute_ssim=False)

            # Evaluate BOTH: (1) Direct ASTC without M4-D/Alt (raw compressibility), and (2) Full M4-D + Alt4!
            g0_raw_a, _, _ = cache.encode_and_decode(g0, block=block, astc_codec=codec)
            g1_raw_a, _, _ = cache.encode_and_decode(g1, block=block, astc_codec=codec)
            rec_raw_astc = decode_grids_with_decoder(mod.decoder, g0_raw_a, g1_raw_a, size, size, device=device)
            ev_raw_astc = evaluate_pbr_all_psnrs(mat, rec_raw_astc, compute_ssim=False)

            # Dynamic range utilization stats on pre-rotation grids
            q99_0 = float(np.mean(np.quantile(g0, 0.99, axis=(0, 1)) - np.quantile(g0, 0.01, axis=(0, 1))))

            # M4-D + Balanced Alt4 evaluation
            dec_d, g0_d, g1_d = _rotate_flex_model(mod.decoder, g0, g1, mat, device=device)
            dec_fd = FNTCDecoder(8, mat.num_channels, activation="affine")
            with torch.no_grad():
                dec_fd.linear.weight.copy_(dec_d.linear.weight)
                dec_fd.linear.bias.copy_(dec_d.linear.bias)
            t_opt0 = time.perf_counter()
            dec_alt, alt_res = run_alternating_astc_decoder_opt(
                dec_fd, g0_d, g1_d, mat,
                run_dir / f"{mn}_{strat}",
                block0=block, block1=block, quality=cfg.astc_quality,
                max_iters=4, strategy="keep_history_best", ft_steps_per_round=400,
                patience=3, seed=0, cache=cache, astc_codec=codec, device=device,
            )
            opt_s = float(time.perf_counter() - t_opt0)

            p0_a, p1_a = Path(alt_res["p0_path"]), Path(alt_res["p1_path"])
            dec_path = Path(alt_res["dec_path"])
            cv = OfficialASTCCodec(block=block, quality=cfg.astc_quality, astcenc_path=codec.executable)
            u0_v, _ = cv.decode_file_to_rgba(p0_a, color_profile="linear")
            u1_v, _ = cv.decode_file_to_rgba(p1_a, color_profile="linear")
            g0_v = uint8_to_feature_np(u0_v, DEFAULT_QUANT_SPEC, dequant_mode="official")
            g1_v = uint8_to_feature_np(u1_v, DEFAULT_QUANT_SPEC, dequant_mode="official")
            rec_fin = decode_grids_with_decoder(dec_alt, g0_v, g1_v, size, size, device=device)
            ev_fin = evaluate_pbr_all_psnrs(mat, rec_fin, compute_ssim=True, with_render=True)
            bf = compute_unified_byte_accounting(
                astc_path0=p0_a, astc_path1=p1_a,
                decoder_stats=dec_alt.complexity_stats(), decoder_file_bytes=dec_path.stat().st_size,
                metadata_bytes=0, num_pixels=mat.num_pixels, extra_files=[dec_path],
            )
            rows.append({
                "material": mn, "size": size, "block": block, "strategy": strat,
                "fp32_psnr": ev_fp32["channel_weighted_psnr"],
                "raw_direct_astc_psnr": ev_raw_astc["channel_weighted_psnr"],
                "range_util_q99_q01": q99_0,
                "offline_opt_seconds": opt_s,
                **tr_info, **ev_fin, **bf,
            })
        print(f"[task5] Completed R0..R5 for {mn} ({len(strategies)} variants)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return {"task5_csv": str(out_csv)}
