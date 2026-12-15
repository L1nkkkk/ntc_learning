"""EXP-008 Training, Cross-Scale Sensitivity, Coordinate Transform, and Joint ASTC Engine.

Supports symmetrically:
  - SharedMipFNTCModel (single standard RGBA mip pyramid down to 1x1)
  - DualTexMultiscaleFNTCModel (dual RGBA mip pyramids + A0.5 decoupled baseline)

Implements:
  - Fair unified multiscale joint training (R5 late-QAT + wrap tie + optional cont-LOD training)
  - Strict freeze & affected-LOD re-evaluation (Task 0.2 guarantee)
  - Task 7.1 Joint sensitivity metric M_j = sum_{l in A(j)} alpha_l J_{l,j}^T Lambda_l J_{l,j}
  - Task 7.2 Exact disjoint-phase vectorized Multi-LOD ASTC Candidate Selection
  - Task 7.3 Latent coordinate rotation & per-mip dynamic range optimization + equivalence audit
  - Task 7.4 Alternating optimization loop with per-step timing & astcenc call logging
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .codecs.astc_codec import OfficialASTCCodec
from .data.pbr import MaterialSet
from .exp006_baseline import ASTCEncodeCache
from .exp008_infra import (
    DualTexMultiscaleFNTCModel,
    SharedMipFNTCModel,
    apply_decoder_postprocess,
    build_physical_gt_mip_chain,
    build_physical_gt_mip_chain_phys,
    compute_fntc_loss_weights,
    encode_pyramid_astc,
    evaluate_model_at_lod,
    parse_block_tuple,
    physical_to_raw_tensor,
    sample_bilinear_repeat_fast,
    sample_physical_gt_trilinear,
)
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    enforce_wrap_boundary_inplace,
    feature_to_uint8_np,
    make_texel_center_uvs,
    quantize_feature_ste,
    uint8_to_feature_np,
)
from .train import seed_everything


def default_lod_weights(num_levels: int, decay: float = 0.68) -> np.ndarray:
    """Normalized LOD importance weights `alpha_l` emphasizing high-res while preserving all mips."""
    w = np.array([decay ** lv for lv in range(num_levels)], dtype=np.float64)
    # Give tiny 1x1/2x2 tail a small floor so they never become zero-gradient
    w = np.maximum(w, 0.02)
    return (w / w.sum()).astype(np.float32)


def _scale_reg_loss(model: SharedMipFNTCModel, lam: float) -> torch.Tensor:
    if lam <= 0.0 or model.s_raw is None:
        return torch.zeros((), device=model.grids[0].device, dtype=torch.float32)
    raw = model.s_raw
    if model.s_param == "direct":
        s_all = raw
    elif model.s_param == "exp":
        s_all = torch.exp(torch.clamp(raw, -3.0, 3.0))
    elif model.s_param.startswith("tanh"):
        s_all = 1.0 + model.tanh_alpha * torch.tanh(raw)
    else:
        raise ValueError(f"Unknown s_param {model.s_param!r}")
    return float(lam) * torch.mean((s_all - 1.0) ** 2)


def train_multiscale_joint(
    model: nn.Module,
    mat: MaterialSet,
    *,
    steps: int = 3200,
    samples_per_step: int = 16384,
    lr_grid: float = 0.008,
    lr_decoder: float = 0.005,
    lr_mod: float = 0.004,
    lr_min_ratio: float = 0.04,
    late_qat_frac: float = 0.65,
    cont_lod_train: bool = False,
    cont_lod_frac: float = 0.40,
    subpixel_enable: bool = True,
    subpixel_ratio: float = 0.5,
    subpixel_jitter: float = 0.5,
    loss_scheme: str = "fntc_source",
    scale_reg_lambda: float = 1e-3,
    lod_decay: float = 0.68,
    max_train_mip: Optional[int] = None,
    seed: int = 0,
    device: str = "cuda",
    conflict_hook: Optional[Any] = None,
    conflict_steps: Sequence[int] = (),
) -> Dict[str, Any]:
    """Unified multiscale training loop for both SharedMip and DualTex models.

    Uses R5-style late QAT (clean FP32 for first `late_qat_frac`, then cosine QAT + wrap tie)
    so feature coordinates and decoder stabilize before 8-bit quantization pressure.
    """
    seed_everything(seed)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = model.to(dev)
    model.train()
    model.max_iter = max(1, int(steps))
    model.qat_enable = False

    gt_raw_chain = build_physical_gt_mip_chain(mat, device=dev)
    gt_phys_chain = build_physical_gt_mip_chain_phys(mat, device=dev)
    num_levels = len(gt_raw_chain)
    train_max_mip = (num_levels - 1) if max_train_mip is None else min(int(max_train_mip), num_levels - 1)
    lod_probs = default_lod_weights(train_max_mip + 1, decay=lod_decay)
    lod_probs_t = torch.from_numpy(lod_probs).to(dev)

    lw = compute_fntc_loss_weights(mat, loss_scheme).to(dev)
    lw_norm = (lw / lw.mean()).view(1, mat.num_channels)

    # Precompute integer mip texel-center UVs & flattened targets for fast sampling
    uv_centers_per_mip = [make_texel_center_uvs(g.shape[0], g.shape[1], device=dev) for g in gt_raw_chain]
    gt_flat_per_mip = [g.reshape(-1, mat.num_channels) for g in gt_raw_chain]

    # Build clean optimizer parameter groups
    grid_params: List[torch.nn.Parameter] = []
    mod_params: List[torch.nn.Parameter] = []
    dec_params: List[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("grids.") or name.startswith("aux_grids.") or name.startswith("pyr0.") or name.startswith("pyr1."):
            grid_params.append(p)
        elif any(name.startswith(k) for k in ("s_raw", "a_scalar", "R_full", "R_u", "R_v", "b_indep", "uv_phase_texels")):
            mod_params.append(p)
        else:
            dec_params.append(p)

    param_groups = []
    if grid_params:
        param_groups.append({"params": grid_params, "lr": float(lr_grid), "base_lr": float(lr_grid)})
    if mod_params:
        param_groups.append({"params": mod_params, "lr": float(lr_mod), "base_lr": float(lr_mod)})
    if dec_params:
        param_groups.append({"params": dec_params, "lr": float(lr_decoder), "base_lr": float(lr_decoder)})

    opt = torch.optim.Adam(param_groups, betas=(0.9, 0.999))
    gen = torch.Generator(device=dev).manual_seed(int(seed) + 4242)
    np_rng = np.random.default_rng(int(seed) + 4242)
    extra_probs = lod_probs[1:] / max(float(lod_probs[1:].sum()), 1e-8) if train_max_mip > 0 else np.array([], dtype=np.float32)
    late_step = int(round(float(steps) * float(late_qat_frac)))
    conflict_set = set(int(s) for s in conflict_steps)

    t0 = time.perf_counter()
    last_loss = 0.0
    for step in range(1, int(steps) + 1):
        model.current_iter = step
        if step >= late_step and not model.qat_enable:
            model.qat_enable = True

        # Cosine LR decay
        prog = float(step - 1) / float(max(1, steps - 1))
        lr_mult = lr_min_ratio + 0.5 * (1.0 - lr_min_ratio) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        if step in conflict_set and conflict_hook is not None:
            conflict_hook(step, model, mat, gt_raw_chain, gt_phys_chain, lw_norm)

        opt.zero_grad(set_to_none=True)

        # Sample integer LODs + optional continuous LOD batch
        n_total = int(samples_per_step)
        n_cont = int(round(n_total * cont_lod_frac)) if cont_lod_train else 0
        n_int = n_total - n_cont

        total_loss = torch.zeros((), device=dev, dtype=torch.float32)

        # Pick 2 integer LODs per step (always LOD 0 + 1 coarse LOD drawn from lod_probs) -> ~2x faster autograd!
        eff_g = model._effective_grids() if isinstance(model, SharedMipFNTCModel) else None
        eff_a = model._effective_aux_grids() if isinstance(model, SharedMipFNTCModel) else None
        eff_0 = model._effective_pyr(model.pyr0) if isinstance(model, DualTexMultiscaleFNTCModel) else None
        eff_1 = model._effective_pyr(model.pyr1) if isinstance(model, DualTexMultiscaleFNTCModel) else None

        if n_int > 0:
            if train_max_mip == 0:
                chosen_lods = [0]
                weights_step = [1.0]
            else:
                extra_lv = 1 + int(np_rng.choice(train_max_mip, p=extra_probs))
                chosen_lods = [0, extra_lv]
                weights_step = [0.55, 0.45]

            for lv, w_s in zip(chosen_lods, weights_step):
                n_k = max(256, int(round(n_int * w_s)))
                mh, mw, _ = gt_raw_chain[lv].shape
                if mh * mw <= n_k and not subpixel_enable:
                    uv_k = uv_centers_per_mip[lv]
                    gt_k = gt_flat_per_mip[lv]
                else:
                    idx = torch.randint(0, mh * mw, (n_k,), generator=gen, device=dev)
                    uv_k = uv_centers_per_mip[lv].index_select(0, idx)
                    if subpixel_enable and subpixel_ratio > 0.0:
                        n_jit = int(round(n_k * subpixel_ratio))
                        if n_jit > 0:
                            jit = (torch.rand((n_jit, 2), generator=gen, device=dev) * 2.0 - 1.0) * float(subpixel_jitter)
                            uv_k[:n_jit] = uv_k[:n_jit] + torch.stack([jit[:, 0] / float(mw), jit[:, 1] / float(mh)], dim=-1)
                            gt_jit = physical_to_raw_tensor(sample_bilinear_repeat_fast(gt_phys_chain[lv], uv_k[:n_jit]), mat)
                            gt_exact = gt_flat_per_mip[lv].index_select(0, idx[n_jit:])
                            gt_k = torch.cat([gt_jit, gt_exact], dim=0)
                        else:
                            gt_k = gt_flat_per_mip[lv].index_select(0, idx)
                    else:
                        gt_k = gt_flat_per_mip[lv].index_select(0, idx)
                if isinstance(model, SharedMipFNTCModel):
                    raw_k = model.decode_integer_lod_raw(uv_k, lv, eff_grids=eff_g, eff_aux=eff_a)
                else:
                    raw_k = model.decode_continuous_lod_raw(uv_k, float(lv), eff0=eff_0, eff1=eff_1)
                pred_k = apply_decoder_postprocess(raw_k, mat, apply_clamp=True, normalize_normal=True, ste_clamp=True)
                loss_k = torch.mean(((pred_k - gt_k) ** 2) * lw_norm)
                total_loss = total_loss + float(w_s * (float(n_int) / float(n_total))) * loss_k

        if n_cont > 0 and train_max_mip > 0:
            lf = float(np_rng.uniform(0.0, float(min(train_max_mip, 5))))
            uv_c = torch.rand((max(256, n_cont), 2), generator=gen, device=dev)
            gt_c = sample_physical_gt_trilinear(gt_phys_chain, uv_c, lf, mat)
            if isinstance(model, SharedMipFNTCModel):
                raw_c = model.decode_continuous_lod_raw(uv_c, lf, eff_grids=eff_g, eff_aux=eff_a)
            else:
                raw_c = model.decode_continuous_lod_raw(uv_c, lf, eff0=eff_0, eff1=eff_1)
            pred_c = apply_decoder_postprocess(raw_c, mat, apply_clamp=True, normalize_normal=True, ste_clamp=True)
            loss_c = torch.mean(((pred_c - gt_c) ** 2) * lw_norm)
            total_loss = total_loss + (float(n_cont) / float(n_total)) * loss_c

        if isinstance(model, SharedMipFNTCModel) and scale_reg_lambda > 0.0:
            total_loss = total_loss + _scale_reg_loss(model, scale_reg_lambda)

        total_loss.backward()
        opt.step()

        # Enforce quant range clamp & periodic wrap boundary tie on active grids
        with torch.no_grad():
            qmin, qmax = model.quant_spec.quant_min, model.quant_spec.quant_max
            if grid_params:
                torch._foreach_clamp_min_(grid_params, qmin)
                torch._foreach_clamp_max_(grid_params, qmax)
            if step % 16 == 0:
                for p in grid_params:
                    if p.shape[0] >= 4 and p.shape[1] >= 4:
                        enforce_wrap_boundary_inplace(p, strength=1.0)
        if step == int(steps):
            last_loss = float(total_loss.item())

    elapsed = time.perf_counter() - t0
    model.eval()
    return {
        "train_s": float(elapsed),
        "final_loss": float(last_loss),
        "steps": int(steps),
        "max_train_mip": int(train_max_mip),
        "cont_lod_train": bool(cont_lod_train),
    }


# --------------------------------------------------------------------------------------
# Task 7.1: Joint Decoder Sensitivity Metric M_j
# --------------------------------------------------------------------------------------

@torch.no_grad()
def compute_joint_mip_sensitivity_metric(
    model: nn.Module,
    mat: MaterialSet,
    mip_idx: int,
    *,
    is_dual_grid_idx: int = 0,
    loss_scheme: str = "fntc_source",
    lod_decay: float = 0.68,
) -> np.ndarray:
    """Compute 4x4 joint latent error metric `M_j = sum_{l in A(j)} alpha_l J_{l,j}^T Lambda_l J_{l,j}`."""
    lw = compute_fntc_loss_weights(mat, loss_scheme)
    lw = lw / lw.mean()
    dev = next(model.parameters()).device
    Lambda = torch.diag(lw.to(dev))
    M = torch.zeros((4, 4), device=dev, dtype=torch.float32)

    if isinstance(model, SharedMipFNTCModel):
        alpha = default_lod_weights(model.num_levels, decay=lod_decay)
        affected = model.affected_lods_for_mip(mip_idx)
        for lv in affected:
            J = model.effective_jacobian_for_lod_mip(lv, mip_idx)
            if J is None:
                continue
            M = M + float(alpha[lv]) * (J.t() @ Lambda @ J)
    elif isinstance(model, DualTexMultiscaleFNTCModel):
        alpha = default_lod_weights(model.num_ref_levels, decay=lod_decay)
        c0 = 4 * int(is_dual_grid_idx)
        W_sub = model.W[:, c0 : c0 + 4]
        if model.decoupled_per_lod:
            w_sum = float(alpha[min(mip_idx, len(alpha) - 1)])
        else:
            # Sum trilinear weights across screen LODs targeting mip_idx
            w_sum = 0.0
            max_m = len(model.pyr0 if is_dual_grid_idx == 0 else model.pyr1) - 1
            for lv in range(model.num_ref_levels):
                lt = model.hw_lods_for_screen_lod(float(lv))[is_dual_grid_idx]
                m0 = int(math.floor(lt))
                m1 = min(m0 + 1, max_m)
                t = lt - float(m0)
                if m0 == mip_idx:
                    w_sum += float(alpha[lv]) * (1.0 - t)
                if m1 == mip_idx and m1 != m0:
                    w_sum += float(alpha[lv]) * t
            w_sum = max(w_sum, 1e-4)
        M = w_sum * (W_sub.t() @ Lambda @ W_sub)
    else:
        raise TypeError(f"Unsupported model type {type(model)}")

    M_np = 0.5 * (M + M.t()).cpu().numpy().astype(np.float64)
    return M_np


# --------------------------------------------------------------------------------------
# Task 7.3: Latent Coordinate System & Dynamic Range Optimization + Equivalence Check
# --------------------------------------------------------------------------------------

@torch.no_grad()
def apply_latent_coordinate_optimization(
    model: nn.Module,
    mat: MaterialSet,
    *,
    coord_mode: str = "even_odd_rot",
    clip_quantile: float = 0.0,
    range_fill: float = 0.96,
    loss_scheme: str = "fntc_source",
    gt_raw_chain: Optional[Sequence[torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Apply latent coordinate rotation and/or per-mip dynamic range refilling.

    coord_mode options:
      - 'none': identity
      - 'dyn_range': per-mip per-channel scale+shift filling [-range_fill*0.5, +range_fill*0.5]
      - 'global_rot': single orthogonal eigen-rotation + dyn_range
      - 'even_odd_rot': separate Q_A (even mips) and Q_B (odd mips) + dyn_range
      - 'per_mip_rot': independent Q_j per mip j from M_j eigenbasis + dyn_range

    Measures exact pre-post FP32 output equivalence error across all LODs!
    """
    if coord_mode == "none":
        return {"coord_mode": "none", "max_fp32_drift": 0.0, "lossless_absorbed": True}

    dev = next(model.parameters()).device
    # Measure FP32 output before transform
    uv_probe = make_texel_center_uvs(min(128, model.height), min(128, model.width), device=dev)
    before_outs = []
    num_lods = model.num_levels if isinstance(model, SharedMipFNTCModel) else model.num_ref_levels
    for lv in range(min(num_lods, 6)):
        before_outs.append(model.decode_continuous_lod_raw(uv_probe, float(lv)).detach().clone())

    qspec = model.quant_spec
    lo_t = qspec.quant_min * range_fill
    hi_t = qspec.quant_max * range_fill
    lossless_absorbed = True

    if isinstance(model, SharedMipFNTCModel):
        # Step 1: Orthogonal rotation Q_j (if requested)
        if coord_mode in ("global_rot", "even_odd_rot", "per_mip_rot"):
            if coord_mode == "global_rot":
                M_all = sum(compute_joint_mip_sensitivity_metric(model, mat, j, loss_scheme=loss_scheme) for j in range(model.num_levels))
                _, eigvecs = np.linalg.eigh(M_all)
                Q_all = torch.from_numpy(eigvecs[:, ::-1].copy().T.astype(np.float32)).to(dev)
                Qs = [Q_all for _ in range(model.num_levels)]
            elif coord_mode == "even_odd_rot":
                M_even = sum(compute_joint_mip_sensitivity_metric(model, mat, j, loss_scheme=loss_scheme) for j in range(0, model.num_levels, 2))
                M_odd = sum(compute_joint_mip_sensitivity_metric(model, mat, j, loss_scheme=loss_scheme) for j in range(1, model.num_levels, 2))
                _, ve = np.linalg.eigh(M_even)
                _, vo = np.linalg.eigh(M_odd)
                Qe = torch.from_numpy(ve[:, ::-1].copy().T.astype(np.float32)).to(dev)
                Qo = torch.from_numpy(vo[:, ::-1].copy().T.astype(np.float32)).to(dev)
                Qs = [Qe if (j % 2 == 0) else Qo for j in range(model.num_levels)]
            else:  # per_mip_rot
                Qs = []
                for j in range(model.num_levels):
                    Mj = compute_joint_mip_sensitivity_metric(model, mat, j, loss_scheme=loss_scheme)
                    _, vj = np.linalg.eigh(Mj)
                    Qs.append(torch.from_numpy(vj[:, ::-1].copy().T.astype(np.float32)).to(dev))

            # Apply Q_j to grid j: g_new = g_old @ Q_j^T
            for j, g in enumerate(model.grids):
                g.copy_(torch.matmul(g, Qs[j].t()))

            # Absorb Q_j into decoder / modulation
            if model.mode in ("A2_sliding_indep", "A4_3mip_indep"):
                assert model.W_indep is not None
                for lv in range(model.num_levels):
                    idxs = model.branch_indices(lv)
                    for bi, midx in enumerate(idxs):
                        if midx < model.num_levels:
                            model.W_indep[lv, :, 4 * bi : 4 * (bi + 1)].copy_(
                                torch.matmul(model.W_indep[lv, :, 4 * bi : 4 * (bi + 1)], Qs[midx].t())
                            )
            elif model.mode == "D3_fixed_4x4" and model.r_param == "full":
                assert model.R_full is not None
                for lv in range(model.num_levels):
                    idxs = model.branch_indices(lv)
                    for bi, midx in enumerate(idxs):
                        if midx < model.num_levels:
                            model.R_full[lv, bi].copy_(torch.matmul(model.R_full[lv, bi], Qs[midx].t()))
            elif model.mode in ("D1_fixed", "D1_bias", "D1_scalar", "G2_grouped") and coord_mode in ("global_rot", "even_odd_rot"):
                assert model.W is not None
                model.W[:, 0:4].copy_(torch.matmul(model.W[:, 0:4], Qs[0].t()))
                model.W[:, 4:8].copy_(torch.matmul(model.W[:, 4:8], Qs[1 if model.num_levels > 1 else 0].t()))
            elif model.mode in ("A1_sliding", "A3_3mip") and coord_mode == "global_rot":
                assert model.W is not None
                for bi in range(model.eff_branches):
                    model.W[:, 4 * bi : 4 * (bi + 1)].copy_(
                        torch.matmul(model.W[:, 4 * bi : 4 * (bi + 1)], Qs[0].t())
                    )
            else:
                # Shared W + diagonal scale / sliding role mismatch cannot exactly absorb arbitrary Q without refit
                lossless_absorbed = False
                if model.W is not None:
                    if model.mode in ("D1_fixed", "D1_bias", "D1_scalar", "D2_fixed_mod", "D3_fixed_4x4", "G2_grouped"):
                        Q_a = Qs[0]
                        Q_b = Qs[1 if model.num_levels > 1 else 0]
                        model.W[:, 0:4].copy_(torch.matmul(model.W[:, 0:4], Q_a.t()))
                        model.W[:, 4:8].copy_(torch.matmul(model.W[:, 4:8], Q_b.t()))
                    else:
                        for bi in range(model.eff_branches):
                            model.W[:, 4 * bi : 4 * (bi + 1)].copy_(
                                torch.matmul(model.W[:, 4 * bi : 4 * (bi + 1)], Qs[0].t())
                            )

        # Step 2: Dynamic range expansion respecting the exact algebraic invariance group of the architecture
        def _compute_scale_shift(flat_vals: torch.Tensor, *, symmetric_zero: bool) -> Tuple[torch.Tensor, torch.Tensor]:
            if flat_vals.shape[0] >= 16 and clip_quantile > 0.0:
                ql = torch.quantile(flat_vals, clip_quantile, dim=0)
                qh = torch.quantile(flat_vals, 1.0 - clip_quantile, dim=0)
            else:
                ql = flat_vals.min(dim=0).values
                qh = flat_vals.max(dim=0).values
            if symmetric_zero:
                abs_m = torch.maximum(torch.abs(ql), torch.abs(qh)).clamp_min(1e-4)
                return hi_t / abs_m, torch.zeros_like(abs_m)
            span = (qh - ql).clamp_min(1e-4)
            sc = (hi_t - lo_t) / span
            sh = lo_t - ql * sc
            return sc, sh

        has_per_mip_mod = (
            not bool(model.scale_offsets)
            and (
                model.mode in ("A2_sliding_indep", "A4_3mip_indep")
                or (model.mode in ("D2_fixed_mod", "E2_sliding_mod") and model.s_param == "direct")
                or (model.mode == "D3_fixed_4x4" and model.r_param == "full")
            )
        )

        if has_per_mip_mod:
            scales_j = []
            shifts_j = []
            for j, g in enumerate(model.grids):
                sc, sh = _compute_scale_shift(g.view(-1, 4), symmetric_zero=False)
                g.mul_(sc.view(1, 1, 4)).add_(sh.view(1, 1, 4)).clamp_(qspec.quant_min, qspec.quant_max)
                scales_j.append(sc)
                shifts_j.append(sh)

            if model.mode in ("A2_sliding_indep", "A4_3mip_indep"):
                assert model.W_indep is not None and model.b_indep is not None
                for lv in range(model.num_levels):
                    for bi, midx in enumerate(model.branch_indices(lv)):
                        eff_m = model.max_mip if (model.boundary_mode == "clamp_last" and midx > model.max_mip) else midx
                        if eff_m < model.num_levels:
                            W_sl = model.W_indep[lv, :, 4 * bi : 4 * (bi + 1)]
                            model.b_indep[lv].sub_(torch.matmul(W_sl, shifts_j[eff_m] / scales_j[eff_m]))
                            W_sl.div_(scales_j[eff_m].view(1, 4))
            elif model.mode in ("D2_fixed_mod", "E2_sliding_mod") and model.s_param == "direct":
                assert model.s_raw is not None and model.b_indep is not None and model.W is not None
                for lv in range(model.num_levels):
                    for bi, midx in enumerate(model.branch_indices(lv)):
                        eff_m = model.max_mip if (model.boundary_mode == "clamp_last" and midx > model.max_mip) else midx
                        if eff_m < model.num_levels:
                            W_sl = model.W[:, 4 * bi : 4 * (bi + 1)]
                            s_new = model.s_raw[lv, bi] / scales_j[eff_m]
                            model.s_raw[lv, bi].copy_(s_new)
                            model.b_indep[lv].sub_(torch.matmul(W_sl, s_new * shifts_j[eff_m]))
            elif model.mode == "D3_fixed_4x4" and model.r_param == "full":
                assert model.R_full is not None and model.b_indep is not None and model.W is not None
                for lv in range(model.num_levels):
                    for bi, midx in enumerate(model.branch_indices(lv)):
                        eff_m = model.max_mip if (model.boundary_mode == "clamp_last" and midx > model.max_mip) else midx
                        if eff_m < model.num_levels:
                            W_sl = model.W[:, 4 * bi : 4 * (bi + 1)]
                            inv_sc = torch.diag(1.0 / scales_j[eff_m])
                            R_new = torch.matmul(model.R_full[lv, bi], inv_sc)
                            model.R_full[lv, bi].copy_(R_new)
                            model.b_indep[lv].sub_(torch.matmul(W_sl, torch.matmul(R_new, shifts_j[eff_m])))

        elif model.mode in ("D1_fixed", "D1_bias", "D1_scalar", "G2_grouped") and not bool(model.scale_offsets):
            # Even mips share W_A (branch 0), odd mips share W_B (branch 1) -> group-wide scale is 100% LOSSLESS!
            assert model.W is not None
            sym_zero = (model.boundary_mode == "zero" and model.b_indep is None)
            even_vals = torch.cat([model.grids[j].reshape(-1, 4) for j in range(0, model.num_levels, 2)], dim=0)
            odd_list = [model.grids[j].reshape(-1, 4) for j in range(1, model.num_levels, 2)]
            odd_vals = torch.cat(odd_list, dim=0) if odd_list else even_vals
            sc_e, sh_e = _compute_scale_shift(even_vals, symmetric_zero=sym_zero)
            sc_o, sh_o = _compute_scale_shift(odd_vals, symmetric_zero=sym_zero)
            for j, g in enumerate(model.grids):
                sc_j, sh_j = (sc_e, sh_e) if (j % 2 == 0) else (sc_o, sh_o)
                g.mul_(sc_j.view(1, 1, 4)).add_(sh_j.view(1, 1, 4)).clamp_(qspec.quant_min, qspec.quant_max)
            W_a = model.W[:, 0:4]
            W_b = model.W[:, 4:8]
            if model.b_indep is not None:
                for lv in range(model.num_levels):
                    ia, ib = model.branch_indices(lv)
                    ea = model.max_mip if (model.boundary_mode == "clamp_last" and ia > model.max_mip) else ia
                    eb = model.max_mip if (model.boundary_mode == "clamp_last" and ib > model.max_mip) else ib
                    a_mult = model.a_scalar[lv, 0] if (model.mode == "D1_scalar" and model.a_scalar is not None) else 1.0
                    b_mult = model.a_scalar[lv, 1] if (model.mode == "D1_scalar" and model.a_scalar is not None) else 1.0
                    if ea < model.num_levels:
                        model.b_indep[lv].sub_(a_mult * torch.matmul(W_a, sh_e / sc_e))
                    if eb < model.num_levels:
                        model.b_indep[lv].sub_(b_mult * torch.matmul(W_b, sh_o / sc_o))
            elif model.b is not None and not sym_zero:
                model.b.sub_(torch.matmul(W_a, sh_e / sc_e) + torch.matmul(W_b, sh_o / sc_o))
            W_a.div_(sc_e.view(1, 4))
            W_b.div_(sc_o.view(1, 4))

        elif model.mode in ("A1_sliding", "A3_3mip") or bool(model.scale_offsets):
            # All mips share W -> global scale across all grids is 100% LOSSLESS!
            assert model.W is not None
            sym_zero = (model.boundary_mode == "zero" and model.b_indep is None)
            all_vals = torch.cat([g.reshape(-1, 4) for g in model.grids], dim=0)
            sc_g, sh_g = _compute_scale_shift(all_vals, symmetric_zero=sym_zero)
            for g in model.grids:
                g.mul_(sc_g.view(1, 1, 4)).add_(sh_g.view(1, 1, 4)).clamp_(qspec.quant_min, qspec.quant_max)
            n_br = len(model.scale_offsets) if model.scale_offsets else model.eff_branches
            if not sym_zero:
                if model.b_indep is not None:
                    for lv in range(model.num_levels):
                        if model.scale_offsets:
                            for bi in range(n_br):
                                s_mult = model.get_lod_scale(lv)[bi] if (model.mode in ("D2_fixed_mod", "E2_sliding_mod")) else 1.0
                                model.b_indep[lv].sub_(torch.matmul(model.W[:, 4 * bi : 4 * (bi + 1)], s_mult * (sh_g / sc_g)))
                        else:
                            for bi, midx in enumerate(model.branch_indices(lv)):
                                eff_m = model.max_mip if (model.boundary_mode == "clamp_last" and midx > model.max_mip) else midx
                                if eff_m < model.num_levels:
                                    s_mult = model.get_lod_scale(lv)[bi] if (model.mode in ("D2_fixed_mod", "E2_sliding_mod")) else 1.0
                                    model.b_indep[lv].sub_(torch.matmul(model.W[:, 4 * bi : 4 * (bi + 1)], s_mult * (sh_g / sc_g)))
                elif model.b is not None:
                    for bi in range(n_br):
                        model.b.sub_(torch.matmul(model.W[:, 4 * bi : 4 * (bi + 1)], sh_g / sc_g))
            for bi in range(n_br):
                model.W[:, 4 * bi : 4 * (bi + 1)].div_(sc_g.view(1, 4))

        else:
            # Constrained modulation (D2 exp/tanh, D3 orth/id_r1): group-wide symmetric scaling into shared W!
            assert model.W is not None
            even_vals = torch.cat([model.grids[j].reshape(-1, 4) for j in range(0, model.num_levels, 2)], dim=0)
            odd_list = [model.grids[j].reshape(-1, 4) for j in range(1, model.num_levels, 2)]
            odd_vals = torch.cat(odd_list, dim=0) if odd_list else even_vals
            sc_e, _ = _compute_scale_shift(even_vals, symmetric_zero=True)
            sc_o, _ = _compute_scale_shift(odd_vals, symmetric_zero=True)
            if model.mode == "D3_fixed_4x4":
                # Isotropic scalar scaling commutes with any 4x4 matrix R
                sc_e = sc_e.min().expand(4)
                sc_o = sc_o.min().expand(4)
            for j, g in enumerate(model.grids):
                sc_j = sc_e if (j % 2 == 0 or model.mode == "E2_sliding_mod") else sc_o
                g.mul_(sc_j.view(1, 1, 4)).clamp_(qspec.quant_min, qspec.quant_max)
            if model.mode == "E2_sliding_mod":
                model.W[:, 0:4].div_(sc_e.view(1, 4))
                model.W[:, 4:8].div_(sc_e.view(1, 4))
            else:
                model.W[:, 0:4].div_(sc_e.view(1, 4))
                model.W[:, 4:8].div_(sc_o.view(1, 4))

        # Auxiliary grids (S1_aux128 / S2_aux_chain) also fill dynamic range cleanly
        if model.has_aux and model.aux_grids:
            aux_vals = torch.cat([g.reshape(-1, 4) for g in model.aux_grids], dim=0)
            sc_a, sh_a = _compute_scale_shift(aux_vals, symmetric_zero=(model.b is None and model.b_indep is None))
            for g in model.aux_grids:
                g.mul_(sc_a.view(1, 1, 4)).add_(sh_a.view(1, 1, 4)).clamp_(qspec.quant_min, qspec.quant_max)
            aux_bi = model.eff_branches - 1
            if model.W is not None:
                W_aux = model.W[:, 4 * aux_bi : 4 * (aux_bi + 1)]
                if model.b_indep is not None and model.mode in ("D2_fixed_mod", "E2_sliding_mod"):
                    for lv in range(model.num_levels):
                        s_a = model.get_lod_scale(lv)[aux_bi]
                        model.b_indep[lv].sub_(torch.matmul(W_aux, s_a * (sh_a / sc_a)))
                elif model.b_indep is not None:
                    for lv in range(model.num_levels):
                        model.b_indep[lv].sub_(torch.matmul(W_aux, sh_a / sc_a))
                elif model.b is not None:
                    model.b.sub_(torch.matmul(W_aux, sh_a / sc_a))
                W_aux.div_(sc_a.view(1, 4))

    elif isinstance(model, DualTexMultiscaleFNTCModel):
        # For DualTex: global rotation per texture (0 and 1) + per-texture uniform scale+shift is lossless!
        for gi, pyr in enumerate((model.pyr0, model.pyr1)):
            if coord_mode in ("global_rot", "even_odd_rot", "per_mip_rot"):
                M_tex = sum(compute_joint_mip_sensitivity_metric(model, mat, j, is_dual_grid_idx=gi, loss_scheme=loss_scheme) for j in range(len(pyr)))
                _, v_tex = np.linalg.eigh(M_tex)
                Q_tex = torch.from_numpy(v_tex[:, ::-1].copy().T.astype(np.float32)).to(dev)
                for g in pyr:
                    g.copy_(torch.matmul(g, Q_tex.t()))
                model.W[:, 4 * gi : 4 * (gi + 1)].copy_(torch.matmul(model.W[:, 4 * gi : 4 * (gi + 1)], Q_tex.t()))
            # Texture-wide quantile across all mips so shared W absorbs exact global scale & shift
            all_vals = torch.cat([g.reshape(-1, 4) for g in pyr], dim=0)
            if clip_quantile > 0.0 and all_vals.shape[0] >= 16:
                ql = torch.quantile(all_vals, clip_quantile, dim=0)
                qh = torch.quantile(all_vals, 1.0 - clip_quantile, dim=0)
            else:
                ql = all_vals.min(dim=0).values
                qh = all_vals.max(dim=0).values
            span = (qh - ql).clamp_min(1e-4)
            scale = (hi_t - lo_t) / span
            shift = lo_t - ql * scale
            for g in pyr:
                g.clamp_(ql, qh).mul_(scale.view(1, 1, 4)).add_(shift.view(1, 1, 4)).clamp_(qspec.quant_min, qspec.quant_max)
            W_sl = model.W[:, 4 * gi : 4 * (gi + 1)]
            model.b.sub_(torch.matmul(W_sl, shift / scale))
            W_sl.div_(scale.view(1, 4))

    max_drift = 0.0
    for lv, b_out in enumerate(before_outs):
        a_out = model.decode_continuous_lod_raw(uv_probe, float(lv))
        max_drift = max(max_drift, float(torch.max(torch.abs(a_out - b_out)).item()))

    return {
        "coord_mode": str(coord_mode),
        "max_fp32_drift": float(max_drift),
        "lossless_absorbed": bool(lossless_absorbed and max_drift < 1e-4),
    }


# --------------------------------------------------------------------------------------
# Decoder Post-ASTC Refit (Strict Freeze of Quantized/ASTC Grids!)
# --------------------------------------------------------------------------------------

def refit_decoder_post_astc(
    model: nn.Module,
    mat: MaterialSet,
    gt_raw_chain: Sequence[torch.Tensor],
    gt_phys_chain: Sequence[torch.Tensor],
    *,
    steps: int = 300,
    samples_per_step: int = 16384,
    lr_dec: float = 0.004,
    cont_lod: bool = False,
    loss_scheme: str = "fntc_source",
    lod_decay: float = 0.68,
    seed: int = 0,
) -> Dict[str, Any]:
    """Freeze ALL feature grids (`requires_grad=False`) and fine-tune decoder/modulation parameters."""
    dev = next(model.parameters()).device
    seed_everything(seed + 91)

    # Task 0.2 strict guarantee: freeze all grid parameters while optimizing decoder
    grid_states: List[Tuple[torch.nn.Parameter, bool]] = []
    train_params: List[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if name.startswith("grids.") or name.startswith("aux_grids.") or name.startswith("pyr0.") or name.startswith("pyr1."):
            grid_states.append((p, p.requires_grad))
            p.requires_grad_(False)
        elif p.requires_grad:
            train_params.append(p)

    if not train_params:
        for p, orig in grid_states:
            p.requires_grad_(orig)
        return {"refit_s": 0.0, "steps": 0}

    model.train()
    old_qat = model.qat_enable
    model.qat_enable = False  # Grids are ALREADY ASTC-decoded quantized values!

    lw = compute_fntc_loss_weights(mat, loss_scheme).to(dev)
    lw_norm = (lw / lw.mean()).view(1, mat.num_channels)
    num_levels = len(gt_raw_chain)
    uv_centers = [make_texel_center_uvs(g.shape[0], g.shape[1], device=dev) for g in gt_raw_chain]
    gt_flats = [g.reshape(-1, mat.num_channels) for g in gt_raw_chain]

    opt = torch.optim.Adam(train_params, lr=float(lr_dec))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr_dec) * 0.05)
    gen = torch.Generator(device=dev).manual_seed(int(seed) + 777)
    np_rng = np.random.default_rng(int(seed) + 777)
    refit_probs = default_lod_weights(num_levels, decay=lod_decay)
    extra_p = refit_probs[1:] / max(float(refit_probs[1:].sum()), 1e-8) if num_levels > 1 else np.array([], dtype=np.float32)

    t0 = time.perf_counter()
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=dev, dtype=torch.float32)
        chosen = [0, 1 + int(np_rng.choice(num_levels - 1, p=extra_p))] if num_levels > 1 else [0]
        w_list = [0.55, 0.45] if len(chosen) == 2 else [1.0]
        for lv, w_s in zip(chosen, w_list):
            mh, mw, _ = gt_raw_chain[lv].shape
            n_k = max(256, int(round(samples_per_step * w_s)))
            if mh * mw <= n_k:
                uv_k = uv_centers[lv]
                gt_k = gt_flats[lv]
            else:
                idx = torch.randint(0, mh * mw, (n_k,), generator=gen, device=dev)
                uv_k = uv_centers[lv].index_select(0, idx)
                gt_k = gt_flats[lv].index_select(0, idx)
            pred_k = model.forward_lod(uv_k, float(lv), mat, apply_clamp=True, normalize_normal=True, ste_clamp=True)
            loss = loss + float(w_s) * torch.mean(((pred_k - gt_k) ** 2) * lw_norm)
        if cont_lod and num_levels > 1:
            lf = float(np_rng.uniform(0.0, float(min(num_levels - 1, 5))))
            uv_c = torch.rand((2048, 2), generator=gen, device=dev)
            gt_c = sample_physical_gt_trilinear(gt_phys_chain, uv_c, lf, mat)
            pred_c = model.forward_lod(uv_c, lf, mat, apply_clamp=True, normalize_normal=True, ste_clamp=True)
            loss = 0.8 * loss + 0.2 * torch.mean(((pred_c - gt_c) ** 2) * lw_norm)
        loss.backward()
        opt.step()
        sch.step()

    dt = time.perf_counter() - t0
    model.eval()
    model.qat_enable = old_qat
    for p, orig in grid_states:
        p.requires_grad_(orig)
    return {"refit_s": float(dt), "steps": int(steps)}


# --------------------------------------------------------------------------------------
# Task 7.2: Exact Disjoint-Phase Joint Multi-LOD ASTC Candidate Pool & Selection
# --------------------------------------------------------------------------------------

def _kmeans_4d(x: np.ndarray, k: int = 4, iters: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    if n <= k:
        return np.arange(n) % k
    idx = rng.choice(n, size=k, replace=False)
    centers = x[idx].copy()
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        d2 = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        labels = np.argmin(d2, axis=1)
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                centers[ci] = x[mask].mean(axis=0)
    return labels


def _cw_str_from_vec(w: np.ndarray) -> str:
    w = np.clip(w, 1e-3, None)
    w = w / np.max(w)
    w = np.clip(w, 0.05, 1.0)
    return f"{w[0]:.4f},{w[1]:.4f},{w[2]:.4f},{w[3]:.4f}"


def build_astc_candidate_pool_for_grid(
    grid_np: np.ndarray,
    M_4x4: np.ndarray,
    codec: OfficialASTCCodec,
    cache: ASTCEncodeCache,
    *,
    num_cluster_profiles: int = 2,
) -> Tuple[List[np.ndarray], int]:
    """Generate diverse official `astcenc` decoded feature candidates for one 4-ch mip grid.

    Returns `(list_of_decoded_float_grids, num_new_astc_calls)`.
    """
    qspec = DEFAULT_QUANT_SPEC
    g_base = uint8_to_feature_np(feature_to_uint8_np(grid_np, qspec), qspec)
    h, w, _ = grid_np.shape
    bx, by = parse_block_tuple(codec.block)

    diag = np.sqrt(np.clip(np.diag(M_4x4), 1e-6, None))
    diag_n = diag / np.max(diag)

    def _cw_vec(wv: np.ndarray) -> Tuple[float, float, float, float]:
        wv = np.clip(wv / max(float(np.max(wv)), 1e-8), 0.05, 1.0)
        return (float(wv[0]), float(wv[1]), float(wv[2]), float(wv[3]))

    cw_full = _cw_vec(diag_n)
    cw_sqrt = _cw_vec(diag_n ** 0.5)

    configs: List[Tuple[np.ndarray, Optional[Tuple[float, float, float, float]], bool]] = [
        (g_base, None, False),
        (g_base, cw_full, False),
        (g_base, cw_sqrt, False),
        (g_base, None, True),
        (g_base, cw_full, True),
    ]

    # Add spatial sensitivity cluster -cw profiles for grids large enough to have >= 8 blocks
    nbx, nby = w // bx, h // by
    if nbx * nby >= 8 and num_cluster_profiles > 0:
        crop = grid_np[: nby * by, : nbx * bx, :]
        blk_var = crop.reshape(nby, by, nbx, bx, 4).var(axis=(1, 3)).reshape(-1, 4)
        blk_score = blk_var * diag_n[None, :]
        labels = _kmeans_4d(blk_score, k=num_cluster_profiles, seed=0)
        for ci in range(num_cluster_profiles):
            mask = labels == ci
            if np.any(mask):
                w_c = np.sqrt(np.clip(blk_score[mask].mean(axis=0), 1e-6, None))
                configs.append((g_base, _cw_vec(w_c), False))

    # Slight contrast stretch pre-encode (helps ASTC endpoint utilization in blocks with flat channels)
    if h >= 16 and w >= 16:
        g_pos = np.clip(grid_np * 1.04, qspec.quant_min, qspec.quant_max)
        g_pos_q = uint8_to_feature_np(feature_to_uint8_np(g_pos, qspec), qspec)
        configs.append((g_pos_q, cw_full, False))

    cands: List[np.ndarray] = []
    seen_hashes = set()
    misses_before = int(cache.misses)
    for g_in, cw_v, dec_u8 in configs:
        dec_f, _, _ = cache.encode_and_decode(
            g_in,
            block=codec.block,
            cw=cw_v,
            decode_unorm8=dec_u8,
            extra_args=(),
            astc_codec=codec,
        )
        h_key = hash(dec_f.tobytes())
        if h_key not in seen_hashes:
            seen_hashes.add(h_key)
            cands.append(dec_f.astype(np.float32))
    new_calls = max(0, int(cache.misses) - misses_before)
    return cands, new_calls


@torch.no_grad()
def _eval_multi_lod_loss_map_for_shared_mip(
    model: SharedMipFNTCModel,
    mat: MaterialSet,
    gt_raw_chain: Sequence[torch.Tensor],
    affected_lods: Sequence[int],
    affected_cont_lods: Sequence[int],
    lw_norm: torch.Tensor,
    lod_alpha: np.ndarray,
    uv_cache: Dict[int, torch.Tensor],
    eff_grids: Sequence[torch.Tensor],
) -> Dict[int, torch.Tensor]:
    """Compute per-pixel `[H_l, W_l]` weighted reconstruction squared error at each affected integer & mid LOD."""
    err_maps: Dict[int, torch.Tensor] = {}
    for lv in affected_lods:
        mh, mw, _ = gt_raw_chain[lv].shape
        uv = uv_cache[lv]
        pred = apply_decoder_postprocess(
            model.decode_integer_lod_raw(uv, lv, eff_grids=eff_grids),
            mat,
            apply_clamp=True,
            normalize_normal=True,
        ).view(mh, mw, mat.num_channels)
        err = torch.sum(((pred - gt_raw_chain[lv]) ** 2) * lw_norm.view(1, 1, -1), dim=-1)
        err_maps[lv] = float(lod_alpha[lv]) * err
    for lv in affected_cont_lods:
        mh, mw, _ = gt_raw_chain[lv].shape
        uv = uv_cache[lv]
        lf = float(lv) + 0.5
        pred_c = apply_decoder_postprocess(
            model.decode_continuous_lod_raw(uv, lf, eff_grids=eff_grids),
            mat,
            apply_clamp=True,
            normalize_normal=True,
        ).view(mh, mw, mat.num_channels)
        gt_half = uv_cache.get(1000 + lv)
        if gt_half is not None:
            err_c = torch.sum(((pred_c - gt_half) ** 2) * lw_norm.view(1, 1, -1), dim=-1)
            err_maps[1000 + lv] = 0.25 * float(lod_alpha[lv]) * err_c
    return err_maps


def _disjoint_phase_groups(n_blocks: int, stride: int = 3) -> List[List[int]]:
    """Partition `[0..n_blocks-1]` into disjoint phases with circular distance >= 2 blocks (no halo overlap)."""
    if n_blocks <= 1:
        return [[0]] if n_blocks == 1 else []
    s = min(stride, n_blocks)
    groups: List[List[int]] = []
    for p in range(s):
        idx = list(range(p, n_blocks, s))
        if not idx:
            continue
        if len(idx) >= 2 and (n_blocks - idx[-1] + idx[0]) < 3:
            groups.append(idx[:-1])
            groups.append([idx[-1]])
        else:
            groups.append(idx)
    return groups


def _precompute_phase_gather_indices_shapes(
    rys: Sequence[int],
    rxs: Sequence[int],
    by: int,
    bx: int,
    gh: int,
    gw: int,
    map_shapes: Dict[int, Tuple[int, int]],
    device: torch.device,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor, float]]:
    """Precompute `[len(rys), wy]` and `[len(rxs), wx]` wrap-safe gather indices per error map."""
    out: Dict[int, Tuple[torch.Tensor, torch.Tensor, float]] = {}
    for key, (mh, mw) in map_shapes.items():
        sy = float(mh) / float(gh)
        sx = float(mw) / float(gw)
        hy = max(2, int(math.ceil(2.0 * sy)))
        hx = max(2, int(math.ceil(2.0 * sx)))
        wy = int(math.ceil(by * sy)) + 2 * hy + 1
        wx = int(math.ceil(bx * sx)) + 2 * hx + 1
        off_y = torch.arange(wy, device=device, dtype=torch.long)
        off_x = torch.arange(wx, device=device, dtype=torch.long)
        starts_y = torch.tensor([int(math.floor(ry * by * sy)) - hy for ry in rys], device=device, dtype=torch.long)
        starts_x = torch.tensor([int(math.floor(rx * bx * sx)) - hx for rx in rxs], device=device, dtype=torch.long)
        ys_idx = (starts_y.unsqueeze(1) + off_y.unsqueeze(0)) % mh
        xs_idx = (starts_x.unsqueeze(1) + off_x.unsqueeze(0)) % mw
        out[key] = (ys_idx, xs_idx, 1.0 / float(mh * mw))
    return out


def _precompute_phase_gather_indices(
    rys: Sequence[int],
    rxs: Sequence[int],
    by: int,
    bx: int,
    gh: int,
    gw: int,
    emaps: Dict[int, torch.Tensor],
    device: torch.device,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor, float]]:
    return _precompute_phase_gather_indices_shapes(
        rys, rxs, by, bx, gh, gw, {k: tuple(m.shape) for k, m in emaps.items()}, device
    )


@torch.no_grad()
def _sample_bilinear_repeat_batch(grids_batch: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Exact texel-center circular repeat bilinear sampling across `[K, H, W, 4]` candidate grids -> `[N, K, 4]`."""
    k, h, w, c = grids_batch.shape
    n = uv.shape[0]
    if h == 1 and w == 1:
        return grids_batch[:, 0, 0, :].unsqueeze(0).expand(n, k, c)
    u = torch.remainder(uv[:, 0], 1.0)
    v = torch.remainder(uv[:, 1], 1.0)
    pos_x = u * float(w) - 0.5
    pos_y = v * float(h) - 0.5
    ix0 = torch.floor(pos_x).long()
    iy0 = torch.floor(pos_y).long()
    fx = (pos_x - ix0.to(pos_x.dtype)).view(n, 1, 1)
    fy = (pos_y - iy0.to(pos_y.dtype)).view(n, 1, 1)
    x0 = torch.remainder(ix0, w)
    x1 = torch.remainder(ix0 + 1, w)
    y0 = torch.remainder(iy0, h)
    y1 = torch.remainder(iy0 + 1, h)
    flat = grids_batch.permute(1, 2, 0, 3).reshape(h * w, k * c)
    v00 = flat.index_select(0, y0 * w + x0).view(n, k, c)
    v10 = flat.index_select(0, y0 * w + x1).view(n, k, c)
    v01 = flat.index_select(0, y1 * w + x0).view(n, k, c)
    v11 = flat.index_select(0, y1 * w + x1).view(n, k, c)
    return (
        v00 * ((1.0 - fx) * (1.0 - fy))
        + v10 * (fx * (1.0 - fy))
        + v01 * ((1.0 - fx) * fy)
        + v11 * (fx * fy)
    )


@torch.no_grad()
def select_blocks_joint_multilod(
    model: nn.Module,
    mat: MaterialSet,
    gt_raw_chain: Sequence[torch.Tensor],
    gt_phys_chain: Sequence[torch.Tensor],
    codec_list: Sequence[OfficialASTCCodec],
    cache: ASTCEncodeCache,
    *,
    source_grids: Optional[Any] = None,
    loss_scheme: str = "fntc_source",
    lod_decay: float = 0.68,
    include_cont_in_selection: bool = True,
    num_cluster_profiles: int = 2,
    use_batched_fast_path: bool = True,
    progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Task 7.2 True Multi-LOD Joint ASTC Candidate Selection using vectorized disjoint-phase GPU evaluation.

    Generates ASTC candidates from clean pre-ASTC `source_grids` (never double-compressing
    already-encoded ASTC textures), compares against the current deployed grid as Candidate 0,
    and accepts swaps ONLY when exact joint multi-LOD loss strictly improves.
    """
    dev = next(model.parameters()).device
    lw = compute_fntc_loss_weights(mat, loss_scheme).to(dev)
    lw_norm = lw / lw.mean()

    if isinstance(model, SharedMipFNTCModel):
        codec = codec_list[0]
        bx, by = parse_block_tuple(codec.block)
        lod_alpha = default_lod_weights(model.num_levels, decay=lod_decay)
        uv_cache: Dict[int, torch.Tensor] = {}
        for lv, g_raw in enumerate(gt_raw_chain):
            mh, mw, _ = g_raw.shape
            uv = make_texel_center_uvs(mh, mw, device=dev)
            uv_cache[lv] = uv
            if include_cont_in_selection and lv < model.max_mip:
                uv_cache[1000 + lv] = sample_physical_gt_trilinear(gt_phys_chain, uv, float(lv) + 0.5, mat).view(mh, mw, mat.num_channels)

        curr_grids = [g.detach().clone() for g in model.grids]
        src_np_list = list(source_grids) if source_grids is not None else [g.cpu().numpy() for g in curr_grids]
        total_astc_calls = 0
        total_blocks_swapped = 0
        total_blocks = 0
        t0 = time.perf_counter()

        for j in reversed(range(model.num_levels)):
            gj = curr_grids[j]
            gh, gw, _ = gj.shape
            if progress:
                progress(f"ASTC selecting blocks at mip {j} ({gw}x{gh})")
            M_j = compute_joint_mip_sensitivity_metric(model, mat, j, loss_scheme=loss_scheme, lod_decay=lod_decay)
            cands_pool, n_calls = build_astc_candidate_pool_for_grid(
                src_np_list[j], M_j, codec, cache, num_cluster_profiles=num_cluster_profiles
            )
            total_astc_calls += n_calls

            affected = [lv for lv in model.affected_lods_for_mip(j) if lv < len(gt_raw_chain)]
            affected_set = set(affected)
            max_c_lod = min(model.max_mip, len(gt_raw_chain) - 1)
            affected_cont = (
                [m for m in range(max_c_lod) if (m in affected_set or (m + 1) in affected_set)]
                if include_cont_in_selection
                else []
            )
            if not affected or not cands_pool:
                continue

            # Candidate 0 is ALWAYS current deployed grid (so prior swaps & baseline never regress!)
            cands_t = [curr_grids[j].clone()] + [torch.from_numpy(c_np.astype(np.float32)).to(dev) for c_np in cands_pool]

            nby = (gh + by - 1) // by
            nbx = (gw + bx - 1) // bx
            total_blocks += nby * nbx
            if nby * nbx == 1:
                best_idx = 0
                best_loss = float("inf")
                for ci, ct in enumerate(cands_t):
                    curr_grids[j] = ct
                    emap = _eval_multi_lod_loss_map_for_shared_mip(
                        model, mat, gt_raw_chain, affected, affected_cont, lw_norm, lod_alpha, uv_cache, curr_grids
                    )
                    tot_l = sum(float(m.mean().item()) for m in emap.values())
                    if tot_l < best_loss:
                        best_loss = tot_l
                        best_idx = ci
                curr_grids[j] = cands_t[best_idx].clone()
                if best_idx > 0:
                    total_blocks_swapped += 1
                continue

            cands_stack = torch.stack(cands_t, dim=0)  # [C, gh, gw, 4]
            py_id = torch.arange(gh, device=dev) // by
            px_id = torch.arange(gw, device=dev) // bx

            row_groups = _disjoint_phase_groups(nby, stride=3)
            col_groups = _disjoint_phase_groups(nbx, stride=3)

            map_shapes: Dict[int, Tuple[int, int]] = {}
            for lv in affected:
                map_shapes[lv] = tuple(gt_raw_chain[lv].shape[:2])
            for lv in affected_cont:
                if (1000 + lv) in uv_cache:
                    map_shapes[1000 + lv] = tuple(gt_raw_chain[lv].shape[:2])

            use_fast_shared = bool(use_batched_fast_path and (not model._has_uv_phase))
            j_eff_map: Dict[Tuple[int, bool], Optional[torch.Tensor]] = {}
            if use_fast_shared:
                for lv in affected:
                    j_eff_map[(lv, False)] = model.effective_jacobian_for_lod_mip(lv, j)
                for lv in affected_cont:
                    j0 = model.effective_jacobian_for_lod_mip(lv, j)
                    j1 = model.effective_jacobian_for_lod_mip(min(lv + 1, model.max_mip), j)
                    if j0 is None and j1 is None:
                        j_eff_map[(lv, True)] = None
                    else:
                        z_j = torch.zeros((mat.num_channels, 4), device=dev, dtype=torch.float32)
                        j_eff_map[(lv, True)] = 0.5 * (j0 if j0 is not None else z_j) + 0.5 * (j1 if j1 is not None else z_j)

            for rys in row_groups:
                rys_t = torch.tensor(rys, device=dev, dtype=torch.long)
                row_mask = torch.isin(py_id, rys_t).view(gh, 1, 1)
                for rxs in col_groups:
                    rxs_t = torch.tensor(rxs, device=dev, dtype=torch.long)
                    phase_mask = row_mask & torch.isin(px_id, rxs_t).view(1, gw, 1)
                    gather_idx = _precompute_phase_gather_indices_shapes(rys, rxs, by, bx, gh, gw, map_shapes, dev)

                    # Pre-extract phase-local UV & GT tensors (exact support of disjoint phase blocks!)
                    sub_inputs: List[Tuple[int, bool, torch.Tensor, torch.Tensor, float, int, int]] = []
                    for lv in affected:
                        mh, mw = map_shapes[lv]
                        ys_idx, xs_idx, inv_area = gather_idx[lv]
                        uv_sub = uv_cache[lv].view(mh, mw, 2)[ys_idx[:, None, :, None], xs_idx[None, :, None, :]].reshape(-1, 2)
                        gt_sub = gt_raw_chain[lv][ys_idx[:, None, :, None], xs_idx[None, :, None, :]].reshape(-1, mat.num_channels)
                        sub_inputs.append((lv, False, uv_sub, gt_sub, float(lod_alpha[lv]) * inv_area, ys_idx.shape[1], xs_idx.shape[1]))
                    for lv in affected_cont:
                        key = 1000 + lv
                        if key not in map_shapes:
                            continue
                        mh, mw = map_shapes[key]
                        ys_idx, xs_idx, inv_area = gather_idx[key]
                        uv_sub = uv_cache[lv].view(mh, mw, 2)[ys_idx[:, None, :, None], xs_idx[None, :, None, :]].reshape(-1, 2)
                        gt_sub = uv_cache[key][ys_idx[:, None, :, None], xs_idx[None, :, None, :]].reshape(-1, mat.num_channels)
                        sub_inputs.append((lv, True, uv_sub, gt_sub, 0.25 * float(lod_alpha[lv]) * inv_area, ys_idx.shape[1], xs_idx.shape[1]))

                    if use_fast_shared:
                        k_cands = len(cands_t)
                        work_stack = torch.where(phase_mask.unsqueeze(0), cands_stack, curr_grids[j].unsqueeze(0))
                        work_stack[0] = curr_grids[j]
                        zero_grids = list(curr_grids)
                        zero_grids[j] = torch.zeros_like(curr_grids[j])

                        feat_all_by_lv: Dict[int, torch.Tensor] = {}
                        scores = torch.zeros((k_cands, len(rys), len(rxs)), device=dev, dtype=torch.float32)
                        lw_v = lw_norm.view(1, 1, -1)
                        n_r, n_c = len(rys), len(rxs)
                        for lv_i, is_c, uvs, gts, scale_w, wy_i, wx_i in sub_inputs:
                            raw_zero = (
                                model.decode_continuous_lod_raw(uvs, float(lv_i) + 0.5, eff_grids=zero_grids)
                                if is_c
                                else model.decode_integer_lod_raw(uvs, lv_i, eff_grids=zero_grids)
                            )
                            j_eff = j_eff_map.get((lv_i, is_c))
                            if j_eff is None:
                                pred_0 = apply_decoder_postprocess(raw_zero, mat, apply_clamp=True, normalize_normal=True)
                                err_0 = torch.sum(((pred_0 - gts) ** 2) * lw_norm.view(1, -1), dim=-1)
                                sc_0 = err_0.view(n_r, n_c, wy_i, wx_i).sum(dim=(-1, -2)) * scale_w
                                scores = scores + sc_0.unsqueeze(0)
                                continue
                            if lv_i not in feat_all_by_lv:
                                feat_all_by_lv[lv_i] = _sample_bilinear_repeat_batch(work_stack, uvs)  # [N, K, 4]
                            feat_all = feat_all_by_lv[lv_i]
                            raw_all = raw_zero.unsqueeze(1) + torch.matmul(feat_all, j_eff.t())  # [N, K, C]
                            n_pix = uvs.shape[0]
                            pred_all = apply_decoder_postprocess(
                                raw_all.reshape(-1, mat.num_channels), mat, apply_clamp=True, normalize_normal=True
                            ).view(n_pix, k_cands, mat.num_channels)
                            err_all = torch.sum(((pred_all - gts.unsqueeze(1)) ** 2) * lw_v, dim=-1)  # [N, K]
                            scores = scores + err_all.view(n_r, n_c, wy_i, wx_i, k_cands).sum(dim=(2, 3)).permute(2, 0, 1) * scale_w
                        best_c = torch.argmin(scores, dim=0)
                    else:
                        def _eval_phase_scores(grids_eval: Sequence[torch.Tensor]) -> torch.Tensor:
                            sc = torch.zeros((len(rys), len(rxs)), device=dev, dtype=torch.float32)
                            for lv_i, is_c, uvs, gts, scale_w, wy_i, wx_i in sub_inputs:
                                raw_s = (
                                    model.decode_continuous_lod_raw(uvs, float(lv_i) + 0.5, eff_grids=grids_eval)
                                    if is_c
                                    else model.decode_integer_lod_raw(uvs, lv_i, eff_grids=grids_eval)
                                )
                                pred_s = apply_decoder_postprocess(raw_s, mat, apply_clamp=True, normalize_normal=True)
                                err_s = torch.sum(((pred_s - gts) ** 2) * lw_norm.view(1, -1), dim=-1)
                                sc = sc + err_s.view(len(rys), len(rxs), wy_i, wx_i).sum(dim=(-1, -2)) * scale_w
                            return sc

                        base_sc = _eval_phase_scores(curr_grids)
                        delta_scores = torch.zeros((len(cands_t), len(rys), len(rxs)), device=dev, dtype=torch.float32)
                        for ci in range(1, len(cands_t)):
                            work_grid = torch.where(phase_mask, cands_t[ci], curr_grids[j])
                            trial_grids = list(curr_grids)
                            trial_grids[j] = work_grid
                            delta_scores[ci] = _eval_phase_scores(trial_grids) - base_sc

                        best_c = torch.argmin(delta_scores, dim=0)  # [len(rys), len(rxs)]

                    if torch.any(best_c > 0):
                        full_choice = torch.zeros((nby, nbx), device=dev, dtype=torch.long)
                        full_choice[rys_t[:, None], rxs_t[None, :]] = best_c
                        pix_choice = full_choice[py_id[:, None], px_id[None, :]]
                        chosen_pix = torch.gather(
                            cands_stack, 0, pix_choice.view(1, gh, gw, 1).expand(1, gh, gw, 4)
                        ).squeeze(0)
                        curr_grids[j] = torch.where(phase_mask & (pix_choice.unsqueeze(-1) > 0), chosen_pix, curr_grids[j])
                        total_blocks_swapped += int((best_c > 0).sum().item())

        # Strict Task 0.2 guarantee: commit selected grids back to model and ensure state consistency
        model.load_grids_np([g.cpu().numpy() for g in curr_grids])
        dt = time.perf_counter() - t0
        return {
            "select_s": float(dt),
            "astc_new_calls": int(total_astc_calls),
            "blocks_total": int(total_blocks),
            "blocks_swapped": int(total_blocks_swapped),
        }

    elif isinstance(model, DualTexMultiscaleFNTCModel):
        lod_alpha = default_lod_weights(model.num_ref_levels, decay=lod_decay)
        uv_cache_d: Dict[int, torch.Tensor] = {
            lv: make_texel_center_uvs(g.shape[0], g.shape[1], device=dev) for lv, g in enumerate(gt_raw_chain)
        }
        p0_t = [g.detach().clone() for g in model.pyr0]
        p1_t = [g.detach().clone() for g in model.pyr1]
        if source_grids is not None:
            src0_np, src1_np = source_grids
        else:
            src0_np = [g.cpu().numpy() for g in p0_t]
            src1_np = [g.cpu().numpy() for g in p1_t]
        total_astc_calls = 0
        total_blocks_swapped = 0
        total_blocks = 0
        t0 = time.perf_counter()

        def _dual_err_map(affected_lods: Sequence[int], cur0: Sequence[torch.Tensor], cur1: Sequence[torch.Tensor]) -> Dict[int, torch.Tensor]:
            out = {}
            for lv in affected_lods:
                mh, mw, _ = gt_raw_chain[lv].shape
                uv = uv_cache_d[lv]
                raw = model.decode_continuous_lod_raw(uv, float(lv), eff0=cur0, eff1=cur1)
                pred = apply_decoder_postprocess(raw, mat, apply_clamp=True, normalize_normal=True).view(mh, mw, mat.num_channels)
                out[lv] = float(lod_alpha[lv]) * torch.sum(((pred - gt_raw_chain[lv]) ** 2) * lw_norm.view(1, 1, -1), dim=-1)
            return out

        for gi, (pyr_cur, src_cur, codec) in enumerate(((p0_t, src0_np, codec_list[0]), (p1_t, src1_np, codec_list[1]))):
            bx, by = parse_block_tuple(codec.block)
            for j in reversed(range(len(pyr_cur))):
                gj = pyr_cur[j]
                gh, gw, _ = gj.shape
                if progress:
                    progress(f"ASTC selecting blocks for texture {gi} at mip {j} ({gw}x{gh})")
                M_j = compute_joint_mip_sensitivity_metric(model, mat, j, is_dual_grid_idx=gi, loss_scheme=loss_scheme, lod_decay=lod_decay)
                cands_pool, n_calls = build_astc_candidate_pool_for_grid(
                    src_cur[j], M_j, codec, cache, num_cluster_profiles=num_cluster_profiles
                )
                total_astc_calls += n_calls
                if not cands_pool:
                    continue

                if model.decoupled_per_lod:
                    affected = [j] if j < model.num_ref_levels else []
                else:
                    affected = []
                    for lv in range(model.num_ref_levels):
                        lt = model.hw_lods_for_screen_lod(float(lv))[gi]
                        m0 = int(math.floor(lt))
                        m1 = min(m0 + 1, len(pyr_cur) - 1)
                        if m0 == j or (m1 == j and abs(lt - m0) > 1e-6):
                            affected.append(lv)
                if not affected:
                    continue

                cands_t = [pyr_cur[j].clone()] + [torch.from_numpy(c_np.astype(np.float32)).to(dev) for c_np in cands_pool]

                nby = (gh + by - 1) // by
                nbx = (gw + bx - 1) // bx
                total_blocks += nby * nbx
                if nby * nbx == 1:
                    best_idx, best_l = 0, float("inf")
                    for ci, ct in enumerate(cands_t):
                        pyr_cur[j] = ct
                        em = _dual_err_map(affected, p0_t, p1_t)
                        tl = sum(float(m.mean().item()) for m in em.values())
                        if tl < best_l:
                            best_l, best_idx = tl, ci
                    pyr_cur[j] = cands_t[best_idx].clone()
                    if best_idx > 0:
                        total_blocks_swapped += 1
                    continue

                cands_stack = torch.stack(cands_t, dim=0)
                py_id = torch.arange(gh, device=dev) // by
                px_id = torch.arange(gw, device=dev) // bx
                use_fast_dual = bool(use_batched_fast_path and model.activation == "affine")
                dual_j_map: Dict[int, Optional[torch.Tensor]] = {}
                if use_fast_dual:
                    w_slice = model.W[:, 4 * gi : 4 * (gi + 1)]
                    for lv in affected:
                        if model.decoupled_per_lod:
                            w_j = 1.0 if lv == j else 0.0
                        else:
                            lt = model.hw_lods_for_screen_lod(float(lv))[gi]
                            m0 = int(math.floor(lt))
                            m1 = min(m0 + 1, len(pyr_cur) - 1)
                            ft = lt - float(m0)
                            w_j = (1.0 - ft if m0 == j else 0.0) + (ft if m1 == j else 0.0)
                        dual_j_map[lv] = (w_j * w_slice) if w_j > 1e-7 else None

                for rys in _disjoint_phase_groups(nby, stride=3):
                    rys_t = torch.tensor(rys, device=dev, dtype=torch.long)
                    row_mask = torch.isin(py_id, rys_t).view(gh, 1, 1)
                    for rxs in _disjoint_phase_groups(nbx, stride=3):
                        rxs_t = torch.tensor(rxs, device=dev, dtype=torch.long)
                        phase_mask = row_mask & torch.isin(px_id, rxs_t).view(1, gw, 1)
                        map_shapes_d = {lv: tuple(gt_raw_chain[lv].shape[:2]) for lv in affected}
                        gather_idx = _precompute_phase_gather_indices_shapes(rys, rxs, by, bx, gh, gw, map_shapes_d, dev)
                        sub_d: List[Tuple[int, torch.Tensor, torch.Tensor, float, int, int]] = []
                        for lv in affected:
                            mh, mw = map_shapes_d[lv]
                            ys_idx, xs_idx, inv_area = gather_idx[lv]
                            uv_sub = uv_cache_d[lv].view(mh, mw, 2)[ys_idx[:, None, :, None], xs_idx[None, :, None, :]].reshape(-1, 2)
                            gt_sub = gt_raw_chain[lv][ys_idx[:, None, :, None], xs_idx[None, :, None, :]].reshape(-1, mat.num_channels)
                            sub_d.append((lv, uv_sub, gt_sub, float(lod_alpha[lv]) * inv_area, ys_idx.shape[1], xs_idx.shape[1]))

                        if use_fast_dual:
                            k_cands = len(cands_t)
                            work_stack = torch.where(phase_mask.unsqueeze(0), cands_stack, pyr_cur[j].unsqueeze(0))
                            work_stack[0] = pyr_cur[j]
                            z0_l = list(p0_t)
                            z1_l = list(p1_t)
                            if gi == 0:
                                z0_l[j] = torch.zeros_like(pyr_cur[j])
                            else:
                                z1_l[j] = torch.zeros_like(pyr_cur[j])
                            scores = torch.zeros((k_cands, len(rys), len(rxs)), device=dev, dtype=torch.float32)
                            lw_v = lw_norm.view(1, 1, -1)
                            n_r, n_c = len(rys), len(rxs)
                            for lv_i, uvs, gts, scale_w, wy_i, wx_i in sub_d:
                                raw_zero = model.decode_continuous_lod_raw(uvs, float(lv_i), eff0=z0_l, eff1=z1_l)
                                j_eff = dual_j_map.get(lv_i)
                                if j_eff is None:
                                    pred_0 = apply_decoder_postprocess(raw_zero, mat, apply_clamp=True, normalize_normal=True)
                                    err_0 = torch.sum(((pred_0 - gts) ** 2) * lw_norm.view(1, -1), dim=-1)
                                    scores = scores + (err_0.view(n_r, n_c, wy_i, wx_i).sum(dim=(-1, -2)) * scale_w).unsqueeze(0)
                                    continue
                                feat_all = _sample_bilinear_repeat_batch(work_stack, uvs)
                                raw_all = raw_zero.unsqueeze(1) + torch.matmul(feat_all, j_eff.t())
                                n_pix = uvs.shape[0]
                                pred_all = apply_decoder_postprocess(
                                    raw_all.reshape(-1, mat.num_channels), mat, apply_clamp=True, normalize_normal=True
                                ).view(n_pix, k_cands, mat.num_channels)
                                err_all = torch.sum(((pred_all - gts.unsqueeze(1)) ** 2) * lw_v, dim=-1)
                                scores = scores + err_all.view(n_r, n_c, wy_i, wx_i, k_cands).sum(dim=(2, 3)).permute(2, 0, 1) * scale_w
                            best_c = torch.argmin(scores, dim=0)
                        else:
                            def _eval_dual_phase(c0: Sequence[torch.Tensor], c1: Sequence[torch.Tensor]) -> torch.Tensor:
                                sc = torch.zeros((len(rys), len(rxs)), device=dev, dtype=torch.float32)
                                for lv_i, uvs, gts, scale_w, wy_i, wx_i in sub_d:
                                    raw_s = model.decode_continuous_lod_raw(uvs, float(lv_i), eff0=c0, eff1=c1)
                                    pred_s = apply_decoder_postprocess(raw_s, mat, apply_clamp=True, normalize_normal=True)
                                    err_s = torch.sum(((pred_s - gts) ** 2) * lw_norm.view(1, -1), dim=-1)
                                    sc = sc + err_s.view(len(rys), len(rxs), wy_i, wx_i).sum(dim=(-1, -2)) * scale_w
                                return sc

                            base_sc = _eval_dual_phase(p0_t, p1_t)
                            delta_scores = torch.zeros((len(cands_t), len(rys), len(rxs)), device=dev, dtype=torch.float32)
                            for ci in range(1, len(cands_t)):
                                work_grid = torch.where(phase_mask, cands_t[ci], pyr_cur[j])
                                t0_l = list(p0_t)
                                t1_l = list(p1_t)
                                if gi == 0:
                                    t0_l[j] = work_grid
                                else:
                                    t1_l[j] = work_grid
                                delta_scores[ci] = _eval_dual_phase(t0_l, t1_l) - base_sc

                            best_c = torch.argmin(delta_scores, dim=0)

                        if torch.any(best_c > 0):
                            full_choice = torch.zeros((nby, nbx), device=dev, dtype=torch.long)
                            full_choice[rys_t[:, None], rxs_t[None, :]] = best_c
                            pix_choice = full_choice[py_id[:, None], px_id[None, :]]
                            chosen_pix = torch.gather(
                                cands_stack, 0, pix_choice.view(1, gh, gw, 1).expand(1, gh, gw, 4)
                            ).squeeze(0)
                            pyr_cur[j] = torch.where(phase_mask & (pix_choice.unsqueeze(-1) > 0), chosen_pix, pyr_cur[j])
                            total_blocks_swapped += int((best_c > 0).sum().item())

        model.load_pyrs_np([g.cpu().numpy() for g in p0_t], [g.cpu().numpy() for g in p1_t])
        dt = time.perf_counter() - t0
        return {
            "select_s": float(dt),
            "astc_new_calls": int(total_astc_calls),
            "blocks_total": int(total_blocks),
            "blocks_swapped": int(total_blocks_swapped),
        }
    raise TypeError(f"Unsupported model type {type(model)}")


# --------------------------------------------------------------------------------------
# Complete Closed-Loop Pipeline (FP32 -> RGBA8 -> ASTC_std -> Joint ASTC + Alt Opt)
# --------------------------------------------------------------------------------------

def evaluate_lod_suite(
    model: nn.Module,
    mat: MaterialSet,
    gt_raw_chain: Sequence[torch.Tensor],
    gt_phys_chain: Sequence[torch.Tensor],
    *,
    int_lods: Sequence[int] = (0, 1, 2, 3, 4),
    cont_lods: Sequence[float] = (0.5, 1.5, 2.5),
    compute_ssim_mip0: bool = False,
) -> Dict[str, Any]:
    """Evaluate integer LODs + continuous LODs + aggregate summaries with unified physical GT."""
    int_res: Dict[int, Dict[str, Any]] = {}
    for lv in int_lods:
        if lv <= len(gt_raw_chain) - 1:
            int_res[lv] = evaluate_model_at_lod(
                model, mat, gt_raw_chain, gt_phys_chain, float(lv),
                compute_ssim=(compute_ssim_mip0 and lv == 0),
            )
    cont_res: Dict[float, Dict[str, Any]] = {}
    for lf in cont_lods:
        if lf <= len(gt_raw_chain) - 1:
            cont_res[lf] = evaluate_model_at_lod(model, mat, gt_raw_chain, gt_phys_chain, float(lf), compute_ssim=False)

    mean_int = float(np.mean([v["psnr_channel"] for v in int_res.values()])) if int_res else float("nan")
    mean_cont = float(np.mean([v["psnr_channel"] for v in cont_res.values()])) if cont_res else float("nan")
    r0 = int_res.get(0, {})
    out: Dict[str, Any] = {
        "lod0_psnr": float(r0.get("psnr_channel", float("nan"))),
        "lod0_psnr_map": float(r0.get("psnr_map", float("nan"))),
        "lod0_psnr_semantic": float(r0.get("psnr_semantic", float("nan"))),
        "lod0_ssim": float(r0.get("ssim", float("nan"))),
        "lod0_albedo_psnr": float(r0.get("albedo_psnr", float("nan"))),
        "lod0_albedo_linear_psnr": float(r0.get("albedo_linear_psnr", float("nan"))),
        "lod0_normal_ang_mean": float(r0.get("normal_ang_mean", float("nan"))),
        "lod0_normal_ang_p95": float(r0.get("normal_ang_p95", float("nan"))),
        "lod0_roughness_psnr": float(r0.get("roughness_psnr", float("nan"))),
        "lod0_ao_psnr": float(r0.get("ao_psnr", float("nan"))),
        "lod0_height_psnr": float(r0.get("height_psnr", float("nan"))),
        "lod0_metalness_psnr": float(r0.get("metalness_psnr", float("nan"))),
        "mean_int_lod0_4_psnr": mean_int,
        "mean_cont_lod_psnr": mean_cont,
    }
    for lv, r in int_res.items():
        out[f"lod{lv}_psnr"] = float(r["psnr_channel"])
        out[f"lod{lv}_norm_err"] = float(r["normal_ang_mean"])
    for lf, r in cont_res.items():
        tag = str(lf).replace(".", "_")
        out[f"cont_lod{tag}_psnr"] = float(r["psnr_channel"])
    return out


def run_full_astc_pipeline(
    model: nn.Module,
    mat: MaterialSet,
    codecs: Sequence[OfficialASTCCodec],
    cache: ASTCEncodeCache,
    *,
    coord_mode: str = "even_odd_rot",
    use_joint_astc: bool = True,
    alt_rounds: int = 2,
    refit_steps: int = 250,
    cont_lod_train: bool = False,
    include_cont_in_selection: bool = True,
    loss_scheme: str = "fntc_source",
    seed: int = 0,
) -> Dict[str, Any]:
    """Run Steps 4-9 from Task 7.4: FP32 eval -> RGBA8 eval -> Coord opt -> Std ASTC -> Joint ASTC + Alt Refit."""
    dev = next(model.parameters()).device
    gt_raw_chain = build_physical_gt_mip_chain(mat, device=dev)
    gt_phys_chain = build_physical_gt_mip_chain_phys(mat, device=dev)

    # 1. FP32 eval (SSIM unused at FP32 stage)
    fp32_ev = evaluate_lod_suite(model, mat, gt_raw_chain, gt_phys_chain, compute_ssim_mip0=False)

    # 2. RGBA8 eval (before ASTC; only integer LODs used)
    if isinstance(model, SharedMipFNTCModel):
        orig_grids = model.export_grids_np()
        u8_grids = [uint8_to_feature_np(feature_to_uint8_np(g, model.quant_spec), model.quant_spec) for g in orig_grids]
        model.load_grids_np(u8_grids)
        rgba8_ev = evaluate_lod_suite(model, mat, gt_raw_chain, gt_phys_chain, cont_lods=(), compute_ssim_mip0=False)
        model.load_grids_np(orig_grids)
    else:
        orig0, orig1 = model.export_pyrs_np()
        u8_0 = [uint8_to_feature_np(feature_to_uint8_np(g, model.quant_spec), model.quant_spec) for g in orig0]
        u8_1 = [uint8_to_feature_np(feature_to_uint8_np(g, model.quant_spec), model.quant_spec) for g in orig1]
        model.load_pyrs_np(u8_0, u8_1)
        rgba8_ev = evaluate_lod_suite(model, mat, gt_raw_chain, gt_phys_chain, cont_lods=(), compute_ssim_mip0=False)
        model.load_pyrs_np(orig0, orig1)

    # 3. Coordinate optimization (optional)
    coord_info = apply_latent_coordinate_optimization(
        model, mat, coord_mode=coord_mode, loss_scheme=loss_scheme, gt_raw_chain=gt_raw_chain
    )
    if not coord_info["lossless_absorbed"] and coord_mode != "none":
        # Refit decoder slightly in FP32 to adapt to non-absorbable rotation before ASTC encode
        refit_decoder_post_astc(model, mat, gt_raw_chain, gt_phys_chain, steps=150, cont_lod=cont_lod_train, loss_scheme=loss_scheme, seed=seed)

    # 4. Standard official astcenc encode/decode across ALL levels down to 1x1
    t_astc0 = time.perf_counter()
    pre_astc_source: Any
    if isinstance(model, SharedMipFNTCModel):
        cur_np = model.export_grids_np()
        pre_astc_source = [g.copy() for g in cur_np]
        dec_np, raw_blobs, enc_meta = encode_pyramid_astc(cur_np, codecs[0], cache, quant_spec=model.quant_spec)
        model.load_grids_np(dec_np)
        aux_enc_meta = None
        if model.has_aux:
            aux_np = [g.detach().cpu().numpy() for g in model.aux_grids]
            aux_dec, _, aux_enc_meta = encode_pyramid_astc(aux_np, codecs[-1], cache, quant_spec=model.quant_spec)
            for p_a, d_a in zip(model.aux_grids, aux_dec):
                p_a.data.copy_(torch.from_numpy(d_a).to(dev))
    else:
        p0_np, p1_np = model.export_pyrs_np()
        pre_astc_source = ([g.copy() for g in p0_np], [g.copy() for g in p1_np])
        dec0, _, meta0 = encode_pyramid_astc(p0_np, codecs[0], cache, quant_spec=model.quant_spec)
        dec1, _, meta1 = encode_pyramid_astc(p1_np, codecs[1], cache, quant_spec=model.quant_spec)
        model.load_pyrs_np(dec0, dec1)
        enc_meta = {
            "net_payload_bytes": meta0["net_payload_bytes"] + meta1["net_payload_bytes"],
            "astc_encode_s": meta0["astc_encode_s"] + meta1["astc_encode_s"],
            "astc_new_calls": meta0["astc_new_calls"] + meta1["astc_new_calls"],
        }

    std_astc_ev = evaluate_lod_suite(model, mat, gt_raw_chain, gt_phys_chain, int_lods=(0,), cont_lods=(), compute_ssim_mip0=False)

    # 5. Post-ASTC decoder refit (baseline even for standard ASTC so decoder isn't biased against non-joint!)
    refit_info0 = refit_decoder_post_astc(
        model, mat, gt_raw_chain, gt_phys_chain, steps=refit_steps, cont_lod=cont_lod_train, loss_scheme=loss_scheme, seed=seed
    )
    if use_joint_astc:
        std_refit_ev = evaluate_lod_suite(model, mat, gt_raw_chain, gt_phys_chain, int_lods=(0,), cont_lods=(), compute_ssim_mip0=False)
    else:
        std_refit_ev = evaluate_lod_suite(model, mat, gt_raw_chain, gt_phys_chain, compute_ssim_mip0=True)

    total_select_s = 0.0
    total_refit_s = float(refit_info0["refit_s"])
    total_calls = int(enc_meta["astc_new_calls"])
    round_logs: List[Dict[str, Any]] = []

    final_ev = std_refit_ev
    if use_joint_astc:
        n_rnds = max(1, int(alt_rounds))
        for rnd in range(1, n_rnds + 1):
            sel_info = select_blocks_joint_multilod(
                model, mat, gt_raw_chain, gt_phys_chain, codecs, cache,
                source_grids=pre_astc_source,
                loss_scheme=loss_scheme, include_cont_in_selection=include_cont_in_selection,
            )
            rf_info = refit_decoder_post_astc(
                model, mat, gt_raw_chain, gt_phys_chain, steps=refit_steps, cont_lod=cont_lod_train, loss_scheme=loss_scheme, seed=seed + rnd
            )
            rnd_ev = evaluate_lod_suite(model, mat, gt_raw_chain, gt_phys_chain, compute_ssim_mip0=(rnd == n_rnds))
            total_select_s += float(sel_info["select_s"])
            total_refit_s += float(rf_info["refit_s"])
            total_calls += int(sel_info["astc_new_calls"])
            round_logs.append({
                "round": rnd,
                "lod0_psnr": rnd_ev["lod0_psnr"],
                "mean_int_psnr": rnd_ev["mean_int_lod0_4_psnr"],
                "mean_cont_psnr": rnd_ev["mean_cont_lod_psnr"],
                "select_s": sel_info["select_s"],
                "refit_s": rf_info["refit_s"],
                "swapped": sel_info["blocks_swapped"],
            })
            final_ev = rnd_ev

    total_opt_s = time.perf_counter() - t_astc0
    return {
        "fp32": fp32_ev,
        "rgba8": rgba8_ev,
        "astc_std": std_astc_ev,
        "astc_std_refit": std_refit_ev,
        "astc_final": final_ev,
        "coord_info": coord_info,
        "round_logs": round_logs,
        "offline_astc_encode_s": float(enc_meta["astc_encode_s"]),
        "offline_select_s": float(total_select_s),
        "offline_refit_s": float(total_refit_s),
        "offline_post_s": float(total_opt_s),
        "astc_new_calls": int(total_calls),
    }
