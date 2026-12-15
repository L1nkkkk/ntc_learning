"""EXP-009 Training Objectives (Task 3: L0-L3 + PBR attribute weighting)."""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data.pbr import MaterialSet
from .fntc_train import compute_fntc_loss_weights
from .models.fntc import (
    enforce_wrap_boundary_inplace,
    make_texel_center_uvs,
    qat_noise_multiplier,
    quantize_feature_ste,
)
from .exp008_engine import default_lod_weights
from .exp008_infra import (
    apply_decoder_postprocess,
    build_physical_gt_mip_chain,
    build_physical_gt_mip_chain_phys,
    physical_to_raw_tensor,
    sample_bilinear_repeat_fast,
    sample_physical_gt_trilinear,
)
from .train import seed_everything


EVAL_OBJECTIVES = ("L0", "L1", "L2", "L3")


def build_channel_weights(mat: MaterialSet, loss_scheme: str = "fntc_source", attribute_weighting: Optional[Dict[str, float]] = None) -> torch.Tensor:
    lw = compute_fntc_loss_weights(mat, loss_scheme).clone()
    if attribute_weighting:
        for m in mat.maps:
            key = "metalness" if m.name in ("metalness", "metallic") else m.name
            if key in attribute_weighting:
                lw[m.start_ch:m.end_ch] *= float(attribute_weighting[key])
    return lw


def _qat_grids(model: nn.Module) -> List[torch.Tensor]:
    return model._effective_grids()


def train_sca_joint(
    model: nn.Module,
    mat: MaterialSet,
    *,
    steps: int = 1500,
    samples_per_step: int = 8192,
    lr_grid: float = 0.008,
    lr_decoder: float = 0.005,
    lr_mod: float = 0.004,
    lr_min_ratio: float = 0.04,
    late_qat_frac: float = 0.65,
    enable_qat: bool = True,
    objective: str = "L0",
    lambda_delta: float = 0.0,
    cont_lod_frac: float = 0.35,
    pair_frac: float = 0.25,
    attribute_weighting: Optional[Dict[str, float]] = None,
    loss_scheme: str = "fntc_source",
    highpass_reg_lambda: float = 0.0,
    lod_decay: float = 0.68,
    subpixel_enable: bool = True,
    subpixel_ratio: float = 0.5,
    subpixel_jitter: float = 0.5,
    max_train_mip: Optional[int] = None,
    seed: int = 0,
    device: str = "cuda",
    resume: Optional[dict] = None,
    checkpoint: Optional[Callable[[dict], None]] = None,
) -> Dict[str, Any]:
    if objective not in EVAL_OBJECTIVES:
        raise ValueError(f"Unknown objective {objective!r}; valid: {EVAL_OBJECTIVES}")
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
    extra_probs = lod_probs[1:] / max(float(lod_probs[1:].sum()), 1e-8) if train_max_mip > 0 else np.array([], dtype=np.float32)

    lw = build_channel_weights(mat, loss_scheme, attribute_weighting).to(dev)
    lw_norm = (lw / lw.mean()).view(1, mat.num_channels)

    uv_centers_per_mip = [make_texel_center_uvs(g.shape[0], g.shape[1], device=dev) for g in gt_raw_chain]
    gt_flat_per_mip = [g.reshape(-1, mat.num_channels) for g in gt_raw_chain]

    grid_params: List[nn.Parameter] = []
    mod_params: List[nn.Parameter] = []
    dec_params: List[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("grids.") or name.startswith("aux_grids.") or name.startswith("pyr0.") or name.startswith("pyr1."):
            grid_params.append(p)
        elif any(name.startswith(k) for k in ("sca_raw", "sca_center", "s_raw", "a_scalar", "R_full", "R_u", "R_v", "b_indep", "uv_phase_texels")):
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
    late_step = int(round(float(steps) * float(late_qat_frac)))

    use_cont = objective in ("L1", "L2", "L3")
    use_pair = objective in ("L2", "L3")
    use_delta = objective == "L3"
    n_total = int(samples_per_step)
    n_cont = int(round(n_total * float(cont_lod_frac))) if use_cont else 0
    n_int = n_total - n_cont

    # Explicit UV sampling uses gen. QAT noise in _effective_grids uses the
    # default device RNG, so restoring only the UV generator changes the result.
    start = 0
    elapsed_before = 0.
    if resume is not None:
        start = resume["step"]
        if not 0 < start < steps:
            raise ValueError("Invalid intermediate training step")
        opt.load_state_dict(resume["optimizer"])
        gen.set_state(resume["uv_rng"])
        np_rng.bit_generator.state = resume["lod_rng"]
        torch.set_rng_state(resume["cpu_rng"])
        if dev.type == "cuda":
            torch.cuda.set_rng_state(resume["cuda_rng"], dev)
        elapsed_before = resume["elapsed"]
    t0 = last_save = time.perf_counter()
    last_loss = 0.0
    last_comp: Dict[str, float] = {}
    for step in range(start + 1, int(steps) + 1):
        model.current_iter = step
        if enable_qat and step >= late_step and not model.qat_enable:
            model.qat_enable = True
        prog = float(step - 1) / float(max(1, steps - 1))
        lr_mult = lr_min_ratio + 0.5 * (1.0 - lr_min_ratio) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        opt.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=dev, dtype=torch.float32)
        comp: Dict[str, float] = {}
        eff_g = _qat_grids(model)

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
                raw_k = model.decode_integer_lod_raw(uv_k, lv, eff_grids=eff_g)
                pred_k = apply_decoder_postprocess(raw_k, mat, apply_clamp=True, normalize_normal=True, ste_clamp=True)
                loss_k = torch.mean(((pred_k - gt_k) ** 2) * lw_norm)
                total_loss = total_loss + float(w_s * (float(n_int) / float(n_total))) * loss_k
                comp[f"int{lv}"] = float(loss_k.item())

        if n_cont > 0 and train_max_mip > 0:
            lf = float(np_rng.uniform(0.0, float(min(train_max_mip, 5))))
            uv_c = torch.rand((max(256, n_cont), 2), generator=gen, device=dev)
            gt_c = sample_physical_gt_trilinear(gt_phys_chain, uv_c, lf, mat)
            raw_c = model.decode_continuous_lod_raw(uv_c, lf, eff_grids=eff_g)
            pred_c = apply_decoder_postprocess(raw_c, mat, apply_clamp=True, normalize_normal=True, ste_clamp=True)
            loss_c = torch.mean(((pred_c - gt_c) ** 2) * lw_norm)
            total_loss = total_loss + (float(n_cont) / float(n_total)) * loss_c
            comp["cont"] = float(loss_c.item())

        if use_pair and train_max_mip > 0:
            n_pair = max(1024, int(round(n_total * float(pair_frac))))
            l_pair = int(np_rng.integers(0, train_max_mip))
            uv_p = torch.rand((n_pair, 2), generator=gen, device=dev)
            gt_p0 = sample_physical_gt_trilinear(gt_phys_chain, uv_p, float(l_pair), mat)
            gt_p1 = sample_physical_gt_trilinear(gt_phys_chain, uv_p, float(l_pair + 1), mat)
            raw_p0 = model.decode_integer_lod_raw(uv_p, l_pair, eff_grids=eff_g)
            raw_p1 = model.decode_integer_lod_raw(uv_p, l_pair + 1, eff_grids=eff_g)
            pred_p0 = apply_decoder_postprocess(raw_p0, mat, apply_clamp=True, normalize_normal=True, ste_clamp=True)
            pred_p1 = apply_decoder_postprocess(raw_p1, mat, apply_clamp=True, normalize_normal=True, ste_clamp=True)
            loss_p0 = torch.mean(((pred_p0 - gt_p0) ** 2) * lw_norm)
            loss_p1 = torch.mean(((pred_p1 - gt_p1) ** 2) * lw_norm)
            loss_pair = 0.5 * (loss_p0 + loss_p1)
            total_loss = total_loss + float(pair_frac) * loss_pair
            comp["pair"] = float(loss_pair.item())
            if use_delta:
                loss_delta = torch.mean((((pred_p0 - pred_p1) - (gt_p0 - gt_p1)) ** 2) * lw_norm)
                total_loss = total_loss + float(lambda_delta) * loss_delta
                comp["delta"] = float(loss_delta.item())

        if highpass_reg_lambda > 0.0:
            g0 = eff_g[0]
            low = F.avg_pool2d(g0.permute(2, 0, 1).unsqueeze(0), kernel_size=2, stride=2)
            reg = torch.mean(low ** 2)
            total_loss = total_loss + float(highpass_reg_lambda) * reg
            comp["highpass_reg"] = float(reg.item())

        total_loss.backward()
        opt.step()

        with torch.no_grad():
            qmin, qmax = model.quant_spec.quant_min, model.quant_spec.quant_max
            if grid_params:
                torch._foreach_clamp_min_(grid_params, qmin)
                torch._foreach_clamp_max_(grid_params, qmax)
            if step % 16 == 0:
                for p in grid_params:
                    if p.shape[0] >= 4 and p.shape[1] >= 4:
                        enforce_wrap_boundary_inplace(p, strength=1.0)
            if hasattr(model, "project_modulation_"):
                model.project_modulation_()
            elif getattr(model, "sca_raw", None) is not None and model.sca_raw.requires_grad:
                model.sca_raw.clamp_(-1.5, 2.5)
        if checkpoint is not None and step < steps and (
            step == 1 or step % 100 == 0 or time.perf_counter() - last_save >= 10
        ):
            last_save = time.perf_counter()
            checkpoint(dict(
                step=step, loss=total_loss.item(), elapsed=elapsed_before + last_save - t0,
                optimizer=opt.state_dict(), uv_rng=gen.get_state(), lod_rng=np_rng.bit_generator.state,
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
            ))
        if step == int(steps):
            last_loss = float(total_loss.item())
            last_comp = comp

    elapsed = elapsed_before + time.perf_counter() - t0
    model.eval()
    return {
        "train_s": float(elapsed),
        "final_loss": float(last_loss),
        "steps": int(steps),
        "max_train_mip": int(train_max_mip),
        "objective": objective,
        "lambda_delta": float(lambda_delta),
        "attribute_weighting": str(attribute_weighting or {}),
        "highpass_reg_lambda": float(highpass_reg_lambda),
        "loss_components": last_comp,
    }
