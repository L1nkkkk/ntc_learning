"""FNTC training loop, discrepancy controls, GPU latency benchmarks, and Task 6 tracer."""

from __future__ import annotations

import copy
import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .data.pbr import MaterialSet
from .models.fntc import (
    FNTCModel,
    make_texel_center_uvs,
    sample_bilinear_repeat,
    sample_bilinear_repeat_trace,
)
from .pbr_metrics import compute_map_loss_weights, evaluate_pbr_reconstruction
from .train import lr_at, seed_everything


@dataclass
class FNTCTrainSpec:
    steps: int = 4000
    samples_per_step: int = 16384
    lr_grid0: float = 0.004
    lr_grid1: float = 0.008
    lr_decoder: float = 0.005
    lr_schedule: str = "cosine"
    lr_min_ratio: float = 0.05
    subpixel_enable: bool = True
    subpixel_ratio: float = 0.5
    subpixel_jitter: float = 0.5
    subpixel_mode: Literal["latent_direct", "output_bilinear"] = "latent_direct"
    loss_scheme: Literal["uniform_channel", "equal_map", "fntc_source"] = "uniform_channel"
    eval_every: int = 500
    log_every: int = 100
    device: str = "cuda"


@dataclass
class FNTCTrainOutcome:
    history: Dict[str, List[float]] = field(default_factory=dict)
    seconds: float = 0.0
    ms_per_step: float = 0.0
    diverged: bool = False
    diverged_step: int = -1
    checkpoints: Dict[int, Dict[str, np.ndarray]] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def compute_fntc_loss_weights(mat: MaterialSet, scheme: str = "uniform_channel") -> torch.Tensor:
    """Return `[C]` per-channel loss weights matching EXP-003 or upstream `dataset.py`."""
    if scheme in ("uniform_channel", "equal_map"):
        return compute_map_loss_weights(mat, scheme=scheme)
    if scheme == "fntc_source":
        # Matches third_party/NeuralTextureTraining/dataset.py:182-188
        map_w = {
            "albedo": 1.0,
            "normal": 0.8,
            "roughness": 0.3,
            "ao": 0.3,
            "metallic": 0.3,
            "metalness": 0.3,
            "specular": 0.3,
            "height": 0.3,
        }
        w = torch.ones(mat.num_channels, dtype=torch.float32)
        for m in mat.maps:
            w[m.start_ch : m.end_ch] = float(map_w.get(m.name, 0.3))
        return w
    raise ValueError(f"Unknown FNTC loss_scheme {scheme!r}")


def _sample_output_bilinear_material(
    model: FNTCModel,
    uv: torch.Tensor,
) -> torch.Tensor:
    """Upstream `dataset.py:sample_material`: decode 4 integer raster centers then interpolate outputs."""
    h, w = model.height, model.width
    u = torch.remainder(uv[:, 0], 1.0)
    v = torch.remainder(uv[:, 1], 1.0)
    pos_x = u * float(w) - 0.5
    pos_y = v * float(h) - 0.5
    ix0 = torch.floor(pos_x).long()
    iy0 = torch.floor(pos_y).long()
    fx = (pos_x - ix0.to(pos_x.dtype)).unsqueeze(-1)
    fy = (pos_y - iy0.to(pos_y.dtype)).unsqueeze(-1)

    x0 = torch.remainder(ix0, w)
    x1 = torch.remainder(ix0 + 1, w)
    y0 = torch.remainder(iy0, h)
    y1 = torch.remainder(iy0 + 1, h)

    uv00 = torch.stack([(x0.float() + 0.5) / w, (y0.float() + 0.5) / h], dim=-1)
    uv10 = torch.stack([(x1.float() + 0.5) / w, (y0.float() + 0.5) / h], dim=-1)
    uv01 = torch.stack([(x0.float() + 0.5) / w, (y1.float() + 0.5) / h], dim=-1)
    uv11 = torch.stack([(x1.float() + 0.5) / w, (y1.float() + 0.5) / h], dim=-1)

    all_uv = torch.cat([uv00, uv10, uv01, uv11], dim=0)
    all_out = model(all_uv)
    n = uv.shape[0]
    p00, p10, p01, p11 = all_out[0:n], all_out[n : 2 * n], all_out[2 * n : 3 * n], all_out[3 * n : 4 * n]
    return (
        p00 * (1.0 - fx) * (1.0 - fy)
        + p10 * fx * (1.0 - fy)
        + p01 * (1.0 - fx) * fy
        + p11 * fx * fy
    )


def train_fntc_model(
    model: FNTCModel,
    mat: MaterialSet,
    spec: FNTCTrainSpec,
    *,
    seed: int = 0,
    checkpoint_steps: Sequence[int] = (),
) -> FNTCTrainOutcome:
    """Train one FNTC model with QAT, wrap boundary constraints, and optional subpixel sampling."""
    seed_everything(seed)
    device = torch.device(spec.device if torch.cuda.is_available() or spec.device == "cpu" else "cpu")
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

    gen = torch.Generator(device=device).manual_seed(int(seed) + 1337)
    ckpt_set = set(int(s) for s in checkpoint_steps)
    history: Dict[str, List[float]] = {
        "step": [],
        "lr_decoder": [],
        "train_loss": [],
        "eval_step": [],
        "eval_channel_psnr": [],
        "eval_normal_ang_mean": [],
    }
    outcome = FNTCTrainOutcome(history=history)

    def _save_ckpt(step_id: int) -> None:
        outcome.checkpoints[int(step_id)] = {
            k: v.detach().cpu().to(torch.float32).numpy().copy()
            for k, v in model.state_dict().items()
        }

    def _run_eval(step_id: int) -> None:
        model.eval()
        recon = model.render_full_image()
        ev = evaluate_pbr_reconstruction(mat, recon, compute_ssim=False)
        history["eval_step"].append(int(step_id))
        history["eval_channel_psnr"].append(float(ev["overall"]["channel_weighted_psnr"]))
        n_ang = float(ev["per_map"].get("normal", {}).get("ang_mean_deg", float("nan")))
        history["eval_normal_ang_mean"].append(n_ang)
        model.train()

    if 0 in ckpt_set:
        _save_ckpt(0)

    n_pix = h * w
    bs = int(spec.samples_per_step)
    full_batch = bs >= n_pix and not spec.subpixel_enable
    n_sub = int(round(bs * float(spec.subpixel_ratio))) if spec.subpixel_enable else 0
    n_ctr = max(0, bs - n_sub)

    warnings.filterwarnings(
        "ignore",
        message="grid_sampler_2d_backward_cuda does not have a deterministic implementation",
    )
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    losses: List[float] = []
    for step_idx in range(1, int(spec.steps) + 1):
        model.current_iter = step_idx - 1
        # Cosine LR schedule per param group
        if spec.lr_schedule == "cosine":
            t_prog = float(step_idx - 1) / float(max(1, int(spec.steps) - 1))
            lr_mult = float(spec.lr_min_ratio) + (1.0 - float(spec.lr_min_ratio)) * 0.5 * (
                1.0 + math.cos(math.pi * t_prog)
            )
        elif spec.lr_schedule == "none":
            lr_mult = 1.0
        else:
            raise ValueError(f"Unknown lr_schedule {spec.lr_schedule!r}")
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * lr_mult

        opt.zero_grad(set_to_none=True)

        if full_batch:
            pred = model(uv_centers)
            diff = pred - gt_flat
            loss = (loss_w_norm.view(1, -1) * (diff ** 2)).mean()
        else:
            uv_parts: List[torch.Tensor] = []
            y_parts: List[torch.Tensor] = []

            if n_ctr > 0:
                idx_c = torch.randint(0, n_pix, (n_ctr,), generator=gen, device=device)
                uv_c = uv_centers.index_select(0, idx_c)
                y_c = gt_flat.index_select(0, idx_c)
                uv_parts.append(uv_c)
                y_parts.append(y_c)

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
            else:
                uv_s = None
                y_s = None

            if spec.subpixel_mode == "output_bilinear" and uv_s is not None:
                pred_c = model(uv_parts[0]) if uv_parts else None
                pred_s = _sample_output_bilinear_material(model, uv_s)
                pred = torch.cat([pred_c, pred_s], dim=0) if pred_c is not None else pred_s
                target = torch.cat([y_parts[0], y_s], dim=0) if y_parts else y_s
            else:
                if uv_s is not None and y_s is not None:
                    uv_parts.append(uv_s)
                    y_parts.append(y_s)
                uv_batch = torch.cat(uv_parts, dim=0) if len(uv_parts) > 1 else uv_parts[0]
                target = torch.cat(y_parts, dim=0) if len(y_parts) > 1 else y_parts[0]
                pred = model(uv_batch)

            diff = pred - target
            loss = (loss_w_norm.view(1, -1) * (diff ** 2)).mean()

        if not torch.isfinite(loss):
            outcome.diverged = True
            outcome.diverged_step = step_idx
            break

        loss.backward()
        opt.step()
        model.post_step_clamp(step_idx)

        loss_val = float(loss.item())
        losses.append(loss_val)
        if step_idx % int(spec.log_every) == 0 or step_idx == int(spec.steps):
            history["step"].append(int(step_idx))
            history["lr_decoder"].append(float(opt.param_groups[2]["lr"]))
            history["train_loss"].append(loss_val)

        if step_idx in ckpt_set:
            _save_ckpt(step_idx)

        if step_idx % int(spec.eval_every) == 0 or step_idx == int(spec.steps):
            _run_eval(step_idx)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    outcome.seconds = float(elapsed)
    outcome.ms_per_step = 1000.0 * elapsed / float(max(1, len(losses)))

    tail_n = max(1, min(100, len(losses) // 10))
    tail_loss = float(np.mean(losses[-tail_n:])) if losses else float("nan")
    prev_loss = float(np.mean(losses[-2 * tail_n : -tail_n])) if len(losses) >= 2 * tail_n else tail_loss
    rel_imp = (prev_loss - tail_loss) / max(prev_loss, 1e-12) if prev_loss == prev_loss else float("nan")

    outcome.diagnostics = {
        "final_train_loss": float(losses[-1]) if losses else float("nan"),
        "tail_loss": tail_loss,
        "rel_improve_tail": float(rel_imp),
        "best_eval_psnr": max(history["eval_channel_psnr"]) if history["eval_channel_psnr"] else float("nan"),
        "steps_run": len(losses),
        "samples_per_step": int(spec.samples_per_step),
        "loss_scheme": str(spec.loss_scheme),
        "subpixel_enable": bool(spec.subpixel_enable),
        "subpixel_mode": str(spec.subpixel_mode),
    }
    return outcome


@torch.no_grad()
def benchmark_fntc_inference_ms(
    model: FNTCModel,
    eval_size: int = 1024,
    *,
    warmup: int = 8,
    iters: int = 40,
    device: str = "cuda",
) -> Dict[str, float]:
    """Measure real CUDA wall-clock latency for full-frame FNTC grid sampling + decoding."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    m_copy = copy.deepcopy(model).to(dev)
    m_copy.eval()
    uv = make_texel_center_uvs(eval_size, eval_size, device=dev)

    # Full forward (grid sampling + decoder) and decoder-only latency
    z_pre = m_copy.sample_latent(uv)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    for _ in range(warmup):
        _ = m_copy(uv)
        _ = m_copy.decode_latent(z_pre)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = m_copy(uv)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    full_ms = 1000.0 * (time.perf_counter() - t0) / float(iters)

    t1 = time.perf_counter()
    for _ in range(iters):
        _ = m_copy.decode_latent(z_pre)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dec_ms = 1000.0 * (time.perf_counter() - t1) / float(iters)

    return {
        "eval_size": int(eval_size),
        "full_forward_ms": float(full_ms),
        "decoder_only_ms": float(dec_ms),
        "sampling_plus_overhead_ms": float(max(0.0, full_ms - dec_ms)),
        "mpixels_per_sec": float((eval_size * eval_size) / 1e6 / max(full_ms / 1000.0, 1e-9)),
    }


def trace_fntc_sample(
    model: FNTCModel,
    mat: MaterialSet,
    u: float,
    v: float,
    *,
    lr_grid0: float = 0.004,
    lr_grid1: float = 0.008,
    lr_decoder: float = 0.005,
) -> Dict[str, Any]:
    """Produce complete numerical forward + backward trace for a single UV (Task 6)."""
    m = copy.deepcopy(model).cpu().float()
    m.train()
    # Disable random noise inside deterministic trace snapshot
    m.qat_enable = False

    g0_np = m.grids[0].detach().numpy().copy()
    g1_np = m.grids[1].detach().numpy().copy()
    tr0 = sample_bilinear_repeat_trace(g0_np, u, v)
    tr1 = sample_bilinear_repeat_trace(g1_np, u, v)

    uv_t = torch.tensor([[float(u), float(v)]], dtype=torch.float32)
    gt_tex = torch.from_numpy(mat.tensor.astype(np.float32))
    gt_val = sample_bilinear_repeat(gt_tex, uv_t).squeeze(0)

    z0 = sample_bilinear_repeat(m.grids[0], uv_t)
    z1 = sample_bilinear_repeat(m.grids[1], uv_t)
    z = torch.cat([z0, z1], dim=-1)
    z.retain_grad()

    h = m.decoder.forward_linear(z)
    h.retain_grad()
    from .models.fntc import apply_fntc_activation

    y_raw = apply_fntc_activation(h, m.activation) if m.activation != "exp003_mlp" else h
    y_raw.retain_grad()
    y_clamped = y_raw.clamp(0.0, 1.0)
    y_ste = y_clamped.detach() + (y_raw - y_raw.detach())
    loss = torch.mean((y_ste.squeeze(0) - gt_val) ** 2)
    loss.backward()

    W = (
        m.decoder.linear.weight.detach().numpy().tolist()
        if m.decoder.linear is not None
        else []
    )
    b = (
        m.decoder.linear.bias.detach().numpy().tolist()
        if (m.decoder.linear is not None and m.decoder.linear.bias is not None)
        else []
    )

    return {
        "u": float(u),
        "v": float(v),
        "preset": m.preset,
        "activation": m.activation,
        "target": gt_val.detach().numpy().tolist(),
        "grid0_trace": tr0,
        "grid1_trace": tr1,
        "latent_8d": z.detach().squeeze(0).numpy().tolist(),
        "decoder_weight": W,
        "decoder_bias": b,
        "pre_activation_h": h.detach().squeeze(0).numpy().tolist(),
        "post_activation_raw": y_raw.detach().squeeze(0).numpy().tolist(),
        "pred_clamped": y_clamped.detach().squeeze(0).numpy().tolist(),
        "mse_loss": float(loss.item()),
        "grads": {
            "dL_dy_raw": y_raw.grad.detach().squeeze(0).numpy().tolist(),
            "dL_dh": h.grad.detach().squeeze(0).numpy().tolist(),
            "dL_dz": z.grad.detach().squeeze(0).numpy().tolist(),
            "grid0_corners": {
                "g00": m.grids[0].grad[tr0["corners"]["y0"], tr0["corners"]["x0"]].detach().numpy().tolist(),
                "g10": m.grids[0].grad[tr0["corners"]["y0"], tr0["corners"]["x1"]].detach().numpy().tolist(),
                "g01": m.grids[0].grad[tr0["corners"]["y1"], tr0["corners"]["x0"]].detach().numpy().tolist(),
                "g11": m.grids[0].grad[tr0["corners"]["y1"], tr0["corners"]["x1"]].detach().numpy().tolist(),
            },
            "grid1_corners": {
                "g00": m.grids[1].grad[tr1["corners"]["y0"], tr1["corners"]["x0"]].detach().numpy().tolist(),
                "g10": m.grids[1].grad[tr1["corners"]["y0"], tr1["corners"]["x1"]].detach().numpy().tolist(),
                "g01": m.grids[1].grad[tr1["corners"]["y1"], tr1["corners"]["x0"]].detach().numpy().tolist(),
                "g11": m.grids[1].grad[tr1["corners"]["y1"], tr1["corners"]["x1"]].detach().numpy().tolist(),
            },
        },
        "optimizer_lrs": {"grid0": lr_grid0, "grid1": lr_grid1, "decoder": lr_decoder},
    }
