"""Training loop, per-map gradient competition diagnostics, and EXP-003-C single-step tracer."""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .config import TrainSpec
from .data.pbr import MaterialSet
from .pbr_metrics import compute_map_loss_weights
from .train import build_optimizer, lr_at, seed_everything


@dataclass
class PBRTrainOutcome:
    history: Dict[str, List[float]] = field(default_factory=dict)
    seconds: float = 0.0
    ms_per_step: float = 0.0
    diverged: bool = False
    diverged_step: int = -1
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    grad_diagnostics: Dict[str, Any] = field(default_factory=dict)
    checkpoints: Dict[int, Dict[str, np.ndarray]] = field(default_factory=dict)


def _measure_per_map_gradients(
    model: nn.Module,
    mat: MaterialSet,
    coords: torch.Tensor,
    values: torch.Tensor,
    loss_weights: torch.Tensor,
) -> Dict[str, Any]:
    """Compute gradient norm and pairwise gradient cosine similarity across maps on shared parameters."""
    model.eval()
    pred = model(coords)
    n_pix, n_ch = pred.shape

    # Collect parameter tensors split by grid vs head
    grid_params = [p for n, p in model.named_parameters() if p.requires_grad and "grid" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "grid" not in n]
    all_params = grid_params + head_params

    map_names: List[str] = []
    map_grid_vecs: List[torch.Tensor] = []
    map_head_vecs: List[torch.Tensor] = []
    per_map_norms: Dict[str, Dict[str, float]] = {}

    for m in mat.maps:
        w_m = loss_weights[m.start_ch : m.end_ch].view(1, -1)
        diff = pred[:, m.start_ch : m.end_ch] - values[:, m.start_ch : m.end_ch]
        loss_m = (w_m * (diff ** 2)).sum() / float(n_pix * n_ch)
        grads = torch.autograd.grad(
            loss_m, all_params, retain_graph=True, allow_unused=True
        )
        g_grid = [
            (g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1))
            for g, p in zip(grads[: len(grid_params)], grid_params)
        ]
        g_head = [
            (g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1))
            for g, p in zip(grads[len(grid_params) :], head_params)
        ]
        vec_grid = torch.cat(g_grid) if g_grid else torch.zeros(1, device=pred.device)
        vec_head = torch.cat(g_head) if g_head else torch.zeros(1, device=pred.device)
        vec_all = torch.cat([vec_grid, vec_head])

        map_names.append(m.name)
        map_grid_vecs.append(vec_grid.detach())
        map_head_vecs.append(vec_head.detach())
        per_map_norms[m.name] = {
            "loss_contrib": float(loss_m.item()),
            "grad_norm_total": float(torch.linalg.norm(vec_all).item()),
            "grad_norm_grid": float(torch.linalg.norm(vec_grid).item()),
            "grad_norm_head": float(torch.linalg.norm(vec_head).item()),
        }

    def _cos_mat(vecs: List[torch.Tensor]) -> List[List[float]]:
        m_cnt = len(vecs)
        out = [[0.0] * m_cnt for _ in range(m_cnt)]
        norms = [float(torch.linalg.norm(v).item()) for v in vecs]
        for i in range(m_cnt):
            for j in range(m_cnt):
                if norms[i] > 1e-12 and norms[j] > 1e-12:
                    c = float(torch.dot(vecs[i], vecs[j]).item() / (norms[i] * norms[j]))
                    out[i][j] = max(-1.0, min(1.0, c))
                elif i == j:
                    out[i][j] = 1.0
        return out

    grid_cos = _cos_mat(map_grid_vecs)
    head_cos = _cos_mat(map_head_vecs)

    # Summary: off-diagonal mean cosine similarity (negative => gradient conflict!)
    def _offdiag_stats(mat2: List[List[float]]) -> Tuple[float, float]:
        vals = [mat2[i][j] for i in range(len(mat2)) for j in range(i + 1, len(mat2))]
        if not vals:
            return 0.0, 0.0
        return float(np.mean(vals)), float(np.min(vals))

    g_mean, g_min = _offdiag_stats(grid_cos)
    h_mean, h_min = _offdiag_stats(head_cos)
    model.train()
    return {
        "map_names": map_names,
        "per_map": per_map_norms,
        "grid_grad_cosine_matrix": grid_cos,
        "head_grad_cosine_matrix": head_cos,
        "grid_grad_cos_mean": g_mean,
        "grid_grad_cos_min": g_min,
        "head_grad_cos_mean": h_mean,
        "head_grad_cos_min": h_min,
    }


def train_pbr_model(
    model: nn.Module,
    mat: MaterialSet,
    coords: torch.Tensor,
    values: torch.Tensor,
    spec: TrainSpec,
    seed: int,
    *,
    loss_scheme: str = "uniform_channel",
    checkpoint_steps: Sequence[int] = (),
    measure_grads: bool = True,
) -> PBRTrainOutcome:
    """Train a multi-channel PBR model with per-map loss & gradient diagnostics."""
    device = torch.device(spec.device)
    model = model.to(device)
    coords = coords.to(device)
    values = values.to(device)
    loss_w = compute_map_loss_weights(mat, scheme=loss_scheme).to(device)
    n, c = values.shape
    opt = build_optimizer(model, spec)
    gen = torch.Generator().manual_seed(int(seed))
    ckpt_set = set(int(s) for s in checkpoint_steps)

    history: Dict[str, List[float]] = {
        "step": [],
        "lr": [],
        "train_loss": [],
        "eval_step": [],
        "eval_mse": [],
        "eval_channel_psnr": [],
    }
    for m in mat.maps:
        history[f"loss_{m.name}"] = []

    outcome = PBRTrainOutcome(history=history)

    def _save_ckpt(step_id: int) -> None:
        outcome.checkpoints[step_id] = {
            k: v.detach().cpu().to(torch.float32).numpy().copy()
            for k, v in model.state_dict().items()
        }

    def _full_eval(step_id: int) -> None:
        model.eval()
        with torch.no_grad():
            pred = model(coords).clamp(0.0, 1.0)
            mse_val = float(torch.mean((pred - values) ** 2).item())
            psnr_val = float("inf") if mse_val <= 0 else 10.0 * math.log10(1.0 / mse_val)
            history["eval_step"].append(step_id)
            history["eval_mse"].append(mse_val)
            history["eval_channel_psnr"].append(psnr_val)
        model.train()

    if 0 in ckpt_set:
        _save_ckpt(0)

    # Warm-up excluded from wall timer
    warnings.filterwarnings("ignore", message="grid_sampler_2d_backward_cuda does not have a deterministic implementation")
    model.train()
    pred = model(coords)
    warm = (loss_w.view(1, -1) * (pred - values) ** 2).mean()
    opt.zero_grad(set_to_none=True)
    warm.backward()
    opt.zero_grad(set_to_none=True)
    # Re-seed/reset? Wait: warm-up stepped nothing, only gradients were zeroed! Wait:
    # Make sure warm-up didn't mutate anything: yes, opt.step() was NOT called!

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for step in range(spec.steps):
        lr = lr_at(step, spec)
        for group in opt.param_groups:
            group["lr"] = lr * group.get("lr_mult", 1.0)
        if spec.samples_per_step and spec.samples_per_step < n:
            idx = torch.randint(0, n, (int(spec.samples_per_step),), generator=gen, device="cpu").to(device)
            xb, yb = coords[idx], values[idx]
        else:
            xb, yb = coords, values

        pred = model(xb)
        sq = (pred - yb) ** 2
        w_sq = loss_w.view(1, -1) * sq
        loss = w_sq.mean()
        if not torch.isfinite(loss):
            outcome.diverged = True
            outcome.diverged_step = step
            break

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if spec.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
        opt.step()

        if step % spec.log_every == 0 or step == spec.steps - 1:
            history["step"].append(step)
            history["lr"].append(lr)
            history["train_loss"].append(float(loss.item()))
            with torch.no_grad():
                for m in mat.maps:
                    m_loss = float(sq[:, m.start_ch : m.end_ch].mean().item())
                    history[f"loss_{m.name}"].append(m_loss)
        if step % spec.eval_every == 0 or step == spec.steps - 1:
            _full_eval(step)
        if (step + 1) in ckpt_set:
            _save_ckpt(step + 1)

    if device.type == "cuda":
        torch.cuda.synchronize()
    outcome.seconds = time.perf_counter() - t0
    outcome.ms_per_step = 1000.0 * outcome.seconds / max(1, spec.steps)

    if measure_grads and not outcome.diverged:
        # Subsample up to 16384 pixels if image is large so autograd diagnostic is fast and deterministic
        if n > 16384:
            step_stride = max(1, n // 16384)
            outcome.grad_diagnostics = _measure_per_map_gradients(
                model, mat, coords[::step_stride], values[::step_stride], loss_w
            )
        else:
            outcome.grad_diagnostics = _measure_per_map_gradients(model, mat, coords, values, loss_w)

    losses = history["train_loss"]
    if len(losses) >= 4:
        k = max(2, len(losses) // 10)
        tail = float(np.mean(losses[-k:]))
        prev = float(np.mean(losses[-2 * k : -k]))
        rel = (prev - tail) / max(prev, 1e-12)
    else:
        tail, prev, rel = float(losses[-1]) if losses else float("nan"), float("nan"), float("nan")
    best_idx = int(np.argmax(history["eval_channel_psnr"])) if history["eval_channel_psnr"] else 0
    outcome.diagnostics = {
        "final_train_loss": float(losses[-1]) if losses else float("nan"),
        "tail_loss": tail,
        "prev_window_loss": prev,
        "rel_improve_tail": rel,
        "converged": bool(rel < 0.05) if rel == rel else False,
        "best_eval_psnr": float(history["eval_channel_psnr"][best_idx]) if history["eval_channel_psnr"] else float("nan"),
        "best_eval_step": int(history["eval_step"][best_idx]) if history["eval_step"] else -1,
        "steps_run": spec.steps if not outcome.diverged else outcome.diverged_step,
        "samples_per_step": int(spec.samples_per_step or n),
        "total_samples": int(spec.steps * (spec.samples_per_step or n)),
        "loss_scheme": loss_scheme,
    }
    return outcome


# --------------------------------------------------------------------------------------
# EXP-003-C: Exact Single-Sample Forward/Backward/Optimizer Trace (11-step pedagogical audit)
# --------------------------------------------------------------------------------------

def trace_single_iteration_model_d(
    model: nn.Module,
    mat: MaterialSet,
    pixel_y: int,
    pixel_x: int,
    *,
    lr: float = 1e-2,
    grid_lr_mult: float = 10.0,
) -> Dict[str, Any]:
    """Perform & record all 11 steps of one exact forward-backward-Adam step on PBRModelD at one pixel."""
    import copy

    m_copy = copy.deepcopy(model).cpu().float()
    m_copy.train()
    h, w, c = mat.tensor.shape
    u = (pixel_x + 0.5) / w
    v = (pixel_y + 0.5) / h
    xy = torch.tensor([[2.0 * u - 1.0, 2.0 * v - 1.0]], dtype=torch.float32)
    target_np = mat.tensor[pixel_y, pixel_x].astype(np.float64)
    target = torch.tensor(target_np, dtype=torch.float32).unsqueeze(0)

    # Step 2-4: Explicit UV -> Grid coordinate math, 4 corners, bilinear weights
    grid_levels_info = []
    latent_parts = []
    for lv, gparam in enumerate(m_copy.grid.grids):
        res = int(gparam.shape[0])
        g_raw = (xy + 1.0) * 0.5 * (res - 1)
        g_clamped = g_raw.clamp(0.0, res - 1.0)
        i0 = torch.floor(g_clamped).long().clamp(max=res - 2)
        f = g_clamped - i0.to(torch.float32)
        i0x, i0y = int(i0[0, 0].item()), int(i0[0, 1].item())
        i1x, i1y = i0x + 1, i0y + 1
        fx, fy = float(f[0, 0].item()), float(f[0, 1].item())
        w00 = (1.0 - fx) * (1.0 - fy)
        w10 = fx * (1.0 - fy)
        w01 = (1.0 - fx) * fy
        w11 = fx * fy

        v00 = gparam[i0y, i0x].detach().numpy().copy()
        v10 = gparam[i0y, i1x].detach().numpy().copy()
        v01 = gparam[i1y, i0x].detach().numpy().copy()
        v11 = gparam[i1y, i1x].detach().numpy().copy()
        z_lv = w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11
        latent_parts.append(z_lv)

        grid_levels_info.append(
            {
                "level": lv,
                "resolution": res,
                "channels": int(gparam.shape[2]),
                "grid_coord_cont": [float(g_clamped[0, 0].item()), float(g_clamped[0, 1].item())],
                "corners": {"i0x": i0x, "i0y": i0y, "i1x": i1x, "i1y": i1y},
                "frac": {"fx": fx, "fy": fy},
                "bilinear_weights": {"w00": w00, "w10": w10, "w01": w01, "w11": w11},
                "corner_features_before": {
                    "v00": v00.tolist(),
                    "v10": v10.tolist(),
                    "v01": v01.tolist(),
                    "v11": v11.tolist(),
                },
                "interpolated_level_latent": z_lv.tolist(),
            }
        )

    # Step 5-6: Differentiable forward pass tracking every MLP layer input/output
    z_tensor = m_copy.grid(xy)
    z_tensor.retain_grad()
    layer_records = []
    cur = z_tensor
    cur.retain_grad()
    layer_inputs = []
    layer_outputs = []
    for li, mod in enumerate(m_copy.head.net):
        inp = cur
        out = mod(inp)
        out.retain_grad()
        layer_inputs.append(inp)
        layer_outputs.append(out)
        kind = "Linear" if isinstance(mod, nn.Linear) else "ReLU"
        rec: Dict[str, Any] = {
            "layer_index": li,
            "type": kind,
            "in_dim": int(inp.shape[-1]),
            "out_dim": int(out.shape[-1]),
            "input": inp.detach().squeeze(0).numpy().tolist(),
            "output": out.detach().squeeze(0).numpy().tolist(),
        }
        if isinstance(mod, nn.Linear):
            rec["weight_shape"] = list(mod.weight.shape)
            rec["bias_shape"] = list(mod.bias.shape)
            rec["weight_before_norm"] = float(torch.linalg.norm(mod.weight).item())
            rec["bias_before"] = mod.bias.detach().numpy().tolist()
            rec["weight_before_sample_rows"] = mod.weight.detach()[: min(4, mod.weight.shape[0]), : min(8, mod.weight.shape[1])].numpy().tolist()
        else:
            rec["active_mask"] = (out.detach().squeeze(0) > 0).numpy().astype(int).tolist()
        layer_records.append(rec)
        cur = out

    pred_before = cur
    diff = pred_before - target
    per_ch_sq = (diff ** 2).squeeze(0)
    per_ch_loss = (per_ch_sq / float(c)).detach().numpy().tolist()
    total_loss_before = float(per_ch_sq.mean().item())

    # Step 8-9: Decompose per-map gradient onto latent vector z (showing channel interaction!)
    per_map_latent_grads: Dict[str, List[float]] = {}
    for m in mat.maps:
        loss_m = (per_ch_sq[m.start_ch : m.end_ch].sum() / float(c))
        gz = torch.autograd.grad(loss_m, z_tensor, retain_graph=True)[0]
        per_map_latent_grads[m.name] = gz.detach().squeeze(0).numpy().tolist()

    # Clear retain_grad hooks' accumulations triggered by autograd.grad above before full backward
    z_tensor.grad = None
    for out_t in layer_outputs:
        out_t.grad = None

    # Step 9-10: Full backward pass
    opt = torch.optim.Adam(
        [
            {"params": list(m_copy.grid.parameters()), "lr": lr * grid_lr_mult},
            {"params": list(m_copy.head.parameters()), "lr": lr},
        ]
    )
    opt.zero_grad()
    loss_total = per_ch_sq.mean()
    loss_total.backward()

    # Record MLP layer gradients & output gradient
    grad_pred = (2.0 / float(c)) * diff.detach().squeeze(0).numpy()
    for li, mod in enumerate(m_copy.head.net):
        layer_records[li]["grad_output"] = layer_outputs[li].grad.detach().squeeze(0).numpy().tolist()
        if isinstance(mod, nn.Linear):
            layer_records[li]["grad_weight_norm"] = float(torch.linalg.norm(mod.weight.grad).item())
            layer_records[li]["grad_bias"] = mod.bias.grad.detach().numpy().tolist()

    grad_z = z_tensor.grad.detach().squeeze(0).numpy().tolist()

    # Record feature grid corner gradients
    for lv, gparam in enumerate(m_copy.grid.grids):
        cinfo = grid_levels_info[lv]["corners"]
        ggrad = gparam.grad.detach().numpy()
        grid_levels_info[lv]["corner_gradients"] = {
            "g00": ggrad[cinfo["i0y"], cinfo["i0x"]].tolist(),
            "g10": ggrad[cinfo["i0y"], cinfo["i1x"]].tolist(),
            "g01": ggrad[cinfo["i1y"], cinfo["i0x"]].tolist(),
            "g11": ggrad[cinfo["i1y"], cinfo["i1x"]].tolist(),
        }

    # Step 11: One optimizer update & post-update deltas
    w_before_full = [mod.weight.detach().clone() if isinstance(mod, nn.Linear) else None for mod in m_copy.head.net]
    b_before_full = [mod.bias.detach().clone() if isinstance(mod, nn.Linear) else None for mod in m_copy.head.net]
    opt.step()

    for lv, gparam in enumerate(m_copy.grid.grids):
        cinfo = grid_levels_info[lv]["corners"]
        g_after = gparam.detach().numpy()
        bef = grid_levels_info[lv]["corner_features_before"]
        aft = {
            "v00": g_after[cinfo["i0y"], cinfo["i0x"]].tolist(),
            "v10": g_after[cinfo["i0y"], cinfo["i1x"]].tolist(),
            "v01": g_after[cinfo["i1y"], cinfo["i0x"]].tolist(),
            "v11": g_after[cinfo["i1y"], cinfo["i1x"]].tolist(),
        }
        grid_levels_info[lv]["corner_features_after"] = aft
        grid_levels_info[lv]["corner_deltas"] = {
            k: (np.array(aft[k]) - np.array(bef[k])).tolist() for k in ("v00", "v10", "v01", "v11")
        }

    for li, mod in enumerate(m_copy.head.net):
        if isinstance(mod, nn.Linear):
            dw = (mod.weight.detach() - w_before_full[li]).numpy()
            db = (mod.bias.detach() - b_before_full[li]).numpy()
            layer_records[li]["weight_delta_l2"] = float(np.linalg.norm(dw))
            layer_records[li]["bias_after"] = mod.bias.detach().numpy().tolist()
            layer_records[li]["bias_delta"] = db.tolist()

    with torch.no_grad():
        pred_after = m_copy(xy).squeeze(0).numpy()
        loss_after = float(np.mean((pred_after - target_np) ** 2))

    return {
        "material": mat.name,
        "resolution": [h, w],
        "channels": c,
        "channel_names": mat.channel_names,
        "maps": [{"name": m.name, "start_ch": m.start_ch, "num_ch": m.num_ch} for m in mat.maps],
        "sample_pixel": {"px": int(pixel_x), "py": int(pixel_y), "u": u, "v": v, "x": float(xy[0, 0]), "y": float(xy[0, 1])},
        "step_1_target_channels": target_np.tolist(),
        "step_2_to_4_grid_levels": grid_levels_info,
        "step_5_interpolated_latent": np.concatenate(latent_parts).tolist(),
        "step_6_mlp_layers": layer_records,
        "step_7_pred_before": pred_before.detach().squeeze(0).numpy().tolist(),
        "step_8_per_channel_loss_contrib": per_ch_loss,
        "step_8_total_loss_before": total_loss_before,
        "step_9_grad_pred": grad_pred.tolist(),
        "step_9_grad_latent_total": grad_z,
        "step_9_grad_latent_by_map": per_map_latent_grads,
        "step_11_pred_after": pred_after.tolist(),
        "step_11_total_loss_after": loss_after,
        "step_11_loss_delta": loss_after - total_loss_before,
        "optimizer": {"name": "Adam", "lr_head": lr, "lr_grid": lr * grid_lr_mult},
    }
