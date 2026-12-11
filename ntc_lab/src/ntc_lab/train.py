"""Reproducible training loop for coordinate -> value fitting (one image, one model)."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TrainSpec


def seed_everything(seed: int) -> None:
    """Seed python / numpy / torch and switch CUDA kernels to deterministic mode."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_optimizer(model: nn.Module, spec: TrainSpec) -> torch.optim.Optimizer:
    if hasattr(model, "param_groups_spec"):
        groups = model.param_groups_spec()
    else:
        groups = [(list(model.parameters()), 1.0)]
    param_groups = [
        {"params": params, "lr": spec.lr * mult, "lr_mult": mult} for params, mult in groups
    ]
    if spec.optimizer == "adam":
        return torch.optim.Adam(param_groups, lr=spec.lr)
    if spec.optimizer == "adamw":
        return torch.optim.AdamW(param_groups, lr=spec.lr)
    if spec.optimizer == "sgd":
        return torch.optim.SGD(param_groups, lr=spec.lr, momentum=0.9)
    raise ValueError(f"unknown optimizer {spec.optimizer!r}")


def lr_at(step: int, spec: TrainSpec) -> float:
    if spec.lr_schedule == "none":
        return spec.lr
    if spec.lr_schedule == "cosine":
        t = step / max(1, spec.steps - 1)
        return spec.lr * (
            spec.lr_min_ratio + (1.0 - spec.lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))
        )
    raise ValueError(f"unknown lr_schedule {spec.lr_schedule!r}")


@dataclass
class TrainOutcome:
    history: Dict[str, List[float]] = field(default_factory=dict)
    seconds: float = 0.0
    ms_per_step: float = 0.0
    diverged: bool = False
    diverged_step: int = -1
    diagnostics: Dict[str, float] = field(default_factory=dict)


def _clamped_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    err = F.mse_loss(pred.clamp(0.0, 1.0), target).item()
    return float("inf") if err <= 0 else 10.0 * math.log10(1.0 / err)


def train_model(
    model: nn.Module,
    coords: torch.Tensor,
    values: torch.Tensor,
    spec: TrainSpec,
    seed: int,
    on_eval: Optional[Callable[[int, torch.Tensor], None]] = None,
) -> TrainOutcome:
    """Fit one image. `on_eval(step, pred)` is called after every full evaluation.

    The callback exists so that EXP-002 can record per-band error energy *during*
    training without duplicating the training loop; the default (`None`) keeps the
    EXP-001 behaviour bit-for-bit identical.
    """
    device = torch.device(spec.device)
    model = model.to(device)
    coords = coords.to(device)
    values = values.to(device)
    n = coords.shape[0]
    opt = build_optimizer(model, spec)
    gen = torch.Generator().manual_seed(int(seed))
    history: Dict[str, List[float]] = {
        "step": [],
        "lr": [],
        "train_loss": [],
        "eval_step": [],
        "eval_mse": [],
        "eval_psnr": [],
    }
    outcome = TrainOutcome(history=history)

    def full_eval(step: int) -> None:
        model.eval()
        with torch.no_grad():
            pred = model(coords)
            history["eval_step"].append(step)
            history["eval_mse"].append(float(F.mse_loss(pred, values).item()))
            history["eval_psnr"].append(_clamped_psnr(pred, values))
            if on_eval is not None:
                on_eval(step, pred)
        model.train()

    # Warm-up (excluded from the timer): loads CUDA kernels and allocates buffers.
    model.train()
    pred = model(coords)
    warm = F.mse_loss(pred, values)
    opt.zero_grad(set_to_none=True)
    warm.backward()
    opt.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(spec.steps):
        lr = lr_at(step, spec)
        for group in opt.param_groups:
            group["lr"] = lr * group.get("lr_mult", 1.0)
        if spec.samples_per_step:
            idx = torch.randint(0, n, (int(spec.samples_per_step),), generator=gen).to(device)
            xb, yb = coords[idx], values[idx]
        else:
            xb, yb = coords, values
        pred = model(xb)
        loss = F.mse_loss(pred, yb)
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
        if step % spec.eval_every == 0 or step == spec.steps - 1:
            full_eval(step)
    if device.type == "cuda":
        torch.cuda.synchronize()
    outcome.seconds = time.perf_counter() - t0
    outcome.ms_per_step = 1000.0 * outcome.seconds / max(1, spec.steps)

    losses = history["train_loss"]
    if len(losses) >= 4:
        k = max(2, len(losses) // 10)
        tail = float(np.mean(losses[-k:]))
        prev = float(np.mean(losses[-2 * k : -k]))
        rel = (prev - tail) / max(prev, 1e-12)
    else:
        tail, prev, rel = float(losses[-1]) if losses else float("nan"), float("nan"), float("nan")
    best_idx = int(np.argmax(history["eval_psnr"])) if history["eval_psnr"] else 0
    outcome.diagnostics = {
        "final_train_loss": float(losses[-1]) if losses else float("nan"),
        "tail_loss": tail,
        "prev_window_loss": prev,
        "rel_improve_tail": rel,
        "converged": bool(rel < 0.05) if rel == rel else False,
        "best_eval_psnr": float(history["eval_psnr"][best_idx]) if history["eval_psnr"] else float("nan"),
        "best_eval_step": int(history["eval_step"][best_idx]) if history["eval_step"] else -1,
        "steps_run": spec.steps if not outcome.diverged else outcome.diverged_step,
        "samples_per_step": int(spec.samples_per_step or n),
        "total_samples": int(spec.steps * (spec.samples_per_step or n)),
    }
    return outcome
