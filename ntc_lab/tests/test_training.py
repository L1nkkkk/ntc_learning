"""Training-loop tests: determinism, loss decrease, mini-batch sampling."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ntc_lab.config import TrainSpec
from ntc_lab.data import load_field
from ntc_lab.models import MODEL_REGISTRY, build_model
from ntc_lab.train import lr_at, seed_everything, train_model


def _small_spec(**kw) -> TrainSpec:
    base = dict(steps=120, log_every=10, eval_every=40, device="cuda" if torch.cuda.is_available() else "cpu")
    base.update(kw)
    return TrainSpec(**base)


@pytest.mark.parametrize("name", MODEL_REGISTRY.keys())
def test_training_is_reproducible_bitwise(name):
    field = load_field("smooth_lowfreq", 64, 64)
    coords, values = field.coords(), field.values()
    results = []
    for _ in range(2):
        seed_everything(0)
        model, _ = build_model(name, {}, budget=1024)
        out = train_model(model, coords, values, _small_spec(), seed=0)
        results.append(out.history["train_loss"])
    assert results[0] == results[1], "same seed must give exactly the same loss trace"


def test_grid_interpolation_matches_grid_sample():
    """The hand-written bilinear gather must equal F.grid_sample up to fp32 rounding."""
    seed_everything(0)
    model, cfg = build_model("feature_grid", {"seed": 0}, budget=4096)
    coords = load_field("multifreq_mix", 64, 64).coords()
    with torch.no_grad():
        ours = model.grid(coords)
        ref = torch.cat(
            [
                F.grid_sample(
                    g.permute(2, 0, 1).unsqueeze(0),
                    coords.view(1, 1, coords.shape[0], 2),
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=True,
                ).view(g.shape[2], -1).t()
                for g in model.grid.grids
            ],
            dim=-1,
        )
    assert torch.allclose(ours, ref, atol=1e-6), float((ours - ref).abs().max())



def test_training_reduces_loss():
    field = load_field("smooth_lowfreq", 64, 64)
    seed_everything(0)
    model, _ = build_model("siren", {}, budget=1024)
    out = train_model(model, field.coords(), field.values(), _small_spec(steps=300), seed=0)
    assert out.history["train_loss"][-1] < 0.5 * out.history["train_loss"][0]
    assert not out.diverged


def test_minibatch_sampling_uses_seed():
    field = load_field("smooth_lowfreq", 64, 64)
    spec = _small_spec(steps=60, samples_per_step=256)
    outs = []
    for seed in (0, 1):
        seed_everything(seed)
        model, _ = build_model("relu_mlp", {}, budget=1024)
        outs.append(train_model(model, field.coords(), field.values(), spec, seed=seed))
    assert outs[0].history["train_loss"] != outs[1].history["train_loss"]
    assert outs[0].diagnostics["samples_per_step"] == 256
    assert outs[0].diagnostics["total_samples"] == 60 * 256


def test_cosine_schedule_bounds():
    spec = TrainSpec(lr=0.01, steps=100, lr_schedule="cosine", lr_min_ratio=0.01)
    assert abs(lr_at(0, spec) - 0.01) < 1e-12
    assert abs(lr_at(99, spec) - 0.01 * 0.01) < 1e-9
    assert lr_at(50, spec) < lr_at(10, spec)


def test_divergence_is_reported_not_raised():
    field = load_field("smooth_lowfreq", 32, 32)
    seed_everything(0)
    model, _ = build_model("relu_mlp", {}, budget=512)
    out = train_model(
        model, field.coords(), field.values(), _small_spec(steps=50, lr=1e6), seed=0
    )
    assert out.diverged
    assert out.diverged_step >= 0
