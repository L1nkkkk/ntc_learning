"""Unit tests for the EXP-002 additions: codecs, structure signals, grid variants."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ntc_lab.codecs import CODECS, encode_at_budget, measure
from ntc_lab.codecs.analytic import analytic_fourier_check
from ntc_lab.config import TrainSpec
from ntc_lab.data import load_field
from ntc_lab.models import build_model, count_storage_scalars
from ntc_lab.train import train_model

NEW_SIGNALS = (
    "tone_4cpi",
    "tone_16cpi",
    "tone_32cpi",
    "tone_60cpi",
    "local_highfreq",
    "chirp_2d",
    "piecewise_edges",
    "pattern_plus_noise",
)
GRID_VARIANTS = (
    "grid_single_highres",
    "grid_single_channel",
    "grid_multires",
    "grid_uv_pe",
    "grid_fourier_pe",
    "grid_sine_head",
    "grid_multires_linear",
)


@pytest.mark.parametrize("name", NEW_SIGNALS)
def test_new_signal_shape_range_and_variation(name):
    img = load_field(name, 256, 256).image
    assert img.shape == (256, 256)
    assert img.dtype == np.float32
    assert 0.0 <= float(img.min()) and float(img.max()) <= 1.0
    assert float(img.std()) > 0.05, "a test signal must carry real structure"


def test_textures_load_without_normalisation():
    for name in ("stone_wall", "mossy_brick"):
        img = load_field(f"texture:{name}", 256, 256).image
        assert img.shape == (256, 256)
        assert float(img.std()) > 0.02
        # real material crops are not min-max stretched to exactly [0, 1]
        assert img.max() < 0.99 or img.min() > 0.001


def test_signal_structure_lands_in_the_expected_bands():
    from ntc_lab.analysis.spectrum import band_energy

    def shares(name):
        # DC removed: a constant offset would otherwise dominate every share
        img = load_field(name, 256, 256).image.astype(np.float64)
        e = band_energy(img - img.mean())
        return e / e.sum()

    assert shares("tone_16cpi")[3] > 0.99  # 16 cpi -> band [12, 24)
    assert shares("tone_60cpi")[5] > 0.95  # 60 cpi -> band [48, 96)
    chirp = shares("chirp_2d")
    assert chirp.max() < 0.85, "a chirp must not concentrate in one band"
    assert chirp[3] > 0.02 and chirp[4] > 0.05
    local = shares("local_highfreq")
    assert local[5] > 0.005 and local[0] > 0.3, "localised ripple over a low-frequency base"


def test_codecs_reconstruct_exactly_at_full_rate():
    img = load_field("chirp_2d", 128, 128).image
    for name in ("fourier_sparse", "dct_truncate", "wavelet_haar", "wavelet_db2", "grid_bilinear"):
        codec = CODECS[name]
        payload = codec.encode(img, codec.param_max(img))
        rec = codec.decode(payload)
        assert np.abs(rec - img).max() < 1e-6, f"{name} is not exact at full rate"


def test_bc4_is_a_real_block_codec():
    codec = CODECS["bc4"]
    img = load_field("smooth_lowfreq", 128, 128).image
    payload = codec.encode(img, 1)
    assert payload.arrays["blocks"].shape == ((128 // 4) * (128 // 4), 8)
    rec = codec.decode(payload)
    assert rec.shape == img.shape
    assert np.abs(rec - img).max() < 0.02
    stats = measure(payload)
    assert abs(stats["bpp_total"] - 4.0) < 0.2  # 8 bytes per 16 pixels


def test_payload_accounting_adds_up():
    codec = CODECS["dct_truncate"]
    img = load_field("pattern_plus_noise", 64, 64).image
    payload = codec.encode(img, 500)
    stats = measure(payload)
    assert stats["total_bytes"] == stats["payload_bytes"] + stats["header_bytes"]
    assert abs(stats["bpp_total"] - 8.0 * stats["total_bytes"] / (64 * 64)) < 1e-12
    assert stats["payload_bytes_compressed"] > 0


def test_encode_at_budget_respects_the_byte_budget():
    codec = CODECS["wavelet_db2"]
    img = load_field("piecewise_edges", 128, 128).image
    previous = 0
    for budget in (2048, 8192):
        payload, stats, param = encode_at_budget(codec, img, budget)
        assert stats["total_bytes"] <= budget
        assert param >= previous
        previous = param


def test_analytic_three_term_reconstruction():
    """highfreq_periodic must be DC + two cosine terms (task-1 claim, verified)."""
    img = load_field("highfreq_periodic", 256, 256).image
    rep = analytic_fourier_check(img, 2)
    assert rep["max_abs_err"] < 1e-5
    freqs = {tuple(f) for f in rep["frequencies_cycles_per_image"]}
    assert freqs == {(32, 32), (32, -32)}
    assert abs(rep["dc"] - 0.5) < 1e-4
    assert all(abs(t["sin"]) < 1e-6 for t in rep["terms"])
    # the sampled product peaks at 0.9239^2, so min-max rescales 0.25 -> 0.2929
    assert all(abs(abs(t["cos"]) - 0.29289) < 1e-3 for t in rep["terms"])


@pytest.mark.parametrize("name", GRID_VARIANTS)
@pytest.mark.parametrize("budget", [1024, 4096, 8192])
def test_grid_variant_capacity_is_recorded_exactly(name, budget):
    model, cfg = build_model(name, {}, budget=budget)
    total = count_storage_scalars(model)
    assert total == cfg["scalars_total"]
    assert total <= budget
    assert cfg["grid_scalars"] == sum(r * r * cfg["channels"] for r in cfg["resolutions"])
    assert cfg["grid_scalars"] + cfg["head_scalars"] + cfg["pe_scalars"] == total
    assert cfg["finest_res"] == cfg["resolutions"][-1]
    assert cfg["levels"] == len(cfg["resolutions"])


def test_grid_variant_payload_roundtrip(tmp_path):
    from ntc_lab.storage import payload_arrays, verify_roundtrip

    field = load_field("smooth_lowfreq", 32, 32)
    coords = field.coords()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in GRID_VARIANTS:
        model, cfg = build_model(name, {"seed": 5}, budget=1024)
        model = model.to(device)
        with torch.no_grad():
            out = model(coords.to(device)).clamp(0.0, 1.0).cpu()
        path = tmp_path / f"payload_{name}.npz"
        np.savez(path, **payload_arrays(model))
        assert verify_roundtrip(name, cfg, path, coords, out) < 1e-6


def test_texture_trial_archives_with_a_safe_path(tmp_path):
    """Signal names contain ':' (texture:stone_wall), which is illegal in a Windows path."""
    from ntc_lab.config import Trial
    from ntc_lab.runner import run_trials, safe_dirname

    trial = Trial(
        signal="texture:stone_wall",
        model="relu_mlp",
        budget=256,
        seed=0,
        hp={},
        train=TrainSpec(steps=5, eval_every=5, log_every=5, device="cpu"),
        image_size=[32, 32],
        data_seed=0,
        base_params={"depth": 2, "width": 8},
    )
    records = run_trials([trial], tmp_path, skip_existing=False)
    assert len(records) == 1
    assert records[0]["signal"] == "texture:stone_wall"
    assert (tmp_path / safe_dirname(trial.trial_id) / "metrics.json").exists()


def test_training_callback_receives_full_predictions():
    field = load_field("tone_16cpi", 32, 32)
    model, _ = build_model("relu_mlp", {"depth": 2, "width": 16})
    spec = TrainSpec(steps=20, eval_every=10, log_every=10, device="cpu")
    seen = []
    train_model(
        model,
        field.coords(),
        field.values(),
        spec,
        seed=0,
        on_eval=lambda step, pred: seen.append((step, tuple(pred.shape))),
    )
    assert len(seen) >= 2
    assert seen[0][1] == (32 * 32, 1)
