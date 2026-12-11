"""Unit tests for signals, metrics, budget solving and storage accounting."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ntc_lab.data import SIGNALS, load_field
from ntc_lab.metrics import all_metrics, mse, psnr, ssim
from ntc_lab.models import MODEL_REGISTRY, build_model, count_storage_scalars
from ntc_lab.storage import storage_report

BUDGETS = [1024, 2048, 4096, 8192]


@pytest.mark.parametrize("name", SIGNALS.keys())
def test_signal_shape_range_dtype(name):
    img = load_field(name, 256, 256, seed=0).image
    assert img.shape == (256, 256)
    assert img.dtype == np.float32
    assert img.min() >= 0.0 and img.max() <= 1.0


def test_signal_determinism():
    a = load_field("random_noise", 64, 64, seed=7).image
    b = load_field("random_noise", 64, 64, seed=7).image
    c = load_field("random_noise", 64, 64, seed=8).image
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_coordinates():
    field = load_field("smooth_lowfreq", 8, 8)
    coords = field.coords()
    assert coords.shape == (64, 2)
    assert float(coords.min()) > -1.0 and float(coords.max()) < 1.0
    # row-major order: the first pixel is the top-left centre
    assert torch.allclose(coords[0], torch.tensor([-0.875, -0.875]))
    assert torch.allclose(coords[1], torch.tensor([-0.625, -0.875]))


def test_metrics_identical_images():
    a = load_field("multifreq_mix", 64, 64).image
    assert mse(a, a) == 0.0
    assert psnr(a, a) == float("inf")
    assert abs(ssim(a, a) - 1.0) < 1e-6


def test_psnr_known_value():
    a = np.zeros((32, 32), dtype=np.float32)
    b = np.full((32, 32), 0.1, dtype=np.float32)
    assert abs(mse(a, b) - 0.01) < 1e-9
    assert abs(psnr(a, b) - 20.0) < 1e-6


def test_ssim_matches_skimage():
    skimage = pytest.importorskip("skimage.metrics")
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 1, size=(128, 128)).astype(np.float32)
    b = np.clip(a + rng.normal(0, 0.05, size=a.shape), 0, 1).astype(np.float32)
    ours = ssim(a, b)
    theirs = skimage.structural_similarity(
        a, b, data_range=1.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False
    )
    assert abs(ours - theirs) < 2e-3


@pytest.mark.parametrize("name", MODEL_REGISTRY.keys())
@pytest.mark.parametrize("budget", BUDGETS)
def test_budget_is_respected_and_used(name, budget):
    model, cfg = build_model(name, {}, budget=budget)
    n = count_storage_scalars(model)
    assert n <= budget, f"{name}@{budget}: {n} scalars exceed the budget"
    # The solver cannot always hit the budget exactly (width granularity is coarse
    # for the 64-input first layer of the Fourier model at small budgets, and a
    # linear decoder has no free width at all); the exact deviation is reported
    # per trial in the storage table.
    assert n >= 0.90 * budget or cfg.get("head_width") == 0, (
        f"{name}@{budget}: only {n} scalars used (waste too large)"
    )
    out = model(torch.zeros(7, 2))
    assert out.shape == (7, 1)


def test_budget_matches_manual_count():
    model, cfg = build_model("relu_mlp", {"depth": 3}, budget=4096)
    w = cfg["width"]
    expected = 2 * w + w + (w * w + w) * 2 + w + 1
    assert count_storage_scalars(model) == expected


def test_fourier_counts_frequency_matrix():
    model, cfg = build_model("fourier_mlp", {"num_freqs": 32, "depth": 3}, budget=4096)
    assert model.encoding.B.shape == (32, 2)
    assert "encoding" in storage_report(model, cfg, 65536)["by_group"]


def test_grid_model_is_deterministic_in_init():
    from ntc_lab.train import seed_everything

    models = []
    for _ in range(2):
        seed_everything(0)  # the head init uses the global RNG, as in run_trial
        model, _ = build_model("feature_grid", {"seed": 3}, budget=4096)
        models.append(model)
    for pa, pb in zip(models[0].state_dict().values(), models[1].state_dict().values()):
        assert torch.equal(pa, pb)


def test_storage_report_numbers():
    model, cfg = build_model("siren", {"depth": 3}, budget=2048)
    rep = storage_report(model, cfg, num_pixels=256 * 256)
    n = rep["scalars"]
    assert rep["theoretical_bytes"]["fp32"] == 4 * n
    assert rep["theoretical_bytes"]["fp16"] == 2 * n
    # a real file always carries container overhead on top of the raw payload
    assert rep["actual_bytes"]["npz_fp32"] > rep["theoretical_bytes"]["fp32"]
    assert abs(rep["bpp"]["theoretical_fp32"] - 8 * 4 * n / 65536) < 1e-9


def test_all_metrics_keys():
    a = load_field("smooth_lowfreq", 32, 32).image
    b = np.clip(a + 0.01, 0, 1).astype(np.float32)
    m = all_metrics(a, b)
    assert set(m) == {"mse", "psnr", "ssim"}


def test_image_field_loading():
    from pathlib import Path

    path = Path("../references/01_atrium_ground/GT.png")
    if not path.exists():
        pytest.skip("reference image not available")
    field = load_field(f"image:{path}", 256, 256)
    assert field.image.shape == (256, 256)
    assert field.image.dtype == np.float32
    assert 0.0 <= float(field.image.min()) and float(field.image.max()) <= 1.0


def test_band_error_tiles_the_spectrum():
    from ntc_lab.analysis.spectrum import band_error

    a = load_field("multifreq_mix", 128, 128).image
    rng = np.random.default_rng(0)
    b = np.clip(a + rng.normal(0, 0.05, a.shape), 0, 1).astype(np.float32)
    be = band_error(a, b)
    assert abs(be["parseval"] - 1.0) < 1e-6
    assert abs(sum(be["err_share"]) - 1.0) < 1e-9
    assert be["labels"][-1].endswith("+")


def test_band_energy_lands_in_the_right_band():
    """A pure tone must be attributed to the band containing its radial frequency."""
    from ntc_lab.analysis.spectrum import DEFAULT_BAND_EDGES, band_energy

    h = w = 256
    v, u = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij")
    for cycles, band in ((1.0, 0), (4.0, 1), (8.0, 2), (20.0, 3), (40.0, 4)):
        tone = np.sin(2.0 * np.pi * cycles * u).astype(np.float32)
        energy = band_energy(tone)
        assert energy[band] > 0.99 * energy.sum(), (
            f"{cycles} cycles/image must fall in band {DEFAULT_BAND_EDGES[band]}-"
            f"{DEFAULT_BAND_EDGES[band + 1]}, got shares {np.round(energy / energy.sum(), 3)}"
        )
    # a DC-only image carries all of its energy in the innermost band
    assert band_energy(np.zeros((64, 64), dtype=np.float32) + 0.5)[0] > 0


def test_roundtrip_reproduces_reconstruction(tmp_path):
    from ntc_lab.storage import payload_arrays, verify_roundtrip
    from ntc_lab.train import seed_everything

    # Evaluate the reference output on the *same* device that verify_roundtrip uses:
    # CPU and CUDA float32 differ by ~1e-6 on oscillatory models (Fourier features),
    # which is arithmetic, not a payload error.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    field = load_field("smooth_lowfreq", 64, 64)
    coords = field.coords()
    for name in MODEL_REGISTRY.keys():
        seed_everything(0)
        model, cfg = build_model(name, {}, budget=1024)
        model = model.to(device)
        with torch.no_grad():
            out = model(coords.to(device)).clamp(0.0, 1.0).cpu()
        path = tmp_path / f"{name}.npz"
        np.savez(path, **payload_arrays(model))
        assert verify_roundtrip(name, cfg, path, coords, out) < 1e-6
