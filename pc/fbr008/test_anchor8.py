"""Unit & smoke verification tests for FBR-008 Single-Chain Anchor-F3 (128^2) Lock-Base BC7 Compensation."""

import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "fbr007")]

import anchor8 as a8
import test_fbr007 as t7


def test_decode_parity_and_seam_continuity():
    rng = np.random.default_rng(99)
    zh = rng.uniform(-0.45, 0.45, size=(64, 4)).astype(np.float32)
    zl = rng.uniform(-0.45, 0.45, size=(64, 4)).astype(np.float32)

    for variant, sp in a8.VARIANTS.items():
        bh = rng.normal(0.0, 0.25, size=(sp["base_params"],)).astype("<f2").astype(np.float32)
        dh = rng.normal(0.0, 0.25, size=(sp["detail_params"],)).astype("<f2").astype(np.float32)

        for lod in (0.0, 1.5, 2.5, 3.0, 5.5):
            yt = a8.decode_anchor_torch(
                torch.from_numpy(zh), torch.from_numpy(zl), torch.from_numpy(bh), torch.from_numpy(dh), lod, variant=variant
            ).numpy()
            yn = a8.decode_anchor_np(zh, zl, bh, dh, lod, fp16_sim=False, variant=variant)
            yf = a8.decode_anchor_np(zh, zl, bh, dh, lod, fp16_sim=True, variant=variant)
            assert np.allclose(yt, yn, atol=1e-5), f"{variant} torch vs np mismatch at lod={lod}"
            assert np.abs(yn - yf).max() < 1e-2, f"{variant} FP16 sim drift at lod={lod}"

        # At lod >= 3.0, output MUST depend ONLY on z_lo and equal BaseHead(z_lo) identically!
        y3 = a8.decode_anchor_np(zh, zl, bh, dh, 3.0, variant=variant)
        y_base = a8.k7.decode_np(zl, bh, sp["base_arch"])
        assert np.allclose(y3, y_base, atol=1e-12), f"{variant} seam mismatch at lod=3.0"


def test_glsl_branchless():
    for variant in a8.VARIANTS:
        src = a8.shader_core_anchor(variant)
        assert "if (" not in src and "if(" not in src
        assert "max(l, 3.0)" in src
        assert "clamp(3.0 - l, 0.0, 1.0)" in src


def test_fine_shading_metric_under_no_grad():
    rng = np.random.default_rng(7)
    z0 = rng.uniform(-0.4, 0.4, size=(32, 32, 4)).astype(np.float32)
    f3 = rng.uniform(-0.4, 0.4, size=(16, 16, 4)).astype(np.float32)
    for variant, sp in a8.VARIANTS.items():
        bh = rng.normal(0.0, 0.2, size=(sp["base_params"],)).astype("<f2")
        dh = rng.normal(0.0, 0.2, size=(sp["detail_params"],)).astype(np.float32)
        with torch.no_grad():
            root = a8._fine_shading_metric(z0, f3, bh, dh, "cpu", 1.0, max_samples=64, variant=variant)
        assert root.shape == (4, 4) and np.isfinite(root).all()


def test_smoke_pipeline(tmp_path):
    phys = t7._synthetic_phys()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for variant in a8.VARIANTS:
        blob, mt = a8.train_and_deploy_anchor(
            tmp_path / variant, phys, dev, True, "fast5", 1.0, lambda *_: None, variant=variant
        )
        assert len(blob) == a8.L.chain + 2 * a8.variant_total_params(variant)
        assert np.isfinite(mt["q35"]) and np.isfinite(mt["relit_l0"])
        assert abs(mt["fp16_drop_db"]) < 0.25
