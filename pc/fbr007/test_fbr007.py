"""Unit & integration tests for FBR-007 (common7, pbr7, learn7, deploy7, score7, native7)."""

import sys
from pathlib import Path
import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]

import common7 as k
import pbr7
import learn7
import deploy7
import score7
import native7
import run_fbr007


def _synthetic_phys():
    """Small valid 11-level mip pyramid matching L.dims with correlated & uncorrelated PBR."""
    rng = np.random.default_rng(42)
    mips = []
    # Base 1024x1024 would be slow for CPU unit tests — construct exact L.dims?
    # Use small smooth analytical field on L.dims (fast vectorized numpy!)
    for side in k.L.dims:
        y, x = np.mgrid[0:side, 0:side].astype(np.float32) / float(side)
        arr = np.zeros((side, side, 9), dtype=np.float32)
        # Two-material pattern: green matte cloth vs gold metallic embroidery
        gold = ((np.sin(6.283 * x * 4) * np.sin(6.283 * y * 4)) > 0.35).astype(np.float32)
        arr[..., 0] = 0.08 * (1 - gold) + 0.75 * gold
        arr[..., 1] = 0.25 * (1 - gold) + 0.58 * gold
        arr[..., 2] = 0.06 * (1 - gold) + 0.14 * gold
        nx = 0.25 * np.sin(6.283 * x * 8)
        ny = 0.25 * np.cos(6.283 * y * 8)
        nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.1))
        arr[..., 3], arr[..., 4], arr[..., 5] = nx, ny, nz
        arr[..., 6] = 0.85 * (1 - gold) + 0.20 * gold + 0.05 * np.sin(6.283 * (x + y) * 2)
        arr[..., 7] = gold
        arr[..., 8] = 1.0
        mips.append(arr)
    return mips


def test_head_sizes_and_ubo_alignment():
    for arch in k.ARCHS:
        n = k.head_size(arch)
        assert k.UBO_BYTES[arch] % 16 == 0
        blob = b"\x01" * k.L.chain + np.zeros(n, dtype="<f2").tobytes()
        ubo = k.pack_ubo(blob, arch)
        assert len(ubo) == k.UBO_BYTES[arch]


def test_decode_torch_numpy_fp16_parity():
    rng = np.random.default_rng(123)
    z = rng.uniform(-0.45, 0.45, size=(128, 4)).astype(np.float32)
    z_t = torch.from_numpy(z)
    for arch in k.ARCHS:
        h = rng.normal(0.0, 0.35, size=(k.head_size(arch),)).astype("<f2").astype(np.float32)
        h_t = torch.from_numpy(h)
        y_t = k.decode_torch(z_t, h_t, arch).numpy()
        y_np = k.decode_np(z, h, arch)
        y_f16 = k.decode_fp16_sim_np(z, h, arch)
        assert np.allclose(y_t, y_np, atol=1e-5), f"torch vs np mismatch on {arch}"
        assert np.abs(y_np - y_f16).max() < 5e-3, f"FP16 sim drift too large on {arch}"


def test_casc4_and_casc8_init_matches_pure():
    phys = _synthetic_phys()
    g_pure, h_pure, _ = learn7.initialize(phys, "pure")
    z = g_pure[:256]
    y_pure = k.decode_np(z, h_pure, "pure")
    for arch in ("pure_res4", "casc4", "casc8", "gated_mix2", "gated_mix3"):
        g, h, _ = learn7.initialize(phys, arch)
        assert np.allclose(g, g_pure, atol=1e-6)
        y = k.decode_np(z, h, arch)
        assert np.allclose(y, y_pure, atol=1e-6), f"step-0 identity failed for {arch}"


def test_pbr_relight_stability_and_physics():
    # Extreme boundary stress test: 0 and 1 in albedo, rough=0, metal=0/1, zero normal
    extreme = torch.tensor([
        [0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.5, 0.5, 1.0, 0.0, 1.0, 1.0],
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0],  # degenerate normal -> eps guard
        [0.1, 0.8, 0.2, 0.8, 0.2, 0.9, 1.0, 0.0, 1.0],
    ], dtype=torch.float32, requires_grad=True)
    target = torch.tensor([
        [0.2, 0.2, 0.2, 0.5, 0.5, 1.0, 0.5, 0.0, 1.0],
        [0.8, 0.6, 0.2, 0.6, 0.4, 0.9, 0.2, 1.0, 1.0],
        [0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 0.5, 0.5, 1.0],
        [0.1, 0.7, 0.2, 0.7, 0.3, 0.9, 0.9, 0.0, 1.0],
    ], dtype=torch.float32)
    loss = pbr7.per_sample_loss_torch(extreme, target, mode="pbr", pbr_weight=1.5).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(extreme.grad).all()

    # Check PyTorch vs FP64 NumPy exact relight parity
    post_u = pbr7.post_torch(extreme.detach())
    r_t = pbr7.relight_torch(post_u).numpy()
    r_np = pbr7.relight_np(post_u.numpy())
    assert np.allclose(r_t, r_np, atol=1e-5)

    # Physical sanity check: glossy metal normal sensitivity MUST be much larger than matte cloth!
    matte = torch.tensor([[0.25, 0.55, 0.20, 0.5, 0.5, 1.0, 0.90, 0.0, 1.0]], dtype=torch.float32)
    gloss = torch.tensor([[0.85, 0.65, 0.25, 0.5, 0.5, 1.0, 0.15, 1.0, 1.0]], dtype=torch.float32)
    dn = torch.tensor([[0.0, 0.0, 0.0, 0.08, 0.0, -0.01, 0.0, 0.0, 0.0]], dtype=torch.float32)
    d_matte = (pbr7.relight_torch(pbr7.post_torch(matte + dn)) - pbr7.relight_torch(pbr7.post_torch(matte))).square().mean()
    d_gloss = (pbr7.relight_torch(pbr7.post_torch(gloss + dn)) - pbr7.relight_torch(pbr7.post_torch(gloss))).square().mean()
    assert float(d_gloss) > 3.0 * float(d_matte), f"expected glossy normal sensitivity > 3x matte, got {d_gloss:.6f} vs {d_matte:.6f}"


def test_shading_metric_root_psd():
    rng = np.random.default_rng(7)
    z = rng.uniform(-0.4, 0.4, size=(64, 64, 4)).astype(np.float32)
    for arch in k.ARCHS:
        h = rng.normal(0.0, 0.3, size=(k.head_size(arch),)).astype(np.float32)
        for mode in pbr7.LOSS_MODES:
            root = pbr7.shading_metric_root(z, h, arch, "cpu", mode=mode, pbr_weight=1.5, max_samples=256)
            assert root.shape == (4, 4)
            assert np.isfinite(root).all()
            mat = root.T @ root
            eigs = np.linalg.eigvalsh(mat)
            assert eigs.min() > 0.0


def test_shaders_branchless_and_no_template_corruption():
    for arch in k.ARCHS:
        n_vec = k.UBO_BYTES[arch] // 16
        for aniso in (False, True):
            s = native7.shader(arch, count=None, aniso=aniso)
            assert f"weights[{n_vec}]" in s
            assert "if (" not in s and "if(" not in s
            if aniso:
                assert "filter_linear_mipmap_anisotropic" in s
                assert "texture(atlas, p)" in s
            else:
                assert "textureLod(atlas, p, l)" in s
        # Compute kernel template check (raw & post)
        for raw in (True, False):
            sc_src = native7.shader(arch, count=64, far=False, raw=raw)
            assert f"weights[{n_vec}]" in sc_src
            if arch == "pure_res4":
                # Regression guard against FBR-006 weights[21] -> weights[26] replacement order bug
                assert "dot(weights[21], z)" in sc_src
            if arch == "casc4":
                assert "dot(weights[21], z)" in sc_src
                assert "dot(weights[26], q)" in sc_src
            if arch == "casc8":
                assert "dot(weights[37], q)" in sc_src


def test_smoke_train_admm_deploy_adj_and_score(tmp_path):
    phys = _synthetic_phys()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    g, h, fit = learn7.train(
        tmp_path / "base", "casc4", phys, device, "eager", True, lambda *_: None,
        loss_mode="pbr", pbr_weight=1.5, nl_reg=1e-4,
    )
    assert fit["steps"] == 8

    def _proj(z_in, h_in, _r):
        return deploy7.project_bc7("casc4", z_in, h_in, phys, device, True, codec="fast5", loss_mode="pbr", pbr_weight=1.5)

    g_a, h_a, admm = learn7.admm_refine(
        tmp_path / "admm", "casc4", g, h, phys, device, "eager", True, _proj, lambda *_: None,
        loss_mode="pbr", pbr_weight=1.5, nl_reg=1e-4,
    )
    assert len(admm["rounds"]) == 2
    assert np.isfinite(g_a).all() and np.isfinite(h_a).all()

    blobs, rec = deploy7.deploy(
        "casc4", g_a, h_a, phys, device, True, lambda *_: None,
        codec="plane", loss_mode="pbr", pbr_weight=1.5, use_adj=True,
    )
    assert rec["selection"]["replay_max"] <= 5e-5
    assert rec["adj"]["replay_max"] <= 5e-5
    # Verify adj strictly did not worsen local quadrature objective on any level
    for lv in rec["adj"]["levels"]:
        assert lv["quad_delta"] <= 1e-12

    cv = score7.curves(phys, "casc4", g_a, h_a, blobs, True, lambda *_: None)
    score7.verify_curves(cv)
    assert abs(cv["fp16_audit"]["fp16_q35_drop_db"]) < 0.25


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_bitwise_parity():
    phys = _synthetic_phys()
    res = learn7.qualify(phys, "cuda", arches=("pure_res4", "casc4", "casc8", "gated_mix2", "gated_mix3"), loss_mode="pbr", pbr_weight=1.0)
    assert res["ratio"] > 0.5
