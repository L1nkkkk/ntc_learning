"""Unit & smoke tests for 8-channel output (2-channel Normal Nx,Ny -> Nz=sqrt(max(1-Nx^2-Ny^2, 0)))."""

import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "fbr007")]

import out8_bench as o8
import test_fbr007 as t7


def test_post8_parity_unit_length_and_grad():
    rng = np.random.default_rng(123)
    u = rng.uniform(-0.1, 1.1, size=(128, 8)).astype(np.float32)
    # Include an extreme overshoot point where r2 > 1.0 to verify zero NaN gradients!
    u[0, 3:5] = [1.0, 1.0]
    u[1, 3:5] = [0.5, 0.5]

    ut = torch.from_numpy(u).requires_grad_(True)
    pt = o8.post8_torch(ut)
    pn = o8.post8_np(u)
    assert np.allclose(pt.detach().numpy(), pn, atol=1e-5)

    # Interior points (r2 <= 1.0) have exact unit-length normal!
    n_vec = 2.0 * pn[:, 3:6] - 1.0
    r2 = (2.0 * np.clip(u[:, 3:5], 0.0, 1.0) - 1.0) ** 2
    inside = r2.sum(-1) <= 1.0
    norms = np.linalg.norm(n_vec[inside], axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-6)
    assert (n_vec[:, 2] >= 0.0).all()

    # Backprop must be 100% finite even at r2 >= 1.0!
    tgt = torch.rand_like(pt)
    loss = o8.per_sample_loss_8ch_torch(ut, tgt, pbr_weight=1.0).mean()
    loss.backward()
    assert torch.isfinite(ut.grad).all()


def test_all_8ch_decoders_parity_and_ubo():
    rng = np.random.default_rng(42)
    zh = rng.uniform(-0.45, 0.45, size=(64, 4)).astype(np.float32)
    zl = rng.uniform(-0.45, 0.45, size=(64, 4)).astype(np.float32)
    dummy_chain = bytes([1] + [0] * 15) * (o8.L.chain // 16)

    for tag, sp in o8.SPECS_8CH.items():
        if sp["kind"] == "single":
            h = rng.normal(0.0, 0.2, size=(sp["params"],)).astype("<f2").astype(np.float32)
            yt = o8.decode_single8_torch(torch.from_numpy(zh), torch.from_numpy(h), tag).numpy()
            yn = o8.decode_single8_np(zh, h, tag, fp16_sim=False)
            yf = o8.decode_single8_np(zh, h, tag, fp16_sim=True)
            assert np.allclose(yt, yn, atol=1e-5)
            assert np.abs(yn - yf).max() < 1e-2
            blob = o8.pack8(dummy_chain, h, tag)
            ubo = o8.pack_ubo8(blob, tag)
            assert len(ubo) == sp["ubo_vec4"] * 16
        else:
            bh = rng.normal(0.0, 0.2, size=(sp["base_params"],)).astype("<f2").astype(np.float32)
            dh = rng.normal(0.0, 0.2, size=(sp["detail_params"],)).astype("<f2").astype(np.float32)
            for lod in (0.0, 1.5, 2.5, 3.0, 5.0):
                yt = o8.decode_anchor8_torch(
                    torch.from_numpy(zh), torch.from_numpy(zl), torch.from_numpy(bh), torch.from_numpy(dh), lod, tag
                ).numpy()
                yn = o8.decode_anchor8_np(zh, zl, bh, dh, lod, tag, fp16_sim=False)
                yf = o8.decode_anchor8_np(zh, zl, bh, dh, lod, tag, fp16_sim=True)
                assert np.allclose(yt, yn, atol=1e-5)
                assert np.abs(yn - yf).max() < 1e-2
            y3 = o8.decode_anchor8_np(zh, zl, bh, dh, 3.0, tag)
            yb = o8.decode_single8_np(zl, bh, sp["base_arch"])
            assert np.allclose(y3, yb, atol=1e-12)
            blob = o8.pack8(dummy_chain, np.concatenate([bh, dh]), tag)
            ubo = o8.pack_ubo8(blob, tag)
            assert len(ubo) == sp["ubo_vec4"] * 16

        glsl = o8.decoder8_glsl(tag, raw=False, aniso=False)
        assert "sqrt(max(1.0 - dot(nxy, nxy), 0.0))" in glsl
        assert "length(" not in glsl and "normalize(" not in glsl


def test_smoke_train_all_8ch(tmp_path):
    phys = t7._synthetic_phys()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for arch in ("pure", "pure_res4", "casc8"):
        b, mt = o8.train_single8(tmp_path / arch, arch, phys, dev, True, "fast5", 1.0, lambda *_: None)
        assert len(b) == o8.L.chain + 2 * o8.SPECS_8CH[arch]["params"]
        assert np.isfinite(mt["q35"]) and abs(mt["fp16_drop_db"]) < 0.25
    for tag in ("anchor_f3_linear", "anchor_f3_full"):
        b, mt = o8.train_anchor8(tmp_path / tag, tag, phys, dev, True, "fast5", 1.0, lambda *_: None)
        sp = o8.SPECS_8CH[tag]
        assert len(b) == o8.L.chain + 2 * (sp["base_params"] + sp["detail_params"])
        assert np.isfinite(mt["q35"]) and abs(mt["fp16_drop_db"]) < 0.25
