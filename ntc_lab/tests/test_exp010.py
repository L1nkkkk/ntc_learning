"""EXP-010 invariants. No dataset, GPU, or astcenc required."""

import json

import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from ntc_lab.exp008_infra import build_physical_gt_mip_chain_phys
from ntc_lab.exp009_engine import train_sca_joint
from ntc_lab.exp009_eval import evaluate_protocol
from ntc_lab.exp009_infra import EXP009Config, SCAG2Model, make_random_uv
from ntc_lab.exp009_tasks0_1 import _make_tiny_material
from ntc_lab.exp010_fit import Samples, evaluate, fit_frozen
from ntc_lab.exp010_model import CENTERS, CenteredSCA8
from ntc_lab.exp010_train import load_backbone


def _model(kind="mean", size=32):
    m = CenteredSCA8(size, 9, center=kind, alpha=0.4, seed=7).eval()
    with torch.no_grad():
        for i, grid in enumerate(m.grids):
            grid.add_(0.03 * (i + 1))
        m.W.mul_(0.2)
        m.b.fill_(0.5)
        m.sca_raw.copy_(torch.linspace(0, 1, 8))
        m.refresh_center_(initialize=True)
    return m


@pytest.mark.parametrize("kind", CENTERS)
def test_centered_endpoint_and_continuous_paths(kind):
    m = _model(kind, size=64)  # clamp_last at the unpaired even tail
    uv = make_random_uv(64, 7, "cpu")
    values = []
    for j in range(m.num_levels):
        g = j // 2
        x = torch.cat([m._sample_phys_mip(m.grids, 2*g + i, uv, i) for i in (0, 1)], -1)
        if j % 2:
            x = x - m.alpha * m.sca_raw * (x - m.center_at(g))
        expected = F.linear(x, m.W, m.b)
        values.append(expected)
        torch.testing.assert_close(m.decode_integer_lod_raw(uv, j), expected)
    lod = torch.linspace(-1, m.max_mip + 1, len(uv))
    mixed = m.decode_continuous_lod_raw(uv, lod)
    for i, t in enumerate(lod.clamp(0, m.max_mip).tolist()):
        j = int(t)
        oracle = torch.lerp(values[j][i], values[min(j + 1, m.max_mip)][i], t - j)
        torch.testing.assert_close(mixed[i], oracle)
        torch.testing.assert_close(m.decode_continuous_lod_raw(uv[i:i+1], t)[0], oracle)


def test_group_preserves_each_mean_and_fast_jacobian():
    m = _model("group")
    uv = make_random_uv(51, 13, "cpu")
    for k in range(3):
        mu = torch.cat([m.grids[2*k+i].mean((0, 1)) for i in (0, 1)])
        torch.testing.assert_close(mu, m.center_at(k))
        odd = 2*k + 1
        x = m.get_sca_vector(odd) * mu
        torch.testing.assert_close(m.W @ x + m._bias_for_lod(odd), m.W @ mu + m.b)
        # Selection changes one grid at a time, with the center held constant.
        zero = list(m.grids)
        zero[odd] = torch.zeros_like(zero[odd])
        y0 = m.decode_integer_lod_raw(uv, odd, eff_grids=zero)
        jac = m.effective_jacobian_for_lod_mip(odd, odd)
        feature = m._sample_phys_mip(m.grids, odd, uv, 1)
        torch.testing.assert_close(y0 + feature @ jac.T, m.decode_integer_lod_raw(uv, odd))


@pytest.mark.parametrize(("kind", "size_bytes"), [("zero", 8), ("mean", 16), ("learned", 16), ("group", 32)])
def test_packing_uses_signed_feature_quantizer(kind, size_bytes):
    m = _model(kind)
    data = m.pack_modulation()
    assert len(data) == size_bytes
    s, mu = m.get_sca_vector(1).clone(), m.sca_center.clone()
    m.load_modulation_(data)
    torch.testing.assert_close(m.get_sca_vector(1), s, rtol=0, atol=0.4/510 + 1e-7)
    torch.testing.assert_close(m.sca_center, mu, rtol=0, atol=1/512 + 1e-7)
    assert data == m.pack_modulation()
    with pytest.raises(ValueError):
        m.load_modulation_(data[:-1])


def test_identity_can_leave_boundary_and_refit_freezes_grids():
    m = _model("learned")
    with torch.no_grad():
        m.sca_raw.fill_(-0.1)
        m.project_modulation_()
    m.get_sca_vector(1).sum().backward()
    assert torch.all(m.sca_raw.grad < 0)
    m.grids.requires_grad_(False)
    before = [g.clone() for g in m.grids]
    info = train_sca_joint(m, _make_tiny_material(), objective="L3", lambda_delta=0.5,
                           device="cpu", steps=3, samples_per_step=512, enable_qat=False)
    assert "delta" in info["loss_components"] and "cont" in info["loss_components"]
    assert not m.qat_enable
    assert all(torch.equal(a, b) for a, b in zip(m.grids, before))
    assert torch.all((m.sca_raw >= 0) & (m.sca_raw <= 1))


@pytest.mark.parametrize("loss", ["delta", "balanced"])
def test_frozen_fit_matches_exp009_protocol(loss):
    m = _model("mean")
    mat = _make_tiny_material()
    gt = build_physical_gt_mip_chain_phys(mat, device=torch.device("cpu"))
    fit = Samples.make(mat, gt, tag="fit", seed=42, count=256)
    test = Samples.make(mat, gt, tag="test", seed=42, count=256)
    assert not torch.equal(fit.uv, test.uv)
    original = {k: v.clone() for k, v in m.state_dict().items() if k != "sca_raw"}
    with torch.no_grad():
        m.sca_raw.zero_()
    init = evaluate(m, mat, fit)
    assert init["edelta"] == pytest.approx(1.)
    fit_frozen(m, mat, fit, loss, 100)
    assert all(torch.equal(m.state_dict()[k], v) for k, v in original.items())
    final = evaluate(m, mat, fit)
    if loss == "delta":
        assert final["edelta"] <= 1 + 1e-6
    else:
        def score(row):
            return 3 * row["odd_psnr"] + 5 * row["half_psnr"]
        assert score(final) >= score(init) - 1e-4
    actual = evaluate(m, mat, test)
    expected, _ = evaluate_protocol(m, mat, gt, EXP009Config.load(), uv=test.uv, include_sweep=False)
    assert actual["edelta"] == pytest.approx(expected["edelta_overall_all"], abs=1e-6)
    assert actual["edelta_dc"] + actual["edelta_ac"] == pytest.approx(actual["edelta"], abs=1e-6)
    assert actual["mean_cont_psnr"] == pytest.approx(expected["mean_cont_psnr"])
    assert actual["lod0_psnr"] == pytest.approx(expected["lod0_psnr"])


def test_frozen_cli_and_resume(tmp_path):
    from ntc_lab.cli import main
    v4 = SCAG2Model(32, 32, 9, seed=4)
    path = tmp_path / "task2_synthetic_mat_sz32_V4_G2_SCA8_s0.pt"
    torch.save(v4.state_dict(), path)
    g2 = SCAG2Model(32, 32, 9, variant="V0_G2_Original")
    load_backbone(g2, v4.state_dict())
    assert torch.equal(g2.W, v4.W)
    args = ["exp010", "--smoke", "--device", "cpu", "--output", str(tmp_path),
            "--require-checkpoints", "--checkpoint-dir", str(tmp_path),
            "--centers", "mean", "--fit-loss", "balanced"]
    assert main(args) == 0
    out = tmp_path / "smoke"
    result = next(out.rglob("balanced_mean_0.4/result.json"))
    stamp = result.stat().st_mtime_ns
    assert main(args) == 0 and result.stat().st_mtime_ns == stamp
    rows = pd.read_csv(out / "results.csv")
    assert len(rows) == 6 and (rows.vs_g2_lod0_psnr == 0).all()
    assert set(rows.precision) == {"fp32", "direct_u8", "u8", "deploy"}
    assert len((result.parent / "modulation.bin").read_bytes()) == 16
    assert json.loads(result.read_text())["spec"]["source"] == str(path)
