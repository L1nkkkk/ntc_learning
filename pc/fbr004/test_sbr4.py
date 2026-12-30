"""Verify SBR on the deployed byte layout and independent analytic filters."""

import numpy as np
import torch
import pytest
from plan3 import c, m, L
import sbr4 as s
import sbr_probe4 as probe
import exports4
import verify4 as audit


def hard_chain():
    # A valid constant mode 6 word; every mip has an independently decodable block.
    block = bytes([64]) + bytes(15)
    return block * (L.chain // 16) + np.eye(9, dtype="<f2").tobytes()


def test_train_route_and_grads():
    x = torch.randn(11, 36, 4, dtype=torch.float64, requires_grad=True)
    w = torch.randn(9, 9, dtype=torch.float64, requires_grad=True)
    pred, h = s.forward(x, w[:, :4], w[:, 4:8], w[:, 8])
    assert pred.shape == (21, 36, 9) and h.shape == (6, 36, 9)
    with torch.no_grad():
        grid = torch.cat((x[:4] @ w[:, :4].T, x[4:] @ w[:, 4:8].T))
        target = s.values(grid.numpy(), w[:, 8].numpy(), s.TRAIN_GAIN)
    np.testing.assert_allclose(
        pred.detach().numpy(), c.interpolate(target, np.arange(21) / 2), atol=1e-12
    )
    pred[9].square().mean().backward()
    assert all(x.grad[j].abs().sum() > 0 for j in (3, 4, 5))
    assert all(x.grad[j].abs().sum() == 0 for j in (0, 1, 2, 6, 7, 8, 9, 10))


def test_independent_trilinear_curve_and_limits():
    rng = np.random.default_rng(7)
    gains = [0.61, 0.08]
    x = rng.random((11, 4, 9))
    levels = np.r_[np.arange(81) / 8, 3 - 0.0002, 3.0002, 4.0002, 5.9998, 6.0002]
    ans = c.interpolate(s.values(x, np.zeros(9), gains), levels)
    b = np.maximum.reduce([levels, 4 + np.minimum(levels, 3) / 8, 1.875 + 0.625 * levels])
    gain = np.interp(levels, [0, 3, 4, 5, 6, 10], [1, 1, *gains, 0, 0])
    check = c.interpolate(x, np.minimum(levels, 3)) * gain[:, None, None] + c.interpolate(x, b)
    np.testing.assert_allclose(ans, check, atol=1e-12)
    assert np.allclose(ans[48:81:8], x[6:])
    assert "w[82]" in probe.shader()
    _, l, pts, _ = probe.inputs()
    assert len(l) == 89 and len(pts) == 34560


def test_calibration_no_energy_and_projection():
    x = np.zeros((11, 10, 9))
    t = np.ones_like(x[0])
    assert s.calibrate(x, 0, t, t) == (0.0, 0.0)
    x[3] = t
    assert s.calibrate(x, 0, t * 0.125, t * 0.375) == (0.25, 0.25)
    assert s.calibrate(x, 0, t * 3, -t) == (s.LIMIT, 0.0)
    with pytest.raises(ValueError):
        s.matrix((0.1, 0.5))


def test_length_and_lossless_container():
    fixed = hard_chain()
    extra = fixed + np.asarray(s.TRAIN_GAIN, dtype="<f2").tobytes()
    assert len(extra) == 1398294 and len(fixed) == 1398290
    with pytest.raises(ValueError):
        s.decode(fixed)
    for obj in (fixed, extra):
        f = exports4.fingerprint(obj)
        audit.check_fp(dict(fp=f, package=exports4.package(obj)), obj == extra)
        assert len(f["levels"]) == 11
    assert np.isfinite(s.endpoints(extra, m.points(4, 72))).all()


def test_f3_f5_joint_replay_has_true_seam_support():
    # Small spatial test, independent of the candidate encoder.
    n = 32
    rng = np.random.default_rng(1202)
    uv = np.vstack((rng.random((257, 2)), [[0, 0], [-0.1, 0.002], [0.99999, 1]]))
    parts = rng.normal(size=(2, n, n, 9)) * 0.02
    parts[0] = 0
    mat = c.interpolate(s.matrix((0.5, 0.25))[:, :, None], np.arange(13) / 2)[:, :, 0]
    base = np.ones((13, len(uv), 9)) * 0.62
    truth = m.post(base + mat[:, 5, None, None] * m.sample(parts[1], uv))
    indices = np.zeros(n * n // 16, int)
    raw = base.copy()
    count = s.pick(5, indices, raw, parts, mat, uv, truth, np.ones(13), ())
    xy = np.arange(n) // 4
    ids = indices.reshape(n // 4, n // 4)[np.ix_(xy, xy)]
    exact = base + mat[:, 5, None, None] * m.sample(parts[1] * ids[..., None], uv)
    np.testing.assert_allclose(exact, raw, atol=1e-12)
    assert count and ((m.post(raw) - truth) ** 2).sum() < ((m.post(base) - truth) ** 2).sum()
