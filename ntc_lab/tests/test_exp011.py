"""Small CPU-only controls for EXP-011. No external datasets or astcenc."""

import hashlib
import json

import pandas as pd
import pytest
import torch

from ntc_lab import exp011
from ntc_lab.cli import main
from ntc_lab.exp008_infra import build_physical_gt_mip_chain_phys
from ntc_lab.exp009_eval import predict_lod, sample_gt_lod
from ntc_lab.exp009_infra import SCAG2Model, make_random_uv
from ntc_lab.exp009_tasks0_1 import _make_tiny_material
from ntc_lab.exp010_model import CenteredSCA8
from ntc_lab.exp010_train import load_backbone


def test_weight_is_monotone_and_fixes_endpoints():
    t = torch.linspace(0, 1, 101)
    grid = torch.linspace(-1, 1, 65)
    w = exp011.weight(t, grid[:, None])
    assert torch.all(w[:, 0] == 0) and torch.all(w[:, -1] == 1)
    assert (w.diff() >= 0).all()
    torch.testing.assert_close(w[32], t)
    assert exp011.best_beta(grid, torch.ones_like(grid)) == 0


def test_cancellation_and_nonlinear_remainder():
    a = torch.tensor([[-1.], [1.]])
    stats = exp011.midpoint_terms(a, -a, torch.zeros_like(a))
    assert stats["endpoint_mse_term"] == 0.5
    assert stats["cross_mse_term"] == -0.5
    assert stats["centered_corr"] == -1
    assert stats["midpoint_mse"] == stats["nonlinear_remainder"] == 0
    other = exp011.midpoint_terms(a, a, a / 2)
    assert other["cross_mse_term"] == 0.5
    assert other["nonlinear_remainder"] == -0.75


def test_shared_fit_recovers_known_curve(monkeypatch):
    mat = _make_tiny_material()
    uv = make_random_uv(32, 123, "cpu")
    left = torch.full((32, mat.num_channels), 0.1)
    right = left + 0.25

    def target(physical, uv, lod, mat):
        t = lod % 1
        return exp011.post(left + (right - left) * (t + 0.375 * t * (1 - t)), mat)

    monkeypatch.setattr(exp011, "endpoints", lambda *args: (left, right))
    monkeypatch.setattr(exp011, "sample_gt_lod", target)
    beta, curve = exp011.fit_beta(None, mat, None, uv)
    assert beta == 0.375 and len(curve) == 65


@pytest.mark.parametrize("phase,control,case", [
    ("joint", "L3_G2_0.0", "L3_mean_0.2"),
    ("frozen", "identity_G2_0.0", "balanced_learned_0.4"),
])
def test_cli_replays_deployment(tmp_path, monkeypatch, phase, control, case):
    mat = _make_tiny_material()
    physical = build_physical_gt_mip_chain_phys(mat, device=torch.device("cpu"))
    monkeypatch.setattr(exp011, "load_pbr_material", lambda *a, **k: mat)
    spec = dict(material=mat.name, phase=phase, seed=0, size=32, block="6x6", device="cpu",
                tensor_sha256=hashlib.sha256(mat.tensor.tobytes()).hexdigest(),
                fit_seed=15, test_seed=17, test_uv=256, half_uv=128)
    key = f"{mat.name}_32_s0"
    test = make_random_uv(256, 17, "cpu")[:128]
    if phase == "frozen":
        path = tmp_path / "original_v4.pt"
        state = SCAG2Model(32, 32, mat.num_channels).state_dict()
        torch.save(state, path)
        spec.update(source=str(path), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    for tag in (control, case):
        folder = tmp_path / key / phase / tag
        folder.mkdir(parents=True)
        _, center, alpha = tag.split("_")
        if center == "G2":
            model = SCAG2Model(32, 32, mat.num_channels, variant="V0_G2_Original")
        else:
            model = CenteredSCA8(32, mat.num_channels, center=center, alpha=float(alpha))
        model.eval().requires_grad_(False)
        if phase == "joint":
            torch.save(model.state_dict(), folder / "model.pt")
        else:
            load_backbone(model, state)
        if center != "G2":
            packed = model.pack_modulation()
            (folder / "modulation.bin").write_bytes(packed)
            model.load_modulation_(packed)
        for p in (model.W, model.b):
            p.copy_(p.half().float())
        deploy = dict(precision="deploy")
        for j in (1, 3):
            pred = predict_lod(model, test, j + 0.5, mat)
            gt = sample_gt_lod(physical, test, j + 0.5, mat)
            deploy[f"psnr_{j}_5"] = float(-10 * (pred - gt).square().mean().log10())
        record = dict(spec=dict(spec, center=center, alpha=float(alpha)), rows=[deploy])
        (folder / "result.json").write_text(json.dumps(record), encoding="utf-8")

    args = ["exp011", "--device", "cpu", "--size", "32", "--material", mat.name,
            "--exp010-root", str(tmp_path), "--output", str(tmp_path / "out")]
    if phase == "frozen":
        args.extend(["--case", case])
    assert main(args) == 0
    out = tmp_path / "out" / key / phase / case
    curve = pd.read_csv(out / "curve.csv")
    assert len(curve) == 36 and curve.groupby("model").beta.nunique().max() == 1
    assert (curve[curve.lod % 1 == 0].gain_db == 0).all()
    assert len(pd.read_csv(out / "summary.csv")) == 4
    assert json.loads((out / "run.json").read_text())["fit_seed"] != 17
    d = pd.read_csv(out / "decomposition.csv")
    nparts = d.delta_endpoint_mse_term + d.delta_cross_mse_term + d.delta_nonlinear_remainder
    assert (nparts - d.delta_midpoint_mse).abs().max() < 1e-10
