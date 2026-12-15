"""EXP-011B protocol and CLI checks. No GPU, network, ASTC or private checkpoints."""

import argparse
import hashlib
import io
import json

import pandas as pd
import pytest
import torch

from ntc_lab import exp011, exp011b, exp011b_inputs as inputs
from ntc_lab.cli import main
from ntc_lab.data.pbr import PBR_MATERIAL_SPECS
from ntc_lab.exp008_infra import build_physical_gt_mip_chain_phys
from ntc_lab.exp009_infra import SCAG2Model, make_random_uv, ntc_lab_root
from ntc_lab.exp009_tasks0_1 import _make_tiny_material
from ntc_lab.exp010_model import CenteredSCA8


@pytest.mark.parametrize("model,shared,separate", [
    ("G2", -0.0625, (-0.25, 0.1875)),
    (inputs.CASE, -0.3125, (-0.5625, 0.09375)),
])
def test_policies_from_archived_fit_only(model, shared, separate):
    table = pd.read_csv(ntc_lab_root() / "reports/exp011/fit.csv")
    fit = table[table.model == model]
    assert fit.loc[fit.fit_psnr.idxmax(), "beta"] == shared
    policies = exp011b.policies(shared, fit)
    assert policies == {"linear": (0, 0), "shared": (shared, shared),
                        "independent": separate, "fixed_selective": (-0.3125, 0)}
    flat = fit.assign(fit_1_2=1., fit_3_4=1.)
    assert exp011b.policies(0., flat)["independent"] == (0., 0.)


def test_reproduce_stone_selective_estimate_and_paired_g2():
    curve = pd.read_csv(ntc_lab_root() / "reports/exp011/curve.csv")
    # Shared beta on the first span, native on the second. This reproduces the
    # archived C-SCA8 estimate. G2 here is the matching masked *shared* policy.
    curve.loc[curve.start == 3, ["beta", "gain_db"]] = 0.
    for metric in ("db", "normal_deg"):
        k = "linear_" + metric
        curve.loc[curve.start == 3, "fitted_" + metric] = curve.loc[curve.start == 3, k]
    summary = exp011b.summarize(curve.assign(material="stone_paving070", role="calibration",
                                            strategy="shared").sample(frac=1, random_state=7))
    row = summary[summary.model == inputs.CASE].iloc[0]
    assert row.mean_gain_db == pytest.approx(0.07914013, abs=1e-6)
    assert row.vs_same_g2_db == pytest.approx(0.04592835, abs=1e-6)
    assert row.gain_3_5_db == 0 and row.worst_gain_db == pytest.approx(-0.0705641)
    assert exp011b.transfer_summary(summary).empty


def test_cli_check_recovery_and_no_training_on_complete_inputs(tmp_path, monkeypatch):
    args = ["exp011b", "--device", "cpu", "--exp010-root", str(tmp_path / "models"),
            "--pbr-root", str(tmp_path), "--output", str(tmp_path / "out")]
    calls = []
    monkeypatch.setattr(inputs.exp010, "run", lambda a, **kw: calls.append((a, kw)))
    assert main(args + ["--check"]) == 2
    assert main(args) == 2
    assert not calls and not list(tmp_path.iterdir())
    for name in inputs.MATERIALS:
        proc = tmp_path / "processed_256" / name
        proc.mkdir(parents=True)
        for f in ("tensor.npy", "meta.json"):
            (proc / f).touch()
    for tag in (inputs.CONTROL, inputs.CASE):
        root = tmp_path / "models/stone_paving070_256_s0/joint" / tag
        root.mkdir(parents=True)
        for f in ("model.pt", "result.json", "modulation.bin"):
            (root / f).touch()
    assert main(args + ["--materials", "stone_paving070", "--check"]) == 0
    parser = argparse.ArgumentParser()
    exp011b.add_arguments(parser)
    parsed = parser.parse_args([*args[1:], "--prepare-missing"])
    assert inputs.ensure_inputs(parsed, inputs.MATERIALS)
    assert len(calls) == 1
    train, options = calls[0]
    assert train.materials == "ground_068,metal_plates013"
    assert (train.centers, train.alphas, train.phase) == ("mean", "0.2", "joint")
    assert not train.force and not options["write_report"]
    assert inputs.ensure_inputs(parsed, ["stone_paving070"]) and len(calls) == 1


def test_manifest_covers_all_pbr_inputs():
    assets = json.loads((ntc_lab_root() / "configs/exp011b_assets.json").read_text())
    for name in inputs.MATERIALS:
        expected = {f for f, encoding in PBR_MATERIAL_SPECS[name]["files"].values()}
        assert set(assets[name]["sha256"]) == expected


def test_asset_hash_and_no_overwrite(tmp_path, monkeypatch):
    f = tmp_path / "source.jpg"
    data = b"asset bytes"
    entry = dict(submodule="test", directory="fixture", base_url="https://example.invalid",
                 sha256={f.name: hashlib.sha256(data).hexdigest()})
    monkeypatch.setattr(inputs, "urlopen", lambda *a, **k: io.BytesIO(b"wrong"))
    with pytest.raises(ValueError, match="SHA-256"):
        inputs._restore_image(entry, f)
    assert not f.exists()
    monkeypatch.setattr(inputs, "urlopen", lambda *a, **k: io.BytesIO(data))
    inputs._restore_image(entry, f)
    assert f.read_bytes() == data
    with pytest.raises(FileExistsError):
        inputs._restore_image(entry, f)


def test_cli_both_models_all_policies(tmp_path, monkeypatch):
    def pair(**opts):
        mat = _make_tiny_material()
        mat.name = opts["material"]
        physical = build_physical_gt_mip_chain_phys(mat, device=torch.device("cpu"))
        spec = dict(device="cuda", block="6x6", objective="L3")
        g2 = SCAG2Model(32, 32, 9, variant="V0_G2_Original")
        sca = CenteredSCA8(32, 9, center="mean", alpha=0.2)
        models = {"G2": (g2, dict(spec, center="G2", alpha=0.), {}),
                  inputs.CASE: (sca, dict(spec, center="mean", alpha=0.2), {})}
        return (mat, physical, make_random_uv(48, 1, "cpu"), make_random_uv(64, 2, "cpu"),
                models, dict(material=mat.name))

    monkeypatch.setattr(exp011, "load_pair", pair)
    monkeypatch.setattr(exp011b, "ensure_inputs", lambda *a: True)
    assert main(["exp011b", "--device", "cpu", "--output", str(tmp_path)]) == 0
    curve = pd.read_csv(tmp_path / "curve.csv")
    summary = pd.read_csv(tmp_path / "summary.csv")
    transfer = pd.read_csv(tmp_path / "transfer.csv")
    assert len(curve) == 432 and len(summary) == 24 and len(transfer) == 8
    assert len(pd.read_csv(tmp_path / "fit.csv")) == 390
    assert (transfer.materials == 2).all()
    assert (curve[curve.lod % 1 == 0].gain_db == 0).all()
    assert (curve[curve.strategy == "linear"].gain_db == 0).all()
    fixed = curve[curve.strategy == "fixed_selective"]
    assert (fixed[fixed.start == 1].beta == -0.3125).all()
    assert (fixed[fixed.start == 3].gain_db == 0).all()
    assert (summary[summary.model == "G2"].vs_same_g2_db == 0).all()
    assert (summary[summary.strategy == "fixed_selective"].beta_bytes == 0).all()
    assert [r["role"] for r in json.loads((tmp_path / "run.json").read_text())["runs"]] == [
        "calibration", "transfer", "transfer"]
