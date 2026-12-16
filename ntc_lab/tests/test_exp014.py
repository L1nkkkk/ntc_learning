"""EXP-014. Set NTC_EXP014_GL_TEST=1 for the dual-format driver integration run."""

from __future__ import annotations

from argparse import Namespace
from collections import Counter
from itertools import permutations
import json
import os

import numpy as np
import pytest
import torch

from ntc_lab import exp014
from ntc_lab.exp008_infra import build_physical_gt_mip_chain_phys
from ntc_lab.exp009_tasks0_1 import _make_tiny_material
from ntc_lab.exp010_train import train_joint
from ntc_lab.exp011b_inputs import CONTROL as G2_DIR, MATERIALS
from ntc_lab.exp012_data import digest
from ntc_lab.exp014_bench import CONTROL, PRESSURE, TRAINED, conditions, orders, protocol
from ntc_lab.exp014_data import chain_bytes, verify
from ntc_lab.exp014_gl import ASTC, LODS, Device
from ntc_lab.exp014_models import ROOT, Candidate, _prior, budget, make_model


@pytest.mark.parametrize("name", ["D1", "D1_bias"])
def test_fixed_roles_merged_equivalence_and_gradient_support(name):
    m = make_model(name, 32, 10)
    if name == "D1_bias":
        with torch.no_grad():
            m.b_indep.uniform_(-.5, .5)
    uv = torch.rand(32, 2)
    for level in range(6):
        assert m.branch_indices(level) == (level + level % 2, level + 1 - level % 2)
    for lod in LODS:
        merged = m.decode_continuous_lod_raw(uv, lod)
        independent = m.decode_continuous_lod_raw(uv, lod, use_merged_fast_path=False)
        torch.testing.assert_close(merged, independent, rtol=1e-5, atol=1e-6)
    for lod, support in ((0., {0, 1}), (.5, {0, 1, 2}), (1.5, {1, 2, 3}), (4.5, {4, 5})):
        m.zero_grad(set_to_none=True)
        m.decode_continuous_lod_raw(uv, lod).sum().backward()
        assert {i for i, g in enumerate(m.grids) if g.grad is not None and g.grad.abs().sum()} == support


def test_deployment_bytes_and_astc_edge_blocks():
    for n in (9, 10):
        for label, params in (("B0", 18*n), ("G2", 18*n), ("G2_beta", 18*n+4),
                              ("D1", 18*n), ("D1_bias", 34*n)):
            model = make_model(label.removesuffix("_beta"), 256, n)
            assert Candidate(label, model).params_bytes == params
    assert chain_bytes(256, ASTC) == 40096
    assert chain_bytes(4096, ASTC) == 9961536
    assert chain_bytes(4096, ASTC) + chain_bytes(2048, ASTC) == 12459248
    assert chain_bytes(256, "bc7_reencoded") == 87408
    assert chain_bytes(256, "rgba8") == 349524


def test_order_balances_every_position_and_predecessor():
    for suite, cases in (("trained", TRAINED), ("working_set", CONTROL)):
        params = MATERIALS[0], "bc7_reencoded", (suite, 1920, 1080, "ramp", 4096)
        schedule = orders(*params)
        assert orders(*params) == schedule
        assert len(schedule) == protocol(False)["repeats"][suite]
        assert all(set(row) == set(cases) for row in schedule)
        for col in zip(*schedule):
            assert Counter(col) == {case: 2 for case in cases}
        adjacent = Counter(pair for row in schedule for pair in zip(row, row[1:]))
        assert adjacent == {pair: 2 for pair in permutations(cases, 2)}


def test_013_pressure_coverage_and_table_sizes():
    p = protocol(False)
    archive = json.loads((ROOT / "reports/exp012/data/run.json").read_text(encoding="utf-8"))
    for scene in PRESSURE:
        assert p["scenes"][scene] == archive["protocol"]["scenes"][scene]
    jobs = [job for mat in MATERIALS for job in conditions(p, mat)]
    assert len(jobs) == 142
    assert {job[3] for job in jobs if job[4] == 4096 and job[2] == 1080} == set(PRESSURE)
    assert sum(len(row) for job in jobs for row in orders("m", "f", job)) == 7716
    assert len(LODS) == 41 and set(archive["protocol"]["lods"]) <= set(LODS)


def test_only_matching_old_checkpoints_are_reused(tmp_path):
    args = Namespace(exp012_root=tmp_path / "12", exp010_root=tmp_path / "10")
    info = json.loads((ROOT / "reports/exp012/data/run.json").read_text(encoding="utf-8"))
    spec = info["materials"][MATERIALS[0]]["settings"]
    assert spec == dict(budget(False), material=MATERIALS[0], tensor_sha256=spec["tensor_sha256"])
    b = args.exp012_root / MATERIALS[0] / "B0"
    b.mkdir(parents=True)
    torch.save(dict(spec=dict(spec, schema=1, backbone="B0"), model={}, stages=[]), b / "trained.pt")
    g = args.exp010_root / f"{MATERIALS[0]}_256_s0" / "joint" / G2_DIR
    g.mkdir(parents=True)
    torch.save({}, g / "model.pt")
    prior = dict(spec, phase="joint", center="G2", objective="L3", alpha=0.)
    (g / "result.json").write_text(json.dumps(dict(spec=prior, stages=[])))
    for label, origin in (("B0", "EXP-012"), ("G2", "EXP-010")):
        assert _prior(args, spec, label)[2] == origin
        assert _prior(args, dict(spec, tensor_sha256="other"), label) is None
        assert _prior(args, dict(spec, seed=1), label) is None


def test_resume_after_blocks_preserves_bias_and_weights(tmp_path):
    from ntc_lab.codecs.astc_codec import find_astcenc_executable
    try:
        find_astcenc_executable()
    except FileNotFoundError:
        pytest.skip("astcenc required")
    mat = _make_tiny_material(32)
    physical = build_physical_gt_mip_chain_phys(mat, device=torch.device("cpu"))
    opts = budget(True)
    params = {k: opts[k] for k in ("seed", "train", "joint", "quality", "device")}
    params["cache_dir"] = tmp_path / "astc"
    baseline = make_model("D1_bias", 32, 9)
    train_joint(baseline, mat, physical, **params)
    resume = tmp_path / "resume.pt"

    def pause(msg):
        if "blocks_1 complete" in msg:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train_joint(make_model("D1_bias", 32, 9), mat, physical, **params, resume_path=resume, progress=pause)
    m = make_model("D1_bias", 32, 9)
    stages = train_joint(m, mat, physical, **params, resume_path=resume)
    assert len(stages) == 5
    for name, value in baseline.state_dict().items():
        torch.testing.assert_close(m.state_dict()[name], value, rtol=0, atol=0)


def test_cached_segment_fingerprint(tmp_path):
    path = tmp_path / "part.json"
    original = dict(segment=dict(key="name"), data=[1, 2, 3])
    exp014.segment(path, "name", False, lambda: original)
    assert exp014.segment(path, "name", False, lambda: pytest.fail("cache miss")) == original
    obj = json.loads(path.read_text())
    obj["record"]["data"][1] += 1
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="Invalid segment"):
        exp014.segment(path, "name", False, lambda: original)
    assert exp014.segment(path, "name", True, lambda: original) == original


@pytest.mark.skipif(os.getenv("NTC_EXP014_GL_TEST") != "1", reason="needs GL and astcenc")
def test_no_native_astc_quality_only_and_strict_validation(tmp_path, monkeypatch):
    import csv

    class WithoutASTC(Device):
        def __init__(self, *, smoke):
            super().__init__(smoke=smoke)
            self.info["formats"] = ["rgba8", "bc7_reencoded"]
            self.info["astc_skip"] = "test without native ASTC"

    monkeypatch.setattr(exp014, "Device", WithoutASTC)
    dest = tmp_path / "never-publish"
    assert exp014.foreground(["smoke", "--work", str(tmp_path), "--output", str(dest)]) == 0
    root = tmp_path / "smoke/validated"
    assert not dest.exists()
    assert verify(root, smoke=True) == dict(models=15, quality=615, timings=3916)
    with pytest.raises(ValueError):
        verify(root)
    with (root / "quality.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["format"] == ASTC]
    assert len(rows) == 205
    assert all(r["backend"] == "astcenc_reference" and not r["mae"] for r in rows)
    assert np.isfinite([float(r["psnr"]) for r in rows]).all()
    path = root / "timings.csv"
    contents = path.read_text()
    assert ASTC not in contents
    path.write_text(contents.replace("rgba8", ASTC, 1))
    with pytest.raises(ValueError, match="checksum"):
        verify(root, smoke=True)
    manifest = root / "manifest.json"
    obj = json.loads(manifest.read_text())
    obj["sha256"][path.name] = digest(path)
    manifest.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="timing case"):
        verify(root, smoke=True)
