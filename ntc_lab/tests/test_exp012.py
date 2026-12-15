"""Unit coverage without a GPU. Set NTC_EXP012_GL_TEST=1 for a real GL smoke run."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from ntc_lab.exp008_infra import DualTexMultiscaleFNTCModel, build_physical_gt_mip_chain_phys
from ntc_lab.exp009_infra import ntc_lab_root
from ntc_lab.exp009_tasks0_1 import _make_tiny_material
from ntc_lab.exp010_model import CenteredSCA8
from ntc_lab.exp010_train import train_joint
from ntc_lab.exp011b_inputs import MATERIALS
from ntc_lab.exp012_bench import LODS, SCENES, check_error, plan, protocol
from ntc_lab.exp012_data import digest, verify
from ntc_lab.exp012_gl import GL, encode
from ntc_lab.exp012_models import DualL3, Variant


def dual():
    return DualL3(32, 32, 9, (32, 32), (16, 16), seed=4)


def test_b0_l3_adapter_preserves_dual_lod_clamp_and_gradients():
    model = dual()
    baseline = DualTexMultiscaleFNTCModel(32, 32, 9, (32, 32), (16, 16), seed=4)
    uv = torch.rand(48, 2)
    eff = model._effective_grids()
    for lod in (0., .5, 1., 1.5, 3.75, 5.):
        pred = model.decode_continuous_lod_raw(uv, lod, eff_grids=eff)
        torch.testing.assert_close(pred, baseline.decode_continuous_lod_raw(uv, lod))
        if lod == int(lod):
            torch.testing.assert_close(pred, model.decode_integer_lod_raw(uv, int(lod), eff_grids=eff))
    model.decode_continuous_lod_raw(uv, 1.5, eff_grids=eff).mean().backward()
    for p in (model.pyr0[1], model.pyr0[2], model.pyr1[0], model.pyr1[1]):
        assert p.grad.abs().sum() > 0


def test_cross_only_and_exact_endpoints():
    m = CenteredSCA8(32, 10, center="mean", alpha=.2)
    v = Variant("CSCA8_beta", m, (-.5, .25))
    assert v.params_bytes == 180 + 16 + 4
    assert v.adjusted_lod(1.5) == 1.375
    assert v.adjusted_lod(3.5) == 3.5625
    for lod in (0, .5, 1, 2, 2.75, 3, 4, 4.5, 5.5):
        assert v.adjusted_lod(lod) == lod
    assert len(LODS) == 23


def test_paired_scenarios_and_counts():
    opts = protocol(False)
    for w, _ in opts["resolutions"]:
        x = np.arange(w)
        for k in (1, 2, 3):
            a, b = SCENES[f"tiled_{k*25}"], SCENES[f"mixed_{k*25}"]
            assert a[2] == b[2] == k
            tiled, mixed = ((x >> 3) & 3) < k, (x & 3) < k
            assert tiled.sum() == mixed.sum() == w*k//4
            assert np.all(np.ptp(tiled.astype(int).reshape(-1, 8), axis=1) == 0)
            assert np.all(np.ptp(mixed.astype(int).reshape(-1, 8), axis=1) == 1)
    assert sum(len(job[-1])*opts["repeats"] for mat in MATERIALS
               for fmt in ("rgba8", "bc7_reencoded") for job in plan(opts, mat, fmt)) == 11506


def test_nonfinite_metrics_and_invalid_timers_rejected():
    for mae, p99 in ((float("nan"), 0), (0, float("inf")), (.01, .02), (0, .05)):
        with pytest.raises(ValueError):
            check_error(mae, p99)
    gpu = object.__new__(GL)
    gpu.info = {"timestamp_bits": 32}
    gpu.timestamp = lambda i: [2**32 - 20, 10][i]
    assert gpu.elapsed(0) == 30
    gpu.timestamp = lambda i: 0
    with pytest.raises(RuntimeError):
        gpu.elapsed(0)


def test_bc7_alpha_and_small_mips():
    pytest.importorskip("ispc_texcomp")
    decoder = pytest.importorskip("texture2ddecoder")
    for side in (1, 2, 4, 8):
        x = np.full((side, side, 4), [11, 120, 235, 47], dtype=np.uint8)
        buf = encode(x, "bc7_reencoded")
        assert len(buf) == 16*((side+3)//4)**2
        first = np.frombuffer(decoder.decode_bc7(buf, side, side), np.uint8)[:4]
        np.testing.assert_allclose(first, [235, 120, 11, 47], atol=3)


def test_dual_checkpoint_during_refit_restores_both_pyramids(tmp_path):
    from ntc_lab.codecs.astc_codec import find_astcenc_executable
    try:
        find_astcenc_executable()
    except FileNotFoundError:
        pytest.skip("needs astcenc")
    mat = _make_tiny_material(32)
    physical = build_physical_gt_mip_chain_phys(mat, device=torch.device("cpu"))
    params = dict(train=dict(steps=4, samples_per_step=512), device="cpu", seed=4,
                  joint=dict(objective="L3", lambda_delta=.5, alt_rounds=1, refit_steps=2),
                  quality="fastest", cache_dir=tmp_path / "cache")
    a, b = dual(), dual()
    train_joint(a, mat, physical, **params)
    path = tmp_path / "resume.pt"

    def pause(msg):
        if "refit_0 saved step" in msg:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train_joint(dual(), mat, physical, **params, resume_path=path, progress=pause)
    assert path.exists()
    trace = train_joint(b, mat, physical, **params, resume_path=path)
    assert trace[-1]["stage"] == "refit_1"
    for key, t in a.state_dict().items():
        torch.testing.assert_close(t, b.state_dict()[key], rtol=0, atol=0)


def test_new_launcher_isolated_from_exp011b(tmp_path):
    for f in ("run_exp011b.py", "run_exp012.py"):
        shutil.copyfile(ntc_lab_root() / f, tmp_path / f)
    pkg = tmp_path / "ntc_lab"
    pkg.mkdir()
    (pkg / "__init__.py").touch()
    (pkg / "exp012.py").write_text("""
def add_arguments(p):
    p.add_argument('--device')
    p.add_argument('--output')
    p.add_argument('--prepare-missing', action='store_true')
def run(a):
    assert a.device == 'cuda' and a.prepare_missing and a.output == 'reports/exp012'
    return 0
""", encoding="utf-8")
    def command(action):
        return subprocess.check_output([sys.executable, "run_exp012.py", action],
                                       cwd=tmp_path, text=True, timeout=8)
    command("start")
    for _ in range(20):
        if "EXP-012 completed" in command("status"):
            break
        time.sleep(.1)
    else:
        pytest.fail("Worker did not complete")
    assert not (tmp_path / "runs/exp011b_job").exists()


@pytest.mark.skipif(os.getenv("NTC_EXP012_GL_TEST") != "1", reason="requires GL 4.3 and astcenc")
def test_gl_smoke_integrity_and_resume(tmp_path, monkeypatch):
    from ntc_lab import exp012
    argv = ["smoke", "--work", str(tmp_path), "--output", str(tmp_path / "reports")]
    assert exp012.foreground(argv) == 0
    assert not (tmp_path / "reports").exists()
    folder = tmp_path / "smoke/validated"
    assert verify(folder, smoke=True)["timings"] >= 492
    with pytest.raises(ValueError, match="smoke"):
        verify(folder)
    monkeypatch.setattr(exp012, "collect", lambda *a: pytest.fail("did not reuse timing segment"))
    assert exp012.foreground(argv) == 0
    times = folder / "timings.csv"
    lines = times.read_text(encoding="utf-8").splitlines()
    lines[2] = lines[1]
    times.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        verify(folder, smoke=True)
    manifest = folder / "manifest.json"
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    meta["sha256"][times.name] = digest(times)
    manifest.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        verify(folder, smoke=True)
