"""Protocol, independence, archive and scheduling tests for FBR-005."""
from copy import deepcopy
import csv
import json
from types import SimpleNamespace
import pytest

import common5 as u
from common5 import m, p, L, np, torch
import pipeline5 as f
import score5 as s
import run_fbr005 as cli


def test_42_new_fits_only():
    plan = s.protocol()
    rows = list(csv.DictReader(s.matrix().decode().splitlines()))
    assert len(rows) == len({(q["arm"], q["material"]) for q in rows}) == 42
    assert [x["arm"] for x in rows[:4]] == ["pure", "ramp05", "ramp05", "pure"]
    assert {x["arm"] for x in rows} == {"pure", "ramp05"}
    assert all((q["steps"], q["seed"], q["batch"]) == ("9000", "1701", "4096") for q in rows)
    assert sum(int(q["steps"]) for q in rows) == 378000
    assert [q["deployed_bytes"] for q in rows[:2]] == ["1398218", "1398290"]
    assert len(plan["eval_lods"]) == 81 and len(plan["train_lods"]) == 21
    assert all(plan["uv"][k]["count"] == 16384 for k in s.SPLITS)
    assert plan == json.loads(json.dumps(plan))
    prior = s.history()
    assert set(prior["materials"]) == set(p.TARGETS)


@pytest.mark.parametrize("arm", u.ARMS)
def test_fractional_reconstruction_and_frozen_controls(arm):
    # Includes off-grid LODs and both sides of every breakpoint, not just training labels.
    rng = np.random.default_rng(592)
    z = rng.normal(size=(11, 4, 4))
    w = rng.normal(size=(9, u.width(arm) + 1))
    grid = np.zeros((L.off[-1], 4), "f4")
    for j, a in enumerate(m.split(grid, L)):
        a[:] = z[j, 0]
    uv = np.array([[0,0], [.5,.5], [1.25,-1], [-.00001,1.01]])
    z = np.stack([m.sample(field, uv) for field in m.split(grid, L)])
    ref = u.endpoints5(grid, w, uv, arm)
    fitted = u.forward5(torch.from_numpy(z), torch.from_numpy(w), arm).numpy()
    assert np.allclose(fitted, ref, atol=1e-12)
    lam = np.r_[np.arange(81)/8, rng.random(512)*10,
                *(np.arange(1,10)+d for d in (-1/4096, 1/4096))]
    table = u.coefficients(arm, lam)
    latent = np.einsum("lcf,fnc->lnc", table, np.tile(z, (1,1,u.width(arm)//4)))
    assert np.allclose(latent @ w[:, :-1].T + w[:, -1], u.c.interpolate(ref, lam), atol=1e-12)
    if arm == "ramp05":
        assert np.allclose(latent[28,:,:4], .5*(z[3]-z[5]))
        assert np.allclose(latent[28,:,4:], .5*(z[4]+z[5]))
        assert np.all(latent[lam>=6,:,:4] == 0)
        controls = s.frozen_variants(grid, w, uv)
        assert np.array_equal(controls["remove_near"][3:], ref[3:])
        assert np.allclose(controls["tie_projections"][3:], controls["main_only"][3:])
        assert np.allclose(controls["main_only"], z @ w[:,:4].T + w[:,8])


def test_mse_pooling_and_paired_sign():
    def one(x, y):
        def chart(e):
            return {"refit": [[float(-10*np.log10(e)),e,1.,.1,.1,.1,.1] for _ in range(81)]}
        return dict(curves={"holdA":chart(x), "holdB":chart(y)})
    data = {"floor":{"arms":{"pure":one(.1,.01), "ramp05":one(.01,.01)}}}
    result = s.paired(data)["equal_material_mean"]
    assert result["pure"]["q35"] == pytest.approx(-10*np.log10(.055))
    assert result["ramp_minus_pure"]["q35"] == pytest.approx(20+10*np.log10(.055))
    assert result["pure"]["q02"] == pytest.approx(result["pure"]["far"])
    with pytest.raises(ValueError):
        s.verify_curves("pure", data["floor"]["arms"]["pure"]["curves"])


def test_platform_disallows_mixed_evidence():
    spec = deepcopy(s.history())
    spec["protocol"] = u.signature(s.protocol())
    spec["acceleration"] = dict(engine="graph", pairs={a:[dict(graph=1.,eager=2.)]*3 for a in u.ARMS},
                                exact_steps=4, window_steps=32, ratio=2.)
    f.verify_platform(spec)
    for k,v in [("gpu","other"), ("os","Linux"), ("protocol","wrong"), ("materials",{})]:
        with pytest.raises(ValueError):
            f.verify_platform(dict(spec,**{k:v}))
    spec["acceleration"]["engine"] = "eager"
    with pytest.raises(ValueError):
        f.verify_platform(spec)
    spec["acceleration"] = dict(engine="eager", fallback=1, log_sha="0"*64)
    f.verify_platform(spec)


def test_isolated_failure_and_resume(monkeypatch, tmp_path):
    monkeypatch.setattr(cli.subprocess, "run", lambda *a,**k: SimpleNamespace(returncode=1))
    pilot = cli.run_pilot(tmp_path, tmp_path, lambda line: None)
    assert pilot["engine"] == "eager" and pilot["fallback"] == 1
    cfg = SimpleNamespace(work=tmp_path)
    def failed(*args):
        raise ValueError("bad GPU")
    monkeypatch.setattr(cli, "verify_probe", failed)
    cli.early_probe(cfg, tmp_path, {}, lambda line: None)
    assert "bad GPU" in (tmp_path/"probe_failure.log").read_text()
    path = tmp_path/"session.json"
    f.bind(path, dict(arch="pure"))
    with pytest.raises(ValueError):
        f.bind(path, dict(arch="ramp05"))


def test_archives_reject_changes_and_partial_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "QUALITY", tmp_path)
    digest = f.write_piece(tmp_path, "floor", {"arm":"pure"})
    doc = f.receipt(dict(phase="quality", protocol=s.protocol(), parts={"floor":digest}))
    f.frozen(tmp_path/"manifest.json", doc)
    assert f._sealed(tmp_path, "quality") == doc
    with pytest.raises(ValueError, match="missing cases"):
        f.verify_quality()
    with pytest.raises(ValueError):
        f.write_piece(tmp_path, "floor", {"arm":"ramp05"})
    (tmp_path/"floor.json.gz").write_bytes(b"corruption")
    with pytest.raises(ValueError):
        f.load_piece(tmp_path, "floor", digest)
    (tmp_path/"foreign.log").touch()
    with pytest.raises(ValueError):
        f._sealed(tmp_path,"quality")


def test_sealed_queue_only_verifies(tmp_path, monkeypatch):
    for field in ("QUALITY","BENCH"):
        folder = tmp_path / field
        folder.mkdir()
        (folder / "manifest.json").touch()
        monkeypatch.setattr(f, field, folder)
    calls = []
    monkeypatch.setattr(cli, "verify", lambda emit, flag: calls.append(flag))
    cli.execute(SimpleNamespace(action="all"), print)
    assert calls == [True]
