"""Small independent BC7 checks with the real compressor, rotations and decoder."""
import copy
import json
from types import SimpleNamespace

import pytest

import common5
import deploy5 as d
from common5 import c, m, np, torch


@pytest.mark.parametrize("side", (1, 2, 4, 8, 16, 64))
def test_periodic_colour_stencils(side):
    uv = np.vstack((m.points(12, 17), [[0, 1], [1, 0], [-0.1, 0.99], [0.5, 0.5]])).astype("f4")
    img = np.random.default_rng(4).normal(size=(side, side, 4))
    values = np.zeros((len(uv), 4))
    for rows, blocks, taps, wt in d._groups(uv, side):
        assert len(rows) == len(set(rows))
        reference = taps // side // 4 * max(1, side // 4) + taps % side // 4
        assert ((reference == blocks[:, None]) | (wt == 0)).all()
        values[rows] += (img.reshape(-1, 4)[taps] * wt[..., None]).sum(1)
    np.testing.assert_allclose(values, m.sample(img, uv), atol=5e-6)


@pytest.fixture
def small(monkeypatch):
    # Both architectures keep 11 levels, with tiny grids for exhaustive CPU tests.
    dims = (16, 8, 8, 8, 8, 8, 8, 8, 4, 2, 1)
    sizes = tuple(16*((n+3)//4)**2 for n in dims)
    layout = SimpleNamespace(
        dims=dims, off=np.cumsum([0] + [n*n for n in dims]), sizes=sizes, chain=sum(sizes)
    )
    monkeypatch.setattr(common5, "L", layout)
    monkeypatch.setattr(d, "L", layout)
    return layout


def _head(rng, arm):
    w = rng.normal(0, 0.18, (9, 5 if arm == "pure" else 9)).astype("f4")
    w[:, -1] = [0.5, 0.45, 0.54, 0.48, 0.51, 0.92, 0.3, 0.4, 0.8]
    return w


@pytest.mark.parametrize("arm", ("pure", "ramp05"))
def test_f4_all_blocks_vs_independent_exhaustive_rescore(arm, small):
    # Directly filter and shade the entire frame 5 times for each edited block.
    # F4 participates in both branches in Ramp05 and can have negative weight.
    rng = np.random.default_rng(10)
    w = _head(rng, arm).astype("<f2").astype(float)
    base = rng.uniform(-0.15, 0.15, (small.off[-1], 4))
    uv = np.vstack((m.points(11, 7), [[0, 0], [1, 1], [0.5, 0.5]])).astype("f4")
    bank = d._bank(rng.integers(0, 256, (8, 8, 4), dtype="u1"))
    truth = rng.uniform(0.1, 0.9, (len(uv), 21, 9))
    importance = common5.weights()

    def prediction(words):
        grid = base.copy()
        block = c.decompress(words.tobytes(), 8)
        m.split(grid, small)[4][:] = (block.astype(float) - 127.5) / 256
        y = common5.endpoints5(grid, w, uv, arm)
        return c.interpolate(y, np.arange(21) / 2).transpose(1, 0, 2)

    words = bank[0].copy()
    raw = torch.tensor(prediction(words), dtype=torch.float32)
    stream, stats = d._one_level(arm, 4, bank, uv, raw, torch.tensor(truth).float(),
                                 w, torch.tensor(importance).float())
    assert stats["lods"] == (np.arange(10)/2).tolist() if arm == "ramp05" else stats["lods"] == [3.5, 4, 4.5]
    for j in (0, 3, 1, 2):
        cost = []
        for b in bank:
            words[j] = b[j]
            err = (m.post(prediction(words)) - truth)**2
            cost.append((err.sum(2) + err[..., 3:6].sum(2)).mean(0) @ importance)
        words[j] = bank[np.argmin(cost), j]
    assert words.tobytes() == stream
    np.testing.assert_allclose(raw.numpy(), prediction(words), atol=1e-6)


@pytest.mark.parametrize("arm", ("pure", "ramp05"))
def test_exports_and_tamper_detection(arm, small):
    rng = np.random.default_rng(22)
    grid = rng.uniform(-0.35, 0.35, (small.off[-1], 4)).astype("f4")
    w = _head(rng, arm)
    phys = [rng.uniform(0.01, 0.98, (n, n, 9)).astype("f4") for n in small.dims]
    out, log = d.deploy(arm, grid, w, phys, "cpu", True)
    d.verify_log(json.loads(json.dumps(log)), arm, True)
    direct = b"".join(c.compress(c.u8(z)) for z in m.split(grid, small))
    assert direct + w.astype("<f2").tobytes() == out["direct"]
    assert out["direct"][small.chain:] == out["selected"][small.chain:]
    assert out["selected"][:small.chain] == out["refit"][:small.chain]
    assert all(v["covered"] == v["blocks"] for v in log["selection"]["levels"])
    assert log["selection"]["after"] <= log["selection"]["before"] + 1e-8
    for corrupt in ("chain", "coverage", "route", "identity", "budget"):
        report = copy.deepcopy(log)
        if corrupt == "chain":
            report["outputs"]["refit"]["levels"][3] = "a" * 64
        elif corrupt == "coverage":
            report["selection"]["levels"][2]["covered"] = 0
        elif corrupt == "route":
            report["selection"]["levels"][6]["lods"].pop()
        elif corrupt == "identity":
            report["smoke"] = False
        else:
            report["refit"]["steps"] += 1
        with pytest.raises(ValueError):
            d.verify_log(report, arm, True)
