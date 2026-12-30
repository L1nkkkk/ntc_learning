"""A true dense oracle, including aliasing near wrap and multiple replay inputs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import numpy as np
import pytest
from plan3 import L, m, fit
import accelerate4 as a
import timing4 as t


def test_sparse_mode6_identical_taps_and_gradient():
    fit.configure("cpu")
    g, _ = m.init(1701, L)
    grid = torch.from_numpy(g).requires_grad_()
    uv = torch.rand((L.batch, 2), generator=torch.Generator().manual_seed(901))
    uv[:8] = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 1.0],
            [0.125, 0.5],
            [-1.0, 2.0],
            [1.2, -0.3],
            [0.999999, 0.001],
            [0.125, 0.5],
            [4 / 1024, 4 / 1024],
        ]
    )
    st = m.stencils(uv, m.constants("cpu", L))
    maps = t._maps("cpu")
    sparse = a.Tiles(maps)
    assert sparse.suffix.numel() + sparse.taps.numel() * 16 < maps[0].numel() / 2
    dense = t._mode6(grid, maps)[0]
    assert torch.equal(sparse.decode(grid, st[0]), dense.index_select(0, st[0].reshape(-1)))
    x = a.samples(grid, st, maps, None)
    grad = torch.autograd.grad(x.square().sum(), grid)[0]
    y = a.samples(grid, st, maps, sparse)
    other = torch.autograd.grad(y.square().sum(), grid)[0]
    assert torch.equal(x, y) and torch.equal(grad, other)
    assert not torch.equal(x, a.samples(grid, st, None, None))


def test_paired_1k_sbr_resume_matches_dense():
    phys = [np.random.default_rng(n).random((n, n, 9), dtype="f4") for n in L.dims]
    with TemporaryDirectory() as tmp:

        def attempt(folder, mode, emit=lambda msg: None):
            return t.train(
                Path(tmp) / folder, "floor-1701", phys, "cpu", emit, "sbr_full", True, engine=mode
            )[1]

        def stop(msg):
            if "current=8/16" in msg:
                raise InterruptedError()

        with pytest.raises(InterruptedError):
            attempt("a", "tiles", stop)
        with pytest.raises(ValueError, match="incompatible"):
            attempt("a", "eager")
        faster = attempt("a", "tiles")
        selfcheck = attempt("b", "eager")
        assert faster["engine"] == "tiles" and faster["identity"] != selfcheck["identity"]
        assert faster["proof"] == selfcheck["proof"]
        for x, y in zip(faster["stages"], selfcheck["stages"], strict=True):
            assert (x["initial"], x["trace"], x["final"]) == (y["initial"], y["trace"], y["final"])
        with pytest.raises(ValueError):
            attempt("a", "eager")


def test_reject_unknown_engine_and_cpu_graph():
    model = m.Model(*m.init(1701, L), "cpu", False, L)
    with pytest.raises(ValueError, match="unknown"):
        a.optimizer(model, "magic")
    opt = a.optimizer(model, "eager")
    with pytest.raises(ValueError, match="requires CUDA"):
        a.Stepper(model, opt, None, torch.ones(1), 0, False, None, "graph")
