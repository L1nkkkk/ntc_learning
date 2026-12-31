"""No CUDA required. CUDA parity runs in the isolated qualification process."""

import pytest

from common5 import L, SHA, coefficients, m, np, p, signature, torch, weights
import learn5 as t


@pytest.fixture(scope="module")
def phys5():
    rng = np.random.default_rng(436)
    return [rng.random((n, n, 9), dtype=np.float32) for n in L.dims]


def test_stream_and_budget():
    assert t._counts(False) == (1024, 1024, 2048, 4904)
    assert sum(t._counts(False)) == 9000
    assert L.batch == 4096 and t.SEED == 1701
    assert np.isclose(weights().sum(), 1.1)
    short = t._batches(True)
    assert short.shape == (8, 4096, 2) and not short.flags.writeable
    assert t._uv_identity(True)[0] == SHA(short)
    for phase in (0, 1):
        assert np.array_equal(short[2*phase:2*phase+2], m.stream(1701, phase == 0, 2, L))
    assert t._rates(0, 0, 1024) == (0.004, 0.002)
    assert np.allclose(t._rates(3, 4903, 4904), (0.0001, 0.00005))


@pytest.mark.parametrize("arm", t.ARMS)
def test_physical_truth_and_training_loss(arm, phys5):
    # A non-unit half-level target must be filtered in the physical domain first.
    sample = m.points(4, 671)
    st = m.stencils(torch.from_numpy(sample), m.constants("cpu", L))
    target = m.target(p.fit.data_device(phys5, "cpu"), st)
    source = np.stack([m.sample(level, sample) for level in phys5])
    expected = []
    for i in range(21):
        x = 0.5 * (source[i//2] + source[(i+1)//2])
        expected.append(m.encode(x))
    assert np.allclose(expected, target.numpy(), atol=2e-6)
    # Independent floating oracle at 21 LODs, using the actual continuous address.
    table = coefficients(arm, np.arange(21) / 2)
    rng = np.random.default_rng(5467)
    z = rng.standard_normal((11, len(sample), 4))
    w = rng.standard_normal((9, table.shape[1] + 1))
    f = np.einsum("tcl,lnc->tnc", table, np.tile(z, (1, 1, table.shape[1] // 4)))
    loss = ((f @ w[:, :-1].T + w[:, -1] - expected)**2).mean((1, 2))
    actual = t._mse(torch.from_numpy(z), torch.from_numpy(w), arm, target).numpy()
    assert np.allclose(loss, actual, rtol=2e-6)
    assert np.isclose(weights() @ actual, 0.2*loss[0] + 0.4*loss[::2].mean()
                      + 0.4*loss[1::2].mean() + 0.1*loss[12], rtol=2e-6)


def test_gradient_diagnostics_merge_repeated_texels(phys5):
    # Dense backward includes wrap, repeated 1x1 taps and overlapping F4 terms.
    p.fit.configure("cpu")
    context = t._context(phys5, "cpu")
    params = t._parameters(m.init(1701, L), "cpu")
    snapshot = t._probe(params, context, "ramp05", 0)
    assert all(v.grad is None for v in params)
    points = m.tensor(m.points(64, t.PROBE_SEED), "cpu")
    t._backward(params, points, context, "ramp05")
    layers = m.split(params[0].grad.numpy(), L)
    for layer, record in zip(layers, snapshot["layers"], strict=True):
        assert record["l2"] > 0
        assert np.isclose(record["l2"], np.linalg.norm(layer.astype(float)), rtol=1e-5, atol=1e-9)
    f4 = snapshot["layers"][4]
    assert f4["by_lod"][0] > 0 and f4["by_lod"][8] > 0 and f4["by_lod"][10] == 0
    assert any(a == 0 and b == 4 for a, b, _ in f4["cosine"])
    assert len(snapshot["layers"][-1]["cosine"]) == 1


def test_restore_adam_in_the_middle_of_a_stage(phys5, tmp_path):
    p.fit.configure("cpu")
    context = t._context(phys5, "cpu")
    params = t._parameters(m.init(1701, L), "cpu")
    uv = m.tensor(t._batches(True)[:2].copy(), "cpu")
    base = t._Stepper(params, "ramp05", context, "eager")
    base.step(uv[0], 3, 1023, 4904)
    path = tmp_path / "check.pt"
    t.old._save(path, dict(identity="fit", params=[q.detach() for q in params],
                          adam=base.optim.state_dict()))
    st = t.old._load(path, "fit")
    restored = t._Stepper([q.requires_grad_() for q in st["params"]], "ramp05", context, "eager")
    restored.optim.load_state_dict(st["adam"])
    assert t._same(base.step(uv[1], 3, 1024, 4904), restored.step(uv[1], 3, 1024, 4904))
    for x, y in zip(base.params, restored.params, strict=True):
        assert t._same(x, y) and t._same(x.grad, y.grad)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert t._same(base.optim.state[x][key], restored.optim.state[y][key])


def test_full_smoke_interruption_and_sealed_records(phys5, tmp_path):
    def run(where, emit=lambda s: None):
        return t.train(tmp_path / where, "ramp05", phys5, "cpu", "eager", True, emit)

    def interrupt(msg):
        if "current=6/8" in msg:
            raise InterruptedError()

    with pytest.raises(InterruptedError):
        run("resumed", interrupt)
    with pytest.raises(ValueError, match="incompatible"):
        t.train(tmp_path / "resumed", "pure", phys5, "cpu", "eager", True)
    result, head, log = run("resumed")
    assert head.shape == (9, 9) and result.shape == (L.off[-1], 4)
    assert log["final"] == p.fit.fingerprint(result, head)
    direct = run("direct")[2]
    assert direct["probes"] == log["probes"] and direct["final"] == log["final"]
    assert [q["trace"] for q in direct["stages"]] == [q["trace"] for q in log["stages"]]
    assert run("resumed")[2] == log
    log["probes"][-1]["layers"][4]["by_lod"].clear()
    log["seal"] = signature({k: v for k, v in log.items() if k != "seal"})
    with pytest.raises(ValueError, match="diagnostic"):
        t.verify_log(log, "ramp05", True)
    with (tmp_path / "resumed" / "end.npz").open("ab") as file:
        file.write(b"extra")
    with pytest.raises(ValueError, match="changed"):
        run("resumed")


def test_unsupported_engine_rejected():
    assert t.qualify(None, "cpu") == {"engine": "eager"}
    with pytest.raises(ValueError, match="requires CUDA"):
        t._Stepper([torch.zeros(5)], "pure", None, "graph")
