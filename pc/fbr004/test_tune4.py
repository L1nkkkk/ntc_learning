"""The tuner has to fail closed and leave the original queue available."""

from types import SimpleNamespace
import pytest
import tune4 as z
from plan3 import signature, put, fit, torch, L, m, np
import pipeline4 as flow


def screen(ratio):
    def window(factor):
        return {
            k: {
                kind: dict(seconds=seconds, weights="1" * 64, loss=0.23)
                for kind, seconds in (("eager", 1.0), ("candidate", 1 / factor))
            }
            for k in z.WINDOWS
        }

    return dict(
        state="ok", parity=z.policy()["parity_steps"], rounds=[window(n) for n in (ratio, ratio, 0.9)]
    )


def long(ratio):
    pairs = {}
    for k in z.FINAL:
        evidence = {name: signature([k, name]) for name in ("trace", "proof", "raw", "mode6", "final")}
        evidence.update(steps=9000, bc_steps=len(z.t.schedule(k)), uv="uv", bc_uv="bc")
        pairs[k] = {
            mode: dict(seconds=v, loop_s=v * 0.8, allocated=99999, evidence=evidence.copy())
            for mode, v in (("eager", 60.0), ("candidate", 60.0 / ratio))
        }
    return dict(state="ok", pairs=pairs)


def patch_clock(monkeypatch):
    monkeypatch.setattr(z.t, "_streams", lambda *args: ("uv", "bc", ()))


def test_activation_requires_real_paired_speed_and_numerics(tmp_path, monkeypatch):
    patch_clock(monkeypatch)
    base = {"c": "identity"}
    arg = SimpleNamespace(action="check", work=tmp_path)

    def launch(arg, spec, stage, k, emit):
        if stage == "profile":
            if k == "graph":
                return screen(1.42)
            if k == "tiles":
                return screen(1.1)
            return z.rejected("cuda_906", k)
        if k == "graph":
            return long(1.0)
        assert k == "tiles"
        return long(1.06)

    monkeypatch.setattr(z, "launch", launch)
    rec = z.qualify(arg, base, lambda _: None)
    assert z.verify(rec, base) == "tiles"
    assert z.hours(rec) == pytest.approx(441 * 60 / 1.06 / 3600)
    assert z.speed(rec["confirmations"]["tiles"]["pairs"], z.FINAL) == pytest.approx(1.06)
    monkeypatch.setattr(z, "launch", lambda *args: pytest.fail("cache not reused"))
    assert z.qualify(arg, base, lambda _: None) == rec
    with pytest.raises(ValueError):
        z.qualify(arg, {"c": "new driver"}, print)
    rec["selected"] = "graph"
    rec["receipt"] = signature({k: v for k, v in rec.items() if k != "receipt"})
    with pytest.raises(ValueError, match="unconfirmed"):
        z.verify(rec, base)


def test_fallback_with_no_qualified_engine(tmp_path, monkeypatch):
    arg = SimpleNamespace(action="smoke", work=tmp_path)
    with pytest.raises(ValueError, match="check"):
        z.qualify(arg, {}, print)
    monkeypatch.setattr(
        z,
        "launch",
        lambda a, s, stage, k, emit: (
            screen(1.005) if k == "graph" else z.rejected("mismatch", "weights")
        ),
    )
    arg.action = "check"
    rec = z.qualify(arg, {}, lambda _: None)
    assert rec["selected"] == "eager" and rec["confirmations"] == {}
    put(tmp_path / "acceleration.json", {**rec, "selected": "tiles"})
    with pytest.raises(ValueError):
        z.qualify(arg, {}, print)


@pytest.mark.parametrize("field", ["uv", "steps", "bc_steps", "trace", "final", "mode6", "raw"])
def test_shortened_or_changed_trajectory_rejected(field, monkeypatch):
    patch_clock(monkeypatch)
    rec = long(1.9)
    rec["pairs"]["sbr_full"]["candidate"]["evidence"][field] = "9" * 64
    with pytest.raises(ValueError):
        z.passed(rec)


def test_live_inputs_and_fresh_adam_are_compared_on_cpu():
    fit.configure("cpu")
    pair = m.init(1701, L)
    x = torch.rand((L.off[-1], 9))
    context = (m.constants("cpu", L), x, z.t._maps("cpu"))
    uv = torch.from_numpy(z.t._template(1701, True)[:4].copy())
    assert z.parity("tiles", pair, context, uv) == 20
    with pytest.raises(z.Different):
        z.same_tensor(torch.tensor([0.0]), torch.tensor([-0.0]), "round off")
    err = RuntimeError("graph capture invalidated")
    err.__cause__ = RuntimeError("cudaErrorStreamCaptureImplicit")
    assert z.classify(err) == "cuda_906"


def test_engine_seal_is_part_of_formal_validation(monkeypatch):
    monkeypatch.setattr(flow.audit, "branches", lambda *a: None)
    rec = dict(
        key="floor-1701",
        physical="p",
        selection=signature({}),
        training={"full": {"fit": {"engine": "tiles"}}},
    )
    spec = dict(materials=dict(floor="p"), acceleration=dict(selected="graph"))
    with pytest.raises(ValueError, match="unapproved"):
        flow.check_case("floor-1701", rec, spec, {})


def test_driver_fault_is_contained_and_cache_checked(tmp_path, monkeypatch):
    import io
    from pathlib import Path

    arg = SimpleNamespace(work=tmp_path, assets=tmp_path)
    spec = {"materials": {"floor": ["test"]}}

    class DriverCrash:
        def __init__(self, cmd, **opts):
            path = Path(cmd[-3])
            put(path.with_suffix(".started"), dict(key=cmd[-2]))
            self.stdout = io.StringIO("testing\n")

        def wait(self):
            return 0xC0000005

    monkeypatch.setattr(z.subprocess, "Popen", DriverCrash)
    rec = z.launch(arg, spec, "profile", "graph", print)
    assert rec["state"] == "driver_exit"
    monkeypatch.setattr(z.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("cache missed"))
    assert z.launch(arg, spec, "profile", "graph", print) == rec
    file = next(tmp_path.glob("qualification/*/profile-graph.json"))
    row = z.read(file)
    row["result"]["state"] = "ok"
    put(file, row)
    with pytest.raises(ValueError, match="changed accelerator trial"):
        z.launch(arg, spec, "profile", "graph", print)


def test_confirmation_alternates_order_and_never_reuses_models(tmp_path, monkeypatch):
    patch_clock(monkeypatch)
    monkeypatch.setattr(z.t, "_initial", lambda *_: None)
    monkeypatch.setattr(z.t, "_template", lambda *_: np.zeros((4, 1, 2)))
    monkeypatch.setattr(z.t, "_maps", lambda *_: None)
    monkeypatch.setattr(m, "constants", lambda *_: None)
    monkeypatch.setattr(m, "init", lambda *_: None)
    monkeypatch.setattr(m, "tensor", lambda *_: None)
    monkeypatch.setattr(fit, "data_device", lambda *_: None)
    monkeypatch.setattr(fit, "sync", lambda *_: None)
    monkeypatch.setattr(z, "parity", lambda *_: None)
    monkeypatch.setattr(z.gc, "collect", lambda: None)
    monkeypatch.setattr(z.torch.cuda, "empty_cache", lambda: None)
    checks = long(1.2)["pairs"]
    calls = []

    def train(folder, key, phys, device, emit, arm, *, engine):
        assert key == "floor-1701" and device == "cuda" and not any(folder.iterdir())
        calls.append((arm, engine))
        (folder / "dummy").touch()
        return None, dict(seconds=1.0, peak_allocated=5)

    monkeypatch.setattr(z.t, "train", train)
    monkeypatch.setattr(z, "evidence", lambda state, log, arm: checks[arm]["eager"]["evidence"])
    times = iter([0, 60, 0, 50, 0, 50, 0, 60, 0, 60, 0, 50])
    monkeypatch.setattr(z, "perf_counter", lambda: next(times))
    result = z.confirm("graph", None, lambda _: None, tmp_path)
    assert z.passed(result)
    assert calls == [
        ("float", "eager"),
        ("float", "graph"),
        ("spread", "graph"),
        ("spread", "eager"),
        ("sbr_full", "eager"),
        ("sbr_full", "graph"),
    ]
    assert not any(tmp_path.iterdir())
