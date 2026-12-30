"""Schedule pairing, exact BC7 bytes, journal integrity and 1K numerical controls."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

import timing4 as t
from plan3 import L, fit, m, np, torch
import training3


@pytest.mark.parametrize("smoke,n,k", [(False, 9000, 128), (True, 16, 4)])
def test_timing_pairing(smoke, n, k):
    assert t.TIMING == ("float", "float_swap", "late", "spread", "full")
    assert [len(t.schedule(arm, smoke)) for arm in t.TIMING + t.SBR_TIMING] == [0, 0, k, k, n, 0, n]
    assert t.schedule("full", smoke) == t.schedule("sbr_full", smoke) == tuple(range(n))
    late, spread = (list(t.schedule(arm, smoke)) for arm in ("late", "spread"))
    assert late == list(range(n - k, n))
    assert all(int(q * k / n) == i for i, q in enumerate(spread))
    assert [
        sum(z <= p < z + count for p in spread)
        for z, count in zip(np.cumsum((0,) + t._counts(smoke)), t._counts(smoke))
    ] == ([1, 1, 1, 1] if smoke else [15, 14, 29, 70])
    normal = t._order("late", smoke)
    swapped = t._order("spread", smoke)
    assert np.array_equal(normal[late], swapped[spread])
    assert np.array_equal(normal, t._order("float", smoke))
    assert np.array_equal(swapped, t._order("float_swap", smoke))
    assert np.array_equal(np.sort(swapped), normal)
    with pytest.raises(ValueError):
        t.schedule("tiny", smoke)


def test_template_and_paired_streams():
    seed = 1701
    raw = t._template(seed, True)
    for start in (0, 4):
        expected = m.stream(seed, start == 0, 4, L)
        assert np.array_equal(raw[start : start + 4], expected)
    original, control, late, spread, full = [t._streams(seed, arm, True) for arm in t.TIMING]
    assert original[0] == late[0] == full[0] == full[1] == m.SHA(raw.tobytes())
    assert original[1] == control[1] == m.SHA(b"")
    assert control[0] == spread[0] != original[0]
    assert late[1] == spread[1] == m.SHA(raw[-4:].tobytes())
    assert t._streams(seed, "sbr_full", True) == full
    assert t._streams(seed, "sbr_float", True) == original


def test_checkpoint_cadence():
    for smoke, expected in [
        (False, [1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192, 9000]),
        (True, [4, 8, 12, 16]),
    ]:
        durable = [0]
        start = 0
        for n in t._counts(smoke):
            for step in list(range(256, n, 256)) + [n]:
                saved = start + t._saved(step, n)
                if step + start == saved:
                    durable.append(saved)
                assert saved == durable[-1]
            start += n
        assert durable[1:] == expected


def test_mode6_fields_endpoint_flip_and_ste():
    # Opposing color trends, a reversed anchor, a constant block and all 16 indices.
    pixels = torch.arange(16).float().view(-1, 1) * 17
    block = torch.cat((pixels, 255 - pixels, pixels, 255 - pixels), 1)
    x = torch.cat((block, block.flip(0), torch.full_like(block, 255)))
    grid = ((x - 127.5) / 256).requires_grad_()
    ids = torch.arange(len(grid))
    decoded, fields = t._mode6(grid, (ids, ids, torch.tensor(t._WEIGHTS, dtype=torch.float32)))
    a, b, index = fields
    assert (index[:, 0] < 8).all()
    assert (index[:2] == torch.arange(16)).all()
    assert a[1, 0] > b[1, 0]
    assert torch.equal(decoded[-16:], grid[-16:])
    payload = t._pack(fields)
    for i in range(3):
        expected = t.c.decompress(payload[16 * i : 16 * (i + 1)], 4)
        assert np.array_equal(
            decoded[16 * i : 16 * (i + 1)].numpy() * 256 + 127.5, expected.reshape(-1, 4)
        )
    ste = t._ste(grid, decoded)
    assert torch.equal(ste, decoded)
    adjoint = torch.arange(ste.numel()).view_as(ste).float()
    ste.backward(adjoint)
    assert torch.equal(grid.grad, adjoint)


def test_independent_decoder_full_mip_chain():
    grid = torch.from_numpy(m.init(1701, L)[0])
    grid[-5:] = torch.linspace(-m.LIMIT, m.LIMIT, 20).reshape(-1, 4)
    decoded, fields = t._mode6(grid, t._maps("cpu"))
    blob = t._pack(fields)
    assert len(blob) == L.chain
    assert np.array_equal(t._decode(blob), decoded.numpy() * 256 + 127.5)


def test_checkpoint_bytes_and_identity(tmp_path):
    cp = tmp_path / "resume.pt"
    t._save(cp, dict(identity="foo", weights=torch.arange(8)))
    assert torch.equal(t._load(cp, "foo")["weights"], torch.arange(8))
    with pytest.raises(ValueError, match="incompatible"):
        t._load(cp, "bar")
    data = bytearray(cp.read_bytes())
    data[-20] ^= 1
    cp.write_bytes(data)
    with pytest.raises(ValueError, match="damaged"):
        t._load(cp, "foo")


def _physical():
    return [np.random.default_rng(n).random((n, n, 9), dtype="f4") for n in L.dims]


def test_float_1k_replay_after_interruption():
    # A fresh FBR-003 case, avoiding any dependence on private or reusable endpoints.
    key, phys = "floor-1703", _physical()
    fit.configure("cpu")

    def silent(_):
        pass

    expected = []
    with TemporaryDirectory() as tmp:
        pair, rec = training3.first(Path(tmp), key, phys, None, "cpu", silent, smoke=True)
        expected.extend([rec["warm"]["final"], rec["P"]["final"]])
    for total in (4096, 9000):
        with TemporaryDirectory() as tmp:
            pair, rec = training3.extend(
                Path(tmp), key, pair, fit.data_device(phys, "cpu"), "cpu", total, 6, silent, smoke=True
            )
            expected.append(rec["final"])
    del pair

    def interrupt(_):
        raise RuntimeError("simulated interruption")

    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with pytest.raises(RuntimeError, match="simulated"):
            t.train(folder, key, phys, "cpu", interrupt, "float", True)
        assert (folder / "resume.pt").is_file()
        with pytest.raises(ValueError, match="incompatible"):
            t.train(folder, key, phys, "cpu", silent, "late", True)
        result, log = t.train(folder, key, phys, "cpu", silent, "float", True)
        assert [r["final"] for r in log["stages"]] == expected
        assert fit.fingerprint(*result) == expected[-1]
        assert log["bc_steps"] == 0 and log["proof"] is None
        assert not (folder / "resume.pt").exists()
        cached, old = t.train(folder, key, phys, "cpu", interrupt, "float", True)
        assert old == log and fit.fingerprint(*cached) == expected[-1]
        with (folder / "end.npz").open("ab") as handle:
            handle.write(b"changed")
        with pytest.raises(ValueError, match="changed local"):
            t.validate(folder, key, phys, "float", True)


def test_spread_1k_training_and_proof_replay():
    phys, key = _physical(), "floor-1701"
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        pair, log = t.train(folder, key, phys, "cpu", lambda _: None, "spread", True)
        assert log["bc_steps"] == 4 and log["proof"]["step"] == 2
        assert [r["bc_steps"] for r in log["stages"]] == [1, 1, 1, 1]
        assert log["final"] == fit.fingerprint(*pair)
        log["stages"][-1]["bc_steps"] += 1
        log["seal"] = t.signature({k: v for k, v in log.items() if k != "seal"})
        with pytest.raises(ValueError, match="stage BC"):
            t.check(log, key, "spread", True)
        phys[-1][0, 0, 0] += 1
        with pytest.raises(ValueError, match="stale physical"):
            t.validate(folder, key, phys, "spread", True)
        with (folder / "proof.bc7").open("ab") as handle:
            handle.write(b"changed")
        with pytest.raises(ValueError, match="changed BC7"):
            t.validate(folder, key, _physical(), "spread", True)
