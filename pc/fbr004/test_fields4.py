"""Cross-check field training against full exp018 autograd and BC7 readback."""

from copy import deepcopy
import json

import pytest
import fields4 as ff
from plan3 import L, c, coverage, d, m, np, torch


def _words(level):
    # Every BC7 mode, all legal rotations, selectors and masks with random bits.
    r = np.random.default_rng(2204 + level)
    raw = r.integers(0, 256, size=(L.sizes[level] // 16, 16), dtype="u1")
    bits = np.unpackbits(raw, axis=1, bitorder="little")
    for i in range(8):
        bits[i::8, : i + 1] = 0
        bits[i::8, i] = 1
    return np.packbits(bits, axis=1, bitorder="little").tobytes()


def test_block_cover_and_wrap():
    stream, groups = ff._stream("block2", False)
    assert stream.shape == (128, 4096, 2)
    for j, cycle in enumerate(stream.reshape(2, -1, 2)):
        old = coverage().reshape(2, -1, 2)[j]
        assert np.array_equal(np.sort(cycle.view("u8").ravel()), np.sort(old.view("u8").ravel()))
        assert np.array_equal(np.sort(groups[j].ravel()), np.arange(65536))
    small, orders = ff._stream("wrap16", True)
    assert len(orders) == 16
    for batches, labels in zip(small.reshape(16, 2, -1, 2), orders):
        for pts, blocks in zip(batches, labels):
            xy = np.floor(1024 * pts - 0.5).astype(int)
            taps = (xy[:, None] + [[0, 0], [1, 0], [0, 1], [1, 1]]) % 1024
            x, y = taps.reshape(-1, 2).T
            assert len(np.unique(y * 1024 + x)) == 4096 * 4
            assert np.array_equal(np.unique(y // 4 * 256 + x // 4), np.sort(blocks))


def test_f3_scalar_and_categorical():
    raw = _words(3)
    scalar = ff._Field(raw, 3, ff._spec("f3_ste", True), "cpu")
    cat = ff._Field(raw, 3, ff._spec("f3_softmax", True), "cpu")
    pts = m.tensor(m.points(96, 778), "cpu")
    idx, weight = m.stencils(pts, m.constants("cpu", L))
    st = idx[3], weight[3]
    values = scalar.sample(st)
    ref = m.lookup(
        (scalar.f().view(-1, 4) - 127.5) / 256,
        (idx[3] - int(L.off[3]), weight[3]),
    )
    logits = cat.sample(st, t=0.3)
    assert torch.equal(ref, values) and torch.equal(logits, ref)
    values.square().sum().backward()
    ref.square().sum().backward()
    logits.square().sum().backward()
    torch.testing.assert_close(scalar.param.grad, scalar.f.codes.grad, rtol=1e-5, atol=1e-6)
    assert cat.logits.grad.abs().sum() > 0 and not cat.logits.grad[~cat.legal].any()
    for field in (scalar, cat):
        field.step(0.7, 1)
        out, diag = field.pack()
        assert diag["indices"]["changed"] > 0 and diag["endpoints"]["changed"] == 0
        a, b = d.bc.signatures(raw), d.bc.signatures(out)
        assert all(np.array_equal(x, y) for x, y in zip(a[:4], b[:4]))
        decoded = m.tensor(d.bc.decode(out, L.dims[3]), "cpu")
        expected = m.lookup((decoded.view(-1, 4) - 127.5) / 256, (idx[3] - int(L.off[3]), weight[3]))
        assert torch.equal(expected, field.sample(st, t=1.0))


def test_effective_clock_skips_blanks():
    raw = _words(3)
    stage = ff._Field(raw, 3, ff._spec("f15_active", True), "cpu")
    control = torch.nn.Parameter(stage.orig.clone())
    adam = torch.optim.Adam([control], lr=0.35, eps=1e-10, foreach=False)
    for step, scale in enumerate([1.0, 0.0, 0.0, 0.5], 1):
        stage._prepare(None)
        stage.param.grad = torch.full_like(control, scale)
        stage.step(0.35, step)
        if scale:
            control.grad = torch.full_like(control, scale)
            adam.step()
            with torch.no_grad():
                control.copy_(control.clamp_min(0).minimum(stage.f.limit))
        torch.testing.assert_close(stage.shadow, control.detach(), rtol=1e-5, atol=1e-5)
    assert (stage.hits == 2).all() and stage.jumps.sum() > 0 and not stage.idle.any()


def test_joint_head_and_record_guards():
    # A full 1K payload, including the 2x2 and 1x1 padded final BC7 blocks.
    rng = np.random.default_rng(444)
    head = m.init(1701, L)[1].astype("<f2")
    blob = b"".join(_words(k) for k in range(11)) + head.tobytes()
    phys = [rng.random((n, n, 9), dtype="f4") for n in L.dims]
    out, log = ff.optimize(blob, phys, "cpu", lambda _: None, "f05_wr", smoke=True)
    assert len(out) == d.BYTES and out[d.CUT : L.chain] == blob[d.CUT : L.chain]
    assert log["wr_changed"] > 0 and log["fields"][0]["indices"]["changed"] > 0
    _, deployed = c.from_payload(out, L)
    assert np.array_equal(deployed[:, 4:], head[:, 4:])
    assert ff.check("f05_wr", json.loads(json.dumps(log)), smoke=True)
    for key in ("samples", "pool", "steps"):
        bad = deepcopy(log)
        bad[key] = None
        with pytest.raises(ValueError):
            ff.check("f05_wr", bad, smoke=True)
    bad = deepcopy(log)
    bad["fields"][0]["indices"]["zero_grad_events"] = 1
    with pytest.raises(ValueError):
        ff.check("f05_wr", bad, smoke=True)
