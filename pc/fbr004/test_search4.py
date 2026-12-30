"""Independent hard-word and filtered-objective checks for the fixed F6 search."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from plan3 import d, c, m, torch
import codec3
import plane4
import search4 as s


def words_fixture():
    rng = np.random.default_rng(912)
    cases = [(k, j) for k in range(8) for j in range(64)]
    words = rng.integers(256, size=(len(cases), 16), dtype="u1")
    for i, (mode, tag) in enumerate(cases):
        p = d.bc.LAYOUT[mode][1]
        width = p or (3 if mode == 4 else 2 if mode == 5 else 0)
        prefix = (1 << mode) | ((tag % (1 << width)) << (mode + 1))
        mask = (1 << (mode + 1 + width)) - 1
        start = int.from_bytes(words[i, :2].tobytes(), "little")
        words[i, :2] = np.frombuffer(((start & ~mask) | prefix).to_bytes(2, "little"), "u1")
    return words


@pytest.mark.parametrize("full", [False, True])
def test_all_modes_partition_anchors_rotation_and_selector(full):
    rng = np.random.default_rng(843)
    words = words_fixture()
    colors, codes, counts = plane4.indices(words, full)
    assert np.array_equal(colors[:, :, 0], plane4.decode(words))
    assert np.array_equal(plane4.write_indices(words, codes[..., 0]), words)
    # No skipped legal neighbor or extra index at short anchor fields.
    for mode in range(8):
        parts = slice(64 * mode, 64 * (mode + 1))
        _, bits, *_, f, second = d.bc.LAYOUT[mode]
        anchor = d.bc.partition_table(mode)[1][np.arange(64) % (1 << bits)]
        width = f - anchor
        limit = (1 << width) - 1
        vlimit = (1 << (second - anchor)) - 1 if second else np.zeros_like(limit)
        cur = codes[parts, :, 0]
        a, b = cur & 15, cur >> 4
        if full:
            expected = (limit + 1) * (vlimit + 1)
        else:
            expected = (1 + (a > 0) + (a < limit)) * (1 + (b > 0) + (b < vlimit))
        distinct = 1 + (np.diff(np.sort(codes[parts], -1), axis=-1) != 0).sum(-1)
        assert np.array_equal(distinct, expected)
        assert np.array_equal(counts[parts], expected)
    i, j = np.indices(counts.shape)
    sample = rng.integers(codes.shape[2], size=counts.shape)
    picked = codes[i, j, sample]
    changed = plane4.write_indices(words, picked)
    assert np.array_equal(plane4.decode(changed), colors[i, j, sample])
    codec3._check_fields(words.tobytes(), changed.tobytes(), True)
    picked[0, 0] = 255
    with pytest.raises(ValueError, match="illegal index"):
        plane4.write_indices(words, picked)


def test_mode_refit_and_twelve_dual_proposals():
    words = words_fixture()
    x = plane4.decode(words).astype(float)
    assert np.array_equal(plane4.same(words, x), words)
    refitted = plane4.same(words, x * 0.70 + 33)
    assert (refitted != words).any()
    codec3._check_fields(words.tobytes(), refitted.tobytes(), False)
    # Singular heads remain valid. Inspect the actual packed prefix for every slot.
    result = plane4.planes(x[:17], np.zeros((9, 4)))
    assert result.shape == (17, 12, 16)
    for j, (slot, mode, selector) in enumerate(plane4.PLANES):
        prefix = (1 << mode) | (((slot + 1) % 4) << (mode + 1)) | (selector << 7)
        assert (result[:, j, 0] == prefix).all()


def _uv(n, integer=False):
    a = (np.arange(n)[:, None] + 1 + np.array([-1, 1]) / np.sqrt(12)).ravel() / n
    uv = np.stack(np.meshgrid(a, a), -1).reshape(-1, 2)
    if integer:
        v = (np.arange(n) + 0.5) / n
        uv = np.vstack((uv, np.stack(np.meshgrid(v, v), -1).reshape(-1, 2)))
    return uv


def _objective(f, z, phys, head):
    """Independent global objective via the FBR-001 double-precision reference."""
    loss = 0.0
    for k in range(max(0, 2 * f - 1), 2 * f + 2):
        j, half = divmod(k, 2)
        uv = _uv(len(z[j]), not half)
        anchor = m.sample(z[6], uv) @ head[:, 4:8].T + head[:, 8]
        y = anchor + m.sample(z[j], uv) @ head[:, :4].T
        target = m.sample(phys[j], uv)
        if half:
            right = anchor if j == 5 else anchor + m.sample(z[j + 1], uv) @ head[:, :4].T
            y = 0.5 * (y + right)
            target = 0.5 * (target + m.sample(phys[j + 1], uv))
        e = np.square(m.post(y) - m.encode(target))
        all_sse = e.sum(1).mean()
        n_sse = e[:, 3:6].sum(1).mean()
        if not half:
            integer, normal = all_sse, n_sse
        loss += d.WEIGHTS[k] * (all_sse + n_sse) / 12
    return np.array([loss, integer, normal])


def _data(dims):
    rng = np.random.default_rng(1719)
    z = [rng.integers(256, size=(n, n, 4), dtype="u1") for n in dims]
    phys = [rng.uniform(0.0, 1.0, (n, n, 9)) for n in dims]
    for x in phys:
        x[..., 3:5] -= 0.5
        x[..., 3:6] /= np.linalg.norm(x[..., 3:6], axis=-1, keepdims=True)
    w = rng.normal(0, 0.34, (9, 9)).astype("<f2").astype(float)
    w[:, 8] = [0.25, 0.6, 0.9, 0.5, 0.5, 0.95, 0.1, 0.6, 1.05]
    return z, phys, w.astype("<f2").astype(float)


@pytest.mark.parametrize("f,r", [(0, 1), (0, 4), (3, 1), (3, 4), (5, 1), (5, 4)])
def test_local_score_equals_global_change_including_wrap_and_fade(f, r):
    dims = [8] * 7
    dims[f] = 16
    if f:
        dims[f - 1] = 32
    raw, phys, head = _data(dims)
    z = [(a.astype(float) - 127.5) / 256 for a in raw]
    rng = np.random.default_rng(2626)
    pixels = rng.integers(256, size=(1, 4, r * r, 4), dtype="u1")
    pixels[0, 0] = raw[f][-r:, -r:].reshape(-1, 4)
    global_scores = []
    for proposal in pixels[0]:
        q = z.copy()
        q[f] = z[f].copy()
        q[f][-r:, -r:] = (proposal.reshape(r, r, 4).astype(float) - 127.5) / 256
        global_scores.append(_objective(f, q, phys, head))
    for dtype in (torch.float64, torch.float32):

        def tensor(x):
            return torch.as_tensor(x, dtype=dtype)

        sc = s.Scorer(f, r, list(map(tensor, z)), list(map(tensor, phys)), tensor(head))
        scores = sc.losses(torch.tensor([[16 - r, 16 - r]]), torch.from_numpy(pixels))[0].numpy()
        diff = (scores - scores[:1]) / 16**2
        np.testing.assert_allclose(
            diff,
            global_scores - global_scores[0],
            atol=1.0e-13 if dtype == torch.float64 else 8e-8,
            rtol=0,
        )


def test_gate_rejects_each_violation_and_keeps_old_ties(monkeypatch):
    scorer = object.__new__(s.Scorer)
    losses = torch.tensor([[[6, 3, 2], [1, 4, 1], [2, 1, 3], [6, 2, 2]]], dtype=torch.float64)
    monkeypatch.setattr(scorer, "losses", lambda *args: losses)
    assert scorer.pick(None, None, True)[0].item() == 0
    assert scorer.pick(None, None, False)[0].item() == 1


def test_all_search_arms_and_log_tampering(monkeypatch):
    # Keep the true 2:1 dimensions around F3 for the global objective check.
    dims = (32, 32, 64, 32, 16, 16, 8, 4, 2, 1, 1)
    sizes = tuple(16 * ((n + 3) // 4) ** 2 for n in dims)
    layout = SimpleNamespace(
        dims=dims, sizes=sizes, chain=sum(sizes), off=np.cumsum([0] + [n * n for n in dims])
    )
    monkeypatch.setattr(s, "L", layout)
    monkeypatch.setattr(s, "START", np.cumsum([0, *sizes]))
    monkeypatch.setattr(d, "L", layout)
    monkeypatch.setattr(d, "CUT", sum(sizes[:6]))
    monkeypatch.setattr(d, "BYTES", sum(sizes) + 162)
    raw, phys, head = _data(dims)
    g = np.vstack([(v.reshape(-1, 4).astype("f4") - 127.5) / 256 for v in raw])
    parent = b"".join(c.compress(v) for v in raw) + head.astype("<f2").tobytes()
    opts = (parent, g, phys, "cpu", lambda msg: None)
    bank = {"five_safe": parent}
    initial = _objective(3, m.split(c.from_payload(parent, layout)[0], layout), phys, head)
    for arm, payload, log in s.run(*opts, smoke=True):
        assert s.check(arm, log, smoke=True)
        assert payload[d.CUT :] == parent[d.CUT :]
        if arm != "dual":
            codec3._check_fields(bank[log["parent"]], payload, arm != "same_mode")
        if "_f3" in arm:
            i, j = s.START[3:5]
            assert payload[:i] + payload[j:] == parent[:i] + parent[j:]
            after = _objective(3, m.split(c.from_payload(payload, layout)[0], layout), phys, head)
            np.testing.assert_allclose(after - initial, log["levels"][0]["delta"], atol=2e-14, rtol=0)
        bank[arm] = payload
        for field, value in (("sites", 0), ("level", 6), ("delta", [1, 0, 0]), ("chosen", [0])):
            tamper = deepcopy(log)
            tamper["levels"][0][field] = value
            with pytest.raises(ValueError):
                s.check(arm, tamper, smoke=True)
    assert tuple(bank)[1:] == s.SEARCH
    combo = {arm: buf for arm, buf, _ in s.run(*opts, smoke=True, combo_only=True)}
    assert combo == {arm: bank[arm] for arm in s.COMBO}
    assert bank["dual_adj"] != bank["dual"] != parent
