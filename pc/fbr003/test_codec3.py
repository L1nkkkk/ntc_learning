"""Small synthetic BC7 grids only. No training assets, on-disk exports or official timings."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import codec3 as enc
import measures3 as me
from codec3 import c, d, ix, m, pack3, tail3, train


def _physical(rng, n):
    x = rng.uniform(0.04, 0.96, (n, n, 9)).astype("f4")
    normals = x[..., 3:6] - 0.5
    normals[..., 2] += 0.5
    x[..., 3:6] = normals / np.linalg.norm(normals, axis=-1, keepdims=True)
    x[..., 8] = 1.0
    return x


@pytest.fixture
def small(monkeypatch):
    """Tiny detail levels, retaining the actual F6..10 sizes and weight layout."""
    dims = (8, 8, 8, 4, 4, 4, 16, 8, 4, 2, 1)
    sizes = tuple(16 * ((n + 3) // 4) ** 2 for n in dims)
    cut = sum(sizes[:6])
    layout = SimpleNamespace(
        dims=dims, sizes=sizes, chain=sum(sizes), k=6, off=np.cumsum([0] + [n * n for n in dims])
    )
    for module in (enc, me, d, tail3, train, pack3):
        monkeypatch.setattr(module, "L", layout)
    for name, value in [("CUT", cut), ("END", cut + 256), ("BYTES", sum(sizes) + 162)]:
        monkeypatch.setattr(d, name, value)
    rng = np.random.default_rng(7645)
    g = rng.uniform(-0.3, 0.3, (layout.off[-1], 4)).astype("f4")
    w = rng.normal(0, 0.13, (9, 9)).astype("<f2")
    w[:, 8] = [0.5, 0.5, 0.5, 0.5, 0.5, 0.93, 0.5, 0.5, 1]
    raw = b"".join(c.compress(c.u8(a)) for a in m.split(g, layout)) + w.tobytes()
    fast, _ = d.feedback(g, raw)
    phys = [_physical(rng, n) for n in dims]
    return SimpleNamespace(g=g, w=w, phys=phys, fast=fast, L=layout)


def test_real_rotation_and_independent_safe_selection():
    rng = np.random.default_rng(718)
    src = rng.integers(256, size=(16, 16, 4), dtype="u1")
    base = rng.uniform(-0.22, 0.22, (16, 16, 4))
    w = rng.uniform(-0.2, 0.2, (9, 9))
    w[:, 8] = [0.45, 0.5, 0.55, 0.5, 0.5, 0.96, 0.5, 0.5, 0.98]
    x = _physical(rng, 16)
    bank = enc.block_bank(src, 9)
    old = d.bank(src, c.compress(src))
    assert [row.tobytes() for row in bank] == [old[i] for i in (0, 3, 4, 5, 6, 8, 7, 1, 2)]
    assert np.array_equal(enc.block_bank(src, 5), bank[:5])
    # At 16x16 the F6 anchor is an exact texel sample. Independently sum each
    # candidate loss in image order before collecting its 4x4 block scores.
    b = (base @ w[:, 4:8].T + w[:, 8]).astype("f4")
    target = m.encode(x)
    costs = []
    for i, blob in enumerate(bank):
        features = (c.decompress(blob.tobytes(), 16).astype("f4") - 127.5) / 256
        error = (m.post(features @ w[:, :4].astype("f4").T + b) - target) ** 2
        normal = error[..., 3:6].sum(-1)
        if i == 0:
            threshold = np.percentile(normal, 95)
        loss = error.sum(-1) + normal + 4 * np.maximum(normal - threshold, 0)
        costs.append([loss[y : y + 4, x : x + 4].sum() for y in range(0, 16, 4) for x in range(0, 16, 4)])
    outputs, record = enc.choose(bank, base, w, x)
    assert len(outputs) == 8 and record["blocks"] == 16
    for count, tag in ((5, "five_safe"), (9, "nine_safe")):
        winners = np.argmin(costs[:count], axis=0)
        subset, stats = enc.choose(bank[:count], base, w, x, only=tag)
        assert subset == {tag: outputs[tag]} and set(stats["choices"]) == {tag}
        assert outputs[tag] == bank[winners, np.arange(16)].tobytes()
        assert sum(stats["choices"][tag]["n"]) == 16
    with pytest.raises(ValueError, match="recipe"):
        enc.choose(bank[:5], base, w, x, only="nine_safe")


def test_index_energy_and_fixed_fields(small):
    rng = np.random.default_rng(700)
    bits = rng.integers(2, size=(4, 128), dtype="u1")
    for i, mode in enumerate((4, 5, 6, 7)):
        bits[i, :mode] = 0
        bits[i, mode] = 1
    buf = np.packbits(bits, bitorder="little").tobytes()
    target = rng.uniform(0, 255, (8, 8, 4))
    wr = small.w[:, :4].astype(float)
    matrix = wr.T @ wr
    result, gains, _ = ix.argmin_idx(buf, target, matrix)
    assert 0 <= gains[0] <= gains[1] and result != buf
    enc._check_fields(buf, result, True)
    # Tensor Gauss rule integrates a squared bilinear exactly on each unit cell.
    delta = c.decompress(result, 8).astype(float) - target
    axis = (np.arange(8)[:, None] + 1.0 + np.array([-1.0, 1.0]) / (2 * np.sqrt(3))).ravel() / 8
    uv = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    integral = np.sum((m.sample(delta, uv) @ wr.T) ** 2) / 4
    assert ix.E(c.decompress(result, 8), target, matrix) == pytest.approx(integral, rel=1e-12)

    def flip(block, bit):
        z = bits.copy()
        z[block, bit] ^= 1
        return np.packbits(z, bitorder="little").tobytes()

    with pytest.raises(ValueError, match="fixed fields"):
        enc._check_fields(buf, flip(0, 7), False)  # selector
    with pytest.raises(ValueError, match="fixed fields"):
        enc._check_fields(buf, flip(1, 10), True)  # endpoint
    with pytest.raises(ValueError, match="P bits"):
        enc._check_fields(buf, flip(2, d.bc.layout(6)[2] - 1), False)


def test_latin_rounds_reencode_fast(small, monkeypatch):
    s = small
    grid, w = c.from_payload(s.fast, s.L)
    base = m.split(grid, s.L)[6]
    layers = {"five_safe": [], "nine_safe": []}
    for i, x in enumerate(enc.compensated(s.g, s.fast)):
        bank = enc.block_bank(c.u8(x.clip(-m.LIMIT, m.LIMIT)), 9)
        outputs, _ = enc.choose(bank, base, w, s.phys[i])
        for k, v in layers.items():
            v.append(outputs[k])
    expected = {k: b"".join(v) + s.fast[d.CUT :] for k, v in layers.items()}
    expected["fast"] = s.fast
    fps = {k: dict(fp=c.fingerprints(v, s.L)) for k, v in expected.items()}
    counts = []
    old_choose = enc.choose

    def watch(bank, *args, only=None):
        counts.append((len(bank), only))
        return old_choose(bank, *args, only=only)

    monkeypatch.setattr(enc, "choose", watch)
    records = me.time_encoders(s.g, s.fast, s.phys, fps, lambda _: None)
    order = np.array([v["count"] for v in records]).reshape(3, 3)
    for seq in [*order, *order.T]:
        assert sorted(seq) == [1, 5, 9]
    for r in records:
        assert set(r) == {"count", "seconds", "sha"} and r["seconds"] > 0
        assert r["sha"] == fps[me.TIMING_ARM[r["count"]]]["fp"]["sha"]
    assert counts == [(n, me.TIMING_ARM[n]) for n in order.flat if n != 1 for _ in range(6)]
    # The fast measurement must really consume the floating grid.
    with pytest.raises(ValueError, match="fast re-encode"):
        me.time_encoders(-s.g, s.fast, s.phys, fps, lambda _: None, smoke=True)


def test_tail_dp_matches_joint_enumeration(small):
    rng = np.random.default_rng(892)
    bank = [[small.fast[d.CUT : d.END]]]
    for n in small.L.dims[7:]:
        b = c.compress(rng.integers(256, size=(n, n, 4), dtype="u1"))
        alt = c.compress(rng.integers(256, size=(n, n, 4), dtype="u1"))
        bank.append([b, alt[:16] + b[16:]])
    uv = m.points(5, 9812)
    w = small.w.astype(float)
    unary, edge = tail3.costs(bank, uv, small.phys[6:], w[:, 4:8], w[:, 8])
    _, scores = tail3.choose_controls(bank, unary, edge)
    ref = m.encode(c.interpolate(c.reference(small.phys[6:], uv), np.arange(1, 9) / 2))
    checks = []
    for path in product(range(2), repeat=4):
        data = (
            small.fast[: d.END]
            + b"".join(bank[j][k] for j, k in enumerate(path, 1))
            + small.fast[small.L.chain :]
        )
        endpoints = c.endpoints(*c.from_payload(data, small.L), uv, small.L)
        pred = m.post(c.interpolate(endpoints, np.arange(13, 21) / 2))
        loss = float(np.mean((pred - ref) ** 2, axis=(1, 2)) @ d.WEIGHTS[13:])
        checks.append((loss, path[-1]))
    assert scores["DP"] == pytest.approx(min(v for v, _ in checks), abs=1.0e-14)
    assert scores["lock10"] == pytest.approx(min(v for v, t in checks if t == 0), abs=1.0e-14)


def test_export_matrix_and_qat_gradients(small, monkeypatch):
    """Exercise real Adam, STE, index refinement, DP, packing and readback in memory."""
    s = small
    saved = {}

    def write(path, data):
        saved[path.stem] = data

    monkeypatch.setattr(enc, "atomic", write)
    monkeypatch.setattr(enc, "materialize", lambda *args: (s.fast, dict(gt1=m.SHA(s.fast))))
    monkeypatch.setattr(tail3, "pool", lambda *args: m.points(4, 337))
    gradients = []
    project = d.bc.Codes.project

    def watch(field):
        grad = field.codes.grad
        assert grad is not None and train.torch.isfinite(grad).all()
        gradients.append(float(grad.abs().sum()))
        project(field)

    monkeypatch.setattr(d.bc.Codes, "project", watch)
    meta = enc.build(Path("."), s.g, s.w, s.phys, "toy-1701", 4096, "cpu", lambda _: None, smoke=True)
    assert len(enc.MAIN) == 23 and set(meta["outputs"]) == set(saved) == set(enc.MAIN)
    assert len(gradients) == 2 * 4 * 6 and min(gradients) > 0
    assert gradients[:24] != gradients[24:]
    assert all(len(x["index_gain_pct"]) == 2 for x in meta["levels"])
    assert set(meta["transforms"]) == {
        "refit",
        "index_refit",
        "qat",
        "qat_cover",
        "qat_refit",
        "qat_cover_refit",
    }
    for tag in ("qat", "qat_cover"):
        assert saved[tag][d.CUT :] == s.fast[d.CUT :]
        assert saved[tag + "_refit"][: s.L.chain] == saved[tag][: s.L.chain]
    assert meta["transforms"]["qat"]["sampler"] == "fixed"
    assert meta["transforms"]["qat_cover"]["sampler"] == "full_cover"
    assert saved["tail_safe"][s.L.chain - 16 :] == s.fast[s.L.chain - 16 :]
    for name, payload in saved.items():
        assert meta["outputs"][name]["fp"] == c.fingerprints(payload, s.L)
        assert set(meta["outputs"][name]["package"]) == {"original", "group8"}
    changed = bytearray(saved["qat_cover_refit"])
    changed[15] ^= 128
    with pytest.raises(ValueError, match="refit changed texture"):
        enc.verify_relation("qat_cover_refit", bytes(changed), s.fast, saved)


def test_group8_mixed_modes_is_lossless():
    rng = np.random.default_rng(1201)
    blocks = rng.integers(256, size=(71, 16), dtype="u1")
    blocks[:, 0] = 1 << (np.arange(len(blocks)) % 8)
    data = blocks.tobytes()
    transformed = pack3.make(data, "group8")
    assert len(transformed) == len(data) + len(blocks)
    assert pack3.unmake(transformed, "group8", len(data)) == data
