"""Synthetic BC7 and physical inputs only. No trained endpoints or asset access."""

import copy
import json

import numpy as np
import pytest

import probes3 as p
import transition002 as tr
from dabc import L, c, m, signature


@pytest.fixture(scope="module")
def inputs():
    rng = np.random.default_rng(33301)
    chain, phys = [], []
    for i, (n, size) in enumerate(zip(L.dims, L.sizes)):
        block = c.compress(rng.integers(256, size=(4, 4, 4), dtype="u1"))
        chain.append(block * (size // 16))
        # Vary U and LOD, avoid allocating unrelated 1K training tensors.
        row = rng.uniform(0.1, 0.9, (n, 9)).astype("f4")
        row[:, 3:6] = tr.unit(row[:, 3:6] - [0.5, 0.5, 0.05])
        row[:, 8] = 1.0
        phys.append(np.broadcast_to(row, (n, n, 9)))
    w = rng.normal(0.0, 0.32, (9, 9)).astype("<f2")
    w[:, 8] = [0.4, 0.5, 0.6, 0.5, 0.5, 0.95, 0.5, 0.5, 1.0]
    return phys, b"".join(chain) + w.tobytes()


@pytest.fixture(scope="module")
def archive(inputs):
    result = p.run(*inputs, lambda message: None, smoke=True)
    return json.loads(json.dumps(result, allow_nan=False))


def _sample(levels, uv, lod):
    i = int(lod)
    a = lod - i
    return (1 - a) * m.sample(levels[i], uv) + a * m.sample(levels[min(i + 1, 10)], uv)


def _manual(phys, model, uv, lod, taps, light):
    """Use two full decoded integer endpoints at each tap before averaging."""
    grid, head = model
    stride = 2**lod / 1024
    q = [uv] if taps == 1 else [uv + [t * stride, 0.0] for t in (-0.5, 0.5)]
    raw = [c.interpolate(c.endpoints(grid, head, xy, L), np.array([lod]))[0] for xy in q]
    out = m.post(np.mean(raw, axis=0))
    rgb = tr.shade(tr.physical(out), light)
    truth = tr.shade(np.mean([_sample(phys, xy, lod) for xy in q], axis=0), light)
    return rgb, truth


def test_design():
    plan, uv, anchor = p._design(False)
    assert uv.shape == (4096, 2) and anchor.shape == (1024, 2)
    assert plan["spans"] == {"near": [1, 2, 121], "boundary": [5, 7, 241]}
    assert set(plan["lods"]) == set(np.arange(21) / 2) | {1.25, 1.75}
    lights = np.asarray(plan["lights"])
    assert len(np.unique(lights, axis=0)) == 27
    assert np.all(lights[:, 2] > 0) and np.allclose(np.linalg.norm(lights[:24], axis=1), 1)
    assert plan["lights"][plan["failure_light"]] == [-0.75, 0.0, 0.7]
    assert p._frame([5.0, 7.0, 241], 120) == [120, 6.0, -0.75, 0.0, 0.7]


def test_wrap_fade_last_mip_and_noncommuting_post(inputs):
    phys, payload = inputs
    grid, head = c.from_payload(payload, L)
    chain = m.split(grid, L)
    uv = np.array([[-0.0001, 1.0], [0.9999, 0.0], [1.2, -0.25], [0.6, 0.75]])
    for lod in (0.0, 0.75, 4.75, 5.0, 5.5, 5.99999, 6.0, 6.00001, 7.0, 9.5, 10.0):
        data = p._inputs(phys, (grid, chain, head), uv, lod, True)
        stack, pred, raw_lod, raw_af, post_gap = data
        assert max(raw_lod + [raw_af]) < 1e-13
        assert np.allclose(stack[:, 0], stack[:, 1], atol=1e-12, rtol=0)
        if lod == 0.0:
            assert post_gap > 0.001
        if 5 <= lod <= 7:
            assert np.allclose(p._features(chain, uv, lod), tr.components((chain, head), uv, lod))
        if lod == 10.0:
            assert np.allclose(pred[0], pred[1]) and post_gap < 1e-12


def test_static_replayed_at_sentinel(inputs, archive):
    assert p.verify(archive, smoke=True)
    with pytest.raises(ValueError, match="design"):
        p.verify(archive)
    phys, payload = inputs
    model = c.from_payload(payload, L)
    assert archive["source_sha"] == signature([m.SHA(x.tobytes()) for x in phys])
    assert archive["payload_sha"] == m.SHA(payload)
    uv = m.points(4, 33121).astype(float)
    lod = 1.5
    light = [-0.75, 0.0, 0.7]
    dense = [_sample(phys, uv + [s * 2**lod / 1024, 0.0], lod) for s in np.arange(-7, 8, 2) / 8]
    physical8 = tr.shade(np.mean(dense, axis=0), light)
    radiance8 = np.mean([tr.shade(x, light) for x in dense], axis=0)
    assert not np.allclose(physical8, radiance8)
    assert len(archive["static"]) == 23 * 2 * 27
    for t in (1, 2):
        rgb, matched = _manual(phys, model, uv, lod, t, light)
        (row,) = [x for x in archive["static"] if x[:3] == [lod, t, 26]]
        for k, ref in enumerate((matched, physical8, radiance8)):
            assert row[3 + 2 * k] == pytest.approx(((rgb - ref) ** 2).mean(), rel=1e-11)
            assert row[4 + 2 * k] == pytest.approx(
                ((rgb / (1 + rgb) - ref / (1 + ref)) ** 2).mean(), rel=1e-11
            )
            assert row[9 + 2 * k] == pytest.approx((ref**2).mean(), rel=1e-11)


def test_temporal_replay_and_zero_denominator(inputs, archive):
    phys, payload = inputs
    model = c.from_payload(payload, L)
    uv = m.points(4, 33122).astype(float)
    span = archive["temporal"]["boundary"]
    key = "uv_moving/tap2/matched"
    rgb, truth = zip(
        *[
            _manual(phys, model, uv, 5 + i / 12, 2, [-0.75, 0.8 * np.cos(np.pi * i / 24), 0.7])
            for i in range(25)
        ]
    )
    residual = np.asarray(rgb) - np.asarray(truth)
    delta = np.mean(np.diff(residual, axis=0) ** 2, axis=(1, 2))
    ref = np.mean(np.diff(truth, axis=0) ** 2, axis=(1, 2))
    rows = np.array(span["curves"][key])
    assert (rows[0, 2:] == 0).all()
    np.testing.assert_allclose(rows[1:, 2], delta, atol=1e-14)
    np.testing.assert_allclose(rows[1:, 4], ref, atol=1e-14)
    s = span["summary"][key]["linear"]
    assert s["R"] == pytest.approx(delta.sum() / ref.sum())
    assert s["rms"] == pytest.approx(delta.mean() ** 0.5)
    assert s["p95"] == pytest.approx(np.percentile(np.sqrt(delta), 95))
    windows = [np.sqrt(delta[j : j + 12]).mean() for j in range(13)]
    assert s["worst12_start"] == 1 + np.argmax(windows)
    assert s["worst12_mean"] == pytest.approx(max(windows))
    assert p._summary(np.zeros((13, 6)))["linear"]["R"] is None


def test_moving_screen_and_anchors_are_separate(inputs, archive):
    phys, payload = inputs
    model = c.from_payload(payload, L)
    curves = archive["temporal"]["near"]["curves"]
    screen = curves["screen_moving/tap1/matched"]
    anchor = curves["uv_moving/tap1/matched"]
    assert not np.allclose(screen, anchor)
    for i in (0, 6, 12):
        lod = 1 + i / 12
        uv = np.array([[x, y] for y in range(4) for x in range(4)])
        uv = 0.5 + (uv - 1.5) * 2**lod / 1024
        light = [-0.75, 0.8 * np.cos(np.pi * i / 12), 0.7]
        rgb, gt = _manual(phys, model, uv, lod, 1, light)
        assert screen[i][0] == pytest.approx(((rgb - gt) ** 2).mean(), rel=1e-11)


def test_compare_two_payloads_and_ties(inputs, archive):
    phys, payload = inputs
    w = np.frombuffer(payload[L.chain :], "<f2").reshape(9, 9).copy()
    w[0, 8] += 0.05
    other = p.run(phys, payload[: L.chain] + w.tobytes(), lambda message: None, True)
    metric = "tap2/matched_mapped"
    paired = p.compare(archive, other, True)
    assert paired["static"]["hemisphere"][metric]["cells"] == 23 * 24
    assert paired["static"]["transfer"][metric]["cells"] == 120
    assert paired["static"]["historical"][metric]["cells"] == 6

    def score(x):
        return next(row[4] for row in x["static"] if row[:3] == [1.5, 2, 26])

    d = paired["static"]["failure"][metric]
    assert d["cells"] == 1 and d["worst_cell"] == [1.5, 2, 26]
    assert d["mean_db"] == pytest.approx(10 * np.log10(score(archive) / score(other)))
    tied = p.compare(archive, archive, True)
    stats = tied["static"]["hemisphere"][metric]
    assert stats["mean_db"] == stats["wins"] == stats["losses"] == 0
    assert tied["temporal"]["near"]["screen_moving/tap1/radiance8/mapped"]["rms"] == 0
    other["source_sha"] = "0" * 64
    _reseal(other)
    with pytest.raises(ValueError, match="different physical"):
        p.compare(archive, other, True)


def _reseal(item):
    item.pop("digest")
    item["digest"] = signature(item)


def test_integrity_and_recomputed_checks(archive):
    a = copy.deepcopy(archive)
    a["static"][1][3] += 1.0
    with pytest.raises(ValueError, match="digest"):
        p.verify(a, True)
    for change in ("reorder", "angle", "raw", "summary", "missing_track", "sentinel"):
        a = copy.deepcopy(archive)
        t = a["temporal"]["boundary"]
        key = "uv_moving/tap2/matched"
        if change == "reorder":
            a["static"].reverse()
        elif change == "angle":
            a["materials"][0][3] = 181.0
        elif change == "raw":
            a["materials"][1][9] = 1e-4
        elif change == "summary":
            t["summary"][key]["linear"]["rms"] = 100.0
        elif change == "missing_track":
            del t["curves"][key]
        else:
            t["curves"][key][0][2] = 0.1
        _reseal(a)
        with pytest.raises(ValueError):
            p.verify(a, True)


def test_invalid_payload_and_source(inputs):
    phys, payload = inputs
    for blob in (payload[:-1], b"\x00" + payload[1:], payload[:-2] + b"\x00\x7c"):
        with pytest.raises(ValueError, match="BC7|FP16"):
            p.run(phys, blob, print, True)
    with pytest.raises(ValueError, match="mip count"):
        p.run(phys[:-1], payload, print, True)
