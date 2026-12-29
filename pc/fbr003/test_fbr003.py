"""Contracts across the local trainer, public archives, mobile-base decoder and Windows queue."""

import json
from pathlib import Path
import pytest
from plan3 import (
    fit,
    c,
    d,
    coverage,
    SEEDS,
    CASES,
    DEV,
    REUSE,
    ELIGIBLE,
    STEPS,
    TARGETS,
    L,
    MAIN,
    REFIT,
    describe,
    m,
    SHA,
    signature,
    read,
    torch,
    np,
    BUDGET,
    archives,
)
import pipeline3 as pipe
import runtime3 as runtime
import run_fbr003 as launcher
import moving3
import pack3
import training3
import tail3
import verify3


def test_protocol_roundtrip_and_population():
    doc = describe()
    assert json.loads(fit.jsonbytes(doc)) == doc
    assert len(TARGETS) == 21 and len(CASES) == 63 and len(REUSE) == 8 and len(DEV) == 4
    assert STEPS == (2048, 4096, 9000) and L.batch == 4096 and REFIT == 128 and L.side == 1024
    assert 1024 + sum(BUDGET.values()) == 9000
    assert (len(CASES) - len(REUSE)) * 2048 + len(CASES) * 3 * (9000 - 2048) == 1426568
    assert len(set(MAIN)) == 23 and set(ELIGIBLE) < set(MAIN) and "fast" not in ELIGIBLE
    assert d.BYTES == 1398290 and sum(L.sizes[:6]) == 87360 * 16
    assert len(list(runtime.jobs())) == 34
    assert set(archives()[0]["materials"]) == set(TARGETS)


def test_two_real_full_cover_sweeps():
    uv = coverage()
    for u in np.split(uv, 2):
        pos = u * 1024 - 0.5
        corner = np.floor(pos).astype("i4")
        assert not (corner % 2).any() and (pos - corner).min() > 0.12 and (pos - corner).max() < 0.88
        block = corner[:, 1] // 2 * 512 + corner[:, 0] // 2
        assert (np.bincount(block, minlength=512**2) == 1).all()


@pytest.mark.parametrize("dist", [1, 2, 6])
def test_continuous_lookup_and_fade(dist):
    g = torch.randn(11, 32, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(dist))
    w = torch.randn(9, 9, dtype=torch.float64, generator=torch.Generator().manual_seed(17))
    x, y, b = w[:, :4], w[:, 4:8], w[:, 8]
    endpoints = training3.route(g, x, y, b, dist)[0][::2].numpy()
    levels = np.r_[np.arange(81) / 8, 5 - 1 / 4096, 5 + 1 / 4096, 6 - 1 / 4096, 6 + 1 / 4096]

    def mix(idx):
        return c.interpolate(g.numpy(), idx)

    r = mix(np.minimum(levels, 5)) * np.clip(6 - levels, 0, 1)[:, None, None]
    u = mix(np.maximum(levels, np.minimum(levels + dist, 6)))
    output = r @ x.numpy().T + u @ y.numpy().T + b.numpy()
    np.testing.assert_allclose(output, c.interpolate(endpoints, levels), atol=1.0e-11, rtol=0)
    assert moving3.shader(dist).count("textureLod") == 1


def test_lossless_package_includes_head():
    arr = np.random.default_rng(1234).integers(0, 256, d.BYTES, dtype="u1")
    arr[: L.chain : 16] |= 1
    data = pack3.assess(arr.tobytes())
    assert set(data) == {"original", "group8"}
    with pytest.raises(ValueError):
        pack3.assess(arr[:-1].tobytes())


def test_held_data_requires_prior_lock(tmp_path):
    pipe.ensure_lock(tmp_path, tmp_path / "dest")
    folder = tmp_path / "cases" / "floor-1701" / "2048"
    folder.mkdir(parents=True)
    (folder / "holdA.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="lock"):
        pipe.ensure_lock(tmp_path, tmp_path / "dest")
    meta = tmp_path / "selection.json"
    pipe.frozen(meta, {"winner": "five_safe"})
    pipe.ensure_lock(tmp_path, tmp_path / "dest")
    with pytest.raises(ValueError, match="immutable"):
        pipe.frozen(meta, {"winner": "nine"})


def test_receipts_and_stale_cache(tmp_path):
    h = pipe.write_piece(tmp_path, "sample", dict(n=1))
    assert pipe.load_piece(tmp_path, "sample", h) == dict(n=1)
    seal = pipe.finish(tmp_path, "quality", {"sample": h})
    assert pipe.validate_manifest(tmp_path, "quality") == seal
    with pytest.raises(ValueError, match="replace"):
        pipe.write_piece(tmp_path, "sample", dict(n=2))
    (tmp_path / "sample.json.gz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="byte"):
        pipe.load_piece(tmp_path, "sample", h)
    with pytest.raises(ValueError, match="manifest"):
        pipe.validate_manifest(tmp_path, "quality", "wrong")
    launcher.gate(tmp_path, dict(a=1), "check", True)
    with pytest.raises(ValueError):
        launcher.gate(tmp_path, dict(a=2), "check")


def test_timing_must_be_paired_and_independently_reencoded():
    fp = {"fast": "a", "five_safe": "b", "nine_safe": "c"}
    labels = {1: "a", 5: "b", 9: "c"}
    values = [dict(count=n, sha=labels[n], seconds=0.1) for n in (1, 5, 9, 5, 9, 1, 9, 1, 5)]
    runtime.check_timing(values, fp)
    with pytest.raises(ValueError):
        runtime.check_timing(values[:3], fp)
    values[-1]["sha"] = "c"
    with pytest.raises(ValueError):
        runtime.check_timing(values, fp)


def test_full_dp_agrees_with_enumeration():
    import itertools

    rng = np.random.default_rng(123)
    bank = [[bytes([i]) * 16 for i in range(j)] for j in [1, 2, 3, 2, 2]]
    us = [np.zeros(1)] + [rng.random(len(b)) for b in bank[1:]]
    edges = [rng.random((len(a), len(b))) for a, b in zip(bank, bank[1:])]
    paths, scores = tail3.choose_controls(bank, us, edges)

    def score(q):
        return sum(us[i][q[i]] + edges[i - 1][q[i - 1], q[i]] for i in range(1, len(q)))

    all_paths = list(itertools.product(*(range(len(b)) for b in bank)))
    assert scores["DP"] == pytest.approx(min(map(score, all_paths)))
    assert scores["lock10"] == pytest.approx(min(score(q) for q in all_paths if not q[-1]))
    assert paths["lock10"][-1] == 0


def test_all_lights_and_screens_have_expected_size():
    from probes3 import _design
    from native3 import ARMS, TRACKS, IMAGES

    opt, _, _ = _design(False)
    assert len(opt["lights"]) * len(opt["lods"]) * len(opt["taps"]) == 1242
    assert len(ARMS) * len(TRACKS) * 180 * 32 == 92160
    pics = runtime.screens(dict(samples={a: {t: ["sha"] * 3 for t in TRACKS} for a in IMAGES}))
    assert len(pics) == 48


def test_cannot_assert_success_after_no_discovery_pass():
    row = [[30.0, 0.001, 0.1, 0.015, 0.01, 0.005, 0.001]] * 81
    cols = {a: row for a in MAIN}
    seal = verify3.lock({key: cols for key in REUSE}, {key: {} for key in REUSE})
    assert seal["eligible"] is False and seal["winner"] == "five_safe"
    table = verify3.summaries(cols)
    verdict = verify3.decision(
        seal, {(k, v): dict.fromkeys(CASES, table) for k in ("2048", "9000") for v in ("holdA", "holdB")}
    )
    assert not verdict["quality_pass"] and len(verdict["groups"]) == 16


def test_tail_archive_cannot_silently_omit_a_control():
    paths = {k: [0] * 5 for k in ("DP", "lock10", "safe", "F.D0", "integer", "greedy")}
    r = dict(states=[1] * 5, eligible=[1] * 4, paths=paths, scores=dict.fromkeys(paths, 0.01), seconds=1.0)
    verify3.check_tail(r)
    r["scores"]["safe"] = 0.02
    with pytest.raises(ValueError):
        verify3.check_tail(r)
    r["scores"]["safe"] = 0.01
    paths.pop("integer")
    with pytest.raises(ValueError):
        verify3.check_tail(r)
