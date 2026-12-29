"""Adversarial checks for training, QAT, the three budgets and moving-base controls."""

from copy import deepcopy
import pytest
import verify3 as audit
import measures3 as me
from plan3 import m, c, d, L, np, fit, archives, signature, REUSE, STEPS, MAIN, MOBILE, DIAG, coverage, pool


def segment(key, total, distance, initial):
    seed = int(key.split("-")[1]) + (420000 if total == 4096 else 970000)
    roles = [[i, 0.01, 0.02, -0.6] for i in range(distance, 6)]
    identity = signature([key, total, distance, 4, seed, initial])
    uv = m.stream(seed - 11099, False, 4, L)
    return dict(
        initial=initial,
        final=signature(identity),
        identity=identity,
        total=total,
        distance=distance,
        seed=seed,
        steps=4,
        seconds=0.1,
        peak_allocated=0,
        streams=[m.SHA(uv.tobytes())],
        trace=[dict(step=4, loss=0.1, roles=roles, clip=[0.1] * 11)],
    )


def training(key):
    old = archives()[1]["runs"][key if key in REUSE else REUSE[0]]
    start = dict(reused=key in REUSE, warm=deepcopy(old["warm"]), P=deepcopy(old["arms"]["P"]["fit"]))
    if not start["reused"]:
        seed = int(key.split("-")[1])
        start.update(clip=0.05, pca_initial=old["pca"]["initial"])
        start["warm"]["initial"] = fit.fingerprint(*m.init(seed, L))
        for tag in ("warm", "P"):
            q = start[tag]
            q.update(
                steps=4,
                uv=m.SHA(m.stream(seed, tag == "warm", 4, L).tobytes()),
                identity=signature([key, tag, seed, 4, q["initial"], L.describe()]),
            )
            for i, row in enumerate(q["trace"]):
                row["step"] = i
    a = segment(key, 4096, 6, start["P"]["final"])
    b = segment(key, 9000, 6, a["final"])
    return {"initial": start, "4096": a, "9000": b}


def test_old_eight_fits_and_starts():
    for key in REUSE:
        rec = training(key)
        audit.check_train(key, rec, True)
        rec["initial"]["P"]["seconds"] += 1
        with pytest.raises(ValueError, match="reusing"):
            audit.check_train(key, rec, True)


def test_training_identity_and_pca():
    key = "floor-1703"
    rec = training(key)
    audit.check_train(key, rec, True)
    with pytest.raises(ValueError):
        audit.check_train(key, rec)
    for path in [
        ("initial", "pca_initial"),
        ("initial", "P", "identity"),
        ("initial", "warm", "initial"),
        ("4096", "initial"),
        ("4096", "identity"),
        ("9000", "streams", 0),
    ]:
        edit = deepcopy(rec)
        entry = edit
        for k in path[:-1]:
            entry = entry[k]
        entry[path[-1]] = "0" * 64
        with pytest.raises(ValueError):
            audit.check_train(key, edit, True)


def test_formal_continuation_streams():
    # Independently computed with m.stream(uvseed-11099,False,n,L), sliced by 256 batches.
    a = audit.continuation_hashes(421701, 2048)
    b = audit.continuation_hashes(971702, 4904)
    assert len(a) == 8 and a[-1] == "9169c4bbe2ce635bf56201110525659af4530f61a3b3ff14a0c0623daf92dac9"
    assert len(b) == 20 and b[-1] == "c2eeb77766804f0ddc681f87533d8302489244dccbf034d0642e4a49715459e7"
    assert len(set(a + b)) == 28


def test_gradients_and_clipping():
    key = "floor-1703"
    initial = "1" * 64
    row = segment(key, 4096, 2, initial)

    def check(q):
        audit.check_seg(q, key, initial, 4096, 2, True)

    row["trace"][0]["roles"][0] = [2, 0, 0.02, None]
    check(row)
    for bad in (
        [2, 0.01, 0.02, None],
        [2, 0.01, 0.02, 1.5],
        [2, -0.01, 0.02, 0.1],
        [2, float("nan"), 0.02, None],
    ):
        edit = deepcopy(row)
        edit["trace"][0]["roles"][0] = bad
        with pytest.raises(ValueError, match="gradients"):
            check(edit)
    row["trace"][0]["clip"][9] = 1.1
    with pytest.raises(ValueError, match="clip"):
        check(row)


def transforms(smoke):
    tags = ("refit", "index_refit", "qat", "qat_cover", "qat_refit", "qat_cover_refit")
    checkpoints = [1, 4] if smoke else [1, 32, 64, 96, 128]
    fixed = m.SHA(pool("refit", smoke).tobytes())
    full = m.SHA(coverage(smoke).tobytes())
    return {
        tag: dict(
            batch=4096,
            steps=checkpoints[-1],
            seconds=1.0,
            peak_allocated=0,
            trace=[[step, 0.02] for step in checkpoints],
            sampler="full_cover" if tag == "qat_cover" else "fixed",
            pool=full if tag == "qat_cover" else fixed,
        )
        for tag in tags
    }


def test_full_coverage_and_fixed_pool_are_distinct():
    records = transforms(False)
    audit.check_transforms(records, False)
    uv = coverage().reshape(2, -1, 2) * 1024
    cells = np.floor(uv / 2).astype(np.int32)
    assert np.max(np.abs(uv - (2 * cells + 1))) < 0.5
    for cycle in cells:
        assert len(np.unique(cycle[:, 0] + 512 * cycle[:, 1])) == 512**2
    for key in ("qat_cover", "qat_cover_refit"):
        changed = deepcopy(records)
        changed[key]["pool"] = records["qat" if key == "qat_cover" else "qat_cover"]["pool"]
        with pytest.raises(ValueError, match="sampler"):
            audit.check_transforms(changed, False)
        del changed[key]
        with pytest.raises(ValueError, match="missing"):
            audit.check_transforms(changed, False)
    records["qat"]["trace"].pop(1)
    with pytest.raises(ValueError, match="budget"):
        audit.check_transforms(records, False)


def test_refit_index_and_joint_dependencies():
    arms = {name: {"fp": {"levels": ["a"] * 11, "head": "h"}} for name in MAIN}
    for name in ("qat_cover", "qat_cover_refit"):
        arms[name]["fp"]["levels"][0] = "b"
    for name in ("joint", "joint_refit", "tail_safe"):
        arms[name]["fp"]["levels"][7] = "c"
    for name in ("index12", "index_all", "index_refit"):
        arms[name]["fp"]["levels"][1] = "d"
    audit.check_dependencies(arms)
    for tag, i in [("qat_cover_refit", 0), ("joint", 7), ("index12", 2)]:
        altered = deepcopy(arms)
        altered[tag]["fp"]["levels"][i] = "e"
        with pytest.raises(ValueError):
            audit.check_dependencies(altered)


def curve():
    return [[20.0, 0.01, 1.0, 0.1, 0.1, 0.1, 0.1] for _ in range(81)]


def test_complete_quality_record_includes_intermediate_budget():
    key = "floor-1703"
    fp = archives()[2]["exports"][REUSE[0] + "/P"]["payloads"]["GT.1"]
    arms = {
        k: dict(fp=fp, package={a: dict(sha=fp["sha"], bytes=1) for a in ("original", "group8")})
        for k in MAIN
    }
    parent = dict(d0="a" * 64, d1="b" * 64, gt0="c" * 64, gt1=fp["sha"], gt=dict(sha=fp["levels"][6]))
    levels = []
    for i in range(6):
        n = 65536 // 4**i
        choices = {k: dict(n=[n] + [0] * 8, changed=0) for k in MAIN[1:9]}
        levels.append(
            dict(blocks=n, choices=choices, clip=0.0, tau=0.02, index_change=0.0, index_gain_pct=[0.0, 0.0])
        )
    steps = {}
    for total in STEPS:
        paths = {k: [0] * 5 for k in ("DP", "lock10", "safe", "F.D0", "integer", "greedy")}
        tail = dict(
            paths=paths, states=[1] * 5, eligible=[1] * 4, scores=dict.fromkeys(paths, 0.001), seconds=1.0
        )
        codec = dict(
            outputs=arms.copy(), parent=parent, levels=levels, transforms=transforms(True), tail=tail
        )
        curves = {split: {k: curve() for k in MAIN} for split in ("val", "holdA", "holdB")}
        steps[str(total)] = dict(codec=codec, diagnostic={k: curve() for k in DIAG}, curves=curves)
    rec = dict(
        key=key,
        physical=["1" * 64] * 11,
        source=archives()[0]["materials"]["floor"]["source"],
        training=training(key),
        steps=steps,
    )
    assert len(audit.check_record(key, rec, True)) == 9
    steps["4096"]["codec"]["outputs"].pop("qat_cover_refit")
    with pytest.raises(ValueError, match="exports"):
        audit.check_record(key, rec, True)


def test_mobility_links_d6_zero_to_d0_only():
    key = "floor-1703"
    parent = training(key)
    parent["d0"] = {str(t): signature(t) for t in STEPS}
    doc = dict(key=key, distances={})
    for d0 in (6, 2, 1):
        cases = doc["distances"][str(d0)] = {}
        start = parent["initial"]["P"]["final"]
        for total in STEPS[1:]:
            fitrec = segment(key, total, d0, start)
            start = fitrec["final"]
            exports = {}
            for arm in MOBILE[1:]:
                sha = signature(total) if arm == "zero" and d0 == 6 else signature([arm, d0, total])
                fp = dict(size=d.BYTES, levels=[sha] * 6 + ["2" * 64] * 5, head="a" * 64, sha=sha)
                diagnostic = {
                    str(i): dict(clip=0.0, rms=0.01, shift=0.1 if i < 6 and arm != "zero" else 0.0)
                    for i in range(11)
                }
                exports[arm] = dict(fp=fp, diagnostic=diagnostic, seconds=0.2)
            curves = {split: {k: curve() for k in MOBILE} for split in ("val", "holdA", "holdB")}
            cases[str(total)] = dict(fit=fitrec, exports=exports, curves=curves)
    audit.check_mobile(key, doc, parent, True)
    parent["d0"]["4096"] = "0" * 64
    with pytest.raises(ValueError, match="d=6"):
        audit.check_mobile(key, doc, parent, True)
    parent["d0"]["4096"] = signature(4096)
    doc["distances"]["2"]["9000"]["curves"]["holdB"]["half"][0][4] = 1.0
    with pytest.raises(ValueError, match="channel"):
        audit.check_mobile(key, doc, parent, True)


def test_mobile_reference_matches_fixed_decoder(tmp_path):
    # Use distinct features at every level to expose an off-by-one in the moving address.
    data = b"".join(
        c.compress(np.full((4, 4, 4), 100 + 4 * i, "u1")) * (size // 16) for i, size in enumerate(L.sizes)
    )
    w = np.random.default_rng(51).normal(0, 0.1, (9, 9))
    w[:, 8] = [0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 0.5, 0.5, 0.5]
    data += w.astype("<f2").tobytes()
    (tmp_path / "zero.bin").write_bytes(data)
    state = c.from_payload(data, L)
    uv = pool("val", True)
    raw = c.endpoints(*state, uv, L)
    assert np.array_equal(raw, me.endpoints(*state, uv, 6))
    for distance in (1, 2):
        ep = me.endpoints(*state, uv, distance)
        assert not np.array_equal(ep[0], raw[0])
        assert np.array_equal(ep[6 - distance :], raw[6 - distance :])
    px = np.array([0.4, 0.3, 0.1, 0.0, 0.0, 1.0, 0.2, 0.3, 1.0])
    phys = [np.broadcast_to(px, (n, n, 9)) for n in L.dims]
    result = me.mobile_eval(
        tmp_path, state, {"zero": {"fp": c.fingerprints(data, L)}}, 6, phys, "val", True
    )
    direct = d.evaluate(data, uv, me.reference(phys, uv))
    np.testing.assert_allclose(result["zero"], direct, rtol=0, atol=1.0e-10)
    assert result["zero"] == result["float"]
