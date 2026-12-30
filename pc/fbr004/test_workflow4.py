"""Cross-module tests for scheduling, held data, reporting and immutable files."""

import csv
from copy import deepcopy
from types import SimpleNamespace
import pytest
import plan4 as cfg
from plan3 import fit, SHA, require, p, L, np, CASES, material_hash, signature
import pipeline4 as flow
import runtime4 as rt
import exports4 as ex
import verify4 as v
import run_fbr004 as run


def test_matrix_and_dependency_closure():
    matrix = list(csv.DictReader(cfg.matrix().decode().splitlines()))
    assert len(matrix) == 5607 and len(cfg.LABELS) == 89 and len(cfg.TRAIN) == 7
    assert len({(r["material"], r["seed"], r["train"], r["export"]) for r in matrix}) == len(matrix)
    assert all(int(r["steps"]) == 9000 and int(r["batch"]) == 4096 for r in matrix)
    assert cfg.protocol()["matrix"] == SHA(cfg.matrix())
    assert cfg.protocol()["archive"] == cfg.ARCHIVE
    assert cfg.FIXED_REL["index_refit"] == "index_all"
    for arm in cfg.timeplan.TIMING:
        found = {"raw", "fast", "mode6", "five_safe", "index_all"}
        for tag in ex._search(arm):
            assert cfg.search.describe()[tag]["parent"] in found
            found.add(tag)
        for tag in ex._transforms(arm):
            assert cfg.FIXED_REL.get(tag, "five_safe") in found and tag not in found
            found.add(tag)
        assert found == set(cfg.BRANCHES[arm])
    assert cfg.BASELINE not in cfg.ELIGIBLE
    assert all(not x.startswith(("float_swap.", "sbr_")) for x in cfg.ELIGIBLE)
    assert cfg.upstream()["freeze"]["winner"] == "index_refit"
    assert len(rt.n.NAMES) == 21 and len(list(rt.jobs())) == 34
    assert len(cfg.SBR_PROBES) == 2
    assert cfg.code() == cfg.protocol()["code"]


def test_uv_lock_and_unfavorable_holdouts(monkeypatch):
    # No discovery evidence is taken from the 17 additional materials or third seed.
    monkeypatch.setattr(cfg, "protocol", lambda: {"short": "test"})
    default = {m: 1.0 for m in cfg.GATES if m != "worst_q35"}
    template = {k: default.copy() for k in cfg.LABELS}
    candidate = "late.index_refit"
    template[candidate]["q35"] += 0.2
    val = {k: deepcopy(template) for k in cfg.p.REUSE}
    binding = {k: "ok" for k in val}
    lock = v.select(val, binding)
    assert lock["eligible"] and lock["winner"] == candidate
    held = deepcopy(template)
    held[candidate]["n3"] += 0.21
    held["full.index_refit"]["q35"] += 10.0
    result = v.decide(
        lock, {"holdA": dict.fromkeys(CASES, template), "holdB": dict.fromkeys(CASES, held)}
    )
    assert result["winner"] == candidate and not result["quality_pass"]
    for table in val.values():
        table[candidate]["q35"] -= 1
    diagnostic = v.select(val, binding)
    assert not diagnostic["eligible"] and diagnostic["winner"] == cfg.FALLBACK
    with pytest.raises(ValueError):
        v.select({**val, CASES[-1]: template}, binding)


def test_held_requires_lock_and_manifest_exact_set(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="seal"):
        ex.score(tmp_path, "floor-1701", None, {}, "holdA", None, print)
    monkeypatch.setattr(cfg, "code", lambda: "unit")
    folder = tmp_path / "quality"
    sha = flow.write_piece(folder, "floor", {"a": 1})
    seal = flow.finish(folder, "quality", {"floor": sha})
    assert flow.validate_manifest(folder, "quality") == seal
    assert flow.load_piece(folder, "floor", sha) == {"a": 1}
    with pytest.raises(ValueError):
        flow.write_piece(folder, "floor", {"a": 2})
    (folder / "random.txt").write_bytes(b"unexpected")
    with pytest.raises(ValueError):
        flow.validate_manifest(folder, "quality")
    with pytest.raises(ValueError):
        flow.validate_manifest(folder, "quality", "wrong")
    with pytest.raises(ValueError, match="reconstruct"):
        flow.lock(tmp_path, folder, None, None, print)


def test_accepted_runtime_and_tamper():
    spec = deepcopy(cfg.upstream()["spec"])
    import tune4

    spec["protocol"] = signature(cfg.protocol())
    with pytest.raises(ValueError, match="missing accelerator"):
        flow.runtime(spec)
    rec = dict(
        machine=signature(spec),
        policy=tune4.policy(),
        selected="eager",
        confirmations={},
        profiles={k: tune4.rejected("mismatch", "test") for k in tune4.acc.CANDIDATES},
    )
    spec["acceleration"] = {**rec, "receipt": signature(rec)}
    flow.runtime(spec)
    spec["materials"]["floor"][0] = "wrong"
    with pytest.raises(ValueError):
        flow.runtime(spec)


def test_diff_in_differences():
    data = {key: 1.0 for key in ("l0", "q35", "l3", "l5", "n0", "n3", "q56", "far")}
    score = {name: data.copy() for name in cfg.LABELS}
    for k, increment in (("late", 1.0), ("spread", 3.0), ("float_swap", 0.25)):
        score[k + ".index_refit"]["q35"] += increment
    result = v.effects({key: dict.fromkeys(CASES, score) for key in ("holdA", "holdB")})
    saved = result["spread_minus_late"]["index_refit"]
    assert saved["mean"]["q35"] == 1.75 and saved["ci95"]["q35"] == [1.75, 1.75]
    assert saved["positive_q35"] == 21


def test_pair_uses_current_index_refit_and_actual_bytes(tmp_path):
    key = CASES[0]
    table = {}
    for label in (cfg.BASELINE, cfg.FALLBACK):
        blob = label.encode()
        fit.atomic(ex.file(flow.get_case(tmp_path, key), label), blob)
        table[label] = SHA(blob)
    assert flow.get_pair(tmp_path, key, {key: table}, cfg.FALLBACK) == (
        cfg.BASELINE.encode(),
        cfg.FALLBACK.encode(),
    )
    assert rt.identities(table, cfg.FALLBACK) == dict(
        baseline=table[cfg.BASELINE], selected=table[cfg.FALLBACK]
    )
    table[cfg.BASELINE] = table[cfg.FALLBACK]
    with pytest.raises(ValueError):
        flow.get_pair(tmp_path, key, {key: table}, cfg.FALLBACK)


def test_uv_and_preflight_immutability(tmp_path):
    arg = SimpleNamespace(work=tmp_path)
    with pytest.raises(ValueError):
        run.gate(arg, {}, "check")
    run.gate(arg, {"input": "one"}, "check", True)
    with pytest.raises(ValueError):
        run.gate(arg, {}, "check", True)
    with pytest.raises(ValueError):
        run.gate(arg, {"input": "one"}, "smoke")


def test_frozen_byte_scope():
    h = lambda n: SHA(bytes([n]))
    a = dict(head=h(0), base_head=h(1), levels=list(map(h, range(11))))
    b = deepcopy(a)
    b["levels"][5] = h(99)
    v.scope(a, b, [5])
    with pytest.raises(ValueError):
        v.scope(a, b, [3])
    b["base_head"] = h(72)
    with pytest.raises(ValueError):
        v.scope(a, b, [5], False)
