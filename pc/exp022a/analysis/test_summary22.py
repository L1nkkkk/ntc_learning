"""Offline checks for the EXP-022A result tables."""
from pathlib import Path
from statistics import mean
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize22 as exp


@pytest.fixture(scope="module")
def result():
    return exp.analyze()


def pick(rows, **fields):
    hit = [r for r in rows if all(r[k] == v for k, v in fields.items())]
    assert len(hit) == 1
    return hit[0]


def test_pairing_precedes_reduction():
    row = exp.rates([2, 3, 10], [5, 1, 9])
    assert row["delta_ms"] == 1
    assert row["test_ms"] - row["base_ms"] == -2
    assert row["faster"] == 1
    assert exp.drop_block([list(range(12)), list(range(1, 13))]) == (5, 7)


def test_primary_contrasts(result):
    assert len(result["runs"]) * 300 == 136800
    a = pick(result["summary"], test="V6", base="V0", af=1)
    b = pick(result["summary"], test="V6", base="V1", af=1)
    assert a["delta_ms"] == pytest.approx(.0429375, abs=1e-7)
    assert (a["n"], a["below_010"]) == (48, 45)
    assert b["first_wins"] == b["last_wins"] == 24
    assert b["delta_ms"] == pytest.approx(-.1438125, abs=1e-7)
    assert a["omit_pair_max_ms"] < .1
    c = pick(result["summary"], test="V7", base="V6", af=1)
    assert c["omit_pair_min_ms"] < 0 < c["omit_pair_max_ms"]
    focus = [r for r in result["viewport"] if r["test"] == "V6" and r["base"] == "V0"]
    assert {r["track"] for r in focus if r["below_010"] < 12} == {"ground"}
    assert mean(r["delta_ms"] for r in focus) == a["delta_ms"]


def test_reference_and_direct_quality_are_distinct(result):
    assert sum(r["matches_b4"] or 0 for r in result["coverage"]) == 600
    assert sum(r["identical_v1"] for r in result["quality"] if r["arm"] == "V2") == 480
    glint = pick(result["quality"], track="glint", arm="V8")
    assert glint["direct_v1_db"] == pytest.approx(35.7058406)
    assert glint["delta_db_v1"] == pytest.approx(-.079013207)
    assert glint["worst_index_v1"] == 119
    assert all(f["delta_v1_db"] < 0 for f in result["af4_frames"])
    assert sum(r["better_frames_v0"] for r in result["quality"] if r["arm"] == "V8") == 213


def test_rd_is_material_balanced(result):
    y = pick(result["rd"], test="V6", base="V0", pattern="mixed")
    assert y["n"] == 108 and y["delta_ms"] == pytest.approx(.12039467)
    assert all(x["min_delta_ms"] > 0 for x in result["rd"] if x["test"] == "V9")
    assert pick(result["errors"], arm="V9")["half_ops"] > 0
    assert pick(result["errors"], arm="V2")["peak"] == 0


def test_memory_and_layout(result):
    v0, v6, v7 = [pick(result["memory"], af=1, arm=arm) for arm in ("V0", "V6", "V7")]
    assert v6["payload_bytes"] == v7["payload_bytes"] == 54850016
    assert v7["runtime_uniform_bytes"] - v6["runtime_uniform_bytes"] == 464*6
    assert v0["texture_bytes"] - v6["texture_bytes"] == 13644800
    assert v0["payload_bytes"] == 68478172
