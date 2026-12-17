"""Statistical conventions and invariants for the fixed EXP-021B archive."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize as report


@pytest.fixture(scope="module")
def results():
    return report.analyze()[0]


def test_frame_mse_before_db_and_scalar_centering():
    a = dict(reference="ref", sha256="a", mse=0.01, target_mse=0.01, target_rgb_mean_u8=125.5)
    b = dict(a, mse=0.04, target_mse=0.04, target_rgb_mean_u8=74.5)
    ref = [dict(sha256="ref", target_rgb_mean_u8=100)] * 120
    row = dict(frames=[a, b] * 60, jod=8, duplicate_neighbors=0)
    q = report.quality(row, ref, [1, 3] * 60)
    assert q["target_db"] == pytest.approx(report.db(.025))
    assert q["pixel_weighted_db"] == pytest.approx(report.db(.0325))
    assert q["shift_u8"] == 0
    assert q["dc_pct"] == pytest.approx(40)
    assert q["centered_db"] == pytest.approx(report.db(.015))
    with pytest.raises(ValueError, match="Reference"):
        report.quality(row, [dict(sha256="other")] * 120, [1] * 120)


def test_camera_and_references(results):
    rows = results["quality"]
    assert len(rows) == 43 and not any(x["duplicates"] for x in rows)
    assert sum(x["identical"] for x in rows if x["arm"] == "repeat") == 480
    assert min(x["target_db"] for x in rows if x["arm"] == "imported") > 46
    assert all(x["against"] == ("stock" if x["arm"] in ("repeat", "imported") else "reference")
               for x in rows)


def test_exclude_af4_and_compare_pooling(results):
    assert len(results["pairs"]) == 25
    matched, same, low, compact, native = results["summary"]
    assert [r["wins"] for r in results["summary"]] == [480, 175, 318, 0, 414]
    assert matched["delta_target_db"] == pytest.approx(3.353060)
    assert matched["pooled_delta_db"] == pytest.approx(2.542777)
    assert same["delta_target_db"] > 0 > same["pooled_delta_db"]
    assert low["delta_target_db"] < 0 < low["pooled_delta_db"]
    assert compact["payload_pct"] < -37
    assert native["payload_pct"] == pytest.approx(-19.901460)


def test_median_of_within_round_differences(results):
    rows = [r for r in results["timing"] if r["clock"] == "gpu" and r["percentile"] == 50]
    assert sum(r["slower"] for r in rows) == 48
    assert [r["median_delta_ms"] for r in rows] == pytest.approx([.2025, .2075, .16075, .21275])
    assert rows[0]["median_delta_ms"] != pytest.approx(rows[0]["G2_ms"] - rows[0]["B0_ms"])


def test_memory_buckets(results):
    stock, dual, single, *small = results["memory"]
    assert stock["stock_blocks"] == 109052224
    assert dual["total"] - single["total"] == 13628156
    diff = dual["texture_bytes"] - single["texture_bytes"]
    assert diff == 13644800
    assert diff - (dual["video_bytes"] - single["video_bytes"]) == 6 * (1488 - 336)
    assert all(r["video_bytes"] is r["texture_bytes"] is None for r in small)
