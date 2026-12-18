"""Check aggregation order, signed attribution and paired times on EXP-026."""
import csv
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report26 as report


def test_pinned_archive(tmp_path):
    (tmp_path/"manifest.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="checksum"):
        report.archive(tmp_path)


def test_median_after_pairing():
    x = np.array([.5, .72, .75])
    b = np.array([.7, .60, .74])
    out = report.paired(x, b, x)
    assert out["b0_paired_us"] == pytest.approx(10)
    assert out["b0_wins"] == 1 and out["g2_paired_us"] == 0
    assert out["b0_paired_pct"] == pytest.approx(100*(.75/.74-1))


def test_equal_frames_and_temporal_boundaries():
    vals = [dict(sse=[0, 3]), dict(sse=[0, 6], temporal_pixels=1, temporal_sse=9)]
    raw = dict(pixels={"walk":[[2, 1], [1, 2]]}, errors={"walk":[{"a":x} for x in vals]})
    _, mse, _, _ = report.frame_data(raw, "walk", ["a"])
    assert np.allclose(mse["target"]*report.RGB, [[3], [3]])
    assert np.allclose(mse["temporal"]*report.RGB, [[9]])
    vals[0]["sse"][0] = 1
    with pytest.raises(ValueError, match="Background"):
        report.frame_data(raw, "walk", ["a"])


def test_rebuild(tmp_path):
    report.build(report.HERE.parent/"data", tmp_path)
    def table(name):
        with (tmp_path/(name+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    models = {q["arm"]:q for q in table("models")}
    assert len(models)==11 and float(models[report.X]["q35_d_g2"]) == pytest.approx(1.065334, abs=1e-6)
    assert float(models[report.X]["q35_d_b0_seed0"])<-.5<float(models[report.X]["q35_d_b0_seed1"])
    assert sum(float(t["train_excluding_reuse_s"])>0 for t in table("costs"))==64
    assert len(table("frames"))==358
    assert sum(int(t["n"]) for t in table("compute"))==25920
    assert len(table("viewport"))==192
    for track in report.ROUTES:
        scores = [t for t in table("frames") if t["track"]==track and t["scope"]=="target"]
        route = next(t for t in table("views") if t["track"]==track and t["scope"]=="target")
        assert len(scores)==60
        assert float(route[report.X]) == pytest.approx(report.db(np.mean(
            [10**(-float(t[report.X])/10) for t in scores])), abs=1e-6)
        rows = [t for t in table("pooled") if t["track"]==track and t["kind"]=="lod"]
        assert len(rows)==7
        for field in ("pixel_pct", "savings_g2_to_x_share_pct", "x_vs_b0_extra_share_pct"):
            assert sum(float(t[field]) for t in rows)==pytest.approx(100.)
        assert any(float(t["x_vs_b0_extra_share_pct"])<0 for t in rows)
