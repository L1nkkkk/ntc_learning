"""Checks for paired averaging, masking and the formal EXP-025 archive."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report25 as r


@pytest.fixture(scope="module")
def data():
    return r.read_archive(r.HERE.parent/"data")


def test_camera_and_temporal_averaging(data):
    rows, frames = r.views(data)
    walk = [x for x in frames if x["scope"] == "target"]
    assert len(walk) == 60
    assert all(x["g2_minus_full"] < 0 < x["g2_minus_matched"] for x in walk)
    t = [x for x in frames if x["scope"] == "temporal"]
    assert [x["frame"] for x in t] == list(range(1, 60))
    assert all(x["g2_minus_full"] < 0 < x["g2_minus_matched"] for x in t)
    for scope, values in [("target", walk), ("temporal", t)]:
        pooled = next(x for x in rows if x["track"] == "walk" and x["scope"] == scope)
        for a in r.METHODS:
            db = np.array([x[a] for x in values])
            expected = -10*np.log10(np.mean(10**(-db/10)))
            assert pooled[a] == pytest.approx(expected)
            assert pooled[a] < db.mean()


def test_static_orders_and_signed_shares(data):
    rows, _ = r.views(data)
    shots = {x["track"]: x for x in rows if x["scope"] == "target" and x["track"] in r.STILLS}
    assert len(shots) == 5 and all(x["g2_minus_full"] < 0 for x in shots.values())
    assert [k for k in shots if shots[k]["g2_minus_matched"] < 0] == ["crest"]
    parts = list(r.breakdown(data, "stills", r.STILLS))
    for kind in ["material", "lod", "material_lod"]:
        for metric in ["pixel_pct", "saved_vs_matched_pct", "extra_vs_full_pct"]:
            assert sum(x[metric] for x in parts if x["kind"] == kind) == pytest.approx(100)
    tail = next(x for x in parts if x["key"] == "6+")
    assert all(tail[a+"_sse"] == 0 for a in r.METHODS[1:])
    assert tail["g2_minus_matched"] == ""


def test_uv_curve_and_payload(data):
    scores = list(r.uv_scores(data))
    curve = list(r.lod_curve(data))
    assert [x["lod"] for x in curve] == [j/8 for j in range(41)]
    assert all(x["g2_minus_full"] < 0 < x["g2_minus_matched"] for x in curve)
    ET.fromstring(r.svg(curve))
    for a in r.METHODS[1:]:
        q = {x["lod_set"]: x for x in scores if x["material"] == "mean" and x["method"] == a}
        interior = [v[a] for j, v in enumerate(curve) if j % 8]
        assert q["q35"]["psnr_channel"] == pytest.approx(np.mean(interior))
        assert .6*q["within21"]["psnr_channel"] + .4*q["across14"]["psnr_channel"] == pytest.approx(np.mean(interior))
    sizes = {a: {row["total"] for row in r.costs(data) if row["method"] == a} for a in r.METHODS}
    assert sizes == dict(bc7={4194384}, b0_full={1756026}, g2_full={1407056}, b0_matched={1403626})


def test_receipt_fails_closed(tmp_path):
    (tmp_path/"manifest.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="hash"):
        r.read_archive(tmp_path)
