"""Numerical regression tests for the archived LF2-002 report and the separate CPU pilot."""
from pathlib import Path
from statistics import mean
import sys
from xml.etree import ElementTree

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report002 as report
import figures002


@pytest.fixture(scope='module')
def tables():
    return report.build()


def test_interior_masks_and_linear_loss():
    a = np.full((41, 9), 1.e-4)
    a[9:24] = 1.e-3
    a[::8] = 1.e-2
    scores, _ = report.scores(a)
    assert scores['q35'] == pytest.approx(36)
    assert scores['mid14'] == pytest.approx(30)
    assert scores['lod0'] == scores['lod2'] == pytest.approx(20)
    assert scores['l11'] == pytest.approx(.006 + .4*(.002+.0003)/5)
    with pytest.raises(ValueError):
        report.scores(a[:-1])


def test_reject_wrong_aggregate():
    row = report.read(report.ROOT/'data/raw.json')['main']['floor']['reference']
    row['q35'] += .001
    with pytest.raises(ValueError, match='q35'):
        report.checked(row)


def test_archives_and_selection(tables):
    rows = tables['holdout']
    assert len(rows) == 12 and {r['step'] for r in rows} == {6000}
    assert [r['arm'] for r in rows if r['teacher']] == ['large']*4
    assert len([x for x in tables['screen'] if x['step'] == 768]) == 28
    assert sum(x['steps'] for x in tables['costs']) == 106272
    assert sum(x['snapshots_B'] for x in tables['costs']) == 3731950690
    for arm, q in zip(report.ARMS, [52.036365, 62.332158, 62.837777]):
        assert mean(r['q35'] for r in rows if r['arm'] == arm) == pytest.approx(q, abs=1e-6)


def test_per_lod_pairs_and_constant_ao(tables):
    rows = tables['lods']
    assert len(rows) == 492 and max(x['ao_mse'] for x in rows) < 1e-15
    groups = {(r['material'], r['lod']): {} for r in rows}
    for r in rows:
        groups[r['material'], r['lod']][r['arm']] = r['psnr']
        assert sum(r[k] for k in ('rgb_sse','xyz_sse','rough_mse','metal_mse','ao_mse')) == pytest.approx(9*r['mse'])
    assert len(groups) == 164
    assert all(min(v['base'], v['large']) > v['xr2'] for v in groups.values())
    assert [k for k, v in groups.items() if v['large'] < v['base']] == [('floor', 3)]


def test_same_pool_validation_comparison(tables):
    val = {(r['material'], r['arm'], r['step']): r for r in tables['validation']}
    gains = []
    for name in {k[0] for k in val}:
        base = val[name, 'base', 6000]
        large = val[name, 'large', 3000]
        assert base['q35'] > large['q35'] and base['extra_s'] < large['extra_s']
        gains.append(val[name, 'xr2', 6000]['q35'] - val[name, 'warm', 0]['q35'])
    assert mean(gains) == pytest.approx(8.412, abs=.001)


def test_cpu_pairing():
    rows = list(report.paired_cpu())
    pairs = [r for r in rows if r['pool'] == 'reserved']
    assert len(pairs) == 4 and all(r['phase'] == 'final_reserved' and r['q35'] > 0 for r in pairs)
    assert mean(r['q35'] for r in pairs) == pytest.approx(2.472703, abs=1e-6)
    assert mean(r['lod0'] for r in pairs) == pytest.approx(2.88334, abs=1e-6)


def test_regenerate_outputs(tables, tmp_path):
    figures002.render(tmp_path, tables)
    for key, values in tables.items():
        report.write(tmp_path/(key+'.csv'), values)
    for path in tmp_path.iterdir():
        if path.suffix == '.svg':
            ElementTree.parse(path)
        assert path.read_text('utf8') == (report.HERE/path.name).read_text('utf8')
