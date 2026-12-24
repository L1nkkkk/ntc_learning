"""Offline checks for LF2-001 tables. Requires the committed archives, NumPy and pytest."""
from pathlib import Path
from statistics import mean, median
import sys
import xml.etree.ElementTree as xml

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_lf2 as report
from figures_lf2 import render


@pytest.fixture(scope='module')
def tables():
    return report.rebuild()


def test_q35_excludes_all_integer_endpoints():
    a = np.full(41, 1.e-4)
    a[::8] = 1.e-2
    m = report.metrics(a)
    assert m['q35'] == m['even21'] == m['odd14'] == 40
    assert m['lod0'] == m['lod2'] == 20
    assert m['l11'] == pytest.approx(.00604)
    with pytest.raises(ValueError):
        report.metrics(a[:40])


def test_locked_result_and_distinct_comparators(tables):
    q = {r['versus']: r for r in tables['intervals'] if r['metric'] == 'q35'}
    assert q[report.REF]['min_case'] < -.044 < q[report.REF]['lo'] < 0 < q[report.REF]['hi']
    assert q['b0']['hi'] < -.4
    assert {r['tag'] for r in tables['timing']} == {report.BASE, report.REF}
    times = [r['through_accept'] for r in tables['timing'] if r['tag'] == report.BASE]
    assert len(times) == 6 and max(times) < 60
    assert mean(times) == pytest.approx(44.34168, abs=.00001)
    ratios = [r['through_accept_speedup'] for r in tables['speedups']]
    assert min(ratios) > 2 and median(ratios) == pytest.approx(2.06586, abs=1.e-5)


def test_paired_alc_tradeoff(tables):
    def index(tag):
        return {(r['material'],r['seed']): r for r in tables['models'] if r['tag'] == tag}
    a, b, d = map(index, (report.ALC,report.BASE,'b0'))
    assert len(a) == 8 and a.keys() == b.keys() == d.keys()
    assert all(a[k]['q35'] > b[k]['q35'] and a[k]['lod0'] > b[k]['lod0'] for k in a)
    assert all(a[k]['normal_p95'] < b[k]['normal_p95'] and a[k]['alc'][1]=='F' for k in a)
    assert sum(a[k]['lod2'] < b[k]['lod2'] for k in a) == 6
    assert all(a[k]['lod2'] < d[k]['lod2'] for k in a)
    assert {k[0] for k in a if a[k]['q35'] > d[k]['q35']} == {'crest'}


def test_validation_and_pool_are_separate(tables):
    steps = {(r['material'],r['seed'],r['stage']): r for r in tables['stages']
             if r['tag'] == report.BASE}
    for i in report.NAMES:
        for s in ('0','1'):
            fast, qat, final = (steps[i,s,k] for k in ('fast','direct','final'))
            assert qat['pool_l11'] < fast['pool_l11']
            assert final['val_l11'] < fast['val_l11'] < qat['val_l11']


def test_fixed_head_layer_choices(tables):
    opts = tables['layers']
    assert len(opts)==8 and all(o['eligible']==64 for o in opts)
    assert all(o['fast_F1_lod0']>0 and o['best_lod0_gain']==0 for o in opts)
    assert all(o['fast_F1_s34']==o['fast_F1_s45']==0 for o in opts)
    assert mean(o['best_q35_gain'] for o in opts) < .001
    assert mean(o['focus_mid14'] for o in opts) == pytest.approx(.05227, abs=1.e-5)
    assert mean(o['focus_q35'] for o in opts) < 0


def test_static_figures(tmp_path,tables):
    render(tmp_path,tables)
    for name in ('lod','time','long'):
        path = tmp_path / (name+'.svg')
        svg = xml.parse(path).getroot()
        assert svg.findtext('{*}title') and svg.findtext('{*}desc')
        assert svg.findall('.//{*}text')
