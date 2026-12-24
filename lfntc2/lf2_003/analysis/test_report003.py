"""Regression and consistency checks on the three frozen numerical archives."""
from pathlib import Path
from statistics import mean
import sys
from xml.etree import ElementTree

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report003 as report
import figures003


@pytest.fixture(scope='module')
def tables():
    return report.build()


def test_interior_endpoint_and_linear_weights():
    m = np.full(41, 1.e-4)
    m[9:24] = .001
    m[::8] = .01
    s = report.scores(m, 2.)
    assert s['q35'] == pytest.approx(36)
    assert s['lod2'] == pytest.approx(20)
    assert s['mid14'] == pytest.approx(30)
    assert s['far14'] == pytest.approx(40)
    assert s['l11'] == pytest.approx(.006+.4*.0023/5)
    m[16] = .1
    assert report.scores(m, 2.)['q35'] == s['q35']
    with pytest.raises(ValueError):
        report.db(m[1:])
    m[7] = np.nan
    with pytest.raises(ValueError):
        report.db(m)


def test_wrong_receipt():
    with pytest.raises(ValueError, match='Archive differs'):
        report.archive(report.EXP, report.PREV)


def test_matrix_and_readback(tables):
    assert {k:len(v) for k,v in tables.items()} == dict(
        native=76, summary=19, lods=164, attributes=32, validation=308, costs=40, signal=100, paired=102)
    for r in tables['native']:
        assert max(r['max_mae'],r['seam_mae']) <= .005
        assert max(r['max_p99'],r['seam_p99']) <= .025
    v = {x['model']:x for x in tables['summary']}
    assert v['joint-alc']['bytes']/v['b0']['bytes'] == pytest.approx(.80131615)
    assert v['joint-alc']['q35']-v['b0']['q35'] == pytest.approx(1.197185)
    assert v['joint-alc']['normal_p95']-v['b0']['normal_p95'] == pytest.approx(-1.11356)


def test_native_materials_and_selected_layers(tables):
    q = {(r['material'],r['model']):r['q35'] for r in tables['native']}
    for m in report.MATERIALS:
        assert q[m,report.WIN] > q[m,'s1500-alc'] > q[m,'b0']
        assert q[m,'s1500-pick'] > q[m,'b0']
        for t in ('large_t-alc','base_t-alc'):
            assert q[m,t] < q[m,report.WIN]
        for a in report.STARTS+report.JOINT:
            assert q[m,a+'-alc'] > q[m,a+'-pick']
    lods = tables['lods']
    assert sum(r['change']>0 for r in lods) == 144
    assert sum(r['change']>0 and r['lod']%1!=0 for r in lods) == 124
    assert {r['material'] for r in lods if r['lod']==2 and r['change']<0} == {'weave','floor'}


def test_shared_start_and_validation_order(tables):
    rows = tables['validation']
    q = {(r['material'],r['arm'],r['phase']):r['q35'] for r in rows}
    for name in report.MATERIALS:
        for a in report.JOINT:
            for p in ('fp32','fp16','fast'):
                assert q[name,a,p] == pytest.approx(q[name,'s6000',p], abs=1e-5)
    def best(arms, mode):
        return max(arms, key=lambda a:mean(q[n,a,mode+'_final'] for n in report.MATERIALS))
    assert best(report.STARTS,'pick') == 's6000'
    assert best(report.STARTS+report.JOINT,'alc') == 'joint'
    assert best(('base_t','large_t'),'alc') == 'base_t'


def test_lod2_reversal_validation(tables):
    v = {(r['material'],r['arm'],r['phase']): r for r in tables['validation']}
    def gap(n, phase):
        return v[n,'joint',phase]['lod2'] - v[n,'b0',phase]['lod2']
    for n in ('weave','floor'):
        assert gap(n,'fp32') > 4
        assert gap(n,'direct') < 0
        assert v[n,'b0','direct']['normal_p95'] == ''
    assert gap('weave','fast') > 1.6
    assert gap('floor','fast') < -.9


def test_paired_uncertainty_and_signal(tables):
    p = {(x['material'],x['arm'],x['reference'],x['metric']):x for x in tables['paired']}
    assert p['mean',report.WIN,'b0','q35']['lo'] == pytest.approx(1.05924)
    assert p['mean',report.WIN,'b0','lod2']['lo'] < 0 < p['mean',report.WIN,'b0','lod2']['hi']
    for material in ('floor','weave'):
        assert p[material,report.WIN,'b0','lod2']['hi'] < 0
    for a,shift in [('self',.24345),('base_t',.05145),('large_t',.04585)]:
        t = p['mean',a+'-alc','delta-alc','q35']
        assert t['lo'] < 0 < t['hi']
        assert p['mean',a+'-alc',report.WIN,'q35']['hi'] < 0
        samples = [r for r in tables['signal'] if r['arm']==a]
        assert len(samples) == 20
        assert mean(x['relative_target_shift'] for x in samples) == pytest.approx(shift,abs=1e-5)


def test_regenerate_outputs(tables, tmp_path):
    report.export(tmp_path, tables)
    figures003.render(tmp_path, tables)
    assert len(list(tmp_path.iterdir())) == 11
    for path in tmp_path.iterdir():
        if path.suffix == '.svg':
            ElementTree.parse(path)
        assert path.read_text('utf8') == (report.HERE/path.name).read_text('utf8')
