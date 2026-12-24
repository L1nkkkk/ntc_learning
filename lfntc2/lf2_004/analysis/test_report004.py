"""Check the matched budgets, common support, confidence intervals and generated files."""
from pathlib import Path
from statistics import mean
import sys
from xml.etree import ElementTree

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report004 as report
import figures004


@pytest.fixture(scope='module')
def tables():
    return report.build()


def test_archives_and_matrix(tables):
    with pytest.raises(ValueError,match='Archive differs'):
        report.ref.archive(report.EXP,report.ref.RECEIPT)
    assert {k:len(x) for k,x in tables.items()} == dict(
        native=120,summary=30,lods=164,validation=520,attributes=60,costs=60,paired=996,telemetry=4)
    for arch,budget in report.BUDGET.items():
        rows = [x for x in tables['native'] if x['arch']==arch]
        assert len(rows)==40 and {x['bytes'] for x in rows}=={budget}
        assert all(max(x['max_mae'],x['seam_mae'])<=.005 and max(x['max_p99'],x['seam_p99'])<=.025
                   for x in rows)
    assert 0 < report.BUDGET['xr2']/report.BUDGET['match']-1 < .0025


def test_lod_support_and_weights(tables):
    for r in tables['summary']:
        assert r['q35']==pytest.approx(mean(r[k] for k in report.SPANS))
        if r['product']==report.FINAL:
            key = r['arch']
            interior = [z[key] for z in tables['lods'] if z['lod']%1]
            assert len(interior)==140 and mean(interior)==pytest.approx(r['q35'])
            attrs = [z['mse9'] for z in tables['attributes'] if z['arch']==key and z['band']=='q35']
            assert mean(attrs)==pytest.approx(r['mse35'])
    assert sum(z['full_minus_xr2']>0 for z in tables['lods'])==117
    assert all(z['match_minus_xr2']<0 for z in tables['lods'])


def test_old_comparison_and_paired_estimates(tables):
    p = {(x['arm'],x['reference'],x['metric'],x['material']):x for x in tables['paired']}
    assert len(p)==len(tables['paired'])
    x = 'xr2-joint-alc'
    old = p[x,'full-s0-pick','q35','mean']
    assert old['change']==pytest.approx(1.197185,abs=1.e-6)
    assert old['lo']==pytest.approx(1.05924)
    a = p['full-joint-alc',x,'q35','mean']
    b = p['match-joint-alc',x,'q35','mean']
    assert a['lo']==pytest.approx(.560265,abs=1.e-6) and b['hi'] < -2.78
    assert p['full-joint-alc',x,'lod0','mean']['hi'] < 0
    crest = p['full-joint-alc',x,'q35','crest']
    assert crest['lo'] < 0 < crest['hi']
    # The historical checkpoint has no regional archive for XR2 s3000.
    assert p['full-s3000-alc','xr2-s3000-alc','q35','mean']['lo']==''
    assert p['full-joint-alc','full-s6000-alc','q35','mean']['hi'] < 0
    assert p[x,'xr2-s6000-alc','q35','mean']['lo'] > 0


def test_validation_and_costs(tables):
    for arm in report.BUDGET:
        v = [r for r in tables['validation'] if r['arch']==arm and r['phase']=='alc_final']
        best = max(report.BRANCHES,key=lambda b:mean(z['q35'] for z in v if z['branch']==b))
        assert best==('s6000' if arm=='full' else 'joint')
        rows = [r for r in tables['costs'] if r['arch']==arm]
        for n in report.MATERIALS:
            by = {r['branch']:r for r in rows if r['material']==n}
            assert by['s0']['extra_s']==0
            assert by['joint']['extra_s']==by['s6000']['extra_s']>by['s3000']['extra_s']
        assert all(x['sum_s']==pytest.approx(x['warm_s']+x['extra_s']+x['alc_path_s']) for x in rows)


def test_outputs(tables,tmp_path):
    report.ref.export(tmp_path,tables)
    figures004.render(tmp_path,tables)
    assert len(list(tmp_path.iterdir()))==10
    for p in tmp_path.iterdir():
        if p.suffix=='.svg':
            ElementTree.parse(p)
        assert p.read_text('utf8')==(report.HERE/p.name).read_text('utf8')
