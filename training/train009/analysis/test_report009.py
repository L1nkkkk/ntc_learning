"""Regression checks on the verified numerical archives and the published tables."""
import csv
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report009 as report


def rows(name):
    with (report.HERE/(name+'.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope='module')
def data():
    p,raw = report.load()
    return p,raw,*report.measures(raw)[:2]


def test_archive_and_prior_models(data):
    _,raw,v,n = data
    assert raw['gate']==dict(status='validation_failed',timed=None)
    assert not report.passes((v[1:]-v[0]).mean((1,2))).any()
    assert len(report.audit(raw,v))==16
    assert n.shape==(9,2,4,5)
    assert len(rows('models'))==72 and len(rows('lods'))==2952


def test_metric_signs_and_delta(data):
    _,raw,v,n = data
    assert report.passes(-report.LIMITS*report.SIGN)
    assert not report.passes([0,0,0,0,.2001])
    np.testing.assert_allclose((v[3]-v[0]).mean((0,1))[:2],[.02026215,-.20739075],atol=1e-7)
    a = (n[3]-n[1]).reshape(8,5)
    assert (a*report.SIGN>0).all()
    np.testing.assert_allclose(a.mean(0)[[0,1,4]],[.19676804,.25239354,-.22030258],atol=1e-7)
    for row in rows('paired'):
        if row['material']=='all':
            i,j = [report.TAGS.index(row[t]) for t in ('candidate','reference')]
            k = report.METRICS.index(row['metric'])
            assert np.isclose((n[i]-n[j])[...,k].mean(),float(row['native']))
            assert float(row['low'])<=float(row['high'])


def test_calibration_control(data):
    row = report.layers(data[1])[:8]
    assert all(x['choice'][1]=='F' and abs(x['potential_lod0'])<1e-8 for x in row)
    assert [r['choice'] for r in row[:4]]==[r['choice'] for r in row[4:]]
    assert all(r['fixed_F1_span3']==r['fixed_F1_span4']==0 for r in row)
    assert np.isclose(np.mean([r['F1_lod0'] for r in row]),.203851,atol=1e-6)


def test_exploration_cannot_select_on_native(data):
    _,_,v,n = data
    fake = np.zeros((9,4,20,5))
    summary,details = report.mixtures(v,n,fake)
    _,changed = report.mixtures(v,n[::-1],fake)
    assert [r['validation'] for r in summary]==[0,23,2]
    assert summary[1]['native_mean']==9
    recipes = lambda rows:[tuple(r[k] for k in report.MATS) for r in rows]
    assert recipes(details)==recipes(changed)==recipes(rows('mixtures'))
    assert all(d['floor'].startswith('pca-') for d in details)
    assert all(r['native_bounds']=='False' for r in rows('mixtures'))


def test_uncertainty_matches_original_veto(data):
    # Original veto compares upper bounds of *loss*, not upper bounds of an improvement.
    sys.path.insert(0,str(report.HERE.parent))
    import gates009
    p,raw,_,_ = data
    audit = gates009.veto(p,'random-alc',raw['native'],False)
    assert audit['status']=='holdout_failed'
    by = {r['metric']:r for r in rows('paired') if
          (r['candidate'],r['reference'],r['material'])==('random-alc','long','all')}
    for k,metric in enumerate(report.METRICS):
        row = by[metric]
        interval = sorted(-report.SIGN[k]*float(row[x]) for x in ('low','high'))
        np.testing.assert_allclose(interval,[audit['lo'][k],audit['hi'][k]],atol=1e-7)


def test_region_sum_recovers_view_psnr(data):
    raw = data[1]
    regions = report.regions(raw)
    views,frames = report.stats.scenes(raw)
    assert len(regions)==1764 and len(frames)==2187
    for v in views:
        if v['scope']=='target' and v['view']!='mean_stills':
            parts = [r for r in regions if r['view']==v['view'] and r['tag']==v['arm']]
            assert len(parts)==28
            assert np.isclose(sum(a['fraction'] for a in parts),1.)
            assert np.isclose(report.stats.db(sum(a['mse'] for a in parts)),v['psnr'])


def test_component_times_exclude_unselected_work(data):
    _,components = report.stage_tables(data[1])
    for r in components:
        if r['start']=='long':
            assert 'lite_sum_s' not in r
            continue
        assert np.isclose(r['lite_sum_s'],sum(r[k] for k in ('lite_encode_s','lite_qat_s','refit_lite_s')))
        assert r['lite_sum_s']<r['base_sum_s']<r['alc_sum_s']
