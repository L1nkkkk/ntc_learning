"""CPU-only regression checks for the published archive and pair-first summaries."""
import csv
from pathlib import Path
from statistics import median
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report27 as report


@pytest.fixture(scope='module')
def tables(tmp_path_factory):
    folder = tmp_path_factory.mktemp('exp027')
    report.rebuild(HERE.parent/'data',folder)
    return folder


def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def test_archive_and_all_dispatches(tables):
    meta, raw = report.load(HERE.parent/'data')
    assert meta['cohort']=='lf2' and all(not x for x in meta['changed_vs_026'].values())
    mat = raw['materials']
    assert sum(len(t['gpu_test']['timings']) for t in mat.values())==18144
    ratios = []
    for row in mat.values():
        dispatch = {(r,k):n for r,j,k,n in row['gpu_test']['timings'] if j==12}
        ratios.append(median(dispatch[r,report.X]/dispatch[r,report.B] for r in range(18)))
    result = next(r for r in read(tables/'compute.csv') if r['tag']==report.X and r['pattern']=='ramp')
    assert float(result['b0_full_pct'])==pytest.approx((median(ratios)-1)*100)
    assert float(result['us'])==pytest.approx(118.848)
    assert len(read(tables/'per_material.csv'))==1008


def test_viewport_pairing(tables):
    tr = {(x['track'],x['tag'],x['stat']):x for x in read(tables/'viewport.csv')}
    assert tr['walk',report.X,'p50']['within_3pct']=='8'
    hold = tr['holdout',report.X,'p50']
    assert hold['within_3pct']=='4'
    assert float(hold['paired_pct'])==pytest.approx(2.91457,abs=1.e-5)
    assert float(hold['ratio_of_medians_pct'])>19
    assert float(hold['loo_min_pct'])<3<float(hold['loo_max_pct'])


def test_quality_uses_35_interiors(tables):
    lod = read(tables/'lod.csv')
    q = {x['tag']:float(x['q35']) for x in read(tables/'quality.csv') if x['material']=='mean'}
    values = [float(r['mse9']) for r in lod if r['tag']==report.C and not float(r['lod']).is_integer()]
    assert len(values)==140
    assert q[report.C]==pytest.approx(-10*np.mean(np.log10(values)))
    assert q[report.X]-q[report.C]==pytest.approx(2.883825,abs=1.e-6)
    assert q[report.C]==q['C2_dynamic']==q['C2_wave']


def test_af_and_figures(tables):
    rows = read(tables/'af.csv')
    assert len(rows)==432
    leaks = [r for r in rows if r['path']=='scaled_af4' and r['above_1pct']=='1']
    assert len(leaks)==24
    assert [r['angle'] for r in leaks if int(r['ratio'])<=4]==['45']*6
    for f in ('timing.svg','chain.svg'):
        assert ET.parse(tables/f).getroot().tag.endswith('svg')
