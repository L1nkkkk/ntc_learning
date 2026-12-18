"""Regression tests on the archived measurements. No CUDA, Godot or source textures needed."""
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report008 as r


def test_spatial_quantile_repeats_tiles():
    counts = np.array([1, 3, 2])
    angles = np.array([8, 9, 3, 2, 1, 4])
    draws = np.array([[1, 1, 1], [2, 1, 0], [0, 0, 3]])
    exact = [np.quantile(np.repeat(angles, np.repeat(w, counts)), .95) for w in draws]
    np.testing.assert_allclose(r.regional_p95(angles, counts, draws), exact)


def test_interiors_exclude_integer_endpoints():
    q = np.arange(41, dtype=float)
    q[::8] = 500.
    np.testing.assert_allclose(r.measures(q, 8.), [20., 500., 20., 20., 8.])
    q[1:8] = 7
    v = r.named(r.measures(q, 8.))
    assert v['even21'] == 21. and v['odd14'] == 20. and v['q35'] == 20.6


def test_boundaries():
    assert r.interval_status(-.044, .1, -.044, False)=='pass'
    assert r.interval_status(-.5, -.3, -.5, True)=='uncertain'
    assert r.interval_status(-.7, -.5, -.5, True)=='fail'


def test_matrix_and_main_comparisons():
    _, raw = r.read()
    rows = r.timings(raw)
    assert len(rows)==40 and sum(v['primary'] for v in rows)==32
    t = {a:np.array([x['through_accept'] for x in rows if x['arm']==a]) for a in r.TAGS}
    np.testing.assert_allclose([t[a].mean() for a in r.TAGS],
                               [222.977, 224.773, 110.260, 59.348], atol=.0006)
    assert (t['short']<=60).sum()==6 and not raw['lock']['qualified']
    rows = r.pilot(raw)
    assert len(rows)==36
    regret = {}
    for x in rows:
        key = x['recipe'], x['step']
        if x['step']<3000:
            regret[key] = max(regret.get(key, -np.inf), x['worst_ratio'])
    assert min(regret, key=regret.get)==('random',1500)
    np.testing.assert_allclose(min(regret.values()), raw['lock']['max_regret'])


def test_exchange_and_views():
    meta, raw = r.read()
    assert all(row['matches']==row['total'] for row in r.crosscheck(meta, raw))
    views, frames = r.scenes(raw)
    assert len(views)==30 and len(frames)==729
    assert all(row['arm']!='impl' for row in views)
    v, = [row for row in views if (row['arm'], row['view'], row['scope'])==('ref','holdout','target')]
    np.testing.assert_allclose(v['psnr'],41.22434763)
    vals = [row['mse'] for row in frames if (row['arm'],row['view'],row['scope'])==('ref','holdout','target')]
    assert v['psnr']==r.db(np.mean(vals)) and not np.isclose(v['psnr'],np.mean(r.db(vals)))


def test_archived_intervals():
    with (r.HERE/'paired.csv').open(encoding='utf8') as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows)==375
    lookup = {(x['arm'],x['base'],x['scope'],x['metric']):x for x in rows}
    assert all(lookup['impl','ref','overall',metric]['marginal_test']=='pass' for metric in r.METRICS)
    assert lookup['impl','b0','overall','q35']['marginal_test']=='uncertain'
    assert lookup['short','ref','overall','q35']['marginal_test']=='fail'
    assert float(lookup['impl','ref','1/floor','q35']['delta'])<-.09
