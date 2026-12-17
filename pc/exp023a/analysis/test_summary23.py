"""Reproduction and negative controls for EXP-023A."""
from pathlib import Path
from statistics import mean
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import charts23
import summarize23 as exp


@pytest.fixture(scope='module')
def tables():
    return exp.build()


def pick(table, **fields):
    matches = [r for r in table if all(r[k] == v for k, v in fields.items())]
    assert len(matches) == 1
    return matches[0]


def test_source_hash(tmp_path):
    fake = tmp_path/'fake.json'
    fake.write_text('{}')
    with pytest.raises(ValueError, match='Archive changed'):
        exp.read(fake, exp.RECEIPT)


def test_scales():
    buckets = exp.SLICES
    assert sorted(buckets['intra21']+buckets['cross14']) == exp.INNER
    assert sorted(buckets['int6']+exp.INNER) == exp.ALL
    assert len(buckets['intra21']) == 21 and len(buckets['cross14']) == 14
    assert sum((buckets[f'span{j}{j+1}'] for j in range(5)), []) == exp.INNER


def test_mse_before_log_and_scalar_bias():
    frames = [dict(target_mse=m, mse=m, target_rgb_mean_u8=v)
              for m, v in [(0.01, 110), (0.09, 90)]]
    ref = [dict(target_rgb_mean_u8=100)]*2
    row = exp.frame_stats(frames, ref)
    assert row['target_db'] == pytest.approx(exp.db(0.05))
    assert row['target_db'] != pytest.approx(mean([exp.db(.01), exp.db(.09)]))
    assert row['mean_bias_u8'] == 0
    assert row['dc_mse'] == pytest.approx((10/255)**2)
    assert row['residual_db'] == pytest.approx(exp.db(.05-(10/255)**2))
    with pytest.raises(ValueError):
        exp.frame_stats(frames, ref[:1])


def test_predeclared_gate(tables):
    primary = tables['gate'][0]
    assert primary['passed'] and primary['delta_db'] == pytest.approx(4.017022717)
    assert primary['delta_inner35'] == pytest.approx(4.612713419)
    assert primary['delta_jod'] == pytest.approx(.74748218)
    assert primary['min_delta_jod'] == pytest.approx(.085526466)
    edge = dict(delta_db=.5, delta_jod=0., min_delta_jod=-.1)
    assert exp.gate(edge, 0.)
    assert not exp.gate(edge, -.001)
    for k in edge:
        assert not exp.gate({**edge, k:edge[k]-.001}, 0.)


def test_reversal_and_controls(tables):
    old = pick(tables['summary'], test='G2_L', base='B0_L')
    new = pick(tables['summary'], test='G2_FR', base='B0_FR')
    assert (old['wins'], new['wins']) == (414, 35)
    assert old['delta_db'] == pytest.approx(1.53187103)
    assert new['delta_db'] == pytest.approx(-4.33427921)
    assert new['delta_pooled_db'] == pytest.approx(-1.4290144)
    assert new['without_pan_db'] == pytest.approx(-1.40437186)
    pairs = [r for r in tables['pairs'] if r['test']=='G2_FR' and r['base']=='G2_F']
    assert len(pairs) == 4 and all(x['delta_jod'] < 0 for x in pairs)
    pan = pick(pairs, track='pan')
    assert pan['dc_reduction']/pan['mse_reduction'] == pytest.approx(.997113, abs=.00001)
    assert pick(tables['coverage'], track='pan')['column_pct'] == pytest.approx(99.801727)


def test_stages_and_parent(tables):
    assert len(tables['materials']) == 120+12
    assert len(tables['lod']) == 22*41
    g = pick(tables['factors'], size='256', arch='G2', test='FR', base='B2')
    assert g['inner35'] == pytest.approx(-11.1617348) and g['inner35_wins'] == 0
    b = pick(tables['stages'], size='native', arch='B0', arm='L', section='inner35')
    assert b['float']-b['clipped'] == pytest.approx(21.327558)
    for row in tables['attributes']:
        assert sum(row[k+'_pct'] for k in exp.ATTR) == pytest.approx(100)
    for arch, size in [('G2', 54850016), ('B0', 68478172)]:
        assert {r['total'] for r in tables['costs'] if r['size']=='native' and r['arch']==arch} == {size}


def test_checked_in_tables_and_figure(tables, tmp_path):
    exp.write_tables(tmp_path, tables)
    for name in tables:
        assert (tmp_path/f'{name}.csv').read_text(encoding='utf-8') == (
            exp.HERE/f'{name}.csv').read_text(encoding='utf-8')
    assert charts23.lod_figure(tables['lod']) == (exp.HERE/'lod.svg').read_text(encoding='utf-8')
