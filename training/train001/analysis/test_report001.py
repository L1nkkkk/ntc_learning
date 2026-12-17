"""Check the paper tables against independent readings of the frozen pilot."""
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

BASE = Path(__file__).resolve().parents[1]
OUT = BASE/'analysis/pilot'


def rows(key):
    with (OUT/(key+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope='module')
def raw():
    return json.loads((BASE/'data/pilot/raw.json').read_text('utf8'))


def test_scope_and_sign(raw):
    pairs = rows('contrasts')
    assert len(raw['held'])==8 and len(raw['models'])==10
    for p in pairs:
        if p['domain']=='held' or 'wide' in p['contrast']:
            assert not p['lower_q35'] and not p['upper_q35']
        if p['domain']=='held':
            assert 'wide' not in p['contrast']
            def q(tag):
                return sum(x['psnr_channel'] for x in raw['held'][tag]['quality'] if x['lod']%1)/35
            assert float(p['q35'])==pytest.approx(q(p['left'])-q(p['right']),abs=1e-8)
        if p['contrast'].endswith('_G2-B0'):
            assert float(p['q35'])<0<float(p['lod0'])
            if p['upper_q35']:
                assert float(p['upper_q35'])<0


def test_rank_change_and_coverage(raw):
    data = {(x['tag'],x['stage']):float(x['q35']) for x in rows('codec')}
    for k in ('R1','R2','S1','S2'):
        for stage in ('float','u8','fast'):
            assert data['G2'+k,stage]>data['B0'+k,stage]
        for stage in ('qat','selected','refit','vulkan'):
            assert data['G2'+k,stage]<data['B0'+k,stage]
    for arch in ['G2','B0']:
        tag = arch+'R2'
        assert raw['models'][tag]['candidates']==raw['models'][tag+'_wide']['candidates']
        assert data[tag+'_wide','vulkan']-data[tag,'vulkan']>data[tag,'vulkan']-data[arch+'R1','vulkan']
    for x in rows('selection'):
        c = raw['models'][x['tag']]['candidates']
        assert c['rotate']==c['basic'] and len(set(c.values()))==4 and x['basic']=='0'
        assert int(x['n_touched'])==sum(int(x[k]) for k in ('fast','rotate','basic','slow','qat_all'))


def test_normal_contribution_and_figures(raw):
    p = next(v for v in rows('attributes') if (v['domain'],v['recipe'],v['band'])==('held','R2','far'))
    ids = [i for i in range(17,40) if i%8]
    def excess(key):
        return sum(raw['held']['G2R2']['quality'][i][key]-raw['held']['B0R2']['quality'][i][key] for i in ids)/21
    assert float(p['normal_mse_contribution'])==pytest.approx(excess('normal_mse')/3,abs=6e-10)
    assert excess('normal_mse')/(3*excess('mse_channel'))==pytest.approx(.788253,abs=.00001)
    for key in ('lod','stages','G2','B0'):
        assert ET.parse(OUT/(key+'.svg')).getroot().attrib['role']=='img'


def test_no_speed_gate():
    assert sorted(r['tag'] for r in rows('gate') if r['eligible']=='1')==['B0R2','G2R2']
    assert all(float(r['peak_layer_zero_gradient_fraction'])==0 for r in rows('coverage')
               if int(r['step'])>=1500)
