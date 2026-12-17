"""CPU tests of TRAIN-001 protocol invariants. No TPS project, Godot or CUDA needed."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pilot001 import ARCHS, budget, digest, history, make_sets, protocol, tensor_hash
from collect001 import needs_refresh
from joint001 import Decks, Joint, initial, l3
from quality001 import CHECKS, GROUPS, lock, measured, p95_boot, spatial
from verify001 import check_history
import encode001
import resize017


@pytest.fixture(scope='module')
def mini():
    old = torch.get_num_threads()
    torch.set_num_threads(min(old,2))
    s = SimpleNamespace(smoke=True,device='cpu',p=protocol(True),key='cpu_test')
    yield s,make_sets(s)
    torch.set_num_threads(old)


def test_recompute_b2():
    old,previous = history()
    p = protocol(False)
    assert p['training']==old['protocol']['training']
    assert p['codec']==old['protocol']['codec']
    assert [budget(256,arm[:2],grid)['total'] for arm,grid in p['history'].items()]==[109946,88656,88106]
    meta = dict(smoke=False,runtime=old,protocol=p)
    for arm in p['history']:
        row = dict(previous[arm],model=dict(previous[arm]['model'],session=digest(meta)))
        check_history(arm,row,meta,previous)
    with pytest.raises(ValueError,match='drift'):
        changed = [dict(q,psnr_channel=q['psnr_channel']-.051) for q in row['quality']]
        check_history(arm,dict(row,quality=changed),meta,previous)
    g,b = (measured(previous[k]) for k in ('G2_256','B0_226'))
    assert g['q35']-b['q35']==pytest.approx(-.700,abs=.001)
    assert g['lod0']-b['lod0']==pytest.approx(.858,abs=.001)
    assert [len(GROUPS[k]) for k in ('q35','ends','intra','cross')]==[35,6,21,14]
    assert p['main']==1024 and p['grids']=={'G2':1024,'B0':913}
    assert p['knots'][-1]*4==12000


def test_decks():
    a = Decks(123)
    first = a.draw(0,13,7)
    b = Decks(987)
    b.restore(a.state())
    rest = a.draw(0,13,32)
    assert torch.equal(rest,b.draw(0,13,32))
    for row in torch.cat([first,rest]).reshape(3,13):
        assert torch.equal(row.sort().values,torch.arange(13))


@pytest.mark.parametrize('arch',ARCHS)
def test_exact_reference_including_wrap(mini,arch):
    s,data = mini
    j = Joint(s,data,arch,'R')
    j.settings = dict(j.settings,steps=17)
    old = initial(arch,j.grid,9,s.p['init_seed'])
    l3.train_sca_joint(old,j.mat,**j.settings)
    for _ in range(j.settings['steps']):
        j.tick()
    assert tensor_hash(*j.model.parameters())==tensor_hash(*old.parameters())


@pytest.mark.parametrize('arch',ARCHS)
def test_resume_and_pairing(mini,tmp_path,arch):
    s,data = mini
    r,t = (Joint(s,data,arch,k) for k in 'RS')
    assert r.initial==t.initial
    for j in [r,t]:
        for _ in range(4):
            j.tick()
        j.flush()
        path = tmp_path/'mid.pt'
        j.save(path)
        j.tick()
        other = Joint(s,data,arch,j.identity[-1]).load(path)
        other.tick()
        assert j.common_hash==other.common_hash and j.index_hash==other.index_hash
        assert tensor_hash(*j.model.parameters())==tensor_hash(*other.model.parameters())
        assert [x['lr'] for x in other.opt.param_groups]==pytest.approx([.00032,.00020])
        # A physical level only takes an Adam step if it received a gradient.
        before,after = [o.state_dict()['state'] for o in (j.opt,other.opt)]
        assert max(float(v['step']) for v in after.values())==5 and before.keys()==after.keys()
        for i in before:
            for name in ('step','exp_avg','exp_avg_sq'):
                assert torch.equal(before[i][name],after[i][name])
        assert all(torch.equal(v,other.audit.layers[k]) for k,v in j.audit.layers.items())
    assert r.common_hash==t.common_hash and r.index_hash!=t.index_hash


def test_odd_codec_equivalent(mini,tmp_path):
    s,data = mini
    j = Joint(s,data,'B0','R')
    j.tick()
    log = []
    h,bank,_ = encode001.prepare(s,data,j,log,tmp_path)
    bank['qat_all'] = encode001.qat(s,data,'B0',h,bank['fast'],j.dims,log,tmp_path)
    assert bank['qat_all']==resize017.qat('B0',j.mat,h,bank['fast'],j.dims,data['train'],s.p['codec'])
    picked,rec = encode001.select('B0',j.mat,h,bank,j.dims,data['select'])
    expected,pre,post = resize017.select('B0',j.mat,h,bank,j.dims,data['select'])
    assert picked==expected and (pre,post)==(rec['before'],rec['after'])
    assert all(sum(x['wins'])==x['touched'] for x in rec['layers'])
    changed = encode001.qat(s,data,'B0',h,bank['fast'],j.dims,log,tmp_path,True)
    assert changed!=bank['qat_all']


def test_region_quantile():
    rng = np.random.default_rng(47)
    degrees = rng.random((16,13))
    counts = rng.multinomial(16,np.full(16,1/16),35)
    expected = [np.quantile(np.repeat(degrees,c,axis=0),.95) for c in counts]
    assert np.allclose(p95_boot(degrees,counts),expected,atol=1e-12)


def test_joint_regions_and_lock(mini):
    s,data = mini
    pred = (data['validation'][1]+.001).clamp(0,1)
    one = spatial(pred,data,s.p)
    rows = {a+k:dict(model=dict(id='same')) for a in ARCHS for k in CHECKS}
    tiles = {k:one for k in rows}
    result = lock(rows,tiles,s.p)
    assert result['earliest']['G2S']=='G2S1'
    assert all(x==[0.,0.] for x in result['paired_q35'].values())
    tiles['G2S1'] = dict(one,mse=(np.array(one['mse'])*2).tolist())
    frozen = lock(rows,tiles,s.p)
    assert frozen['earliest']['G2S']=='G2S2'
    assert frozen['paired_q35']['S1_G2-B0']==pytest.approx([-3.0103]*2,abs=.0001)


def test_refresh_rule():
    def case(a,b,c):
        return dict(stages=dict(float=dict(q35=a)),selection=dict(same=c),
                    validation=dict(quality=[dict(psnr_channel=b,normal_ang_p95=.1)]*41))
    p = protocol(False)
    first = case(30,28,.5)
    assert not needs_refresh(p,first,case(31,29,.5))
    assert needs_refresh(p,first,case(31,29,.51))
    assert needs_refresh(p,first,case(31,28,.1))
