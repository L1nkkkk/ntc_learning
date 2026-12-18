"""CPU-only unit and integration checks. No game assets, GPU or Godot required."""
from copy import deepcopy
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import protocol009 as pr
import alc009 as a
import codec009 as codec
import gates009 as gates
import study009 as study
import verify009 as verify
import encode008 as enc
import kernel008 as k


@pytest.fixture(scope='module')
def mini():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    s = SimpleNamespace(p=pr.recipe(True),device='cpu',Joint=pr.Joint,smoke=True,key='quality-only')
    x = torch.rand(128,128,9,generator=torch.Generator().manual_seed(19))
    x[...,8] = 1
    mat = pr.fit.m.material('t9',x.numpy())
    levels = [x]
    while len(levels[-1])>1:
        levels.append(pr.fit.m.down(levels[-1],mat))
    yield s,mat,levels,enc.datasets(s,mat,levels)
    torch.set_num_threads(n)


def fresh(mini):
    s,mat,_,_ = mini
    return pr.fit.trajectory(s,mat,pr.ARM,0,'test')


def test_protocol():
    p = pr.recipe(False)
    assert pr.prev.signature()==pr.PREVIOUS
    assert p['steps_short']==1500 and p['steps_long']==3000 and p['codec']['steps']==128
    assert len(list(pr.pairs(p)))==8
    assert pr.pc.budget(p,pr.ARM)['total']==1407132
    assert p['codec']['probes']==4096 and p['calibration']==96
    assert [pr.pc.pair(pr.ARM,i) for i in range(6)]==[
        ((0,i),(0,j)) for i,j in [(0,1),(0,1),(2,1),(2,3),(4,3),(4,5)]]


def test_quadrature():
    rng = torch.Generator().manual_seed(91)
    x = torch.randn(16,16,4,generator=rng,dtype=torch.double)
    W = torch.randn(9,4,generator=rng,dtype=x.dtype)
    assert torch.equal(a.image(a.blocks(x)),x)
    total = 0.
    for u,v in product([.5-.5/np.sqrt(3),.5+.5/np.sqrt(3)],repeat=2):
        row = torch.lerp(x,x.roll(-1,1),float(u))
        total += float((torch.lerp(row,row.roll(-1,0),float(v))@W.T).square().sum(-1).mean())/4
    assert abs(a.energy(x,W.T@W)-total)<1e-11


def test_colored_update_matches_brute_force():
    rng = torch.Generator().manual_seed(421)
    x = torch.randn(16,2,16,4,generator=rng,dtype=torch.double)
    M = torch.randn(9,4,generator=rng,dtype=x.dtype)
    M = M.T@M
    win,log = a.sweep(x,M)
    current = x[:,0].clone()
    for color in range(4):
        for i in range(len(x)):
            if i%2+2*(i//4%2)!=color:
                continue
            costs = []
            for b in range(2):
                current[i] = x[i,b]
                costs.append(a.energy(a.image(current),M))
            assert win[i]==np.argmin(costs)
            current[i] = x[i,win[i]]
    assert abs(log['after']-a.energy(a.image(current),M))<1e-11


def tables():
    terms = [{''.join(w):40. for w in product(*a.MENU[max(i-1,0):i+2])} for i in range(5)]
    return terms,{k:[30.,5.] for k in terms[0]}


def test_exact_joint_search_can_beat_greedy():
    t,near = tables()
    t[4]['PQQ'] = 45.
    t[4]['PQP'] = t[4]['PPQ'] = 38.
    result = a.choose(pr.recipe(False),t,near)
    assert result['choice']=='PPPPQQ' and result['greedy']=='PPPPPP'
    assert result['best']>result['greedy_score']


@pytest.mark.parametrize('bad',[[29.9,5.],[30.,5.11]])
def test_near_guard(bad):
    t,near = tables()
    near['TF'] = bad
    t[0]['TF'] = 90.
    result = a.choose(pr.recipe(False),t,near)
    assert result['allowed']==48 and result['choice']=='PPPPPP'


def test_wrong_calibration_rejected():
    t,near = tables()
    t[-1].pop('QQQ')
    with pytest.raises(ValueError,match='Incomplete'):
        a.choose(pr.recipe(False),t,near)


def test_disjoint_samples(mini):
    s,mat,levels,data = mini
    cal = a.calibration(s.p,mat,levels,'cpu',data)
    assert cal[1].shape==(41,144,9) and cal[2] not in data[-1]
    with pytest.raises(ValueError,match='overlap'):
        a.calibration(dict(s.p,calibration=16,cal_seed=47029),mat,levels,'cpu',data)


def test_resume_exact_prefix(mini,tmp_path):
    s = SimpleNamespace(**vars(mini[0]),path=tmp_path)
    src = fresh(mini)
    trace = study.train(s,src,'random',0,'test',4)
    resumed = fresh(mini)
    final = study.train(s,resumed,'random',0,'test',8)
    k.advance(src,8,'pack')
    assert trace==final[:-1] and k.fingerprint(src)==k.fingerprint(resumed)
    assert study.floating(resumed)==study.floating(src)


@pytest.fixture(scope='module')
def results(mini):
    s,_,levels,data = mini
    j = fresh(mini)
    k.initialize(j,'pca',16)
    k.advance(j,4,'pack')
    before = study.floating(j)
    output,row = codec.deploy(s,j,levels,data,pr.METHODS)
    assert before==study.floating(j)
    return j,output,row


def test_paired_encoders(mini,results):
    j,out,rec = results
    layers = {m:codec.layers(x[0]) for m,x in out.items()}
    verify.check_options(mini[0].p,rec,pr.METHODS,layers,True)
    assert out['rotate'][2]['before']['mse'][16:]==out['base'][2]['before']['mse'][16:]
    assert all(head.packed().numel()==410 for _,head,_ in out.values())
    assert all(sum(map(len,b.values()))==pr.pc.budget(mini[0].p,pr.ARM)['bc7'] for b,_,_ in out.values())
    assert len(rec['alc']['terms'])==5 and rec['coverage']['touched']<rec['coverage']['total']
    assert set(j.dims)==set(out['alc'][0])


@pytest.mark.parametrize('corruption',['choice','bytes','rotation','frozen','time'])
def test_tamper(mini,results,corruption):
    _,out,rec = results
    v = deepcopy(rec)
    b = {m:codec.layers(x[0]) for m,x in out.items()}
    if corruption=='choice':
        v['alc']['policy']['allowed'] = 65
    elif corruption=='bytes':
        b['alc'][2] = '0'*64
    elif corruption=='rotation':
        b['rotate'][1] = '0'*64
    elif corruption=='frozen':
        b['lite'][0] = '0'*64
    else:
        v['seconds'].pop('pick')
    with pytest.raises(ValueError):
        verify.check_options(mini[0].p,v,pr.METHODS,b,True)


def test_lite_standalone_has_no_bank_or_selection(mini,results,monkeypatch):
    s,_,levels,data = mini
    j,out,_ = results
    def forbidden(*args,**kwargs):
        raise AssertionError('Unnecessary full search')
    monkeypatch.setattr(enc,'candidates',forbidden)
    monkeypatch.setattr(codec.c,'select',forbidden)
    monkeypatch.setattr(codec.c,'qat',forbidden)
    standalone,rec = codec.deploy(s,j,levels,data,('lite',),audit=False)
    assert standalone['lite'][0]==out['lite'][0]
    assert torch.equal(standalone['lite'][1].packed(),out['lite'][1].packed())
    assert set(rec['seconds'])=={'lite_encode','lite_qat','refit_lite'}


def test_validation_targets_cannot_change_encoding(mini,results):
    s,_,levels,data = mini
    j,out,_ = results
    val = (data[2][0],torch.full_like(data[2][1],.375))
    changed = data[:2]+(val,data[3])
    result,_ = codec.deploy(s,j,levels,changed,('alc',),audit=False)
    assert result['alc'][0]==out['alc'][0]
    assert torch.equal(result['alc'][1].packed(),out['alc'][1].packed())


def fake(quality):
    return dict(fit=dict(validation=dict(mse=[10**(-quality/10)]*41,normal=3.)))


def test_gate_and_order():
    p = pr.recipe(False)
    model = {gates.key(t,i,n):fake(40. if t==pr.LONG else 39.) for t in (pr.LONG,*pr.TAGS)
             for i,n in pr.pairs(p)}
    decision = gates.lock(p,model)
    assert decision['chosen'] is None and not list(gates.schedule(p,None,False))
    assert gates.veto(p,None,{},False)['status']=='validation_failed'
    for i,n in pr.pairs(p):
        for tag in ('pca-alc','random-lite'):
            model[gates.key(tag,i,n)] = fake(39.96)
    assert gates.lock(p,model)['chosen']=='random-lite'
    seq = list(gates.schedule(p,'random-lite',False))
    assert len(set(seq))==len(seq)==48
    assert seq[0][1]==seq[17][1] and seq[0][1]!=seq[16][1]


def test_bootstrap_veto():
    p = dict(pr.recipe(True),boot=50)
    def native(q):
        mse = 10**(-q/10)
        return dict(regions=dict(counts=[1]*256,angles=[3.]*256,mse_sums=[[mse]*256]*41),
                    lods=[dict(psnr_channel=q,normal_ang_p95=3.)]*41)
    rows = {gates.key(t,i,n):native(40.) for t in ('random-lite',pr.LONG) for i,n in pr.pairs(p)}
    assert gates.veto(p,'random-lite',rows,False)['timed']=='random-lite'
    rows['random-lite/0/floor'] = native(39.)
    assert gates.veto(p,'random-lite',rows,False)['timed'] is None


def test_resumption_receipt(tmp_path,monkeypatch):
    monkeypatch.setattr(study,'WORK',tmp_path)
    s = SimpleNamespace(path=tmp_path,key='a',smoke=True)
    study.unit(s,'round',1,lambda:3)
    assert study.unit(s,'round',1,lambda:0)==3
    with pytest.raises(ValueError,match='Changed unit'):
        study.unit(s,'round',2,lambda:2)


@pytest.mark.parametrize('method',['base','rotate','alc'])
def test_independent_codec_matches_shared_bank(mini,results,method):
    """An arm selected for timing must not depend on a prior quality run."""
    s,_,levels,data = mini
    j,matched,_ = results
    output,rec = codec.deploy(s,j,levels,data,(method,),audit=False)
    b,h,fit = output[method]
    old,head,shared = matched[method]
    assert b==old and torch.equal(h.packed(),head.packed())
    assert fit['validation']==shared['validation']
    verify.check_options(s.p,rec,(method,),{method:codec.layers(b)},False)


def test_gate_rejects_known_short_run():
    """Use the checked-in, checksum-verified TRAIN-008 data as a negative control."""
    _,old = gates.stats.read()
    p = dict(pr.recipe(False),boot=32)
    native = {}
    for i,n in pr.pairs(p):
        for t,tag in [(pr.LONG,'ref'),('random-base','short')]:
            native[gates.key(t,i,n)] = old['models'][gates.key(tag,i,n)]['native']
    audit = gates.veto(p,'random-base',native,False)
    assert audit['status']=='holdout_failed' and audit['timed'] is None
    np.testing.assert_allclose(audit['mean'][:2],[.176537,.452054],atol=1e-6)
