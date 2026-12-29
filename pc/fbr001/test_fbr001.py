"""Run with the same Python as the Windows experiment."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pytest
import torch
import fbr_model as m
import fbr_fit as fit
import fbr_codec as c
import fbr_checks as checks
import fbr_history as hist
import fbr_gpu as gpu
import run_fbr001 as run


@pytest.fixture(scope='module')
def phys():
    rng = np.random.default_rng(72)
    result = []
    for n in m.SMALL.dims:
        p = rng.random((n,n,9),dtype='f4')
        p[...,3:5] -= .5
        p[...,5] += .6
        v = p[...,3:6]
        v /= np.linalg.norm(v,axis=-1,keepdims=True)
        result.append(p.astype('f8'))
    return result


def test_truth_and_both_decoders(phys):
    uv = np.vstack((m.points(8,42),np.array([[0,1],[1,-1],[-.13,1.2]],'f4')))
    st = m.stencils(m.tensor(uv,'cpu'),m.constants('cpu'))
    ref = c.reference(phys,uv)
    lods = np.arange(19)/2
    target = m.target(fit.data_device(phys,'cpu'),st)
    np.testing.assert_allclose(target.numpy(),m.encode(c.interpolate(ref,lods)),atol=1e-6)
    g,w = m.init(1701)
    y,h = m.Model(g,w,'cpu')(st)
    ref_y = c.interpolate(c.endpoints(g.astype(float),w.astype(float),uv),lods)
    np.testing.assert_allclose(y.detach().numpy(),ref_y,atol=3e-7)
    torch.testing.assert_close(y[9],y[10]+.5*h[-1])
    torch.testing.assert_close(y[:10:2]-y[10],h,atol=2e-7,rtol=0)


def test_stop_gradient_including_last_half():
    model = m.Model(*m.init(1702),'cpu')
    st = m.stencils(m.tensor(m.points(8,4),'cpu'),m.constants('cpu'))
    j,_ = model(st)
    y,_ = model(st,True)
    assert torch.equal(y,j)
    for i in range(12):
        grads = torch.autograd.grad(y[i].sum(),(model.base,model.wb,model.bias,model.detail),
                                    retain_graph=True)
        for grad in (grads[0][:256],grads[1],grads[2]):
            assert (grad.abs().max().item()>0)==(i>=10)
        assert (grads[3].abs().max().item()>0)==(i<10)
    assert torch.autograd.grad(j[9].sum(),model.base)[0][:256].abs().max()>0


def test_losses_and_gradient_diagnostic(phys):
    model = m.Model(*m.init(1701),'cpu')
    st = m.stencils(m.tensor(m.points(8,5),'cpu'),m.constants('cpu'))
    y,h = model(st)
    x = m.target(fit.data_device(phys,'cpu'),st)
    j,a,r,g,p,f = [m.losses(y,h,x,t) for t in m.ARMS]
    assert torch.equal(a,g) and torch.equal(g,p) and torch.equal(p,f)
    torch.testing.assert_close(a-j,.1*((y[10]-x[10])**2).mean())
    torch.testing.assert_close(r-a,.1*((h-(x[:10:2]-x[10]))**2).mean())
    q = m.diagnostic(model,st,x,'G')
    assert abs(q['anchor']+q['detail']+q['cross']-q['near'])<1e-6
    for field in ('F5','WB','bias'):
        assert min(q[field][:2])>0


def test_pca_and_d2(phys):
    g,w = m.init(1701)
    u,v,rate = m.pca_start(phys,g,w)
    assert np.array_equal(w[:,:4],v[:,:4]) and 0<=rate<=1
    assert abs(u).max()<=m.LIMIT
    a,b,diag = c.rescale(u,v)
    assert diag['identity_err']<1e-9
    uv = m.points(16,4)
    np.testing.assert_allclose(c.endpoints(u.astype(float),v.astype(float),uv),
                               c.endpoints(a,b,uv),rtol=0,atol=1e-9)


def test_d1_and_exact_payload(phys):
    g,w = m.init(1701)
    uv = m.points(16,5301)
    exports,stats = c.variants(g,w,uv,c.reference(phys,uv),True)
    assert m.SMALL.chain==349552 and c.HEAD==162 and stats['score_after']<=stats['score_before']+1e-13
    assert all(len(x)==349714 for x in exports.values())
    start = sum(m.SMALL.sizes[:5])
    a,b = exports['D0'],exports['D1']
    assert a[:start]==b[:start] and a[start+256:]==b[start+256:]
    assert sum(a[i:i+16]!=b[i:i+16] for i in range(start,start+256,16))==stats['changed']
    assert all(n>1 or j==0 for j,n in zip(stats['chosen'],stats['unique']))
    assert c.from_payload(b)[0].shape==(349525,4)
    with pytest.raises(ValueError):
        c.from_payload(a[:-1])


def test_duplicate_candidates_not_counted(monkeypatch,phys):
    g,w = m.init(1702)
    uv = m.points(16,5301)
    monkeypatch.setattr(c,'PROFILE',('alpha_fast',)*3)
    exports,stats = c.variants(g,w,uv,c.reference(phys,uv),False)
    assert stats['unique']==[1]*16 and stats['changed']==0
    assert exports['D0']==exports['D1']


def test_selection_pairs_and_negative_result():
    def rows(delta=0.):
        return [[30+(i==40)*delta,1e-3,3,0,0] for i in range(73)]
    bank = {f'{n}-{s}':{k:rows(15 if k.endswith('2') else 0) for k in checks.LABELS}
            for n in m.NAMES for s in m.SEEDS}
    lock = checks.lock_for(bank)
    assert lock['candidate']==lock['training']=='J0' and lock['passed']==[]
    result = checks.effects(bank,lock)
    assert result['interaction'] is None and not result['reproduced']
    for cell in bank.values():
        cell.update(A0=rows(.6),J1=rows(.25),R0=rows(.4),R1=rows(1))
    lock = checks.lock_for(bank)
    assert lock['training']=='A0' and lock['candidate']=='R1'
    assert set(lock['native'])=={'A0','R0','R1','J0','J1'}
    result = checks.effects(bank,lock)
    assert result['interaction']['mean']['K']==pytest.approx(.35)
    assert result['reproduced'] and result['training_reproduced']
    for cell in bank.values():
        cell['R1']=rows(.4)
    assert not checks.effects(bank,lock)['reproduced']


def test_uv_isolation_and_q35():
    uv = run.pools(128)
    uv['hold'] = m.points(128,5303)
    run.disjoint(uv)
    with pytest.raises(ValueError):
        run.disjoint(dict(uv,other=uv['hold']))
    r = [[float(i%8!=0 and i<40),0.] for i in range(73)]
    q = c.summary(r)
    assert q['q35']==q['before']==1 and q['after']==q['K']==q['far']==0


def test_vulkan_control_negative():
    uv,lods,pts,ix = gpu.inputs()
    assert len(pts)==29184
    ref = np.ones((len(lods),len(uv),9))*.1
    out = np.concatenate((ref,ref[:1])).ravel()
    assert gpu.check(out,ref,ix)['mixed_max']==0
    out[-1]+=.01
    with pytest.raises(ValueError,match='mixed'):
        gpu.check(out,ref,ix)
    out[-1]-=.01
    out[256*9:384*9]+=.1
    with pytest.raises(ValueError,match='wrap'):
        gpu.check(out,ref,ix)


def test_checkpoint_and_frozen_base(phys,tmp_path):
    fit.configure('cpu')
    physical = fit.data_device(phys,'cpu')
    def train(rel,arm,emit=lambda text:None):
        return fit.fit(tmp_path/rel,'session',physical,'cpu',arm,1701,m.init(1701),4,emit)[1]
    def interrupt(msg):
        if msg.startswith('G 2/4'):
            raise InterruptedError()
    with pytest.raises(InterruptedError):
        train('resume','G',interrupt)
    resumed = train('resume','G')
    once = train('once','G')
    assert resumed['final']==once['final'] and resumed['trace']==once['trace']
    assert resumed['base_initial']!=resumed['base_final']
    frozen = train('fixed','F')
    assert frozen['base_initial']==frozen['base_final']
    with pytest.raises(ValueError,match='incompatible'):
        train('resume','A')


def test_bad_cache_rejected(tmp_path):
    path = tmp_path/'example.json'
    run.cached(path,'k',lambda:{'v':1})
    content = fit.read(path)
    content['content']['v'] = 2
    fit.put(path,content)
    with pytest.raises(ValueError,match='cache invalid'):
        run.cached(path,'k',lambda:None)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='needs native CUDA')
@pytest.mark.parametrize('layout',[m.MAIN,m.ALT])
def test_cuda_backward_and_resume(phys,tmp_path,layout):
    fit.configure('cuda')
    physical = torch.full((layout.off[-1],9),.6,device='cuda')
    def train(rel,emit=lambda msg:None):
        return fit.fit(tmp_path/rel,'session',physical,'cuda','G',1701,m.init(1701,layout),4,emit,layout)[1]
    def interrupt(msg):
        if msg.startswith('G 2/4'):
            raise InterruptedError()
    with pytest.raises(InterruptedError):
        train('partial',interrupt)
    a,b = train('partial'),train('complete')
    assert a['final']==b['final'] and a['trace']==b['trace'] and a['peak_allocated']>0


@pytest.mark.parametrize('layout',[m.MAIN,m.ALT])
def test_1k_endpoints_seam_and_gradients(layout):
    assert layout.rows==81 and layout.dims==(1024,512,256,128,64,32,16,8,4,2,1)
    assert layout.chain+c.HEAD==1398290 and layout.batch==4096
    assert layout.blocks==(16 if layout==m.MAIN else 64)
    g,w=m.init(1701,layout)
    assert g.shape==(1398101,4)
    uv=np.vstack((m.points(4,17),np.array([[-.01,1.01],[1,0]],'f4')))
    st=m.stencils(m.tensor(uv,'cpu'),m.constants('cpu',layout))
    net=m.Model(g,w,'cpu',layout=layout)
    y,h=net(st,True)
    q=2*layout.k
    assert y.shape==(21,len(uv),9) and len(h)==layout.k
    wanted=c.interpolate(c.endpoints(g,w,uv,layout),np.arange(21)/2)
    np.testing.assert_allclose(y.detach().numpy(),wanted,atol=3e-7)
    torch.testing.assert_close(y[q-1],y[q]+.5*h[-1])
    for i in (q-1,q,q+1):
        for grad in torch.autograd.grad(y[i].sum(),(net.base,net.wb,net.bias),retain_graph=True):
            assert (grad.abs().max().item()>0)==(i>=q)
    loss=m.losses(y,h,torch.zeros_like(y),'A')
    assert torch.isfinite(loss)
    _,lods,pts,_=gpu.inputs(layout)
    assert len(pts)==32256 and len(lods)==83 and lods[80]==10
    assert min(lods[-2:])<layout.k<max(lods[-2:])
    assert '0.0,10.0' in gpu.shader(layout) and f'max(lod,{layout.k}.0)' in gpu.shader(layout)


@pytest.mark.parametrize('layout',[m.MAIN,m.ALT])
def test_1k_picker_score_matches_full_path(layout):
    # Every changed tile affects the near chain and K+0.5, including at wrap boundaries.
    g,w=m.init(1702,layout)
    uv=m.points(24,5301)
    ref=np.random.default_rng(3).random((11,len(uv),9))
    exports,stats=c.variants(g,w,uv,ref,False,layout)
    assert len(stats['chosen'])==len(stats['unique'])==layout.blocks
    assert stats['changed']>0
    for name,stat in [('D0','score_before'),('D1','score_after')]:
        x,head=c.from_payload(exports[name],layout)
        e=np.array(c.metrics(x,head,uv,ref,False,layout))[::4,1]
        loss=.2*e[0]+.4*e[::2].mean()+.4*e[1::2].mean()+.1*e[2*layout.k]
        assert abs(loss-stats[stat])<1e-12
    a,b=[c.fingerprints(exports[k],layout) for k in ('D0','D1')]
    assert a['head']==b['head']
    assert [i for i,(x,y) in enumerate(zip(a['levels'],b['levels'])) if x!=y]==[layout.k]


def test_transfer_is_paired_at_fixed_lods():
    assert fit.fingerprint(*m.init(1701,m.MAIN))==fit.fingerprint(*m.init(1701,m.ALT))
    assert np.array_equal(m.stream(1701,False,2,m.MAIN),m.stream(1701,False,2,m.ALT))
    assert checks.transfer_labels(dict(candidate='J0'))==['J0','J1']
    assert checks.transfer_labels(dict(candidate='R1'))==['J0','J1','R0','R1']
    rows=[[float(i),0.,0.,0.,0.] for i in range(81)]
    q=c.summary(rows,m.MAIN)
    assert q['K']==48 and q['before']==44 and q['after']==52 and q['q35']==20
    assert q['far_int']==68 and q['tail_inner']==68
    bank={'column-1701':{'J0':rows}}
    d=checks.fixed_scale_delta(bank,bank,['J0'])['J0']['mean']
    assert 'K' not in d and set(d.values())=={0}


def test_archived_uv_and_frozen_references():
    sys.path.insert(0,str(m.PC/'exp025'))
    import plan25,encode25
    uv=hist.probes()
    assert list(map(len,uv.values()))==[4096,4096,128]
    np.testing.assert_array_equal(uv['exp028'][:8],uv['wrap'][:8])
    assert not np.array_equal(uv['lf2_004'][:8],uv['wrap'][:8])
    assert set(m.REFS['materials'])==set(m.NAMES)
    for tag,arm,expected in [('exp028','b0_full',44.93076973),('exp028','FR3',42.13145230),
                             ('lf2_004','b0_913',41.38215105),('lf2_004','shift_xr2',44.27321155)]:
        assert np.mean([r[tag][arm]['q35'] for r in m.REFS['materials'].values()])==pytest.approx(expected)
    for r in m.REFS['materials'].values():
        assert all(r['exp028'][a]['id']==r['lf2_004'][a]['id'] for a in ('b0_full','shift_xr2'))


def test_historical_seams_excluded():
    tag='weave'
    scores=hist.compact([1.e-4]*41,5.)
    rows={}
    for k in hist.TAGS:
        wrapped=k=='lf2_004'
        rows[k]=dict(uv=m.REFS['uv'][k],wrap=m.REFS['uv']['wrap'] if wrapped else None,
                     scored=4096,probed=4224 if wrapped else 4096,mse=[1.e-4]*41,scores=scores,
                     delta=hist.versus(tag,k,scores),errors=np.zeros((1+int(wrapped),41,2)).tolist())
    hist.verify(tag,rows)
    rows['lf2_004']['scored']=4224
    with pytest.raises(ValueError):
        hist.verify(tag,rows)


def test_smoke_gate_matches_environment_across_layouts(tmp_path,monkeypatch):
    old=dict(mode='smoke',code='one',device='cuda',os='Windows',gpu='5060 Ti',drivers=['616.56'],
             torch='2.9.1',cuda='12.8',python='3.12',packages={},godot=gpu.ENGINE,
             references=fit.signature(m.REFS),layouts=[m.SMALL.describe()],sources={'weave':'small'})
    fit.put(tmp_path/'smoke-ok.json',dict(spec=old,sha='receipt'))
    session=fit.signature(old)
    fit.put(tmp_path/'smoke'/session[:16]/'result/manifest.json',dict(session=session))
    monkeypatch.setattr(checks,'verify',lambda dest,formal,code:'receipt')
    formal=dict(old,mode='run',layouts=[m.MAIN.describe(),m.ALT.describe()],sources={'weave':'large'})
    run.smoke_required(tmp_path,'one',formal)
    with pytest.raises(ValueError,match='repeat smoke'):
        run.smoke_required(tmp_path,'two',dict(formal,code='two'))
