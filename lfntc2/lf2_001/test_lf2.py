"""Protocol and numerical tests. No network, GPU, game assets or Godot required."""
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import protocol as pr
from protocol import ARM, codec as c, k, grids
from engine import Engine, PAIRS, affine, ImplicitCaptureError, implicit_capture_error
import graph_probe
import pilot
import quality
import study
import verify


@pytest.fixture(scope='module')
def mini():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    s = SimpleNamespace(Joint=pr.p9.Joint,key='test',p=pr.recipe(True),device='cpu',smoke=True)
    s.cfg = s.p['lf2']
    x = torch.rand(128,128,9,generator=torch.Generator().manual_seed(228))
    x[...,8] = 1.
    mat = pr.fit.m.material('synthetic',x.numpy())
    levels = [x]
    while len(levels[-1])>1:
        levels.append(pr.fit.m.down(levels[-1],mat))
    yield s,mat,levels
    torch.set_num_threads(old)


def fresh(mini,seed=0):
    s,mat,_ = mini
    return pr.new(s,mat,seed,'fixture')


def route(j,extra,lo,pair):
    ints,_,uv,_,p = k.draw(j)
    _,w,idx,jitter = ints[1]
    ints[1] = extra,w,idx%j.counts[extra],jitter
    uv[:4] = torch.tensor([[0,0],[1,1],[-.0001,1.001],[1.2,-.7]])
    return ints,lo+.37,uv,pair,p


def test_all_125_routes(mini):
    j = fresh(mini)
    e = Engine([j],'flat')
    with torch.no_grad():
        for extra,lo,pair in product(range(1,6),range(5),range(5)):
            b = route(j,extra,lo,pair)
            prepared = k.inputs(j,b)
            e.packed.feed([b])
            for actual,ref in zip(e.packed.forward(),k.decode(j,prepared[0],'pack'),strict=True):
                torch.testing.assert_close(actual[0],ref,rtol=2e-5,atol=1e-6)
            torch.testing.assert_close(e.packed.objective()[0],k.objective(j,b,prepared,'pack'),
                                       rtol=2e-5,atol=1e-6)


def test_batched_gradients_are_separate(mini):
    jobs = [fresh(mini,i) for i in (0,1)]
    engine = Engine(jobs,'flat')
    batches = [route(jobs[0],1,0,0),route(jobs[1],5,4,4)]
    for _ in range(2):
        got = engine.backward(batches)
        for j,b,value in zip(jobs,batches,got):
            ref = k.loss(j,b,'pack')
            grads = torch.autograd.grad(ref,tuple(j.model.parameters()),allow_unused=True)
            torch.testing.assert_close(value,ref,atol=1e-6,rtol=1e-5)
            for p,g in zip(j.model.parameters(),grads,strict=True):
                assert (p.grad is None)==(g is None)
                if g is not None:
                    torch.testing.assert_close(p.grad,g,atol=1e-5,rtol=2e-4)
    assert jobs[0].model.grids[5].grad is None and jobs[1].model.grids[5].grad is not None


def test_absent_mip_has_no_adam_drift(mini):
    j = fresh(mini)
    engine = Engine([j],'flat')
    p = j.model.grids[5]
    engine.backward([route(j,5,4,4)])
    j.opt.step()
    previous = p.detach().clone()
    engine.backward([route(j,1,0,0)])
    assert p.grad is None
    j.opt.step()
    assert torch.equal(p,previous) and j.opt.state[p]['step']==1


@pytest.mark.parametrize('mode',['pack','fused','flat'])
def test_restart(mini,tmp_path,mode):
    a = fresh(mini)
    e = Engine([a],mode)
    for _ in range(15):
        e.step()
    path = tmp_path/'state.pt'
    a.save(path)
    b = fresh(mini).load(path)
    other = Engine([b],mode)
    for _ in range(2):
        assert torch.equal(e.step(),other.step())
    assert k.fingerprint(a)==k.fingerprint(b)
    for x,y in zip(a.model.parameters(),b.model.parameters(),strict=True):
        assert torch.equal(x,y)
        assert all(torch.equal(t,b.opt.state[y][v]) for v,t in a.opt.state[x].items())


def test_against_train008(mini):
    ref,other = fresh(mini),fresh(mini)
    k.advance(ref,17,'pack')
    eng = Engine([other],'pack')
    for _ in range(17):
        eng.step()
    assert study.floating(ref)==study.floating(other)
    assert k.fingerprint(ref)==k.fingerprint(other)


def test_xr2_gram_matches_perturbation(mini):
    h = fresh(mini).model.head
    with torch.no_grad():
        h.B.normal_()
        h.c.normal_()
        x = torch.randn(20,8)
        w,b = affine(h)
        for r in range(6):
            torch.testing.assert_close(h(x,r),x@w[r].T+b[r])
        for i,G in enumerate(quality.metrics(h)):
            error = torch.randn(4)
            diff = []
            for r,pair in enumerate(PAIRS):
                offset = torch.zeros_like(x)
                if i in pair:
                    start = 4*pair.index(i)
                    offset[:,start:start+4] = error
                diff.append(h(x+offset,r)[0]-h(x,r)[0])
            d = torch.stack(diff)
            target = .2*d[0].square().sum()+.4*d.square().sum(-1).mean()
            target += .4*(.5*(d[:-1]+d[1:])).square().sum(-1).mean()
            torch.testing.assert_close(error@G@error,target)


def test_qat_supervision_and_frozen_teacher(mini):
    s,mat,levels = mini
    j = fresh(mini)
    pool = pr.enc.datasets(s,mat,levels)[0]
    raw = c.endpoints(ARM,grids(j),j.model.head,pool[0])
    teacher = raw.detach().clone().requires_grad_()
    torch.testing.assert_close(quality.loss(raw,pool[1],mat,0),
                               c.loss(ARM,grids(j),j.model.head,mat,pool).mean())
    quality.loss(raw,pool[1],mat,.5,teacher,.5).backward()
    assert teacher.grad is None and j.model.head.W.grad is not None


def test_real_bc7_roundtrip_and_controls(mini):
    s,mat,levels = mini
    j = fresh(mini)
    before = study.floating(j)
    data = pr.enc.datasets(s,mat,levels)
    methods = ['base','alc','gram',*quality.ABLATIONS]
    out,rec = quality.panel(s,j,levels,data,methods)
    verify.check_codec(s.p,rec,methods)
    assert study.floating(j)==before
    ref,_ = pr.codec009.deploy(s,j,levels,data,('base','alc'),audit=False)
    for tag in ('base','alc'):
        assert out[tag][0]==ref[tag][0]
        assert torch.equal(out[tag][1].packed(),ref[tag][1].packed())
    for blob,h,r in out.values():
        total = sum(map(len,blob.values()))+len(h.packed().numpy().tobytes())
        budget = pr.pc.budget(s.p,ARM)
        assert total+budget['tail']==budget['total']
        verify.check_curve(r['validation'])


def test_pilot_rejects_unsafe_and_selects_smallest():
    rows = [dict(status=a,n=n,samples_s=r) for a,n,r in
            [('ok',8,88),('ok',16,94),('ok',32,100),('reserve',64,125)]]
    assert pilot.near_peak(rows,.94)==16
    assert not pilot.safe(dict(total=16*1024**3,free=2*1024**3),pr.recipe(False)['lf2'])


def test_matrix_and_gates():
    p = pr.recipe(False)
    assert pr.signature() and pr.pc.budget(p,ARM)['total']==1407132
    assert pr.pc.budget(p,pr.p9.prev.B0)['total']==1756026
    tasks = list(study.plan(p,dict(engine='graph',batch=32768)))
    assert len(tasks)==34 and sum(len(t[-1]) for t in tasks)==74
    assert [stop for _,branch,_,_,stop,_ in tasks if branch=='main/0/floor']==[
        500,1000,1500,3000,6000,12000,24000]
    assert len(list(study.schedule(p,dict(timed='main-base'),False)))==12
    assert not list(study.schedule(p,dict(timed=None),False))
    rows = {}
    for tag in (study.BASE,*study.PRIORITY):
        for seed,name in pr.pairs(p):
            values = [.001]*41
            if tag!=study.BASE:
                values[16] *= 1.1
            v = dict(mse=values,normal=1.,**quality.summary(values))
            rows[study.key(tag,seed,name)] = dict(fit=dict(validation=v))
    assert study.choose(p,rows)['chosen'] is None
    assert study.veto(p,dict(chosen=None),{},False)['timed'] is None


def test_b0_input_drift_requires_rerun():
    meta = dict(gpu='5060 Ti')
    model = dict(source='a',tail_hash=['b'])
    old = dict(rows=dict(b0=dict(model=model,pools=['v'])),environment=meta)
    assert study.reusable(old,meta,'b0',model,['v'])
    assert not study.reusable(old,meta,'b0',dict(model,source='x'),['v'])
    assert not study.reusable(old,meta,'b0',model,['x'])
    assert not study.reusable(old,dict(gpu='other'),'b0',model,['v'])


def test_resume_and_reject_modified_unit(mini,tmp_path,monkeypatch):
    s,_,_ = mini
    monkeypatch.setattr(study,'WORK',tmp_path)
    state = SimpleNamespace(path=tmp_path,key=s.key,smoke=True,device='cpu')
    assert study.unit(state,'x',[1],lambda:4)==4
    assert study.unit(state,'x',[1],lambda:9)==4
    with pytest.raises(ValueError,match='Invalid unit'):
        study.unit(state,'x',[2],lambda:9)


def test_live_reference_and_capture_have_independent_edges(mini):
    # Reproduce the old audit order. Hold the eager loss alive across "capture".
    j = fresh(mini)
    packed = Engine([j],'flat').packed
    a,b = route(j,1,4,4),route(j,1,0,0)
    loss = k.loss(j,a,'pack')
    loss.backward()
    edge = torch.autograd.graph.get_gradient_edge
    original = [edge(p).node for p in packed.params]
    packed.bind_capture_leaves()
    for p,x,node in zip(packed.params,packed.capture_leaves[1:],original,strict=True):
        assert x.is_leaf and x.requires_grad and x.data_ptr()==p.data_ptr()
        assert edge(x).node is not node
    assert packed.bank.data_ptr()==j.model.grids[0].data_ptr()
    for index,batch in enumerate([a,b,a,a]):
        if index==3:
            with torch.no_grad():
                j.model.head.b[0].add_(.02)
                j.model.grids[0].add_(.03)
        j.opt.zero_grad(set_to_none=True)
        ref = k.loss(j,batch,'pack')
        ref.backward()
        packed.feed([batch])
        value,grads = packed.capture_backward()
        torch.testing.assert_close(value[0],ref,rtol=2e-5,atol=1e-6)
        for p,g in zip(packed.params,grads[1:],strict=True):
            torch.testing.assert_close(p.grad,g,rtol=2e-4,atol=1e-5)
        for r,p in enumerate(list(j.model.grids)[:6]):
            g = grads[0][packed.slices[r]].view_as(p)
            if p.grad is None:
                assert g.count_nonzero()==0
            else:
                torch.testing.assert_close(g,p.grad,rtol=2e-4,atol=1e-5)
    assert loss.grad_fn is not None


def test_only_implicit_capture_is_classified():
    original = RuntimeError('CUDA error: cudaErrorStreamCaptureImplicit')
    assert implicit_capture_error(original)
    assert implicit_capture_error(RuntimeError(
        'CUDA error: operation would make the legacy stream depend on a capturing blocking stream'))
    masked = RuntimeError('cudaErrorStreamCaptureInvalidated')
    assert not implicit_capture_error(masked)
    masked.__context__ = original
    assert implicit_capture_error(masked)
    assert not implicit_capture_error(RuntimeError('CUDA error: an illegal memory access was encountered'))
    assert not implicit_capture_error(ValueError('Gradient parity'))


def test_worker_rejection_is_narrow(tmp_path,monkeypatch):
    pr.save(tmp_path/'input.json',{})
    def failed(*args):
        raise ImplicitCaptureError('cudaErrorStreamCaptureImplicit (906)')
    monkeypatch.setattr(graph_probe,'trial',failed)
    graph_probe.worker(tmp_path)
    blob = (tmp_path/'capture.log').read_bytes()
    assert b'cudaErrorStreamCaptureImplicit' in blob
    assert pr.read(tmp_path/'result.json')==dict(rejection=graph_probe.rejection(blob))
    for exc in (RuntimeError('unrelated CUDA failure'),ValueError('Loss parity')):
        def other(*args):
            raise exc
        monkeypatch.setattr(graph_probe,'trial',other)
        with pytest.raises(type(exc),match=str(exc)):
            graph_probe.worker(tmp_path)


def test_rejected_graph_never_competes(mini,monkeypatch,tmp_path):
    s,mat,_ = mini
    gpu = SimpleNamespace(**dict(vars(s),device='cuda',path=tmp_path))
    rejection = graph_probe.rejection(b'test-only capture failure')
    monkeypatch.setattr(graph_probe,'isolated',lambda s:dict(rejection=rejection))
    monkeypatch.setattr(pilot,'source',lambda s,m:(mat,None))
    audit_cpu = pilot.audit
    def eager(_s,m,mode):
        assert mode!='graph'
        return audit_cpu(s,m,mode)
    monkeypatch.setattr(pilot,'audit',eager)
    def probe(_s,mats,mode,n,lanes=1):
        assert mode!='graph'
        return dict(status='ok',mode=mode,n=n,lanes=lanes,losses=[0.]*lanes,rng=['same']*lanes,
                    samples_s=n*lanes*s.cfg['measure'],seconds=1.,memory={})
    monkeypatch.setattr(pilot,'attempt',probe)
    result = pilot.run(gpu)
    meta = dict(device='cuda',recipe=s.p,smoke=True)
    verify.probes(result,meta)
    assert result['checks']['graph']==rejection
    assert 'graph' not in (result['engine'],result['multi'])
    result['checks']['graph']['code'] = 901
    with pytest.raises(ValueError,match='Undocumented'):
        verify.probes(result,meta)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA Graph requires hardware')
def test_cuda_graph_live_inputs(mini,tmp_path):
    s,_,_ = mini
    gpu = SimpleNamespace(**dict(vars(s),device='cuda',path=tmp_path))
    out = graph_probe.isolated(gpu,synthetic=True)
    if 'rejection' in out:
        assert out['rejection']['code']==906
        pytest.skip(f'CUDA Graph unavailable (906), eager passed. See {tmp_path}/graph_rejected.log')
    assert len(out['graph'])==len(out['eager'])==4
    assert [r['active'] for r in out['graph']]==[[0,1,3,4,5],[0,1],[0,1,3,4,5],[0,1,3,4,5]]
