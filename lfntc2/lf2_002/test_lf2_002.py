"""Synthetic tests. No downloads or formal model files."""
from pathlib import Path
from types import SimpleNamespace
import copy
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan002 as p
from plan002 import old, net, codec
import fit002 as fit
import verify002 as v
import run_lf2_002 as runner


@pytest.fixture(scope='module',autouse=True)
def threads():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def inputs(side):
    x = torch.rand(side,side,9,generator=torch.Generator().manual_seed(120))
    x[...,5] = .95
    x[...,8] = 1.
    mat = old.fit.m.material('fixture',x.numpy())
    levels = [x]
    while len(levels[-1])>1:
        levels.append(old.fit.m.down(levels[-1],mat))
    return mat,levels


@pytest.fixture(scope='module')
def case():
    s = SimpleNamespace(device='cpu',key='unit',cfg=p.recipe(True),smoke=True)
    mat,levels = inputs(64)
    j = old.new(p.stage_args(s,'screen'),mat,0,'test')
    p.Engine([j],'pack').step()
    physical = [codec.ref.raw_to_physical_tensor(x,mat) for x in levels[:6]]
    return SimpleNamespace(mat=mat,j=j,bank=torch.cat([p.reshape(-1,9) for p in physical]),
                           physical=physical,cfg=s.cfg)


def fresh(case, arch):
    model = net.Teacher(arch,64)
    g = torch.cat([r.detach().view(-1,4) for r in case.j.model.grids[:6]])
    model.initialize(g,case.j.model.head.state_dict(),15)
    return model


@pytest.mark.parametrize('arch',net.SPECS)
def test_exact_start_and_taps(arch,case):
    uv = old.fit.m.points(24)
    m = fresh(case,arch)
    assert sum(t.numel() for t in m.parameters()) == v.parameters(arch,64)
    ref = codec.endpoints(old.ARM,old.grids(case.j),case.j.model.head,uv)
    torch.testing.assert_close(m.endpoints(uv),ref,atol=1e-6,rtol=2e-5)
    features = torch.stack([codec.sample(g,uv) for g in m.grids()])
    torch.testing.assert_close(m.features(uv),features,atol=1e-6,rtol=2e-5)


def test_41_lods_and_l11(case):
    uv = old.fit.m.points(41)
    m = fresh(case,'base')
    z = codec.endpoints(old.ARM,old.grids(case.j),case.j.model.head,uv)
    ref = []
    for i in range(41):
        y = torch.lerp(z[i//8],z[min(5,i//8+1)],(i%8)/8)
        ref.append(codec.ref.apply_decoder_postprocess(y,case.mat))
        torch.testing.assert_close(m(uv,i/8),ref[-1],atol=2e-6,rtol=1e-5)
    torch.testing.assert_close(m(uv,torch.arange(41)/8),torch.stack(ref).diagonal(dim1=0,dim2=1).T,
                               atol=2e-6,rtol=1e-5)
    truth = fit.targets(case,uv)
    q = fit.measure(m,uv,truth)
    v.metrics(q)
    loss = fit.objective(m,case,uv)
    torch.testing.assert_close(loss,fit.l11(z,truth[::4],case.mat,0.),atol=1e-7,rtol=2e-6)
    assert float(loss.detach())==pytest.approx(q['l11'],abs=1e-7)
    with pytest.raises(ValueError):
        m(uv,5.01)
    with pytest.raises(ValueError):
        m(uv,torch.tensor([0.,1.]))


@pytest.mark.parametrize('arch',['a8','base','xr2'])
def test_restart_next_update(tmp_path,case,arch):
    a, b = fresh(case,arch), fresh(case,arch)
    ga,gb = torch.Generator().manual_seed(5),torch.Generator().manual_seed(9)
    oa,ob = fit.optimizer(a,case.cfg),fit.optimizer(b,case.cfg)
    for n in range(3):
        fit.train_step(a,oa,case,ga,case.cfg,32,n,6)
    path = tmp_path/'resume.pt'
    fit.checkpoint(path,'right',a,oa,ga,{'step':3})
    with pytest.raises(ValueError):
        fit.resume(path,'wrong',b,ob,gb)
    assert fit.resume(path,'right',b,ob,gb)['step']==3
    assert torch.equal(ga.get_state(),gb.get_state())
    for model,opt,gen in ((a,oa,ga),(b,ob,gb)):
        fit.train_step(model,opt,case,gen,case.cfg,32,3,6)
        assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in model.parameters())
        assert all(float(g['step'])==4 for g in opt.state.values())
    assert all(torch.equal(i,j) for i,j in zip(a.parameters(),b.parameters(),strict=True))
    if arch=='base':
        assert a.layers[0].grad.abs().sum()>0


def test_export_and_guard(tmp_path,case):
    m = fresh(case,'large')
    uv = old.fit.m.points(31)
    x = SimpleNamespace(ids={'source':'test'}, val=uv)
    event = fit.export(SimpleNamespace(device='cpu',key='k'),'main','column',m,tmp_path,2,x)
    f = fit.locations(tmp_path,2)
    loaded = net.load_teacher(f,expected_sha=event['sha'])
    assert all(not p.requires_grad for p in loaded.parameters())
    assert torch.equal(loaded(uv,2.125),m(uv,2.125))
    with f.open('ab') as out:
        out.write(b'x')
    with pytest.raises(ValueError):
        net.load_teacher(f,expected_sha=event['sha'])


def test_protocol_and_budget():
    cfg = p.recipe(False)
    assert len(p.arms('screen',None))==14
    assert len(cfg['main']['names'])==4
    assert cfg['main']['knots']==[1500,3000,6000]
    assert p.signature()
    assert p.net.PAIRS==((0,1),(0,1),(2,1),(2,3),(4,3),(4,5))
    with pytest.raises(ValueError):
        p.run_meta(False,'cpu')


def test_selection_only_uses_validation():
    def trajectory(q):
        return dict(curve=[dict(step=n,validation=dict(q35=a,mid14=5,lod2=4))
                           for n,a in enumerate(q,1)],holdout={'q35':300})
    models = {'xr2':trajectory([7,7,3]),'a8':trajectory([3,3,2]),'base':trajectory([1,4,3])}
    assert p.select(models)=={'teacher':'base','steps':{'xr2':1,'a8':1,'base':2}}


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Live CUDA requires a GPU')
def test_cuda_backward_and_reload(case,tmp_path):
    torch.backends.cuda.matmul.allow_tf32 = False
    x = SimpleNamespace(mat=case.mat,bank=case.bank.cuda())
    m = fresh(case,'base').cuda()
    opt = fit.optimizer(m,case.cfg)
    gen = torch.Generator(device='cuda').manual_seed(9)
    for i in range(2):
        loss = fit.train_step(m,opt,x,gen,case.cfg,48,i,5)
        assert torch.isfinite(loss)
    path = tmp_path/'g.pt'
    fit.checkpoint(path,'g',m,opt,gen,{'step':2})
    b = fresh(case,'base').cuda()
    opt2 = fit.optimizer(b,case.cfg)
    gen2 = torch.Generator(device='cuda')
    fit.resume(path,'g',b,opt2,gen2)
    assert torch.equal(gen.get_state(),gen2.get_state())
    fit.train_step(b,opt2,x,gen2,case.cfg,48,2,5)
    assert all(float(v['step'])==3 for v in opt2.state.values())


def test_full_smoke_archive_and_resume(tmp_path,monkeypatch):
    monkeypatch.setattr(p.old,'source',lambda s,name:inputs(s.p['side']))
    monkeypatch.setattr(fit,'WORK',tmp_path)
    monkeypatch.setattr(runner,'WORK',tmp_path)
    torch.backends.cuda.matmul.allow_tf32 = False
    meta = p.run_meta(True,'cpu')
    s = SimpleNamespace(path=tmp_path,key=p.digest(meta),device='cpu',smoke=True,meta=meta,
                        dest=tmp_path/'verified',cfg=meta['recipe'])
    checkpoint = fit.checkpoint
    def interrupt(*args):
        checkpoint(*args)
        raise KeyboardInterrupt
    monkeypatch.setattr(fit,'checkpoint',interrupt)
    with pytest.raises(KeyboardInterrupt):
        fit.study(s)
    monkeypatch.setattr(fit,'checkpoint',checkpoint)
    raw = fit.study(s)
    raw['telemetry'] = runner.samples(s)
    runner.publish(s,raw)
    index = v.verify(s.dest,True,s.path)
    assert len(index['snapshots'])==23
    assert index['teachers']['weave']['arch']!='xr2'
    with pytest.raises(ValueError):
        v.verify(s.dest)
    for field in ('hash','metric','step','stream','arm'):
        bad = copy.deepcopy(raw)
        row = bad['main']['weave']
        if field=='hash':
            row['holdout']['xr2']['sha']='0'*64
        elif field=='metric':
            row['models']['base']['curve'][-1]['validation']['q35']+=1
        elif field=='step':
            row['selection']['steps']['base']=500
        elif field=='stream':
            row['models']['xr2']['trace'][0]['stream']='0'*64
        else:
            bad['challenger']['arm']='base'
        with pytest.raises(ValueError):
            v.catalog(meta,bad)



def test_pipeline_stops_and_keeps_paths(tmp_path,monkeypatch):
    calls = []
    args = SimpleNamespace(assets=tmp_path/'gpu files')
    monkeypatch.setattr(runner,'DEST',tmp_path/'no_data')
    def child(cmd,cwd):
        assert cwd==p.ROOT
        calls.append(cmd)
        return SimpleNamespace(returncode=7 if len(calls)==3 else 0)
    monkeypatch.setattr(runner.subprocess,'run',child)
    with pytest.raises(SystemExit) as result:
        runner.pipeline(args)
    assert result.value.code==7
    assert calls[0][1:3]==['-m','pytest']
    assert [cmd[3] for cmd in calls[1:]]==['check','smoke']
    assert calls[-1][-1]==str(args.assets.resolve())


def test_restart_from_warm(tmp_path,monkeypatch):
    monkeypatch.setattr(fit,'WORK',tmp_path)
    monkeypatch.setattr(p.old,'source',lambda s,name:inputs(s.p['side']))
    session = SimpleNamespace(device='cpu',cfg=p.recipe(True),key='restore',smoke=True)
    session.cfg['save_every']=2
    x = p.source(session,'screen','weave')
    expected = fit.warm(session,'screen','weave',x,tmp_path)[0]
    folder = tmp_path/'interrupted'
    folder.mkdir()
    (tmp_path/'pause').touch()
    with pytest.raises(KeyboardInterrupt):
        fit.warm(session,'screen','weave',x,folder)
    (tmp_path/'pause').unlink()
    got = fit.warm(session,'screen','weave',x,folder)[0]
    assert torch.equal(got['bank'],expected['bank'])
    for key in expected['head']:
        assert torch.equal(got['head'][key],expected['head'][key])
