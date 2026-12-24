"""CPU regression tests. Use the real BC7 codec with synthetic material tensors."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import plan004 as p
import codec004 as co
import layers004 as layers
import study004 as study
import train004 as train
import verify004 as audit
import run_lf2_004 as runner


@pytest.fixture(scope='module',autouse=True)
def threads():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def test_official_pairing():
    refs = p.prior()
    d = p.recipe(False)
    cfg = d['lf4']
    assert set(refs)==set(cfg['names'])=={'weave','column','floor','crest'}
    assert [p.pc.budget(d,k)['total'] for k in (*p.ARMS,p.ARM)]==[1756026,1403626,1407132]
    assert cfg['starts']==[0,1500,3000,6000] and cfg['joint_at']==6000
    assert cfg['warm']==3000 and cfg['batch']==4096
    fresh,wrap = map(p.uv_id,p.held_uv(d))
    for ref in refs.values():
        assert set(ref['xr2'])==set(p.products(cfg))
        assert (ref['inputs']['fresh'],ref['inputs']['wrap'])==(fresh,wrap)
        assert sorted(map(int,ref['streams']))==list(range(500,6001,500))
        assert len(ref['anchor']['mse'])==41
    assert len({p.label(a,q) for a in p.ARMS for q in p.products(cfg)})==20


@pytest.mark.parametrize('n',[8,9,12,17,20,33])
def test_periodic_sweep_against_sequential_exhaustive_local_cost(n):
    gen = torch.Generator().manual_seed(479)
    x,y = [torch.randn(n,n,4,generator=gen,dtype=torch.float64) for _ in range(2)]
    w = torch.randn(9,4,generator=gen,dtype=x.dtype)
    g = w.T@w
    win,log = layers.sweep(x,y,g)
    side = (n+3)//4
    colors,count = layers.color_ids(side,x.device)
    current = x.clone()
    expected = torch.zeros_like(win)
    for index in colors.argsort():
        i,j = divmod(int(index),side)
        a,b = slice(4*i,4*i+4),slice(4*j,4*j+4)
        other = current.clone()
        other[a,b] = y[a,b]
        if p.alc.energy(other,g)<p.alc.energy(current,g):
            current = other
            expected[index] = 1
    assert torch.equal(win,expected)
    assert log['after']==pytest.approx(p.alc.energy(current,g),abs=1e-10)
    assert count==log['colors']==(4 if side%2==0 else 9)


def test_physical_pairs_and_addressing():
    for arm in p.ARMS:
        pairs = [p.pc.pair(arm,i) for i in range(6)]
        assert [tuple(map(layers.group,k)) for k in pairs]==[(0,1),(1,1),(2,2),(3,3),(4,4),(5,5)]
        assert len({k for pair in pairs for k in pair})==11
    dims = p.fit.sizes('B0',913)
    assert [dims[0,i] for i in range(6)]==[913,456,228,114,57,28]
    assert [dims[1,i] for i in range(5)]==[456,228,114,57,28]
    _,seams = p.held_uv(p.recipe(False))
    for n in set(dims.values()):
        owners = list(p.c.owners(seams,n))
        assert len(owners)==(1 if n<=4 else (2+((n+3)//4)%2)**2)
        assert torch.stack([mask for mask,_ in owners]).sum(0).eq(1).all()


def fake_source(s,n):
    image = torch.rand((128,128,9),generator=torch.Generator().manual_seed(694))
    image[...,5] = .9
    image[...,8] = 1
    mat = p.fit.m.material('fixture',image.numpy())
    levels = [image]
    while len(levels[-1])>1:
        levels.append(p.fit.m.down(levels[-1],mat))
    return mat,levels


@pytest.fixture(scope='module')
def encoded(tmp_path_factory):
    cfg = p.recipe(True)
    meta = dict(recipe=cfg,smoke=True)
    key = p.digest(meta)
    s = SimpleNamespace(path=tmp_path_factory.mktemp('lf4'),p=cfg,cfg=cfg['lf4'],device='cpu',
                        smoke=True,key=key,train_key=key,Joint=p.p9.Joint)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(p.old,'source',fake_source)
        mp.setattr(study,'WORK',s.path)
        mp.setattr(train,'WORK',s.path)
        x = p.source(s,'weave')
        s.refs = {'weave':dict(ids=x.ids)}
        ctx = p.context(s,'weave',x)
        states = study.train(s,'weave',p.MATCH,x,ctx[-1])
        cases = {a:co.encode(s,'weave',p.MATCH,x,ctx,a,states['s6']) for a in ('s6','joint')}
        yield s,meta,x,ctx,states,cases


def test_two_chains_and_policies(encoded):
    s,meta,x,ctx,states,cases = encoded
    ref = s.refs['weave']
    audit.check_training(meta,'weave',p.MATCH,ref,states,s)
    for a,row in cases.items():
        audit.check_branch(meta,'weave',p.MATCH,ref,a,row,states['s6'],ctx[-1])
        assert row['bank']==cases['s6']['bank'] and row['initial']==cases['s6']['initial']
        for mode,z in row['outputs'].items():
            key = p.label(p.MATCH,a+'-'+mode)
            v = p.p9.view(s,key)
            parts,_ = p.ev.restore(v,z['model'])
            assert len(parts)==13 and set(parts)==set(p.fit.sizes('B0',113))
            assert sum(map(len,parts.values()))==z['model']['bc7']
            assert (p.fit.folder(v,z['model']['key'])/'chain1.bc7').exists()


def test_resume_adam_and_uv(encoded,tmp_path,monkeypatch):
    s,meta,x,ctx,states,cases = encoded
    assert study.train(s,'weave',p.MATCH,x,ctx[-1])==states
    # Compare a single 6-step trajectory to disk resumes at 2 and 4.
    clone = copy.copy(s)
    clone.path = tmp_path
    clone.cfg = dict(s.cfg,starts=[0,6],save_every=6)
    first = train.warm(clone,'weave',p.MATCH,x)
    assert first['common']==states['s0']['common'] and first['indices']==states['s0']['indices']
    end = train.continuation(clone,'weave',p.MATCH,x,first,6)
    assert end['trace'][-1]['stream']==states['s6']['trace'][-1]['stream']
    left = train.restore(s,'weave',p.MATCH,x,states['s6'])
    right = train.restore(clone,'weave',p.MATCH,x,end)
    for param,other in zip(left.model.parameters(),right.model.parameters(),strict=True):
        assert torch.equal(param,other)
    with pytest.raises(ValueError,match='Wrong floating checkpoint'):
        train.restore(s,'weave',p.MATCH,x,dict(states['s6'],sha='0'*64))


@pytest.mark.parametrize('fault',['tail_layer','step','auxiliary','policy','score','bytes','stream','initial'])
def test_corruption_rejected(encoded,fault):
    s,meta,x,ctx,states,cases = encoded
    row = copy.deepcopy(cases['joint'])
    model = row['outputs']['alc']['model']
    if fault=='tail_layer':
        model['layers'][-1]='0'*64
    if fault=='step':
        row['snapshot']=states['s2']['sha']
    if fault=='auxiliary':
        model['layers'][7]='0'*64
    if fault=='policy':
        row['alc']['policy']['best']+=.01
    if fault=='score':
        row['outputs']['pick']['final']['q35']+=1
    if fault=='bytes':
        model['total']+=16
    if fault=='stream':
        row['trace']['uv']='0'*64
    if fault=='initial':
        row['initial']='x'
    with pytest.raises(ValueError):
        audit.check_branch(meta,'weave',p.MATCH,s.refs['weave'],'joint',row,states['s6'],ctx[-1])


def test_comparison_and_replay_tolerance():
    ref = dict(mse=[.001]*41,id='a',values='b')
    record = dict(model='a',values='b',lods=[dict(mse_channel=.001) for _ in range(41)])
    assert study.anchor(ref,record,.05)['delta']==[0.,0.,0.]
    record['lods'][0]['mse_channel']*=2
    with pytest.raises(ValueError,match='quality drift'):
        study.anchor(ref,record,.05)


def test_pause_corruption_and_pipeline(tmp_path,monkeypatch):
    monkeypatch.setattr(study,'WORK',tmp_path)
    s = SimpleNamespace(key='job',device='cpu',path=tmp_path,smoke=True)
    assert study.unit(s,'stage',1,lambda:7)==7
    with pytest.raises(ValueError,match='Corrupt'):
        study.unit(s,'stage',2,lambda:8)
    (tmp_path/'pause').touch()
    with pytest.raises(KeyboardInterrupt):
        study.unit(s,'second',2,lambda:8)
    monkeypatch.setattr(runner,'DEST',tmp_path/'empty')
    calls = []
    def child(cmd,cwd):
        calls.append(cmd)
        return SimpleNamespace(returncode=2 if len(calls)==3 else 0)
    monkeypatch.setattr(runner.subprocess,'run',child)
    args = SimpleNamespace(godot=tmp_path/'My Godot.exe',assets=None,base=None)
    with pytest.raises(SystemExit) as ex:
        runner.pipeline(args)
    assert ex.value.code==2 and [c[3] for c in calls[1:]]==['check','smoke']
    assert calls[1][-2:]==['--godot',str(args.godot.resolve())]
