"""No user weights, renderer or downloads required. Real XR2, BC7, teacher and ALC paths."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import plan003 as p
import codec003 as co
import study003 as study
import run_lf2_003 as runner
import verify003 as verify


@pytest.fixture(scope='module',autouse=True)
def threads():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def test_prior_receipts_and_matrix():
    refs = p.references(*p.prior())
    cfg = p.recipe(False)
    assert set(cfg['lf3']['names'])==set(refs)=={'weave','column','floor','crest'}
    assert len(p.products(cfg))==len(set(p.products(cfg)))==19
    for n,d in refs.items():
        assert set(d['files'])=={'s0','s1500','s3000','s6000','base','large'}
        assert d['files']['large']['info']['material']==n
        assert 'token' in d['files']['s0']
    assert p.pc.budget(cfg,p.ARM)['total']==1407132
    assert p.pc.budget(cfg,p.B0)['total']==1756026


def test_fresh_holdout_and_refresh():
    cfg = p.recipe(False)
    fresh,seam = p.held_uv(cfg)
    assert len(fresh)==4096 and len(seam)==128
    prev = p.fit.m.points(4096)
    torch.testing.assert_close(prev[:8],seam[:8])
    p.c.distinct(fresh,seam,prev,p.c.stratified(128,47029))
    batch = co.batches(cfg,'cpu')
    assert batch.shape==(128,4096,2)
    assert torch.equal(batch,co.batches(cfg,'cpu'))
    co.disjoint(batch,[fresh,seam,prev])
    with pytest.raises(ValueError,match='overlaps'):
        co.disjoint(batch,[batch[4,:10]])


def test_scores_and_global_selection():
    errors = np.full(41,1e-4)
    errors[9:24] = 1e-3
    errors[::8] = .01
    assert p.validation_score(errors)==pytest.approx([36,30,20])
    def unit(value):
        return dict(outputs=dict(pick=dict(final=dict(mse=[value]*41))))
    cfg = p.recipe(True)
    data = {n:{a:unit(.01) for a in ('s0','s2','s4','s6')} for n in ('x','y')}
    assert p.select_start(cfg,data)['chosen']=='s0'
    data['x']['s2'] = unit(.001)
    data['y']['s4'] = unit(.0001)
    data['x']['s6']['holdout'] = {'q35':999.}
    got = p.select_start(cfg,data)
    assert got['chosen']=='s4' and got['scores']['s4'][0]==pytest.approx(30)
    bad = copy.deepcopy(got)
    bad['chosen']='s2'
    with pytest.raises(ValueError,match='lock'):
        verify.check_decision({'start':got},{'start':bad})


def test_delta_isolation_and_frozen_teacher():
    gen = torch.Generator().manual_seed(555)
    x = torch.rand(128,128,9,generator=gen)
    mat = p.fit.m.material('test',x.numpy())
    student = torch.rand(6,17,9,generator=gen,requires_grad=True)
    teacher = torch.rand(6,17,9,generator=gen,requires_grad=True)
    gt = torch.rand(11,17,9,generator=gen)
    post = lambda a:p.c.ref.apply_decoder_postprocess(a,mat)
    gt[::2] = post(teacher).detach()
    loss = p.q1.loss
    pure = loss(student,gt,mat,.5)
    kd = loss(student,gt,mat,.5,teacher,.5)
    torch.testing.assert_close(kd,pure)
    other = teacher.roll(1,0)
    aux = lambda target:(torch.diff(post(student),dim=0)-torch.diff(target,dim=0)).square().mean()
    mix = loss(student,gt,mat,.5,other,.5)
    torch.testing.assert_close(mix,loss(student,gt,mat,0.)+.25*(aux(gt[::2])+aux(post(other))))
    assert not torch.isclose(mix,pure)
    mix.backward()
    assert teacher.grad is None and student.grad.abs().sum()>0
    with pytest.raises(ValueError,match='frozen'):
        co.teach(p.net.Teacher('base',128),torch.rand(1,32,2))


def fake_source(s,n):
    t = torch.rand((128,128,9),generator=torch.Generator().manual_seed(903))
    t[...,5] = .9
    t[...,8] = 1.
    mat = p.fit.m.material('test',t.numpy())
    levels = [t]
    while len(levels[-1])>1:
        levels.append(p.fit.m.down(levels[-1],mat))
    return mat,levels


@pytest.fixture(scope='module')
def encoded(tmp_path_factory):
    path = tmp_path_factory.mktemp('lf3')
    cfg = p.recipe(True)
    meta = dict(recipe=cfg,smoke=True)
    s = SimpleNamespace(path=path,teachers=path/'fixture',p=cfg,cfg=cfg['lf3'],device='cpu',smoke=True,
                        key=p.digest(meta),train_key=p.digest(meta),Joint=p.p9.Joint)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(p.old,'source',fake_source)
        s.refs = p.smoke_inputs(s)
        x = p.source(s,'weave')
        ctx = co.context(s,'weave',x)
        cases = {}
        for a in ('s4',*p.METHODS):
            cases[a] = co.run_xr2(s,'weave','s4',a,x,ctx)
        yield s,meta,cases


def test_real_archive_and_checkpoint_transfer(encoded):
    s,meta,cases = encoded
    for key in ('s0','s2','s4','s6','base','large'):
        t = p.load(s,'weave',key)
        assert not t.training and not any(w.requires_grad for w in t.parameters())
    broken = copy.copy(s)
    broken.refs = copy.deepcopy(s.refs)
    broken.refs['weave']['files']['base']['sha']='0'*64
    with pytest.raises(ValueError,match='digest'):
        p.load(broken,'weave','base')
    for a,row in cases.items():
        verify.check_arm(meta,'weave',s.refs['weave'],a,row,'s4')
        assert row['bank']==cases['s4']['bank']
        assert row['initial']==cases['s4']['initial']
        for mode,out in row['outputs'].items():
            p.ev.restore(p.p9.view(s,a+'-'+mode),out['model'])
    assert cases['self']['trace']['teacher']==s.refs['weave']['files']['s4']['sha']
    assert len({r['trace']['uv'] for r in cases.values() if r['trace']})==1
    assert len({r['trace']['residuals'][0]['student'] for r in cases.values() if r['trace']})==1
    assert cases['base_t']['trace']['residuals'][0]['teacher'] is not None
    assert cases['joint']['trace']['residuals'][0]['teacher'] is None


@pytest.mark.parametrize('corrupt',['trace','layer','step','val','policy','teacher','size','head'])
def test_codec_audit_rejects_corruption(encoded,corrupt):
    s,meta,cases = encoded
    row = copy.deepcopy(cases['large_t'])
    if corrupt=='trace':
        row['trace']['uv']='0'*64
    if corrupt=='layer':
        row['outputs']['alc']['model']['layers'][1]='0'*64
    if corrupt=='step':
        row['trace']['trace'][-1][0]+=1
    if corrupt=='val':
        row['outputs']['pick']['final']['q35']+=1
    if corrupt=='policy':
        row['alc']['policy']['best']+=1
    if corrupt=='teacher':
        row['trace']['teacher']=s.refs['weave']['files']['base']['sha']
    if corrupt=='size':
        row['outputs']['alc']['model']['total']+=16
    if corrupt=='head':
        row['trained']='bad'
    with pytest.raises(ValueError):
        verify.check_arm(meta,'weave',s.refs['weave'],'large_t',row,'s4')


def test_unit_resume_and_pause(tmp_path,monkeypatch):
    monkeypatch.setattr(study,'WORK',tmp_path)
    s = SimpleNamespace(path=tmp_path,key='test',smoke=True,device='cpu')
    assert study.unit(s,'A/weave/s0',1,lambda:42)==42
    assert study.unit(s,'A/weave/s0',1,lambda:0)==42
    with pytest.raises(ValueError,match='Corrupt'):
        study.unit(s,'A/weave/s0',2,lambda:0)
    (tmp_path/'pause').touch()
    with pytest.raises(KeyboardInterrupt):
        study.unit(s,'BC/weave/delta',1,lambda:None)


def test_pipeline_paths_and_stop(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'DEST',tmp_path/'empty')
    calls = []
    def child(cmd,cwd):
        calls.append(cmd)
        return SimpleNamespace(returncode=2 if len(calls)==3 else 0)
    monkeypatch.setattr(runner.subprocess,'run',child)
    args = SimpleNamespace(godot=tmp_path/'My Godot.exe',teachers=tmp_path/'weights here',assets=None,base=None)
    with pytest.raises(SystemExit) as exc:
        runner.pipeline(args)
    assert exc.value.code==2
    assert [c[3] for c in calls[1:]]==['check','smoke']
    assert calls[1][-4:]==['--godot',str(args.godot.resolve()),'--teachers',str(args.teachers.resolve())]
