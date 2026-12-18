"""CPU protocol tests. No Sponza download, Godot or CUDA is required."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import protocol008 as pr
import kernel008 as k
import encode008 as enc
import study008 as study
import verify008 as check


@pytest.fixture(scope='module')
def mini():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    s = SimpleNamespace(Joint=pr.Joint,p=pr.recipe(True),device='cpu',smoke=True)
    x = torch.rand(128,128,9,generator=torch.Generator().manual_seed(1234))
    x[...,8] = 1
    mat = pr.fit.m.material('t8',x.numpy())
    levels = [x]
    while len(levels[-1])>1:
        levels.append(pr.fit.m.down(levels[-1],mat))
    yield s,mat,levels
    torch.set_num_threads(old)


def fresh(mini):
    s,mat,_ = mini
    return pr.fit.trajectory(s,mat,pr.ARM,0,'test')


def test_pins_and_budget():
    p = pr.recipe(False)
    assert p['training']['steps']==1500 and p['knots'][-1]==3000 and p['codec']['steps']==128
    assert [pr.pc.budget(p,a)['total'] for a in (pr.ARM,pr.B0)]==[1407132,1756026]
    assert pr.pc.pair(pr.ARM,2)==((0,2),(0,1))
    assert pr.pc.pair(pr.ARM,4)==((0,4),(0,3))
    assert len(list(study.tasks(p)))==len(set(study.tasks(p)))==40
    assert sum(len(study.targets(p,t)) for t in pr.RECIPES)==18


def test_sets_match_exp026(mini):
    s,mat,levels = mini
    _,_,train,sel = pr.fit.m.samples(mat,levels,s.p['codec'],'cpu')
    a,b,v,hashes = enc.datasets(s,mat,levels)
    assert all(torch.equal(x,y) for x,y in zip((*a,*b),(*train,*sel)))
    assert len(v[1])==41 and len(set(hashes))==5
    with pytest.raises(ValueError,match='overlap'):
        pr.codec.distinct(v[0],v[0])


def test_seam_and_periodic_gather():
    grid = torch.rand(4,4,4,requires_grad=True)
    uv = torch.tensor([[-.01,1.01],[1.,.3],[0.,0.],[1.,1.],[.5,-2.],[.999,.001]])
    a,b = pr.codec.sample(grid,uv),k.gather(grid,uv)
    assert torch.equal(a,b)
    torch.testing.assert_close(torch.autograd.grad(a.sum(),grid)[0],torch.autograd.grad(b.sum(),grid)[0])


@pytest.mark.parametrize('mode',k.OPT)
def test_loss_grad_and_stream(mini,mode):
    j = fresh(mini)
    batch = k.draw(j)
    a = j.loss(batch)
    a.backward()
    grads = [p.grad for p in j.model.parameters()]
    j.opt.zero_grad(set_to_none=True)
    b = k.loss(j,batch,mode)
    b.backward()
    peak,relative = k.differences(grads,[p.grad for p in j.model.parameters()])
    assert torch.equal(a,b) and peak<1e-6 and relative<1e-4
    with k.path(j,mode):
        j.tick()
    assert 'loss' not in j.__dict__ and hasattr(j.audit,'layers')


def test_scoped_diagnostics_and_resume(mini,tmp_path):
    j = fresh(mini)
    old = pr.joint.stream_hash
    with pytest.raises(RuntimeError):
        with k.path(j,'no_hash'):
            raise RuntimeError()
    assert pr.joint.stream_hash is old
    k.initialize(j,'pca_low',16)
    assert j.opt.param_groups[0]['base_lr']==pytest.approx(.0008)
    k.advance(j,15,'pack')
    j.save(tmp_path/'j.pt')
    restored = fresh(mini).load(tmp_path/'j.pt')
    for x in (j,restored):
        k.advance(x,16,'pack')
    assert k.fingerprint(restored)==k.fingerprint(j)
    assert all(torch.equal(a,b) for a,b in zip(restored.model.parameters(),j.model.parameters()))
    assert all(torch.equal(a['exp_avg_sq'],b['exp_avg_sq'])
               for a,b in zip(j.opt.state.values(),restored.opt.state.values()))


def test_warm_is_seed_independent_on_active_layers(mini):
    j = fresh(mini)
    other = fresh(mini)
    with torch.no_grad():
        for p in other.model.parameters():
            p.zero_()
    for x in (j,other):
        k.warm(x,16)
    assert torch.equal(j.model.head.packed(),other.model.head.packed())
    for l,g in pr.grids(j).items():
        if pr.codec.active(l):
            assert g.abs().max()<=.460001 and torch.equal(g,pr.grids(other)[l])


def test_owners_preserve_taps():
    uv = torch.tensor([[0.,0.],[1.,1.],[-.01,.99],[.25,.75]])
    ids = enc.reached({(0,0):32},uv)[0,0]
    assert set(ids)>={0,7,56,63}
    x = np.random.default_rng(1).integers(0,256,(32,32,4),dtype=np.uint8)
    b = pr.codec.encode(x,'fast')
    for preset in pr.codec.PROFILES[1:]:
        actual = enc.sparse(x,ids,b,preset)
        expected = np.frombuffer(b,'u1').reshape(-1,16).copy()
        expected[ids] = np.frombuffer(pr.codec.encode(x,preset),'u1').reshape(-1,16)[ids]
        assert expected.tobytes()==actual


def test_true_bc7_equivalence_and_fallback(mini):
    s,mat,levels = mini
    row = enc.trial(s,mat,enc.datasets(s,mat,levels),0)
    assert pr.digest(enc.lock_codec([row]))
    assert len({a['selected'] for a in row['variants'].values()})==1
    assert all(a['reached_equal'] for a in row['variants'].values())
    assert len(set(row['refit'].values()))==1
    row['variants']['compact']['reached_equal'] = False
    row['variants']['parallel']['selected'] = 'different'
    row['refit']['cache'] = 'different'
    assert enc.lock_codec([row])==study.SERIAL


def test_shortest_eligible_and_negative_result():
    p = pr.recipe(False)
    def point(q):
        return dict(details=dict(mse=dict(final=[10**(-q/10)]*41),normal=1.))
    rows = {n+'/'+r:dict(points=[point(39) for _ in study.targets(p,r)]) for n in pr.PILOT for r in pr.RECIPES}
    for n in pr.PILOT:
        rows[n+'/random']['points'][-1] = point(40)
        rows[n+'/pca_low']['points'][1] = point(39.95)
    a = study.freeze(p,rows)
    assert not a['qualified'] and a['steps']==375
    for n in pr.PILOT:
        rows[n+'/pca_low']['points'][1] = point(39.96)
        rows[n+'/pca']['points'][3] = point(40.2)
    b = study.freeze(p,rows)
    assert b['qualified'] and b['steps']==375
    rows['floor/pca_low']['points'][1]['details']['normal'] = 1.21
    assert study.freeze(p,rows)['steps']==750


def test_bad_implementation_cannot_win():
    table = dict(output=0,loss=0,grad=0,relative=0,update=0,resume=0)
    checks = dict(modes={m:table.copy() for m in k.OPT})
    checks['modes']['pack']['resume'] = .001
    runs = [dict(rows={m:dict(seconds=10-i) for i,m in enumerate(k.OPT)})]
    assert k.lock_mode(checks,runs)=='reuse'


def test_unit_reuse_and_stale_rejection(tmp_path,monkeypatch):
    monkeypatch.setattr(study,'WORK',tmp_path)
    s = SimpleNamespace(key='fixed',path=tmp_path,smoke=True)
    assert study.unit(s,'task',lambda:3)==study.unit(s,'task',lambda:4)==3
    with pytest.raises(ValueError,match='Invalid saved unit'):
        study.unit(s,'task',lambda:5,'other inputs')


def test_reject_incomplete_archive(tmp_path):
    pr.save(tmp_path/'raw.json',{})
    with pytest.raises(ValueError,match='exactly'):
        check.verify(tmp_path)


def test_paired_region_statistics():
    uv = pr.fit.m.points(4096)
    rng = torch.Generator().manual_seed(7)
    a = torch.rand(41,len(uv),9,generator=rng)
    b = torch.rand(41,len(uv),9,generator=rng)
    regions = study.ev.spatial_errors(uv,a,b)
    lods = [dict(mse_channel=v) for v in (a-b).square().mean((1,2)).tolist()]
    check.check_regions(regions,lods,len(uv))
    regions['mse_sums'][3][10] += 1000
    with pytest.raises(ValueError,match='Spatial MSE'):
        check.check_regions(regions,lods,len(uv))
