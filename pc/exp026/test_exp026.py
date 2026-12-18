"""Protocol and negative tests. No downloaded assets, renderer or training checkout needed."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import itertools
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import plan26 as p
import bench26 as bench
import codec26
import fit26
import scene26 as scene
import shader26 as sh
import verify26
import viewer26
from resize017 import initial


def test_protocol():
    q = p.recipe(False)
    assert q['order']=='R' and q['knots']==[375,750,1500,3000]
    assert q['init_seed']==1701 and q['seeds']==[0,1]
    assert q['training']['objective']=='L3' and q['codec']['steps']==128
    assert len(p.TARGETS)*len(q['seeds'])*len(p.PRIMARY)*q['knots'][-1]==192000
    assert len(p.ARMS)*len(p.TARGETS)*len(q['seeds'])*41==3608
    assert [p.budget(q,a)['total'] for a in p.PRIMARY]==[
        1756026,1403626,1407056,1407132,1407056,1407132,1407132,1218860]
    assert all(p.budget(q,a)==p.budget(q,'g2_full') for a in p.CODEC)
    assert [n for n in fit26.sizes('G2',952).values()]==[952,476,238,119,59,29,14,7,3,1]


def test_physical_reads():
    for a,expected in [('g2_full',[2,4,2,4,2]),('shift_xr2',[2,3,3,3,3]),('phase_xr2',[3,2,4,2,3])]:
        assert [len(sh.layers(a,j)[2]) for j in range(5)]==expected
        assert len(sh.layers(a,5)[2])==2
    assert p.pair('b0_matched',0)==((0,0),(1,0))
    assert p.pair('shift952',4)==((0,4),(0,3))
    assert p.pair('shift_r2',1)==p.pair('g2_full',1)
    assert p.pair('phase_xr2',1)==p.pair('shift_r2',2)
    with pytest.raises(ValueError):
        p.pair('unknown',0)


@pytest.mark.parametrize('arm',['g2_xr2','shift_r2','shift_xr2','phase_xr2','shift952'])
def test_rank_pair_with_different_inputs(arm):
    # Independent matrix calculation from the serialized shader constants.
    rng = np.random.default_rng(2526)
    head = fit26.Single(initial('G2',128,9,1701),arm).head
    with torch.no_grad():
        for t in head.parameters():
            t.copy_(torch.tensor(rng.normal(0,.24,tuple(t.shape))))
    h = head.deployed()
    raw = h.packed().numpy().tobytes()
    assert len(raw)==p.budget(p.recipe(False),arm)['fp16']
    buf = sh.pack(arm,raw).reshape(-1,4)
    assert len(buf)==sh.vec_count(arm)
    x,y = rng.normal(size=(2,7,8)).astype('f4')
    for j in range(6):
        w = buf[j*21:j*21+18].reshape(9,8)
        b = buf[j*21+18:j*21+21].flatten()[:9]
        lhs = h(torch.from_numpy(x),j).numpy()
        assert np.allclose(x@w.T+b,lhs,atol=2e-6)
        if j==5 or (j%2==1)!=p.xr(arm):
            continue
        k = 126+13*(j//2)
        a = buf[k:k+4].reshape(2,8)
        r = buf[k+4:k+13]
        rhs = h(torch.from_numpy(y),j+1).numpy()
        for t in (.0,.125,.5,.875,1.):
            folded = ((1-t)*x+t*y)@w.T+b+t*((y@a.T)@r[:,:2].T+r[:,2])
            assert np.allclose(folded,(1-t)*lhs+t*rhs,atol=2e-6)


def test_odd_folds_and_aliases():
    h = initial('G2',128,9,1701).head.deployed()
    raw = h.packed().numpy().tobytes()
    a = sh.pack('g2_both',raw)
    assert np.array_equal(a[:93*4],sh.pack('g2_full',raw))
    assert np.array_equal(a[:114*4],sh.pack('g2_fold1',raw))
    x = torch.randn(3,8)
    for i,j in enumerate((1,3)):
        v = a[(93+21*i)*4:][:84]
        assert np.allclose(x.numpy()@v[:72].reshape(9,8).T+v[72:81],h(x,j).numpy(),atol=1e-6)
    for arm in p.FOLDS:
        assert scene.deployed_arm(arm)=='g2_full'
    for arm in p.CODEC:
        assert p.base_arm(arm)=='g2_full'
        assert scene.deployed_arm(arm)==arm
    with pytest.raises(ValueError):
        sh.pack('shift952',raw)


def test_deployment_uses_own_chain(tmp_path,monkeypatch):
    def files(folder,*_):
        return {'chains':[{'file':str(folder/'chain0.bc7')}]}
    monkeypatch.setattr(fit26.m,'model_files',files)
    s = SimpleNamespace(models=tmp_path/'models',path=tmp_path)
    models = {}
    fp = bytes(744)
    for arm in ('g2_full',*p.CODEC):
        k = p.key(0,'column',arm)
        p.atomic(s.models/k/'weights.fp16',fp)
        p.atomic(s.models/k/'chain0.bc7',arm.encode())
        models[k] = dict(arch='G2',grid=128,id=p.sha(arm.encode()+fp))
    for arm in (*p.CODEC,*p.FOLDS):
        rec = scene.model_input(s,models,0,'column',arm)
        assert Path(rec['chains'][0]['file']).read_text()==scene.deployed_arm(arm)
    p.atomic(s.models/'0/column/g2_basis/chain0.bc7',b'g2_full')
    with pytest.raises(ValueError,match='changed'):
        scene.model_input(s,models,0,'column','g2_basis')


def test_shift_gradients_and_wrap():
    model = fit26.Single(initial('G2',128,9,1701),'shift_xr2')
    dims = fit26.sizes('G2',128)
    grids = dict(zip(dims,model.grids,strict=True))
    uv = torch.tensor([[.25,-.25],[1.25,.75],[.5,.5]])
    ys = codec26.endpoints('shift_xr2',grids,model.head,uv)
    for j in range(6):
        z = model.decode_integer_lod_raw(uv,j,eff_grids=model.grids)
        assert torch.allclose(z,ys[j]) and torch.allclose(z[0],z[1])
        model.zero_grad(set_to_none=True)
        z.sum().backward()
        assert {k for k,v in grids.items() if v.grad is not None}==set(p.pair('shift_xr2',j))


def test_native_order_and_code():
    q = p.recipe(False)
    assert len(bench.programs(0))==24 and len(bench.programs(1))==11
    assert len(bench.schedule(q,0))==18 and bench.schedule(q,1)==[]
    assert all(set(seq)==set(bench.programs(0)) for seq in bench.schedule(q,0))
    assert len(p.TARGETS)*sum(map(len,bench.schedule(q,0)))*len(p.PATTERNS)==25920
    for arm,part in bench.programs(0).values():
        src = sh.compute(arm,41*4096,part)
        assert 'points[167936+k/4][k%4]' in src
        assert sh.decoder(arm) in sh.spatial(arm)
        assert f'weights[{sh.vec_count(arm)}]' in src
    with pytest.raises(ValueError,match='SPIR-V'):
        bench.spirv(bytes(24))


def test_schedules_and_views():
    q = p.recipe(False)
    order = list(scene.orders(q))
    for i in range(8):
        assert {arm for cycle,arm in order if cycle==i}==set(p.TIMED)
        assert {arm for cycle,arm in order[i::8]}==set(p.TIMED)
    assert len(order)==64
    views = scene.timed_views(q)
    assert views['holdout']!=views['walk']
    assert all(views[k]==5*q['views'][k] for k in views)
    rec = dict(tracks={k:dict(poses='same',rgb=['ok']) for k in p.SLOTS})
    other = deepcopy(rec)
    scene.align(dict(reference=rec,repeat=other))
    other['tracks']['holdout']['poses']='different'
    with pytest.raises(ValueError,match='Pose'):
        scene.align(dict(reference=rec,repeat=other))


def test_mask_proxy_and_eval_disjoint(monkeypatch):
    q = p.recipe(True)
    q['bench'].update(width=4,height=2)
    s = SimpleNamespace(height=1,width=4,p=q)
    monkeypatch.setattr(scene,'array',lambda *_:[None,None])
    monkeypatch.setattr(scene,'decode_mask',lambda _:np.array([[0,1,9,28]],dtype='i4'))
    assert np.array_equal(bench.mask_proxy(s),[[0,.5,1.5,5]]*2)
    x = torch.tensor([[0,1],[1,0]])
    with pytest.raises(ValueError,match='overlap'):
        codec26.distinct(x,x)


def test_static_png_and_viewer(tmp_path):
    raw = dict(captures={},pixels={},errors={})
    meta = {'recipe':dict(width=2,height=1)}
    pics = {}
    z = np.zeros((1,2,3),'u1')
    mask = z.copy()
    mask[0,0] = [99,99,188]
    ids = scene.decode_mask(mask)
    for shot in p.SHOTS:
        raw['pixels'][shot] = [scene.counts(ids).tolist()]
        raw['errors'][shot] = [{a:scene.errors(z,z,ids)[0] for a in p.MODES[1:]}]
        for arm in ('mask',*p.MODES):
            path = f'screenshots/{shot}/{arm}.png'
            arr = mask if arm=='mask' else z
            pics[path] = scene.write_png(tmp_path/path,arr)
            raw['captures'].setdefault(arm,dict(tracks={}))['tracks'][shot]=dict(rgb=[p.sha(arr.tobytes())])
    assert len(pics)==60 and len(list(itertools.combinations(viewer26.LABELS,2)))==55
    for route in ('walk','holdout'):
        html = viewer26.template(route)
        assert route+'.rgb' in html and 'shift952' in html and 'EXP-025' not in html
    verify26.check_pictures(tmp_path,meta,raw,pics)
    raw['errors']['floor'][0]['shift_xr2']['sse'][1]+=1
    with pytest.raises(ValueError,match='Static error'):
        verify26.check_pictures(tmp_path,meta,raw,pics)


def test_reject_bad_quality_fields():
    q = dict(lod=1.5,mae=.002,p99=.01,peak=.02,normal_ang_mean=.3,normal_ang_p95=1.,
             mse_channel=.01,psnr_channel=20.,mse8=.01,psnr8=20.)
    for name in ('albedo','albedo_linear','normal','roughness','metalness','ao'):
        q[name+'_mse'],q[name+'_psnr'] = .01,20.
    verify26.check_quality(q,12,'synthetic')
    for k,value in [('lod',1.),('mae',.0051),('p99',.0251),('psnr_channel',21.),
                    ('psnr8',19.),('normal_mse',.02),('normal_ang_p95',float('nan'))]:
        with pytest.raises(ValueError,match='Vulkan'):
            verify26.check_quality({**q,k:value},12,'synthetic')


def test_malformed_matrix_rejected():
    with pytest.raises(ValueError,match='Incomplete RD matrix'):
        verify26.check_rd(dict(recipe=p.recipe(False)),{'rd':{}})
    with pytest.raises(ValueError,match='device'):
        verify26.check_gpu(dict(gpu='RTX',smoke=False),
                           dict(gpu='cpu',method='forward_plus',driver='vulkan'))


def test_empty_stage_or_missing_report_rejected():
    stats = dict(common='a'*64,initial='b'*64,initial_grid='c'*64,indices='d'*64,anchor='e'*64,
                 step=8,loss=[.1]*4,refit=[.1,.09],select=[.1,.09],focus=[],basis={},stage_mse={})
    with pytest.raises(ValueError,match='Stage curves'):
        verify26.check_stats(p.recipe(True),stats,'shift952')
    with pytest.raises(ValueError,match='Focus sweep'):
        verify26.check_stats(p.recipe(True),stats,'g2_focus')


def test_foreground_worker_pause_and_resume(tmp_path,monkeypatch):
    import os
    import run_exp026 as driver
    jobs = driver.jobs
    for name in ('ROOT','LABEL','EXPERIMENT','JOBS','CURRENT'):
        monkeypatch.setattr(jobs,name,getattr(jobs,name))
    monkeypatch.setenv('NTC_EXP011B_PAUSE_FILE','')
    monkeypatch.setenv('NTC_ASTCENC_TIMEOUT','120')
    monkeypatch.setitem(sys.modules,'ntc_lab.exp026',driver)
    monkeypatch.setattr(driver,'WORK',tmp_path)

    def pause_once(args):
        assert args.base==tmp_path.resolve()
        with jobs.job_lock() as free:
            assert not free
        assert jobs.status(pause=True)==0
        assert Path(os.environ['NTC_EXP011B_PAUSE_FILE']).is_file()
        p.progress('safe point')
        pytest.fail('ignored pause request')

    monkeypatch.setattr(driver,'run',pause_once)
    assert driver.main(['run','--base',str(tmp_path)])==130
    assert jobs.current()['state']=='paused'
    monkeypatch.setattr(driver,'run',lambda args: 0)
    assert driver.main(['run'])==0
    assert jobs.current()['state']=='completed' and len(list((tmp_path/'job').glob('*.log')))==2
