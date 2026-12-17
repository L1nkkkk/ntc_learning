"""No GPU, game installation, checkpoints or formal 022A output required."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_exp022a as cli
import shader21
import shader22 as sh
import plan22 as plan
from verify22 import check_clip, check_micro, verify


def raw():
    return np.random.default_rng(22).normal(0,.15,372).astype('<f2').tobytes()


@pytest.mark.parametrize('arm',['V2','V3','V4','V5','V6','V7','V8','V9'])
def test_parameter_maps(arm):
    orig = np.frombuffer(raw(),'<f2').astype('f4')
    buf = sh.pack(raw(),arm)
    assert buf.nbytes == sh.size(arm)
    assert buf.nbytes == (1952 if arm=='V7' else 1488)
    x = np.random.default_rng(17).uniform(-.5,.5,size=8)
    for g in range(3):
        base = orig[g*72:g*72+72].reshape(9,8)
        bias = orig[216+9*g:225+9*g]
        left = orig[243+16*g:259+16*g].reshape(2,8)
        right = orig[291+18*g:309+18*g].reshape(9,2)
        shift = orig[345+9*g:354+9*g]
        for t in (0.,.125,.375,.5,.875,1.):
            ref = base@x + bias + (t-.5)*(right@(left@x)+shift)
            if arm=='V7':
                endpoints = buf[:432].reshape(3,2,9,8)[g]@x + buf[432:486].reshape(3,2,9)[g]
                y = endpoints[0]*(1-t)+endpoints[1]*t
            elif arm in sh.ALIGNED:
                w = buf.reshape(3,31,4)[g]
                z = w[22:]
                p = w[18:22].reshape(2,8)@x
                y = w[:18].reshape(9,8)@x+z[:,2]+(t if arm=='V6' else t-.5)*(z[:,:2]@p+z[:,3])
            else:
                y = buf[:216].reshape(3,9,8)[g]@x+buf[216:243].reshape(3,9)[g]
                y += (t if arm=='V5' else t-.5)*(right@(left@x)+shift)
            np.testing.assert_allclose(y,ref,rtol=0,atol=1e-7)


def test_source_contrasts():
    for af in (1,4):
        for n,a in enumerate(('B0','G2')):
            assert sh.spatial('V'+str(n),af)==shader21.spatial(a,af)
    for arm in ('V2','V3','V4','V5','V6'):
        src = sh.spatial(arm,1)
        assert ('switch (g)' in src)==(arm in sh.FIXED)
        assert ('int off=g*31' in src)==(arm in sh.ALIGNED)
        assert ('if (s==0.0)' in src)==(arm in sh.EVEN)
        assert ('i/2+1,0.0,right_y' in src)==(arm in sh.EVEN)
        assert 'i<5 && t>0.0' in src and 'l>5.0' in src
    assert 'weights[122]' in sh.spatial('V7',1)
    assert 'avg_head(UV,big,l,a,n,m)' in sh.spatial('V8',4)
    assert 'if (l<=5.0)' in sh.spatial('V8',4)
    assert 'float16_t' in sh.compute('V9') and 'float16_t' not in sh.compute('V4')
    with pytest.raises(ValueError):
        sh.spatial('V9',1)
    with pytest.raises(ValueError):
        sh.spatial('V8',1)
    with pytest.raises(ValueError):
        sh.pack(raw()[:-2],'V6')


def test_spirv_requires_arithmetic():
    words = [0x07230203,0,0,0,0,3<<16 | 22,3,16,4<<16 | 23,4,3,4]
    def ops(w):
        return plan.spirv_stats(np.array(w,'<u4').tobytes())['half_ops']
    assert ops(words)==0
    assert ops(words+[5<<16 | 148,3,5,1,2])==1
    assert ops(words+[5<<16 | 133,4,5,1,2])==1
    with pytest.raises(ValueError):
        ops(words+[0])


def test_coverage_does_not_treat_fractional_lod_as_zero():
    x = np.zeros((8,16,3),'u1')
    x[:,:12,0] = 95
    x[:,:4,1] = 255
    x[:,4:8,2] = 255
    r = plan.footprint(x)
    assert [r[k] for k in ('target','zero','fractional01','tiles','mixed')]==[96,32,32,2,1]


def test_gate_pairing():
    p = plan.protocol(False)
    assert len(list(plan.orders({'protocol':p})))==132
    for arms in (sh.AF1,sh.AF4,sh.RD):
        n = 18 if arms==sh.RD else 12
        rows = plan.schedule(arms,n)
        for a in arms:
            assert all(sorted(r)==sorted(arms) for r in rows)
            for b in arms:
                if a!=b:
                    assert sum(r.index(a)<r.index(b) for r in rows)==n//2
    assert len(plan.probes(4096))==41*4096*16
    assert len(list(plan.planned({'protocol':p})))==6
    assert plan.target('V8')=='reference' and plan.target('repeat_g2')=='V1'


def test_parent_and_protocol():
    assert plan.old.verify_replay(plan.ARCHIVE,quiet=True)==plan.PARENT
    ref = plan.read(plan.ARCHIVE/'b3/raw.json')['models']
    assert {r['probes'] for r in ref}=={plan.sha(plan.probes(4096))}


def test_cache_path_and_tampering(tmp_path):
    run = object.__new__(cli.Run)
    run.uid,run.out = 'one',tmp_path
    build = lambda: {'value':12}
    folder = tmp_path/'part'
    assert run.cached(folder,build)==build()
    assert run.cached(folder,lambda:None)==build()
    run.uid = 'other'
    with pytest.raises(ValueError,match='Damaged'):
        run.cached(folder,build)
    run.uid = 'one'
    rec = plan.read(folder/'done.json')
    rec['row']['value'] = 31
    plan.save(folder/'done.json',rec)
    with pytest.raises(ValueError,match='Damaged'):
        run.cached(folder,build)


def test_refuse_incomplete(tmp_path):
    with pytest.raises(ValueError,match='four data'):
        verify(tmp_path)
    with pytest.raises(ValueError,match='Wrong clip'):
        check_clip({'protocol':plan.protocol(False)},dict(arms={},af=4,track='ground'),4,'ground',sh.AF4)


def test_half_capability_does_not_hide_other_arms():
    d = dict(gpu='test',driver='vulkan',method='forward_plus',material='m',half_feature=False,arms={})
    with pytest.raises(ValueError,match='Missing microbenchmark'):
        check_micro({'smoke':True,'protocol':plan.protocol(True)},d,'m')


def test_worker_is_foreground(monkeypatch,tmp_path):
    monkeypatch.setattr(cli,'WORK',tmp_path)
    monkeypatch.setattr(cli.jobs,'worker',lambda key,options: 71 if options==[] else 9)
    monkeypatch.setattr(cli.jobs,'start',lambda *_:pytest.fail('detached worker'))
    try:
        assert cli.main(['run'])==71
        assert len(list((tmp_path/'job').glob('*.log')))==1
    finally:
        plan.old.cli.configure()


def test_formal_scene_contract_on_archived_native_bindings():
    from verify22 import check_view
    shot = plan.read(plan.ARCHIVE/'b4/raw.json')['clips'][0]['arms']
    meta = dict(smoke=False,protocol=plan.protocol(False),materials={},device=shot['G2']['info']['gpu'])
    for m in plan.MATS:
        name = m['name']
        rec = shot['G2']['info']['materials'][name]
        meta['materials'][name] = dict(grid=m['side'],uniform={'V1':'a'*64},
                                       original={k:rec[k] for k in ('surfaces','stock')})
    for old,name in [('reference','reference'),('G2','V1')]:
        info = shot[old]['info']
        info.update(arm=name,shader_sha=plan.sha(plan.scene_source(name,1).encode()))
        for t in info['tracks'].values():
            t.update(view_hash='1'*64,path_hash='2'*64)
        for m in info['materials'].values():
            m['packed_sha'] = 'a'*64
        check_view(meta,info,name,1,list(info['tracks']),False)
        rec = next(iter(info['materials'].values()))
        rec['bound']['tex_c'][0] //= 2
        with pytest.raises(ValueError,match='reference|binding'):
            check_view(meta,info,name,1,list(info['tracks']),False)


def test_frame_must_use_same_pose_reference():
    from verify22 import frames
    y = dict(hashes=['truth'])
    x = dict(hashes=['test'])
    f = dict(sha256='test',reference='truth',mse=0.,target_mse=0.,psnr=120.,target_psnr=120.)
    assert frames(x,y,[f],1)==120.
    with pytest.raises(ValueError,match='Unpaired image'):
        frames(x,y,[dict(f,reference='next')],1)


def test_profile_options_cannot_reduce_collection():
    with pytest.raises(SystemExit) as ex:
        cli.main(['run','--track','ground'])
    plan.old.cli.configure()
    assert ex.value.code==2


def test_no_reprojection_if_missing_formal_maps(tmp_path,monkeypatch):
    import collect22
    s = object.__new__(cli.Run)
    s.smoke,s.path = False,tmp_path
    monkeypatch.setattr(collect22,'materials',lambda *a:pytest.fail('Would rebuild maps'))
    with pytest.raises(ValueError,match='Missing 021B maps'):
        collect22.references(s)
    assert not list(tmp_path.iterdir())
