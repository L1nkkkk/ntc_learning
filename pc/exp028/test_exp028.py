"""Run from repository root with the EXP-027 Python, no hardware needed."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import plan28 as t
import codec28 as q
import gpu28 as gpu
import models28 as models
import verify28 as audit


def test_topology():
    t.fr.test()
    assert len(t.active(t.B))==11 and len(t.active(t.X))==6
    assert t.active(t.F)==t.active(t.D)==[(0,k) for k in range(7)]
    assert t.pair(t.D,5)==((0,6),(0,5))


def test_sources_and_paired_order():
    r = t.recipe(False)
    assert len(set(r['targets'].values()))==len(r['targets'])==21
    assert list(r['targets'].values())[:4]==[9,18,8,4]
    assert set(r['targets'].values())==set(range(25))-{0,2,3,20}
    assert len(t.labels(r))==21
    for i in range(0,6,2):
        a = t.schedule(r,i)
        assert sorted(a)==sorted(t.labels(r))
        assert a==t.schedule(r,i+1)[::-1]
        assert [v['prefix'] for v in gpu.jobs(r,'timing',i) if v['arm']=='bc7']==[0]
    assert t.recipe(False)['knots'][-1]==3000 and r['steps']==6000


@pytest.mark.parametrize('arm',t.ARMS)
def test_storage_and_shader(arm):
    side = 1024
    base = t.p.old.budget(side,'B0' if arm==t.B else 'G2',side)
    assert base['bc7']+base['tail']+t.FP[arm]==t.BYTES[arm]
    data = t.buffer(arm,bytes(t.FP[arm]))
    code = t.spatial(arm,side)
    assert 'weights['+str(len(data)//16)+']' in code
    if arm in (t.F,t.D):
        assert 'if(t>0.0)' in code and 'switch' not in code
        assert code.count('=fma(')==(15 if arm==t.D else 0)
    assert t.BYTES[t.DIRECT]==3*t.p.old.chain_bytes(side)


def test_mask_colors_and_empty_background():
    values = [99,137,165,188,207,225,240]
    pix = [[values[k%5],values[l],values[k//5]] for k in range(21) for l in range(7)]
    a = gpu.decode(np.array(pix+[[0,0,0]],'u1'),21)
    np.testing.assert_array_equal(a[:-1],np.arange(147))
    assert a[-1]<0
    with pytest.raises(ValueError):
        gpu.decode(np.array([[21,35,88]],'u1'),21)


def test_zstd_and_corrupt_checkpoint(tmp_path):
    blob = b'hello'*1024
    f = tmp_path/'done.json'
    row = models.sealed(f,'a',lambda:models.compress(blob))
    assert row['sha']==t.sha(blob) and set(row['zstd'])=={'3','9','19'}
    assert models.sealed(f,'a',lambda:None)==row
    with pytest.raises(ValueError):
        models.sealed(f,'other',lambda:None)
    obj = t.read(f)
    obj['record']['bytes'] -= 1
    t.save(f,obj)
    with pytest.raises(ValueError):
        models.sealed(f,'a',lambda:None)


def test_ubo_static_deltas():
    rng = np.random.default_rng(28)
    fp = rng.normal(size=126).astype('<f2')
    data = np.frombuffer(t.buffer(t.D,fp.tobytes()),'<f4').reshape(-1,4)
    b = fp[72:].reshape(6,9).astype('f4')
    packed = data[18:,:3].reshape(6,9)
    for lod in np.arange(41)/8:
        i = min(int(lod),4)
        z = packed[0]+np.clip(lod-np.arange(5),0,1)@packed[1:]
        np.testing.assert_allclose(z,b[i]+(b[i+1]-b[i])*(lod-i),atol=1.e-6)


def test_reject_missing_gpu_samples():
    r = t.recipe(True)
    tracks = {k:dict(samples=[[2,1,.5]]*3,gpu_ms=[1,1]) for k in t.TRACKS}
    row = dict(size=r['sizes'][0],gpu='example',order=t.schedule(r,0),
               runs={arm:tracks for arm in t.labels(r)})
    audit.check_timing(row,r,r['sizes'][0],0,'example')
    tracks['walk']['samples'][0][1] = 0
    with pytest.raises(ValueError):
        audit.check_timing(row,r,r['sizes'][0],0,'example')


def test_fr_resume_and_f6(tmp_path):
    # Interrupt inside L3 and L11. Compare tensors, not file metadata.
    r = t.recipe(True)
    rng = np.random.default_rng(991)
    x = rng.uniform(.15,.85,size=(128,128,9)).astype('f4')
    x[...,5] = .9
    mat = t.m.material('sponza_fixture',x)
    s = SimpleNamespace(p=r,key='fixture',device='cpu',pause=lambda:None,Joint=t.p.old.trainer())
    folder = tmp_path/'restart'
    folder.mkdir()
    j,_ = q.train(s,mat,t.D,tmp_path)
    before = {k:v.clone() for k,v in j.model.state_dict().items()}
    for name in ['l3.pt','l11.pt']:
        def interrupt():
            if (folder/name).exists():
                raise InterruptedError
        s.pause = interrupt
        with pytest.raises(InterruptedError):
            q.train(s,mat,t.D,folder)
    s.pause = lambda:None
    restored,_ = q.train(s,mat,t.D,folder)
    for k,v in restored.model.state_dict().items():
        torch.testing.assert_close(v,before[k],rtol=0,atol=0)
    points = t.m.points(128)
    layers = dict(zip(j.dims,j.model.grids))
    a = q.endpoints(t.D,layers,j.model.head,points)
    layers[0,6] = layers[0,6]+.1
    b = q.endpoints(t.D,layers,j.model.head,points)
    assert (a[:5]==b[:5]).all() and (a[5]!=b[5]).any()
