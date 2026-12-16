"""CPU protocol tests. The standalone smoke command additionally runs the entire GL queue."""
from pathlib import Path
import sys
import zlib
import base64
from hashlib import sha256

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_exp020a as runner
from batch020 import cache_part
from bc7_018 import Codes, encode, decode
from inputs020 import Source, partition, unpack_head
from motion020 import mapping, resolve, capture, warp
from plan018 import sizes
from plan020 import config, counts, PAIRS, DEST, WORK
from records020 import indexed, sources
from render020 import stripes, camera
from resize017 import owners, initial, crop


def test_job_isolation():
    runner.configure()
    assert runner.jobs.EXPERIMENT=='exp020a' and runner.jobs.ROOT==runner.HERE
    assert runner.jobs.JOBS==WORK/'job' and DEST==runner.HERE/'data'
    assert len(PAIRS)==len(set(PAIRS))==9
    assert counts(config(False))==dict(models=33,levels=408,quality=1353,frames=16170,
        perception=330,samples=315,timings=3024,memory=33)
    assert config(False)['training']['device']=='cuda'
    assert set(['pc/exp020/scene020.glsl','pc/exp017/resize017.py',
                'pc/exp018/optimize018.py']).issubset(sources())


def test_source_no_local_weights(tmp_path):
    source = Source()
    assert len(source.psnr)==246
    with pytest.raises(FileNotFoundError,match='cache018'):
        source.locate(tmp_path)
    for pair in source.models:
        meta = source.meta['materials'][pair[0]]
        source.check_inputs(pair[0],{k:v for k,v in meta.items() if k!='invocations'})
        assert source.models[pair]['shader'] in ('group_rank2','B0_shared')


@pytest.mark.parametrize('b,g,bsize,gsize',[(226,256,87440,87408),(212,240,76816,76976),
                                           (197,224,67040,66992),(169,192,49200,49200)])
def test_rates_and_heads(b,g,bsize,gsize):
    for arch,side,target in [('B0',b,bsize),('G2',g,gsize)]:
        dims = sizes(arch,side)
        m = initial(arch,side,9,1701)
        assert [p.shape[0] for p in m.grids]==list(dims.values())
        assert len(partition(bytes(target),dims))==len(dims)
        for diff in (-1,1):
            with pytest.raises(ValueError):
                partition(bytes(target+diff),dims)
        uv = torch.rand(8,2)
        y = m.decode_continuous_lod_raw(uv,2.25,eff_grids=m._effective_grids())
        y.square().mean().backward()
        assert torch.isfinite(y).all()
        if arch=='G2':
            assert m.head.A.grad.abs().sum()>0 and m.head.B.grad.abs().sum()>0
        packed = m.head.packed().numpy().tobytes()
        assert unpack_head(packed,arch,9,'cpu').packed().numpy().tobytes()==packed
        with pytest.raises(ValueError):
            unpack_head(packed[:-2],arch,9,'cpu')


@pytest.mark.parametrize('side',[1,3,7,13,15,25,49,105,113,169,197,212,224,226,240,256])
def test_seam_coloring(side):
    # Every pixel center, block boundary and wrap seam, including both axes.
    x = torch.arange(side+1)/side
    uv = torch.cartesian_prod(x,x)
    n = (side+3)//4
    active = torch.zeros(n**2,dtype=torch.long)
    covered = torch.zeros(len(uv),dtype=torch.long)
    xyz = (uv*side-.5).floor().long()
    taps = (xyz[:,None,:]+torch.tensor([[0,0],[0,1],[1,0],[1,1]]))%side//4
    ids = (taps[...,0]+n*taps[...,1]).sort(1).values
    for mask,assigned in owners(uv,side):
        active+=mask.long()
        covered+=(assigned>=0).long()
        assert torch.equal(mask[ids],ids==assigned[:,None])
    assert (active==1).all()
    assert torch.equal(covered,1+(ids[:,1:]!=ids[:,:-1]).sum(1))


def test_padded_qat():
    pixels = np.random.default_rng(32).integers(0,256,(13,13,4),dtype='u1')
    blob = encode(pixels,'fast')
    module = Codes(blob,'cpu')
    assert module.pack()==blob
    x = crop(module,13)
    assert x.shape==(13,13,4)
    np.testing.assert_array_equal(x.detach().numpy()*256+127.5,decode(blob,13))
    x.square().mean().backward()
    assert torch.isfinite(module.codes.grad).all()


@pytest.mark.parametrize('scene',['push','pan','glint','ground','ground_af4'])
def test_motion_inverse(scene):
    w,h = 48,32
    uv,mask = mapping((w,h),256,scene,.55,.5,'cpu')
    def world(x,y,t):
        s,r,k,u = camera(scene,t)[0]
        return torch.stack((s*x/(1-k*y/h)+256*u,s*r*y/(1-k*y/h)),dim=-1)
    y,x = torch.meshgrid(torch.arange(h)+.5-h/2,torch.arange(w)+.5-w/2,indexing='ij')
    prev = world(uv[0,:,:,0]*w/2,uv[0,:,:,1]*h/2,.5)
    assert mask.any()
    torch.testing.assert_close(prev,world(x,y,.55),atol=1e-4,rtol=1e-5)
    if scene=='glint':
        assert mask.all()
        assert torch.allclose(warp(x[...,None],uv),x[...,None],atol=1e-5)
    if scene=='pan':
        assert not mask.all()


def test_history_clamping_and_mask():
    grid,mask = mapping((12,8),32,'pan',.6,.0,'cpu')
    x = torch.rand(8,12,3)
    y = resolve(x,x*0+10.,grid,mask,.875)
    assert torch.equal(x[~mask],y[~mask]) and y.max()<=1
    assert resolve(x,None,grid,mask,.875) is x
    assert stripes(2560,3)==[(0,853),(853,854),(1707,853)]


def test_rgb_sample():
    rgb = np.array([0.,.5,1.],dtype='f4')
    r = capture('m','a','s',1,rgb)
    raw = zlib.decompress(base64.b64decode(r['rgb8']))
    assert raw==bytes([0,128,255]) and sha256(raw).hexdigest()==r['sha256']


def test_cache_corruption_and_duplicate_keys(tmp_path):
    file = tmp_path/'part.json'
    rows = dict(q=[1,2])
    cache_part(file,'a',lambda:rows,False)
    assert cache_part(file,'a',lambda:None,False)==rows
    with pytest.raises(ValueError,match='cache'):
        cache_part(file,'b',lambda:None,False)
    file.write_text(file.read_text().replace('1,','0,'),encoding='utf8')
    with pytest.raises(ValueError,match='cache'):
        cache_part(file,'a',lambda:None,False)
    with pytest.raises(ValueError):
        indexed([1,1],lambda x:x,[1,2],'dummy')



def test_training_checkpoint_and_packed_replay(tmp_path):
    from types import SimpleNamespace
    from inputs018 import prepare, ref
    from batch020 import load_or_fit
    m = ref._material(SimpleNamespace(smoke=True),'synthetic_mat')
    o = config(True)
    _,_,_,f,s = prepare(m,o['codec'],None)
    run = lambda: load_or_fit(None,None,m,'G2_240',o,f,s,tmp_path,'test','a'*32)
    payload,head,stats = run()
    p,h,t = run()
    assert p==payload and torch.equal(h.packed(),head.packed()) and t==stats
    assert (tmp_path/'float.pt').is_file()
    (tmp_path/'fit_pick.fp16').write_bytes(b'broken')
    with pytest.raises(ValueError,match='Damaged'):
        run()


def test_launch_stops_after_failed_preflight(monkeypatch,tmp_path):
    monkeypatch.setattr(runner,'HERE',tmp_path)
    monkeypatch.setattr(runner,'JOB',tmp_path/'job')
    monkeypatch.setattr(runner.jobs,'JOBS',tmp_path/'job')
    monkeypatch.setattr(runner.jobs,'CURRENT',tmp_path/'job/current.json')
    monkeypatch.setattr(runner.jobs,'ROOT',tmp_path)
    calls = []
    def fail(cmd,cwd):
        calls.append(cmd)
        return 1
    monkeypatch.setattr(runner.subprocess,'call',fail)
    monkeypatch.setattr(runner.jobs,'start',lambda args:pytest.fail('started after failure'))
    assert runner.main(['launch'])==1 and len(calls)==1
