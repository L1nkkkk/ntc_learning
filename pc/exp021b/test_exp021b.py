"""Offline guard tests. The separate smoke command performs the actual Vulkan round trip."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import run_exp021b as cli  # installs the same local module search order as the worker
from common21 import MATS, TRACKS, cases, save, sha, serialized
from models21 import (down, fixture, load_tps, material, points, project,
                      reference_files, samples)
from inputs020 import partition, unpack_head
from optimize018 import endpoints, unpack
from pipeline21 import check_models, verify
from plan018 import sizes
from plan020 import config
from scenes21 import (TARGET, check_pair, compare, masks, order, plan, trajectory)
from shader21 import compute, core, spatial


def test_matrix():
    assert [len(cases(stage,False)) for stage in ('b1','b2','b3')]==[5,30,34]
    assert Counter(n for name,n,a in cases('b3',False))=={256:12,1024:12,2048:6,4096:4}
    assert all(n<=next(m['side'] for m in MATS if m['name']==name) for name,n,a in cases('b3',False))
    assert len(list(plan(False)))==10
    assert len(set(cases('b2',False)))==30
    assert MATS[2]['maps'][0].endswith('tile_anti_slip_albedo.png')


def test_budget():
    o = config(False)
    assert o['training']['steps']==1500 and o['training']['samples_per_step']==8192
    assert o['training']['objective']=='L3' and o['codec']['steps']==128
    assert len(o['codec']['candidates'])==5
    assert len(set(map(tuple,points(4096).tolist())))==4096
    assert (points(4096)<0).any() and (points(4096)>1).any()


@pytest.mark.parametrize('arch,side', [('B0',197),('G2',224)])
def test_layout(arch,side):
    blob,h,_ = fixture(arch,side,'cpu')
    dims = sizes(arch,side)
    data = b''.join(blob.values())
    assert partition(data,dims)==blob
    with pytest.raises(Exception):
        partition(data[:-1],dims)
    fp = h.packed().numpy().tobytes()
    assert len(fp)==(162 if arch=='B0' else 744)
    dec = unpack_head(fp,arch,9,'cpu')
    z = endpoints(arch,unpack(blob,dims,'cpu'),dec,points(128))
    assert z.shape==(6,128,9) and z.isfinite().all()
    assert core(arch) in compute(arch) and core(arch) in spatial(arch,4)
    assert 'source_color' not in spatial(arch)
    assert ('uniform sampler2D coarse' in spatial(arch))==(arch=='B0')


def test_projection(tmp_path):
    mat,levels = load_tps(SimpleNamespace(smoke=True),MATS[0]['name'],64)
    assert mat.num_channels==9 and [m.name for m in mat.maps][-3:]==['roughness','metalness','ao']
    for arch in ('B0','G2'):
        _,h,_ = fixture(arch,64,'cpu')
        ext = project(arch,h,levels)
        assert set(ext)==set(sizes(arch,64))
    tails = reference_files(tmp_path,mat,levels,6)
    assert sum(t['size'] for t in tails)==24
    assert all(t['side']==1 for t in tails)
    x,t,fit,sel = samples(mat,levels,config(True)['codec'],'cpu')
    assert t.shape==(41,len(x),9)
    assert fit[1].shape[0]==sel[1].shape[0]==11


def test_linear_downsample():
    x = torch.zeros(2,2,9)
    x[0,:,:3] = 1
    x[...,3:6] = torch.tensor([.5,.5,1])
    x[1,:,6:] = 1
    m = material('case',x.numpy())
    pixel = down(x,m)[0,0]
    assert torch.allclose(pixel[:3],torch.ones(3)*.735357,atol=1e-5)
    assert torch.allclose(pixel[3:],torch.tensor([.5,.5,1,.5,.5,.5]))


def test_order():
    seq = [order(i) for i in range(12)]
    for i in range(0,12,2):
        assert seq[i]==seq[i+1][::-1]
    assert all(Counter(s[j] for s in seq)=={'stock':4,'G2':4,'B0':4} for j in range(3))


def test_path():
    anchors = {k:dict(n=[0,1,0],u=[1,0,0],center=[0,0,0],area=9) for k in TARGET.values()}
    for k in TRACKS:
        paths = trajectory(anchors,k,120)
        assert len(set(map(serialized,paths)))==120
        assert np.isfinite(paths).all()
        assert paths[0]==trajectory(anchors,k,300)[0]


def test_mask_pixels_and_psnr(tmp_path):
    sess = SimpleNamespace(frames=3,width=4,height=3)
    x = np.zeros((3,3,4,3),'u1')
    x[:,0,:,0] = 99
    x.tofile(tmp_path/'mask')
    assert masks(sess,tmp_path/'mask')[0]['material_pixels']==[8,4,0,0,0,0,0]
    x.fill(0)
    x.tofile(tmp_path/'reference')
    x[:,0,:,:] = 255
    x.tofile(tmp_path/'test')
    rows,score = compare(sess,tmp_path/'test',tmp_path/'reference',tmp_path/'mask',None)
    assert score is None and rows[0]['target_psnr']==0
    assert rows[0]['mse']==pytest.approx(1/3)
    with pytest.raises(ValueError):
        check_pair('repeat',rows,False)


def test_no_partial_upload(tmp_path):
    with pytest.raises(ValueError):
        check_models([], 'b2', False,'x','GPU')
    save(tmp_path/'b1/raw.json',dict(test=True))
    with pytest.raises(ValueError,match='Unexpected files'):
        verify(tmp_path,'b1',False)
    assert not (tmp_path/'b1/manifest.json').exists()


def test_no_nan():
    with pytest.raises(ValueError):
        serialized({'score':float('nan')})
    assert sha(serialized(dict(a=1,b=3)))==sha(serialized(dict(b=3,a=1)))
