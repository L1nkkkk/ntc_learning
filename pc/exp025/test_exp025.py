"""Small invariant and negative tests. No downloaded scene or GPU required."""
import copy
from pathlib import Path
import sys

import numpy as np
import pytest
from PIL import Image
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from plan25 import (ARM, HERE, MODES, SHOTS, SLOTS, TARGETS, assets25, budget,
                    chain_bytes, digest, frames, read, recipe, sha, shader)
import encode25
import scene25
import verify25


def test_both_comparisons():
    p = recipe(False)
    costs = {a:budget(1024,arch,p['grids'][a])['total'] for a,arch in ARM.items()}
    assert costs=={'b0_full':1756026,'b0_matched':1403626,'g2_full':1407056}
    assert abs(costs['g2_full']/costs['b0_matched']-1)<.0025
    assert 3*chain_bytes(1024)==4194384
    assert p['knots'][-1]==3000 and p['training']['steps']==1500
    assert p['training']['objective']=='L3' and p['codec']['steps']==128
    assert p['order']=='R' and p['codec']['train_side']==256 and p['codec']['select_side']==128


def test_asset_inventory():
    assets = read(HERE/'assets.json')
    assert len(assets)==len({a for a,n,h in assets})==71
    assert all(Path(a).name==a and verify25.is_hash(h) for a,_,h in assets)
    assert sum(n for _,n,_ in assets)==52686624
    assert TARGETS==dict(floor=9,weave=18,column=8,crest=4)


def test_changed_local_asset_is_not_overwritten(tmp_path,monkeypatch):
    monkeypatch.setattr(assets25,'ASSETS',tmp_path)
    x = tmp_path/'a.bin'
    x.write_bytes(b'user')
    with pytest.raises(ValueError):
        assets25.fetch(['a.bin',4,sha(b'test')])
    assert x.read_bytes()==b'user'
    with pytest.raises(ValueError):
        assets25.fetch(['../a.bin',4,sha(b'test')])


def test_mr_order_and_unit_normals(tmp_path,monkeypatch):
    monkeypatch.setattr(assets25,'ASSETS',tmp_path)
    paths = ['c.png','mr.png','n.png']
    for file,c in zip(paths,[(50,100,200),(220,30,90),(121,155,234)]):
        Image.new('RGB',(1024,1024),c).save(tmp_path/file)
    src = dict(normalTexture=dict(index=2),pbrMetallicRoughness=dict(
        baseColorFactor=[.588]*3+[1],baseColorTexture=dict(index=0),metallicRoughnessTexture=dict(index=1)))
    fake = dict(materials=[src]*25,samplers=[dict(wrapS=10497,wrapT=10497)],
                textures=[dict(source=i,sampler=0) for i in range(3)],images=[dict(uri=p) for p in paths])
    monkeypatch.setattr(encode25,'read',lambda _:fake)
    mat,levels = encode25.source('floor',128)
    assert [len(x) for x in levels]==[128,64,32,16,8,4,2,1]
    np.testing.assert_allclose(mat.tensor[0,0,[0,1,2,6,7,8]],np.array([50,100,200,30,90,255])/255,atol=1e-5)
    assert abs((levels[-1][0,0,3:6]*2-1).norm().item()-1)<1e-5
    src['alphaMode']='MASK'
    with pytest.raises(ValueError):
        encode25.source('floor',128)


def test_direct_chain_includes_sub_blocks(tmp_path):
    images = encode25.direct(tmp_path,[torch.full((n,n,9),.7) for n in (8,4,2,1)])
    assert len(images)==3
    for row in images:
        b = Path(row['file']).read_bytes()
        assert len(b)==112 and row['sha256']==sha(b)


def test_color_space_and_shared_decoder():
    assert 'tex_c : source_color' in shader('bc7')
    assert 'source_color' not in shader('reference')
    assert 'source_color' not in shader('g2_full')
    assert shader('b0_full')==shader('b0_matched')
    assert all('ALBEDO=a*0.587999' in shader(k) for k in MODES)
    assert 'coarse' not in shader('g2_full')
    assert 'uniform vec4 weights[93]' in shader('g2_full')
    assert 'uniform vec4 weights[21]' in shader('b0_full')


def test_poses():
    full = frames(False)
    assert set(full)==set(SLOTS) and len(SHOTS)==5
    assert len({digest(v) for v in full['walk']})==60
    assert sum(map(len,full.values()))==65 and sum(map(len,frames(True).values()))==8


def test_all_mask_codes():
    codes = scene25.CODES
    mask = np.array([[[r,g,188] for g in codes] for r in codes[:4]],dtype='u1')
    ids = scene25.decode_mask(mask)
    assert np.array_equal(ids.ravel(),np.arange(1,29))
    mask[0,0] = 0
    assert scene25.decode_mask(mask)[0,0]==0
    mask[1,2,2] = 0
    with pytest.raises(ValueError):
        scene25.decode_mask(mask)


def test_linear_sums_and_temporal_exclusion():
    ids = np.array([[0,1,8,12]])
    ref = np.zeros((1,4,3),'u1')
    test = ref.copy()
    test[0,:,0] = [255,3,7,5]
    row,prev = scene25.errors(test,ref,ids)
    assert sum(row['sse'][1:])==83 and row['sse'][0]==65025
    now = np.array([[0,2,1,12]])
    row,_ = scene25.errors(ref,test,now,prev,ids)
    assert row['temporal_pixels']==2 and row['temporal_sse']==4*(9+25)


def test_inconsistent_replay():
    rec = dict(tracks={k:dict(poses='same',rgb=['same']) for k in SLOTS})
    repeat = copy.deepcopy(rec)
    scene25.align(dict(reference=rec,repeat=repeat))
    repeat['tracks']['walk']['rgb'][0]='one pixel changed'
    with pytest.raises(ValueError):
        scene25.align(dict(reference=rec,repeat=repeat))


def test_png_recompute_and_tampering(tmp_path):
    raw = dict(captures={},pixels={},errors={})
    p = {'recipe':dict(width=2,height=1)}
    pics = {}
    z = np.zeros((1,2,3),dtype='u1')
    mask = z.copy()
    mask[0,0] = [99,99,188]
    ids = scene25.decode_mask(mask)
    for shot in SHOTS:
        raw['pixels'][shot] = [scene25.counts(ids).tolist()]
        raw['errors'][shot] = [{a:scene25.errors(z,z,ids)[0] for a in MODES[1:]}]
        for arm in ('mask',*MODES):
            path = f'screenshots/{shot}/{arm}.png'
            arr = mask if arm=='mask' else z
            pics[path] = scene25.write_png(tmp_path/path,arr)
            raw['captures'].setdefault(arm,dict(tracks={}))['tracks'][shot]=dict(rgb=[sha(arr.tobytes())])
    verify25.check_pictures(tmp_path,p,raw,pics)
    raw['errors']['floor'][0]['g2_full']['sse'][1]+=1
    with pytest.raises(ValueError):
        verify25.check_pictures(tmp_path,p,raw,pics)
    (tmp_path/'screenshots/atrium/bc7.png').write_bytes(b'invalid')
    with pytest.raises(ValueError,match='checksum'):
        verify25.check_pictures(tmp_path,p,raw,pics)
