"""CPU protocol, bitstream and selection tests, plus optional end-to-end GL."""
import csv
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_exp018 as runner
import bc7_018 as bc7
from collect016 import float_levels
from inputs018 import References, old, prepare, ref, restore, stratified, validate_fast
from models016 import Trainable, expected_params
from optimize018 import loss, owners, pick, unpack
from plan018 import ARCH, CANDIDATES, STAGES, active, counts, protocol, sizes
from records018 import DEST, WORK, verify


def test_plan():
    runner.configure()
    assert runner.jobs.EXPERIMENT=='exp018' and runner.jobs.ROOT==runner.HERE
    assert runner.jobs.JOBS==runner.JOB and DEST==runner.HERE/'data' and WORK==runner.JOB.parent
    assert counts(False)==dict(models=84,quality=3444,pairs=1596,levels=1092,optimization=72)
    assert len(STAGES)==len(set(STAGES))==14
    for arch,declared in [('B0',109280),('G2',87408)]:
        dims = sizes(arch,256)
        assert sum(16*((n+3)//4)**2 for n in dims.values())==declared
        keys = {(0,2),(0,3)}|({(1,1),(1,2)} if arch=='B0' else set())
        assert {k for k in dims if active(k,True)}==keys
    assert [2*expected_params('rank2',c) for c in (9,10)]==[744,816]


@pytest.mark.parametrize('mode',range(8))
def test_bit_exact_ste_and_anchor_limits(mode):
    rng = np.random.default_rng(1800+mode)
    blocks = rng.integers(0,256,(256,16),np.uint8)
    blocks[:,0] = (blocks[:,0]&(256-(2<<mode))) | (1<<mode)
    original = blocks.tobytes()
    m = bc7.Codes(original,'cpu')
    assert m.pack()==original
    m().square().mean().backward()
    assert torch.isfinite(m.codes.grad).all() and m.codes.grad.abs().sum()>0
    with torch.no_grad():
        m.codes.copy_(torch.linspace(-100,300,m.codes.numel()))
    with pytest.raises(ValueError,match='outside'):
        m.pack()
    m.project()
    output = m.pack()
    assert output!=original and np.array_equal(bc7.signatures(output)[2],bc7.signatures(original)[2])
    assert np.array_equal(m().detach().numpy(),bc7.decode(output,64))
    assert bc7.Codes(output,'cpu').pack()==output


def test_reserved_and_bad_size():
    with pytest.raises(ValueError,match='Reserved'):
        bc7.Codes(bytes(16),'cpu')
    with pytest.raises(ValueError,match='byte count'):
        bc7.decode(bytes(16),5)


@pytest.mark.parametrize('side',[1,2,4,16,256])
def test_ispc_profiles(side):
    x = np.random.default_rng(4).integers(0,256,(side,side,4),np.uint8)
    base = bc7.encode(x,'fast')
    assert base==ref.encode(x,'bc7_reencoded')
    blob = bc7.encode(x,'rotate')
    assert bc7.decode(blob,side).shape==x.shape
    if side>=16:
        assert blob!=base and np.any(bc7.signatures(blob)[1]>0)
    assert bc7.Codes(blob,'cpu').pack()==blob


def test_uv_and_wrapped_owners():
    uv = torch.cat([stratified(32,33),torch.tensor([[0.,0.],[1.,1.],[.5,.5]])])
    for side in (1,2,4,8,32,256):
        n = (side+3)//4
        actual = torch.stack([v for _,v in owners(uv,side)]).T.tolist()
        for point,covered in zip((uv*side-.5).floor().long().tolist(),actual,strict=True):
            x,y = point
            touched = {((y+j)%side//4)*n+(x+i)%side//4 for i in range(2) for j in range(2)}
            assert touched==set(covered)-{-1}


@pytest.mark.parametrize('arch',ARCH)
def test_continuous_selection_matches_brute_force(arch):
    opts = protocol(True)
    mat = ref._material(SimpleNamespace(smoke=True),'synthetic_mat')
    _,_,_,_,data = prepare(mat,opts,None)
    model,_,head,_ = restore(None,None,mat,arch)
    u8 = ref.pyramids(model)
    dims = sizes(arch,32)
    base = {k:bc7.encode(u8[k[0]][k[1]],'fast') for k in dims}
    # Change just one block in a single candidate. Score it by full replay.
    k = (0,2)
    alt = {**base,k:bc7.encode(255-u8[0][2],'rotate')[:16]+base[k][16:]}
    choices = dict.fromkeys(CANDIDATES,base)
    choices['slow'] = alt
    result,_,stats = pick('pick_cont',arch,mat,head,choices,dims,data,{})
    def score(p):
        return loss(arch,unpack(p,dims,'cpu'),head,mat,data,True).mean().item()
    assert stats['after']==pytest.approx(min(score(base),score(alt)),abs=1e-8)
    assert result in (base,alt)
    assert all(result[j]==base[j] for j in dims if j!=k)


def test_archive_and_cache_scope(tmp_path):
    archive = References()
    assert archive.session.startswith('1f7197e3f98fe97e')
    with pytest.raises(FileNotFoundError,match='12/12'):
        archive.locate(tmp_path)
    session = tmp_path/archive.session[:16]
    for name in archive.materials:
        for arch,kind in ARCH.items():
            folder = session/name/arch/kind/'joint'
            folder.mkdir(parents=True)
            for f in ('adapt.pt','refit.pt'):
                (folder/f).touch()
    assert archive.locate(session)==archive.locate(tmp_path)==session


def test_replay_distinct_adapt_and_refit_heads(tmp_path):
    mat = ref._material(SimpleNamespace(smoke=True),'synthetic_mat')
    name,arch,kind = mat.name,'G2','rank2'
    base,pre,post,_ = restore(None,None,mat,arch)
    root = tmp_path/name/arch/kind/'joint'
    root.mkdir(parents=True)
    u8 = ref.pyramids(base)[0]
    dims = sizes(arch,32)
    payload = {(0,j):bc7.encode(u,'fast') for j,u in enumerate(u8)}
    blocks = [ref.level_record('0',j,len(x),'bc7',payload[0,j]) for j,x in enumerate(u8)]
    spec = dict(session='test',material=name,arch=arch,tensor='tensor',head=kind,base_id='id',
                bc7='base',fit='fit',stage='joint',initial_head='initial')
    ph = old.grid_id(blocks)
    row = dict(initial_head='initial',payload_hash=ph,pre_grid=old.grid_id(float_levels(base,arch)),
               decoder_hash=ref.tensor_hash(post.packed()))
    meta = dict(tensor_sha256='tensor',fit_sha256='fit',payloads={ph:blocks},
                backbones={arch:dict(float_id='id',frozen_payload='base')})
    archive = SimpleNamespace(session='test',materials={name:meta},models={(name,arch,kind):row})
    ref._save(root/'adapt.pt',dict(spec=spec,complete=True,weights=Trainable(base,arch,pre,False).state_dict()))
    decoded = unpack(payload,dims,'cpu')
    base.load_grids_np([x.numpy() for x in decoded.values()])
    state = dict(spec=dict(spec,payload=ph,before=ref.tensor_hash(pre.packed())),complete=True,
                 weights=Trainable(base,arch,post,False).state_dict())
    ref._save(root/'refit.pt',state)
    _,a,b,expected = restore(archive,tmp_path,mat,arch)
    assert torch.equal(pre.packed(),a.packed()) and torch.equal(post.packed(),b.packed())
    assert not torch.equal(a.packed(),b.packed())
    validate_fast(archive,mat,arch,payload,dims,expected)
    state['spec']['before'] = 'bad'
    ref._save(root/'refit.pt',state)
    with pytest.raises(ValueError,match='Wrong checkpoint'):
        restore(archive,tmp_path,mat,arch)


@pytest.mark.skipif(os.getenv('NTC_EXP018_GL_TEST')!='1',reason='GL also covered by standalone smoke')
def test_smoke_and_corruption(tmp_path,monkeypatch):
    import collect018 as worker
    monkeypatch.setattr(worker,'WORK',tmp_path)
    assert worker.run(SimpleNamespace(smoke=True,pbr_root=None))==0
    folder = next((tmp_path/'smoke').glob('*/validated'))
    assert verify(folder,True)==counts(True)
    with pytest.raises(ValueError,match='smoke flag'):
        verify(folder,False)
    clean = ref.json_read(folder/'manifest.json')
    for table,key,bad in [('models','decoder_hash','0'*64),('quality','gl_mae',.5),('pairs','mean_mse',1.),
                          ('levels','header_changed',1),('optimization','steps',999),('quality',None,None)]:
        path = folder/(table+'.csv')
        original = path.read_bytes()
        with path.open(encoding='utf8',newline='') as f:
            rows = list(csv.DictReader(f))
        if key:
            next(r for r in rows if r.get('stage',r.get('operation'))=='qat_mid')[key] = bad
        else:
            rows.pop()
        with path.open('w',encoding='utf8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        altered = ref.json_read(folder/'manifest.json')
        altered['sha256'][path.name] = ref.checksum(path)
        ref._save(folder/'manifest.json',altered)
        with pytest.raises(ValueError):
            verify(folder,True)
        path.write_bytes(original)
        ref._save(folder/'manifest.json',clean)
    assert verify(folder,True)==counts(True)
