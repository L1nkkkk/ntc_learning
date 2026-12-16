"""Default tests need only the archived CSVs and CPU. Optional end-to-end test uses GL."""
from collections import Counter
import csv
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_exp019a as runner
from gpu019a import SHADER, shader_source
from inputs019a import Archive, old, ref, restore, float_levels
from models016 import Head, Trainable
from plan019a import (ALL, FIXED, INDEX, JOBS, MAIN, REPACK, SOURCES, Case,
                      orders, probes, protocol, variants)
from records019a import expected_counts, verify


def cases(c):
    gen = torch.Generator().manual_seed(12)
    result = {}
    for name,(_,kind) in SOURCES.items():
        h = Head(kind,c)
        with torch.no_grad():
            for p in h.parameters():
                p.uniform_(-.5,.5,generator=gen)
        result[name] = Case(name,h.deployed(),object(),[object()])
    return variants(result)


def test_design_and_scope():
    assert len(ALL)==len(set(ALL))==12 and len(JOBS)==11
    assert expected_counts(protocol(False))==dict(models=36,quality=1116,dispatch=264,timings=4224)
    for suite,scene,names in JOBS:
        assert len(set(names))==8 and 'rank2' in names and REPACK not in names
        assert not set(FIXED).intersection(names) or (suite,scene)==('index0','lod_0.0')


@pytest.mark.parametrize('names',[MAIN,INDEX])
def test_balance(names):
    rows = orders('mat','suite','scene',names,16)
    assert rows==orders('mat','suite','scene',names,16)
    for col in zip(*rows):
        assert Counter(col)==Counter({name:2 for name in names})
    adj = Counter((a,b) for row in rows for a,b in zip(row,row[1:]))
    assert len(adj)==56 and set(adj.values())=={2}


@pytest.mark.parametrize('suffix',['50','01'])
def test_matching_histograms(suffix):
    tiled,mixed = (probes(k+'_'+suffix,2560,8) for k in ('tiled','mixed'))
    np.testing.assert_array_equal(tiled[:,:2],mixed[:,:2])
    for p,modes in [(tiled,1),(mixed,2)]:
        lod = p[:,2]
        assert set(lod)==({0.,1.} if suffix=='01' else {.5,1.5})
        assert list(np.unique(lod,return_counts=True)[1])==[10240,10240]
        assert all(len(set(tile))==modes for tile in lod.reshape(-1,8))


@pytest.mark.parametrize('c',[9,10])
@torch.no_grad()
def test_fold_same_source_and_precision(c):
    pool = cases(c)
    h = pool['rank2']
    dense = pool['fold_scalar'].head
    assert dense.name=='direct6' and h.head.rank==2
    assert pool['G2_direct6'].textures is not h.textures
    for k in ALL:
        if k not in SOURCES:
            assert pool[k].textures is h.textures
    for k in ['fold_vec4','switch_vec4','switch_scalar','fixed_vec4','fixed_scalar']:
        assert pool[k].block()==pool['fold_scalar'].block()
    assert pool['fixed_rank2'].block()==h.block()
    assert pool[REPACK].block()!=pool['fold_scalar'].block()
    raw = np.frombuffer(pool['fold_scalar'].block(),dtype=np.float32)
    np.testing.assert_array_equal(raw[:dense.W.numel()],dense.W.numpy().ravel())
    z = torch.randn((3,128,8),generator=torch.Generator().manual_seed(19))
    for i in range(41):
        lo,t = divmod(i,8)
        hi = min(lo+1,5)
        def sample(head):
            return torch.lerp(head(z[lo//2],lo),head(z[hi//2],hi),t/8)
        torch.testing.assert_close(sample(h.head),sample(dense),atol=2.e-6,rtol=1.e-5)


def test_shader_specializations():
    pool = cases(10)
    src = SHADER.read_text(encoding='utf-8')
    for name, case in pool.items():
        text = shader_source(src,case,'check')
        assert 'std140' in text and '#define CHECK' in text and 'uniform float P[' not in text
        assert ('switch (level)' in text)==name.startswith('switch')
        assert ('packedParams[row*2]' in text)==name.endswith('vec4')
        assert ('int g = 0;' in text)==(name in FIXED)
        assert '#define CHECK' not in shader_source(src,case,'full')
    with pytest.raises(ValueError,match='shader source changed'):
        shader_source(src.replace('dot8(row*8','dot8(row * 8'),pool['fold_vec4'],'check')


def test_expected_formal_cache_and_missing_files(tmp_path):
    a = Archive()
    assert a.session.startswith('1f7197e3f98fe97e')
    with pytest.raises(FileNotFoundError,match='24/24'):
        a.locate(tmp_path)
    assert not list(tmp_path.iterdir())


def test_wrong_checkpoint_refused(tmp_path):
    name = 'sample'
    m = ref.make_model('G2',32,9)
    module = Trainable(m,'G2',Head('rank2',9),False)
    h = ref.tensor_hash(module.head.packed())
    meta = dict(tensor_sha256='tensor',channels=9,fit_sha256='uv',
                backbones={'G2':dict(float_id='origin',frozen_payload='input')})
    row = dict(initial_head=h,pre_grid=old.grid_id(float_levels(m,'G2')),decoder_hash=h,payload_hash='blocks')
    archive = SimpleNamespace(materials={name:meta},models={(name,'G2','rank2'):row},
                              session='matched',run={'protocol':dict(size=32)})
    root = tmp_path/name/'G2/rank2/joint'
    root.mkdir(parents=True)
    spec = dict(session='matched',material=name,arch='G2',tensor='tensor',head='rank2',base_id='origin',
                bc7='input',fit='uv',stage='joint',initial_head=h)
    saved = dict(complete=True,spec=spec,weights=module.state_dict())
    torch.save(saved,root/'adapt.pt')
    saved['spec'] = dict(spec,payload='blocks',before=h)
    torch.save(saved,root/'refit.pt')
    assert restore(archive,tmp_path,name,'rank2')[2]==ref.grid_hash(m,'G2')
    saved['weights']['head.A'][0,0,0] = .2
    torch.save(saved,root/'refit.pt')
    with pytest.raises(ValueError,match='Decoder mismatch'):
        restore(archive,tmp_path,name,'rank2')
    saved['complete'] = False
    torch.save(saved,root/'refit.pt')
    with pytest.raises(ValueError,match='Wrong EXP-016'):
        restore(archive,tmp_path,name,'rank2')


def test_job_isolation():
    runner.configure()
    assert runner.jobs.CURRENT == runner.ROOT/'pc/runs/exp019a/job/current.json'
    assert runner.jobs.EXPERIMENT=='exp019a'


@pytest.mark.skipif(os.getenv('NTC_EXP019A_GL_TEST')!='1',reason='Use the smoke command for OpenGL')
def test_gl_smoke_and_corruption(tmp_path,monkeypatch):
    import collect019a as worker
    monkeypatch.setattr(worker,'WORK',tmp_path)
    assert worker.run(SimpleNamespace(smoke=True,pbr_root=None))==0
    root = next((tmp_path/'smoke').glob('*/validated'))
    assert verify(root,True)==expected_counts(protocol(True))
    with pytest.raises(ValueError,match='smoke flag'):
        verify(root,False)
    for file,field,bad in [('models','ubo_hash','wrong'),('quality','raw_max','1.5'),
                           ('dispatch','max_live_error','9'),('timings','order','17')]:
        path = root/(file+'.csv')
        original = path.read_bytes()
        manifest = ref.json_read(root/'manifest.json')
        with path.open(encoding='utf8',newline='') as f:
            rows = list(csv.DictReader(f))
        rows[0][field] = bad
        with path.open('w',encoding='utf8',newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        amended = ref.json_read(root/'manifest.json')
        amended['sha256'][path.name] = ref.checksum(path)
        ref._save(root/'manifest.json',amended)
        with pytest.raises(ValueError):
            verify(root,True)
        path.write_bytes(original)
        ref._save(root/'manifest.json',manifest)
    assert verify(root,True)==manifest['rows']
