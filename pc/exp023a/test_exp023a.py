"""CPU regression tests. No TPS install, GPU, or training cache required."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan23 as p
import projection23 as q
from models21 import fixture, load_tps, project
from models016 import features
from ntc_lab.exp008_infra import sample_bilinear_repeat_fast
from plan018 import sizes
from verify23 import check_models, verify


def example(arch):
    _, h, _ = fixture(arch, 64, 'cpu')
    _, levels = load_tps(SimpleNamespace(smoke=True), 'set_asphalt', 64)
    return h, levels, q.local(arch, h, levels)


def test_design_and_old_baselines():
    assert len(list(p.cases(False))) == len(set(p.cases(False))) == 120
    assert len(list(p.cases(True))) == 20
    assert p.protocol(False)['tracks']==['pull','pan','ground','glint']
    parents = p.sources(p.ARCHIVE)
    for name, n, a, arm in p.cases(False):
        m = parents['b3',name,n,a]
        assert m['stats']['parent']==parents['b2',name,256,a]['id']
    with pytest.raises(ValueError, match='Missing model'):
        check_models({'smoke':False}, [], {})


def test_up_matches_wrapped_bilinear_including_seams():
    x = torch.randn((7,7,4), generator=torch.Generator().manual_seed(234))
    xy = (torch.arange(14)+.5)/14
    uv = torch.stack(torch.meshgrid(xy,xy,indexing='xy'),-1).reshape(-1,2)
    expected = sample_bilinear_repeat_fast(x, uv).reshape(14,14,4)
    torch.testing.assert_close(q.unblock(q.up(x).flatten(-2)), expected, atol=2e-6, rtol=0)


@pytest.mark.parametrize('a',p.ARCHS)
def test_local_reproduces_archived_algorithm(a):
    h, levels, raw = example(a)
    assert set(raw)=={k for k in sizes(a,64) if sum(k)<=5}
    center, scale = q.calibration(a,raw)
    payload, records = q.encode_grids(a,64,raw,(center*0,scale*0+1))
    assert project(a,h,levels)==payload
    assert sum(x['outside'] for x in records)>0


@pytest.mark.parametrize('a',p.ARCHS)
def test_full_float_reparameterization_at_all_endpoints(a):
    h, _, raw = example(a)
    mapping = q.calibration(a,raw)
    ref = q.fold(h,*mapping)
    assert h.packed().numel()==ref.packed().numel()
    def chains(convert):
        def array(k):
            o, s = q.transform(a,k,mapping)
            return (raw[k]-o)/s if convert else raw[k]
        return [[array((i,j)) for j in range(6-i)] for i in range(1 if a=='G2' else 2)]
    uv = torch.tensor([[0.,0.],[1.,1.],[-.012,1.01],[.56,.34],[.5,.5]])
    for j in range(6):
        x = h(features(a,chains(False),uv,j),j)
        other = ref(features(a,chains(True),uv,j),j)
        torch.testing.assert_close(x,other,rtol=0,atol=1e-6)
    with pytest.raises(ValueError):
        q.fold(h,mapping[0],-mapping[1])


@pytest.mark.parametrize('a',p.ARCHS)
@pytest.mark.parametrize('coupled',[False,True])
def test_streamed_accelerated_fit_is_feasible_and_matches_whole_grid(a,coupled):
    h, levels, raw = example(a)
    off, s = q.calibration(a,raw)
    mapping = (off*0,s*0+1)
    result = q.solve(a,h,levels,raw,mapping,coupled,steps=7,band=9)
    full = q.solve(a,h,levels,raw,mapping,coupled,steps=7,band=128)
    for k,v in result.items():
        torch.testing.assert_close(v,full[k],atol=1e-6,rtol=0)
        assert v.abs().max()<=q.LIMIT
    def score(d):
        value = 0
        for j, keys in q.spec(a):
            single = a=='B0' and j>=2
            if single:
                z = torch.cat([d[k] for k in keys],-1)
                y = [levels[j]]
            else:
                z = torch.cat([q.blocks(d[keys[0]]),*[d[k] for k in keys[1:]]],-1)
                y = [q.blocks(levels[j]).unflatten(-1,(4,9)),levels[j+1]]
            value += q.energy(z,y,q.matrices(h,j,single),coupled)
        return value
    assert score(result)<score({k:x.clamp(-q.LIMIT,q.LIMIT) for k,x in raw.items()})


@pytest.mark.parametrize('a',p.ARCHS)
def test_coupled_readout_matches_uv_reference(a):
    h, _, raw = example(a)
    chains = [[raw[i,j] for j in range(6-i)] for i in range(1 if a=='G2' else 2)]
    for j, keys in q.spec(a):
        if a=='B0' and j>=2:
            continue
        z = torch.cat([q.blocks(raw[keys[0]]),*[raw[k] for k in keys[1:]]],-1)
        fine, coarse = q.predict(z, True, False)
        for k, field in enumerate((q.unblock(fine.flatten(-2)),coarse)):
            xy = (torch.arange(len(field))+.5)/len(field)
            uv = torch.stack(torch.meshgrid(xy,xy,indexing='xy'),-1).reshape(-1,2)
            want = features(a,chains,uv,j+k)
            torch.testing.assert_close(field.reshape(-1,8),want,atol=1e-6,rtol=0)


def test_bad_or_extra_files_rejected(tmp_path):
    p.save(tmp_path/'manifest.json',{})
    with pytest.raises(ValueError,match='exactly three'):
        verify(tmp_path)
    for key in p.FILES:
        p.save(tmp_path/(key+'.json'), [])
    p.save(tmp_path/'surprise.json',{})
    with pytest.raises(ValueError,match='exactly three'):
        verify(tmp_path)


def test_archived_source_and_shader_identity():
    assert p.anchor(p.ARCHIVE,False)==p.PREVIOUS
    assert p.SHADERS=={'B0':'V0','G2':'V2'}
    assert 'switch (g)' in p.base.scene_source('V2',1)


def test_real_reference_pairing_rejects_swapped_frame_or_changed_binding():
    # Exercise the formal checks with 022A controls in every slot, in memory only.
    # No fitted result is implied and this test never writes a data file.
    from copy import deepcopy
    from verify23 import check_quality
    meta = p.read(p.base.DEST/'manifest.json')['run']
    meta['protocol'] = p.protocol(False)
    models = {}
    for name, r in meta['materials'].items():
        r['original_fp'] = {a:r['uniform'][v] for a,v in p.SHADERS.items()}
        for a in p.ARCHS:
            for arm in p.NATIVE:
                models[name,a,arm] = {'stats':{'packed_sha':r['original_fp'][a]}}
    previous = {c['track']:c['arms'] for c in p.read(p.base.DEST/'quality.json') if c['af']==1}
    clips = []
    for k, old in previous.items():
        rows = {x:deepcopy(old[x]) for x in ('mask','reference')}
        for arch in p.ARCHS:
            for arm in p.REPLAY:
                rows[p.label(arch,arm)] = deepcopy(old[p.SHADERS[arch]])
        clips.append({'track':k,'arms':rows})
    anchors = p.read(p.ARCHIVE/'b1/raw.json')['discovery']['anchors']
    check_quality(meta,models,clips,anchors,previous)
    row = clips[0]['arms']['G2_FR']
    row['frames'][0], row['frames'][1] = row['frames'][1], row['frames'][0]
    with pytest.raises(ValueError,match='Unpaired image'):
        check_quality(meta,models,clips,anchors,previous)
    row['frames'][0], row['frames'][1] = row['frames'][1], row['frames'][0]
    row['info']['materials']['column']['packed_sha'] = '0'*64
    with pytest.raises(ValueError,match='Bad weight'):
        check_quality(meta,models,clips,anchors,previous)


def test_calibrated_solver_at_formal_iteration_count():
    a = 'G2'
    h, levels, raw = example(a)
    mapping = q.calibration(a,raw)
    whole = q.solve(a,h,levels,raw,mapping,True,steps=24,band=128)
    split = q.solve(a,h,levels,raw,mapping,True,steps=24,band=13)
    for k in raw:
        torch.testing.assert_close(whole[k],split[k],atol=2e-6,rtol=0)
    _, ranges = q.encode_grids(a,64,split,mapping)
    assert all(r['outside']==0 for r in ranges)
