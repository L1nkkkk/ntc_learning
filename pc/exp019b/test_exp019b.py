"""CPU-only checks by default. The standalone smoke action also exercises native GL."""
from collections import Counter, defaultdict
import csv
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_exp019b as runner
import gpu019a
from gpu019b import shader_source
from inputs019a import old, ref
from models016 import Head
from plan019a import Case, SCENES, SOURCES, variants
from plan019b import (EDGE_LODS, FOLDED, GROUP, LABELS, LEVEL, NEW, TWICE, cases,
                      expected_timings, jobs, protocol)
from records019b import DEST, References, WORK, expected_counts, verify


@torch.no_grad()
def make_cases(c):
    rng = torch.Generator().manual_seed(4119)
    pool = {}
    for label, (_, kind) in SOURCES.items():
        head = Head(kind,c)
        for p in head.parameters():
            p.uniform_(-.2,.2,generator=rng)
        pool[label] = Case(label,head.deployed(),object(),[object()])
    return cases(variants(pool))


def test_sizes_and_isolation():
    assert expected_counts(protocol(False)) == dict(models=24,quality=984,bounds=180,dispatch=240,timings=11520)
    assert expected_counts(protocol(True)) == dict(models=8,quality=328,bounds=60,dispatch=80,timings=160)
    assert DEST == runner.HERE/'data' and WORK == runner.JOB.parent
    runner.configure()
    assert runner.jobs.EXPERIMENT == 'exp019b' and runner.jobs.JOBS == runner.JOB
    assert runner.jobs.ROOT == runner.HERE


def test_offgrid():
    assert len(set(EDGE_LODS)) == len(EDGE_LODS) == 15
    assert all(0 < l < 5 and l*8 != round(l*8) for l in EDGE_LODS)
    assert all(i+d/1024 in EDGE_LODS for i in range(1,5) for d in (-1,1))
    assert set(int(l) for l in EDGE_LODS if l%1==5/16)==set(range(5))


@pytest.mark.parametrize('name',ref.MATERIALS)
def test_paired_schedule(name):
    opts = protocol(False)
    design = list(jobs(name,opts))
    assert len(design)==30 and design==list(jobs(name,opts))
    for block in range(3):
        part = design[block*10:block*10+10]
        assert [pos for _,pos,_ in part]==list(range(10))
        assert {s for _,_,s in part}==set(SCENES)
        for suffix in ('01','50'):
            pair = {s:pos for _,pos,s in part}
            sign = pair['mixed_'+suffix] - pair['tiled_'+suffix]
            assert abs(sign)==1
            if block:
                prev = {s:pos for _,pos,s in design[(block-1)*10:block*10]}
                assert prev['mixed_'+suffix]-prev['tiled_'+suffix] == -sign
    batches = defaultdict(lambda:defaultdict(list))
    for suite,pos,scene,i,slot,v in expected_timings(name,opts):
        row = batches[suite,pos,scene][i]
        assert len(row)==slot
        row.append(v)
    assert len(batches)==30
    for batch in batches.values():
        rows = list(batch.values())
        assert len(rows)==16 and all(set(r)==set(LABELS) for r in rows)
        assert all(Counter(col)=={v:2 for v in LABELS} for col in zip(*rows))
        pairs = Counter(p for row in rows for p in zip(row,row[1:]))
        assert len(pairs)==56 and set(pairs.values())=={2}


@pytest.mark.parametrize('c',[9,10])
def test_same_weights_and_exact_controls(c):
    pool = make_cases(c)
    h = pool['rank2']
    assert tuple(pool)==LABELS and len(set(LABELS))==8
    assert len(h.block())=={9:1488,10:1632}[c]
    assert len(pool[FOLDED].block())=={9:1952,10:2160}[c]
    for label in NEW:
        v = pool[label]
        assert h.head is v.head and h.textures is v.textures and h.model is v.model
        assert v.block()==h.block()
    src = gpu019a.SHADER.read_text(encoding='utf8')
    for mode in ('full','check'):
        for k in (*SOURCES,FOLDED):
            assert shader_source(src,pool[k],mode)==gpu019a.shader_source(src,pool[k],mode)
        for k in NEW:
            text = shader_source(src,pool[k],mode)
            assert '#define PARAM_SLOT 3\n' in text and '#define R 2' in text
            assert ('switch (level / 2)' in text) == (k!=LEVEL)
            assert text.count('rankAt(a,b,') == (6 if k==LEVEL else 3)
            for j in range(6 if k==LEVEL else 3):
                idx = j if k==LEVEL else 2*j
                assert f'rankAt(a,b,{idx},s,v)' in text
            assert ('if (same) { s += t; next = false; }' in text) == (k!=TWICE)
            assert 'if (!same) fetchPair(uv,lo+1,a,b)' in text
    with pytest.raises(ValueError,match='source changed'):
        shader_source(src.replace('void decode(', 'void altered('),pool[GROUP],'full')


@pytest.mark.parametrize('c',[9,10])
@torch.no_grad()
def test_rank2_group_coordinates(c):
    h = make_cases(c)[GROUP].head
    z = torch.rand((3,37,8),generator=torch.Generator().manual_seed(19012))-.5

    def group(g,s):
        return z[g]@h.W[g].T + h.b[g] + s*((z[g]@h.A[g].T)@h.B[g].T + h.c[g])

    for lod in list(ref.LODS)+EDGE_LODS:
        i = int(lod)
        j = min(i+1,5)
        frac,g = lod-i,i//2
        expected = torch.lerp(h(z[g],i), h(z[j//2],j), frac)
        if i%2==0:
            out = group(g,frac-.5)
        elif frac:
            out = torch.lerp(group(g,.5),group(g+1,-.5),frac)
        else:
            out = group(g,.5)
        torch.testing.assert_close(out,expected,rtol=1e-5,atol=2e-6)


def test_prior_ubo_fingerprints(tmp_path):
    a = References()
    assert a.session.startswith('1f7197e3f98fe97e')
    for material in ref.MATERIALS:
        for label in NEW:
            a.check_ubo(material,label,a.models_a[material,'rank2']['ubo_hash'])
            with pytest.raises(ValueError,match='UBO'):
                a.check_ubo(material,label,a.models_a[material,FOLDED]['ubo_hash'])
    with pytest.raises(FileNotFoundError,match='24/24'):
        a.locate(tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.getenv('NTC_EXP019B_GL_TEST')!='1',reason='Separate smoke command uses GL')
def test_smoke_and_corruption(tmp_path,monkeypatch):
    import collect019b as worker
    monkeypatch.setattr(worker,'WORK',tmp_path)
    assert worker.run(SimpleNamespace(smoke=True,pbr_root=None))==0
    folder = next((tmp_path/'smoke').glob('*/validated'))
    assert verify(folder,True)==expected_counts(protocol(True))
    with pytest.raises(ValueError,match='smoke flag'):
        verify(folder,False)
    clean = ref.json_read(folder/'manifest.json')
    for table,key,bad in [('models','ubo_hash','0'*64),('quality','gl_max',.5),('bounds','max_error',.5),
                          ('dispatch','max_live_error',.1),('timings','scene_position',999),
                          ('timings','order',999),('timings','gpu_ns',0),('bounds',None,None)]:
        path = folder/(table+'.csv')
        original = path.read_bytes()
        with path.open(encoding='utf8',newline='') as f:
            rows = list(csv.DictReader(f))
        if key:
            next(row for row in rows if row['variant']==GROUP)[key] = bad
        else:
            rows.pop()
        with path.open('w',encoding='utf8',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        altered = ref.json_read(folder/'manifest.json')
        altered['sha256'][path.name] = ref.checksum(path)
        ref._save(folder/'manifest.json',altered)
        with pytest.raises(ValueError):
            verify(folder,True)
        path.write_bytes(original)
        ref._save(folder/'manifest.json',clean)
    assert verify(folder,True)==clean['rows']
