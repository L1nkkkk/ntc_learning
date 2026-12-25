"""Existing exports only. Accept complete, hash-pinned pairs for the four Sponza slots."""
from pathlib import Path
import subprocess
import os
import numpy as np
import texture2ddecoder
import torch
from plan26 import ROOT, TARGETS, old, key
from common21 import read, save, sha, atomic, require
import encode25
import models21 as m
import rank_edges as edges
import chain27
from shader27 import B, X

HERE = Path(__file__).resolve().parent
PINS = read(HERE/'pins.json')
ROOTS = ('lfntc2/runs/lf2_003', 'lfntc2/runs/lf2_004', 'pc/runs/exp026/models')


def roots(extra):
    parents = [ROOT]
    p = subprocess.run(['git','-C',str(ROOT),'worktree','list','--porcelain','-z'],
                       capture_output=True, check=False)
    for x in p.stdout.split(b'\0'):
        if x.startswith(b'worktree '):
            parents.append(Path(os.fsdecode(x[9:])))
    found = [base/s for base in [*parents,*extra] for s in ROOTS]
    for d in extra:
        if not any((d/s).is_dir() for s in ROOTS):
            found.append(d)
    return list(dict.fromkeys(f.resolve() for f in found if f.is_dir()))


def identify(path, arm):
    bits = (path/'weights.fp16').read_bytes()
    layers = [(path/f'chain{j}.bc7').read_bytes() for j in range(1+(arm == B))]
    require(len(bits) == (162 if arm == B else 820), 'weight size '+str(path))
    return sha(b''.join(layers)+bits)


def discover(extra, cohort):
    paths = roots(extra)
    matches = {k:{} for k in PINS['cohorts']}
    for folder in paths:
        for fn in folder.rglob('model.json'):
            path, name = fn.parent, fn.parent.name
            if name not in (B,X) or path.parent.name not in TARGETS or path.parents[1].name != '0':
                continue
            k = key(0, path.parent.name, name)
            try:
                rec = read(fn)
                for group, ids in PINS['cohorts'].items():
                    if rec.get('id') == ids[k] and identify(path, name) == ids[k]:
                        matches[group][k] = path
            except (OSError, ValueError) as exc:
                print('Invalid cache:', fn, exc, flush=True)
    groups = ['lf2','exp026'] if cohort == 'auto' else [cohort]
    for g in groups:
        if matches[g].keys() == PINS['cohorts'][g].keys():
            return g, matches[g]
    missing = {g:sorted(set(PINS['cohorts'][g])-matches[g].keys()) for g in groups}
    raise ValueError(f'Missing complete models {missing}. Searched {paths}. Add --models <cache-root> (repeatable).')


def stage(s, bank, sources):
    models = {}
    for name in TARGETS:
        for arm in (B, X):
            k = key(0, name, arm)
            dst = s.models/k
            if s.smoke:
                # Synthetic weights plus actual BC7 levels, deliberately not trained.
                rng = np.random.default_rng(27000+len(models))
                v = rng.uniform(-.16,.16,81 if arm==B else 410)
                g = 1 if arm==B else 4
                b = v[72*g:81*g].reshape(g,9)
                b += .5
                b[:,5] = .96
                atomic(dst/'weights.fp16', v.astype('<f2').tobytes())
                for i in range(1+(arm==B)):
                    src = Path(bank[name]['bc7'][i]['file']).read_bytes()
                    atomic(dst/f'chain{i}.bc7', src[16*((s.p['side']+3)//4)**2 if i else 0:])
            else:
                for f in ['chain0.bc7','weights.fp16']+(['chain1.bc7'] if arm==B else []):
                    atomic(dst/f, (sources[k]/f).read_bytes())
            ident = identify(dst,arm)
            if not s.smoke:
                require(ident == PINS['cohorts'][s.meta['cohort']][k], 'model changed '+k)
            meta = dict(key=k, arch='B0' if arm==B else 'G2', id=ident, grid=s.p['side'],
                        tail=sum(i['size'] for i in bank[name]['tail']))
            models[k] = meta
            if arm == X:
                blob = (dst/'chain0.bc7').read_bytes()
                pos, parts = 0, []
                for j in range(s.p['side'].bit_length()):
                    count = 16*(((s.p['side']>>j)+3)//4)**2
                    parts.append(sha(blob[pos:pos+count]))
                    pos += count
                require(pos == len(blob), 'incomplete chain')
                save(dst/'model.json', dict(meta,bc7=len(blob),layers=parts,
                     weights=sha((dst/'weights.fp16').read_bytes())))
    return models


def linear_sample(f, uv):
    p = uv.astype('f8')*len(f)-.5
    ij = np.floor(p).astype(int)
    t = p-ij
    return sum(f[(ij[:,1]+j)%len(f),(ij[:,0]+i)%len(f)] *
               (((1-t[:,0]) if i==0 else t[:,0])*((1-t[:,1]) if j==0 else t[:,1]))[:,None]
               for j in range(2) for i in range(2))


def sample_bc7(fn, side, uv, levels, features):
    data = Path(fn).read_bytes()
    out = []
    for j in range(levels):
        size = side >> j
        n = 16*((size+3)//4)**2
        raw = texture2ddecoder.decode_bc7(data[:n],size,size)
        data = data[n:]
        block = np.frombuffer(raw,'u1').reshape(size,size,4)[:,:,[2,1,0,3]].astype('f4')
        f = (block-127.5)/256 if features else block[:,:,:3]/255.
        out.append(linear_sample(f,uv))
    return np.array(out)


def references(s, name, bank, uv, h, layers, heads):
    side = s.p['side']
    b = s.models/key(0,name,B)
    w = np.fromfile(b/'weights.fp16','<f2').astype('f8')
    grids = [sample_bc7(b/f'chain{i}.bc7', side>>i, uv, 6-i, True) for i in range(2)]
    z = np.concatenate([grids[0],grids[1][[0,0,1,2,3,4]]],axis=-1)
    raw = {B:z@w[:72].reshape(9,8).T+w[72:],
           'bc7':np.concatenate([sample_bc7(r['file'],side,uv,6,False) for r in bank[name]['bc7']],axis=-1)}
    center = [linear_sample(f, uv) for f in layers]
    x = edges.inputs(center)
    raw[X] = edges.endpoint(x,h)
    for r in (2,3):
        raw[f'C{r}'] = edges.endpoint(x,heads[r])
    d = np.array([2/side,0])
    avg = [(linear_sample(f,uv-d)+linear_sample(f,uv+d))/2 for f in layers]
    raw['AF6'] = edges.endpoint(edges.inputs(avg),h)
    for j in range(1,5):
        for drop in (j-1,j+1):
            features = list(avg)
            features[drop] = center[drop]
            raw['drop'+str(drop)] = edges.endpoint(edges.inputs(features),h)
    mat, levels = encode25.source(name,side)
    phys = [m.ref.raw_to_physical_tensor(f,mat) for f in levels[:6]]
    truth = np.stack([m.ref.sample_gt_lod(phys,torch.from_numpy(uv),j/8,mat).numpy() for j in range(41)])
    return raw, truth


def expected(tag, step, raw):
    k = tag if tag in (B,'bc7','AF6') else tag[:2] if tag.startswith('C') else X
    if tag == 'AF5':
        j = min(4,step//8)
        k = 'AF6' if j==0 else 'drop'+str(j-1 if step/8-j>.5 else j+1)
    return edges.post(edges.interpolate(raw[k],step))


def screen(s, name):
    folder = s.models/key(0, name, X)
    _, h, layers = edges.read_model(folder)
    n, e = (512,128) if s.smoke else (16384,4096)
    result = edges.screen(h,layers,n,e)
    G = edges.moments(edges.inputs(edges.sample(layers,17003,n)))
    packed, heads = {}, {}
    result['chain'] = {}
    for r in (2,3):
        blob, heads[r], packed[r] = chain27.project(h,G,r)
        atomic(folder/f'chain-r{r}.fp16',blob)
        atomic(folder/f'chain-r{r}.ubo',packed[r].tobytes())
        result['chain'][str(r)] = dict(fp16=len(blob),head=sha(blob),ubo=sha(packed[r].tobytes()),
            bytes=len(packed[r].tobytes()),core_error=edges.uniform_core_error(
            edges.sample(layers,27008,128),heads[r].astype('f8')))
    return result, h, layers, heads, packed
