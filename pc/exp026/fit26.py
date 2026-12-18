"""Same TRAIN-001 joint optimizer and sampling stream, independent read layout and head pairs."""
from types import SimpleNamespace
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from plan26 import (ARMS, CODEC, MATERIALS, arch, atomic, base_arm, budget,
                    digest, key, pair, progress, read, require, save, sha, xr)
import encode25
import models21 as m
from models016 import Head, sample_bilinear_repeat_fast as sample
from plan018 import sizes
from codec26 import deploy


class CrossHead(nn.Module):
    """4 affine bases (0, 12, 34, 5), two signed rank-2 differences (12, 34)."""
    packed = Head.packed
    deployed = Head.deployed

    def __init__(self, old):
        super().__init__()
        self.W = nn.Parameter(old.W[:1].detach().repeat(4,1,1))
        self.b = nn.Parameter(old.b[:1].detach().repeat(4,1))
        self.A = nn.Parameter(old.A[:2].detach().clone())
        self.B = nn.Parameter(old.B[:2].detach().clone())
        self.c = nn.Parameter(old.c[:2].detach().clone())

    def forward(self,x,j):
        k = (j+1)//2
        y = F.linear(x,self.W[k],self.b[k])
        if j in (0,5):
            return y
        r = k-1
        return y + (.5 if j%2==0 else -.5)*F.linear(F.linear(x,self.A[r]),self.B[r],self.c[r])


class Single(nn.Module):
    def __init__(self,model,arm):
        super().__init__()
        self.arm,self.quant_spec,self.grids = arm,model.quant_spec,model.grids
        self.head = CrossHead(model.head) if xr(arm) else model.head

    def _effective_grids(self):
        return self.grids

    def decode_integer_lod_raw(self,uv,j,*,eff_grids):
        z = [sample(eff_grids[i],uv) for _,i in pair(self.arm,j)]
        return self.head(torch.cat(z,-1),j)


def trajectory(s,mat,arm,seed,ident):
    grid = s.p['grids'][arm]
    # Draw the original three A/B factors before changing the head so grids match byte for byte.
    opt = dict(s.p,grids={arch(arm):grid},training=dict(s.p['training'],seed=seed))
    state = SimpleNamespace(key=ident,device=s.device,p=opt)
    joint = s.Joint(state,{'mat':mat},arch(arm),'R')
    if arch(arm)=='B0':
        return joint
    import joint001

    class Exposure(joint001.Exposure):
        @torch.no_grad()
        def observe(self,uv,level):
            pos = uv
            for k in pair(arm,level):
                n = self.params[k].shape[0]
                p = pos*n-.5
                q = p.floor()
                x,y = q.long().unbind(-1)
                a,b = (p-q).unbind(-1)
                ix = torch.stack([((y+v)%n)*n+(x+u)%n for v in (0,1) for u in (0,1)]).flatten()
                w = torch.stack([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b]).flatten()
                self.layers[k][0].scatter_add_(0,ix,(w>0).float())
                self.layers[k][1].scatter_add_(0,ix,w)

    joint.audit = Exposure(joint.model,joint.dims)
    joint.model = Single(joint.model,arm)
    joint.opt.param_groups[1]['params'] = list(joint.model.head.parameters())
    joint.initial = joint001.tensor_hash(*joint.model.parameters())
    joint.tag = arm+'/R'
    return joint


def folder(s,k):
    return s.models/k


def restore(s,k):
    path = folder(s,k)
    row = read(path/'model.json')
    arm = k.split('/')[-1]
    spec = budget(s.p,arm)
    require(row['identity']==digest([s.train_key,k]) and row['key']==k and
            all(row[x]==v for x,v in spec.items()),'Stale model '+k)
    dim = sizes(spec['arch'],spec['grid'])
    files = m.model_files(path,spec['arch'],spec['grid'])
    parts = [m.open_bytes(c['file']) for c in files['chains']]
    blob = b''.join(parts)
    fp = m.open_bytes(files['weights'])
    require(len(blob)==spec['bc7'] and len(fp)==spec['fp16'] and sha(fp)==row['weights']
            and sha(blob+fp)==row['id'],'Damaged export '+k)
    blocks = m.partition(blob,dim)
    for i,part in enumerate(parts):
        require(part==b''.join(blocks[a] for a in dim if a[0]==i),'Chain partition '+k)
    if xr(arm):
        h = CrossHead(Head('rank2',9))
        v = torch.from_numpy(np.frombuffer(fp,'<f2').astype('f4'))
        nn.utils.vector_to_parameters(v,h.parameters())
        require(torch.isfinite(v).all() and h.packed().numpy().tobytes()==fp,'XR2 layout')
        h = h.eval().requires_grad_(False).to(s.device)
    else:
        h = m.unpack_head(fp,spec['arch'],9,s.device)
    return row,blocks,h


def fit(s,k,ctx):
    seed,name,arm = k.split('/')
    path = folder(s,k)
    if (path/'model.json').exists():
        return restore(s,k)[0]
    origin = key(seed,name,base_arm(arm))
    mat,_,uv,truth,pool,selection = ctx
    progress(f'{k} joint trajectory {origin}')
    joint = trajectory(s,mat,base_arm(arm),int(seed),digest([s.train_key,origin]))
    initial_grid = sha(b''.join(v.detach().cpu().numpy().tobytes() for v in joint.model.grids))
    joint.train_to(folder(s,origin)/'state',s.p['knots'][-1],lambda _:None)
    require(joint.step==s.p['knots'][-1] and len(joint.trace)==4,'Incomplete training')
    grids = {k2:x.detach() for k2,x in zip(joint.dims,joint.model.grids,strict=True)}
    h = joint.model.head
    stats = dict(step=joint.step,common=joint.common_hash,indices=joint.index_hash,
                 initial=joint.initial,initial_grid=initial_grid,train_s=joint.trace[-1]['seconds'],
                 loss=[x['loss'] for x in joint.trace],lr=joint.trace[-1]['lr'],origin=origin,
                 anchor=sha(b''.join(v.detach().cpu().numpy().tobytes() for v in joint.model.parameters())))
    dims = joint.dims
    del joint
    stamp = time.monotonic()
    progress(f'{k} compression, QAT, block selection, locked refit')
    payload,h,diagnostics = deploy(arm,mat,grids,h,dims,pool,selection,uv,truth,s.p)
    fp = h.packed().numpy().tobytes()
    blob = b''.join(payload[i] for i in dims)
    spec = budget(s.p,arm)
    require((len(blob),len(fp))==(spec['bc7'],spec['fp16']),'Deployment bytes')
    atomic(path/'weights.fp16',fp)
    for i in range(2 if arch(arm)=='B0' else 1):
        atomic(path/f'chain{i}.bc7',b''.join(payload[d] for d in dims if d[0]==i))
    levels = [m.ref.level_record(str(i),j,n,'bc7',payload[i,j]) for (i,j),n in dims.items()]
    stats.update(diagnostics,codec_and_probes_s=time.monotonic()-stamp)
    row = dict(key=k,identity=digest([s.train_key,k]),stats=stats,source=sha(mat.tensor.tobytes()),
               levels=levels,weights=sha(fp),id=sha(blob+fp),**spec)
    save(path/'model.json',row)
    return restore(s,k)[0]


def context(s,bank,name):
    mat,levels = encode25.source(name,s.p['side'])
    require(sha(mat.tensor.tobytes())==bank[name]['source'],'Different training source')
    return mat,levels,*m.samples(mat,levels,s.p['codec'],s.device)


def train_models(s,bank):
    rows = {}
    for name in MATERIALS:
        ctx = context(s,bank,name)
        for seed in s.p['seeds']:
            for arm in ARMS:
                k = key(seed,name,arm)
                progress(f'A/B/C {len(rows)+1}/{len(ARMS)*len(MATERIALS)*len(s.p["seeds"])} {k}')
                rows[k] = fit(s,k,ctx)
        del ctx
    return rows
