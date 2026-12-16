"""Free-size BC7 chains. Keep the source image and all six logical LODs fixed."""
from types import SimpleNamespace
import math
import time

import numpy as np
import torch
from torch import nn

from bc7_018 import Codes, PROFILES, encode
from inputs018 import check, ref
from models016 import Head, Trainable
from ntc_lab.models.fntc import DEFAULT_QUANT_SPEC, feature_to_uint8_np
from ntc_lab.exp011b_inputs import progress
from optimize018 import loss, unpack, train
from plan018 import ARCH, CANDIDATES, active, sizes


def initial(arch, side, channels, seed):
    """Same head and feature initialization law for every grid resolution."""
    rng = torch.Generator().manual_seed(seed)
    h = Head(ARCH[arch],channels)
    with torch.no_grad():
        h.W.copy_(torch.randn(1,channels,8,generator=rng).expand_as(h.W)*.15)
        h.b.fill_(.5)
        h.b[...,5] = .93
        if h.rank:
            # Neither factor may start at zero if both are to learn.
            h.A.normal_(0,.08,generator=rng)
            h.B.normal_(0,.08,generator=rng)
    chains = [nn.ParameterList() for _ in range(2 if arch=='B0' else 1)]
    for (chain,j),n in sizes(arch,side).items():
        chains[chain].append(nn.Parameter(.015*torch.randn(n,n,4,generator=rng)))
    base = SimpleNamespace(quant_spec=DEFAULT_QUANT_SPEC)
    if arch=='B0':
        base.pyr0,base.pyr1 = chains
    else:
        base.grids = chains[0]
    return Trainable(base,arch,h,True)


def color_ids(n, device):
    # A cycle of odd length >1 needs a third color at the wrap seam.
    x = torch.arange(n,device=device)
    stride = 1 if n==1 else 2+n%2
    label = x%2
    if stride==3:
        label[-1] = 2
    return (label[None,:]+stride*label[:,None]).flatten(),stride**2


def owners(uv,side):
    n = (side+3)//4
    colors,count = color_ids(n,uv.device)
    pos = torch.floor(uv*side-.5).long()
    taps = (pos[:,None,:]+pos.new_tensor([[0,0],[0,1],[1,0],[1,1]]))%side//4
    ids = taps[...,0]+n*taps[...,1]
    for i in range(count):
        touch = colors[ids]==i
        block = torch.where(touch,ids,-1).amax(1)
        check(((~touch)|(block[:,None]==ids)).all(),'Dependent BC7 blocks in a color')
        yield colors==i,block


def crop(m,side):
    return (m()[:side,:side]-127.5)/256


def qat(arch,mat,h,base,dims,data,opts):
    uv,target = data
    grids = unpack(base,dims,uv.device)
    codes = {k:Codes(base[k],uv.device) for k in base if active(k)}
    for k,m in codes.items():
        check(m.pack()==base[k] and torch.equal(crop(m,dims[k]),grids[k]),'Padded BC7 mismatch')
    adam = torch.optim.Adam([m.codes for m in codes.values()],lr=opts['lr_codes'],eps=opts['qat_eps'])
    rng = torch.Generator(device=uv.device).manual_seed(opts['batch_seed'])
    steps = opts['steps']
    for i in range(steps):
        adam.zero_grad(set_to_none=True)
        adam.param_groups[0]['lr'] = opts['lr_codes']*(.55+.45*math.cos(math.pi*i/(steps-1)))
        grids.update({k:crop(m,dims[k]) for k,m in codes.items()})
        idx = torch.randint(len(uv),(opts['batch'],),generator=rng,device=uv.device)
        err = loss(arch,grids,h,mat,(uv[idx],target[:,idx])).mean()
        err.backward()
        adam.step()
        for m in codes.values():
            m.project()
        if (i+1)%32==0 or i+1==steps:
            progress(f'{mat.name}/{arch} BC7 QAT {i+1}/{steps} batch {err.item():.6g}')
    return {**base,**{k:m.pack() for k,m in codes.items()}}


@torch.no_grad()
def select(arch,mat,h,bank,dims,data):
    """Five candidates per 4x4 block. The UV loss is separable within each color."""
    uv = data[0]
    chosen = bank['fast'].copy()
    grids = unpack(chosen,dims,uv.device)
    score = lambda: loss(arch,grids,h,mat,data)
    before = score().mean().item()
    for k,n in dims.items():
        if not active(k):
            continue
        blocks = (n+3)//4
        payloads = [bank[p][k] for p in CANDIDATES]
        pixels = [unpack({k:b},dims,uv.device)[k] for b in payloads]
        winner = torch.zeros(blocks**2,device=uv.device,dtype=torch.long)
        def expand(values):
            return values.reshape(blocks,blocks).repeat_interleave(4,0).repeat_interleave(4,1)[:n,:n,None]
        for mask,owner in owners(uv,n):
            costs = []
            prev,area = grids[k],expand(mask)
            for candidate in pixels:
                grids[k] = torch.where(area,candidate,prev)
                tmp = torch.zeros(blocks**2+1,dtype=torch.float64,device=uv.device)
                tmp.scatter_add_(0,owner+1,score().double())
                costs.append(tmp[1:])
            best = torch.stack(costs).argmin(0)
            winner[mask] = best[mask]
            assigned = expand(winner)
            grids[k] = prev
            for j,candidate in enumerate(pixels):
                grids[k] = torch.where(area & (assigned==j),candidate,grids[k])
        raw = np.stack([np.frombuffer(b,'u1').reshape(-1,16) for b in payloads])
        chosen[k] = raw[winner.cpu().numpy(),np.arange(blocks**2)].tobytes()
        check(torch.equal(grids[k],unpack({k:chosen[k]},dims,uv.device)[k]),'Selected blocks changed')
    after = score().mean().item()
    check(after<=before+1e-8,'Selection increased objective')
    return chosen,before,after


def fit(mat,arm,o,train_data,selection,folder,key):
    arch,side = o['arms'][arm]
    dims = sizes(arch,side)
    opts = o['codec']
    device = train_data[0].device
    model = initial(arch,side,mat.num_channels,o['init_seed']).to(device)
    trace = ref.train_stage(model,mat,folder,'float',dict(batch=key,arm=arm,material=mat.name),o['training'])
    start = time.monotonic()
    h = model.head.deployed()
    arrays = {k:feature_to_uint8_np(p.detach().cpu().numpy()) for k,p in zip(dims,model.grids,strict=True)}
    bank = {p:{k:encode(x,p) for k,x in arrays.items()} for p in PROFILES}
    bank['qat_all'] = qat(arch,mat,h,bank['fast'],dims,train_data,opts)
    progress(f'{mat.name}/{arm} selecting continuous BC7 blocks')
    chosen,pre,post = select(arch,mat,h,bank,dims,selection)
    payload,h,info = train('fit_pick',arch,mat,h,chosen,dims,train_data,opts)
    return payload,h,dict(train_s=trace['train_s'],codec_s=time.monotonic()-start,
            final_loss=trace['final_loss'],select_before=pre,select_after=post,
            refit_before=info['before'],refit_after=info['after'])
