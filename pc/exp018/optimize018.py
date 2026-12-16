"""Matched offline BC7 optimization. There is no access to evaluation UVs in this module."""
from copy import deepcopy
import math

import numpy as np
import torch

from bc7_018 import Codes, decode
from inputs019a import check, ref
from models016 import features
from ntc_lab.exp011b_inputs import progress
from plan018 import CANDIDATES, active


def unpack(payload, dims, device):
    return {k:torch.from_numpy(ref.uint8_to_feature_np(decode(blob,dims[k]))).to(device)
            for k,blob in payload.items()}


def endpoints(arch, grids, head, uv):
    chains = [[grids[i,j] for j in range(6-i)] for i in range(2 if arch=='B0' else 1)]
    return torch.stack([head(features(arch,chains,uv,j),j) for j in range(6)])


def loss(arch, grids, head, mat, data, continuous=True):
    """Return a scalar per UV, so that a checkerboard sweep has separable costs."""
    uv,target = data
    raw = endpoints(arch,grids,head,uv)
    base = (ref.apply_decoder_postprocess(raw,mat)-target[::2]).square().mean(-1)
    score = base.mean(0)
    if continuous:
        mid = (ref.apply_decoder_postprocess(.5*(raw[1:]+raw[:-1]),mat)-target[1::2]).square()
        score = .5*(score+mid.mean((0,2)))
    return .2*base[0]+.8*score


def train(stage, arch, mat, head, payload, dims, data, opts):
    uv, target = data
    grids = unpack(payload,dims,uv.device)
    qat = stage.startswith('qat_')
    if qat:
        modules = {k:Codes(payload[k],uv.device) for k in payload if active(k,stage=='qat_mid')}
        for k,m in modules.items():
            check(m.pack()==payload[k], 'BC7 roundtrip changed input')
        params = [m.codes for m in modules.values()]
        rate = opts['lr_codes']
    else:
        head = deepcopy(head).requires_grad_(True)
        params, rate = list(head.parameters()),opts['lr_head']
    optimizer = torch.optim.Adam(params,lr=rate,eps=opts['qat_eps' if qat else 'refit_eps'])
    rng = torch.Generator(device=uv.device).manual_seed(opts['batch_seed'])
    steps = opts['steps']
    with torch.no_grad():
        start = loss(arch,grids,head,mat,data).mean().item()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr'] = rate*(.55+.45*math.cos(math.pi*step/(steps-1)))
        if qat:
            grids.update({k:(m()-127.5)/256 for k,m in modules.items()})
        ids = torch.randint(len(uv),(opts['batch'],),generator=rng,device=uv.device)
        value = loss(arch,grids,head,mat,(uv[ids],target[:,ids])).mean()
        value.backward()
        optimizer.step()
        if qat:
            for m in modules.values():
                m.project()
        if (step+1)%32==0 or step==steps-1:
            progress(f'{mat.name}/{arch}/{stage} step {step+1}/{steps} batch MSE {value.item():.7g}')
    with torch.no_grad():
        if qat:
            payload = {**payload, **{k:m.pack() for k,m in modules.items()}}
            grids = unpack(payload,dims,uv.device)
        else:
            head = head.deployed()
        end = loss(arch,grids,head,mat,data).mean().item()
    return payload,head,dict(steps=steps,lr=rate,domain='train_cont',before=start,after=end)


def owners(uv, side):
    """For each color, map a UV's wrapped 2x2 footprint to at most one 4x4 block."""
    n = (side+3)//4
    if n>1 and n%2:
        raise ValueError('Wrapped checkerboard needs an even block count')
    pos = (uv*side-.5).floor().long()
    taps = (pos[:,None,:]+pos.new_tensor([[0,0],[0,1],[1,0],[1,1]]))%side//4
    x,y = taps.unbind(-1)
    color = (x%2)+2*(y%2)
    block = x+n*y
    for c in range(1 if n==1 else 4):
        touched = color==c
        chosen = torch.where(touched,block,-1).amax(1)
        check(((~touched)|(block==chosen[:,None])).all(),'Overlapping checkerboard')
        yield c,chosen


def tiled(pixels):
    n = len(pixels)//4
    return pixels.reshape(n,4,n,4,4).transpose(1,2).reshape(-1,16,4)


@torch.no_grad()
def pick(stage, arch, mat, head, choices, dims, data, source):
    """One exact coordinate sweep. Each previous color is committed before the next."""
    uv,_ = data
    payload = choices['fast'].copy()
    device = uv.device
    grids = unpack(payload,dims,device)
    feature = stage=='pick_feature'
    continuous = stage=='pick_cont'

    def score():
        if feature:
            return sum((v-source[k]).square().mean().item() for k,v in grids.items() if active(k))
        return loss(arch,grids,head,mat,data,continuous).mean().item()

    start = score()
    counts = {}
    for k,side in dims.items():
        if not active(k):
            continue
        n = (side+3)//4
        blobs = [choices[name][k] for name in CANDIDATES]
        pile = np.stack([np.frombuffer(blob,np.uint8).reshape(-1,16) for blob in blobs])
        decoded = [torch.from_numpy(ref.uint8_to_feature_np(decode(b,side))).to(device) for b in blobs]
        if feature:
            pad = (-side)%4
            errors = [tiled(torch.nn.functional.pad((x-source[k]).square(),(0,0,0,pad,0,pad))).sum((1,2))
                      for x in decoded]
            winner = torch.stack(errors).argmin(0)
        else:
            ids = torch.arange(n*n,device=device)
            color = (ids%n)%2 + 2*((ids//n)%2)
            winner = torch.zeros_like(ids)
            for c,block in owners(uv,side):
                mask = color==c
                area = mask.reshape(n,n).repeat_interleave(4,0).repeat_interleave(4,1)[:side,:side,None]
                prev = grids[k]
                costs = []
                for candidate in decoded:
                    grids[k] = torch.where(area,candidate,prev)
                    err = loss(arch,grids,head,mat,data,continuous)
                    # Bin zero catches UVs with no footprint in this color.
                    total = torch.zeros(n*n+1,dtype=torch.float64,device=device)
                    total.scatter_add_(0,block+1,err.double())
                    costs.append(total[1:])
                best = torch.stack(costs).argmin(0)
                winner[mask] = best[mask]
                picked = winner.reshape(n,n).repeat_interleave(4,0).repeat_interleave(4,1)[:side,:side,None]
                grids[k] = prev
                for j,candidate in enumerate(decoded):
                    grids[k] = torch.where(area & (picked==j),candidate,grids[k])
        which = winner.cpu().numpy()
        counts[k] = np.bincount(which,minlength=len(blobs)).tolist()
        payload[k] = pile[which,np.arange(n*n)].tobytes()
        grids[k] = unpack({k:payload[k]},dims,device)[k]
    end = score()
    check(end<=start+1e-8, f'{stage} increased selection objective: {start} -> {end}')
    return payload,counts,dict(steps=1,lr=0,domain=stage[5:],before=start,after=end)
