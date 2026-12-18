"""The EXP-017 padded BC7 pipeline with the EXP-026 endpoint map at every loss call."""
import copy
import math
import time
import numpy as np
import torch

from plan26 import pair, progress, require
from ntc_lab.exp008_infra import build_physical_gt_mip_chain_phys as physical_chain
from models016 import sample_bilinear_repeat_fast as sample
from models21 import ref, stratified, feature_to_uint8_np
from resize017 import Codes, crop, owners, encode, unpack, PROFILES, CANDIDATES, active, check


def endpoints(arm,grids,h,uv):
    lookups = {k:sample(g,uv) for k,g in grids.items() if active(k)}
    return torch.stack([h(torch.cat([lookups[k] for k in pair(arm,j)],-1),j) for j in range(6)])


def loss(arm,grids,h,mat,data):
    uv,target = data
    raw = endpoints(arm,grids,h,uv)
    base = (ref.apply_decoder_postprocess(raw,mat)-target[::2]).square().mean(-1)
    mid = (ref.apply_decoder_postprocess(.5*(raw[1:]+raw[:-1]),mat)-target[1::2]).square()
    return .2*base[0]+.8*(.5*(base.mean(0)+mid.mean((0,2))))


@torch.no_grad()
def profile(arm,mat,grids,h,uv,truth):
    raw = endpoints(arm,grids,h,uv)
    out = []
    for j in range(41):
        x = torch.lerp(raw[j//8],raw[min(5,j//8+1)],(j%8)/8)
        out.append((ref.apply_decoder_postprocess(x,mat)-truth[j]).square().mean())
    return torch.stack(out).tolist()


def distinct(uv,*other):
    seen = set(map(tuple,uv.cpu().tolist()))
    require(len(seen)==len(uv) and all(seen.isdisjoint(map(tuple,t.cpu().tolist())) for t in other),
            'Validation overlap')


@torch.no_grad()
def change_basis(arm,mat,g,h,dims,p,pool,selection,probes):
    """Choose a coordinate system per odd physical mip. Fold its inverse into W and A."""
    h = copy.deepcopy(h)
    out = g.copy()
    x = stratified(p['basis_side'],26013).to(probes.device)
    distinct(x,pool[0],selection[0],probes)
    phys = physical_chain(mat, device=x.device)
    y = torch.stack([ref.sample_gt_lod(phys,x,i/2,mat) for i in range(11)])
    def score():
        z = endpoints(arm,decoded,h,x)
        pred = torch.cat((z,.5*(z[:-1]+z[1:])))
        gt = torch.cat((y[::2],y[1::2]))
        return float((ref.apply_decoder_postprocess(pred,mat)-gt).square().mean((1,2)).clamp_min(1e-12).log10().mean())
    def compress(k,t):
        data = encode(feature_to_uint8_np(t.cpu().numpy()),'fast')
        return unpack({k:data},dims,x.device)[k]
    decoded = {k:compress(k,t) for k,t in g.items() if active(k)}
    rng = np.random.default_rng(20269)
    rotations = [np.eye(4)]
    if arm=='g2_basis':
        rotations += [np.linalg.qr(rng.normal(size=(4,4)))[0] for _ in range(p['rotations'])]
    log = {}
    for j in (3,5,1):
        k,r = (0,j),j//2
        w,a = h.W[r,:,4:].clone(),h.A[r,:,4:].clone()
        start = score()
        best = (start,0,g[k],decoded[k],w,a,1.)
        for i,q in enumerate(rotations,1):
            q = g[k].new_tensor(q)
            t = g[k]@q
            scale = .498/t.abs().max().clamp_min(.005)
            ww,aa = (w@q)/scale,(a@q)/scale
            t = t*scale
            for prev,new in [(w,ww),(a,aa)]:
                require(torch.allclose(g[k]@prev.T,t@new.T,atol=3e-5,rtol=3e-5),'Basis transform')
            h.W[r,:,4:].copy_(ww)
            h.A[r,:,4:].copy_(aa)
            decoded[k] = compress(k,t)
            value = score()
            if value < best[0]:
                best = (value,i,t,decoded[k],ww,aa,float(scale))
        score1,chosen,out[k],decoded[k],ww,aa,scale = best
        h.W[r,:,4:].copy_(ww)
        h.A[r,:,4:].copy_(aa)
        log[str(j)] = dict(before=start,after=score1,selected=chosen,scale=scale)
    return out,h,log


# Local versions of resize017.qat, resize017.select and optimize018.train.
# The legacy loss hardcodes G2 physical pairs. Do not patch the imported modules.
def qat(arm,mat,h,base,dims,data,opts):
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
        err = loss(arm,grids,h,mat,(uv[idx],target[:,idx])).mean()
        err.backward()
        adam.step()
        for m in codes.values():
            m.project()
        if (i+1)%32==0 or i+1==steps:
            progress(f'{mat.name}/{arm} BC7 QAT {i+1}/{steps} batch {err.item():.6g}')
    return {**base,**{k:m.pack() for k,m in codes.items()}}


@torch.no_grad()
def select(arm,mat,h,bank,dims,data,start=None):
    """Five candidates per 4x4 block. The UV loss is separable within each color."""
    uv = data[0]
    chosen = (bank['fast'] if start is None else start).copy()
    grids = unpack(chosen,dims,uv.device)
    score = lambda: loss(arm,grids,h,mat,data)
    before = score().mean().item()
    for k,n in dims.items():
        if not active(k) or (start is not None and k not in ((0,3),(0,5))):
            continue
        blocks = (n+3)//4
        payloads = ([chosen[k]] if start is not None else [])+[bank[p][k] for p in CANDIDATES]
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


def refit(arm,mat,h,payload,dims,data,opts):
    uv,target = data
    grids = unpack(payload,dims,uv.device)
    head = copy.deepcopy(h).requires_grad_(True)
    adam = torch.optim.Adam(head.parameters(),lr=opts['lr_head'],eps=opts['refit_eps'])
    gen = torch.Generator(device=uv.device).manual_seed(opts['batch_seed'])
    with torch.no_grad():
        start = loss(arm,grids,head,mat,data).mean().item()
    for i in range(opts['steps']):
        adam.zero_grad(set_to_none=True)
        adam.param_groups[0]['lr'] = opts['lr_head']*(.55+.45*math.cos(math.pi*i/(opts['steps']-1)))
        idx = torch.randint(len(uv),(opts['batch'],),generator=gen,device=uv.device)
        err = loss(arm,grids,head,mat,(uv[idx],target[:,idx])).mean()
        err.backward()
        adam.step()
        if (i+1)%32==0:
            progress(f'{arm} refit {i+1}/{opts["steps"]}')
    h = head.deployed()
    end = loss(arm,grids,h,mat,data).mean().item()
    return h,[start,end]


def deploy(arm,mat,g,h,dims,pool,selection,uv,truth,p):
    opts = p['codec']
    curves,times,log = {},{},{}
    def start():
        if uv.is_cuda:
            torch.cuda.synchronize()
        return time.monotonic()
    def probe(stage,grid,decoder):
        curves[stage] = profile(arm,mat,grid,decoder,uv,truth)
    probe('float',g,h)
    stamp = start()
    if arm in ('g2_scale','g2_basis'):
        g,h,log = change_basis(arm,mat,g,h,dims,p,pool,selection,uv)
    h = h.deployed()
    times['basis'] = start()-stamp
    probe('half',g,h)
    stamp = start()
    arrays = {k:feature_to_uint8_np(x.detach().cpu().numpy()) for k,x in g.items()}
    bank = {preset:{k:encode(x,preset) for k,x in arrays.items()} for preset in PROFILES}
    times['encode'] = start()-stamp
    u8 = {k:(torch.from_numpy(x).float().to(uv.device)-127.5)/256 for k,x in arrays.items()}
    fast = unpack(bank['fast'],dims,uv.device)
    probe('u8',u8,h)
    probe('fast',fast,h)
    for k in dims:
        if active(k):
            probe(f'only_{k[0]}_{k[1]}',{**u8,k:fast[k]},h)
    stamp = start()
    bank['qat_all'] = qat(arm,mat,h,bank['fast'],dims,pool,opts)
    times['qat'] = start()-stamp
    probe('qat',unpack(bank['qat_all'],dims,uv.device),h)
    stamp = start()
    chosen,pre,post = select(arm,mat,h,bank,dims,selection)
    times['select'] = start()-stamp
    focus = []
    probe('pick',unpack(chosen,dims,uv.device),h)
    if arm=='g2_focus':
        stamp = start()
        x = stratified(p['focus_side'],26014).to(uv.device)
        distinct(x,uv,pool[0],selection[0])
        phys = physical_chain(mat,device=x.device)
        y = torch.stack([ref.sample_gt_lod(phys,x,i/2,mat) for i in range(11)])
        chosen,a,b = select(arm,mat,h,bank,dims,(x,y),start=chosen)
        focus = [a,b]
        times['focus'] = start()-stamp
        probe('focus',unpack(chosen,dims,uv.device),h)
    stamp = start()
    h,fit = refit(arm,mat,h,chosen,dims,pool,opts)
    times['refit'] = start()-stamp
    probe('final',unpack(chosen,dims,uv.device),h)
    return chosen,h,dict(select=[pre,post],refit=fit,focus=focus,basis=log,
                         seconds=times,stage_mse=curves)
