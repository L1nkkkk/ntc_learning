"""Instrument the EXP-017 BC7 sweep. Keep candidate order and wrapped odd-size coloring."""
import math
import numpy as np
import torch

from pilot001 import NAME, atomic, budget, phase, progress, ref, require, save, sha
from bc7_018 import Codes, PROFILES, encode
from models21 import model_files, restore
from ntc_lab.models.fntc import feature_to_uint8_np
from optimize018 import loss, train, unpack
from plan018 import CANDIDATES, active
from quality001 import score
from resize017 import crop, owners


def qat(s, data, arch, h, base, dims, log, folder, refresh=False):
    uv,target = data['train']
    opts = s.p['codec']
    label = 'refresh' if refresh else 'fixed'
    with phase(log,label+'_build',s.device,folder):
        grids = unpack(base,dims,uv.device)
        codes = {k:Codes(base[k],uv.device) for k in base if active(k)}
        for k,m in codes.items():
            require(m.pack()==base[k] and torch.equal(crop(m,dims[k]),grids[k]),'Padded BC7 mismatch')
        adam = torch.optim.Adam([m.codes for m in codes.values()],lr=opts['lr_codes'],eps=opts['qat_eps'])
        rng = torch.Generator(device=uv.device).manual_seed(opts['batch_seed'])
        gen = torch.Generator(device=uv.device).manual_seed(s.p['refresh_seed'])
    steps = opts['steps']
    for label2,indices in [('first',range(1)),('rest',range(1,steps))]:
        with phase(log,label+'_'+label2,s.device,folder):
            for i in indices:
                adam.zero_grad(set_to_none=True)
                adam.param_groups[0]['lr'] = opts['lr_codes']*(.55+.45*math.cos(math.pi*i/(steps-1)))
                grids.update({k:crop(m,dims[k]) for k,m in codes.items()})
                idx = torch.randint(len(uv),(opts['batch'],),generator=rng,device=uv.device)
                if refresh:
                    n = opts['train_side']
                    cells = torch.stack((idx%n,idx//n),-1)
                    jitter = torch.rand(cells.shape,generator=gen,device=uv.device)
                    x = torch.minimum(cells+jitter,torch.nextafter((cells+1).float(),cells.float()))/n
                    y = torch.stack([ref.sample_gt_lod(data['phys'],x,j/2,data['mat']) for j in range(11)])
                else:
                    x,y = uv[idx],target[:,idx]
                err = loss(arch,grids,h,data['mat'],(x,y)).mean()
                err.backward()
                adam.step()
                for m in codes.values():
                    m.project()
                if (i+1)%32==0 or i+1==steps:
                    progress(f'{arch} {label} BC7 QAT {i+1}/{steps} batch {err.item():.6g}')
    with phase(log,label+'_pack',s.device,folder):
        return {**base,**{k:m.pack() for k,m in codes.items()}}


def changed(a,b,n):
    """Compare decoded texels inside each actual block, ignoring NPOT padding."""
    pad = (-n)%4
    mask = torch.nn.functional.pad((a!=b).any(-1),(0,pad,0,pad))
    return int(mask.reshape((n+3)//4,4,(n+3)//4,4).any((1,3)).sum())


@torch.no_grad()
def select(arch,mat,h,bank,dims,data):
    uv = data[0]
    chosen = bank['fast'].copy()
    grids = unpack(chosen,dims,uv.device)
    def score_uv():
        return loss(arch,grids,h,mat,data)
    before = score_uv().mean().item()
    layers, calls = [],2
    for k,n in dims.items():
        if not active(k):
            continue
        blocks = (n+3)//4
        payloads = [bank[p][k] for p in CANDIDATES]
        pixels = [unpack({k:b},dims,uv.device)[k] for b in payloads]
        winner = torch.zeros(blocks**2,device=uv.device,dtype=torch.long)
        hits = torch.zeros_like(winner)
        ties = torch.zeros_like(winner,dtype=torch.bool)
        def expand(values):
            return values.reshape(blocks,blocks).repeat_interleave(4,0).repeat_interleave(4,1)[:n,:n,None]
        for mask,owner in owners(uv,n):
            hits.add_(torch.bincount(owner+1,minlength=blocks**2+1)[1:])
            costs = []
            prev,area = grids[k],expand(mask)
            for candidate in pixels:
                grids[k] = torch.where(area,candidate,prev)
                tmp = torch.zeros(blocks**2+1,dtype=torch.float64,device=uv.device)
                tmp.scatter_add_(0,owner+1,score_uv().double())
                costs.append(tmp[1:])
                calls += 1
            costs = torch.stack(costs)
            best = costs.argmin(0)
            ties[mask] = ((costs==costs.amin(0)).sum(0)>1)[mask]
            winner[mask] = best[mask]
            assigned = expand(winner)
            grids[k] = prev
            for j,candidate in enumerate(pixels):
                grids[k] = torch.where(area & (assigned==j),candidate,grids[k])
        raw = np.stack([np.frombuffer(b,'u1').reshape(-1,16) for b in payloads])
        chosen[k] = raw[winner.cpu().numpy(),np.arange(blocks**2)].tobytes()
        require(torch.equal(grids[k],unpack({k:chosen[k]},dims,uv.device)[k]),'Selected blocks changed')
        used = hits>0
        bins,counts = torch.unique(hits,return_counts=True)
        layers.append(dict(chain=k[0],mip=k[1],blocks=blocks**2,touched=int(used.sum()),
            samples=list(map(list,zip(bins.tolist(),counts.tolist()))),ties=int((used & ties).sum()),
            wins=torch.bincount(winner[used],minlength=len(pixels)).tolist(),
            qat_changed=changed(pixels[0],pixels[-1],n), selected_changed=changed(pixels[0],grids[k],n)))
    after = score_uv().mean().item()
    require(after<=before+1e-8,'Selection increased objective')
    same = 1-sum(r['qat_changed'] for r in layers)/sum(r['blocks'] for r in layers)
    return chosen,dict(before=before,after=after,calls=calls,layers=layers,same=same)


def export(s, folder, arch, dims, payload, head):
    grid = dims[0,0]
    size = budget(s.p['main'],arch,grid)
    files = model_files(folder,arch,grid)
    fp = head.packed().numpy().tobytes()
    atomic(folder/'weights.fp16',fp)
    for i in range(len(files['chains'])):
        atomic(folder/f'chain{i}.bc7',b''.join(payload[k] for k in dims if k[0]==i))
    detail = [ref.level_record(str(i),j,n,'bc7',payload[i,j]) for (i,j),n in dims.items()]
    blob = b''.join(payload[k] for k in dims)
    require(len(blob)==size['bc7'] and len(fp)==size['fp16'],'Physical deployment size')
    row = dict(session=s.key,name=NAME,side=s.p['main'],levels=detail,weights=sha(fp),
               id=sha(blob+fp),**size)
    save(folder/'model.json',row)
    return restore(folder,s.device)[2]


def float_score(data, joint):
    grids = dict(zip(joint.dims,joint.model.grids,strict=True))
    return score(data,joint.model.arch,grids,joint.model.head)


def prepare(s, data, joint, log, folder):
    arch,dims = joint.model.arch,joint.dims
    h = joint.model.head.deployed()
    grids = dict(zip(dims,joint.model.grids,strict=True))
    stages = {'float':float_score(data,joint), 'fp16':score(data,arch,grids,h)}
    with phase(log,'u8',s.device,folder):
        arrays = {k:feature_to_uint8_np(x.detach().cpu().numpy()) for k,x in grids.items()}
        quant = {k:torch.from_numpy(ref.uint8_to_feature_np(x)).to(s.device) for k,x in arrays.items()}
    stages['u8'] = score(data,arch,quant,h)
    del quant
    with phase(log,'encode',s.device,folder):
        bank = {p:{k:encode(x,p) for k,x in arrays.items()} for p in PROFILES}
    stages['fast'] = score(data,arch,unpack(bank['fast'],dims,s.device),h)
    return h,bank,stages


def finish(s, data, arch, dims, bank, h, key, folder, log):
    with phase(log,'select_'+key,s.device,folder):
        chosen,stats = select(arch,data['mat'],h,bank,dims,data[key])
    picked = score(data,arch,unpack(chosen,dims,s.device),h)
    with phase(log,'refit',s.device,folder):
        payload,out,fit = train('fit_pick',arch,data['mat'],h,chosen,dims,data['train'],s.p['codec'])
    with phase(log,'export',s.device,folder):
        model = export(s,folder,arch,dims,payload,out)
    return dict(model=model,selection=stats,fit=fit,
                picked=picked,refit=score(data,arch,unpack(payload,dims,s.device),out))
