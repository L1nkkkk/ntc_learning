"""Power-of-two Joint + ALC adapted from EXP-026, TRAIN-009 and LF2-003/004.
Use exactly the texture levels reached by each endpoint, including FR's F6.
"""
import math
import time
import copy
from itertools import product
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from plan28 import B, X, F, D, pair, active, fit26, sha, digest, fr, c, require, progress
from codec26 import (unpack, owners, check, CANDIDATES, sample, ref)
from ntc_lab.exp008_infra import physical_to_raw_tensor


class Shared(nn.Module):
    packed = fit26.Head.packed
    deployed = fit26.Head.deployed

    def __init__(self,old,arm):
        super().__init__()
        self.W = nn.Parameter(old.W[0].detach().clone())
        self.b = nn.Parameter(old.b[:1].detach().repeat(1 if arm==F else 6,1))

    def forward(self,x,i):
        return nn.functional.linear(x,self.W,self.b[i if len(self.b)>1 else 0])


class Parity(fit26.Single):
    def __init__(self,old,arm):
        super().__init__(old,'g2_full')
        self.head = Shared(self.head,arm)
        self.arm = arm

    def decode_integer_lod_raw(self,uv,j,*,eff_grids):
        a,b = fr.PAIRS[j]
        return self.head(torch.cat((sample(eff_grids[a],uv),sample(eff_grids[b],uv)),dim=-1),j)


def new(s,mat,arm,token):
    j = fit26.trajectory(s,mat,arm if arm in (B,X) else 'g2_full',0,token)
    if arm in (F,D):
        j.model = Parity(j.model,arm)
        j.opt.param_groups[1]['params'] = list(j.model.head.parameters())
    require(set(active(arm))<=j.dims.keys(),'Missing physical mip')
    # Disable TRAIN-001 exposure histograms only. Keep Adam, sampler and wrap steps.
    j.audit.observe = lambda uv,i: None
    j.audit.gradients = lambda: None
    j.audit.changes = lambda prev: None
    return j


def endpoints(arm,grids,h,uv):
    lookup = {k:sample(grids[k],uv) for k in active(arm)}
    return torch.stack([h(torch.cat([lookup[k] for k in pair(arm,i)],-1),i) for i in range(6)])


def loss(arm,grids,h,mat,data):
    uv,target = data
    raw = endpoints(arm,grids,h,uv)
    base = (ref.apply_decoder_postprocess(raw,mat)-target[::2]).square().mean(-1)
    mid = (ref.apply_decoder_postprocess(.5*(raw[1:]+raw[:-1]),mat)-target[1::2]).square()
    return .2*base[0]+.8*(.5*(base.mean(0)+mid.mean((0,2))))


def truth(j,uv):
    phys = torch.stack([sample(v,uv) for v in j.phys[:6]])
    mids = .5*(phys[1:]+phys[:-1])
    pairs = torch.stack((phys[:-1],mids),1).flatten(0,1)
    return physical_to_raw_tensor(torch.cat((pairs,phys[-1:])),j.mat)


def checkpoint(path,**kw):
    tmp = path.with_suffix('.tmp')
    torch.save(kw,tmp)
    tmp.replace(path)


def train(s,mat,arm,folder):
    token = digest([s.key,mat.name,arm,sha(mat.tensor.tobytes())])
    j = new(s,mat,arm,token)
    warm,step = folder/'l3.pt',folder/'l11.pt'
    r,device = s.p,s.device
    head = j.model.head
    layers = dict(zip(j.dims,j.model.grids,strict=True))
    params = [layers[k] for k in active(arm)]
    count = r['knots'][-1]
    trace = []
    if not step.exists():
        if warm.exists():
            j.load(warm)
        while j.step<count:
            t0 = time.perf_counter()
            stop = min(count,j.step+r['interval'])
            while j.step<stop:
                last = j.tick()
                if j.step%100==0:
                    progress(f'{mat.name}/{arm} L3 {j.step}/{count} loss={float(last):.6g}')
            j.flush()
            require(math.isfinite(float(last)),'L3 loss')
            j.trace.append([j.step,float(last),time.perf_counter()-t0])
            if j.step==count and count>8:
                require(all("exp_avg" in j.opt.state[v] for v in params),"L3 missed a layer")
            j.save(warm)
            s.pause()
        trace = list(j.trace)
    gen = torch.Generator(device=device).manual_seed(440013)
    opt = torch.optim.Adam([dict(params=params),dict(params=list(head.parameters()))],
                           eps=1.e-10,fused=device=='cuda')
    start = 0
    if step.exists():
        state = torch.load(step,map_location='cpu',weights_only=True)
        require(state['token']==token,'Wrong L11 checkpoint')
        j.model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        gen.set_state(state['gen'])
        trace,start = state['trace'],state['step']
        del state
    total = r['steps']
    t0 = time.perf_counter()
    for i in range(start,total):
        uv = torch.rand((r['batch'],2),device=device,generator=gen)
        ratio = .06+.47*(1+math.cos(math.pi*i/(total-1)))
        for pg,lr in zip(opt.param_groups,(.003,.002)):
            pg['lr'] = lr*ratio
        opt.zero_grad(set_to_none=True)
        y = truth(j,uv)
        if i==0:
            expected = torch.stack([ref.sample_gt_lod(j.phys,uv[:32],k/2,mat) for k in range(11)])
            torch.testing.assert_close(y[:,:32],expected,rtol=1.e-5,atol=2.e-6)
        err = loss(arm,layers,head,mat,(uv,y)).mean()
        err.backward()
        if i==0:
            require(all(v.grad is not None and v.grad.abs().max()>0 for v in params),'L11 dead layer')
        opt.step()
        with torch.no_grad():
            torch._foreach_clamp_min_(params,-127.5/256)
            torch._foreach_clamp_max_(params,127.5/256)
        if (i+1)%100==0:
            progress(f'{mat.name}/{arm} L11 {i+1}/{total} loss={float(err.detach()):.7g}')
        if (i+1)%r['interval']==0 or i+1==total:
            v = float(err.detach())
            require(math.isfinite(v),'L11 loss')
            trace.append([i+1,v,time.perf_counter()-t0])
            checkpoint(step,token=token,step=i+1,model=j.model.state_dict(),opt=opt.state_dict(),
                       gen=gen.get_state(),trace=trace)
            s.pause()
            t0 = time.perf_counter()
    return j,trace


@torch.no_grad()
def select(arm,mat,h,bank,dims,data):
    """Five candidates per 4x4 block. The UV loss is separable within each color."""
    uv = data[0]
    chosen = bank['fast'].copy()
    grids = unpack(chosen,dims,uv.device)
    score = lambda: loss(arm,grids,h,mat,data)
    before = score().mean().item()
    for k,n in dims.items():
        if k not in active(arm):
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


# F0 four-color periodic bilinear metric, generalized by actual endpoint reach.
def blocks(x):
    n = len(x)//4
    return x.reshape(n,4,n,4,-1).transpose(1,2).reshape(n*n,16,-1)


def image(x):
    n = math.isqrt(len(x))
    return x.reshape(n,n,4,4,-1).transpose(1,2).reshape(4*n,4*n,-1)


def blur(x):
    for d in (0,1):
        x = (4*x + x.roll(1,d) + x.roll(-1,d))/6
    return x


def energy(x, metric):
    return float((x*blur(x@metric)).double().sum()/len(x)**2)


@torch.no_grad()
def sweep(x, metric):
    """One four-color sweep. Keep boundary terms from the current periodic neighbors."""
    n = math.isqrt(len(x))
    require(n*n == len(x) and n%2 == 0 and x.shape[1:] == (2,16,4), 'Expected even BC7 tile grid')
    off = torch.diag(x.new_ones(3),diagonal=1)
    f = (4*torch.eye(4,device=x.device,dtype=x.dtype)+off+off.T)/6
    gram = torch.kron(f,f)
    ids = torch.arange(len(x),device=x.device)
    z = x@metric
    cost = (x*(gram@z)).sum((2,3))
    win = torch.zeros_like(ids)
    start = energy(image(x[:,0]),metric)
    for color in range(4):
        ix = ids[ids%2+2*(ids//n%2)==color]
        cur = z[ids,win]
        boundary = blocks(blur(image(cur)))[ix]-gram@cur[ix]
        win[ix] = (cost[ix]+2*(boundary[:,None]*x[ix]).sum((2,3))).argmin(1)
    final = energy(image(x[ids,win]),metric)
    require(final <= start+1e-8, 'F0 integrated error increased')
    return win, dict(before=start,after=final,rotate=int(win.sum()),total=len(x))


@torch.no_grad()
def dense_f0(arm,j, h, source, fast, rotate):
    eye = torch.eye(8,device=source.device)
    zero = eye.new_zeros((1,8))
    m = [(h(eye,r)-h(zero,r))[:4].T for r in range(2 if arm==X else 1)]
    metric = sum(a.T@a for a in m)/len(m)
    def decode(b):
        return c.unpack({(0,0):b},j.dims,source.device)[0,0]
    options = [fast,rotate]
    x = torch.stack([blocks(decode(b)-source) for b in options],1)
    win, log = sweep(x,metric)
    raw = np.stack([np.frombuffer(b,'u1').reshape(-1,16) for b in options])
    blob = raw[win.cpu().numpy(),np.arange(len(win))].tobytes()
    expected = image(x[torch.arange(len(win),device=x.device),win])+source
    require(torch.allclose(decode(blob),expected,rtol=0,atol=2e-7),'F0 byte assembly')
    return blob,log




@torch.no_grad()
def choose(s,j,arm,h,options,protected):
    r = s.p
    menu = fr.MENU if arm in (F,D) else fr.MENU[:-1]
    uv = c.stratified(r['cal'],92733)
    c.distinct(uv,*protected)
    uv = uv.to(j.device)
    y = torch.stack([ref.sample_gt_lod(j.phys,uv,k/8,j.mat) for k in range(41)])

    @lru_cache(None)
    def feat(k,letter):
        grid = unpack({k:options[letter][k]},j.dims,j.device)[k]
        return sample(grid,uv)

    @lru_cache(None)
    def endpoint(i,letters):
        a,b = pair(arm,i)
        return h(torch.cat([feat(a,letters[0]),feat(b,letters[1])],-1),i)

    # Each interval only depends on the letters for the physical groups it reads.
    rows,near = [],{}
    for i in range(5):
        keys = sorted({sum(k) for n in [i,i+1] for k in pair(arm,n)})
        table = {}
        for letters in product(*(menu[k] for k in keys)):
            pick = dict(zip(keys,letters))
            a,b = [endpoint(n,tuple(pick[sum(k)] for k in pair(arm,n))) for n in (i,i+1)]
            t = torch.arange(1,8,dtype=uv.dtype,device=j.device)[:,None,None]/8
            pred = ref.apply_decoder_postprocess(torch.lerp(a,b,t),j.mat)
            mse = (pred-y[i*8+1:i*8+8]).square().mean((1,2))
            table[letters] = float((-10*mse.clamp_min(1e-12).log10()).double().mean())
            if i==0:
                metrics = ref.metrics_from_preds(ref.apply_decoder_postprocess(a,j.mat),y[0],j.mat,
                                                  ref.get_property_slices(j.mat))
                near[pick[0],pick[1]] = metrics['psnr_channel'],metrics['normal_ang_p95']
        rows.append((keys,table))
    baseline = tuple('P'*len(menu))
    q0,n0 = near[baseline[:2]]

    def score(w):
        return sum(t[tuple(w[k] for k in keys)] for keys,t in rows)/5+r['near']*near[w[:2]][0]

    allowed = [w for w in product(*menu) if q0-near[w[:2]][0]<=r['guards'][0]
               and near[w[:2]][1]-n0<=r['guards'][1]]
    word = max(allowed,key=score)
    blob = {k:options[word[sum(k)] if k in active(arm) else 'F'][k] for k in j.dims}
    values = measure(arm,j.mat,unpack(blob,j.dims,j.device),h,uv,y)
    require(abs(values['q35']+r['near']*values['lod0']-score(word))<1.e-4,'ALC readback mismatch')
    feat.cache_clear()
    endpoint.cache_clear()
    return blob,dict(choice=''.join(word),paths=2**len(menu),allowed=len(allowed),
                     baseline=score(baseline),best=score(word),cal_sha=sha(uv.cpu().numpy().tobytes()))


@torch.no_grad()
def measure(arm,mat,g,h,uv,y):
    z = endpoints(arm,g,h,uv)
    curve = []
    for k in range(41):
        a = k//8
        pred = ref.apply_decoder_postprocess(torch.lerp(z[a],z[min(5,a+1)],k%8/8),mat)
        if not k:
            near = ref.metrics_from_preds(pred,y[0],mat,ref.get_property_slices(mat))
        curve.append((pred-y[k]).square().mean())
    mse = torch.stack(curve).cpu().numpy().astype('f8')
    db = -10*np.log10(np.maximum(mse,1.e-12))
    return dict(q35=float(db[np.arange(41)%8!=0].mean()),lod0=float(db[0]),
                mse=mse.tolist(),normal95=float(near['normal_ang_p95']))


def joint(j,arm,fast,h,opts):
    codes = {a:c.Codes(fast[a],j.device) for a in active(arm)}
    grids = unpack(fast,j.dims,j.device)
    for k,x in codes.items():
        require(x.pack()==fast[k] and torch.equal(c.crop(x,j.dims[k]),grids[k]),'Bad QAT start')
    head = copy.deepcopy(h).requires_grad_(True)
    opt = torch.optim.Adam([
        dict(params=[x.codes for x in codes.values()],eps=opts['qat_eps']),
        dict(params=list(head.parameters()),eps=opts['refit_eps'])])
    draws = torch.Generator(device=j.device).manual_seed(opts['batch_seed'])
    jitter = torch.Generator(device=j.device).manual_seed(572188)
    side,n = opts['train_side'],opts['batch']
    for i in range(opts['steps']):
        ids = torch.randint(side*side,(n,),generator=draws,device=j.device)
        uv = (torch.stack((ids%side,ids//side),-1)+torch.rand((n,2),generator=jitter,device=j.device))/side
        opt.zero_grad(set_to_none=True)
        for pg,lr in zip(opt.param_groups,(opts['lr_codes'],opts['lr_head'])):
            pg['lr'] = lr*(.55+.45*math.cos(math.pi*i/(opts['steps']-1)))
        grids.update({a:c.crop(x,j.dims[a]) for a,x in codes.items()})
        y = torch.stack([ref.sample_gt_lod(j.phys,uv,k/2,j.mat) for k in range(11)])
        err = loss(arm,grids,head,j.mat,(uv,y)).mean()
        err.backward()
        if not i:
            require(all(x.codes.grad is not None for x in codes.values()),'Missing QAT gradient')
        opt.step()
        for x in codes.values():
            x.project()
        if (i+1)%32==0:
            progress(f'{arm} Joint {i+1} loss={float(err.detach()):.6g}')
    require(math.isfinite(float(err.detach())),'QAT loss')
    return {**fast,**{a:x.pack() for a,x in codes.items()}},head.deployed()


def deploy(s,j,arm,levels):
    opts = s.p['codec']
    uv,y,pool,sel = fit26.m.samples(j.mat,levels,opts,j.device)
    grids = {k:x.detach() for k,x in zip(j.dims,j.model.grids,strict=True)}
    diag = dict(fp32=measure(arm,j.mat,grids,j.model.head,uv,y))
    arrays = {k:c.feature_to_uint8_np(g.cpu().numpy()) for k,g in grids.items()}
    progress(f'{j.mat.name}/{arm} BC7 candidates')
    bank = {tag:{k:c.encode(a,tag) for k,a in arrays.items()} for tag in c.PROFILES}
    fast = bank['fast']
    qat,h = joint(j,arm,fast,j.model.head.deployed(),opts)
    progress(f'{j.mat.name}/{arm} select + ALC')
    selected,a,b = select(arm,j.mat,h,dict(bank,qat_all=qat),j.dims,sel)
    tile,stats = dense_f0(arm,j,h,grids[0,0],fast[0,0],bank['rotate'][0,0])
    options = dict(P=selected,Q=qat,F=fast,T={(0,0):tile})
    chosen,policy = choose(s,j,arm,h,options,[uv,pool[0],sel[0]])
    final,refit_loss = refit(arm,j.mat,h,chosen,j.dims,pool,opts)
    diag.update(selection=[a,b],dense=stats,alc=policy,refit=refit_loss,
                active=[list(k) for k in active(arm)])
    return chosen,final,diag
