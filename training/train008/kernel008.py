"""Training-only changes. Joint.tick owns Adam, its LR, boundary steps and RNG order."""
import math
from contextlib import contextmanager
import time
import numpy as np
import torch

from protocol008 import (ARM, fit, grids, joint, pc, progress, require, sync,
                         codec as c, digest)
from models016 import ols

MODES = ('original','no_hash','no_audit','lean','one','reuse','pack')
OPT = MODES[3:]


def pca(x):
    x = x.reshape(-1,x.shape[-1]).double()
    x = x-x.mean(0)
    # Diagonalize only a 9x9 matrix. Fix column signs before projecting.
    a = torch.linalg.eigh((x.T@x).cpu())[1].flip(1)[:,:4].float()
    return (a*torch.sign(a[a.abs().argmax(0),torch.arange(4)])).to(x.device)


@torch.no_grad()
def warm(j,side):
    g = grids(j)
    for lev in (0,2,4):
        y,low = j.raw[lev:lev+2]
        up = c.sample(low,j.centers[lev]).reshape_as(y)
        fine = pca(y-up)
        coarse = pca(low-(low@fine)@fine.T)
        for layer,values,base in ((lev,y,fine),(lev+1,low,coarse)):
            z = values@base
            z = z-z.mean((0,1))
            denom = z.abs().reshape(-1,4).amax(0).clamp_min(.02)
            g[0,layer].copy_(.46*z/denom)
    uv = c.stratified(side,47028).to(j.device)
    regress = []
    for k in range(6):
        inp = torch.cat([c.sample(g[a],uv) for a in pc.pair(ARM,k)],-1)
        regress.append(ols(inp,c.ref.sample_gt_lod(j.phys,uv,k,j.mat)))
    head = j.model.head
    for ix,k in ((0,0),(3,5)):
        head.W[ix].copy_(regress[k][0])
        head.b[ix].copy_(regress[k][1])
    # Endpoints use W +- BA/2 and b +- c/2. Truncate the difference, not W.
    for i,k in enumerate((1,3)):
        u,a = regress[k]
        v,b = regress[k+1]
        head.W[1+i].copy_(.5*(u+v))
        head.b[1+i].copy_(.5*(a+b))
        left,s,right = torch.linalg.svd(v-u,full_matrices=False)
        d = s[:2].sqrt()
        head.A[i].copy_(d[:,None]*right[:2])
        head.B[i].copy_(left[:,:2]*d[None,:])
        head.c[i].copy_(b-a)


def initialize(j,recipe,side):
    if recipe.startswith('pca'):
        warm(j,side)
    if recipe.endswith('_low'):
        for group in j.opt.param_groups:
            group['base_lr'] *= .1


def gather(grid,uv):
    h,w,ch = grid.shape
    u,v = uv[:,0].remainder(1.),uv[:,1].remainder(1.)
    x,y = u*float(w)-.5,v*float(h)-.5
    x0,y0 = x.floor().long(),y.floor().long()
    a,b = (x-x0.to(x.dtype))[:,None],(y-y0.to(y.dtype))[:,None]
    x1,y1 = (x0+1)%w,(y0+1)%h
    x0,y0 = x0%w,y0%h
    idx = torch.cat([y0*w+x0,y0*w+x1,y1*w+x0,y1*w+x1])
    tl,tr,bl,br = grid.reshape(-1,ch).index_select(0,idx).chunk(4)
    return tl*(1-a)*(1-b)+tr*a*(1-b)+bl*(1-a)*b+br*a*b


def decode(j,requests,mode):
    # Keep the UV tensors alive throughout this call. Only share identical tensor objects.
    layers = {}
    for uv,lev in requests:
        for _,k in pc.pair(ARM,lev):
            layers.setdefault(k,{})[id(uv)] = uv
    cache = {}
    if mode=='pack':
        for k,group in layers.items():
            z = gather(j.model.grids[k],torch.cat(list(group.values())))
            for uid,t in zip(group,z.split([len(u) for u in group.values()]),strict=True):
                cache[k,uid] = t

    def fetch(k,uv):
        key = k,id(uv)
        if mode in ('lean','no_audit'):
            return c.sample(j.model.grids[k],uv)
        if mode=='one':
            return gather(j.model.grids[k],uv)
        if key not in cache:
            cache[key] = gather(j.model.grids[k],uv)
        return cache[key]
    return [j.model.head(torch.cat([fetch(k,u) for _,k in pc.pair(ARM,r)],-1),r)
            for u,r in requests]


def inputs(j,batch):
    integer,lod,cont,pair,paired = batch
    l3 = joint.l3
    requests,targets = [],[]
    for level,weight,idx,jitter in integer:
        h,w = j.raw[level].shape[:2]
        uv = j.centers[level].index_select(0,idx)
        n = len(jitter)
        uv[:n] = uv[:n]+torch.stack([jitter[:,0]/w,jitter[:,1]/h],dim=-1)
        sampled = l3.physical_to_raw_tensor(l3.sample_bilinear_repeat_fast(j.phys[level],uv[:n]),j.mat)
        targets.append(torch.cat([sampled,j.raw[level].reshape(-1,9).index_select(0,idx[n:])]))
        requests.append((uv,level))
    i = int(lod)
    requests.extend([(cont,i),(cont,i+1),(paired,pair),(paired,pair+1)])
    for u,r in ((cont,lod),(paired,float(pair)),(paired,float(pair+1))):
        targets.append(l3.sample_physical_gt_trilinear(j.phys,u,r,j.mat))
    return requests,targets


def objective(j,batch,prepared,mode):
    integer,lod,cont,pair,paired = batch
    queries,y = prepared
    z = decode(j,queries,mode)
    n = j.settings['samples_per_step']
    nc = round(n*.35)

    def post(v):
        return joint.l3.apply_decoder_postprocess(v,j.mat,ste_clamp=True)

    def mse(v,t):
        return torch.mean(((v-t)**2)*j.lw)

    total = torch.zeros((),device=j.device)
    for i,(_,w,_,_) in enumerate(integer):
        total = total+float(w*((n-nc)/n))*mse(post(z[i]),y[i])
    total = total+(nc/n)*mse(post(torch.lerp(z[2],z[3],lod-int(lod))),y[2])
    a,b = post(z[4]),post(z[5])
    total = total+.25*(.5*(mse(a,y[3])+mse(b,y[4])))
    return total+j.settings['lambda_delta']*mse(a-b,y[3]-y[4])


def loss(j,batch,mode):
    if mode=='no_audit':
        ints,lod,cont,pair,paired = batch
        j.common_hash = joint.stream_hash(j.common_hash,ints[1][0],ints[0][3],ints[1][3],lod,cont,pair,paired)
        j.index_hash = joint.stream_hash(j.index_hash,ints[0][2],ints[1][2])
    return objective(j,batch,inputs(j,batch),mode)


class NoAudit:
    def gradients(self):
        pass

    def changes(self,before):
        pass


@contextmanager
def path(j,mode):
    """Scope the two diagnostic switches to this single-threaded training loop."""
    require(mode in MODES,'Unknown training path')
    audit,hash_fn = j.audit,joint.stream_hash
    try:
        if mode=='no_hash':
            joint.stream_hash = lambda prev,*args: prev
        elif mode!='original':
            j.audit = NoAudit()
            j.loss = lambda batch: loss(j,batch,mode)
        yield
    finally:
        if mode not in ('original','no_hash'):
            del j.loss
        j.audit,joint.stream_hash = audit,hash_fn


def draw(j):
    return joint.sample_step(j.gen,j.rng,j.extra,j.counts,j.device,j.decks,j.settings['samples_per_step'])


def fingerprint(j):
    return digest([j.step,j.rng.bit_generator.state,j.gen.get_state().cpu().tolist()])


def advance(j,stop,mode,report=None):
    with path(j,mode):
        while j.step<stop:
            for _ in range(min(stop-j.step,100)):
                last = j.tick()
            j.flush()
            if report:
                report(j.step,float(last))
    return float(last) if stop else None


def start(device):
    sync(device)
    return time.perf_counter()


def memory(device):
    if device!='cuda':
        return {}
    return dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                free=torch.cuda.mem_get_info()[0],total=torch.cuda.mem_get_info()[1])


def reset(device):
    sync(device)
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()


def micro(s,mat,round_id):
    result = {}
    p = s.p
    steps = p['warm_steps']+p['micro_steps']
    order = list(MODES)
    if round_id%2:
        order.reverse()
    for mode in order:
        j = fit.trajectory(s,mat,ARM,0,'micro')
        advance(j,p['warm_steps'],'original')
        reset(s.device)
        before = dict(j.times)
        t = start(s.device)
        end = advance(j,steps,mode)
        seconds = start(s.device)-t
        result[mode] = dict(seconds=seconds,steps=p['micro_steps'],loss=end,memory=memory(s.device),
                            stream=fingerprint(j),initial=j.initial,
                            events={name:v-before[name] for name,v in j.times.items()})
        progress(f'{mat.name} round {round_id+1} {mode} {seconds:.3f}s')
        del j
    require(len({(v['stream'],v['initial']) for v in result.values()})==1,'Microbenchmark RNG drift')
    return dict(order=order,rows=result)


def differences(a,b):
    require(len(a)==len(b) and all((x is None)==(y is None) for x,y in zip(a,b)),
            'Different parameter coverage')
    pairs = [(x,y) for x,y in zip(a,b) if x is not None]
    d = torch.cat([(x-y).flatten() for x,y in pairs]).double()
    r = torch.cat([x.flatten() for x,y in pairs]).double()
    return float(d.abs().max()),float(d.norm()/r.norm().clamp_min(1e-15))


def check_paths(s,folder):
    """125 branch combinations, seam coordinates and a real Adam checkpoint before step 16."""
    from types import SimpleNamespace
    folder.mkdir(exist_ok=True,parents=True)
    small = SimpleNamespace(Joint=s.Joint,device=s.device,p=dict(s.p,grids={ARM:128}))
    mat,_ = fit.encode25.source('weave',128)

    def fresh():
        return fit.trajectory(small,mat,ARM,0,'check')

    j = fresh()
    ranges = {m:dict(output=0.,loss=0.,grad=0.,relative=0.) for m in OPT}
    wrap = torch.tensor([[-.01,1.01],[1.,.3],[0.,0.],[1.,1.],[.5,-2.],[.999,.001]],device=s.device)
    cases = 0
    for e in range(1,6):
        for a in range(5):
            for b in range(5):
                ints,_,u,_,v = draw(j)
                u[:6],v[:6] = wrap,wrap
                _,w,idx,jitter = ints[1]
                ints[1] = (e,w,idx%j.counts[e],jitter)
                batch = ints,a+.375,u,b,v
                prepared = inputs(j,batch)
                with torch.no_grad():
                    ref = [j.model.decode_integer_lod_raw(x,r,eff_grids=j.model.grids) for x,r in prepared[0]]
                j.opt.zero_grad(set_to_none=True)
                orig = j.loss(batch)
                orig.backward()
                values = [p.grad for p in j.model.parameters()]
                for m,row in ranges.items():
                    j.opt.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        peak,_ = differences(ref,decode(j,prepared[0],m))
                    trial = objective(j,batch,prepared,m)
                    trial.backward()
                    absmax,rel = differences(values,[p.grad for p in j.model.parameters()])
                    for k,x in zip(('output','loss','grad','relative'),
                                   (peak,float((orig-trial).detach().abs()),absmax,rel)):
                        require(math.isfinite(x),'Non-finite gradient comparison')
                        row[k] = max(row[k],x)
                cases += 1
        progress(f'Forward + backward checks {cases}/125')
    del j
    base = fresh()
    advance(base,15,'original')
    point = folder/'boundary.pt'
    base.save(point)
    advance(base,16,'original')
    def state(x):
        return [p.detach() for p in x.model.parameters()]+[
            v[k] for v in x.opt.state.values() for k in ('exp_avg','exp_avg_sq')]
    for m,row in ranges.items():
        live = fresh().load(point)
        advance(live,16,m)
        row['update'] = differences(state(base),state(live))[0]
        require(fingerprint(live)==fingerprint(base),'RNG drift at seam constraint')
        live.save(folder/'resume.pt')
        advance(live,17,m)
        resumed = fresh().load(folder/'resume.pt')
        advance(resumed,17,m)
        row['resume'] = differences(state(live),state(resumed))[0]
        require(fingerprint(live)==fingerprint(resumed),'Resume RNG')
    return dict(cases=cases,modes=ranges)


def eligible(row):
    return (max(row['output'],row['loss'],row['grad'])<=1e-6 and row['relative']<=1e-4
            and row['update']<=1e-4 and row['resume']<=1e-4)


def lock_mode(checks,runs):
    valid = [m for m in OPT if eligible(checks['modes'][m])]
    if not valid:
        return 'original'
    return min(valid,key=lambda m:np.median([r['rows'][m]['seconds'] for r in runs]))


def graph(s,mat,mode):
    """A fixed-batch forward/backward ceiling. Never used to train or estimate full-run speed."""
    if s.device!='cuda' or mode not in OPT:
        return dict(status='unavailable')
    j = fit.trajectory(s,mat,ARM,0,'graph')
    batch = draw(j)
    prepared = inputs(j,batch)
    steps = s.p['micro_steps']

    def step():
        j.opt.zero_grad(set_to_none=True)
        out = objective(j,batch,prepared,mode)
        out.backward()
        return out

    reset(s.device)
    try:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(4):
                step()
        torch.cuda.current_stream().wait_stream(side)
        t = start(s.device)
        for _ in range(steps):
            orig = step()
        eager = start(s.device)-t
        ref = [p.grad for p in j.model.parameters()]
        t = start(s.device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=side):
            out = step()
        g.replay()
        setup = start(s.device)-t
        t = start(s.device)
        for _ in range(steps):
            g.replay()
        replay = start(s.device)-t
        peak,relative = differences(ref,[p.grad for p in j.model.parameters()])
        delta = float((orig-out).detach().abs())
        return dict(status='ok' if peak<=1e-6 and relative<=1e-4 and delta<=1e-6 else 'different',
                    steps=steps,eager=eager,capture=setup,replay=replay,grad=peak,
                    relative=relative,loss=delta,memory=memory(s.device))
    except RuntimeError as exc:
        # A failed optional capture must not turn into an eager result under a graph label.
        sync(s.device)
        return dict(status='unsupported',reason=type(exc).__name__,message_hash=digest(str(exc)))
