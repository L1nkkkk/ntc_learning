"""Short, disposable throughput probes. Only the original batch may win the main comparison."""
import gc
import math
import statistics

import torch
from protocol import k, require, new, source, NAMES, progress
from engine import Engine, MODES

LEGACY = 'legacy'


def clean():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def audit(s,mat,mode,*,check_update=False):
    # Two different routes and replay of the first. Check every parameter incl. grad=None.
    j = new(s,mat,0,'parity')
    e = Engine([j],mode)
    a,b = (k.draw(j) for _ in range(2))
    def forced(batch,pair):
        x,_,uv,_,u = batch
        _,weight,idx,jitter = x[1]
        # Make F5 genuinely absent in the middle replay, independent of the RNG.
        x[1] = 1,weight,idx%j.counts[1],jitter
        return x,pair+.25,uv,pair,u
    x,y = forced(a,4),forced(b,0)
    rows = []
    batches = (x,y,x,x) if check_update else (x,y,x)
    for i,batch in enumerate(batches):
        if i==3:
            # Synthetic probe only. Reuse the captured graph after a real Adam update.
            j.opt.step()
        j.opt.zero_grad(set_to_none=True)
        loss = k.loss(j,batch,'pack')
        loss.backward()
        loss = loss.detach()
        ref = [None if p.grad is None else p.grad.clone() for p in j.model.parameters()]
        measured = e.backward([batch])[0]
        diff = float((measured-loss).abs())
        require(torch.allclose(measured,loss,atol=1e-6,rtol=2e-5),'Loss parity')
        errors = []
        for p,r in zip(j.model.parameters(),ref,strict=True):
            require((p.grad is None)==(r is None),'Missing gradient mask')
            if r is not None:
                errors.append((p.grad-r).abs().amax())
                require(torch.allclose(p.grad,r,atol=1e-5,rtol=2e-4),'Gradient parity')
        rows.append(dict(loss_error=diff,gradient_error=float(torch.stack(errors).max()),
                         active=[i for i,p in enumerate(j.model.grids) if p.grad is not None]))
    return rows


def one(s,mats,mode,n,lanes):
    cfg = s.cfg
    device = s.device
    clean()
    k.reset(device)
    start = k.start(device)
    jobs = [new(s,mats[i%4],i//4,'bench',n) for i in range(lanes)]
    engine = None if mode==LEGACY else Engine(jobs,mode)
    def advance(steps):
        if mode==LEGACY:
            return [k.advance(jobs[0],jobs[0].step+steps,'pack')]
        for _ in range(steps):
            losses = engine.step()
        return losses.tolist()
    advance(cfg['warm'])
    ready = k.start(device)
    losses = advance(cfg['measure'])
    elapsed = k.start(device)-ready
    require(all(math.isfinite(v) for v in losses),'Diverging pilot')
    memory = k.memory(device)
    return dict(status='ok',setup_s=ready-start,seconds=elapsed,memory=memory,losses=losses,
                rng=[k.fingerprint(j) for j in jobs],steps_s=cfg['measure']/elapsed,
                samples_s=n*lanes*cfg['measure']/elapsed)


def safe(memory,cfg):
    return not memory or memory['free']>=max(cfg['mem_floor'],cfg['mem_fraction']*memory['total'])


def attempt(s,mats,mode,n,lanes=1):
    progress(f'pilot {mode} main batch {n} x {lanes}')
    try:
        out = one(s,mats,mode,n,lanes)
        if not safe(out['memory'],s.cfg):
            out['status'] = 'reserve'
    except torch.cuda.OutOfMemoryError:
        out = dict(status='oom')
    clean()
    return dict(mode=mode,n=n,lanes=lanes,**out)


def near_peak(rows,ratio):
    ok = [r for r in rows if r['status']=='ok']
    require(bool(ok),'No safe pilot')
    best = max(r['samples_s'] for r in ok)
    return min(r['n'] for r in ok if r['samples_s']>=ratio*best)


def winners(results):
    speeds = {}
    for mode in {r['mode'] for r in results}:
        rows = [r for r in results if r['mode']==mode]
        if all(r['status']=='ok' for r in rows):
            speeds[mode] = statistics.median(r['samples_s'] for r in rows)
    require('pack' in speeds and LEGACY in speeds and 'flat' in speeds,'Reference pilot failed')
    # Do not deploy a different batch on the strength of a throughput-only measurement.
    def best(options):
        return max((m for m in options if m in speeds),key=speeds.get)
    return best(MODES),best(('flat','graph'))


def run(s):
    if s.device!='cuda':
        return run_modes(s)
    # Keep all experimental captures in one short-lived process. Even a failed
    # capture_end must not leave the real training process on an invalid stream.
    from graph_probe import isolated
    result = isolated(s)
    if 'rejection' not in result:
        return result['pilot']
    progress('CUDA Graph excluded after CUDA 906. Restarting all eager probes. See graph_rejected.log')
    return run_modes(s,result['rejection'])


def run_modes(s,rejection=None):
    mats = [source(s,m)[0] for m in NAMES[:max(1,min(4,max(s.cfg['lanes'])))]]
    checks = {mode:audit(s,mats[0],mode) for mode in ('pack','fused','flat')}
    if s.device=='cuda':
        checks['graph'] = rejection if rejection is not None else audit(s,mats[0],'graph')
        clean()
    modes = [LEGACY]+[m for m,v in checks.items() if isinstance(v,list)]
    cfg = s.cfg
    n = cfg['batches'][0]
    results = []
    for i in range(cfg['rounds']):
        order = modes if i==0 else modes[::-1] if i==1 else modes[2:]+modes[:2]
        results.extend(attempt(s,mats,m,n) for m in order)
    rng = {r['rng'][0] for r in results if 'rng' in r}
    require(len(rng)==1,'Benchmark stream changed')
    engine,multi = winners(results)
    sweep = []
    for b in cfg['batches']:
        sweep.append(attempt(s,mats,engine,b))
        if sweep[-1]['status']!='ok':
            break
    batch = near_peak(sweep,cfg['margin'])
    lanes = []
    for count in cfg['lanes']:
        lanes.append(attempt(s,mats,multi,n,count))
        if lanes[-1]['status']!='ok':
            break
    progress(f'locked main {engine} at {n}, batch probe {batch}, multi {multi}')
    return dict(checks=checks,core=results,sweep=sweep,lanes=lanes,engine=engine,batch=batch,multi=multi)
