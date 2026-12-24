"""Continue both affine B0 chains from one L3 trajectory with a single L11 Adam clock."""
import math
import torch

from plan004 import (B0, WORK, c, digest, f2, fit, k, net, path_of, progress, require, uv_id)


def checkpoint_pause():
    if (WORK/'pause').exists():
        raise KeyboardInterrupt('Saved a training checkpoint. Reissue the same command to resume.')


def new(s,name,arm,x):
    j = fit.trajectory(s,x.mat,arm,0,digest([s.key,name,arm,x.ids]))
    if not s.smoke and arm==B0:
        require(j.initial==s.refs[name]['initial'],'B0 initialization differs from LF2-003')
    return j


def preflight(s,name,x):
    """Catch a mismatched original environment before any long training run."""
    j = new(s,name,B0,x)
    require(j.dims[0,0]==s.p['side'],'Wrong full-resolution allocation')
    if not s.smoke:
        cfg = s.cfg
        gen = torch.Generator(device=s.device).manual_seed(cfg['stream'])
        for _ in range(cfg['save_every']):
            torch.rand((cfg['batch'],2),device=s.device,generator=gen)
        require(uv_id(gen.get_state())==s.refs[name]['streams'][str(cfg['save_every'])],
                'LF2-002 CUDA continuation generator mismatch')


def warm(s,name,arm,x):
    path = path_of(s,name,arm,0)
    path.parent.mkdir(parents=True,exist_ok=True)
    cfg = s.cfg
    k.reset(s.device)
    j = new(s,name,arm,x)
    if path.exists():
        j.load(path)
        require(0<j.step<=cfg['warm'] and j.trace[-1]['step']==j.step,'Bad L3 resume')
    while j.step<cfg['warm']:
        end = min(j.step+cfg['save_every'],cfg['warm'])
        start = k.start(s.device)
        loss = k.advance(j,end,'original',lambda i,e:progress(
            f'{name}/{arm} L3 {i}/{cfg["warm"]} loss={e:.6g}'))
        dt = k.start(s.device)-start
        require(math.isfinite(loss),'L3 diverged')
        j.trace.append(dict(step=end,seconds=dt,loss=loss,stream=k.fingerprint(j),memory=k.memory(s.device)))
        j.save(path)
        checkpoint_pause()
    return dict(step=0,initial=j.initial,sha=net.file_sha(path),trace=j.trace,
                common=j.common_hash,indices=j.index_hash)


def restore(s,name,arm,x,record):
    path = path_of(s,name,arm,record['step'])
    require(net.file_sha(path)==record['sha'],'Wrong floating checkpoint '+str(path))
    j = new(s,name,arm,x)
    state = torch.load(path,map_location='cpu',weights_only=True)
    if record['step']==0:
        require(state['identity']==j.identity and state['step']==s.cfg['warm'],'Bad L3 checkpoint')
    else:
        require(state['step']==record['step'] and state['token']==record['token'],'Bad L11 checkpoint')
    j.model.load_state_dict(state['model'])
    return j


def parameters(j):
    layers = dict(zip(j.dims,j.model.grids,strict=True))
    active = [v for key,v in layers.items() if c.active(key)]
    require(len(active)==11,'B0 must update six main and five auxiliary maps')
    return layers,active


def advance(j,arm,x,cfg,gen,opt,layers,active,sampler,i):
    # Same sampler, target, Adam reset and schedule as fit002.train_step. NPOT
    # feature maps use their own true dimensions, never the source tap masks.
    stop = cfg['joint_at']
    uv = torch.rand((cfg['batch'],2),device=j.device,generator=gen)
    ratio = cfg['lr_end']+(1-cfg['lr_end'])*.5*(1+math.cos(math.pi*i/max(1,stop-1)))
    for group,rate in zip(opt.param_groups,(cfg['lr_grid'],cfg['lr_head']),strict=True):
        group['lr'] = rate*ratio
    opt.zero_grad(set_to_none=True)
    taps = sampler.taps(uv)
    phys = net.sample(x.bank,taps)
    mids = .5*(phys[1:]+phys[:-1])
    paired = torch.stack((phys[:-1],mids),1).flatten(0,1)
    truth = f2.physical_to_raw_tensor(torch.cat((paired,phys[-1:])),x.mat)
    head = j.model.head
    raw = c.endpoints(arm,layers,head,uv)
    loss = f2.l11(raw,truth,x.mat,0.)
    if i in (0,stop-1):
        with torch.no_grad():
            probes = uv[:64]
            direct = torch.stack([c.ref.sample_gt_lod(x.physical,probes,r/2,x.mat) for r in range(11)])
            torch.testing.assert_close(truth[:,:len(probes)],direct,rtol=1e-5,atol=2e-6)
            effective = j.model._effective_grids()
            orig = torch.stack([j.model.decode_integer_lod_raw(probes,r,eff_grids=effective) for r in range(6)])
            torch.testing.assert_close(raw[:,:len(probes)],orig,atol=2.e-6,rtol=1.e-5)
    loss.backward()
    if i==0:
        require(all(v.grad is not None and v.grad.abs().max()>0 for v in [*active,*head.parameters()]),
                'Incomplete B0 gradients')
    opt.step()
    with torch.no_grad():
        torch._foreach_clamp_min_(active,-f2.LIMIT)
        torch._foreach_clamp_max_(active,f2.LIMIT)
    return loss.detach()


def continuation(s,name,arm,x,prior,goal):
    cfg = s.cfg
    start = prior['step']
    require(cfg['starts'].index(start)+1==cfg['starts'].index(goal),'Nonadjacent checkpoints')
    token = digest([s.key,name,arm,prior['sha'],goal])
    path = path_of(s,name,arm,goal)
    k.reset(s.device)
    j = restore(s,name,arm,x,prior)
    layers,active = parameters(j)
    opt = torch.optim.Adam([dict(params=active,lr=cfg['lr_grid']),
                            dict(params=list(j.model.head.parameters()),lr=cfg['lr_head'])],
                           eps=cfg['eps'],fused=s.device=='cuda')
    gen = torch.Generator(device=s.device).manual_seed(cfg['stream'])
    # Only the source-pyramid tap generator is used from this module.
    sampler = net.Teacher('xr2',s.p['side']).to(s.device)
    step,trace = start,[]
    if path.exists() or start:
        resume = path.exists()
        state = f2.load_state(path if resume else path_of(s,name,arm,start),token if resume else prior['token'])
        step = state['step']
        if resume:
            trace = state['trace']
            require(start<step<=goal and trace[-1]['step']==step,'Bad continuation resume')
            j.model.load_state_dict(state['model'])
        else:
            require(step==start,'Wrong predecessor')
        opt.load_state_dict(state['opt'])
        gen.set_state(state['gen'])
        del state
    while step<goal:
        end = min(step+cfg['save_every'],goal)
        t = k.start(s.device)
        for i in range(step,end):
            loss = advance(j,arm,x,cfg,gen,opt,layers,active,sampler,i)
            if (i+1)%cfg['log_every']==0:
                progress(f'{name}/{arm} L11 {i+1}/{cfg["joint_at"]} loss={float(loss):.7g}')
        dt = k.start(s.device)-t
        step = end
        stream = uv_id(gen.get_state())
        require(math.isfinite(float(loss)) and (s.smoke or stream==s.refs[name]['streams'][str(end)]),
                'Nonfinite loss or sampling drift from XR2')
        trace.append(dict(step=end,loss=float(loss),seconds=dt,stream=stream,memory=k.memory(s.device)))
        f2.atomic_pt(path,dict(token=token,step=end,model=j.model.state_dict(),
                              gen=gen.get_state(),opt=opt.state_dict(),trace=trace))
        checkpoint_pause()
    return dict(step=step,token=token,sha=net.file_sha(path),trace=trace)
