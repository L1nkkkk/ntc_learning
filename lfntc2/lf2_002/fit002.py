"""Train the teacher. No quantization, rendering or student distillation in this experiment."""
import gc
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from plan002 import (old, net, k, Engine, codec, WORK, progress, digest, sha, read, save, require,
                     source, metadata, arms, select, challenger)
from ntc_lab.exp008_infra import physical_to_raw_tensor
from quality import loss as l11

LIMIT = 127.5 / 256


def atomic_pt(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.part')
    torch.save(data, tmp)
    tmp.replace(path)


def load_state(path, token):
    state = torch.load(path, map_location='cpu', weights_only=True)
    require(state['token'] == token, 'Unrelated state '+str(path))
    return state


def headline(s, label, step, stop):
    save(WORK/'current.json', dict(session=s.key, smoke=s.smoke, unit=label, step=step,
                                  stop=stop, updated=time.time()))


def pause_if_requested():
    if (WORK/'pause').exists():
        raise KeyboardInterrupt('Paused at a safe boundary. Use the same command to resume.')


def peak(a, b):
    if not b:
        return {}
    return {key:(min if key=='free' else max)(a.get(key,value), value) for key,value in b.items()}


def summary(errors):
    # Preserve the per-channel MSE so aggregate PSNR and LOD subsets can be recomputed.
    mse = np.array(errors, dtype='f8').mean(axis=-1)
    require(mse.shape==(41,) and np.isfinite(mse).all() and np.min(mse)>=0, 'Bad channel MSE')
    db = -10*np.log10(np.maximum(mse,1e-12))
    spans = [float(db[i+1:i+8].mean()) for i in range(0,40,8)]
    return dict(q35=float(np.mean(spans)), mid14=float(np.mean(spans[1:3])), spans=spans,
                lod0=float(db[0]), lod2=float(db[16]), endpoints=db[::8].tolist(),
                l11=float(.2*mse[0]+.4*mse[::8].mean()+.4*mse[4::8].mean()))


@torch.no_grad()
def targets(x, uv):
    return torch.stack([codec.ref.sample_gt_lod(x.physical, uv, i/8, x.mat) for i in range(41)])


@torch.no_grad()
def measure(model, uv, truth):
    raw = torch.cat([model.endpoints(p) for p in uv.split(4096)], dim=1)
    out = torch.stack([net.mix(raw, i/8) for i in range(41)])
    errors = (out-truth).square().double().mean(dim=1).tolist()
    def normals(z):
        return F.normalize(z[...,3:6]*2-1, dim=-1, eps=1e-6)
    cos = (normals(out)*normals(truth)).sum(-1).clamp(-1,1)
    angles = torch.rad2deg(torch.acos(cos))
    return dict(**summary(errors), mse9=errors, normal_mean=angles.mean(1).tolist(),
                normal_p95=torch.quantile(angles,.95,dim=1).tolist())


def objective(model, x, uv):
    # The same taps serve the teacher features and the exact physical-space targets.
    taps = model.taps(uv)
    phys = net.sample(x.bank, taps)
    mids = .5*(phys[1:]+phys[:-1])
    points = torch.stack((phys[:-1],mids),1).flatten(0,1)
    truth = physical_to_raw_tensor(torch.cat((points,phys[-1:])), x.mat)
    raw = model.decode(net.sample(model.bank, taps))
    return l11(raw, truth, x.mat, 0.)


def describe(s, label, track, stop, duration):
    step = track['step']
    headline(s,label,step,stop)
    progress(f'{label} {step}/{stop} loss={track["loss"]:.7g} '
             f'compute={track["seconds"]:.1f}s last_chunk={duration:.2f}s '
             f'ETA_this_model={(stop-step)*track["seconds"]/step:.0f}s')


def warm(s, part, name, x, folder):
    """One LF2-001 L3 start per source. All arms receive the same copied tensors."""
    label = f'{part}/{name}/warm'
    path, done = folder/'warm.pt', folder/'warm.json'
    token = digest([s.key,label,x.ids])
    cfg = s.cfg[part]
    if done.exists():
        record = read(done)
        require(record['token']==token and record['sha']==net.file_sha(path), 'Changed XR2 start')
        return load_state(path, token), record
    stop = cfg['warm']
    headline(s,label,0,stop)
    progress('Shared XR2 start '+label)
    j = old.new(x.args,x.mat,s.cfg['seed'],token)
    resume = folder/'warm_resume.pt'
    if resume.exists():
        j.load(resume)
        require(0 < j.step <= stop and j.trace[-1]['step']==j.step,'Invalid warm resume')
        progress(f'Resume {label} at {j.step}')
    method = 'flat' if s.device=='cuda' else 'pack'
    engine = Engine([j],method)
    k.reset(s.device)
    while j.step < stop:
        end = min(stop,j.step+s.cfg['save_every'])
        start = k.start(s.device)
        while j.step < end:
            loss = engine.step()
            if j.step%s.cfg['log_every']==0:
                progress(f'{label} {j.step}/{stop} loss={float(loss):.7g}')
        dt = k.start(s.device)-start
        require(math.isfinite(float(loss)), 'Non-finite warm loss')
        j.trace.append(dict(step=j.step,loss=float(loss),seconds=dt,stream=k.fingerprint(j),
                            memory=k.memory(s.device)))
        j.save(resume)
        headline(s,label,j.step,stop)
        progress(f'Saved {label} {j.step}/{stop}')
        pause_if_requested()
    state = dict(token=token, bank=torch.cat([g.detach().reshape(-1,4).cpu()
                                            for g in list(j.model.grids)[:6]]),
                 head={n:p.detach().cpu().clone() for n,p in j.model.head.named_parameters()})
    atomic_pt(path,state)
    record = dict(token=token,sha=net.file_sha(path),initial=j.initial,method=method,trace=j.trace)
    save(done,record)
    resume.unlink(missing_ok=True)
    return state, record


def optimizer(model, cfg):
    groups = [dict(params=[model.bank],lr=cfg['lr_grid']),
              dict(params=[p for p in model.parameters() if p is not model.bank],lr=cfg['lr_head'])]
    return torch.optim.Adam(groups,eps=cfg['eps'],fused=model.bank.is_cuda)


def train_step(model, opt, x, gen, cfg, batch, i, stop):
    uv = torch.rand((batch,2), device=model.bank.device, generator=gen)
    ratio = cfg['lr_end']+(1-cfg['lr_end'])*.5*(1+math.cos(math.pi*i/max(1,stop-1)))
    for group,lr in zip(opt.param_groups,(cfg['lr_grid'],cfg['lr_head'])):
        group['lr'] = lr*ratio
    opt.zero_grad(set_to_none=True)
    loss = objective(model,x,uv)
    loss.backward()
    opt.step()
    with torch.no_grad():
        model.bank.clamp_(-LIMIT,LIMIT)
    return loss.detach()


def checkpoint(path, tag, model, opt, gen, row):
    atomic_pt(path,dict(token=tag,state=model.state_dict(),optimizer=opt.state_dict(),
                        stream=gen.get_state(),row=row))


def resume(path, tag, model, opt, gen):
    ck = load_state(path,tag)
    model.load_state_dict(ck['state'])
    opt.load_state_dict(ck['optimizer'])
    gen.set_state(ck['stream'])
    return ck['row']


def score_file(path, row):
    require(path.is_file() and path.stat().st_size==row['bytes'] and
            net.file_sha(path)==row['sha'], 'Missing or modified teacher '+str(path))


def locations(folder, step):
    return folder/f'step{step}.pt'


@torch.no_grad()
def export(s, part, name, model, folder, step, x):
    path = locations(folder,step)
    info = metadata(s.key,part,name,model.arch,step,model.side,x.ids)
    atomic_pt(path,dict(info=info,state={n:t.cpu() for n,t in model.state_dict().items()}))
    file = dict(sha=net.file_sha(path),bytes=path.stat().st_size)
    other = net.load_teacher(path,s.device,file['sha'])
    require(other.info==info,'Teacher metadata readback')
    # Cross-check the public, LOD-vector reader with the training model before archiving.
    u = x.val[:128]
    lod = torch.linspace(0,5,len(u),device=s.device)
    err = float((model(u,lod)-other(u,lod)).abs().max())
    require(err<=1e-6, 'Teacher export round trip')
    return dict(**file,reload_max=err)


def train(s, part, name, arch, x, folder, base, ref, warm_id):
    label = f'{part}/{name}/{arch}'
    tag = digest([s.key,label,x.ids,warm_id])
    cfg = s.cfg[part]
    stop = cfg['knots'][-1]
    dest, point = folder/'record.json', folder/'resume.pt'
    if dest.exists():
        record = read(dest)
        require(record['receipt']==digest([tag,record['row']]), 'Unrelated model cache '+label)
        for e in record['row']['curve']:
            if 'file' in e:
                score_file(locations(folder,e['step']),e['file'])
        progress('Verified cached '+label)
        return record['row']
    pause_if_requested()
    headline(s,label,0,stop)
    progress('Start '+label)
    k.reset(s.device)
    model = net.Teacher(arch,cfg['side']).to(s.device)
    model.initialize(base['bank'],base['head'],s.cfg['init'])
    with torch.no_grad():
        delta = (model.endpoints(x.val[:128])-ref).abs().max().item()
        require(delta < 2e-5,'Different initial prediction '+label)
    opt = optimizer(model,s.cfg)
    gen = torch.Generator(device=s.device).manual_seed(s.cfg['stream'])
    row = dict(step=0,seconds=0.,validation_s=0.,init_max=delta,memory={},curve=[],trace=[],
               parameters=sum(p.numel() for p in model.parameters()))
    if point.exists():
        row = resume(point,tag,model,opt,gen)
        require(0<row['step']<=stop, 'Bad checkpoint step')
        for e in row['curve']:
            if 'file' in e:
                score_file(locations(folder,e['step']),e['file'])
        progress(f'Resume {label} at {row["step"]}')
    while row['step']<stop:
        prev = row['step']
        end = min(prev+s.cfg['save_every'],next(i for i in cfg['knots'] if i>prev))
        start = k.start(s.device)
        for i in range(prev,end):
            loss = train_step(model,opt,x,gen,s.cfg,cfg['batch'],i,stop)
            if (i+1)%s.cfg['log_every']==0 and i+1<end:
                progress(f'{label} {i+1}/{stop} loss={float(loss):.7g}')
        dt = k.start(s.device)-start
        value = float(loss)
        require(math.isfinite(value), 'Non-finite training loss '+label)
        row.update(step=end,loss=value,seconds=row['seconds']+dt,memory=peak(row['memory'],k.memory(s.device)))
        row['trace'].append(dict(step=end,loss=value,seconds=dt,stream=sha(gen.get_state().cpu().numpy().tobytes())))
        if end in cfg['knots']:
            start = k.start(s.device)
            with torch.no_grad():
                q = measure(model,x.val,x.target)
            event = dict(step=end,validation=q)
            if part=='main' or end==stop:
                event['file'] = export(s,part,name,model,folder,end,x)
            row['validation_s'] += k.start(s.device)-start
            row['curve'].append(event)
            progress(f'{label} validation {end} Q35={q["q35"]:.4f} mid14={q["mid14"]:.4f} LOD2={q["lod2"]:.4f}')
        checkpoint(point,tag,model,opt,gen,row)
        describe(s,label,row,stop,dt)
        pause_if_requested()
    save(dest,dict(row=row,receipt=digest([tag,row])))
    point.unlink(missing_ok=True)
    return row


def material(s, part, name, choice):
    folder = s.path/part/name
    folder.mkdir(parents=True, exist_ok=True)
    x = source(s,part,name)
    base, start = warm(s,part,name,x,folder)
    x.target = targets(x,x.val)
    with torch.no_grad():
        initial = net.Teacher('xr2',s.cfg[part]['side']).to(s.device)
        initial.initialize(base['bank'],base['head'],0)
        ref = initial.endpoints(x.val[:128])
        reference = measure(initial,x.val,x.target)
        del initial
    models = {}
    for arch in arms(part,choice):
        models[arch] = train(s,part,name,arch,x,folder/arch,base,ref,start['sha'])
        gc.collect()
    out = dict(ids=x.ids,warm=start,reference=reference,models=models)
    if part=='main':
        out['selection'] = select(models)
    return out


def holdout(s,name,row):
    """Load the selected files only after every 1K validation decision has been locked."""
    x = source(s,'main',name)
    require(row['ids']==x.ids,'Changed evaluation source')
    truth = targets(x,x.reserve)
    scores = {}
    for arch,step in row['selection']['steps'].items():
        event = next(e for e in row['models'][arch]['curve'] if e['step']==step)
        path = locations(s.path/'main'/name/arch,step)
        model = net.load_teacher(path,s.device,event['file']['sha'])
        scores[arch] = dict(step=step,sha=event['file']['sha'],metrics=measure(model,x.reserve,truth))
        del model
    return scores


def study(s):
    results = {}
    choice = None
    for part in ('screen','main'):
        stage = results[part] = {}
        for name in s.cfg[part]['names']:
            pause_if_requested()
            stage[name] = material(s,part,name,choice)
        if part=='screen':
            choice = results['challenger'] = challenger(stage)
            progress('Advance base, XR2 and '+choice['arm'])
    lock = {n:v['selection'] for n,v in results['main'].items()}
    lock_file = s.path/'choices.json'
    if lock_file.exists():
        require(read(lock_file)==lock,'Changed selection after lock')
    save(lock_file,lock)
    for name,row in results['main'].items():
        pause_if_requested()
        headline(s,'reserved/'+name,0,1)
        progress('Read selected models on reserved UVs '+name)
        row['holdout'] = holdout(s,name,row)
    return results
