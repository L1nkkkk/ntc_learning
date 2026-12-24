"""Matched XR2 joint QAT, real block selection, ALC and locked FP16 head refit."""
import copy
import math
import numpy as np
import torch

from plan003 import (ARM, B0, F0, METHODS, TEACHERS, alc, c, c9, digest, enc, ev, fit, grids, k,
                     load, old, p9, pc, progress, q1, require, sha, student, uv_id, held_uv)
import study008


def batches(p, device):
    """Same cell stream as LF2-001. Refresh within each cell, independently of teacher queries."""
    cfg, opts = p['lf3'], p['codec']
    cells = torch.Generator(device=device).manual_seed(opts['batch_seed'])
    jitter = torch.Generator(device=device).manual_seed(cfg['refresh'])
    side, size = opts['train_side'], opts['batch']
    out = []
    for _ in range(opts['steps']):
        ids = torch.randint(side*side,(size,),generator=cells,device=device)
        offset = torch.rand((size,2),generator=jitter,device=device)
        out.append((torch.stack([ids%side,ids//side],-1)+offset)/side)
    return torch.stack(out)


def disjoint(batches, pools):
    def bits(t):
        return t.detach().cpu().contiguous().numpy().reshape(-1,2).view('u8').ravel()
    uv = bits(batches)
    # Sampling with replacement allows repeats inside the QAT stream.
    require(not np.isin(uv,np.concatenate([bits(t) for t in pools])).any(), 'QAT overlaps protected UVs')


def context(s,name,x):
    mat,levels = old.source(s,name)
    for field,expected in s.refs[name]['ids'].items():
        require(x.ids[field]==expected, f'LF2-002 {name} {field} mismatch. Check original Python, '
                'PyTorch, assets and CPU environment. Do not re-create or substitute teacher files.')
    require(sha(mat.tensor.tobytes())==x.ids['source'],'Source reload mismatch '+name)
    data = enc.datasets(s,mat,levels)
    cal = alc.calibration(s.p,mat,levels,s.device,data)
    fresh,wrap = held_uv(s.p)
    fixed = [a[0] for a in data[:3]]+[cal[0],x.reserve,c.stratified(s.p['pca_side'],47028)]
    c.distinct(fresh,wrap,*fixed)
    c.distinct(wrap,*fixed[:4])
    if not s.smoke:
        require(data[3][2]==x.ids['val'] and data[3][4]==x.ids['reserve'], 'Changed validation UV')
    uv = batches(s.p,s.device)
    disjoint(uv, [fresh,wrap,*fixed[1:]])
    ids = dict(pools=data[3],cal=cal[2],fresh=uv_id(fresh),wrap=uv_id(wrap),stream=uv_id(uv))
    return levels, data, cal, uv, ids


@torch.no_grad()
def teach(model, uv):
    require(not any(p.requires_grad for p in model.parameters()),'Teacher must stay frozen')
    return torch.stack([model.endpoints(x) for x in uv])


@torch.no_grad()
def signal(raw, truth, teacher, mat):
    """Squared residual of adjacent-scale differences before each logged student update."""
    target = torch.diff(truth[::2],dim=0)
    def error(z):
        out = c.ref.apply_decoder_postprocess(z,mat)
        return float((torch.diff(out,dim=0)-target).square().mean())
    return dict(student=error(raw), teacher=error(teacher) if teacher is not None else None)


def distill(s, name, start, method, x, j, fast, head, uv):
    require(method in METHODS,'Invalid joint QAT arm')
    opts, cfg = s.p['codec'], s.p['lf3']
    key = start if method=='self' else TEACHERS.get(method)
    soft, source, load_s, query_s = None, None, 0., 0.
    if key:
        t = k.start(s.device)
        model = load(s,name,key)
        source = s.refs[name]['files'][key]['sha']
        t1 = k.start(s.device)
        soft = teach(model,uv)
        t2 = k.start(s.device)
        load_s, query_s = t1-t, t2-t1
        del model
    codes = {a:c.Codes(blob,s.device) for a,blob in fast.items() if c.active(a)}
    decoded = c.unpack(fast,j.dims,s.device)
    for a,m in codes.items():
        require(m.pack()==fast[a] and torch.equal(c.crop(m,j.dims[a]),decoded[a]),'Bad QAT start')
    h = copy.deepcopy(head).requires_grad_(True)
    optimizer = torch.optim.Adam([
        dict(params=[m.codes for m in codes.values()],lr=opts['lr_codes'],eps=opts['qat_eps']),
        dict(params=list(h.parameters()),lr=opts['lr_head'],eps=opts['refit_eps'])])
    scale = 0. if method=='joint' else cfg['delta']
    trace, residuals = [], []
    for i, points in enumerate(uv):
        optimizer.zero_grad(set_to_none=True)
        ratio = .55+.45*math.cos(math.pi*i/(opts['steps']-1))
        for g,lr in zip(optimizer.param_groups,(opts['lr_codes'],opts['lr_head']),strict=True):
            g['lr'] = lr*ratio
        with torch.no_grad():
            truth = torch.stack([c.ref.sample_gt_lod(x.physical,points,l/2,j.mat) for l in range(11)])
        decoded.update({a:c.crop(m,j.dims[a]) for a,m in codes.items()})
        raw = c.endpoints(ARM,decoded,h,points)
        teacher = soft[i] if soft is not None else None
        loss = q1.loss(raw,truth,j.mat,scale,teacher,cfg['mix'])
        loss.backward()
        optimizer.step()
        for m in codes.values():
            m.project()
        if i==0 or (i+1)%32==0 or i+1==opts['steps']:
            value = float(loss.detach())
            require(math.isfinite(value),'Divergent joint QAT')
            trace.append([i+1,value])
            residuals.append(signal(raw.detach(),truth,teacher,j.mat))
            progress(f'{name}/{method} QAT {i+1}/{len(uv)} loss={value:.7g}')
    payload = {**fast,**{a:m.pack() for a,m in codes.items()}}
    info = dict(key=key, teacher=source, load_s=load_s, query_s=query_s, scale=scale,
                mix=cfg['mix'] if key else 0., trace=trace, residuals=residuals, uv=uv_id(uv))
    return payload,h.deployed(),info


def export(s,name,label,j,blob,head,levels,arm=ARM):
    v = p9.view(s,label)
    model = ev.export(v,pc.key(0,name,arm),j,blob,head,levels)
    ev.restore(v,model)
    return model


def run_xr2(s,name,start,method,x,ctx):
    """One QAT run feeds both layer policies. No branch gets a second refit or a different seed."""
    levels, data, cal, uv, ids = ctx
    pool, sel, val, _ = data
    opts = s.p['codec']
    times = {}
    def timed(label,fn):
        t = k.start(s.device)
        out = fn()
        times[label] = k.start(s.device)-t
        return out
    k.reset(s.device)
    j,diff = timed('restore',lambda:student(s,name,x,start))
    h,g = j.model.head.deployed(),grids(j)
    def score(blob,head):
        return q1.measurement(j,c.unpack(blob,j.dims,j.device),head,data)
    diag = dict(fp32=q1.measurement(j,g,j.model.head,data), fp16=q1.measurement(j,g,h,data))
    if not s.smoke:
        require(abs(diag['fp32']['q35']-s.refs[name]['files'][start]['q35']) < .002,
                'XR2 validation drift before BC7 '+name+'/'+start)
    arrays = timed('uint8',lambda:enc.arrays_of(g))
    bank = timed('candidates',lambda:enc.candidates(arrays,j.dims,sel,'parallel'))
    fast = bank['fast']
    diag['fast'] = score(fast,h)
    initial = sha(h.packed().numpy().tobytes())
    if method==start:
        qat = timed('qat',lambda:c.qat(ARM,j.mat,h,fast,j.dims,pool,opts))
        trace = None
    else:
        qat,h,trace = timed('qat',lambda:distill(s,name,start,method,x,j,fast,h,uv))
    diag['direct'] = score(qat,h)
    selected,before,after = timed('select',lambda:c.select(ARM,j.mat,h,dict(bank,qat_all=qat),j.dims,sel))
    rotate = timed('rotate',lambda:c.encode(arrays[F0],'rotate'))
    tile,dense = timed('dense',lambda:alc.dense_f0(j,h,g[F0],fast[F0],rotate))
    options = dict(P=selected,Q=qat,F=fast,T={F0:tile})
    layered,decision = timed('alc',lambda:alc.select(s.p,j,h,cal,options))
    outputs = {}
    for mode,blob in [('pick',selected),('alc',layered)]:
        entry = dict(selected=score(blob,h))
        final,entry['refit'] = timed('refit_'+mode,lambda:enc.cached_refit(ARM,j.mat,h,blob,j.dims,pool,opts))
        entry['final'] = score(blob,final)
        entry['model'] = timed('export_'+mode,lambda:export(s,name,method+'-'+mode,j,blob,final,levels))
        outputs[mode] = entry
    return dict(start=start, snapshot=s.refs[name]['files'][start]['sha'], inputs=ids, transfer=diff,
                initial=initial, bank={k:c9.layers(v) for k,v in bank.items()}, qat=c9.layers(qat),
                tile=sha(tile), trained=sha(h.packed().numpy().tobytes()), trace=trace, diagnostics=diag,
                selection=[before,after], dense=dense, alc=decision, outputs=outputs,
                seconds=times, memory=k.memory(s.device))


def run_b0(s,name,x,ctx):
    """Regenerate the historical dual-chain recipe; evaluate only after all decisions are locked."""
    levels,data,_,_,ids = ctx
    config = study008.strategy('b0',s.p,{},None)
    k.reset(s.device)
    t = k.start(s.device)
    j = fit.trajectory(s,x.mat,B0,0,digest([s.key,'b0',name]))
    k.initialize(j,config['recipe'],s.p['pca_side'])
    loss = k.advance(j,config['steps'],config['mode'],
                     lambda i,e:progress(f'{name}/b0 {i}/{config["steps"]} loss={e:.7g}'))
    t1 = k.start(s.device)
    blob,h,diag = enc.deploy(s,j,B0,data,**config['plan'])
    t2 = k.start(s.device)
    model = export(s,name,'b0',j,blob,h,levels,B0)
    return dict(model=model,config=config,initial=j.initial,inputs=ids,details=diag,loss=loss,
                seconds=dict(train=t1-t,codec=t2-t1,export=k.start(s.device)-t2),memory=k.memory(s.device))
