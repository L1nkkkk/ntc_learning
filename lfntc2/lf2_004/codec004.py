"""Real BC7 on both chains, frozen-head and joint candidates, one refit per policy."""
import copy
import math
import torch

from plan004 import (atomic, c, c9, digest, enc, ev, fit, grids, k, label, p9, pc, progress,
                     q1, require, save, sha, uv_id)
import layers004 as layers
import train004


def joint(s,arm,j,x,fast,initial,stream):
    opts = s.p['codec']
    codes = {a:c.Codes(blob,s.device) for a,blob in fast.items() if c.active(a)}
    decoded = c.unpack(fast,j.dims,s.device)
    require(len(codes)==11,'Incomplete joint update')
    for a,m in codes.items():
        require(m.pack()==fast[a] and torch.equal(c.crop(m,j.dims[a]),decoded[a]),'Bad QAT start')
    head = copy.deepcopy(initial).requires_grad_(True)
    opt = torch.optim.Adam([
        dict(params=[m.codes for m in codes.values()],lr=opts['lr_codes'],eps=opts['qat_eps']),
        dict(params=list(head.parameters()),lr=opts['lr_head'],eps=opts['refit_eps'])])
    trace = []
    for i,uv in enumerate(stream):
        opt.zero_grad(set_to_none=True)
        ratio = .55+.45*math.cos(math.pi*i/(opts['steps']-1))
        for group,lr in zip(opt.param_groups,(opts['lr_codes'],opts['lr_head']),strict=True):
            group['lr'] = lr*ratio
        with torch.no_grad():
            truth = torch.stack([c.ref.sample_gt_lod(x.physical,uv,r/2,j.mat) for r in range(11)])
        decoded.update({a:c.crop(m,j.dims[a]) for a,m in codes.items()})
        raw = c.endpoints(arm,decoded,head,uv)
        loss = q1.loss(raw,truth,j.mat,0.)
        loss.backward()
        opt.step()
        for m in codes.values():
            m.project()
        if i==0 or (i+1)%32==0 or i+1==len(stream):
            value = float(loss.detach())
            require(math.isfinite(value),'Nonfinite Joint loss')
            trace.append([i+1,value])
            progress(f'{arm} Joint {i+1}/{len(stream)} loss={value:.7g}')
    payload = {**fast,**{a:m.pack() for a,m in codes.items()}}
    return payload,head.deployed(),dict(uv=uv_id(stream),trace=trace)


def export(s,name,arm,product,j,blob,h,levels):
    # TRAIN-008 export assumes that only the literal b0_full has two chains.
    v = p9.view(s,label(arm,product))
    key = pc.key(0,name,arm)
    folder = fit.folder(v,key)
    spec = pc.budget(s.p,arm)
    data = b''.join(blob[a] for a in j.dims)
    fp = h.packed().numpy().tobytes()
    require(spec['arch']=='B0' and (len(data),len(fp))==(spec['bc7'],spec['fp16']),'Wrong budget')
    for i in (0,1):
        atomic(folder/f'chain{i}.bc7',b''.join(blob[a] for a in j.dims if a[0]==i))
    atomic(folder/'weights.fp16',fp)
    tail = fit.m.reference_files(folder/'tail',j.mat,levels,6)
    require(sum(r['size'] for r in tail)==spec['tail'],'Unexpected tail length')
    model = dict(**spec,key=key,identity=digest([s.train_key,key]),id=sha(data+fp),weights=sha(fp),
                 source=sha(j.mat.tensor.tobytes()),tail_hash=[t['sha256'] for t in tail],
                 layers=c9.layers(blob))
    save(folder/'model.json',model)
    ev.restore(v,model)
    return model


@torch.no_grad()
def measure(j,arm,g,h,data):
    uv,truth = data[2]
    mse = c.profile(arm,j.mat,g,h,uv,truth)
    pred = c.ref.apply_decoder_postprocess(c.endpoints(arm,g,h,uv)[0],j.mat)
    z = c.ref.metrics_from_preds(pred,truth[0],j.mat,c.ref.get_property_slices(j.mat))
    return dict(mse=mse,normal=z['normal_ang_p95'],**q1.summary(mse),
                pool_l11=float(c.loss(arm,g,h,j.mat,data[0]).mean()))


def encode(s,name,arm,x,ctx,branch,state):
    levels,data,cal,stream,ids = ctx
    pool,sel = data[:2]
    opts = s.p['codec']
    times = {}
    def timed(key,fn):
        start = k.start(s.device)
        result = fn()
        times[key] = k.start(s.device)-start
        return result
    k.reset(s.device)
    j = timed('restore',lambda:train004.restore(s,name,arm,x,state))
    h,g = j.model.head.deployed(),grids(j)
    def score(blob,head):
        return measure(j,arm,c.unpack(blob,j.dims,j.device),head,data)
    diag = dict(fp32=measure(j,arm,g,j.model.head,data),fp16=measure(j,arm,g,h,data))
    arrays = timed('uint8',lambda:enc.arrays_of(g))
    # Separate scalar quantization from the additional BC7 fitting loss.
    u8 = {key:torch.from_numpy(c.ref.uint8_to_feature_np(a)).to(j.device) for key,a in arrays.items()}
    diag['u8'] = measure(j,arm,u8,h,data)
    del u8
    # Serial mode supports 913, including all edge blocks. Compact mode assumes n%4==0.
    bank = timed('candidates',lambda:enc.candidates(arrays,j.dims,sel,'serial'))
    fast = bank['fast']
    diag['fast'] = score(fast,h)
    initial = sha(h.packed().numpy().tobytes())
    if branch=='joint':
        qat,h,trace = timed('qat',lambda:joint(s,arm,j,x,fast,h,stream))
    else:
        qat = timed('qat',lambda:c.qat(arm,j.mat,h,fast,j.dims,pool,opts))
        trace = None
    diag['direct'] = score(qat,h)
    selected,before,after = timed('select',lambda:c.select(
        arm,j.mat,h,dict(bank,qat_all=qat),j.dims,sel))
    tile,dense = timed('dense',lambda:layers.dense(j,h,g[0,0],fast[0,0],bank['rotate'][0,0]))
    options = dict(P=selected,Q=qat,F=fast,T={(0,0):tile})
    layered,info = timed('alc',lambda:layers.select(s.p,arm,j,h,cal,options))
    outputs = {}
    for mode,blob in [('pick',selected),('alc',layered)]:
        entry = dict(selected=score(blob,h))
        final,entry['refit'] = timed('refit_'+mode,lambda:c.refit(arm,j.mat,h,blob,j.dims,pool,opts))
        entry['final'] = score(blob,final)
        entry['model'] = timed('export_'+mode,lambda:export(
            s,name,arm,branch+'-'+mode,j,blob,final,levels))
        outputs[mode] = entry
    return dict(snapshot=state['sha'],initial=initial,trained=sha(h.packed().numpy().tobytes()),
                bank={a:c9.layers(v) for a,v in bank.items()},qat=c9.layers(qat),tile=sha(tile),
                trace=trace,diagnostics=diag,selection=[before,after],dense=dense,alc=info,
                outputs=outputs,seconds=times,memory=k.memory(s.device))
