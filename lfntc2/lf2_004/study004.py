"""Foreground, resumable B0 trajectories and individual Vulkan readbacks."""
import gc
import time
import numpy as np
import torch

from plan004 import (ARMS, B0, WORK, atomic, branches, c, context, decision, digest, ev, fit,
                     held_uv, k, label, net, old, p9, path_of, pc, prefix, products, progress,
                     read, require, save, sha, source, st3, tag, validation_score)
import train004
import codec004


def headline(s,label):
    save(WORK/'current.json',dict(session=s.key,smoke=s.smoke,unit=label,at=time.time()))


def unit(s,label,inputs,fn):
    token = digest([s.key,label,inputs])
    path = s.path/'units'/(label+'.json')
    headline(s,label)
    if (WORK/'pause').exists():
        raise KeyboardInterrupt('Safe pause before '+label+'. Reissue the same command to resume.')
    if path.exists():
        row = read(path)
        require(row['receipt']==digest([token,row['data']]),'Corrupt unit '+label)
        progress('Reused '+label)
        return row['data']
    gc.collect()
    t = k.start(s.device)
    progress('Starting '+label)
    data = fn()
    save(path,dict(receipt=digest([token,data]),data=data))
    progress(f'Saved {label} in {k.start(s.device)-t:.1f}s')
    return data


def lock(s,name,decision,rows):
    path = s.path/(name+'.json')
    obj = dict(session=s.key,inputs=digest(rows),decision=decision)
    if path.exists():
        require(read(path)==obj,'Changed locked '+name)
    else:
        save(path,obj)
    progress(f'Locked {name} before evaluation')
    return obj


def models(rows):
    return {n:{label(arm,a+'-'+mode):out['model'] for arm,record in cases.items()
               for a,item in record['enc'].items() for mode,out in item['outputs'].items()}
            for n,cases in rows.items()}


@torch.no_grad()
def native(s,arm,product,model,x,levels):
    # Match the LF2-003 holdout exactly. The additional seam probes only check correctness.
    v = p9.view(s,label(arm,product))
    folder = fit.folder(v,model['key'])
    blocks,head = ev.restore(v,model)
    fresh,seam = held_uv(s.p)
    uv = torch.cat((fresh,seam))
    n = len(fresh)
    pts = np.zeros((41,len(uv),4),'<f4')
    pts[:,:,:2] = uv.numpy()
    pts[:,:,2] = np.arange(41)[:,None]/8
    file = folder/'points.f32'
    atomic(file,pts.tobytes()+bytes(s.width*s.height*4))
    packed = ev.shader26.pack(arm,(folder/'weights.fp16').read_bytes()).tobytes()
    atomic(folder/'packed.f32',packed)
    shader = st3.program(s.p,arm)
    files = fit.m.model_files(folder,model['arch'],model['grid'])
    config = dict(arch=arm,packed=(folder/'packed.f32').as_posix(),shader=shader)
    request = dict(points=file.as_posix(),count=41*len(uv),orders=[],warm=0,patterns=15,
                   chains={arm:files['chains']},arms={arm:config})
    result = v.godot(pc.HERE/'measure26.gd',folder,request)
    binding = result['arms'][arm]
    require(binding['packed_sha']==sha(packed) and binding['shader_sha']==sha(shader.encode())
            and binding['spirv']==sha((folder/(arm+'.spv')).read_bytes()) and not result['timings'],
            'Shader bindings')
    values = np.fromfile(folder/(arm+'.f32'),'<f4').reshape(41,len(uv),9)
    uv = uv.to(s.device)
    truth = torch.stack([c.ref.sample_gt_lod(x.physical,uv,i/8,x.mat) for i in range(41)])
    decoded = c.unpack(blocks,fit.sizes(model['arch'],model['grid']),s.device)
    def compare(ix):
        ctx = x.mat,levels,uv[ix],truth[:,ix],None,None
        return ev.bench26.compare(arm,ctx,decoded,head,values[:,ix].copy())
    scores = compare(slice(n))
    wrap = compare(slice(n,None))
    check = [[r['mae'],r['p99'],r['peak']] for r in wrap]
    regions = {}
    if not s.smoke:
        regions = ev.spatial_errors(uv[:n],torch.from_numpy(values[:,:n].copy()).to(s.device),truth[:,:n])
    return dict(model=model['id'],values=sha(values.tobytes()),gpu=result['gpu'],binding=binding,
                lods=scores,seams=check,regions=regions)


def train(s,n,arm,x,ids):
    loc = n+'/'+prefix(arm)
    checkpoints = {}
    for i,step in enumerate(s.cfg['starts']):
        last = checkpoints[s.cfg['starts'][i-1]] if i else None
        record = unit(s,'fit/'+loc+'/'+tag(step),[x.ids,ids,last],
            lambda:train004.continuation(s,n,arm,x,last,step) if i else train004.warm(s,n,arm,x))
        require(net.file_sha(path_of(s,n,arm,step))==record['sha'],'Damaged training checkpoint')
        checkpoints[step] = record
    return {tag(t):r for t,r in checkpoints.items()}


def anchor(ref,record,tol):
    # The original 3k B0 is a reproducibility sentinel, not a model selection signal.
    new = validation_score([r['mse_channel'] for r in record['lods']])
    old_score = validation_score(ref['mse'])
    delta = [a-b for a,b in zip(new,old_score,strict=True)]
    require(max(map(abs,delta))<=tol,'Replayed 3k B0 quality drift '+str(delta))
    return dict(model_equal=record['model']==ref['id'],values_equal=record['values']==ref['values'],
                delta=delta)


def run(s):
    rows = {}
    for n in s.cfg['names']:
        x = source(s,n)
        ctx = context(s,n,x)
        ids = ctx[-1]
        rows[n] = {}
        for arm in ARMS:
            loc = n+'/'+prefix(arm)
            states = train(s,n,arm,x,ids)
            enc = {}
            for a in branches(s.cfg):
                state = states[tag(s.cfg['joint_at']) if a=='joint' else a]
                enc[a] = unit(s,'bc7/'+loc+'/'+a,[ids,state],
                              lambda:codec004.encode(s,n,arm,x,ctx,a,state))
            rows[n][arm] = dict(inputs=ids,states=states,enc=enc)
        del x,ctx
    fixed = decision(s.cfg,rows)
    token = digest(lock(s,'validation',fixed,rows))
    index = models(rows)
    results,checks = {},{}
    total = sum(len(items) for items in index.values())
    completed = 0
    for n in s.cfg['names']:
        x = source(s,n)
        levels = old.source(s,n)[1]
        results[n] = {}
        for arm in ARMS:
            for product in products(s.cfg):
                key = label(arm,product)
                completed += 1
                progress(f'Vulkan {completed}/{total} {n}/{key}')
                model = index[n][key]
                result = unit(s,'vk/'+n+'/'+key,[token,model],
                              lambda:native(s,arm,product,model,x,levels))
                if not s.smoke and arm==B0 and product=='s0-pick':
                    checks[n] = anchor(s.refs[n]['anchor'],result,s.cfg['anchor_db'])
                    progress('LF2-003 anchor '+n+' '+str(checks[n]))
                results[n][key] = result
    return dict(refs=s.refs,training=rows,decision=fixed,native=results,anchors=checks)
