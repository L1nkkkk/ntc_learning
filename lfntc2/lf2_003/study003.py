"""Resumable execution. All validation decisions are sealed before the first native readback."""
import gc
import time
import numpy as np
import torch

from plan003 import (ARM, B0, METHODS, MODES, WORK, arms, c, pc, fit, ev, atomic, digest,
                     held_uv, k, old, p9, products, progress, read, require, save, select_final,
                     select_start, sha, source, tag)
import codec003 as codec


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
    products = {}
    for name,units in rows.items():
        products[name] = {'b0':units['b0']['model']}
        for a,row in units.items():
            if a!='b0':
                for mode in MODES:
                    products[name][a+'-'+mode] = row['outputs'][mode]['model']
    return products


def regional_labels(decision):
    return {'b0','s0-alc',decision['start']['chosen']+'-alc','joint-alc','delta-alc',
            'self-alc','base_t-alc','large_t-alc'}


def program(p,arm):
    return ev.shader26.compute(arm,(p['codec']['probes']+p['lf3']['wrap'])*41)


@torch.no_grad()
def native(s,label,model,x,levels,decision):
    # Same frozen EXP-026 shader and comparator as TRAIN-008. Use a fresh reserved pool,
    # then additional seam probes in the same dispatch. Only the former enters PSNR.
    v = p9.view(s,label)
    arm = B0 if label=='b0' else ARM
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
    shader = program(s.p,arm)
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
    if not s.smoke and label in regional_labels(decision):
        regions = ev.spatial_errors(uv[:n],torch.from_numpy(values[:,:n].copy()).to(s.device),truth[:,:n])
    return dict(model=model['id'],values=sha(values.tobytes()),gpu=result['gpu'],binding=binding,
                lods=scores,seams=check,regions=regions)


def encode(s,rows,decision=None):
    for name in s.cfg['names']:
        x = source(s,name)
        ctx = codec.context(s,name,x)
        ids = ctx[-1]
        row = rows[name]
        if decision is None:
            for step in s.cfg['starts']:
                a = tag(step)
                row[a] = unit(s,f'A/{name}/{a}',[s.refs[name],ids],
                              lambda:codec.run_xr2(s,name,a,a,x,ctx))
            row['b0'] = unit(s,f'A/{name}/b0',[s.refs[name],ids],lambda:codec.run_b0(s,name,x,ctx))
        else:
            start = decision['chosen']
            for a in METHODS:
                row[a] = unit(s,f'BC/{name}/{a}',[s.refs[name],ids,decision],
                              lambda:codec.run_xr2(s,name,start,a,x,ctx))
        del ctx,x


def run(s):
    rows = {n:{} for n in s.cfg['names']}
    encode(s,rows)
    start = select_start(s.p,rows)
    lock(s,'start',start,rows)
    progress('Common XR2 checkpoint '+start['chosen'])
    encode(s,rows,start)
    decision = select_final(s.p,rows)
    require(decision['start']==start,'Validation selection drift')
    token = digest(lock(s,'final',decision,rows))
    by_name = models(rows)
    results = {}
    for name in s.cfg['names']:
        x = source(s,name)
        levels = old.source(s,name)[1]
        results[name] = {}
        for i,label in enumerate(products(s.p),1):
            model = by_name[name][label]
            progress(f'Vulkan {name} {i}/{len(products(s.p))}')
            results[name][label] = unit(s,f'V/{name}/{label}',[token,model],
                lambda:native(s,label,model,x,levels,decision))
    return dict(refs=s.refs,training=rows,decision=decision,native=results)
