"""Paired deployment on shared trajectories, then native checks and conditional from-source timing."""
from pathlib import Path
import copy
import gc
import time
import numpy as np
from protocol009 import (ARM, STARTS, LONG, TAGS, METHODS, WORK, digest, fit, grids, pc,
                         pairs, progress, read, require, save, sha, view)
from gates009 import key, config, lock, veto, schedule
import kernel008 as k
import encode008 as enc
import evaluate008 as ev
import scene26
import codec009


def unit(s,label,inputs,fn):
    path = s.path/'units'/(label+'.json')
    token = digest([s.key,label,inputs])
    save(WORK/'current.json',dict(stage=label,session=s.key,smoke=s.smoke))
    if path.exists():
        row = read(path)
        require(row['receipt']==digest([token,row['data']]),'Changed unit '+label)
        progress('Verified cache '+label)
        return row['data']
    progress('Starting '+label)
    result = fn()
    save(path,dict(receipt=digest([token,result]),data=result))
    return result


def floating(j):
    # Include all grids and unrounded head parameters. Hashing is outside timed training.
    return digest([sha(x.detach().contiguous().cpu().numpy().tobytes()) for x in j.model.parameters()])


def train(s,j,init,seed,name,goal):
    label = key(init,seed,name)
    point = s.path/'training'/label/'state.pt'
    point.parent.mkdir(parents=True,exist_ok=True)
    if point.exists():
        j.load(point)
        require(j.step<=goal and j.trace and j.trace[-1]['step']==j.step,'Wrong trajectory '+label)
        progress(f'{label}: restored Adam and RNG at {j.step}')
    else:
        require(goal==s.p['steps_short'],'Missing parent checkpoint')
        t = k.start(s.device)
        k.initialize(j,init,s.p['pca_side'])
        j.trace.append(dict(step=0,init_s=k.start(s.device)-t,initial=floating(j)))
    for stop in s.p['knots']:
        if not j.step<stop<=goal:
            continue
        k.reset(s.device)
        begin = k.start(s.device)
        end = k.advance(j,stop,'pack',lambda i,x:progress(f'{label} {i}/{goal} loss {x:.6g}'))
        elapsed = k.start(s.device)-begin
        j.trace.append(dict(step=stop,seconds=elapsed,loss=end,stream=k.fingerprint(j),
                            memory=k.memory(s.device),weights=floating(j)))
        j.save(point)
    require(j.step==goal and floating(j)==j.trace[-1]['weights'],'Wrong float endpoint')
    return copy.deepcopy(j.trace)


def shared(s,init,seed,name,long,parent):
    p = s.p
    mat,levels = fit.encode25.source(name,p['side'])
    data = enc.datasets(s,mat,levels)
    j = fit.trajectory(s,mat,ARM,seed,digest([s.key,init,seed,name]))
    trace = train(s,j,init,seed,name,p['steps_long' if long else 'steps_short'])
    if long:
        require(init=='random' and trace[:-1]==parent,'Long trajectory changed the short prefix')
    methods = ('base',) if long else METHODS
    before = codec009.measure(mat,grids(j),j.model.head,data[2])
    k.reset(s.device)
    products,record = codec009.deploy(s,j,levels,data,methods)
    peak = k.memory(s.device)
    require(floating(j)==trace[-1]['weights'],'Codec modified the training checkpoint')
    outputs = {}
    for method,(payload,head,summary) in products.items():
        tag = LONG if long else init+'-'+method
        model = ev.export(view(s,tag),pc.key(seed,name,ARM),j,payload,head,levels)
        outputs[tag] = dict(model=model,fit=summary)
    return dict(initial=j.initial,trace=trace,pools=data[3],before=before,codec=record,peak=peak,outputs=outputs)


def quality_matrix(s):
    runs,models = {},{}
    for seed,name in pairs(s.p):
        for init in (*STARTS,LONG):
            label = key(init,seed,name)
            long = init==LONG
            start = 'random' if long else init
            parent = runs[key('random',seed,name)]['trace'] if long else None
            row = unit(s,'encode/'+label,parent,lambda:shared(s,start,seed,name,long,parent))
            runs[label] = {x:v for x,v in row.items() if x!='outputs'}
            for tag,item in row['outputs'].items():
                ev.restore(view(s,tag),item['model'])
                models[key(tag,seed,name)] = item
    return runs,models


def native_checks(s,models,decision):
    result = {}
    for seed,name in pairs(s.p):
        mat,levels = fit.encode25.source(name,s.p['side'])
        for tag in (LONG,*TAGS):
            label = key(tag,seed,name)
            rec = models[label]['model']
            data = unit(s,'native/'+label,[decision,rec['id']],
                        lambda:ev.vulkan(view(s,tag),rec,mat,levels))
            result[label] = data
    return result


def isolated(s,idx,tag,seed,name):
    """Nothing in this call reuses checkpoints, training data, BC7 candidates or selected heads."""
    init,method,steps = config(s.p,tag)
    v = view(s,'timing/'+str(idx)+'/'+tag)
    gc.collect()
    k.reset(s.device)
    t0 = k.start(s.device)
    mat,levels = fit.encode25.source(name,s.p['side'])
    data = enc.datasets(s,mat,levels)
    j = fit.trajectory(s,mat,ARM,seed,digest([s.key,idx,tag,seed,name]))
    t1 = k.start(s.device)
    k.initialize(j,init,s.p['pca_side'])
    t2 = k.start(s.device)
    loss = k.advance(j,steps,'pack',lambda i,x:progress(f'time {idx} {tag}/{seed}/{name} {i}/{steps} loss {x:.6g}'))
    t3 = k.start(s.device)
    training = k.memory(s.device)
    k.reset(s.device)
    out,record = codec009.deploy(s,j,levels,data,(method,),audit=False)
    b,h,fitrow = out[method]
    t4 = k.start(s.device)
    model = ev.export(v,pc.key(seed,name,ARM),j,b,h,levels)
    t5 = k.start(s.device)
    codec_peak = k.memory(s.device)
    k.reset(s.device)
    native = ev.vulkan(v,model,mat,levels)
    t6 = k.start(s.device)
    # Keep the native curves, but avoid shipping a second copy of the large regional diagnostics.
    native.pop('regions')
    return dict(seconds=dict(inputs=t1-t0,init=t2-t1,joint=t3-t2,codec_validation=t4-t3,export=t5-t4,
                             readback=t6-t5,to_export=t5-t0,through_accept=t6-t0),
                memory=dict(training=training,codec=codec_peak,readback=k.memory(s.device)),
                stream=k.fingerprint(j),initial=j.initial,loss=loss,pools=data[3],model=model,
                codec=record,fit=fitrow,native=native)


def timed(s,gate):
    tag = gate['timed']
    rows,order = {},[]
    if tag:
        # Warm both paths on each invocation, including after a restart. Exclude warmups from all pairs.
        for label in (LONG,tag):
            progress('Unmeasured warmup '+label)
            if not s.smoke:
                isolated(s,'warmup',label,0,pc.MATERIALS[0])
    for r,t,seed,name in schedule(s.p,tag,s.smoke):
        label = str(r)+'/'+key(t,seed,name)
        order.append(label)
        row = unit(s,'timing/'+label,gate,lambda:isolated(s,r,t,seed,name))
        ev.restore(view(s,f'timing/{r}/{t}'),row['model'])
        rows[label] = row
    return dict(order=order,rows=rows)


def replay(s,bank,controls,models):
    """Seed 0 only. Store PNGs locally. RGB checksums and losses may be published."""
    results = {}
    def previews(v,arm,tag):
        items = {}
        for shot in ('weave','floor','walk','holdout'):
            seq = scene26.array(v,arm,shot)
            items[shot] = scene26.write_png(s.path/'preview'/tag/(shot+'.png'),seq[len(seq)//2])
        return items
    images = {t:previews(s,t,t) for t in ('reference','bc7')}
    for tag in (LONG,*TAGS):
        v = view(s,tag)
        mapping = {}
        for name in pc.MATERIALS:
            row = models[key(tag,0,name)]['model']
            require(row['tail_hash']==[x['sha256'] for x in bank[name]['tail']],'Wrong scene tail')
            mapping[row['key']] = row
        cap = scene26.capture(v,bank,mapping,ARM)
        scene26.align({**controls,tag:cap})
        images[tag] = previews(v,ARM,tag)
        def measure():
            slots = {}
            for shot in pc.SLOTS:
                frames = scene26.array(v,ARM,shot)
                ref = scene26.array(s,'reference',shot)
                mask = scene26.array(s,'mask',shot)
                prev,ids = None,None
                slots[shot] = []
                for a,b,m in zip(frames,ref,mask,strict=True):
                    new = scene26.decode_mask(m)
                    row,prev = scene26.errors(a,b,new,prev,ids)
                    slots[shot].append(row)
                    ids = new
            return slots
        slots = unit(s,'frames/'+tag,[digest(cap),digest(controls)],measure)
        results[tag] = dict(capture=cap,frames=slots)
    return results,images


def run(s):
    bank = fit.encode25.controls(s)
    controls,coverage = scene26.preflight(s,bank)
    runs,models = quality_matrix(s)
    decision = unit(s,'freeze',digest(models),lambda:lock(s.p,models))
    require(decision==lock(s.p,models),'Validation lock changed')
    progress('Validation recipe '+str(decision['chosen']))
    native = native_checks(s,models,decision)
    gate = unit(s,'veto',[decision,digest(native)],lambda:veto(s.p,decision['chosen'],native,s.smoke))
    progress('Native status '+gate['status']+', timed '+str(gate['timed']))
    timing = timed(s,gate)
    scenes,images = replay(s,bank,controls,models)
    return dict(inputs=fit.encode25.portable(bank),controls=controls,coverage=coverage,runs=runs,
                models=models,lock=decision,native=native,gate=gate,timing=timing,replays=scenes,previews=images)
