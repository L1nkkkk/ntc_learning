"""Ordered, resumable matrix. Quality decisions never use the Godot holdout to choose an arm."""
import math
import numpy as np
from protocol import (ARM, WORK, p9, ev, k, enc, pc, digest, sha, save, read, progress, require,
                      source, new, pairs, gates009 as gate)
from study009 import floating
from engine import Engine
import pilot
import study008
import quality

BASE = 'reference-base'
PRIORITY = ('short-gram','short-alc','main-gram','main-base','main-alc')


def key(tag,seed,name):
    return f'{tag}/{seed}/{name}'


def unit(s,label,inputs,fn):
    token = digest([s.key,label,inputs])
    target = s.path/'units'/(label+'.json')
    save(WORK/'current.json',dict(session=s.key,smoke=s.smoke,stage=label))
    if target.exists():
        row = read(target)
        require(row['receipt']==digest([token,row['data']]),'Invalid unit '+label)
        progress('Verified cache '+label)
        return row['data']
    pilot.clean()
    progress('Starting '+label)
    t = k.start(s.device)
    out = fn()
    save(target,dict(receipt=digest([token,out]),data=out))
    progress(f'Completed {label} in {k.start(s.device)-t:.1f}s')
    return out


def plan(p,bench):
    cfg = p['lf2']
    n = cfg['batches'][0]
    short,long = p['steps_short'],p['steps_long']
    for seed,name in pairs(p):
        dev = seed==0 and name in cfg['dev']
        ref = [('reference','ref',pilot.LEGACY,n,long,('base',))]
        main = [('short','main',bench['engine'],n,short,('alc','gram')),
                ('main','main',bench['engine'],n,long,('base','alc','gram')+(quality.ABLATIONS if dev else ()))]
        if dev:
            early = [(tag,'main',bench['engine'],n,stop,('alc','gram'))
                     for tag,stop in zip(('fast1','fast2'),cfg['early_steps'],strict=True)]
            main = early+main
            for i,step in enumerate(cfg['quality_steps'][1:]):
                if i==0 or name==cfg['dev'][0]:
                    main.append(('long'+str(i+1),'main',bench['engine'],n,step,('base','alc')))
        tasks = main+ref if (cfg['names'].index(name)+seed)%2 else ref+main
        if dev and bench['batch']>n:
            b = bench['batch']
            tasks.append(('scaled','scaled',bench['engine'],b,max(1,round(long*n/b)),('base',)))
        for tag,branch,mode,b,stop,methods in tasks:
            yield key(tag,seed,name),key(branch,seed,name),mode,b,stop,methods


def advance(j,engine,mode,stop):
    if mode==pilot.LEGACY:
        return k.advance(j,stop,'pack')
    while j.step<stop:
        v = engine.step()
    return float(v[0])


def trajectory(s,mat,seed,branch,mode,batch,goal,prev):
    j = new(s,mat,seed,[branch,mode],batch)
    # Oversized batches are a separate sample-matched probe. Scale the schedule, not the baseline.
    if branch.startswith('scaled/'):
        j.settings['steps'] = max(2,round(s.p['steps_short']*s.cfg['batches'][0]/batch))
    point = s.path/'training'/branch/'state.pt'
    point.parent.mkdir(parents=True,exist_ok=True)
    if point.exists():
        j.load(point)
        require(j.step<=goal and j.trace[-1]['step']==j.step and j.trace[-1]['weights']==floating(j),
                'Unexpected checkpoint '+branch)
        progress(f'{branch} restored Adam and RNG at step {j.step}')
    require(j.trace[:len(prev)]==prev,'Missing or changed training prefix '+branch)
    k.reset(s.device)
    start = k.start(s.device)
    engine = None if mode==pilot.LEGACY else Engine([j],mode)
    while j.step<goal:
        stop = min(j.step+s.cfg['checkpoint'],goal)
        loss = advance(j,engine,mode,stop)
        elapsed = k.start(s.device)-start
        require(math.isfinite(loss),'Diverging joint training')
        j.trace.append(dict(step=j.step,loss=loss,seconds=elapsed,memory=k.memory(s.device),
                            weights=floating(j),stream=k.fingerprint(j)))
        j.save(point)
        progress(f'{branch} {j.step}/{goal} loss={loss:.7g} compute={elapsed:.2f}s')
        start = k.start(s.device)
    return j


def train(s,task,prev):
    label,branch,mode,batch,stop,methods = task
    tag,idx,name = label.split('/')
    seed = int(idx)
    mat,levels = source(s,name)
    data = enc.datasets(s,mat,levels)
    j = trajectory(s,mat,seed,branch,mode,batch,stop,prev)
    k.reset(s.device)
    products,record = quality.panel(s,j,levels,data,methods)
    outputs = {}
    for method,(b,h,row) in products.items():
        v = p9.view(s,tag+'-'+method)
        model = ev.export(v,pc.key(seed,name,ARM),j,b,h,levels)
        ev.restore(v,model)
        outputs[method] = dict(model=model,fit=row)
    return dict(initial=j.initial,trace=j.trace,batch=batch,engine=mode,steps=stop,
                codec=record,memory=k.memory(s.device),outputs=outputs)


def unpack(rows):
    out = {}
    for label,group in rows.items():
        tag,seed,name = label.split('/')
        for m,row in group['outputs'].items():
            out[key(tag+'-'+m,seed,name)] = row
    return out


def choose(p,models):
    rows = {}
    def metrics(tag):
        return [models[key(tag,i,m)]['fit']['validation'] for i,m in pairs(p)]
    ref = metrics(BASE)
    def signed(a,b):
        # Positive = worse, including normal error. Guard against averaging away the middle LODs.
        primary = (gate.quality(a)-gate.quality(b))*gate.ORIENT
        gaps = [a['endpoints'][2]-b['endpoints'][2],*[a['spans'][r]-b['spans'][r] for r in (1,2)]]
        return [*primary,*gaps,b['l11']/max(1e-20,a['l11'])-1.]
    limits = np.array([*p['lf2']['limits'],.10,.10,.10,.01])
    for tag in PRIORITY:
        losses = np.asarray([signed(a,b) for a,b in zip(ref,metrics(tag),strict=True)])
        avg = losses.mean(0)
        rows[tag] = dict(mean=avg.tolist(),worst=losses.max(0).tolist(),passes=bool(np.all(avg<=limits)))
    return dict(rows=rows,chosen=next((tag for tag in PRIORITY if rows[tag]['passes']),None))


def native(s,tag,seed,name,model):
    mat,levels = source(s,name)
    result = ev.vulkan(p9.view(s,tag),model,mat,levels)
    return result


def veto(p,decision,readbacks,smoke):
    if smoke:
        return dict(status='smoke_only',timed='main-gram')
    if not decision['chosen']:
        return dict(status='validation_failed',timed=None)
    # TRAIN-009 paired spatial bootstrap over the same 4 materials x 2 seeds.
    remap = {k.replace(BASE+'/',gate.LONG+'/'):v for k,v in readbacks.items()}
    return gate.veto(p,decision['chosen'],remap,False)


def schedule(p,verdict,smoke):
    tag = verdict['timed']
    if tag is None:
        return
    for r in range(1 if smoke else 3):
        for i,name in enumerate(p['lf2']['dev']):
            order = [BASE,tag]
            if (i+r)%2:
                order.reverse()
            for variant in order:
                yield r,variant,0,name


def timing(s,bench,r,tag,seed,name):
    """Fresh source through accepted Vulkan readback, no checkpoints, diagnostic arms or cached fits."""
    variant,method = tag.split('-')
    mode = pilot.LEGACY if tag==BASE else bench['engine']
    stop = s.p['steps_short'] if variant=='short' else s.p['steps_long']
    v = p9.view(s,'timing/'+str(r)+'/'+tag)
    k.reset(s.device)
    start = k.start(s.device)
    mat,levels = source(s,name)
    data = enc.datasets(s,mat,levels)
    j = new(s,mat,seed,['timing',r,tag])
    t1 = k.start(s.device)
    engine = None if mode==pilot.LEGACY else Engine([j],mode)
    while j.step<stop:
        loss = advance(j,engine,mode,min(stop,j.step+s.cfg['checkpoint']))
        progress(f'timing {r} {tag}/{name} {j.step}/{stop} loss={loss:.7g}')
    t2 = k.start(s.device)
    train_peak = k.memory(s.device)
    k.reset(s.device)
    outputs,record = quality.panel(s,j,levels,data,(method,),diagnose=False)
    b,h,row = outputs[method]
    t3 = k.start(s.device)
    model = ev.export(v,pc.key(seed,name,ARM),j,b,h,levels)
    t4 = k.start(s.device)
    compression_peak = k.memory(s.device)
    k.reset(s.device)
    result = ev.vulkan(v,model,mat,levels)
    t5 = k.start(s.device)
    result.pop('regions')
    return dict(engine=mode,steps=stop,loss=loss,stream=k.fingerprint(j),initial=j.initial,
                seconds=dict(inputs=t1-start,joint=t2-t1,codec_validation=t3-t2,export=t4-t3,
                             readback=t5-t4,to_export=t4-start,through_accept=t5-start),
                memory=dict(training=train_peak,codec=compression_peak,readback=k.memory(s.device)),
                model=model,fit=row,codec=record,native=result)


def history(p,smoke):
    if smoke:
        return {}
    stats = gate.stats
    meta,raw = stats.read()
    rows = {}
    for pair in pairs(p):
        r = stats.case(raw,'b0',pair)
        rows[key('b0',*pair)] = baseline_record(r,'archive')
    return dict(receipt=stats.RECEIPT,environment={t:meta[t] for t in ('gpu','driver','pc','engine')},rows=rows)


def baseline_record(row,origin):
    native = {k:v for k,v in row['native'].items() if k!='regions'}
    return dict(origin=origin,model=row['model'],pools=row['pools'],config=row['config'],
                native=native,validation=row['details']['mse']['final'],seconds=row['seconds'])


def reusable(history,meta,label,model,pools):
    if not history or not all(meta[t]==v for t,v in history['environment'].items()):
        return False
    r = history['rows'][label]
    return r['pools']==pools and all(r['model'][t]==model[t] for t in ('source','tail_hash'))


def baselines(s,training):
    old = history(s.p,s.smoke)
    rows = {}
    for seed,name in pairs(s.p):
        label = key('b0',seed,name)
        ref = training[key('reference',seed,name)]
        model,pools = ref['outputs']['base']['model'],ref['codec']['pools']
        if reusable(old,s.meta,label,model,pools):
            rows[label] = old['rows'][label]
            progress('Matched TRAIN-008 '+label)
        else:
            progress('Fresh dual-chain baseline required for '+label)
            config = study008.strategy('b0',s.p,{},None)
            def fresh():
                v = p9.view(s,'b0')
                result = study008.one_model(v,seed,name,config)
                return baseline_record(result,'fresh')
            rows[label] = unit(s,'baseline/'+label,[config,model['source'],pools],fresh)
    return dict(receipt=old.get('receipt'),rows=rows)


def run(s):
    bench = unit(s,'pilot',[],lambda:pilot.run(s))
    training,prefix = {},{}
    for task in plan(s.p,bench):
        label,branch = task[:2]
        prev = prefix.get(branch,[])
        training[label] = unit(s,'fit/'+label,[task,prev],lambda:train(s,task,prev))
        prefix[branch] = training[label]['trace']
    models = unpack(training)
    decision = choose(s.p,models)
    save(s.path/'decision.json',decision)
    progress('Validation locked before Vulkan holdout. Candidate '+str(decision['chosen']))
    readbacks = {}
    for label,item in models.items():
        tag,idx,name = label.split('/')
        model = item['model']
        record = unit(s,'native/'+label,model,lambda:native(s,tag,int(idx),name,model))
        if tag not in (BASE,decision['chosen']):
            record.pop('regions')
        readbacks[label] = record
    verdict = veto(s.p,decision,readbacks,s.smoke)
    progress('Timing qualification '+verdict['status'])
    times = {}
    for args in schedule(s.p,verdict,s.smoke):
        label = '/'.join(map(str,args))
        times[label] = unit(s,'timing/'+label,[verdict,bench['engine']],lambda:timing(s,bench,*args))
    return dict(pilot=bench,training=training,decision=decision,native=readbacks,verdict=verdict,
                order=list(times),timing=times,history=baselines(s,training))
