"""Pilot selection followed by paired, from-source measurements and frozen replays."""
import copy
import math
import numpy as np

from protocol008 import (ARM, B0, PILOT, RECIPES, WORK, pc, fit, sha, read, save, progress,
                         require, digest)
import kernel008 as k
import encode008 as enc
import evaluate008 as ev
import scene26

SERIAL = dict(kind='serial',cache=False)


def unit(s,label,fn,inputs=None):
    path = s.path/'units'/(label+'.json')
    key = digest([s.key,label,inputs])
    save(WORK/'current.json',dict(stage=label,session=s.key,smoke=s.smoke))
    if path.exists():
        record = read(path)
        require(record['receipt']==digest([key,record['data']]),'Invalid saved unit '+label)
        progress('Resuming past '+label)
        return record['data']
    progress('Starting '+label)
    row = fn()
    save(path,dict(data=row,receipt=digest([key,row])))
    return row


def technical(s):
    checks = unit(s,'paths',lambda:k.check_paths(s,s.path/'boundary'))
    micro,codec,graphs = {},{},{}
    for name in PILOT:
        mat,levels = fit.encode25.source(name,s.p['side'])
        data = enc.datasets(s,mat,levels)
        for r in range(s.p['train_rounds']):
            key = f'{name}/{r}'
            micro[key] = unit(s,'micro/'+key,lambda:k.micro(s,mat,r))
            codec[key] = unit(s,'codec/'+key,lambda:enc.trial(s,mat,data,r))
    mode = k.lock_mode(checks,micro.values())
    codec_plan = enc.lock_codec(list(codec.values()))
    for name in PILOT:
        mat,_ = fit.encode25.source(name,s.p['side'])
        graphs[name] = unit(s,'graph/'+name,lambda:k.graph(s,mat,mode),mode)
    return dict(checks=checks,micro=micro,codec=codec,graph=graphs,mode=mode,plan=codec_plan)


def targets(p,recipe):
    return (([0] if recipe=='pca' else [])+p['pilot']+
            ([p['knots'][-1]] if recipe=='random' else []))


def screen(s,name,recipe,mode,plan):
    # Only the validation pool can influence this decision. Store Adam + RNG at each prefix.
    mat,levels = fit.encode25.source(name,s.p['side'])
    data = enc.datasets(s,mat,levels)
    label = name+'/'+recipe
    j = fit.trajectory(s,mat,ARM,0,digest([s.key,label,mode,plan]))
    point = s.path/'pilot'/name/(recipe+'.pt')
    point.parent.mkdir(exist_ok=True,parents=True)
    if point.exists():
        j.load(point)
        init_s = j.trace[0]['init_s']
    else:
        t = k.start(s.device)
        k.initialize(j,recipe,s.p['pca_side'])
        init_s = k.start(s.device)-t
    for goal in targets(s.p,recipe)[len(j.trace):]:
        k.reset(s.device)
        t = k.start(s.device)
        end = k.advance(j,goal,mode,lambda i,x:progress(f'pilot {label} {i}/{goal} loss {x:.6g}'))
        elapsed = k.start(s.device)-t
        payload,head,details = enc.deploy(s,j,ARM,data,**plan,direct=(goal==0))
        j.trace.append(dict(step=goal,loss=end,init_s=init_s,increment_s=elapsed,
                            stream=k.fingerprint(j),memory=k.memory(s.device),details=details,
                            id=sha(b''.join(payload[d] for d in j.dims)+head.packed().numpy().tobytes())))
        j.save(point)
        progress(f'pilot {label} {goal} deployed')
    return dict(initial=j.initial,pools=data[3],points=j.trace)


def quality(row):
    a = -10*np.log10(np.maximum(np.asarray(row['mse']['final']),1e-12))
    spans = [a[8*i+1:8*i+8] for i in range(5)]
    return np.array([np.mean(spans),a[0],np.mean(spans[::2]),np.mean(spans[1::2]),-row['normal']])


def freeze(p,screening):
    # Max normalized regret across both materials. Keep a diagnostic candidate on failure.
    rows = []
    for recipe in RECIPES:
        for i,steps in enumerate(targets(p,recipe)):
            if steps==p['knots'][-1]:
                continue
            worst = -math.inf
            for name in PILOT:
                base = screening[name+'/random']['points'][-1]['details']
                test = screening[name+'/'+recipe]['points'][i]['details']
                regret = (quality(base)-quality(test))/np.array([.044,.10,.10,.10,.20])
                worst = max(worst,float(regret.max()))
            rows.append((worst,steps,recipe))
    accepted = [r for r in rows if r[0]<=1]
    worst,n,tag = min(accepted,key=lambda r:(r[1],r[0],r[2])) if accepted else min(rows)
    return dict(recipe=tag,steps=n,qualified=bool(accepted),max_regret=worst,pilot=digest(screening))


def tasks(p):
    # Rotate order and repeat only the timing pair on the two pilot materials.
    for seed in p['seeds']:
        for i,name in enumerate(pc.MATERIALS):
            seq = ['b0','ref','impl','short']
            if (seed+i)%2:
                seq.reverse()
            for tag in seq:
                yield tag,seed,name
    for r in range(1,p['eval_rounds']):
        for name in PILOT:
            for tag in (('short','ref') if (r+pc.MATERIALS.index(name))%2 else ('ref','short')):
                yield tag+str(r),0,name


def strategy(tag,p,tech,locked):
    arm = B0 if tag=='b0' else ARM
    opt = tag=='impl' or tag.startswith('short')
    prefix = tag.startswith('short')
    return dict(arm=arm,mode=tech['mode'] if opt else 'original',
                recipe=locked['recipe'] if prefix else 'random',
                steps=locked['steps'] if prefix else p['knots'][-1],
                plan=tech['plan'] if prefix else SERIAL)


def one_model(s,seed,name,config):
    """No warm cache of a finished model inside a timed run, even for repeated pairs."""
    arm,steps = config['arm'],config['steps']
    key = pc.key(seed,name,arm)
    k.reset(s.device)
    t0 = k.start(s.device)
    mat,levels = fit.encode25.source(name,s.p['side'])
    data = enc.datasets(s,mat,levels)
    j = fit.trajectory(s,mat,arm,seed,digest([s.key,key,config]))
    t1 = k.start(s.device)
    k.initialize(j,config['recipe'],s.p['pca_side'])
    t2 = k.start(s.device)
    end = k.advance(j,steps,config['mode'],lambda i,x:progress(f'{key} {i}/{steps}, loss {x:.6g}'))
    t3 = k.start(s.device)
    train_memory = k.memory(s.device)
    k.reset(s.device)
    payload,h,details = enc.deploy(s,j,arm,data,**config['plan'])
    t4 = k.start(s.device)
    model = ev.export(s,key,j,payload,h,levels)
    t5 = k.start(s.device)
    codec_memory = k.memory(s.device)
    k.reset(s.device)
    native = ev.vulkan(s,model,mat,levels)
    t6 = k.start(s.device)
    times = dict(inputs=t1-t0,init=t2-t1,joint=t3-t2,codec_validation=t4-t3,export=t5-t4,
                 readback=t6-t5,to_export=t5-t0,through_accept=t6-t0)
    return dict(model=model,native=native,config=config,details=details,loss=end,stream=k.fingerprint(j),
                pools=data[3],initial=j.initial,common=j.common_hash,indices=j.index_hash,seconds=times,
                peaks=dict(training=train_memory,codec=codec_memory,readback=k.memory(s.device)))


def run(s):
    bank = fit.encode25.controls(s)
    caps,coverage = scene26.preflight(s,bank)
    tech = technical(s)
    screening = {}
    for name in PILOT:
        for recipe in RECIPES:
            key = name+'/'+recipe
            screening[key] = unit(s,'screen/'+key,lambda:screen(s,name,recipe,tech['mode'],tech['plan']),
                                  [tech['mode'],tech['plan']])
    lock = unit(s,'locked',lambda:freeze(s.p,screening),digest(screening))
    require(lock==freeze(s.p,screening),'Changed pilot lock')
    progress(f'Frozen {lock["recipe"]} x {lock["steps"]} validation qualified={lock["qualified"]}')
    models,order = {},[]
    for tag,seed,name in tasks(s.p):
        view = copy.copy(s)
        view.models = s.path/'models'/tag
        config = strategy(tag,s.p,tech,lock)
        item = f'{tag}/{seed}/{name}'
        order.append(item)
        row = unit(s,'audit/'+item,lambda:one_model(view,seed,name,config),[lock,config])
        ev.restore(view,row['model'])
        models[item] = row
    replays = ev.replay(s,bank,caps,models)
    return dict(inputs=fit.encode25.portable(bank),technical=tech,screen=screening,lock=lock,
                models=models,order=order,controls=caps,coverage=coverage,replays=replays)
