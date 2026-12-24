"""Read-only verification, including recomputation of pilot, quality gates and timed schedule."""
import math
import numpy as np
from protocol import (CHECK, PARENT, ARM, p9, pc, read, digest, signature, require,
                      recipe, progress, alc009)
from verify008 import valid, peak
import shader26
from verify009 import native_check, model_check, curve
from engine import MODES
import pilot
import quality
import study


def probes(bench,meta):
    cfg = meta['recipe']['lf2']
    checks = bench['checks']
    expected = set(MODES) if meta['device']=='cuda' else set(MODES)-{'graph'}
    require(set(checks)==expected,'Missing engine check')
    engines = {pilot.LEGACY}
    for mode,r in checks.items():
        if mode=='graph' and isinstance(r,dict):
            require(r['status']=='rejected' and r['reason']=='cudaErrorStreamCaptureImplicit'
                    and r['code']==906 and valid(r['log']),'Undocumented graph rejection')
            continue
        require(len(r)==3 and all(0<=x['loss_error']<1e-4 and 0<=x['gradient_error']<1e-3 for x in r),
                'Replay parity')
        require([x['active'] for x in r]==[[0,1,3,4,5],[0,1],[0,1,3,4,5]],'Different Adam masks')
        engines.add(mode)
    core = bench['core']
    require(len(core)==len(engines)*cfg['rounds'] and
            all(sum(x['mode']==m for x in core)==cfg['rounds'] for m in engines),'Missing repetitions')
    require(len({x['rng'][0] for x in core if 'rng' in x})==1,'Pilot RNG')
    require((bench['engine'],bench['multi'])==pilot.winners(core),'Pilot selection')
    n = cfg['batches'][0]
    require(all(x['n']==n and x['lanes']==1 for x in core),'Core shapes')
    for kind,idx,values in [('sweep','n',cfg['batches']),('lanes','lanes',cfg['lanes'])]:
        rows = bench[kind]
        require(rows and [r[idx] for r in rows]==values[:len(rows)] and
                all(r['status']=='ok' for r in rows[:-1]) and
                (len(rows)==len(values) or rows[-1]['status']!='ok'),'Sweep coverage')
        require(all((x['mode']==bench['engine'] and x['lanes']==1) if kind=='sweep' else
                    (x['mode']==bench['multi'] and x['n']==n) for x in rows),'Sweep method')
    for x in [*core,*bench['sweep'],*bench['lanes']]:
        if x['status']=='oom':
            continue
        peak(x['memory'],meta['smoke'])
        status = 'ok' if pilot.safe(x['memory'],cfg) else 'reserve'
        require(x['status']==status and x['seconds']>0 and len(x['losses'])==x['lanes'] and
                math.isclose(x['samples_s']*x['seconds'],cfg['measure']*x['n']*x['lanes']),'Throughput')
    require(bench['batch']==pilot.near_peak(bench['sweep'],cfg['margin']),'Batch rule')


def check_curve(row):
    curve(row)
    q = quality.summary(row['mse'])
    require(0<=row['pool_l11']<=1 and all(np.allclose(v,row[k],rtol=1e-9,atol=1e-10)
                                           for k,v in q.items()),'Incorrect quality summary')


def check_codec(p,rec,methods,diagnose=True):
    require(min(rec['seconds'].values())>0 and len(set(rec['pools']))==5 and
            all(map(valid,rec['pools'])),'Codec time or pools')
    d = rec['diagnostics']
    if diagnose:
        for tag in ('fp32','fp16','fast'):
            check_curve(d[tag])
    if 'gram' in methods:
        require(len(d['gram'])==6,'Missing Gram layer')
        for i,row in enumerate(d['gram']):
            require(row['mip']==i and 0<=row['rotate']<=row['blocks']==((p['side']>>i)//4)**2
                    and 0<=row['after']<=row['before']+1e-8,'Gram score or coverage')
    if 'alc' in methods:
        require(alc009.choose(p,d['alc']['terms'],d['alc']['near'])==d['alc']['policy'],'ALC policy')
    for tag in ('base',*quality.ABLATIONS):
        if tag in methods or tag=='base' and 'alc' in methods:
            a,b = d[tag]['selection']
            require(0<=b<=a+1e-8,'Selection increased objective')
            if diagnose:
                check_curve(d[tag]['direct'])
    if 'kd' in methods:
        require(all(d[tag]['rng']==d['fresh']['rng'] and d[tag]['curve'][-1][0]==p['codec']['steps']
                    for tag in quality.ABLATIONS),'Refresh stream or steps')


def matrix(meta,raw):
    p,smoke = meta['recipe'],meta['smoke']
    expected = study.history(p,smoke)
    b0 = raw['history']
    require(b0['receipt']==expected.get('receipt') and
            set(b0['rows'])=={study.key('b0',*case) for case in study.pairs(p)},'Missing B0 records')
    bench = raw['pilot']
    probes(bench,meta)
    rows = raw['training']
    tasks = list(study.plan(p,bench))
    require(set(rows)=={t[0] for t in tasks},'Training coverage')
    prefix,inputs,roots,streams = {},{},{},{}
    for label,branch,mode,n,goal,methods in tasks:
        _,i,name = label.split('/')
        case = int(i),name
        row = rows[label]
        trace = row['trace']
        prev = prefix.get(branch,[])
        require((row['engine'],row['batch'],row['steps'])==(mode,n,goal) and trace[:len(prev)]==prev
                and trace[-1]['step']==goal and set(row['outputs'])==set(methods),'Training endpoint')
        prefix[branch] = trace
        last = 0
        for point in trace:
            require(last<point['step']<=last+p['lf2']['checkpoint'] and point['seconds']>0 and
                    point['loss']>=0 and valid(point['weights']) and valid(point['stream']),'Trace')
            peak(point['memory'],smoke)
            last = point['step']
        stream = trace[-1]['stream']
        require(streams.setdefault((case,n,goal),stream)==stream,'Matched training RNG')
        init = [row['initial'],row['codec']['pools']]
        require(valid(row['initial']) and roots.setdefault(case,init)==init,'Initial state or pools')
        peak(row['memory'],smoke)
        check_codec(p,row['codec'],methods)
        for out in row['outputs'].values():
            for tag in ('validation','selected'):
                check_curve(out['fit'][tag])
            model = out['model']
            source = inputs.setdefault(name,dict(source=model['source'],
                                       tail=[dict(sha256=x) for x in model['tail_hash']]))
            require(len(source['tail'])==3,'Missing tail')
            model_check(meta,source,model,*case)
    for case in study.pairs(p):
        label = study.key('b0',*case)
        r = b0['rows'][label]
        m = r['model']
        src = inputs[case[1]]
        pools = roots[case][1]
        spec = pc.budget(p,p9.prev.B0)
        require(m['key']==pc.key(*case,p9.prev.B0) and valid(m['id']) and
                all(m[t]==v for t,v in spec.items()) and m['source']==src['source'] and
                m['tail_hash']==[t['sha256'] for t in src['tail']] and pools==r['pools'] and
                r['config']==study.study008.strategy('b0',p,{},None),'Unmatched B0')
        if study.reusable(expected,meta,label,m,pools):
            require(expected['rows'][label]==r,'Historical B0 mismatch')
        else:
            v = r['native']
            require(r['origin']=='fresh' and m['identity']==digest([digest(meta),m['key']]) and
                    (smoke or v['gpu']==meta['gpu']) and len(v['lods'])==41 and len(r['validation'])==41 and
                    v['binding']['shader_sha']==study.sha(shader26.compute(p9.prev.B0,41*p['codec']['probes']).encode())
                    and all(t['lod']==i/8 and 0<=t['mae']<=.005 and 0<=t['p99']<=.025
                            for i,t in enumerate(v['lods'])),'B0 readback')
    models = study.unpack(rows)
    decision = study.choose(p,models)
    require(decision==raw['decision'] and set(models)==set(raw['native']),'Validation lock or holdout')
    for label,row in raw['native'].items():
        native_check(meta,row,label.split('/')[0] in (study.BASE,decision['chosen']))
    verdict = study.veto(p,decision,raw['native'],smoke)
    require(verdict==raw['verdict'],'Vulkan veto')
    timetable = list(study.schedule(p,verdict,smoke))
    require(raw['order']==['/'.join(map(str,args)) for args in timetable] and
            set(raw['timing'])==set(raw['order']),'Timing coverage')
    for r,tag,i,name in timetable:
        t = raw['timing'][f'{r}/{tag}/{i}/{name}']
        branch,method = tag.split('-')
        parent = rows[study.key(branch,i,name)]
        require(t['engine']==parent['engine'] and t['stream']==parent['trace'][-1]['stream'] and
                t['steps']==parent['steps'] and [t['initial'],t['codec']['pools']]==roots[i,name],
                'Timed recipe mismatch')
        check_codec(p,t['codec'],(method,),False)
        check_curve(t['fit']['validation'])
        model_check(meta,inputs[name],t['model'],i,name)
        native_check(meta,t['native'],False)
        for mem in t['memory'].values():
            peak(mem,smoke)
        sec = t['seconds']
        total = sum(sec[k] for k in ('inputs','joint','codec_validation','export'))
        require(min(sec.values())>0 and math.isclose(sec['to_export'],total) and
                math.isclose(total+sec['readback'],sec['through_accept']),'Wall-clock accounting')
    return len(models)


def verify(folder,smoke=False):
    require(folder.is_dir() and {x.name for x in folder.iterdir()}=={'manifest.json','raw.json'},
            'Expected two files under '+str(folder))
    manifest,raw = (read(folder/(n+'.json')) for n in ('manifest','raw'))
    meta = manifest['run']
    require(meta['experiment']==CHECK and meta['smoke'] is smoke and meta['pc']==p9.PC and
            meta['code']==signature() and meta['parent']==PARENT and not meta['tf32'] and
            digest(meta['recipe'])==digest(recipe(smoke)) and meta['engine']==pc.old.ENGINE and
            meta['manifest']==digest(read(pc.old.HERE/'assets.json')) and
            (smoke or meta['device']=='cuda' and '5060 Ti' in meta['gpu'] and meta['driver']) and
            digest(meta)==manifest['session'] and manifest['raw']==digest(raw),'Wrong protocol or receipt')
    n = matrix(meta,raw)
    require(smoke or any(len(x)==8 and x[2] is not None for x in raw['telemetry']['samples']),
            'Missing device utilization records')
    progress(f'VERIFIED LF2-001 {"smoke" if smoke else "formal"} {n} models '
             f'{len(raw["timing"])} timed {raw["verdict"]["status"]} {digest(manifest)}')
