"""Recompute protocol decisions and verify portable evidence, without looking at local images."""
import math
import numpy as np
from protocol009 import (ARM, DEST, LONG, METHODS, PC, PREVIOUS, STARTS, TAGS, digest, fit, pairs,
                         pc, progress, read, recipe, require, sha, signature)
import alc009
import codec009
import gates009 as gate
import shader26
import scene26
from verify008 import peak, valid, check_regions


def curve(d):
    require(len(d['mse'])==41 and all(0<=x<=1 for x in d['mse']) and 0<=d['normal']<=180,
            'Missing validation curve')


def model_check(meta,source,model,seed,name):
    spec = pc.budget(meta['recipe'],ARM)
    keys = [model['id'],model['source'],model['weights'],*model['layers'],*model['tail_hash']]
    require(model['key']==pc.key(seed,name,ARM) and all(model[k]==v for k,v in spec.items())
            and model['identity']==digest([digest(meta),model['key']])
            and len(model['layers'])==len(fit.sizes(spec['arch'],spec['grid']))
            and model['source']==source['source'] and all(map(valid,keys))
            and model['tail_hash']==[x['sha256'] for x in source['tail']],'Model or budget mismatch')


def native_check(meta,row,regions):
    p = meta['recipe']
    n = p['codec']['probes']
    binding = row['binding']
    require((meta['smoke'] or row['gpu']==meta['gpu']) and valid(row['values'])
            and binding['shader_sha']==sha(shader26.compute(ARM,n*41).encode())
            and all(valid(binding[x]) for x in ('spirv','packed_sha')),'Vulkan binding')
    require(len(row['lods'])==41,'Incomplete holdout')
    if regions and not meta['smoke']:
        check_regions(row['regions'],row['lods'],n)
    for i,item in enumerate(row['lods']):
        require(item['lod']==i/8 and 0<=item['mae']<=.005 and 0<=item['p99']<=.025
                and 0<=item['normal_ang_p95']<=180 and 0<=item['mse_channel']<=1 and
                abs(item['psnr_channel']+10*math.log10(max(item['mse_channel'],1e-12)))<1e-4,
                'Invalid GPU metrics')


def check_options(p,rec,methods,grids,audit):
    times = rec['seconds']
    require(set(times)==codec009.keys_for(methods) and min(times.values())>0,'Invalid codec stages')
    depth = p['side'].bit_length()
    if set(methods)-{'lite'}:
        opts = rec['options']
        require(0<=rec['selection'][1]<=rec['selection'][0]+1e-8,'Selection increased cost')
        for code in 'PQF':
            require(len(opts[code])==depth and all(map(valid,opts[code])) and
                    opts[code][6:]==opts['F'][6:],'Candidate chain drift')
        if audit:
            for x in ('fast','qat'):
                curve(rec['curves'][x])
        if 'base' in methods:
            require(grids['base']==opts['P'],'Baseline layers')
    if 'rotate' in methods:
        require(valid(rec['rotate']) and grids['rotate']==[rec['rotate'],*opts['P'][1:]],
                'F0-only intervention changed another level')
    if 'alc' in methods:
        a = rec['alc']
        policy = alc009.choose(p,a['terms'],a['near'])
        require(a['policy']==policy and abs(policy['best']-a['full'])<1e-4 and valid(a['pool']),
                'Calibration mismatch')
        choice = policy['choice']
        require(len(opts['T'])==1 and valid(opts['T'][0]) and
                grids['alc']==[opts[code][i] for i,code in enumerate(choice)]+opts['F'][6:],
                'ALC byte assignment')
        tile = rec['dense']
        require(0<=tile['after']<=tile['before']+1e-8 and
                0<=tile['rotate']<=tile['total']==(p['side']//4)**2,'F0 error or tile count')
    if 'lite' in methods:
        start = rec['lite_start']
        require(len(start)==depth and all(map(valid,start)) and grids['lite'][:2]==start[:2]
                and grids['lite'][6:]==start[6:],'Lite changed frozen levels')
        if audit:
            require(start==[rec['rotate'],*opts['F'][1:]],'Lite input mismatch')
    if audit and 'rotate' in methods:
        cov = rec['coverage']
        require(0<=cov['once']<=cov['touched']<=cov['total']==(p['side']//4)**2 and
                0<cov['fit']<=cov['total'] and 0<=cov['changed']<=cov['total'],'Coverage count')
        for part in ('fast','rotate','pick'):
            hist = cov[part]
            require(len(hist['modes'])==8 and len(hist['argb'])==4 and
                    min(hist['modes']+hist['argb'])>=0 and sum(hist['modes'])==cov['total']
                    and sum(hist['modes'][4:6])==sum(hist['argb']),'BC7 histogram')
        for name in ('seen','miss'):
            curve(cov['curves'][name])


def matrix(meta,raw):
    p,smoke = meta['recipe'],meta['smoke']
    keys = {gate.key(t,i,n) for t in (*TAGS,LONG) for i,n in pairs(p)}
    require(set(raw['models'])==set(raw['native'])==keys and
            set(raw['runs'])=={gate.key(t,i,n) for t in (*STARTS,LONG) for i,n in pairs(p)},
            'Training matrix')
    known = {}
    cal_hash = sha(alc009.c.stratified(p['calibration'],p['cal_seed']).numpy().tobytes())
    for seed,name in pairs(p):
        base = raw['runs'][gate.key('random',seed,name)]
        for start in (*STARTS,LONG):
            row = raw['runs'][gate.key(start,seed,name)]
            long = start==LONG
            t = row['trace']
            steps = p['knots'] if long else p['knots'][:-1]
            require([x['step'] for x in t]==[0,*steps] and valid(t[0]['initial']) and t[0]['init_s']>=0
                    and row['initial']==base['initial'] and valid(row['initial']),'Initial parameters or steps')
            if long:
                require(t[:-1]==base['trace'],'3000-step model did not continue the reference prefix')
            for j,item in enumerate(t[1:],1):
                require(item['seconds']>0 and item['loss']>=0 and valid(item['weights']) and valid(item['stream'])
                        and (long or item['stream']==base['trace'][j]['stream']),'Training stream drift')
                peak(item['memory'],smoke)
            peak(row['peak'],smoke)
            curve(row['before'])
            require(len(row['pools'])==5 and all(map(valid,row['pools'])) and
                    len(set(row['pools']+[cal_hash]))==6 and known.setdefault(name,row['pools'])==row['pools'],
                    'Changed or overlapping data pools')
            methods = ('base',) if long else METHODS
            layers = {}
            for m in methods:
                key = gate.key(LONG if long else start+'-'+m,seed,name)
                out = raw['models'][key]
                model_check(meta,raw['inputs'][name],out['model'],seed,name)
                layers[m] = out['model']['layers']
                native_check(meta,raw['native'][key],True)
                for stage in ('before','validation'):
                    curve(out['fit'][stage])
                require(len(out['fit']['loss'])==2 and min(out['fit']['loss'])>=0,'Refit scores')
            check_options(p,row['codec'],methods,layers,True)
            if not long:
                require(row['codec']['alc']['pool']==cal_hash,'Calibration UV changed')
                b,r = [raw['models'][gate.key(start+'-'+m,seed,name)]['fit']['before'] for m in ('base','rotate')]
                require(np.allclose(b['mse'][16:],r['mse'][16:],rtol=0,atol=1e-9),
                        'F0 affected LOD >= 2 with a fixed head')


def timing(meta,raw):
    p,smoke = meta['recipe'],meta['smoke']
    locked = gate.lock(p,raw['models'])
    require(locked==raw['lock'],'Validation lock mismatch')
    expected = gate.veto(p,locked['chosen'],raw['native'],smoke)
    actual = raw['gate']
    require(set(expected)==set(actual) and all(
        np.allclose(v,actual[k],atol=2e-7,rtol=0) if type(v)==list else v==actual[k]
        for k,v in expected.items()),'Holdout gate mismatch')
    schedule = list(gate.schedule(p,expected['timed'],smoke))
    order = [str(r)+'/'+gate.key(t,i,n) for r,t,i,n in schedule]
    timing = raw['timing']
    require(order==timing['order'] and set(order)==set(timing['rows']),'Timing trials')
    for item,(_,tag,i,name) in zip(order,schedule):
        row = timing['rows'][item]
        init,m,_ = gate.config(p,tag)
        source = raw['runs'][gate.key(LONG if tag==LONG else init,i,name)]
        require(row['initial']==source['initial'] and row['pools']==source['pools']
                and row['stream']==source['trace'][-1]['stream'] and row['loss']>=0,'Timing inputs')
        model_check(meta,raw['inputs'][name],row['model'],i,name)
        native_check(meta,row['native'],False)
        curve(row['fit']['validation'])
        check_options(p,row['codec'],(m,),{m:row['model']['layers']},False)
        for state in ('training','codec','readback'):
            peak(row['memory'][state],smoke)
        sec = row['seconds']
        require(min(sec.values())>=0 and sec['through_accept']>sec['to_export']>0 and
                abs(sec['through_accept']-sec['to_export']-sec['readback'])<1e-4 and
                abs(sec['to_export']-sum(sec[q] for q in ('inputs','init','joint','codec_validation','export')))<1e-4
                and sum(row['codec']['seconds'].values())<=sec['codec_validation']+1e-5,
                'Unbalanced time record')


def scenes(meta,raw):
    p = meta['recipe']
    labels = {LONG,*TAGS}
    controls = raw['controls']
    require(set(controls)=={'mask','reference','repeat','bc7'} and set(raw['replays'])==labels
            and set(raw['previews'])==labels|{'reference','bc7'},'Scene batch')
    for row in raw['previews'].values():
        require(set(row)=={'weave','floor','walk','holdout'} and all(map(valid,row.values())),'Preview hashes')
    captures = {**controls,**{k:v['capture'] for k,v in raw['replays'].items()}}
    scene26.align(captures)
    for tag,cap in captures.items():
        mode = ARM if tag in labels else ('reference' if tag=='repeat' else tag)
        require(cap['mode']==mode and cap['driver']=='vulkan' and cap['method']=='forward_plus'
                and (meta['smoke'] or cap['gpu']==meta['gpu'])
                and cap['shader']==sha(shader26.spatial(mode).encode()),'Scene shader')
        if tag in labels:
            require(cap['ids']=={n:raw['models'][gate.key(tag,0,n)]['model']['id'] for n in pc.MATERIALS},
                    'Scene used the wrong model')
        for shot in pc.SLOTS:
            seq = cap['tracks'][shot]['rgb']
            require(len(seq)==len(set(seq))==len(p['views'][shot]) and all(map(valid,seq)),'Frame hash')
    pixels = p['width']*p['height']
    for shot in pc.SLOTS:
        masks = raw['coverage'][shot]
        require(len(masks)==len(p['views'][shot]),'Scene length')
        for i,counts in enumerate(masks):
            require(len(counts)==29 and min(counts)>=0 and sum(counts)==pixels and counts[0]<pixels,'ROI')
            for row in raw['replays'].values():
                seq = row['frames'][shot]
                require(len(seq)==len(masks),'Scene metrics')
                frame = seq[i]
                require(len(frame['sse'])==29 and all(0<=v<=n*3*255**2 for v,n in zip(frame['sse'],counts)),
                        'Invalid RGB SSE')
                if i:
                    require(0<=frame['temporal_pixels']<=pixels and
                            0<=frame['temporal_sse']<=frame['temporal_pixels']*3*510**2,'Temporal SSE')


def verify(folder=DEST,smoke=False):
    require(folder.is_dir() and {f.name for f in folder.iterdir()}=={'manifest.json','raw.json'},
            'Expected exactly two archive files in '+str(folder))
    manifest = read(folder/'manifest.json')
    meta = manifest['run']
    require(meta['experiment']=='TRAIN-009' and meta['smoke'] is smoke and meta['pc']==PC
            and meta['parent']==PREVIOUS and meta['code']==signature() and meta['trainer']==pc.old.TRAIN
            and meta['recipe']==recipe(smoke) and meta['engine']==pc.old.ENGINE
            and meta['assets']==pc.old.assets25.REV and meta['manifest']==digest(read(pc.old.HERE/'assets.json'))
            and (smoke or meta['device']=='cuda' and '5060 Ti' in meta['gpu'] and meta['driver'])
            and digest(meta)==manifest['session'],'Wrong code, session or experiment')
    raw = read(folder/'raw.json')
    require(digest(raw)==manifest['raw'] and set(raw['inputs'])==set(pc.MATERIALS),'Archive hash or inputs')
    for item in raw['inputs'].values():
        for kind in ('reference','bc7','tail'):
            require(len(item[kind])==3 and all('file' not in e and valid(e['sha256']) for e in item[kind]),
                    'Input metadata')
        require(sum(e['size'] for e in item['tail'])==pc.budget(meta['recipe'],ARM)['tail'],'Tail size')
    matrix(meta,raw)
    timing(meta,raw)
    scenes(meta,raw)
    progress(f'VERIFIED TRAIN-009 {"smoke" if smoke else "formal"} {len(raw["models"])} models '
             f'{raw["gate"]["status"]} {len(raw["timing"]["order"])} timed {digest(manifest)}')
