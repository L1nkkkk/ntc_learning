"""Portable, independent re-check of every selection, case, deployed budget and frame count."""
import math
import re

from protocol008 import (ARM, B0, PC, PILOT, RECIPES, pc, fit, digest, progress,
                         read, recipe, require, sha, signature)
import kernel008 as k
import encode008 as enc
import study008 as study
import shader26
import scene26


def valid(value):
    return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def peak(x,smoke):
    if smoke and not x:
        return
    require(0<x['allocated']<=x['reserved'] and 0<=x['free']<=x['total'],'Missing CUDA peak')


def details(r,plan,direct=False):
    require(all(r[key]==x for key,x in plan.items()),'Codec plan changed')
    stages = {'float','fast','qat','pick','final'}
    times = {'encode','qat','select','refit'}
    if direct:
        stages.add('direct_refit')
        times.add('direct_refit')
    require(set(r['mse'])==stages and all(len(a)==41 and all(0<=v<=1 for v in a)
                                         for a in r['mse'].values()),'Incomplete validation curves')
    require(set(r['seconds'])==times and min(r['seconds'].values())>0,'Missing codec timing')
    require(0<=r['normal']<=180 and len(r['selection'])==len(r['refit'])==2 and
            r['selection'][1]<=r['selection'][0]+1e-8,'Codec objective')


def methods(p,tech,smoke):
    checks = tech['checks']
    require(checks['cases']==125 and set(checks['modes'])==set(k.OPT),'Sampler check matrix')
    for r in checks['modes'].values():
        require(set(r)=={'loss','output','grad','relative','update','resume'} and min(r.values())>=0,
                'Missing path checks')
    keys = {f'{n}/{r}' for n in PILOT for r in range(p['train_rounds'])}
    require(set(tech['micro'])==set(tech['codec'])==keys and set(tech['graph'])==set(PILOT),'Trial count')
    for key in keys:
        m,t = tech['micro'][key],tech['codec'][key]
        rev = int(key.split('/')[-1])%2
        for rec,labels in ((m,k.MODES),(t,enc.KINDS)):
            require(rec['order']==list(labels[::-1] if rev else labels),'Timing order')
        require(set(m['rows'])==set(k.MODES) and len({r['stream'] for r in m['rows'].values()})==1
                and len({r['initial'] for r in m['rows'].values()})==1,'Implementation arms or batch stream')
        for r in m['rows'].values():
            require(r['steps']==p['micro_steps'] and r['seconds']>0 and valid(r['stream']) and r['loss']>=0,
                    'Invalid micro timing')
            peak(r['memory'],smoke)
        require(set(t['variants'])==set(enc.KINDS) and set(t['refit'])=={'original','cache'}
                and set(t['times'])=={*enc.KINDS,'original','cache'} and min(t['times'].values())>0
                and all(valid(x['selected']) for x in t['variants'].values())
                and all(valid(x) for x in t['refit'].values()),'Codec trial')
        require(set(t['blocks'])==set(map(str,range(6))) and all(0<used<=n==(p['side']>>(int(l)+2))**2
                for l,(used,n) in t['blocks'].items()),'BC7 reach')
    for item in tech['graph'].values():
        require(item['status'] in ('ok','different','unsupported','unavailable'),'Graph state')
        if item['status'] in ('ok','different'):
            require(item['steps']==p['micro_steps'] and min(item[x] for x in ('eager','capture','replay'))>0,
                    'Graph timing')
        elif item['status']=='unsupported':
            require(valid(item['message_hash']),'Missing capture error')
        else:
            require(smoke or tech['mode']=='original','Missing CUDA Graph test')
    require(tech['mode']==k.lock_mode(checks,tech['micro'].values()) and
            tech['plan']==enc.lock_codec(list(tech['codec'].values())),'Implementation lock')


def pilot(p,raw,smoke):
    rows = raw['screen']
    require(set(rows)=={n+'/'+r for n in PILOT for r in RECIPES},'Pilot matrix')
    for name in PILOT:
        base = rows[name+'/random']
        streams = {}
        for recipe_name in RECIPES:
            row = rows[name+'/'+recipe_name]
            require(base['initial']==row['initial'] and base['pools']==row['pools'],'Pilot input drift')
            require([m['step'] for m in row['points']]==study.targets(p,recipe_name),'Pilot checkpoints')
            for m in row['points']:
                require(valid(m['stream']) and streams.setdefault(m['step'],m['stream'])==m['stream']
                        and valid(m['id']) and m['increment_s']>=0 and m['init_s']>=0,'Pilot metadata')
                peak(m['memory'],smoke)
                details(m['details'],raw['technical']['plan'],m['step']==0)
    require(raw['lock']==study.freeze(p,rows),'Invalid recipe lock')


def check_regions(regions,lods,n):
    counts = regions['counts']
    require(len(counts)==256 and min(counts)>=0 and sum(counts)==n and len(regions['angles'])==n
            and all(0<=x<=180 for x in regions['angles']),'Spatial probe coverage')
    for vals,metric in zip(regions['mse_sums'],lods,strict=True):
        require(len(vals)==256 and min(vals)>=0 and
                math.isclose(sum(vals)/n,metric['mse_channel'],rel_tol=1e-5,abs_tol=1e-10),'Spatial MSE')


def models(meta,raw):
    p,smoke = meta['recipe'],meta['smoke']
    order = [f'{a}/{i}/{n}' for a,i,n in study.tasks(p)]
    require(raw['order']==order and set(raw['models'])==set(order),'Incomplete model matrix or trial order')
    streams,initial,pools = {},{},{}
    for key,row in raw['models'].items():
        tag,seed,name = key.split('/')
        config = study.strategy(tag,p,raw['technical'],raw['lock'])
        arm,steps = config['arm'],config['steps']
        spec = pc.budget(p,arm)
        m = row['model']
        source = raw['inputs'][name]
        require(config==row['config'] and m['key']==pc.key(seed,name,arm) and
                all(m[x]==v for x,v in spec.items()) and m['identity']==digest([digest(meta),m['key']])
                and m['source']==source['source'] and m['tail_hash']==[x['sha256'] for x in source['tail']]
                and len(m['layers'])==len(fit.sizes(m['arch'],m['grid'])) and
                all(valid(x) for x in [m['id'],m['weights'],m['source'],*m['layers'],*m['tail_hash']]),
                'Model identity, source or byte budget '+key)
        require(len(set(row['pools']))==5 and all(valid(x) for x in row['pools']) and
                pools.setdefault(name,row['pools'])==row['pools'] and
                (name not in PILOT or row['pools']==raw['screen'][name+'/random']['pools']),'Pool drift')
        require(valid(row['initial']) and initial.setdefault((name,seed,arm),row['initial'])==row['initial']
                and valid(row['stream']) and streams.setdefault((name,seed,steps),row['stream'])==row['stream'],
                'RNG or initialization drift '+key)
        if config['mode']=='original' and steps:
            require(valid(row['indices']) and valid(row['common']),'Missing original stream hashes')
        details(row['details'],config['plan'])
        times = row['seconds']
        require(min(times.values())>=0 and times['through_accept']>times['to_export']>0 and
                abs(times['through_accept']-times['to_export']-times['readback'])<1e-4 and
                abs(times['to_export']-sum(times[x] for x in ('inputs','init','joint','codec_validation','export')))<1e-4,
                'Unbalanced timings '+key)
        for stage in ('training','codec','readback'):
            peak(row['peaks'][stage],smoke)
        gpu = row['native']
        shader = shader26.compute(arm,p['codec']['probes']*41)
        require((smoke or gpu['gpu']==meta['gpu']) and valid(gpu['values']) and
                gpu['binding']['shader_sha']==sha(shader.encode()) and
                all(valid(gpu['binding'][x]) for x in ('spirv','packed_sha')),'Runtime binding')
        require(len(gpu['lods'])==41,'Missing LODs')
        if not smoke:
            check_regions(gpu['regions'],gpu['lods'],p['codec']['probes'])
        for i,v in enumerate(gpu['lods']):
            require(v['lod']==i/8 and 0<=v['mae']<=.005 and 0<=v['p99']<=.025
                    and 0<=v['normal_ang_p95']<=180 and 0<=v['mse_channel']<=1
                    and abs(v['psnr_channel']+10*math.log10(max(1e-12,v['mse_channel'])))<1e-4,
                    'Vulkan quality '+key)


def scenes(meta,raw):
    p = meta['recipe']
    controls = raw['controls']
    require(set(controls)=={'mask','reference','repeat','bc7'} and set(raw['replays'])=={'b0','ref','short'},
            'Missing controls or scene')
    neural = {name:row['capture'] for name,row in raw['replays'].items()}
    scene26.align({**controls,**neural})
    pixels = p['width']*p['height']
    for label,cap in {**controls,**neural}.items():
        arm = (B0 if label=='b0' else ARM) if label in neural else ('reference' if label=='repeat' else label)
        require(cap['mode']==arm and cap['driver']=='vulkan' and cap['method']=='forward_plus'
                and (meta['smoke'] or cap['gpu']==meta['gpu'])
                and cap['shader']==sha(shader26.spatial(arm).encode()),'Wrong replay configuration')
        if label in neural:
            require(cap['ids']=={n:raw['models'][f'{label}/0/{n}']['model']['id'] for n in pc.MATERIALS},
                    'Replay uses another export')
        for shot in pc.SLOTS:
            hashes = cap['tracks'][shot]['rgb']
            require(len(hashes)==len(set(hashes))==len(p['views'][shot]) and all(map(valid,hashes)),
                    'Missing replay frames')
    for shot in pc.SLOTS:
        masks = raw['coverage'][shot]
        require(len(masks)==len(p['views'][shot]),'Frame count')
        for i,counts in enumerate(masks):
            require(len(counts)==29 and min(counts)>=0 and sum(counts)==pixels and counts[0]<pixels,'Coverage')
            for replay in raw['replays'].values():
                seq = replay['frames'][shot]
                require(len(seq)==len(masks),'Scene length')
                frame = seq[i]
                require(len(frame['sse'])==29 and all(0<=v<=n*3*255**2 for v,n in zip(frame['sse'],counts)),
                        'Scene SSE')
                if i:
                    require(0<=frame['temporal_pixels']<=pixels and
                            0<=frame['temporal_sse']<=frame['temporal_pixels']*3*510**2,'Temporal error')


def validate(meta,raw):
    p = meta['recipe']
    require(set(raw['inputs'])==set(pc.MATERIALS),'Materials')
    for item in raw['inputs'].values():
        for channel in ('reference','tail','bc7'):
            imgs = item[channel]
            require(len(imgs)==3 and all('file' not in a and valid(a['sha256']) for a in imgs),'Input hashes')
        require(sum(a['size'] for a in item['tail'])==pc.budget(p,ARM)['tail'],'Tail budget')
    methods(p,raw['technical'],meta['smoke'])
    pilot(p,raw,meta['smoke'])
    models(meta,raw)
    scenes(meta,raw)


def verify(folder,smoke=False):
    require(folder.is_dir() and {p.name for p in folder.iterdir()}=={'manifest.json','raw.json'},
            'Expected exactly manifest.json and raw.json in '+str(folder))
    manifest = read(folder/'manifest.json')
    meta = manifest['run']
    require(meta['experiment']=='TRAIN-008' and meta['smoke'] is smoke and meta['code']==signature()
            and meta['engine']==pc.old.ENGINE and meta['pc']==PC and meta['trainer']==pc.old.TRAIN
            and meta['recipe']==recipe(smoke) and meta['assets']==pc.old.assets25.REV
            and meta['manifest']==digest(read(pc.old.HERE/'assets.json'))
            and (smoke or meta['device']=='cuda' and '5060 Ti' in meta['gpu'])
            and digest(meta)==manifest['session'],'Wrong archive identity')
    raw = read(folder/'raw.json')
    require(manifest['raw']==digest(raw),'Archive digest mismatch')
    validate(meta,raw)
    progress(f'VERIFIED TRAIN-008 {"smoke" if smoke else "formal"} {len(raw["models"])} models {digest(manifest)}')
