"""Fail closed on incomplete matrices, stale deployments, timing orders and image drift."""
import math
from pathlib import Path
import numpy as np
from PIL import Image

from plan26 import (ARMS, BINS, CAPTURES, CODEC, HERE, MODES, PATTERNS, PRIMARY, SHOTS, SLOTS,
                    TARGETS, arch, base_arm, budget, digest, file_hash, key, old, progress, read,
                    recipe, require, sha, signature, training_key)
import bench26
import scene26
import shader26
from scene26 import counts, decode_mask, deployed_arm, errors
from plan018 import sizes
from verify25 import is_hash


def check_stats(p,stats,arm):
    require(stats['step']==p['knots'][-1] and len(stats['loss'])==4
            and all(is_hash(stats[k]) for k in ('initial','initial_grid','common','indices','anchor'))
            and len(stats['select'])==len(stats['refit'])==2
            and stats['select'][1]<=stats['select'][0]+1e-8, 'Incomplete or invalid trajectory '+arm)
    stages = {'float','half','u8','fast','pick','qat','final',*(f'only_0_{i}' for i in range(6))}
    times = {'basis','encode','qat','select','refit'}
    if arch(arm)=='B0':
        stages.update(f'only_1_{i}' for i in range(5))
    if arm=='g2_focus':
        stages.add('focus')
        times.add('focus')
        require(len(stats['focus'])==2 and stats['focus'][1]<=stats['focus'][0]+1e-8,'Focus sweep')
    else:
        require(not stats['focus'],'Unexpected extra selection')
    curves = stats['stage_mse']
    require(set(curves)==stages and all(len(v)==41 and all(0<=x<=1 for x in v) for v in curves.values()),
            'Stage curves '+arm)
    require(set(stats['seconds'])==times and min(stats['seconds'].values())>=0
            and min(stats['train_s'],stats['codec_and_probes_s'])>=0, 'Missing stage time')
    search = arm in ('g2_scale','g2_basis')
    require(set(stats['basis'])==({'1','3','5'} if search else set()),'Basis levels')
    for item in stats['basis'].values():
        require(item['after']<=item['before'] and item['scale']>0 and
                0<=item['selected']<=1+(p['rotations'] if arm=='g2_basis' else 0),'Invalid basis choice')


def check_models(meta,raw):
    p = meta['recipe']
    train = training_key(meta)
    side = p['side']
    rows = raw['models']
    require(set(rows)=={key(i,n,a) for i in p['seeds'] for n in TARGETS for a in ARMS},'Incomplete matrix')
    require(set(raw['controls'])==set(TARGETS),'Incomplete control materials')
    for name in TARGETS:
        control = raw['controls'][name]
        require(is_hash(control['source']), 'Source identity')
        for kind in ('reference','tail','bc7'):
            n = side//64 if kind=='tail' else side
            size = old.chain_bytes(n) if kind=='bc7' else 8*sum((n>>i)**2 for i in range(n.bit_length()))
            require([x['name'] for x in control[kind]]==['tex_c','tex_n','tex_m'] and
                    all(x['side']==n and x['size']==size and is_hash(x['sha256']) and 'file' not in x
                        for x in control[kind]),'Direct/reference chain '+name)
        for seed in p['seeds']:
            streams,grids,ids = set(),set(),set()
            for arm in ARMS:
                k = key(seed,name,arm)
                model = rows[k]
                spec = budget(p,arm)
                require(all(model[x]==v for x,v in spec.items()) and model['identity']==digest([train,k])
                        and model['key']==k and model['source']==control['source']
                        and is_hash(model['id']) and is_hash(model['weights']),'Model identity or bytes '+k)
                dims = sizes(model['arch'],model['grid'])
                for ((i,j),n),level in zip(dims.items(),model['levels'],strict=True):
                    require(level==dict(chain=str(i),level=j,side=n,format='bc7',size=16*((n+3)//4)**2,
                                        sha256=level['sha256']) and is_hash(level['sha256']),'BC7 layout')
                stats = model['stats']
                check_stats(p,stats,arm)
                origin = key(seed,name,base_arm(arm))
                require(stats['origin']==origin and stats['anchor']==rows[origin]['stats']['anchor'],
                        'Float trajectory mismatch '+k)
                streams.add((stats['common'],stats['indices']))
                if model['arch']=='G2' and model['grid']==side:
                    grids.add(stats['initial_grid'])
                if arm not in CODEC:
                    ids.add(model['id'])
                    trace = stats['exposure']
                    require([t['step'] for t in trace]==p['knots'],'Exposure checkpoints')
                    for t in trace:
                        require([(r['chain'],r['mip'],r['texels']) for r in t['update']]==
                                [(i,j,n*n) for (i,j),n in dims.items() if i+j<=5] and
                                len(t['samples'])==6 and min(t['times'].values())>=0,'Exposure layers')
                        for layer in t['update']:
                            for label in ('taps','weight','gradient_steps','l1_path'):
                                r = layer[label]
                                require(0<=r['zero']<=1 and 0<=r['p10']<=r['p50']<=r['p90']
                                        and r['total']>=0,'Invalid training counters')
            require(len(streams)==len(grids)==1 and len(ids)==len(PRIMARY),
                    'Unpaired training stream, initialization or duplicate primary export')


def check_gpu(meta,info):
    require(info['method']=='forward_plus' and info['driver']=='vulkan' and info['gpu'] and
            (meta['smoke'] or info['gpu']==meta['gpu']), 'Unexpected rendering device')


def check_quality(q,j,tag):
    def pair_ok(mse,psnr):
        return 0<=mse<=1 and math.isclose(psnr,-10*math.log10(max(1e-12,mse)),abs_tol=1e-6)
    visible = 3*(q['albedo_mse']+q['normal_mse'])+q['roughness_mse']+q['metalness_mse']
    require(q['lod']==j/8 and 0<=q['mae']<=.005 and 0<=q['p99']<=.025
            and pair_ok(q['mse8'],q['psnr8']) and pair_ok(q['mse_channel'],q['psnr_channel'])
            and abs(9*q['mse_channel']-q['ao_mse']-visible)<1e-5 and abs(visible-8*q['mse8'])<1e-5
            and all(pair_ok(q[k+'_mse'],q[k+'_psnr']) for k in
                    ('albedo','albedo_linear','normal','roughness','metalness','ao'))
            and 0<=q['normal_ang_mean']<=180 and 0<=q['normal_ang_p95']<=180
            and all(math.isfinite(x) for x in q.values()),'Vulkan error or inconsistent metrics '+tag)


def check_rd(meta,raw):
    p = meta['recipe']
    n = 41*p['codec']['probes']
    require(set(raw['rd'])=={f'{i}/{name}' for name in TARGETS for i in p['seeds']},'Incomplete RD matrix')
    probes,masks = set(),set()
    for k,info in raw['rd'].items():
        check_gpu(meta,info)
        seed,name = info['seed'],info['material']
        programs = bench26.programs(seed)
        require(k==f'{seed}/{name}' and set(info['arms'])==set(programs) and info['count']==n
                and is_hash(info['mask']) and is_hash(info['probes']), 'RD metadata '+k)
        probes.add(info['probes'])
        masks.add(info['mask'])
        expected = ([i,pat,tag] for i,order in enumerate(bench26.schedule(p,seed))
                    for pat in range(1,len(PATTERNS)+1) for tag in order)
        for a,b in zip(info['timings'],expected,strict=True):
            require(len(a)==4 and a[:3]==b and a[3]>0,'Missing or reordered GPU timestamps')
        for tag,(arm,part) in programs.items():
            rec = info['arms'][tag]
            target = raw['models'][key(seed,name,deployed_arm(arm))]
            require(rec['model']==target['id'] and rec['shader_sha']==sha(shader26.compute(arm,n,part).encode())
                    and rec['uniform_bytes']==16*shader26.vec_count(arm)
                    and all(is_hash(rec[i]) for i in ('packed_sha','gpu_values','spirv'))
                    and rec['static']['ops']>0 and rec['static']['sample_explicit_lod']>0,'Wrong RD binding '+tag)
            if tag not in ARMS:
                require(0<=rec['max_vs_model']<=.0001,'Transformed shader differs from original '+tag)
                continue
            require(len(rec['quality'])==41,'Missing LODs '+tag)
            for i,q in enumerate(rec['quality']):
                check_quality(q,i,tag)
    require(len(probes)==len(masks)==1,'Unpaired probes or masks')
    for name in TARGETS:
        for arm in ARMS:
            # Deployment hashes can tie, especially when the identity basis wins.
            records = [raw['rd'][f'{seed}/{name}']['arms'][arm] for seed in p['seeds']]
            require(len({r['shader_sha'] for r in records})==1,'Seed-dependent shader')


def check_scene(meta,raw):
    p = meta['recipe']
    caps = raw['captures']
    require(set(caps)==set(CAPTURES) and set(raw['pixels'])==set(raw['errors'])==set(SLOTS),'Incomplete scene')
    require(all(v['cycle'] is None for v in caps.values()),'Quality capture marked as timed')
    scene26.align(caps)
    timed = list(scene26.orders(p))
    require([(c['cycle'],c['mode']) for c in raw['viewport']]==timed,'Viewport order or count')
    poses_by_track = {}
    for label,c in [*caps.items(),*((c['mode'],c) for c in raw['viewport'])]:
        mode = 'reference' if label=='repeat' else label
        timing = c['cycle'] is not None
        require(timing or c is caps[label],'Unexpected capture')
        views = scene26.timed_views(p) if timing else p['views']
        check_gpu(meta,c)
        require(c['mode']==mode and c['shader']==sha(shader26.spatial(mode).encode())
                and set(c['tracks'])==set(views),'Wrong rendering path')
        neural = mode not in ('mask','reference','bc7')
        a = deployed_arm(mode)
        expected = {n:raw['models'][key(0,n,a)]['id'] for n in TARGETS} if neural else {}
        require(c['ids']==expected and set(c['materials'])==set(TARGETS),'Scene binding mismatch')
        for name,idx in TARGETS.items():
            item = c['materials'][name]
            require(item['index']==idx and item['surfaces']>0, 'Invisible material')
            if mode!='mask':
                textures = {'tex_c','tex_n','tex_m'}
                if neural:
                    textures.add('atlas')
                    if arch(mode)=='B0':
                        textures.add('coarse')
                    rd = raw['rd']['0/'+name]['arms'][mode]
                    require(item['packed_sha']==rd['packed_sha'] and item['uniform_bytes']==rd['uniform_bytes']
                            and rd['model']==c['ids'][name],'RD and spatial binding mismatch '+mode)
                require(set(item['bound'])==textures,'Shader samplers')
                for tex,desc in item['bound'].items():
                    n = p['side']//64 if neural else p['side']
                    if tex in ('atlas','coarse'):
                        n = p['grids'][a] >> int(tex=='coarse')
                    require(desc[:3]==[n,n,n.bit_length()],'Incorrect texture descriptor')
        for track,poses in views.items():
            t = c['tracks'][track]
            require(is_hash(t['poses']),'Pose hash')
            if timing:
                require(t['poses']==poses_by_track.setdefault(track,t['poses']) and len(t['times'])==len(poses)
                        and all(len(v)==3 and min(v)>=0 for v in t['times']) and any(v[1]>0 for v in t['times']),
                        'Viewport timestamp or pose drift')
            else:
                require(all(map(is_hash,t['rgb'])) and len(set(t['rgb']))==len(t['rgb'])==len(poses),
                        'Frame hash mismatch')
    for track,poses in p['views'].items():
        require(len(poses)==len(raw['pixels'][track])==len(raw['errors'][track]), 'Frame count')
        for j,(pixels,row) in enumerate(zip(raw['pixels'][track],raw['errors'][track])):
            require(len(pixels)==1+len(BINS)*len(TARGETS) and sum(pixels)==p['width']*p['height']
                    and min(pixels)>=0 and sum(pixels[1:])>0 and set(row)==set(MODES[1:]), 'Coverage')
            for arm,value in row.items():
                require(len(value['sse'])==len(pixels) and
                        all(0<=v<=3*255**2*n for v,n in zip(value['sse'],pixels)), 'Invalid RGB sums')
                if j:
                    n = value['temporal_pixels']
                    require(0<n<=sum(pixels[1:]) and 0<=value['temporal_sse']<=3*510**2*n,'Invalid temporal sums')


def check_pictures(root,meta,raw,pics):
    p = meta['recipe']
    require(set(pics)=={f'screenshots/{shot}/{a}.png' for shot in SHOTS for a in ('mask',*MODES)},
            'Unexpected picture set')
    for shot in SHOTS:
        frames = {}
        for arm in ('mask',*MODES):
            name = f'screenshots/{shot}/{arm}.png'
            path = root/name
            require(file_hash(path)==pics[name],'PNG checksum '+name)
            with Image.open(path) as im:
                require(im.format=='PNG' and im.mode=='RGB' and im.size==(p['width'],p['height']), 'PNG layout')
                frames[arm] = np.array(im)
            record = raw['captures'][arm]['tracks'][shot]
            require(sha(frames[arm].tobytes())==record['rgb'][0],'PNG pixel mismatch '+name)
        ids = decode_mask(frames['mask'])
        require(counts(ids).tolist()==raw['pixels'][shot][0],'Mask count mismatch')
        for arm in MODES[1:]:
            require(errors(frames[arm],frames['reference'],ids)[0]==raw['errors'][shot][0][arm],
                    'Static error mismatch '+arm)



def verify(root,smoke=False):
    root = Path(root)
    manifest = read(root/'manifest.json')
    meta = manifest['run']
    require(meta['experiment']=='EXP-026' and meta['smoke'] is smoke and meta['engine']==old.ENGINE
            and meta['recipe']==recipe(smoke) and meta['trainer']==old.TRAIN and meta['assets']==old.assets25.REV
            and meta['manifest']==digest(read(old.HERE/'assets.json')) and meta['code']==signature()
            and meta['training_code']==signature(True) and
            (smoke or (meta['device']=='cuda' and '5060 Ti' in meta['gpu'] and meta['driver'] and meta['cuda'])),
            'Protocol mismatch')
    require({x.relative_to(root).as_posix() for x in root.rglob('*') if x.is_file()}
            =={'manifest.json','raw.json','CREDITS.md',*manifest['pictures']}, 'Unexpected files')
    require((root/'CREDITS.md').read_text('utf8')==(HERE/'CREDITS.md').read_text('utf8'), 'Missing attribution')
    raw = read(root/'raw.json')
    require(digest(raw)==manifest['raw'] and set(raw)=={'controls','models','rd','captures','viewport',
            'pixels','errors'}, 'Raw checksum or schema')
    check_models(meta,raw)
    check_rd(meta,raw)
    check_scene(meta,raw)
    check_pictures(root,meta,raw,manifest['pictures'])
    count = len(raw['models'])
    timings = sum(len(v['timings']) for v in raw['rd'].values())
    progress(f"VERIFIED EXP-026 {'smoke' if smoke else 'formal'} models={count} LOD={41*count} "
             f"RD={timings} viewport={len(raw['viewport'])} PNG={len(manifest['pictures'])} {digest(manifest)}")
    return digest(manifest)
