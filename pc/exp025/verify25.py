"""Portable checks, including pixel-exact recomputation for all static views."""
import math
import re

import numpy as np
from PIL import Image

from plan25 import (ARM,BINS,CAPTURES,ENGINE,HERE,MODES,SHOTS,SLOTS,TARGETS,TRAIN,assets25,
                    budget,chain_bytes,digest,file_hash,progress,read,recipe,require,sha,shader,signature)
from scene25 import align,counts,decode_mask,errors
from plan018 import sizes


def is_hash(v):
    return isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) is not None


def check_models(meta,raw):
    p = meta['recipe']
    key = digest(meta)
    side = p['side']
    rows = raw['models']
    require(set(rows)=={n+'/'+a for n in TARGETS for a in ARM},'Incomplete matrix')
    require(set(raw['controls'])==set(TARGETS),'Incomplete control materials')
    probes = set()
    for name in TARGETS:
        control = raw['controls'][name]
        require(is_hash(control['source']), 'Source identity')
        for kind in ('reference','tail','bc7'):
            n = side//64 if kind=='tail' else side
            size = chain_bytes(n) if kind=='bc7' else 8*sum((n>>i)**2 for i in range(n.bit_length()))
            require([x['name'] for x in control[kind]]==['tex_c','tex_n','tex_m'] and
                    all(x['side']==n and x['size']==size and is_hash(x['sha256']) and 'file' not in x
                        for x in control[kind]),'Direct/reference chain '+name)
        streams = set()
        for arm,arch in ARM.items():
            rec = rows[name+'/'+arm]
            model,rd = rec['model'],rec['rd']
            grid = p['grids'][arm]
            planned = budget(side,arch,grid)
            require(all(model[k]==v for k,v in planned.items()) and model['identity']==digest([key,name,arm])
                    and model['session']==key and (model['name'],model['arm'],model['side'])==(name,arm,side)
                    and is_hash(model['id']) and is_hash(model['weights']),'Model identity or bytes')
            dims = sizes(arch,grid)
            for ((i,j),n),level in zip(dims.items(),model['levels'],strict=True):
                require(level==dict(chain=str(i),level=j,side=n,format='bc7',size=16*((n+3)//4)**2,
                                    sha256=level['sha256']) and is_hash(level['sha256']),'BC7 layout')
            stats = model['stats']
            require(stats['step']==p['knots'][-1] and len(stats['loss'])==4 and
                    stats['select'][1]<=stats['select'][0]+1e-8 and is_hash(stats['initial'])
                    and is_hash(stats['common']) and is_hash(stats['indices']), 'R2 stats')
            streams.add((stats['common'],stats['indices']))
            expected = [[n,n.bit_length(),chain_bytes(n)] for n in ([grid,grid//2] if arch=='B0' else [grid])]
            require(rd['layout']==expected and rd['method']=='forward_plus' and rd['driver']=='vulkan'
                    and rd['probes']==41*p['codec']['probes'] and (meta['smoke'] or rd['gpu']==meta['gpu'])
                    and is_hash(rec['gpu_values']) and is_hash(rec['probes']), 'Probe identity')
            probes.add(rec['probes'])
            require(len(rec['quality'])==41, '41 logical LOD samples required')
            for i,q in enumerate(rec['quality']):
                require(q['lod']==i/8 and 0<=q['mae']<=.005 and 0<=q['p99']<=.025 and
                        0<=q['mse8']<=1 and math.isclose(q['psnr8'],-10*math.log10(max(1e-12,q['mse8'])),abs_tol=1e-6)
                        and abs(9*q['mse_channel']-q['ao_mse']-8*q['mse8'])<1e-5 and
                        all(math.isfinite(x) for x in q.values()), 'Vulkan error or inconsistent metrics')
        require(len(streams)==1,'Training sample streams differ')
    require(len(probes)==1 and len({row['model']['id'] for row in rows.values()})==len(rows),
            'Reused model or unpaired UVs')


def check_scene(meta,raw):
    p = meta['recipe']
    caps = raw['captures']
    require(set(caps)==set(CAPTURES) and set(raw['pixels'])==set(raw['errors'])==set(SLOTS),'Incomplete scene')
    align(caps)
    for label,c in caps.items():
        mode = 'reference' if label=='repeat' else label
        require(c['mode']==mode and c['shader']==sha(shader(mode).encode())
                and (meta['smoke'] or c['gpu']==meta['gpu']) and c['method']=='forward_plus'
                and c['driver']=='vulkan' and set(c['tracks'])==set(SLOTS), 'Wrong rendering path')
        expected = {} if mode not in ARM else {n:raw['models'][n+'/'+mode]['model']['id'] for n in TARGETS}
        require(c['ids']==expected and set(c['materials'])==set(TARGETS),'Scene binding mismatch')
        for name,idx in TARGETS.items():
            item = c['materials'][name]
            require(item['index']==idx and item['surfaces']>0, 'Invisible material')
            if mode!='mask':
                textures = {'tex_c','tex_n','tex_m'}
                if mode in ARM:
                    textures.add('atlas')
                    if ARM[mode]=='B0':
                        textures.add('coarse')
                require(set(item['bound'])==textures,'Shader samplers')
                for tex,desc in item['bound'].items():
                    n = p['side'] if mode not in ARM else p['side']//64
                    if tex in ('atlas','coarse'):
                        n = p['grids'][mode] >> int(tex=='coarse')
                    require(desc[:3]==[n,n,n.bit_length()],'Incorrect texture descriptor')
        for track,poses in p['views'].items():
            t = c['tracks'][track]
            require(is_hash(t['poses']) and all(map(is_hash,t['rgb'])) and
                    len(set(t['rgb']))==len(t['rgb'])==len(poses),'Frame hash mismatch')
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
    manifest = read(root/'manifest.json')
    meta = manifest['run']
    require(meta['experiment']=='EXP-025' and meta['smoke'] is smoke and meta['engine']==ENGINE
            and meta['recipe']==recipe(smoke) and meta['trainer']==TRAIN and meta['assets']==assets25.REV
            and meta['manifest']==digest(read(HERE/'assets.json')) and meta['code']==signature()
            and (smoke or (meta['device']=='cuda' and '5060 Ti' in meta['gpu'])), 'Protocol mismatch')
    require({x.relative_to(root).as_posix() for x in root.rglob('*') if x.is_file()}
            =={'manifest.json','raw.json','CREDITS.md',*manifest['pictures']}, 'Unexpected files')
    require((root/'CREDITS.md').read_text('utf8')==(HERE/'CREDITS.md').read_text('utf8'), 'Missing attribution')
    raw = read(root/'raw.json')
    require(digest(raw)==manifest['raw'], 'Raw checksum')
    check_models(meta,raw)
    check_scene(meta,raw)
    check_pictures(root,meta,raw,manifest['pictures'])
    progress(f"VERIFIED EXP-025 {'smoke' if smoke else 'formal'} models=12 LOD=492 PNG=30 {digest(manifest)}")
    return digest(manifest)
