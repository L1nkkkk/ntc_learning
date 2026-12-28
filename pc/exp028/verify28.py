"""Portable validation, performed before an archive is eligible for upload."""
import numpy as np
from PIL import Image
from plan28 import (ARMS, B, D, F, DIRECT, FP, BYTES, HERE, LEVELS, TRACKS, active, buffer,
                    digest, file_hash, inputs27, labels, p, pc_probe as probe, read, recipe,
                    require, schedule, sha, spatial)


def signature():
    source = [f for f in HERE.iterdir() if f.suffix in ('.py','.gd') and not f.name.startswith('test')]
    source += [HERE.parent/'exp027'/fn for fn in ('inputs27.py','bench27.py','rank_edges.py',
              'shader27.py','measure27.gd','pins.json')]
    return digest([p.signature(),{x.name:sha(x.read_bytes().replace(b'\r\n',b'\n')) for x in source}])


def check_compute(row,smoke,gpu):
    require(set(row['arms'])==set(probe.NAMES) and not row['skipped'],'Missing Vulkan programs')
    require(row['driver']=='vulkan' and row['method']=='forward_plus' and row['gpu']==gpu,'Renderer')
    require(max(row['equivalence'].values())<=1.e-4 and len(row['equivalence'])==3,'FR parity')
    for arm,rec in row['arms'].items():
        a = np.asarray(rec['by_lod'])
        require(a.shape==(41,3) and np.isfinite(a).all() and (a>=0).all() and
                a[:,0].max()<=.005 and a[:,1].max()<=.025 and rec['max_mixed']<1.e-4,'CPU port')
        if arm in (DIRECT,*ARMS):
            curve = np.asarray(rec['mse'])
            db = -10*np.log10(curve.clip(1.e-12))
            require(curve.shape==(41,) and (curve>=0).all() and np.isfinite(curve).all()
                    and np.isclose(rec['q35'],db[np.arange(41)%8!=0].mean())
                    and np.isclose(rec['lod0'],db[0]),'Q35 mismatch')
    if not smoke:
        ns = np.zeros((9,len(probe.PATTERNS),len(probe.NAMES)))
        require(row['size']==[2560,1440] and row['patterns']==list(probe.PATTERNS)
                and row['labels']==list(probe.NAMES),'Compute protocol')
        for i,k,name,t in row['timings']:
            j = probe.NAMES.index(name)
            require(0<=i<9 and 1<=k<=len(probe.PATTERNS) and ns[i,k-1,j]==0 and t>0,'Timestamp')
            ns[i,k-1,j] = t
        require(np.all(ns>0) and np.allclose(np.median(ns,axis=0)/1000,row['median_us']),'Compute times')


def check_masks(info,r,size,tracks):
    require(info['size']==size and set(info['pixels'])==set(tracks),'Missing ID pass')
    n = len(r['targets'])
    for k,counts in info['pixels'].items():
        a = np.asarray(counts)
        require(a.shape==(len(r['views'][k]),n,7) and a.dtype.kind in 'iu' and (a>=0).all()
                and np.all(a.sum(axis=(1,2))<=np.prod(size)), 'Bad mask counts')
        if k in TRACKS:
            require(a[:,:,:6].sum()>0,'Empty LOD mask')


def check_timing(row,r,size,i,gpu):
    require(row['size']==size and row['order']==schedule(r,i) and row['gpu']==gpu
            and set(row['runs'])==set(labels(r)),'Incomplete paired round')
    for label,tracks in row['runs'].items():
        require(set(tracks)==set(TRACKS),'Missing path '+label)
        for rec in tracks.values():
            t = np.asarray(rec['samples'])
            require(t.shape==(r['timing_frames'],3) and np.isfinite(t).all() and (t[:,1]>0).all() and
                    np.allclose(rec['gpu_ms'],np.percentile(t[:,1],[50,95])),'Missing or wrong GPU timing')


def validate(meta,data,folder,smoke):
    r = recipe(smoke)
    names = list(r['targets'])
    gpu = data['quality']['images']['gpu']
    require(meta['experiment']=='EXP-028' and meta['smoke']==smoke and digest(r)==digest(meta['recipe'])
            and meta['signature']==signature(),'Version mismatch')
    if not smoke:
        require('5060 ti' in gpu.lower() and meta['gpu']==gpu and meta['os']=='Windows','Formal GPU')
    require(set(names)==set(data['materials'])==set(data['compute']),'Incomplete materials')
    require(len(set(t['source'] for t in data['materials'].values()))==len(names),'Duplicate source')
    for name,row in data['materials'].items():
        require(row['slot']==r['targets'][name] and set(row['models'])==set((DIRECT,*ARMS)),'Wrong models')
        for a,model in row['models'].items():
            s = model['storage']
            require(len(model['id'])==64 and len(s['sha'])==64 and (smoke or s['bytes']==BYTES[a]) and
                    set(s['zstd'])==set(map(str,LEVELS)) and all(z['bytes']>0 and len(z['sha'])==64
                    for z in s['zstd'].values()),'Incomplete storage')
            if a==DIRECT:
                require(len(model['chains'])==3 and s['sha']==model['id'],'Missing direct BC7')
            else:
                require(model['ubo_bytes']==len(buffer(a,bytes(FP[a]))) and len(model['chains'])==1+(a==B),
                        'UBO/chain layout')
                if model['origin']=='lf2-pinned':
                    require(model['id']==inputs27.PINS['cohorts']['lf2'][p.key(0,name,a)],'Wrong LF2')
                else:
                    diag = model['codec']
                    require(model['origin']=='trained' and model['trace'][-1][0]==r['steps'] and
                            diag['active']==[list(k) for k in active(a)] and
                            diag['alc']['paths']==(128 if a in (D,F) else 64),'Missing training stages')
        check_compute(data['compute'][name],smoke,gpu)
    n = len(names)
    cap = data['quality']
    variants = ['reference',DIRECT]+[a+'-'+str(n) for a in ARMS]
    check_masks(cap['mask'],r,[r['width'],r['height']],r['views'])
    require(cap['images']['order']==variants and cap['images']['cameras']==cap['repeat']['cameras']
            ==cap['mask']['cameras'] and set(cap['frames'])==set(r['views']),'Unaligned views')
    expected = {f'screenshots/{k}/{v}.png' for v in variants for k in p.SHOTS}
    require(set(cap['screenshots'])==expected,'Missing screenshots')
    for rel,h in cap['screenshots'].items():
        f = folder/rel
        require(file_hash(f)==h,'Bad PNG '+rel)
        with Image.open(f) as im:
            require(im.mode=='RGB' and im.size==(r['width'],r['height']) and sha(im.tobytes())==
                    cap['frames'][f.parent.name][0][f.stem]['sha'],'Wrong screenshot '+rel)
    for k,frames in cap['frames'].items():
        require(len(frames)==len(r['views'][k]),'Missing quality frames')
        for frame in frames:
            require(set(frame)==set(variants+['repeat']) and frame['reference']['sse']==0,'Reference mismatch')
            for z in frame.values():
                require(len(z['target'])==n and min(z['target'])>=0 and sum(z['target'])<=z['sse'],'Bad SSE')
        count = int(np.asarray(cap['mask']['pixels'][k]).sum())
        require(sum(sum(f['repeat']['target']) for f in frames)<=count*3*255**2*10**-4.5,'Repeat mismatch')
    for size in r['sizes']:
        key = str(size[0])
        check_masks(data['coverage'][key],r,size,TRACKS)
        rounds = data['viewport'][key]
        require(len(rounds)==r['repeats'],'Missing paired round')
        for i,row in enumerate(rounds):
            check_timing(row,r,size,i,gpu)
            require(row['cameras']==rounds[0]['cameras'] and row['counts']==cap['images']['counts'],
                    'Viewport changed')
            require(row['shader']=={a:sha(spatial(a,r['side']).encode()) for a in (DIRECT,*ARMS)},
                    'Wrong scene shader')


def verify(folder,smoke=False):
    manifest = read(folder/'manifest.json')
    raw = read(folder/'raw.json')
    require(manifest['raw']==digest(raw),'Raw receipt failed')
    validate(manifest['run'],raw,folder,smoke)
    receipt = digest(manifest)
    print('VERIFIED EXP-028','smoke' if smoke else 'formal',receipt,flush=True)
    return receipt
