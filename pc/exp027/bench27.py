"""All 14 programs share the timestamp queue and the very same output sink."""
from pathlib import Path
import random
import copy
import numpy as np
import plan26 as p
import scene26
import bench26
from common21 import require, read, save, atomic, sha, progress
import shader27 as sh
import inputs27 as db
import models21
from inputs27 import HERE

PATTERNS = p.PATTERNS + sh.EXTRA
VIEW = sh.BASE + ('C2_static',)


def order(labels, n, seed):
    seq = list(labels)
    rng = random.Random(seed)
    result = []
    while len(result)<n:
        rng.shuffle(seq)
        for j in range(min(len(seq), n-len(result))):
            result.append(seq[j:]+seq[:j])
    return result


def inspect_spv(binary):
    out = bench26.spirv(binary)
    words = np.frombuffer(binary,'<u4').tolist()
    pos, strides, halves = 5, set(), 0
    while pos<len(words):
        size, op = divmod(words[pos],65536)
        if op==71 and words[pos+2]==6:  # OpDecorate ArrayStride
            strides.add(words[pos+3])
        if op==22 and words[pos+2]==16:
            halves += 1
        pos += size
    return dict(out, array_strides=sorted(strides), half_types=halves)


def probes(u):
    # In addition to contiguous rows, interleave all 3 central LOD groups in every wave.
    n = len(u)
    pts = np.zeros((42,n,4),'<f4')
    pts[:,:,:2] = u
    pts[:41,:,2] = np.arange(41)[:,None]/8
    mixed = np.resize([12,20,28,20,12,28],n)
    pts[41,:,2] = mixed/8
    seam = np.zeros((6,2,128,4),'<f4')
    seam[:,:,:,:2] = u[:128]
    seam[:,:,:,2] = np.array([1,2,3,4,1.5,2.5])[:,None,None]+np.array([-1.,1.])[None,:,None]/4096
    return np.concatenate([pts.reshape(-1,4),seam.reshape(-1,4)]), mixed


def check_output(tag, values, mixed, raw, truth):
    n = len(mixed)
    require(np.isfinite(values).all() and values.min()>=-.001 and values.max()<=1.001, 'invalid output '+tag)
    v = values[:42*n].reshape(42,n,9)
    err = abs(v[-1]-v[mixed,np.arange(n)])
    require(err.max()<.0001, f'{tag} disagrees between mixed and uniform lanes {err.max()}')
    seam = values[42*n:].reshape(6,2,128,9)
    jump = np.quantile(abs(seam[:,0]-seam[:,1]),.99,axis=(1,2))
    rows = []
    for j in range(41):
        diff = abs(v[j]-db.expected(tag,j,raw))
        quality = v[j]-truth[j]
        mse = float(np.mean(quality.astype('f8')**2))
        mse8 = float(np.mean(quality[:,:8].astype('f8')**2))
        rows.append([float(diff.mean()),float(np.quantile(diff,.99)),float(diff.max()),mse,mse8])
    passed = all(q[0]<=.005 and q[1]<=.025 for q in rows)
    # Preserve negative precision results. The baseline and every FP32 port must pass.
    require(passed or tag in ('V3','V4','V5'), f'{tag}: bad LOD {[i for i,q in enumerate(rows) if q[0]>.005 or q[1]>.025]}')
    return dict(values=sha(values.tobytes()),mixed_max=float(err.max()),seam_p99=jump.tolist(),
                port_ok=passed,quality=rows)


def compute(s, name, bank, models, mask):
    out = s.path/'rd'/name
    done = out/'checked.json'
    if done.exists():
        d = read(done)
        require(d['key']==s.key and d['hash']==p.digest(d['data']) and
                d['data']['gpu_test']['mask']==sha(mask.tobytes()), 'stale RD checkpoint')
        for rank, row in d['data']['screen']['chain'].items():
            f = s.models/p.key(0,name,sh.X)/f'chain-r{rank}.ubo'
            require(sha(f.read_bytes())==row['ubo'], 'lost local UBO')
        return d['data']
    result, h, layers, heads, packed = db.screen(s, name)
    bits = [(s.models/p.key(0,name,k)/'weights.fp16').read_bytes() for k in (sh.B,sh.X)]
    buffers = sh.buffers(*bits,packed)
    b = s.p['bench']
    uv = models21.points(128 if s.smoke else 4096).numpy()
    pts, mixed = probes(uv)
    probe = out/'points.f32'
    atomic(probe,pts.tobytes()+mask.tobytes())
    chains = {a:scene26.model_input(s,models,0,name,a)['chains'] for a in (sh.B,sh.X)}
    chains[sh.DIRECT] = [dict(img,mips=s.p['side'].bit_length()) for img in bank[name]['bc7']]
    request = dict(points=probe.as_posix(),count=len(pts),chains=chains,arms={},
                   orders=order(sh.VARIANTS,b['rounds'],27001),warm=b['warm'],patterns=len(PATTERNS))
    for tag in sh.VARIANTS:
        code = sh.compute(tag,len(pts),s.p['side'])
        fn = out/(tag+'.bin')
        atomic(fn,buffers[tag])
        atomic(out/(tag+'.comp'),code.encode())
        request['arms'][tag] = dict(arch=tag if tag in sh.BASE else sh.X,packed=fn.as_posix(),
                                    shader=code,half=tag in ('V4','V5'))
    rd = copy.copy(s)
    rd.width,rd.height = b['width'],b['height']
    progress(f'{name}: Vulkan timestamps, 18 LOD patterns')
    info = rd.godot(HERE/'measure27.gd',out,request)
    info.update(probes=sha(pts.tobytes()),mask=sha(mask.tobytes()),count=len(pts))
    progress(f'{name}: independent BC7 and 41-LOD checks')
    raw,truth = db.references(s,name,bank,uv,h,layers,heads)
    for tag, rec in info['arms'].items():
        spv = (out/(tag+'.spv')).read_bytes()
        require(sha(spv)==rec['spirv'] and rec['packed_sha']==(sha(buffers[tag]) if buffers[tag] else '')
                and rec['shader_sha']==sha(request['arms'][tag]['shader'].encode()), 'RD binding '+tag)
        values = np.fromfile(out/(tag+'.f32'),'<f4').reshape(len(pts),9)
        rec.update(static=inspect_spv(spv), **check_output(tag,values,mixed,raw,truth))
    report = dict(screen=result,gpu_test=info)
    save(done,dict(key=s.key,hash=p.digest(report),data=report))
    return report


def mask_proxy(s, bank, models):
    # One fixed walk frame, as EXP-026. Do not retain entire trajectories for the proxy.
    short = copy.copy(s)
    short.p = dict(s.p,views={'walk':s.p['views']['walk'][:2]})
    capture = scene26.capture(short,bank,models,'mask')
    mask = bench26.mask_proxy(short)
    require(np.count_nonzero(mask)>0, 'no visible targets')
    return mask, capture


def viewport(s,bank,models,tag,cycle):
    if tag in sh.BASE:
        return scene26.capture(s,bank,models,tag,cycle)
    require(tag=='C2_static','unknown spatial arm')
    specs = scene26.bindings(s,bank,models,sh.X)
    for item in specs:
        path = s.models/p.key(0,item['name'],sh.X)/'chain-r2.ubo'
        item.update(packed=path.as_posix(),packed_sha=sha(path.read_bytes()))
    views = scene26.timed_views(s.p)
    cfg = dict(mode=sh.X,arm=tag,gltf=(p.old.assets25.ASSETS/'Sponza.gltf').as_posix(),materials=specs,
               shader=sh.spatial(tag),timing=True,warm=s.p['viewport']['warm'],uniform_bytes=165*16,
               paths={k:[[a,b,[0,1,0]] for a,b,_ in v] for k,v in views.items()},
               fov={k:v[0][2] for k,v in views.items()})
    folder = s.path/'viewport'/str(cycle)/tag
    identity = p.digest([s.key,tag,cycle,cfg])
    done = folder/'checked.json'
    info = read(folder/'result.json') if done.exists() else s.godot(p.HERE/'level26.gd',folder,cfg,scene=True)
    require(info['size']==[s.width,s.height] and info['scale']==1 and not info['taa']
            and not any(info['camera_lock'].values()) and info['surfaces']==103 and info['vsync']==0
            and info['fps_limit']==0 and info['shader_sha']==sha(cfg['shader'].encode())
            and info['arm']==tag,'viewport drift')
    row = dict(gpu=info['gpu'],method=info['method'],driver=info['driver'],materials=info['materials'],
               tracks={},shader=info['shader_sha'],mode=tag,cycle=cycle,
               ids={v['name']:v['model_id'] for v in specs})
    for track, frames in views.items():
        part = info['tracks'][track]
        require(part['effective_count']==len(frames)==len(part['views'])==len(part['times']), 'camera count')
        row['tracks'][track] = dict(poses=p.digest(part['views']),times=part['times'])
    receipt = dict(key=identity,content=p.digest(row))
    if done.exists():
        require(read(done)==receipt,'changed Chain viewport')
    else:
        save(done,receipt)
    return row
