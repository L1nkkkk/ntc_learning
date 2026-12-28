"""Real BC7 compute checks and full-scene fixed-camera pairs."""
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from PIL import Image

from plan28 import (HERE, ARMS, B, X, F, D, DIRECT, TRACKS, assets25, atomic, armspec,
                    digest, fr, inputs27, m, pc_probe as probe, progress, read,
                    require, save, schedule, sha, source, spatial)
from models28 import sealed
import bench27
import rank_edges as edges


def godot(s,folder,script,cfg):
    folder.mkdir(parents=True,exist_ok=True)
    cfg['out'] = folder.as_posix()
    req = folder/'settings.json'
    save(req,cfg)
    result = folder/'result.json'
    if result.exists():
        result.replace(folder/'prior.json')
    project = s.path/'project'
    shadow = 512 if s.smoke else 4096
    project_text = ('config_version=5\n[application]\nconfig/name="EXP028"\n[rendering]\n'
                    f'lights_and_shadows/directional_shadow/size={shadow}\n'
                    'lights_and_shadows/directional_shadow/soft_shadow_filter_quality=2\n')
    atomic(project/'project.godot',project_text.encode())
    cmd = [str(s.exe),'--path',str(project),'--rendering-driver','vulkan','--audio-driver','Dummy',
           '--script',str(script),'--',str(req)]
    log = folder/'godot.log'
    with log.open('wb') as out:
        proc = subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT)
        t0 = time.monotonic()
        try:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic()-t0
                    progress(f'Godot {folder.name} {elapsed:.0f}s  {log}')
                    require(elapsed<1800,'Godot timeout '+str(log))
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=20)
    errors = [x for x in log.read_text('utf8',errors='replace').splitlines()
              if 'ERROR:' in x or 'SCRIPT ERROR' in x]
    require(not errors and proc.returncode==0 and result.exists(),f'Godot failed {log}: {errors[:3]}')
    info = read(result)
    require(info['method']=='forward_plus' and info['driver'].lower()=='vulkan','Wrong backend')
    require(s.smoke or '5060 ti' in info['gpu'].lower(),'Wrong Vulkan device')
    return info


def references(specs,side,uv):
    def features(a,n,lane=0,d=0):
        item = specs[a]['chains'][lane]
        return inputs27.sample_bc7(item['file'],item['side'],uv+d,n,True)
    def bits(a):
        return Path(specs[a]['packed']).with_name('weights.fp16').read_bytes()
    def weights(a):
        return np.frombuffer(bits(a),'<f2').astype('f8')
    x = features(X,6)
    w = weights(B)
    z = np.concatenate((features(B,6),features(B,5,1)[[0,0,1,2,3,4]]),-1)
    ref = {DIRECT:np.concatenate([inputs27.sample_bc7(i['file'],side,uv,6,False)
                                  for i in specs[DIRECT]['images']],-1),
           B:z@w[:72].reshape(9,8).T+w[72:],X:edges.endpoint(edges.inputs(x),edges.unpack(bits(X)))}
    d = np.array([2/side,0.])
    avg = (features(D,7,d=d)+features(D,7,d=-d))/2
    ordinary = features(D,7)
    for tag in probe.NAMES[3:]:
        w = weights(F if tag==F else D)
        feat = features(F,7) if tag==F else avg if tag in ('FR3_AF6','FR3_dual') else ordinary
        ref[tag] = fr.endpoints(feat,w[:72].reshape(9,8),np.broadcast_to(w[72:].reshape(-1,9),(6,9)))
    return ref


def compute(s,name,specs):
    out = s.path/'rd'/name
    size = s.p['side']
    width,height,rounds,warm = (192,104,1,0) if s.smoke else (2560,1440,9,4)
    u = m.points(s.p['codec']['probes'])
    uv = u.numpy()
    pts,mixed = bench27.probes(uv)
    fn = out/'points.f32'
    atomic(fn,pts.tobytes()+bytes(4*width*height))
    chains = {a:specs[a]['chains'] for a in ARMS}
    chains[DIRECT] = [dict(i,mips=size.bit_length()) for i in specs[DIRECT]['images']]
    cfg = dict(points=fn.as_posix(),count=len(pts),chains=chains,arms={},
               orders=bench27.order(probe.NAMES,rounds,28002),warm=warm,
               patterns=len(probe.PATTERNS),width=width,height=height)
    for tag in probe.NAMES:
        a = tag if tag in chains else D
        packed = out/(tag+'.bin')
        if tag in (DIRECT,B,X):
            buf = b'' if tag==DIRECT else Path(specs[tag]['packed']).read_bytes()
        else:
            data = np.fromfile(Path(specs[a]['packed']).with_name('weights.fp16'),'<f2').astype('f4')
            buf = probe.weights(tag,data[:72],data[72:].reshape(-1,9))
        atomic(packed,buf)
        cfg['arms'][tag] = dict(arch=a,shader=probe.shader(tag,len(pts),size),packed=packed.as_posix())
    info = godot(s,out,HERE.parent/'exp027/measure27.gd',cfg)
    ref = references(specs,size,uv)
    probe.verify(info,out,ref,mixed,cfg,s.smoke)
    mat,levels = source(name,size)
    phys = [m.ref.raw_to_physical_tensor(x,mat) for x in levels[:6]]
    y = np.stack([m.ref.sample_gt_lod(phys,u,k/8,mat).numpy() for k in range(41)])
    for tag in (DIRECT,*ARMS):
        vals = np.fromfile(out/(tag+'.f32'),'<f4',count=y.size).reshape(y.shape)
        mse = ((vals-y).astype('f8')**2).mean((1,2))
        db = -10*np.log10(mse.clip(1.e-12))
        metrics = m.ref.metrics_from_preds(torch.from_numpy(vals[0]),torch.from_numpy(y[0]),
                                           mat,m.ref.get_property_slices(mat))
        info['arms'][tag].update(mse=mse.tolist(),lod0=float(db[0]),
                                 q35=float(db[np.arange(41)%8!=0].mean()),
                                 normal95=float(metrics['normal_ang_p95']))
    return info


def jobs(r,kind,index):
    n = len(r['targets'])
    if kind=='mask':
        return [dict(label='mask',arm='mask',prefix=n)]
    if kind=='rgb':
        seq = ['reference',DIRECT]+[a+'-'+str(n) for a in ARMS]
    elif kind=='repeat':
        seq = ['repeat']
    else:
        seq = schedule(r,index)
    return [dict(label=z,arm=armspec(z,n)[0],prefix=armspec(z,n)[1]) for z in seq]


def replay(s,folder,bank,kind,size,index=0):
    r = s.p
    timed = kind=='timing'
    tasks = jobs(r,kind,index)
    variants = {}
    for job in tasks:
        a = job['arm']
        if a not in variants:
            items = bank[a] if a!='mask' else [dict(name=n,index=i,resolution=r['side'])
                                                for n,i in r['targets'].items()]
            variants[a] = dict(items=items,shader=spatial(a,r['side']),
                               bytes=Path(items[0]['packed']).stat().st_size if a in ARMS else 0)
        if not timed:
            (folder/job['label']).mkdir(parents=True,exist_ok=True)
    views = r['views']
    if timed:
        views = {k:[views[k][j%len(views[k])] for j in range(r['timing_frames'])] for k in TRACKS}
    elif kind=='mask' and size!=[r['width'],r['height']]:
        views = {k:views[k] for k in TRACKS}
    mode = tasks[0]['arm']
    cfg = dict(bank=variants,jobs=tasks,mode=mode,shader=variants[mode]['shader'],arm=mode,
               materials=variants[mode]['items'],gltf=(assets25.ASSETS/'Sponza.gltf').as_posix(),
               timing=timed,warm=r['timing_warm'] if timed else r['warm'],width=size[0],height=size[1],
               paths={k:[[a,b,[0,1,0]] for a,b,_ in v] for k,v in views.items()},
               fov={k:v[0][2] for k,v in views.items()})
    info = godot(s,folder,HERE/'replay28.gd',cfg)
    require(info['size']==size and info['surfaces']==103 and not info['taa'] and info['scale']==1
            and not any(info['camera_lock'].values()) and not info['fps_limit'] and not info['vsync'],
            'Unexpected viewport settings')
    counts = {}
    for a,spec in variants.items():
        row = info['bindings'][a]
        require(row['shader']==sha(spec['shader'].encode()),'Shader mismatch')
        for item in spec['items']:
            k = item['name']
            actual = row['materials'][k]
            require(actual['index']==item['index'] and actual['surfaces']>0 and
                    counts.setdefault(k,actual['surfaces'])==actual['surfaces'],'Surface mismatch '+k)
            if a in ARMS:
                require(actual['packed_sha']==sha(Path(item['packed']).read_bytes()),'UBO mismatch')
    if not s.smoke:
        require([sum(list(counts.values())[:n]) for n in r['stages']]==[11,44,69,83,88],'Binding counts')
    cameras,runs = {},{}
    for job in tasks:
        label = job['label']
        run = info['runs'][label]
        require(run['changed']==sum(list(counts.values())[:job['prefix']]),'Wrong stage')
        runs[label] = {}
        for k,path in views.items():
            t = run['tracks'][k]
            ids = digest(t['views'])
            require(cameras.setdefault(k,ids)==ids and t['effective_count']==len(path),'Camera mismatch')
            if timed:
                a = np.asarray(t['times'])
                require(a.shape==(len(path),3) and np.isfinite(a).all() and (a[:,1]>0).all(),
                        f'GPU timers failed for {label}/{k}. Inspect {folder}/result.json')
                runs[label][k] = dict(samples=t['times'],gpu_ms=np.percentile(a[:,1],[50,95]).tolist())
            else:
                require((folder/label/(k+'.rgb')).stat().st_size==len(path)*size[0]*size[1]*3,'RGB size')
    return dict(size=size,gpu=info['gpu'],order=[t['label'] for t in tasks],counts=counts,
                shader={a:b['shader'] for a,b in info['bindings'].items()},
                cameras=cameras,runs=runs if timed else {})


def read_frames(folder,track,size,frames):
    return np.memmap(folder/(track+'.rgb'),'u1','r',shape=(frames,size[1],size[0],3))


def decode(frame,n):
    table = np.full(256,-1,'i2')
    for j,x in enumerate((99,137,165,188,207,225,240)):
        table[x-2:x+3] = j
    table[:3] = -5
    r,g,b = (table[frame[...,i]] for i in range(3))
    code = (b*5+r)*7+g
    valid = ((r>=0)&(r<5)&(b>=0)&(g>=0)&(code<n*7))
    require((valid|((r==-5)&(g==-5)&(b==-5))).all(),'Invalid sRGB material/LOD mask')
    return code


def mask_stats(s,folder,size):
    row = replay(s,folder,s.bank,'mask',size)
    n = len(s.p['targets'])
    row['pixels'] = {}
    for k in row['cameras']:
        counts = []
        for img in read_frames(folder/'mask',k,size,len(s.p['views'][k])):
            ids = decode(img,n)
            z = np.bincount(ids[ids>=0],minlength=n*7)
            counts.append(z.reshape(n,7).tolist())
        row['pixels'][k] = counts
    return row


def quality(s,folder):
    r = s.p
    size,n = [r['width'],r['height']],len(r['targets'])
    mask = mask_stats(s,folder/'ids',size)
    images = replay(s,folder/'rgb',s.bank,'rgb',size)
    repeat = replay(s,folder/'repeat',s.bank,'repeat',size)
    require(mask['cameras']==images['cameras']==repeat['cameras'],'Mismatched quality paths')
    screenshots = {}
    all_rows = {}
    for track,poses in r['views'].items():
        nframes = len(poses)
        a = read_frames(folder/'ids'/'mask',track,size,nframes)
        z = read_frames(folder/'rgb'/'reference',track,size,nframes)
        samples = {}
        for label in [*images['order'],'repeat']:
            base = folder/('repeat' if label=='repeat' else 'rgb')/label
            samples[label] = read_frames(base,track,size,nframes)
        frames = []
        for i in range(nframes):
            ids = decode(a[i],n)
            keep = ids>=0
            row = {}
            for label,seq in samples.items():
                frame = seq[i]
                diff = frame.astype('i4')-z[i]
                err = np.sum(diff*diff,axis=2,dtype='i4')
                sse = np.bincount(ids[keep]//7,weights=err[keep],minlength=n).astype('i8')
                row[label] = dict(sha=sha(frame.tobytes()),sse=int(err.sum()),target=sse.tolist())
                if track not in TRACKS and label!='repeat':
                    rel = f'screenshots/{track}/{label}.png'
                    file = s.dest/rel
                    file.parent.mkdir(exist_ok=True,parents=True)
                    Image.fromarray(frame).save(file)
                    screenshots[rel] = sha(file.read_bytes())
            frames.append(row)
        all_rows[track] = frames
        count = int(np.asarray(mask['pixels'][track]).sum())
        repeat_error = sum(sum(f['repeat']['target']) for f in frames)
        require(not count or repeat_error<=count*3*255**2*10**-4.5,'Repeat PSNR below 45 dB')
        if nframes>1:
            require(len({f['reference']['sha'] for f in frames})==nframes,'Repeated reference frame')
    return dict(mask=mask,images=images,repeat=repeat,frames=all_rows,screenshots=screenshots)


def benchmark(s,rows):
    # Derive stage identities from actual model IDs, not just recipe/seed.
    r = s.p
    key = digest([s.key,{n:{a:x['id'] for a,x in entry['models'].items()} for n,entry in rows.items()}])
    folder = s.path/'captures'
    s.mark('Quality, two independent reference processes and aligned PNGs')
    quality_row = sealed(folder/'done.json',key,lambda:quality(s,folder))
    coverage,timing = {},{}
    for size in r['sizes']:
        name = str(size[0])
        root = s.path/'viewport'/name
        s.mark(f'Checking coverage {size}')
        coverage[name] = sealed(root/'mask.json',digest([key,size]),lambda:mask_stats(s,root/'ids',size))
        timing[name] = []
        s.pause()
    # Rotate the resolution order between rounds. Balanced reversal within a resolution.
    for i in range(r['repeats']):
        sizes = r['sizes']
        j = i%len(sizes)
        for size in sizes[j:]+sizes[:j]:
            name = str(size[0])
            target = s.path/'viewport'/name/str(i)
            s.mark(f'Viewport {size}, paired round {i+1}/{r["repeats"]}')
            info = sealed(target/'done.json',digest([key,size,i]),lambda:replay(s,target,s.bank,'timing',size,i))
            timing[name].append(info)
            s.pause()
    return quality_row,coverage,timing
