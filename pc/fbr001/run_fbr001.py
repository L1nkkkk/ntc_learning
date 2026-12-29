"""FBR-001 Windows / RTX 5060 Ti. See AGENT_PROMPT.md for the foreground protocol."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
for v in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[v] = '1'
import argparse
import contextlib
from importlib.metadata import version
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import fbr_model as m
import fbr_fit as fit
import fbr_codec as c
import fbr_checks as checks
import fbr_gpu as gpu
import fbr_history as history
from fbr_fit import read,put,atomic,signature
from fbr_model import PC,HERE,SHA,require

DEST = HERE/'data'


def code_id():
    files = sorted(HERE.glob('*.py'))+[HERE/'references.json',gpu.PROBE,PC/'exp025/encode25.py',PC/'exp025/assets.json',
                                      PC/'exp025/plan25.py',PC/'exp025/assets25.py',
                                      PC/'exp021b/models21.py',PC/'exp018/inputs018.py',
                                      PC.parent/'ntc_lab/src/ntc_lab/exp009_eval.py']
    return signature({p.relative_to(PC.parent).as_posix():SHA(p.read_bytes().replace(b'\r\n',b'\n')) for p in files})


@contextlib.contextmanager
def exclusive(work):
    with open(work/'run.lock','a+b') as fd:
        if fd.tell()==0:
            fd.write(b'0')
            fd.flush()
        fd.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(fd.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'Already active. Inspect {work}/status.json') from exc
        yield


def cached(path,key,make):
    if not path.exists():
        x = make()
        put(path,dict(key=key,content=x,digest=signature(x)))
    r = read(path)
    require(r['key']==key and signature(r['content'])==r['digest'],f'cache invalid: {path}')
    return r['content']


def platform_spec(arg,code,materials,formal,layout):
    device = 'cpu' if arg.action.startswith('dev') else 'cuda'
    if device=='cuda':
        require(platform.system()=='Windows' and torch.cuda.is_available(),'Windows CUDA environment required')
        name = torch.cuda.get_device_name(0)
        require('5060 ti' in name.lower(),'expected RTX 5060 Ti on CUDA:0, got '+name)
        mem = torch.cuda.get_device_properties(0).total_memory
        drivers = subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],
                                          text=True,timeout=30).strip().splitlines()
    else:
        name,mem,drivers = 'CPU verification only',0,[]
    packages = {p:version(p) for p in ['numpy','Pillow','ispc_texcomp','texture2ddecoder']}
    require(packages['ispc_texcomp']=='1.0.1' and packages['texture2ddecoder']=='1.0.6','check codec versions')
    sources = {n:SHA(b''.join(p.astype('<f4').tobytes() for p in levels))
               for n,(_,levels) in materials.items()}
    inputs = {n:SHA(mat.tensor.tobytes()) for n,(mat,_) in materials.items()}
    layouts = [layout,m.ALT] if layout==m.MAIN else [layout]
    return dict(experiment='FBR-001',code=code,formal=formal,device=device,gpu=name,vram=mem,
        drivers=drivers,os=platform.system(),torch=str(torch.__version__),cuda=torch.version.cuda,
        python=platform.python_version(),packages=packages,godot=gpu.ENGINE,sources=sources,
        side=128 if formal else 32,steps=1024 if formal else 8,
        header_bytes=c.HEAD,layouts=[l.describe() for l in layouts],version=3,mode=arg.action,
        input=inputs,references=signature(m.REFS),shaders=[SHA(gpu.shader(l).encode()) for l in layouts])


def pools(side):
    return {name:m.points(size,seed) for name,size,seed in
            [('pick',side,5301),('validation',side,5302),('diagnostic',32,5304)]}


def disjoint(sets):
    z = np.concatenate(list(sets.values()),axis=0)
    require(len(np.unique(z,axis=0))==len(z),'duplicate UV across evaluation pools')


def quant_diag(g,w,d0,uv,ref,layout):
    # This isolated pool is never used to select weights, blocks or the winning recipe.
    packed,head = c.from_payload(d0,layout)
    u = (c.u8(g).astype(float)-127.5)/256
    a = layout.off[layout.k]
    stages = dict(fp=(g,w),head16=(g,head),u8=(u,head),
                  base7=(np.vstack([u[:a],packed[a:]]),head),
                  detail7=(np.vstack([packed[:a],u[a:]]),head),both7=(packed,head))
    return {n:c.summary(c.metrics(x,y,uv,ref,False,layout),layout) for n,(x,y) in stages.items()}


def encode_row(folder,arm,params,info,uv,refs,emit,layout):
    g,w = params
    start = time.perf_counter()
    blobs,stats = c.variants(g,w,uv['pick'],refs['pick'],arm in ('J','P') and layout!=m.ALT,layout)
    seconds = time.perf_counter()-start
    exports = {}
    for label,payload in blobs.items():
        atomic(folder/(label+'.bin'),payload)
        gg,ww = c.from_payload(payload,layout)
        metrics = c.metrics(gg,ww,uv['validation'],refs['validation'],layout=layout)
        exports[label[1]] = dict(payload=c.fingerprints(payload,layout),val=metrics)
    diag = quant_diag(g,w,blobs['D0'],uv['diagnostic'],refs['diagnostic'],layout)
    emit(f"{arm} validated {len(blobs)} exports, D1 changed {stats['changed']}/{layout.blocks} blocks")
    return dict(fit=info,pick=stats,quant=diag,exports=exports,encode_s=seconds,
                encode_and_validate_s=time.perf_counter()-start)


def run_cell(spec,folder,name,phys,seed,uv,refs,emit,layout,arms):
    device = spec['device']
    key = signature([spec,name,seed,layout.describe()])
    physical = fit.data_device(phys,device)
    def train(arm,initial):
        return fit.fit(folder/arm,key,physical,device,arm,seed,initial,spec['steps'],emit,layout)
    start,warm = train('warm',m.init(seed,layout))
    pca = None
    if set(arms) & {'P','F'}:
        g,w,clip = m.pca_start(phys,*start,layout)
        def start_stats(par):
            grid,h = par
            return c.summary(c.metrics(grid,h,uv['diagnostic'],refs['diagnostic'],False,layout),layout)
        pca = dict(initial=fit.fingerprint(g,w),clip=clip,before=start_stats(start),
                   after=start_stats((g,w)))
    rows = {}
    for arm in arms:
        emit(f'{name}/{seed}/{arm} starting or resuming')
        location = folder/arm
        state,info = train(arm,(g,w) if arm in 'PF' else start)
        row = cached(location/'accepted.json',signature([key,arm,info]),
                     lambda:encode_row(location,arm,state,info,uv,refs,emit,layout))
        checks.check_export(row,arm,layout)
        for d,z in row['exports'].items():
            require(c.fingerprints((location/f'D{d}.bin').read_bytes(),layout)==z['payload'],'stale local deployment')
        rows[arm] = row
    return dict(warm=warm,pca=pca,arms=rows)


def train_stage(root,spec,uv,materials,layout,arms,emit):
    runs = {}
    seeds = m.SEEDS if spec['formal'] else m.SEEDS[:1]
    for name,(_,source) in materials.items():
        refs = {label:c.reference(source,points) for label,points in uv.items()}
        for seed in seeds:
            cell = f'{name}-{seed}'
            emit(f'{layout.side} K{layout.k} cell {len(runs)+1}/{len(materials)*len(seeds)}: {cell}')
            runs[cell] = run_cell(spec,root/cell,name,source,seed,uv,refs,emit,layout,arms)
    return runs


def held_stage(root,spec,exe,points,materials,runs,lock,layout,labels,native,emit):
    held = {}
    for name,(mat,phys) in materials.items():
        gt = c.reference(phys,points)
        historic = history.History(name,mat,phys,spec['device']) if layout.side==1024 else None
        for cell,arms in runs.items():
            if cell.split('-')[0]!=name:
                continue
            held[cell] = {}
            for label in labels:
                folder = root/cell/label[0]
                payload = (folder/f'D{label[1]}.bin').read_bytes()
                digest = SHA(payload)
                require(arms['arms'][label[0]]['exports'][label[1]]['payload']['sha']==digest,'bad payload')
                def measure():
                    emit(f'K{layout.k} holdout {cell}/{label}'+(' + Vulkan' if label in native else ''))
                    g,w = c.from_payload(payload,layout)
                    obs = dict(sha=digest,lod=c.metrics(g,w,points,gt,layout=layout))
                    if label in native:
                        tick = time.perf_counter()
                        obs['probe'] = gpu.run(exe,folder/('probe-'+label),payload,
                                               spec['device']=='cuda',layout,historic)
                        obs['probe_wall_s'] = time.perf_counter()-tick
                    return obs
                key = signature([lock,layout.describe(),cell,label,digest])
                held[cell][label] = cached(folder/('hold-'+label+'.json'),key,measure)
    table = {cell:{tag:q['lod'] for tag,q in row.items()} for cell,row in held.items()}
    return held,table


def evaluation(root,spec,exe,uv,materials,layout,emit):
    primary = root/f'k{layout.k}'
    runs = train_stage(primary,spec,uv,materials,layout,m.ARMS,emit)
    bank = checks.validation_bank(runs)
    lock = cached(root/'locked.json',signature(spec),lambda:checks.lock_for(bank,layout))
    require(lock==checks.lock_for(bank,layout),'validation changed after selection')
    emit('selection sealed: '+lock['candidate']+' / D0: '+lock['training'])
    if layout==m.MAIN:
        # Same seed, initialization and UV. Never transplant the trained K6 grids into K5.
        transfer = train_stage(root/'k5',spec,uv,materials,m.ALT,checks.transfer_arms(lock),emit)
    emit('opening independent holdout')
    uv['hold'] = m.points(spec['side'],5303)
    disjoint(uv)
    held,table = held_stage(primary,spec,exe,uv['hold'],materials,runs,lock,layout,
                            lock['pending'],lock['native'],emit)
    data = dict(spec=spec,columns=list(c.COLS),uv={k:SHA(q.tobytes()) for k,q in uv.items()},
                runs=runs,lock=lock,hold=held,effects=checks.effects(table,lock,layout))
    if layout==m.MAIN:
        labels = checks.transfer_labels(lock)
        other,alt = held_stage(root/'k5',spec,exe,uv['hold'],materials,transfer,lock,m.ALT,
                               labels,labels,emit)
        data['k5'] = dict(runs=transfer,hold=other)
        data['k5_minus_k6'] = checks.fixed_scale_delta(table,alt,labels)
    return data


def smoke_required(work,code,spec):
    smoke = read(work/'smoke-ok.json')
    old = smoke['spec']
    # The 512 input, feature layout, shader and batch must differ from 1K.
    fields = ('code','device','os','gpu','drivers','torch','cuda','python','packages','godot','references')
    require(old['mode']=='smoke' and all(old[k]==spec[k] for k in fields),'repeat smoke on this setup')
    dest = work/'smoke'/signature(old)[:16]/'result'
    require(read(dest/'manifest.json')['session']==signature(old)
            and smoke['sha']==checks.verify(dest,False,code),'smoke archive mismatch')


def run(arg,work,code,emit):
    formal = arg.action=='run'
    exe = gpu.executable(arg.godot)
    fit.configure('cpu' if arg.action.startswith('dev') else 'cuda')
    if arg.prepare_missing:
        require(arg.action=='check','--prepare-missing is for check only')
        sys.path.insert(0,str(PC/'exp025'))
        import assets25
        assets25.ASSETS = arg.assets.resolve()
        assets25.ASSETS.parent.mkdir(parents=True,exist_ok=True)
        assets25.prepare()
    layout = m.SMALL if arg.action in ('smoke','dev') else m.MAIN
    names = m.NAMES if formal or arg.action=='check' else m.NAMES[:1]
    materials = {n:m.material(n,arg.assets,layout) for n in names}
    spec = platform_spec(arg,code,materials,formal,layout)
    emit(f"input OK: {spec['gpu']} / {spec['torch']} / {spec['godot']}")
    if arg.action=='check':
        require(shutil.disk_usage(work).free>6*1024**3,'need 6 GiB free on the work drive')
        # Exercise the 1K GPU paths on an untrained fixture before spending the full budget.
        # No trained payload, candidate selection, or held-out quality enters the run.
        name = m.NAMES[0]
        fixture = history.History(name,*materials[name],spec['device'])
        grid,head = m.init(8317,m.MAIN)
        payload = (b''.join(c.compress(x) for x in m.split(c.u8(grid),m.MAIN))
                   +head.astype('<f2').tobytes())
        for shape in (m.MAIN,m.ALT):
            folder = work/'preflight'/f'k{shape.k}'
            probe = gpu.run(exe,folder,payload,True,shape,fixture)
            checks.check_gpu(probe,SHA(payload),True,shape,name)
            emit(f'1K K{shape.k} BC7, Vulkan and probe layout verified')
        emit('CHECK PASSED')
        return
    key = signature(spec)
    root = work/('full' if formal else arg.action)/key[:16]
    dest = DEST if formal else root/'result'
    emit('session '+str(root))
    if formal:
        require((work/'smoke-ok.json').exists(),'run smoke with the same --work first')
        smoke_required(work,code,spec)
    if (dest/'manifest.json').exists():
        require(read(dest/'manifest.json')['session']==key,'different environment, do not overwrite')
    else:
        points = pools(spec['side'])
        disjoint(points)
        raw = evaluation(root,spec,exe,points,materials,layout,emit)
        sha = checks.check(raw,formal)
        if (dest/'raw.json').exists():
            require(signature(read(dest/'raw.json'))==sha,'unsealed raw differs, preserve it')
        put(dest/'raw.json',raw)
        put(dest/'manifest.json',dict(raw=sha,code=code,session=key))
    sha = checks.verify(dest,formal,code)
    if arg.action=='smoke':
        put(work/'smoke-ok.json',dict(spec=spec,sha=sha))
    emit('VERIFIED FBR-001 '+arg.action+' '+sha)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['check','status','dev','dev1k','smoke','run','verify'])
    p.add_argument('--assets',type=Path,default=PC/'runs/exp025/assets')
    p.add_argument('--work',type=Path,default=PC/'runs/fbr001')
    p.add_argument('--godot',type=Path)
    p.add_argument('--prepare-missing',action='store_true')
    args = p.parse_args()
    if args.action=='verify':
        print('VERIFIED FBR-001 formal',checks.verify(DEST,True,code_id()))
        return
    work = args.work.resolve()
    status = work/'status.json'
    if args.action=='status':
        print(read(status) if status.exists() else 'No local FBR-001 session at '+str(work))
        return
    work.mkdir(parents=True,exist_ok=True)
    clock = time.monotonic()
    def notify(msg,stage='running'):
        stamp = time.strftime('%Y-%m-%d %H:%M:%S')
        seconds = round(time.monotonic()-clock,2)
        print(stamp,seconds,'s',msg,flush=True)
        with (work/'progress.log').open('a',encoding='utf8') as f:
            print(stamp,args.action,seconds,'s',msg,file=f)
        put(status,dict(timestamp=stamp,elapsed=seconds,pid=os.getpid(),stage=stage,action=args.action,message=msg))
    with exclusive(work):
        try:
            notify('starting '+args.action)
            run(args,work,code_id(),notify)
            notify('finished','done')
        except BaseException as ex:
            notify(f'{type(ex).__name__}: {ex}','stopped')
            raise


if __name__=='__main__':
    main()
