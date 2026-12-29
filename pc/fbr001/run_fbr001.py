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
from fbr_fit import read,put,atomic,signature
from fbr_model import PC,HERE,SHA,require

DEST = HERE/'data'


def code_id():
    files = sorted(HERE.glob('*.py'))+[gpu.PROBE,PC/'exp025/encode25.py',PC/'exp025/assets.json',
                                      PC/'exp025/plan25.py',PC/'exp025/assets25.py',
                                      PC/'exp021b/models21.py']
    return signature({p.relative_to(PC).as_posix():SHA(p.read_bytes().replace(b'\r\n',b'\n')) for p in files})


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


def platform_spec(arg,code,phys,formal):
    device = 'cpu' if arg.action=='dev' else 'cuda'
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
    sources = {n:SHA(b''.join(p.astype('<f4').tobytes() for p in levels)) for n,levels in phys.items()}
    return dict(experiment='FBR-001',code=code,formal=formal,device=device,gpu=name,vram=mem,
        drivers=drivers,os=platform.system(),torch=str(torch.__version__),cuda=torch.version.cuda,
        python=platform.python_version(),packages=packages,godot=gpu.ENGINE,sources=sources,
        side=128 if formal else 32,steps=1024 if formal else 8,batch=1024,K=m.K,
        block_bytes=list(c.SIZES),header_bytes=c.HEAD,shader=SHA(gpu.SHADER.encode()))


def pools(side):
    return {name:m.points(size,seed) for name,size,seed in
            [('pick',side,5301),('validation',side,5302),('diagnostic',32,5304)]}


def disjoint(sets):
    z = np.concatenate(list(sets.values()),axis=0)
    require(len(np.unique(z,axis=0))==len(z),'duplicate UV across evaluation pools')


def quant_diag(g,w,d0,uv,ref):
    # This isolated pool is never used to select weights, blocks or the winning recipe.
    packed,head = c.from_payload(d0)
    u = (c.u8(g).astype(float)-127.5)/256
    a = m.OFF[m.K]
    stages = dict(fp=(g,w),head16=(g,head),u8=(u,head),
                  base7=(np.vstack([u[:a],packed[a:]]),head),
                  detail7=(np.vstack([packed[:a],u[a:]]),head),both7=(packed,head))
    return {n:c.summary(c.metrics(x,y,uv,ref,False)) for n,(x,y) in stages.items()}


def encode_row(folder,arm,params,info,uv,refs,emit):
    g,w = params
    start = time.perf_counter()
    blobs,stats = c.variants(g,w,uv['pick'],refs['pick'],arm in ('J','P'))
    seconds = time.perf_counter()-start
    exports = {}
    for label,payload in blobs.items():
        atomic(folder/(label+'.bin'),payload)
        gg,ww = c.from_payload(payload)
        metrics = c.metrics(gg,ww,uv['validation'],refs['validation'])
        exports[label[1]] = dict(payload=c.fingerprints(payload),val=metrics)
    diag = quant_diag(g,w,blobs['D0'],uv['diagnostic'],refs['diagnostic'])
    emit(f"{arm} validated {len(blobs)} exports, D1 changed {stats['changed']}/16 blocks")
    return dict(fit=info,pick=stats,quant=diag,exports=exports,encode_s=seconds,
                encode_and_validate_s=time.perf_counter()-start)


def run_cell(spec,folder,name,phys,seed,uv,refs,emit):
    device = spec['device']
    key = signature([spec,name,seed])
    physical = fit.data_device(phys,device)
    def train(arm,initial):
        return fit.fit(folder/arm,key,physical,device,arm,seed,initial,spec['steps'],emit)
    start,warm = train('warm',m.init(seed))
    g,w,clip = m.pca_start(phys,*start)
    initial = fit.fingerprint(g,w)
    pca = dict(initial=initial,clip=clip)
    def start_stats(par):
        grid,h = par
        return c.summary(c.metrics(grid,h,uv['diagnostic'],refs['diagnostic'],False))
    pca['before'],pca['after'] = start_stats(start),start_stats((g,w))
    rows = {}
    for arm in m.ARMS:
        emit(f'{name}/{seed}/{arm} starting or resuming')
        location = folder/arm
        state,info = train(arm,(g,w) if arm in 'PF' else start)
        row = cached(location/'accepted.json',signature([key,arm,info]),
                     lambda:encode_row(location,arm,state,info,uv,refs,emit))
        checks.check_export(row,arm)
        for d,z in row['exports'].items():
            require(c.fingerprints((location/f'D{d}.bin').read_bytes())==z['payload'],'stale local deployment')
        rows[arm] = row
    return dict(warm=warm,pca=pca,arms=rows)


def evaluation(root,spec,exe,uv,phys,emit):
    runs = {}
    for name,source in phys.items():
        refs = {label:c.reference(source,points) for label,points in uv.items()}
        for seed in (m.SEEDS if spec['formal'] else m.SEEDS[:1]):
            cell = f'{name}-{seed}'
            emit(f'cell {len(runs)+1}/{len(phys)*(2 if spec["formal"] else 1)}: {cell}')
            runs[cell] = run_cell(spec,root/cell,name,source,seed,uv,refs,emit)
    # The sealed decision must exist before any holdout UVs or targets are constructed.
    bank = checks.validation_bank(runs)
    lock = cached(root/'locked.json',signature(spec),lambda:checks.lock_for(bank))
    require(lock==checks.lock_for(bank),'validation changed after selection')
    emit('selection sealed: '+lock['candidate']+'; opening holdout')
    uv['hold'] = m.points(spec['side'],5303)
    disjoint(uv)
    held = {}
    for cell,arms in runs.items():
        name = cell.split('-')[0]
        held[cell] = {}
        gt = c.reference(phys[name],uv['hold'])
        for label in lock['pending']:
            folder = root/cell/label[0]
            payload = (folder/f'D{label[1]}.bin').read_bytes()
            digest = SHA(payload)
            require(arms['arms'][label[0]]['exports'][label[1]]['payload']['sha']==digest,'bad payload')
            def measure():
                emit(f'holdout {cell}/{label}'+(' + Vulkan' if label in lock['native'] else ''))
                g,w = c.from_payload(payload)
                obs = dict(sha=digest,lod=c.metrics(g,w,uv['hold'],gt))
                if label in lock['native']:
                    tick = time.perf_counter()
                    obs['probe'] = gpu.run(exe,folder/('probe-'+label),payload,spec['device']=='cuda')
                    obs['probe_wall_s'] = time.perf_counter()-tick
                return obs
            held[cell][label] = cached(folder/('hold-'+label+'.json'),signature([lock,digest]),measure)
    table = {cell:{tag:q['lod'] for tag,q in row.items()} for cell,row in held.items()}
    return dict(spec=spec,columns=list(c.COLS),uv={k:SHA(q.tobytes()) for k,q in uv.items()},
                runs=runs,lock=lock,hold=held,effects=checks.effects(table,lock))


def run(arg,work,code,emit):
    formal = arg.action=='run'
    exe = gpu.executable(arg.godot)
    fit.configure('cpu' if arg.action=='dev' else 'cuda')
    if arg.prepare_missing:
        require(arg.action=='check','--prepare-missing is for check only')
        sys.path.insert(0,str(PC/'exp025'))
        import assets25
        assets25.ASSETS = arg.assets.resolve()
        assets25.ASSETS.parent.mkdir(parents=True,exist_ok=True)
        assets25.prepare()
    physical = {n:m.source(n,arg.assets) for n in (m.NAMES if formal or arg.action=='check' else m.NAMES[:1])}
    spec = platform_spec(arg,code,physical,formal)
    emit(f"input OK: {spec['gpu']} / {spec['torch']} / {spec['godot']}")
    if arg.action=='check':
        require(shutil.disk_usage(work).free>2*1024**3,'need 2 GiB free on the work drive')
        emit('CHECK PASSED')
        return
    key = signature(spec)
    root = work/('full' if formal else arg.action)/key[:16]
    dest = DEST if formal else root/'result'
    emit('session '+str(root))
    if formal:
        require((work/'smoke-ok.json').exists(),'run smoke with the same --work first')
        smoke = read(work/'smoke-ok.json')
        expected = dict(spec,formal=False,steps=8,side=32,sources={'weave':spec['sources']['weave']})
        smoke_dest = work/'smoke'/signature(expected)[:16]/'result'
        require(smoke['sha']==checks.verify(smoke_dest,False,code) and smoke['spec']==expected,'rerun smoke')
    if (dest/'manifest.json').exists():
        require(read(dest/'manifest.json')['session']==key,'different environment, do not overwrite')
    else:
        points = pools(spec['side'])
        disjoint(points)
        raw = evaluation(root,spec,exe,points,physical,emit)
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
    p.add_argument('action',choices=['check','status','dev','smoke','run','verify'])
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
