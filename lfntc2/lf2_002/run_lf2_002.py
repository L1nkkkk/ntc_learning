"""Foreground LFNTC-T experiments. Commands can be reissued after interruption."""
import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event, Thread
import time
import traceback
from types import SimpleNamespace
from uuid import uuid4

import torch

from plan002 import (ROOT, HERE, WORK, DEST, ASSETS, old, digest, save, read, require, progress,
                     source, run_meta, signature, net)
from fit002 import study, headline, optimizer, train_step
from verify002 import verify, catalog
from run_train008 import Mirror
from ntc_lab.exp011b_inputs import report_waits


@contextmanager
def exclusive():
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'worker.lock').open('a+b') as f:
        if not f.tell():
            f.write(b'0')
            f.flush()
        f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('LF2-002 worker active') from exc
        yield


def prepare(path):
    # Only the glTF and the three source textures per material are needed.
    ASSETS.ASSETS = path.resolve()
    ASSETS.ASSETS.mkdir(exist_ok=True,parents=True)
    files = {row[0]:row for row in read(ASSETS.ROOT/'assets.json')}
    ASSETS.fetch(files['Sponza.gltf'])
    scene = read(ASSETS.ASSETS/'Sponza.gltf')
    names = set()
    for idx in old.pc.old.TARGETS.values():
        mat = scene['materials'][idx]
        p = mat['pbrMetallicRoughness']
        for t in (mat['normalTexture'],p['baseColorTexture'],p['metallicRoughnessTexture']):
            names.add(scene['images'][scene['textures'][t['index']]['source']]['uri'])
    for name in sorted(names):
        ASSETS.fetch(files[name])
    progress(f'Verified Sponza glTF and {len(names)} source files')


def session(args, smoke):
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(min(torch.get_num_threads(),4) if device=='cuda' else 1)
    meta = run_meta(smoke,device)
    key = digest(meta)
    path = WORK/('smoke' if smoke else 'full')/key[:16]
    path.mkdir(parents=True,exist_ok=True)
    if not smoke:
        used = sum(p.stat().st_size for p in path.rglob('*') if p.is_file())
        require(shutil.disk_usage(WORK).free>=max(2*1024**3,8*1024**3-used),
                'Not enough disk for local FP32 checkpoints')
    prepare(args.assets or ROOT/'pc/runs/exp025/assets')
    save(path/'run.json',meta)
    progress(f'LF2-002 {meta["gpu"]}, session {path}')
    return SimpleNamespace(path=path,key=key,meta=meta,device=device,smoke=smoke,
                           cfg=meta['recipe'],dest=path/'verified' if smoke else DEST)


def check(s):
    for name in s.cfg['main']['names']:
        x = source(s,'main',name)
        progress('1K source '+name+' '+x.ids['source'])
    # Test the high-water shape and fused Adam in the same FP32 settings as a full run.
    model = net.Teacher('large',1024).to(s.device)
    start = net.Teacher('xr2',1024).to(s.device)
    model.initialize(start.bank,start.head,12)
    gen = torch.Generator(device=s.device).manual_seed(1)
    opt = optimizer(model,s.cfg)
    loss = train_step(model,opt,x,gen,s.cfg,s.cfg['main']['batch'],0,2)
    require(bool(torch.isfinite(loss)),'Large-model preflight failed')
    progress(f'CHECK PASSED, FP32 large forward/backward/Adam peak={torch.cuda.max_memory_allocated()/2**20:.1f} MiB')


@contextmanager
def telemetry(s):
    stop = Event()
    fields = ['utilization.gpu','memory.used','memory.free','power.draw','temperature.gpu']
    def poll():
        with (s.path/'gpu.jsonl').open('a',encoding='utf8',buffering=1) as f:
            while True:
                try:
                    cmd = ['nvidia-smi','--query-gpu='+','.join(fields),'--format=csv,noheader,nounits']
                    data = subprocess.check_output(cmd,text=True,timeout=4,stderr=subprocess.DEVNULL)
                    values = []
                    for entry in data.splitlines()[0].split(','):
                        try:
                            values.append(float(entry))
                        except ValueError:
                            values.append(None)
                    print(json.dumps([round(time.time(),2),read(WORK/'current.json')['unit'],*values]),file=f)
                except (OSError,ValueError,IndexError,subprocess.SubprocessError):
                    pass
                if stop.wait(5):
                    break
    worker = Thread(target=poll,daemon=True) if s.device=='cuda' else None
    if worker:
        worker.start()
    try:
        yield
    finally:
        stop.set()
        if worker:
            worker.join(timeout=6)


def samples(s):
    rows = []
    path = s.path/'gpu.jsonl'
    if path.is_file():
        for line in path.read_text('utf8').splitlines():
            try:
                row = json.loads(line)
                if len(row)==7:
                    rows.append(row)
            except ValueError:
                pass
    return dict(fields=['unix_s','unit','gpu_pct','used_MiB','free_MiB','W','C'],period_s=5,samples=rows)


def publish(s, raw):
    require(signature()==s.meta['code'],'Code changed during training')
    index = catalog(s.meta,raw)
    save(s.path/'index.json',index)
    stage = s.path/('publish-'+uuid4().hex[:8])
    save(stage/'raw.json',raw)
    save(stage/'manifest.json',dict(run=s.meta,session=s.key,raw=digest(raw),catalog=digest(index)))
    verify(stage,s.smoke,s.path)
    require(not s.dest.exists(),'Refusing to overwrite an existing archive')
    stage.rename(s.dest)
    verify(s.dest,s.smoke)
    headline(s,'verified',1,1)
    progress('Keep local teacher index '+str(s.path/'index.json'))


def execute(args):
    if args.action=='run' and DEST.exists():
        verify(DEST)
        return
    s = session(args,args.action=='smoke')
    if args.action=='check':
        check(s)
        return
    if s.dest.exists():
        verify(s.dest,s.smoke,s.path)
        return
    headline(s,'start',0,1)
    with telemetry(s):
        raw = study(s)
    raw['telemetry'] = samples(s)
    publish(s,raw)


def status(request_pause=False):
    try:
        with exclusive():
            print('idle')
    except RuntimeError:
        print('worker active')
        if request_pause:
            (WORK/'pause').touch()
            print('Pause requested. Wait for the next safe boundary and process exit.')
    for name in ('last.json','current.json'):
        if (WORK/name).exists():
            print(name,read(WORK/name))
    print('formal archive exists',DEST.exists())


def pipeline(args):
    """Use separate foreground processes so tests, preflight and smoke release GPU memory."""
    if DEST.exists():
        verify(DEST)
        return
    opts = ['--assets',str(args.assets.resolve())] if args.assets else []
    tests = [sys.executable,'-m','pytest','-q','-rs',str(HERE/'test_lf2_002.py')]
    commands = [tests] + [[sys.executable,'-u',str(HERE/'run_lf2_002.py'),action,*opts]
                          for action in ('check','smoke','run','verify-local')]
    for command in commands:
        progress('Foreground '+('tests' if command==tests else command[3]))
        result = subprocess.run(command,cwd=ROOT)
        if result.returncode:
            raise SystemExit(result.returncode)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('all','check','smoke','run','verify','verify-local','status','pause'))
    p.add_argument('--assets',type=Path)
    args = p.parse_args()
    if args.action=='all':
        pipeline(args)
        return
    if args.action in ('verify','verify-local'):
        torch.set_num_threads(min(torch.get_num_threads(),4))
        local = None
        if args.action=='verify-local':
            key = digest(read(DEST/'manifest.json')['run'])
            local = WORK/'full'/key[:16]
        verify(DEST,local=local)
        return
    if args.action in ('status','pause'):
        status(args.action=='pause')
        return
    with exclusive():
        (WORK/'pause').unlink(missing_ok=True)
        name = time.strftime('%Y%m%d-%H%M%S')+'-'+args.action+'-'+uuid4().hex[:6]+'.log'
        save(WORK/'last.json',dict(log=name,pid=os.getpid(),action=args.action))
        print('Foreground log',WORK/name,flush=True)
        with (WORK/name).open('x',encoding='utf8',buffering=1) as log:
            with redirect_stdout(Mirror(sys.stdout,log)),redirect_stderr(Mirror(sys.stderr,log)),report_waits():
                try:
                    execute(args)
                except BaseException:
                    traceback.print_exc(file=log)
                    raise


if __name__=='__main__':
    main()
