"""EXP-028 foreground runner. Reissue the exact command to resume."""
import argparse
import contextlib
from importlib.metadata import version
import os
from pathlib import Path
import platform
import shutil
import subprocess
import threading
import time
from types import SimpleNamespace

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from plan28 import (WORK, DEST, assets25, digest, fr, inputs27, p, progress, read,
                    recipe, require, save, sha, source, torch)
from common21 import ENGINE, godot_install
import models28
import gpu28
import verify28
@contextlib.contextmanager
def single_worker(work):
    work.mkdir(parents=True,exist_ok=True)
    with (work/'worker.lock').open('a+b') as f:
        if f.tell()==0:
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
        except OSError as e:
            raise RuntimeError('Another EXP-028 process is active. Use status.') from e
        yield


@contextlib.contextmanager
def heartbeat(work, cmd):
    stop = threading.Event()
    start = time.monotonic()
    def tick(state):
        row = dict(state=state,command=cmd,pid=os.getpid(),elapsed_s=int(time.monotonic()-start),time=int(time.time()))
        save(work/'status.json',row)
        if state=='active':
            progress(f"EXP-028 {cmd} pid={row['pid']} elapsed={row['elapsed_s']}s")
    def loop():
        while not stop.wait(25):
            tick('active')
    tick('active')
    worker = threading.Thread(target=loop,daemon=True)
    worker.start()
    state = 'interrupted'
    try:
        yield
        state = 'done'
    finally:
        stop.set()
        worker.join()
        tick(state)


class Run:
    def __init__(self,args,smoke):
        self.smoke = smoke
        self.work = args.work
        self.p = recipe(smoke)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        gpu = torch.cuda.get_device_name(0) if self.device=='cuda' else 'cpu'
        require(smoke or ('5060 ti' in gpu.lower() and platform.system()=='Windows'),
                'Formal run requires the Windows RTX 5060 Ti')
        self.exe,_ = godot_install(SimpleNamespace(godot=args.godot,base=None,project=None))
        self.Joint = p.old.trainer()
        if args.assets:
            assets25.ASSETS = args.assets.resolve()
        elif not (assets25.ASSETS/'Sponza.gltf').is_file():
            for folder in inputs27.roots(args.models):
                found = next((a/'pc/runs/exp025/assets' for a in folder.parents
                              if (a/'pc/runs/exp025/assets/Sponza.gltf').is_file()),None)
                if found:
                    assets25.ASSETS = found
                    break
        assets25.ASSETS.mkdir(parents=True,exist_ok=True)
        assets25.prepare()
        driver = 'smoke' if smoke else subprocess.check_output([
            'nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True,timeout=30).strip()
        self.meta = dict(experiment='EXP-028',recipe=self.p,signature=verify28.signature(),smoke=smoke,
                         os=platform.system(),gpu=gpu,driver=driver,python=platform.python_version(),
                         godot=ENGINE,trainer=p.old.TRAIN,assets=assets25.REV,torch=str(torch.__version__),
                         packages={v:version(v) for v in ('numpy','Pillow','texture2ddecoder','ispc_texcomp',
                                                           'zstandard')})
        self.key = digest(self.meta)
        self.path = self.work/('smoke' if smoke else 'full')/self.key[:16]
        self.dest = self.path/'verified' if smoke else DEST
        save(self.path/'run.json',self.meta)
        self.mark(f'{gpu} | {ENGINE} | {self.path}')
        free = shutil.disk_usage(self.path).free/2**30
        progress(f'{free:.1f} GiB free. Formal session with checkpoints needs about 25-35 GiB.')
        self.cache = {} if smoke else models28.discover(args.models)
        progress(f'{len(self.cache)} pinned imports, {len(self.p["targets"])*4-len(self.cache)} training slots before resume')
        self.pause()

    def mark(self,text):
        save(self.work/'stage.json',dict(session=self.key[:16],step=text,time=int(time.time())))
        progress(text)

    def pause(self):
        if (self.work/'pause').exists():
            raise KeyboardInterrupt('Paused. Remove the pause marker and reissue the same command.')


def run(s):
    if (s.dest/'manifest.json').exists():
        return verify28.verify(s.dest,s.smoke)
    rd = {}
    def after(name,specs,row):
        s.mark(f'{name} Vulkan / 9 shaders / 41 LODs')
        key = digest([s.key,row['source'],[v['id'] for v in row['models'].values()]])
        rd[name] = models28.sealed(s.path/'rd'/name/'done.json',key,lambda:gpu28.compute(s,name,specs))
    s.bank,materials = models28.dataset(s,s.cache,after)
    quality,coverage,viewport = gpu28.benchmark(s,materials)
    raw = dict(materials=materials,compute=rd,quality=quality,coverage=coverage,viewport=viewport)
    s.mark('Validating deployments, cameras, paired times and screenshots')
    verify28.validate(s.meta,raw,s.dest,s.smoke)
    save(s.dest/'raw.json',raw)
    save(s.dest/'manifest.json',dict(raw=digest(raw),run=s.meta))
    return verify28.verify(s.dest,s.smoke)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cmd',choices=('status','check','smoke','run','verify'))
    ap.add_argument('--work',type=Path,default=WORK)
    ap.add_argument('--models',action='append',type=Path,default=[])
    ap.add_argument('--godot',type=Path)
    ap.add_argument('--assets',type=Path)
    a = ap.parse_args()
    a.work = a.work.resolve()
    if a.cmd=='verify':
        return verify28.verify(DEST)
    if a.cmd=='status':
        for name in ('status','stage'):
            f = a.work/(name+'.json')
            if f.exists():
                print(read(f))
        for f in sorted(a.work.glob('full/*/run.json')):
            path = f.parent
            print(path,'models',len(list(path.glob('models/*/*/receipt.json'))),'/84',
                  'RD',len(list(path.glob('rd/*/done.json'))),'/21',
                  'viewport rounds',len(list(path.glob('viewport/*/*/done.json'))),'/18')
        print('Pause marker:',(a.work/'pause').exists(),'Archive:',(DEST/'manifest.json').exists())
        return
    if a.cmd=='run' and (DEST/'manifest.json').exists():
        return verify28.verify(DEST)
    with single_worker(a.work), heartbeat(a.work,a.cmd):
        fr.test()
        s = Run(a,a.cmd=='smoke')
        if a.cmd=='check':
            seen = set()
            for name in s.p['targets']:
                mat,_ = source(name,s.p['side'])
                seen.add(sha(mat.tensor.tobytes()))
            require(len(seen)==21,'Duplicate inputs')
            progress('CHECK PASSED | 21 distinct 1K PBR sources | training commit present')
            return
        return run(s)


if __name__=='__main__':
    main()
