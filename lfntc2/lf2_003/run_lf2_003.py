"""LF2-003 paired real BC7 experiments. Reissue all in the foreground to resume."""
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

from uuid import uuid4

import torch

from plan003 import (HERE, ROOT, WORK, DEST, LABEL, PARENT, RECEIPT, pc, p9, atomic, digest,
                     f2, load, prev, prior, progress, read, recipe, references, require, save,
                     signature, smoke_inputs, source)
from run_lf2_002 import prepare
from run_train008 import Mirror
from ntc_lab.exp011b_inputs import report_waits
import codec003
import study003
from verify003 import verify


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
            raise RuntimeError('LF2-003 worker active') from exc
        yield


class Session:
    godot = pc.old.Session.godot
    Joint = p9.Joint

    def __init__(self,args,smoke):
        torch.backends.cuda.matmul.allow_tf32 = False
        self.smoke = smoke
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        torch.set_num_threads(min(torch.get_num_threads(),4) if self.device=='cuda' else 1)
        self.exe,_ = pc.old.godot_install(argparse.Namespace(base=args.base,godot=args.godot,project=None))
        self.p = self.opts = recipe(smoke)
        self.cfg = self.p['lf3']
        self.width,self.height = self.p['width'],self.p['height']
        self.meta = prev.run_meta(smoke,self.device)
        self.meta.update(experiment=LABEL,parent=PARENT,previous=RECEIPT,code=signature(),
                         recipe=self.p,engine=pc.old.ENGINE)
        self.gpu = self.meta['gpu']
        self.key = self.train_key = digest(self.meta)
        self.path = WORK/('smoke' if smoke else 'full')/self.key[:16]
        self.dest = self.path/'verified' if smoke else DEST
        self.blank = self.project = self.path/'project'
        atomic(self.project/'project.godot',b'config_version=5\n[application]\nconfig/name="LF2-003"\n')
        save(self.path/'run.json',self.meta)
        progress(f'{LABEL} {self.gpu} session {self.path}')
        prepare(args.assets or ROOT/'pc/runs/exp025/assets')
        if smoke:
            self.teachers = self.path/'fixtures'
            self.refs = smoke_inputs(self)
        else:
            m,rows,index = prior()
            self.teachers = (args.teachers or prev.WORK/'full'/m['session'][:16]).resolve()
            require((self.teachers/'index.json').is_file(),
                    'Missing LF2-002 index. Use --teachers <directory containing index.json>')
            require(read(self.teachers/'index.json')==index, 'Local LF2-002 index differs from archive')
            self.refs = references(m,rows,index)
            progress('Read-only LF2-002 input '+str(self.teachers))


def check(s):
    if not s.smoke:
        used = sum(p.stat().st_size for p in s.path.rglob('*') if p.is_file())
        require(shutil.disk_usage(s.path).free>=max(256*1024**2,3*1024**3-used),
                'Not enough disk space for BC7 and Godot readbacks')
    for name in s.cfg['names']:
        x = source(s,name)
        codec003.context(s,name,x)
        codec003.student(s,name,x,'s0')
        truth = f2.targets(x,x.val)
        for key,ref in s.refs[name]['files'].items():
            teacher = load(s,name,key)
            score = f2.measure(teacher,x.val,truth)['q35']
            if not s.smoke:
                require(abs(score-ref['q35'])<.002,'Incorrect validation '+name+'/'+key)
            progress(f'Input {name}/{key} Q35={score:.5f}')
            del teacher
        del x,truth
    progress('CHECK PASSED')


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


def publish(s,raw):
    require(signature()==s.meta['code'],'Code changed mid-run')
    index = study003.models(raw['training'])
    save(s.path/'index.json',index)
    folder = s.path/('publish-'+uuid4().hex[:8])
    save(folder/'raw.json',raw)
    save(folder/'manifest.json',dict(run=s.meta,session=s.key,raw=digest(raw),index=digest(index)))
    verify(folder,s.smoke,s)
    require(not s.dest.exists(),'Existing archive, inspect before continuing')
    folder.rename(s.dest)
    verify(s.dest,s.smoke)
    study003.headline(s,'verified')


def execute(args):
    if args.action=='run' and DEST.exists():
        verify(DEST)
        return
    s = Session(args,args.action=='smoke')
    if args.action=='check':
        check(s)
        return
    if s.dest.exists():
        verify(s.dest,s.smoke,s)
        return
    if s.smoke:
        check(s)
    study003.headline(s,'start')
    with telemetry(s):
        raw = study003.run(s)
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
    if DEST.exists():
        verify(DEST)
        return
    options = []
    for key in ('assets','base','godot','teachers'):
        value = getattr(args,key)
        if value:
            options.extend(['--'+key,str(value.resolve())])
    tests = [sys.executable,'-m','pytest','-q','-rs',str(HERE/'test_lf2_003.py')]
    commands = [tests]+[[sys.executable,'-u',str(HERE/'run_lf2_003.py'),stage,*options]
                        for stage in ('check','smoke','run','verify-local')]
    for command in commands:
        progress('Foreground '+('tests' if command==tests else command[3]))
        rc = subprocess.run(command,cwd=ROOT).returncode
        if rc:
            raise SystemExit(rc)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('all','check','smoke','run','verify','verify-local','status','pause'))
    for option in ('assets','base','godot','teachers'):
        p.add_argument('--'+option,type=Path)
    args = p.parse_args()
    if args.action=='all':
        pipeline(args)
        return
    if args.action in ('verify','verify-local'):
        torch.set_num_threads(min(torch.get_num_threads(),4))
        local = None
        if args.action=='verify-local':
            local = Session(args,False)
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
