"""Foreground LF2-001 runner. Only verified formal numbers can enter data/."""
import argparse
from contextlib import contextmanager,redirect_stdout,redirect_stderr
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
from uuid import uuid4

from protocol import (WORK, DEST, Session, signature, source, enc, alc009, save, read, progress,
                      digest, require, torch)
import study
import probe26
from run_train008 import Mirror
from ntc_lab.exp011b_inputs import report_waits
from verify import verify


@contextmanager
def exclusive():
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'worker.lock').open('a+b') as file:
        if file.tell()==0:
            file.write(b'0')
            file.flush()
        file.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(file.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError('A foreground LF2-001 worker is already active') from e
        yield


@contextmanager
def telemetry(s):
    stop = threading.Event()
    fields = ['utilization.gpu','memory.used','memory.free','power.draw','temperature.gpu','clocks.sm']
    old = s.path/'device.jsonl'
    start = time.monotonic()
    def poll():
        import json
        while True:
            try:
                args = ['nvidia-smi','--query-gpu='+','.join(fields),'--format=csv,noheader,nounits']
                raw = subprocess.check_output(args,stderr=subprocess.DEVNULL,text=True,timeout=3)
                # The formal protocol has exactly one NVIDIA board.
                values = []
                for v in raw.splitlines()[0].split(','):
                    try:
                        values.append(float(v))
                    except ValueError:
                        values.append(None)
                stage = read(WORK/'current.json')['stage']
                sample = [round(time.monotonic()-start,2),stage,*values]
                with old.open('a',encoding='utf8') as f:
                    print(json.dumps(sample),file=f)
            except (OSError,subprocess.SubprocessError,IndexError,KeyError,ValueError):
                pass
            if stop.wait(5):
                return
    thread = threading.Thread(target=poll,daemon=True) if s.device=='cuda' else None
    if thread:
        thread.start()
    try:
        yield
    finally:
        stop.set()
        if thread:
            thread.join(timeout=5)


def counters(s):
    import json
    path = s.path/'device.jsonl'
    rows = []
    if path.exists():
        for line in path.read_text('utf8').splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if len(row)==8:
                rows.append(row)
    return dict(fields=['elapsed_this_process_s','unit','gpu_pct','used_MiB','free_MiB','W','C','MHz'],
                period_s=5,samples=rows)


def publish(s,raw):
    stage = s.path/('stage-'+uuid4().hex[:8])
    save(stage/'raw.json',raw)
    save(stage/'manifest.json',dict(run=s.meta,session=s.key,raw=digest(raw)))
    verify(stage,s.smoke)
    require(not s.dest.exists(),'Existing archive. Refusing to replace it.')
    stage.rename(s.dest)
    verify(s.dest,s.smoke)


def execute(args):
    if args.action=='run' and DEST.exists():
        verify(DEST)
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    s = Session(args,args.action=='smoke')
    if not s.smoke:
        boards = subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True)
        require(boards.strip().splitlines()==[s.gpu],'Expected one RTX 5060 Ti')
    if args.action=='check':
        old = study.history(s.p,False)
        for name in s.cfg['names']:
            mat,levels = source(s,name)
            data = enc.datasets(s,mat,levels)
            alc009.calibration(s.p,mat,levels,s.device,data)
            saved = old['rows'][study.key('b0',0,name)]
            if saved['model']['source']!=study.sha(mat.tensor.tobytes()) or saved['pools']!=data[3]:
                progress('B0 input changed, will regenerate both seeds for '+name)
        probe26.check_dimensions(s)
        progress('CHECK PASSED, four materials, 16 GB class GPU, Godot BC7, pinned B0')
        return
    if s.dest.exists():
        verify(s.dest,s.smoke)
        return
    save(WORK/'current.json',dict(session=s.key,stage='start',smoke=s.smoke))
    with telemetry(s):
        results = study.run(s)
    results['telemetry'] = counters(s)
    require(signature()==s.meta['code'],'Code changed during training')
    publish(s,results)
    save(WORK/'current.json',dict(session=s.key,stage='verified',smoke=s.smoke))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('check','status','smoke','run','verify'))
    for arg in ('base','assets','godot'):
        parser.add_argument('--'+arg,type=Path)
    args = parser.parse_args()
    if args.action=='verify':
        verify(DEST)
        return
    if args.action=='status':
        try:
            with exclusive():
                print('idle')
        except RuntimeError:
            print('worker active')
        for file in ('last.json','current.json'):
            if (WORK/file).exists():
                print(file,read(WORK/file))
        print('formal archive exists',DEST.exists())
        return
    with exclusive():
        name = time.strftime('%Y%m%d-%H%M%S')+'-'+args.action+'-'+uuid4().hex[:6]+'.log'
        info = dict(pid=os.getpid(),action=args.action,log=name)
        save(WORK/'last.json',info)
        print('Foreground log',WORK/name,flush=True)
        with (WORK/name).open('x',encoding='utf8',buffering=1) as log, report_waits():
            with redirect_stdout(Mirror(sys.stdout,log)),redirect_stderr(Mirror(sys.stderr,log)):
                try:
                    execute(args)
                except BaseException:
                    traceback.print_exc(file=log)
                    raise


if __name__=='__main__':
    main()
