"""Foreground Sponza experiment. Run from the repository root with ntc_lab Python."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import shutil
import sys
from uuid import uuid4

from plan25 import (ARM, DEST, HERE, TARGETS, WORK, Run, digest, progress,
                    read, require, run_exp021b, save)
import encode25
import scene25
from verify25 import verify
from ntc_lab.exp011b_inputs import report_waits

jobs = run_exp021b.jobs


class Mirror:
    def __init__(self,stream,log):
        self.stream,self.log = stream,log

    def write(self,message):
        self.log.write(message)
        return self.stream.write(message)

    def flush(self):
        self.log.flush()
        self.stream.flush()


def configure():
    jobs.ROOT, jobs.LABEL, jobs.EXPERIMENT = HERE, 'PC EXP-025', 'exp025'
    jobs.JOBS, jobs.CURRENT = WORK/'job', WORK/'job/current.json'


def add_arguments(parser):
    parser.add_argument('--base',type=Path,help='Optional LFNTC/exp021a installation')
    parser.add_argument('--godot',type=Path,help='Godot 4.7.2 console executable')


def viewer(dest):
    from viewer25 import export
    export(dest)


def publish(s,bank,models,captures,pixels):
    stage = s.path/('publish-'+uuid4().hex[:8])
    stage.mkdir()
    errors = scene25.measure(s,captures)
    raw = dict(controls=encode25.portable(bank),models=models,captures=captures,pixels=pixels,errors=errors)
    save(stage/'raw.json',raw)
    pics = scene25.pictures(s,stage,captures)
    shutil.copyfile(HERE/'CREDITS.md',stage/'CREDITS.md')
    save(stage/'manifest.json',dict(run=s.meta,raw=digest(raw),pictures=pics))
    verify(stage,s.smoke)
    require(not s.dest.exists(),'Destination already exists')
    stage.rename(s.dest)


def execute(s):
    if s.dest.exists():
        require(digest(read(s.dest/'manifest.json')['run'])==s.key,'Unrelated archive')
        verify(s.dest,s.smoke)
    else:
        bank = encode25.controls(s)
        captures,pixels = scene25.preflight(s,bank)
        models = encode25.train_models(s,bank)
        for arm in ARM:
            captures[arm] = scene25.capture(s,bank,models,arm)
        publish(s,bank,models,captures,pixels)
    viewer(s.dest)


def run(args):
    with report_waits():
        if DEST.exists():
            verify(DEST)
            viewer(DEST)
        else:
            execute(Run(args,False))
    return 0


def main(argv=None):
    configure()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('check','smoke','run','status','pause','verify','viewer'))
    add_arguments(parser)
    args = parser.parse_args(argv)
    if args.action in ('status','pause'):
        return jobs.status(pause=args.action=='pause')
    if args.action in ('verify','viewer'):
        verify(DEST)
        if args.action=='viewer':
            viewer(DEST)
        return 0
    if args.action=='run':
        sys.modules['ntc_lab.exp025'] = sys.modules[__name__]
        key = uuid4().hex
        jobs.JOBS.mkdir(parents=True,exist_ok=True)
        opts = [v for k in ('base','godot') if getattr(args,k)
                for v in ('--'+k,str(getattr(args,k).resolve()))]
        with (jobs.JOBS/(key+'.log')).open('x',encoding='utf8',buffering=1) as log:
            with redirect_stdout(Mirror(sys.stdout,log)), redirect_stderr(Mirror(sys.stderr,log)):
                return jobs.worker(key,opts)
    with jobs.job_lock() as free, report_waits():
        require(free,'EXP-025 already running')
        s = Run(args,args.action=='smoke')
        if s.smoke:
            execute(s)
        else:
            for name in TARGETS:
                mat,levels = encode25.source(name,s.p['side'])
                require(len(levels)==11 and mat.num_channels==9,'Incomplete material')
            progress('CHECK PASSED, training pin, CUDA, engine version, glTF and 4 source materials')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
