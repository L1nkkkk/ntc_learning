"""Run from repository root. Use foreground execution so a Windows job keeps the worker alive."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys
from uuid import uuid4

from protocol008 import (HERE,WORK,Session,fit,pc,progress,require,digest,save,read)
from ntc_lab.exp011b_inputs import report_waits
import probe26
import study008
from verify008 import verify

jobs = pc.old.run_exp021b.jobs
DEST = HERE/'data'


class Mirror:
    def __init__(self,stream,log):
        self.stream,self.log = stream,log

    def write(self,message):
        self.log.write(message)
        return self.stream.write(message)

    def flush(self):
        self.log.flush()
        self.stream.flush()


def add_arguments(parser):
    parser.add_argument('action',choices=('status','pause','check','smoke','run','verify'))
    for option in ('base','godot','assets'):
        parser.add_argument('--'+option,type=Path)


def publish(s,raw):
    stage = s.path/('publish-'+uuid4().hex[:8])
    save(stage/'raw.json',raw)
    save(stage/'manifest.json',dict(run=s.meta,raw=digest(raw),session=s.key))
    verify(stage,s.smoke)
    require(not s.dest.exists(),'Archive already exists')
    stage.rename(s.dest)
    verify(s.dest,s.smoke)


def run(args):
    with report_waits():
        if args.action=='run' and DEST.exists():
            verify(DEST)
            return 0
        s = Session(args,args.action=='smoke')
        if args.action=='check':
            for name in pc.MATERIALS:
                mat,levels = fit.encode25.source(name,s.p['side'])
                require(len(levels)==11 and mat.num_channels==9,'Incomplete 1K source')
                study008.enc.datasets(s,mat,levels)
            probe26.check_dimensions(s)
            progress('CHECK PASSED, RTX 5060 Ti, Godot BC7, all four input and UV checks')
        elif s.dest.exists():
            verify(s.dest,s.smoke)
        else:
            publish(s,study008.run(s))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args(argv)
    jobs.ROOT,jobs.LABEL,jobs.EXPERIMENT = HERE,'TRAIN-008','train008'
    jobs.JOBS,jobs.CURRENT = WORK/'job',WORK/'job/current.json'
    if args.action in ('status','pause'):
        return jobs.status(pause=args.action=='pause')
    if args.action=='verify':
        verify(DEST)
        return 0
    sys.modules['ntc_lab.train008'] = sys.modules[__name__]
    key = uuid4().hex
    jobs.JOBS.mkdir(parents=True,exist_ok=True)
    opts = [args.action]+[v for k in ('base','godot','assets') if getattr(args,k)
                          for v in ('--'+k,str(getattr(args,k).resolve()))]
    with (jobs.JOBS/(key+'.log')).open('x',encoding='utf8',buffering=1) as log:
        with redirect_stdout(Mirror(sys.stdout,log)),redirect_stderr(Mirror(sys.stderr,log)):
            return jobs.worker(key,opts)


if __name__=='__main__':
    raise SystemExit(main())
