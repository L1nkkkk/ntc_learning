"""Foreground runner. Only hashes, sufficient statistics and measurements are published."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys
from uuid import uuid4
from protocol009 import (ARM, HERE, WORK, DEST, Session, pc, fit, progress, read, save, digest, require)
from run_train008 import Mirror
from ntc_lab.exp011b_inputs import report_waits
import probe26
import study009
import alc009

jobs = pc.old.run_exp021b.jobs


def add_arguments(parser):
    parser.add_argument('action',choices=('status','pause','check','smoke','run','verify'))
    for name in ('base','godot','assets'):
        parser.add_argument('--'+name,type=Path)


def verify(folder,smoke=False):
    from verify009 import verify as check
    return check(folder,smoke)


def publish(s,raw):
    folder = s.path/('publish-'+uuid4().hex[:8])
    save(folder/'raw.json',raw)
    save(folder/'manifest.json',dict(run=s.meta,session=s.key,raw=digest(raw)))
    verify(folder,s.smoke)
    require(not s.dest.exists(),'Refusing to replace an existing archive')
    folder.rename(s.dest)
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
                require(len(levels)==11 and mat.num_channels==9,'Incomplete 1K input')
                data = study009.enc.datasets(s,mat,levels)
                alc009.calibration(s.p,mat,levels,s.device,data)
            probe26.check_dimensions(s)
            progress('CHECK PASSED, RTX 5060 Ti, Godot BC7 and disjoint UV sets')
        elif s.dest.exists():
            verify(s.dest,s.smoke)
        else:
            publish(s,study009.run(s))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args(argv)
    jobs.ROOT,jobs.LABEL,jobs.EXPERIMENT = HERE,'TRAIN-009','train009'
    jobs.JOBS,jobs.CURRENT = WORK/'job',WORK/'job/current.json'
    if args.action in ('pause','status'):
        result = jobs.status(pause=args.action=='pause')
        if (WORK/'current.json').exists():
            print('Last unit',read(WORK/'current.json'))
        return result
    if args.action=='verify':
        verify(DEST)
        return 0
    sys.modules['ntc_lab.train009'] = sys.modules[__name__]
    opts = [args.action]+[w for k in ('base','godot','assets') if getattr(args,k)
                          for w in ('--'+k,str(getattr(args,k).resolve()))]
    ticket = uuid4().hex
    jobs.JOBS.mkdir(parents=True,exist_ok=True)
    with (jobs.JOBS/(ticket+'.log')).open('x',encoding='utf8',buffering=1) as log:
        with redirect_stdout(Mirror(sys.stdout,log)), redirect_stderr(Mirror(sys.stderr,log)):
            return jobs.worker(ticket,opts)


if __name__=='__main__':
    raise SystemExit(main())
