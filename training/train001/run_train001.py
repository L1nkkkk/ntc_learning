"""TRAIN-001 pilot. Foreground execution with progress, locking, pause and automatic resume."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import shutil
import sys
from uuid import uuid4

from pilot001 import DEST, HERE, WORK, Pilot, cli, progress, require
from collect001 import collect, fixture
from verify001 import publish, verify
from ntc_lab.exp011b_inputs import report_waits

jobs = cli.jobs


class Mirror:
    def __init__(self,stream,log):
        self.stream,self.log = stream,log

    def write(self,text):
        self.log.write(text)
        return self.stream.write(text)

    def flush(self):
        self.log.flush()
        self.stream.flush()


def add_arguments(parser):
    parser.add_argument('--base',type=Path,help='EXP-021A install root')
    parser.add_argument('--project',type=Path,help='Imported TPS demo')
    parser.add_argument('--godot',type=Path,help='Godot 4.7.2 console executable')


def run(args):
    with report_waits():
        if DEST.exists():
            verify(DEST)
            return 0
        s = Pilot(args,False)
        publish(s,collect(s))
    return 0


def main(argv=None):
    jobs.ROOT,jobs.LABEL,jobs.EXPERIMENT = HERE,'TRAIN-001 pilot','train001'
    jobs.JOBS,jobs.CURRENT = WORK/'job',WORK/'job/current.json'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('check','smoke','run','status','pause','verify'))
    add_arguments(parser)
    args = parser.parse_args(argv)
    if args.action in ('status','pause'):
        return jobs.status(pause=args.action=='pause')
    if args.action=='verify':
        verify(DEST)
        return 0
    if args.action=='run':
        sys.modules['ntc_lab.train001'] = sys.modules[__name__]
        key = uuid4().hex
        jobs.JOBS.mkdir(parents=True,exist_ok=True)
        opts = [v for k in ('base','project','godot') if getattr(args,k)
                for v in ('--'+k,str(getattr(args,k).resolve()))]
        with (jobs.JOBS/(key+'.log')).open('x',encoding='utf8',buffering=1) as log:
            with redirect_stdout(Mirror(sys.stdout,log)),redirect_stderr(Mirror(sys.stderr,log)):
                return jobs.worker(key,opts)
    with jobs.job_lock() as free, report_waits():
        require(free,'TRAIN-001 pilot is running. Use status.')
        s = Pilot(args,args.action=='smoke')
        if s.smoke:
            if s.dest.exists():
                verify(s.dest,True)
            else:
                publish(s,collect(s))
        else:
            progress(f'Free disk {shutil.disk_usage(s.path).free/2**30:.1f} GiB')
            fixture(s)
            progress('CHECK PASSED. TPS, B2 source, RTX 5060 Ti and Vulkan B0 913 verified.')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
