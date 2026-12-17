"""Foreground only. Run from the checkout root with the existing ntc_lab Python."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import shutil
import sys
from uuid import uuid4

from plan23 import DEST, HERE, WORK, old, progress, require
from collect23 import Run
from verify23 import publish, verify
from ntc_lab.exp011b_inputs import report_waits

jobs = old.cli.jobs


def configure():
    jobs.ROOT, jobs.LABEL, jobs.EXPERIMENT = HERE, 'PC EXP-023A', 'exp023a'
    jobs.JOBS, jobs.CURRENT = WORK/'job', WORK/'job/current.json'


def add_arguments(parser):
    old.add_arguments(parser)


def run(args):
    with report_waits():
        if DEST.exists():
            verify(DEST)
            return 0
        s = Run(args, False)
        publish(s, s.collect(), DEST)
    return 0


def main(argv=None):
    configure()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check','smoke','run','status','pause','verify'))
    add_arguments(parser)
    args = parser.parse_args(argv)
    if args.action in ('status', 'pause'):
        return jobs.status(pause=args.action=='pause')
    if args.action=='verify':
        verify(DEST)
        return 0
    if args.action=='run':
        sys.modules['ntc_lab.exp023a'] = sys.modules[__name__]
        key = uuid4().hex
        jobs.JOBS.mkdir(parents=True, exist_ok=True)
        opts = [v for k in ('base','project','godot') if getattr(args,k)
                for v in ('--'+k,str(getattr(args,k).resolve()))]
        with (jobs.JOBS/(key+'.log')).open('x', encoding='utf8', buffering=1) as log:
            with redirect_stdout(old.Mirror(sys.stdout,log)), redirect_stderr(old.Mirror(sys.stderr,log)):
                return jobs.worker(key,opts)
    with jobs.job_lock() as free, report_waits():
        require(free, 'EXP-023A worker active, use status')
        s = Run(args, args.action=='smoke')
        if s.smoke:
            dest = s.out/'verified'
            if dest.exists():
                verify(dest, True, s.dest)
            else:
                publish(s, s.collect(), dest)
        else:
            from motion020 import vdp_setup
            vdp_setup(s.device)
            require(shutil.disk_usage(s.out).free>10*2**30, 'Need 10 GiB free')
            old.camera_test(s, s.out/'preflight')
            progress('CHECK PASSED, archived B2, native B3, TPS inputs and camera verified')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
