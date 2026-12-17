"""EXP-022A, foreground execution. Run from the repository root using ntc_lab Python."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import shutil
import subprocess
import sys
from uuid import uuid4

from plan22 import DEST, HERE, WORK, old, progress, require, save, sh
from collect22 import Run
from verify22 import publish, verify
from ntc_lab.exp011b_inputs import report_waits

jobs = old.cli.jobs


def configure():
    jobs.ROOT, jobs.LABEL, jobs.EXPERIMENT = HERE, 'PC EXP-022A', 'exp022a'
    jobs.JOBS, jobs.CURRENT = WORK/'job', WORK/'job/current.json'


def add_arguments(parser):
    old.add_arguments(parser)


def profile(s, arm, track, af=None):
    """Locate a single replay for external profiling. No execution or archive side effects."""
    af = af or (4 if arm=='V8' else 1)
    require(arm in s.p['arms'][str(af)] and track in s.p['tracks'][str(af)],
            'Choose an arm and track in the AF1 or AF4 spatial protocol')
    folder = s.out/'profile'/f'af{af}'/arm/track
    opts = s.settings(arm,af,[track],True)
    opts['paths'][track] *= 60
    cfg = folder/'settings.json'
    save(cfg,dict(opts,out=folder.as_posix(),smoke=False,width=s.width,height=s.height))
    cmd = [str(s.exe),'--path',str(s.project),'--rendering-method','forward_plus',
           '--rendering-driver','vulkan','--audio-driver','Dummy','--disable-vsync',
           '--windowed','--resolution','2560x1440','--script',str(HERE/'level22.gd'),'--',str(cfg)]
    save(folder/'launch.json',dict(executable=cmd[0],arguments=cmd[1:],cwd=str(HERE.parents[1])))
    print('Optional Nsight Graphics launch, outside the timing archive')
    print(subprocess.list2cmdline(cmd))


def run(args):
    with report_waits():
        if DEST.exists():
            verify(DEST)
            return 0
        s = Run(args,False)
        publish(s,s.collect(),DEST)
    return 0


def main(argv=None):
    configure()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('check','smoke','run','status','pause','verify','profile'))
    add_arguments(parser)
    parser.add_argument('--af',type=int,choices=(1,4),help='profile only, AF4 for V8 and AF1 otherwise')
    parser.add_argument('--variant',choices=(*sh.AF1,'V8'),default=None)
    parser.add_argument('--track',choices=old.TRACKS,default=None)
    args = parser.parse_args(argv)
    if args.action!='profile' and (args.af or args.variant or args.track):
        parser.error('--variant, --track and --af are only valid for profile')
    if args.action in ('status','pause'):
        return jobs.status(pause=args.action=='pause')
    if args.action=='verify':
        verify(DEST)
        return 0
    if args.action=='run':
        # A detached Windows worker can be reaped by the shell's Job Object.
        sys.modules['ntc_lab.exp022a'] = sys.modules[__name__]
        key = uuid4().hex
        jobs.JOBS.mkdir(parents=True,exist_ok=True)
        opts = [v for k in ('base','project','godot') if getattr(args,k)
                for v in ('--'+k,str(getattr(args,k).resolve()))]
        with (jobs.JOBS/(key+'.log')).open('x',encoding='utf8',buffering=1) as log:
            with redirect_stdout(old.Mirror(sys.stdout,log)), redirect_stderr(old.Mirror(sys.stderr,log)):
                return jobs.worker(key,opts)
    with jobs.job_lock() as free, report_waits():
        require(free,'A 022A worker is active. Use status.')
        s = Run(args,args.action=='smoke')
        if s.smoke:
            dest = s.out/'verified'
            if dest.exists():
                verify(dest,True)
            else:
                publish(s,s.collect(),dest)
        elif args.action=='profile':
            profile(s,args.variant or "V6",args.track or "ground",args.af)
        else:
            from motion020 import vdp_setup
            vdp_setup(s.device)
            require(shutil.disk_usage(s.out).free>10*2**30,'Need 10 GiB free')
            old.camera_test(s,s.out/'preflight')
            progress('CHECK PASSED, original 12 native models and fixed camera verified')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
