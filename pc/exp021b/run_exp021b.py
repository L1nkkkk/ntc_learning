"""EXP-021B. Run from repository root with ntc_lab's Python."""
import argparse
from pathlib import Path
import sys
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE),*(str(ROOT/'pc'/('exp'+n)) for n in
                 ('020a','020','017','018','019b','019a','016','015')),
                 str(ROOT/'ntc_lab/src'),str(ROOT/'ntc_lab')]
import run_exp011b as jobs
from common21 import STAGES, WORK, DEST, Session


def configure():
    jobs.ROOT, jobs.LABEL, jobs.EXPERIMENT = HERE, 'PC EXP-021B', 'exp021b'
    jobs.JOBS = WORK/'job'
    jobs.CURRENT = jobs.JOBS/'current.json'


def add_arguments(p):
    p.add_argument('--through',choices=STAGES,default='b4')
    p.add_argument('--base',type=Path,help='EXP-021A root')
    p.add_argument('--project',type=Path,help='Imported TPS project')
    p.add_argument('--godot',type=Path,help='4.7.2 console executable')
    p.add_argument('--smoke',action='store_true')


def run(args):
    from ntc_lab.exp011b_inputs import report_waits
    from pipeline21 import execute
    configure()
    with report_waits():
        s = Session(args,args.smoke)
        return execute(s,args.through,check=getattr(args,'action',None)=='check')


def main(argv):
    configure()
    if argv[:1]==['_worker']:
        sys.modules['ntc_lab.exp021b'] = sys.modules[__name__]
        return jobs.worker(argv[1],argv[2:])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['launch','check','smoke','run','start','status','pause','verify'])
    add_arguments(p)
    a = p.parse_args(argv)
    if a.action in ('status','pause'):
        return jobs.status(pause=a.action=='pause')
    if a.smoke and a.action not in ('start','run'):
        p.error('--smoke is for start/run only')
    if a.action=='verify':
        from pipeline21 import verify
        verify(DEST,a.through,False)
        return 0
    if a.action in ('launch','start'):
        opts = ['--through',a.through]
        for k in ('base','project','godot'):
            if getattr(a,k):
                opts += ['--'+k,str(getattr(a,k).resolve())]
        if a.action=='launch':
            with jobs.job_lock() as free:
                if not free:
                    print('Existing worker. Use status.')
                    return 0
            if (DEST/a.through).exists():
                return main(['verify','--through',a.through])
            for call in (['-m','pytest','-q',str(HERE/'test_exp021b.py')],
                         ['-u',__file__,'check',*opts],['-u',__file__,'smoke',*opts]):
                subprocess.run([sys.executable,*call],cwd=ROOT,check=True)
        return jobs.start(opts+(['--smoke'] if a.smoke else []))
    with jobs.job_lock() as free:
        if not free:
            p.error('Existing worker. Use status.')
        a.smoke = a.action=='smoke' or a.smoke
        return run(a)


if __name__=='__main__':
    raise SystemExit(main(sys.argv[1:]))
