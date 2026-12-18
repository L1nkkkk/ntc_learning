"""EXP-026. Run from the repository root in the existing ntc_lab environment."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import math
import shutil
import sys
from uuid import uuid4

import torch

from plan26 import (DEST, HERE, SCENE, TARGETS, WORK, Run, digest, progress, read, require, save)
from run_exp025 import Mirror, add_arguments, jobs
import bench26
import encode25
import fit26
from probe26 import check_dimensions
import scene26
from verify26 import check_models, check_rd, verify
from viewer26 import export as viewer
from ntc_lab.exp011b_inputs import report_waits


def configure():
    jobs.ROOT, jobs.LABEL, jobs.EXPERIMENT = HERE, 'PC EXP-026', 'exp026'
    jobs.JOBS, jobs.CURRENT = WORK/'job', WORK/'job/current.json'


def space(s):
    if s.smoke:
        return
    used = sum(x.stat().st_size for root in (s.path,s.models) for x in root.rglob('*') if x.is_file())
    free = shutil.disk_usage(s.path).free
    progress(f'Free disk {free/2**30:.1f} GiB, reusable local files {used/2**30:.1f} GiB')
    require(free>=max(2**30,30*2**30-used),'Reserve 30 GiB total for checkpoints, BC7, Vulkan probes and RGB')


def record_exposure(s,models):
    # Only scalar summaries leave the workstation. Read each trajectory once.
    for k,row in models.items():
        stats = row['stats']
        if k!=stats['origin']:
            continue
        state = torch.load(fit26.folder(s,k)/'state/end.pt',map_location='cpu',weights_only=True,mmap=True)
        require(state['identity']==[row['identity'],row['arch'],'R'] and state['step']==stats['step']
                and state['indices']==stats['indices'] and state['common']==stats['common'],
                'Unrelated training diagnostics '+k)
        stats['exposure'] = [{a:snap[a] for a in ('step','samples','update','times')}
                             for snap in state['trace']]
        del state


def rd_quality(rd):
    for item in rd.values():
        for rec in item['arms'].values():
            for q in rec.get('quality',[]):
                q['psnr8'] = -10*math.log10(max(1e-12,q['mse8']))
    return rd


def publish(s,raw):
    stage = s.path/('publish-'+uuid4().hex[:8])
    stage.mkdir()
    raw['errors'] = scene26.measure(s,raw['captures'])
    save(stage/'raw.json',raw)
    pics = scene26.pictures(s,stage,raw['captures'])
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
        space(s)
        bank = encode25.controls(s)
        caps,pixels = scene26.preflight(s,bank)
        models = fit26.train_models(s,bank)
        record_exposure(s,models)
        raw = dict(controls=encode25.portable(bank),models=models,captures=caps,pixels=pixels,viewport=[])
        check_models(s.meta,raw)
        raw['rd'] = rd_quality(bench26.run(s,bank,models))
        check_rd(s.meta,raw)
        for arm in SCENE:
            caps[arm] = scene26.capture(s,bank,models,arm)
        scene26.align(caps)
        for cycle,arm in scene26.orders(s.p):
            raw['viewport'].append(scene26.capture(s,bank,models,arm,cycle))
        publish(s,raw)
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
        sys.modules['ntc_lab.exp026'] = sys.modules[__name__]
        key = uuid4().hex
        jobs.JOBS.mkdir(parents=True,exist_ok=True)
        opts = [v for k in ('base','godot') if getattr(args,k)
                for v in ('--'+k,str(getattr(args,k).resolve()))]
        with (jobs.JOBS/(key+'.log')).open('x',encoding='utf8',buffering=1) as log:
            with redirect_stdout(Mirror(sys.stdout,log)), redirect_stderr(Mirror(sys.stderr,log)):
                return jobs.worker(key,opts)
    with jobs.job_lock() as free, report_waits():
        require(free,'EXP-026 already running')
        s = Run(args,args.action=='smoke')
        if s.smoke:
            execute(s)
        else:
            space(s)
            for name in TARGETS:
                mat,levels = encode25.source(name,s.p['side'])
                require(len(levels)==11 and mat.num_channels==9,'Incomplete material')
            check_dimensions(s)
            progress('CHECK PASSED, full-size BC7 readback, training pin, CUDA, engine version, glTF and 4 source materials')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
