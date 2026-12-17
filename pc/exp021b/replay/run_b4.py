"""Foreground B4 recovery. Never changes the original model or failed capture directories."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from copy import copy
from pathlib import Path
import shutil
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import run_exp021b as cli  # shared import paths and job lock
from common21 import (ARMS, DEST, MATS, TRACKS, Session, atomic, progress, read, require,
                      save, serialized, sha, source_id)
from models21 import model_path, restore
from ntc_lab.exp011b_inputs import report_waits
from pipeline21 import execute, verify
from scenes21 import capture, db, order, plan, quality, trajectory
import torch

SCRIPT = HERE/'locked.gd'
B3_RECEIPT = 'fb5e5fcc0e8c02af1d4c6d5e3ac78cf4f7313c0b75f28d16131b1996bfd6b5a2'


def revision():
    # Treat the camera implementation as a versioned extension to the original
    # protocol. The parent source fingerprint continues to cover all original code.
    files = [SCRIPT, HERE/'run_b4.py']
    return dict(source=source_id(),addon={p.name:sha(p.read_bytes().replace(b'\r\n',b'\n')) for p in files},
                camera='non-interpolated Camera3D, measure after draw',version=1)


def identifier(meta):
    return sha(serialized(meta))


def proof(info,smoke):
    require(info['camera_lock']==dict(version=1,project_default=not smoke,tree=False,camera=False),
            'Camera lock not active or unexpected project interpolation setting')
    for t in info['tracks'].values():
        count = len(t['times']) if t['times'] else (3 if smoke else 120)
        require(t['effective_count']==count,'Missing after-draw camera poses')


class Replay(Session):
    def godot(self,script,out,settings,scene=False):
        require(scene and script=='level.gd','Replay accepts scene jobs only')
        return super().godot(SCRIPT,out,settings,scene=True)


def verified_prefix(dest,smoke,key=None):
    receipt = verify(dest,'b3',smoke,key,quiet=True)
    require(smoke or receipt==B3_RECEIPT,'Expected the verified 22dbaba B1-B3 archive')
    return receipt


def validate_models(s):
    """Require the exact 30 trained and 12 native projections used by the draws."""
    for stage in ('b2','b3'):
        rows = read(s.dest/stage/'raw.json')['models']
        native = {m['name']:128 if s.smoke else m['side'] for m in MATS}
        count = 0
        for row in rows:
            m = row['model']
            if stage=='b3' and m['side']!=native[m['name']]:
                continue
            folder = model_path(s,stage,m['name'],m['side'],m['arm'])
            require((folder/'validated.json').is_file(),f'Missing original model {folder}. Do not retrain.')
            require(read(folder/'validated.json')==row,'Local validation differs from archive '+str(folder))
            _,_,model = restore(folder,'cpu')
            require(m==model and m['session']==s.key,'Local model differs from archive '+str(folder))
            count += 1
        require(count==(1 if s.smoke else 6)*(len(ARMS) if stage=='b2' else 2),'Missing replay models')
        progress(f'B4 {stage} checked {count} archived models including BC7 and FP16 bytes')


def camera_test(s,out):
    """Exercise the original project setting, unlike the blank legacy smoke project."""
    probe = copy(s)
    probe.blank = out/'project'
    probe.width,probe.height = 192,108
    atomic(probe.blank/'project.godot',b'config_version=5\n[application]\nconfig/name="B4 camera test"\n'
           b'[physics]\ncommon/physics_interpolation=true\n')
    anchor = dict(center=[0,0,0],n=[0,0,1],u=[1,0,0],area=36)
    path = trajectory({'set_asphalt':anchor},'pull',120,True)
    args = dict(fixture=True,materials=[dict(MATS[0],resolution=128)],mode='stock',
                paths={'pull':path},timing=False,warm=60,shader='')
    trials = []
    for tag in ('stock','repeat'):
        progress('B4 120-frame camera test '+tag)
        folder = out/tag
        # No TPS content in this fixture. Use the same driver, runtime and camera code.
        info = Session.godot(probe,SCRIPT,folder,args,scene=False)
        track = info['tracks']['pull']
        require(info['camera_lock']==dict(version=1,project_default=True,tree=False,camera=False)
                and track['effective_count']==120 and len(set(track['views']))==120,'Camera test pose mismatch')
        pixels = (folder/'pull.rgb').read_bytes()
        size = probe.width*probe.height*3
        require(len(pixels)==120*size and pixels[:size]!=pixels[-size:],'Invalid test capture')
        trials.append(dict(views=identifier(track['views']),pixels=sha(pixels)))
    require(trials[0]==trials[1],'Two independent camera fixture captures differ')
    progress('B4 CAMERA PASSED 120/120 frames byte-identical')
    return trials


def verify_replay(dest,smoke=False,key=None,quiet=False):
    verified_prefix(dest,smoke,key)
    receipt = verify(dest,'b4',smoke,key,quiet=True)
    manifest,raw = (read(dest/'b4'/file) for file in ('manifest.json','raw.json'))
    require(manifest.get('replay')==revision() and raw.get('replay_id')==identifier(revision()),
            'Wrong replay revision or legacy captures')
    trials = raw['camera_test']
    require(len(trials)==2 and trials[0]==trials[1] and all(len(trials[0][x])==64 for x in ('views','pixels')),
            'Camera fixture failed')
    for clip in raw['clips']:
        proof(clip['mask'],smoke)
        for result in clip['arms'].values():
            proof(result['info'],smoke)
    for run in raw['timings']:
        proof(run['info'],smoke)
    if not quiet:
        progress(f"VERIFIED b4 {'smoke' if smoke else 'formal'} {receipt}")
    return receipt


def collect(s,root,anchors):
    # Keep the reference, masks, VDP, quality thresholds and timer schedule from
    # EXP-021B. Execute pull first and restore the registered order for publication.
    torch.cuda.empty_cache()
    metric = None
    if not s.smoke:
        from motion020 import vdp_setup
        metric = vdp_setup(s.device)
        metric.gpu_mem = 4
    todo = list(plan(s.smoke))
    clips = [None]*len(todo)
    for i in sorted(range(len(todo)),key=lambda j:todo[j][:3]!=('native','pull',1)):
        clip = quality(s,root,anchors,*todo[i],metric)
        proof(clip['mask'],s.smoke)
        for arm,result in clip['arms'].items():
            proof(result['info'],s.smoke)
            if arm in ('repeat','imported'):
                valid = [f['target_mse'] for f in result['frames'] if f['target_mse'] is not None]
                score = db(sum(valid)/len(valid))
                progress(f"{clip['key']} {arm} target PSNR {score:.3f} dB")
        clips[i] = clip
    del metric
    torch.cuda.empty_cache()
    tracks = ['ground'] if s.smoke else TRACKS
    paths = {k:trajectory(anchors,k,s.timed,s.smoke) for k in tracks}
    timings = []
    for i in range(s.rounds):
        for arm in order(i):
            progress(f'B4 native AF1 time round {i+1}/{s.rounds} {arm}')
            out = root/'timing'/str(i)/arm
            done = out/'timed.json'
            if not done.is_file():
                info = capture(s,out,'native',arm,1,paths,True)
                proof(info,s.smoke)
                save(done,dict(arm=arm,round=i,info=info))
            timings.append(read(done))
    return dict(clips=clips,timings=timings,timed_poses=paths)


def publish(s,root,parent,meta,raw):
    require(meta==revision(),'Source changed during replay')
    stage = root/'publish'/uuid4().hex
    for name in ('b1','b2','b3'):
        shutil.copytree(s.dest/name,stage/name)
    save(stage/'b4/raw.json',raw)
    save(stage/'b4/manifest.json',dict(stage='b4',run=s.meta,session=s.key,parent=parent,
                                      replay=meta,raw=identifier(raw)))
    verify_replay(stage,s.smoke,s.key,quiet=True)
    target = s.dest/'b4'
    require(not target.exists(),'Refusing to overwrite B4 data')
    (stage/'b4').rename(target)
    verify_replay(s.dest,s.smoke,s.key)


def recover(args,smoke=False,check=False):
    meta = revision()
    s = Replay(args,smoke)
    root = s.path/'replay'/identifier(meta)[:16]
    progress(f'Isolated B4 output {root}')
    if smoke:
        # Only synthetic fixtures may create missing prefix models.
        base = Session(args,True)
        execute(base,'b3')
        s.dest = root/'verified'
        for stage in ('b1','b2','b3'):
            if not (s.dest/stage).exists():
                shutil.copytree(base.dest/stage,s.dest/stage)
    parent = verified_prefix(s.dest,smoke,s.key)
    if (s.dest/'b4').exists():
        verify_replay(s.dest,smoke,s.key)
        return 0
    if not smoke:
        require(shutil.disk_usage(s.path).free>=10*2**30,'Need 10 GiB free in addition to the old capture')
    validate_models(s)
    trials = camera_test(s,root/'camera_test')
    if check:
        progress('B4 CHECK PASSED')
        return 0
    anchors = read(s.dest/'b1/raw.json')['discovery']['anchors']
    data = collect(s,root,anchors)
    data.update(camera_test=trials,replay_id=identifier(meta))
    publish(s,root,parent,meta,data)
    return 0


def add_arguments(parser):
    for name in ('base','project','godot'):
        parser.add_argument('--'+name,type=Path)


def run(args):
    with report_waits():
        return recover(args)


class Mirror:
    def __init__(self,stream,log):
        self.stream,self.log = stream,log

    def write(self,message):
        self.log.write(message)
        return self.stream.write(message)

    def flush(self):
        self.log.flush()
        self.stream.flush()


def main(argv):
    cli.configure()
    jobs = cli.jobs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','check','smoke','verify','status','pause'])
    add_arguments(parser)
    args = parser.parse_args(argv)
    if args.action in ('status','pause'):
        return jobs.status(pause=args.action=='pause')
    if args.action=='verify':
        verify_replay(DEST)
        return 0
    if args.action=='run':
        # Windows sandbox Job Objects may reap detached workers on shell exit.
        # Remain in the foreground, sharing the legacy worker lock and pause flag.
        sys.modules['ntc_lab.exp021b'] = sys.modules[__name__]
        key = uuid4().hex
        jobs.JOBS.mkdir(parents=True,exist_ok=True)
        opts = [x for name in ('base','project','godot') if getattr(args,name)
                for x in ('--'+name,str(getattr(args,name).resolve()))]
        with (jobs.JOBS/(key+'.log')).open('x',encoding='utf8',buffering=1) as log:
            with redirect_stdout(Mirror(sys.stdout,log)),redirect_stderr(Mirror(sys.stderr,log)):
                return jobs.worker(key,opts)
    with jobs.job_lock() as acquired, report_waits():
        require(acquired,'Another EXP-021B job is running')
        return recover(args,smoke=args.action=='smoke',check=args.action=='check')


if __name__=='__main__':
    raise SystemExit(main(sys.argv[1:]))
