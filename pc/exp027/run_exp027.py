"""Foreground-only LRO suite. Formal reruns reuse completed, hash-checked stages."""
import argparse
import contextlib
from importlib.metadata import version
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'exp026'))
import numpy as np
import plan26 as p
import encode25
import torch
from common21 import Session, ENGINE, godot_install, atomic, progress, read, require, save, sha
from af import run_af
import inputs27 as db
import bench27 as t
import shader27 as sh

DEST = HERE/'data'
WORK = HERE.parent/'runs/exp027'


def signature():
    files = [f for f in HERE.iterdir() if f.suffix in ('.gd','.py','.json') and not f.name.startswith('test_')]
    return p.digest([p.signature(),run_af.version(),{f.name:sha(f.read_bytes().replace(b'\r\n',b'\n')) for f in files}])


def protocol(smoke):
    cfg = p.recipe(smoke)
    b,v = cfg['bench'],cfg['viewport']
    return dict(smoke=smoke,side=cfg['side'],probes=128 if smoke else 4096,
                compute=dict(b,patterns=list(t.PATTERNS),arms=list(sh.VARIANTS),unit='ns',schedule=27001),
                viewport=dict(v,arms=list(t.VIEW),size=[cfg['width'],cfg['height']],order=27002,
                              views=p.digest(cfg['views']),units=['wall_ms','viewport_gpu_ms','viewport_cpu_ms']),
                quality=['mae_cpu','p99_cpu','max_cpu','mse9_source','mse8_source'],
                seams=[1,2,3,4,1.5,2.5],fit=512 if smoke else 16384,screen=128 if smoke else 4096,
                assets=p.old.assets25.REV,engine=ENGINE,code=signature())


@contextlib.contextmanager
def single_worker(work):
    work.mkdir(parents=True,exist_ok=True)
    with (work/'worker.lock').open('a+b') as f:
        if f.tell()==0:
            f.write(b'0')
            f.flush()
        f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError('Another EXP-027 process is active. Use status.') from e
        yield


@contextlib.contextmanager
def heartbeat(work, cmd):
    stop = threading.Event()
    start = time.monotonic()
    def tick(state):
        row = dict(state=state,command=cmd,pid=os.getpid(),elapsed_s=int(time.monotonic()-start),time=int(time.time()))
        save(work/'status.json',row)
        if state=='active':
            progress(f"EXP-027 {cmd} pid={row['pid']} elapsed={row['elapsed_s']}s")
    def loop():
        while not stop.wait(25):
            tick('active')
    tick('active')
    worker = threading.Thread(target=loop,daemon=True)
    worker.start()
    state = 'interrupted'
    try:
        yield
        state = 'done'
    finally:
        stop.set()
        worker.join()
        tick(state)


class Run:
    godot = Session.godot

    def __init__(self, args, smoke):
        self.smoke = smoke
        self.exe,_ = godot_install(args)
        self.p = p.recipe(smoke)
        self.width,self.height = self.p['width'],self.p['height']
        self.gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU validation only'
        require(smoke or 'RTX 5060 Ti' in self.gpu,'formal device must be RTX 5060 Ti')
        driver = 'smoke' if smoke else subprocess.check_output(
            ['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True,timeout=30).strip()
        cohort,self.sources = ('synthetic',{}) if smoke else db.discover(args.models,args.cohort)
        progress(f'Using {cohort} / {self.gpu} / {driver}')
        for k,folder in sorted(self.sources.items()):
            progress(f'{k} <- {folder}')
        self.meta = dict(experiment='EXP-027',protocol=protocol(smoke),gpu=self.gpu,driver=driver,cohort=cohort,
                         python=platform.python_version(),system=platform.system(),torch=str(torch.__version__),
                         packages={k:version(k) for k in ('numpy','Pillow','ispc_texcomp','texture2ddecoder')})
        self.key = p.digest(self.meta)
        self.path = args.work/('smoke' if smoke else 'full')/self.key[:16]
        self.models = self.path/'models'
        self.project = self.blank = self.path/'project'
        self.dest = self.path/'verified' if smoke else DEST
        progress('Session '+str(self.path))
        atomic(self.blank/'project.godot',b'config_version=5\n[application]\nconfig/name="Sponza027"\n'
               b'[rendering]\nlights_and_shadows/directional_shadow/size=4096\n'
               b'lights_and_shadows/directional_shadow/soft_shadow_filter_quality=2\n')
        save(self.path/'run.json',self.meta)
        require(shutil.disk_usage(self.path).free > (120 if smoke else 1800)*1024**2, 'Insufficient working space')
        if args.assets:
            p.old.assets25.ASSETS = args.assets.resolve()
        assets = p.old.assets25.ASSETS
        # Only use an existing Sponza workspace automatically if the local cache is absent.
        if not args.assets and not (assets/'Sponza.gltf').is_file():
            for root in db.roots(args.models):
                found = next((a/'pc/runs/exp025/assets' for a in root.parents
                             if (a/'pc/runs/exp025/assets/Sponza.gltf').is_file()),None)
                if found:
                    p.old.assets25.ASSETS = found
                    break
        p.old.assets25.ASSETS.mkdir(parents=True,exist_ok=True)
        p.old.assets25.prepare()


def validate_gpu(info, meta):
    require(info['driver']=='vulkan' and info['method']=='forward_plus' and
            (meta['protocol']['smoke'] or info['gpu']==meta['gpu']), 'wrong renderer')


def verify_rd(d, meta):
    spec = meta['protocol']
    b = spec['compute']
    info, screen = d['gpu_test'], d['screen']
    validate_gpu(info, meta)
    require(set(screen['edges'])=={'01','23','45'} and set(screen['chain'])=={'2','3'}, 'screen incomplete')
    for k in ('2','3'):
        r = screen['chain'][k]
        require(r['fp16']==(744 if k=='2' else 778) and r['bytes']==(2640 if k=='2' else 2672)
                and r['core_error']<1e-8, 'wrong chain layout')
    for edge in screen['edges'].values():
        rows = edge['candidates']
        require(len(rows)==15 and {(a['mode'],a['rank']) for a in rows}==
                {(m,k) for m in ('hold_left','hold_right','fit_both') for k in (1,2,3,4,8)}
                and all(a['uniform_core_max_abs']<1e-8 and (a['rank']!=8 or a['rms_all41']<1e-8)
                        for a in rows),'rank screen')
    arms = info['arms']
    missing = set(info['skipped'])
    require(missing in (set(),{'V4','V5'}) and set(arms)==set(sh.VARIANTS)-missing, 'shader set')
    count = spec['probes']*42+1536
    require(info['count']==count, 'wrong probe count')
    sizes = dict(bc7=0,b0_full=336,V3=1216,V4=1216,V5=832,C3_static=2672)
    for tag,rec in arms.items():
        q = np.asarray(rec['quality'])
        require(rec['uniform_bytes']==sizes.get(tag,2640 if tag in sh.CHAIN else 2432)
                and rec['shader_sha']==sha(sh.compute(tag,count,spec['side']).encode())
                and len(rec['seam_p99'])==6 and rec['mixed_max']<.0001, 'program audit '+tag)
        require(q.shape==(41,5) and np.isfinite(q).all() and (q>=0).all(), 'quality '+tag)
        passed = bool((q[:,0]<=.005).all() and (q[:,1]<=.025).all())
        require(rec['port_ok']==passed and (passed or tag in ('V3','V4','V5')), 'port '+tag)
        require(tag not in ('V4','V5') or rec['static']['half_types']>0,'no half arithmetic')
        if tag in ('C2_static','C3_static'):
            require(rec['packed_sha']==screen['chain'][tag[1]]['ubo'],'Chain upload')
    for tag in ('C2_dynamic','C2_wave'):
        require(arms[tag]['packed_sha']==arms['C2_static']['packed_sha'], 'different kernel inputs')
    expected = [[i,j,a] for i,seq in enumerate(t.order(sh.VARIANTS,b['rounds'],27001))
                for j in range(1,len(t.PATTERNS)+1) for a in seq if a not in missing]
    require([r[:3] for r in info['timings']]==expected and
            all(len(r)==4 and isinstance(r[3],int) and r[3]>0 for r in info['timings']), 'RD sequence or timestamps')


def verify_data(meta, raw, smoke):
    require(meta['experiment']=='EXP-027' and meta['protocol']==protocol(smoke),'protocol changed')
    require(meta["controls"]==p.digest(raw["controls"]) and meta["changed_vs_026"]==difference(raw["controls"]), "control audit")
    if not smoke:
        require(meta['cohort'] in db.PINS['cohorts'], 'invalid model cohort')
        require('RTX 5060 Ti' in meta['gpu'] and meta['driver'] and
                raw['ids']==db.PINS['cohorts'][meta['cohort']], 'device or model cohort')
        check_controls(raw['controls'])
    require(set(raw['materials'])==set(p.TARGETS), 'four materials required')
    validate_gpu(raw['mask'],meta)
    run_af.verify(raw['af'],'test' if smoke else 'pc')
    require(raw['af']['device']['device']==raw['mask']['gpu'], 'different AF adapter')
    for row in raw['materials'].values():
        require(row['gpu_test']['gpu']==raw['mask']['gpu'], 'different compute adapter')
        verify_rd(row,meta)
    for tag in ['mask','probes','skipped']:
        require(len({p.digest(r['gpu_test'][tag]) for r in raw['materials'].values()})==1,'inconsistent '+tag)
    v = meta['protocol']['viewport']
    seq = [(i,a) for i,labels in enumerate(t.order(t.VIEW,v['rounds'],27002)) for a in labels]
    require([(d['cycle'],d['mode']) for d in raw['viewport']]==seq,'viewport sequence')
    poses = {}
    for d in raw['viewport']:
        validate_gpu(d,meta)
        require(d['gpu']==raw['mask']['gpu'], 'different viewport adapter')
        tag = d['mode']
        require(d['shader']==sha(sh.spatial(tag).encode()) and set(d['tracks'])=={'walk','holdout'}
                and set(d['materials'])==set(p.TARGETS),'spatial program')
        base = sh.X if tag=='C2_static' else tag
        ids = {} if tag==sh.DIRECT else {name:raw['ids'][p.key(0,name,base)] for name in p.TARGETS}
        require(d['ids']==ids,'wrong spatial cohort')
        for name,slot in d['materials'].items():
            require(slot['index']==p.TARGETS[name] and slot['surfaces']>0, 'material mismatch')
            if tag!='bc7':
                k = 'C2_static' if tag=='C2_static' else tag
                require(slot['packed_sha']==raw['materials'][name]['gpu_test']['arms'][k]['packed_sha'], 'different UBO')
        for track,rec in d['tracks'].items():
            times = np.array(rec['times'])
            require(poses.setdefault(track,rec['poses'])==rec['poses'] and times.shape==(v['frames'],3)
                    and np.isfinite(times).all() and (times>=0).all() and (times[:,1]>0).any()
                    and (smoke or (times[:,1]>0).all()), 'missing GPU time or camera drift '+track)
    require(raw['counters']['status'] in ('not_collected','separate_capture'), 'counter status')
    if raw['counters']['status']=='separate_capture':
        check_counters(raw['counters']['rows'])
    p.digest(raw)  # reject NaNs


def verify(folder, smoke=False):
    manifest = read(folder/'manifest.json')
    raw = read(folder/'raw.json')
    key = manifest.pop('raw')
    expected = manifest.pop('receipt')
    require(key==p.digest(raw) and expected==p.digest([manifest,key]),'archive hash mismatch')
    verify_data(manifest,raw,smoke)
    progress(f"VERIFIED {'smoke' if smoke else 'formal'} {expected}")
    return expected


def difference(controls):
    return {n:[part for part in ('bc7','reference','source','tail')
               if row[part]!=db.PINS['controls'][n][part]] for n,row in controls.items()}


def check_controls(controls):
    require(set(controls)==set(p.TARGETS),'control count')
    for name,row in controls.items():
        for kind in ('bc7','tail','reference'):
            ref = db.PINS['controls'][name][kind]
            require(len(row[kind])==3 and all(all(r[k]==u[k] for k in ('name','side','size')) and
                    len(r['sha256'])==64 for r,u in zip(row[kind],ref)), 'invalid control '+name)
        require(len(row['source'])==64,'source fingerprint')


def controls(s, args):
    # Reuse the ENTIRE archived direct BC7 set if it exists. No partial splicing.
    if not s.smoke:
        works = [p.ROOT, *args.models, *[a for x in s.sources.values() for a in x.parents if a.name=='pc']]
        for work in dict.fromkeys(works):
            old = work/'runs/exp026/full' if work.name=='pc' else work/'pc/runs/exp026/full'
            if not old.is_dir():
                continue
            for session in sorted(old.iterdir()):
                found = {}
                for name,ref in db.PINS['controls'].items():
                    row = dict(source=ref['source'])
                    for part in ('bc7','tail','reference'):
                        row[part] = []
                        for img in ref[part]:
                            file = session/'controls'/name/part/(img['name']+('.bc7' if part=='bc7' else '.half'))
                            if file.is_file() and p.file_hash(file)==img['sha256']:
                                row[part].append(dict(img,file=file.as_posix()))
                    found[name] = row
                if encode25.portable(found)==db.PINS['controls']:
                    progress('Using all pinned EXP-026 controls')
                    return found
    return encode25.controls(s)


def counters(path):
    if not path:
        return dict(status='not_collected',reason='No external hardware capture supplied',
                    tools={t:bool(shutil.which(t)) for t in ('ngfx','nsys','ncu')})
    # Only accept paired hardware captures. Never fabricate bandwidth from a texture byte count.
    rows = read(path)
    check_counters(rows)
    return dict(status='separate_capture',rows=rows)


def check_counters(rows):
    require(isinstance(rows,list) and len(rows)>0,'empty counter sidecar')
    require(all(set(r)=={'tool','version','gpu','tag','pattern','metric','unit','value','capture'}
                and r['tag'] in sh.VARIANTS and r['pattern'] in t.PATTERNS and '5060 Ti' in r['gpu']
                and isinstance(r['value'],(int,float)) and np.isfinite(r['value']) and r['value']>=0
                and all(isinstance(r[k],str) and r[k] for k in r if k!='value') for r in rows),'counter schema')
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ('tool','version','gpu','pattern','metric','unit'))
        groups.setdefault(key,set()).add(row['tag'])
    require(all(set(sh.BASE)<=tags for tags in groups.values()),'counters must include all three baselines')


def run(s, args):
    if (s.dest/'manifest.json').exists():
        return verify(s.dest,s.smoke)
    bank = controls(s,args)
    portable = encode25.portable(bank)
    if not s.smoke:
        check_controls(portable)
        progress('Control hash differences vs EXP-026 '+str(difference(portable)))
    s.meta['controls'] = p.digest(portable)
    s.meta['changed_vs_026'] = difference(portable)
    s.key = p.digest(s.meta)
    save(s.path/'run.json',s.meta)
    models = db.stage(s,bank,s.sources)
    raw = dict(ids={k:v['id'] for k,v in models.items()}, controls=portable,materials={},viewport=[],
               counters=counters(args.counters))
    raw['af'] = run_af.run(s.exe,s.path/'af','test' if s.smoke else 'pc')
    mask,raw['mask'] = t.mask_proxy(s,bank,models)
    for i,name in enumerate(p.TARGETS):
        progress(f'[{i+1}/4] {name} rank projection, mixed lanes, quality and RD')
        info = t.compute(s,name,bank,models,mask)
        verify_rd(info,s.meta)
        raw['materials'][name] = info
    rounds = s.p['viewport']['rounds']
    for i,labels in enumerate(t.order(t.VIEW,rounds,27002)):
        for tag in labels:
            progress(f'Viewport {i+1}/{rounds} {tag}')
            row = t.viewport(s,bank,models,tag,i)
            raw['viewport'].append(row)
    verify_data(s.meta,raw,s.smoke)
    content = p.digest(raw)
    manifest = dict(s.meta,raw=content,receipt=p.digest([s.meta,content]))
    # Verify both files off to the side first. Never overwrite an existing formal archive.
    stage = s.path/'archive'
    save(stage/'raw.json',raw)
    save(stage/'manifest.json',manifest)
    verify(stage,s.smoke)
    if not s.smoke:
        require(not s.dest.exists() or not any(s.dest.iterdir()),'unexpected or partial data/; inspect it before archiving')
    save(s.dest/'raw.json',raw)
    save(s.dest/'manifest.json',manifest)
    return verify(s.dest,s.smoke)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=['status','check','smoke','run','verify'])
    ap.add_argument('--base',type=Path)
    ap.add_argument('--godot',type=Path)
    ap.add_argument('--models',type=Path,action='append',default=[])
    ap.add_argument('--cohort',choices=['auto','lf2','exp026'],default='auto')
    ap.add_argument('--work',type=Path,default=WORK)
    ap.add_argument('--assets',type=Path)
    ap.add_argument('--counters',type=Path)
    args = ap.parse_args()
    args.project = None
    args.work = args.work.resolve()
    args.models = [q.resolve() for q in args.models]
    if args.command=='status':
        status = args.work/'status.json'
        print('Last heartbeat:',read(status) if status.exists() else 'none')
        print('Formal archive:',(DEST/'manifest.json').exists())
        for path in args.work.glob('*/*/run.json'):
            print(path.parent,'RD',len(list(path.parent.glob('rd/*/checked.json'))),
                  'viewport',len(list(path.parent.glob('viewport/*/*/checked.json'))))
        return
    if args.command=='verify' or (args.command=='run' and (DEST/'manifest.json').is_file()):
        return verify(DEST)
    if args.command=='run':
        require(not DEST.exists() or not any(DEST.iterdir()), 'inspect partial archive first')
    with single_worker(args.work), heartbeat(args.work,args.command):
        s = Run(args,args.command=='smoke')
        if args.command=='check':
            print('CHECK PASSED',s.key)
            return
        run(s,args)


if __name__=='__main__':
    main()
