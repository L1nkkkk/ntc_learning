"""LF2-001. Frozen Shift XR2 inference, isolated local state and fixed experiment budgets."""
from pathlib import Path
import sys
import shutil
from argparse import Namespace
from importlib.metadata import version
import platform
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE.parent/'runs/lf2_001'
DEST = HERE/'data'
sys.path.insert(0, str(ROOT/'training/train009'))
import protocol009 as p9
from protocol009 import ARM, pc, fit, grids, codec, digest, sha, progress, require, save, read
import kernel008 as k
import encode008 as enc
import evaluate008 as ev
import codec009
import alc009
import gates009
import torch

PARENT = '6fa0452220ec0e614a9c6162bde236601b31f5be'
PIN = '92e4e7ea856c4da827cf950e43c0e1bd1428de64f58460ffeaf3357035c8a6af'
NAMES = ('floor','column','weave','crest')
FILES = ('protocol.py','engine.py','pilot.py','graph_probe.py','quality.py','study.py','run_lf2.py','verify.py')
CHECK = 'LF2-001'


def signature():
    require(p9.signature()==PIN,'Unexpected TRAIN-009 or EXP-026 implementation')
    return digest([PIN,{f:sha((HERE/f).read_bytes().replace(b'\r\n',b'\n')) for f in FILES}])


def recipe(smoke):
    p = p9.recipe(smoke)
    n = p['training']['samples_per_step']
    require(n==8192 or smoke,'Reference batch drift')
    p['lf2'] = dict(names=list(NAMES[:1] if smoke else NAMES),dev=list(NAMES[:1] if smoke else NAMES[:2]),
        batches=[n,n*2] if smoke else [8192,16384,32768,65536,131072,262144],
        lanes=[1,2] if smoke else [1,2,4,8], warm=1 if smoke else 10, measure=2 if smoke else 36,
        rounds=1 if smoke else 3, checkpoint=4 if smoke else 256, margin=.94,
        early_steps=[1,2] if smoke else [500,1000],
        quality_steps=[8,12,16,24] if smoke else [3000,6000,12000,24000],
        refresh=572188, delta=.5, teacher=.5,
        mem_fraction=.15, mem_floor=2*1024**3, limits=[.044,.10,.10,.10,.20])
    return p


def pairs(p):
    return [(i,m) for i in p['seeds'] for m in p['lf2']['names']]


def source(s,name):
    mat,levels = fit.encode25.source(name,s.p['side'])
    require(mat.num_channels==9 and len(levels)==s.p['side'].bit_length(),'Unexpected PBR input')
    return mat,levels


def new(s,mat,seed,tag,batch=None):
    j = fit.trajectory(s,mat,ARM,seed,digest([s.key,tag,mat.name,seed,batch]))
    if batch is not None:
        j.settings = dict(j.settings,samples_per_step=batch)
    return j


class Session(p9.Session):
    def __init__(self,args,smoke):
        self.smoke = smoke
        self.p = self.opts = recipe(smoke)
        self.width,self.height = self.p['width'],self.p['height']
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.gpu = torch.cuda.get_device_name(0) if self.device=='cuda' else 'cpu'
        require(smoke or '5060 Ti' in self.gpu,'Formal run requires an RTX 5060 Ti')
        self.exe,_ = pc.old.godot_install(Namespace(base=args.base,godot=args.godot,project=None))
        driver = '' if self.device=='cpu' else subprocess.check_output(
            ['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
        self.meta = dict(experiment=CHECK,smoke=smoke,pc=p9.PC,trainer=pc.old.TRAIN,
            code=signature(),parent=PARENT,recipe=self.p,assets=pc.old.assets25.REV,
            manifest=digest(read(pc.old.HERE/'assets.json')),engine=pc.old.ENGINE,
            device=self.device,gpu=self.gpu,driver=driver,cuda=torch.version.cuda,
            torch=str(torch.__version__),python=platform.python_version(),platform=platform.system(),
            threads=torch.get_num_threads(),tf32=bool(torch.backends.cuda.matmul.allow_tf32),
            packages={n:version(n) for n in ('numpy','Pillow','ispc_texcomp','texture2ddecoder')})
        self.key = self.train_key = digest(self.meta)
        self.path = WORK/('smoke' if smoke else 'full')/self.key[:16]
        self.dest = self.path/'verified' if smoke else DEST
        self.blank = self.project = self.path/'project'
        p9.prev.atomic(self.project/'project.godot',
            b'config_version=5\n[application]\nconfig/name="LF2-001"\n[rendering]\n'
            b'lights_and_shadows/directional_shadow/size=4096\n'
            b'lights_and_shadows/directional_shadow/soft_shadow_filter_quality=2\n')
        save(self.path/'run.json',self.meta)
        self.cfg = self.p['lf2']
        require(not self.meta['tf32'],'Turn off TF32')
        if not smoke:
            require(torch.cuda.get_device_properties(0).total_memory >= 14*1024**3,'Need the 16 GB card')
            used = sum(x.stat().st_size for x in self.path.rglob('*') if x.is_file())
            require(shutil.disk_usage(self.path).free>=max(2*1024**3,8*1024**3-used),'Insufficient disk')
        progress(f'{CHECK} {self.gpu} session {self.path}')
        assets = (args.assets or ROOT/'pc/runs/exp025/assets').resolve()
        assets.mkdir(parents=True,exist_ok=True)
        pc.old.assets25.ASSETS = assets
        pc.old.assets25.prepare()
