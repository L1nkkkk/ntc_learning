"""TRAIN-008 locks EXP-026 from Git objects without switching a branch."""
import io
import platform
import shutil
import subprocess
import sys
import zipfile
from argparse import Namespace
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE.parent / 'runs/train008'
PC = '35bf84c43e1f7e5fd29967cf7b349fffa491ab2d'
SNAP = WORK/'src'/PC[:12]
ARM = 'shift_xr2'
B0 = 'b0_full'
PILOT = ('floor', 'weave')
RECIPES = ('random', 'random_low', 'pca', 'pca_low')
# Only read explicitly named blobs. No checkout, remote execution or LFS pulls.
FILES = [f'pc/exp{n}/{f}' for n, names in (
    ('026','plan26.py codec26.py fit26.py bench26.py scene26.py shader26.py probe26.py measure26.gd level26.gd'),
    ('025','plan25.py encode25.py scene25.py assets25.py assets.json sponza.gd'),
    ('022a','measure22.gd shader22.py'), ('021b','level.gd replay/locked.gd')
) for f in names.split()]


def snapshot():
    proc = subprocess.run(['git','-C',str(ROOT),'archive','--format=zip',PC,'--',*FILES],
                          capture_output=True)
    if proc.returncode:
        raise RuntimeError('Fetch origin pc including '+PC+' before running. '+proc.stderr.decode(errors='replace'))
    with zipfile.ZipFile(io.BytesIO(proc.stdout)) as z:
        for f in FILES:
            target = SNAP/f
            data = z.read(f)
            if not target.is_file() or target.read_bytes()!=data:
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(data)


snapshot()
sys.path[:0] = [str(SNAP/'pc/exp026'), str(ROOT/'pc/exp021b'), str(ROOT/'pc/exp022a'),
                str(ROOT/'training/train001'), str(ROOT/'ntc_lab/src')]
import plan26 as pc
from plan26 import atomic, digest, progress, read, require, save, sha
import torch
import fit26 as fit
import codec26 as codec


def load_trainer():
    # TRAIN-001 tests import these names too. Reuse the local source if both blobs
    # match the pinned version, so its relative paths still point to its own data.
    def matches(path,expected):
        return path.is_file() and sha(path.read_bytes().replace(b'\r\n',b'\n'))==expected
    pins = pc.old.TRAIN_FILES
    if not all(matches(ROOT/'training/train001'/(n+'.py'),h) for n,h in pins.items()):
        pc.old.WORK = WORK/'ref'
        pc.old.trainer()
    import joint001
    for name,expected in pins.items():
        require(matches(Path(sys.modules[name].__file__),expected),'Unexpected TRAIN-001 source '+name)
    return joint001


joint = load_trainer()
Joint = joint.Joint


def signature():
    files = [*HERE.glob('*.py'),ROOT/'training/train001/plan001.py',*(SNAP/f for f in FILES)]
    return digest([pc.old.source_id(),{f.relative_to(ROOT).as_posix():
                   sha(f.read_bytes().replace(b'\r\n',b'\n')) for f in files}])


def recipe(smoke):
    p = pc.recipe(smoke)
    p['pilot'] = [1,2,3,4] if smoke else [128,375,750,1500]
    p['validate'] = 16 if smoke else 128
    p['train_rounds'] = 1 if smoke else 3
    p['micro_steps'] = 2 if smoke else 100
    p['warm_steps'] = 1 if smoke else 16
    p['eval_rounds'] = 1 if smoke else 3
    p['pca_side'] = 16 if smoke else 128
    return p


class Session:
    godot = pc.old.Session.godot
    Joint = Joint

    def __init__(self,args,smoke):
        self.smoke = smoke
        self.p = self.opts = p = recipe(smoke)
        self.width,self.height = p['width'],p['height']
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.gpu = torch.cuda.get_device_name(0) if self.device=='cuda' else 'cpu'
        require(smoke or '5060 Ti' in self.gpu,'Formal run requires an RTX 5060 Ti')
        self.exe,_ = pc.old.godot_install(Namespace(base=args.base,godot=args.godot,project=None))
        driver = '' if self.device=='cpu' else subprocess.check_output(
            ['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
        self.meta = dict(experiment='TRAIN-008',smoke=smoke,pc=PC,trainer=pc.old.TRAIN,code=signature(),
                         recipe=p,assets=pc.old.assets25.REV,manifest=digest(read(pc.old.HERE/'assets.json')),
                         engine=pc.old.ENGINE,device=self.device,gpu=self.gpu,driver=driver,
                         cuda=torch.version.cuda,torch=str(torch.__version__),python=platform.python_version(),
                         platform=platform.system(),threads=torch.get_num_threads(),
                         packages={k:version(k) for k in ('numpy','Pillow','ispc_texcomp','texture2ddecoder')})
        self.key = self.train_key = digest(self.meta)
        self.path = WORK/('smoke' if smoke else 'full')/self.key[:16]
        self.dest = self.path/'verified' if smoke else HERE/'data'
        self.blank = self.project = self.path/'project'
        atomic(self.project/'project.godot',b'config_version=5\n[application]\nconfig/name="Train008"\n[rendering]\nlights_and_shadows/directional_shadow/size=4096\nlights_and_shadows/directional_shadow/soft_shadow_filter_quality=2\n')
        save(self.path/'run.json',self.meta)
        pc.old.assets25.ASSETS = (args.assets or ROOT/'pc/runs/exp025/assets').resolve()
        progress(f'TRAIN-008 {self.gpu} session {self.path}')
        pc.old.assets25.ASSETS.mkdir(parents=True,exist_ok=True)
        pc.old.assets25.prepare()
        need = 128*1024**2 if smoke else 16*1024**3
        used = sum(x.stat().st_size for x in self.path.rglob('*') if x.is_file())
        require(shutil.disk_usage(self.path).free >= max(128*1024**2,need-used),'Insufficient disk for captures')


def sync(device):
    if torch.device(device).type=='cuda':
        torch.cuda.synchronize()


def grids(j):
    return {k:p.detach() for k,p in zip(j.dims,j.model.grids,strict=True)}
