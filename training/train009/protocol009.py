"""Frozen TRAIN-008 / EXP-026 imports. No change to the earlier sessions or shaders."""
import platform
import shutil
import subprocess
import sys
from argparse import Namespace
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE.parent / 'runs/train009'
DEST = HERE / 'data'
sys.path.insert(0, str(HERE.parent / 'train008'))
import protocol008 as prev
from protocol008 import ARM, PC, pc, fit, grids, codec, Joint, digest, progress, read, require, save, sha
import torch

STARTS = ('random', 'pca')
METHODS = ('base', 'rotate', 'alc', 'lite')
TAGS = tuple(f'{init}-{method}' for init in STARTS for method in METHODS)
LONG = 'long'
# Ties / multiple passes are resolved before inspecting the native holdout.
PRIORITY = tuple(f'{init}-{method}' for method in ('lite','rotate','alc','base') for init in STARTS)
LIMITS = [.044, .10, .10, .10, .20]
PREVIOUS = '5761c7d58f6a5f32d8b6a2c4bc90f2c76a88aa8c82ad3c419e3c9478a0bf949e'


def signature():
    require(prev.signature() == PREVIOUS, 'TRAIN-008 or its dependencies differ from the measured version')
    files = [HERE/n for n in ('protocol009.py','codec009.py','alc009.py','gates009.py','study009.py','run_train009.py')]
    files.append(prev.HERE/'analysis/report008.py')
    return digest([PREVIOUS, {p.name:sha(p.read_bytes().replace(b'\r\n', b'\n')) for p in files}])


def recipe(smoke):
    p = prev.recipe(smoke)
    p.update(methods=list(METHODS), starts=list(STARTS), priority=list(PRIORITY),
             limits=LIMITS, steps_short=p['knots'][-2], steps_long=p['knots'][-1],
             calibration=12 if smoke else 96, cal_seed=92733, cal_guard=[.05,.10],
             cal_near=.25, boot=16 if smoke else 2000, boot_seed=9009,
             timing_rounds=1 if smoke else 3, mode='pack', codec_path='parallel')
    return p


def pairs(p):
    return [(seed, name) for seed in p['seeds'] for name in pc.MATERIALS]


def view(s, tag):
    import copy
    v = copy.copy(s)
    v.models = s.path/'models'/tag
    v.path = s.path/'scene'/tag
    return v


class Session:
    godot = pc.old.Session.godot
    Joint = Joint

    def __init__(self, args, smoke):
        self.smoke = smoke
        self.p = self.opts = p = recipe(smoke)
        self.width, self.height = p['width'], p['height']
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.gpu = torch.cuda.get_device_name(0) if self.device=='cuda' else 'cpu'
        require(smoke or '5060 Ti' in self.gpu, 'Formal run requires an RTX 5060 Ti')
        self.exe, _ = pc.old.godot_install(Namespace(base=args.base,godot=args.godot,project=None))
        driver = '' if self.device=='cpu' else subprocess.check_output(
            ['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
        self.meta = dict(experiment='TRAIN-009', smoke=smoke, pc=PC, trainer=pc.old.TRAIN,
                         code=signature(), parent=PREVIOUS, recipe=p, assets=pc.old.assets25.REV,
                         manifest=digest(read(pc.old.HERE/'assets.json')), engine=pc.old.ENGINE,
                         device=self.device, gpu=self.gpu, driver=driver, cuda=torch.version.cuda,
                         torch=str(torch.__version__), python=platform.python_version(),
                         platform=platform.system(), threads=torch.get_num_threads(),
                         packages={n:version(n) for n in ('numpy','Pillow','ispc_texcomp','texture2ddecoder')})
        self.key = self.train_key = digest(self.meta)
        self.path = WORK/('smoke' if smoke else 'full')/self.key[:16]
        self.dest = self.path/'verified' if smoke else DEST
        self.blank = self.project = self.path/'project'
        prev.atomic(self.project/'project.godot', b'config_version=5\n[application]\nconfig/name="Train009"\n[rendering]\nlights_and_shadows/directional_shadow/size=4096\nlights_and_shadows/directional_shadow/soft_shadow_filter_quality=2\n')
        save(self.path/'run.json',self.meta)
        pc.old.assets25.ASSETS = (args.assets or ROOT/'pc/runs/exp025/assets').resolve()
        progress(f'TRAIN-009 {self.gpu} session {self.path}')
        pc.old.assets25.ASSETS.mkdir(parents=True,exist_ok=True)
        pc.old.assets25.prepare()
        used = sum(x.stat().st_size for x in self.path.rglob('*') if x.is_file())
        need = 128*1024**2 if smoke else 16*1024**3
        require(shutil.disk_usage(self.path).free >= max(128*1024**2,need-used),
                'Insufficient disk space for models and Sponza replays')
