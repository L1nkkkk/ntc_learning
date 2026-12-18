"""Pinned protocols for the Sponza LOD study. No changes to the 025 or training worktrees."""
from argparse import Namespace
from importlib.metadata import version
from pathlib import Path
import platform
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE.parent / 'runs/exp026'
DEST = HERE / 'data'
sys.path[:0] = [str(HERE.parent / x) for x in ('exp025', 'exp022a')]
import plan25 as old
from common21 import atomic, read, save, require, sha, progress
from plan25 import TARGETS, SHOTS, BINS, digest, file_hash
import torch

LAYOUT = {
    'g2': ((0,1),(0,1),(2,3),(2,3),(4,5),(4,5)),
    'shift': ((0,1),(0,1),(2,1),(2,3),(4,3),(4,5)),
    'phase': ((0,1),(2,1),(2,1),(4,3),(4,3),(4,5)),
}
# arm -> physical layout, head, origin of the floating trajectory
PRIMARY = ('b0_full','b0_matched','g2_full','g2_xr2','shift_r2','shift_xr2','phase_xr2','shift952')
CODEC = ('g2_scale','g2_basis','g2_focus')
ARMS = PRIMARY + CODEC
SCENE = PRIMARY + ('g2_basis',)
MODES = ('reference','bc7',*SCENE)
CAPTURES = ('mask','repeat',*MODES)
SLOTS = (*SHOTS,'walk','holdout')
MATERIALS = ('column','floor','weave','crest')
FOLDS = ('g2_v2','g2_fold1','g2_both')
TIMED = ('b0_full','g2_full','g2_fold1','g2_both','shift_r2','shift_xr2','phase_xr2','shift952')
PATTERNS = ('0','0.5','1','1.5','2','2.5','3','3.5','4','4.5','5','ramp','stripes','mixed','mask_bins')
MASK_FRAME = 1  # fixed in advance, not selected by quality or throughput


def base_arm(arm):
    return 'g2_full' if arm in CODEC + FOLDS else arm


def layout(arm):
    a = base_arm(arm)
    require(a in PRIMARY, 'Unknown arm '+a)
    return 'shift' if a=='shift952' else a.split('_')[0]


def xr(arm):
    return arm.endswith('_xr2') or arm=='shift952'


def arch(arm):
    return 'B0' if layout(arm)=='b0' else 'G2'


def pair(arm, j):
    if arch(arm)=='B0':
        return ((0,j),(1,max(0,j-1)))
    return tuple((0,i) for i in LAYOUT[layout(arm)][j])


def budget(p,arm):
    row = old.budget(p['side'],arch(arm),p['grids'][base_arm(arm)])
    if xr(arm):
        row.update(fp16=820,total=row['total']+76)
    return row


def recipe(smoke):
    p = old.recipe(smoke)
    views = p['views']
    views['holdout'] = []
    for j in range(3 if smoke else 60):
        t = j/(2 if smoke else 59)
        views['holdout'].append([[3.6+.95*t,.91+.4*t,-.42-.56*t],
                                 [-.7+1.5*t,.64+.15*t,.58-.43*t],59])
    p['grids'].update({a:p['side'] for a in ARMS if a not in p['grids']})
    p['grids']['shift952'] = 119 if smoke else 952
    p.update(seeds=[0] if smoke else [0,1], modes=list(MODES), arms=list(ARMS),
             layouts={k:list(map(list,v)) for k,v in LAYOUT.items()}, rotations=2 if smoke else 15,
             focus_side=32 if smoke else 256, basis_side=16 if smoke else 64,
             bench=dict(width=128 if smoke else 2560,height=72 if smoke else 1440,
                        warm=1 if smoke else 6,rounds=1 if smoke else 18,
                        patterns=list(PATTERNS),mask_frame=MASK_FRAME),
             viewport=dict(rounds=1 if smoke else 8,warm=5 if smoke else 120,
                           frames=3 if smoke else 300,arms=list(TIMED)))
    return p


def key(seed,name,arm):
    return f'{seed}/{name}/{arm}'


def signature(training_only=False):
    files = [HERE/'plan26.py',HERE/'fit26.py',HERE/'codec26.py',
             old.HERE/'encode25.py',old.HERE/'plan25.py',old.HERE/'assets25.py',
             ROOT/'training/train001/plan001.py']
    if not training_only:
        files += [HERE/'shader26.py',HERE/'bench26.py',HERE/'scene26.py',HERE/'level26.gd',
                  HERE/'measure26.gd',old.HERE/'sponza.gd',old.HERE/'scene25.py',
                  HERE.parent/'exp022a/shader22.py',HERE.parent/'exp022a/measure22.gd',
                  HERE.parent/'exp021b/replay/locked.gd']
    return digest([old.source_id(),{x.relative_to(ROOT).as_posix():
                  sha(x.read_bytes().replace(b'\r\n',b'\n')) for x in files}])


def training_key(meta):
    keys = ('training_code','trainer','assets','manifest','device','gpu','driver','torch','cuda','packages','python')
    p = meta['recipe']
    return digest([{k:meta[k] for k in keys},
                   {k:p[k] for k in ('side','grids','training','knots','init_seed','codec','rotations','focus_side','basis_side','layouts')}])


class Run:
    godot = old.Session.godot

    def __init__(self,args,smoke):
        self.smoke = smoke
        self.exe,_ = old.godot_install(Namespace(base=args.base,godot=args.godot,project=None))
        self.Joint = old.trainer()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.gpu = torch.cuda.get_device_name(0) if self.device=='cuda' else 'cpu'
        require(smoke or ('5060 Ti' in self.gpu and self.device=='cuda'), 'Formal run requires RTX 5060 Ti')
        self.opts = self.p = p = recipe(smoke)
        self.width,self.height = p['width'],p['height']
        driver = '' if self.device=='cpu' else subprocess.check_output(
            ['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
        self.meta = dict(experiment='EXP-026',smoke=smoke,code=signature(),training_code=signature(True),
                         trainer=old.TRAIN,assets=old.assets25.REV,manifest=digest(read(old.HERE/'assets.json')),
                         recipe=p,engine=old.ENGINE,device=self.device,gpu=self.gpu,driver=driver,
                         cuda=torch.version.cuda,torch=str(torch.__version__),python=platform.python_version(),
                         platform=platform.system(),packages={k:version(k) for k in
                         ('numpy','Pillow','ispc_texcomp','texture2ddecoder')})
        self.key,self.train_key = digest(self.meta),training_key(self.meta)
        self.path = WORK/('smoke' if smoke else 'full')/self.key[:16]
        self.models = WORK/'models'/self.train_key[:16]
        self.blank = self.project = self.path/'project'
        self.dest = self.path/'verified' if smoke else DEST
        atomic(self.blank/'project.godot', b'config_version=5\n[application]\nconfig/name="Sponza026"\n[rendering]\nlights_and_shadows/directional_shadow/size=4096\nlights_and_shadows/directional_shadow/soft_shadow_filter_quality=2\n')
        save(self.path/'run.json',self.meta)
        progress(f'EXP-026 {self.gpu} session {self.path} models {self.models}')
        old.assets25.prepare()
        # On resume, account for space already occupied by this key's own caches.
        used = sum(x.stat().st_size for root in (self.path,self.models) for x in root.rglob('*') if x.is_file())
        need = 128*1024**2 if smoke else 18*1024**3
        require(shutil.disk_usage(self.path).free >= max(128*1024**2,need-used),'Insufficient free disk for checkpoints and RGB captures')
