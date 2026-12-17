"""EXP-025: fixed Sponza inputs and deployment protocol. No TPS assets required."""
import argparse
import importlib
import platform
import shutil
import subprocess
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE.parent / 'runs/exp025'
DEST = HERE / 'data'
sys.path[:0] = [str(HERE.parent / 'exp021b'), str(ROOT / 'training/train001')]
import run_exp021b  # import order shared with the original Vulkan probes
from common21 import ENGINE, Session, atomic, godot_install, progress, read, require, save, serialized, sha, source_id
from plan001 import budget, chain_bytes
from plan020 import config
from shader21 import spatial
import assets25
import torch

# Never import an unpinned training checkout or change branches during an experiment.
TRAIN = '6bd635a27488cd161926731e13760906fedcc8cf'
TRAIN_FILES = {
    'pilot001': '9cf847421846d132b921d0e30904faa935dcc7a1360f06d3d9ac5b244e58095e',
    'joint001': '9e41c7824fbecc8f6702fce5b28eb96aed53895bf5968929d154dff6e4e876c2',
}
TARGETS = {'floor':9, 'weave':18, 'column':8, 'crest':4}
MODES = ('reference', 'bc7', 'b0_full', 'g2_full', 'b0_matched')
ARM = {'b0_full':'B0', 'g2_full':'G2', 'b0_matched':'B0'}
CAPTURES = ('mask','reference','repeat','bc7',*ARM)
SHOTS = {
    'atrium': [[7.2,1.35,-.27],[-4,3.4,-.26],67],
    'weave': [[5.1,1.88,.33],[3.86,1.68,1.47],46],
    'fabric': [[2.1,2.46,-.1],[.3,2.7,1.7],54],
    'crest': [[-8.7,4.8,-.19],[-11.42,5.03,-.33],44],
    'floor': [[4.63,.55,-.95],[2,0,-.21],58],
}
BINS = ('0-1','1-2','2-3','3-4','4-5','5-6','6+')
SLOTS = tuple((*SHOTS, 'walk'))


def digest(obj):
    return sha(serialized(obj))


def file_hash(path):
    h = sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def trainer():
    package = WORK / 'trainer' / TRAIN
    for name, expected in TRAIN_FILES.items():
        raw = subprocess.run(['git','-C',str(ROOT),'show',TRAIN+':training/train001/'+name+'.py'],
                             capture_output=True)
        require(raw.returncode == 0 and sha(raw.stdout) == expected,
                'Fetch origin training including '+TRAIN+' before starting. '+name)
        path = package / (name+'.py')
        if not path.is_file() or file_hash(path) != expected:
            atomic(path, raw.stdout)
    sys.path.insert(0, str(package))
    for name in TRAIN_FILES:
        m = importlib.import_module(name)
        require(Path(m.__file__).resolve() == package / (name+'.py'), 'Conflicting module '+name)
    return m.Joint


def frames(smoke):
    n = 3 if smoke else 60
    walk = []
    for j in range(n):
        t = j/(n-1)
        walk.append([[5.25-2.2*t,.76+.28*t,-.76+.7*t],[.8-2*t,.61,.38+.25*t],57])
    return {**{k:[v] for k,v in SHOTS.items()}, 'walk':walk}


def recipe(smoke):
    side = 128 if smoke else 1024
    grids = dict(b0_full=side, g2_full=side, b0_matched=113 if smoke else 913)
    opt = config(smoke)
    opt['codec'].update(probes=128 if smoke else 4096,side=side)
    return dict(side=side,grids=grids,training=opt['training'],codec=opt['codec'],
                init_seed=opt['init_seed'],knots=[1,2,4,8] if smoke else [375,750,1500,3000],
                order='R',targets=TARGETS,views=frames(smoke),modes=list(MODES),
                width=320 if smoke else 1440,height=180 if smoke else 810,
                warm=2 if smoke else 12, fps=30, af=1, direct='alpha_fast',
                factor=.5879999995231628,ao=1,tail_start=6)


def shader(mode):
    if mode == 'mask':
        return """shader_type spatial;
render_mode unshaded, fog_disabled;
uniform float source_side;
uniform float code;
void fragment(){
    vec2 p=UV*source_side;
    float l=max(0.0,log2(max(max(length(dFdx(p)),length(dFdy(p))),1e-6)));
    ALBEDO=vec3(code,(min(floor(l),6.0)+1.0)/8.0,0.5);
}
"""
    code = spatial(ARM.get(mode,'reference'), 1)
    # RGB is a linear half texture for the reference and a native sRGB BC7 view for direct.
    if mode == 'bc7':
        code = code.replace('tex_c : filter_linear_mipmap', 'tex_c : source_color, filter_linear_mipmap')
        require('tex_c : source_color' in code, 'Missing BC7 sRGB conversion')
    require(code.count('ALBEDO=a;') == 1, 'Unexpected EXP-021B shader')
    return code.replace('ALBEDO=a;', 'ALBEDO=a*'+str(recipe(False)['factor'])+';')


def signature():
    files = [x for x in HERE.iterdir() if x.suffix in ('.py','.gd','.json') and not x.name.startswith(('test_','viewer','verify'))]
    files += [ROOT/'training/train001/plan001.py', HERE.parent/'exp021b/replay/locked.gd']
    return digest(dict(pc=source_id(),local={x.name:sha(x.read_bytes().replace(b'\r\n',b'\n')) for x in files}))


class Run:
    godot = Session.godot

    def __init__(self, args, smoke):
        self.smoke = smoke
        self.exe,_ = godot_install(argparse.Namespace(base=args.base,godot=args.godot,project=None))
        self.Joint = trainer()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.gpu = torch.cuda.get_device_name(0) if self.device=='cuda' else 'cpu'
        if not smoke:
            require('5060 Ti' in self.gpu, 'Formal run requires the RTX 5060 Ti')
        self.p = p = recipe(smoke)
        self.width,self.height = p['width'],p['height']
        self.opts = p
        driver = '' if self.device=='cpu' else subprocess.check_output(
            ['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
        self.meta = dict(experiment='EXP-025',smoke=smoke,code=signature(),trainer=TRAIN,
                         assets=assets25.REV,manifest=digest(read(HERE/'assets.json')),recipe=p,
                         engine=ENGINE,device=self.device,gpu=self.gpu,driver=driver,
                         cuda=torch.version.cuda,torch=str(torch.__version__),python=platform.python_version(),
                         platform=platform.system(),packages={k:version(k) for k in
                         ('numpy','Pillow','ispc_texcomp','texture2ddecoder')})
        self.key = digest(self.meta)
        self.path = WORK/('smoke' if smoke else 'full')/self.key[:16]
        self.blank = self.project = self.path/'project'
        atomic(self.blank/'project.godot', b'config_version=5\n[application]\nconfig/name="Sponza025"\n[rendering]\nlights_and_shadows/directional_shadow/size=4096\nlights_and_shadows/directional_shadow/soft_shadow_filter_quality=2\n')
        self.dest = self.path/'verified' if smoke else DEST
        progress(f'EXP-025 {"smoke" if smoke else "formal"} {self.gpu}, {self.path}')
        save(self.path/'run.json',self.meta)
        assets25.prepare()
        require(shutil.disk_usage(self.path).free > (120 if smoke else 6000)*1024**2,
                'Need free space for local checkpoints and RGB sequences')
