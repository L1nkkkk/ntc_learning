"""Shared inputs, identities and isolated Godot child processes."""
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from ntc_lab.exp011b_inputs import progress

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE.parent/'runs/exp021b'
DEST = HERE/'data'
STAGES = ['b1','b2','b3','b4']
PIN = 'a82f15448e9b015440d3bbdf5e10801b260c4e9f'
ENGINE = '4.7.2.stable.official.ed1daf0bf'
MATS = json.loads((HERE/'materials.json').read_text('utf8'))
ARMS = ['B0_256','G2_256','B0_226','G2_224','B0_197']
TRACKS = ['pan','pull','ground','glint']


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return sha256(data).hexdigest()


def serialized(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def atomic(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.part')
    tmp.write_bytes(data)
    tmp.replace(path)


def save(path, value):
    atomic(path,serialized(value))


def read(path):
    return json.loads(path.read_text('utf8'),parse_constant=lambda x:require(False,'nonfinite '+x))


def source_id():
    files = [p for p in HERE.iterdir() if p.suffix in ('.gd','.py','.json') and not p.name.startswith('test_')]
    for tag in ('015','016','017','018','019a','019b','020','020a'):
        files.extend((HERE.parent/('exp'+tag)).glob('*.py'))
    files.extend((ROOT/'ntc_lab/src/ntc_lab').rglob('*.py'))
    files.append(ROOT/'ntc_lab/run_exp011b.py')
    return sha(serialized({p.relative_to(ROOT).as_posix():sha(p.read_bytes().replace(b'\r\n',b'\n'))
                           for p in files}))


def cases(stage, smoke):
    if stage == 'b1':
        return [('fixture',256,a) for a in ARMS]
    ms = MATS[:1] if smoke else MATS
    if stage == 'b2':
        return [(m['name'],64 if smoke else 256,a) for m in ms for a in ARMS]
    return [(m['name'],side,arch+'_'+str(side)) for side in ([64,128] if smoke else [256,1024,2048,4096])
            for m in ms if m['side']>=side for arch in ('B0','G2')]


def inventory(project):
    from PIL import Image
    raw = {}
    for m in MATS:
        name = 'level/geometry/models/'+m['name']+'.tres'
        text = (project/name).read_text('utf8')
        raw[name] = sha(text.encode())
        for p in m['maps']:
            require('res://'+p in text, 'Unexpected texture '+p)
            with Image.open(project/p) as im:
                require(im.size==(m['side'],)*2 and im.mode in ('L','RGB'),'Wrong image '+p)
            raw[p] = sha((project/p).read_bytes())
    return raw


def godot_install(args):
    base = args.base or Path(os.environ.get('LOCALAPPDATA','.'))/'LFNTC/exp021a'
    exe = args.godot or next((base/'tools').rglob('Godot_v4.7.2-stable_win64_console.exe'),None)
    if not exe and shutil.which('godot'):
        exe = Path(shutil.which('godot'))
    require(exe and exe.is_file(),'Supply --godot <4.7.2 console executable>')
    got = subprocess.check_output([str(exe),'--version'],timeout=30,text=True).strip()
    require(got==ENGINE,'Godot build '+got)
    return exe.resolve(), (args.project or base/'projects/tps-demo').resolve()


class Session:
    def __init__(self,args,smoke):
        import torch
        from plan020 import config
        self.smoke = smoke
        self.exe,self.project = godot_install(args)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.opts = config(smoke)
        self.opts['training']['device'] = self.device
        self.opts['arms'] = {a:[a[:2], n if smoke else int(a[3:])]
                             for a,n in zip(ARMS,(64,64,57,56,49))}
        self.opts['codec'].update(probes=128 if smoke else 4096, side=64 if smoke else 256)
        self.width,self.height = (160,96) if smoke else (2560,1440)
        self.frames,self.rounds,self.timed = (3,2,4) if smoke else (120,12,300)
        self.gpu = torch.cuda.get_device_name(0) if self.device=='cuda' else 'cpu'
        meta = dict(experiment='EXP-021B',smoke=smoke,source=source_id(),engine=ENGINE,
                    torch=str(torch.__version__),cuda=torch.version.cuda,device=self.gpu,
                    python=platform.python_version(),os=platform.system(),
                    packages={k:version(k) for k in ['numpy','Pillow','ispc_texcomp','texture2ddecoder']},
                    protocol={k:self.opts[k] for k in ('training','arms','codec','init_seed')})
        if not smoke:
            require(self.device=='cuda' and '5060 Ti' in self.gpu,'Expected RTX 5060 Ti CUDA')
            git = ['git','-C',str(self.project)]
            require(subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()==PIN,'TPS revision')
            require(not subprocess.check_output(git+['status','--porcelain','-uno']),'Tracked TPS edits')
            require((self.project/'.godot/imported').is_dir(),'Finish 021A Godot import first')
            driver = subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True)
            meta.update(driver=driver.strip(),tps=PIN,inputs=inventory(self.project))
        meta.update(video=dict(width=self.width,height=self.height,fps=30,metric='skip' if smoke else 'cvvdp 0.5.7',
                      preset='standard_fhd',tracks=TRACKS,warm_quality=3 if smoke else 60,frames=self.frames,
                      warm_time=3 if smoke else 120,rounds=self.rounds,timed=self.timed),
                    transfer=dict(ridge=.0005,encoder='alpha_fast',refit=self.opts['codec']['steps'],
                                  tail='linear RGBA16F x3, source mip 6 through 1x1'))
        self.meta = meta
        self.key = sha(serialized(meta))
        self.path = WORK/('smoke' if smoke else 'full')/self.key[:16]
        self.blank = self.path/'project'
        atomic(self.blank/'project.godot',b'config_version=5\n[application]\nconfig/name="EXP021B"\n')
        self.dest = self.path/'verified' if smoke else DEST
        progress(f"{self.gpu}, Godot {ENGINE}, session {self.key[:16]}")

    def godot(self,script,out,settings,scene=False):
        project = self.project if scene and not self.smoke else self.blank
        settings = dict(settings,out=out.as_posix(),smoke=self.smoke,width=self.width,height=self.height)
        job = out/'settings.json'
        save(job,settings)
        args = [str(self.exe),'--path',str(project),'--rendering-method','forward_plus',
                '--rendering-driver','vulkan','--audio-driver','Dummy','--disable-vsync',
                '--windowed','--resolution',f'{self.width}x{self.height}']
        if sys.platform=='linux':
            args += ['--display-driver','x11']
        args += ['--script',str(HERE/script),'--',str(job)]
        log = out/'godot.log'
        result = out/'result.json'
        result.unlink(missing_ok=True)
        with log.open('wb') as stream:
            rc = subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,timeout=900 if scene else 180).returncode
        text = log.read_text('utf8',errors='replace')
        if rc or not result.exists() or any(x in text for x in ('SCRIPT ERROR:', 'SHADER ERROR:', 'ERROR:')):
            raise RuntimeError(f'Godot exited {rc}, see {log}\n{text[-1450:]}')
        data = read(result)
        require(data['driver']=='vulkan' and data['method']=='forward_plus','Unexpected renderer')
        require(self.smoke or data['gpu']==self.gpu,'GPU mismatch '+data['gpu'])
        return data
