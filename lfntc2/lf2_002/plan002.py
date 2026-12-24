"""Frozen LF2-001 source and XR2 start, LF2-002 protocol and model selection."""
from pathlib import Path
import platform
import subprocess
import sys
from importlib.metadata import version
from types import SimpleNamespace

import numpy as np
import torch

import teacher002 as net

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE.parent / 'runs/lf2_002'
DEST = HERE / 'data'
sys.path.insert(0, str(HERE.parent / 'lf2_001'))
import protocol as old
from protocol import digest, sha, read, save, progress, require, k, codec as codec
from engine import PAIRS, Engine

PARENT = '80c18ae2086a8ffd1490d8ba6869a8d91b522671'
LF1 = '539078e6e04b70985618e9d6a007cc1e2251e9f9f731aaf8f31f95c747e64771'
FILES = ('teacher002.py', 'plan002.py', 'fit002.py', 'verify002.py', 'run_lf2_002.py')
LABEL = 'LF2-002'
ASSETS = old.pc.old.assets25


def signature():
    require(old.signature() == LF1 and PAIRS == net.PAIRS, 'LF2-001 source or layout changed')
    return digest([LF1, {n: sha((HERE/n).read_bytes().replace(b'\r\n', b'\n')) for n in FILES}])


def recipe(smoke):
    cfg = dict(seed=0, init=190271, stream=440013, lr_grid=.003, lr_head=.002, lr_end=.06,
               eps=1e-10, validation_side=128, val_seed=47029, holdout=4096,
               save_every=500, log_every=100, specs={a:list(s) for a,s in net.SPECS.items()},
               screen=dict(names=['weave','column'], side=256, warm=384, batch=1024,
                           arms=list(net.SPECS), knots=[192,384,768]),
               main=dict(names=['weave','column','floor','crest'], side=1024, warm=3000,
                         batch=4096, knots=[1500,3000,6000]))
    if smoke:
        cfg.update(validation_side=12, holdout=128, save_every=3, log_every=2)
        cfg['screen'].update(names=['weave'], side=64, warm=3, batch=32, knots=[2,4])
        cfg['main'].update(names=['weave'], side=128, warm=4, batch=48, knots=[2,4,6])
    return cfg


def run_meta(smoke, device):
    gpu, driver, vram = 'cpu', '', 0
    if device == 'cuda':
        gpu = torch.cuda.get_device_name()
        vram = torch.cuda.get_device_properties(0).total_memory
        driver = subprocess.check_output(['nvidia-smi','--query-gpu=driver_version',
                                           '--format=csv,noheader'], text=True).strip()
    if not smoke:
        require(device == 'cuda' and '5060 Ti' in gpu and vram >= 14*1024**3 and
                torch.cuda.device_count() == 1 and len(driver.splitlines()) == 1,
                'Formal protocol requires the single RTX 5060 Ti 16GB')
    return dict(experiment=LABEL, parent=PARENT, code=signature(), previous=LF1, pc=old.p9.PC,
                assets=ASSETS.REV, asset_manifest=digest(read(ASSETS.ROOT/'assets.json')),
                device=device, gpu=gpu, driver=driver, total_bytes=vram, torch=str(torch.__version__),
                cuda=torch.version.cuda, python=platform.python_version(), platform=platform.system(),
                packages={x:version(x) for x in ('numpy','Pillow','ispc_texcomp','texture2ddecoder')},
                threads=torch.get_num_threads(), tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                smoke=smoke, recipe=recipe(smoke))


def stage_args(s, part):
    cfg = s.cfg[part]
    p = old.recipe(s.smoke)
    p['side'] = p['grids'][old.ARM] = cfg['side']
    if part == 'screen':
        p['training'].update(steps=cfg['warm'], samples_per_step=256 if s.smoke else 2048)
    return SimpleNamespace(device=s.device, p=p, key=s.key, Joint=old.p9.Joint, smoke=s.smoke)


def source(s, part, name):
    args = stage_args(s, part)
    mat, levels = old.source(args, name)
    physical = [codec.ref.raw_to_physical_tensor(x,mat).to(s.device) for x in levels[:6]]
    uv = codec.stratified(s.cfg['validation_side'], s.cfg['val_seed'])
    reserve = old.fit.m.points(s.cfg['holdout'])
    codec.distinct(uv, reserve)
    ids = dict(source=sha(mat.tensor.tobytes()), mips=[sha(x.numpy().tobytes()) for x in levels[:6]],
               val=sha(uv.numpy().tobytes()), reserve=sha(reserve.numpy().tobytes()))
    return SimpleNamespace(args=args, mat=mat, ids=ids, physical=physical, val=uv.to(s.device),
                           reserve=reserve.to(s.device), bank=torch.cat([a.view(-1,9) for a in physical]))


def rank(row):
    # Never read the reserved UVs here.
    q = row['validation']
    return (q['q35'], q['mid14'], q['lod2'], -row['step'])


def challenger(screen):
    choices = {}
    for arm in net.SPECS:
        if arm not in ('base','xr2'):
            scores = [rank(m['models'][arm]['curve'][-1])[:3] for m in screen.values()]
            choices[arm] = np.mean(scores, axis=0).tolist()
    return dict(arm=max(choices, key=choices.get), scores=choices)


def arms(part, choice):
    return list(net.SPECS) if part == 'screen' else ['xr2','base',choice['arm']]


def select(models):
    picks = {a:max(row['curve'], key=rank) for a,row in models.items()}
    best = max(sorted(a for a in picks if a != 'xr2'), key=lambda a:rank(picks[a]))
    return dict(teacher=best, steps={a:row['step'] for a,row in picks.items()})


def metadata(session, part, name, arch, step, side, inputs):
    return dict(format=net.FORMAT, channels=net.CHANNELS, pairs=[list(x) for x in net.PAIRS],
                arch=arch, spec=list(net.SPECS[arch]), side=side, session=session,
                source=inputs['source'], material=name, step=step, part=part)
