"""EXP-028. Real material fan-out. No changes to earlier experiment modules."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE.parent/'runs'/'exp028'
DEST = HERE/'data'
sys.path[:0] = [str(HERE.parent/x) for x in ('exp027','exp026')]
import plan26 as p
from plan26 import read, save, atomic, progress, sha, digest, require, file_hash
from plan25 import assets25
import encode25
import models21 as m
import fit26
import codec26 as c
import inputs27
import pc_probe
import fr_core as fr
import shader26
import numpy as np
import torch

B, X, F, D = ARMS = ('b0_full','shift_xr2','FR0','FR3')
DIRECT = 'bc7'
SLOTS = (9,18,8,4,19,6,17,5,7,1,15,10,16,13,12,14,23,21,11,22,24)
NAMES = {v:k for k,v in p.TARGETS.items()}
TARGETS = {NAMES.get(i,f'slot{i:02d}'):i for i in SLOTS}
FP = {B:162,X:820,F:162,D:252}
BYTES = {DIRECT:4194384, B:1756026,X:1407132,F:1406474,D:1406564}
TRACKS = ('walk','holdout')
LEVELS = (3,9,19)


def recipe(smoke):
    r = p.recipe(smoke)
    r.update(targets=dict(list(TARGETS.items())[:2]) if smoke else TARGETS,
             stages=[1,2] if smoke else [4,8,12,18,21],
             sizes=[[256,144]] if smoke else [[1920,1080],[2560,1440],[3840,2160]],
             repeats=1 if smoke else 6, timing_frames=3 if smoke else 180,
             timing_warm=6 if smoke else 60, cal=12 if smoke else 96,
             steps=4 if smoke else 6000, batch=128 if smoke else 4096, interval=2 if smoke else 500,
             guards=[.05,.1], near=.25, slot_order=list(SLOTS), codec_levels=list(LEVELS))
    return {k:r[k] for k in ('side','grids','training','codec','init_seed','knots','views',
        'width','height','warm','af','targets','stages','sizes','repeats','timing_frames',
        'timing_warm','cal','steps','batch','interval','guards','near','slot_order','codec_levels')}


def source(name,side):
    # Preserve EXP-025 tensor preparation and material-specific seed derivation.
    require(name in TARGETS,'Unplanned material')
    prior = encode25.TARGETS
    try:
        encode25.TARGETS = TARGETS
        return encode25.source(name,side)
    finally:
        encode25.TARGETS = prior


def pair(arm,i):
    if arm in (F,D):
        return tuple((0,u) for u in fr.PAIRS[i])
    return p.pair(arm,i)


def active(arm):
    return sorted({k for i in range(6) for k in pair(arm,i)})


def buffer(arm,fp):
    require(len(fp)==FP[arm],'FP16 head size')
    if arm in (B,X):
        return shader26.pack(arm,fp).tobytes()
    a = np.frombuffer(fp,'<f2').astype('f4')
    return pc_probe.weights(arm,a[:72].reshape(9,8),a[72:].reshape(-1,9))


def spatial(arm,side):
    if arm=='mask':
        return p.old.shader('mask').replace('ALBEDO=vec3(code,','''float id=floor(code*8.0+0.5)-1.0;
    ALBEDO=vec3((mod(id,5.0)+1.0)/8.0,''').replace('/8.0,0.5);','/8.0,(floor(id/5.0)+1.0)/8.0);')
    if arm not in (F,D):
        return shader26.spatial(arm)
    base = shader26.spatial(X)
    n = len(buffer(arm,bytes(FP[arm])))//16
    core = pc_probe.decoder(arm,side).replace('1.e-6','1.0e-6').replace('=.5+.5','=0.5+0.5')
    require(base.count(shader26.decoder(X))==1 and 'weights[152]' in base,'XR2 template')
    return base.replace(shader26.decoder(X),core).replace('weights[152]',f'weights[{n}]')


def labels(r):
    return [DIRECT]+[a+'-'+str(n) for n in r['stages'] for a in ARMS]


def schedule(r,index):
    # Reverse each shuffled order in its paired round to offset warmup/drift.
    import random
    seq = labels(r)
    random.Random(28193+index//2).shuffle(seq)
    return seq[::-1] if index%2 else seq


def armspec(label,n):
    if label in ('reference','repeat'):
        return 'reference',n
    if label==DIRECT:
        return DIRECT,0
    arm,count = label.split('-')
    return arm,int(count)
