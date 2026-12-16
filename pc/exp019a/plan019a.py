"""EXP-019A predeclared contrasts and deterministic paired GPU schedules."""
from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np
import torch

from check_fold import fold
from models016 import Head

# The first four are separately trained joint checkpoints. All other entries
# share the rank2 texture, input FP16 weights and test points.
SOURCES = {'B0_shared': ('B0', 'shared'), 'G2_shared': ('G2', 'shared'),
           'G2_direct6': ('G2', 'direct6'), 'rank2': ('G2', 'rank2')}
MAIN = (*SOURCES, 'fold_scalar', 'fold_vec4', 'switch_scalar', 'switch_vec4')
FIXED = ('fixed_rank2', 'fixed_scalar', 'fixed_vec4')
INDEX = ('B0_shared', 'G2_shared', 'rank2', 'fold_scalar', 'fold_vec4', *FIXED)
REPACK = 'fold_fp16'
ALL = (*MAIN, *FIXED, REPACK)
SCENES = {f'lod_{v:.1f}': (0, v) for v in (0., .5, 1.5, 2.5)}
SCENES.update(ramp=(1,0.), tiled_50=(2,0.), mixed_50=(3,0.), random_uv=(4,.5),
              tiled_01=(5,0.), mixed_01=(6,0.))
JOBS = [('main', scene, MAIN) for scene in SCENES] + [('index0', 'lod_0.0', INDEX)]
TABLES = ('models', 'quality', 'dispatch', 'timings')


def source(label):
    return label if label in SOURCES else 'rank2'


def protocol(smoke):
    return dict(stage='joint', channel_counts=[9,10], variants=list(ALL),
                jobs=[[suite,scene,list(cases)] for suite,scene,cases in JOBS],
                scenes={k:list(v) for k,v in SCENES.items()}, probes=128 if smoke else 4096,
                side=32 if smoke else 256, size=[64,32] if smoke else [2560,1440],
                warmup=1 if smoke else 3, batch=1 if smoke else 6, rounds=2 if smoke else 16,
                gl_limits=dict(mae=.005,p99=.025), max_fold_error=.0005,
                max_dispatch_error=.005, max_reference_db=.01,
                weights='EXP-016 deployed FP16 to FP32, fold in FP32. Only fold_fp16 rounded again.',
                timer='GL_TIMESTAMP per batch, 8x8 compute, SSBO scalar output and barrier per dispatch')


def orders(material, suite, scene, cases, rounds):
    """Even Williams design, then reverse rows. Balance position and immediate predecessor."""
    n = len(cases)
    if n % 2 or rounds not in (2, 2*n):
        raise ValueError('Unexpected paired suite')
    rng = random.Random(f'EXP019A/{material}/{suite}/{scene}')
    labels = list(cases)
    rng.shuffle(labels)
    base = [(i+1)//2 if i % 2 else -i//2 for i in range(n)]
    rows = [[labels[(k+j)%n] for k in base] for j in range(n)]
    rows += [row[::-1] for row in rows]
    rng.shuffle(rows)
    return rows[:rounds]


def probes(scene, w=64, h=32):
    """Independent CPU construction of the timed UV and LOD patterns for the live-output check."""
    pattern, lod = SCENES[scene]
    idx = np.arange(w*h, dtype=np.uint32)
    x, y = idx%w, idx//w
    p = np.zeros((w*h,4), dtype=np.float32)
    p[:,0], p[:,1] = (x+.5)/w, (y+.5)/h
    p[:,2] = lod
    if pattern == 1:
        p[:,2] = 5*p[:,0]
    elif pattern in (2,3,5,6):
        high = (x//8)%2 == 1 if pattern in (2,5) else x%4 < 2
        p[:,2] = high.astype(np.float32) + (0. if pattern >= 5 else .5)
    elif pattern == 4:
        q = idx*np.uint32(747796405)+np.uint32(2891336453)
        q = ((q >> ((q >> 28)+4)) ^ q) * np.uint32(277803737)
        q ^= q >> 22
        p[:,0], p[:,1] = ((q & 65535)+.5)/65536, ((q >> 16)+.5)/65536
    return p


@dataclass
class Case:
    label: str
    head: Head
    model: object  # provides the channel dimension for EXP-012 GL.check
    textures: list

    def block(self):
        # The original EXP-016 serializer invokes .half(). Do not repeat that
        # rounding after folding. All non-folded heads are already deployed.
        p = torch.cat([v.detach().cpu().reshape(-1) for v in self.head.parameters()])
        if p.dtype != torch.float32 or not torch.isfinite(p).all():
            raise ValueError('Invalid runtime parameters')
        data = p.numpy().tobytes()
        return data + bytes(-len(data)%16)


def variants(bases):
    rank = bases['rank2'].head
    full = fold(rank)
    packed = full.deployed()
    result = {}
    for name in ALL:
        base = bases[source(name)]
        h = base.head if name in SOURCES or name=='fixed_rank2' else packed if name==REPACK else full
        result[name] = Case(name,h,base.model,base.textures)
    return result
