"""Reuse EXP-019B group_rank2 and B0_shared. Upload the supplied bitstream verbatim."""
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import torch

from bc7_018 import decode, encode
from gpu019b import Device
from inputs019a import check, ref
from models016 import Head
from ntc_lab.exp011b_inputs import progress
from ntc_lab.exp012_gl import FORMAT, Texture
from plan019a import Case, probes
from plan018 import ARCH, SHADER


class PackedTexture(Texture):
    def __init__(self, gpu, chain, stack):
        g = self.gl = gpu.gl
        self.handle = int(g.glGenTextures(1))
        stack.callback(self.close)
        self.bind(0)
        target = g.GL_TEXTURE_2D
        fmt = FORMAT['bc7_reencoded']
        g.glTexParameteri(target,g.GL_TEXTURE_MAX_LEVEL,len(chain)-1)
        for j,(side,blob) in enumerate(chain):
            expected = decode(blob,side)
            gpu.compressed(target,j,fmt,side,side,0,len(blob),blob)
            check(int(g.glGetTexLevelParameteriv(target,j,g.GL_TEXTURE_INTERNAL_FORMAT))==fmt and
                  int(g.glGetTexLevelParameteriv(target,j,g.GL_TEXTURE_COMPRESSED_IMAGE_SIZE))==len(blob)
                  and bool(g.glGetTexLevelParameteriv(target,j,g.GL_TEXTURE_COMPRESSED)), 'BC7 format changed')
            pixels = np.empty((side,side,4),np.uint8)
            g.glGetTexImage(target,j,g.GL_RGBA,g.GL_UNSIGNED_BYTE,pixels)
            check(np.array_equal(expected,pixels),f'GL BC7 texel mismatch at level {j}')


def check_gpu(gpu, arch, head, payload, dims, uv, opts):
    label = SHADER[arch]
    with ExitStack() as stack:
        textures = [PackedTexture(gpu,[(dims[k],payload[k]) for k in dims if k[0]==i],stack)
                    for i in range(2 if arch=='B0' else 1)]
        case = Case(label,head,SimpleNamespace(W=head.W[0]),textures)
        live = gpu.live({label:case},[label],'ramp')[label]
        ref_live = gpu.check(case,textures,probes('ramp')) @ np.arange(1,head.channels+1,dtype=np.float32)
        peak = float(np.max(np.abs(live-ref_live)))
        check(peak<=opts['max_dispatch_error'],f'{label} full vs CHECK mismatch {peak}')
        y = gpu.check(case,textures,ref.probes(uv))
        return torch.from_numpy(y).to(uv.device).reshape(41,len(uv),-1),peak


@torch.no_grad()
def preflight(gpu, opts):
    rng = torch.Generator().manual_seed(1818)
    blob = encode(np.full((4,4,4),121,np.uint8),'fast')
    for arch,kind in ARCH.items():
        for c in opts['channel_counts']:
            h = Head(kind,c)
            for p in h.parameters():
                p.uniform_(-.08,.08,generator=rng)
            h.b.add_(.4)
            h.b[...,5].add_(.4)
            dims = {(i,0):4 for i in range(2 if arch=='B0' else 1)}
            check_gpu(gpu,arch,h.deployed(),dict.fromkeys(dims,blob),dims,torch.rand(16,2,generator=rng),opts)
    # Device.program also sets up the original Rank2 UBO program when building group_rank2.
    expected = {(name,c,mode) for name in SHADER.values()
                for c in opts['channel_counts'] for mode in ('check','full')}
    check(expected.issubset(gpu.programs),'Incomplete shader preflight')
    progress(f'GLSL PREFLIGHT PASSED: {len(expected)} active programs')
    return len(expected)
