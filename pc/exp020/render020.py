"""Native BC7 compute rendering and paired GL timestamps for the desktop batch."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from contextlib import ExitStack

import numpy as np
import torch
import gpu019a
from gpu019b import shader_source
from gpu018 import PackedTexture
from inputs018 import check, ref
from plan018 import SHADER, sizes
from plan019a import Case, ALL, orders
from plan020 import TIMER, PAIRS
from ntc_lab.exp011b_inputs import progress

GLSL = Path(__file__).with_name("scene020.glsl")


def camera(scene,t):
    # Unwrapped infinite plane. The two ground paths differ only in the filter.
    light,view = (-.75,.35,.56),(.65,0,.76)
    lens = (2**(.75+1.75*t),1.,0.,0.)
    if scene=='pan':
        lens = (2**1.5,1.,0.,.21*t)
    elif scene=='glint':
        lens = (2**1.5,1.,0.,0.)
        light,view = (.6*(2*t-1),.45,.893),(0.,-.45,.893)
    elif scene.startswith('ground'):
        lens = (2**.45,4.,.94,.19*t)
        light,view = (.25,.8,.5),(0.,-.968,.25)
    return lens,view,light


def scene_source(gpu,case,c,ss):
    if case is None:
        prefix = f'#version 430\n#define C {c}\n#define REFERENCE\n#define SS {ss}\n'
        prefix += 'layout(local_size_x=8, local_size_y=8) in;\n'
    else:
        src = shader_source(gpu.source,case,'full')
        # Take the exact production path from just after UV and LOD selection
        # through normal normalization. Exclude only dispatch and store code.
        prefix,main = src.split('void main() {')
        prefix = gpu019a.replace_once(prefix,
            'layout(std430, binding=0) writeonly buffer Result { float outData[]; };','')
        body = main[main.index('    vec4 a, b;'):main.rindex('#ifdef CHECK')]
        body = gpu019a.replace_once(body,'    float v[C];','')
        prefix += 'void attributes(vec2 uv,float lod,out float v[C]) {\n'+body+'}\n'
    return prefix+GLSL.read_text(encoding='utf8')


def release(stack,obj):
    stack.callback(obj.release)
    return obj


def program(gpu,case,c,ss):
    key = ('scene',case.label if case else 'ref',c,ss)
    if key not in gpu.programs:
        gpu.programs[key] = gpu.ctx.compute_shader(scene_source(gpu,case,c,ss))
    return gpu.programs[key]


def upload(gpu,h,payload,arch,side,stack):
    dims = sizes(arch,side)
    textures = [PackedTexture(gpu,[(dims[k],payload[k]) for k in dims if k[0]==i],stack)
                for i in range(2 if arch=='B0' else 1)]
    return Case(SHADER[arch],h,SimpleNamespace(W=h.W[0]),textures)


@dataclass
class Draw:
    gpu: object
    shader: object
    case: object
    ubo: object
    textures: list
    source_side: int

    def render(self,scene,t,wh,jitter=(0.,0.),left=0,width=None):
        p,gpu = self.shader,self.gpu
        w,h = wh
        width = w if width is None else width
        if self.case is not None:
            gpu.bind(self.textures,'full')
            slot = 'rank2' if self.case.label=='group_rank2' else self.case.label
            self.ubo.bind_to_uniform_block(ALL.index(slot))
        else:
            for i,tex in enumerate(self.textures):
                tex.use(location=i)
                gpu.gl.glBindSampler(i,0)
        lens,view,light = camera(scene,t)
        for name,value in dict(extent=(w,h),lens=lens,viewDir=view,lightDir=light,
            sourceSide=float(self.source_side),jitter=jitter,xBase=left,stripWidth=width,
            maxTaps=4 if scene=='ground_af4' else 1).items():
            p[name].value = value
        p.run((width+7)//8,(h+7)//8)
        gpu.ctx.memory_barrier(0x2000)


def decoded(gpu,case,o,stack):
    p = program(gpu,case,case.head.channels,o['ss'])
    return Draw(gpu,p,case,release(stack,gpu.ctx.buffer(case.block())),case.textures,o['codec']['side'])


def reference(gpu,mat,o,stack):
    # Exactly the same physical level zero for both architectures.
    value = ref.raw_to_physical_tensor(torch.as_tensor(mat.tensor),mat).numpy()
    c = mat.num_channels
    base = np.pad(value,((0,0),(0,0),(0,12-c))).astype('f4')
    tex = [release(stack,gpu.ctx.texture((mat.width,mat.height),4,
            base[...,j:j+4].tobytes(),dtype='f4')) for j in (0,4,8)]
    return Draw(gpu,program(gpu,None,c,o['ss']),None,None,tex,mat.width)


def read(draw,buf,scene,t,wh,jitter=(0.,0.)):
    buf.bind_to_storage_buffer(0)
    draw.render(scene,t,wh,jitter)
    draw.gpu.ctx.memory_barrier()
    raw = np.frombuffer(buf.read(),np.float32).reshape(wh[1],wh[0],4).copy()
    check(np.isfinite(raw).all() and raw.min()>=0 and raw[...,3].max()<=5 and
          raw[...,:3].max()<=1.00001,'Bad PBR output')
    return raw


def available_kib(gpu):
    # Driver-wide counter includes all processes. Never used as resource residency.
    if gpu.info['software'] or 'GL_NVX_gpu_memory_info' not in gpu.ctx.extensions:
        return None
    import ctypes
    from OpenGL.raw.GL.VERSION.GL_1_0 import glGetIntegerv
    value = ctypes.c_int()
    glGetIntegerv(0x9049,ctypes.byref(value))
    return value.value if value.value>0 else None


def stripes(width,k):
    cuts = [round(width*i/k) for i in range(k+1)]
    return [(i,j-i) for i,j in zip(cuts,cuts[1:])]


def timed_pair(gpu,pool,pair,names,o,suite,scene,stack):
    """Two resident sets, same material order, no compilation or UBO upload in a draw."""
    w,h = o['gpu_size']
    size = w*h
    raw = scene in ('mixed_50','ramp')
    buf = release(stack,gpu.ctx.buffer(reserve=size*(4 if raw else 16)))
    buf.bind_to_storage_buffer(0)
    draws = {}
    for a in pair:
        if raw:
            case = pool[names[0],a]
            shader = gpu.program(case)
            gpu019a.scene_uniforms(shader,scene,w,h)
            draws[a] = (case,shader)
        else:
            draws[a] = [decoded(gpu,pool[m,a],o,stack) for m in names]
    bounds = stripes(w,len(names))
    def dispatch(arm,repeats):
        if raw:
            case,p = draws[arm]
            for _ in range(repeats):
                p.run(w//8,h//8)
                gpu.ctx.memory_barrier(0x2000)
        else:
            for _ in range(repeats):
                for d,(left,width) in zip(draws[arm],bounds,strict=True):
                    d.render(scene,.5,(w,h),left=left,width=width)

    for a in pair:
        if raw:
            gpu.bind(draws[a][0].textures,'full')
        dispatch(a,o['warmup'])
    rows = []
    for r in range(o['rounds']):
        # Randomize each pair of forward/reverse rounds together.
        order = orders(suite,str(pair),scene+str(r//2),pair,4)[0]
        if r%2:
            order = order[::-1]
        for i,a in enumerate(order):
            if raw:
                gpu.bind(draws[a][0].textures,'full')
            gpu.mark(i*2)
            dispatch(a,o['batch'])
            gpu.mark(i*2+1)
        for i,a in enumerate(order):
            rows.append(dict(suite=suite,base=pair[0],candidate=pair[1],scene=scene,
                        arm=a,repeat=r,position=i,batch=o['batch'],width=w,height=h,
                        gpu_ns=gpu.elapsed(i*2)))
    return rows


def timing(gpu,o,models):
    for pair in PAIRS:
        with ExitStack() as resident:
            pool = {}
            for name in o['names']:
                for arm in pair:
                    payload,h = models[name,arm]
                    pool[name,arm] = upload(gpu,h,payload,*o['arms'][arm],resident)
            rows = []
            for suite in [*o['names'],'mixed']:
                for scene in (TIMER if suite!='mixed' else TIMER[2:]):
                    names = o['names'] if suite=='mixed' else [suite]
                    with ExitStack() as stack:
                        rows.extend(timed_pair(gpu,pool,pair,names,o,suite,scene,stack))
            progress(f'GPU timestamps {pair[0]} / {pair[1]}: {len(rows)} observations')
            yield rows



def pbr_error(draw,buf,mat,wh):
    """Check the integrated cross-group PBR program against CHECK plus NumPy shading."""
    from ntc_lab.exp005_rd_filtering import render_pbr_cook_torrance
    scene,t = 'pan',.5
    w,h = wh
    lens,view,light = camera(scene,t)
    got = read(draw,buf,scene,t,wh)
    yy,xx = np.mgrid[:h,:w]
    query = np.zeros((h,w,4),np.float32)
    query[...,0] = .5+lens[3]+(xx+.5-w*.5)*lens[0]/mat.width
    query[...,1] = .5+(yy+.5-h*.5)*lens[0]/mat.width
    query[...,2] = 1.5
    check(np.allclose(got[...,3],1.5,atol=1e-5),'Unexpected screen LOD')
    x = draw.gpu.check(draw.case,draw.textures,query.reshape(-1,4))
    expected = render_pbr_cook_torrance(mat,x.reshape(h,w,-1),view_dir=view,light_dir=light)
    error = np.abs(expected-got[...,:3])
    mae,p99 = float(error.mean()),float(np.quantile(error,.99))
    check(mae<.002 and p99<.01,f'PBR vs independent shader mismatch {mae} {p99}')
    return mae,p99
