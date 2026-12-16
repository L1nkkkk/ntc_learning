"""Use EXP-016's BC7 shader and replace only the named contrasts and LOD patterns."""
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import torch

from gl016 import SHADER
from models016 import Head, expected_params
from ntc_lab.exp011b_inputs import progress
from ntc_lab.exp012_gl import GL, Texture
from plan019a import (ALL, FIXED, MAIN, REPACK, SCENES, SOURCES, Case, orders, probes,
                      source, variants)


def replace_once(src, token, text):
    if src.count(token) != 1:
        raise ValueError(f'EXP-016 shader source changed: {token}')
    return src.replace(token, text, 1)


def shader_source(src, case, mode):
    name, h = case.label, case.head
    defs = [f'C {h.channels}', f'NP {expected_params(h.name,h.channels)}', 'H 0',
            f'R {h.rank}', f'PARAM_SLOT {ALL.index(name)}', f'GROUPS {h.groups}',
            'IN_DIM 8', h.name.upper()]
    if name == 'B0_shared':
        defs.append('DUAL')
    if mode == 'check':
        defs.append('CHECK')
    elif mode != 'full':
        raise ValueError(mode)
    header = '#version 430\n' + '\n'.join('#define '+s for s in defs)
    src = replace_once(src, '#version 430', header)
    src = replace_once(src, '    if (pattern == 4) {', '''    if (pattern == 2) lod = ((xy.x / 8) & 1) != 0 ? 1.5 : .5;
    if (pattern == 5) lod = ((xy.x / 8) & 1) != 0 ? 1. : 0.;
    if (pattern == 6) lod = (xy.x & 3) < crossCount ? 1. : 0.;
    if (pattern == 4) {''')
    # All dense rows start on an 8-float boundary. Do not use this substitution
    # for the original rank2 projections, whose packed offsets can be unaligned.
    if name.endswith('_vec4'):
        src = replace_once(src, 'dot8(row*8, a,b) + weightAt(8*GROUPS*C+row)',
                           '(dot(a, packedParams[row*2]) + dot(b, packedParams[row*2+1]))'
                           ' + weightAt(8*GROUPS*C+row)')
    if name in FIXED:
        src = replace_once(src, 'int g = GROUPS == 1 ? 0 : (GROUPS == 3 ? level/2 : level);',
                           'int g = 0; // diagnostic: LOD 0 only')
    if name.startswith('switch_'):
        src = replace_once(src, 'void decode(', 'void byLevel(')
        # Pass a literal level to each call. Whether it is inlined is a compiler decision.
        calls = '\n'.join(f'    case {i}: byLevel(a,b,{i},s,v); break;' for i in range(5))
        body = '''void decode(vec4 a, vec4 b, int level, float s, out float v[C]) {
    switch (level) {
''' + calls + '''
    default: byLevel(a,b,5,s,v); break;
    }
}
void main() {'''
        src = replace_once(src, 'void main() {', body)
    return src


def scene_uniforms(shader, scene, w, h):
    pattern, lod = SCENES[scene]
    for key, value in dict(width=w, count=w*h, pattern=pattern, fixedLod=lod, crossCount=2).items():
        if key in shader:
            shader[key].value = value


class Device(GL):
    def __init__(self, smoke):
        super().__init__(smoke=smoke)
        self.source = SHADER.read_text(encoding='utf-8')
        self.ubos = {}

    def program(self, case, mode='full'):
        key = case.label, case.head.channels, mode
        block = case.block()
        if key not in self.programs:
            try:
                self.programs[key] = self.ctx.compute_shader(shader_source(self.source, case, mode))
            except Exception as exc:
                raise RuntimeError(f'GLSL build failed {key}') from exc
            self.ubos[key] = self.ctx.buffer(reserve=len(block))
        self.ubos[key].write(block)
        self.ubos[key].bind_to_uniform_block(ALL.index(case.label))
        return self.programs[key]

    def close(self):
        for buf in self.ubos.values():
            buf.release()
        super().close()

    def live(self, cases, names, scene):
        """Prepare all UBOs first, then run in reverse to catch binding contamination."""
        if set(names).intersection(FIXED) and scene != 'lod_0.0':
            raise ValueError('Fixed indexing only valid for LOD 0')
        w,h = 64,32
        shaders = {k:self.program(cases[k]) for k in names}
        out = self.ctx.buffer(reserve=w*h*4)
        try:
            out.bind_to_storage_buffer(0)
            result = {}
            for name in reversed(names):
                p = shaders[name]
                scene_uniforms(p,scene,w,h)
                self.bind(cases[name].textures, 'full')
                p.run(w//8,h//8)
                self.ctx.memory_barrier()
                result[name] = np.frombuffer(out.read(),np.float32).copy()
            return result
        finally:
            out.release()

    def dispatch_check(self, cases, names, scene, limit):
        """Compare full-mode weighted output against CHECK at matching coordinates."""
        live = self.live(cases,names,scene)
        p = probes(scene)
        rows = []
        for name in names:
            v = cases[name]
            out = self.check(v, v.textures, p)
            expected = out @ np.arange(1, v.head.channels+1, dtype=np.float32)
            err = np.abs(live[name]-expected)
            peak = float(err.max())
            if not np.isfinite(peak) or peak > limit:
                raise ValueError(f'Live vs CHECK mismatch {name}/{scene} {peak}')
            # The optional second rounding has no equivalence claim, only a
            # CHECK-vs-full test at preflight. All timed folds require Rank2.
            delta = None if name == REPACK else float(np.max(np.abs(live[name]-live[source(name)])))
            if delta is not None and (not np.isfinite(delta) or delta > limit):
                raise ValueError(f'Live vs source mismatch {name}/{scene} {delta}')
            rows.append(dict(variant=name, scene=scene, max_live_error=peak, max_source_error=delta,
                             live_mean=float(live[name].mean())))
        return rows

    @torch.no_grad()
    def preflight(self, opts):
        if len(ALL)>self.ctx.info['GL_MAX_UNIFORM_BUFFER_BINDINGS']:
            raise ValueError('Insufficient UBO slots')
        rng = torch.Generator().manual_seed(1901)
        with ExitStack() as tmp:
            tex = Texture(self,[np.zeros((4,4,4),np.uint8)],'bc7_reencoded')
            tmp.callback(tex.close)
            for c in opts['channel_counts']:
                progress(f'Compiling and dispatching {len(ALL)*2} GLSL programs, {c} channels')
                base = {}
                for label,(arch,head) in SOURCES.items():
                    h = Head(head,c)
                    for p in h.parameters():
                        p.uniform_(-.04,.04,generator=rng)
                    h.b.add_(.45)
                    h.b[...,5] += .4
                    base[label] = Case(label,h.deployed(),SimpleNamespace(W=h.W[0]),
                                       [tex,tex] if arch=='B0' else [tex])
                cases = variants(base)
                # Repacked FP16 is allowed a real quality change and is not timed.
                self.dispatch_check(cases, ALL, 'lod_0.0', opts['max_dispatch_error'])
                self.dispatch_check(cases, MAIN, 'ramp', opts['max_dispatch_error'])
        progress(f'GLSL PREFLIGHT PASSED: {len(self.programs)} programs')
        return len(self.programs)


def time_job(gpu, opts, mat, cases, suite, scene, names):
    if set(names).intersection(FIXED) and scene != 'lod_0.0':
        raise ValueError('Fixed indexing only valid for LOD 0')
    w,h = opts['size']
    schedule = orders(mat,suite,scene,names,opts['rounds'])
    y = gpu.ctx.buffer(reserve=w*h*4)
    rows = []
    try:
        y.bind_to_storage_buffer(0)
        programs = {name:gpu.program(cases[name]) for name in names}
        for name,shader in programs.items():
            scene_uniforms(shader,scene,w,h)
            gpu.bind(cases[name].textures,'full')
            for _ in range(opts['warmup']):
                shader.run(w//8,h//8)
                gpu.ctx.memory_barrier(0x2000)
        for r, order in enumerate(schedule):
            for pos,name in enumerate(order):
                gpu.bind(cases[name].textures,'full')
                dispatch = programs[name].run
                gpu.mark(2*pos)
                for _ in range(opts['batch']):
                    dispatch(w//8,h//8)
                    gpu.ctx.memory_barrier(0x2000)
                gpu.mark(2*pos+1)
            for pos,name in enumerate(order):
                rows.append(dict(material=mat,suite=suite,scene=scene,variant=name,
                                 repeat=r,order=pos,width=w,height=h,batch=opts['batch'],
                                 gpu_ns=gpu.elapsed(2*pos)))
    finally:
        y.release()
    return rows
