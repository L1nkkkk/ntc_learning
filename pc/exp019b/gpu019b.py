"""Group or endpoint selection in EXP-016's native Rank2 decoder, with EXP-019A GPU checks."""
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

import gpu019a as prior
from inputs019a import check
from models016 import Head
from ntc_lab.exp011b_inputs import progress
from ntc_lab.exp012_gl import Texture
from plan019a import Case, SOURCES, variants
from plan019b import COMPARE, LABELS, LEVEL, NEW, TWICE, cases


def shader_source(src, case, mode):
    if case.label not in NEW:
        return prior.shader_source(src, case, mode)
    check(case.head.name == 'rank2' and case.head.groups == 3, 'Invalid specialization')
    # Use the exact same UBO slot, flags and parameter layout as unmodified Rank2.
    src = prior.shader_source(src, replace(case, label='rank2'), mode)
    src = prior.replace_once(src, 'void decode(', 'void rankAt(')
    if case.label == TWICE:
        src = prior.replace_once(src, 'if (same) { s += t; next = false; }',
                                 '// Keep both endpoint calls for every fractional LOD.')
    # s is already computed from the original LOD by main(). Never recompute it
    # from the literal even level, particularly for odd endpoints and cross-group transitions.
    six = case.label == LEVEL
    count, stride, key = (6, 1, 'level') if six else (3, 2, 'level / 2')
    lines = ['void decode(vec4 a, vec4 b, int level, float s, out float v[C]) {',
             f'    switch ({key}) {{']
    for i in range(count):
        tag = 'default' if i == count-1 else f'case {i}'
        lines.append(f'    {tag}: rankAt(a,b,{stride*i},s,v); break;')
    lines.extend(['    }', '}', 'void main() {'])
    return prior.replace_once(src, 'void main() {', '\n'.join(lines))


class Device(prior.Device):
    def program(self, case, mode='full'):
        if case.label not in NEW:
            return super().program(case, mode)
        # Rebind the same physical buffer once during setup. No writes between timed dispatches.
        super().program(replace(case, label='rank2'), mode)
        key = case.label, case.head.channels, mode
        if key not in self.programs:
            try:
                self.programs[key] = self.ctx.compute_shader(shader_source(self.source, case, mode))
            except Exception as exc:
                raise RuntimeError(f'GLSL build failed {key}') from exc
        return self.programs[key]

    @torch.no_grad()
    def preflight(self, opts):
        check(self.ctx.info['GL_MAX_UNIFORM_BUFFER_BINDINGS'] >= 8, 'Need UBO slots 0 to 7')
        rng = torch.Generator().manual_seed(1902)
        with ExitStack() as stack:
            tex = Texture(self, [np.full((4,4,4), 96, np.uint8)], 'bc7_reencoded')
            stack.callback(tex.close)
            for c in opts['channel_counts']:
                progress(f'Compiling and dispatching {len(LABELS)*2} programs, {c} channels')
                pool = {}
                for name,(arch,kind) in SOURCES.items():
                    h = Head(kind,c)
                    for p in h.parameters():
                        p.uniform_(-.08,.08,generator=rng)
                    h.b.add_(.4)
                    h.b[...,5] += .4
                    pool[name] = Case(name,h.deployed(),SimpleNamespace(W=h.W[0]),
                                      [tex,tex] if arch=='B0' else [tex])
                active = cases(variants(pool))
                for scene in ('ramp', 'mixed_01', 'mixed_50'):
                    self.dispatch_check(active, LABELS, scene, opts['max_dispatch_error'])
        check(len(self.programs) == 2*len(LABELS)*len(opts['channel_counts']), 'Incomplete preflight')
        progress(f'GLSL PREFLIGHT PASSED: {len(self.programs)} programs')
        return len(self.programs)


def offgrid(gpu, material, pool, uv, opts):
    """Check actual GPU outputs against unmodified Rank2 at the same off-grid coordinates."""
    n = opts['offgrid_uvs']
    levels = opts['offgrid_lods']
    probes = np.zeros((len(levels),n,4),dtype=np.float32)
    probes[:,:,:2] = uv[:n].detach().cpu().numpy()
    probes[:,:,2] = np.asarray(levels, np.float32)[:,None]

    def read(label):
        case = pool[label]
        y = gpu.check(case,case.textures,probes.reshape(-1,4))
        return y.reshape(len(levels),n,case.head.channels)

    base = read('rank2')
    for label in COMPARE:
        delta = np.abs(read(label)-base)
        for lod, diff in zip(levels,delta,strict=True):
            peak = float(diff.max())
            check(peak <= opts['max_fold_error'], f'{material}/{label}/{lod} off-grid error {peak}')
            yield dict(material=material, variant=label, lod=lod, uvs=n,
                       max_error=peak, mae=float(diff.mean(dtype=np.float64)))
