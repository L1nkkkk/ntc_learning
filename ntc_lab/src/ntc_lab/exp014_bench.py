"""Counterbalanced GPU timestamps for trained inputs and controlled working sets."""

from __future__ import annotations

from contextlib import ExitStack
import random

import numpy as np

from .exp011b_inputs import MATERIALS, progress
from .exp012_bench import MAX_MAE, MAX_P99, SCENES
from .exp012_gl import Texture
from .exp014_gl import LODS, bind_models, quality
from .exp014_models import VARIANTS, Candidate

PATTERNS = {**SCENES, **{f"lod_{i}.0": (0, float(i), 0) for i in (3, 4, 5)}}
PRESSURE = ("lod_0.5", "lod_1.5", "lod_2.5", "ramp", "tiled_50", "mixed_50", "random_uv")
TRAINED = tuple((v, "full") for v in VARIANTS)
CONTROL = tuple((v, mode) for v in ("B0", "G2", "D1") for mode in ("full", "sample_only"))


def protocol(smoke):
    return dict(resolutions=[[64, 32]] if smoke else [[1920, 1080], [2560, 1440]],
                sides=[32, 128] if smoke else [256, 1024, 4096],
                batch=1 if smoke else 16, warmup=1 if smoke else 4,
                repeats=dict(trained=2*len(TRAINED), working_set=2*len(CONTROL)),
                order="Williams rows plus reversals, permuted within condition",
                scenes={k: list(v) for k, v in PATTERNS.items()}, pressure=list(PRESSURE),
                noise_seed=12, lods=LODS, max_mae=MAX_MAE, max_p99=MAX_P99)


def conditions(opts, mat):
    for w, h in opts["resolutions"]:
        for scene in PATTERNS:
            yield "trained", w, h, scene, 0
    if mat in (MATERIALS[0], "synthetic_mat"):
        for side in opts["sides"]:
            for w, h in opts["resolutions"]:
                if side != opts["sides"][-1] and h != opts["resolutions"][0][1]:
                    continue
                for scene in PRESSURE:
                    yield "working_set", w, h, scene, side


def orders(mat, fmt, job):
    """Each case occupies every slot twice and follows every other case twice."""
    cases = list(CONTROL if job[0] == "working_set" else TRAINED)
    n = len(cases)
    rng = random.Random(f"EXP014/{mat}/{fmt}/" + "/".join(map(str, job)))
    rng.shuffle(cases)
    # Williams design: 0, 1, n-1, 2, n-2, ...
    base = [(j+1)//2 if j % 2 else -(j//2) for j in range(n)]
    rows = [[cases[(v+i) % n] for v in base] for i in range(n)]
    rows = rows + [row[::-1] for row in rows]
    rng.shuffle(rows)
    return rows


def timings(gpu, opts, mat, fmt, variants, bindings, output, job):
    kind, w, h, scene, side = job
    pattern, lod, k = PATTERNS[scene]
    programs = {}
    schedule = orders(mat.name, fmt, job)
    for label, mode in schedule[0]:
        p = gpu.program(variants[label], mode)
        for name, value in dict(width=w, count=w*h, pattern=pattern, fixedLod=lod, crossCount=k).items():
            p[name].value = value
        programs[label, mode] = p
    output.bind_to_storage_buffer(0)
    groups = w // 8, h // 8
    barrier = gpu.ctx.memory_barrier
    for (label, mode), program in programs.items():
        gpu.bind(bindings[label], mode)
        for _ in range(opts["warmup"]):
            program.run(*groups)
            barrier(0x2000)  # GL_SHADER_STORAGE_BARRIER_BIT
    rows = []
    for repeat, order in enumerate(schedule):
        # Read timestamps only after queueing the entire paired round.
        for pos, case in enumerate(order):
            label, mode = case
            gpu.bind(bindings[label], mode)
            dispatch = programs[case].run
            gpu.mark(2*pos)
            for _ in range(opts["batch"]):
                dispatch(*groups)
                barrier(0x2000)
            gpu.mark(2*pos+1)
        for pos, (label, mode) in enumerate(order):
            rows.append(dict(material=mat.name, format=fmt, suite=kind, width=w, height=h,
                             scene=scene, side=side or mat.width, variant=label, mode=mode,
                             repeat=repeat, order=pos, batch=opts["batch"], gpu_ns=gpu.elapsed(2*pos)))
    return rows


def noise(gpu, stack, opts, side, fmt):
    """Share the very same primary texture. Preserve EXP-012 random inputs."""
    rng = np.random.default_rng(opts["noise_seed"])

    def make(n):
        progress(f"{fmt} preparing synthetic {n}x{n} mip chain outside timing interval")
        chain = [rng.integers(0, 256, size=(n >> i, n >> i, 4), dtype=np.uint8)
                 for i in range(n.bit_length())]
        tex = Texture(gpu, chain, fmt, readback=False)
        stack.callback(tex.close)
        return tex

    a, b = make(side), make(side // 2)
    info = dict(side=side, primary_sha256=a.digest, secondary_sha256=b.digest,
                primary_bytes=a.size, secondary_bytes=b.size)
    return {"B0": [a, b], "G2": [a], "D1": [a]}, info


def collect(gpu, opts, prepared, fmt):
    mat, _, _, variants, _ = prepared
    software = fmt not in gpu.info["formats"]
    with ExitStack() as stack:
        bindings = bind_models(gpu, stack, variants, fmt, software)
        scores, models = quality(gpu, prepared, bindings, fmt, software)
        data = dict(timings=[], models=models, quality=scores, working_sets=[])
        if software:
            return data
        output = gpu.ctx.buffer(reserve=4*max(w*h for w, h in opts["resolutions"]))
        stack.callback(output.release)
        # Isolate address and sampler differences. All three programs use the same W/b.
        matched = {v: Candidate(v, variants["B0"].model) for v in ("B0", "G2", "D1")}
        jobs = list(conditions(opts, mat.name))
        with ExitStack() as synthetic:
            current = 0
            for i, job in enumerate(jobs, 1):
                category, w, h, scene, side = job
                if side and side != current:
                    synthetic.close()
                    textures, info = noise(gpu, synthetic, opts, side, fmt)
                    data["working_sets"].append(info)
                    current = side
                progress(f"{mat.name}/{fmt} [{i}/{len(jobs)}] {category} {side or mat.width} "
                         f"{w}x{h} {scene}")
                data["timings"].extend(timings(gpu, opts, mat, fmt, matched if side else variants,
                                                textures if side else bindings, output, job))
            gpu.ctx.finish()
        return data
