"""Paired GL measurements, deployment checks and explicit diagnostic workloads."""

from __future__ import annotations

from contextlib import ExitStack
import copy
import random

import numpy as np
import torch

from .exp009_eval import get_property_slices, metrics_from_preds, sample_gt_lod
from .exp011b_inputs import MATERIALS, progress
from .exp012_gl import Texture
from .exp012_models import VARIANTS, pyramids

LODS = sorted({k / 2 for k in range(11)} | {i + j / 8 for i in (1, 3) for j in range(1, 8)})
# pattern, fixed LOD, crossCount out of 4
SCENES = {f"lod_{l:.1f}": (0, l, 0) for l in (0., .5, 1., 1.5, 2., 2.5, 3.5, 4.5)}
SCENES["ramp"] = (1, 0., 0)
SCENES.update({f"{label}_{25*k}": (p, 0., k)
               for label, p in (("tiled", 2), ("mixed", 3)) for k in (1, 2, 3)})
SCENES["random_uv"] = (4, .5, 0)
FULL = [(v, "full") for v in VARIANTS]
CONTROLS = [("B0", "nearest_mip"), ("B0", "sample_only"), ("G2", "sample_only"),
            ("G2", "alu_only"), ("G2", "write_only")]
PRESSURE = [(v, mode) for v in ("B0", "G2") for mode in ("full", "sample_only")]
MAX_MAE, MAX_P99 = .005, .025


def protocol(smoke):
    return dict(resolutions=[[64, 32]] if smoke else [[1920, 1080], [2560, 1440]],
                repeats=2 if smoke else 11, batch=2 if smoke else 6, warmup=1 if smoke else 3,
                pressure_sides=[32, 128] if smoke else [256, 4096], lods=LODS,
                scenes={label: list(value) for label, value in SCENES.items()},
                max_mae=MAX_MAE, max_p99=MAX_P99)


def plan(opts, material, fmt):
    """Expose the expected keys for independent validation of data completeness."""
    for w, h in opts["resolutions"]:
        for scene in SCENES:
            yield "decode", w, h, scene, 0, FULL
    if material in (MATERIALS[0], "synthetic_mat"):
        w, h = opts["resolutions"][0]
        for scene in ("lod_0.5", "lod_1.5", "lod_2.5", "ramp", "mixed_50"):
            yield "control", w, h, scene, 0, FULL[:2] + CONTROLS
        if fmt == "rgba8":
            for side in opts["pressure_sides"]:
                for scene in ("lod_0.5", "random_uv"):
                    yield "working_set", w, h, scene, side, PRESSURE


def _make_probes(uv):
    probes = np.zeros((len(LODS), len(uv), 4), dtype=np.float32)
    probes[:, :, :2] = uv.cpu().numpy()
    probes[:, :, 2] = np.asarray(LODS)[:, None]
    return probes.reshape(-1, 4)


def check_error(mae, p99):
    if not (0 <= mae <= MAX_MAE and 0 <= p99 <= MAX_P99):
        raise ValueError(f"GL vs reference mismatch (MAE={mae:.6g}, p99={p99:.6g})")


@torch.no_grad()
def quality(gpu, mat, physical, uv, variants, bindings, fmt):
    """Reference uses GL readback of each level, including any re-encoding loss."""
    probes = _make_probes(uv)
    slices = get_property_slices(mat)
    gt = {lod: sample_gt_lod(physical, uv, lod, mat) for lod in LODS}
    rows, sizes = [], []
    for v in variants:
        textures = bindings[v.name]
        progress(f"{mat.name}/{fmt}/{v.name} validating {len(LODS)} LODs x {len(uv)} probes")
        y = gpu.check(v, textures, probes).reshape(len(LODS), len(uv), mat.num_channels)
        if not np.isfinite(y).all():
            raise FloatingPointError("GL returned non-finite output")
        ref = copy.deepcopy(v.model)
        if v.name == "B0":
            ref.load_pyrs_np(*(tex.decoded for tex in textures))
        else:
            ref.load_grids_np(textures[0].decoded)
        tags = dict(material=mat.name, format=fmt, variant=v.name)
        payload = sum(t.size for t in textures)
        sizes.append(dict(**tags, textures=len(textures), feature_bytes=payload,
                          params_bytes=v.params_bytes, bpp=8*(payload+v.params_bytes)/(mat.width*mat.height),
                          beta12=v.beta[0], beta34=v.beta[1],
                          texture_sha256="+".join(t.digest for t in textures)))
        for lod, block in zip(LODS, y):
            expected = ref.forward_lod(uv, v.adjusted_lod(lod), mat)
            pred = torch.from_numpy(block).to(uv.device)
            delta = (pred - expected).abs().cpu().numpy()
            mae, p99 = float(delta.mean()), float(np.quantile(delta, .99))
            check_error(mae, p99)
            score = metrics_from_preds(pred, gt[lod], mat, slices)
            rows.append(dict(**tags, lod=lod, uv=len(uv), mae=mae, p99=p99, max_abs=float(delta.max()),
                             psnr=score["psnr_channel"], mse=score["mse_channel"],
                             normal_deg=score["normal_ang_mean"], normal_p95=score["normal_ang_p95"],
                             albedo_psnr=score["albedo_psnr"], roughness_psnr=score["roughness_psnr"]))
    if uv.is_cuda:
        torch.cuda.synchronize()
    return rows, sizes


def _timings(gpu, opts, mat, fmt, variants, bindings, output, job):
    kind, w, h, scene, side, cases = job
    pattern, lod, k = SCENES[scene]
    programs = {}
    for label, mode in cases:
        p = gpu.program(variants[label], mode)
        for uniform, value in dict(width=w, count=w*h, pattern=pattern, fixedLod=lod, crossCount=k).items():
            if uniform in p:
                p[uniform].value = value
        programs[label, mode] = p
    output.bind_to_storage_buffer(0)
    order = list(cases)
    rng = random.Random(f"exp012/{mat.name}/{fmt}/{kind}/{w}/{scene}/{side}")
    groups = ((w + 7) // 8, (h + 7) // 8)
    barrier = gpu.ctx.memory_barrier
    for label, mode in order:
        gpu.bind(bindings[label], mode)
        for _ in range(opts["warmup"]):
            programs[label, mode].run(*groups)
            barrier(0x2000)  # GL_SHADER_STORAGE_BARRIER_BIT, also used in timed batches
    rows = []
    for repeat in range(opts["repeats"]):
        rng.shuffle(order)
        # Never wait for a query result until the whole randomized round is queued.
        for pos, (label, mode) in enumerate(order):
            gpu.bind(bindings[label], mode)
            dispatch = programs[label, mode].run
            gpu.mark(2*pos)
            for _ in range(opts["batch"]):
                dispatch(*groups)
                barrier(0x2000)
            gpu.mark(2*pos+1)
        for pos, (label, mode) in enumerate(order):
            ns = gpu.elapsed(2*pos)
            rows.append(dict(material=mat.name, format=fmt, suite=kind, width=w, height=h,
                             scene=scene, side=side or mat.width, variant=label, mode=mode,
                             repeat=repeat, order=pos, batch=opts["batch"], gpu_ns=ns))
    return rows


def _pressure(gpu, stack, side):
    """Identical first chain. Only working-set size and address locality vary."""
    rng = np.random.default_rng(12)
    def noise(n):
        chain = [rng.integers(0, 256, size=(n >> i, n >> i, 4), dtype=np.uint8)
                 for i in range(n.bit_length())]
        tex = Texture(gpu, chain, "rgba8", readback=False)
        stack.callback(tex.close)
        return tex
    a, b = noise(side), noise(side // 2)
    return {"B0": [a, b], "G2": [a]}


def collect(gpu, opts, prepared, fmt):
    mat, physical, uv, variants, _ = prepared
    bindings = {}
    with ExitStack() as stack:
        by_name = {v.name: v for v in variants}
        for v in variants:
            if v.name.endswith("_beta"):
                bindings[v.name] = bindings[v.name.removesuffix("_beta")]
                continue
            bindings[v.name] = []
            for chain in pyramids(v.model):
                tex = Texture(gpu, chain, fmt)
                stack.callback(tex.close)
                bindings[v.name].append(tex)
        quality_rows, models = quality(gpu, mat, physical, uv, variants, bindings, fmt)
        y = gpu.ctx.buffer(reserve=4 * max(w*h for w, h in opts["resolutions"]))
        stack.callback(y.release)
        timings, synthetic = [], {}
        jobs = list(plan(opts, mat.name, fmt))
        for i, job in enumerate(jobs, 1):
            category, w, h, scene, side, _ = job
            if side and side not in synthetic:
                synthetic[side] = _pressure(gpu, stack, side)
            progress(f"{mat.name}/{fmt} GPU [{i}/{len(jobs)}] {category} {w}x{h} {scene} {side or mat.width}")
            timings.extend(_timings(gpu, opts, mat, fmt, by_name, synthetic.get(side, bindings), y, job))
        gpu.ctx.finish()
        return dict(timings=timings, models=models, quality=quality_rows)
