"""Project each pair of grids, encode, refit once, then evaluate on reserved Vulkan probes."""
from copy import copy
import time

import numpy as np
import torch

from plan23 import SHADERS, base, atomic, cases, digest, progress, proj, read, require, save, sha
from models21 import (endpoints, evaluate, load_tps, model_path, ref, restore, samples,
                      sizes, train, unpack)
from ntc_lab.models.fntc import feature_to_uint8_np, uint8_to_feature_np


def folder(s, name, side, arch, arm):
    return s.out/'fits'/arm/name/str(side)/f'{arch}_{side}'


def checked_head(s, name, arch):
    side = 64 if s.smoke else 256
    path = model_path(s, 'b2', name, side, arch+'_256')
    require((path/'model.json').is_file(), f'Need original 021B B2 cache {path}')
    _, h, m = restore(path, s.device)
    require(m == s.source['b2', name, side, arch], 'Wrong archived B2 parent '+str(path))
    return h, m['id']


@torch.no_grad()
def scores(arch, grids, h, mat, uv, truth):
    """Holdout diagnostics only. Optimization takes neither these scores nor these UVs."""
    raw = endpoints(arch, grids, h, uv)
    i = torch.arange(41, device=uv.device)
    mixed = torch.lerp(raw[i//8], raw[(i//8+1).clamp_max(5)], (i % 8)[:, None, None]/8)
    pred = ref.apply_decoder_postprocess(mixed, mat)
    return (pred-truth).square().mean((1, 2)).tolist()


@torch.no_grad()
def intermediate(arch, grids, mapping, h, mat, uv, truth):
    data = {}
    for stage in ('float', 'clipped', 'u8'):
        fields = {}
        for k, x in grids.items():
            mid, scale = proj.transform(arch, k, mapping)
            if stage == 'u8':
                y = np.empty(x.shape, np.float32)
                for i in range(0, len(x), 128):
                    band = ((x[i:i+128]-mid)/scale).numpy()
                    y[i:i+128] = uint8_to_feature_np(feature_to_uint8_np(band))
                value = torch.from_numpy(y).to(uv.device)
            else:
                value = (x.to(uv.device)-mid.to(uv.device))/scale.to(uv.device)
                if stage == 'clipped':
                    value.clamp_(-proj.LIMIT, proj.LIMIT)
            fields[k] = value
        data[stage] = scores(arch, fields, h, mat, uv, truth)
        del fields, value
    return data


def encode_one(s, case, context, h, parent, original, calibrated):
    name, n, arch, arm = case
    root = folder(s, *case)
    mat, levels, uv, truth, fit, _ = context
    dims = sizes(arch, n)
    b3 = s.source['b3', name, n, arch]
    if s.device == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    mapping = calibrated if arm.endswith('R') else (torch.zeros_like(calibrated[0]), torch.ones_like(calibrated[1]))
    frozen = proj.fold(h, *mapping).deployed()
    fields = original
    if arm[0] in ('N', 'F'):
        fields = proj.solve(arch, h, levels, original, mapping, arm[0]=='F',
                            s.p['steps'], s.p['band'])
    payload, bounds = proj.encode_grids(arch, n, fields, mapping)
    encoding = time.monotonic()-start
    diagnostic = intermediate(arch, fields, mapping, frozen, mat, uv, truth)
    del fields
    grids = unpack(payload, dims, s.device)
    diagnostic['bc7'] = scores(arch, grids, frozen, mat, uv, truth)
    before = time.monotonic()
    _, deployed, stats = train('fit_pick', arch, mat, frozen, payload, dims, fit, s.codec)
    elapsed = time.monotonic()-before
    diagnostic['refit'] = scores(arch, grids, deployed, mat, uv, truth)
    del grids
    fp = deployed.packed().numpy().tobytes()
    blob = b''.join(payload[k] for k in dims)
    atomic(root/'weights.fp16', fp)
    for i in range(1 if arch=='G2' else 2):
        atomic(root/f'chain{i}.bc7', b''.join(payload[k] for k in dims if k[0]==i))
    detail = [ref.level_record(str(i), j, side, 'bc7', payload[i, j]) for (i, j), side in dims.items()]
    peak = torch.cuda.max_memory_allocated() if s.device=='cuda' else 0
    stats.update(parent=parent, previous=b3['id'], archived_blocks=detail==b3['levels'],
                 packed_sha=sha(base.sh.pack(fp, SHADERS[arch]).tobytes()),
                 offset=mapping[0].tolist(), scale=mapping[1].tolist(), ranges=bounds,
                 encoding_s=encoding, refitting_s=elapsed, peak_torch_bytes=peak, mse=diagnostic)
    tail = 24*sum((n>>i)**2 for i in range(6, n.bit_length()))
    model = dict(session=s.uid, stage=arm, arm=f'{arch}_{n}', name=name, side=n, grid=n,
                 arch=arch, stats=stats, levels=detail, bc7=len(blob), fp16=len(fp),
                 id=sha(blob+fp), tail=tail)
    save(root/'model.json', model)
    save(root/'model_receipt.json', digest(model))


def fit_all(s):
    plan = list(cases(s.smoke))
    rows = []
    context = original = identity = last = None
    child = copy(s)
    child.path, child.key = s.out/'fits', s.uid
    for idx, case in enumerate(plan, 1):
        name, side, arch, arm = case
        root = folder(s, *case)
        done = root/'evaluation_receipt.json'
        progress(f'Projection {idx}/{len(plan)} {name}/{side}/{arch}/{arm}')
        if done.exists():
            row = read(root/'validated.json')
            require(digest(row)==read(done) and row['model']==restore(root,'cpu')[2] and
                    row['gpu_values']==sha((root/'values.f32').read_bytes()), 'Damaged checkpoint '+str(root))
        else:
            if last != (name,side):
                context = original = None
                mat, levels = load_tps(s, name, side)
                context = (mat, levels, *samples(mat, levels, s.codec, s.device))
                last = (name,side)
            if identity != (name,side,arch):
                original = None
                h, parent = checked_head(s, name, arch)
                original = proj.local(arch, h, levels)
                calibrated = proj.calibration(arch, original)
                identity = (name,side,arch)
            if not (root/'model_receipt.json').is_file():
                encode_one(s, case, context, h, parent, original, calibrated)
            m = restore(root, 'cpu')[2]
            require(m['session']==s.uid and digest(m)==read(root/'model_receipt.json'),
                    'Damaged fit '+str(root))
            # An interrupted probe without a receipt must be measured again.
            (root/'validated.json').unlink(missing_ok=True)
            torch.cuda.empty_cache()
            row = evaluate(child, arm, name, side, f'{arch}_{side}', context)
            require(row['model']==m, 'Probe identity')
            save(done, digest(row))
        rows.append(row)
    return rows
