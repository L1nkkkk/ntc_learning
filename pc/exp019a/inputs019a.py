"""Read EXP-016 joint checkpoints without training or changing their cache."""
from __future__ import annotations

import csv
from pathlib import Path

import torch

import run_exp015 as ref
import records016 as old
from collect016 import float_levels, samples
from models016 import Head, Trainable
from plan019a import SOURCES, Case, variants
from ntc_lab.exp011b_inputs import progress

check = ref.require
WORK = ref.ROOT/'pc/runs/exp019a'
HERE = Path(__file__).resolve().parent
DEST = HERE/'data'


class Archive:
    def __init__(self, folder=old.DEST, smoke=False):
        old.verify(folder, smoke)
        self.run = ref.json_read(folder/'run.json')
        self.session = old.key_id({k:self.run[k] for k in
            ('experiment','smoke','protocol','source_sha256','versions','cuda_gpu')})
        self.materials = self.run['materials']
        self.models, self.scores = {}, {}
        for table in ('models','quality'):
            with (folder/(table+'.csv')).open(encoding='utf8', newline='') as f:
                for row in csv.DictReader(f):
                    if row['stage'] != 'joint':
                        continue
                    key = (row['material'],row['arch'],row['head'])
                    if table == 'models':
                        self.models[key] = row
                    else:
                        self.scores[(*key,float(row['lod']))] = float(row['psnr'])

    def locate(self, path=None):
        root = path or old.WORK / 'full' / self.session[:16]
        # Accept either a parent or a copied session under a different directory name.
        root = root/self.session[:16] if (root/self.session[:16]).is_dir() else root
        files = [root/mat/arch/head/'joint'/file for mat in self.materials
                 for arch,head in SOURCES.values() for file in ('adapt.pt','refit.pt')]
        absent = [p for p in files if not p.is_file()]
        if absent:
            raise FileNotFoundError(f'{len(absent)}/{len(files)} EXP-016 files missing. First: {absent[0]}. '
                                    f'Use --cache016 with pc/runs/exp016/full/{self.session[:16]}. '
                                    'No retraining or checkpoint substitution.')
        return root


def restore(archive, folder, material, label):
    arch, name = SOURCES[label]
    meta = archive.materials[material]
    channels = meta['channels']
    row = archive.models[material,arch,name]
    backbone = meta['backbones'][arch]
    spec = dict(session=archive.session,material=material,arch=arch,tensor=meta['tensor_sha256'],
                head=name,base_id=backbone['float_id'],bc7=backbone['frozen_payload'],fit=meta['fit_sha256'],
                stage='joint',initial_head=row['initial_head'])
    root = folder/material/arch/name/'joint'
    base = ref.make_model(arch,archive.run['protocol']['size'],channels)
    module = Trainable(base,arch,Head(name,channels),False)

    def load(file, expected):
        state = torch.load(root/file,map_location='cpu',weights_only=True)
        check(state['complete'] is True and state['spec']==expected, f'Wrong EXP-016 checkpoint: {root/file}')
        module.load_state_dict(state['weights'],strict=True)

    load('adapt.pt',spec)
    adapted = module.copy_into(base)
    check(old.grid_id(float_levels(adapted,arch))==row['pre_grid'], f'Float grid mismatch: {root}')
    load('refit.pt',dict(spec,payload=row['payload_hash'],before=ref.tensor_hash(module.head.packed())))
    check(ref.tensor_hash(module.head.packed())==row['decoder_hash'], f'Decoder mismatch: {root}')
    return adapted, module.head.deployed(), ref.grid_hash(module.copy_into(base),arch)


@torch.no_grad()
def prepare(gpu, stack, mat, opts, archive=None, cache=None):
    # Also used for an offline dry run with the archived EXP-016 synthetic checkpoints.
    synthetic = archive is None
    prior = None if synthetic else archive.materials[mat.name]
    uv_opts = old.protocol(True) if synthetic else archive.run['protocol']
    meta, _, _, uv, truth = samples(mat,uv_opts,prior)
    check(mat.width==mat.height==opts['side'] and len(uv)==opts['probes'], 'Bad input dimensions')
    if prior:
        check(meta['test_sha256']==prior['test_sha256'] and meta['fit_sha256']==prior['fit_sha256'],
              'EXP-016 UV fingerprints changed. Use the original CUDA device and software.')
    bases = {}
    info = dict(channels=mat.num_channels, test_sha256=meta['test_sha256'],
                tensor_sha256=meta['tensor_sha256'],sources={})
    rng = torch.Generator().manual_seed(19)
    for label,(arch,name) in SOURCES.items():
        if synthetic:
            model = ref.make_model(arch,mat.width,mat.num_channels)
            h = Head(name,mat.num_channels)
            for p in h.parameters():
                p.uniform_(-.1,.1,generator=rng)
            h.b.add_(.43)
            h.b[...,5] += .45
            h = h.deployed()
        else:
            model,h,refit_id = restore(archive,cache,mat.name,label)
        # Re-encode the adapted FLOAT grids, never the decompressed refit grids.
        decoded,tex,blocks = ref.upload_features(model,arch,'bc7',gpu,stack)
        fingerprint = dict(payload_hash=old.grid_id(blocks),decoder_hash=ref.tensor_hash(h.packed()),
                           feature_bytes=sum(x['size'] for x in blocks),params_bytes=2*h.packed().numel())
        if prior:
            row = archive.models[mat.name,arch,name]
            check(all(str(x)==row[k] for k,x in fingerprint.items()), f'BC7 / decoder changed: {mat.name}/{label}')
            check(blocks==prior['payloads'][row['payload_hash']] and ref.grid_hash(decoded,arch)==refit_id,
                  f'BC7 readback differs from EXP-016 refit grids: {mat.name}/{label}')
        info['sources'][label] = fingerprint
        bases[label] = Case(label,h,decoded.to(uv.device).eval().requires_grad_(False),tex)
    progress(f'{mat.name}: four {"synthetic" if synthetic else "EXP-016 joint"} BC7 sources checked')
    return variants(bases),uv,truth,info
