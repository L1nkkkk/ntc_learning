"""EXP-023A. Matched encoding and AF1 captures on the locked camera. No timing run."""
from copy import copy
from importlib.metadata import version as package
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch

import plan23 as plan
from plan23 import (ARCHIVE, ARCHS, MATS, REPLAY, SHADERS, WORK, anchor, atomic, base, digest,
                    label, native_models, old, progress, read, require, save, sha)
from common21 import Session, godot_install, inventory
from collect22 import Run as Previous, references
from fit23 import checked_head, fit_all, folder
from models21 import model_files, restore
from scenes21 import video, compare, trajectory


class Run(Previous):

    def __init__(self, args, smoke):
        self.smoke = smoke
        self.p = plan.protocol(smoke)
        self.width, self.height = self.p['size']
        self.frames = self.p['frames']
        if smoke:
            fixture = Session(args, True)
            old.execute(fixture, 'b3')
            self.exe, self.project = fixture.exe, fixture.project
            self.dest, self.path = fixture.dest, fixture.path
            self.device, self.gpu, driver = 'cpu', 'fixture', 'fixture'
        else:
            self.exe, self.project = godot_install(args)
            self.dest = ARCHIVE
            self.path = base.CACHE/'full'/read(self.dest/'b3/manifest.json')['session'][:16]
            require(torch.cuda.is_available() and package('cvvdp')=='0.5.7', 'Need CUDA and cvvdp 0.5.7')
            self.device, self.gpu = 'cuda', torch.cuda.get_device_name(0)
            driver = subprocess.check_output(['nvidia-smi','--query-gpu=driver_version',
                                              '--format=csv,noheader'], text=True, timeout=30).strip()
        receipt = anchor(self.dest, smoke)
        manifest = read(self.dest/'b3/manifest.json')
        self.key = manifest['session']
        cfg = manifest['run']
        self.codec = cfg['protocol']['codec']
        if not smoke:
            git = ['git', '-C', str(self.project)]
            require(self.gpu==cfg['device'] and driver==cfg['driver'], 'Use the original B3 GPU and driver')
            require(subprocess.check_output(git+['rev-parse','HEAD'], text=True).strip()==base.PIN and
                    not subprocess.check_output(git+['status','--porcelain','-uno']) and
                    (self.project/'.godot/imported').is_dir() and inventory(self.project)==cfg['inputs'],
                    'Expected the original unmodified 021A TPS checkout')
        self.source = plan.sources(self.dest)
        self.anchors = read(self.dest/'b1/raw.json')['discovery']['anchors']
        self.ms = references(self)
        self.meta = dict(experiment='EXP-023A', smoke=smoke, parent=receipt, session=self.key,
                         source=plan.version(), protocol=self.p, codec=self.codec,
                         engine=base.ENGINE, device=self.gpu, driver=driver, torch=str(torch.__version__),
                         python=platform.python_version(), os=platform.system(),
                         packages={k:package(k) for k in cfg['packages']}, materials={})
        if not smoke:
            require(self.meta['packages']==cfg['packages'], 'Different codec dependencies')
            snapshots = read(base.DEST/'manifest.json')['run']['materials']
        for i, mat in enumerate(self.ms['G2']):
            name = mat['name']
            info = dict(grid=mat['resolution'], heads={a:checked_head(self, name, a)[1] for a in ARCHS},
                        original_fp={a:sha(base.sh.pack(Path(self.ms[a][i]['weights']).read_bytes(),
                                                      SHADERS[a]).tobytes()) for a in ARCHS},
                        native={a:self.ms[a][i]['model_id'] for a in ARCHS},
                        maps={a:[t['sha256'] for t in self.ms[a][i]['images']] for a in ('reference','G2')})
            if not smoke:
                info['original'] = snapshots[name]['original']
            self.meta['materials'][name] = info
        self.uid = digest(self.meta)
        self.out = WORK/('smoke' if smoke else 'full')/self.uid[:16]
        self.blank = self.out/'project'
        atomic(self.blank/'project.godot', b'config_version=5\n[application]\nconfig/name="EXP023A"\n')
        save(self.out/'run.json', self.meta)
        progress(f'EXP-023A {self.gpu} {self.out}')

    def prepare_draws(self, rows):
        models = native_models(rows)
        self.draws = {}
        for arch in ARCHS:
            for arm in REPLAY:
                key = label(arch, arm)
                self.draws[key] = []
                for prev in self.ms[arch]:
                    rec = copy(prev)
                    name, n = rec['name'], rec['resolution']
                    if arm!='old':
                        root = folder(self, name, n, arch, arm)
                        m = restore(root, 'cpu')[2]
                        require(m==models[name, arch, arm], 'Wrong native checkpoint')
                        rec.update(model_files(root, arch, n), model_id=m['id'])
                    packed = base.sh.pack(Path(rec['weights']).read_bytes(), SHADERS[arch])
                    require(np.isfinite(packed).all(), 'Invalid packed weights')
                    file = self.out/'weights'/key/(name+'.f32')
                    atomic(file, packed.tobytes())
                    rec['packed'] = file.as_posix()
                    self.draws[key].append(rec)

    def settings(self, key, af, tracks, timing):
        require(af==1 and not timing, 'Only quality AF1 is scheduled')
        mode = key[:2] if key in self.draws else key
        shader = SHADERS.get(mode, mode)
        ms = self.draws[key] if key in self.draws else self.ms.get(key, self.ms['stock'])
        return dict(arm=shader, mode=mode, materials=ms, shader=base.scene_source(shader, af),
                    uniform_bytes=base.sh.size(shader) if key in self.draws else 0,
                    paths={k:trajectory(self.anchors,k,self.frames,self.smoke) for k in tracks},
                    fixture=self.smoke, timing=False, warm=self.p['warm'])

    def clip(self, track, metric):
        root = self.out/'quality'/track
        rows = {}
        def path(key):
            return root/key/(track+'.rgb')

        def collect_one(key):
            info = self.capture(root/key, key, 1, [track])
            row = dict(info=info)
            if key=='mask':
                row['coverage'] = [base.footprint(f) for f in video(self, path(key))]
            elif key=='reference':
                row['hashes'] = [sha(f.tobytes()) for f in video(self, path(key))]
            else:
                require(info['tracks']==rows['mask']['info']['tracks'], 'Unpaired views '+key)
                stats, score = compare(self, path(key), path('reference'), path('mask'), metric)
                row.update(frames=stats, jod=score, hashes=[x['sha256'] for x in stats], against='reference')
            return row

        for key in ['mask','reference',*self.draws]:
            progress(f'AF1 {track}/{key}')
            row = self.cached(root/key, lambda:collect_one(key))
            rows[key] = row
            if key in ('mask','reference'):
                expected = row['hashes'] if key=='reference' else [x['sha'] for x in row['coverage']]
                if not path(key).is_file() or path(key).stat().st_size!=self.width*self.height*self.frames*3:
                    self.capture(root/key, key, 1, [track])
                require([sha(f.tobytes()) for f in video(self, path(key))]==expected,
                        'Changed capture on resume '+key)
            else:
                require([x['reference'] for x in row['frames']]==rows['reference']['hashes'],
                        'Changed reference '+key)
                path(key).unlink(missing_ok=True)
        result = dict(track=track, arms=rows)
        for key in ('mask','reference'):
            path(key).unlink(missing_ok=True)
        return result

    def collect(self):
        rows = fit_all(self)
        torch.cuda.empty_cache()
        self.prepare_draws(rows)
        metric = None
        if not self.smoke:
            from motion020 import vdp_setup
            metric = vdp_setup(self.device)
            metric.gpu_mem = 4
        clips = [self.cached(self.out/'quality'/track, lambda:self.clip(track, metric))
                 for track in self.p['tracks']]
        return dict(models=rows, quality=clips)
