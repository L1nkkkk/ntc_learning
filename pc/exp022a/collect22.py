"""Vulkan isolated probes, paired frame captures and independent cold timing runs."""
from importlib.metadata import version as package_version
from pathlib import Path
import platform
import shutil
import subprocess

import numpy as np
import torch

from plan22 import (ARCHIVE, CACHE, ENGINE, HERE, MATS, PARENT, PIN, WORK, Session, actual,
                    arch, atomic, digest, footprint, frame_arms, old, orders, planned, probes,
                    progress, protocol, read, require, save, scene_key, scene_source, schedule,
                    sh, sha, spirv_stats, summary, target, version)
from common21 import godot_install, inventory
from scenes21 import check_pair, compare, db, materials, trajectory, video


def references(s):
    """Formal sessions require the already prepared linear maps. Never train or reproject."""
    if not s.smoke:
        for m in MATS:
            for start in (0,6):
                path = s.path/'images/native'/m['name']/str(start)/'images.json'
                require(path.is_file(),f'Missing 021B maps {path}. Preserve the original cache.')
    table = {a:materials(s,'native',a) for a in ('B0','G2','reference','stock')}
    if not s.smoke:
        original = read(ARCHIVE/'b4/raw.json')['clips'][0]['arms']
        for name in ('B0','G2','reference'):
            prev = original[name]['info']
            for m in table[name]:
                key = m['name']
                require([x['sha256'] for x in m['images']]==prev['maps'][key], 'Different source maps '+key)
                if name!='reference':
                    require(m['model_id']==prev['ids'][key], 'Different 021B model '+key)
    return table


class Run(Session):
    """Reuse the 021B launch arguments. Keep all new files outside the old model folder."""
    def __init__(self, args, smoke):
        self.smoke = smoke
        self.p = protocol(smoke)
        self.width,self.height = self.p['size']
        self.frames = self.p['frames']
        if smoke:
            # Create only tiny synthetic fixtures if no matching 021B smoke cache exists.
            base = Session(args,True)
            old.execute(base,'b3')
            self.exe, self.project = base.exe, base.project
            self.path, self.dest, self.key = base.path, base.dest, base.key
            self.gpu, self.device, driver = 'fixture','cpu','fixture'
            parent = old.verified_prefix(self.dest,True,self.key)
        else:
            self.exe,self.project = godot_install(args)
            parent = old.verify_replay(ARCHIVE,quiet=True)
            require(parent==PARENT,'Unexpected 021B archive')
            manifest = read(ARCHIVE/'b4/manifest.json')
            self.key = manifest['session']
            self.dest,self.path = ARCHIVE,CACHE/'full'/self.key[:16]
            require(self.path.is_dir(),f'Need the original B3 models in {self.path}. No retraining.')
            require(torch.cuda.is_available() and package_version('cvvdp')=='0.5.7','Need CUDA and cvvdp 0.5.7')
            self.device,self.gpu = 'cuda',torch.cuda.get_device_name(0)
            require(self.gpu==manifest['run']['device'],'Use the 021B RTX 5060 Ti')
            driver = subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],
                                             text=True,timeout=30).strip()
            git = ['git','-C',str(self.project)]
            require(subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()==PIN and
                    not subprocess.check_output(git+['status','--porcelain','-uno']) and
                    (self.project/'.godot/imported').is_dir() and inventory(self.project)==manifest['run']['inputs'],
                    'Wrong or changed TPS project')
        self.anchors = read(self.dest/'b1/raw.json')['discovery']['anchors']
        progress('Checking native BC7 payloads, deployed weights and both sets of linear maps')
        self.ms = references(self)
        self.packed = {}
        self.meta = dict(experiment='EXP-022A',smoke=smoke,parent=parent,session=self.key,source=version(),
                         engine=ENGINE,tps=None if smoke else PIN,device=self.gpu,driver=driver,
                         os=platform.system(),python=platform.python_version(),torch=str(torch.__version__),
                         protocol=self.p,materials={},probe_sha=sha(probes(self.p['uv'])))
        self.baselines = {}
        validated = {x['model']['id']:x for x in read(self.dest/'b3/raw.json')['models']}
        if not smoke:
            bindings = read(ARCHIVE/'b4/raw.json')['clips'][0]['arms']['G2']['info']['materials']
        for i,m in enumerate(self.ms['G2']):
            name = m['name']
            ids = {a:self.ms[a][i]['model_id'] for a in ('B0','G2')}
            state = dict(ids=ids,grid=m['resolution'],uniform={},
                         maps={a:[x['sha256'] for x in self.ms[a][i]['images']] for a in ('reference','G2')})
            if not smoke:
                state['original'] = {k:bindings[name][k] for k in ('surfaces','stock')}
            self.meta['materials'][name] = state
            for a in ('B0','G2'):
                path = Path(self.ms[a][i]['weights']).with_name('values.f32')
                previous = validated[ids[a]]
                require(path.is_file() and sha(path.read_bytes())==previous['gpu_values']
                        and self.meta['probe_sha']==previous['probes'],'Missing or changed B3 probes '+str(path))
                self.baselines[name,a] = path
            for arm in (*sh.AF1,'V8','V9'):
                source = Path(self.ms[arch(arm)][i]['weights']).read_bytes()
                buf = sh.pack(source,arm)
                require(buf.nbytes==sh.size(arm) and np.isfinite(buf).all(),'Bad packed weights')
                self.packed[name,arm] = buf.tobytes()
                state['uniform'][arm] = sha(buf.tobytes())
        self.uid = digest(self.meta)
        self.out = WORK/('smoke' if smoke else 'full')/self.uid[:16]
        self.blank = self.out/'project'
        atomic(self.blank/'project.godot',b'config_version=5\n[application]\nconfig/name="EXP022A"\n')
        save(self.out/'run.json',self.meta)
        for key,blob in self.packed.items():
            atomic(self.weight(*key),blob)
        atomic(self.out/'points.f32',probes(self.p['uv']))
        progress(f'EXP-022A output {self.out}')

    def godot(self, script, out, settings, scene=False):
        result = super().godot(script,out,settings,scene)
        log = out/'godot.log'
        require('SPIR-V Parsing error' not in log.read_text('utf8',errors='replace'),
                'Invalid shader reported by Godot. See '+str(log))
        return result

    def weight(self, name, arm):
        return self.out/'weights'/name/(arm+'.f32')

    def cached(self, folder, build):
        receipt = folder/'done.json'
        key = digest([self.uid,folder.relative_to(self.out).as_posix()])
        if receipt.exists():
            rec = read(receipt)
            require(rec['id']==key and rec['sha']==digest(rec['row']), 'Damaged checkpoint '+str(receipt))
            return rec['row']
        result = build()
        save(receipt,dict(id=key,sha=digest(result),row=result))
        return result

    def micro(self, idx, folder):
        g2 = self.ms['G2'][idx]
        name = g2['name']
        jobs = {a:dict(arch=arch(a),packed=self.weight(name,a).as_posix(),shader=sh.compute(a)) for a in sh.RD}
        cfg = dict(chains={k:self.ms[k][idx]['chains'] for k in ('G2','B0')},arms=jobs,
                   points=(self.out/'points.f32').as_posix(),count=self.p['uv']*41,
                   warm=self.p['rd_warm'],orders=schedule(sh.RD,self.p['rd_rounds']))
        info = self.godot(HERE/'measure22.gd',folder,cfg)
        data = {}
        for arm,row in info['arms'].items():
            row['spirv'] = spirv_stats((folder/(arm+'.spv')).read_bytes())
            require((row['spirv']['half_ops']>0)==(arm=='V9'),'Unexpected SPIR-V precision '+arm)
            buf = (folder/(arm+'.f32')).read_bytes()
            row['values_sha'] = sha(buf)
            data[arm] = np.frombuffer(buf,'<f4').reshape(41,self.p['uv'],9)
        for arm,row in info['arms'].items():
            if arm in ('V0','V1'):
                row['against'] = 'B3-'+arch(arm)
                ref = np.fromfile(self.baselines[name,arch(arm)],'<f4').reshape(data[arm].shape)
            else:
                row['against'] = 'V4' if arm=='V9' else 'V1'
                ref = data[row['against']]
            row['errors'] = summary(data[arm],ref)
        info['material'] = name
        return info

    def settings(self, arm, af, tracks, timing):
        name = actual(arm)
        mode = arch(name) if name.startswith('V') else name
        ms = [dict(m) for m in self.ms.get(mode,self.ms['stock'])]
        if name.startswith('V'):
            for m in ms:
                m['packed'] = self.weight(m['name'],name).as_posix()
        n = self.p['timed'] if timing else self.frames
        paths = {k:trajectory(self.anchors,k,n,self.smoke) for k in tracks}
        return dict(arm=arm,mode=mode,shader=scene_source(arm,af),materials=ms,
                    uniform_bytes=sh.size(name) if name.startswith('V') else 0,
                    paths=paths,fixture=self.smoke,timing=timing,warm=self.p['warm_time' if timing else 'warm'])

    def capture(self, folder, arm, af, tracks, timing=False):
        cfg = self.settings(arm,af,tracks,timing)
        info = self.godot(HERE/'level22.gd',folder,cfg,True)
        for k,block in info['tracks'].items():
            views = block.pop('views')
            require(len(views)==len(set(views))==len(cfg['paths'][k]),'Bad frame sequence')
            block.update(view_hash=digest(views),path_hash=digest(cfg['paths'][k]))
        old.proof(info,self.smoke)
        return info

    def clip(self, folder, af, track, arms, metric):
        """Persist a reference until the last arm has passed, never mix partial replays."""
        key = scene_key(af,track)
        rows = {}
        def path(name):
            return folder/name/(track+'.rgb')

        def capture_arm(name):
            info = self.capture(folder/name,name,af,[track])
            row = dict(info=info)
            if name=='mask':
                row['coverage'] = [footprint(f) for f in video(self,path(name))]
                return row
            if name in ('stock','reference'):
                row['hashes'] = [sha(f.tobytes()) for f in video(self,path(name))]
                return row
            base = target(name)
            frames, score = compare(self,path(name),path(base),path('mask'),metric if name.startswith('V') else None)
            check_pair(name,frames,self.smoke)
            row.update(against=base,frames=frames,jod=score,hashes=[f['sha256'] for f in frames])
            if name.startswith('V') and name not in ('V0','V1'):
                delta,_ = compare(self,path(name),path('V1'),path('mask'),None)
                row['vs_v1'] = [{k:v for k,v in f.items() if k!='target_rgb_mean_u8'} for f in delta]
            return row

        for name in frame_arms(af,arms):
            progress(f'Quality {key} {name}')
            row = self.cached(folder/name,lambda: capture_arm(name))
            rows[name] = row
            if name not in ('mask','reference','stock','V1'):
                path(name).unlink(missing_ok=True)
            else:
                # A killed worker or manual cleanup must not pair a new frame with an old hash.
                expected = [r['sha'] for r in row['coverage']] if name=='mask' else row['hashes']
                if not path(name).exists():
                    progress(f'Recapture missing {key} {name} with hash check')
                    self.capture(folder/name,name,af,[track])
                require([sha(f.tobytes()) for f in video(self,path(name))]==expected,
                        'Incomplete or changed reference '+str(path(name)))
            if 'frames' in row:
                errors = row.get('vs_v1',row['frames'])
                mse = [f['target_mse'] for f in errors if f['target_mse'] is not None]
                require(mse,'No target pixels '+key)
                progress(f"{key} {name} against {'V1' if 'vs_v1' in row else row['against']} {db(np.mean(mse)):.3f} dB")
        return dict(af=af,track=track,arms=rows)

    def collect(self):
        from verify22 import check_micro, check_clip, check_view
        results = dict(probes=[],quality=[],timings=[])
        # This synthetic test also exercises an explicitly interpolated project default.
        results['camera'] = self.cached(self.out/'camera',lambda:old.camera_test(self,self.out/'camera'))
        for i,m in enumerate(self.ms['G2']):
            name = m['name']
            progress(f"RD {i+1}/{len(self.ms['G2'])} {name} native probes and GPU timestamps")
            folder = self.out/'rd'/name
            item = self.cached(folder,lambda:self.micro(i,folder))
            check_micro(self.meta,item,name)
            results['probes'].append(item)
            if not item['half_feature']:
                progress('V9 unsupported by local Vulkan RD, explicit capability record saved')
        metric = None
        for af,track,arms in planned(self.meta):
            key = scene_key(af,track)
            folder = self.out/'quality'/key
            if not self.smoke and not (folder/'done.json').exists() and metric is None:
                require(shutil.disk_usage(self.out).free>10*2**30,'Need 10 GiB available for captures')
                from motion020 import vdp_setup
                metric = vdp_setup(self.device)
                metric.gpu_mem = 4
            row = self.cached(folder,lambda:self.clip(folder,af,track,arms,metric))
            check_clip(self.meta,row,af,track,arms)
            results['quality'].append(row)
            for name in ('mask','reference','stock','V1'):
                (folder/name/(track+'.rgb')).unlink(missing_ok=True)
            progress('Quality verified '+key)
        del metric
        torch.cuda.empty_cache()
        queue = list(orders(self.meta))
        for j,(af,i,arm) in enumerate(queue):
            tracks = self.p['tracks'][str(af)]
            folder = self.out/'timing'/f'af{af}'/str(i)/arm
            progress(f'Timing {j+1}/{len(queue)} AF{af} round {i+1} {arm}')
            info = self.cached(folder,lambda:self.capture(folder,arm,af,tracks,True))
            check_view(self.meta,info,arm,af,tracks,True)
            results['timings'].append(dict(af=af,round=i,arm=arm,info=info))
        return results
