"""Offline verifier. Outcomes, including regressions, never select or disqualify an arm."""
import math
from uuid import uuid4

import plan23 as p
from plan23 import (ARCHIVE, ARCHS, FILES, MATS, REPLAY, SHADERS, WORK, base, digest,
                    label, native_models, progress, read, require, save, sha)
from plan018 import sizes
from scenes21 import trajectory
from verify22 import check_view, frames, is_hash


def check_models(meta, rows, prior):
    smoke = meta['smoke']
    cases = list(p.cases(smoke))
    require(len(cases)==len(rows), 'Missing model cases')
    uid = digest(meta)
    probe = sha(base.probes(meta['protocol']['uv']))
    calibrations = {}
    for (name, n, a, arm), row in zip(cases, rows):
        m, rd = row['model'], row['rd']
        source = prior['b3', name, n, a]
        stats = m['stats']
        require((m['name'],m['side'],m['grid'],m['arch'],m['stage'],m['arm'])==
                (name,n,n,a,arm,f'{a}_{n}') and m['session']==uid and is_hash(m['id']), 'Model identity')
        require(stats['parent']==source['stats']['parent']==meta['materials'][name]['heads'][a] and
                stats['previous']==source['id'] and stats['archived_blocks']==(m['levels']==source['levels'])
                and is_hash(stats['packed_sha']), 'Wrong refit source')
        for key in ('fp16','bc7','tail'):
            require(m[key]==source[key], 'Unequal byte budget '+key)
        def layout(items):
            return [{k:v for k,v in x.items() if k!='sha256'} for x in items]
        require(layout(m['levels'])==layout(source['levels']) and
                all(is_hash(x['sha256']) for x in m['levels']), 'Wrong BC7 layout')
        require(stats['steps']==meta['codec']['steps'] and stats['domain']=='train_cont' and
                stats['lr']==meta['codec']['lr_head'] and min(stats[k] for k in
                ('encoding_s','refitting_s','before','after','peak_torch_bytes'))>=0, 'Wrong fit budget')
        cal = [stats['offset'],stats['scale']]
        groups = 3 if a=='G2' else 1
        require(all(len(v)==groups and all(len(r)==8 for r in v) for v in cal)
                and min(min(r) for r in cal[1])>=.125, 'Bad transform')
        if arm.endswith('R'):
            require(calibrations.setdefault((name,n,a),cal)==cal, 'Calibration changed across arms')
        else:
            require(cal==[[[z]*8 for _ in range(groups)] for z in (0,1)], 'Changed uncalibrated head')
        dims = {k:v for k,v in sizes(a,n).items() if sum(k)<=5}
        require(len(stats['ranges'])==len(dims), 'Missing feature ranges')
        for r,(key,side) in zip(stats['ranges'],dims.items()):
            require(r['key']==list(key) and 0<=r['outside']<=r['count']==side*side*4 and r['peak']>=0,
                    'Bad range measurements')
            if arm[0] in ('N','F'):
                require(r['outside']==0, 'Bounded solve outside feasible box')
        require(set(stats['mse'])==set(p.STAGES) and
                all(len(q)==41 and 0<=min(q)<=max(q)<=1.00001 for q in stats['mse'].values()),
                'Missing per-stage errors')
        layout_rd = [[n>>i, n.bit_length()-i, sum(q['size'] for q in m['levels'] if q['chain']==str(i))]
                     for i in range(2 if a=='B0' else 1)]
        require(rd['layout']==layout_rd and rd['method']=='forward_plus' and rd['driver']=='vulkan'
                and (smoke or rd['gpu']==meta['device']) and rd['fp32_bytes']==base.sh.size(SHADERS[a])
                and rd['probes']==41*meta['protocol']['uv'] and row['probes']==probe and is_hash(row['gpu_values']),
                'Bad Vulkan layout, device or probes')
        require(len(row['quality'])==41, 'LOD count')
        for j, q in enumerate(row['quality']):
            require(q['lod']==j/8 and 0<=q['mae']<=.005 and 0<=q['p99']<=.025 and
                    0<=q['peak']<=1.0001 and 0<=q['mse_channel']<=1 and
                    all(0<=q[k]<=180 for k in ('normal_ang_mean','albedo_psnr','roughness_psnr',
                                               'ao_psnr','metalness_psnr','psnr_channel')), 'LOD or port error')
            require(abs(q['psnr_channel']+10*math.log10(max(1e-12,q['mse_channel'])))<1e-4, 'Bad PSNR')


def check_quality(meta, models, clips, anchors, previous):
    cfg = meta['protocol']
    n = cfg['frames']
    require([c['track'] for c in clips]==cfg['tracks'], 'Incomplete replay tracks')
    keys = {label(a,b):(a,b) for a in ARCHS for b in REPLAY}
    for clip in clips:
        k, runs = clip['track'], clip['arms']
        require(set(runs)=={'mask','reference',*keys}, 'Missing replay variants')
        cam = runs['mask']['info']['tracks']
        path = trajectory(anchors,k,n,meta['smoke'])
        require(cam[k]['path_hash']==digest(path), 'Unexpected path '+k)
        cov = runs['mask']['coverage']
        require(len(cov)==n and all(is_hash(c['sha']) and 0<c['target']<=math.prod(cfg['size'])
                                    for c in cov), 'Missing target pixels')
        if not meta['smoke']:
            archived = previous[k]
            require(cov==archived['mask']['coverage'] and cam==archived['mask']['info']['tracks'],
                    'Different visible surfaces or camera from 022A '+k)
            for key in ('reference','B0_old','G2_old'):
                original = SHADERS[key[:2]] if key!='reference' else key
                require(runs[key]['hashes']==archived[original]['hashes'], 'Different original replay '+k+'/'+key)
        for key,row in runs.items():
            variant = key
            mats = meta['materials']
            if key in keys:
                arch, arm = keys[key]
                variant = SHADERS[arch]
                mats = {}
                for name, mat in meta['materials'].items():
                    packed = (mat['original_fp'][arch] if arm=='old' else
                              models[name,arch,arm]['stats']['packed_sha'])
                    mats[name] = dict(mat, uniform={variant:packed})
            check_view(dict(meta, materials=mats), row['info'], variant, 1, [k], False)
            require(row['info']['tracks']==cam, 'Unpaired camera')
            if key=='mask':
                continue
            require(len(row['hashes'])==n and all(is_hash(v) for v in row['hashes']), 'Bad frame hashes')
            if key=='reference':
                continue
            require(row['against']=='reference' and (row['jod'] is None if meta['smoke'] else
                    math.isfinite(row['jod'])), 'Wrong metric')
            frames(row, runs['reference'], row['frames'], n)
            require(all(x['target_mse'] is not None for x in row['frames']), 'Missing frame score')


def verify(dest, smoke=False, cache=None):
    require(dest.is_dir() and {f.name for f in dest.iterdir()}=={'manifest.json',*(x+'.json' for x in FILES)},
            'Expected exactly three archive files in '+str(dest))
    manifest = read(dest/'manifest.json')
    meta = manifest['run']
    data = {key:read(dest/(key+'.json')) for key in FILES}
    require(manifest['id']==digest(meta) and manifest['raw']=={k:digest(v) for k,v in data.items()},
            'Changed data or session')
    require(meta['smoke'] is smoke and meta['experiment']=='EXP-023A' and meta['source']==p.version()
            and meta['protocol']==p.protocol(smoke) and meta['engine']==base.ENGINE, 'Source or protocol mismatch')
    origin = cache if smoke else ARCHIVE
    src = read(origin/'b3/manifest.json')
    require(meta['session']==src['session'] and meta['parent']==p.anchor(origin,smoke) and
            meta['codec']==src['run']['protocol']['codec'] and meta['codec']['steps']==meta['protocol']['refit_steps'],
            'Source archive mismatch')
    prior = p.sources(origin)
    prev = {}
    if not smoke:
        require(all(meta[k]==src['run'][k] for k in ('device','driver','packages')), 'Different device or codec')
        snapshots = read(base.DEST/'manifest.json')['run']['materials']
        prev = {c['track']:c['arms'] for c in read(base.DEST/'quality.json') if c['af']==1}
    expected = MATS[:1] if smoke else MATS
    require(set(meta['materials'])=={m['name'] for m in expected}, 'Missing materials')
    for m in expected:
        key = m['name']
        r = meta['materials'][key]
        n = 128 if smoke else m['side']
        require(r['grid']==n and all(r['native'][a]==prior['b3',key,n,a]['id'] and
                r['heads'][a]==prior['b2',key,64 if smoke else 256,a]['id'] for a in ARCHS), 'Changed parents')
        if not smoke:
            s = snapshots[key]
            require(r['original']==s['original'] and r['maps']==s['maps'] and
                    all(r['original_fp'][a]==s['uniform'][SHADERS[a]] for a in ARCHS), 'Wrong source binding')
    check_models(meta, data['models'], prior)
    check_quality(meta, native_models(data['models']), data['quality'],
                  read(origin/'b1/raw.json')['discovery']['anchors'], prev)
    token = digest(manifest)
    progress(f"VERIFIED EXP-023A {'smoke' if smoke else 'formal'} {token} "
             f"models={len(data['models'])} LOD={len(data['models'])*41} clips={len(data['quality'])}")
    return token


def publish(s, data, dest):
    require(not dest.exists(), 'Existing archive, verify first')
    tmp = s.out/'publish'/uuid4().hex
    for k in FILES:
        save(tmp/(k+'.json'), data[k])
    save(tmp/'manifest.json', dict(run=s.meta, id=s.uid, raw={k:digest(data[k]) for k in FILES}))
    verify(tmp, s.smoke, s.dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp.rename(dest)
