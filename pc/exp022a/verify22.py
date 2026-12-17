"""Read-only checks, including session, parent, pairing, precision and capture coverage."""
import math
from uuid import uuid4

from plan22 import (ARCHIVE, ENGINE, EXACT, FILES, MATS, PARENT, PIN, actual, digest, frame_arms,
                    layout, old, orders, planned, probes, progress, protocol, read, require, save,
                    scene_source, schedule, sh, sha, target, version)
from scenes21 import db, trajectory


def is_hash(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def device(meta, info):
    require(info['driver']=='vulkan' and info['method']=='forward_plus' and
            (meta['smoke'] or info['gpu']==meta['device']), 'Wrong device or rendering method')


def check_micro(meta, row, name):
    p = meta['protocol']
    device(meta,row)
    require(row['material']==name and isinstance(row['half_feature'],bool),'Missing Vulkan device feature')
    seq = [a for a in sh.RD if a!='V9' or row['half_feature']]
    require(set(row['arms'])==set(seq),'Missing microbenchmark')
    for arm,e in row['arms'].items():
        require(e['uniform_bytes']==sh.size(arm) and is_hash(e['values_sha']) and
                e['packed_sha']==meta['materials'][name]['uniform'][arm] and
                e['shader_sha']==sha(sh.compute(arm).encode()),'Wrong probe shader or weights '+arm)
        sp = e['spirv']
        require(is_hash(sp['sha']) and sp['half_ops']>=0 and
                (sp['half_ops']>0)==(arm=='V9'),'Wrong arithmetic precision')
        base = {'V0':'B3-B0','V1':'B3-G2','V9':'V4'}.get(arm,'V1')
        require(e['against']==base and len(e['errors'])==41,'Probe reference')
        for j,q in enumerate(e['errors']):
            require(q['lod']==j/8 and 0<=q['mae']<=q['peak']<=1.0001 and
                    0<=q['p99']<=q['peak'],'Probe statistics')
            if arm!='V9':
                require(q['mae']<=p['limits']['identical_mae'] and q['p99']<=p['limits']['identical_p99'], f'{name}/{arm} differs at LOD {j/8}')
    expected = [(i,pat,a) for i,order in enumerate(schedule(sh.RD,p['rd_rounds']))
                for pat in range(1,6) for a in order if a in seq]
    require([(i,k,a) for i,k,a,ns in row['timings']]==expected and
            all(type(t[3]) is int and t[3]>0 for t in row['timings']), 'Missing/misordered GPU timestamps')


def check_view(meta, info, arm, af, tracks, timed):
    device(meta,info)
    p = meta['protocol']
    old.proof(info,meta['smoke'])
    require(info['arm']==arm and info['shader_sha']==sha(scene_source(arm,af).encode()),'Shader mismatch')
    require(info['size']==p['size'] and not info['taa'] and info['scale']==1 and info['scaler']==0
            and info['vsync']==0 and info['fps_limit']==0,'Wrong presentation settings')
    require(set(info['tracks'])==set(tracks) and set(info['materials'])==set(meta['materials']),'Wrong tracks or maps')
    n = p['timed'] if timed else p['frames']
    for track,block in info['tracks'].items():
        require(block['effective_count']==n and len(block['times'])==(n if timed else 0)
                and is_hash(block['view_hash']) and is_hash(block['path_hash']), 'Bad track '+track)
        if timed:
            require(all(len(t)==3 and min(t)>=0 and t[0]>0 and all(map(math.isfinite,t))
                        for t in block['times']) and any(t[1]>0 for t in block['times']), 'Missing viewport timestamps')
    require(info['texture_bytes']>=0 and info['video_bytes']>=0,'Memory counter')
    if not meta['smoke']:
        require(info['fill_light']==[.35,.86,-.28,.9] and info['non_target_surfaces']==2735 and
                sum(m['surfaces'] for m in info['materials'].values())==260,'Changed static scene')
    for key,rec in info['materials'].items():
        require(rec['surfaces']>0,'No visible surface')
        a = actual(arm)
        item = meta['materials'][key]
        if not meta['smoke']:
            require(item['original']=={k:rec[k] for k in ('surfaces','stock')},'Different material '+key)
        if a=='reference':
            n = item['grid']
            require(rec['bound']=={b:[n,n,n.bit_length(),96] for b in ('tex_c','tex_n','tex_m')},
                    'Wrong full-resolution reference '+key)
        if a.startswith('V'):
            require(rec['uniform_bytes']==sh.size(a) and rec['packed_sha']==item['uniform'][a] and
                    rec['bound']==layout(a,item['grid']),'Bad weight, BC7 or tail binding '+arm+' '+key)


def frames(row, base, scores, n):
    require(len(scores)==n,'Truncated frames')
    local = []
    for j,f in enumerate(scores):
        require(f['sha256']==row['hashes'][j] and f['reference']==base['hashes'][j],'Unpaired image')
        require(0<=f['mse']<=1 and abs(db(f['mse'])-f['psnr'])<1e-7,'Missing or wrong full PSNR')
        if f['target_mse'] is not None:
            require(0<=f['target_mse']<=1 and abs(db(f['target_mse'])-f['target_psnr'])<1e-7,
                    'Missing or wrong target PSNR')
            local.append(f['target_mse'])
    require(local,'Empty target')
    return db(sum(local)/len(local))


def check_clip(meta, clip, af, track, arms):
    p = meta['protocol']
    n = p['frames']
    runs = clip['arms']
    require(clip['af']==af and clip['track']==track and set(runs)==set(frame_arms(af,arms)), 'Wrong clip plan')
    cov = runs['mask']['coverage']
    require(len(cov)==n and sum(x['target'] for x in cov)>0,'Missing target pixels')
    for x in cov:
        require(is_hash(x['sha']) and min(x['fractional01'],x['zero'])>=0 and
                x['zero']+x['fractional01']<=x['target']<=math.prod(p['size']) and
                0<=x['mixed']<=x['tiles']<=math.prod(p['size'])//64, 'Invalid LOD counts')
    for name,row in runs.items():
        check_view(meta,row['info'],name,af,[track],False)
        require(row['info']['tracks']==runs['mask']['info']['tracks'],'Camera misalignment')
        if name=='mask':
            continue
        require(len(row['hashes'])==n and all(map(is_hash,row['hashes'])),'Frame hashes')
        if name in ('reference','stock'):
            continue
        require(row['against']==target(name),'Wrong reference')
        score = frames(row,runs[target(name)],row['frames'],n)
        if name.startswith('V') and not meta['smoke']:
            require(math.isfinite(row['jod']),'Missing ColorVideoVDP')
        if name.startswith('V') and name not in ('V0','V1'):
            relative = frames(row,runs['V1'],row['vs_v1'],n)
            if name in EXACT:
                require(relative>=p['limits']['exact'],f'{track} {name} vs V1 {relative:.4f} dB, inspect the retained local frames')
        if not meta['smoke'] and name in ('repeat','imported','repeat_g2'):
            require(score >= p['limits']['port' if name=='imported' else 'repeat'],f'{track} {name} alignment failed')


def check_meta(meta, smoke):
    p = protocol(smoke)
    require(meta['experiment']=='EXP-022A' and meta['source']==version() and meta['smoke'] is smoke and
            meta['engine']==ENGINE and meta['protocol']==p and meta['probe_sha']==sha(probes(p['uv'])),
            'Different run, code or protocol')
    names = MATS[:1] if smoke else MATS
    require(set(meta['materials'])=={m['name'] for m in names},'Wrong material list')
    for m in names:
        item = meta['materials'][m['name']]
        h = item['uniform']
        require(item['grid']==(128 if smoke else m['side']) and set(h)==set((*sh.AF1,'V8','V9')) and
                all(is_hash(a) for a in h.values()) and h['V1']==h['V2']==h['V8'] and
                h['V3']==h['V4']==h['V9'],'Bad packing manifest')
    if smoke:
        return
    require(old.verify_replay(ARCHIVE,quiet=True)==meta['parent']==PARENT,'Wrong B4 receipt')
    prev = read(ARCHIVE/'b4/manifest.json')
    require(meta['session']==prev['session'] and meta['device']==prev['run']['device'] and
            meta['driver'] and meta['tps']==PIN,'Unexpected experiment inputs')
    shots = read(ARCHIVE/'b4/raw.json')['clips'][0]['arms']
    for name,state in meta['materials'].items():
        original = shots['G2']['info']['materials'][name]
        require(state['original']=={k:original[k] for k in ('surfaces','stock')} and
                state['ids']=={a:shots[a]['info']['ids'][name] for a in ('B0','G2')} and
                state['maps']=={a:shots[a]['info']['maps'][name] for a in ('reference','G2')},
                'Wrong source model '+name)


def check_all(meta,data,smoke):
    check_meta(meta,smoke)
    p = meta['protocol']
    trials = data['camera']
    require(len(trials)==2 and trials[0]==trials[1] and
            all(is_hash(trials[0][k]) for k in ('views','pixels')),'Camera fixture')
    ms = MATS[:1] if smoke else MATS
    require(len(data['probes'])==len(ms) and len({x['half_feature'] for x in data['probes']})==1,
            'Incomplete RD probes or changing FP16 support')
    for m,rec in zip(ms,data['probes']):
        check_micro(meta,rec,m['name'])
    require(len(data['quality'])==len(list(planned(meta))),'Incomplete quality set')
    require(len(data['timings'])==len(list(orders(meta))),'Incomplete timing set')
    views = {}
    if not smoke:
        anchors = read(ARCHIVE/'b1/raw.json')['discovery']['anchors']
    def pair(info, count):
        for k,t in info['tracks'].items():
            token = (t['path_hash'], t['view_hash'])
            require(views.setdefault((k,count),token)==token,'Unpaired camera '+k)
            if not smoke:
                require(token[0]==digest(trajectory(anchors,k,count)), 'Trajectory changed '+k)
    for (af,k,arms),clip in zip(planned(meta),data['quality']):
        check_clip(meta,clip,af,k,arms)
        pair(clip['arms']['mask']['info'],p['frames'])
    for (af,i,arm),row in zip(orders(meta),data['timings']):
        require((row['af'],row['round'],row['arm'])==(af,i,arm),'Timing schedule')
        check_view(meta,row['info'],arm,af,p['tracks'][str(af)],True)
        pair(row['info'],p['timed'])


def verify(folder, smoke=False, quiet=False):
    paths = {'manifest.json', *(k+'.json' for k in FILES)}
    require(folder.is_dir() and {x.name for x in folder.iterdir()}==paths,'Expected four data files in '+str(folder))
    manifest = read(folder/'manifest.json')
    meta = manifest['run']
    data = {k:read(folder/(k+'.json')) for k in FILES}
    require(manifest['raw']=={k:digest(data[k]) for k in FILES} and manifest['id']==digest(meta),
            'Broken EXP-022A receipt')
    data['camera'] = manifest['camera']
    check_all(meta,data,smoke)
    if not quiet:
        progress(f"VERIFIED EXP-022A {'smoke' if smoke else 'formal'} {digest(manifest)} "
                 f"RD={len(data['probes'])} FP16={data['probes'][0]['half_feature']} "
                 f"clips={len(data['quality'])} timing_runs={len(data['timings'])}")
    return digest(manifest)


def publish(s, data, dest):
    require(not dest.exists() and s.uid==digest(s.meta) and s.meta['source']==version(),
            'Refusing to overwrite existing data or mix code revisions')
    stage = s.out/'publish'/uuid4().hex
    for key in FILES:
        save(stage/(key+'.json'),data[key])
    save(stage/'manifest.json',dict(run=s.meta,id=s.uid,camera=data['camera'],
                                    raw={k:digest(data[k]) for k in FILES}))
    verify(stage,s.smoke,quiet=True)
    require(not dest.exists(),'Output already exists')
    stage.rename(dest)
    verify(dest,s.smoke)
