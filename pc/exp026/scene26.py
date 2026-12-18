"""Exposure-locked glTF replays, separate untimed RGB and GPU timing processes."""
import random
from pathlib import Path
import numpy as np

from plan26 import (BINS, FOLDS, HERE, MODES, SCENE, SHOTS, SLOTS, TARGETS, TIMED,
                    atomic, digest, file_hash, key, old, progress, read, require, save, sha)
from scene25 import array, counts, decode_mask, errors, write_png
import fit26
import shader26


def deployed_arm(arm):
    # The codec arms share the *float* trajectory, never the compressed export.
    return 'g2_full' if arm in FOLDS else arm


def model_input(s,models,seed,name,arm):
    k = key(seed,name,deployed_arm(arm))
    path = fit26.folder(s,k)
    model = models[k]
    files = fit26.m.model_files(path,model['arch'],model['grid'])
    fp = (path/'weights.fp16').read_bytes()
    blob = b''.join(Path(r['file']).read_bytes() for r in files['chains'])
    require(sha(blob+fp)==model['id'],'Model changed before binding '+k)
    buf = shader26.pack(arm,fp).tobytes()
    target = s.path/'uniforms'/str(seed)/name/(arm+'.f32')
    atomic(target,buf)
    return dict(model_id=model['id'],chains=files['chains'],packed=target.as_posix(),packed_sha=sha(buf))


def bindings(s,bank,models,mode):
    items = []
    for name,idx in TARGETS.items():
        item = dict(name=name,index=idx,resolution=s.p['side'],normal_scale=1,metallic=1,roughness=1)
        neural = mode not in ('mask','reference','bc7')
        if mode!='mask':
            item['images'] = bank[name]['tail' if neural else mode]
            for img in item['images']:
                require(file_hash(Path(img['file']))==img['sha256'],'Image mismatch '+name)
        if neural:
            item.update(model_input(s,models,0,name,mode))
            require(sum(i['size'] for i in item['images'])==models[key(0,name,deployed_arm(mode))]['tail'],
                    'Mismatched tail')
        items.append(item)
    return items


def timed_views(p):
    n = p['viewport']['frames']
    return {k:[p['views'][k][i%len(p['views'][k])] for i in range(n)] for k in ('walk','holdout')}


def orders(p):
    rng = random.Random(26017)
    seq = rng.sample(TIMED,len(TIMED))
    for i in range(p['viewport']['rounds']):
        for label in seq[i:]+seq[:i]:
            yield i,label


def capture(s,bank,models,label,cycle=None):
    timed = cycle is not None
    folder = s.path/'viewport'/str(cycle)/label if timed else s.path/'captures'/label
    mode = 'reference' if label=='repeat' else label
    specs = bindings(s,bank,models,mode)
    views = timed_views(s.p) if timed else s.p['views']
    warm = s.p['viewport']['warm'] if timed else s.p['warm']
    request = dict(mode=mode,arm=mode,gltf=(old.assets25.ASSETS/'Sponza.gltf').as_posix(),materials=specs,
                   shader=shader26.spatial(mode),timing=timed,warm=warm,
                   uniform_bytes=shader26.vec_count(mode)*16 if 'packed' in specs[0] else 0,
                   paths={k:[[a,b,[0,1,0]] for a,b,_ in v] for k,v in views.items()},
                   fov={k:v[0][2] for k,v in views.items()})
    identity = digest([s.key,label,cycle,request])
    done = folder/'checked.json'
    progress(f'Godot {label}, '+(f'viewport round {cycle+1}' if timed else 'aligned RGB'))
    if done.exists():
        known = read(done)
        require(known['key']==identity,'Unrelated replay')
        info = read(folder/'result.json')
    else:
        info = s.godot(HERE/'level26.gd',folder,request,scene=True)
    require(info['size']==[s.width,s.height] and info['scale']==1 and not info['taa']
            and not any(info['camera_lock'].values()) and info['surfaces']==103 and info['vsync']==0
            and info['fps_limit']==0 and info['shader_sha']==sha(request['shader'].encode())
            and info['arm']==mode,'Viewport or shader drift')
    out = dict(gpu=info['gpu'],method=info['method'],driver=info['driver'],materials=info['materials'],
               tracks={},shader=info['shader_sha'],mode=mode,cycle=cycle,
               ids={v['name']:v['model_id'] for v in specs if 'model_id' in v})
    for name,frames in views.items():
        track = info['tracks'][name]
        require(track['effective_count']==len(frames)==len(track['views']),'Frame count '+name)
        row = out['tracks'][name] = dict(poses=digest(track['views']))
        if timed:
            require(len(track['times'])==len(frames) and any(t[1]>0 for t in track['times']),
                    'Missing GPU viewport timestamps')
            row['times'] = track['times']
        else:
            raw = folder/(name+'.rgb')
            require(raw.stat().st_size==len(frames)*s.width*s.height*3,'RGB bytes '+name)
            hashes = [sha(x.tobytes()) for x in array(s,label,name)]
            require(len(set(hashes))==len(hashes) and len(set(track['views']))==len(hashes),
                    'Duplicate view or frame '+name)
            row['rgb'] = hashes
    receipt = dict(key=identity,content=digest(out))
    if done.exists():
        require(known==receipt,'Changed local capture '+label)
    else:
        save(done,receipt)
    return out


def coverage(s):
    rows = {}
    for shot in SLOTS:
        rows[shot] = []
        for frame in array(s,'mask',shot):
            ids = decode_mask(frame)
            bins = counts(ids)
            if shot in ('floor','weave','crest'):
                offset = 1+list(TARGETS).index(shot)*len(BINS)
                target = bins[offset:offset+len(BINS)]
                require(target.sum()>.02*ids.size, 'Missing '+shot+' in its own view')
                if shot=='floor':
                    require((ids[-5:,s.width//2] > 0).all() and
                            (ids[-5:,s.width//2] <= len(BINS)).all(), 'Wrong floor material')
                    if not s.smoke:
                        require(min(target[:5])>0,'Floor does not span LOD 0–5')
            require(bins[1:].sum()>0,'Empty target ROI '+shot)
            rows[shot].append(bins.tolist())
    return rows


def align(caps):
    ref = caps['reference']
    for arm,c in caps.items():
        for k in SLOTS:
            require(c['tracks'][k]['poses']==ref['tracks'][k]['poses'], 'Pose mismatch '+arm+'/'+k)
    require(ref==caps['repeat'], 'Independent reference renders differ. Inspect local RGB files.')


def preflight(s,bank):
    caps = {'mask':capture(s,bank,{},'mask')}
    occupancy = coverage(s)
    for mode in ('reference','repeat','bc7'):
        caps[mode] = capture(s,bank,{},mode)
    align(caps)
    for shot in SHOTS:
        require(array(s,'reference',shot)[0].std()>4 and
                caps['reference']['tracks'][shot]['rgb']!=caps['bc7']['tracks'][shot]['rgb'],
                'Blank reference or inactive direct BC7 '+shot)
    progress('Reference repeat passed for all frames, mask and direct BC7 verified')
    return caps,occupancy


def measure(s,caps):
    align(caps)
    result = {}
    for shot in SLOTS:
        progress('Measuring visible pixels / LOD '+shot)
        frames = {a:array(s,a,shot) for a in ('mask',*MODES)}
        result[shot] = []
        previous,prev_mask = {},None
        for j in range(len(s.p['views'][shot])):
            ids = decode_mask(frames['mask'][j])
            row = {}
            for arm in MODES[1:]:
                row[arm],previous[arm] = errors(frames[arm][j],frames['reference'][j],
                                               ids,previous.get(arm),prev_mask)
            result[shot].append(row)
            prev_mask = ids
    return result


def pictures(s,folder,caps):
    records = {}
    for shot in SHOTS:
        for arm in ('mask',*MODES):
            f = 'screenshots/'+shot+'/'+arm+'.png'
            pixels = array(s,arm,shot)[0]
            require(sha(pixels.tobytes())==caps[arm]['tracks'][shot]['rgb'][0], 'Mismatched PNG')
            records[f] = write_png(folder/f,pixels)
    return records
