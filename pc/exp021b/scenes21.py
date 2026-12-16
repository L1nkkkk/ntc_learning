"""Reproducible cameras, full viewport captures and independent cold-start replays."""
import math
from secrets import randbelow
import shutil
import numpy as np
from PIL import Image
import torch

from common21 import (ARMS, MATS, TRACKS, progress, read, require, save, serialized, sha)
from models21 import load_tps, model_files, model_path, reference_files, restore
from shader21 import spatial

TARGET = dict(pan='column',pull='tile_anti_slip_metal',ground='set_asphalt',glint='tile_anti_slip_metal')


def trajectory(anchors,track,count,fixture=False):
    hit = anchors['set_asphalt' if fixture else TARGET[track]]
    center,n,u = (np.array(hit[k],dtype=float) for k in ('center','n','u'))
    size = np.clip(math.sqrt(hit['area']),.3,5)
    up = np.cross(n,u)
    out = []
    for t in np.linspace(0,1,count):
        dest = center.copy()
        if track=='pull':
            offset = 1.55*n+(.25+6.75*t)*u
        elif track=='ground':
            dest += (.2*t-.1)*size*up
            offset = size*(.045*n+.35*u)
        elif track=='glint':
            offset = size*(.23*n+(.6*t-.3)*u)
        else:
            dest += (.25*t-.125)*size*u
            offset = size*.18*n
        vertical = n if track in ('pull','ground') else up
        out.append([(dest+offset).tolist(),dest.tolist(),vertical.tolist()])
    return out


def materials(s,tier,arm):
    rows = []
    for m in (MATS[:1] if s.smoke else MATS):
        name = m['name']
        side = ((128 if s.smoke else m['side']) if tier=='native' else (64 if s.smoke else 256))
        rec = dict(m,resolution=side)
        if arm=='reference' or arm[:2] in ('G2','B0'):
            start = 0 if arm=='reference' else 6
            folder = s.path/'images'/tier/name/str(start)
            if not (folder/'images.json').is_file():
                progress(f'Preparing {tier}/{name} linear maps from level {start}')
                mat,levels = load_tps(s,name,side)
                reference_files(folder,mat,levels,start)
                del mat,levels
            rec['images'] = read(folder/'images.json')
            for img in rec['images']:
                p = folder/(img['name']+'.half')
                require(p.stat().st_size==img['size'] and sha(p.read_bytes())==img['sha256'],'Damaged linear maps')
                img['file'] = p.as_posix()
            if start:
                native = tier=='native'
                tag = arm+'_'+str(side) if native else arm
                folder = model_path(s,'b3' if native else 'b2',name,side,tag)
                _,_,model = restore(folder,'cpu')
                require(model['session']==s.key and model==read(folder/'validated.json')['model'],'Unchecked model')
                rec.update(model_files(folder,arm[:2],model['grid']),model_id=model['id'])
                require(sum(q['size'] for q in rec['images'])==model['tail'],'Tail accounting')
        rows.append(rec)
    return rows


def capture(s,out,tier,arm,af,paths,timing=False):
    mode = 'stock' if arm=='repeat' else arm[:2] if arm[:2] in ('B0','G2') else arm
    shader = '' if mode=='stock' else spatial('mask' if mode=='discover' else mode,af)
    ms = materials(s,tier,arm)
    args = dict(mode=mode,shader=shader,materials=ms,fixture=s.smoke,paths=paths,timing=timing,
                warm=3 if s.smoke else (120 if timing else 60))
    data = s.godot('level.gd',out,args,True)
    require(data['size']==[s.width,s.height] and not data['taa'] and
            data['scale']==1 and data['scaler']==0 and data['vsync']==0 and data['fps_limit']==0,
            'Presentation or scaler changed')
    require(set(paths)==set(data['tracks']),'Missing tracks')
    for k,track in data['tracks'].items():
        views = track.pop('views')
        require(len(views)==len(paths[k]) and len(set(views))==len(views),'Missing/repeated pose')
        track['view_hash'] = sha(serialized(views))
        track['path_hash'] = sha(serialized(paths[k]))
    data['ids'] = {m['name']:m['model_id'] for m in ms if 'model_id' in m}
    data['maps'] = {m['name']:[img['sha256'] for img in m['images']] for m in ms if 'images' in m}
    return data


def discover(s):
    out = s.path/'discovery'
    result = capture(s,out,'native','discover',1,{})
    require(set(result['materials'])==set(result['anchors']),'Missing camera anchors')
    return result


def plan(smoke):
    if smoke:
        yield 'native','ground',4,['stock','repeat','imported','reference','B0','G2']
        return
    for tier in ('native','256'):
        for track,af in [*((t,1) for t in TRACKS),('ground',4)]:
            arms = ['reference',*ARMS]
            if tier=='native':
                arms = (['stock','repeat','imported'] if af==1 else [])+['reference','B0','G2']
            yield tier,track,af,arms


def video(s,path):
    shape = (s.frames,s.height,s.width,3)
    require(path.stat().st_size==math.prod(shape),'Truncated video '+str(path))
    return np.memmap(path,dtype=np.uint8,mode='c',shape=shape)


def lookup():
    code = np.arange(256)/255
    return np.where(code<.04045,code/12.92,((code+.055)/1.055)**2.4)


def masks(s,path):
    # Unshaded sRGB8 identity / logical LOD / above-5 marker.
    lut = lookup()
    frames = []
    for frame in video(s,path):
        ids = np.rint(8*lut[frame[...,0]]).astype('u1')
        require(int(ids.max())<=len(MATS),'Unexpected surface mask')
        target = ids>0
        hist = np.bincount(ids.flatten(),minlength=7)
        lod = np.minimum(16,(16*lut[frame[...,1][target]]).astype('u1'))
        frames.append(dict(material_pixels=hist.tolist(),lod_bins=np.bincount(lod,minlength=17).tolist(),
                           above5=int((frame[...,2][target]>127).sum()),digest=sha(frame.tobytes())))
    require(sum(sum(x['material_pixels'][1:]) for x in frames)>0,'No visible targets')
    return frames


def db(mse):
    return -10*math.log10(max(1e-12,mse))


def compare(s,file,ref_path,mask_path,metric):
    pred,gt,mask = [video(s,p) for p in (file,ref_path,mask_path)]
    stats = []
    for j,(test,ref,m) in enumerate(zip(pred,gt,mask)):
        err = np.square((test.astype('f4')-ref)/255).mean(-1)
        target = m[...,0]>40
        mse = float(err.mean(dtype='f8'))
        local = float(err[target].mean(dtype='f8')) if target.any() else None
        stats.append(dict(mse=mse,psnr=db(mse),target_mse=local,target_psnr=None if local is None else db(local),
                          target_rgb_mean_u8=float(test[target].mean()) if local is not None else None,
                          sha256=sha(test.tobytes()),reference=sha(ref.tobytes())))
        if j in (0,len(pred)//2,len(pred)-1):
            Image.fromarray(test).save(file.parent/f'frame{j:03d}.png')
    score = None
    if metric is not None and file!=ref_path:
        from motion020 import predict
        score = predict(metric,torch.from_numpy(pred),torch.from_numpy(gt),30)
        require(math.isfinite(score),'Invalid ColorVideoVDP result')
        torch.cuda.empty_cache()
    return stats,score


def check_pair(arm,frames,smoke):
    if smoke or arm not in ('repeat','imported'):
        return
    valid = [x['target_mse'] for x in frames if x['target_mse'] is not None]
    limit = 45 if arm=='repeat' else 35
    require(valid and db(np.mean(valid))>=limit,
            f'{arm} target repeat/port mismatch (<{limit} dB), inspect local images')


def quality(s,root,anchors,tier,track,af,arms,metric):
    key = f'{tier}-{track}-af{af}'
    folder = root/key
    done = folder/'complete.json'
    if done.exists():
        return read(done)
    path = {track:trajectory(anchors,track,s.frames,s.smoke)}
    progress(f'B4 {key} visible surfaces')
    mask_info = capture(s,folder/'mask',tier,'mask',af,path)
    mask_file = folder/'mask'/(track+'.rgb')
    coverage = masks(s,mask_file)
    idx = 1 if s.smoke else [m['name'] for m in MATS].index(TARGET[track])+1
    require(sum(f['material_pixels'][idx] for f in coverage)>0,'Requested material invisible '+track)
    if track=='pull' and tier=='native':
        require(any(sum(f['lod_bins'][2:])>0 for f in coverage) and any(f['lod_bins'][0]>0 for f in coverage),
                'Pull did not traverse the target LOD range')
    result = dict(key=key,poses=path[track],mask=mask_info,coverage=coverage,arms={})
    # Reproduce reference on a resumed clip. Never combine mismatching frames.
    for arm in arms:
        progress(f'B4 {key} {arm}')
        sub = folder/arm
        raw = sub/(track+'.rgb')
        base = 'stock' if arm in ('stock','repeat','imported') else 'reference'
        target = folder/base/(track+'.rgb')
        cache = sub/'quality.json'
        if arm!=base and cache.exists():
            row = read(cache)
        else:
            info = capture(s,sub,tier,arm,af,path)
            require(info['tracks']==mask_info['tracks'],'Projection mismatch '+key)
            scores,jod = compare(s,raw,target,mask_file,metric)
            check_pair(arm,scores,s.smoke)
            repeats = sum(x['sha256']==y['sha256'] for x,y in zip(scores,scores[1:]))
            require(s.smoke or repeats<len(scores)-1,'Frozen clip '+key+' '+arm)
            row = dict(info=info,against=base,frames=scores,jod=jod,duplicate_neighbors=repeats)
            save(cache,row)
        result['arms'][arm] = row
        require([q['reference'] for q in row['frames']]==
                [q['sha256'] for q in result['arms'][base]['frames']],'Changed reference, inspect cache')
        if arm!=base:
            raw.unlink(missing_ok=True)
    if not s.smoke:
        # Keep the two labeled originals and a pair of anonymous copies outside Git.
        pair = ['B0','G2'] if tier=='native' else ['B0_256','G2_256']
        blind = root/'blind'/key
        blind.mkdir(parents=True,exist_ok=True)
        if randbelow(2):
            pair.reverse()
        mapping = dict(zip('AB',pair))
        for label,arm in mapping.items():
            for image in (folder/arm).glob('frame*.png'):
                shutil.copyfile(image,blind/(label+'-'+image.name))
        save(folder/'blind_key.json',mapping)
    save(done,result)
    for arm in ['stock','reference','mask']:
        (folder/arm/(track+'.rgb')).unlink(missing_ok=True)
    return result


def order(i):
    # Three-way Latin rotation, with reverse order for each adjacent pair.
    base = ['stock','B0','G2']
    shift = (i//2)%3
    seq = base[shift:]+base[:shift]
    return seq[::-1] if i%2 else seq


def run_scene(s,anchors):
    root = s.path/'b4'
    if not s.smoke:
        require(shutil.disk_usage(s.path).free>=10*2**30,'Need 10 GiB free for local reference and scratch')
    torch.cuda.empty_cache()
    metric = None
    if not s.smoke:
        from motion020 import vdp_setup
        metric = vdp_setup(s.device)
        metric.gpu_mem = 4
    clips = [quality(s,root,anchors,*trial,metric) for trial in plan(s.smoke)]
    del metric
    torch.cuda.empty_cache()
    tracks = ['ground'] if s.smoke else TRACKS
    paths = {k:trajectory(anchors,k,s.timed,s.smoke) for k in tracks}
    timings = []
    for i in range(s.rounds):
        for arm in order(i):
            progress(f'B4 native AF1 time round {i+1}/{s.rounds} {arm}')
            out = root/'timing'/str(i)/arm
            done = out/'timed.json'
            if not done.is_file():
                info = capture(s,out,'native',arm,1,paths,True)
                save(done,dict(arm=arm,round=i,info=info))
            timings.append(read(done))
    return dict(clips=clips,timings=timings,timed_poses=paths)
