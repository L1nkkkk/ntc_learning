"""Validate visible material coverage before training. Compare only aligned captures."""
from pathlib import Path
import numpy as np
from PIL import Image

from plan25 import (ARM, BINS, CAPTURES, HERE, MODES, SHOTS, SLOTS, TARGETS, assets25,
                    digest,file_hash,progress,read,require,save,sha,shader)
from encode25 import bindings

# Unshaded linear bytes 1/8 .. 7/8 after the viewport's sRGB transfer.
CODES = np.array([99,137,165,188,207,225,240])
LUT = np.full(256,-1,dtype='i4')
for i,c in enumerate(CODES):
    LUT[c-2:c+3] = i


def decode_mask(frame):
    bg = (frame==0).all(-1)
    r,g,b = (LUT[x] for x in frame.transpose(2,0,1))
    require((bg|((r>=0)&(r<len(TARGETS))&(g>=0)&(b==3))).all(),'Invalid material/LOD mask')
    return np.where(bg,0,1+r*len(BINS)+g)


def array(s,mode,track):
    return np.memmap(s.path/'captures'/mode/(track+'.rgb'),dtype='u1',mode='r',
                     shape=(len(s.p['views'][track]),s.height,s.width,3))


def capture(s,bank,models,label):
    folder = s.path/'captures'/label
    mode = 'reference' if label=='repeat' else label
    specs = bindings(s,bank,mode,models)
    views = s.p['views']
    request = dict(mode=mode,gltf=(assets25.ASSETS/'Sponza.gltf').as_posix(),materials=specs,
                   shader=shader(mode),timing=False,warm=s.p['warm'],
                   paths={k:[[a,b,[0,1,0]] for a,b,_ in v] for k,v in views.items()},
                   fov={k:v[0][2] for k,v in views.items()})
    key = digest([s.key,label,request])
    done = folder/'checked.json'
    progress(f'Godot {label}, {sum(map(len,views.values()))} frames')
    if done.exists():
        known = read(done)
        require(known['key']==key, 'Unrelated capture cache')
        info = read(folder/'result.json')
    else:
        info = s.godot(HERE/'sponza.gd',folder,request,scene=True)
    require(info['size']==[s.width,s.height] and info['scale']==1 and not info['taa']
            and not any(info['camera_lock'].values()) and info['surfaces']==103,'Viewport drift')
    out = dict(gpu=info['gpu'],method=info['method'],driver=info['driver'],materials=info['materials'],
               tracks={}, shader=sha(request['shader'].encode()),mode=mode,
               ids={v['name']:v['model_id'] for v in specs if 'model_id' in v})
    for name,frames in views.items():
        track = info['tracks'][name]
        raw = folder/(name+'.rgb')
        require(track['effective_count']==len(frames)==len(track['views'])
                and raw.stat().st_size==len(frames)*s.width*s.height*3, 'Frame count '+name)
        imgs = array(s,label,name)
        hashes = [sha(x.tobytes()) for x in imgs]
        require(len(set(hashes))==len(hashes) and len(set(track['views']))==len(hashes),
                'Duplicate view or frame '+name)
        out['tracks'][name] = dict(poses=digest(track['views']),rgb=hashes)
    receipt = dict(key=key,content=digest(out))
    if done.exists():
        require(known==receipt,'Changed local capture '+label)
    else:
        save(done,receipt)
    return out


def counts(ids,weight=None):
    n = len(TARGETS)*len(BINS)+1
    return np.bincount(ids.ravel(),None if weight is None else weight.ravel(),minlength=n).astype('i8')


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


def errors(a,b,ids,previous=None,prev_mask=None):
    delta = a.astype('i4')-b
    squared = (delta**2).sum(-1)
    row = dict(sse=counts(ids,squared).tolist())
    if previous is not None:
        # Temporal residual at the same screen pixel, only for the same visible material.
        keep = (ids>0) & ((ids-1)//len(BINS)==(prev_mask-1)//len(BINS))
        row.update(temporal_pixels=int(keep.sum()),
                   temporal_sse=int(((delta-previous)[keep]**2).sum()))
    return row,delta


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


def write_png(file,arr):
    file.parent.mkdir(exist_ok=True,parents=True)
    Image.fromarray(arr).save(file,compress_level=2)
    with Image.open(file) as im:
        require(im.mode=='RGB' and np.array_equal(np.asarray(im),arr),'PNG round-trip failure')
    return file_hash(file)


def pictures(s,folder,caps):
    records = {}
    for shot in SHOTS:
        for arm in ('mask',*MODES):
            f = 'screenshots/'+shot+'/'+arm+'.png'
            pixels = array(s,arm,shot)[0]
            require(sha(pixels.tobytes())==caps[arm]['tracks'][shot]['rgb'][0], 'Mismatched PNG')
            records[f] = write_png(folder/f,pixels)
    return records
