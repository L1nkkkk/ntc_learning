"""Verify LF2-004R and export the numbers used in the article. Needs NumPy and Pillow."""
import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE/'data'
OUT = HERE/'analysis'
MATS = ('floor', 'weave', 'column', 'crest')
SHOTS = ('crest', 'floor', 'weave', 'atrium', 'fabric')
ROUTES = ('walk', 'holdout')
FULL, JOINT, SMALL, XR = ARMS = ('b0_full', 'b0_full_joint', 'b0_matched', 'shift_xr2')
LABELS = ('full-s6000-alc', 'full-joint-alc', 'match-joint-alc', 'joint-alc')
NAMES = ('reference', 'mask', *ARMS)
SIZE = 1440 * 810


def require(cond, what):
    if not cond:
        raise ValueError(what)


def checked(path, expected):
    data = path.read_bytes()
    if path.suffix == '.json':
        data = data.replace(b'\r\n', b'\n')
    require(sha256(data).hexdigest() == expected, f'Check archive or LFS for {path}')
    return data


def dump(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/name).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows({k:round(v, 9) if isinstance(v, float) else v for k,v in r.items()} for r in rows)


def db(sse, n):
    return 10 * math.log10(255**2 * 3 * n / sse) if sse and n else None


def decode_mask(a):
    # Frozen EXP-025/026 unlit ID shader, after the viewport transfer.
    lut = np.full(256, -1, dtype='i4')
    for i,v in enumerate((99,137,165,188,207,225,240)):
        lut[v-2:v+3] = i
    bg = (a == 0).all(-1)
    r,g,b = (lut[t] for t in a.transpose(2,0,1))
    require((bg | ((r>=0) & (r<4) & (g>=0) & (b==3))).all(), 'Invalid mask')
    return np.where(bg, 0, 1 + r*7 + g)


def verify(pictures):
    m = json.loads(checked(SRC/'manifest.json',
        'c654c563bd7cb02f9d597f79fe1894e15d62c4ee84d1c45081bc3cbc0ec8490d'))
    r = json.loads(checked(SRC/'raw.json', m['raw']))
    caps = r['captures']
    require(caps['reference'] == caps['repeat'], 'Independent references differ')
    require(len(m['pictures']) == 30 and m['viewport'] == [1440,810], 'Wrong capture')
    require(r['bucket_order'] == ['background']+[k+'/'+b for k in MATS for b in m['lod_bins']], 'Mask order')
    old = {}
    for exp,item in m['history'].items():
        root = HERE.parent/exp.lower().replace('-', '_')/'data'
        prev = json.loads(checked(root/'manifest.json', item['manifest']))
        require(prev['raw'] == item['raw'] and prev['session'] == item['session'], exp)
        old[exp] = json.loads(checked(root/'raw.json', item['raw']))['native']
    for arm,label in zip(ARMS, LABELS):
        for mat in MATS:
            obj = m['models'][arm][mat]
            expected = old['LF2-003' if arm == XR else 'LF2-004'][mat][label]['model']
            require(obj['label'] == label and obj['id'] == caps[arm]['ids'][mat] == expected,
                    f'Unexpected binding {arm}/{mat}')
            require(obj['packed_sha'] == caps[arm]['materials'][mat]['packed_sha'], 'Uniform binding')
            require(obj['tail_hash'] == m['models'][FULL][mat]['tail_hash'], 'Tail mismatch')
    for shot in SHOTS + ROUTES:
        n = 1 if shot in SHOTS else 60
        frames = r['errors'][shot]
        require(len(frames)==len(r['coverage'][shot])==n, shot)
        for cap in caps.values():
            t = cap['tracks'][shot]
            require(t['poses'] == caps['reference']['tracks'][shot]['poses'] and len(t['rgb'])==n, shot)
        for i,row in enumerate(frames):
            pixels = r['coverage'][shot][i]
            require(len(pixels)==29 and sum(pixels)==SIZE, 'Bad mask counts')
            for arm in ARMS:
                src = row[arm]
                sums = src['sse']
                require(len(sums)==29 and sum(sums)==src['full']['sse'], 'Bad full-frame SSE')
                roi = src['target']
                require(sum(sums[1:])==roi['sse'] and SIZE-pixels[0]==roi['pixels'], 'Bad target')
                require(abs(db(roi['sse'],roi['pixels'])-roi['psnr_db'])<1e-7, 'Target PSNR')
                for j,mat in enumerate(MATS):
                    sl = slice(1+j*7,8+j*7)
                    v = src['materials'][mat]
                    require(sum(sums[sl])==v['sse'] and sum(pixels[sl])==v['pixels'], mat)
        if n == 1:
            for tag in NAMES:
                rel = f'screenshots/{shot}/{tag}.png'
                blob = checked(pictures/shot/(tag+'.png'),m['pictures'][rel])
                with Image.open(io.BytesIO(blob)) as f:
                    require(f.mode=='RGB' and f.size==(1440,810), rel)
                    rgb = np.asarray(f)
                require(sha256(rgb.tobytes()).hexdigest()==caps[tag]['tracks'][shot]['rgb'][0],rel)
                if tag == 'reference':
                    ref = rgb.astype('i4')
                elif tag == 'mask':
                    ids = decode_mask(rgb).ravel()
                    require(np.bincount(ids,minlength=29).tolist()==r['coverage'][shot][0], rel)
                else:
                    squared = ((rgb-ref)**2).sum(axis=2).ravel()
                    sse = np.bincount(ids, weights=squared,minlength=29).astype('i8')
                    require(sse.tolist()==frames[0][tag]['sse'],rel)
    return m,r


def analyze(m,r):
    scores, cells, profile, frame_rows = [], [], [], []
    for shot in SHOTS + ROUTES + ('stills_pooled',):
        names = SHOTS if shot=='stills_pooled' else [shot]
        frames = [v for name in names for v in r['errors'][name]]
        counts = np.sum([v[1:] for name in names for v in r['coverage'][name]],axis=0).reshape(4,7)
        sums = {a:np.sum([v[a]['sse'][1:] for v in frames],axis=0).reshape(4,7) for a in ARMS}
        for frame,row in enumerate(frames):
            if shot != 'stills_pooled':
                frame_rows.append(dict(track=shot,frame=frame,pixels=row[FULL]['target']['pixels'],
                                       **{a:row[a]['target']['psnr_db'] for a in ARMS}))
        n = int(counts.sum())
        for a in ARMS:
            pix = sum(v[a].get('temporal_pixels',0) for v in frames)
            tss = sum(v[a].get('temporal_sse',0) for v in frames)
            scores.append(dict(track=shot,model=a,frames=len(frames),target_pixels=n,
                               target_pct=n*100/(SIZE*len(frames)),sse=int(sums[a].sum()),
                               psnr_db=db(int(sums[a].sum()),n),
                               temporal_db=db(tss,pix),temporal_pixels=pix,temporal_sse=tss))
        delta = sums[XR] - sums[FULL]
        net = int(delta.sum())
        for i,mat in enumerate(MATS):
            for j,lod in enumerate(m['lod_bins']):
                p = int(counts[i,j])
                cells.append(dict(track=shot,material=mat,lod=lod,pixels=p,
                                  target_pct=100*p/n,**{a:int(v[i,j]) for a,v in sums.items()},
                                  extra_sse=int(delta[i,j]),net_pct=100*int(delta[i,j])/net))
        mid = (slice(None),slice(1,3))
        profile.append(dict(track=shot,pixels=n,extra_sse=net,
                            mid_pixel_pct=100*int(counts[mid].sum())/n,
                            mid_net_pct=100*int(delta[mid].sum())/net,
                            floor_pixel_pct=100*int(counts[0].sum())/n,
                            floor_net_pct=100*int(delta[0].sum())/net,
                            floor_1_2_net_pct=100*int(delta[0,1])/net))
    mixes = []
    with (HERE.parent/'lf2_004/article/mixes.csv').open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            use = row['xr2_materials'].split('+')
            result = dict(xr2_materials=row['xr2_materials'],bytes=int(row['bytes']),
                          saved_pct=float(row['saved_pct']),delta_q35=float(row['delta_q35']))
            for track in ROUTES:
                # Post-hoc estimate, holding visibility, lighting and cross-material effects fixed.
                rows = [v for v in cells if v['track']==track]
                sse = sum(v[XR if v['material'] in use else FULL] for v in rows)
                result[track+'_delta_db'] = 10*math.log10(sum(v[FULL] for v in rows)/sse)
            mixes.append(result)
    dump('replays.csv',scores)
    dump('frames.csv',frame_rows)
    dump('buckets.csv',cells)
    dump('contributions.csv',profile)
    dump('estimates.csv',mixes)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--pictures',type=Path,default=SRC/'screenshots')
    meta,raw = verify(cli.parse_args().pictures)
    analyze(meta,raw)
    print('Verified 16 bindings, 30 PNGs, 125 reference pairs and all static material/LOD errors.')
