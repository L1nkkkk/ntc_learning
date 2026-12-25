"""Reproduce the Windows EXP-027 tables and figures with Python and NumPy."""
import argparse
import csv
from hashlib import sha256
from html import escape
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RECEIPT = 'ffa43f3e6f0c18ab03962770df04f4d8883e1b285601c317f46ad30bd19e5d41'
BC, B, X, C, R = 'bc7', 'b0_full', 'shift_xr2', 'C2_static', 'C3_static'
TRACKS = ('walk', 'holdout')
LABELS = {BC:'3 × BC7', B:'B0', X:'Shift XR2', C:'Chain R2', R:'Chain R3'}
MED = np.median


def load(folder):
    def read(name, checksum):
        data = (folder/name).read_bytes().replace(b'\r\n', b'\n')
        if sha256(data).hexdigest() != checksum:
            raise ValueError('Unexpected EXP-027 archive: ' + name)
        return json.loads(data)
    m = read('manifest.json', '5f21bb7b5121d7414ab883d11bfa278095013dbf17939c258050c891deeff6f1')
    if m['receipt'] != RECEIPT or m['protocol']['smoke']:
        raise ValueError('Wrong experiment or smoke data')
    return m, read('raw.json', m['raw'])


def save(dest, name, rows):
    def fmt(x):
        return f'{x:.10g}' if isinstance(x, (float, np.floating)) else x
    with (dest/(name+'.csv')).open('w', encoding='utf8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(rows[0].keys())
        for row in rows:
            w.writerow([fmt(row[k]) for k in rows[0]])


def gpu(meta, raw, dest):
    cfg = meta['protocol']['compute']
    pats, tags = cfg['patterns'], cfg['arms']
    mats = sorted(raw['materials'])
    # Each cell is material x round, never an unpaired pool of dispatches.
    time = {(p,a): np.full((4,18), np.nan) for p in pats for a in tags}
    audit, ranks = [], []
    for i, mat in enumerate(mats):
        entry = raw['materials'][mat]
        rd = entry['gpu_test']
        for r, j, tag, ns in rd['timings']:
            slot = time[pats[j-1],tag]
            if np.isfinite(slot[i,r]) or ns <= 0:
                raise ValueError('Timing key')
            slot[i,r] = ns/1000
        for tag, arm in rd['arms'].items():
            if not arm['port_ok']:
                raise ValueError('Unexpected port failure')
            q = np.array(arm['quality'])
            audit.append(dict(material=mat, tag=tag, ubo_bytes=arm['uniform_bytes'],
                              max_mae=q[:,0].max(), max_p99=q[:,1].max(), mixed=arm['mixed_max'],
                              **{'gap_p99_'+str(j):v for j,v in zip(meta['protocol']['seams'],arm['seam_p99'])},
                              **{k:v for k,v in arm['static'].items() if k!='array_strides'}))
        for e, row in entry['screen']['edges'].items():
            for z in row['candidates']:
                ranks.append(dict(material=mat, edge=e, mode=z['mode'], rank=z['rank'],
                                  rms_vs_xr2=z['rms_all41'], linear_fit_mse=z['fit_linear_mse']))
    rows, by_mat = [], []
    for pat in pats:
        for tag in tags:
            v = time[pat,tag]
            if not np.isfinite(v).all():
                raise ValueError('Missing timing')
            med_us = MED(v,axis=1)
            rows.append(dict(pattern=pat, tag=tag, us=MED(med_us)))
            detail = [dict(pattern=pat, material=m, tag=tag, us=med_us[j]) for j,m in enumerate(mats)]
            for base in (BC, B, X, 'V2', C, 'AF6'):
                ref = time[pat,base]
                pct = MED(100*(v/ref-1),axis=1)
                delta = MED(v-ref,axis=1)
                rows[-1].update({base+'_pct':MED(pct), base+'_min_pct':min(pct),
                                 base+'_max_pct':max(pct), base+'_delta_us':MED(delta)})
                for j,row in enumerate(detail):
                    row.update({base+'_pct':pct[j], base+'_delta_us':delta[j]})
            by_mat.extend(detail)
    save(dest,'compute',rows)
    save(dest,'per_material',by_mat)
    save(dest,'ports',audit)
    save(dest,'rank',ranks)
    return {(r['pattern'],r['tag']):r for r in rows}


def quality(meta, raw, dest):
    mats = sorted(raw['materials'])
    inside = np.arange(41)%8!=0
    curves, summary = [], []
    for tag in meta['protocol']['compute']['arms']:
        ms = np.array([raw['materials'][m]['gpu_test']['arms'][tag]['quality'] for m in mats])
        if ms.shape != (4,41,5) or (ms[:,:,3:]<=0).any():
            raise ValueError('MSE layout')
        ps = -10*np.log10(ms[:,:,3])
        for j, mat in enumerate(mats):
            for k in range(41):
                curves.append(dict(material=mat, tag=tag, lod=k/8, mse9=ms[j,k,3], mse8=ms[j,k,4],
                                   psnr9=ps[j,k]))
        for key, sl in [('mean',slice(None)), *[(m,[j]) for j,m in enumerate(mats)]]:
            q = ps[sl][:,inside]
            summary.append(dict(material=key,tag=tag,lod0=ps[sl,0].mean(),q35=q.mean(),
                                pooled_psnr=-10*np.log10(ms[sl][:,inside,3].mean()),
                                q35_8ch=(-10*np.log10(ms[sl][:,inside,4])).mean(),
                                **{f'span{j}':q[:,j*7:(j+1)*7].mean() for j in range(5)}))
    save(dest,'lod',curves)
    save(dest,'quality',summary)
    return {r['tag']:r for r in summary if r['material']=='mean'}


def viewport(meta,raw,dest):
    rows, details, pairs = [], [], {}
    for tr in TRACKS:
        units = {(d['cycle'],d['mode']):np.array(d['tracks'][tr]['times'])[:,1]*1000 for d in raw['viewport']}
        for stat, fn in [('p50',MED),('p95',lambda v:np.percentile(v,95)),('mean',np.mean)]:
            for tag in meta['protocol']['viewport']['arms']:
                v = np.array([fn(units[i,tag]) for i in range(8)])
                b = np.array([fn(units[i,BC]) for i in range(8)])
                ratios = 100*(v/b-1)
                pairs[tr,tag,stat] = ratios
                loo = [MED(np.delete(ratios,i)) for i in range(8)]
                rows.append(dict(track=tr,tag=tag,stat=stat,median_us=MED(v),
                    paired_delta_us=MED(v-b),paired_pct=MED(ratios),min_pct=min(ratios),
                    max_pct=max(ratios),within_3pct=int((ratios<=3).sum()) if stat=='p50' else '',
                    loo_min_pct=min(loo),loo_max_pct=max(loo),
                    ratio_of_medians_pct=100*(MED(v)/MED(b)-1)))
                for j in range(8):
                    details.append(dict(track=tr,cycle=j+1,tag=tag,stat=stat,us=v[j],bc7_us=b[j],
                                        paired_delta_us=v[j]-b[j],paired_pct=ratios[j]))
    save(dest,'viewport',rows)
    save(dest,'rounds',details)
    return pairs


def filtering(raw,dest):
    af = raw['af']
    phase = np.array(af['phases']).reshape(6,8,9,16,3)
    edge = np.array(af['edge']).reshape(6,8,9,32,2)
    rows = []
    for i,path in enumerate(af['paths']):
        for k in range(6):
            for j,ratio in enumerate((1,2,3,4,6,8,16,4,4)):
                p, e = phase[k,i,j], edge[k,i,j]
                plateau = e[:,1]
                leak = 1-p[:,0].min()
                rows.append(dict(path=path,level=k,ratio=ratio,angle=((0,)*7+(45,90))[j],
                                 leak=leak,above_1pct=int(leak>.01),edge_leak=1-e[:,0].min(),
                                 x_contrast=np.ptp(p[:,1]), y_contrast=np.ptp(p[:,2]),
                                 step_mid_samples=int(((plateau>.1)&(plateau<.9)).sum()),
                                 step_center_plus_half=plateau[16]))
    save(dest,'af',rows)


class Plot:
    def __init__(self,title):
        self.data = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="458" viewBox="0 0 1120 458">',
                     f'<title>{escape(title)}</title>',
                     '<rect width="1120" height="458" fill="#FBFCFC"/>',
                     '<g font-family="Segoe UI, Noto Sans CJK SC, Microsoft YaHei, sans-serif">']
    def line(self,x,y,u,v,c='#DFE5EA',w=1,dash=''):
        style = ' stroke-dasharray="5 5"' if dash else ''
        self.data.append(f'<path d="M{x:.2f} {y:.2f} L{u:.2f} {v:.2f}" stroke="{c}" stroke-width="{w}"{style}/>')
    def dot(self,x,y,c):
        self.data.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.2" fill="{c}" stroke="white" stroke-width="1.5"/>')
    def text(self,x,y,s,n=15,c='#334559',align='start',bold=400):
        self.data.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{align}" fill="{c}" font-size="{n}" font-weight="{bold}">{escape(str(s))}</text>')
    def bar(self,x,y,u,c):
        self.data.append(f'<rect x="{min(x,u):.2f}" y="{y-10:.2f}" width="{abs(x-u):.2f}" height="20" rx="2.5" fill="{c}"/>')
    def save(self,path):
        path.write_text('\n'.join(self.data+['</g></svg>','']),encoding='utf8')


def figures(g, q, v, dest):
    ink, teal, orange, blue, pale = '#142C46','#007969','#BF4D26','#36679F','#586D80'
    z = Plot('EXP-027 的连续斜坡和两条路线的八轮配对结果')
    z.text(30,44,'全屏材质读取与解码',23,ink,bold=700)
    z.text(592,44,'XR2 相对三张 BC7 的视口开销',23,ink,bold=700)
    z.text(30,74,'2560 × 1440  ·  连续 LOD  ·  微秒',16,pale)
    z.text(592,74,'1440 × 810  ·  同轮 GPU P50 之比减一',16,pale)
    z.line(560,30,560,421)
    for i,(tag,col) in enumerate(zip((BC,B,X,C,R),(pale,blue,teal,orange,orange))):
        y = 133+54*i
        val = g['ramp',tag]['us']
        z.text(30,y+5,LABELS[tag],16,ink)
        end = 142+2.42*val
        z.bar(142,y,end,col)
        z.text(end+8,y+5,f'{val:.2f}',16,col,bold=600)
    x = 142+2.42*g['ramp',B]['us']*1.3
    z.line(x,102,x,374,ink,1.5,True)
    z.text(30,413,'竖线为 B0 的 1.30 倍，约 101.55 µs',15,pale)
    yy = lambda pct: 341-8.4*pct
    for y in (-2,3,10,15,20,25):
        z.text(632,yy(y)+5,f'{y}%',14,orange if y==3 else pale,'end')
        z.line(646,yy(y),1086,yy(y),orange if y==3 else '#DEE6EA',1,y==3)
    for j in range(8):
        x = 670+56*j
        z.text(x,383,j+1,14,pale,'middle')
        for track,off,c in [('walk',-6,teal),('holdout',6,blue)]:
            z.dot(x+off, yy(v[track,X,'p50'][j]),c)
    z.dot(660,415,teal)
    z.text(673,420,'漫游',15)
    z.dot(760,415,blue)
    z.text(773,420,'留出',15)
    z.text(1085,420,'横轴为轮次，虚线为 3% 目标',14,pale,'end')
    z.save(dest/'timing.svg')
    z = Plot('Chain 相对 XR2 的局部计时收益和跨尺度损失')
    z.text(30,44,'Chain R2 相对 XR2 的耗时变化',22,ink,bold=700)
    z.text(30,74,'同轮比较  ·  负值表示更快',16,pale)
    z.text(595,44,'相对 XR2 的内点 PSNR 变化',22,ink,bold=700)
    z.text(595,74,'每段七个内点  ·  负值表示画质下降',16,pale)
    z.line(562,30,562,425)
    for i,(name,label) in enumerate([('0.5','LOD 0.5'),('1.5','LOD 1.5'),('2.5','LOD 2.5'),('3.5','LOD 3.5'),('4.5','LOD 4.5'),('mix12_23','1.5 / 2.5 交错'),('ramp','连续斜坡')]):
        y = 124+46*i
        val = g[name,C][X+'_pct']
        col = orange if val>0 else teal
        end = 257+6.2*val
        z.text(30,y+5,label,15,ink)
        z.bar(257,y,end,col)
        z.text(end+(7 if val>0 else -7),y+5,f'{val:+.1f}%',15,col,'start' if val>0 else 'end',600)
    z.line(257,101,257,421,ink)
    for i in range(5):
        y = 134+55*i
        z.text(594,y+6,f'{i} → {i+1}',16,ink)
        for tag,col,dy in [(C,orange,-11),(R,blue,11)]:
            val = q[tag][f'span{i}']-q[X][f'span{i}']
            end = 1062+73*val
            z.bar(1062,y+dy,end,col)
            z.text(end-7,y+dy+5,f'{val:+.2f}',15,col,'end',600)
    z.line(1062,104,1062,382,ink)
    for x,tag,col in [(665,C,orange),(835,R,blue)]:
        z.dot(x,409,col)
        z.text(x+14,414,LABELS[tag],15,ink)
    z.text(1062,414,'单位 dB',14,pale,'end')
    z.save(dest/'chain.svg')


def rebuild(folder, dest):
    meta,raw = load(folder)
    dest.mkdir(parents=True, exist_ok=True)
    g = gpu(meta, raw, dest)
    q = quality(meta, raw, dest)
    v = viewport(meta, raw, dest)
    filtering(raw, dest)
    figures(g, q, v, dest)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', type=Path, default=HERE.parent/'data')
    ap.add_argument('--output', type=Path, default=HERE)
    a = ap.parse_args()
    rebuild(a.input, a.output)
