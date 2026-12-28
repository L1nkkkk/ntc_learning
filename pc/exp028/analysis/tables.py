"""Recompute local CSVs from a verified archive. No Godot, training or hardware needed."""
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import plan28 as p
import verify28


def tables(raw,smoke=False):
    r = p.recipe(smoke)
    names = list(r['targets'])
    storage,scene,quality,compute = [],[],[],[]
    for label in p.labels(r):
        a,n = p.armspec(label,len(names))
        parts,resources = [],{}
        for i,name in enumerate(names):
            entry = raw['materials'][name]
            arm = a if i<n else p.DIRECT
            model = entry['models'][arm]
            parts.append(model['storage'])
            for h,length in model['chains']:
                resources['texture',h] = length
            if arm in p.ARMS:
                resources['weights',model['weights']] = p.FP[arm]
                for h,length in entry['tail_files']:
                    resources['tail',h] = length
        total = sum(x['bytes'] for x in parts)
        storage.append(dict(label=label,count=n,payload=total,unique_components=sum(resources.values()),
                            **{f'zstd_{l}':sum(x['zstd'][str(l)]['bytes'] for x in parts) for l in p.LEVELS}))
        for width,height in r['sizes']:
            for path in p.TRACKS:
                coverage = np.array(raw['coverage'][str(width)]['pixels'][path])[:,:n]
                pixels = width*height
                visible = coverage.sum(2)
                rounds = raw['viewport'][str(width)]
                def values(k):
                    return np.asarray([x['runs'][k][path]['gpu_ms'] for x in rounds])*1000
                ref,t = values(p.DIRECT),values(label)
                d = t-ref
                change = (t/ref-1)*100
                scene.append(dict(width=width,height=height,path=path,label=label,count=n,
                    surfaces=sum(raw['coverage'][str(width)]['counts'][k] for k in names[:n]),
                    mean_visible=(visible>0).sum(1).mean(),
                    mean_visible_1pct=(visible>=pixels*.01).sum(1).mean(),
                    target_pct=100*visible.sum(1).mean()/pixels,
                    lod_below_6_pct=100*coverage[:,:,:6].sum((1,2)).mean()/pixels,
                    gpu_p50_us=np.median(t[:,0]),gpu_p95_us=np.median(t[:,1]),
                    paired_p50_us=np.median(d[:,0]),paired_p95_us=np.median(d[:,1]),
                    paired_p50_pct=np.median(change[:,0]),paired_p95_pct=np.median(change[:,1]),
                    p50_min_pct=change[:,0].min(),p50_max_pct=change[:,0].max()))
    for name,d in raw['compute'].items():
        for arm in (p.DIRECT,*p.ARMS):
            m = d['arms'][arm]
            quality.append(dict(name=name,arm=arm,slot=r['targets'][name],lod0=m['lod0'],
                                q35=m['q35'],normal95=m['normal95']))
        if not smoke:
            for k,pattern in enumerate(d['patterns']):
                for arm,us,ratio in zip(d['labels'],d['median_us'][k],d['paired_vs_b0_pct'][k],strict=True):
                    compute.append(dict(name=name,pattern=pattern,arm=arm,median_us=us,vs_b0_pct=ratio))
    return dict(storage=storage,scene=scene,quality=quality,compute=compute)


if __name__=='__main__':
    verify28.verify(p.DEST)
    dst = p.WORK/'analysis'
    dst.mkdir(exist_ok=True,parents=True)
    for name,rows in tables(p.read(p.DEST/'raw.json')).items():
        with (dst/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as out:
            writer = csv.DictWriter(out,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(name,len(rows),'rows',dst)
