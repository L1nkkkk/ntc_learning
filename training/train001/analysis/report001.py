"""Rebuild the TRAIN-001 pilot analysis, without training, re-selection or model access."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from pilot001 import ARCHS, DEST, WORK, history, read
from quality001 import CHECKS, GROUPS, measured
from summarize001 import render
from charts001 import draw

OUT = HERE / 'pilot'
NAMES = ('float','fp16','u8','fast','qat','selected','refit','vulkan')
PARTS = {'albedo':3, 'normal':3, 'roughness':1, 'metalness':1, 'ao':1}
BANDS = {'near': [i for i in range(16) if i%8], 'far':[i for i in range(16,40) if i%8]}


def save(out,name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        for r in rows:
            writer.writerow({k:round(float(x),9) if isinstance(x,(float,np.floating)) else x
                             for k,x in r.items()})


def profile(row):
    y = np.array([a['psnr_channel'] for a in row['quality']])
    return {**measured(row),**{k:y[i].mean() for k,i in BANDS.items()}}


def split(raw, name):
    if name=='held':
        return raw['held']
    return {k:r['validation'] for k,r in raw['models'].items()}


def attribute_gap(g,b,ids):
    """Add the five signed terms in linear MSE units, never in dB."""
    def delta(k):
        return np.mean([g[i][k]-b[i][k] for i in ids])
    parts = {k+'_mse_contribution':delta(k+'_mse')*n/9 for k,n in PARTS.items()}
    total = delta('mse_channel')
    if abs(sum(parts.values())-total)>1e-9:
        raise ValueError('Inconsistent per-channel MSE')
    return dict(total_mse=total,**parts,normal_mean_deg=delta('normal_ang_mean'),
                mean_of_lod_p95_deg=delta('normal_ang_p95'))


def paired(raw):
    quality,attributes,pairs,lods = [],[],[],[]
    for domain in ('validation','held'):
        rows = split(raw,domain)
        values = {k:profile(row) for k,row in rows.items()}
        for tag,x in values.items():
            quality.append(dict(domain=domain,tag=tag,**x))
        labels = list(CHECKS)+(['R2_wide'] if domain=='validation' else [])
        for k in labels:
            g,b = [rows[a+k]['quality'] for a in ARCHS]
            for j in range(41):
                lods.append(dict(domain=domain,recipe=k,lod=j/8,G2=g[j]['psnr_channel'],
                                 B0=b[j]['psnr_channel'],gap=g[j]['psnr_channel']-b[j]['psnr_channel'],
                                 normal_deg_G2=g[j]['normal_ang_mean'],normal_deg_B0=b[j]['normal_ang_mean']))
            for band,ids in {**GROUPS,**BANDS}.items():
                attributes.append(dict(domain=domain,recipe=k,band=band,**attribute_gap(g,b,ids)))
        comparisons = [(k+'_G2-B0','G2'+k,'B0'+k) for k in labels]
        for arch in ARCHS:
            for x,y in [('R2','R1'),('S2','S1'),('S1','R1'),('S2','R2')]:
                comparisons.append((arch+'_'+x+'-'+y,arch+x,arch+y))
            if domain=='validation':
                comparisons.append((arch+'_wide-R2',arch+'R2_wide',arch+'R2'))
        for label,left,right in comparisons:
            diff = {k:values[left][k]-values[right][k] for k in values[left]}
            ci = raw['lock']['paired_q35'].get(label,['','']) if domain=='validation' else ['','']
            pairs.append(dict(domain=domain,contrast=label,left=left,right=right,**diff,
                              lower_q35=ci[0],upper_q35=ci[1]))
    return dict(quality=quality,attributes=attributes,contrasts=pairs,lod=lods)


def codec(raw):
    rows,slots = [],[]
    for tag,r in raw['models'].items():
        for stage in NAMES:
            if stage=='vulkan':
                x = measured(r['validation'])
                mse = np.array([q['mse_channel'] for q in r['validation']['quality']])
            else:
                x = r['stages'][stage]
                mse = np.array(x['mse'])
            db = -10*np.log10(np.maximum(mse,1e-12))
            if abs(db[GROUPS['q35']].mean()-x['q35'])>1e-6:
                raise ValueError('Q35 aggregation mismatch')
            w = .2*mse[0]+.4*mse[::8].mean()+.4*mse[4::8].mean()
            rows.append(dict(tag=tag,stage=stage,score_11_mse=w,**{k:x[k] for k in GROUPS},
                             **{k:db[i].mean() for k,i in BANDS.items()}))
        sel = r['selection']
        main = sel['layers'][0]
        wins = np.sum([z['wins'] for z in sel['layers']],axis=0)
        slots.append(dict(tag=tag,uv_side=256 if tag.endswith('_wide') else 128,
                          mip0_blocks=main['blocks'],mip0_touched=main['touched'],
                          mip0_fraction=main['touched']/main['blocks'],
                          n_active=sum(z['blocks'] for z in sel['layers']),
                          n_touched=sum(z['touched'] for z in sel['layers']),
                          n_tied=sum(z['ties'] for z in sel['layers']),
                          **dict(zip(('fast','rotate','basic','slow','qat_all'),wins,strict=True)),
                          unique_full_candidates=len(set(r['candidates'].values())),
                          rotate_equals_basic=int(r['candidates']['rotate']==r['candidates']['basic']),
                          qat_changed_fraction=1-sel['same'],calls=sel['calls'],
                          selection_s=r['phases'][0]['seconds'],refit_s=r['phases'][1]['seconds']))
    return dict(codec=rows,selection=slots)


def audit(raw):
    cov,gate,prior = [],[],[]
    _,old = history()
    for tag,r in raw['history'].items():
        prior.append(dict(tag=tag,identical_model=int(r['model']['id']==old[tag]['model']['id']),
                          identical_gpu_output=int(r['gpu_values']==old[tag]['gpu_values']),
                          **profile(r)))
    for path,tr in raw['trajectories'].items():
        for x in tr['knots']:
            c = x['centers'][0]
            cov.append(dict(path=path,step=x['step'],seconds=x['seconds'],q35=x['quality']['q35'],
                            lod0=x['quality']['lod0'],index_zero=c['zero'],p10=c['p10'],p50=c['p50'],p90=c['p90'],
                            peak_layer_zero_gradient_fraction=max(z['gradient_steps']['zero'] for z in x['update']),
                            mip0_zero_gradient_fraction=x['update'][0]['gradient_steps']['zero'],
                            mip0_grad_p50=x['update'][0]['gradient_steps']['p50']))
    for tag,screen in raw['lock']['screen'].items():
        gate.append(dict(tag=tag,eligible=int(screen['eligible']),
                         **{k+'_upper':x[1] for k,x in screen['degradation'].items()}))
    return dict(coverage=cov,gate=gate,history=prior)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=WORK) as tmp:
        # Includes the original verifier, receipt and paired validation bootstrap.
        render(DEST,Path(tmp))
        for name in ('phases','curves','stages'):
            target = name+'.csv'
            (OUT/target).write_text((Path(tmp)/target).read_text('utf8'),encoding='utf8',newline='\n')
    raw = read(DEST/'raw.json')
    tables = {**paired(raw),**codec(raw),**audit(raw)}
    for name,rows in tables.items():
        save(OUT,name,rows)
    with (OUT/'curves.csv').open(encoding='utf8') as f:
        curves = list(csv.DictReader(f))
    draw(OUT,tables,curves)
    print({k:len(v) for k,v in tables.items()})


if __name__=='__main__':
    main()
