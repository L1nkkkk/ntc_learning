"""LF2-004: recompute native scores and spatial intervals from the locked JSON archives."""
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP.parent/'lf2_003/analysis'))
import report003 as ref
from report003 import MATERIALS, STARTS, KEYS, SPANS, INTERIOR, MID, I, require

RECEIPT = '70b5e78bffd934a80dd2bdc5622ed97c952165e8dcc0606c9e9606d664d09972'
BUDGET = dict(full=1756026, xr2=1407132, match=1403626)
B0 = dict(full='b0_full', match='b0_matched')
BRANCHES = STARTS+('joint',)
PRODUCTS = tuple(a+'-'+b for a in BRANCHES for b in ('pick','alc'))
FINAL = 'joint-alc'
MAIN = [(arm+'-'+FINAL, 'xr2-'+FINAL) for arm in B0]
METRICS = (*KEYS,*SPANS,'mse35')
BANDS = dict(q35=INTERIOR,lod0=I==0,lod2=I==16,mid14=MID,far14=INTERIOR & (I>24))


def contrasts():
    # Positive values are arm minus reference, including for errors (smaller is better).
    yield from MAIN
    for a in B0:
        for b in PRODUCTS:
            if b != FINAL:
                yield a+'-'+b, 'xr2-'+b
    for a in BUDGET:
        for mode in ('pick','alc'):
            for x,y in [('s6000','s0'),('s1500','s0'),('s3000','s1500'),
                        ('s6000','s3000'),('joint','s6000')]:
                yield f'{a}-{x}-{mode}', f'{a}-{y}-{mode}'
        for b in BRANCHES:
            yield f'{a}-{b}-alc', f'{a}-{b}-pick'
        yield a+'-'+FINAL, a+'-s0-pick'
    yield 'full-s6000-alc', 'xr2-'+FINAL
    yield 'full-'+FINAL, 'match-'+FINAL
    yield 'xr2-'+FINAL, 'full-s0-pick'


def resample(row,draws):
    regions = row['regions']
    if not regions:
        # LF2-003 retained only selected products' spatial errors. Never invent draws.
        point = ref.values(row)
        return np.array([[point[k] for k in METRICS]])
    n,err = np.asarray(regions['counts']),np.asarray(regions['mse_sums'])
    require(n.shape==(256,) and np.all(n==16) and err.shape==(41,256)
            and len(regions['angles'])==4096,'Unexpected tile layout')
    w = np.vstack((np.ones(256,dtype=int),draws))
    mse = (w@err.T)/(w@n)[:,None]
    p95 = ref.regional_p95(regions['angles'],n,w)
    d = ref.db(mse)
    mat = np.column_stack((ref.features(d,p95),d[:,INTERIOR].reshape(-1,5,7).mean(-1),
                           mse[:,INTERIOR].mean(-1)))
    v = ref.values(row)
    np.testing.assert_allclose(mat[0],[v[k] for k in METRICS],atol=3e-5,rtol=0)
    mat[0] = [v[k] for k in METRICS]
    return mat


def paired(records,recipe):
    # Reuse LF2-003 draws, paired across methods and all 41 LODs within a material.
    rng = np.random.default_rng(recipe['boot_seed'])
    stats = {}
    for n in MATERIALS:
        draws = rng.multinomial(256,np.full(256,1/256),size=recipe['boot'])
        for key,item in records[n].items():
            stats[n,key] = resample(item,draws)
    for a,b in contrasts():
        rows = min(len(stats[n,k]) for n in MATERIALS for k in (a,b))
        require(rows>1 or (a,b) not in MAIN,'Missing primary statistics')
        delta = np.stack([stats[n,a][:rows]-stats[n,b][:rows] for n in MATERIALS])
        groups = [('mean',delta.mean(0))]
        if (a,b) in MAIN or (a,b)==('full-s6000-alc','xr2-'+FINAL):
            groups.extend(zip(MATERIALS,delta))
        for name,t in groups:
            lo,hi = (np.quantile(t[1:],[.025,.975],axis=0) if rows>1
                     else (['']*len(METRICS),['']*len(METRICS)))
            for k,x,y,z in zip(METRICS,t[0],lo,hi,strict=True):
                yield dict(material=name,arm=a,reference=b,metric=k,change=x,lo=y,hi=z)


def observations(n,arm,key,row,entry,model,tables):
    obs = row['lods']
    require(model['id']==row['model'] and model['total']==BUDGET[arm]
            and model['total']==sum(model[z] for z in ('bc7','fp16','tail')),'Wrong product')
    stats = ref.measured(n,arm+'-'+key,row,tables)
    policy = entry['alc']['policy']['choice'] if key.endswith('alc') else 'PPPPPP'
    tables['native'].append(dict(material=n,arch=arm,product=key,bytes=model['total'],
        layers=policy,**stats,max_mae=max(z['mae'] for z in obs),max_p99=max(z['p99'] for z in obs),
        seam_mae=max(z[0] for z in row['seams']),seam_p99=max(z[1] for z in row['seams']),id=model['id']))
    if key==FINAL:
        # Contributions to nine-channel MSE. Mean across UVs, then LOD, before log.
        for band,mask in BANDS.items():
            rows = np.asarray(obs)[mask]
            by = {k:mean(z[k+'_mse'] for z in rows)*w/9 for k,w in ref.PROPS.items()}
            total = mean(z['mse_channel'] for z in rows)
            require(abs(sum(by.values())-total)<1.e-9,'Channel weighting')
            tables['attributes'].append(dict(material=n,arch=arm,band=band,mse9=total,**by))


def validation(n,arm,a,entry,tables):
    phases = entry['diagnostics'].copy()
    for mode,out in entry['outputs'].items():
        for k in ('selected','final'):
            phases[mode+'_'+k] = out[k]
    for phase,r in phases.items():
        scores = ref.scores(r['mse'],r['normal'])
        require(abs(scores['q35']-r['q35'])<1.e-8,'Wrong validation Q35')
        tables['validation'].append(dict(material=n,arch=arm,branch=a,phase=phase,**scores))


def cost(n,arm,a,entry,info,prev,two):
    until = 6000 if a=='joint' else int(a[1:])
    if arm=='xr2':
        warm = prev['refs'][n]['seconds']['warm']
        trace = two['main'][n]['models']['xr2']['trace']
        peak = ''
    else:
        states = info['states']
        warm = sum(e['seconds'] for e in states['s0']['trace'])
        trace = [e for key in STARTS[1:] for e in states[key]['trace']]
        stages = states['s0']['trace']+[e for e in trace if e['step']<=until]
        peak = max(e['memory']['allocated'] for e in stages)/2**20
    extra = sum(t['seconds'] for t in trace if t['step']<=until)
    t = entry['seconds']
    codec = sum(v for k,v in t.items() if k not in ('refit_pick','export_pick'))
    return dict(material=n,arch=arm,branch=a,warm_s=warm,extra_s=extra,alc_path_s=codec,
                sum_s=warm+extra+codec,candidates_s=t['candidates'],qat_s=t['qat'],select_s=t['select'],
                layer_s=sum(t.get(k,0) for k in ('rotate','dense','alc')),refit_s=t['refit_alc'],
                export_s=t['export_alc'],train_max_MiB=peak,codec_max_MiB=entry['memory']['allocated']/2**20)


def build():
    m,r = ref.archive(EXP,RECEIPT)
    m3,prev = ref.archive(ref.EXP,ref.RECEIPT)
    _,two = ref.archive(EXP.parent/'lf2_002',m3['run']['previous'])
    recipe = m['run']['recipe']
    require(m['run']['previous']==ref.RECEIPT and (recipe['boot_seed'],recipe['boot'])==(9009,2000)
            and r['decision']['primary']==FINAL and r['decision']['joint_at']==6000
            and prev['decision']['all']['chosen']=='joint','Unexpected protocol')
    tables = {key:[] for key in ('native','summary','lods','attributes','validation','costs','paired','telemetry')}
    records = {}
    for n in MATERIALS:
        records[n] = {}
        old = prev['native'][n]['b0']
        new = r['native'][n]['full-s0-pick']
        require(all(old[k]==new[k] for k in ('model','values')) and r['anchors'][n]['delta']==[0.]*3,
                'Historical B0 drift')
        for arm in BUDGET:
            info = r['training'][n][B0[arm]] if arm!='xr2' else None
            enc = info['enc'] if info else prev['training'][n]
            for a in BRANCHES:
                entry = enc[a]
                require((info or entry)['inputs']==prev['training'][n]['b0']['inputs']==r['refs'][n]['inputs'],
                        'Unpaired UV pools')
                validation(n,arm,a,entry,tables)
                tables['costs'].append(cost(n,arm,a,entry,info,prev,two))
                for mode in ('pick','alc'):
                    key = a+'-'+mode
                    label = arm+'-'+key
                    model = entry['outputs'][mode]['model']
                    row = r['native'][n][label] if info else prev['native'][n][key]
                    if not info:
                        refrow = r['refs'][n]['xr2'][key]
                        require((refrow['id'],refrow['values'])==(row['model'],row['values']) and
                                refrow['mse']==[z['mse_channel'] for z in row['lods']],'XR2 drift')
                    require(model['tail_hash']==r['refs'][n]['tail'] and
                            model['source']==prev['training'][n]['b0']['model']['source'],'Source drift')
                    observations(n,arm,key,row,entry,model,tables)
                    records[n][label] = row
        for i in I:
            scores = {a:records[n][a+'-'+FINAL]['lods'][i]['psnr_channel'] for a in BUDGET}
            tables['lods'].append(dict(material=n,lod=i/8,**scores,
                full_minus_xr2=scores['full']-scores['xr2'],match_minus_xr2=scores['match']-scores['xr2']))
    for arm in BUDGET:
        for key in PRODUCTS:
            obs = [x for x in tables['native'] if (x['arch'],x['product'])==(arm,key)]
            require(len(obs)==4,'Unbalanced aggregation')
            tables['summary'].append(dict(arch=arm,product=key,bytes=BUDGET[arm],
                **{k:mean(v[k] for v in obs) for k in (*METRICS,'int6','l11')}))
    ts = r['telemetry']['samples']
    for phase in ('all','fit','bc7','vk'):
        s = [z for z in ts if phase=='all' or z[1].startswith(phase+'/')]
        tables['telemetry'].append(dict(phase=phase,count=len(s),span_s=s[-1][0]-s[0][0] if phase=='all' else '',
            median_gpu_pct=median(z[2] for z in s),peak_used_MiB=max(z[3] for z in s),
            peak_W=max(z[5] for z in s),peak_C=max(z[6] for z in s)))
    tables['paired'] = list(paired(records,recipe))
    return tables


if __name__=='__main__':
    from figures004 import render
    results = build()
    ref.export(HERE,results)
    render(HERE,results)
    for row in results['paired']:
        if (row['arm'],row['reference']) in MAIN and row['material']=='mean':
            print(row['arm'],row['metric'],*(f'{row[k]:+.6f}' for k in ('change','lo','hi')))
