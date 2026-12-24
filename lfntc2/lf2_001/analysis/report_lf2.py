"""Rebuild LF2-001 tables and static figures from the two pinned archives. Requires NumPy only."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data'
sys.path.insert(0, str(HERE.parents[2] / 'training/train008/analysis'))
import report008 as stats

RECEIPT = '777da688903ef45e5259f6967542ad4142fd4f07d05e55fd6ed2077f9d3eb2ec'
REF, BASE, ALC = 'reference-base', 'main-base', 'main-alc'
PRIORITY = ('short-gram','short-alc','main-gram',BASE,ALC)
FULL = ('b0',REF,BASE,ALC,'short-alc','main-gram','short-gram')
NAMES = ('floor','column','weave','crest')
PAIRS = tuple(f'{i}/{m}' for m in NAMES for i in (0,1))
PRIMARY = ('q35','lod0','even21','odd14','normal_p95')
SCREENS = (*PRIMARY,'lod2','s12','s23','l11_rel')
CHANNELS = dict(albedo=3, normal=3, roughness=1, metalness=1, ao=1)
COSTS = ('inputs','joint','codec_validation','export','readback','to_export','through_accept')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def read():
    man,raw = (json.loads((DATA/f'{n}.json').read_text(encoding='utf8')) for n in ('manifest','raw'))
    require(stats.digest(man)==RECEIPT and stats.digest(raw)==man['raw'] and not man['run']['smoke'],
            'Expected the verified LF2-001 archive at 4b2e528')
    _,old = stats.read()
    require(raw['history']['receipt']==stats.RECEIPT,'Unexpected TRAIN-008 receipt')
    return man['run']['recipe'],raw,old['models']


def metrics(mse,normal=None):
    a = np.asarray(mse,dtype=float)
    require(a.shape==(41,) and np.isfinite(a).all() and (a>=0).all(),'Invalid 41-LOD curve')
    db = stats.db(a)
    spans = db[:40].reshape(5,8)[:,1:].mean(1)
    return dict(q35=spans.mean(),lod0=db[0],lod2=db[16],even21=spans[::2].mean(),
                odd14=spans[1::2].mean(),normal_p95=normal,
                l11=.2*a[0]+.4*a[::8].mean()+.4*a[4::8].mean(),
                **{f's{i}{i+1}':v for i,v in enumerate(spans)})


def scores(native):
    lods = native['lods']
    require([x['lod'] for x in lods]==[i/8 for i in range(41)],'Missing native LOD')
    a = np.array([x['mse_channel'] for x in lods])
    np.testing.assert_allclose(stats.db(a),[x['psnr_channel'] for x in lods],rtol=0,atol=1e-5)
    return metrics(a,lods[0]['normal_ang_p95'])


def entry(raw,case,tag):
    if tag=='b0':
        d = raw['history']['rows']['b0/'+case]
        return d['model'],d['native'],d['validation']
    age,mode = tag.split('-')
    d = raw['training'][age+'/'+case]['outputs'][mode]
    return d['model'],raw['native'][tag+'/'+case],d['fit']['validation']['mse']


def records(raw,old):
    models,curves,props,stages = [],[],[],[]
    by = {}
    for case in PAIRS:
        seed,name = case.split('/')
        b0 = raw['history']['rows']['b0/'+case]
        legacy = old['b0/'+case]
        require(b0['origin']=='archive' and b0['model']==legacy['model']
                and b0['native']['values']==legacy['native']['values'],'B0 identity')
        require(legacy['pools']==raw['training']['main/'+case]['codec']['pools'],'UV mismatch')
        ref,v,_ = entry(raw,case,REF)
        impl = old['impl/'+case]
        require(ref['id']==impl['model']['id'] and v['values']==impl['native']['values'],
                'TRAIN-008 reference not reproduced')
        tags = ['b0']+[k.split('/')[0] for k in raw['native'] if k.endswith('/'+case)]
        for tag in tags:
            model,native,val = entry(raw,case,tag)
            require(model['source']==ref['source'] and model['tail_hash']==ref['tail_hash'],'Input mismatch')
            require(model['total']==(1756026 if tag=='b0' else 1407132),'Wrong deployment bytes')
            met = scores(native)
            ident = dict(tag=tag,material=name,seed=seed)
            if tag=='b0':
                tr = None
                steps,batch,seconds,policy = 3000,8192,None,''
                points = {dict(float='fp32',qat='direct').get(k,k):dict(mse=a)
                          for k,a in legacy['details']['mse'].items()}
            else:
                age,method = tag.split('-')
                tr = raw['training'][age+'/'+case]
                steps,batch = tr['steps'],tr['batch']
                seconds = sum(p['seconds'] for p in tr['trace'])
                d = tr['codec']['diagnostics']
                policy = d['alc']['policy']['choice'] if method=='alc' else ''
                points = {s:d[s] for s in ('fp32','fp16','fast')}
                if method in ('base','fresh','joint','delta','kd'):
                    points['direct'] = d[method]['direct']
                fit = tr['outputs'][method]['fit']
                points.update(pick=fit['selected'],final=fit['validation'])
            np.testing.assert_array_equal(val,points['final']['mse'])
            for stage,z in points.items():
                s = metrics(z['mse'])
                stages.append(dict(**ident,stage=stage,q35=s['q35'],lod0=s['lod0'],lod2=s['lod2'],
                    s12=s['s12'],s23=s['s23'],val_l11=s['l11'],pool_l11=z.get('pool_l11')))
            row = dict(**ident,steps=steps,batch=batch,cumulative_train_s=seconds,
                       total_bytes=model['total'],alc=policy,**met,val_q35=metrics(val)['q35'],id=model['id'])
            models.append(row)
            by[tag,case] = row
            if tag in FULL:
                for i in (0,16):
                    z = native['lods'][i]
                    parts = {k:z[k+'_mse']*w/9 for k,w in CHANNELS.items()}
                    np.testing.assert_allclose(sum(parts.values()),z['mse_channel'],rtol=2e-6,atol=1e-10)
                    props.append(dict(**ident,lod=i/8,**parts,total=z['mse_channel']))
    for tag in FULL:
        for material in ('all',*NAMES):
            rows = [entry(raw,c,tag)[1]['lods'] for c in PAIRS if material=='all' or c.endswith('/'+material)]
            for i in range(41):
                curves.append(dict(tag=tag,material=material,lod=i/8,
                    psnr=np.mean([x[i]['psnr_channel'] for x in rows]),
                    mse=np.mean([x[i]['mse_channel'] for x in rows])))
    require(len(models)==82 and len(by)==82,'Model matrix')
    return by,dict(models=models,stages=stages,lods=curves,attributes=props)


def validation(raw):
    # Orient PSNR as candidate minus reference and error increases as positive.
    limits = np.array([.044,.10,.10,.10,.20,.10,.10,.10,.01])
    sign = np.array([-1,-1,-1,-1,1,-1,-1,-1,1])
    def val(tag,case):
        age,mode = tag.split('-')
        r = raw['training'][age+'/'+case]['outputs'][mode]['fit']['validation']
        return metrics(r['mse'],r['normal'])
    rows,passed = [],[]
    for tag in PRIORITY:
        pairs = [(val(tag,c),val(REF,c)) for c in PAIRS]
        delta = np.array([[a[k]-b[k] for k in SCREENS[:-1]]+[a['l11']/b['l11']-1] for a,b in pairs])
        loss = delta*sign
        record = raw['decision']['rows'][tag]
        np.testing.assert_allclose(loss.mean(0),record['mean'],atol=1e-9)
        np.testing.assert_allclose(loss.max(0),record['worst'],atol=1e-9)
        ok = loss.mean(0)<=limits
        require(record['passes']==bool(ok.all()),'Validation rule changed')
        if ok.all():
            passed.append(tag)
        for i,k in enumerate(SCREENS):
            rows.append(dict(tag=tag,metric=k,mean_delta=delta[:,i].mean(),limit=limits[i],
                             worst_loss=loss[:,i].max(),passes=int(ok[i])))
    require(passed==[BASE,ALC] and raw['decision']['chosen']==passed[0],'Lock changed')
    return rows


def intervals(p,raw,old,by):
    # Shared spatial resamples across arms, both seeds and all scales of a material.
    rng = np.random.default_rng(p['boot_seed'])
    sims = {t:[] for t in (BASE,REF,'b0')}
    for m in ('column','floor','weave','crest'):
        w = rng.multinomial(256,np.full(256,1/256),size=p['boot'])
        for seed in (0,1):
            case = f'{seed}/{m}'
            data = {t:raw['native'][t+'/'+case]['regions'] for t in (BASE,REF)}
            data['b0'] = old['b0/'+case]['native']['regions']
            for t,reg in data.items():
                require(reg['counts']==data[BASE]['counts'],'Unpaired tiles')
                sims[t].append(stats.bootstrap(reg,w))
    rows = []
    for other in (REF,'b0'):
        dif = np.array([[by[BASE,c][k]-by[other,c][k] for k in PRIMARY] for c in PAIRS])
        sim = (np.stack(sims[BASE])-np.stack(sims[other])).mean(0)
        low,high = np.quantile(sim,[.025,.975],axis=0)
        if other==REF:
            verdict = raw['verdict']
            orient = np.array([-1.,-1.,-1.,-1.,1.])
            np.testing.assert_allclose(dif.mean(0)*orient,verdict['mean'],atol=5.1e-9)
            u,v = np.quantile(sim*orient,[.025,.975],axis=0)
            np.testing.assert_allclose([u,v],[verdict['lo'],verdict['hi']],atol=5.1e-9)
            require(np.all(np.maximum(v,dif.mean(0)*orient)<=p['lf2']['limits'])
                    and verdict['status']=='qualified' and verdict['timed']==BASE,'Veto drift')
        for i,k in enumerate(PRIMARY):
            rows.append(dict(tag=BASE,versus=other,metric=k,delta=dif[:,i].mean(),
                             lo=low[i],hi=high[i],min_case=dif[:,i].min(),max_case=dif[:,i].max()))
    return rows


def timing(raw):
    rows = []
    for order,label in enumerate(raw['order']):
        index,tag,seed,name = label.split('/')
        z = raw['timing'][label]
        model,native,_ = entry(raw,seed+'/'+name,tag)
        require(model['id']==z['model']['id'] and native['values']==z['native']['values'],
                'Timed model or GPU readback mismatch')
        sec = z['seconds']
        np.testing.assert_allclose(sum(sec[k] for k in COSTS[:5]),sec['through_accept'])
        rows.append(dict(order=order,round=int(index),material=name,tag=tag,
            **{k:sec[k] for k in COSTS},**z['codec']['seconds'],
            **{'peak_'+k+'_MiB':r['allocated']/2**20 for k,r in z['memory'].items()}))
    seq = sorted(rows,key=lambda row:(row['round'],row['material'],row['tag']))
    pairs = []
    for a,b in zip(seq[::2],seq[1::2],strict=True):
        require(a['tag']==BASE and b['tag']==REF and a['round']==b['round']
                and a['material']==b['material'],'Unpaired clocks')
        pairs.append(dict(round=a['round'],material=a['material'],first=min((a,b),key=lambda r:r['order'])['tag'],
                     **{k+'_speedup':b[k]/a[k] for k in ('joint','to_export','through_accept')}))
    require(len(rows)==12 and len(pairs)==6,'Unexpected timing sample size')
    return dict(timing=rows,speedups=pairs)


def pilot(raw):
    p = raw['pilot']
    require(p['engine']=='graph' and p['multi']=='graph' and len(p['checks']['graph'])==3,'Graph unavailable')
    require([z['active'] for z in p['checks']['graph']]==[[0,1,3,4,5],[0,1],[0,1,3,4,5]],'Mask drift')
    entries = []
    for series in ('core','sweep','lanes'):
        for i,z in enumerate(p[series]):
            require(z['status']=='ok','Truncated probe')
            entries.append(dict(series=series,index=i,engine=z['mode'],batch=z['n'],lanes=z['lanes'],
                steps_s=z['steps_s'],main_samples_s=z['samples_s'],setup_s=z['setup_s'],
                allocated_MiB=z['memory']['allocated']/2**20))
    return entries


def layer_choices(p,raw):
    """Re-score every archived combination before refit. No access to validation or holdout."""
    rows = []
    words = [''.join(w) for w in product('PT','PF','PQ','PQ','PQ','PQ')]
    for case in PAIRS:
        seed,material = case.split('/')
        d = raw['training']['main/'+case]['codec']['diagnostics']['alc']
        policy = d['policy']
        chosen = policy['choice']
        def score(word):
            # Each interval touches only two or three adjacent physical layers.
            spans = [term[word[max(0,i-1):i+2]] for i,term in enumerate(d['terms'])]
            near,angle = d['near'][word[:2]]
            return dict(q35=np.mean(spans),lod0=near,p95=angle,mid14=np.mean(spans[1:3]),
                        **{f's{i}{i+1}':x for i,x in enumerate(spans)})
        def objective(v):
            return v['q35']+p['cal_near']*v['lod0']
        base = score('PPPPPP')
        dq,da = p['cal_guard']
        options = {w:score(w) for w in words}
        ok = {w:v for w,v in options.items() if base['lod0']-v['lod0']<=dq and v['p95']-base['p95']<=da}
        require(len(ok)==policy['allowed'] and chosen in ok,'Calibration filter changed')
        current = ok[chosen]
        np.testing.assert_allclose([objective(current),max(map(objective,ok.values())),objective(base)],
                                   [policy['best'],policy['best'],policy['baseline']],rtol=0,atol=1e-8)
        # On exact ties in the 14 middle samples, keep the best overall Q35, then nearest LOD.
        mid = max(ok,key=lambda w:(ok[w]['mid14'],ok[w]['q35'],ok[w]['lod0']))
        with_fast = score(chosen[0]+'F'+chosen[2:])
        with_pick = score(chosen[0]+'P'+chosen[2:])
        row = dict(material=material,seed=seed,choice=chosen,eligible=len(ok),mid_choice=mid,
                   best_q35_gain=max(v['q35'] for v in ok.values())-current['q35'],
                   best_lod0_gain=max(v['lod0'] for v in ok.values())-current['lod0'])
        for label,a,b in [('alc',current,base),('fast_F1',with_fast,with_pick),('focus',ok[mid],current)]:
            row.update({label+'_'+k:a[k]-b[k] for k in a})
        rows.append(row)
    return rows


def rebuild():
    p,raw,old = read()
    by,tables = records(raw,old)
    tables.update(timing(raw),validation=validation(raw),intervals=intervals(p,raw,old,by),
                  pilot=pilot(raw),layers=layer_choices(p,raw))
    return tables


def write_tables(folder,tables):
    folder.mkdir(parents=True,exist_ok=True)
    for name,rows in tables.items():
        with (folder/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            writer.writeheader()
            for row in rows:
                writer.writerow({k:format(v,'.10g') if isinstance(v,(float,np.floating)) else v
                                 for k,v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE)
    parser.add_argument('--tables-only',action='store_true')
    args = parser.parse_args()
    tables = rebuild()
    write_tables(args.out,tables)
    if not args.tables_only:
        from figures_lf2 import render
        render(args.out,tables)
    print('VERIFIED',RECEIPT)
    print('Rows', {k:len(v) for k,v in tables.items()})


if __name__=='__main__':
    main()
