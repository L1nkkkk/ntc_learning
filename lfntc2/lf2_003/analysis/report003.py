"""Read-only LF2-003 result analysis. All native scores are recomputed from Godot MSEs."""
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP.parents[1]/'training/train008/analysis'))
from report008 import digest, regional_p95

RECEIPT = 'e8ee2579f320b9a507df0b580dcd4991de7ecaa5c3cf4c7f5ecbea58fda70245'
PREV = '777da688903ef45e5259f6967542ad4142fd4f07d05e55fd6ed2077f9d3eb2ec'
MATERIALS = ('weave','column','floor','crest')
STARTS = ('s0','s1500','s3000','s6000')
JOINT = ('joint','delta','self','base_t','large_t')
LABELS = tuple(a+'-'+s for a in STARTS+JOINT for s in ('pick','alc'))+('b0',)
WIN, BASE, LAST = 'joint-alc', 's0-alc', 's6000-alc'
PAIRS = [(WIN,'b0'),(BASE,'b0'),(LAST,BASE),(LAST,'b0'),(WIN,LAST),
         ('delta-alc',WIN),('self-alc','delta-alc'),('base_t-alc','delta-alc'),
         ('large_t-alc','delta-alc'),('self-alc',WIN),('base_t-alc',WIN),
         ('large_t-alc',WIN),('large_t-alc','base_t-alc')]
PROPS = dict(albedo=3,normal=3,roughness=1,metalness=1,ao=1)
I = np.arange(41)
INTERIOR = I%8!=0
MID = INTERIOR & (I>8) & (I<24)
KEYS = ('q35','lod0','lod2','mid14','far14','normal_p95')
SPANS = tuple('span'+str(i) for i in range(5))


def require(ok,message):
    if not ok:
        raise ValueError(message)


def archive(folder, receipt):
    man,raw = [json.loads((folder/'data'/name).read_text(encoding='utf8'))
               for name in ('manifest.json','raw.json')]
    require(digest(man)==receipt and digest(raw)==man['raw'],'Archive differs from signed-off measurements')
    return man,raw


def db(mse):
    v = np.asarray(mse,dtype='f8')
    require(v.shape[-1:]==(41,) and np.isfinite(v).all() and v.min()>=0 and v.max()<=1,
            'Expected 41 finite MSEs')
    return -10*np.log10(np.maximum(v,1e-12))


def features(x,p95):
    return np.stack((x[...,INTERIOR].mean(-1),x[...,0],x[...,16],x[...,MID].mean(-1),
                     x[...,INTERIOR & (I>24)].mean(-1),p95),axis=-1)


def scores(mse,p95):
    m = np.asarray(mse)
    d = db(m)
    return dict(**dict(zip(KEYS,features(d,p95))), **dict(zip(SPANS,d[INTERIOR].reshape(5,7).mean(1))),
                int6=d[::8].mean(),mse35=m[INTERIOR].mean(),l11=.2*m[0]+.4*m[::8].mean()+.4*m[4::8].mean())


def values(row):
    return scores([v['mse_channel'] for v in row['lods']],row['lods'][0]['normal_ang_p95'])


def regional(record,draws):
    r = record['regions']
    counts = np.asarray(r['counts'])
    sums = np.asarray(r['mse_sums'])
    require(counts.shape==(256,) and (counts==16).all() and sums.shape==(41,256)
            and len(r['angles'])==4096,'Unpaired regional records')
    w = np.vstack((np.ones(256,dtype=int),draws))
    samples = db((w@sums.T)/(w@counts)[:,None])
    estimates = features(samples,regional_p95(r['angles'],counts,w))
    direct = values(record)
    require(np.allclose(estimates[0],[direct[k] for k in KEYS],rtol=0,atol=3e-5),'Region mismatch')
    return estimates[1:]


def intervals(native,recipe):
    # Each material gets its own draws. All LODs and all methods share those draws.
    rng = np.random.default_rng(recipe['boot_seed'])
    sims, actual = {},{}
    for name in MATERIALS:
        draws = rng.multinomial(256,np.full(256,1/256),size=recipe['boot'])
        for label in sorted(set(x for pair in PAIRS for x in pair)):
            row = native[name][label]
            sims[name,label] = regional(row,draws)
            v = values(row)
            actual[name,label] = np.asarray([v[k] for k in KEYS])
    for a,b in PAIRS:
        cases = np.stack([actual[n,a]-actual[n,b] for n in MATERIALS])
        samples = np.stack([sims[n,a]-sims[n,b] for n in MATERIALS])
        groups = [('mean',cases.mean(0),samples.mean(0))]
        if (a,b)==(WIN,'b0'):
            groups.extend(zip(MATERIALS,cases,samples))
        for name,point,replicas in groups:
            lo,hi = np.quantile(replicas,[.025,.975],axis=0)
            for i,metric in enumerate(KEYS):
                yield dict(material=name,arm=a,reference=b,metric=metric,change=point[i],lo=lo[i],hi=hi[i])


def crosscheck(raw):
    # Independent evidence that the historical starting point and the new B0 match.
    _,old = archive(EXP.parent/'lf2_001',PREV)
    for n in MATERIALS:
        b0 = raw['training'][n]['b0']
        baseline = old['history']['rows']['b0/0/'+n]
        require(b0['model']['id']==baseline['model']['id'] and b0['model']['tail_hash']==baseline['model']['tail_hash']
                and b0['inputs']['pools']==baseline['pools'],'Different B0 codec or input pools')
        for prev,mode in [('base','pick'),('alc','alc')]:
            x = raw['training'][n]['s0']['outputs'][mode]
            y = old['training']['main/0/'+n]['outputs'][prev]
            u,v = x['model'],y['model']
            changed = [i for i,(a,b) in enumerate(zip(u['layers'],v['layers'])) if a!=b]
            require(u['source']==v['source'] and u['weights']==v['weights'] and u['tail_hash']==v['tail_hash']
                    and changed==[6,7,8] and x['final']['q35']==y['fit']['validation']['q35'],
                    'Historical XR2 mismatch')


def validation(n,cases,rows):
    for arm in STARTS+JOINT:
        x = cases[arm]
        events = dict(x['diagnostics'])
        for mode,out in x['outputs'].items():
            for key in ('selected','final'):
                events[mode+'_'+key] = out[key]
        for phase,obs in events.items():
            v = scores(obs['mse'],obs['normal'])
            require(abs(v['q35']-obs['q35'])<1e-8,'Bad validation curve')
            rows.append(dict(material=n,arm=arm,phase=phase,**v))
    b = cases['b0']['details']
    # The historical B0 path records normal angle only for the final fitted head.
    for tag,phase in [('float','fp32'),('fast','fast'),('qat','direct'),
                      ('pick','pick_selected'),('final','final')]:
        v = scores(b['mse'][tag],b['normal'] if tag=='final' else np.nan)
        if tag!='final':
            v['normal_p95'] = ''
        rows.append(dict(material=n,arm='b0',phase=phase,**v))


def costs(n,raw,two,tables):
    ref = raw['refs'][n]
    for arm,row in raw['training'][n].items():
        ts = row['seconds']
        if arm=='b0':
            add = {'warm_s':ts['train'],'extra_s':0.,'teacher_train_s':0.,'ALC_path_s':'',
                   'b0_codec_export_s':ts['codec']+ts['export']}
        else:
            start = int(row['start'][1:])
            prior = two['main'][n]['models']['xr2']['trace']
            extra = sum(t['seconds'] for t in prior if t['step']<=start)
            # Single ALC output reuses block selection but skips the pick-only refit and export.
            path = sum(t for k,t in ts.items() if k not in ('refit_pick','export_pick'))
            taught = ref['seconds'][{'base_t':'base','large_t':'large'}[arm]] if arm.endswith('_t') else 0.
            add = dict(warm_s=ref['seconds']['warm'],extra_s=extra,teacher_train_s=taught,
                       ALC_path_s=path,b0_codec_export_s='')
        trace = row.get('trace') or {}
        tables['costs'].append(dict(material=n,arm=arm,**add,
            allocated_MiB=row['memory']['allocated']/2**20,recorded_s=sum(ts.values()),
            candidates_s=ts.get('candidates',''),qat_s=ts.get('qat',''),load_s=trace.get('load_s',''),
            query_s=trace.get('query_s',''),select_s=ts.get('select',''),
            layers_s=sum(ts[k] for k in ('dense','rotate','alc')) if arm!='b0' else '',
            refit_alc_s=ts.get('refit_alc',''),export_alc_s=ts.get('export_alc','')))
        if trace:
            for (step,loss),res in zip(trace['trace'],trace['residuals'],strict=True):
                student,teacher = res['student'],res['teacher']
                # Effective-target shift of the auxiliary loss, NOT of the whole gradient.
                ratio = trace['mix']*np.sqrt(teacher/student) if teacher is not None else 0.
                tables['signal'].append(dict(material=n,arm=arm,step=step,loss=loss,
                    student_delta_mse=student,teacher_delta_mse=teacher,relative_target_shift=ratio))


def measured(n,label,row,tables):
    obs = row['lods']
    v = values(row)
    require(all(z['lod']==i/8 and abs(db_one-z['psnr_channel'])<1.e-5
            for i,(z,db_one) in enumerate(zip(obs,db([z['mse_channel'] for z in obs]),strict=True))),
            'Incorrect PSNR or LOD')
    errors = np.asarray([[z[k+'_mse'] for k in PROPS] for z in obs])
    combined = errors@np.asarray(list(PROPS.values()))/9
    require(np.allclose(combined,[z['mse_channel'] for z in obs],rtol=1e-5,atol=1e-10),
            'Attribute decomposition failed')
    if label in ('b0',WIN):
        for group,idx in [('q35',INTERIOR),('lod0',I==0),('lod2',I==16),('mid14',MID)]:
            m = errors[idx].mean(0)
            tables['attributes'].append(dict(material=n,model=label,band=group,mse9=combined[idx].mean(),
                **dict(zip(PROPS,m)),albedo_linear=np.mean([z['albedo_linear_mse'] for z in np.asarray(obs)[idx]])))
    return v


def build():
    m,r = archive(EXP,RECEIPT)
    _,two = archive(EXP.parent/'lf2_002',m['run']['previous'])
    crosscheck(r)
    native,training = r['native'],r['training']
    require({k:v['chosen'] for k,v in r['decision'].items()}==
            dict(all='joint',teacher='base_t',truth='joint',start='s6000'),'Unexpected preselection')
    tables = {k:[] for k in ('native','summary','lods','attributes','validation','costs','signal','paired')}
    for n in MATERIALS:
        require(set(native[n])==set(LABELS),'Expected 19 products per material')
        cases = training[n]
        require(all(cases[a]['inputs']==cases['b0']['inputs'] for a in STARTS+JOINT),
                'Expected matched validation, holdout and training pools')
        validation(n,cases,tables['validation'])
        costs(n,r,two,tables)
        for label in LABELS:
            row = native[n][label]
            if label=='b0':
                model,policy = cases['b0']['model'],''
            else:
                arm,mode = label.split('-')
                model = cases[arm]['outputs'][mode]['model']
                policy = cases[arm]['alc']['policy']['choice'] if mode=='alc' else 'PPPPPP'
            require(row['model']==model['id'] and model['total']==(1756026 if label=='b0' else 1407132),
                    'Readback or budget mismatch')
            tables['native'].append(dict(material=n,model=label,bytes=model['total'],layers=policy,
                **measured(n,label,row,tables),max_mae=max(z['mae'] for z in row['lods']),
                max_p99=max(z['p99'] for z in row['lods']),seam_mae=max(z[0] for z in row['seams']),
                seam_p99=max(z[1] for z in row['seams']),id=model['id']))
        for i in I:
            points = {k:native[n][k]['lods'][i]['psnr_channel'] for k in ('b0',BASE,LAST,'joint-pick',WIN)}
            tables['lods'].append(dict(material=n,lod=i/8,**points,change=points[WIN]-points['b0']))
    for label in LABELS:
        group = [r for r in tables['native'] if r['model']==label]
        keys = (*KEYS,*SPANS,'int6','mse35','l11')
        tables['summary'].append(dict(model=label,bytes=group[0]['bytes'],
            **{k:mean(r[k] for r in group) for k in keys}))
    tables['paired'] = list(intervals(native,m['run']['recipe']))
    return tables


def export(out,tables):
    for key,table in tables.items():
        with (out/(key+'.csv')).open('w',encoding='utf8',newline='') as f:
            wr = csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n')
            wr.writeheader()
            for row in table:
                wr.writerow({k:f'{v:.10g}' if isinstance(v,(float,np.floating)) else v
                             for k,v in row.items()})


def describe(tables):
    costs = tables['costs']
    for v in tables['summary']:
        print(v['model'],*(f'{k}={v[k]:.5f}' for k in KEYS))
    for a in ('s0','s1500','s3000','s6000',*JOINT,'b0'):
        g = [x for x in costs if x['arm']==a]
        print(a,'component means in seconds', {k:round(mean(x[k] for x in g),3) for k in
              ('warm_s','extra_s','teacher_train_s','ALC_path_s','b0_codec_export_s','qat_s','load_s','query_s')
              if g[0][k]!=''})
    for key in ('self','base_t','large_t'):
        ratios = [x['relative_target_shift'] for x in tables['signal'] if x['arm']==key]
        print(key,'min, mean, max relative shift',np.round([min(ratios),mean(ratios),max(ratios)],5))
    print('Total of recorded stages (s)',sum(x['recorded_s'] for x in costs))
    ts = archive(EXP,RECEIPT)[1]['telemetry']['samples']
    print('Telemetry count, span (s), median GPU %, peak MiB and C',len(ts),ts[-1][0]-ts[0][0],
          median(x[2] for x in ts),max(x[3] for x in ts),max(x[6] for x in ts))


if __name__=='__main__':
    from figures003 import render
    tables = build()
    export(HERE,tables)
    render(HERE,tables)
    describe(tables)
