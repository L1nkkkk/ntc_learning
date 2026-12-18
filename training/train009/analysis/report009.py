"""Rebuild TRAIN-009 tables from immutable archives. No CUDA, weights or Godot required."""
from itertools import product
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'train008/analysis'))
import report008 as stats

DATA = HERE.parent/'data'
RECEIPT = '783078edf05de15bef251f7ff3bcee24a88685f2ebd4d60929f1b271bfdae99a'
MATS = ('floor','weave','column','crest')  # Original order of the 4 x 7 mask bins.
DRAW_ORDER = ('column','floor','weave','crest')  # pc.MATERIALS in the formal veto.
PAIRS = [(i,m) for i in (0,1) for m in MATS]
INIT = ('random','pca')
METHODS = ('base','rotate','alc','lite')
TAGS = ('long',)+tuple(a+'-'+m for a in INIT for m in METHODS)
METRICS = stats.METRICS
# All exported differences are candidate minus comparator. Only a larger angle is worse.
SIGN = np.array([1.,1.,1.,1.,-1.])
LIMITS = np.array([.044,.10,.10,.10,.20])
PROPS = dict(albedo=3, normal=3, roughness=1, metalness=1, ao=1)
BINS = ('0-1','1-2','2-3','3-4','4-5','5-6','6+')
MENU = ('PT','PF','PQ','PQ','PQ','PQ')


def key(t,i,m):
    return f'{t}/{i}/{m}'


def load():
    meta,raw = [json.loads((DATA/(f+'.json')).read_text(encoding='utf8')) for f in ('manifest','raw')]
    if stats.digest(meta)!=RECEIPT or stats.digest(raw)!=meta['raw'] or meta['run']['smoke']:
        raise ValueError('Expected the verified TRAIN-009 archive at 093f53b')
    p = meta['run']['recipe']
    if list(LIMITS)!=p['limits'] or raw['lock']['chosen'] is not None or any(raw['timing'].values()):
        raise ValueError('Unexpected protocol or timing queue')
    return p,raw


def score(x):
    return stats.measures(stats.db(x['mse']),x['normal'])


def measures(raw):
    val,native,rows,lods,props = [],[],[],[],[]
    for tag in TAGS:
        v,g = [],[]
        for seed,name in PAIRS:
            k = key(tag,seed,name)
            obj = raw['models'][k]
            native_row = raw['native'][k]
            line = native_row['lods']
            v.append(score(obj['fit']['validation']))
            g.append(stats.measures([x['psnr_channel'] for x in line],line[0]['normal_ang_p95']))
            common = dict(tag=tag,seed=seed,material=name)
            rows.append(dict(**common,**stats.named(g[-1]),**{'val_'+n:x for n,x in stats.named(v[-1]).items()},
                             total=obj['model']['total'],model_id=obj['model']['id']))
            for j,x in enumerate(line):
                lods.append(dict(**common,lod=j/8,native=x['psnr_channel'],
                                 validation=stats.db(obj['fit']['validation']['mse'][j]),
                                 normal_p95=x['normal_ang_p95'],mae=x['mae'],p99=x['p99']))
            # Raw sRGB albedo, three encoded normal components and three scalar channels.
            parts = {n:line[0][n+'_mse']*c/9 for n,c in PROPS.items()}
            if not np.isclose(sum(parts.values()),line[0]['mse_channel'],rtol=2e-6,atol=1e-11):
                raise ValueError('Channel accounting '+k)
            props.append(dict(**common,**parts,mse=line[0]['mse_channel']))
        val.append(v)
        native.append(g)
    return np.array(val).reshape(9,2,4,5),np.array(native).reshape(9,2,4,5),rows,lods,props


def audit(raw,val):
    _,old = stats.read()
    if raw['controls']!=old['controls'] or raw['coverage']!=old['coverage']:
        raise ValueError('Different controls')
    checks = []
    for cur,prev in [('long','impl'),('random-base','short')]:
        for seed,name in PAIRS:
            a,b = key(cur,seed,name),key(prev,seed,name)
            u,v = raw['models'][a]['model'],old['models'][b]
            equal = {t:u[t]==v['model'][t] for t in ('id','layers','source','tail_hash','weights')}
            equal['gpu_values'] = raw['native'][a]['values']==v['native']['values']
            if not all(equal.values()):
                raise ValueError('Cross-run mismatch '+a)
            checks.append(dict(now=a,previous=b,**equal))
    for i,tag in enumerate(TAGS[1:],1):
        actual = raw['lock']['rows'][tag]
        loss = (val[0]-val[i])*SIGN
        np.testing.assert_allclose(loss.mean((0,1)),actual['loss'],atol=1e-9)
        np.testing.assert_allclose(loss.max((0,1)),actual['worst'],atol=1e-9)
        if bool(np.all(loss.mean((0,1))<=LIMITS)) != actual['passes']:
            raise ValueError('Eligibility '+tag)
    return checks


def draws(raw,p):
    """Compute the block bootstrap only once per model. Preserve the two-seed pairing."""
    rng = np.random.default_rng(p['boot_seed'])
    out = np.empty((9,4,p['boot'],5))
    for m in DRAW_ORDER:
        w = rng.multinomial(256,np.full(256,1/256),size=p['boot'])
        counts = raw['native'][key('long',0,m)]['regions']['counts']
        for j,t in enumerate(TAGS):
            pair = []
            for seed in [0,1]:
                reg = raw['native'][key(t,seed,m)]['regions']
                if reg['counts']!=counts:
                    raise ValueError('Unpaired spatial regions')
                pair.append(stats.bootstrap(reg,w))
            out[j,MATS.index(m)] = np.mean(pair,0)
    return out


def paired(val,native,boot):
    rows = []
    tests = [(t,'long') for t in TAGS[1:]]
    tests += [(a+'-'+t,a+'-base') for a in INIT for t in METHODS[1:]]
    tests += [('random-alc','random-lite'),('random-alc','random-rotate')]
    for x,y in tests:
        i,j = TAGS.index(x),TAGS.index(y)
        for material,ix in [('all',slice(None))]+[(m,slice(k,k+1)) for k,m in enumerate(MATS)]:
            v = (val[i]-val[j])[:,ix].mean((0,1))
            n = (native[i]-native[j])[:,ix].reshape(-1,5)
            samples = (boot[i]-boot[j])[ix].mean(0)
            lo,hi = np.quantile(samples,[.025,.975],axis=0)
            for k,metric in enumerate(METRICS):
                rows.append(dict(candidate=x,reference=y,material=material,metric=metric,
                                 validation=v[k],native=n[:,k].mean(),low=lo[k],high=hi[k],
                                 improved=int((n[:,k]*SIGN[k]>0).sum()),pairs=len(n),
                                 min_delta=n[:,k].min(),max_delta=n[:,k].max()))
    return rows


def passes(delta):
    return (delta*SIGN>=-LIMITS).all(-1)


def mixtures(val,native,boot):
    """Post hoc only. One pick per material for BOTH seeds. Never rank by the native set."""
    choices = np.array(list(product(range(1,9),repeat=4)))
    ids = np.arange(4)
    def delta(x):
        return (x-x[0]).transpose(0,2,1,3)[choices,ids].mean(1)
    v = delta(val)
    ok = passes(v.mean(1))
    g = delta(native)
    # Avoid any holdout search. Describe all validation survivors, in lexical index order.
    details = []
    for k in np.flatnonzero(ok):
        idx = choices[k]
        b = (boot-boot[0])[idx,ids].mean(0)
        lower,upper = np.quantile(b,[.025,.975],axis=0)
        worst = np.where(SIGN>0,lower,upper)
        row = dict(zip(MATS,[TAGS[j] for j in idx]))
        row.update(both_seeds=bool(passes(v[k]).all()),native_mean=bool(passes(g[k].mean(0))),
                   native_bounds=bool(passes(worst)),per_material=int(passes((val-val[0]).mean(1)[idx,ids]).sum()))
        for name,x in [('val',v[k].mean(0)),('native',g[k].mean(0)),('adverse95',worst)]:
            row.update({name+'_'+n:a for n,a in stats.named(x).items()})
        details.append(row)
    summary = []
    for name,keep in [('random',np.all(choices<=4,1)),('all',np.ones(len(ok),bool)),
                      ('lite',np.all(choices%4==0,1))]:
        ids = keep & ok
        summary.append(dict(family=name,examined=int(keep.sum()),validation=int(ids.sum()),
                            both_seeds=int((ids & passes(v).all(1)).sum()),
                            native_mean=int((ids & passes(g.mean(1))).sum()),
                            native_bounds=sum(int(row['native_bounds']) for i,row in zip(np.flatnonzero(ok),details)
                                              if ids[i]),
                            best_val_lod0=v[keep].mean(1)[:,1].max()))
    return summary,details


def calibration(a,w):
    # This is the exact pre-refit calibration objective, never the holdout or the refit.
    q = np.mean([t[w[max(0,i-1):i+2]] for i,t in enumerate(a['terms'])])
    near,ang = a['near'][w[:2]]
    return np.array([q,near,ang,q+.25*near])


def layers(raw):
    all_words = [''.join(w) for w in product(*MENU)]
    rows = []
    for start in INIT:
        for seed,name in PAIRS:
            k = key(start,seed,name)
            c = raw['runs'][k]['codec']
            cov,a = c['coverage'],c['alc']
            pol = a['policy']
            choice = pol['choice']
            base = calibration(a,'PPPPPP')
            def valid(w):
                _,q,n,_ = calibration(a,w)
                return base[1]-q<=.05 and n-base[2]<=.1
            eligible = np.array([calibration(a,w) for w in all_words if valid(w)])
            win = calibration(a,choice)
            if not valid(choice) or len(eligible)!=pol['allowed']:
                raise ValueError('Calibration guard')
            np.testing.assert_allclose([win[3],pol['best'],pol['baseline']],
                                       [eligible[:,3].max(),eligible[:,3].max(),base[3]],atol=1e-8)
            before = score(raw['models'][key(start+'-base',seed,name)]['fit']['before'])
            row = dict(start=start,seed=seed,material=name,choice=choice,greedy=pol['greedy'],
                       objective_gain=pol['best']-pol['greedy_score'],eligible=len(eligible),
                       potential_lod0=eligible[:,1].max()-win[1],touched=cov['touched'],total=cov['total'],
                       dense_rotate=c['dense']['rotate'],changed=cov['changed'])
            for arm,word in [('F0','TPPPPP'),('F1','PFPPPP'),('both','TFPPPP'),('selected',choice)]:
                diff = calibration(a,word)-base
                row.update({arm+'_'+k:v for k,v in zip(('q35','lod0','p95','obj'),diff)})
            # Counterfactual at the selected settings for the other five layers.
            keep = choice[0]+'P'+choice[2:]
            swap = choice[0]+'F'+choice[2:]
            row['fixed_F1_lod0'] = calibration(a,swap)[1]-calibration(a,keep)[1]
            for i,term in enumerate(a['terms']):
                section = slice(max(i-1,0),i+2)
                row['fixed_F1_span'+str(i)] = term[swap[section]]-term[keep[section]]
            for part in ('seen','miss'):
                row[part+'_rotate_lod0'] = score(cov['curves'][part])[1]-before[1]
            rows.append(row)
    return rows


def stage_tables(raw):
    rows,clocks = [],[]
    for init in (*INIT,'long'):
        for seed,name in PAIRS:
            run = raw['runs'][key(init,seed,name)]
            c = run['codec']
            sec = c['seconds']
            common = dict(start=init,seed=seed,material=name)
            def emit(stage,x):
                rows.append(dict(**common,stage=stage,**stats.named(score(x))))
            emit('float',run['before'])
            for kind in ('fast','qat'):
                emit(kind,c['curves'][kind])
            for method in (('base',) if init=='long' else METHODS):
                t = 'long' if init=='long' else init+'-'+method
                rec = raw['models'][key(t,seed,name)]['fit']
                emit(method+'_before',rec['before'])
                emit(method+'_after',rec['validation'])
            # Sum recorded sub-stages only. No end-to-end timer was run in this archive.
            ticks = run['trace']
            data = dict(**common,init_s=ticks[0]['init_s'],joint_s=sum(x['seconds'] for x in ticks[1:]),
                        extra_s=ticks[-1]['seconds'] if init=='long' else 0,
                        joint_peak_B=max(x['memory']['allocated'] for x in ticks[1:]),
                        shared_peak_B=run['peak']['allocated'],shared_reserved_B=run['peak']['reserved'],
                        **{n+'_s':x for n,x in sec.items()})
            for method in (('base',) if init=='long' else METHODS):
                paths = ['candidates','qat','pick']
                if method in ('rotate','alc'):
                    paths += ['rotate']
                if method=='alc':
                    paths += ['dense','calibration','layers']
                if method=='lite':
                    paths = ['lite_encode','lite_qat']
                data[method+'_sum_s'] = sum(sec[n] for n in paths+['refit_'+method])
            clocks.append(data)
    return rows,clocks


def regions(raw):
    """Per-bin contribution to the exact frame-equal route MSE. Zero background is excluded."""
    rows = []
    for tag,replay in raw['replays'].items():
        for view,frames in replay['frames'].items():
            sse = np.array([f['sse'] for f in frames],float)
            pix = np.array(raw['coverage'][view],float)
            den = pix[:,1:].sum(1)
            if np.any(sse[:,0]) or np.any(den<=0):
                raise ValueError('Invalid ROI '+view)
            contribution = (sse[:,1:]/den[:,None]/(3*255**2)).mean(0)
            fraction = (pix[:,1:]/den[:,None]).mean(0)
            for j,(mat,interval) in enumerate(product(MATS,BINS)):
                rows.append(dict(tag=tag,view=view,material=mat,interval=interval,
                                 pixels=int(pix[:,j+1].sum()),fraction=fraction[j],mse=contribution[j]))
    return rows


def build(out):
    p,raw = load()
    val,native,models,lods,props = measures(raw)
    matches = audit(raw,val)
    boot = draws(raw,p)
    search,detail = mixtures(val,native,boot)
    phases,clocks = stage_tables(raw)
    views,frames = stats.scenes(raw)
    tables = dict(models=models,paired=paired(val,native,boot),stages=phases,components=clocks,
                  layers=layers(raw),near=props,lods=lods,identity=matches,views=views,frames=frames,
                  regions=regions(raw),search=search,mixtures=detail)
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in tables.items():
        stats.write(out/(name+'.csv'),rows)
        print(name,len(rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE)
    build(parser.parse_args().out)
