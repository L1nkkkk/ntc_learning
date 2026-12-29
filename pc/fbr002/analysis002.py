"""Paired comparisons and reproducible decisions for FBR-002."""
from itertools import product
import math
import statistics
import numpy as np
from dabc import PLAN, CODES, L, BYTES, CUT, require, signature, c, SOURCES

MATS=PLAN['materials']
SEEDS=PLAN['seeds']
ARMS=PLAN['arms']
BASE=PLAN['promote']['baseline']
NOMINEES=tuple(a+'.'+r for a in ARMS for r in PLAN['promote']['recipes'])
LABELS=tuple(f'{a}.{code}.{alpha}' for a,code,alpha in product(ARMS,CODES,(0,1)))
CASES=tuple(f'{m}-{s}' for m,s in product(MATS,SEEDS))
COLUMNS=['psnr','mse','normal_p95','roughness_rmse','color_rmse','metallic_rmse','ao_rmse']


def summarize(rows):
    data=np.asarray(rows,dtype=float)
    require(data.shape==(81,7) and np.isfinite(data).all() and (data>=0).all()
            and (data[:,2]<=180).all() and (data[:,3:]<=1.000001).all()
            and np.allclose(data[:,0],-10*np.log10(np.maximum(data[:,1],1e-12)),atol=1e-9,rtol=0),'bad LOD records')
    q=c.summary(data[:,:5],L)
    for k in range(10):
        q[f'i{k}']=float(data[8*k+1:8*k+8,0].mean())
    return q


def table(records,formal=True):
    if formal:
        require(set(records)==set(CASES),'case set')
    metrics={}
    for case,bank in records.items():
        if formal:
            require(set(bank)==set(LABELS),'arm set '+case)
        metrics[case]={key:summarize(rows) for key,rows in bank.items()}
        for key,v in bank.items():
            arm,code,bit=key.split('.')
            if bit=='1':
                require(v[48:]==bank[key[:-1]+'0'][48:],'feedback changed far scores '+key)
            require(v[56:]==bank[arm+'.D0.0'][56:],'change beyond F6 '+key)
    return metrics


def mean_dict(items):
    return {k:statistics.mean(v[k] for v in items) for k in items[0]}


def compare(t,label):
    raw={case:{k:v-values[BASE][k] for k,v in values[label].items()} for case,values in t.items()}
    by={m:mean_dict([raw[f'{m}-{s}'] for s in SEEDS]) for m in MATS}
    avg=mean_dict(list(by.values()))
    gates=PLAN['promote']
    floors=dict(avg,worst_mat_q35=min(v['q35'] for v in by.values()))
    ceiling=dict(avg,**{'worst_mat_'+k:max(v[k] for v in by.values()) for k in ('n0','nK')})
    failures=[k for k,x in gates['min_diff_db'].items() if floors[k]<x]
    failures.extend(k for k,x in gates['max_increase_deg'].items() if ceiling[k]>x)
    if sum(v['K']>0 for v in by.values())<gates['min_positive_materials_K']:
        failures.append('K_count')
    return dict(mean=avg,materials=by,pairs=raw,failures=failures)


def lock(t,bindings):
    candidates={tag:compare(t,tag) for tag in NOMINEES}
    valid=[k for k,row in candidates.items() if not row['failures']]
    chosen=min(valid,key=lambda k:(-candidates[k]['mean']['K'],-candidates[k]['mean']['q35'],k),default=BASE)
    return dict(candidate=chosen,passed=valid,candidates=candidates,bindings=bindings,
                validation=signature(t),rules=signature(PLAN))


def cluster(values):
    """Four correlated materials. Seeds and training arms are within-cluster replicates."""
    seed_mean={str(s):statistics.mean(values[f'{m}-{s}'] for m in MATS) for s in SEEDS}
    mat={m:statistics.mean(values[f'{m}-{s}'] for s in SEEDS) for m in MATS}
    loo={m:statistics.mean(v for k,v in mat.items() if k!=m) for m in MATS}
    sample=np.array(list(product(mat.values(),repeat=4))).mean(1)
    return dict(mean=statistics.mean(mat.values()),seeds=seed_mean,materials=mat,pairs=values,
                leave_out=loo,ci_descriptive=np.percentile(sample,[2.5,97.5]).tolist())


def effects(t):
    def by_arm(case,arm,metric,expr):
        def z(code,b=0):
            return t[case][f'{arm}.{code}.{b}'][metric]
        return expr(z)
    eq={
        'feedback':lambda z:((z('3T',1)-z('3T'))+(z('9T',1)-z('9T')))/2,
        'feedback_fast':lambda z:z('D0',1)-z('D0'),
        'feedback_GT':lambda z:z('GT',1)-z('GT'),
        'feedback_interaction':lambda z:z('9T',1)-z('9T')-z('3T',1)+z('3T'),
        'expand_T':lambda z:z('9T')-z('3T'),
        'expand_F':lambda z:z('9F')-z('3F'),
        'score_3':lambda z:z('3T')-z('3F'),
        'score_9':lambda z:z('9T')-z('9F'),
        'score_interaction':lambda z:z('9T')-z('3T')-z('9F')+z('3F'),
        'generation':lambda z:z('GT')-z('GF'),
        'gain_over_9T':lambda z:z('GT')-z('9T')}
    stats={}
    for name,func in eq.items():
        stats[name]={}
        for metric in ('K','q35','l0','n0','nK','before','after'):
            if name.startswith('feedback') and metric in ('K','nK','after'):
                continue
            arms={a:{k:by_arm(k,a,metric,func) for k in CASES} for a in ARMS}
            all_pairs={k:statistics.mean(v[k] for v in arms.values()) for k in CASES}
            stats[name][metric]=dict(arms={a:cluster(vals) for a,vals in arms.items()},**cluster(all_pairs))
    rules=PLAN['mechanism']
    def supported(d,tol):
        return (d['mean']>=tol and sum(v>0 for v in d['materials'].values())>=rules['min_positive_materials']
                and sum(v>0 for v in d['seeds'].values())>=rules['positive_seed_means'])
    return dict(effects=stats,
        generation=supported(stats['generation']['K'],rules['generation_L6_GT_minus_GF'])
                   and stats['gain_over_9T']['K']['mean']>rules['generation_L6_GT_minus_9T_strict'],
        feedback=supported(stats['feedback']['q35'],rules['feedback_q35_mean3T9T']))


def final(t,held,frozen):
    name=frozen['candidate']
    hn=compare(held,name)
    v,h=effects(t),effects(held)
    return dict(validation=v,hold=h,nominee=name,hold_check=hn,
        winner=name if name!=BASE and not hn['failures'] else BASE,
        mechanism={k:v[k] and h[k] for k in ('generation','feedback')})


def audit_export(key,entry,source):
    require(entry['float']==source['fit']['final'] and entry['identity']==source['fit']['identity'],'origin '+key)
    pl=entry['payloads']
    require(set(pl)=={f'{c}.{a}' for c,a in product(CODES,(0,1))},'payload keys')
    require(pl['D0.0']==source['D0'] and pl['3T.0']==source['D1'],'old export drift')
    stats=entry['search']
    require(stats['3T']['unique']==source['unique'] and stats['exact']['states']==math.prod(source['unique'])
            and stats['exact']['score']<=stats['3T']['score_after']+1e-12,'exact checks')
    for name in CODES:
        off=pl[name+'.0']
        on=pl[name+'.1']
        for q in (off,on):
            require(q['size']==BYTES and q['head']==source['D0']['head'] and len(q['levels'])==11
                    and q['levels'][6]==stats[name]['sha'] and q['levels'][7:]==source['D0']['levels'][7:]
                    and len(q['sha'])==64 and all(len(h)==64 for h in q['levels']),'layout '+name)
        require(off['levels'][:6]==source['D0']['levels'][:6],'changed background')
        if name!='D0':
            row=stats[name]
            require(row['replay_max']<1e-9 and len(row['chosen'])==len(row['unique'])==16,'scan')
            if name in ('3T','9T','GF','GT'):
                require(row['score_after']<=row['score_before']+1e-13,'acceptance')
        md=entry['feedback'][name]
        require(np.shape(md['clip'])==(6,4) and (md['rho'] is None or 0<=md['rho']<1.000001)
                and set(md['diagnostic'])=={'center','clip','u8','bc7'},'diagnostic '+name)
        for step in md['diagnostic'].values():
            require(all(np.shape(step[k])==(8,3) for k in ('raw','post')),'diagnostic shape')
    for name in ('GF','GT'):
        require(len(stats[name]['slots'])==len(stats[name]['modes'])==16,'proposal count')
        for rounds,mode in zip(stats[name]['slots'],stats[name]['modes']):
            cap=33 if mode==7 else 17 if mode in (4,5,6) else 1
            require(len(rounds)==2 and all(n==cap and 1<=a<=n and 0<=k<n for n,a,k in rounds),'search budget')
    require(stats['GT']['modes']==stats['GF']['modes'],'unmatched parent')
    require(len(entry['paired_cost'])==3 and all(row['round']==i and
        row['order']==(['GT','GF'] if i%2 else ['GF','GT']) and
        row['GT']>0 and row['GF']>0 for i,row in enumerate(entry['paired_cost'])),'CPU timings')
