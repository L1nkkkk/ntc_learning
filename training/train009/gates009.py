"""Select using validation only. Native data can veto the preselected recipe, never pick a new one."""
import numpy as np
from protocol009 import LIMITS, LONG, TAGS, PRIORITY, pairs, pc, require
from analysis import report008 as stats

ORIENT = np.array([1.,1.,1.,1.,-1.])


def key(tag,seed,name):
    return f'{tag}/{seed}/{name}'


def quality(rec):
    return stats.measures(stats.db(rec['mse']),rec['normal'])


def losses(p, rows, tag, getter):
    diff = [getter(rows[key(LONG,i,m)])-getter(rows[key(tag,i,m)]) for i,m in pairs(p)]
    return np.stack(diff)*ORIENT


def lock(p, models):
    rows = {}
    for tag in PRIORITY:
        dif = losses(p,models,tag,lambda r:quality(r['fit']['validation']))
        avg = dif.mean(0)
        rows[tag] = dict(loss=avg.tolist(),worst=dif.max(0).tolist(),passes=bool(np.all(avg<=LIMITS)))
    return dict(rows=rows,chosen=next((tag for tag in PRIORITY if rows[tag]['passes']),None))


def veto(p, chosen, native, smoke):
    if smoke:
        return dict(status='smoke_only',timed='random-lite')
    if chosen is None:
        return dict(status='validation_failed',timed=None)
    # One draw per material shared by both seeds and both methods. Never mix UV across LODs.
    draw = np.random.default_rng(p['boot_seed'])
    diffs = []
    for name in pc.MATERIALS:
        w = draw.multinomial(256,np.full(256,1/256),size=p['boot'])
        for seed in p['seeds']:
            a,b = [native[key(t,seed,name)]['regions'] for t in (LONG,chosen)]
            require(a['counts']==b['counts'],'Unpaired holdout regions')
            diffs.append((stats.bootstrap(a,w)-stats.bootstrap(b,w))*ORIENT)
    lo,hi = np.quantile(np.mean(diffs,0),[.025,.975],axis=0)
    def actual(r):
        lods = r['lods']
        return stats.measures([x['psnr_channel'] for x in lods],lods[0]['normal_ang_p95'])
    dif = losses(p,native,chosen,actual)
    passed = bool(np.all(hi<=LIMITS) and np.all(dif.mean(0)<=LIMITS))
    return dict(status='qualified' if passed else 'holdout_failed',timed=chosen if passed else None,
                mean=dif.mean(0).round(8).tolist(),lo=lo.round(8).tolist(),hi=hi.round(8).tolist())


def schedule(p, tag, smoke):
    if tag is None:
        return
    for r in range(p['timing_rounds']):
        for index,(seed,name) in enumerate(pairs(p)):
            if smoke and index!=0:
                continue
            order = [LONG,tag]
            if (r+index+seed)%2:
                order.reverse()
            for t in order:
                yield r,t,seed,name


def config(p, tag):
    if tag==LONG:
        return 'random','base',p['steps_long']
    require(tag in TAGS,'Unknown recipe')
    init,method = tag.split('-')
    return init,method,p['steps_short']
