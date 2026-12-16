"""Rebuild the paired EXP-018 tables and SVGs on CPU. Requires only pandas and NumPy."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from figures018 import draw

HERE = Path(__file__).resolve().parent
OUT = HERE/'analysis'
KEYS = ['material', 'arch', 'stage']
STAGES = ('float', 'u8', 'direct', 'rotate', 'refit', 'rotate_locked', 'qat_mid',
          'qat_all', 'pick_feature', 'pick_int', 'pick_cont', 'fit_base', 'fit_rotate', 'fit_pick')
SIZES = dict(models=84, quality=3444, pairs=1596, levels=1092, optimization=72)
ARCHES = ('B0', 'G2')
PROPERTIES = ('albedo', 'normal', 'roughness', 'height', 'ao', 'metalness')
CANDIDATES = ('fast', 'rotate', 'basic', 'slow', 'qat_all')
LODS = np.arange(41)/8


def check(ok, why):
    if not ok:
        raise ValueError(why)


def save(name, frame):
    frame.to_csv(OUT/(name+'.csv'), index=False, float_format='%.11g', lineterminator='\n')
    print(name, len(frame))
    return frame


def archive(folder, exp, tables):
    root = folder/'data'
    manifest, run = (json.loads((root/f).read_text(encoding='utf8')) for f in ('manifest.json', 'run.json'))
    for rec in (manifest, run):
        check(rec['experiment'] == exp and rec['smoke'] is False, 'Formal archive required')
    for file in ['run.json', *(t+'.csv' for t in tables)]:
        raw = (root/file).read_text(encoding='utf8').encode()
        check(sha256(raw).hexdigest() == manifest['sha256'][file], f'Changed {exp} {file}')
    data = {t:pd.read_csv(root/(t+'.csv'), float_precision='round_trip') for t in tables}
    check(all(len(df) == manifest['rows'][t] for t,df in data.items()), 'Manifest row counts')
    return run, data


def audit(run, data):
    prev, old = archive(HERE.parent/'exp016', 'EXP-016', ['models', 'quality'])
    m,q,p,l,o = (data[k] for k in SIZES)
    check({k:len(v) for k,v in data.items()} == SIZES, 'Unexpected design')
    names = list(run['materials'])
    check(len(names)==3 and set(names)==set(prev['materials']), 'Materials')
    check(run['protocol']['stages']==list(STAGES) and not run['gl']['software'], 'Protocol')
    for name, meta in run['materials'].items():
        check(all(meta[k]==prev['materials'][name][k] for k in ('test_sha256','tensor_sha256','maps')),
              'Changed EXP-016 input')
        check(set(meta['invocations'].values())=={run['invocation']}, 'Expected one invocation')
    models = m.set_index(KEYS, verify_integrity=True).sort_index()
    reference = old['models'].query("stage=='joint'").set_index(['material','arch','head'])
    for mat in names:
        for arch, head, size in [('B0','shared',109280), ('G2','rank2',87408)]:
            rows = models.loc[(mat,arch)]
            src = reference.loc[(mat,arch,head)]
            check(set(rows.index)==set(STAGES) and rows['head'].eq(head).all(), 'Model keys')
            check(rows.at['float','payload_hash']==src.pre_grid, 'Float grid changed')
            for key in ['payload_hash','decoder_hash','feature_bytes','params_bytes']:
                check(rows.at['refit',key]==src[key], f'EXP-016 changed {key}')
            check(rows.loc[rows.format=='bc7','feature_bytes'].eq(size).sum()==12, 'BC7 budget')
            for s,t in [('direct','refit'),('rotate','rotate_locked'),('refit','fit_base'),
                        ('rotate_locked','fit_rotate'),('pick_cont','fit_pick')]:
                check(rows.at[s,'payload_hash']==rows.at[t,'payload_hash'], 'Block identity')
            for group in [STAGES[:4],STAGES[4:11]]:
                check(rows.loc[list(group),'decoder_hash'].nunique()==1, 'Frozen weights')
    check(not q.duplicated(KEYS+['lod']).any() and q.groupby(KEYS).size().eq(41).sum()==84
          and set(q.lod)==set(LODS), 'LOD support')
    for prefix in ('','gl_'):
        xx = q.dropna(subset=[prefix+'mse'])
        check(len(xx)==(2952 if prefix else 3444), 'Coverage')
        check(np.allclose(xx[prefix+'psnr'], -10*np.log10(xx[prefix+'mse']), atol=1.e-9, rtol=0),
              'PSNR consistency')
    base = old['quality'].query("stage=='joint' and ((arch=='B0' and head=='shared') or (arch=='G2' and head=='rank2'))")
    replay = q[q.stage=='refit'].merge(base, on=['material','arch','lod'], validate='1:1')
    check(len(replay)==246 and replay.psnr_x.eq(replay.psnr_y).all(), 'EXP-016 PSNR replay')
    check(np.allclose(p.endpoint_mse, p.mean_mse+p.delta_error/4, atol=1.e-12, rtol=0), 'Pair identity')
    active = l.chain+l.level<6
    check(l.loc[~active & l.stage.isin(['qat_all','pick_cont','pick_int','pick_feature']),
                'blocks_changed'].eq(0).all(), 'Tail changed')
    check(l.loc[~(l.chain+l.level).isin([2,3]) & (l.stage=='qat_mid'),'blocks_changed'].eq(0).all(),
          'Mid-group isolation')
    check(o.loc[o.operation.str.startswith('pick_'),'after'].le(
          o.loc[o.operation.str.startswith('pick_'),'before']+1e-8).all(), 'Selection score')
    print('EXP-016 matches',len(replay),'| Max GL MAE, P99, abs dB, dispatch error',
          q.gl_mae.max(), q.gl_p99.max(), (q.gl_psnr-q.psnr).abs().max(), m.max_dispatch_error.max())


def pooled(df, columns, by):
    """Average within one material first. Missing attributes stay missing."""
    per = df.groupby(['material',*by], sort=False)[columns].mean().reset_index()
    avg = per.groupby(by, sort=False)[columns].mean().reset_index()
    avg.insert(0,'material','average')
    return pd.concat([per,avg],ignore_index=True)


def quality(q, m):
    frac = q.lod%1!=0
    masks = dict(lod0=q.lod==0, lod2=q.lod==2, lod2125=q.lod==2.125, lod225=q.lod==2.25,
                 lod3=q.lod==3, integer6=~frac, inner35=frac, within21=frac&(q.lod%2<1),
                 cross14=frac&(q.lod%2>1), mid14=frac&q.lod.between(1,3),
                 other21=frac&~q.lod.between(1,3), affected21=frac&q.lod.between(1,4),
                 outside14=frac&~q.lod.between(1,4), all41=q.lod>=0)
    indexed = q.set_index(KEYS)
    measures = {k:indexed.loc[sel.to_numpy()].groupby(level=KEYS,sort=False).psnr.mean()
                for k,sel in masks.items()}
    for k in ('mse','gl_psnr','normal_ang_mean','normal_ang_p95'):
        measures[k+'_inner35'] = q[frac].groupby(KEYS)[k].mean()
    # Evaluate the training objective on held-out UVs. Half-integer points only in term three.
    means = lambda mask:q[mask].groupby(KEYS).mse.mean()
    measures['objective_test'] = .2*means(q.lod==0)+.4*means(~frac)+.4*means(q.lod%1==.5)
    detail = pd.DataFrame(measures).reset_index().merge(
        m[KEYS+['feature_bytes','params_bytes','ubo_bytes','bpp']],on=KEYS,validate='1:1')
    res = pooled(detail,[c for c in detail if c not in KEYS],['stage','arch'])
    save('quality',res)
    wide = res.pivot(index=['material','stage'],columns='arch',values=list(masks))
    gap = wide.xs('B0',level='arch',axis=1)-wide.xs('G2',level='arch',axis=1)
    gap['other21_at_mid_parity'] = gap.other21*21/35
    # Changing only the predictions at 2 and 3 affects (1,2), (2,3), (3,4).
    gap['outside14_at_affected_parity'] = gap.outside14*14/35
    gap['affected21_max_gap_for_target'] = (.5*35-14*gap.outside14)/21
    check(np.allclose(gap.inner35, (14*gap.outside14+21*gap.affected21)/35), 'Coverage identity')
    gap['meets_both'] = (gap.lod0<.5)&(gap.inner35<.5)
    save('gaps',gap.reset_index())
    view = res.set_index(['material','stage','arch']).sort_index()
    primary = []
    for name in res.material.unique():
        x = view.loc[name]
        for region in ('lod0','lod2','inner35','all41'):
            b0,g0 = (x.at[('refit',a),region] for a in ARCHES)
            b1,g1 = (x.at[('fit_pick',a),region] for a in ARCHES)
            primary.append(dict(material=name,region=region,B0_refit=b0,G2_refit=g0,
                                B0_fit_pick=b1,G2_fit_pick=g1,G2_gain=g1-g0,B0_gain=b1-b0,
                                gap_old=b0-g0,gap_new=b1-g1,gap_change=(b1-g1)-(b0-g0),
                                old_B0_minus_new_G2=b0-g1))
    save('primary',pd.DataFrame(primary))
    avg = res[res.material=='average'].set_index(['stage','arch'])
    frontier = []
    for a in ARCHES:
        b = avg.xs(a,level='arch').loc[list(STAGES[2:])]
        for s,r in b.iterrows():
            dominates = ((b.lod0>=r.lod0)&(b.inner35>=r.inner35)&
                         ((b.lod0>r.lod0)|(b.inner35>r.inner35)))
            frontier.append(dict(arch=a,stage=s,lod0=r.lod0,inner35=r.inner35,
                                 dominated_by_count=int(dominates.sum()),frontier=not dominates.any()))
    save('frontier',pd.DataFrame(frontier))
    rows = []
    for before,after in [('float','u8'),('u8','direct'),('direct','refit'),('direct','rotate'),
                         ('refit','rotate_locked'),('refit','qat_mid'),('refit','qat_all'),
                         ('refit','fit_base'),('fit_base','fit_rotate'),('fit_base','fit_pick'),
                         ('pick_feature','pick_cont'),('pick_int','pick_cont'),('qat_all','pick_cont'),
                         ('pick_cont','fit_pick'),('qat_all','fit_pick'),('refit','fit_pick')]:
        for metric in ('lod0','lod2','inner35','all41'):
            b,g = (avg.at[(after,a),metric]-avg.at[(before,a),metric] for a in ARCHES)
            rows.append(dict(before=before,after=after,metric=metric,B0_gain=b,G2_gain=g,gap_change=b-g))
    save('contrasts',pd.DataFrame(rows))
    for arch in ARCHES:
        pairs = q[q.arch.eq(arch)].pivot(index=['material','lod'],columns='stage',values='psnr')
        d = pairs.fit_pick-pairs.refit
        print(arch,'improved',int((d>0).sum()),'of',len(d),'range',d.min(),d.max())
    return avg


def curves(q):
    paired = q.pivot(index=['stage','lod','material'],columns='arch',values=['psnr','mse'])
    paired.columns = ['_'.join(k) for k in paired.columns]
    paired['gap_db'] = paired.psnr_B0-paired.psnr_G2
    paired['extra_mse'] = paired.mse_G2-paired.mse_B0
    avg = paired.groupby(['stage','lod']).mean().reset_index()
    save('lod',avg)
    d = q[q.lod>0].copy()
    d['start'] = np.ceil(d.lod).astype(int)-1
    steps = d.groupby(KEYS+['start'],sort=False)[['step_gt_mse','step_error_mse']].sum()
    check(steps.step_gt_mse.gt(0).all(), 'A zero-energy span must be reported separately')
    steps['R'] = steps.step_error_mse/steps.step_gt_mse
    save('scale_response',pooled(steps.reset_index(),['R'],['stage','arch','start']))
    return avg


def errors(q,p,run):
    pairs = p[p.attribute=='all'].copy()
    pairs['quarter_delta'] = pairs.delta_error/4
    # Pool MSE, then take differences and ratios. Do not average percentages.
    avg = pairs.groupby(['stage','start','arch'])[['endpoint_mse','mean_mse','quarter_delta']].mean()
    diff = avg.xs('G2',level='arch')-avg.xs('B0',level='arch')
    diff['mean_share'] = diff.mean_mse/diff.endpoint_mse
    save('excess_by_pair',diff.reset_index())
    data = []
    for label,part in [('inner35',q[q.lod%1!=0]),('lod2',q[q.lod==2]),('lod0',q[q.lod==0])]:
        part = part.copy()
        total = 0
        for k in PROPERTIES:
            # Channel contributions sum to the MSE of this material; metalness is absent on two.
            weights = {mat:(meta['maps'][k][1]-meta['maps'][k][0])/meta['channels']
                       if k in meta['maps'] else 0 for mat,meta in run['materials'].items()}
            val = part[k+'_mse'].fillna(0)*part.material.map(weights)
            total = total+val
            data.append(part[KEYS].assign(region=label,attribute=k,psnr=part[k+'_psnr'],weighted_mse=val))
        check(np.allclose(total,part.mse,rtol=2e-6,atol=1e-10),'Channel MSE sum failed')
    save('attributes',pooled(pd.concat(data),['psnr','weighted_mse'],['stage','arch','region','attribute']))
    return diff


def blocks(l,o):
    active = l[(l.level+l.chain<6)&l.format.eq('bc7')].copy()
    active['texels'] = active.side**2
    active['sse'] = active.feature_mse*active.texels
    active['rotated'] = active[['rotation_1','rotation_2','rotation_3']].sum(axis=1)
    fields = ['texels','sse','blocks','blocks_changed','header_changed','rotated',
              'endpoints_changed_same_header','indices_changed_same_header']
    candidates = ['from_'+k for k in CANDIDATES]
    frame = active.groupby(['stage','arch'],sort=False)[fields+candidates].sum(min_count=1)
    frame['feature_mse'] = frame.pop('sse')/frame.texels
    picks = frame.loc[frame.index.get_level_values('stage').str.startswith('pick_')]
    check(picks[candidates].sum(axis=1).eq(picks.blocks).all(), 'Unaccounted selection')
    save('blocks',frame.reset_index())
    timing = o.groupby(['operation','arch'],sort=False)[['seconds','before','after']].mean()
    save('offline',timing.reset_index())
    for arch in ARCHES:
        t = timing.xs(arch,level='arch').seconds
        print(arch,'observed component sums, QAT / selected+refit',
              t.fast+t.qat_all,t[list(CANDIDATES)+['pick_cont','fit_pick']].sum())
    return frame


def main():
    run, data = archive(HERE,'EXP-018',SIZES)
    audit(run,data)
    OUT.mkdir(exist_ok=True)
    m,q,p,l,o = (data[k] for k in SIZES)
    scores = quality(q,m)
    lod = curves(q)
    excess = errors(q,p,run)
    usage = blocks(l,o)
    draw(OUT,scores,lod,excess,usage)


if __name__=='__main__':
    main()
