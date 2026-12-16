"""Reproduce EXP-019B analysis with only NumPy, pandas and the archived PC results."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from figures019b import draw

HERE = Path(__file__).resolve().parent
OUT = HERE/'analysis'
# Reuse the same reader and definitions of matched ratios/quartiles as EXP-019A.
sys.path[:0] = [str(HERE.parent), str(HERE.parent/'exp019a')]
from exp019a.analyze import archive, check, paired, quartiles

B, H, D, R = 'B0_shared', 'G2_shared', 'G2_direct6', 'rank2'
G, S, L, T = 'group_rank2', 'switch_vec4', 'level_rank2', 'group_twice'
BASE = [B, H, D, R, S]
NEW = [G, L, T]
MODEL = ['material', 'variant']
BLOCK = ['material', 'suite']
ROUND = ['scene', *BLOCK, 'repeat']
BUDGET = .1


def save(name, frame):
    frame.to_csv(OUT/(name+'.csv'), index=False, float_format='%.11g', lineterminator='\n')
    print(name, len(frame))
    return frame


def audit(run, data, previous, prior):
    m, q, d, z, t = (data[k] for k in ('models','quality','dispatch','bounds','timings'))
    check([len(df) for df in (m,q,d,z,t)]==[24,984,240,180,11520], 'Study size')
    check(run['gl']['preflight']==32 and not run['gl']['software'] and
          run['session016']==previous['session016'], 'GPU or session')
    check(set(run['materials'])==set(previous['materials'])==set(t.material), 'Materials')
    for name, meta in run['materials'].items():
        check(meta['invocation']==run['invocation'], 'Revisit aggregation across invocations')
        check(all(meta[k]==previous['materials'][name][k] for k in
                  ('channels','tensor_sha256','test_sha256','sources')), 'Input identity: '+name)
    models = prior['models'].set_index(MODEL,verify_integrity=True)
    for (mat,label), row in m.set_index(MODEL,verify_integrity=True).iterrows():
        ref = models.loc[mat,R if label in NEW else label]
        check(row.equals(ref), f'EXP-019A model or UBO mismatch {mat}/{label}')
    check(set(q.lod)==set(np.arange(41)/8) and not q.duplicated(MODEL+['lod']).any()
          and q.groupby(MODEL).size().eq(41).all(), 'Bad quality sweep')
    common = q.merge(prior['quality'],on=MODEL+['lod'],validate='1:1')
    check(len(common)==615, 'Missing historical references')
    for key in ['psnr','gl_psnr']:
        peak = (common[key+'_x']-common[key+'_y']).abs().max()
        check(peak < 1e-8, 'Review reference drift')
        print('EXP-019A peak difference',key,peak)
    for key in ['', 'gl_']:
        check(np.allclose(q[key+'psnr'],-10*np.log10(q[key+'mse']),atol=1e-9,rtol=0),'Bad PSNR')
    check(not z.duplicated(MODEL+['lod']).any() and set(z.lod)==set(run['protocol']['offgrid_lods'])
          and z.uvs.eq(512).all() and z.groupby(MODEL).size().eq(15).all(), 'Off-grid checks')
    check(not d.duplicated(MODEL+['scene']).any() and d.groupby(MODEL).size().eq(10).all(), 'Dispatch')
    check(t.batch.eq(6).all() and t.width.eq(2560).all() and t.height.eq(1440).all() and
          t.gpu_ns.gt(0).all() and not t.duplicated(ROUND+['variant']).any(), 'Timing scope')
    check(set(t.scene)==set(run['protocol']['scene_list']) and set(t.suite)=={'block_1','block_2','block_3'},
          'Block coverage')
    for _, table in t.groupby(ROUND[:-1]):
        grid = table.pivot(index='repeat',columns='order',values='variant')
        check(list(grid.index)==list(range(16)) and list(grid.columns)==list(range(8)), 'Missing round')
        names = set(BASE+NEW)
        check(all(set(line)==names for line in grid.values), 'Missing candidate')
        check(all(Counter(grid[i])=={v:2 for v in names} for i in grid), 'Position balance')
        adj = Counter(p for row in grid.values for p in zip(row,row[1:]))
        check(adj=={(a,b):2 for a in names for b in names if a!=b}, 'Carryover balance')
    seq = t[BLOCK+['scene','scene_position']].drop_duplicates().pivot(index=BLOCK,columns='scene',
                                                                     values='scene_position')
    for pair in ('01','50'):
        direction = seq['mixed_'+pair]-seq['tiled_'+pair]
        check(direction.abs().eq(1).all() and direction.groupby('material').diff().dropna().abs().eq(2).all(),
              'Layout pair order')
    print('Total measured GPU intervals (s)', t.gpu_ns.sum()/1e9)
    print('Peak GL MAE, p99, dispatch error',q.mae.max(),q.p99.max(),d.max_live_error.max())


def fidelity(data):
    m, q, d, z = (data[k] for k in ('models','quality','dispatch','bounds'))
    inner, same = q.lod.mod(1).ne(0), q.lod.floordiv(1).mod(2).eq(0)
    regions = {'lod0':q.lod.eq(0), 'integer6':~inner, 'inner35':inner, 'intra21':inner & same,
               'cross14':inner & ~same, 'all41':q.lod.ge(0)}
    stats = m.set_index(MODEL)[['feature_bytes','params_bytes','ubo_bytes']].copy()
    stats['source_bpp'] = (stats.feature_bytes+stats.params_bytes)*8/256**2
    for col,mask in regions.items():
        stats[col] = q[mask].groupby(MODEL).psnr.mean()
    stats['gl_all41'] = q.groupby(MODEL).gl_psnr.mean()
    stats = stats.reset_index()
    mean = stats.groupby('variant',as_index=False).mean(numeric_only=True).assign(material='mean')
    stats = pd.concat([stats,mean],ignore_index=True)
    b0 = stats[stats.variant.eq(B)].set_index('material')
    stats['saved_pct'] = 100*(1-stats.source_bpp/stats.material.map(b0.source_bpp))
    for col in regions:
        stats[col+'_vs_B0'] = stats[col]-stats.material.map(b0[col])
    save('quality_summary',stats)
    curve = q.pivot_table(index='lod',columns='variant',values='psnr')
    curve['group_minus_B0'] = curve[G]-curve[B]
    save('lod',curve.reset_index())
    eq = q[q.variant.isin([S,*NEW])].groupby(MODEL)[['raw_max','pred_max','gl_max']].max()
    eq['offgrid_max'] = z.groupby(MODEL).max_error.max()
    eq['full_vs_rank2_max'] = d.groupby(MODEL).max_source_error.max()
    eq['full_vs_check_max'] = d.groupby(MODEL).max_live_error.max()
    check(eq.notna().all().all() and eq.iloc[:,:4].max().max()<=.0005 and eq.iloc[:,4:].max().max()<=.005,
          'Output drift')
    save('equivalence',eq.reset_index())


def timing_summary(w):
    costs, contrasts, blocks = [], [], []
    for scene, frame in w.groupby('scene'):
        check(frame.shape==(144,8) and not frame.isna().any().any(), 'Incomplete pairs')
        for material, part in [('all',frame),*frame.groupby('material')]:
            tag = dict(scene=scene, material=material, n=len(part))
            for key in part:
                x,y = part[key].to_numpy(),part[B].to_numpy()
                costs.append(dict(**tag,variant=key,**quartiles(x,'ms'),ms_p95=np.quantile(x,.95),
                                  reference=B,**paired(x,y),below_budget=int(((x-y)<BUDGET).sum()),
                                  diff_ms_p95=np.quantile(x-y,.95),diff_ms_max=(x-y).max()))
            for ref in (S,R,L,T,H):
                x,y = part[G].to_numpy(),part[ref].to_numpy()
                contrasts.append(dict(**tag,variant=G,reference=ref,**paired(x,y),
                                      diff_ms_p95=np.quantile(x-y,.95)))
        for (mat,suite), part in frame.groupby(BLOCK):
            row = dict(scene=scene,material=mat,suite=suite,**part.median().to_dict())
            for a,b in [(G,S),(G,B),(S,B),(G,L),(G,T)]:
                diff = part[a]-part[b]
                prefix = a+'_vs_'+b
                row[prefix+'_ms'] = diff.median()
                row[prefix+'_pct'] = (100*diff/part[b]).median()
                row[prefix+'_p95_ms'] = diff.quantile(.95)
                row[prefix+'_faster'] = int((diff<0).sum())
                if b==B:
                    row[prefix+'_below'] = int((diff<BUDGET).sum())
            blocks.append(row)
    primary = w.loc[w.index.get_level_values('scene').isin(['ramp','mixed_50','lod_1.5']),[B,G,S,L,T,R]].copy()
    for a,b in [(G,B),(S,B),(G,S)]:
        primary[a+'_minus_'+b] = primary[a]-primary[b]
    save('primary_rounds_ms', primary.reset_index())
    return (save('gpu_vs_b0',pd.DataFrame(costs)),save('contrasts',pd.DataFrame(contrasts)),
            save('blocks',pd.DataFrame(blocks)))


def layout(w):
    # Different scenes have separate schedules. Compare scene medians in each material/block.
    mid = w.groupby(ROUND[:-1]).median()
    rows = []
    for suffix in ('01','50'):
        tiled, mixed = mid.loc['tiled_'+suffix],mid.loc['mixed_'+suffix]
        for key in mid.columns:
            f = pd.DataFrame(dict(tiled_ms=tiled[key],mixed_ms=mixed[key]))
            f['mixed_minus_tiled_ms'] = f.mixed_ms-f.tiled_ms
            f['change_pct'] = 100*f.mixed_minus_tiled_ms/f.tiled_ms
            rows.append(f.reset_index().assign(pattern='pair_'+suffix,variant=key))
    layouts = save('layouts',pd.concat(rows,ignore_index=True))
    # A descriptive check of the cost predicted by a 50/50 histogram, never a GPU model.
    midpoint = (mid.loc['lod_0.5']+mid.loc['lod_1.5'])/2
    comparison = []
    for key in mid.columns:
        f = pd.DataFrame(dict(half_sum_ms=midpoint[key]))
        for tag in ('tiled','mixed'):
            f[tag+'_ms'] = mid.loc[tag+'_50',key]
            f[tag+'_residual_ms'] = f[tag+'_ms']-f.half_sum_ms
        comparison.append(f.reset_index().assign(variant=key))
    save('histogram_check',pd.concat(comparison,ignore_index=True))
    return layouts


def main():
    run,data = archive(HERE,'EXP-019B',['models','quality','bounds','dispatch','timings'])
    previous,prior = archive(HERE.parent/'exp019a','EXP-019A',['models','quality'])
    audit(run,data,previous,prior)
    OUT.mkdir(exist_ok=True)
    fidelity(data)
    t = data['timings']
    w = t.assign(ms=t.gpu_ns/t.batch/1e6).pivot(index=ROUND,columns='variant',values='ms')
    costs,_,blocks = timing_summary(w)
    layouts = layout(w)
    draw(OUT,costs,blocks,layouts)


if __name__ == '__main__':
    main()
