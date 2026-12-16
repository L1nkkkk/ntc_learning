"""Reproduce EXP-019A from the two checked-in archives. No GPU or checkpoints needed."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from figures019a import draw

HERE = Path(__file__).resolve().parent
OUT = HERE / 'analysis'
B0, G2, DIRECT, RANK = 'B0_shared', 'G2_shared', 'G2_direct6', 'rank2'
SCALAR, VEC, SS, SV = 'fold_scalar', 'fold_vec4', 'switch_scalar', 'switch_vec4'
SOURCES = (B0, G2, DIRECT, RANK)
BUDGET = .1
MODEL = ['material', 'variant']
ROUND = ['suite', 'scene', 'material', 'repeat']


def check(test, message):
    if not test:
        raise ValueError(message)


def archive(root, experiment, tables):
    folder = root / 'data'
    manifest, run = (json.loads((folder / f).read_text(encoding='utf-8'))
                     for f in ('manifest.json', 'run.json'))
    for item in (manifest, run):
        check(item['experiment'] == experiment and item['smoke'] is False, 'Wrong archive')
    for path, h in manifest['sha256'].items():
        raw = (folder / path).read_text(encoding='utf-8').encode()
        check(sha256(raw).hexdigest() == h, f'{experiment} checksum failure: {path}')
    data = {}
    for name in tables:
        frame = pd.read_csv(folder / (name + '.csv'), float_precision='round_trip')
        check(len(frame) == manifest['rows'][name], f'{name} row count')
        if 'stage' in frame:
            frame = frame.loc[frame.stage.eq('joint')].copy()
            frame['variant'] = (frame.arch + '_' + frame['head']).replace({'G2_rank2': RANK})
        data[name] = frame
    return run, data


def save(filename, df):
    df.to_csv(OUT / (filename + '.csv'), index=False, float_format='%.11g', lineterminator='\n')
    print(filename, len(df))
    return df


def audit(run, data, earlier, old):
    m, q, d, t = (data[key] for key in ('models', 'quality', 'dispatch', 'timings'))
    check([len(x) for x in (m, q, d, t)] == [36, 1116, 264, 4224], 'Unexpected study size')
    check(run['gl']['preflight'] == 48 and not run['gl']['software'], 'Need native GL')
    check(set(run['materials']) == set(earlier['materials']) == set(t.material), 'Material list')
    for name, meta in run['materials'].items():
        check(meta['invocation'] == run['invocation'], 'This report assumes a single invocation')
        for field in ('test_sha256', 'tensor_sha256', 'channels'):
            check(meta[field] == earlier['materials'][name][field], 'Changed inputs: ' + name)
    source = old['models'].set_index(MODEL)
    models = m.set_index(MODEL, verify_integrity=True)
    for (mat, label), row in models.iterrows():
        parent = label if label in SOURCES else RANK
        check(row.source == parent, 'Source label')
        for key in ('payload_hash', 'decoder_hash', 'params_bytes', 'feature_bytes'):
            check(row[key] == source.loc[(mat, parent), key], f'EXP-016 mismatch: {key}')
        if label not in (*SOURCES, 'fold_fp16'):
            base = RANK if label == 'fixed_rank2' else SCALAR
            check(row.ubo_hash == models.loc[(mat, base), 'ubo_hash'], 'Changed runtime weights')
    sweep = q[~q.variant.str.startswith('fixed_')]
    check(not q.duplicated(MODEL + ['lod']).any() and set(sweep.lod) == set(np.arange(41)/8)
          and sweep.groupby(MODEL).size().eq(41).all(), 'Incorrect LOD grid')
    for p in ('', 'gl_'):
        check(np.allclose(q[p+'psnr'], -10*np.log10(q[p+'mse']), atol=1e-9, rtol=0), 'MSE to dB')
    refs = q[q.variant.isin(SOURCES)].merge(old['quality'], on=MODEL+['lod'], validate='1:1')
    check(len(refs) == 492, 'Missing EXP-016 joint reference')
    for metric in ('psnr', 'gl_psnr'):
        diff = (refs[metric+'_x']-refs[metric+'_y']).abs().max()
        print('EXP-016 peak absolute difference', metric, diff)
        check(diff < 1e-8, 'EXP-016 reference changed')
    check(not d.duplicated(MODEL+['scene', 'suite']).any(), 'Duplicate live check')
    print('Max live vs CHECK, live vs source', d.max_live_error.max(), d.max_source_error.max())
    check(d[['max_live_error', 'max_source_error']].max().max() <= .005, 'Live shader mismatch')
    check(t.batch.eq(6).all() and t.width.eq(2560).all() and t.height.eq(1440).all()
          and t.gpu_ns.gt(0).all(), 'Timing scope')
    check(not t.duplicated(ROUND+['variant']).any(), 'Duplicate timing')
    jobs = {(s, scene): set(labels) for s, scene, labels in run['protocol']['jobs']}
    check(set(t.groupby(['suite','scene']).groups) == set(jobs), 'Scene list')
    # Independently check positions and directed predecessor pairs within each 16-round block.
    for (suite, scene, _), rows in t.groupby(ROUND[:-1]):
        grid = rows.pivot(index='repeat', columns='order', values='variant')
        labels = jobs[suite, scene]
        check(list(grid.index) == list(range(16)) and list(grid.columns) == list(range(8)), 'Round IDs')
        check(all(set(line) == labels for line in grid.values), 'Incomplete round')
        check(all(Counter(grid[i]) == {v: 2 for v in labels} for i in grid), 'Unbalanced position')
        adjacent = Counter(pair for line in grid.values for pair in zip(line, line[1:]))
        check(adjacent == {(x,y): 2 for x in labels for y in labels if x != y}, 'Unbalanced order')


def fidelity(q, m):
    # Source-relative pointwise maxima are from the collection step, not from aggregate PSNRs.
    rank = q[q.variant.eq(RANK)][['material','lod','psnr','gl_psnr']]
    folded = q[~q.variant.isin(SOURCES)].merge(rank, on=['material','lod'], suffixes=('', '_rank'),
                                               validate='m:1')
    for metric in ('psnr', 'gl_psnr'):
        folded['delta_'+metric] = folded[metric] - folded[metric+'_rank']
        folded['abs_'+metric] = folded['delta_'+metric].abs()
    peaks = folded.groupby('variant')[['raw_max','pred_max','gl_max','abs_psnr','abs_gl_psnr']].max()
    peaks['n'] = folded.groupby('variant').size()
    peaks[['mean_delta_psnr','mean_delta_gl_psnr']] = folded.groupby('variant')[['delta_psnr','delta_gl_psnr']].mean()
    save('equivalence', peaks.reset_index())
    # Only complete sweeps may contribute to quality averages.
    q = q[~q.variant.str.startswith('fixed_')].copy()
    inner = q.lod.mod(1).ne(0)
    same = q.lod.floordiv(1).mod(2).eq(0)
    regions = {'lod0': q.lod.eq(0), 'integer6': ~inner, 'inner35': inner, 'intra21': inner & same,
               'cross14': inner & ~same, 'all41': q.lod.ge(0)}
    fields = ['feature_bytes', 'params_bytes', 'ubo_bytes']
    stats = m[~m.variant.str.startswith('fixed_')].set_index(MODEL)[fields].copy()
    stats['source_bpp'] = (stats.feature_bytes + stats.params_bytes)*8/256**2
    for region, mask in regions.items():
        stats[region] = q[mask].groupby(MODEL).psnr.mean()
    stats['gl_all41'] = q.groupby(MODEL).gl_psnr.mean()
    stats = stats.reset_index()
    mean = stats.groupby('variant', as_index=False).mean(numeric_only=True).assign(material='mean')
    stats = pd.concat([stats, mean], ignore_index=True)
    b0 = stats[stats.variant.eq(B0)].set_index('material')
    stats['saved_pct'] = 100*(1-stats.source_bpp/stats.material.map(b0.source_bpp))
    for key in regions:
        stats[key+'_vs_B0'] = stats[key] - stats.material.map(b0[key])
    save('quality_summary', stats)
    curve = q.pivot_table(index='lod', columns='variant', values='psnr')
    curve['switch_minus_B0'] = curve[SV]-curve[B0]
    save('lod', curve.reset_index())
    print('Peak GL vs reference MAE, p99 and absolute dB', q.mae.max(), q.p99.max(),
          (q.psnr-q.gl_psnr).abs().max())


def quartiles(values, prefix):
    return dict(zip([prefix+'_q25', prefix+'_median', prefix+'_q75'], np.quantile(values, [.25,.5,.75])))


def paired(x, y):
    # Compare in the same row first. Separately sorted medians are not matched pairs.
    diff = x - y
    return dict(**quartiles(diff, 'diff_ms'), **quartiles(100*diff/y, 'diff_pct'),
                speedup_median=np.median(y/x), faster=int((diff < 0).sum()))


def timings(t):
    t = t.assign(ms=t.gpu_ns/t.batch/1e6)
    costs, contrasts = [], []
    for (suite, scene), group in t.groupby(['suite', 'scene']):
        w = group.pivot(index=['material','repeat'], columns='variant', values='ms').sort_index()
        check(w.shape == (48,8) and not w.isna().any().any(), 'Unpaired rows')
        if scene == 'ramp':
            rows = w.copy()
            rows['switch_vec4_minus_B0'] = w[SV]-w[B0]
            rows['switch_vec4_minus_rank2'] = w[SV]-w[RANK]
            rows['saved_excess_pct'] = 100*(w[RANK]-w[SV])/(w[RANK]-w[B0])
            save('ramp_rounds_ms', rows.reset_index())
        pairs = [(SCALAR,RANK),(VEC,RANK),(VEC,SCALAR)]
        if suite == 'main':
            pairs += [(SS,SCALAR),(SV,VEC),(SV,SS),(SS,RANK),(SV,RANK),(SV,G2),(SCALAR,DIRECT)]
        else:
            pairs += [('fixed_rank2', RANK),('fixed_scalar',SCALAR),('fixed_vec4',VEC),
                      ('fixed_vec4','fixed_scalar'),('fixed_rank2','fixed_scalar')]
        for material, data in [('all', w), *w.groupby(level='material')]:
            tag = dict(suite=suite, scene=scene, material=material, n=len(data))
            for variant in data:
                x = data[variant].to_numpy()
                base = data[B0].to_numpy()
                d = x-base
                costs.append(dict(**tag, variant=variant, **quartiles(x,'ms'), reference=B0,
                                  **paired(x,base), below_budget=int((d < BUDGET).sum()),
                                  diff_ms_p95=np.quantile(d,.95), diff_ms_max=d.max()))
            for variant, ref in pairs:
                contrasts.append(dict(**tag, variant=variant, reference=ref,
                                      **paired(data[variant].to_numpy(), data[ref].to_numpy())))
    cost = save('gpu_vs_b0', pd.DataFrame(costs))
    save('contrasts', pd.DataFrame(contrasts))
    # The layouts were run in separate blocks. Compare distributions, not equal repeat numbers.
    layouts = []
    for suffix in ('01', '50'):
        a = cost[cost.scene.eq('tiled_'+suffix)].set_index(MODEL).ms_median
        b = cost[cost.scene.eq('mixed_'+suffix)].set_index(MODEL).ms_median
        layout = pd.DataFrame(dict(pattern='pair_'+suffix, tiled_ms=a, mixed_ms=b, diff_ms=b-a,
                                   diff_pct=100*(b/a-1)))
        layouts.append(layout.reset_index())
    save('layouts', pd.concat(layouts, ignore_index=True))
    return cost


def main():
    run, data = archive(HERE, 'EXP-019A', ['models', 'quality', 'dispatch', 'timings'])
    earlier, old = archive(HERE.parent/'exp016', 'EXP-016', ['models', 'quality'])
    audit(run, data, earlier, old)
    OUT.mkdir(exist_ok=True)
    fidelity(data['quality'], data['models'])
    cost = timings(data['timings'])
    draw(OUT, cost)


if __name__ == '__main__':
    main()
