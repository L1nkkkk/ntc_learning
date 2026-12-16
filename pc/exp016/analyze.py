"""Recompute EXP-016 tables and SVGs from the two archived runs, without CUDA."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from figures016 import draw

HERE = Path(__file__).resolve().parent
OUT = HERE / 'analysis'
KEY = ['stage', 'variant', 'material']
S = 'B0/shared'
D = 'B0/direct6'
G = 'G2/shared'
R = 'G2/rank2'
F = 'G2/direct6'
M = 'G2/group_mean'
MEAN = 'mean'
STAGES = ('frozen', 'locked', 'joint')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(root, name, files):
    folder = root / 'data'
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    for filename, expected in manifest['sha256'].items():
        contents = (folder / filename).read_text(encoding='utf-8')
        check(hashlib.sha256(contents.encode()).hexdigest() == expected, f'Checksum mismatch: {filename}')
    run = json.loads((folder / 'run.json').read_text(encoding='utf-8'))
    for record in (run, manifest):
        check(record['experiment'] == name and record['smoke'] is False, f'Wrong archive: {name}')
    data = {}
    for f in files:
        df = pd.read_csv(folder / (f + '.csv'), float_precision='round_trip')
        check(len(df) == manifest['rows'][f], f'Incomplete {f}')
        if 'head' in df:
            df['variant'] = df.arch + '/' + df['head']
        data[f] = df
    return run, data


def write(name, frame):
    frame.to_csv(OUT / (name + '.csv'), index=False, float_format='%.10g', lineterminator='\n')
    print(name, len(frame))
    return frame


def audit(run, data, prior):
    q, m, p, b = [data[k] for k in ('quality', 'models', 'pairs', 'boundary')]
    check([len(m), len(q), len(p), len(b), len(data['timings'])] == [114, 4674, 2166, 456, 3960], 'Counts')
    check(run['gl']['shader_preflight'] == 80 and not run['gl']['software'], 'Missing native GL')
    check(set(run['materials']) == set(prior['materials']) == set(q.material), 'Materials')
    for mat, meta in run['materials'].items():
        prev = prior['materials'][mat]
        for k in ['tensor_sha256', 'fit_sha256', 'test_sha256', 'maps']:
            check(meta[k] == prev[k], f'Unpaired {mat}/{k}')
        for arch, backbone in meta['backbones'].items():
            check(backbone['source'] == 'exp015' and
                  backbone['float_levels'] == prev['levels'][arch+'/float'] and
                  meta['payloads'][backbone['frozen_payload']] == prev['levels'][arch+'/bc7'],
                  f'Different initial weights or BC7 blocks: {mat}/{arch}')
    check(not m.duplicated(KEY).any() and not q.duplicated(KEY+['lod']).any(), 'Duplicate model/LOD')
    check(set(q.lod) == set(np.arange(41)/8) and q.groupby(KEY).size().eq(41).all(), 'LOD sweep')
    check(np.allclose(q.psnr, -10*np.log10(q.mse.clip(lower=1e-12)), rtol=0, atol=1e-9), 'PSNR')
    check((p.endpoint_mse-p.mean_mse-p.delta_error/4).abs().max() < 1e-12, 'Endpoint identity')
    for col in ['initial_head', 'payload_hash']:
        t = m.pivot(index=['material', 'variant'], columns='stage', values=col).dropna()
        check(len(t) == 27 and (t.frozen == t.locked).all(), 'Invalid pairing')
        check((t.joint.eq(t.locked) == (col == 'initial_head')).all(), 'Invalid joint pairing')
    print('GL peak MAE, p99, |dB|:', q.gl_mae.max(), q.gl_p99.max(), (q.gl_psnr-q.psnr).abs().max())
    print('Boundary peak MAE, p99, side MSE:', b.mae.max(), b.p99.max(), b[['left_mse','right_mse']].max().max())
    print('Pair residual:', p.residual.abs().max())


def ratio(x, y):
    return x.div(y.where(y.ne(0)))


def quality(data):
    q, p, m = [data[k] for k in ('quality', 'pairs', 'models')]
    inner = q.lod.mod(1).ne(0)
    even = q.lod.floordiv(1).mod(2).eq(0)
    regions = {'lod0': q.lod.eq(0), 'integer6': ~inner, 'inner35': inner, 'intra21': inner & even,
               'cross14': inner & ~even, 'all41': q.lod.ge(0)}
    out = m.set_index(KEY)[['feature_bytes', 'params_bytes', 'bpp']].copy()
    for name, mask in regions.items():
        out[name] = q[mask].groupby(KEY).psnr.mean()
    props = ['gl_psnr', 'normal_ang_mean', 'normal_ang_p95', 'albedo_psnr', 'albedo_linear_psnr',
             'roughness_psnr', 'ao_psnr', 'height_psnr', 'metalness_psnr']
    out[props] = q.groupby(KEY)[props].mean()
    # The right endpoint owns each step. A step ending at 1 is in 0->1.
    step = (q.lod*8-1).floordiv(8)
    for name, mask in [('R_intra', step.mod(2).eq(0)), ('R_cross', step.mod(2).eq(1))]:
        d = q[mask & q.lod.gt(0)].groupby(KEY)[['step_error_mse', 'step_gt_mse']].sum()
        out[name] = ratio(d.step_error_mse, d.step_gt_mse)
    d = p[p.attribute.eq('all')].groupby(KEY)[['delta_error', 'delta_gt', 'mean_mse', 'endpoint_mse']].mean()
    out['E_delta'] = ratio(d.delta_error, d.delta_gt)
    out['M'] = d.mean_mse
    out['D_quarter'] = .25*d.delta_error
    out['endpoint_mse'] = d.endpoint_mse
    # First calculate energy ratios within each material, then give each material one vote.
    avg = out.groupby(level=[0, 1]).mean()
    avg['material'] = MEAN
    out = pd.concat([out, avg.set_index('material', append=True)]).sort_index()
    for ref, tag in [(S, 'shared'), (D, 'direct6')]:
        base = out.xs(ref, level='variant').bpp
        aligned = base.reindex(out.index.droplevel('variant')).to_numpy()
        out['saved_pct_vs_'+tag] = 100*(1 - out.bpp/aligned)
    check(out.drop(columns=['metalness_psnr']).notna().all().all(), 'Missing metric, inspect denominators')
    write('quality_summary', out.reset_index())
    cols = ['lod0', 'inner35', 'all41', 'intra21', 'cross14', 'normal_ang_mean', 'E_delta', 'R_intra', 'R_cross']
    paired = out.loc['joint', cols].sub(out.loc['locked', cols])
    write('joint_minus_locked', paired.reset_index())
    lod = q[q.stage.eq('joint')].pivot_table(index='lod', columns='variant', values='psnr')
    diff = lod.sub(lod[S],axis=0).drop(columns=S)
    diff.insert(0, 'B0_shared_dB', lod[S])
    write('joint_lod_gaps', diff.reset_index())
    return out, diff


def comparisons(out, old):
    r = out.loc[('joint', R, MEAN)]
    a = old.query("stage == 'bc7_refit' and arch == 'B0'")
    ref = {'EXP-015 B0 BC7 refit': {'lod0': a[a.lod.eq(0)].psnr.mean(),
                                   'inner35': a[a.lod.mod(1).ne(0)].psnr.mean(), 'all41': a.psnr.mean()}}
    ref.update({f'EXP-016 joint {v}': out.loc[('joint',v,MEAN)] for v in [G, S, D]})
    rows = []
    for label, base in ref.items():
        row = {'reference': label}
        for metric in ['lod0', 'inner35', 'all41']:
            row[metric+'_reference'] = base[metric]
            row[metric+'_delta'] = r[metric]-base[metric]
        rows.append(row)
    write('rank2_references', pd.DataFrame(rows))


def attributes(run, p):
    rows = []
    j = p[p.stage.eq('joint')].groupby(['material', 'variant', 'attribute'])[
        ['mean_mse','delta_error','delta_gt','endpoint_mse']].mean()
    for mat, meta in run['materials'].items():
        d = j.loc[mat]
        gap = d.loc[(R,'all'),'endpoint_mse']-d.loc[(S,'all'),'endpoint_mse']
        for attr in ['all', *meta['maps']]:
            lo, hi = (0,meta['channels']) if attr == 'all' else meta['maps'][attr]
            row = {'material':mat,'attribute':attr,'channels':hi-lo}
            for v, tag in [(S,'B0'),(G,'shared'),(M,'group_mean'),(R,'rank2'),(F,'direct6')]:
                y = d.loc[v,attr]
                row.update({tag+'_M': y.mean_mse, tag+'_D_quarter': y.delta_error/4,
                            tag+'_E': y.delta_error/y.delta_gt if y.delta_gt else np.nan})
            x = d.loc[R,attr]-d.loc[S,attr]
            row['gap_M'] = x.mean_mse
            row['gap_D_quarter'] = x.delta_error/4
            row['gap_contribution_pct'] = 100*x.endpoint_mse*(hi-lo)/meta['channels']/gap if gap else np.nan
            rows.append(row)
    out = pd.DataFrame(rows)
    totals = out[out.attribute.ne('all')].groupby('material').gap_contribution_pct.sum()
    check(np.allclose(totals,100,rtol=0,atol=1e-8), 'Attribute/channel weighting')
    write('joint_attributes', out)


def gpu(t):
    check(t.suite.eq('frozen').all() and t.batch.eq(6).all() and t['mode'].eq('full').all(), 'Timer scope')
    t = t.assign(ms=t.gpu_ns/t.batch/1e6)
    # One row per matched round. Never subtract independently sorted medians.
    wide = t.pivot(index=['scene','material','repeat'], columns='variant', values='ms')
    check(wide.shape == (198,20) and wide.notna().all().all(), 'Unpaired GPU rounds')
    rows = []
    for scene, block in wide.groupby(level='scene'):
        check(len(block)==33 and block.groupby(level='material').size().eq(11).all(), 'Per-scene rounds')
        mat_med = block.groupby(level='material').median()
        for name, x in block.items():
            row = {'scene':scene, 'variant':name, 'n':len(x)}
            def stats(prefix, values):
                for q, val in zip(['q25','median','q75'], values.quantile([.25,.50,.75])):
                    row[prefix+'_'+q] = val
            stats('ms', x)
            row.update({mat+'_ms':mat_med.loc[mat,name] for mat in mat_med.index})
            for ref, tag in [(S,'B0'), (D,'B0direct6'), (F,'G2direct6')]:
                delta = x-block[ref]
                stats('delta_ms_vs_'+tag, delta)
                row['delta_pct_vs_'+tag] = (100*delta/block[ref]).median()
                row['slower_vs_'+tag] = int(delta.gt(0).sum())
            rows.append(row)
    return write('gpu_paired', pd.DataFrame(rows))


def main():
    OUT.mkdir(exist_ok=True)
    run, data = load(HERE, 'EXP-016', ['quality','models','pairs','boundary','timings'])
    prev, old = load(HERE.parent/'exp015', 'EXP-015', ['quality'])
    audit(run, data, prev)
    out, curve = quality(data)
    comparisons(out, old['quality'])
    attributes(run, data['pairs'])
    timings = gpu(data['timings'])
    draw(OUT, out.xs(MEAN,level='material'), curve, timings)


if __name__ == '__main__':
    main()
