"""CPU analysis of the frozen 020A/017A/017B run. Requires pandas and NumPy."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE/'analysis'
KEY = ['arm', 'material']
CLIP = KEY + ['scene', 'aa']
SIZES = dict(models=33, levels=408, quality=1353, frames=16170, perception=330,
             samples=315, timings=3024, memory=33)
NUM = ['render_db', 'jod', 'temporal_rms255', 'temporal_p95_255']


def check(ok, message):
    if not ok:
        raise ValueError(message)


def save(name, table):
    table.to_csv(OUT/(name+'.csv'), index=False, float_format='%.9g', lineterminator='\n')
    print(name, len(table))
    return table


def archive(folder, experiment, tables):
    src = folder/'data'
    meta, run = [json.loads((src/f).read_text(encoding='utf8')) for f in ('manifest.json', 'run.json')]
    for record in (meta, run):
        check(record['experiment'] == experiment and record['smoke'] is False, 'Need formal data')
    for name in ['run.json', *(k+'.csv' for k in tables)]:
        raw = (src/name).read_text(encoding='utf8').encode()
        check(sha256(raw).hexdigest() == meta['sha256'][name], 'Changed input '+name)
    data = {k:pd.read_csv(src/(k+'.csv'), float_precision='round_trip') for k in tables}
    check(all(len(v) == meta['rows'][k] for k,v in data.items()), 'Record count mismatch')
    return run, data


def audit(run, data):
    o = run['protocol']
    check({k:len(v) for k,v in data.items()} == SIZES, 'Incomplete batch')
    m, levels, q, f, v, photos, t, mem = [data[k] for k in SIZES]
    check(len(o['pairs']) == 9 and o['frame_size'] == [192,112] and
          not run['gl']['software'] and v.metric.eq('cvvdp-0.5.7').all(), 'Unexpected protocol')
    for table, cols in [(m,KEY), (mem,KEY), (levels,KEY+['chain','level']),
                        (q,KEY+['lod']), (f,CLIP+['frame']), (v,CLIP),
                        (photos,KEY+['scene','frame'])]:
        check(not table.duplicated(cols).any(), 'Duplicate '+str(cols))
    check(m.invocation.eq(run['invocation']).all() and m.steps.eq(1500).sum()==27,
          'Unexpected training budget or reused run')
    check((16*((levels.side+3)//4)**2 == levels['size']).all(), 'BC7 block count')
    check(np.allclose(m.bpp, (m.feature_bytes+m.params_bytes)*8/256**2), 'Total bpp')
    for z in [m.set_index(KEY).feature_bytes,mem.set_index(KEY).gl_bc7_bytes]:
        check(levels.groupby(KEY)['size'].sum().equals(z.sort_index()), 'GL / archive size mismatch')
    for table, pre in [(f,'render_'), (q,''), (q,'gl_')]:
        check(np.allclose(table[pre+'psnr'], -10*np.log10(table[pre+'mse']), rtol=0, atol=1e-8),
              'Inconsistent PSNR '+pre)
    check(q.groupby(KEY).size().eq(41).all() and set(q.lod)==set(np.arange(41)/8), 'LOD coverage')
    expected = pd.MultiIndex.from_product([list(o['arms']),o['names'],o['scenes'],['off','taa']],
                                          names=CLIP).sort_values()
    check(v.set_index(CLIP).sort_index().index.equals(expected) and
          f.groupby(CLIP).size().reindex(expected).eq(49).all() and set(f.frame)==set(range(49)) and
          f.temporal_mse.isna().eq(f.frame.eq(0)).all() and v.frames.eq(49).all() and
          np.isfinite(v.jod).all(), 'Missing clip or frame')
    check(t.batch.eq(4).all() and t.width.eq(2560).all() and t.height.eq(1440).all(), 'Timer units')
    _, old = archive(HERE.parent/'exp018', 'EXP-018', ['quality','models'])
    for name, table, fields in [('models',m,['payload_hash','decoder_hash']), ('quality',q,['psnr'])]:
        prior = old[name].query("stage=='fit_pick'").copy()
        prior['arm'] = prior.arch+'_018'
        cols = KEY+(['lod'] if name=='quality' else [])
        x = prior.set_index(cols)[fields].sort_index()
        y = table.loc[table.arm.str.endswith('_018')].set_index(cols)[fields].sort_index()
        check(x.equals(y), 'Archive replay changed '+name)
    print('EXP-018 replay: 6 identical BC7/FP16 hash pairs and 246 identical PSNR rows')
    print('Max absolute GL gap (dB)', (q.psnr-q.gl_psnr).abs().max(),
          'MAE, P99', q.gl_mae.max(), q.gl_p99.max(), 'PBR', mem.pbr_mae.max(), mem.pbr_p99.max())


def quality_bands(q):
    # Classify fractional LOD by the shared (0,1), (2,3), (4,5) feature groups.
    interior = q.lod%1!=0
    columns = ['psnr','normal_ang_mean','normal_ang_p95','albedo_psnr','roughness_psnr']
    bands = dict(all41=q.lod>=0, endpoints6=~interior, inner35=interior,
                 within21=interior & (q.lod%2<1), cross14=interior & (q.lod%2>1))
    bands.update({f'lod{i}':q.lod==i for i in range(6)})
    rows = []
    for name, mask in bands.items():
        per_mat = q.loc[mask].groupby(KEY)[columns].mean()
        avg = per_mat.groupby('arm').mean().reset_index()
        avg.insert(1,'band',name)
        rows.append(avg)
    save('quality_bands',pd.concat(rows,ignore_index=True))


def attributes(q):
    a = q.set_index(KEY+['lod']).sort_index()
    stats = pd.DataFrame()
    for val in [0,1.5,2,2.25]:
        stats['lod'+str(val).replace('.','_')] = a.psnr.xs(val,level='lod')
    stats['inner35'] = q.loc[q.lod%1!=0].groupby(KEY).psnr.mean()
    stats['all41'] = q.groupby(KEY).psnr.mean()
    stats['normal15_deg'] = a.normal_ang_mean.xs(1.5,level='lod')
    # Each step is attached to its upper endpoint, including integer endpoints.
    d = q.loc[q.lod>0].copy()
    d['start'] = np.ceil(d.lod).astype(int)-1
    sums = d.groupby(KEY+['start'])[['step_error_mse','step_gt_mse']].sum()
    check(sums.step_gt_mse.gt(0).all(), 'Zero reference energy')
    for i, values in (sums.step_error_mse / sums.step_gt_mse).unstack().items():
        stats[f'R{i}{i+1}'] = values
    return stats


def clip_stats(f,v):
    s = f.groupby(CLIP).agg(render_db=('render_psnr','mean'), temporal=('temporal_mse','mean'),
                            temporal_p95_255=('temporal_p95','mean'), lod_mean=('lod_mean','mean'),
                            cross_fraction=('cross_fraction','mean'))
    s['temporal_rms255'] = 255*np.sqrt(s.pop('temporal'))
    s['temporal_p95_255'] *= 255
    s['jod'] = v.set_index(CLIP).jod
    save('clips', s.reset_index())
    return s[NUM]


def filtering(clips):
    rows = []
    for label, axis, before, after in [('AF4-ISO','scene','ground','ground_af4'),
                                        ('TAA-OFF','aa','off','taa')]:
        diff = clips.xs(after,level=axis) - clips.xs(before,level=axis)
        for arm, d in diff.groupby('arm'):
            rows.append(dict(contrast=label,arm=arm,n=len(d),**d.mean(),
                             render_wins=int((d.render_db>0).sum()),jod_wins=int((d.jod>0).sum())))
    save('filtering',pd.DataFrame(rows))


def comparison(o, m, att, clips):
    arm = m.groupby('arm')[['feature_bytes','params_bytes','bpp','train_s','codec_s']].mean()
    arm['texture_saved_pct'] = 100*(1-arm.feature_bytes/arm.at['B0_256','feature_bytes'])
    arm['total_saved_pct'] = 100*(1-arm.bpp/arm.at['B0_256','bpp'])
    arm = arm.join(att.groupby('arm').mean())
    for aa in ['off','taa']:
        arm = arm.join(clips.xs(aa,level='aa').groupby('arm').mean().add_prefix(aa+'_'))
    save('arms',arm.reindex(list(o['arms'])).reset_index())
    all_pairs, by_mat, by_scene, omit = [], [], [], []

    def summarize(d):
        return {**d.mean().to_dict(), 'n':len(d), 'jod_wins':int((d.jod>0).sum()),
                'render_wins':int((d.render_db>0).sum()),
                'temporal_wins':int((d.temporal_rms255<0).sum()), 'min_jod':d.jod.min()}

    for i,(b,g) in enumerate(o['pairs'],1):
        hdr = dict(pair=i,base=b,candidate=g)
        delta = clips.loc[g]-clips.loc[b]
        static = att.loc[g]-att.loc[b]
        check(len(delta)==30 and not delta.isna().any().any(), 'Clip alignment')
        for mat in o['names']:
            d = delta.loc[mat]
            by_mat.append(dict(**hdr, material=mat, **static.loc[mat], **summarize(d)))
            omit.append(dict(**hdr,material='all',excluded=mat,
                             jod=delta.jod.drop(mat,level='material').mean()))
            for scene in o['scenes']:
                omit.append(dict(**hdr,material=mat,excluded=scene,
                                 jod=d.jod.drop(scene,level='scene').mean()))
        for scene in [*o['scenes'],'all']:
            part = delta if scene=='all' else delta.xs(scene,level='scene')
            for aa in ['off','taa','both']:
                d = part if aa=='both' else part.xs(aa,level='aa')
                by_scene.append(dict(**hdr,scene=scene,aa=aa,**summarize(d)))
        diff = arm.loc[g]-arm.loc[b]
        all_pairs.append(dict(**hdr, texture_delta_B=diff.feature_bytes,
                              total_delta_B=diff.feature_bytes+diff.params_bytes,
                              **static.mean(),**summarize(delta),worst='/'.join(delta.jod.idxmin())))
    summary = save('pairs',pd.DataFrame(all_pairs))
    materials = save('by_material',pd.DataFrame(by_mat))
    save('by_scene',pd.DataFrame(by_scene))
    save('sensitivity',pd.DataFrame(omit))
    print(summary[['pair','lod0','inner35','render_db','jod','temporal_rms255','jod_wins']].round(5))
    return materials


def push_curve(o,f):
    t = f[f.scene=='push']
    p = t.pivot(index=['frame','material','aa'], columns='arm', values='render_psnr')
    lod = t.groupby('frame').lod_mean.mean()
    part = pd.DataFrame(dict(lod=lod,zone=np.floor(lod).astype(int)))
    for i,(b,g) in enumerate(o['pairs'],1):
        delta = p[g]-p[b]
        part[f'pair{i}'] = delta.groupby('frame').mean()
        for aa in ['off','taa']:
            part[f'pair{i}_{aa}'] = delta.xs(aa,level='aa').groupby('frame').mean()
    return save('push',part.reset_index())


def timings(o,t):
    key = ['base','candidate','suite','scene','repeat']
    p = t.copy()
    check(((p.arm==p.base)|(p.arm==p.candidate)).all(), 'Timer variant')
    p['ms'] = p.gpu_ns/p.batch/1e6
    p['variant'] = np.where(p.arm==p.base,'b','g')
    both = p.pivot(index=key,columns='variant',values='ms').sort_index()
    pos = p.pivot(index=key,columns='variant',values='position')
    check((pos.b+pos.g).eq(1).all() and pos.b.groupby(level=key[:-1]).mean().eq(.5).all() and
          np.isfinite(both).all().all(), 'Unpaired or unbalanced timing')
    both['d'] = both.g-both.b
    rows = []
    for i,(b,g) in enumerate(o['pairs'],1):
        for suite in ['single','mixed']:
            for scene in o['timers'] if suite=='single' else ['ground','ground_af4']:
                s = both.loc[(b,g)].xs(scene,level='scene')
                s = s[(s.index.get_level_values('suite')=='mixed') == (suite=='mixed')]
                n = 36 if suite=='single' else 12
                check(len(s)==n and s.groupby(level='suite').size().eq(12).all(), 'Timer keys')
                rows.append(dict(pair=i,base=b,candidate=g,suite=suite,scene=scene,n=n,
                                 base_ms=s.b.median(),base_p25=s.b.quantile(.25),base_p75=s.b.quantile(.75),
                                 candidate_ms=s.g.median(),candidate_p25=s.g.quantile(.25),
                                 candidate_p75=s.g.quantile(.75),delta_ms=s.d.median(),
                                 p25_ms=s.d.quantile(.25),p75_ms=s.d.quantile(.75),
                                 delta_pct=100*(s.d/s.b).median(),faster=int((s.d<0).sum()),
                                 under_100us=int((s.d<.10).sum())))
    return save('gpu',pd.DataFrame(rows))


def inspect_samples(photos):
    # Diagnostic on archived OFF pixels only. Orthogonal split into tile means and residuals.
    rgb = {}
    for s in photos.itertuples():
        raw = zlib.decompress(base64.b64decode(s.rgb8,validate=True))
        check(sha256(raw).hexdigest()==s.sha256, 'Changed frame')
        rgb[s.material,s.arm,s.scene,s.frame] = np.frombuffer(raw,'u1').reshape(112,192,3)
    rows = []
    for (mat,arm,scene,frame),x in rgb.items():
        if arm=='reference':
            continue
        e = x.astype(float)-rgb[mat,'reference',scene,frame]
        mse = np.mean(e*e)
        row = dict(material=mat,arm=arm,scene=scene,frame=frame,rms255=np.sqrt(mse))
        for n in [4,8,16]:
            means = e.reshape(112//n,n,192//n,n,3).mean((1,3))
            between = np.mean(means**2)
            row[f'mean{n}_rms255'] = np.sqrt(between)
            row[f'within{n}_rms255'] = np.sqrt(max(0.,mse-between))
        rows.append(row)
    save('samples_off',pd.DataFrame(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--viewer',type=Path,help='Optional path to a standalone, offline HTML viewer')
    args = parser.parse_args()
    run, d = archive(HERE,'EXP-020A+017AB',SIZES)
    audit(run,d)
    OUT.mkdir(exist_ok=True)
    o = run['protocol']
    clips = clip_stats(d['frames'],d['perception'])
    filtering(clips)
    quality_bands(d['quality'])
    mats = comparison(o,d['models'],attributes(d['quality']),clips)
    push = push_curve(o,d['frames'])
    gpu = timings(o,d['timings'])
    inspect_samples(d['samples'])
    from figures020 import figures
    figures(OUT,mats,push,d['models'])
    if args.viewer:
        from figures020 import viewer
        viewer(args.viewer,o,d,clips,gpu)


if __name__=='__main__':
    main()
