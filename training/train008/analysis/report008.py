"""TRAIN-008 result tables. Run after run_train008.py verify. Requires Git and NumPy only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data'
RECEIPT = 'cc216beb1523fda780bfcd055d26bcce1fb2e18f77acedbb60554a2481ce2e08'
TAGS = ('b0', 'ref', 'impl', 'short')
MATS = ('floor', 'weave', 'column', 'crest')
PAIRS = [(seed, name) for seed in (0, 1) for name in MATS]
SHOTS = ('atrium', 'weave', 'fabric', 'crest', 'floor')
ROUTES = ('walk', 'holdout')
METRICS = ('q35', 'lod0', 'even21', 'odd14', 'normal_p95')
STAGES = ('float', 'fast', 'qat', 'pick', 'final')
COMP = [('impl', 'ref'), ('short', 'ref'), ('ref', 'b0'), ('impl', 'b0'), ('short', 'b0')]
N_BOOT = 2000
SEED = 8008


def digest(value):
    blob = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n'
    return hashlib.sha256(blob.encode()).hexdigest()


def read():
    meta, raw = [json.loads((DATA / f'{name}.json').read_text('utf8')) for name in ('manifest', 'raw')]
    if digest(meta) != RECEIPT or digest(raw) != meta['raw'] or meta['run']['smoke']:
        raise ValueError('Expected the original verified TRAIN-008 formal archive')
    return meta['run'], raw


def db(mse):
    return -10*np.log10(np.maximum(1e-12, mse))


def measures(psnr, normal):
    """Preserve the leading dimensions and weight the 35 interior LODs equally."""
    p = np.asarray(psnr)
    spans = np.stack([p[..., i+1:i+8].mean(-1) for i in range(0, 40, 8)], -1)
    return np.stack([spans.mean(-1), p[..., 0], spans[..., ::2].mean(-1),
                     spans[..., 1::2].mean(-1), normal], -1)


def named(arr):
    return dict(zip(METRICS, arr, strict=True))


def interval_status(lo, hi, floor, strict):
    """All differences oriented so that positive values are preferable."""
    if lo > floor or (lo == floor and not strict):
        return 'pass'
    if hi < floor or (hi == floor and strict):
        return 'fail'
    return 'uncertain'


def regional_p95(angles, counts, draws):
    # Angles were archived in stable tile order. Exact linear quantile on a
    # variable-size bootstrap sample without repeatedly sorting replicated angles.
    ids = np.repeat(np.arange(len(counts)), counts)
    order = np.argsort(angles, kind='stable')
    x, groups = np.asarray(angles)[order], ids[order]
    result = []
    for i in range(0, len(draws), 100):
        freq = np.cumsum(draws[i:i+100, groups], axis=1, dtype=np.int32)
        pos = .95*(freq[:, -1]-1)
        lower = (freq <= np.floor(pos)[:, None]).sum(1)
        upper = (freq <= np.ceil(pos)[:, None]).sum(1)
        result.append(x[lower]+(x[upper]-x[lower])*(pos-np.floor(pos)))
    return np.concatenate(result)


def bootstrap(regions, draws):
    counts = np.asarray(regions['counts'])
    sums = np.asarray(regions['mse_sums'])
    mse = (draws @ sums.T)/(draws @ counts)[:, None]
    normal = regional_p95(regions['angles'], counts, draws)
    return measures(db(mse), normal)


def native(row):
    lods = row['native']['lods']
    return measures([v['psnr_channel'] for v in lods], lods[0]['normal_ang_p95'])


def case(raw, tag, pair):
    seed, name = pair
    return raw['models'][f'{tag}/{seed}/{name}']


def scopes():
    yield 'overall', list(range(8))
    for i in (0, 1):
        yield f'seed{i}', [j for j, (s, _) in enumerate(PAIRS) if s == i]
    for name in MATS:
        yield name, [j for j, (_, n) in enumerate(PAIRS) if n == name]
    for j, (s, n) in enumerate(PAIRS):
        yield f'{s}/{n}', [j]


def paired(raw):
    # Same UV layout across arms and seeds. Both seeds of one material contribute
    # one vote per sampled tile. Resample separately across different materials.
    rng = np.random.default_rng(SEED)
    draws = {m:rng.multinomial(256, np.ones(256)/256, size=N_BOOT) for m in MATS}
    actual, sims = {}, {}
    for tag in TAGS:
        actual[tag], sims[tag] = [], []
        for pair in PAIRS:
            row = case(raw, tag, pair)
            reg = row['native']['regions']
            base = case(raw, 'ref', (0, pair[1]))
            if (reg['counts'] != base['native']['regions']['counts']
                    or row['pools'][-1] != base['pools'][-1]):
                raise ValueError('Unpaired UVs')
            target = native(row)
            exact = bootstrap(reg, np.ones((1, 256), dtype=int))[0]
            np.testing.assert_allclose(exact, target, atol=1e-5, rtol=0)
            actual[tag].append(target)
            sims[tag].append(bootstrap(reg, draws[pair[1]]))
        actual[tag], sims[tag] = np.array(actual[tag]), np.array(sims[tag])
    entries = []
    for tag, other in COMP:
        tol = [.5, .5] if other == 'b0' else [.044, .10, .10, .10, .20]
        for scope, ix in scopes():
            delta = (actual[tag][ix]-actual[other][ix]).mean(0)
            samples = (sims[tag][ix]-sims[other][ix]).mean(0)
            low, high = np.quantile(samples, [.025, .975], axis=0)
            for j, metric in enumerate(METRICS):
                threshold, status = '', ''
                if j < len(tol):
                    threshold = tol[j]
                    lo, hi = (-high[j], -low[j]) if j == 4 else (low[j], high[j])
                    status = interval_status(lo, hi, -threshold, other == 'b0')
                entries.append(dict(arm=tag, base=other, scope=scope, metric=metric,
                                    delta=delta[j], lo95=low[j], hi95=high[j],
                                    tolerance=threshold, marginal_test=status))
    return entries


def timings(raw):
    rows = []
    for i, label in enumerate(raw['order']):
        v = raw['models'][label]
        tag, seed, name = label.split('/')
        sec = v['seconds']
        costs = {f'part_{k}':d for k, d in v['details']['seconds'].items()}
        ram = {f'{phase}_{x}_MiB':r[x]/2**20 for phase, r in v['peaks'].items()
               for x in ('allocated', 'reserved')}
        full = v['model']
        rows.append(dict(order=i+1, arm=tag, seed=seed, material=name, primary=int(tag in TAGS),
                         steps=v['config']['steps'], **sec, **costs, **ram,
                         **named(native(v)), total_bytes=full['total'], model=full['id']))
    return rows


def phases(raw):
    rows = []
    for seed, name in PAIRS:
        for tag in TAGS:
            v = case(raw, tag, (seed, name))
            q = {k:measures(db(v['details']['mse'][k]), 0.)[0] for k in STAGES}
            rows.append(dict(seed=seed, material=name, arm=tag, **q, vulkan_test=native(v)[0]))
    return rows


def lod_curves(raw):
    rows = []
    for seed, name in PAIRS:
        for i in range(41):
            q = {t:case(raw, t, (seed, name))['native']['lods'][i]['psnr_channel'] for t in TAGS}
            rows.append(dict(seed=seed, material=name, lod=i/8, **q))
    return rows


def pilot(raw):
    rows = []
    for key, run in raw['screen'].items():
        name, recipe = key.split('/')
        ref = raw['screen'][name+'/random']['points'][-1]
        def quality(x):
            d = x['details']
            return measures(db(d['mse']['final']), d['normal'])
        elapsed = 0.
        for p in run['points']:
            elapsed += p['increment_s']
            x = p['details']
            q = quality(p)
            regret = (quality(ref)-q)/[.044, .10, .10, .10, -.20]
            values = {k+'_q35':measures(db(z), 0.)[0] for k, z in x['mse'].items()}
            rows.append(dict(material=name, recipe=recipe, step=p['step'], init_s=p['init_s'],
                             joint_prefix_s=elapsed, **named(q), **values,
                             worst_ratio=regret.max(), limiting_metric=METRICS[regret.argmax()],
                             model=p['id']))
    return rows


def trials(raw):
    tech = raw['technical']
    rows, codec = [], []
    for key, r in tech['micro'].items():
        for i, tag in enumerate(r['order']):
            v = r['rows'][tag]
            ms = 1000/v['steps']
            rows.append(dict(trial=key, order=i+1, mode=tag, wall_ms=v['seconds']*ms,
                             **{k+'_ms':t*ms for k, t in v['events'].items()}))
        c = tech['codec'][key]
        reached, total = np.sum(list(c['blocks'].values()), 0)
        variants = c['variants'].values()
        codec.append(dict(trial=key, touched=reached, total=total, touched0=c['blocks']['0'][0],
                          candidates_equal=all(q['reached_equal'] for q in variants),
                          selected_equal=len({q['selected'] for q in variants})==1,
                          fp16_equal=len(set(c['refit'].values()))==1, **c['times']))
    return rows, codec


def scenes(raw):
    """Like EXP-026, use equal frame MSE within routes and equal dB across stills."""
    rows, frames = [], []
    for tag, v in raw['replays'].items():
        stills = []
        for view in SHOTS+ROUTES:
            sse = np.array([r['sse'] for r in v['frames'][view]], dtype='i8')
            pix = np.array(raw['coverage'][view], dtype='i8')
            if np.any(sse[:, 0]):
                raise ValueError('Non-target RGB changed')
            scores = {'target':sse.sum(1)/(pix[:, 1:].sum(1)*3*255**2)}
            if view in ROUTES:
                scores['temporal'] = np.array([f['temporal_sse']/(f['temporal_pixels']*3*255**2)
                                               for f in v['frames'][view][1:]])
            for scope, mse in scores.items():
                value = db(mse.mean())
                rows.append(dict(arm=tag, view=view, scope=scope, samples=len(mse), psnr=value))
                if view in SHOTS:
                    stills.append(value)
                for i, val in enumerate(mse, int(scope=='temporal')):
                    frames.append(dict(arm=tag, view=view, frame=i, scope=scope, mse=val, psnr=db(val)))
        rows.append(dict(arm=tag, view='mean_stills', scope='target', samples=len(stills), psnr=np.mean(stills)))
    return rows, frames


def crosscheck(meta, raw):
    """Read the original EXP-026 at the recorded PC pin. Never check out or change pc."""
    prior = json.loads(subprocess.check_output(
        ['git', 'show', meta['pc']+':pc/exp026/data/raw.json'], cwd=HERE))
    rows = []
    for tag, old in [('b0', 'b0_full'), ('ref', 'shift_xr2')]:
        for s, mat in PAIRS:
            a = case(raw, tag, (s, mat))['model']['id']
            b = prior['models'][f'{s}/{mat}/{old}']['id']
            rows.append(dict(kind='EXP026_model', arm=tag, case=f'{s}/{mat}', matches=int(a==b), total=1))
        for name in SHOTS + ROUTES:
            ids = raw['replays'][tag]['capture']['tracks'][name]['rgb']
            old_ids = prior['captures'][old]['tracks'][name]['rgb']
            rows.append(dict(kind='EXP026_frames', arm=tag, case=name,
                             matches=sum(a==b for a,b in zip(ids, old_ids, strict=True)), total=len(ids)))
    for mat in ('floor', 'weave'):
        for tag in ('ref', 'short'):
            first = case(raw, tag, (0, mat))['model']['id']
            rows.append(dict(kind='repeat', arm=tag, case=mat,
                             matches=sum(case(raw, tag+str(i), (0, mat))['model']['id']==first
                                         for i in (1,2)), total=2))
        for tag, step in [('impl', 3000), ('short', 1500)]:
            item, = [p for p in raw['screen'][mat+'/random']['points'] if p['step']==step]
            eq = item['id']==case(raw, tag, (0, mat))['model']['id']
            rows.append(dict(kind='pilot_export', arm=tag, case=f'{step}/{mat}', matches=int(eq), total=1))
    return rows


def write(path, rows):
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf8') as f:
        csvout = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
        csvout.writeheader()
        for r in rows:
            csvout.writerow({k:format(v, '.10g') if isinstance(v, (float,np.floating)) else v
                             for k,v in r.items()})


def build(out):
    meta, raw = read()
    micro, codec = trials(raw)
    views, frames = scenes(raw)
    tables = dict(timings=timings(raw), paired=paired(raw), pilot=pilot(raw), stages=phases(raw),
                  micro=micro, codec=codec, views=views, frames=frames, lod=lod_curves(raw),
                  identity=crosscheck(meta, raw))
    out.mkdir(parents=True, exist_ok=True)
    for label, rows in tables.items():
        write(out/(label+'.csv'), rows)
        print(label, len(rows))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=HERE)
    build(ap.parse_args().out)
