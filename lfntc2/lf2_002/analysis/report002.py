"""Recompute LF2-002 tables and figures from the two signed-off JSON archives. NumPy only."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RECEIPT = '15e425be80ed676fb1c15fcee95d6bab8d51bfd86c69c0d346e0063e54736108'
ARMS = ('xr2', 'base', 'large')


def digest(obj):
    text = json.dumps(obj, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n'
    return sha256(text.encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def scores(mse9):
    e = np.asarray(mse9, dtype='f8')
    require(e.shape == (41, 9) and np.isfinite(e).all() and e.min() >= 0, 'Invalid channel MSE')
    x = e.mean(axis=1)
    db = -10*np.log10(x.clip(min=1e-12))
    i = np.arange(41)
    interior = i % 8 != 0
    score = dict(q35=db[interior].mean(), mid14=db[interior & (i > 8) & (i < 24)].mean(),
                 lod0=db[0], lod2=db[16], l11=.2*x[0]+.4*x[::8].mean()+.4*x[4::8].mean())
    return score, db


def checked(archive):
    score, db = scores(archive['mse9'])
    spans = db[np.arange(41) % 8 != 0].reshape(5, 7).mean(axis=1)
    for key, value in dict(**score, endpoints=db[::8], spans=spans).items():
        require(np.allclose(value, archive[key], atol=1e-11, rtol=1e-10), 'Mismatch in '+key)
    return dict(**score, normal_p95_0=archive['normal_p95'][0],
                **{'span'+str(i): v for i, v in enumerate(spans)}), db


def prior_check(name, mat, prior):
    old = prior['main/0/'+name]
    ids = mat['ids']
    require((old['outputs']['base']['model']['source'], old['initial'],
             old['codec']['pools'][2], old['codec']['pools'][4]) ==
            (ids['source'], mat['warm']['initial'], ids['val'], ids['reserve']), 'Unpaired LF2-001')
    return mat['reference']['q35'] - old['codec']['diagnostics']['fp32']['q35']


def build():
    m = read(ROOT/'data/manifest.json')
    r = read(ROOT/'data/raw.json')
    require(digest(m) == RECEIPT and digest(r) == m['raw'] and digest(m['run']) == m['session'],
            'Unexpected LF2-002 archive')
    old = read(ROOT.parent/'lf2_001/data/raw.json')['training']
    p = m['run']['recipe']
    tables = {name: [] for name in ('screen', 'validation', 'holdout', 'lods', 'costs')}
    files, deltas = [], []
    for part, key in [('screen', 'screen'), ('main', 'validation')]:
        for n in p[part]['names']:
            mat = r[part][n]
            if part == 'main':
                deltas.append(prior_check(n, mat, old))
            warm = mat['warm']['trace']
            seconds = sum(x['seconds'] for x in warm)
            ref, _ = checked(mat['reference'])
            tables[key].append(dict(material=n, arm='warm', step=0, extra_s=0., **ref))
            tables['costs'].append(dict(part=part, material=n, arm='warm', steps=warm[-1]['step'],
                train_s=seconds, validation_s='', peak_MiB=max(x['memory']['allocated'] for x in warm)/2**20,
                params='', snapshots_B=0))
            for a in (p[part]['arms'] if part == 'screen' else ARMS):
                model = mat['models'][a]
                size = 0
                for t in model['curve']:
                    step = t['step']
                    sums, _ = checked(t['validation'])
                    elapsed = sum(x['seconds'] for x in model['trace'] if x['step'] <= step)
                    tables[key].append(dict(material=n, arm=a, step=step, extra_s=elapsed, **sums))
                    if 'file' in t:
                        files.append(t['file'])
                        size += t['file']['bytes']
                require(abs(elapsed-model['seconds']) < 1e-7, 'Training time mismatch')
                tables['costs'].append(dict(part=part, material=n, arm=a, steps=step, train_s=elapsed,
                    validation_s=model['validation_s'], peak_MiB=model['memory']['allocated']/2**20,
                    params=model['parameters'], snapshots_B=size))
                if part != 'main':
                    continue
                best = max(model['curve'], key=lambda v: (v['validation']['q35'],
                           v['validation']['mid14'], v['validation']['lod2'], -v['step']))
                ev = mat['holdout'][a]
                require(best['step'] == mat['selection']['steps'][a] == ev['step'] and
                        best['file']['sha'] == ev['sha'], 'Wrong checkpoint')
                metrics = ev['metrics']
                sums, db = checked(metrics)
                tables['holdout'].append(dict(material=n, arm=a, step=ev['step'], **sums,
                    teacher=int(a == mat['selection']['teacher']), sha256=ev['sha']))
                for i, (value, e) in enumerate(zip(db, metrics['mse9'])):
                    tables['lods'].append(dict(material=n, arm=a, lod=i/8, psnr=value, mse=np.mean(e),
                        normal_p95=metrics['normal_p95'][i], rgb_sse=sum(e[:3]), xyz_sse=sum(e[3:6]),
                        rough_mse=e[6], metal_mse=e[7], ao_mse=e[8]))
    print('LF2-001 vs warm max absolute Q35 difference', max(map(abs, deltas)))
    print('Snapshots, bytes, max reload error', len(files), sum(f['bytes'] for f in files),
          max(f['reload_max'] for f in files))
    samples = r['telemetry']['samples']
    print('GPU samples, span, median %, peak MiB, peak C', len(samples), samples[-1][0]-samples[0][0],
          median(t[2] for t in samples), max(t[3] for t in samples), max(t[6] for t in samples))
    for a in ('warm', *ARMS):
        values = [t[2] for t in samples if t[1].startswith('main/') and t[1].endswith('/'+a)]
        print(a, 'samples, median GPU %', len(values), median(values))
    return tables


def paired_cpu():
    """Independent exploratory rows. Only compare identical pools and identical phases."""
    with (HERE/'pilot/paired.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    phases = ('float', 'fast', 'qat', 'pick', 'final', 'final_reserved')
    names = ('weave', 'column', 'floor', 'crest')
    by_key = {(r['material'], r['phase'], int(r['added_steps'])): r for r in rows}
    require(len(by_key) == len(rows) == 2*len(phases)*len(names), 'Invalid CPU pairs')
    for name in names:
        for phase in phases:
            x, y = (by_key[name, phase, k] for k in (0, 768))
            yield dict(material=name, phase=phase, pool='reserved' if phase == 'final_reserved' else 'val',
                       **{k: float(y[k])-float(x[k]) for k in ('q35', 'mid14', 'lod0', 'lod2')})


def write(path, data):
    with path.open('w', encoding='utf8', newline='') as f:
        output = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
        output.writeheader()
        for row in data:
            output.writerow({k: f'{v:.10g}' if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


if __name__ == '__main__':
    from figures002 import render
    tables = build()
    for name, rows in tables.items():
        write(HERE/(name+'.csv'), rows)
    render(HERE, tables)
    for arm in ARMS:
        chosen = [r for r in tables['holdout'] if r['arm'] == arm]
        print(arm, {k: round(mean(r[k] for r in chosen), 6) for k in
                    ('q35', 'mid14', 'lod0', 'lod2', 'normal_p95_0', 'l11')})
    deltas = [r for r in paired_cpu() if r['pool'] == 'reserved']
    print('Separate CPU BC7 reserve', {k: round(mean(r[k] for r in deltas), 6)
                                       for k in ('q35', 'mid14', 'lod0', 'lod2')})
