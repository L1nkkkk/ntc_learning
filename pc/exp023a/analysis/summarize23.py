"""Reproduce EXP-023A tables from pinned public records. Python 3.10+, no GPU."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PC = HERE.parents[1]
RECEIPT = 'dbd85d4ef342bfa196116c260c5bd3e3a3b50a5fa24c930dee218a1fb90da156'
PIN = {
    'exp021b/materials.json': 'e898c55aa1ba378a0a8a1b7f058fd82d875a9a100d71d2851f41a131a824437e',
    'exp021b/data/b2/raw.json': '33f604c8872d0a37b946934325f0a738fb20bd4effcda0ffcf17d2a45657aca3',
    'exp021b/data/b3/raw.json': '7d9c56cc7bce341772d7d2785993bb9113e306e54ce1c8be9bc44a2729fa94fd',
    'exp021b/data/b4/raw.json': '12d2188427cc7c22f9d5437016bb234e794c3053d78a7f9faa8e4648974dedda',
    'exp022a/data/quality.json': 'd50d832577b374561c6b91d26f0b6e9b705f3bcb273058e9762f339916bc732a',
}
TRACKS = ('pull', 'pan', 'ground', 'glint')
ARCH = ('B0', 'G2')
ARMS = {'256': ('B2', 'L', 'R', 'N', 'NR', 'F', 'FR'), 'native': ('L', 'R', 'F', 'FR')}
STEPS = ('float', 'clipped', 'u8', 'bc7', 'refit')
ATTR = dict(albedo=3, normal=3, roughness=1, metalness=1, ao=1)
ALL = list(range(41))
INNER = [i for i in ALL if i % 8]
SLICES = dict(lod0=[0], int6=ALL[::8], inner35=INNER, all41=ALL,
              intra21=[i for i in INNER if i // 8 % 2 == 0],
              cross14=[i for i in INNER if i // 8 % 2])
SLICES.update({f'span{j}{j+1}': list(range(j*8+1, j*8+8)) for j in range(5)})


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, digest):
    # Git may check out text files with CRLF.
    src = path.read_text(encoding='utf-8').encode()
    require(hashlib.sha256(src).hexdigest() == digest, f'Archive changed: {path}')
    return json.loads(src)


def db(mse):
    return -10 * math.log10(max(mse, 1e-12))


def load():
    base = PC / 'exp023a/data'
    manifest = read(base / 'manifest.json', RECEIPT)
    require(manifest['run']['smoke'] is False, 'Formal archive required')
    raw = {k: read(base / f'{k}.json', sha) for k, sha in manifest['raw'].items()}
    mats, b2, b3, b4, q22 = [read(PC / f, sha) for f, sha in PIN.items()]
    # Mask indices 1..6 use the material file order, not sorted manifest keys.
    sizes = {m['name']: m['side'] for m in mats}
    require(set(sizes) == set(manifest['run']['materials']) and len(sizes) == 6, 'Materials')
    parent = {(m['arch'], m['name']): r for r in b2['models']
              if (m := r['model'])['grid'] == 256}
    old = {(m['arch'], m['name'], m['side']): r for r in b3['models'] if (m := r['model'])}
    grid = {('256', a, 'B2', n): r for (a, n), r in parent.items()}
    for r in raw['models']:
        m = r['model']
        a, n, h, s = (m[k] for k in ('arch', 'name', 'side', 'stage'))
        key = ('256' if h == 256 else 'native', a, s, n)
        require(key not in grid and h in (256, sizes[n]), f'Duplicate or wrong size: {key}')
        prev = old[a, n, h]
        st = m['stats']
        require(st['parent'] == parent[a, n]['model']['id'] and
                st['previous'] == prev['model']['id'], f'Parent: {key}')
        if s == 'L':
            require(st['archived_blocks'] and m['id'] == prev['model']['id'] and
                    r['gpu_values'] == prev['gpu_values'] and r['quality'] == prev['quality'],
                    f'Baseline mismatch: {key}')
        require(all(m[k] == prev['model'][k] for k in ('bc7', 'tail', 'fp16')), f'Budget: {key}')
        require(all(len(st['mse'][step]) == 41 for step in STEPS), f'Stage profile: {key}')
        grid[key] = r
    require(set(grid) == {(size, a, s, n) for size, arms in ARMS.items()
                          for a in ARCH for s in arms for n in sizes}, 'Model matrix')
    for key, r in grid.items():
        require([q['lod'] for q in r['quality']] == [i/8 for i in ALL], f'Scales: {key}')
        for q in r['quality']:
            mse = sum(q[k+'_mse']*w for k, w in ATTR.items())/9
            require(abs(mse - q['mse_channel']) < 1e-8 and
                    abs(db(q['mse_channel']) - q['psnr_channel']) < 1e-6, f'MSE: {key}')
    clips = {c['track']: c['arms'] for c in raw['quality']}
    require(len(raw['quality']) == 4 and set(clips) == set(TRACKS), 'Track matrix')
    history = {c['key']: c for c in b4['clips']}
    matches = {c['track']: c['arms'] for c in q22 if c['af'] == 1}
    refs = {}
    for t, arms in clips.items():
        ref = refs[t] = history[f'native-{t}-af1']
        prior = matches[t]
        cov = arms['mask']['coverage']
        require(len(cov) == 120 and cov == prior['mask']['coverage'], f'Mask: {t}')
        require([sum(x['material_pixels'][1:]) for x in ref['coverage']] ==
                [x['target'] for x in cov], f'Coverage: {t}')
        hashes = [x['sha256'] for x in ref['arms']['reference']['frames']]
        require(len(hashes) == 120 and hashes == arms['reference']['hashes'] ==
                prior['reference']['hashes'], f'Reference: {t}')
        for a, v in zip(ARCH, ('V0', 'V2')):
            require(arms[a+'_L']['hashes'] == arms[a+'_old']['hashes'] ==
                    prior[v]['hashes'], f'Replay drift: {t} {a}')
            for s in (*ARMS['native'], 'old'):
                data = arms[a+'_'+s]
                frames = data['frames']
                require([f['reference'] for f in frames] == hashes and
                        [f['sha256'] for f in frames] == data['hashes'], f'Frames: {t} {a} {s}')
    return sizes, grid, clips, refs


def profile(rr):
    return {section: mean(r['quality'][i]['psnr_channel'] for r in rr for i in ids)
            for section, ids in SLICES.items()}


def models(tables, names, grid):
    for size, arms in ARMS.items():
        for a in ARCH:
            by_arm = {}
            for s in arms:
                rr = [grid[size, a, s, n] for n in names]
                tag = dict(size=size, arch=a, arm=s)
                by_arm[s] = {}
                for n, r in zip(names, rr):
                    p = by_arm[s][n] = profile([r])
                    tables['materials'].append(dict(**tag, material=n, side=r['model']['side'], **p,
                        normal0_deg=r['quality'][0]['normal_ang_mean'],
                        normal35_deg=mean(r['quality'][i]['normal_ang_mean'] for i in INNER),
                        inner_mse=mean(r['quality'][i]['mse_channel'] for i in INNER)))
                tables['profiles'].append(dict(**tag, **profile(rr)))
                for section in ('lod0', 'inner35', 'span45'):
                    qq = [r['quality'][i] for r in rr for i in SLICES[section]]
                    parts = {k: mean(q[k+'_mse'] for q in qq)*w for k, w in ATTR.items()}
                    total = sum(parts.values())
                    tables['attributes'].append(dict(**tag, section=section,
                        normal_deg=mean(q['normal_ang_mean'] for q in qq),
                        **{k+'_db': mean(q[k+'_psnr'] for q in qq) for k in ATTR},
                        **{k+'_pct': 100*v/total for k, v in parts.items()}))
                for i in ALL:
                    point = dict(**tag, lod=i/8, vulkan_db=mean(r['quality'][i]['psnr_channel'] for r in rr))
                    if s != 'B2':
                        point.update({k: mean(db(r['model']['stats']['mse'][k][i]) for r in rr)
                                      for k in STEPS})
                    tables['lod'].append({**{k: '' for k in STEPS}, **point})
                if s == 'B2':
                    continue
                mm = [r['model'] for r in rr]
                ranges = [z for m in mm for z in m['stats']['ranges']]
                frac = sum(z['outside'] for z in ranges) / sum(z['count'] for z in ranges)
                for section in ('lod0', 'inner35'):
                    step_db = {k: mean(db(m['stats']['mse'][k][i]) for m in mm for i in SLICES[section])
                               for k in STEPS}
                    tables['stages'].append(dict(**tag, section=section, outside_pct=100*frac,
                        **step_db, vulkan_db=profile(rr)[section]))
                budget = {k: sum(m[k] for m in mm) for k in ('bc7', 'fp16', 'tail')}
                total = sum(budget.values())
                tables['costs'].append(dict(**tag, **budget, total=total,
                    bpp=8*total/sum(m['side']**2 for m in mm),
                    encoding_s=sum(m['stats']['encoding_s'] for m in mm),
                    refitting_s=sum(m['stats']['refitting_s'] for m in mm),
                    peak_torch_bytes=max(m['stats']['peak_torch_bytes'] for m in mm)))
            for c, b in [('R','L'), ('N','L'), ('NR','R'), ('F','N'), ('FR','NR'),
                         ('F','L'), ('FR','R'), ('FR','F'), ('FR','L'), ('FR','B2')]:
                if c in arms and b in arms:
                    delta = {k: [by_arm[c][n][k]-by_arm[b][n][k] for n in names]
                             for k in ('lod0', 'inner35', 'intra21', 'cross14')}
                    tables['factors'].append(dict(size=size, arch=a, test=c, base=b,
                        **{k: mean(v) for k, v in delta.items()},
                        **{k+'_wins': sum(x>0 for x in v) for k, v in delta.items()}))


def frame_stats(frames, reference):
    """Separate a scalar DC component per target frame, without modifying images."""
    bias = [f['target_rgb_mean_u8']-r['target_rgb_mean_u8']
            for f, r in zip(frames, reference, strict=True)]
    target = mean(f['target_mse'] for f in frames)
    dc = mean((v/255)**2 for v in bias)
    require(target >= dc-1e-10, 'Inconsistent target means')
    return dict(target_mse=target, target_db=db(target), full_db=db(mean(f['mse'] for f in frames)),
                mean_bias_u8=mean(bias), dc_mse=dc, dc_pct=100*dc/target if target else 0,
                residual_db=db(target-dc))


def compare_frames(test, base):
    xs = [x['target_mse'] for x in test]
    ys = [y['target_mse'] for y in base]
    diff = [db(x)-db(y) for x, y in zip(xs, ys, strict=True)]
    return dict(delta_db=db(mean(xs))-db(mean(ys)), wins=sum(d>0 for d in diff),
                ties=sum(d==0 for d in diff), worst_frame_db=min(diff), best_frame_db=max(diff))


def gate(score, inner_delta):
    return (score['delta_db'] >= 0.5 and score['delta_jod'] >= 0 and
            score['min_delta_jod'] >= -0.10 and inner_delta >= 0)


def replay(tables, names, clips, refs):
    cache = {}
    for t in TRACKS:
        arms = clips[t]
        cov = arms['mask']['coverage']
        total = sum(f['target'] for f in cov)
        ref = refs[t]
        frac = {n+'_pct': 100*sum(f['material_pixels'][i] for f in ref['coverage'])/total
                for i, n in enumerate(names, 1)}
        tables['coverage'].append(dict(track=t, target_pct=100*total/(120*2560*1440),
            lod0_pct=100*sum(f['zero'] for f in cov)/total,
            lod01_open_pct=100*sum(f['fractional01'] for f in cov)/total, **frac))
        for a in ARCH:
            for s in ('old', *ARMS['native']):
                key = a+'_'+s
                record = arms[key]
                stats = frame_stats(record['frames'], ref['arms']['reference']['frames'])
                cache[t, key] = dict(**stats, jod=record['jod'])
                tables['quality'].append(dict(track=t, model=key, **cache[t, key]))
    variants = [a+'_'+s for a in ARCH for s in ('old', *ARMS['native'])]
    per_arm = {}
    for key in variants:
        rows = [cache[t, key] for t in TRACKS]
        record = dict(model=key, target_db=mean(r['target_db'] for r in rows),
                      pooled_db=db(mean(r['target_mse'] for r in rows)),
                      jod=mean(r['jod'] for r in rows))
        tables['scene'].append(record)
        per_arm[key] = record
    pairs = [(a+'_'+c, a+'_'+b) for a in ARCH for c, b in
             [('R','L'), ('F','L'), ('FR','L'), ('FR','R'), ('FR','F')]]
    pairs += [('G2_'+s, 'B0_'+s) for s in ARMS['native']]
    pairs += [('G2_F', 'B0_FR')]
    for c, b in pairs:
        parts = []
        for t in TRACKS:
            test, base = clips[t][c]['frames'], clips[t][b]['frames']
            testrow, baserow = cache[t, c], cache[t, b]
            diff = compare_frames(test, base)
            dc = baserow['dc_mse']-testrow['dc_mse']
            gain = baserow['target_mse']-testrow['target_mse']
            row = dict(test=c, base=b, track=t, **diff,
                       delta_jod=testrow['jod']-baserow['jod'],
                       mse_reduction=gain, dc_reduction=dc, residual_reduction=gain-dc,
                       delta_residual_db=testrow['residual_db']-baserow['residual_db'],
                       glint_93_119_db=compare_frames(test[93:], base[93:])['delta_db']
                       if t == 'glint' else '')
            parts.append(row)
            tables['pairs'].append(row)
        summary = dict(test=c, base=b, delta_db=mean(p['delta_db'] for p in parts),
            delta_pooled_db=per_arm[c]['pooled_db']-per_arm[b]['pooled_db'],
            delta_jod=mean(p['delta_jod'] for p in parts),
            min_delta_jod=min(p['delta_jod'] for p in parts),
            min_delta_db=min(p['delta_db'] for p in parts),
            wins=sum(p['wins'] for p in parts), ties=sum(p['ties'] for p in parts))
        for t in TRACKS:
            for k in ('db','jod'):
                summary[f'without_{t}_{k}'] = mean(p['delta_'+k] for p in parts if p['track'] != t)
        tables['summary'].append(summary)
    primary = next(x for x in tables['summary'] if (x['test'], x['base']) == ('G2_FR', 'G2_L'))
    inner = next(x['inner35'] for x in tables['factors'] if
                 (x['size'], x['arch'], x['test'], x['base']) == ('native','G2','FR','L'))
    tables['gate'].append(dict(test='G2_FR', base='G2_L', delta_db=primary['delta_db'],
        delta_jod=primary['delta_jod'], min_delta_jod=primary['min_delta_jod'],
        delta_inner35=inner, passed=gate(primary, inner)))


def build(source=None):
    sizes, grid, clips, refs = source or load()
    tables = defaultdict(list)
    models(tables, sizes, grid)
    replay(tables, sizes, clips, refs)
    return tables


def write_tables(out, tables):
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        with (out/f'{name}.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f'{x:.9g}' if isinstance(x, float) else x for k, x in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE)
    parser.add_argument('--html', type=Path, help='Also export a standalone interactive HTML file')
    args = parser.parse_args()
    from charts23 import lod_figure, viewer
    source = load()
    tables = build(source)
    write_tables(args.out, tables)
    (args.out/'lod.svg').write_text(lod_figure(tables['lod']), encoding='utf-8', newline='\n')
    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(viewer(tables, source[2]), encoding='utf-8', newline='\n')
    print(f'Checked {RECEIPT}, 24 matched models, 960 matched frames')
    print(tables['gate'][0])


if __name__ == '__main__':
    main()
