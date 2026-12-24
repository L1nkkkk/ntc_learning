"""Recompute paper results from paired EXP-026 / LF2-004R archives.

Run from the lfntc2 worktree, with the other worktree at 35bf84c.
python lfntc2/paper/replay.py ../pc-copy/pc/exp026/data > replay.csv
Pass --pictures to verify materialized screenshots (requires NumPy and Pillow).
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

NEW = Path(__file__).resolve().parents[1] / 'lf2_004r' / 'data'
PINS = ('deaaf8dd505f6bb5b204205492d5d6b765d4c640e4f08a5cb8d78cd4627f3f72',
        'c654c563bd7cb02f9d597f79fe1894e15d62c4ee84d1c45081bc3cbc0ec8490d')
ARMS = ('bc7', 'b0_full_joint', 'b0_matched', 'shift_xr2', 'b0_full')
STILLS = ('floor', 'crest', 'weave', 'atrium', 'fabric')
ROUTES = ('walk', 'holdout')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path, expected):
    data = path.read_bytes().replace(b'\r\n', b'\n')
    require(hashlib.sha256(data).hexdigest() == expected, str(path))
    return json.loads(data)


def archive(folder, pin):
    manifest = read(folder / 'manifest.json', pin)
    return manifest['pictures'], read(folder / 'raw.json', manifest['raw'])


def image(folder, archive_pair, name, arm):
    import numpy as np
    from PIL import Image
    pictures, raw = archive_pair
    rel = f'screenshots/{name}/{arm}.png'
    path = folder / rel
    require(hashlib.sha256(path.read_bytes()).hexdigest() == pictures[rel], rel)
    with Image.open(path) as im:
        a = np.asarray(im)
    rgb = raw['captures'][arm]['tracks'][name]['rgb']
    require(a.shape == (810, 1440, 3) and a.dtype == np.uint8 and
            [hashlib.sha256(a.tobytes()).hexdigest()] == rgb, rel)
    return a


def scores(old, new, new_png=None):
    earlier, current = archive(old, PINS[0]), archive(new, PINS[1])
    a, b = earlier[1], current[1]
    require(a['pixels'] == b['coverage'], 'pixel bucket mismatch')
    for key in ('reference', 'mask'):
        require(a['captures'][key]['tracks'] == b['captures'][key]['tracks'], key)
    for c in a['controls'].values():
        for key, size in [('reference', 33554424), ('bc7', 4194384), ('tail', 8184)]:
            require(sum(f['size'] for f in c[key]) == size, key)
    for name in STILLS + ROUTES:
        n = 1 if name in STILLS else 60
        poses = b['captures']['reference']['tracks'][name]['poses']
        require(len(b['coverage'][name]) == n, name)
        for arm in ARMS:
            data = a if arm == 'bc7' else b
            track = data['captures'][arm]['tracks'][name]
            require(track['poses'] == poses and len(track['rgb']) == n, arm)
        if new_png and n == 1:
            import numpy as np
            ref = image(new_png, current, name, 'reference').astype(np.int32)
            mask = image(new_png, current, name, 'mask').any(axis=2)
            require(mask.sum() == sum(b['coverage'][name][0][1:]), name)
            require(np.array_equal(ref, image(old, earlier, name, 'reference')), name)
            require(np.array_equal(mask, image(old, earlier, name, 'mask').any(axis=2)), name)
        for i in range(n):
            pixels = sum(b['coverage'][name][i][1:])
            errors = []
            for arm in ARMS:
                src = earlier if arm == 'bc7' else current
                sse = sum(src[1]['errors'][name][i][arm]['sse'][1:])
                if new_png and n == 1:
                    im = image(old if arm == 'bc7' else new_png, src, name, arm)
                    require(int(((im[mask] - ref[mask]) ** 2).sum()) == sse, arm)
                errors.append(sse)
            yield name, i, pixels, *errors


def emit(rows):
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['track', 'frame', 'pixels'] + [a+'_sse' for a in ARMS]
                     + [a+'_db' for a in ARMS])
    for track, frame, count, *errors in rows:
        writer.writerow([track, frame, count, *errors] +
                        [f'{10*math.log10(3*255**2*count/e):.9f}' for e in errors])


def results(rows):
    yield from rows
    for key, names in [('stills', STILLS), ('walk', ['walk']), ('holdout', ['holdout'])]:
        values = [r[2:] for r in rows if r[0] in names]
        yield (key, 'pooled', *map(sum, zip(*values)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('old', type=Path)
    p.add_argument('--new', type=Path, default=NEW)
    p.add_argument('--pictures', action='store_true')
    p.add_argument('--png-root', type=Path, help='Optional LF2 screenshot data directory')
    args = p.parse_args()
    root = (args.png_root or args.new) if args.pictures else None
    emit(results(list(scores(args.old, args.new, root))))
