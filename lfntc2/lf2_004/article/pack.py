"""Build an offline copy of the article from EXP-026 (35bf84c, with Git LFS).

From the lfntc2 branch, with a separate checkout of the PC archive:
    python lfntc2/lf2_004/article/pack.py ../pc-copy/pc/exp026/data LFNTC-XR2.html
Requires numpy and Pillow. The destination must be a new file.
"""
import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import zlib

import numpy as np
from PIL import Image


def checked(path, expected, text=False):
    data = path.read_bytes()
    if text:
        data = data.replace(b'\r\n', b'\n')
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'Unexpected file {path}. Check EXP-026 revision and Git LFS.')
    return data


def encode(blob):
    return b64encode(blob).decode('ascii')


def pack(archive, output):
    manifest = json.loads(checked(archive/'manifest.json',
        'deaaf8dd505f6bb5b204205492d5d6b765d4c640e4f08a5cb8d78cd4627f3f72', text=True))
    raw = json.loads(checked(archive/'raw.json',
        '15b7815ad7f0b15765c33b39e8305cdad03ad54f973143e4c592601cd508fab8', text=True))
    page = Path(__file__).with_name('index.html').read_text(encoding='utf-8')
    marker = '<script id="figdata" type="application/json">'
    head, tail = page.split(marker)
    data, body = tail.split('</script>', 1)
    cfg = json.loads(data)
    for scene, frames in cfg['frames'].items():
        rgb = {}
        for name in frames:
            rel = f'screenshots/{scene}/{name}.png'
            blob = checked(archive/rel, manifest['pictures'][rel])
            record = raw['captures'][name]['tracks'][scene]
            ref = raw['captures']['reference']['tracks'][scene]
            with Image.open(archive/rel) as image:
                pixels = np.asarray(image)
            if (pixels.shape != (810, 1440, 3) or record['poses'] != ref['poses']
                    or sha256(pixels.tobytes()).hexdigest() != record['rgb'][0]):
                raise ValueError(f'Camera or pixel mismatch in {rel}')
            rgb[name] = pixels
            if name in ('mask', 'reference'):
                frames[name] = 'data:image/png;base64,' + encode(blob)
        target = rgb['mask'].any(axis=2)
        if abs(100 * target.mean() - cfg['roi'][scene]) > 1e-6:
            raise ValueError(f'Unexpected target coverage in {scene}')
        for name, expected in cfg['rgb'][scene].items():
            err = (rgb[name].astype(np.float64) - rgb['reference'])[target]
            score = 10 * np.log10(255**2 / np.mean(err**2))
            if abs(score - expected) > 1e-6:
                raise ValueError(f'Unexpected PSNR in {scene}/{name}')
            # Unsigned byte differences wrap modulo 256. The viewer adds them back.
            diff = np.subtract(rgb[name], rgb['reference'], dtype=np.uint8)
            frames[name] = 'z:' + encode(zlib.compress(diff.tobytes(), 6))
    cfg['offline'] = True
    data = json.dumps(cfg, ensure_ascii=False, separators=(',', ':'))
    with output.open('x', encoding='utf-8', newline='\n') as f:
        f.write(head + marker + data + '</script>' + body)
    print(f'Verified {len(cfg["frames"])} views and wrote {output}')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    pack(args.archive, args.output)
