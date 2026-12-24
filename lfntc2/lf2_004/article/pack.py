"""Pack the two generations of Sponza captures into an offline HTML or a static site.

Run from the lfntc2 checkout, with the earlier PC captures at revision 35bf84c.
python lfntc2/lf2_004/article/pack.py ../pc-tree/pc/exp026/data article.html
python lfntc2/lf2_004/article/pack.py ../pc-tree/pc/exp026/data site --site

Pillow and NumPy required. Both captures must be materialized (git lfs pull).
"""
import argparse
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zlib

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
NEW = HERE.parents[1]/'lf2_004r/data'
MARKER = '<script id="figdata" type="application/json">'
OLD_SHA = 'deaaf8dd505f6bb5b204205492d5d6b765d4c640e4f08a5cb8d78cd4627f3f72'
NEW_SHA = 'c654c563bd7cb02f9d597f79fe1894e15d62c4ee84d1c45081bc3cbc0ec8490d'


def checked(path, expected):
    data = path.read_bytes()
    if path.suffix == '.json':
        data = data.replace(b'\r\n', b'\n')
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'Unexpected file {path}. Check archive revision and Git LFS.')
    return data


def read_archive(src, expected):
    m = json.loads(checked(src/'manifest.json', expected))
    raw = json.loads(checked(src/'raw.json', m['raw']))
    return m['pictures'],raw['captures']


def js(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',',':'))


def bundle(previous, pictures, data):
    old = read_archive(previous,OLD_SHA)
    new = read_archive(NEW,NEW_SHA)
    for k in ('reference','mask'):
        if old[1][k]['tracks'] != new[1][k]['tracks']:
            raise ValueError('Reference pixels, masks or cameras changed')
    for scene,files in data['frames'].items():
        rgb = {}
        result = {}
        for code in files:
            earlier = code.startswith('old_')
            k = code.removeprefix('old_')
            hashes,captures = old if earlier else new
            root = previous/'screenshots' if earlier else pictures
            rel = f'screenshots/{scene}/{k}.png'
            blob = checked(root/scene/(k+'.png'), hashes[rel])
            record = captures[k]['tracks'][scene]
            ref = new[1]['reference']['tracks'][scene]
            with Image.open(BytesIO(blob)) as img:
                pixels = np.asarray(img)
            if (pixels.shape != (810,1440,3) or ref['poses'] != record['poses']
                    or sha256(pixels.tobytes()).hexdigest() != record['rgb'][0]):
                raise ValueError(f'Camera or pixel mismatch in {rel}')
            rgb[code] = pixels
            if k in ('mask','reference'):
                result[code] = 'data:image/png;base64,' + b64encode(blob).decode()
        target = rgb['mask'].any(axis=2)
        if abs(100 * target.mean()-data['roi'][scene]) > 1e-6:
            raise ValueError(f'Coverage mismatch in {scene}')
        for code,expected in data['rgb'][scene].items():
            err = (rgb[code].astype(np.float64) - rgb['reference'])[target]
            if abs(10*np.log10(255**2 / np.mean(err**2))-expected) > 1e-6:
                raise ValueError(f'PSNR mismatch in {scene}/{code}')
            # Lossless transport. The canvas restores RGB bytes modulo 256.
            delta = np.subtract(rgb[code],rgb['reference'],dtype=np.uint8)
            result[code] = 'z:' + b64encode(zlib.compress(delta.tobytes(),6)).decode()
        yield scene,result


def build(page, output, previous, pictures, site=False):
    head,tail = page.split(MARKER)
    text,body = tail.split('</script>',1)
    data = json.loads(text)
    if site:
        output.mkdir(exist_ok=True,parents=True)
        folder = output/'frames'
        folder.mkdir(exist_ok=True)
        output = output/'index.html'
    packed = {}
    for name,frames in bundle(previous,pictures,data):
        if site:
            # One self-hosted asset per selected camera, including offline file:// use.
            fn = 'frames/'+name+'.js'
            (output.parent/fn).write_text(f'loadShot("{name}",'+js(frames)+');\n', encoding='utf8')
            packed[name] = fn
        else:
            packed[name] = frames
    data.update(offline=True,frames=packed)
    output.write_text(head+MARKER+js(data)+'</script>'+body,encoding='utf-8')
    print(f'Verified {len(packed)} camera pairs and 45 images. Wrote {output}')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('previous',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--pictures',type=Path,default=NEW/'screenshots')
    cli.add_argument('--site',action='store_true')
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Choose a new file or site directory.')
    build((HERE/'index.html').read_text('utf8'),args.output,args.previous,args.pictures,args.site)
