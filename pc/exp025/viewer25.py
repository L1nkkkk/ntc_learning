"""Portable HTML with the 25 rendered images and 5 material masks embedded."""
from base64 import b64encode
import json
from plan25 import HERE, WORK, digest, progress, read


def export(root):
    manifest,raw = read(root/'manifest.json'),read(root/'raw.json')
    meta = manifest['run']
    shots = {}
    for name in manifest['pictures']:
        _,shot,filename = name.split('/')
        shots.setdefault(shot,{})[filename[:-4]] = b64encode((root/name).read_bytes()).decode('ascii')
    params = dict(smoke=meta['smoke'],shots=shots,width=meta['recipe']['width'],height=meta['recipe']['height'],
                  walk={arm:record['tracks']['walk']['rgb'] for arm,record in raw['captures'].items()})
    folder = WORK/('smoke' if meta['smoke'] else 'full')/digest(meta)[:16]
    folder.mkdir(parents=True,exist_ok=True)
    target = folder/'compare.html'
    template = (HERE/'compare.html').read_text('utf8')
    target.write_text(template.replace('/*DATA*/null',json.dumps(params,separators=(',',':'))),encoding='utf8')
    progress(f'Open {target} | optional local motion folder {folder/"captures"}')
