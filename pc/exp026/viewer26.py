"""Use the EXP-025 blind comparison controls with both EXP-026 routes."""
from base64 import b64encode
from itertools import combinations
import json
import re
from plan26 import MODES, WORK, digest, old, progress, read, require

LABELS = dict(g2_full='G2 · Rank2',shift_xr2='Shift · XR2',phase_xr2='Phase · XR2',
              shift_r2='Shift · Rank2',g2_xr2='G2 · XR2',shift952='Shift · XR2 缩网格',
              g2_basis='G2 · 换基',b0_full='B0 同网格',b0_matched='B0 近等字节',
              reference='参考',bc7='直接 BC7')


def template(route):
    require(set(MODES)==set(LABELS) and route in ('walk','holdout'),'Viewer labels or route')
    html = (old.HERE/'compare.html').read_text('utf8')
    html = html.replace('EXP-025','EXP-026').replace('run_exp025.py','run_exp026.py')
    for name,value in [('label',LABELS),('pairs',list(combinations(LABELS,2)))]:
        html,n = re.subn('^const '+name+'=.*$',lambda _: 'const '+name+'='+json.dumps(
                         value,ensure_ascii=False)+';',html,flags=re.M)
        require(n==1,'Viewer template changed')
    if route=='holdout':
        html = html.replace('walk.rgb','holdout.rgb').replace('漫游','留出路线')
    return html


def export(root):
    manifest,raw = read(root/'manifest.json'),read(root/'raw.json')
    meta = manifest['run']
    shots = {}
    for name in manifest['pictures']:
        _,shot,filename = name.split('/')
        shots.setdefault(shot,{})[filename[:-4]] = b64encode((root/name).read_bytes()).decode('ascii')
    folder = WORK/('smoke' if meta['smoke'] else 'full')/digest(meta)[:16]
    folder.mkdir(parents=True,exist_ok=True)
    for route,filename in [('walk','compare.html'),('holdout','compare-holdout.html')]:
        params = dict(smoke=meta['smoke'],shots=shots,width=meta['recipe']['width'],height=meta['recipe']['height'],
                      walk={arm:record['tracks'][route]['rgb'] for arm,record in raw['captures'].items()})
        html = template(route).replace('/*DATA*/null',json.dumps(params,separators=(',',':')))
        (folder/filename).write_text(html,encoding='utf8')
        progress(f'Open {folder/filename} | optional local motion folder {folder/"captures"}')
