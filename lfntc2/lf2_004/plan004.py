"""LF2-004. Two B0 budgets and a frozen LF2-003 XR2 control. No teacher files."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE.parent/'runs/lf2_004'
DEST = HERE/'data'
sys.path.insert(0, str(HERE.parent/'lf2_003'))
import plan003 as previous
import codec003 as co3
import study003 as st3
import verify003 as v3
from plan003 import (ARM, B0, MODES, alc, atomic, c, c9, digest, enc, ev, f2, fit, grids, held_uv,
                     k, net, old, p9, pc, prev, progress, q1, read, require, save, sha, source,
                     tag, uv_id, validation_score)

LABEL = 'LF2-004'
PARENT = 'db4882dc85ece59e9d421869b5a6028067cf3a74'
RECEIPT = 'e8ee2579f320b9a507df0b580dcd4991de7ecaa5c3cf4c7f5ecbea58fda70245'
FILES = ('plan004.py','train004.py','layers004.py','codec004.py','study004.py',
         'verify004.py','run_lf2_004.py')
MATCH = 'b0_matched'
ARMS = (B0, MATCH)


def signature():
    m = read(previous.DEST/'manifest.json')
    require(digest(m)==RECEIPT and previous.signature()==m['run']['code'],'LF2-003 dependency mismatch')
    return digest([RECEIPT,{n:sha((HERE/n).read_bytes().replace(b'\r\n',b'\n')) for n in FILES}])


def recipe(smoke):
    p = previous.recipe(smoke)
    a = p['lf3']
    cfg = prev.recipe(smoke)
    p['lf4'] = dict(names=a['names'],arms=list(ARMS),warm=p['knots'][-1],seed=0,
                    starts=a['starts'],joint_at=a['starts'][-1],modes=list(MODES),
                    batch=cfg['main']['batch'],stream=cfg['stream'],eps=cfg['eps'],
                    lr_grid=cfg['lr_grid'],lr_head=cfg['lr_head'],lr_end=cfg['lr_end'],
                    save_every=cfg['save_every'],log_every=cfg['log_every'],
                    menu=list(alc.MENU),anchor_db=.05,byte_gap=.0025)
    require(cfg['main']['knots']==a['starts'][1:],'Different continuation knots')
    if not smoke:
        b,m,x = [pc.budget(p,k)['total'] for k in (*ARMS,ARM)]
        require((b,m,x)==(1756026,1403626,1407132) and abs(x/m-1)<=p['lf4']['byte_gap'],
                'Unexpected 1K budgets')
    return p


def branches(cfg):
    return [tag(i) for i in cfg['starts']]+['joint']


def products(cfg):
    return [a+'-'+mode for a in branches(cfg) for mode in MODES]


def prefix(arm):
    return {B0:'full',MATCH:'match'}[arm]


def label(arm,product):
    return prefix(arm)+'-'+product


def path_of(s, name, arm, step):
    return s.path/'states'/name/prefix(arm)/(tag(step)+'.pt')


def prior():
    # Recompute the approved measurements. Never resolve the old Windows model paths.
    m = v3.verify(previous.DEST)
    require(digest(m)==RECEIPT,'Wrong LF2-003 archive')
    raw = read(previous.DEST/'raw.json')
    require(m['raw']==digest(raw) and raw['decision']['start']['chosen']=='s6000'
            and raw['decision']['all']['chosen']=='joint','Wrong XR2 comparator')
    two = read(prev.DEST/'raw.json')['main']
    out = {}
    keys = products(recipe(False)['lf4'])
    for name,r in raw['training'].items():
        base = r['b0']
        def ref(key):
            x = raw['native'][name][key]
            return dict(id=x['model'],values=x['values'],mse=[z['mse_channel'] for z in x['lods']],
                        normal=x['lods'][0]['normal_ang_p95'])
        out[name] = dict(ids=raw['refs'][name]['ids'],inputs=base['inputs'],initial=base['initial'],
                         streams={str(t['step']):t['stream'] for t in two[name]['models']['xr2']['trace']},
                         tail=base['model']['tail_hash'],anchor=ref('b0'),
                         xr2={key:ref(key) for key in keys})
    return out


def context(s,name,x):
    ctx = co3.context(s,name,x)
    if not s.smoke:
        require(ctx[-1]==s.refs[name]['inputs'],'UV pools or Joint stream differ from LF2-003')
    return ctx


def decision(cfg,rows):
    # One primary endpoint for both arms, no tuning on LF2-003 readbacks.
    steps = [tag(i) for i in cfg['starts']]
    return dict(primary='joint-alc', joint_at=cfg['joint_at'], controls={
        arm:previous.rank({n:row[arm]['enc'] for n,row in rows.items()},steps,'pick') for arm in ARMS})
