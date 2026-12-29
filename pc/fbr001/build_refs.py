"""Maintainer-only regeneration. The 5060 Ti run needs no LF2 checkout or old weights."""
from pathlib import Path
from hashlib import sha256
import json
import statistics
import math
import sys

HERE = Path(__file__).resolve().parent
NAMES = ('weave','column','floor','crest')
PC_RAW = '55fd4ed5c07d7dae58c9d1865600ec253707ebcfd7ef55d3a6c4e0de6409aade'
LF_RAW = 'a1298bd1ce55d8aa69c32804607709b7f97152979a1f5a05f84624f541a7d8ef'


def pinned(path, digest):
    b = path.read_bytes().replace(b'\r\n',b'\n')
    if sha256(b).hexdigest()!=digest:
        raise ValueError('Expected pinned data '+str(path))
    return json.loads(b)


def compact(identifier,size,mse,normal):
    assert len(mse)==41
    ps = [-10*math.log10(max(x,1e-12)) for x in mse]
    return dict(id=identifier,size=size,l0=ps[0],q35=statistics.mean(x for i,x in enumerate(ps) if i%8),
                n0=normal,l5=ps[40])


def build(lf2):
    old = pinned(HERE.parent/'exp028/data/raw.json', PC_RAW)
    other = pinned(lf2/'lf2_004/data/raw.json', LF_RAW)
    r = dict(exp028=PC_RAW,lf2_004=LF_RAW,materials={})
    for name in NAMES:
        meta = old['materials'][name]
        row = other['refs'][name]
        assert row['ids']['source']==meta['source']
        one,two = {},{}
        for arm in ('bc7','b0_full','shift_xr2','FR0','FR3'):
            ob = old['compute'][name]['arms'][arm]
            model = meta['models'][arm]
            v = compact(model['id'],model['storage']['bytes'],ob['mse'],ob['normal95'])
            assert abs(v['q35']-ob['q35'])<1.e-9
            one[arm] = v
        for key,tag,size in [('b0_full','full',1756026),('b0_913','match',1403626)]:
            z = other['native'][name][tag+'-joint-alc']
            two[key] = compact(z['model'],size,[m['mse_channel'] for m in z['lods']],
                               z['lods'][0]['normal_ang_p95'])
        z = row['xr2']['joint-alc']
        two['shift_xr2'] = compact(z['id'],1407132,z['mse'],z['normal'])
        assert all(one[k]['id']==two[k]['id'] for k in ('b0_full','shift_xr2'))
        uv = dict(exp028=row['inputs']['pools'][-1],lf2_004=row['inputs']['fresh'],wrap=row['inputs']['wrap'])
        assert uv==r.setdefault('uv',uv)
        r['materials'][name] = dict(source=meta['source'],slot=meta['slot'],exp028=one,lf2_004=two)
    return r


if __name__=='__main__':
    doc = build(Path(sys.argv[1]))
    (HERE/'references.json').write_bytes((json.dumps(doc,sort_keys=True,indent=2)+'\n').encode())
