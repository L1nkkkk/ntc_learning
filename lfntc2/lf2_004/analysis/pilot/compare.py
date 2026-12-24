"""Read the two 256 CPU pilots and independently sum the LF2-003 native report rows.
Use: python compare.py (requires only the standard library)."""
import sys
import csv
from pathlib import Path
from statistics import mean
import math
import io

HERE = Path(__file__).resolve().parent
N = ('weave','column','floor','crest')
keys = ('q35','lod0','mid14','lod2')
phases = ('float','fast','qat','pick','final','final_reserved')
models = ('b0','s0-pick','s6000-pick','s6000-alc','joint-pick','joint-alc')


def read(path,fields):
    paths = {'b0.csv':HERE/'b0.csv',
             'xr2.csv':HERE.parents[2]/'lf2_002/analysis/pilot/paired.csv',
             'native.csv':HERE.parents[2]/'lf2_003/analysis/native.csv'}
    with paths[path].open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    data = {tuple(r[k] for k in fields):[float(r[k]) for k in keys] for r in rows}
    assert len(data)==len(rows) and all(math.isfinite(v) for r in data.values() for v in r)
    return data


def diff(x,y):
    return [a-b for a,b in zip(x,y, strict=True)]


def emit(w,kind,phase,arm,control,rows):
    assert len(rows)==4
    for name,vals in zip((*N,'mean'),[*rows,[mean(seq) for seq in zip(*rows,strict=True)]],strict=True):
        w.writerow((kind,phase,arm,control,name,*[format(x,'.9f') for x in vals]))


def compute():
    text=io.StringIO()
    w=csv.writer(text,lineterminator='\n')
    w.writerow(('sample','phase','arm','subtract','material',*keys))
    d={a:read(a+'.csv',('material','added_steps','phase')) for a in ('b0','xr2')}
    for t in d.values():
        assert set(t)=={(n,v,k) for n in N for k in phases for v in ('0','768')}
    for k in phases:
        values={}
        for a in d:
            for v in ('0','768'):
                values[a+'+'+v]=[d[a][n,v,k] for n in N]
                emit(w,'cpu256',k,a+'+'+v,'',values[a+'+'+v])
        for a,b in [('b0+768','b0+0'),('xr2+768','xr2+0'),('b0+0','xr2+0'),('b0+768','xr2+768')]:
            emit(w,'cpu256',k,a,b,[diff(x,y) for x,y in zip(values[a],values[b],strict=True)])
    raw=read('native.csv',('material','model'))
    assert len(raw)==76
    for a in models:
        emit(w,'vulkan1k','native',a,'',[raw[n,a] for n in N])
        if a!='b0':
            emit(w,'vulkan1k','native',a,'b0',[diff(raw[n,a],raw[n,'b0']) for n in N])
    emit(w,'vulkan1k','native','s6000-pick','s0-pick',[diff(raw[n,'s6000-pick'],raw[n,'s0-pick']) for n in N])
    return text.getvalue()


if __name__=='__main__':
    result=compute()
    print(result.splitlines()[0])
    print(*(x for x in result.splitlines() if ',mean,' in x and ('final_reserved' in x or 'native' in x)),sep='\n')
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open('x',encoding='utf8',newline='') as f:
            f.write(result)
