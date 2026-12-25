"""Godot 4.7.2. Same RGBA8 level, direction and footprint probe on Vulkan and Metal."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from summarize import paths, results

FILES = ('probe.gd','project.godot','summarize.py','run_af.py')
ENGINE = '4.7.2.stable.official.ed1daf0bf'


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def version():
    return digest({n:(HERE/n).read_text(encoding='utf8') for n in FILES})


def raw_data(path):
    device = json.loads((path/'device.json').read_text(encoding='utf8'))
    check(device['godot'].startswith('4.7.2'), 'wrong engine')
    rows = list(results(path))
    check(len(rows)==432,'missing samples')
    def table(name,header,n):
        with (path/name).open(encoding='utf8',newline='') as f:
            reader = csv.reader(f)
            check(next(reader)==header.split(','),'unexpected schema')
            out = []
            for i,row in enumerate(reader):
                k, rem = divmod(i,8*9*n)
                a, rem = divmod(rem,9*n)
                b, j = divmod(rem,n)
                check(k<6 and row[:4]==[paths[a],str(k),str(b),str(j)] and len(row)==len(header.split(',')), 'row '+str(i))
                vals = list(map(float,row[4:]))
                check(all(math.isfinite(v) and -.001<=v<=1.001 for v in vals),'sample range')
                if n==32 and a==0:
                    expected = min(1,max(0,.5+(j-15.5)/(1<<k)))
                    check(abs(vals[0]-1)<.001 and abs(vals[1]-expected)<.006, 'explicit LOD edge control')
                out.append(vals)
        check(len(out)==6*8*9*n, 'missing '+name)
        return out
    return dict(device=device,code=version(),paths=paths,
                phases=table('samples.csv','path,k,pattern,phase,red,x_stripe,y_stripe',16),
                edge=table('edge.csv','path,k,pattern,index,red,step_x',32))


def verify(data, platform):
    check(data['code']==version() and data['paths']==paths,'probe changed')
    d = data['device']
    if platform=='mac':
        check(d['driver']=='metal' and d['os']=='macOS' and 'Apple M4' in d['device'],'expected M4 Metal')
    if platform=='pc':
        check(d['driver']=='vulkan' and '5060 Ti' in d['device'],'expected RTX 5060 Ti Vulkan')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/'device.json').write_text(json.dumps(d),encoding='utf8')
        for key,filename,n,header in [('phases','samples.csv',16,'phase,red,x_stripe,y_stripe'),
                                      ('edge','edge.csv',32,'index,red,step_x')]:
            check(len(data[key])==432*n,'row count')
            with (root/filename).open('w',newline='',encoding='utf8') as f:
                w = csv.writer(f)
                w.writerow(('path,k,pattern,'+header).split(','))
                for idx,v in enumerate(data[key]):
                    k,r = divmod(idx,8*9*n)
                    a,r = divmod(r,9*n)
                    p,j = divmod(r,n)
                    w.writerow([paths[a],k,p,j,*v])
        check(digest(raw_data(root))==digest(data),'raw round trip')
    return digest(data)


def run(exe, dest, platform):
    dest.mkdir(exist_ok=True,parents=True)
    receipt = dest/'checked.json'
    if receipt.exists():
        saved = json.loads(receipt.read_text(encoding='utf8'))
        check(verify(saved['data'],platform)==saved['sha'],'changed probe')
        return saved['data']
    folder = Path(tempfile.mkdtemp(dir=dest))
    for n in FILES[:2]:
        shutil.copyfile(HERE/n,folder/n)
    driver = 'metal' if platform=='mac' else 'vulkan'
    print('AF', driver, folder,flush=True)
    log = folder/'godot.log'
    with log.open('wb') as stream:
        rc = subprocess.run([str(exe),'--path',str(folder),'--rendering-driver',driver,'--audio-driver',
                             'Dummy','--script','res://probe.gd'],stdout=stream,stderr=subprocess.STDOUT,timeout=150).returncode
    check(rc==0 and 'ERROR:' not in log.read_text('utf8',errors='replace'), 'Godot AF failure '+str(log))
    raw = raw_data(folder)
    write(receipt,dict(sha=verify(raw,platform),data=raw))
    return raw


def write(path,x):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n',encoding='utf8')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cmd',choices=['run','verify'])
    parser.add_argument('--godot',default=os.environ.get('GODOT'))
    args = parser.parse_args()
    path = HERE/'data'
    if args.cmd=='run' and not path.exists():
        bins = [args.godot,shutil.which('godot')]
        for top in (Path('/Applications'),Path.home()/'Applications'):
            bins.extend(sorted(top.glob('Godot*.app/Contents/MacOS/Godot')))
        exe = next((str(p) for p in bins if p and Path(p).is_file()),None)
        check(exe and subprocess.check_output([exe,'--version'],text=True).strip()==ENGINE,'set GODOT to 4.7.2 official')
        raw = run(exe, HERE.parent/'runs/lro_af'/version()[:16], 'mac')
        write(path/'raw.json',raw)
        write(path/'manifest.json',dict(experiment='LRO-AF-M4',code=version(),raw=digest(raw),engine=ENGINE))
    raw = json.loads((path/'raw.json').read_text(encoding='utf8'))
    manifest = json.loads((path/'manifest.json').read_text(encoding='utf8'))
    check(manifest==dict(experiment='LRO-AF-M4',code=version(),raw=verify(raw,'mac'),engine=ENGINE),'archive mismatch')
    print('LRO-AF-M4 VERIFIED',manifest['raw'],raw['device'])


if __name__=='__main__':
    main()
