"""Prepare isolated Nsight Graphics replay jobs. Never use their times for the paired trial."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import run_exp027 as run
from run_exp027 import sha, save, read, p, require, t, sh, atomic


def prepare(s, name, pattern, tags):
    session = s.resolve()
    config = read(session/'rd'/name/'settings.json')
    record = read(session/'rd'/name/'checked.json')
    require(record['hash']==p.digest(record['data']) and record['key']==p.digest(read(session/'run.json')), 'incomplete RD')
    gpu = record['data']['gpu_test']
    require(config['count']==gpu['count'], 'probe count')
    point_bytes = Path(config['points']).read_bytes()
    n = config['count']*16
    require(sha(point_bytes[:n])==gpu['probes'] and sha(point_bytes[n:])==gpu['mask'],'changed probes')
    commands = {}
    for tag in tags:
        arm = config['arms'][tag]
        d = gpu['arms'][tag]
        require(sha(arm['shader'].encode())==d['shader_sha'], 'shader has changed')
        if tag!=sh.DIRECT:
            require(p.file_hash(Path(arm['packed']))==d['packed_sha'], 'weights have changed')
        folder = session/'profiles'/name/pattern/tag
        images = config['chains'][arm['arch']]
        if tag == sh.DIRECT:
            require(all(p.file_hash(Path(i['file']))==i['sha256'] for i in images),'BC7 changed')
        else:
            model = session/'models'/'0'/name/arm['arch']
            arch = arm['arch']
            require(all(Path(img['file'])==model/f'chain{i}.bc7' for i,img in enumerate(images)), 'unexpected image path')
            if not config['smoke']:
                cohort = read(session/'run.json')['cohort']
                require(run.db.identify(model,arch)==run.db.PINS['cohorts'][cohort][p.key(0,name,arch)], 'model changed')
        job = dict(config,arms={tag:arm},chains={arm['arch']:images},out=folder.as_posix(),
                   orders=[[tag]]*128,warm=12,patterns=1)
        path = folder/'profile.json'
        save(path,job)
        script = (HERE/'measure27.gd').read_text(encoding='utf8')
        require(script.count('dispatch(arm,pattern)')==1,'dispatch template')
        script = script.replace('dispatch(arm,pattern)',f'dispatch(arm,{t.PATTERNS.index(pattern)+1})')
        script = script.replace('"../exp022a/measure22.gd"','"res://measure22.gd"')
        atomic(folder/'profile.gd',script.encode())
        atomic(folder/'measure22.gd',(HERE.parent/'exp022a/measure22.gd').read_bytes())
        atomic(folder/'project.godot',(session/'project/project.godot').read_bytes())
        commands[tag] = subprocess.list2cmdline(['--path',str(folder),'--rendering-method','forward_plus',
                         '--rendering-driver','vulkan','--audio-driver','Dummy','--disable-vsync',
                         '--script','res://profile.gd','--',str(path)])
    return commands


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('session',type=Path)
    ap.add_argument('--material',choices=p.TARGETS,default='floor')
    ap.add_argument('--pattern',choices=t.PATTERNS,default='ramp')
    ap.add_argument('--tags',choices=sh.VARIANTS,nargs='+',default=t.VIEW)
    args = ap.parse_args()
    for arm,cmd in prepare(args.session,args.material,args.pattern,args.tags).items():
        print(arm,cmd)
