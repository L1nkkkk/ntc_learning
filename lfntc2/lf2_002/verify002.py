"""Portable numeric verification, with a separate optional check of the local FP32 artifacts."""
import math
from pathlib import Path
import numpy as np

from plan002 import (ASSETS, PARENT, LF1, LABEL, old, read, digest, require, progress, net, signature,
                     recipe, arms, challenger, select, metadata)
from fit002 import summary, score_file, locations


def valid_hash(h):
    return isinstance(h,str) and len(h)==64 and all(c in '0123456789abcdef' for c in h)


def metrics(q):
    errors = np.asarray(q['mse9'])
    require(errors.shape==(41,9) and (errors>=0).all() and (errors<=1.0001).all(), 'Invalid MSE')
    for key, expected in summary(errors).items():
        require(np.shape(expected)==np.shape(q[key]) and np.allclose(q[key],expected,rtol=1e-9,atol=1e-11),
                'Recompute mismatch '+key)
    for key in ('normal_mean','normal_p95'):
        a = np.asarray(q[key])
        require(a.shape==(41,) and (a>=0).all() and (a<=180).all(),'Bad angle trace')


def check_trace(trace, steps, cuda):
    require([x['step'] for x in trace]==steps,'Missing training progress')
    for r in trace:
        require(valid_hash(r['stream']) and math.isfinite(r['loss']) and r['loss']>=0 and
                0<r['seconds']<float('inf'),'Invalid loss/time/stream')
        if cuda and 'memory' in r:
            check_memory(r['memory'])


def check_memory(m):
    require(0<m['allocated']<=m['reserved']<=m['total'] and 0<=m['free']<=m['total'],
            'Invalid memory counters')


def parameters(arch, side):
    ch, width, depth = net.SPECS[arch]
    count = sum((side >> i)**2 for i in range(6))*ch
    if arch=='xr2':
        return count+4*(9*8+9)+2*(2*8+9*2+9)
    dims = [2*ch]+[width]*depth+[9] if depth else []
    return count + 6*((2*ch+1)*9 + sum((i+1)*j for i,j in zip(dims,dims[1:])))


def verify_model(cfg, task, part, arm, model, cuda):
    limit = task['knots'][-1]
    require(model['step']==limit and 0<=model['init_max']<2e-5 and model['validation_s']>0
            and model['parameters']==parameters(arm,task['side']),'Model protocol changed '+arm)
    steps, last = [], 0
    for stop in task['knots']:
        steps.extend(range(last+cfg['save_every'],stop,cfg['save_every']))
        steps.append(stop)
        last = stop
    check_trace(model['trace'],steps,cuda)
    require(math.isclose(sum(e['seconds'] for e in model['trace']),model['seconds']) and
            model['loss']==model['trace'][-1]['loss'], 'Incorrect training time or loss')
    if cuda:
        check_memory(model['memory'])
    require([e['step'] for e in model['curve']]==task['knots'],'Incomplete validation')
    for e in model['curve']:
        metrics(e['validation'])
        expected = part=='main' or e['step']==limit
        require(('file' in e)==expected,'Incorrect snapshot set')
        if expected:
            f = e['file']
            require(valid_hash(f['sha']) and f['bytes']>=4*model['parameters'] and
                    0<=f['reload_max']<=1e-6,'Invalid FP32 snapshot')
    return [x['stream'] for x in model['trace']]


def catalog(meta, raw):
    """All relative paths are constructed from validated names and step numbers."""
    cfg = meta['recipe']
    session = digest(meta)
    cuda = meta['device']=='cuda'
    index = dict(session=session, teachers={}, snapshots={})
    uv = None
    require(set(raw)=={'screen','main','challenger','telemetry'},'Unexpected archive sections')
    for part in ('screen','main'):
        task = cfg[part]
        require(set(raw[part])==set(task['names']),'Missing '+part+' materials')
        if part=='main':
            require(challenger(raw['screen'])==raw['challenger'],'Wrong 256 selection')
        expected = arms(part,raw['challenger'])
        for name in task['names']:
            row = raw[part][name]
            ids = row['ids']
            require(len(ids['mips'])==6 and ids['source']==ids['mips'][0] and
                    all(map(valid_hash,[*ids['mips'],ids['val'],ids['reserve']])) and
                    ids['val']!=ids['reserve'],'Bad material metadata')
            uv = uv or [ids['val'],ids['reserve']]
            require(uv==[ids['val'],ids['reserve']],'Changed UV sets')
            warm = row['warm']
            require(warm['token']==digest([session,f'{part}/{name}/warm',ids]) and
                    warm['method']==('flat' if cuda else 'pack') and valid_hash(warm['sha']) and
                    valid_hash(warm['initial']),'Unrelated XR2 start')
            check_trace(warm['trace'],[*range(cfg['save_every'],task['warm'],cfg['save_every']),task['warm']],cuda)
            metrics(row['reference'])
            require(set(row['models'])==set(expected),'Wrong model list')
            streams = []
            for arch in expected:
                model = row['models'][arch]
                streams.append(verify_model(cfg,task,part,arch,model,cuda))
                for e in model['curve']:
                    if 'file' not in e:
                        continue
                    path = locations(Path(part)/name/arch,e['step']).as_posix()
                    info = metadata(session,part,name,arch,e['step'],task['side'],ids)
                    index['snapshots'][path] = dict(**e['file'],info=info)
            require(all(x==streams[0] for x in streams),'Training RNG drift')
            if part=='main':
                decision = select(row['models'])
                require(row['selection']==decision and set(row['holdout'])==set(expected),'Selection mismatch')
                for a,step in decision['steps'].items():
                    test = row['holdout'][a]
                    metrics(test['metrics'])
                    path = locations(Path(part)/name/a,step).as_posix()
                    require(test['step']==step and test['sha']==index['snapshots'][path]['sha'],
                            'Reserved probes used a different model')
                    if decision['teacher']==a:
                        index['teachers'][name] = dict(arch=a,step=step,path=path,sha=test['sha'])
    return index


def verify(folder, smoke=False, local=None):
    require(folder.is_dir() and {p.name for p in folder.iterdir()}=={'manifest.json','raw.json'},
            'Expected exactly two archive files in '+str(folder))
    man, raw = read(folder/'manifest.json'),read(folder/'raw.json')
    m = man['run']
    require(m['smoke'] is smoke and m['experiment']==LABEL and m['parent']==PARENT and
            m['code']==signature() and m['previous']==LF1 and m['pc']==old.p9.PC and
            m['recipe']==recipe(smoke) and m['assets']==ASSETS.REV and
            m['asset_manifest']==digest(read(ASSETS.ROOT/'assets.json')) and not m['tf32']
            and m['device'] in ('cpu','cuda') and digest(raw)==man['raw'] and
            digest(m)==man['session'],'Wrong session, code, protocol or raw receipt')
    if not smoke:
        require(m['device']=='cuda' and '5060 Ti' in m['gpu'] and m['driver'] and
                m['total_bytes']>=14*1024**3,'Wrong formal GPU')
    index = catalog(m,raw)
    require(digest(index)==man['catalog'],'Model catalog mismatch')
    if local is not None:
        require(read(local/'index.json')==index,'Wrong local catalog')
        for path,record in index['snapshots'].items():
            score_file(local/path,record)
            model = net.load_teacher(local/path)
            require(model.info==record['info'],'Wrong local snapshot '+path)
            del model
        progress(f'LOCAL WEIGHTS OK {len(index["snapshots"])} snapshots at {local}')
    progress(f'VERIFIED {LABEL} {"smoke" if smoke else "formal"} '
             f'{len(index["teachers"])} teachers {len(index["snapshots"])} snapshots {digest(man)}')
    return index
