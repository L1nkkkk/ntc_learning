"""LF2-003. Pin the LF2-002 inputs and keep selection separate from Vulkan evaluation."""
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE.parent/'runs/lf2_003'
DEST = HERE/'data'
sys.path.insert(0, str(HERE.parent/'lf2_002'))
import plan002 as prev
import fit002 as f2
import verify002 as v2
from plan002 import old, net, k, codec as c, require, read, save, digest, sha, progress
from protocol import ARM, pc, fit, grids, p9, enc, ev, alc009 as alc, codec009 as c9
from protocol008 import B0, atomic
import quality as q1

LABEL = 'LF2-003'
PARENT = '35a5c14713f81c03fa453299c6e6d578a60eb5d2'
RECEIPT = '15e425be80ed676fb1c15fcee95d6bab8d51bfd86c69c0d346e0063e54736108'
FILES = ('plan003.py','codec003.py','study003.py','verify003.py','run_lf2_003.py')
METHODS = ('joint','delta','self','base_t','large_t')
TEACHERS = {'self':'xr2', 'base_t':'base', 'large_t':'large'}
MODES = ('pick','alc')
F0 = (0,0)


def signature():
    m = read(prev.DEST/'manifest.json')
    require(digest(m)==RECEIPT and prev.signature()==m['run']['code'], 'LF2-002 dependency mismatch')
    return digest([RECEIPT, {n:sha((HERE/n).read_bytes().replace(b'\r\n', b'\n')) for n in FILES}])


def recipe(smoke):
    p = old.recipe(smoke)
    p['seeds'] = [0]
    p['lf3'] = dict(names=['weave'] if smoke else prev.recipe(False)['main']['names'],
                    starts=[0,2,4,6] if smoke else [0,1500,3000,6000],
                    methods=list(METHODS), modes=list(MODES), fresh_seed=903017,
                    wrap_seed=903018, wrap=128, refresh=p['lf2']['refresh'],
                    delta=.5, mix=.5, seed=0)
    return p


def tag(step):
    return 's'+str(step)


def arms(p):
    return [tag(i) for i in p['lf3']['starts']] + list(METHODS)


def products(p):
    return [a+'-'+m for a in arms(p) for m in MODES] + ['b0']


def validation_score(mse):
    x = np.asarray(mse, dtype='f8')
    require(x.shape==(41,) and np.isfinite(x).all() and x.min()>=0 and x.max()<=1, 'Bad 41-LOD MSE')
    db = -10*np.log10(np.maximum(x, 1e-12))
    inside = np.arange(41)%8 != 0
    return [float(db[inside].mean()), float(db[inside & (np.arange(41)>8) &
                                               (np.arange(41)<24)].mean()), float(db[0])]


def rank(rows, labels, mode):
    # Resolve ties in the predeclared order, never by holdout, best seed, or best per material.
    result = {}
    for a in labels:
        metrics = [validation_score(rows[n][a]['outputs'][mode]['final']['mse']) for n in sorted(rows)]
        result[a] = [mean(values) for values in zip(*metrics)]
    return dict(scores=result, chosen=max(labels, key=result.get))


def select_start(p, rows):
    return rank(rows, [tag(i) for i in p['lf3']['starts']], 'pick')


def select_final(p, rows):
    return dict(start=select_start(p,rows), truth=rank(rows, ['joint','delta'], 'alc'),
                teacher=rank(rows, ['base_t','large_t'], 'alc'),
                all=rank(rows, arms(p), 'alc'))


def held_uv(p):
    cfg = p['lf3']
    # Score all 4096 new stratified points. The old corners belong to the separate seam test only.
    fresh = c.stratified(64, cfg['fresh_seed']) if p['side']==1024 else c.stratified(16,cfg['fresh_seed'])[:128]
    seam = torch.rand(cfg['wrap'],2,generator=torch.Generator().manual_seed(cfg['wrap_seed']))*3-1
    seam[:8] = fit.m.points(128)[:8]
    require(len(fresh)==p['codec']['probes'] and (len(fresh)+len(seam))%128==0, 'Probe layout')
    return fresh, seam


def uv_id(t):
    return sha(t.detach().contiguous().cpu().numpy().tobytes())


def prior():
    index = v2.verify(prev.DEST)
    m = read(prev.DEST/'manifest.json')
    require(digest(m)==RECEIPT,'Use the approved LF2-002 archive')
    return m, read(prev.DEST/'raw.json')['main'], index


def references(m, rows, index):
    items = {}
    for name, r in rows.items():
        require(r['selection']['teacher']=='large' and set(r['selection']['steps'].values())=={6000},
                'Unexpected LF2-002 selection')
        start = r['warm']
        files = {'s0': dict(path=f'main/{name}/warm.pt', sha=start['sha'], token=start['token'],
                            q35=r['reference']['q35'])}
        for arch in ('xr2','base','large'):
            for snap in r['models'][arch]['curve']:
                step = snap['step']
                if arch!='xr2' and step!=6000:
                    continue
                path = f'main/{name}/{arch}/step{step}.pt'
                f = index['snapshots'][path]
                key = tag(step) if arch=='xr2' else arch
                files[key] = dict(path=path, sha=f['sha'], info=f['info'], q35=snap['validation']['q35'])
        items[name] = dict(ids=r['ids'], files=files, initial=start['initial'],
                           seconds=dict(warm=sum(v['seconds'] for v in start['trace']),
                                        **{a:row['seconds'] for a,row in r['models'].items()}))
    return items


def source(s,name):
    # FP32 validation and the physical Mip pyramid follow LF2-002.
    x = prev.source(SimpleNamespace(device=s.device,smoke=s.smoke,key=s.key,cfg=prev.recipe(s.smoke)),
                    'main',name)
    require(x.mat.tensor.shape[0]==s.p['side'], 'Wrong source dimensions')
    return x


def load(s,name,key):
    f = s.refs[name]['files'][key]
    path = s.teachers/f['path']
    require(path.is_file(), 'Missing local LF2-002 weight '+str(path))
    if key == 's0':
        require(net.file_sha(path)==f['sha'], 'Changed XR2 warm.pt '+name)
        state = f2.load_state(path, f['token'])
        model = net.Teacher('xr2',s.p['side'])
        model.initialize(state['bank'],state['head'],0)
        return model.to(s.device).eval().requires_grad_(False)
    model = net.load_teacher(path,s.device,f['sha'])
    require(model.info==f['info'] and model.info['material']==name and model.info['part']=='main'
            and model.info['side']==s.p['side'] and model.info['source']==s.refs[name]['ids']['source']
            and model.arch==(key if key in ('base','large') else 'xr2'), 'Wrong LF2-002 metadata')
    return model


@torch.no_grad()
def student(s,name,x,step):
    model = load(s,name,step)
    require(model.arch=='xr2','Student must use XR2')
    j = old.new(s,x.mat,0,'lf3-student')
    require(j.initial==s.refs[name]['initial'], 'Different XR2 initialization')
    # LF2-002 stores F0..F5. The unsampled BC7 tail is kept at shared seed-0 initialization.
    for src,dst in zip(model.grids(),list(j.model.grids)[:6],strict=True):
        dst.copy_(src)
    j.model.head.load_state_dict(model.head.state_dict(),strict=True)
    uv = x.val[:256]
    diff = float((c.endpoints(ARM,grids(j),j.model.head,uv)-model.endpoints(uv)).abs().max())
    require(diff<2e-5,'XR2 transfer changed raw endpoints')
    return j,diff


def smoke_inputs(s):
    """Small local fixtures with the same two on-disk schemas. Never touch LF2-002 runs."""
    name = 'weave'
    path = s.teachers/'inputs.json'
    if path.exists():
        obj = read(path)
        require(obj['session']==s.key and obj['digest']==digest(obj['refs']),'Changed smoke fixtures')
        return obj['refs']
    x = source(s,name)
    cfg = prev.recipe(True)
    j = old.new(s,x.mat,0,'lf3-fixture')
    engine = prev.Engine([j],'flat')
    for _ in range(s.p['knots'][-1]):
        engine.step()
    bank = torch.cat([t.detach().reshape(-1,4).cpu() for t in list(j.model.grids)[:6]])
    head = {k:v.detach().cpu() for k,v in j.model.head.named_parameters()}
    folder = s.teachers/'main'/name
    folder.mkdir(parents=True,exist_ok=True)
    f2.atomic_pt(folder/'warm.pt',dict(token=s.key,bank=bank,head=head))
    files = {'s0':dict(path='main/weave/warm.pt',token=s.key,sha=net.file_sha(folder/'warm.pt'))}
    for a in ('xr2','base','large'):
        model = net.Teacher(a,128)
        model.initialize(bank,head,cfg['init'])
        model.to(s.device)
        opt = f2.optimizer(model,cfg)
        rng = torch.Generator(device=s.device).manual_seed(cfg['stream'])
        for i in range(6):
            f2.train_step(model,opt,x,rng,cfg,64,i,6)
            if i+1 in ((2,4,6) if a=='xr2' else (6,)):
                info = prev.metadata(s.key,'main',name,a,i+1,128,x.ids)
                loc = f'main/{name}/{a}/step{i+1}.pt'
                target = s.teachers/loc
                target.parent.mkdir(parents=True,exist_ok=True)
                f2.atomic_pt(target,dict(info=info,state={k:v.cpu() for k,v in model.state_dict().items()}))
                files[tag(i+1) if a=='xr2' else a] = dict(path=loc,sha=net.file_sha(target),info=info)
    refs = {name:dict(ids=x.ids,initial=j.initial,files=files)}
    save(path,dict(session=s.key,refs=refs,digest=digest(refs)))
    return refs
