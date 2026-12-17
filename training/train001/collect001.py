"""Three historical models, four uninterrupted trajectories and one locked evaluation."""
import shutil
import time
import numpy as np
import torch

from pilot001 import (ARCHS, NAME, cached, holdout, make_sets, phase, progress,
                      require, sha, snapshot)
from encode001 import finish, float_score, prepare, qat
from joint001 import Joint
from models21 import evaluate, fit_or_restore, load_tps, model_path, reference_files, restore, samples
from optimize018 import unpack
from quality001 import CHECKS, lock, measured, score, spatial
from verify001 import check_history, check_port


def fixture(s):
    grid = s.p['grids']['B0']
    progress(f'B0 {grid} synthetic BC7, Vulkan wrap and complete chain readback')
    row = evaluate(s,'b1','fixture',s.p['main'],'B0_'+str(grid),None)
    check_port(row,'B0',grid,s.p['codec']['probes'],s.meta,fixture=True)
    return row


def historical(s):
    side = s.p['codec']['side']
    mat,levels = load_tps(s,NAME,side)
    ctx = mat,levels,*samples(mat,levels,s.opts['codec'],s.device)
    rows = {}
    for arm in s.p['history']:
        progress('B2 reproduction '+arm)
        fit_or_restore(s,'b2',NAME,side,arm,ctx)
        rows[arm] = row = evaluate(s,'b2',NAME,side,arm,ctx)
        check_history(arm,row,s.meta,s.previous)
        progress(f"{arm} Q35 {measured(row)['q35']:.5f}")
    return rows


def path(s,tag,stage='models'):
    return model_path(s,stage,NAME,s.p['main'],tag)


def readback(s, data, tag, split, model):
    stage = 'held' if split=='holdout' else 'models'
    folder = path(s,tag,stage)
    if stage=='held':
        folder.mkdir(parents=True,exist_ok=True)
        src = path(s,tag)
        for name in ['weights.fp16','model.json','chain0.bc7']+(['chain1.bc7'] if model['arch']=='B0' else []):
            shutil.copyfile(src/name,folder/name)
    uv,truth = data[split]
    ctx = data['mat'],None,uv,truth,None,None
    row = evaluate(s,stage,NAME,s.p['main'],tag,ctx)
    require(row['model']==model,'Model changed before Vulkan readback')
    check_port(row,model['arch'],model['grid'],len(uv),s.meta)
    if stage=='held':
        return row
    raw = (folder/'values.f32').read_bytes()
    require(sha(raw)==row['gpu_values'],'Changed readback')
    pred = torch.from_numpy(np.frombuffer(raw,'<f4').reshape(41,len(uv),9).copy()).to(s.device)
    return row,spatial(pred,data,s.p)


def needs_refresh(p, r1, r2):
    return (r2['selection']['same']>p['refresh_same_fraction'] or
            (r2['stages']['float']['q35']>r1['stages']['float']['q35']
             and measured(r2['validation'])['q35']<=measured(r1['validation'])['q35']))


def deploy(s,data,tag,joint,r1):
    arch,dims = joint.model.arch,joint.dims
    log,rows = [],{}
    folder = path(s,tag)
    flags = tag.endswith('R2')
    progress(tag+' encoding fixed-head candidates')
    h,bank,base = prepare(s,data,joint,log,folder)
    for refresh in (False,True):
        if refresh and not (flags and needs_refresh(s.p,r1,rows[tag])):
            break
        bank['qat_all'] = qat(s,data,arch,h,bank['fast'],dims,log,folder,refresh)
        fifth = score(data,arch,unpack(bank['qat_all'],dims,s.device),h)
        candidates = {k:sha(b''.join(v[j] for j in dims)) for k,v in bank.items()}
        for split in (['select','wide'] if flags else ['select']):
            label = tag+('_refresh' if refresh else '')+('_wide' if split=='wide' else '')
            progress(f'{label} paired selection, refit and Vulkan acceptance')
            branch = []
            model_folder = path(s,label)
            row = finish(s,data,arch,dims,bank,h,split,model_folder,branch)
            stages = dict(**base,qat=fifth,selected=row.pop('picked'),refit=row.pop('refit'))
            with phase(branch,'readback',s.device,model_folder):
                validation,tiles = readback(s,data,label,'validation',row['model'])
            row.update(stages=stages,validation=validation,selection_pool=split,refresh=refresh,
                       candidates=candidates,phases=branch)
            if label==tag:
                row['tiles'] = tiles
            rows[label] = row
    return dict(rows=rows,shared_phases=log)


def trajectory(s,data,arch,order):
    tag = arch+order
    folder = s.path/'float'/tag
    rows,shared = {},{}
    resume_check = None
    for i,stop in enumerate(s.p['knots'][2:],1):
        label = tag+str(i)
        # Reconstruct from the float checkpoint, never from a selected or refitted model.
        joint = Joint(s,data,arch,order)
        joint.train_to(folder,stop,lambda _:float_score(data,joint))
        result = cached(s,folder,'deploy'+str(i),
                        lambda:deploy(s,data,label,joint,rows.get(arch+'R1')))
        for name,row in result['rows'].items():
            require(restore(path(s,name),s.device)[2]==row['model'],'Changed model '+name)
            rows[name] = row
        shared[label] = result['shared_phases']
        trace = dict(initial=joint.initial,knots=joint.trace,phases=joint.timings)
        if s.smoke and i==1:
            resume_check = joint.check_resume(folder)
        del joint
    if s.smoke:
        trace['resume_check'] = resume_check
    return rows,trace,shared


def collect(s):
    t0 = time.perf_counter()
    raw = dict(memory=snapshot(s.device),fixture=fixture(s))
    log = []
    with phase(log,'b2_reproduction',s.device,s.path):
        raw['history'] = historical(s)
    with phase(log,'source_uv_tail',s.device,s.path):
        data = make_sets(s)
        tail = reference_files(s.path/'tail',data['mat'],data['levels'],6)
        for t in tail:
            t.pop('file')
    rows,shared,traces,tiles = {},{},{},{}
    for arch in ARCHS:
        for order in ('R','S'):
            progress(f"{arch}/{order} training and deployment")
            models,trace,phases = trajectory(s,data,arch,order)
            traces[arch+order] = trace
            shared.update(phases)
            rows.update(models)
        require(traces[arch+'R']['initial']==traces[arch+'S']['initial'],'Initialization changed')
        for k in CHECKS:
            tag = arch+k
            tiles[tag] = rows[tag].pop('tiles')
    for i in range(4):
        require(len({t['knots'][i]['shared'] for t in traces.values()})==1,'Unpaired sampling stream')
    progress('Paired validation bootstrap. Freezing all eight primary checkpoints.')
    with phase(log,'screen',s.device,s.path):
        frozen = lock(rows,tiles,s.p)
        prior = cached(s,s.path,'lock',lambda:frozen)
        require(prior==frozen,'Selection changed after lock')
    held = {}
    with phase(log,'holdout',s.device,s.path):
        data['holdout'] = holdout(data)
        for tag in sorted(tiles):
            progress('Locked holdout '+tag)
            model = rows[tag]['model']
            require(model['id']==frozen['models'][tag],'Unlocked model')
            held[tag] = readback(s,data,tag,'holdout',model)
    raw.update(hashes=data['hashes'],tail=tail,models=rows,trajectories=traces,encoding=shared,
               lock=frozen,held=held,phases=log,invocation_seconds=time.perf_counter()-t0)
    return raw,tiles
