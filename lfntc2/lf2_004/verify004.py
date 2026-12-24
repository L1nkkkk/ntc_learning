"""Recompute LF2-004 receipts, budgets, paired training, selection and native coverage."""
import math
import numpy as np
from plan004 import (ARMS, B0, LABEL, MODES, PARENT, RECEIPT, alc, branches, c, decision,
                     digest, fit, held_uv, label, net, p9, path_of, pc, prior, products,
                     progress, read, recipe, require, sha, signature, st3, tag, uv_id, v3)
from verify008 import valid
import verify008 as earlier
import study004 as study


def check_training(meta,name,arm,refs,states,local):
    cfg = meta['recipe']['lf4']
    require(set(states)==set(map(tag,cfg['starts'])),'Missing trajectory knots')
    base = states['s0']
    require(all(map(valid,(base['initial'],base['indices'],base['common']))),'L3 identity')
    if not meta['smoke'] and arm==B0:
        require(base['initial']==refs['initial'],'Changed B0 start')
    prior_step = 0
    for step in cfg['starts']:
        row = states[tag(step)]
        require(row['step']==step and valid(row['sha']),'Wrong checkpoint')
        if step:
            token = digest([digest(meta),name,arm,states[tag(prior_step)]['sha'],step])
            require(row['token']==token,'Non-contiguous L11 trajectory')
        stop = step or cfg['warm']
        expected = list(range(prior_step+cfg['save_every'],stop,cfg['save_every']))+[stop]
        require([r['step'] for r in row['trace']]==expected,'Missing training trace')
        for r in row['trace']:
            require(0<=r['loss']<math.inf and 0<r['seconds']<math.inf and valid(r['stream']),
                    'Invalid training diagnostic')
            earlier.peak(r['memory'],meta['smoke'])
            if step and not meta['smoke']:
                require(r['stream']==refs['streams'][str(r['step'])],'Different L11 UV stream')
        if local is not None:
            require(net.file_sha(path_of(local,name,arm,step))==row['sha'],'Local checkpoint changed')
        prior_step = step


def check_branch(meta,name,arm,ref,a,row,snapshot,ids):
    p = meta['recipe']
    require(row['snapshot']==snapshot['sha'] and set(row['outputs'])==set(MODES) and
            all(map(valid,[row['initial'],row['trained'],row['tile']])),'Different input or head')
    trace = row['trace']
    if a=='joint':
        steps = p['codec']['steps']
        require(trace and trace['uv']==ids['stream'] and
                [i for i,_ in trace['trace']]==sorted({1,steps,*range(32,steps+1,32)}) and
                all(0<=v<math.inf for _,v in trace['trace']),'Invalid Joint recipe')
    else:
        require(trace is None and row['initial']==row['trained'],'Changed Base head')
    earlier.peak(row['memory'],meta['smoke'])
    times = {'restore','uint8','candidates','qat','select','dense','alc',
             'refit_pick','refit_alc','export_pick','export_alc'}
    require(set(row['seconds'])==times and all(0<t<math.inf for t in row['seconds'].values()),'Timing')
    require(set(row['diagnostics'])=={'fp32','fp16','u8','fast','direct'},'Missing stage')
    for z in row['diagnostics'].values():
        v3.check_curve(z)
    n = p['grids'][arm]
    dims = list(fit.sizes('B0',n))
    require(set(row['bank'])==set(c.PROFILES) and all(len(v)==len(dims) and all(map(valid,v))
            for v in [*row['bank'].values(),row['qat']]),'Missing candidates')
    before,after = row['selection']
    d = row['dense']
    side = (n+3)//4
    require(0<=after<=before+1e-8 and 0<=d['rotate']<=d['total']==side**2 and
            d['colors']==(2+side%2)**2 and 0<=d['after']<=d['before']+1e-8,'Invalid block search')
    info = row['alc']
    policy = alc.choose(p,info['terms'],info['near'])
    require(policy==info['policy'] and info['pool']==ids['cal'] and
            abs(info['full']-policy['best'])<1e-4,'ALC mismatch')
    for item in row['outputs'].values():
        v3.check_curve(item['selected'])
        v3.check_curve(item['final'])
        v3.check_model(meta,item['model'],ref,name,arm)
        require(len(item['refit'])==2 and all(0<=v<=1 for v in item['refit']),'Bad refit')
    pick = row['outputs']['pick']['model']['layers']
    options = dict(P=pick,F=row['bank']['fast'],Q=row['qat'],T=[row['tile']])
    expected = []
    for i,key in enumerate(dims):
        if c.active(key):
            expected.append(options[policy['choice'][sum(key)]][i])
        else:
            require(pick[i]==row['qat'][i]==options['F'][i],'Unused Mip changed')
            expected.append(options['F'][i])
    require(row['outputs']['alc']['model']['layers']==expected,'Wrong joint layer mapping')


def check_native(meta,arm,row,model):
    p = meta['recipe']
    b = row['binding']
    require((meta['smoke'] or row['gpu']==meta['gpu']) and row['model']==model['id']
            and valid(row['values']) and b['shader_sha']==sha(st3.program(p,arm).encode())
            and valid(b['spirv']) and valid(b['packed_sha']) and b['uniform_bytes']>0,
            'Godot readback mismatch')
    require(len(row['lods'])==len(row['seams'])==41,'LOD coverage')
    for i,(metric,seam) in enumerate(zip(row['lods'],row['seams'],strict=True)):
        require(metric['lod']==i/8 and 0<=metric['mae']<=.005 and 0<=metric['p99']<=.025
                and 0<=metric['normal_ang_p95']<=180 and 0<=metric['mse_channel']<=1
                and abs(metric['psnr_channel']+10*math.log10(max(metric['mse_channel'],1e-12)))<1e-4
                and len(seam)==3 and 0<=seam[0]<=.005 and 0<=seam[1]<=.025 and 0<=seam[2]<=1.001,
                'Invalid quality or wrap probe at LOD '+str(i/8))
    if not meta['smoke']:
        earlier.check_regions(row['regions'],row['lods'],p['codec']['probes'])
    else:
        require(row['regions']=={},'Unexpected region data')


def audit(meta,raw,local=None):
    p,smoke = meta['recipe'],meta['smoke']
    cfg = p['lf4']
    refs,rows,records = raw['refs'],raw['training'],raw['native']
    require(set(refs)==set(rows)==set(records)==set(cfg['names']),'Material coverage')
    if not smoke:
        require(refs==prior(),'Historical XR2 control or evaluation changed')
    if local is not None:
        require(local.refs==refs and local.key==digest(meta),'Wrong local run')
    fresh,wrap = map(uv_id,held_uv(p))
    checks = {}
    for n,cases in rows.items():
        require(set(cases)==set(ARMS),'Missing B0 budget')
        ids = cases[B0]['inputs']
        hashes = [*ids['pools'],ids['cal'],ids['fresh'],ids['wrap'],ids['stream']]
        require(len(set(hashes))==len(hashes)==9 and all(map(valid,hashes)) and
                ids['fresh']==fresh and ids['wrap']==wrap,'Unpaired UVs')
        ref = refs[n]
        if not smoke:
            require(ids==ref['inputs'],'LF2-003 UV mismatch')
        tail = cases[B0]['enc']['s0']['outputs']['pick']['model']['tail_hash']
        require(smoke or tail==ref['tail'],'Different physical tail')
        require(set(records[n])=={label(a,b) for a in ARMS for b in products(cfg)},'Readback coverage')
        for arm in ARMS:
            units = cases[arm]
            enc,states = units['enc'],units['states']
            require(units['inputs']==ids and set(enc)==set(branches(cfg)),'Missing branches')
            check_training(meta,n,arm,ref,states,local)
            for key in ('common','indices'):
                require(states['s0'][key]==cases[B0]['states']['s0'][key],'L3 samples changed')
            for a,row in enc.items():
                start = tag(cfg['joint_at']) if a=='joint' else a
                check_branch(meta,n,arm,ref,a,row,states[start],ids)
                require(row['initial']==enc[start]['initial'] and row['bank']==enc[start]['bank'],
                        'Joint initial candidates or head changed')
                for mode in MODES:
                    key = label(arm,a+'-'+mode)
                    model = row['outputs'][mode]['model']
                    require(model['tail_hash']==tail,'Unpaired physical tail')
                    check_native(meta,arm,records[n][key],model)
                    if local is not None:
                        v3.local_model(local,key,model,records[n][key])
        if not smoke:
            checks[n] = study.anchor(ref['anchor'],records[n][label(B0,'s0-pick')],cfg['anchor_db'])
    require(set(checks)==set(raw['anchors']) and all(
        all(checks[n][k]==raw['anchors'][n][k] for k in ('model_equal','values_equal')) and
        np.allclose(checks[n]['delta'],raw['anchors'][n]['delta'],atol=1e-9,rtol=0) for n in checks),
        'Incorrect historical B0 replay')
    actual = raw['decision']
    expected = decision(cfg,rows)
    require(actual['primary']==expected['primary'] and actual['joint_at']==expected['joint_at'],
            'Primary checkpoint changed')
    v3.check_decision(expected['controls'],actual['controls'])
    return study.models(rows)


def verify(path,smoke=False,local=None):
    require(path.is_dir() and {f.name for f in path.iterdir()}=={'raw.json','manifest.json'},
            'Expected a complete two-file archive')
    m,raw = read(path/'manifest.json'),read(path/'raw.json')
    meta = m['run']
    require(meta['experiment']==LABEL and meta['parent']==PARENT and meta['smoke'] is smoke
            and meta['code']==signature() and meta['previous']==RECEIPT and meta['pc']==p9.PC
            and meta['engine']==pc.old.ENGINE and meta['recipe']==recipe(smoke) and not meta['tf32']
            and m['session']==digest(meta) and m['raw']==digest(raw),'Run or protocol mismatch')
    if not smoke:
        require(meta['device']=='cuda' and '5060 Ti' in meta['gpu'] and meta['total_bytes']>=14*1024**3
                and meta['driver'],'Expected the formal RTX 5060 Ti')
    index = audit(meta,raw,local)
    require(m['index']==digest(index),'Index receipt mismatch')
    if local is not None:
        require(read(local.path/'index.json')==index,'Local index mismatch')
    count = sum(map(len,index.values()))
    require(count==(20 if smoke else 80),'Wrong Vulkan count')
    progress(f'VERIFIED {LABEL} {"smoke" if smoke else "formal"} {count} Vulkan models {digest(m)}')
    return m
