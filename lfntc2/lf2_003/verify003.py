"""Portable audit, plus an optional on-machine check of weights, bitstreams and Godot readbacks."""
import math
import numpy as np

from plan003 import (ARM, B0, LABEL, RECEIPT, PARENT, METHODS, MODES, TEACHERS, alc, arms,
                     c, digest, ev, fit, held_uv, p9, pc, prior, products, progress, read, recipe,
                     references, require, select_final, sha, signature, tag, uv_id)
import study003 as study
import study008
import verify008 as earlier
from verify008 import valid
from verify import check_curve


def check_model(meta,model,ref,name,arm):
    spec = pc.budget(meta['recipe'],arm)
    require(model['key']==pc.key(0,name,arm) and model['identity']==digest([digest(meta),model['key']])
            and all(model[k]==v for k,v in spec.items()) and model['source']==ref['ids']['source']
            and len(model['tail_hash'])==3 and len(model['layers'])==len(fit.sizes(spec['arch'],spec['grid']))
            and all(map(valid,[model['id'],model['weights'],*model['layers'],*model['tail_hash']])),
            'Wrong model, input, size or chain length '+name)


def check_trace(p,ref,start,method,row):
    cfg, opts = p['lf3'],p['codec']
    t = row['trace']
    if method==start:
        require(t is None and row['initial']==row['trained'],'Changed Base head or schedule')
        return
    key = start if method=='self' else TEACHERS.get(method)
    require(method in METHODS and t['key']==key and t['uv']==row['inputs']['stream']
            and t['scale']==(0. if method=='joint' else cfg['delta'])
            and t['mix']==(cfg['mix'] if key else 0.), 'Wrong teacher, UV or loss')
    if key:
        require(t['teacher']==ref['files'][key]['sha'] and t['load_s']>0 and t['query_s']>0
                and t['load_s']+t['query_s']<=row['seconds']['qat']+1e-6, 'Wrong frozen checkpoint')
    else:
        require(t['teacher'] is None and t['load_s']==t['query_s']==0, 'Unscheduled teacher')
    steps = opts['steps']
    require([i for i,_ in t['trace']]==sorted({1,steps,*range(32,steps+1,32)})
            and all(0<=x<math.inf for _,x in t['trace']),'Incomplete QAT')
    require(len(t['residuals'])==len(t['trace']) and all(
        0<=r['student']<=4 and (0<=r['teacher']<=4 if key else r['teacher'] is None)
        for r in t['residuals']), 'Invalid teacher residuals')


def check_arm(meta,name,ref,a,row,start):
    p = meta['recipe']
    require(row['start']==start and row['snapshot']==ref['files'][start]['sha']
            and 0<=row['transfer']<2e-5 and set(row['outputs'])==set(MODES)
            and all(map(valid,[row['initial'],row['trained'],row['tile']])),'Wrong XR2 start')
    check_trace(p,ref,start,a,row)
    earlier.peak(row['memory'],meta['smoke'])
    times = {'restore','uint8','candidates','qat','select','rotate','dense','alc',
             'refit_pick','refit_alc','export_pick','export_alc'}
    require(set(row['seconds'])==times and min(row['seconds'].values())>0,'Stage timing')
    diag = row['diagnostics']
    require(set(diag)=={'fp32','fp16','fast','direct'},'Incomplete diagnostics')
    for r in diag.values():
        check_curve(r)
    if not meta['smoke']:
        require(abs(diag['fp32']['q35']-ref['files'][start]['q35'])<.002,'Pre-BC7 drift')
    require(set(row['bank'])==set(c.PROFILES) and all(len(v)==p['side'].bit_length() and
            all(map(valid,v)) for v in [*row['bank'].values(),row['qat']]),'Candidate hashes')
    before,after = row['selection']
    d = row['dense']
    require(0<=after<=before+1e-8 and 0<=d['rotate']<=d['total']==(p['side']//4)**2 and
            0<=d['after']<=d['before']+1e-8,'Selection or dense pass failed')
    info = row['alc']
    policy = alc.choose(p,info['terms'],info['near'])
    require(policy==info['policy'] and info['pool']==row['inputs']['cal'] and
            abs(info['full']-policy['best'])<1e-4,'ALC recomputation')
    for item in row['outputs'].values():
        check_curve(item['selected'])
        check_curve(item['final'])
        check_model(meta,item['model'],ref,name,ARM)
        require(len(item['refit'])==2 and all(0<=v<=1 for v in item['refit']),'Refit loss')
    selected = row['outputs']['pick']['model']['layers']
    variants = dict(P=selected,F=row['bank']['fast'],Q=row['qat'],T=[row['tile']])
    expected = [variants[letter][i] for i,letter in enumerate(policy['choice'])]
    require(row['outputs']['alc']['model']['layers']==expected+variants['F'][6:]
            and selected[6:]==row['qat'][6:]==variants['F'][6:], 'Layer hashes disagree with ALC')


def check_native(meta,label,row,model,decision):
    p = meta['recipe']
    arm = B0 if label=='b0' else ARM
    b = row['binding']
    require((meta['smoke'] or row['gpu']==meta['gpu']) and row['model']==model['id']
            and valid(row['values']) and b['shader_sha']==sha(study.program(p,arm).encode())
            and valid(b['spirv']) and valid(b['packed_sha']) and b['uniform_bytes']>0,
            'Godot readback mismatch')
    require(len(row['lods'])==len(row['seams'])==41,'LOD coverage')
    for i,(metric,seam) in enumerate(zip(row['lods'],row['seams'],strict=True)):
        require(metric['lod']==i/8 and 0<=metric['mae']<=.005 and 0<=metric['p99']<=.025
                and 0<=metric['normal_ang_p95']<=180 and 0<=metric['mse_channel']<=1
                and abs(metric['psnr_channel']+10*math.log10(max(metric['mse_channel'],1e-12)))<1e-4
                and len(seam)==3 and 0<=seam[0]<=.005 and 0<=seam[1]<=.025 and 0<=seam[2]<=1.001,
                'Invalid quality or wrap probe at LOD '+str(i/8))
    if not meta['smoke'] and label in study.regional_labels(decision):
        earlier.check_regions(row['regions'],row['lods'],p['codec']['probes'])
    else:
        require(row['regions']=={},'Unexpected region data')


def local_model(s,label,row,native):
    v = p9.view(s,label)
    ev.restore(v,row)
    folder = fit.folder(v,row['key'])
    arm = row['key'].split('/')[-1]
    require(sha((folder/(arm+'.f32')).read_bytes())==native['values']
            and sha((folder/(arm+'.spv')).read_bytes())==native['binding']['spirv']
            and sha((folder/'packed.f32').read_bytes())==native['binding']['packed_sha']
            and ev.shader26.pack(arm,(folder/'weights.fp16').read_bytes()).tobytes()==
            (folder/'packed.f32').read_bytes(), 'Local native files changed '+str(folder))


def check_decision(expected, actual):
    # NumPy log10 can differ in its last bits across Windows and Linux.
    require(set(actual)==set(expected),'Incomplete locks')
    for k,ref in expected.items():
        row = actual[k]
        require(row['chosen']==ref['chosen'] and set(row['scores'])==set(ref['scores']) and
                all(np.shape(row['scores'][a])==(3,) and
                    np.allclose(row['scores'][a],v,rtol=0,atol=1e-9)
                    for a,v in ref['scores'].items()), 'Invalid validation lock '+k)


def audit(meta,raw,local=None):
    p,smoke = meta['recipe'],meta['smoke']
    names = p['lf3']['names']
    refs,rows = raw['refs'],raw['training']
    require(set(refs)==set(rows)==set(raw['native'])==set(names),'Incomplete materials')
    if not smoke:
        require(references(*prior())==refs,'LF2-002 record mismatch')
    if local is not None:
        require(local.refs==refs and local.key==digest(meta),'Wrong local run')
    decision = select_final(p,rows)
    check_decision(decision,raw['decision'])
    fresh,seam = (uv_id(t) for t in held_uv(p))
    index = study.models(rows)
    for n in names:
        cases,ref = rows[n],refs[n]
        require(set(cases)==set(arms(p))|{'b0'} and set(index[n])==set(raw['native'][n])==set(products(p)),
                'Incomplete matrix '+n)
        b = cases['b0']
        check_model(meta,b['model'],ref,n,B0)
        require(b['config']==study008.strategy('b0',p,{},None) and min(b['seconds'].values())>0
                and 0<=b['loss']<math.inf,'Invalid B0 reference')
        earlier.details(b['details'],b['config']['plan'])
        earlier.peak(b['memory'],smoke)
        ids = b['inputs']
        hashes = [*ids['pools'],ids['cal'],ids['fresh'],ids['wrap'],ids['stream']]
        require(len(set(hashes))==len(hashes)==9 and all(map(valid,hashes)) and
                ids['fresh']==fresh and ids['wrap']==seam, 'UV pool mismatch')
        if not smoke:
            require(ids['pools'][2]==ref['ids']['val'] and ids['pools'][4]==ref['ids']['reserve'],
                    'Legacy UV mismatch')
        for a in arms(p):
            row = cases[a]
            start = decision['start']['chosen'] if a in METHODS else a
            require(row['inputs']==ids and row['bank']==cases[start]['bank'] and
                    row['initial']==cases[start]['initial'],'Unpaired candidates, head or pools')
            check_arm(meta,n,ref,a,row,start)
            if a in METHODS:
                anchor = cases['joint']['trace']['residuals'][0]['student']
                require(math.isclose(row['trace']['residuals'][0]['student'],anchor,rel_tol=1e-5,abs_tol=1e-10),
                        'Different first joint QAT minibatch or initialization')
        for label,model in index[n].items():
            require(model['tail_hash']==b['model']['tail_hash'],'Mismatched source tail')
            record = raw['native'][n][label]
            check_native(meta,label,record,model,decision)
            if local is not None:
                local_model(local,label,model,record)
    return index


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
    progress(f'VERIFIED {LABEL} {"smoke" if smoke else "formal"} {count} Vulkan models {digest(m)}')
    return m
