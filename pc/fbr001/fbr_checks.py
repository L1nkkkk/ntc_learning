"""Predeclared selection, paired effects and portable artifact checks."""
from collections import defaultdict
import statistics
import numpy as np
import fbr_model as m
from fbr_model import ARMS,NAMES,SEEDS,SHA,require
from fbr_codec import SIZES,CHAIN,HEAD,summary,COLS
from fbr_fit import signature,read
import fbr_gpu as gpu

LABELS = tuple(a+d for a in ARMS for d in ('0','1'))+('J2','P2')
PRIMARY = {'J0','J1','A0','R0','G0','P0','F0'}
GATES = {'K':.5,'q35':-.10,'l0':-.20,'before':-.2,'after':-.2,'far':-.2,
         'far_int':-.2,'n0':.20,'nK':.20,'worst_q35':-.5}


def average(items):
    return {k:statistics.mean(q[k] for q in items) for k in items[0]}


def paired(bank,test,base,subtract=None):
    """Pair identical seed and material before equal aggregation."""
    groups = defaultdict(list)
    for key,models in bank.items():
        u,v = summary(models[test]),summary(models[base])
        delta = {k:u[k]-v[k] for k in u}
        if subtract:
            q,r = (summary(models[t]) for t in subtract)
            delta = {k:d-(q[k]-r[k]) for k,d in delta.items()}
        groups[key.split('-')[0]].append(delta)
    by_mat = {k:average(z) for k,z in groups.items()}
    return {'mean':average(list(by_mat.values())),'materials':by_mat}


def qualifies(diff):
    vals = diff['mean']
    units = list(diff['materials'].values())
    return (sum(x['K']>0 for x in units)*4>=3*len(units) and
            min(x['q35'] for x in units)>=GATES['worst_q35'] and
            all((vals[k]<=v if k in ('n0','nK') else vals[k]>=v)
                for k,v in GATES.items() if k!='worst_q35'))


def lock_for(bank):
    # D2 is diagnostic only. Stable name order is the final tiebreak.
    scores = {t:paired(bank,t,'J0') for t in LABELS if t[-1]!='2' and t!='J0'}
    def first(tags):
        return min(tags,key=lambda k:(-scores[k]['mean']['K'],-scores[k]['mean']['q35'],k),
                   default='J0')
    # Freeze the training-only verdict separately, before considering D1.
    direct = [k for k in scores if k.endswith('0') and qualifies(scores[k])]
    training = first(direct)
    good = direct+[k for k in scores if k.endswith('1') and qualifies(scores[k])]
    winner = first(good)
    family = {'J0','J1',winner[0]+'0',winner[0]+'1'}
    return dict(training=training,candidate=winner,passed=sorted(good),pending=sorted(PRIMARY|family),
                native=sorted(family|{training}),validation=signature(bank),thresholds=GATES)


def effects(bank,lock):
    winner,training = lock['candidate'],lock['training']
    a = winner[0]
    pairs = [('A0','J0'),('R0','A0'),('G0','A0'),('P0','A0'),('F0','P0'),
             ('J1','J0'),(a+'0','J0'),(a+'1','J1'),(a+'1',a+'0'),(winner,'J0')]
    pairs += [(x+'0','J0') for x in ARMS if x!='J']
    out = {x+'-'+y:paired(bank,x,y) for x,y in pairs if x!=y}
    interaction = paired(bank,a+'1',a+'0',('J1','J0')) if a!='J' else None
    def passed(label):
        return label!='J0' and qualifies(out[label+'-J0'])
    return dict(differences=out,interaction=interaction,
                training_reproduced=passed(training),reproduced=passed(winner))


def check_metrics(rows):
    a = np.asarray(rows,dtype=float)
    require(a.shape==(73,len(COLS)) and np.isfinite(a).all(),'missing/nonfinite LOD')
    require((a[:,1:]>=0).all() and (a[:,1]<=1.00001).all() and (a[:,2]<=180).all(),'bad metrics')
    require(np.allclose(a[:,0],-10*np.log10(a[:,1].clip(1.e-12)),atol=1.e-8,rtol=0),'PSNR/MSE mismatch')


def check_export(row,arm):
    exports = row['exports']
    require(set(exports)==({'0','1','2'} if arm in 'JP' else {'0','1'}),'export set')
    for t,v in exports.items():
        q = v['payload']
        require(len(q['levels'])==10 and q['size']==CHAIN+HEAD and len(q['sha'])==64,'layout')
        check_metrics(v['val'])
    s = row['pick']
    a,b = [exports[t]['payload'] for t in ('0','1')]
    require(a['head']==b['head'] and all(a['levels'][i]==b['levels'][i] for i in range(10) if i!=5),
            'D1 changed a different layer/head')
    require(len(s['chosen'])==len(s['unique'])==16 and set(s['unique'])<={1,2,3}
            and set(s['chosen'])<={0,1,2} and s['changed']==sum(x!=0 for x in s['chosen'])
            and s['identical']==(a['sha']==b['sha'])==(s['changed']==0)
            and all(c==0 or n>1 for n,c in zip(s['unique'],s['chosen']))
            and s['score_after']<=s['score_before']+1.e-13,'D1 candidate audit failed')
    if '2' in exports:
        d = exports['2']['payload']
        require(d['levels'][:5]==a['levels'][:5] and s['D2']['identity_err']<1.e-9
                and len(s['D2']['scales'])==4 and all(1.e-5<=v<=1 for v in s['D2']['scales']),
                'bad D2')
    require(set(row['quant'])=={'fp','head16','u8','base7','detail7','both7'},'mixed diagnostics')


def validation_bank(runs):
    return {cell:{a+d:e['val'] for a,r in val['arms'].items() for d,e in r['exports'].items()}
            for cell,val in runs.items()}


def check_gpu(probe,expected,formal):
    dev = probe['device']
    require(probe['byte_sha']==expected and probe['shader']==SHA(gpu.SHADER.encode())
            and dev['method']=='forward_plus' and dev['driver'].lower()=='vulkan'
            and dev['layout']==[[512,10,CHAIN]] and dev['probes']==29184
            and dev['fp32_bytes']==336 and probe['mixed_max']<1.e-4
            and probe['lods']==gpu.inputs()[1].tolist(),'Vulkan layout or mixed output')
    require(not formal or '5060 ti' in dev['gpu'].lower(),'wrong Vulkan GPU')
    for key in ('raw_regular','raw_wrap','post_regular','post_wrap'):
        x = np.array(probe[key])
        require(x.shape==(75,3) and np.isfinite(x).all() and (x>=0).all()
                and (x[:,0]<=.005).all() and (x[:,1]<=.025).all(),'bad readback '+key)


def check(data,formal):
    spec = data['spec']
    require(spec['formal']==formal and spec['experiment']=='FBR-001'
            and spec['steps']==(1024 if formal else 8)
            and spec['side']==(128 if formal else 32) and data['columns']==list(COLS)
            and spec['block_bytes']==list(SIZES) and spec['K']==m.K and spec['header_bytes']==HEAD
            and spec['batch']==1024 and spec['shader']==SHA(gpu.SHADER.encode()),'wrong mode/budget')
    if spec['device']=='cuda':
        require(spec['os']=='Windows' and '5060 ti' in spec['gpu'].lower() and
                spec['godot']==gpu.ENGINE,'wrong smoke platform')
    if formal:
        require(spec['os']=='Windows' and spec['device']=='cuda' and '5060 ti' in spec['gpu'].lower()
                and spec['godot']==gpu.ENGINE,'wrong training platform')
    names,seeds = (NAMES,SEEDS) if formal else (NAMES[:1],SEEDS[:1])
    cells = {f'{n}-{s}' for n in names for s in seeds}
    runs = data['runs']
    require(set(runs)==cells and set(data['hold'])==cells and set(spec['sources'])==set(names),'cell count')
    require(len(set(data['uv'].values()))==4 and set(data['uv'])=={'pick','validation','hold','diagnostic'},
            'point streams')
    expected = {tag:SHA(m.points(32 if tag=='diagnostic' else spec['side'],5301+i).tobytes())
                for i,tag in enumerate(('pick','validation','hold','diagnostic'))}
    require(data['uv']==expected,'evaluation UV mismatch')
    streams = {(s,w):SHA(m.stream(s,w,spec['steps']).tobytes()) for s in seeds for w in (False,True)}
    for cell,r in runs.items():
        seed = int(cell.split('-')[1])
        arms = r['arms']
        require(set(arms)==set(ARMS),'missing trajectory')
        require(len({q['fit']['uv'] for q in arms.values()})==1 and
                arms['J']['fit']['uv']!=r['warm']['uv'],'training UV mismatch')
        require(arms['P']['fit']['initial']==arms['F']['fit']['initial']==r['pca']['initial'],'P/F pairing')
        require(arms['F']['fit']['base_initial']==arms['F']['fit']['base_final'],'F not frozen')
        for arm,q in arms.items():
            check_export(q,arm)
            if arm not in 'PF':
                require(q['fit']['initial']==r['warm']['final'],'unpaired start')
        for arm,t in [('warm',r['warm'])]+[(a,q['fit']) for a,q in arms.items()]:
            require(t['arm']==arm and t['steps']==spec['steps'] and
                    t['uv']==streams[seed,arm=='warm'] and
                    [s['step'] for s in t['trace']]==[spec['steps']*i//4 for i in range(5)],'training trace')
    lock = data['lock']
    require(lock==lock_for(validation_bank(runs)),'selection differs')
    hold = {}
    for cell,models in data['hold'].items():
        require(sorted(models)==lock['pending'],'incomplete preregistered holdout')
        hold[cell] = {}
        for tag,r in models.items():
            payload = runs[cell]['arms'][tag[0]]['exports'][tag[1]]['payload']
            require(payload['sha']==r['sha'],'wrong held-out model')
            check_metrics(r['lod'])
            hold[cell][tag] = r['lod']
            if tag in lock['native']:
                check_gpu(r['probe'],r['sha'],spec['device']=='cuda')
    require(signature(data['effects'])==signature(effects(hold,lock)),'effects disagree')
    return signature(data)


def verify(dest,formal,code):
    manifest = read(dest/'manifest.json')
    raw = read(dest/'raw.json')
    require(manifest['raw']==signature(raw) and manifest['code']==raw['spec']['code']==code
            and manifest['session']==signature(raw['spec']),'manifest/session')
    return check(raw,formal)
