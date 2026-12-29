"""Predeclared selection, paired effects and portable artifact checks."""
from collections import defaultdict
import statistics
import numpy as np
import fbr_model as m
from fbr_model import ARMS,NAMES,SEEDS,SHA,require
from fbr_codec import HEAD,summary,COLS
from fbr_fit import signature,read
import fbr_gpu as gpu
import fbr_history as history

LABELS = tuple(a+d for a in ARMS for d in ('0','1'))+('J2','P2')
PRIMARY = {'J0','J1','A0','R0','G0','P0','F0'}
GATES = {'K':.5,'q35':-.10,'l0':-.20,'before':-.2,'after':-.2,'far':-.2,
         'far_int':-.2,'n0':.20,'nK':.20,'worst_q35':-.5}


def average(items):
    return {k:statistics.mean(q[k] for q in items) for k in items[0]}


def paired(bank,test,base,subtract=None,layout=m.SMALL):
    """Pair identical seed and material before equal aggregation."""
    groups = defaultdict(list)
    for key,models in bank.items():
        u,v = summary(models[test],layout),summary(models[base],layout)
        delta = {k:u[k]-v[k] for k in u}
        if subtract:
            q,r = (summary(models[t],layout) for t in subtract)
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


def lock_for(bank,layout=m.SMALL):
    # D2 is diagnostic only. Stable name order is the final tiebreak.
    scores = {t:paired(bank,t,'J0',layout=layout) for t in LABELS if t[-1]!='2' and t!='J0'}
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


def effects(bank,lock,layout=m.SMALL):
    winner,training = lock['candidate'],lock['training']
    a = winner[0]
    pairs = [('A0','J0'),('R0','A0'),('G0','A0'),('P0','A0'),('F0','P0'),
             ('J1','J0'),(a+'0','J0'),(a+'1','J1'),(a+'1',a+'0'),(winner,'J0')]
    pairs += [(x+'0','J0') for x in ARMS if x!='J']
    out = {x+'-'+y:paired(bank,x,y,layout=layout) for x,y in pairs if x!=y}
    interaction = paired(bank,a+'1',a+'0',('J1','J0'),layout) if a!='J' else None
    def passed(label):
        return label!='J0' and qualifies(out[label+'-J0'])
    return dict(differences=out,interaction=interaction,
                training_reproduced=passed(training),reproduced=passed(winner))


def check_metrics(rows,layout):
    a = np.asarray(rows,dtype=float)
    require(a.shape==(layout.rows,len(COLS)) and np.isfinite(a).all(),'missing/nonfinite LOD')
    require((a[:,1:]>=0).all() and (a[:,1]<=1.00001).all() and (a[:,2]<=180).all(),'bad metrics')
    require(np.allclose(a[:,0],-10*np.log10(a[:,1].clip(1.e-12)),atol=1.e-8,rtol=0),'PSNR/MSE mismatch')


def check_export(row,arm,layout):
    exports = row['exports']
    require(set(exports)==({'0','1','2'} if arm in 'JP' and layout!=m.ALT else {'0','1'}),'export set')
    for t,v in exports.items():
        q = v['payload']
        require(len(q['levels'])==len(layout.dims) and q['size']==layout.chain+HEAD and len(q['sha'])==64,'layout')
        check_metrics(v['val'],layout)
    s = row['pick']
    a,b = [exports[t]['payload'] for t in ('0','1')]
    require(a['head']==b['head'] and all(a['levels'][i]==b['levels'][i] for i in range(len(layout.dims)) if i!=layout.k),
            'D1 changed a different layer/head')
    require(len(s['chosen'])==len(s['unique'])==layout.blocks and set(s['unique'])<={1,2,3}
            and set(s['chosen'])<={0,1,2} and s['changed']==sum(x!=0 for x in s['chosen'])
            and s['identical']==(a['sha']==b['sha'])==(s['changed']==0)
            and all(c==0 or n>1 for n,c in zip(s['unique'],s['chosen']))
            and s['score_after']<=s['score_before']+1.e-13,'D1 candidate audit failed')
    if '2' in exports:
        d = exports['2']['payload']
        require(d['levels'][:layout.k]==a['levels'][:layout.k] and s['D2']['identity_err']<1.e-9
                and len(s['D2']['scales'])==4 and all(1.e-5<=v<=1 for v in s['D2']['scales']),
                'bad D2')
    require(set(row['quant'])=={'fp','head16','u8','base7','detail7','both7'},'mixed diagnostics')


def validation_bank(runs):
    return {cell:{a+d:e['val'] for a,r in val['arms'].items() for d,e in r['exports'].items()}
            for cell,val in runs.items()}


def transfer_arms(lock):
    return tuple(dict.fromkeys(('J',lock['candidate'][0])))


def transfer_labels(lock):
    return sorted(a+d for a in transfer_arms(lock) for d in ('0','1'))


def fixed_scale_delta(primary,alt,labels):
    """Compare K5 - K6 only at the same absolute LOD, never relative to different K."""
    fields = ('l0','q35','l5','q56','l6','q67','tail_inner','tail_int','last','n0','n5','n6')
    results = {}
    for tag in labels:
        groups = defaultdict(list)
        for key in primary:
            a,b = summary(alt[key][tag],m.ALT),summary(primary[key][tag],m.MAIN)
            groups[key.split('-')[0]].append({k:a[k]-b[k] for k in fields})
        means = {n:average(rows) for n,rows in groups.items()}
        results[tag] = dict(mean=average(list(means.values())),materials=means)
    return results


def check_gpu(probe,expected,production,layout,name):
    dev = probe['device']
    lods = gpu.inputs(layout)[1]
    count = (len(lods)+1)*384
    if layout.side==1024:
        count += history.POINTS
        history.verify(name,probe['historical'])
    else:
        require(probe['historical'] is None,'unexpected history')
    require(probe['byte_sha']==expected and probe['shader']==SHA(gpu.shader(layout).encode())
            and dev['method']=='forward_plus' and dev['driver'].lower()=='vulkan'
            and dev['layout']==[[layout.side,len(layout.dims),layout.chain]] and dev['probes']==count
            and dev['fp32_bytes']==336 and 0<=probe['mixed_max']<1.e-4
            and probe['lods']==lods.tolist(),'Vulkan layout or mixed output')
    require(not production or '5060 ti' in dev['gpu'].lower(),'wrong Vulkan GPU')
    for key in ('raw_regular','raw_wrap','post_regular','post_wrap'):
        x = np.array(probe[key])
        require(x.shape==(len(lods),3) and np.isfinite(x).all() and (x>=0).all()
                and (x[:,0]<=.005).all() and (x[:,1]<=.025).all(),'bad readback '+key)


def check_part(part,layout,arms,labels,native,spec,cells,streams):
    runs = part['runs']
    require(set(runs)==cells==set(part['hold']),'cell count')
    held = {}
    for cell,r in runs.items():
        name,seed = cell.split('-')
        seed = int(seed)
        models = r['arms']
        require(set(models)==set(arms),'missing trajectory')
        warm = r['warm']
        require(warm['initial']==streams[seed,'initial'],'unpaired warm start')
        for arm,q in models.items():
            check_export(q,arm,layout)
            t = q['fit']
            require(t['initial']==(r['pca']['initial'] if arm in 'PF' else warm['final']),'wrong start')
            if arm=='F':
                require(t['base_initial']==t['base_final'],'F not frozen')
        for arm,t in [('warm',warm)]+[(a,q['fit']) for a,q in models.items()]:
            require(t['arm']==arm and t['steps']==spec['steps'] and
                    t['uv']==streams[seed,arm=='warm'] and
                    [s['step'] for s in t['trace']]==[spec['steps']*i//4 for i in range(5)],'training trace')
        require(sorted(part['hold'][cell])==sorted(labels),'unplanned holdout')
        held[cell] = {}
        for tag,item in part['hold'][cell].items():
            payload = models[tag[0]]['exports'][tag[1]]['payload']
            require(payload['sha']==item['sha'],'wrong held-out model')
            check_metrics(item['lod'],layout)
            held[cell][tag] = item['lod']
            require(('probe' in item)==(tag in native),'native coverage')
            if tag in native:
                check_gpu(item['probe'],item['sha'],spec['device']=='cuda',layout,name)
    return held


def check(data,formal):
    from fbr_fit import fingerprint
    spec = data['spec']
    mode = spec['mode']
    require(mode in ('run','dev1k','dev','smoke') and formal==(mode=='run')==spec['formal'],'bad profile')
    big = mode in ('run','dev1k')
    layout = m.MAIN if big else m.SMALL
    layouts = [m.MAIN,m.ALT] if big else [m.SMALL]
    require(spec['experiment']=='FBR-001' and spec['version']==3 and spec['steps']==(1024 if formal else 8)
            and spec['side']==(128 if formal else 32) and data['columns']==list(COLS)
            and spec['layouts']==[l.describe() for l in layouts] and spec['header_bytes']==HEAD
            and spec['shaders']==[SHA(gpu.shader(l).encode()) for l in layouts]
            and spec['references']==signature(m.REFS),'wrong mode/budget')
    if mode in ('run','smoke'):
        require(spec['os']=='Windows' and spec['device']=='cuda' and '5060 ti' in spec['gpu'].lower()
                and spec['godot']==gpu.ENGINE,'wrong training platform')
    names,seeds = (NAMES,SEEDS) if formal else (NAMES[:1],SEEDS[:1])
    cells = {f'{n}-{s}' for n in names for s in seeds}
    require(set(spec['sources'])==set(names),'wrong sources')
    if big:
        require(spec['input']=={n:m.REFS['materials'][n]['source'] for n in names},'old input mismatch')
    uv = {tag:SHA(m.points(32 if tag=='diagnostic' else spec['side'],5301+i).tobytes())
          for i,tag in enumerate(('pick','validation','hold','diagnostic'))}
    require(data['uv']==uv and len(set(uv.values()))==4,'evaluation UV mismatch')
    streams = {(s,w):SHA(m.stream(s,w,spec['steps'],layout).tobytes()) for s in seeds for w in (False,True)}
    for s in seeds:
        streams[s,'initial'] = fingerprint(*m.init(s,layout))
    lock = data['lock']
    require(lock==lock_for(validation_bank(data['runs']),layout),'selection differs')
    held = check_part(data,layout,ARMS,lock['pending'],lock['native'],spec,cells,streams)
    require(signature(data['effects'])==signature(effects(held,lock,layout)),'effects disagree')
    if big:
        labels = transfer_labels(lock)
        alt = check_part(data['k5'],m.ALT,transfer_arms(lock),labels,labels,spec,cells,streams)
        require(signature(data['k5_minus_k6'])==signature(fixed_scale_delta(held,alt,labels)),'K comparison')
    else:
        require('k5' not in data,'unexpected K5 transfer')
    return signature(data)


def verify(dest,formal,code):
    manifest = read(dest/'manifest.json')
    raw = read(dest/'raw.json')
    require(manifest['raw']==signature(raw) and manifest['code']==raw['spec']['code']==code
            and manifest['session']==signature(raw['spec']),'manifest/session')
    return check(raw,formal)
