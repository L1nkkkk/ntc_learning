"""Foreground, restartable FBR-002 queue. Never trains or changes FBR-001."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import argparse
import csv
import shutil
import sys
import time
import threading
from pathlib import Path
import dabc as d
from dabc import (HERE,PC,L,CUT,END,BYTES,SHA,require,m,c,PLAN,SOURCES,CODES,read,signature,
                  np,timer)
import analysis002 as st
import native002 as native
import run_fbr001 as old
import fbr_fit as fit
from fbr_fit import atomic,put
import fbr_gpu as gpu
import fbr_history as history

DEST=HERE/'data'
SRC=PC/'fbr001'
SESSION=PLAN['upstream']['session'][:16]


def fingerprint(path):
    return SHA(path.read_bytes().replace(b'\r\n',b'\n'))


def code_id():
    files=[p for p in HERE.iterdir() if p.suffix in ('.py','.gd','.json','.csv')]
    files += [PC/'exp018'/'bc7_018.py',PC/'exp021b/replay/locked.gd',PC/'exp021b/level.gd',
              PC/'exp021b/shader21.py',PC/'exp021b/common21.py',PC/'exp022a/measure22.gd',PC/'exp022a/shader22.py']
    for dep in ('exp025','exp026','exp027','exp028'):
        files.extend(p for p in (PC/dep).iterdir() if p.suffix in ('.py','.gd','.json'))
    return signature([old.code_id(),{p.relative_to(PC).as_posix():fingerprint(p) for p in files}])


def pinned():
    p=PLAN['upstream']
    require(old.code_id()==p['code'] and fingerprint(SRC/'data/raw.json')==p['raw']
            and read(SRC/'data/manifest.json')=={k:p[k] for k in ('raw','session','code')},'FBR-001 archive/source mismatch')
    require(st.COLUMNS[2]=='normal_p95' and PLAN['layout']['level_bytes']==list(L.sizes)
            and PLAN['layout']['total_bytes']==BYTES==1398290,'layout mismatch')
    old_data=read(SRC/'data/raw.json')
    require(set(SOURCES)=={case+'/'+a for case in st.CASES for a in st.ARMS},'source inventory')
    for key,s in SOURCES.items():
        case,a=key.split('/')
        row=old_data['runs'][case]['arms'][a]
        require(all(row['fit'][k]==v for k,v in s['fit'].items()) and s['unique']==row['pick']['unique']
            and all(row['exports'][n]['payload']==s['D'+n] for n in ('0','1')),'reference drift '+key)
    with (HERE/'matrix.csv').open(encoding='utf-8-sig',newline='') as f:
        records=list(csv.DictReader(f))
    require(len(records)==336 and {r['id'] for r in records}==
            {case+'/'+name for case in st.CASES for name in st.LABELS},'incomplete 336 matrix')
    for r in records:
        key=r['material']+'-'+r['seed']+'/'+r['arm']
        tag=r['arm']+'.'+r['code']+'.'+r['alpha']
        expected={'D0.0':'D0','3T.0':'D1'}.get(tag[2:])
        require(r['id']==key+tag[1:] and int(r['nominee'])==int(tag in st.NOMINEES)
            and int(r['payload_bytes'])==BYTES and r['code'] in PLAN['stages'][r['stage']]
            and r['expected_sha256']==(SOURCES[key][expected]['sha'] if expected else ''),'matrix '+r['id'])
    pts={k:d.pool(k) for k in PLAN['uv']}
    prior=[(128,5302),(128,5303),(32,5304),(64,8201),(64,8202),(128,8203),
           (128,9407),(128,9353),(128,64182),(128,64883)]
    old.disjoint(dict(pts,**{str(s):m.points(n,s) for n,s in prior}))
    require(PLAN['uv']['pick']['sha256']==old_data['uv']['pick'],'old calibration points')
    return old_data['spec']


def locate(root):
    root=root.resolve()
    if root.name=='k6' and root.parent.name==SESSION:
        return root
    return root/'full'/SESSION/'k6'


def load_source(folder,src):
    record=read(folder/'fit.json')
    require(all(record.get(k)==v for k,v in src['fit'].items()),'fit identity '+str(folder))
    with np.load(folder/'end.npz',allow_pickle=False) as z:
        g,w=z['g'],z['w']
    require(g.shape==(L.off[-1],4) and w.shape==(9,9) and g.dtype==w.dtype==np.dtype('<f4')
            and np.isfinite(g).all() and np.isfinite(w).all()
            and fit.fingerprint(g,w)==record['final'],'bad floating checkpoint '+str(folder))
    for name in ('D0','D1'):
        f=folder/(name+'.bin')
        if f.exists():
            blob=f.read_bytes()
            require(c.fingerprints(blob,L)==src[name] and blob[L.chain:]==w.astype('<f2').tobytes(),
                    'bad existing payload '+str(f))
    return g,w


def inventory(root,emit):
    failures=[]
    for key,ref in SOURCES.items():
        try:
            load_source(root/key,ref)
            for n in ('D0','D1'):
                if not (root/key/(n+'.bin')).exists():
                    emit(key+' '+n+' missing; rebuild into new session and check original hashes')
        except Exception as e:
            failures.append(key+' '+str(e))
    require(not failures,'FBR-001 snapshots unavailable or different. No training.\n'+'\n'.join(failures))
    emit('Verified 24 training endpoints at '+str(root))


def pools(phys,small):
    uv={k:d.pool(k) for k in ('pick','proposal','diagnostic')}
    if small:
        uv={'pick':m.points(32,5301),'proposal':m.points(16,9601),'diagnostic':m.points(16,9604)}
    return uv,{k:c.reference(phys,v) for k,v in uv.items()}


def timing(g,d0,uv,ref,expected,short):
    """Three cold paired endpoint searches; no model, choice, or proposal caches."""
    costs=[]
    if not short:
        for r in range(3):
            order=['GF','GT'] if r%2==0 else ['GT','GF']
            row=dict(round=r,order=order)
            for name in order:
                start=timer()
                q,w=c.from_payload(d0,L)
                src=m.split(c.u8(g),L)[6]
                bank=d.bank(src,d0[CUT:END])
                pick=d.Search(q,w,src,uv['pick'],ref['pick'])
                prop=d.Search(q,w,src,uv['proposal'],ref['proposal'])
                parent,_=pick.scan(bank,'T')
                trial,_=prop.generate(parent,name[1])
                word,_=pick.scan([parent,trial],'T')
                row[name]=timer()-start
                require(word==expected[name],'paired timing changed bitstream')
                del pick,prop,q
            costs.append(row)
    return costs


def encode_one(folder,g,w,src,phys,uv,ref,emit,short=False):
    # Both historical bitstreams must be independently reproducible before selection.
    start=timer()
    old_streams,old_stats=c.variants(g,w,uv['pick'],ref['pick'],False,L)
    d0=old_streams['D0']
    if src:
        require(old_stats['unique']==src['unique'] and int(np.prod(src['unique']))<=8192,
                'three-profile bank changed, stop before enumeration')
        require(all(c.fingerprints(buf,L)==src[k] for k,buf in old_streams.items()),
                'cannot reproduce archived D0/D1, inspect codec, CPU and source')
    emit('D0/D1 reproduced; scoring banks')
    def search():
        streams,stats,times=d.families(g,d0,uv,ref,emit,not short)
        return dict(words={k:v.hex() for k,v in streams.items()},stats=stats,times=times)
    run_id=signature([code_id(),fit.fingerprint(g,w),SHA(d0),short])
    found=search() if short else old.cached(folder/'search.json',run_id,search)
    streams={k:bytes.fromhex(found['words'][k]) for k in CODES}
    stats,times=found['stats'],found['times'].copy()
    require(streams['3T']==old_streams['D1'][CUT:END],'D1 reproduction failed')
    times['old_fast_s']=old_stats['encode_D0_s']
    times['old_pick_s']=old_stats['increment_D1_s']
    payloads,meta={},{}
    for name,word in streams.items():
        parent=d0[:CUT]+word+d0[END:]
        def pair():
            if name=='D0':
                d.feedback(g,parent,alpha=0)
                if short:
                    d.feedback(g,parent,override=np.zeros((16,16,4)))
            t=timer()
            on,diag=d.feedback(g,parent,uv['diagnostic'],ref['diagnostic'])
            elapsed=timer()-t
            files={}
            for b,data in enumerate((parent,on)):
                tag=f'{name}.{b}'
                files[tag]=c.fingerprints(data,L)
                atomic(folder/(tag+'.bin'),data)
            require(on[CUT:]==parent[CUT:],'suffix mismatch')
            return dict(payloads=files,diag=diag,seconds=elapsed)
        emit('feedback '+name+' / 7 variants')
        row=pair() if short else old.cached(folder/(name+'.json'),signature([run_id,name,SHA(parent)]),pair)
        for tag,expected in row['payloads'].items():
            require(c.fingerprints((folder/(tag+'.bin')).read_bytes(),L)==expected,'resume file '+tag)
        payloads.update(row['payloads'])
        meta[name]=row['diag']
        times[name+'_feedback_with_diag_s']=row['seconds']
    emit('14 payloads checked'+('' if short else '; paired search timing'))
    costs=timing(g,d0,uv,ref,streams,short)
    times['total_s']=timer()-start
    return dict(float=fit.fingerprint(g,w),identity=src['fit']['identity'] if src else 'fixture',
                payloads=payloads,feedback=meta,search=stats,cost=times,paired_cost=costs)


def blob(root,case,tag,exports):
    arm,suffix=tag.split('.',1)
    key=case+'/'+arm
    data=(root/'outputs'/key/(suffix+'.bin')).read_bytes()
    require(c.fingerprints(data,L)==exports[key]['payloads'][suffix],'payload mismatch '+key+'.'+suffix)
    return data


def encode_all(root,key,source,materials,emit):
    exports={}
    order=['weave-1701/J','crest-1701/P']
    order+= [a for a in SOURCES if a not in order]
    durations=[]
    cached_material=None
    for index,name in enumerate(order):
        folder=root/'outputs'/name
        material=name.split('-')[0]
        if cached_material!=material:
            phys=materials[material][1]
            uv,ref=pools(phys,False)
            cached_material=material
        emit(f'encode {index+1}/24 {name}')
        def make():
            g,w=load_source(source/name,SOURCES[name])
            return encode_one(folder,g,w,SOURCES[name],phys,uv,ref,emit)
        fresh=not (folder/'receipt.json').exists()
        entry=old.cached(folder/'receipt.json',signature([key,name,SOURCES[name]]),make)
        st.audit_export(name,entry,SOURCES[name])
        exports[name]=entry
        case,arm=name.split('/')
        for suffix in entry['payloads']:
            blob(root,case,arm+'.'+suffix,exports)
        if index<2 and not (root/'validation.json').exists():
            emit('pilot validation '+name)
            vv=d.pool('validation')
            target=d.target_table(c.reference(phys,vv))
            evaluate_arm(root,key,'validation',exports,case,arm,vv,target)
            del target
        if fresh:
            durations.append(entry['cost']['total_s'])
        if len(durations)>=2:
            left=sum(not (root/'outputs'/k/'receipt.json').exists() for k in order[index+1:])
            emit('encoding ETA %.0f..%.0fs, evaluation excluded'%(left*min(durations),left*max(durations)))
    return exports


def evaluate_arm(root,key,phase,exports,case,arm,uv,target):
    folder=root/phase/case/arm
    rows={}
    for tag in [v for v in st.LABELS if v.startswith(arm+'.')]:
        sha=exports[case+'/'+arm]['payloads'][tag[2:]]['sha']
        def make():
            t=timer()
            data=d.evaluate(blob(root,case,tag,exports),uv,target)
            return dict(rows=data,seconds=timer()-t)
        record=old.cached(folder/(sha[:20]+'.json'),signature([key,phase,sha]),make)
        rows[tag]=record['rows']
    return rows


def evaluate_all(root,key,phase,exports,materials,emit):
    uv=d.pool(phase)
    result={}
    for name in st.MATS:
        target=d.target_table(c.reference(materials[name][1],uv))
        for seed in st.SEEDS:
            case=f'{name}-{seed}'
            result[case]={}
            for arm in st.ARMS:
                emit(f'{phase} {case}/{arm}  {len(result[case])}/42')
                result[case].update(evaluate_arm(root,key,phase,exports,case,arm,uv,target))
        del target
    return result


def prior_guard(root):
    for prior in root.parent.glob('*'):
        if not prior.is_dir():
            continue
        held=any((prior/x).exists() for x in ('hold','hold.json','decision.json','probes'))
        sealed=(prior/'locked.json').is_file()
        require(not held or sealed,'hold evidence without lock '+str(prior))
        require(not sealed or prior==root,'previous frozen session; restore original environment '+str(prior))
    guard=root.parent/'frozen-session.json'
    if guard.is_file():
        data=read(guard)
        require(data['session']==root.name and (root/'locked.json').is_file() and
                data['lock']==signature(read(root/'locked.json')),'frozen session changed')


def freeze(root,lock):
    prior_guard(root)
    path=root/'locked.json'
    if path.is_file():
        require(read(path)==lock,'validation or lock changed; do not reselect')
    else:
        require(not any((root/dest).exists() for dest in ('hold','decision.json','probes')),
                'hold evidence exists without lock')
        put(path,lock)
    guard=root.parent/'frozen-session.json'
    if not guard.exists():
        put(guard,dict(session=root.name,lock=signature(lock)))
    return signature(lock)


def native_stage(root,decision,exe,materials,exports,key,emit):
    result={}
    if decision['winner']==st.BASE:
        emit('No candidate promoted. Keep J0, skip production GPU comparisons.')
        return result
    for name in st.MATS:
        hist=history.History(name,*materials[name],'cuda')
        for seed in st.SEEDS:
            case=f'{name}-{seed}'
            for tag in (st.BASE,decision['winner']):
                k=case+'/'+tag
                emit('GPU probe '+k)
                buf=blob(root,case,tag,exports)
                folder=root/'probes'/k
                info=old.cached(folder/'ok.json',signature([key,k,SHA(buf)]),
                    lambda:native.run(exe,folder,buf,True,hist))
                native.verify(name,info,SHA(buf))
                result[k]=info
    return result


def same_curves(records,exports):
    seen={}
    for case,bank in records.items():
        for tag,rows in bank.items():
            h=exports[case+'/'+tag[0]]['payloads'][tag[2:]]['sha']
            require(seen.setdefault((case,h),rows)==rows,'same payload produced different scores')


def bindings(spec,exports,validation):
    same_curves(validation,exports)
    return dict(session=signature(spec),exports=signature(exports),protocol=signature(PLAN),
                raw_validation=signature(validation),sources=spec['sources'],thresholds=PLAN['promote'],
                validation_points=PLAN['uv']['validation']['sha256'])


def verify_raw(x):
    spec=x['spec']
    pinned_spec=pinned()
    require(spec['experiment']=='FBR-002' and spec['formal'] and spec['device']=='cuda' and spec['os']=='Windows'
            and '5060 ti' in spec['gpu'].lower() and spec['code']==code_id() and spec['sources']==pinned_spec['sources']
            and spec['input']==PLAN['inputs'] and x['columns']==st.COLUMNS and spec['protocol']==signature(PLAN)
            and spec['godot']==gpu.ENGINE and spec['mode']=='run' and spec['steps']==0
            and spec['archive']==PLAN['upstream']['raw'] and spec['side']==128
            and spec['shaders']==[SHA(gpu.shader(L).encode())] and spec['layouts']==[L.describe()]
            and spec['drivers'] and spec['vram']>0,'not a formal archive')
    exports=x['exports']
    require(set(exports)==set(SOURCES),'24 endpoints required')
    for k,v in exports.items():
        st.audit_export(k,v,SOURCES[k])
    for phase in ('validation','hold'):
        timings=x['evaluation_seconds'][phase]
        require(set(timings)==set(st.CASES),'evaluation times')
        for case,records in timings.items():
            require(set(records)==set(st.LABELS) and all(0<t<1e7 for t in records.values()),'missing timing')
    val=st.table(x['validation'])
    frozen=st.lock(val,bindings(spec,exports,x['validation']))
    require(frozen==x['lock'],'bad lock')
    same_curves(x['hold'],exports)
    held=st.table(x['hold'])
    decision=st.final(val,held,frozen)
    require(decision==x['decision'],'bad decision')
    expected={} if decision['winner']==st.BASE else {
        case+'/'+tag:(case,tag) for case in st.CASES for tag in (st.BASE,decision['winner'])}
    require(set(x['probes'])==set(expected),'wrong number of promoted probes')
    for k,(case,tag) in expected.items():
        payload=exports[case+'/'+tag[0]]['payloads'][tag[2:]]
        native.verify(case.split('-')[0],x['probes'][k],payload['sha'])
    return signature(x)


def verify(dest=DEST):
    x=read(dest/'raw.json')
    manifest=read(dest/'manifest.json')
    require(manifest==dict(code=code_id(),session=signature(x['spec']),raw=signature(x)),'archive checksum')
    sha=verify_raw(x)
    print('VERIFIED FBR-002 formal',sha,'winner',x['decision']['winner'],flush=True)
    return x


def archive(x):
    sha=verify_raw(x)
    for name,data in [('raw.json',x),('manifest.json',dict(code=code_id(),session=signature(x['spec']),raw=sha))]:
        path=DEST/name
        if path.exists():
            require(read(path)==data,'existing data differs, refusing overwrite '+str(path))
        else:
            put(path,data)
    verify()


def fixture(work,exe,materials,spec,production,emit):
    folder=work/'sample'/signature(spec)[:16]
    name='weave'
    mat,phys=materials[name]
    g,w=m.init(8342,L)
    uv,refs=pools(phys,True)
    entry=encode_one(folder,g,w,None,phys,uv,refs,emit,True)
    sample=m.points(24,9692)
    target=d.target_table(c.reference(phys,sample))
    bank={}
    for tag,src in entry['payloads'].items():
        b=(folder/(tag+'.bin')).read_bytes()
        require(c.fingerprints(b,L)==src,'smoke blob')
        rows=d.evaluate(b,sample,target)
        st.summarize(rows)
        bank['J.'+tag]=rows
    st.table({'weave-1701':bank},False)
    payload=(folder/'GT.1.bin').read_bytes()
    hist=history.History(name,mat,phys,spec['device'])
    info=native.run(exe,folder/'gpu',payload,production,hist)
    native.verify(name,info,SHA(payload),production)
    emit(f"fixture: {len(bank)} exports; {info['device']['probes']} probes; {info['device']['gpu']}")
    return dict(exports=signature(entry),native=signature(info),device=info['device'])


def gate(work,spec,kind,create=None):
    path=work/(kind+'-ok.json')
    env=signature({k:v for k,v in spec.items() if k!='mode'})
    if create is not None:
        put(path,dict(env=env,evidence=create,checksum=signature([env,kind,create])))
    require(path.is_file(),'first run '+kind)
    receipt=read(path)
    require(receipt['env']==env and receipt['checksum']==signature([env,kind,receipt['evidence']]),
            'environment changed, repeat '+kind)


def recorded_costs(root,exports):
    values={}
    for phase in ('validation','hold'):
        bank={}
        for case in st.CASES:
            bank[case]={}
            for tag in st.LABELS:
                arm=tag[0]
                h=exports[case+'/'+arm]['payloads'][tag[2:]]['sha']
                rec=read(root/phase/case/arm/(h[:20]+'.json'))
                require(signature(rec['content'])==rec['digest'],'timing receipt')
                bank[case][tag]=rec['content']['seconds']
        values[phase]=bank
    return values


def execute(arg,work,emit):
    if arg.action in ('bench','verify-bench'):
        import bench002
        return bench002.main(arg,verify(),work,emit)
    if arg.action=='run' and (DEST/'manifest.json').exists():
        verify()
        emit('existing archive verified; no recompute')
        return
    old_spec=pinned()
    production=arg.action!='dev'
    exe=gpu.executable(arg.godot)
    fit.configure('cuda' if production else 'cpu')
    source=locate(arg.source)
    if production:
        inventory(source,emit)
    materials={n:m.material(n,arg.assets,L) for n in (st.MATS if production else ['weave'])}
    spec=old.platform_spec(arg,code_id(),materials,production,L)
    spec.update(experiment='FBR-002',version=1,protocol=signature(PLAN),archive=PLAN['upstream']['raw'],
        steps=0,layouts=[L.describe()],shaders=[SHA(gpu.shader(L).encode())],side=128 if production else 24)
    if production:
        require(spec['input']==old_spec['input'] and spec['sources']==old_spec['sources'],
                'FBR-001 source/pyramid changed; use original environment')
    emit(f"verified input and platform: {spec['gpu']}, Godot {spec['godot']}")
    if arg.action=='check':
        require(shutil.disk_usage(work).free>=3*1024**3,'3 GiB needed for main queue')
        history.probes()
        gate(work,spec,'check',dict(source=signature(SOURCES),inputs=spec['input']))
        emit('CHECK PASSED. Native Godot test runs in smoke.')
        return
    if production:
        gate(work,spec,'check')
    if arg.action in ('smoke','dev'):
        evidence=fixture(work,exe,materials,spec,production,emit)
        if production:
            gate(work,spec,'smoke',evidence)
        emit('SMOKE PASSED' if production else 'DEV PASSED (non-formal)')
        return
    gate(work,spec,'smoke')
    key=signature(spec)
    root=work/'full'/key[:16]
    emit('session '+str(root))
    started=timer()
    prior_guard(root)
    exports=encode_all(root,key,source,materials,emit)
    def evaluate(phase,token):
        return old.cached(root/(phase+'.json'),signature([token,phase]),
                          lambda:evaluate_all(root,token,phase,exports,materials,emit))
    validation=evaluate('validation',key)
    table=st.table(validation)
    frozen=st.lock(table,bindings(spec,exports,validation))
    receipt=freeze(root,frozen)
    emit('locked '+frozen['candidate']+' receipt '+receipt)
    held=evaluate('hold',receipt)
    decision=st.final(table,st.table(held),frozen)
    keep=old.cached(root/'decision.json',receipt,lambda:decision)
    require(keep==decision,'changed post-lock decision')
    probes=native_stage(root,decision,exe,materials,exports,receipt,emit)
    # Seal before publishing. An interrupted copy can be verified and reissued.
    x=dict(spec=spec,exports=exports,columns=st.COLUMNS,validation=validation,hold=held,
           lock=frozen,decision=decision,probes=probes,evaluation_seconds=recorded_costs(root,exports))
    archive(x)
    emit(f"local complete, winner {decision['winner']}, elapsed this attempt {timer()-started:.1f}s")


class Monitor:
    def __init__(self,work,action):
        self.work,self.action=work,action
        self.time=timer()
        self.done=threading.Event()
        self.mutex=threading.Lock()
        self.message='starting'
        self.last=timer()
    def write(self,msg,state='running'):
        with self.mutex:
            self.last=timer()
            seconds=round(timer()-self.time,1)
            self.message=msg
            line=f'{time.strftime("%Y-%m-%d %H:%M:%S")} {seconds:7.1f}s {self.action} {msg}'
            print(line,flush=True)
            with (self.work/'progress.log').open('a',encoding='utf8') as f:
                print(line,file=f)
            put(self.work/'status.json',dict(action=self.action,pid=os.getpid(),state=state,
                elapsed=seconds,unix=time.time(),message=msg))
        if state=='running' and (self.work/'pause').exists():
            raise KeyboardInterrupt('paused at stage boundary')
    def beat(self):
        while not self.done.wait(10):
            if timer()-self.last>=19:
                with self.mutex:
                    if self.done.is_set():
                        break
                    line=f'heartbeat +{timer()-self.time:.0f}s {self.message}'
                    print(line,flush=True)
                    with (self.work/'progress.log').open('a',encoding='utf8') as f:
                        print(line,file=f)
                    self.last=timer()
    def run(self,arg):
        thread=threading.Thread(target=self.beat,daemon=True)
        thread.start()
        try:
            self.write('starting')
            execute(arg,self.work,self.write)
            self.write('done','complete')
        except BaseException as e:
            self.write(f'{type(e).__name__}: {e}','failed')
            raise
        finally:
            self.done.set()
            thread.join()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('status','check','smoke','run','verify','dev','bench','verify-bench'))
    p.add_argument('--work',type=Path,default=PC/'runs/fbr002')
    p.add_argument('--source',type=Path,default=PC/'runs/fbr001',help='old FBR-001 work root, read only')
    p.add_argument('--assets',type=Path,default=PC/'runs/exp025/assets')
    p.add_argument('--models28',type=Path,default=PC/'runs/exp028',help='EXP-028 work root or models folder')
    p.add_argument('--godot',type=Path)
    arg=p.parse_args()
    if arg.action=='verify':
        verify()
        return
    work=arg.work.resolve()
    if arg.action=='status':
        path=work/'status.json'
        print(read(path) if path.exists() else 'No session at '+str(work))
        if (DEST/'manifest.json').exists():
            print('Archived:',read(DEST/'manifest.json'))
        return
    require(not work.is_relative_to(arg.source.resolve()) and not work.is_relative_to(HERE)
            and not work.is_relative_to(arg.assets.resolve()),'choose a separate --work directory')
    work.mkdir(parents=True,exist_ok=True)
    with old.exclusive(work):
        Monitor(work,arg.action).run(arg)


if __name__=='__main__':
    main()
