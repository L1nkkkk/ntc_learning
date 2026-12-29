"""Conditional Windows replay. A failed or absent replay cannot invalidate quality data."""
from pathlib import Path
import sys
from types import SimpleNamespace
import subprocess
from transition002 import summarize
import numpy as np
import dabc as d
from dabc import PC,HERE,SHA,L,require,read,signature,m,c
from fbr_fit import atomic,put
import fbr_gpu as gpu
import run_fbr001 as old
import analysis002 as st

sys.path.insert(0,str(PC/'exp028'))
import plan28 as pl
import gpu28
import bench27
import rank_edges

DIRECT,B,X,F=pl.DIRECT,pl.B,pl.X,pl.D
BASE,NEW='baseline','selected'
MAIN=[DIRECT,B,X,F,BASE,NEW]
TAGS=['floor','weave','column','crest']
FAR=[BASE,NEW]
FRAMES=['lod0','ramp','split','stripe','random_uv']
TRANS=['split56','stripe56','lod6','lod8']
EXPECTED={'floor':2,'weave':4,'column':2,'crest':3}
RAW28='55fd4ed5c07d7dae58c9d1865600ec253707ebcfd7ef55d3a6c4e0de6409aade'
DEST=HERE/'performance'

# FBR stores 9 rows of [WR,WB,b]. 18 coefficient vec4s plus 3 packed bias vec4s.
CORE="""
void read_head(vec2 p,float lod,out vec3 a,out vec3 b,out vec3 c){
    float l=clamp(lod,0.0,10.0);
    vec4 base=(textureLod(atlas,p,max(l,6.0))-0.5)*(255.0/256.0);
    vec4 r=vec4(0.0);
    if(l<6.0){
        r=(textureLod(atlas,p,min(l,5.0))-0.5)*(255.0/256.0)*clamp(6.0-l,0.0,1.0);
    }
    float y[9];
    for(int j=0;j<9;j++){
        y[j]=dot(weights[2*j],r)+dot(weights[2*j+1],base)+weights[18+j/4][j%4];
    }
    a=clamp(vec3(y[0],y[1],y[2]),0.0,1.0);
    vec3 n=2.0*clamp(vec3(y[3],y[4],y[5]),0.0,1.0)-1.0;
    b=0.5+0.5*n/max(length(n),0.000001);
    c=clamp(vec3(y[6],y[7],y[8]),0.0,1.0);
}
"""


def pack(head):
    a=np.frombuffer(head,dtype='<f2').astype('<f4').reshape(9,9)
    return a[:,:8].tobytes()+np.pad(a[:,8],(0,3)).tobytes()


def spatial(arm):
    if arm not in FAR:
        return pl.spatial(arm,1024)
    tpl=pl.spatial(X,1024)
    require('void fragment()' in tpl and 'weights[152]' in tpl,'spatial template changed')
    return tpl.split('uniform vec4 weights[')[0]+"""
uniform vec4 weights[21];
uniform sampler2D atlas : filter_linear_mipmap, repeat_enable;
"""+CORE+"""
void material_at(vec2 p,float l,out vec3 a,out vec3 n,out vec3 m){
    read_head(p,l,a,n,m);
    a=linear_color(a);
    n=n*2.0-1.0;
}
void fragment()"""+tpl.split('void fragment()')[1]


def kernel(arm,count,far):
    text=pl.pc_probe.shader(X if arm in FAR else arm,count,1024)
    if arm in FAR:
        text=text.split('float affine26')[0].replace('weights[152]','weights[21]')+CORE+'void main(){'+text.split('void main(){')[1]
    # Identical UV and LOD generation for every kernel. Random UVs are UNORM16 pairs.
    first,tail=text.split('    float l=float(mode-1)*0.5;')
    tail=tail.split('    vec3 a,b,c;',1)[1]
    body="""
    float l=0.0;
    if(mode==0){p=points[k].xy;l=points[k].z;}
"""
    if far:
        body+="""
    if(mode==1) l=(xy.x<screen_w/2)?5.5:6.5;
    if(mode==2) l=((xy.x & 3)<2)?5.5:6.5;
    if(mode==3) l=6.0;
    if(mode==4) l=8.0;
"""
    else:
        body+="""
    if(mode==2) l=p.x*5.0;
    if(mode==3) l=(xy.x<screen_w/2)?0.5:1.5;
    if(mode==4) l=((xy.x & 3)<2)?0.5:1.5;
    if(mode==5){
        l=p.x*5.0;
        p=unpackUnorm2x16(floatBitsToUint(points[COUNT+k/4][k%4]));
    }
""".replace('COUNT',str(count))
    return first+body+'    vec3 a,b,c;'+tail


def load_controls(models,name):
    folder=models/name
    require(folder.is_dir(),'missing EXP-028 models at '+str(folder))
    raw=(pl.HERE/'data/raw.json').read_bytes().replace(b'\r\n',b'\n')
    require(SHA(raw)==RAW28,'EXP-028 archive mismatch')
    import json
    row=json.loads(raw)['materials'][name]
    require(row['source']==d.PLAN['inputs'][name] and row['slot']==pl.TARGETS[name],'EXP-028 source')
    base=dict(name=name,index=pl.TARGETS[name],resolution=1024,normal_scale=1,roughness=1,metallic=1)
    out={}
    for key in ('reference','tail',DIRECT):
        files=[]
        for channel in ('tex_c','tex_n','tex_m'):
            file=folder/key/(channel+('.bc7' if key==DIRECT else '.half'))
            files.append(dict(name=channel,file=file.as_posix(),side=16 if key=='tail' else 1024,
                              sha256=SHA(file.read_bytes())))
        raw=b''.join(Path(f['file']).read_bytes() for f in files)
        if key=='tail':
            require(SHA(raw)==row['tail'],'tail hash '+name)
            tail,tail_bytes=files,raw
        else:
            if key==DIRECT:
                require(SHA(raw)==row['models'][key]['id'] and len(raw)==pl.BYTES[key],'direct bytes')
            else:
                require([f['sha256'] for f in files]==row['reference'],'reference changed')
            out[key]=dict(base,images=files)
    for arch in (B,X,F):
        spec=pl.m.model_files(folder/arch,'B0' if arch==B else 'G2',1024)
        fp=Path(spec['weights']).read_bytes()
        raw=b''.join(Path(x['file']).read_bytes() for x in spec['chains'])+fp
        params=folder/arch/'uniform.f32'
        z=row['models'][arch]
        require(SHA(raw)==z['id'] and SHA(raw+tail_bytes)==z['storage']['sha'] and
                len(raw)+len(tail_bytes)==pl.BYTES[arch] and params.read_bytes()==pl.buffer(arch,fp)
                and SHA(params.read_bytes())==z['ubo'],'control mismatch '+arch)
        out[arch]=dict(base,chains=spec['chains'],packed=params.as_posix(),images=tail)
    return out


def feature_spec(out,name,buf):
    atomic(out/'atlas.bc7',buf[:L.chain])
    atomic(out/'uniform.f32',pack(buf[L.chain:]))
    atomic(out/'weights.fp16',buf[L.chain:])
    return dict(index=pl.TARGETS[name],name=name,resolution=1024,normal_scale=1,roughness=1,metallic=1,
        chains=[dict(file=(out/'atlas.bc7').as_posix(),side=1024,mips=11)],
        packed=(out/'uniform.f32').as_posix(),images=[])


def reference(arm,item,uv):
    def sample(i,n):
        rec=item['chains'][i]
        return pl.inputs27.sample_bc7(rec['file'],rec['side'],uv,n,True)
    if arm==DIRECT:
        return np.concatenate([pl.inputs27.sample_bc7(v['file'],1024,uv,6,False) for v in item['images']],-1)
    buf=Path(item['packed']).with_name('weights.fp16').read_bytes()
    w=np.frombuffer(buf,'<f2').astype(float)
    if arm in FAR:
        grid,head=c.from_payload(Path(item['chains'][0]['file']).read_bytes()+buf,L)
        return c.endpoints(grid,head,uv,L)
    if arm==X:
        return rank_edges.endpoint(rank_edges.inputs(sample(0,6)),rank_edges.unpack(buf))
    if arm==B:
        return np.concatenate((sample(0,6),sample(1,5)[[0,0,1,2,3,4]]),-1)@w[:72].reshape(9,8).T+w[72:]
    return pl.fr.endpoints(sample(0,7),w[:72].reshape(9,8),w[72:].reshape(-1,9))


def balanced(seq,n):
    r=[seq[i%len(seq):]+seq[:i%len(seq)] for i in range(n//2)]
    return r+[q[::-1] for q in r]


def compute(s,out,items,far):
    arms=FAR if far else MAIN
    patterns=TRANS if far else FRAMES
    w,h=(192,104) if s.smoke else (2560,1440)
    uv=m.points(16 if s.smoke else 64,9711)
    levels=81 if far else 41
    lod=np.arange(levels)/8
    mix=np.resize([44,48,52,64] if far else [4,12,20,28],len(uv))
    probes=np.zeros((len(lod)+1,len(uv),4),'<f4')
    probes[:,:,:2]=uv
    probes[:-1,:,2]=lod[:,None]
    probes[-1,:,2]=lod[mix]
    count=probes.size//4
    rand=np.random.default_rng(9702).integers(0,65536,(w*h,2),dtype='<u2')
    atomic(out/'points.f32',probes.tobytes()+rand.tobytes())
    cfg=dict(points=(out/'points.f32').as_posix(),count=count,width=w,height=h,patterns=len(patterns),
        orders=balanced(arms,2 if s.smoke else 12),warm=0 if s.smoke else 4,chains={},arms={})
    for tag in arms:
        item=items[tag]
        cfg['chains'][tag]=item['chains'] if tag!=DIRECT else [dict(f,mips=11) for f in item['images']]
        cfg['arms'][tag]=dict(shader=kernel(tag,count,far),packed=item.get('packed',''),arch=tag)
    info=gpu28.godot(s,out,PC/'exp027/measure27.gd',cfg)
    require(set(info['arms'])==set(arms) and not info['skipped'],'missing kernels')
    for tag in arms:
        meta=info['arms'][tag]
        raw=Path(items[tag]['packed']).read_bytes() if tag!=DIRECT else b''
        require(meta['shader_sha']==SHA(cfg['arms'][tag]['shader'].encode()) and
                meta['spirv']==SHA((out/(tag+'.spv')).read_bytes()) and meta['uniform_bytes']==len(raw)
                and meta['packed_sha']==(SHA(raw) if raw else ''),'wrong kernel/coefficients')
        value=np.fromfile(out/(tag+'.f32'),'<f4').reshape(-1,len(uv),9)
        e=abs(value[-1]-value[mix,np.arange(len(uv))]).max()
        ref=reference(tag,items[tag],uv)
        errors=abs(value[:-1]-m.post(c.interpolate(ref,lod)))
        stats=np.column_stack((errors.mean((1,2)),np.percentile(errors,99,axis=(1,2))))
        require(np.isfinite(value).all() and e<1e-4 and stats[:,0].max()<=.005
                and stats[:,1].max()<=.025,'compute output '+tag+' mixed '+str(e)+' errors '+str(stats.max(0)))
        meta.update(errors=stats.tolist(),mixed=float(e))
    info.update(width=w,height=h,patterns=patterns,orders=cfg['orders'],warm=cfg['warm'],
                random_uv_sha=SHA(rand.tobytes()))
    timing_table(info,far,s.smoke)
    return info


def timing_table(info,far,smoke=False):
    arms=FAR if far else MAIN
    patterns=TRANS if far else FRAMES
    rounds=2 if smoke else 12
    require(info['patterns']==patterns and info['orders']==balanced(arms,rounds)
            and set(info['arms'])==set(arms) and (smoke or ('5060 ti' in info['gpu'].lower()
            and info['warm']==4 and [info['width'],info['height']]==[2560,1440])),'schedule')
    require(info['driver'].lower()=='vulkan' and info['method']=='forward_plus','backend')
    require([list(row[:3]) for row in info['timings']]==
        [[r,p,a] for r,order in enumerate(info['orders']) for p in range(1,len(patterns)+1) for a in order],
        'wrong timestamp sequence')
    data=np.zeros((rounds,len(patterns),len(arms)))
    for i,j,a,n in info['timings']:
        require(0<=i<rounds and 1<=j<=len(patterns) and n>0 and data[i,j-1,arms.index(a)]==0,'timing')
        data[i,j-1,arms.index(a)]=n
    require(np.all(data>0),'incomplete timings')
    return data/1000


def viewport(s,out,items,index,images=False,mask=False):
    # Same glTF import and cameras for all six arms. Additional repeat measures A/A drift.
    views=s.p['views']
    size=[256,144] if s.smoke else [1440,810]
    num=3 if s.smoke else (3 if images else 180)
    seq=([DIRECT,'reference',BASE,NEW] if images else balanced(MAIN,6)[index])
    if mask:
        num=len(views['walk'])
        seq=['mask']
    variants={}
    jobs=[]
    for a in seq:
        specs=[dict(name=n,index=pl.TARGETS[n],resolution=1024) if mask else items[n][a] for n in TAGS]
        variants[a]=dict(items=specs,shader=spatial(a),
                         bytes=Path(specs[0]['packed']).stat().st_size if 'packed' in specs[0] else 0)
        jobs.append(dict(arm=a,label=a,prefix=4))
    if not images and not mask:
        jobs.append(dict(arm=BASE,label='repeat',prefix=4))
    else:
        for label in seq:
            (out/label).mkdir(parents=True,exist_ok=True)
    paths={}
    for k in pl.TRACKS:
        frames=views[k]
        ids=[0,len(frames)//2,len(frames)-1] if images else [i%len(frames) for i in range(num)]
        paths[k]=[[frames[i][0],frames[i][1],[0,1,0]] for i in ids]
    initial=seq[0]
    cfg=dict(bank=variants,jobs=jobs,mode=initial,arm=initial,materials=variants[initial]['items'],
        shader=variants[initial]['shader'],gltf=(pl.assets25.ASSETS/'Sponza.gltf').as_posix(),
        timing=not (images or mask),warm=6 if s.smoke else 60,width=size[0],height=size[1],paths=paths,
        fov={k:views[k][0][2] for k in pl.TRACKS})
    rec=gpu28.godot(s,out,HERE/'perf002.gd',cfg)
    require(rec['size']==size and rec['surfaces']==103 and not rec['taa'] and rec['scale']==1
        and not any(rec['camera_lock'].values()) and not rec['fps_limit'] and not rec['vsync'],'viewport setup')
    for arm,params in variants.items():
        b=rec['bindings'][arm]
        require(b['shader']==SHA(params['shader'].encode()),'spatial shader')
        for z in params['items']:
            q=b['materials'][z['name']]
            require(q['index']==z['index'] and q['surfaces']==EXPECTED[z['name']],'surface mismatch')
            if 'packed' in z:
                require(q['packed_sha']==SHA(Path(z['packed']).read_bytes()),'spatial UBO')
    result=dict(order=seq,memory=rec['memory'],gpu=rec['gpu'],size=size,cameras={},samples={},bindings=rec['bindings'])
    for j in jobs:
        label=j['label']
        run=rec['runs'][label]
        require(run['changed']==11,'wrong surface count')
        result['samples'][label]={}
        for k in pl.TRACKS:
            t=run['tracks'][k]
            cam=signature(t['views'])
            require(t['effective_count']==num and result['cameras'].setdefault(k,cam)==cam,'camera drift')
            if mask:
                frames=gpu28.read_frames(out/label,k,size,num)
                result['samples'][label][k]=[]
                for frame in frames:
                    ids=gpu28.decode(frame,len(TAGS))
                    count=np.bincount(ids[ids>=0],minlength=28).reshape(4,7)
                    result['samples'][label][k].append(count.tolist())
            elif images:
                raw=np.fromfile(out/label/(k+'.rgb'),np.uint8).reshape(num,size[1],size[0],3)
                from PIL import Image
                sha=[]
                for i,frame in enumerate(raw):
                    dst=out/label/f'{k}-{i}.png'
                    Image.fromarray(frame).save(dst)
                    sha.append(SHA(dst.read_bytes()))
                result['samples'][label][k]=sha
            else:
                a=np.asarray(t['times'])
                require(a.shape==(num,3) and np.isfinite(a).all() and np.all(a[:,1]>0),'viewport GPU sample')
                result['samples'][label][k]=t['times']
    return result


def paired(new,ref,limit=None):
    """Input is one observation per round. Bootstrap whole paired rounds."""
    a,b=np.asarray(new),np.asarray(ref)
    ratio=a/b
    idx=np.random.default_rng(9718).integers(0,len(a),(4000,len(a)))
    lo,hi=np.percentile(np.median(ratio[idx],axis=1),[2.5,97.5])
    result=dict(ratio_median=float(np.median(ratio)),paired_pct=np.percentile((ratio-1)*100,[25,50,75]).tolist(),
        diff_us=np.percentile(a-b,[25,50,75]).tolist(),ratio_ci=[float(lo),float(hi)])
    if limit is not None:
        result.update(limit=limit,verdict='passes' if hi<=limit else 'exceeds' if lo>limit else 'uncertain')
    return result


def audit(x):
    require(x['controls']==RAW28 and x['environment']['assets']==SHA((PC/'exp025/assets.json').read_bytes().replace(b'\r\n',b'\n'))
        and '5060 ti' in x['environment']['device'].lower() and x['environment']['drivers']
        and x['environment']['views']==signature(pl.recipe(False)['views']),'bench environment')
    require(x['seed']==1701 and x['environment']['signature28']==read(pl.HERE/'data/manifest.json')['run']['signature'],
            'benchmark dependencies')
    rd=x['compute']
    require(set(rd)==set(TAGS) and set(x['transition'])==set(TAGS),'missing test panels')
    result={}
    for far,names,labels in [(False,MAIN,FRAMES),(True,FAR,TRANS)]:
        stage='far' if far else 'main'
        values=[]
        for key in TAGS:
            a=rd[key][stage]
            values.append(timing_table(a,far))
            for arm in names:
                rec=a['arms'][arm]
                z=np.array(rec['errors'])
                require(z.shape==(81 if far else 41,2) and np.isfinite(z).all() and z.min()>=0
                        and z[:,0].max()<=.005 and z[:,1].max()<=.025 and rec['mixed']<1.e-4,'probe stats')
                require(rec['shader_sha']==SHA(kernel(arm,(82 if far else 42)*4096,far).encode()),'kernel')
                require(rec['uniform_bytes']==(336 if arm in FAR else 0 if arm==DIRECT
                        else len(pl.buffer(arm,bytes(pl.FP[arm])))),'weight size')
        result[stage]={}
        for i,pattern in enumerate(labels):
            data=np.stack(values)[:,:,i,:]
            # Same material and round before equal material aggregation.
            avg=data.mean(0)
            row={'us':{a:np.percentile(avg[:,j],[25,50,75]).tolist() for j,a in enumerate(names)}}
            for arm in names[:-1]:
                idx=names.index(arm)
                goal=1.30 if (arm,pattern)==(B,'ramp') else None
                row[arm]=paired(avg[:,-1],avg[:,idx],goal)
                row[arm]['by_material']={k:paired(data[j,:,-1],data[j,:,idx]) for j,k in enumerate(TAGS)}
            result[stage][pattern]=row
    require(len(x['scene'])==6,'missing replay')
    for i,q in enumerate(x['scene']):
        require(q['order']==balanced(MAIN,6)[i] and q['cameras']==x['scene'][0]['cameras'] and
                '5060 ti' in q['gpu'].lower() and q['size']==[1440,810],'unpaired views')
        for tag in MAIN:
            bindings=q['bindings'][tag]
            require(bindings['shader']==SHA(spatial(tag).encode()) and
                {k:v['surfaces'] for k,v in bindings['materials'].items()}==EXPECTED,'scene bindings')
        for arm in MAIN[1:]:
            for name in TAGS:
                actual=q['bindings'][arm]['materials'][name]['packed_sha']
                require(actual==rd[name]['main']['arms'][arm]['packed_sha'],'compute vs viewport weights')
                if arm in FAR:
                    require(actual==rd[name]['far']['arms'][arm]['packed_sha'],'near vs far weights')
        require(len(q['memory'])==14 and all(v['video_bytes']>=0 for v in q['memory']),'memory events')
    for track in pl.TRACKS:
        counts=np.asarray(x['coverage']['samples']['mask'][track])
        require(counts.shape==(len(pl.recipe(False)['views'][track]),4,7) and np.all(counts>=0)
                and np.max(counts.sum((1,2)))<=1440*810 and counts.sum()>0,'pixel mask')
        med={}
        stats={}
        for label in MAIN+['repeat']:
            v=np.array([row['samples'][label][track] for row in x['scene']])
            require(v.shape==(6,180,3) and np.isfinite(v).all() and v[:,:,1].min()>0,'viewport timing')
            y=v[:,:,1]*1000
            med[label]=np.median(y,axis=1)
            stats[label]=dict(gpu_us=np.percentile(y,[50,95,99],axis=1).tolist(),
                             over_8_33ms=int((y>8333).sum()),over_16_67ms=int((y>16667).sum()))
        result[track]=dict(rounds=stats,aa=paired(med['repeat'],med[BASE]),
            vs={tag:paired(med[NEW],med[tag],1.03 if tag in (DIRECT,BASE) else None) for tag in MAIN[:-1]})
    for name,trial in x['transition'].items():
        files={f'{b}-{i:03d}-{k}.png' for b in ('screen','uv') for i in (0,60,120,180,240) for k in 'ABCD'}
        order=np.random.default_rng(9781+pl.TARGETS[name]).permutation(['reference',DIRECT,BASE,NEW]).tolist()
        require(set(trial['images'])==files and trial['blind']==order and trial['summary']==summarize(trial['curves']),
                'plane frames/summary')
        for tag in (DIRECT,BASE,NEW):
            y=np.asarray(trial['curves'][tag])
            require(y.shape==(241,3) and np.isfinite(y).all() and y.min()>=0,'plane curve')
        for tag in FAR:
            z=np.asarray(trial['af'][tag])
            require(z.shape==(241,2) and np.isfinite(z).all() and z[:,0].max()<1e-10,'AF response')
    require(set(x['screens']['samples'])=={DIRECT,'reference',BASE,NEW} and
        all(len(s[track])==3 for s in x['screens']['samples'].values() for track in pl.TRACKS),'screenshot set')
    return result


def check_scenes(folder,x):
    for name,trial in x['transition'].items():
        for f,h in trial['images'].items():
            require(SHA((folder/'plane'/name/f).read_bytes())==h,'plane image changed '+f)
    for label,tracks in x['screens']['samples'].items():
        for track,hashes in tracks.items():
            for i,h in enumerate(hashes):
                f=folder/'screens'/label/f'{track}-{i}.png'
                require(SHA(f.read_bytes())==h,'scene image changed '+str(f))


def verify(quality):
    row=read(DEST/'raw.json')
    man=read(DEST/'manifest.json')
    require(quality['decision']['winner']!=st.BASE and man==dict(raw=signature(row),quality=signature(quality))
        and row['quality']==man['quality'] and row['winner']==quality['decision']['winner']
        and row['summary']==audit(row),'performance archive mismatch')
    print('VERIFIED FBR-002 performance',man['raw'])


def main(arg,quality,work,emit):
    winner=quality['decision']['winner']
    if winner==st.BASE:
        emit('BENCH NOT REQUIRED: no promoted recipe')
        return
    if arg.action=='verify-bench' or (DEST/'manifest.json').exists():
        verify(quality)
        return
    from run_fbr002 import blob
    from transition002 import diagnostic
    import shutil
    exe=gpu.executable(arg.godot)
    require(sys.platform=='win32','bench is Windows-only')
    models=arg.models28.resolve()
    if not (models/'weave').is_dir():
        models=models/'full'/'997060b99a0efb36'/'models'
    require((models/'weave').is_dir(),'supply --models28 <EXP-028 models>. No retraining.')
    pl.assets25.ASSETS=arg.assets.resolve()
    for rel,n,sha in read(PC/'exp025/assets.json'):
        asset=pl.assets25.ASSETS/rel
        require(asset.stat().st_size==n and SHA(asset.read_bytes())==sha,'Sponza asset changed '+rel)
    import verify28
    require(verify28.signature()==read(pl.HERE/'data/manifest.json')['run']['signature'],'different EXP-028 sources')
    env=dict(signature28=verify28.signature(),assets=SHA((PC/'exp025/assets.json').read_bytes().replace(b'\r\n',b'\n')),
             views=signature(pl.recipe(False)['views']),device=pl.torch.cuda.get_device_name(0),
             drivers=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],
                                             text=True,timeout=30).strip().splitlines())
    require(env['device']==quality['spec']['gpu'] and env['drivers']==quality['spec']['drivers'],
            'benchmark device/driver differs from quality session')
    key=signature([signature(quality),env,RAW28])
    root=work/'full'/signature(quality['spec'])[:16]
    path=root/'gpu'
    path.mkdir(exist_ok=True,parents=True)
    require(shutil.disk_usage(path).free>2*1024**3,'need space for captures')
    s=SimpleNamespace(exe=exe,path=path,smoke=False,p=pl.recipe(False))
    materials={}
    x=dict(quality=signature(quality),environment=env,controls=RAW28,winner=winner,compute={},scene=[],transition={},
           counters='not collected; no inference of bandwidth from bytes',seed=1701)
    for name in TAGS:
        items=load_controls(models,name)
        for arm,label in zip(FAR,(st.BASE,winner)):
            buf=blob(root,name+'-1701',label,quality['exports'])
            items[arm]=feature_spec(path/'models'/name/arm,name,buf)
        materials[name]=items
    for name in TAGS:
        x['compute'][name]={}
        for far in (False,True):
            stage='far' if far else 'main'
            folder=path/'compute'/name/stage
            emit('RD '+name+' '+stage)
            x['compute'][name][stage]=old.cached(folder/'ok.json',signature([key,name,stage]),
                lambda:compute(s,folder,materials[name],far))
    for i in range(6):
        emit(f'viewport {i+1}/6')
        folder=path/f'round{i}'
        x['scene'].append(old.cached(folder/'ok.json',signature([key,i]),lambda:viewport(s,folder,materials,i)))
    folder=path/'coverage'
    emit('1440x810 coverage by slot and source LOD')
    x['coverage']=old.cached(folder/'ok.json',signature([key,'coverage']),lambda:viewport(s,folder,materials,0,mask=True))
    folder=path/'screens'
    emit('aligned image captures')
    x['screens']=old.cached(folder/'ok.json',signature([key,'screens']),lambda:viewport(s,folder,materials,0,True))
    for name in TAGS:
        folder=path/'plane'/name
        x['transition'][name]=old.cached(folder/'ok.json',signature([key,'plane',name]),
            lambda:diagnostic(folder,materials[name],m.source(name,arg.assets,L),name,emit))
    x['summary']=audit(x)
    check_scenes(path,x)
    for name,val in [('raw.json',x),('manifest.json',dict(raw=signature(x),quality=signature(quality)))]:
        f=DEST/name
        if f.exists():
            require(read(f)==val,'different performance data detected')
        else:
            put(f,val)
    verify(quality)
    emit('local previews and blind crops '+str(path))
