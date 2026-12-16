"""One sequential queue. Immutable archive controls, equal training budgets, matched draws."""
from contextlib import ExitStack, closing
from importlib.metadata import version
from pathlib import Path
import platform
import time
from uuid import uuid4

import numpy as np
import torch

import resize017
import motion020
import render020
from gpu018 import Device, check_gpu, preflight
from inputs018 import check, old, prepare, ref
from inputs020 import Source, inherited, partition, unpack_head
from models016 import Head
from ntc_lab.exp011b_inputs import progress, report_waits
from optimize018 import endpoints, unpack
from plan018 import ARCH, SHADER, sizes
from plan019a import Case
from plan020 import DEST, SCENES, TABLES, WORK, config, counts, photo_frames
from records020 import NAME, publish, sources, verify


def save_bytes(path,data):
    temp = path.with_suffix('.tmp')
    temp.write_bytes(data)
    temp.replace(path)


def load_or_fit(src,cache,mat,arm,o,fit,selection,folder,key,invocation):
    arch,side = o['arms'][arm]
    path = folder/'packed.json'
    raw = folder/'fit_pick.bc7'
    weights = folder/'fit_pick.fp16'
    dims = sizes(arch,side)
    imported = arm.endswith('_018')
    if path.is_file():
        done = ref.json_read(path)
        check(done['key']==key and done['arm']==arm and done['material']==mat.name,'Wrong model cache')
        data,fp = raw.read_bytes(),weights.read_bytes()
        check(done['digest']==old.digest(data+fp) and done['stats_hash']==old.key_id(done['stats']),
              'Damaged cached model')
        if imported and src:
            exact,prior = src.read(cache,mat.name,arch)
            check(data==b''.join(exact.values()) and fp==prior,'Imported model changed')
        progress(f'{mat.name}/{arm} verified BC7 cache')
        return partition(data,dims),unpack_head(fp,arch,mat.num_channels,fit[0].device),done['stats']
    stats = dict(origin='fit_pick' if imported else 'fresh',steps=0 if imported else o['training']['steps'],
                 invocation=invocation)
    if imported:
        payload,h = inherited(src,cache,mat,arch)
    else:
        payload,h,extra = resize017.fit(mat,arm,o,fit,selection,folder,key)
        stats.update(extra)
    data,fp = b''.join(payload[k] for k in dims),h.packed().numpy().tobytes()
    save_bytes(raw,data)
    save_bytes(weights,fp)
    ref._save(path,dict(key=key,arm=arm,material=mat.name,digest=old.digest(data+fp),
                        stats=stats,stats_hash=old.key_id(stats)))
    return payload,h,stats


@torch.no_grad()
def static(gpu,mat,arm,payload,h,stats,o,uv,truth,src):
    arch,side = o['arms'][arm]
    dims = sizes(arch,side)
    tag = dict(material=mat.name,arm=arm)
    gl,peak = check_gpu(gpu,arch,h,payload,dims,uv,o['codec'])
    raw = endpoints(arch,unpack(payload,dims,uv.device),h,uv)
    predicted = torch.stack([ref.apply_decoder_postprocess(
        torch.lerp(raw[j//8],raw[min(5,j//8+1)],(j%8)/8),mat) for j in range(41)])
    rows = []
    for j,lod in enumerate(ref.LODS):
        p,t = predicted[j],truth[j]
        metrics = ref.metrics_from_preds(p,t,mat,ref.get_property_slices(mat))
        delta = (p-gl[j]).abs()
        mae,p99 = delta.mean().item(),delta.quantile(.99).item()
        ref.check_error(mae,p99)
        err = (gl[j]-t).square().mean().item()
        step = t-truth[j-1]
        row = dict(**tag,lod=lod,mse=metrics.pop('mse_channel'),psnr=metrics.pop('psnr_channel'),
            gl_mse=err,gl_psnr=motion020.db(err),gl_mae=mae,gl_p99=p99,
            step_error_mse=(p-predicted[j-1]-step).square().mean().item() if j else None,
            step_gt_mse=step.square().mean().item() if j else None,**metrics)
        if src and arm.endswith('_018'):
            check(abs(row['psnr']-src.psnr[mat.name,arch,lod])<=.01,'EXP-018 replay mismatch')
        rows.append(row)
    levels = [dict(**tag,**ref.level_record(str(i),j,n,'bc7',payload[i,j])) for (i,j),n in dims.items()]
    size = sum(r['size'] for r in levels)
    fp = h.packed()
    model = dict(**tag,arch=arch,side=side,feature_bytes=size,params_bytes=2*fp.numel(),
                 ubo_bytes=16*((fp.numel()+3)//4),bpp=8*(size+2*fp.numel())/mat.width**2,
                 payload_hash=old.grid_id(levels),decoder_hash=ref.tensor_hash(fp),
                 max_dispatch_error=peak,**stats)
    return dict(models=[model],levels=levels,quality=rows)


def compile_scene(gpu,o):
    # Precompile both real channel layouts even though smoke has nine channels.
    for c in (9,10):
        for arch,kind in ARCH.items():
            case = Case(SHADER[arch],Head(kind,c),None,[])
            render020.program(gpu,case,c,o['ss'])
        render020.program(gpu,None,c,o['ss'])
    return 6


def references(gpu,mat,o,buf,rows):
    refs = {}
    with ExitStack() as stack:
        reader = render020.reference(gpu,mat,o,stack)
        for scene in SCENES:
            sequence = motion020.target_clip(reader,buf,scene,o)
            check(np.std(sequence)>1e-5,'Constant ground truth')
            refs[scene] = sequence
            for i in photo_frames(o,'reference',scene):
                rows['samples'].append(motion020.capture(mat.name,'reference',scene,i,sequence[i]))
    check(np.allclose(refs['ground'],refs['ground_af4'],atol=2e-6),'Ground reference differs by filter')
    return refs


def cache_part(path,identity,run,smoke):
    if not smoke and path.is_file():
        x = ref.json_read(path)
        check(x['id']==identity and old.key_id(x['rows'])==x['sha256'],f'Invalid cache {path}')
        progress(f'Validated resume {path.parent.name}/{path.stem}')
        return x['rows']
    rows = run()
    if not smoke:
        ref._save(path,dict(id=identity,rows=rows,sha256=old.key_id(rows)))
    return rows


def capture(gpu,mat,arm,model,refs,o,metric,buf,folder):
    payload,h = model
    rows = {k:[] for k in ('frames','perception','samples','memory')}
    gpu.ctx.finish()
    free = render020.available_kib(gpu)
    with ExitStack() as stack:
        case = render020.upload(gpu,h,payload,*o['arms'][arm],stack)
        draw = render020.decoded(gpu,case,o,stack)
        mae,p99 = render020.pbr_error(draw,buf,mat,o['frame_size'])
        gpu.ctx.finish()
        after = render020.available_kib(gpu)
        for scene in SCENES:
            progress(f'{mat.name}/{arm} PBR {scene}, original + TAA')
            series,scores,samples,clips = motion020.measure(mat.name,arm,scene,draw,buf,refs[scene],o,metric)
            rows['frames'].extend(series)
            rows['perception'].extend(scores)
            rows['samples'].extend(samples)
            if not o['smoke']:
                temp = folder/(scene+'.part.npz')
                np.savez(temp,**clips)
                temp.replace(folder/(scene+'.npz'))
    gpu.ctx.finish()
    rows['memory'].append(dict(material=mat.name,arm=arm,gl_bc7_bytes=sum(map(len,payload.values())),
        before_kib=free,after_kib=after,released_kib=render020.available_kib(gpu),
        pbr_mae=mae,pbr_p99=p99))
    return rows


def extend(rows,chunk):
    for k,v in chunk.items():
        rows[k].extend(v)


def invoke(gpu,args,src,cache,o,begin):
    smoke = o['smoke']
    check_only = getattr(args,'action','')=='check'
    cuda = None if smoke else torch.cuda.get_device_name()
    gl = {k:gpu.info[k] for k in ('GL_RENDERER','GL_VENDOR','GL_VERSION','software','timestamp_bits')}
    progress(f'OpenGL {gl["GL_RENDERER"]}, CUDA {cuda}')
    if not smoke:
        check('nvidia' in gl['GL_VENDOR'].lower() and 'nvidia' in cuda.lower(),'Expected NVIDIA GL and CUDA')
    gl['preflight'] = preflight(gpu,o['codec'])
    gl['pbr_programs'] = compile_scene(gpu,o)
    versions = {k:version(k) for k in ('torch','numpy','ispc-texcomp','moderngl','texture2ddecoder','PyOpenGL')}
    if not smoke:
        versions.update({k:version(k) for k in ('cvvdp','torchvision')})
    metric = None if smoke else motion020.vdp_setup('cuda')
    meta = dict(experiment=NAME,smoke=smoke,revision='smoke' if smoke else ref.git('rev-parse','HEAD'),
                gl=gl,cuda_gpu=cuda,platform=platform.system(),versions=versions,
                protocol=o,source_sha256=sources())
    key = old.key_id(meta)
    work = WORK/('smoke' if smoke else 'full')/(uuid4().hex[:16] if smoke else key[:16])
    progress(f'Work directory {work}, expected {counts(o)}')
    meta.update(session=work.name,started_utc=ref.now(),invocation=uuid4().hex,materials={})
    rows = {k:[] for k in TABLES}
    models = {}
    with ExitStack() as buffers:
        w,h = o['frame_size']
        buf = render020.release(buffers,gpu.ctx.buffer(reserve=w*h*16))
        for name in o['names']:
            mat = ref._material(args,name)
            info,uv,truth,fit,selection = prepare(mat,o['codec'],src)
            if src:
                src.check_inputs(name,info)
            meta['materials'][name] = info
            if check_only:
                for arch in ARCH:
                    arm = arch+'_018'
                    payload,head = inherited(src,cache,mat,arch)
                    static(gpu,mat,arm,payload,head,{},o,uv,truth,src)
                    with ExitStack() as tmp:
                        c = render020.upload(gpu,head,payload,arch,256,tmp)
                        d = render020.decoded(gpu,c,o,tmp)
                        render020.read(d,buf,'ground_af4',.5,o['frame_size'])
                        render020.pbr_error(d,buf,mat,o['frame_size'])
                    progress(f'{name}/{arm} matched 41 EXP-018 PSNRs')
                continue
            refs = references(gpu,mat,o,buf,rows)
            for arm in o['arms']:
                path = work/name/arm
                path.mkdir(exist_ok=True,parents=True)
                progress(f'Model {len(models)+1}/{counts(o)["models"]}: {name}/{arm}')
                payload,head,stats = load_or_fit(src,cache,mat,arm,o,fit,selection,path,key,meta['invocation'])
                models[name,arm] = (payload,head)
                identity = old.key_id([key,name,arm,old.digest(b''.join(payload.values())),
                                       ref.tensor_hash(head.packed()),stats])
                def record():
                    data = static(gpu,mat,arm,payload,head,stats,o,uv,truth,src)
                    data.update(capture(gpu,mat,arm,(payload,head),refs,o,metric,buf,path))
                    return data
                extend(rows,cache_part(path/'measurements.json',identity,record,smoke))
    if check_only:
        progress('CHECK PASSED: CUDA, native GL, ColorVideoVDP, 6 archived models, 246 points')
        return 0
    # Timings always run in one session, after training and perceptual scoring.
    progress('All models ready, collecting paired GPU timings')
    for batch in render020.timing(gpu,o,models):
        rows['timings'].extend(batch)
    meta.update(finished_utc=ref.now(),invocation_seconds=time.monotonic()-begin)
    publish(work,meta,rows)
    return 0


def run(args):
    begin = time.monotonic()
    args.smoke = args.smoke or getattr(args,'action','')=='smoke'
    torch.set_num_threads(1)
    o = config(args.smoke)
    src = cache = None
    if not args.smoke:
        if DEST.exists() and any(DEST.iterdir()):
            progress(f'Already VERIFIED {verify()}')
            return 0
        check(ref.git('branch','--show-current')=='pc','Use pc branch')
        check(torch.cuda.is_available(),'CUDA is required for formal data')
        src = Source()
        cache = src.locate(args.cache018)
        progress(f'Verified six fit_pick pairs at {cache}')
    args.pbr_root = (args.pbr_root or ref.EXP009Config.load().pbr_root).resolve()
    with report_waits(),closing(Device(args.smoke)) as gpu:
        return invoke(gpu,args,src,cache,o,begin)
