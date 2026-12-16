"""EXP-019A collection. The only reads from EXP-016 are checksummed inputs."""
from contextlib import ExitStack
from copy import deepcopy
from importlib.metadata import version
import math
import platform
import time
from uuid import uuid4

import torch

from collect016 import endpoints
from gpu019a import Device, time_job
from inputs019a import Archive, DEST, WORK, check, old, prepare, ref
from ntc_lab.exp011b_inputs import progress, report_waits
from plan019a import FIXED, JOBS, REPACK, SOURCES, TABLES, protocol, source
from records019a import code_hashes, publish, verify, verify_material


def score(a,b):
    mse = (a-b).square().mean().item()
    return mse,-10*math.log10(max(1e-12,mse))


@torch.no_grad()
def evaluate(gpu, mat, cases, uv, truth, meta, tables, opts, archive):
    rank = None
    inputs = {label:endpoints(cases[label].model,arch,uv) for label,(arch,_) in SOURCES.items()}
    probes = ref.probes(uv)
    for label,v in cases.items():
        parent = source(label)
        block = v.block()
        tables['models'].append(dict(material=mat.name,variant=label,source=parent,
                                    **meta['sources'][parent],ubo_hash=old.digest(block),ubo_bytes=len(block)))
        levels = [0.] if label in FIXED else ref.LODS
        head = deepcopy(v.head).to(uv.device)
        y = [head(z,i) for i,z in enumerate(inputs[parent])]
        raw = torch.stack([torch.lerp(y[i//8],y[min(i//8+1,5)],(i%8)/8) for i in range(len(levels))])
        pred = torch.stack([ref.apply_decoder_postprocess(a,mat) for a in raw])
        arr = gpu.check(v,v.textures,probes[:len(levels)*len(uv)])
        gl = torch.from_numpy(arr).to(uv.device).reshape_as(pred)
        if label=='rank2':
            rank = raw,pred,gl
        base = (raw,pred,gl) if label in SOURCES else rank
        for j,lod in enumerate(levels):
            err = (gl[j]-pred[j]).abs()
            mae,p99 = err.mean().item(),err.quantile(.99).item()
            ref.check_error(mae,p99)
            peaks = [(x[j]-b[j]).abs().max().item() for x,b in zip((raw,pred,gl),base)]
            if label != REPACK:
                check(max(peaks)<=opts['max_fold_error'],f'{mat.name}/{label}/{lod}: fold errors {peaks}')
            mse,psnr = score(pred[j],truth[j])
            gm,gp = score(gl[j],truth[j])
            if archive and label in SOURCES:
                before = archive.scores[mat.name,*SOURCES[label],lod]
                check(abs(psnr-before)<=opts['max_reference_db'],f'EXP-016 PSNR mismatch {label}/{lod}')
            tables['quality'].append(dict(material=mat.name,variant=label,lod=lod,mse=mse,psnr=psnr,
                gl_mse=gm,gl_psnr=gp,mae=mae,p99=p99,raw_max=peaks[0],pred_max=peaks[1],gl_max=peaks[2]))


def collect(gpu,mat,opts,archive,cache,invocation):
    tables = {key:[] for key in TABLES}
    with ExitStack() as stack:
        cases,uv,truth,meta = prepare(gpu,stack,mat,opts,archive,cache)
        meta['invocation'] = invocation
        progress(f'{mat.name}: checking 41 LODs and folded outputs')
        evaluate(gpu,mat,cases,uv,truth,meta,tables,opts,archive)
        for suite,scene,names in JOBS:
            rows = gpu.dispatch_check(cases,names,scene,opts['max_dispatch_error'])
            tables['dispatch'].extend(dict(material=mat.name,suite=suite,**r) for r in rows)
        if uv.is_cuda:
            torch.cuda.synchronize()
        for i,(suite,scene,names) in enumerate(JOBS,1):
            progress(f'{mat.name}: GPU timings {i}/{len(JOBS)} {suite}/{scene}')
            tables['timings'].extend(time_job(gpu,opts,mat.name,cases,suite,scene,names))
    verify_material(mat.name,meta,tables,opts,archive)
    return meta,tables


def run(args):
    smoke = args.smoke or getattr(args,'action','')=='smoke'
    args.smoke = smoke
    if not smoke and DEST.exists() and any(DEST.iterdir()):
        progress(f'Existing data VERIFIED {verify(DEST)}, no overwrite')
        return 0
    start,started = time.monotonic(),ref.now()
    torch.set_num_threads(1)
    args.pbr_root = (args.pbr_root or ref.EXP009Config.load().pbr_root).resolve()
    opts = protocol(smoke)
    archive,cache = None,None
    with report_waits():
        if not smoke:
            check(ref.git('branch','--show-current')=='pc','Switch to pc first')
            progress('Checking EXP-016 formal archive and joint checkpoint paths')
            archive = Archive()
            cache = archive.locate(args.cache016)
            progress(f'Reusing {cache}')
            check(torch.cuda.is_available(),'CUDA required to replay the archived test UVs')
            torch.cuda.init()
        gpu = Device(smoke)
        try:
            adapter = None if smoke else torch.cuda.get_device_name()
            progress(f'GL {gpu.info["GL_RENDERER"]} / CUDA {adapter}')
            if not smoke:
                check('nvidia' in gpu.info['GL_VENDOR'].lower(),'Select NVIDIA OpenGL for this comparison')
            gl = {k:gpu.info[k] for k in ('GL_RENDERER','GL_VENDOR','GL_VERSION','software','timestamp_bits')}
            gl['preflight'] = gpu.preflight(opts)
            meta = dict(experiment='EXP-019A',smoke=smoke,revision='smoke' if smoke else ref.git('rev-parse','HEAD'),
                        source_sha256=code_hashes(),session016=None if smoke else archive.session,
                        protocol=opts,gl=gl,cuda_gpu=adapter,platform=platform.system(),python=platform.python_version(),
                        versions={k:version(k) for k in ('torch','numpy','moderngl','PyOpenGL',
                                                       'ispc-texcomp','texture2ddecoder')})
            key = old.key_id(meta)
            work = WORK/('smoke' if smoke else 'full')/key[:16]
            names = ('synthetic_mat',) if smoke else ref.MATERIALS
            materials = [ref._material(args,n) for n in names]
            if getattr(args,'action','')=='check':
                for mat in materials:
                    with ExitStack() as stack:
                        prepare(gpu,stack,mat,opts,archive,cache)
                progress('CHECK PASSED')
                return 0
            invocation = uuid4().hex
            run_info = dict(**meta,materials={},started_utc=started,invocation=invocation)
            tables = {k:[] for k in TABLES}
            work.mkdir(parents=True,exist_ok=True)
            progress(f'Local cache {work}')
            for i,mat in enumerate(materials,1):
                path = work/(mat.name+'.json')
                progress(f'Material {i}/{len(materials)} {mat.name}')
                if path.exists() and not smoke:
                    saved = ref.json_read(path)
                    check(saved['key']==key,'Incompatible resume state')
                    info,rows = saved['info'],saved['rows']
                    check(old.key_id([info,rows])==saved['digest'],'Resume file changed')
                    verify_material(mat.name,info,rows,opts,archive)
                    progress(f'{mat.name}: restored complete measurements')
                else:
                    info,rows = collect(gpu,mat,opts,archive,cache,invocation)
                    if not smoke:
                        ref._save(path,dict(key=key,info=info,rows=rows,digest=old.key_id([info,rows])))
                    progress(f'{mat.name}: validated complete material')
                run_info['materials'][mat.name] = info
                for k in TABLES:
                    tables[k].extend(rows[k])
            run_info.update(finished_utc=ref.now(),invocation_seconds=round(time.monotonic()-start,3))
            publish(work,run_info,tables)
        finally:
            gpu.close()
    return 0
