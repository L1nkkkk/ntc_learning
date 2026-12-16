"""EXP-019B. Replay EXP-016 weights and measure native OpenGL decodes."""
from contextlib import ExitStack
from importlib.metadata import version
import platform
import time
from uuid import uuid4

import torch

from collect019a import evaluate
from gpu019a import time_job
from gpu019b import Device, offgrid
from inputs019a import check, old, prepare, ref
from ntc_lab.exp011b_inputs import progress, report_waits
from plan019a import SCENES
from plan019b import LABELS, TABLES, cases, jobs, protocol
from records019b import DEST, WORK, References, code_hashes, publish, verify, verify_material


def restore(gpu, stack, mat, opts, archive, cache):
    pool,uv,truth,meta = prepare(gpu,stack,mat,opts,archive,cache)
    active = cases(pool)
    if opts['side'] != 32:
        for label,v in active.items():
            archive.check_ubo(mat.name,label,old.digest(v.block()))
    return active,uv,truth,meta


def collect(gpu,mat,opts,archive,cache,invocation):
    tables = {key:[] for key in TABLES}
    with ExitStack() as stack:
        active,uv,truth,meta = restore(gpu,stack,mat,opts,archive,cache)
        meta['invocation'] = invocation
        progress(f'{mat.name}: checking 41 LODs and {len(opts["offgrid_lods"])} off-grid points')
        evaluate(gpu,mat,active,uv,truth,meta,tables,opts,archive)
        tables['bounds'].extend(offgrid(gpu,mat.name,active,uv,opts))
        for scene in SCENES:
            rows = gpu.dispatch_check(active,LABELS,scene,opts['max_dispatch_error'])
            tables['dispatch'].extend(dict(material=mat.name,**r) for r in rows)
        if uv.is_cuda:
            torch.cuda.synchronize()
        for i,(suite,pos,scene) in enumerate(jobs(mat.name,opts),1):
            total = len(SCENES)*opts['blocks']
            progress(f'{mat.name}: GPU timings {i}/{total} {suite}/{scene}')
            rows = time_job(gpu,opts,mat.name,active,suite,scene,LABELS)
            tables['timings'].extend(dict(scene_position=pos,**r) for r in rows)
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
            progress('Checking EXP-016 joint checkpoint paths and EXP-019A archive')
            archive = References()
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
            meta = dict(experiment='EXP-019B',smoke=smoke,revision='smoke' if smoke else ref.git('rev-parse','HEAD'),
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
                        restore(gpu,stack,mat,opts,archive,cache)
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
