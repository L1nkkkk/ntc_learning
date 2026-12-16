"""EXP-018 BC7 experiments. Only verified per-architecture records are resumable."""
from importlib.metadata import version
import platform
import time
from uuid import uuid4

import torch

from bc7_018 import Codes, PROFILES, encode
from gpu018 import Device, preflight
from inputs018 import References, check, old, prepare, ref, restore, validate_fast
from measure018 import measure
from ntc_lab.exp011b_inputs import progress, report_waits
from optimize018 import pick, train
from plan018 import ARCH, PICKS, REFITS, STAGES, TABLES, protocol, sizes
from records018 import DEST, WORK, code_hashes, publish, validate, verify


def collect(gpu, mat, arch, opts, inputs, archive, cache, folder, checking):
    info,uv,truth,fit,selection = inputs
    dims = sizes(arch,mat.width)
    model,pre,head,expected = restore(archive,cache,mat,arch)
    pre,head = pre.to(uv.device),head.to(uv.device)
    fp = ref.grids(model,arch)
    src = {k:torch.as_tensor(fp[k[0]][k[1]],device=uv.device) for k in dims}
    u8 = ref.pyramids(model)
    tables = {k:[] for k in TABLES}
    label = f'{mat.name}/{arch}'

    def timestamp():
        if uv.is_cuda:
            torch.cuda.synchronize()
        return time.monotonic()

    def log(operation, start, **stats):
        tables['optimization'].append(dict(material=mat.name,arch=arch,operation=operation,
            seconds=timestamp()-start,**stats))

    choices = {}
    for profile in PROFILES:
        start = timestamp()
        choices[profile] = {k:encode(u8[k[0]][k[1]],profile) for k in dims}
        log(profile,start,steps=0,lr=0,domain='encode')
        if checking:
            break
    fast = choices['fast']
    validate_fast(archive,mat,arch,fast,dims,expected)

    def record(stage, h, payload, winners=None):
        progress(f'{label} {STAGES.index(stage)+1}/{len(STAGES)} {stage} | 41 LODs')
        measure(gpu,mat,arch,stage,h,payload,dims,fast,src,uv,truth,opts,tables,winners,archive)
        if not checking and stage not in ('float','u8'):
            # Local replay material. Level lengths and SHA-256 are in levels.csv.
            (folder/(stage+'.bc7')).write_bytes(b''.join(payload[k] for k in dims))
            (folder/(stage+'.fp16')).write_bytes(h.packed().numpy().tobytes())

    if checking:
        for k in dims:
            check(Codes(fast[k],uv.device).pack()==fast[k], f'{label} QAT roundtrip mismatch')
        record('refit',head,fast)
        progress(f'{label} EXP-016 joint BC7 and decoder verified')
        return
    folder.mkdir(exist_ok=True,parents=True)
    record('float',pre,{k:fp[k[0]][k[1]].tobytes() for k in dims})
    record('u8',pre,{k:u8[k[0]][k[1]].tobytes() for k in dims})
    record('direct',pre,fast)
    record('rotate',pre,choices['rotate'])
    record('refit',head,fast)
    record('rotate_locked',head,choices['rotate'])
    for stage in ('qat_mid','qat_all'):
        start = timestamp()
        payload,_,stats = train(stage,arch,mat,head,fast,dims,fit,opts)
        log(stage,start,**stats)
        record(stage,head,payload)
        if stage=='qat_all':
            choices[stage] = payload
    refits = {'refit':fast, 'rotate_locked':choices['rotate']}
    for stage in PICKS:
        progress(f'{label} {stage} | scoring BC7 blocks')
        start = timestamp()
        payload,winners,stats = pick(stage,arch,mat,head,choices,dims,selection,src)
        log(stage,start,**stats)
        record(stage,head,payload,winners)
        refits[stage] = payload
    for stage,source in REFITS.items():
        start = timestamp()
        payload,tuned,stats = train(stage,arch,mat,head,refits[source],dims,fit,opts)
        log(stage,start,**stats)
        record(stage,tuned,payload)
    validate(mat.name,arch,info,tables,opts,archive)
    return tables


def run(args):
    checking = getattr(args,'action','')=='check'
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
            check(ref.git('branch','--show-current')=='pc','Use the pc branch')
            archive = References()
            cache = archive.locate(args.cache016)
            progress(f'Reusing {cache}')
            check(torch.cuda.is_available(),'CUDA required for EXP-016 UVs')
            torch.cuda.init()
        gpu = Device(smoke)
        try:
            adapter = None if smoke else torch.cuda.get_device_name()
            progress(f'GL {gpu.info["GL_RENDERER"]} / CUDA {adapter}')
            if not smoke:
                check('nvidia' in gpu.info['GL_VENDOR'].lower(),'Select NVIDIA OpenGL')
            gl = {k:gpu.info[k] for k in ('GL_RENDERER','GL_VENDOR','GL_VERSION','software')}
            gl['preflight'] = preflight(gpu,opts)
            meta = dict(experiment='EXP-018',smoke=smoke,revision='smoke' if smoke else ref.git('rev-parse','HEAD'),
                        source_sha256=code_hashes(),session016=None if smoke else archive.session,
                        protocol=opts,gl=gl,cuda_gpu=adapter,platform=platform.system(),python=platform.python_version(),
                        versions={k:version(k) for k in ('torch','numpy','moderngl','PyOpenGL',
                                                       'ispc-texcomp','texture2ddecoder')})
            key = old.key_id(meta)
            work = WORK/('smoke' if smoke else 'full')/key[:16]
            names = ('synthetic_mat',) if smoke else ref.MATERIALS
            run_info = dict(**meta,materials={},started_utc=started,invocation=uuid4().hex)
            tables = {k:[] for k in TABLES}
            progress(f'Local cache {work}')
            for i,name in enumerate(names,1):
                progress(f'Material {i}/{len(names)} {name}')
                mat = ref._material(args,name)
                inputs = prepare(mat,opts,archive)
                info = inputs[0]
                run_info['materials'][name] = dict(info,invocations={})
                for arch in ARCH:
                    folder = work/name/arch
                    path = folder/'verified.json'
                    if checking:
                        collect(gpu,mat,arch,opts,inputs,archive,cache,folder,True)
                        continue
                    if path.exists() and not smoke:
                        saved = ref.json_read(path)
                        check(saved['key']==key and saved['info']==info,'Incompatible resume state')
                        rows = saved['rows']
                        check(old.key_id([info,rows])==saved['digest'],'Resume file changed')
                        validate(name,arch,info,rows,opts,archive)
                        invocation = saved['invocation']
                        progress(f'{name}/{arch} restored complete measurements')
                    else:
                        rows = collect(gpu,mat,arch,opts,inputs,archive,cache,folder,False)
                        invocation = run_info['invocation']
                        if not smoke:
                            ref._save(path,dict(key=key,info=info,rows=rows,invocation=invocation,
                                                digest=old.key_id([info,rows])))
                        progress(f'{name}/{arch} validated')
                    run_info['materials'][name]['invocations'][arch] = invocation
                    for k in TABLES:
                        tables[k].extend(rows[k])
            if checking:
                progress('CHECK PASSED')
                return 0
            run_info.update(finished_utc=ref.now(),invocation_seconds=round(time.monotonic()-start,3))
            publish(work,run_info,tables)
        finally:
            gpu.close()
    return 0
