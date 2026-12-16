"""Verification without a graphics context. Validate exact contrasts, not only row counts."""
import base64
import csv
from hashlib import sha256
import math
import re
import zlib

from inputs018 import check, old, ref
from inputs020 import Source
from models016 import expected_params
from motion020 import db
from plan018 import ARCH, sizes
from plan020 import HERE, DEST, PAIRS, SCENES, SPECS, TABLES, TIMER, FILES, config, counts, photo_frames
from records016 import number
from records018 import code_hashes

NAME = 'EXP-020A+017AB'


def sources():
    paths = [*(HERE/(f+'.py') for f in ('run_exp020a','batch020','plan020','records020','inputs020')),
             HERE.parent/'exp017/resize017.py',HERE.parent/'exp020/render020.py',
             HERE.parent/'exp020/motion020.py',HERE.parent/'exp020/scene020.glsl',
             HERE.parent/'exp018/data/manifest.json',HERE.parent/'exp016/data/run.json']
    return {**code_hashes(),**{p.relative_to(ref.ROOT).as_posix():ref.checksum(p) for p in paths}}


def checksum(value):
    check(re.fullmatch('[0-9a-f]{64}',value) is not None,'Invalid SHA-256')


def integer(row,key):
    value = int(row[key])
    check(str(value)==str(row[key]),f'Non-integer {key}')
    return value


def indexed(rows,key,keys,label):
    d = {key(r):r for r in rows}
    check(len(d)==len(rows) and d.keys()==set(keys),f'Missing, duplicate or unexpected {label}')
    return d


def near(a,b):
    check(math.isclose(a,b,abs_tol=1e-7,rel_tol=1e-8),f'{a} != {b}')


def validate(o,run,tables,src):
    check({k:len(v) for k,v in tables.items()}==counts(o),'Unexpected row counts')
    names = o['names']
    nm = lambda r:(r['material'],r['arm'])
    arms = [(m,a) for m in names for a in SPECS]
    models = indexed(tables['models'],nm,arms,'models')
    dims = {(m,a):sizes(*o['arms'][a]) for m,a in arms}
    levels = indexed(tables['levels'],lambda r:(*nm(r),integer(r,'chain'),integer(r,'level')),
        ((*k,*j) for k in arms for j in dims[k]),'BC7 levels')
    mem = indexed(tables['memory'],nm,arms,'memory')
    check(set(run['materials'])==set(names),'Wrong inputs')
    for name,info in run['materials'].items():
        if src:
            src.check_inputs(name,info)
        check(info['channels'] in (9,10),'Invalid channels')
    for k,row in models.items():
        name,arm = k
        arch,side = o['arms'][arm]
        imported = arm.endswith('_018')
        c = run['materials'][name]['channels']
        params = 2*expected_params(ARCH[arch],c)
        check(row['arch']==arch and integer(row,'side')==side and
              integer(row,'params_bytes')==params and integer(row,'ubo_bytes')==16*((params+7)//8)
              and integer(row,'ubo_bytes')<2048,'Model header mismatch')
        check(row['origin']==('fit_pick' if imported else 'fresh') and
              integer(row,'steps')==(0 if imported else o['training']['steps']),'Training changed')
        check(re.fullmatch('[a-f0-9]{32}',row['invocation']),'Missing invocation')
        if not imported:
            for field in ('train_s','codec_s','final_loss','refit_before','refit_after','select_before','select_after'):
                number(row,field)
            check(float(row['select_after'])<=float(row['select_before'])+1e-8,'Selection regression')
        number(row,'max_dispatch_error',0,o['codec']['max_dispatch_error'])
        checksum(row['decoder_hash'])
        if imported and src:
            check(row['decoder_hash']==src.models[name,arch]['decoder_hash'],'Changed FP16 input')
        total,blocks = 0,[]
        for j,n in dims[k].items():
            level = levels[*k,*j]
            size = 16*((n+3)//4)**2
            check(integer(level,'side')==n and integer(level,'size')==size,'Wrong BC7 size')
            checksum(level['sha256'])
            if imported and src:
                check(level['sha256']==src.levels[name,arch,*j],'Changed BC7 input')
            blocks.append(level)
            total+=size
        check(total==integer(row,'feature_bytes')==integer(mem[k],'gl_bc7_bytes')
              and old.grid_id(blocks)==row['payload_hash'],'Invalid payload')
        near(float(row['bpp']),8*(total+params)/o['codec']['side']**2)
        number(mem[k],'pbr_mae',0,.002)
        number(mem[k],'pbr_p99',0,.01)
        for field in ('before_kib','after_kib','released_kib'):
            if mem[k][field] not in ('',None):
                number(mem[k],field)
    quality = indexed(tables['quality'],lambda r:(*nm(r),float(r['lod'])),
                      ((*k,j/8) for k in arms for j in range(41)),'quality')
    for (m,a,lod),r in quality.items():
        for prefix in ('','gl_'):
            near(number(r,prefix+'psnr'),db(number(r,prefix+'mse',0,1)))
        ref.check_error(number(r,'gl_mae'),number(r,'gl_p99'))
        for field in ('normal_ang_mean','normal_ang_p95','albedo_psnr','roughness_psnr'):
            number(r,field)
        for field in ('step_error_mse','step_gt_mse'):
            if lod>0:
                number(r,field)
            else:
                check(r[field] in (None,''),'Spurious first step')
        if src and a.endswith('_018'):
            check(abs(float(r['psnr'])-src.psnr[m,SPECS[a][0],lod])<=.01,'EXP-018 PSNR drift')
    videos = [(*k,s,aa) for k in arms for s in SCENES for aa in ('off','taa')]
    seq = lambda r:(*nm(r),r['scene'],r['aa'])
    scores = indexed(tables['perception'],seq,videos,'video scores')
    frames = indexed(tables['frames'],lambda r:(*seq(r),integer(r,'frame')),
                     ((*k,j) for k in videos for j in range(o['frames'])),'motion frames')
    pixels = math.prod(o['frame_size'])
    for k,r in scores.items():
        check(integer(r,'frames')==o['frames'] and integer(r,'fps')==o['fps'],'Bad timebase')
        if src:
            check(r['metric']=='cvvdp-0.5.7','Missing perceptual score')
            number(r,'jod',-100,11)
        else:
            check(r['metric']=='synthetic_skip' and r['jod'] in ('',None),'Smoke has formal scores')
    for (name,arm,s,aa,i),r in frames.items():
        near(number(r,'render_psnr'),db(number(r,'render_mse',0,1.001)))
        number(r,'cross_fraction',0,1)
        number(r,'luminance',0,1.001)
        number(r,'lod_mean',0,5)
        bins = [integer(r,f'lod{j}') for j in range(6)]
        check(min(bins)>=0 and sum(bins)==pixels,'Pixel count changed')
        peer = frames[name,'B0_018',s,aa,i]
        check(all(str(r[f'lod{j}'])==str(peer[f'lod{j}']) for j in range(6)),'Mismatched LOD field')
        valid,border = integer(r,'valid'),integer(r,'disoccluded')
        check(valid+border==(pixels if i else 0) and valid>=int(i!=0) and border>=0,'Invalid mask')
        for field in ('temporal_mse','temporal_p95','border_mse'):
            if (border if field=='border_mse' else i):
                number(r,field,0,4.01)
            else:
                check(r[field] in (None,''),'Invalid temporal/border observation')
    images = indexed(tables['samples'],lambda r:(*nm(r),r['scene'],integer(r,'frame')),
        ((m,a,s,i) for m in names for a in [*SPECS,'reference'] for s in SCENES
          for i in photo_frames(o,a,s)),'image samples')
    for r in images.values():
        data = zlib.decompress(base64.b64decode(r['rgb8'],validate=True))
        check(len(data)==pixels*3 and sha256(data).hexdigest()==r['sha256'],'Bad RGB sample')
    trials = [(name,b,a,s) for name in [*names,'mixed'] for b,a in PAIRS
              for s in (TIMER[2:] if name=='mixed' else TIMER)]
    timings = indexed(tables['timings'],lambda r:(r['suite'],r['base'],r['candidate'],
        r['scene'],integer(r,'repeat'),r['arm']),
        ((*t,j,a) for t in trials for j in range(o['rounds']) for a in t[1:3]),'timestamps')
    for t in trials:
        for j in range(o['rounds']):
            pair = [timings[*t,j,a] for a in t[1:3]]
            check({integer(r,'position') for r in pair}=={0,1},'Unpaired GPU timing')
            if j%2:
                check(pair[0]['position']!=timings[*t,j-1,t[1]]['position'],'Unbalanced GPU timing')
            for r in pair:
                check([integer(r,f) for f in ('width','height')]==o['gpu_size'] and
                      integer(r,'batch')==o['batch'] and 1<integer(r,'gpu_ns')<10**10,'Wrong timestamp')


def verify(folder=DEST,smoke=False):
    check({f.name for f in folder.iterdir()}=={*FILES,'manifest.json'},'Unexpected publication files')
    meta = ref.json_read(folder/'run.json')
    manifest = ref.json_read(folder/'manifest.json')
    o = config(smoke)
    for obj in (meta,manifest):
        check(obj['experiment']==NAME and obj['smoke'] is smoke,'Wrong experiment or smoke flag')
    check(manifest['sha256']=={f:ref.checksum(folder/f) for f in FILES},'Invalid file hash')
    check(meta['protocol']==o and meta['source_sha256']==sources(),'Protocol/source changed')
    check(manifest['rows']==counts(o),'Wrong manifest counts')
    check(meta['gl']['preflight']==8 and meta['gl']['pbr_programs']==6,'Missing GL preflight')
    if not smoke:
        fixed = {k:meta[k] for k in ('experiment','smoke','revision','gl','cuda_gpu','platform',
                                      'versions','protocol','source_sha256')}
        check(meta['session']==old.key_id(fixed)[:16],'Wrong run key')
        check(meta['versions']['cvvdp']=='0.5.7' and not meta['gl']['software']
              and 'nvidia' in meta['gl']['GL_VENDOR'].lower() and 'nvidia' in meta['cuda_gpu'].lower()
              and re.fullmatch('[0-9a-f]{40}',meta['revision']),'Wrong device or inputs')
    csv.field_size_limit(max(1024*1024,csv.field_size_limit()))
    rows = {}
    for key in TABLES:
        with (folder/(key+'.csv')).open(encoding='utf8',newline='') as f:
            rows[key] = list(csv.DictReader(f))
    validate(o,meta,rows,None if smoke else Source())
    return counts(o)


def publish(work,meta,rows):
    draft = work/'validated'
    draft.mkdir(parents=True,exist_ok=True)
    ref._save(draft/'run.json',meta)
    for key,table in rows.items():
        with (draft/(key+'.csv')).open('w',encoding='utf8',newline='') as f:
            fields = list(dict.fromkeys(k for row in table for k in row))
            w = csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
            w.writeheader()
            w.writerows(table)
    ref._save(draft/'manifest.json',dict(experiment=NAME,smoke=meta['smoke'],
              rows={k:len(v) for k,v in rows.items()},sha256={f:ref.checksum(draft/f) for f in FILES}))
    passed = verify(draft,meta['smoke'])
    if meta['smoke']:
        ref.progress(f'SMOKE PASSED {passed} at {draft}')
    else:
        if DEST.exists():
            check(not any(DEST.iterdir()),'Destination changed while running')
            DEST.rmdir()
        draft.rename(DEST)
        ref.progress(f'VERIFIED {verify(DEST)}')
