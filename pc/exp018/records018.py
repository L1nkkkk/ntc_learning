"""CPU-only replay checks for all record keys, source identities and controlled contrasts."""
import csv
import math
from pathlib import Path
import re

from bc7_018 import PROFILES
from inputs018 import References, check, old, ref, stratified
from models016 import expected_params
from plan018 import (ARCH, CANDIDATES, PICKS, PRE, REFITS, SHADER, STAGES, TABLES,
                     active, counts, protocol, sizes)
from records016 import number, valid_hash
from records019b import code_hashes as previous_hashes

HERE = Path(__file__).resolve().parent
DEST = HERE/'data'
WORK = HERE.parent/'runs/exp018'
FILES = ('run.json',*(key+'.csv' for key in TABLES))


def code_hashes():
    paths = [HERE/(k+'.py') for k in ('run_exp018','gpu018','collect018','plan018','records018',
                                       'inputs018','measure018','bc7_018','optimize018')]
    return {**previous_hashes(),**{p.relative_to(ref.ROOT).as_posix():ref.checksum(p) for p in paths}}


def blank(r,k):
    return r.get(k) in (None,'')


def check_db(r,prefix):
    mse = number(r,prefix+'mse',0,1.000001)
    db = number(r,prefix+'psnr',0,120.001)
    check(abs(db+10*math.log10(max(mse,1.e-12)))<1.e-6,'PSNR mismatch')


def validate(name,arch,info,tables,opts,archive):
    def index(table,fn,keys):
        return ref.unique(tables[table],fn,keys,table)

    check(all(r['material']==name and r['arch']==arch for rows in tables.values() for r in rows),
          'Unexpected model identity')
    kind,c = ARCH[arch],info['channels']
    props = list(info['maps'])
    check(c in opts['channel_counts'] and len(props)==c-4,'Bad material metadata')
    if archive:
        prior = archive.materials[name]
        check(all(info[k]==prior[k] for k in ('channels','maps','tensor_sha256','fit_sha256','test_sha256')),
              'EXP-016 inputs changed')
    for prefix in ('train','select'):
        seed = ref.protocol_uv_seed(name,opts[prefix+'_seed'],'exp018-'+prefix)
        check(info[prefix+'_seed']==seed and info[prefix+'_sha256']==ref.tensor_hash(
              stratified(opts[prefix+'_side'],seed)), 'Optimization UV changed')
    check(len({info[s+'_sha256'] for s in ('fit','test','train','select')})==4,'Reused UV')
    dims = sizes(arch,opts['side'])
    models = index('models',lambda r:r['stage'],STAGES)
    levels = index('levels',lambda r:(r['stage'],int(r['chain']),int(r['level'])),
                   ((s,*k) for s in STAGES for k in dims))
    for s,row in models.items():
        fmt = s if s in ('float','u8') else 'bc7'
        check(row['format']==fmt and row['head']==kind and valid_hash(row['decoder_hash']),'Wrong deployment')
        params = expected_params(kind,c)
        check(int(row['params_bytes'])==params*2 and int(row['ubo_bytes'])==16*((params+3)//4),
              'Parameter size changed')
        if s not in REFITS:
            check(row['decoder_hash']==models['float' if s in PRE else 'refit']['decoder_hash'],
                  'Frozen decoder changed')
        twin = {'direct':'refit','rotate':'rotate_locked',**REFITS}.get(s)
        if twin:
            check(row['payload_hash']==models[twin]['payload_hash'],'Refit modified BC7')
        if fmt=='bc7':
            check(row['shader']==SHADER[arch],'Shader changed')
            number(row,'max_dispatch_error',0,opts['max_dispatch_error'])
        else:
            check(not row['shader'] and blank(row,'max_dispatch_error'),'Unexpected control shader')
        chain = []
        for k,n in dims.items():
            r = levels[s,*k]
            blocks = ((n+3)//4)**2
            size = {'bc7':16*blocks,'u8':4*n*n,'float':16*n*n}[fmt]
            check(r['format']==fmt and int(r['side'])==n and int(r['size'])==size and valid_hash(r['sha256']),
                  'Invalid level')
            chain.append(r)
            number(r,'feature_mse',0,0 if fmt=='float' else 1.001)
            if fmt!='bc7':
                continue
            check(int(r['blocks'])==blocks and sum(int(r[f'mode_{j}']) for j in range(8))==blocks and
                  sum(int(r[f'rotation_{j}']) for j in range(4))==int(r['mode_4'])+int(r['mode_5']),
                  'Invalid mode/rotation histogram')
            for field in ['mode_'+str(j) for j in range(8)]+['rotation_'+str(j) for j in range(4)]:
                number(r,field,0,blocks)
            changed = int(number(r,'blocks_changed',0,blocks))
            header = int(number(r,'header_changed',0,changed))
            number(r,'mode_changed',0,header)
            for field in ('endpoints','indices'):
                number(r,field+'_changed_same_header',0,changed-header)
            check((changed==0)==(r['sha256']==levels['direct',*k]['sha256']),'Block delta mismatch')
            if s.startswith('qat_'):
                check(header==0,'QAT changed fixed block structure')
                if not active(k,s=='qat_mid'):
                    check(changed==0,'QAT touched a frozen mip')
            if s in PICKS:
                if active(k):
                    check(sum(int(number(r,'from_'+v,0,blocks)) for v in CANDIDATES)==blocks,
                          'Block choice count mismatch')
                else:
                    check(changed==0,'Selection touched tail')
        total = sum(int(r['size']) for r in chain)
        check(total==int(row['feature_bytes']) and old.grid_id(chain)==row['payload_hash'] and
              abs(float(row['bpp'])-8*(total+2*params)/opts['side']**2)<1.e-9,'Invalid payload/bpp')
    if archive:
        src = archive.models[name,arch,kind]
        check(models['float']['payload_hash']==src['pre_grid'] and
              all(models['refit'][k]==src[k] for k in ('payload_hash','decoder_hash')), 'EXP-016 identity changed')

    q = index('quality',lambda r:(r['stage'],float(r['lod'])),((s,l) for s in STAGES for l in ref.LODS))
    for (s,lod),r in q.items():
        for prefix in ('','albedo_linear_',*(k+'_' for k in props)):
            check_db(r,prefix)
        for k in ('normal_ang_mean','normal_ang_p95'):
            number(r,k,0,180.001)
        if lod:
            number(r,'step_gt_mse',0,1.000001)
            number(r,'step_error_mse',0,4.000001)
            check(float(r['step_gt_mse'])==float(q['direct',lod]['step_gt_mse']),'GT step changed')
        if s not in ('float','u8'):
            ref.check_error(number(r,'gl_mae'),number(r,'gl_p99'))
            check_db(r,'gl_')
        else:
            check(all(blank(r,k) for k in ('gl_mae','gl_p99','gl_mse','gl_psnr')),'Control GL record')
        if archive and s=='refit':
            check(abs(float(r['psnr'])-archive.scores[name,arch,kind,lod])<=opts['max_reference_db'],
                  'Historical PSNR changed')
        if s=='qat_mid' and (lod<=1 or lod>=4):
            check(abs(float(r['psnr'])-float(q['refit',lod]['psnr']))<1e-6,'Frozen LOD changed')

    pairs = index('pairs',lambda r:(r['stage'],int(r['start']),r['attribute']),
                  ((s,j,a) for s in STAGES for j in (0,2,4) for a in ('all',*props)))
    for (s,j,a),r in pairs.items():
        e = number(r,'endpoint_mse')
        error = e-number(r,'mean_mse')-.25*number(r,'delta_error')
        field = 'mse' if a=='all' else a+'_mse'
        expected = .5*sum(float(q[s,l][field]) for l in (j,j+1))
        check(abs(error)<1e-11 and abs(error-float(r['residual']))<1e-11 and abs(expected-e)<1e-7,
              'Pair identity failed')
        check(number(r,'delta_gt')==float(pairs['direct',j,a]['delta_gt']),'Pair target changed')

    ops = index('optimization',lambda r:r['operation'],(*PROFILES,'qat_mid','qat_all',*PICKS,*REFITS))
    for key,r in ops.items():
        number(r,'seconds')
        if key in PROFILES:
            check(int(r['steps'])==0 and r['domain']=='encode','Bad encoder budget')
            continue
        before,after = number(r,'before'),number(r,'after')
        if key in PICKS:
            check(int(r['steps'])==1 and r['domain']==key[5:] and after<=before+1e-8,'Bad selection')
        else:
            rate = opts['lr_head' if key in REFITS else 'lr_codes']
            check(int(r['steps'])==opts['steps'] and float(r['lr'])==rate and r['domain']=='train_cont',
                  'Training budget changed')


def verify(folder=DEST,smoke=False):
    check({p.name for p in folder.iterdir()}=={*FILES,'manifest.json'},'Unexpected output files')
    manifest,run = (ref.json_read(folder/f) for f in ('manifest.json','run.json'))
    for item in (manifest,run):
        check(item['experiment']=='EXP-018' and item['smoke'] is smoke,'Wrong experiment or smoke flag')
    check(manifest['sha256']=={f:ref.checksum(folder/f) for f in FILES},'Checksum mismatch')
    opts = protocol(smoke)
    check(run['protocol']==opts and run['source_sha256']==code_hashes(),'Protocol or code changed')
    check(run['gl']['preflight']==8,'GL preflight missing')
    archive = None if smoke else References()
    if archive:
        check(run['session016']==archive.session and re.fullmatch('[a-f0-9]{40}',run['revision']) and
              not run['gl']['software'] and 'nvidia' in run['gl']['GL_VENDOR'].lower() and
              'nvidia' in run['cuda_gpu'].lower(),'Bad reference or device')
    tables = {}
    for k in TABLES:
        with (folder/(k+'.csv')).open(encoding='utf8',newline='') as f:
            tables[k] = list(csv.DictReader(f))
    expected = counts(smoke)
    check(manifest['rows']=={k:len(v) for k,v in tables.items()}==expected,'Bad row counts')
    names = {'synthetic_mat'} if smoke else set(ref.MATERIALS)
    check(set(run['materials'])==names,'Wrong material set')
    for name,info in run['materials'].items():
        for arch in ARCH:
            check(re.fullmatch('[0-9a-f]{32}',info['invocations'][arch]),'Bad invocation')
            part = {k:[r for r in rows if r['material']==name and r['arch']==arch] for k,rows in tables.items()}
            validate(name,arch,info,part,opts,archive)
    return expected


def publish(work,run,tables):
    draft = work/'validated'
    draft.mkdir(exist_ok=True,parents=True)
    ref._save(draft/'run.json',run)
    for key,rows in tables.items():
        with (draft/(key+'.csv')).open('w',encoding='utf8',newline='') as stream:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    ref._save(draft/'manifest.json',dict(experiment='EXP-018',smoke=run['smoke'],
              rows={k:len(rows) for k,rows in tables.items()},sha256={f:ref.checksum(draft/f) for f in FILES}))
    result = verify(draft,run['smoke'])
    if run['smoke']:
        ref.progress(f'SMOKE PASSED {result} at {draft}. No formal records written.')
    else:
        if DEST.exists():
            check(not any(DEST.iterdir()),'Destination changed while running')
            DEST.rmdir()
        draft.rename(DEST)
        ref.progress(f'VERIFIED {verify(DEST)} at {DEST}')
