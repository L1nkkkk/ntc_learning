"""Integrity checks for EXP-019A raw records. No OpenGL context or local weights needed."""
import csv
import math
import re

from inputs019a import Archive, HERE, DEST, check, old, ref
from plan019a import ALL, FIXED, JOBS, REPACK, SOURCES, TABLES, orders, protocol, source
from models016 import expected_params
from records016 import number, valid_hash

FILES = ('run.json', *(k+'.csv' for k in TABLES))


def code_hashes():
    files = [HERE/(k+'.py') for k in ('run_exp019a','gpu019a','collect019a','inputs019a',
                                      'plan019a','records019a')]
    files += [old.HERE/'check_fold.py',old.DEST/'manifest.json']
    # EXP-016 also verifies the hashes of all inherited training and shader sources.
    return {**old.source_hashes(), **{p.relative_to(ref.ROOT).as_posix():ref.checksum(p) for p in files}}


def expected_counts(opts):
    n = 1 if opts['side']==32 else len(ref.MATERIALS)
    jobs = sum(len(labels) for _,_,labels in JOBS)
    return dict(models=n*len(ALL),quality=n*(41*(len(ALL)-len(FIXED))+len(FIXED)),
                dispatch=n*jobs,timings=n*jobs*opts['rounds'])


def verify_material(name, info, tables, opts, archive):
    def indexed(table, fn, keys):
        rows = tables[table]
        check(all(r['material']==name for r in rows),'Wrong material')
        return ref.unique(rows, fn, keys, table)

    c = info['channels']
    check(c in opts['channel_counts'] and valid_hash(info['tensor_sha256']) and
          valid_hash(info['test_sha256']) and re.fullmatch('[a-f0-9]{32}',info['invocation']), 'Bad metadata')
    check(set(info['sources'])==set(SOURCES), 'Unexpected checkpoint set')
    if archive:
        prev = archive.materials[name]
        for k in ('channels','tensor_sha256','test_sha256'):
            check(info[k]==prev[k], 'Unpaired EXP-016 input '+k)
    for label, src in info['sources'].items():
        arch, h = SOURCES[label]
        check(set(src)=={'feature_bytes','params_bytes','decoder_hash','payload_hash'} and
              valid_hash(src['payload_hash']) and valid_hash(src['decoder_hash']), 'Source fingerprints')
        if archive:
            prev = archive.models[name,arch,h]
            check(all(str(v)==prev[k] for k,v in src.items()), 'Wrong EXP-016 model '+label)
    models = indexed('models', lambda r:r['variant'], ALL)
    for label, r in models.items():
        parent = source(label)
        fingerprint = info['sources'][parent]
        head = SOURCES[parent][1] if label in SOURCES or label=='fixed_rank2' else 'direct6'
        check(r['source']==parent and all(str(r[k])==str(v) for k,v in fingerprint.items()),
              'Model provenance mismatch')
        check(r['payload_hash']==models[parent]['payload_hash'] and
              int(r['params_bytes'])==2*expected_params(SOURCES[parent][1],c) and
              int(r['ubo_bytes'])==16*((expected_params(head,c)+3)//4) and
              valid_hash(r['ubo_hash']), 'UBO size or source mismatch')
        same = label if label in SOURCES or label==REPACK else (
            'rank2' if label=='fixed_rank2' else 'fold_scalar')
        check(r['ubo_hash']==models[same]['ubo_hash'], 'Expected identical runtime weights')
    q = indexed('quality',lambda r:(r['variant'],float(r['lod'])),
                ((v,l) for v in ALL for l in ([0.] if v in FIXED else ref.LODS)))
    for (v,lod), r in q.items():
        ref.check_error(number(r,'mae'),number(r,'p99'))
        for prefix in ('','gl_'):
            mse = number(r,prefix+'mse',0,1.000001)
            psnr = number(r,prefix+'psnr',0,120.001)
            check(abs(psnr+10*math.log10(max(mse,1e-12)))<1e-6,'PSNR mismatch')
        for metric in ('raw_max','pred_max','gl_max'):
            peak = number(r,metric)
            if v != REPACK:
                check(peak <= opts['max_fold_error'], f'Fold mismatch {v}/{lod}/{metric}: {peak}')
            if v in SOURCES:
                check(peak==0, 'Unexpected base discrepancy')
        if v != REPACK:
            base = q[source(v),lod]
            for field,error in [('mse','pred_max'),('gl_mse','gl_max')]:
                # Triangle inequality on the two residuals, in RMS units.
                diff = abs(math.sqrt(float(r[field])) - math.sqrt(float(base[field])))
                check(diff <= float(r[error])+1.e-6, 'Inconsistent fold metrics')
        if archive and v in SOURCES:
            original = archive.scores[name,*SOURCES[v],lod]
            check(abs(float(r['psnr'])-original)<=opts['max_reference_db'],f'EXP-016 quality differs {name}/{v}/{lod}')

    indexed('dispatch',lambda r:(r['suite'],r['scene'],r['variant']),
            ((s,scene,v) for s,scene,labels in JOBS for v in labels))
    for r in tables['dispatch']:
        number(r,'max_live_error',0,opts['max_dispatch_error'])
        number(r,'max_source_error',0,opts['max_dispatch_error'])
        number(r,'live_mean',0,c*(c+1)/2)
    expected = {(s,scene,i,v):pos for s,scene,labels in JOBS
                for i,row in enumerate(orders(name,s,scene,labels,opts['rounds'])) for pos,v in enumerate(row)}
    keyed = indexed('timings', lambda r:(r['suite'],r['scene'],int(r['repeat']),r['variant']),expected)
    for key,r in keyed.items():
        check(int(r['order'])==expected[key] and int(r['batch'])==opts['batch'] and
              [int(r['width']),int(r['height'])]==opts['size'] and 1<int(r['gpu_ns'])<10**10,
              'Timing dimensions, order, or timestamp mismatch')


def verify(folder=DEST, smoke=False):
    run, manifest = [ref.json_read(folder/f) for f in ('run.json','manifest.json')]
    for item in (run,manifest):
        check(item['experiment']=='EXP-019A' and item['smoke'] is smoke, 'Wrong experiment or smoke flag')
    check(manifest['sha256']=={f:ref.checksum(folder/f) for f in FILES}, 'File hash mismatch')
    opts = protocol(smoke)
    check(run['protocol']==opts and run['source_sha256']==code_hashes(), 'Protocol or code hash changed')
    check(run['gl']['preflight']==len(ALL)*2*len(opts['channel_counts']) and
          run['gl']['timestamp_bits']>=32 and run['invocation_seconds']>0,'Bad run metadata')
    archive = None if smoke else Archive()
    if archive:
        check(run['cuda_gpu'] and not run['gl']['software'] and 'nvidia' in run['gl']['GL_VENDOR'].lower()
              and run['session016']==archive.session and re.fullmatch('[0-9a-f]{40}',run['revision']),
              'Invalid formal run')
    names = ('synthetic_mat',) if smoke else ref.MATERIALS
    check(set(run['materials'])==set(names),'Unexpected materials')
    data = {}
    for k in TABLES:
        with (folder/(k+'.csv')).open(encoding='utf8',newline='') as stream:
            data[k] = list(csv.DictReader(stream))
    counts = {k:len(rows) for k,rows in data.items()}
    check(counts==manifest['rows']==expected_counts(opts),'Row count mismatch')
    for name in names:
        subset = {k:[r for r in rows if r['material']==name] for k,rows in data.items()}
        verify_material(name,run['materials'][name],subset,opts,archive)
    return counts


def publish(work, run, tables):
    draft = work/'validated'
    draft.mkdir(exist_ok=True,parents=True)
    ref._save(draft/'run.json',run)
    for key,rows in tables.items():
        with (draft/(key+'.csv')).open('w',encoding='utf8',newline='') as stream:
            w = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    ref._save(draft/'manifest.json',dict(experiment='EXP-019A',smoke=run['smoke'],
              rows={k:len(rows) for k,rows in tables.items()},sha256={f:ref.checksum(draft/f) for f in FILES}))
    counts = verify(draft,run['smoke'])
    if run['smoke']:
        ref.progress(f'SMOKE PASSED {counts} at {draft}. No formal records written.')
    else:
        if DEST.exists():
            check(not any(DEST.iterdir()), 'Destination changed while running')
            DEST.rmdir()  # empty directory only
        draft.rename(DEST)
        ref.progress(f'VERIFIED {verify(DEST)} at {DEST}')
