"""Validate EXP-019B, including cross-experiment parameter identity, without a GPU."""
from pathlib import Path
import csv
import math
import re

import records019a as earlier
from inputs019a import Archive, check, old, ref
from models016 import expected_params
from plan019a import SCENES, SOURCES, source
from plan019b import COMPARE, FOLDED, LABELS, NEW, TABLES, expected_timings, protocol
from records016 import number, valid_hash

HERE = Path(__file__).resolve().parent
DEST = HERE/'data'
WORK = HERE.parent/'runs/exp019b'
FILES = ('run.json', *(key+'.csv' for key in TABLES))


def code_hashes():
    paths = [HERE/(k+'.py') for k in ('run_exp019b','gpu019b','collect019b','plan019b','records019b')]
    paths.append(earlier.DEST/'manifest.json')
    return {**earlier.code_hashes(), **{p.relative_to(ref.ROOT).as_posix():ref.checksum(p) for p in paths}}


class References(Archive):
    def __init__(self):
        super().__init__()
        earlier.verify()
        with (earlier.DEST/'models.csv').open(encoding='utf8', newline='') as f:
            self.models_a = {(r['material'],r['variant']):r for r in csv.DictReader(f)}

    def check_ubo(self, name, label, digest):
        key = 'rank2' if label in NEW else label
        check(self.models_a[name,key]['ubo_hash'] == digest, f'EXP-019A UBO mismatch: {name}/{label}')


def expected_counts(opts):
    n = 1 if opts['side']==32 else len(ref.MATERIALS)
    cases = n*len(LABELS)
    return dict(models=cases, quality=cases*41, bounds=n*len(COMPARE)*len(opts['offgrid_lods']),
                dispatch=cases*len(SCENES), timings=cases*len(SCENES)*opts['blocks']*opts['rounds'])


def verify_material(name, info, tables, opts, archive):
    def indexed(table, fn, keys):
        return ref.unique(tables[table], fn, keys, table)

    check(all(row['material']==name for rows in tables.values() for row in rows), 'Unpaired material')
    c = info['channels']
    check(c in opts['channel_counts'] and valid_hash(info['tensor_sha256']) and valid_hash(info['test_sha256'])
          and re.fullmatch('[a-f0-9]{32}',info['invocation']), 'Invalid material metadata')
    if archive:
        prior = archive.materials[name]
        check(all(info[k]==prior[k] for k in ('channels','tensor_sha256','test_sha256')), 'Changed EXP-016 inputs')
    check(set(info['sources'])==set(SOURCES), 'Unknown sources')
    models = indexed('models', lambda r:r['variant'], LABELS)
    for label,r in models.items():
        parent = source(label)
        arch,kind = SOURCES[parent]
        src = info['sources'][parent]
        check(set(src)=={'feature_bytes','params_bytes','payload_hash','decoder_hash'} and
              valid_hash(src['payload_hash']) and valid_hash(src['decoder_hash']), 'Bad provenance')
        check(r['source']==parent and all(str(v)==str(r[k]) for k,v in src.items()), 'Model mismatch')
        runtime = 'direct6' if label==FOLDED else kind
        check(int(r['params_bytes'])==2*expected_params(kind,c) and
              int(r['ubo_bytes'])==16*((expected_params(runtime,c)+3)//4) and valid_hash(r['ubo_hash']),
              'Parameter size or hash mismatch')
        if label in NEW:
            check(r['ubo_hash']==models['rank2']['ubo_hash'], 'Not the same Rank2 UBO')
        if archive:
            prev = archive.models[name,arch,kind]
            check(all(str(v)==prev[k] for k,v in src.items()), 'Changed EXP-016 model')
            if opts['side'] != 32:
                archive.check_ubo(name,label,r['ubo_hash'])

    q = indexed('quality', lambda r:(r['variant'],float(r['lod'])),
                ((v,l) for v in LABELS for l in ref.LODS))
    for (v,lod),r in q.items():
        ref.check_error(number(r,'mae'),number(r,'p99'))
        for prefix in ('','gl_'):
            mse = number(r,prefix+'mse',0,1.000001)
            psnr = number(r,prefix+'psnr',0,120.001)
            check(abs(psnr+10*math.log10(max(mse,1e-12)))<1e-6, 'PSNR mismatch')
        for k in ('raw_max','pred_max','gl_max'):
            number(r,k,0,0 if v in SOURCES else opts['max_fold_error'])
        base = q[source(v),lod]
        for k,peak in [('mse','pred_max'),('gl_mse','gl_max')]:
            diff = abs(math.sqrt(float(base[k])) - math.sqrt(float(r[k])))
            check(diff<=float(r[peak])+1.e-6, 'Inconsistent paired metrics')
        if archive and v in SOURCES:
            original = archive.scores[name,*SOURCES[v],lod]
            check(abs(float(r['psnr'])-original)<=opts['max_reference_db'], 'EXP-016 PSNR mismatch')
    indexed('bounds', lambda r:(r['variant'],float(r['lod'])),
            ((v,l) for v in COMPARE for l in opts['offgrid_lods']))
    for r in tables['bounds']:
        check(int(r['uvs'])==opts['offgrid_uvs'], 'Incorrect off-grid UV count')
        number(r,'mae',0,number(r,'max_error',0,opts['max_fold_error']))
    indexed('dispatch', lambda r:(r['scene'],r['variant']), ((s,v) for s in SCENES for v in LABELS))
    for r in tables['dispatch']:
        number(r,'max_live_error',0,opts['max_dispatch_error'])
        number(r,'max_source_error',0,opts['max_dispatch_error'])
        number(r,'live_mean',0,c*(c+1)/2)
    for row,expected in zip(tables['timings'],expected_timings(name,opts),strict=True):
        observed = (row['suite'],int(row['scene_position']),row['scene'],int(row['repeat']),
                    int(row['order']),row['variant'])
        check(observed==expected, f'Unexpected paired order: {observed}')
        check([int(row['width']),int(row['height'])]==opts['size'] and int(row['batch'])==opts['batch']
              and 1<int(row['gpu_ns'])<10**10, 'Bad timestamp or dispatch dimensions')


def verify(folder=DEST, smoke=False):
    run, manifest = [ref.json_read(folder/f) for f in ('run.json','manifest.json')]
    for item in (run,manifest):
        check(item['experiment']=='EXP-019B' and item['smoke'] is smoke, 'Wrong experiment or smoke flag')
    check(manifest['sha256']=={f:ref.checksum(folder/f) for f in FILES}, 'File hash mismatch')
    opts = protocol(smoke)
    check(run['protocol']==opts and run['source_sha256']==code_hashes(), 'Protocol or code hash changed')
    check(run['gl']['preflight']==len(LABELS)*2*len(opts['channel_counts']) and
          run['gl']['timestamp_bits']>=32 and run['invocation_seconds']>0,'Bad run metadata')
    archive = None if smoke else References()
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
    ref._save(draft/'manifest.json',dict(experiment='EXP-019B',smoke=run['smoke'],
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
