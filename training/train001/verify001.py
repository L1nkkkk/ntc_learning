"""Portable verification without the original material, checkpoints or a GPU."""
from uuid import uuid4
import numpy as np

from pilot001 import (ARCHS, ENGINE, NAME, RECEIPT, budget, digest, history, progress, protocol,
                      read, require, revision, save, tensor_hash, ref, stratified, points)
from plan001 import chain_bytes
from plan018 import active, sizes
from quality001 import CHECKS, lock, measured, means


def check_port(row,arch,grid,n,meta,fixture=False):
    m,rd = row['model'],row['rd']
    dims = sizes(arch,grid)
    require(m['session']==digest(meta) and m['arch']==arch and m['grid']==grid
            and len(m['id'])==64 and (fixture or m['name']==NAME),'Model identity')
    for rec,((i,j),side) in zip(m['levels'],dims.items(),strict=True):
        require([rec[k] for k in ('chain','level','side','size','format')]==
                [str(i),j,side,16*((side+3)//4)**2,'bc7'] and len(rec['sha256'])==64,'Mip layout')
    expected = [[grid>>i,grid.bit_length()-i,chain_bytes(grid>>i)] for i in range(1+(arch=='B0'))]
    require(rd['layout']==expected and m['bc7']==sum(x[2] for x in expected)
            and m['fp16']==(162 if arch=='B0' else 744)
            and rd['fp32_bytes']==(336 if arch=='B0' else 1488),'BC7 or FP16 layout')
    require(rd['driver']=='vulkan' and rd['method']=='forward_plus' and rd['probes']==41*n
            and (meta['smoke'] or rd['gpu']==meta['runtime']['device']),'Vulkan identity')
    require(len(row['quality'])==41 and len(row['gpu_values'])==64,'Probe count')
    for i,q in enumerate(row['quality']):
        require(q['lod']==i/8 and 0<=q['mae']<=.005 and 0<=q['p99']<=.025,'Port mismatch')
        if not fixture:
            require(all(0<=q[k]<=180 for k in ['psnr_channel','normal_ang_mean','normal_ang_p95',
                'roughness_psnr','ao_psnr','metalness_psnr','albedo_psnr','albedo_linear_psnr'])
                and 0<=q['mse_channel']<=1,'Quality')


def check_history(arm,row,meta,old):
    p = meta['protocol']
    side,grid = p['codec']['side'],p['history'][arm]
    m = row['model']
    check_port(row,arm[:2],grid,p['codec']['probes'],meta)
    require(m['side']==side and m['arm']==arm and m['stage']=='b2'
            and m['tail']==budget(side,arm[:2],grid)['tail'],'History configuration')
    if not meta['smoke']:
        a,b = measured(row),measured(old[arm])
        require(row['probes']==old[arm]['probes'] and all(m[k]==old[arm]['model'][k]
                for k in ('bc7','tail','fp16','grid')),'History bytes or UV')
        for k in ('q35','lod0'):
            require(abs(a[k]-b[k])<=p['reproduce_db'],f'{arm} {k} drift {a[k]-b[k]:+.6f} dB')


def check_phases(log,smoke):
    require(log and all(x['seconds']>=0 for x in log),'Incomplete timing')
    if not smoke:
        for x in log:
            t = x['start']
            require(t['total']>=t['free']>=0 and t['host']['rss']>0 and
                    x['peak_reserved']>=x['peak_allocated']>=0,'Memory record')


def check_traces(raw,p,smoke):
    traces = raw['trajectories']
    require(set(traces)=={a+k for a in ARCHS for k in 'RS'},'Missing training path')
    for arch in ARCHS:
        require(traces[arch+'R']['initial']==traces[arch+'S']['initial'],'Initialization')
    for i,stop in enumerate(p['knots']):
        entries = {k:v['knots'][i] for k,v in traces.items()}
        require(len({x['shared'] for x in entries.values()})==1 and
                len({tuple(x['samples']) for x in entries.values()})==1,'Unpaired draws')
        require(all(entries['G2'+x]['indices']==entries['B0'+x]['indices'] for x in 'RS')
                and entries['G2R']['indices']!=entries['G2S']['indices'],'Wrong R/S ordering')
        for tag,e in entries.items():
            if not i:
                check_phases(traces[tag]['phases'],smoke)
                if smoke:
                    require(traces[tag]['resume_check']['max_abs']<=1e-6,'Continuation check')
            expected = [(c,j,n*n) for (c,j),n in sizes(tag[:2],p['grids'][tag[:2]]).items() if c+j<=5]
            require(e['step']==stop and len(e['shared'])==64 and e['seconds']>0 and
                    [(r['chain'],r['mip'],r['texels']) for r in e['update']]==expected,'Training trace')
            require([x['total'] for x in e['centers']]==e['samples'],'Integer coverage counter mismatch')
            if i>=2:
                require(np.allclose(e['lr'],[.00032,.00020],rtol=0,atol=1e-12),'Continuation LR')
                stages = raw['models'][tag+str(i-1)]['stages']
                require(abs(e['quality']['q35']-stages['float']['q35'])<1e-4,'Float checkpoint changed')


def check_model(meta,tag,row,base):
    p = meta['protocol']
    arch = tag[:2]
    grid = p['grids'][arch]
    m = row['model']
    side = p['main']
    require(m==row['validation']['model'] and m['side']==side and len(m['weights'])==64
            and all(m[k]==v for k,v in budget(side,arch,grid).items()),'Exported bytes')
    check_port(row['validation'],arch,grid,p['validation_side']**2,meta)
    require(row['selection_pool']==('wide' if tag.endswith('_wide') else 'select')
            and row['refresh']==('_refresh' in tag),'Ablation labels')
    for k in p['codec']['candidates']:
        if k!='qat_all' or not row['refresh']:
            require(row['candidates'][k]==base['candidates'][k],'Switched BC7 bank')
    sel = row['selection']
    dims = {k:n for k,n in sizes(arch,grid).items() if active(k)}
    calls = 2
    for r,(key,n) in zip(sel['layers'],dims.items(),strict=True):
        b = (n+3)//4
        calls += 5*(1 if b==1 else (2+b%2)**2)
        require((r['chain'],r['mip'])==key and r['blocks']==b*b and
                r['touched']==sum(r['wins'])==sum(y for x,y in r['samples'] if x)
                and sum(y for _,y in r['samples'])==b*b and 0<=r['qat_changed']<=b*b,'Selection counts')
    same = 1-sum(x['qat_changed'] for x in sel['layers'])/sum(x['blocks'] for x in sel['layers'])
    require(sel['calls']==calls and sel['same']==same and sel['after']<=sel['before']+1e-8,'Selection sweep')
    require(set(row['stages'])=={'float','fp16','u8','fast','qat','selected','refit'},'Codec stages')
    for stage in row['stages'].values():
        mse = np.asarray(stage['mse'])
        require(mse.shape==(41,) and (mse>=0).all() and
                abs(stage['q35']-means(-10*np.log10(np.maximum(mse,1e-12)))['q35'])<1e-7,'Stage Q35')
    check_phases(row['phases'],meta['smoke'])


def index(raw):
    # Each directory is relative to training/runs/train001/pilot/<kind>/<session prefix>.
    return {tag:dict(id=row['model']['id'],total=row['model']['total'],
                     local=f"models/{NAME}/{row['model']['side']}/{tag}")
            for tag,row in raw['models'].items()}


def verify(folder,smoke=False):
    from collect001 import needs_refresh
    require({x.name for x in folder.iterdir()}=={'manifest.json','raw.json','spatial.json'},'Archive files')
    manifest,raw,tiles = (read(folder/(k+'.json')) for k in ('manifest','raw','spatial'))
    meta,p = manifest['run'],protocol(smoke)
    require(manifest['raw']==digest(raw) and manifest['spatial']==digest(tiles)
            and manifest['session']==digest(meta) and meta['source']==revision() and meta['protocol']==p
            and meta['smoke'] is smoke and meta['experiment']=='TRAIN-001-pilot'
            and meta['b2']==RECEIPT and manifest['models']==index(raw),'Wrong pilot identity or data hash')
    old,previous = history()
    rt = meta['runtime']
    if not smoke:
        require(rt['inputs']==old['inputs'] and rt['tps']==old['tps'] and rt['engine']==ENGINE
                and '5060 Ti' in rt['device'] and rt['driver'],'Runtime or input mismatch')
    c = p['codec']
    check_port(raw['fixture'],'B0',p['grids']['B0'],c['probes'],meta,fixture=True)
    require(set(raw['history'])==set(p['history']),'B2 coverage')
    for arm,row in raw['history'].items():
        check_history(arm,row,meta,previous)
    check_traces(raw,p,smoke)
    check_phases(raw['phases'],smoke)
    hashes = dict(holdout=tensor_hash(points(c['probes'])))
    for k,n,seed,tag in [('train',c['train_side'],1801,'train'),('select',c['select_side'],1802,'select'),
                       ('wide',2*c['select_side'],1802,'select'),('validation',p['validation_side'],3101,'validate')]:
        hashes[k] = tensor_hash(stratified(n,ref.protocol_uv_seed(NAME,seed,'exp018-'+tag)))
    require(hashes==raw['hashes'],'Probe or training streams')
    require([x['name'] for x in raw['tail']]==['tex_c','tex_n','tex_m'] and
            all(x['side']==p['main']//64 and len(x['sha256'])==64 and
                x['size']*3==budget(p['main'],'G2',p['main'])['tail'] for x in raw['tail']),'Tail layout')
    primary = {a+k for a in ARCHS for k in CHECKS}
    rows = raw['models']
    expected = set(primary)
    for arch in ARCHS:
        tag = arch+'R2'
        expected.add(tag+'_wide')
        if needs_refresh(p,rows[arch+'R1'],rows[tag]):
            expected.update([tag+'_refresh',tag+'_refresh_wide'])
            require(rows[tag+'_refresh']['candidates']==rows[tag+'_refresh_wide']['candidates'],'Changed refresh')
    require(set(rows)==expected and set(raw['held'])==set(tiles)==set(raw['encoding'])==primary,'Incomplete matrix')
    for tag,row in rows.items():
        check_model(meta,tag,row,rows[tag[:4]])
    for tag in primary:
        check_phases(raw['encoding'][tag],smoke)
        row = rows[tag]
        held = raw['held'][tag]
        require(row['model']==held['model'],'Holdout model changed')
        check_port(held,tag[:2],p['grids'][tag[:2]],c['probes'],meta)
        require(held['probes']==raw['fixture']['probes'] and
                row['validation']['probes']==rows['G2R1']['validation']['probes'],'Unpaired probes')
        require(np.allclose(np.mean(tiles[tag]['mse'],1),
                [x['mse_channel'] for x in row['validation']['quality']],rtol=2e-5,atol=1e-10)
                and abs(np.quantile(tiles[tag]['degrees'],.95)-measured(row['validation'])['p95'])<.005,
                'Spatial summary mismatch')
    require(raw['lock']==lock(rows,tiles,p),'Selection or bootstrap mismatch')
    receipt = digest(manifest)
    progress(f"VERIFIED TRAIN-001 {'smoke' if smoke else 'pilot'} {receipt}, 8 primary + {len(rows)-8} controls")
    return receipt


def publish(s,result):
    raw,tiles = result
    folder = s.dest.with_name('pending-'+uuid4().hex)
    require(not s.dest.exists(),'Refusing to overwrite a previous pilot')
    save(folder/'raw.json',raw)
    save(folder/'spatial.json',tiles)
    save(folder/'manifest.json',dict(session=s.key,run=s.meta,raw=digest(raw),
                                     spatial=digest(tiles),models=index(raw)))
    verify(folder,s.smoke)
    folder.rename(s.dest)
