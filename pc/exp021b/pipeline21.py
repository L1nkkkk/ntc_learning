"""Validate each complete stage, chain the receipts and publish raw numeric data only."""
import math
import numpy as np
from uuid import uuid4

from common21 import (MATS, STAGES, TRACKS, cases, progress, read, require, save,
                      serialized, sha, source_id)
from models21 import model_cases
from plan018 import sizes
from scenes21 import check_pair, discover, order, plan, run_scene, trajectory


def check_models(rows,stage,smoke,session,gpu):
    tasks = cases(stage,smoke)
    require(len(rows)==len(tasks),'Missing '+stage+' cases')
    for row,case in zip(rows,tasks):
        m = row['model']
        require((m['name'],m['side'],m['arm'])==case and m['session']==session and
                m['stage']==stage and m['arch']==m['arm'][:2],'Case mismatch')
        arch,n = m['arch'],m['grid']
        require(n==int(m['arm'][3:]) or (stage=='b2' and smoke),'Grid mismatch')
        dims = sizes(arch,n)
        require(len(dims)==len(m['levels']),'Missing BC7 mips')
        for rec,((chain,j),sz) in zip(m['levels'],dims.items()):
            require([rec[k] for k in ('chain','level','side','size','format')]==
                    [str(chain),j,sz,16*((sz+3)//4)**2,'bc7'] and len(rec['sha256'])==64,'Mip mismatch')
        rd = row['rd']
        expected = [[n>>i,n.bit_length()-i,sum(r['size'] for r in m['levels'] if r['chain']==str(i))]
                    for i in range(2 if arch=='B0' else 1)]
        require(rd['layout']==expected and m['bc7']==sum(r[2] for r in expected)
                and m['fp16']==(162 if arch=='B0' else 744)
                and rd['fp32_bytes']==(336 if arch=='B0' else 1488),'Decoder layout')
        require(m['tail']==(0 if stage=='b1' else 24*sum((case[1]>>j)**2 for j in range(6,case[1].bit_length()))),
                'Unaccounted tail')
        require(rd['method']=='forward_plus' and rd['driver']=='vulkan' and (smoke or rd['gpu']==gpu)
                and rd['probes']==41*(128 if smoke else 4096),'Vulkan probes')
        require(len(row['quality'])==41,'Missing LODs')
        for j,q in enumerate(row['quality']):
            require(q['lod']==j/8 and 0<=q['mae']<=.005 and 0<=q['p99']<=.025,'Port mismatch')
            if stage!='b1':
                for key in ('psnr_channel','normal_ang_mean','roughness_psnr','ao_psnr','metalness_psnr','albedo_psnr'):
                    require(0<=q[key]<=180,'Bad '+key)


def check_scene(raw,smoke,anchors,ids,gpu):
    frames,rounds,count,pixels = (3,2,4,160*96) if smoke else (120,12,300,2560*1440)
    clips = raw['clips']
    require(len(clips)==len(list(plan(smoke))),'Missing camera runs')
    def bindings(info,tier,arm):
        ms = MATS[:1] if smoke else MATS
        require(set(info['materials'])=={m['name'] for m in ms} and info['vsync']==0 and
                info['scale']==1 and not info['taa'] and info['fps_limit']==0 and
                info['size']==([160,96] if smoke else [2560,1440]) and (smoke or info['gpu']==gpu),
                'Scene metadata')
        for m in ms:
            name = m['name']
            rec = info['materials'][name]
            require(rec['surfaces']>0,'No surfaces')
            if arm[:2] in ('B0','G2'):
                tag = arm+'_'+str(128 if smoke else m['side']) if tier=='native' else arm
                require(ids['b3' if tier=='native' else 'b2',name,tag]==info['ids'][name],'Model mismatch')
                actual = set(rec['bound'])
                require(actual=={'tex_c','tex_n','tex_m','atlas'}|({'coarse'} if arm[:2]=='B0' else set()),
                        'Unexpected texture binding')
    for clip,(tier,track,af,arms) in zip(clips,plan(smoke)):
        require(clip['key']==f'{tier}-{track}-af{af}' and set(clip['arms'])==set(arms),'Arm coverage')
        require(np.allclose(clip['poses'],trajectory(anchors,track,frames,smoke),rtol=0,atol=1e-9) and len(clip['coverage'])==frames,
                'Trajectory changed')
        views = clip['mask']['tracks']
        require(views[track]['path_hash']==sha(serialized(clip['poses'])),'Wrong camera')
        for rec in clip['coverage']:
            require(sum(rec['material_pixels'])==pixels and sum(rec['lod_bins'])==sum(rec['material_pixels'][1:]),
                    'Mask dimensions')
        for arm,run in clip['arms'].items():
            bindings(run['info'],tier,arm)
            require(run['info']['tracks']==views and len(run['frames'])==frames,'Frame pairing')
            base = 'stock' if arm in ('stock','imported','repeat') else 'reference'
            require(run['against']==base and [x['reference'] for x in run['frames']]==
                    [x['sha256'] for x in clip['arms'][base]['frames']],'Wrong image reference')
            check_pair(arm,run['frames'],smoke)
            if not smoke and arm!=base:
                require(math.isfinite(run['jod']),'Missing video score')
    expected = [(i,a) for i in range(rounds) for a in order(i)]
    require(expected==[(t['round'],t['arm']) for t in raw['timings']],'Unbalanced schedule')
    tracks = ['ground'] if smoke else TRACKS
    first = {}
    for t in raw['timings']:
        bindings(t['info'],'native',t['arm'])
        for k in tracks:
            path = raw['timed_poses'][k]
            block = t['info']['tracks'][k]
            require(block['path_hash']==sha(serialized(path)) and np.allclose(path,trajectory(anchors,k,count,smoke),rtol=0,atol=1e-9)
                    and first.setdefault(k,block['view_hash'])==block['view_hash'],'Timing trajectory')
            times = block['times']
            require(len(times)==count and all(len(r)==3 and r[0]>0 and min(r)>=0 for r in times),'Missing samples')
            require(smoke or any(r[1]>0 for r in times),'No viewport GPU timestamps')


def verify(dest,through,smoke,key=None,quiet=False):
    parent = None
    ids = {}
    code = source_id()
    for stage in STAGES[:STAGES.index(through)+1]:
        folder = dest/stage
        require({p.name for p in folder.iterdir()}=={'manifest.json','raw.json'},'Unexpected files in '+str(folder))
        manifest = read(folder/'manifest.json')
        raw = read(folder/'raw.json')
        meta = manifest['run']
        if not key:
            key = manifest['session']
        require(manifest['session']==key==sha(serialized(meta)) and manifest['parent']==parent and
                manifest['stage']==stage and manifest['raw']==sha(serialized(raw)) and
                meta['source']==code and meta['smoke'] is smoke and meta['experiment']=='EXP-021B',
                'Wrong source/session/parent/hash '+stage)
        if not smoke:
            require('5060 Ti' in meta['device'] and len(meta['inputs'])==24,'Wrong hardware/input')
        if stage=='b1':
            anchors = raw['discovery']['anchors']
            require(set(anchors)=={m['name'] for m in (MATS[:1] if smoke else MATS)},'Missing materials')
        if stage!='b4':
            check_models(raw['models'],stage,smoke,key,meta['device'])
            for item in raw['models']:
                m = item['model']
                ids[stage,m['name'],m['arm']] = m['id']
                if stage=='b3':
                    require(m['stats']['parent']==ids['b2',m['name'],m['arch']+'_256'],'Wrong projection parent')
        else:
            check_scene(raw,smoke,anchors,ids,meta['device'])
        parent = sha(serialized(manifest))
        if not quiet:
            print('VERIFIED',stage,'smoke' if smoke else 'formal',parent,flush=True)
    return parent


def execute(s,through,check=False):
    if not s.smoke and through=='b4':
        from importlib.metadata import version
        require(version('cvvdp')=='0.5.7','Expected cvvdp 0.5.7')
    if check:
        if through=='b4':
            from motion020 import vdp_setup
            vdp_setup(s.device)
        discover(s)
        progress('CHECK PASSED')
        return 0
    parent = None
    for stage in STAGES[:STAGES.index(through)+1]:
        target = s.dest/stage
        if not target.exists():
            if stage=='b4':
                anchors = read(s.dest/'b1/raw.json')['discovery']['anchors']
                raw = run_scene(s,anchors)
            else:
                raw = {'discovery':discover(s)} if stage=='b1' else {}
                raw.update(models=model_cases(s,stage,cases(stage,s.smoke)))
            # Validate in a private sibling tree before a same-volume rename.
            scratch = s.path/'publish'/uuid4().hex
            for prev in STAGES[:STAGES.index(stage)]:
                for file in ('manifest.json','raw.json'):
                    save(scratch/prev/file,read(s.dest/prev/file))
            save(scratch/stage/'raw.json',raw)
            save(scratch/stage/'manifest.json',dict(stage=stage,run=s.meta,session=s.key,
                parent=parent,raw=sha(serialized(raw))))
            verify(scratch,stage,s.smoke,s.key,True)
            target.parent.mkdir(parents=True,exist_ok=True)
            (scratch/stage).rename(target)
        parent = verify(s.dest,stage,s.smoke,s.key,True)
        progress(f'VERIFIED {stage} {parent}')
    return 0
