"""Frozen EXP-026 inference path for all measurements. No shader edits."""
import copy
import numpy as np
import torch

from protocol008 import ARM, B0, pc, fit, codec as c, sha, atomic, save, digest, require
import bench26
import scene26
import shader26


def export(s,k,j,blob,head,levels):
    arm = k.split('/')[-1]
    path = fit.folder(s,k)
    fp = head.packed().numpy().tobytes()
    spec = pc.budget(s.p,arm)
    data = b''.join(blob[i] for i in j.dims)
    require((len(data),len(fp))==(spec['bc7'],spec['fp16']),'Export size')
    atomic(path/'weights.fp16',fp)
    for chain in range(2 if arm==B0 else 1):
        atomic(path/f'chain{chain}.bc7',b''.join(blob[d] for d in j.dims if d[0]==chain))
    tail = fit.m.reference_files(path/'tail',j.mat,levels,6)
    require(sum(t['size'] for t in tail)==spec['tail'],'Tail bytes')
    row = dict(**spec,key=k,identity=digest([s.train_key,k]),id=sha(data+fp),weights=sha(fp),
               source=sha(j.mat.tensor.tobytes()),tail_hash=[t['sha256'] for t in tail],
               layers=[sha(blob[d]) for d in j.dims])
    save(path/'model.json',row)
    return row


def restore(s,row):
    k = row['key']
    fresh,blocks,head = fit.restore(s,k)
    require(row==fresh and row['layers']==[sha(v) for v in blocks.values()],'Wrong model or layer hashes')
    for channel,h in zip(('tex_c','tex_n','tex_m'),row['tail_hash'],strict=True):
        require(sha((fit.folder(s,k)/'tail'/(channel+'.half')).read_bytes())==h,'Corrupt tail')
    return blocks,head


def spatial_errors(uv,pred,truth):
    """Paired 16x16 resampling statistics. No source pixels or decoder outputs in the archive."""
    idx = (uv.remainder(1.)*16).long().clamp(0,15)
    tile = (idx[:,1]*16+idx[:,0]).cpu().numpy()
    per_uv = (pred-truth).square().mean(-1).cpu().numpy()
    # Preserve the matching order for all 41 scales and the near normal percentile.
    a,b = [torch.nn.functional.normalize(x[0,:,3:6]*2-1,dim=-1,eps=1e-6) for x in (pred,truth)]
    angles = torch.rad2deg(torch.acos((a*b).sum(-1).clamp(-1,1))).cpu().numpy()
    return dict(counts=np.bincount(tile,minlength=256).tolist(),
                mse_sums=[np.bincount(tile,weights=r,minlength=256).tolist() for r in per_uv],
                angles=angles[np.argsort(tile,kind='stable')].tolist())


@torch.no_grad()
def vulkan(s,row,mat,levels):
    """One fresh process per deliverable, including the same 8 wrap probes and 41 LODs."""
    k = row['key']
    arm = k.split('/')[-1]
    path = fit.folder(s,k)
    blocks,head = restore(s,row)
    dims = fit.sizes(row['arch'],row['grid'])
    uv = fit.m.points(s.p['codec']['probes'])
    count = 41*len(uv)
    points = np.zeros((41,len(uv),4),'<f4')
    points[:,:,:2] = uv.numpy()
    points[:,:,2] = np.arange(41)[:,None]/8
    atomic(path/'points.f32',points.tobytes()+bytes(s.width*s.height*4))
    files = fit.m.model_files(path,row['arch'],row['grid'])
    packed = shader26.pack(arm,(path/'weights.fp16').read_bytes()).tobytes()
    atomic(path/'packed.f32',packed)
    shader = shader26.compute(arm,count)
    config = dict(arch=arm,packed=(path/'packed.f32').as_posix(),shader=shader)
    request = dict(points=(path/'points.f32').as_posix(),count=count,orders=[],warm=0,patterns=15,
                   chains={arm:files['chains']},arms={arm:config})
    result = s.godot(pc.HERE/'measure26.gd',path,request)
    binding = result['arms'][arm]
    require(binding['packed_sha']==sha(packed) and binding['shader_sha']==sha(shader.encode())
            and binding['spirv']==sha((path/(arm+'.spv')).read_bytes()) and not result['timings'],
            'Shader bindings')
    values = np.fromfile(path/(arm+'.f32'),'<f4').reshape(41,len(uv),9)
    phys = [c.ref.raw_to_physical_tensor(x,mat).to(s.device) for x in levels[:6]]
    uv = uv.to(s.device)
    truth = torch.stack([c.ref.sample_gt_lod(phys,uv,i/8,mat) for i in range(41)])
    ctx = mat,levels,uv,truth,None,None
    metrics = bench26.compare(arm,ctx,c.unpack(blocks,dims,s.device),head,values)
    # Retain spatial sufficient statistics on the full 4096-point holdout only.
    regions = {} if s.smoke else spatial_errors(uv,torch.from_numpy(values).to(s.device),truth)
    return dict(regions=regions,gpu=result['gpu'],binding=binding,values=sha(values.tobytes()),lods=metrics)


def replay(s,bank,caps,models):
    """One reference pair, three seed-0 outputs. Persist per-frame SSE and temporal error."""
    scene26.align(caps)
    out = {}
    for tag in ('b0','ref','short'):
        view = copy.copy(s)
        view.models = s.path/'models'/tag
        view.path = s.path/'scene'/tag
        arm = B0 if tag=='b0' else ARM
        mapping = {}
        for name in pc.MATERIALS:
            key = pc.key(0,name,arm)
            row = models[f'{tag}/0/{name}']['model']
            require(row['tail_hash']==[t['sha256'] for t in bank[name]['tail']],'Replay tail mismatch')
            mapping[key] = row
        cap = scene26.capture(view,bank,mapping,arm)
        scene26.align({**caps,tag:cap})
        slots = {}
        for shot in pc.SLOTS:
            frames = scene26.array(view,arm,shot)
            ref = scene26.array(s,'reference',shot)
            mask = scene26.array(s,'mask',shot)
            prev,ids = None,None
            slots[shot] = []
            for a,b,m in zip(frames,ref,mask,strict=True):
                new = scene26.decode_mask(m)
                row,prev = scene26.errors(a,b,new,prev,ids)
                slots[shot].append(row)
                ids = new
        out[tag] = dict(capture=cap,frames=slots)
    return out
