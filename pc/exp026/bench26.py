"""Vulkan RD timestamps plus an independent, endpoint-by-endpoint reference decode."""
import copy
import random
import numpy as np
import torch
from plan26 import (ARMS, FOLDS, HERE, MATERIALS, PATTERNS, atomic, digest,
                    key, progress, read, require, save, sha)
import codec26
import fit26
import scene26
import shader26 as sh
from models21 import ref, unpack


def programs(seed):
    result = {a:(a,'full') for a in ARMS}
    if seed==0:
        result.update({a:(a,'full') for a in FOLDS})
        for a in sh.DIAGNOSTIC:
            for part in ('fetch','math'):
                result[a+'_'+part] = (a,part)
    return result


def schedule(p,seed):
    # Seed 1 validates all deployment paths without repeating the timing trial.
    rng = random.Random(26019)
    names = list(programs(seed))
    return [rng.sample(names,len(names)) for _ in range(p['bench']['rounds'] if seed==0 else 0)]


def mask_proxy(s):
    b = s.p['bench']
    w,h = b['width'],b['height']
    mask = scene26.decode_mask(scene26.array(s,'mask','walk')[b['mask_frame']])
    # Nearest resize of the whole frame. Background is LOD 0, neural bins clipped at 5.
    x = mask[np.arange(h)[:,None]*s.height//h,np.arange(w)[None,:]*s.width//w]
    return np.where(x>0,np.minimum(5,(x-1)%7+.5),0).astype('<f4')


def spirv(blob):
    w = np.frombuffer(blob,'<u4').tolist()
    require(len(w)>5 and w[0]==0x07230203,'SPIR-V header')
    pos,n,tex,dot,branches = 5,0,0,0,0
    while pos<len(w):
        size,code = divmod(w[pos],65536)
        require(0<size<=len(w)-pos,'SPIR-V length')
        n += 1
        tex += code==88
        dot += code==148
        branches += code in (250,251)
        pos += size
    return dict(ops=n,sample_explicit_lod=tex,dots=dot,branches=branches)


@torch.no_grad()
def compare(arm,ctx,grids,h,values):
    mat,_,uv,truth,_,_ = ctx
    require(np.isfinite(values).all() and values.min()>=-1e-5 and values.max()<=1.00001,
            'GPU probe range '+arm)
    gpu = torch.from_numpy(values).to(uv.device)
    raw = codec26.endpoints(arm,grids,h,uv)
    records = []
    for j in range(41):
        p = ref.apply_decoder_postprocess(torch.lerp(raw[j//8],raw[min(5,j//8+1)],(j%8)/8),mat)
        d = (p-gpu[j]).abs()
        mae,p99 = d.mean().item(),d.quantile(.99).item()
        require(mae<=.005 and p99<=.025,f'{arm} LOD {j/8}, MAE {mae}, P99 {p99}')
        stats = ref.metrics_from_preds(gpu[j],truth[j],mat,ref.get_property_slices(mat))
        stats['mse8'] = float((gpu[j,:,:8]-truth[j,:,:8]).double().square().mean())
        records.append(dict(lod=j/8,mae=mae,p99=p99,peak=d.max().item(),**stats))
    return records


def measure(s,models,ctx,name,seed,mask):
    path = s.path/'rd'/str(seed)/name
    b = s.p['bench']
    u = ctx[2].cpu().numpy()
    pts = np.zeros((41,len(u),4),'<f4')
    pts[:,:,:2] = u
    pts[:,:,2] = np.arange(41)[:,None]/8
    pts_file = path/'points.f32'
    count = 41*len(u)
    atomic(pts_file,pts.tobytes()+mask.tobytes())
    arms = programs(seed)
    request = dict(points=pts_file.as_posix(),count=count,chains={},arms={},orders=schedule(s.p,seed),
                   warm=b['warm'] if seed==0 else 0,patterns=len(PATTERNS))
    bound = {}
    for tag,(a,part) in arms.items():
        if a not in bound:
            bound[a] = scene26.model_input(s,models,seed,name,a)
        rec = bound[a]
        request['chains'][scene26.deployed_arm(a)] = rec['chains']
        request['arms'][tag] = dict(arch=scene26.deployed_arm(a),packed=rec['packed'],shader=sh.compute(a,count,part))
    ident = digest([s.key,request,bound,sha(pts.tobytes()),sha(mask.tobytes())])
    done = path/'verified.json'
    if done.is_file():
        cached = read(done)
        require(cached['identity']==ident and cached['hash']==digest(cached['record']),'Stale RD run')
        return cached['record']
    rd = copy.copy(s)
    rd.width,rd.height = b['width'],b['height']
    info = rd.godot(HERE/'measure26.gd',path,request)
    info.update(probes=sha(pts.tobytes()),mask=sha(mask.tobytes()),count=count,material=name,seed=seed)
    outputs = {}
    for tag,(a,part) in arms.items():
        rec = info['arms'][tag]
        binary = (path/(tag+'.spv')).read_bytes()
        require(sha(binary)==rec['spirv'] and rec['packed_sha']==bound[a]['packed_sha']
                and rec['shader_sha']==sha(request['arms'][tag]['shader'].encode()),'RD hash mismatch '+tag)
        values = np.fromfile(path/(tag+'.f32'),'<f4').reshape(41,len(u),9)
        rec.update(model=bound[a]['model_id'],gpu_values=sha(values.tobytes()),static=spirv(binary))
        if tag in ARMS:
            row,payload,h = fit26.restore(s,key(seed,name,a))
            dims = fit26.sizes(row['arch'],row['grid'])
            rec['quality'] = compare(a,ctx,unpack(payload,dims,s.device),h,values)
            outputs[tag] = values
        else:
            error = np.abs(values-outputs[scene26.deployed_arm(a)])
            rec['max_vs_model'] = float(error.max())
            require(rec['max_vs_model']<=.0001,'Probe mismatch '+tag)
    save(done,dict(identity=ident,record=info,hash=digest(info)))
    return info


def run(s,bank,models):
    mask = mask_proxy(s)
    results = {}
    for name in MATERIALS:
        ctx = fit26.context(s,bank,name)
        for seed in s.p['seeds']:
            progress(f'D {name} seed {seed} native BC7 / 41 LODs / Vulkan RD')
            results[f'{seed}/{name}'] = measure(s,models,ctx,name,seed,mask)
        del ctx
    return results
