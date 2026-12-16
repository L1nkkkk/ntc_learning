"""Nine real TPS channels. New training, scalable projection and Vulkan control points."""
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

import resize017
from bc7_018 import encode
from common21 import MATS, atomic, progress, read, require, save, sha
from inputs018 import ref, stratified
from inputs020 import partition, unpack_head
from models016 import Head
from ntc_lab.data.pbr import MaterialSet, MapSpec
from ntc_lab.exp008_infra import physical_to_raw_tensor
from ntc_lab.models.fntc import feature_to_uint8_np
from optimize018 import endpoints, train, unpack
from plan018 import ARCH, sizes
from shader21 import compute


def material(name,tensor):
    props = [('albedo',0,3),('normal',3,3),('roughness',6,1),('metalness',7,1),('ao',8,1)]
    maps = [MapSpec(k,k,i,n,'sRGB' if not i else 'Linear') for k,i,n in props]
    return MaterialSet(name,'TPS','local',name,'see upstream LICENSE.md','',tensor,maps,
                       'R G B NX NY NZ Rough Metal AO'.split())


def down(raw,mat):
    # Box filter in physical space, with unit normals at every level.
    n = len(raw)//2
    x = ref.raw_to_physical_tensor(raw,mat).reshape(n,2,n,2,9).mean((1,3))
    return physical_to_raw_tensor(x,mat)


def load_tps(s,name,side):
    spec = next(m for m in MATS if m['name']==name)
    n = 128 if s.smoke else spec['side']
    require(n>=side and side>=64 and not side & (side-1),'No upscaling or stretching')
    if s.smoke:
        yy,xx = np.mgrid[:n,:n]
        raw = np.stack([.45+.22*np.sin(xx*.5+yy*.1+i) for i in range(9)],axis=-1).astype('f4')
        raw[...,5] = .95
    else:
        raw = np.empty((n,n,9),'f4')
        for i,p in enumerate(spec['maps']):
            with Image.open(s.project/p) as im:
                b = np.asarray(im.convert('RGB'))
                raw[...,3*i:3*i+3] = b if i!=2 else b[...,[1,2,0]]
        raw *= 1/255
    mat = material(name,raw)
    x = torch.from_numpy(raw)
    x[...,3:6] = .5+.5*F.normalize(2*x[...,3:6]-1,dim=-1,eps=1e-6)
    while len(x)>side:
        x = down(x,mat)
    mat.tensor = x.numpy()
    levels = [x]
    while len(levels[-1])>1:
        levels.append(down(levels[-1],mat))
    return mat,levels


def points(count):
    uv = stratified(64,21014) if count==4096 else torch.rand(count,2,generator=torch.Generator().manual_seed(21014))
    uv[:8] = torch.tensor([[0,0],[1,1],[-.01,1.01],[1.001,-.001],[.5,0],[0,.5],[.25,1.25],[-1.5,.5]])
    return uv


def samples(mat,levels,opts,device):
    uv = points(opts['probes'])
    seen = set(map(tuple,uv.tolist()))
    # Only the first six levels enter this objective.
    phys = [ref.raw_to_physical_tensor(x,mat).to(device) for x in levels[:6]]
    def data(key):
        seed = ref.protocol_uv_seed(mat.name,opts[key+'_seed'],'exp018-'+key)
        x = stratified(opts[key+'_side'],seed)
        ids = set(map(tuple,x.tolist()))
        require(len(ids)==len(x) and seen.isdisjoint(ids),'Probe overlap')
        seen.update(ids)
        x = x.to(device)
        return x,torch.stack([ref.sample_gt_lod(phys,x,i/2,mat) for i in range(11)])
    fit,selection = data('train'),data('select')
    uv = uv.to(device)
    truth = torch.stack([ref.sample_gt_lod(phys,uv,j/8,mat) for j in range(41)])
    return uv,truth,fit,selection


@torch.no_grad()
def fixture(arch,side,device):
    rng = np.random.default_rng(2101)
    h = Head(ARCH[arch],9)
    for p in h.parameters():
        p.copy_(torch.tensor(rng.uniform(-.21,.21,tuple(p.shape))))
    h.b.add_(.46)
    h.b[...,5] = .94
    blobs = {k:encode(rng.integers(35,220,(n,n,4),dtype=np.uint8),'fast')
             for k,n in sizes(arch,side).items()}
    return blobs,h.deployed().to(device),dict(origin='synthetic')


def ridge(a):
    # Tiny matrix factorization only. The rows of a map features to observations.
    x = a.double()
    eye = torch.eye(len(x),device=x.device,dtype=x.dtype)
    return torch.linalg.solve(x@x.T+.0005*eye,x).T.float()


@torch.no_grad()
def project(arch,h,levels):
    """Invert each endpoint pair. Coarse-grid readout at fine texels is approximated by nearest.
    Actual hardware interpolation is used for the later loss, refit and all measurements.
    """
    device = h.W.device
    grids = {}
    def compress(k,x):
        grids[k] = encode(feature_to_uint8_np(x.cpu().numpy()),'fast')

    for j in (range(0,6,2) if arch=='G2' else (0,)):
        # Four fine texels, one lower texel. G2 shares both halves; B0 shares only the second.
        width = 20 if arch=='G2' else 24
        def obs(z):
            hi = z[:,:16].reshape(-1,4,4)
            lo = z[:,16:20]
            a = h(torch.cat([hi,lo[:,None].expand(-1,4,4)],-1),j).flatten(1)
            b = h(torch.cat([hi.mean(1) if arch=='G2' else z[:,20:],lo],-1),j+1)
            return torch.cat([a,2*b],1)
        bias = obs(torch.zeros(1,width,device=device))
        inverse = ridge(obs(torch.eye(width,device=device))-bias)
        n = len(levels[j+1])
        high = torch.empty(2*n,2*n,4)
        low,extra = torch.empty(n,n,4),torch.empty(n,n,4)
        for i in range(0,n,64):
            end = min(i+64,n)
            a = levels[j][2*i:2*end].reshape(-1,2,n,2,9).transpose(1,2).reshape(-1,36)
            b = levels[j+1][i:end].reshape(-1,9)
            fitted = ((torch.cat([a,2*b],1).to(device)-bias)@inverse).cpu()
            high[2*i:2*end] = fitted[:,:16].reshape(-1,n,2,2,4).transpose(1,2).reshape(-1,2*n,4)
            low[i:end] = fitted[:,16:20].reshape(-1,n,4)
            if arch=='B0':
                extra[i:end] = fitted[:,20:].reshape(-1,n,4)
        compress((0,j),high)
        if arch=='G2':
            compress((0,j+1),low)
        else:
            compress((1,0),low)
            compress((0,1),extra)
    if arch=='B0':
        inv = ridge(h.W[0].T)
        for j in range(2,6):
            z = (levels[j].to(device)-h.b[0])@inv
            compress((0,j),z[...,:4])
            compress((1,j-1),z[...,4:])
    for k,n in sizes(arch,len(levels[0])).items():
        if k not in grids:
            require(sum(k)>5,'Unfilled active level')
            grids[k] = encode(np.full((n,n,4),128,'u1'),'fast')
    return grids


def reference_files(folder,mat,levels,start):
    # Linear-light RGBA16F, tangent normals encoded in [0,1], R/M/A.
    folder.mkdir(parents=True,exist_ok=True)
    out = []
    for i,name in enumerate(['tex_c','tex_n','tex_m']):
        dst = folder/(name+'.half')
        tmp = dst.with_suffix('.part')
        with tmp.open('wb') as stream:
            for raw in levels[start:]:
                pix = np.ones((*raw.shape[:2],4),dtype='<f2')
                for row in range(0,len(raw),256):
                    x = raw[row:row+256,:,3*i:3*i+3]
                    if i==0:
                        x = torch.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
                    pix[row:row+256,:,:3] = x.numpy()
                pix.tofile(stream)
        tmp.replace(dst)
        out.append(dict(name=name,file=dst.as_posix(),side=len(levels[start]),size=dst.stat().st_size,
                        sha256=sha(dst.read_bytes())))
    save(folder/'images.json',out)
    return out


def model_path(s,stage,name,side,arm):
    return s.path/stage/name/str(side)/arm


def model_files(folder,arch,side):
    return dict(weights=(folder/'weights.fp16').as_posix(),chains=[
        dict(file=(folder/f'chain{i}.bc7').as_posix(),side=side>>i,mips=side.bit_length()-i)
        for i in range(2 if arch=='B0' else 1)])


def restore(folder,device):
    row = read(folder/'model.json')
    arch,side = row['arch'],row['grid']
    files = model_files(folder,arch,side)
    blob = b''.join(open_bytes(c['file']) for c in files['chains'])
    weights = open_bytes(files['weights'])
    require(sha(blob+weights)==row['id'],'Damaged cache '+str(folder))
    return partition(blob,sizes(arch,side)),unpack_head(weights,arch,9,device),row


def open_bytes(path):
    with open(path,'rb') as f:
        return f.read()


def fit_or_restore(s,stage,name,side,arm,context):
    folder = model_path(s,stage,name,side,arm)
    arch = arm[:2]
    grid = s.opts['arms'][arm][1] if stage=='b2' else int(arm[3:])
    if (folder/'model.json').exists():
        payload,h,row = restore(folder,s.device)
        require(row['session']==s.key and (row['stage'],row['name'],row['side'],row['arm'])==
                (stage,name,side,arm),'Stale model identity')
        return payload,h,row
    start = time.monotonic()
    dims = sizes(arch,grid)
    if stage=='b1':
        payload,h,stats = fixture(arch,grid,s.device)
    else:
        mat,levels,_,_,fit,selection = context
        if stage=='b2':
            payload,h,stats = resize017.fit(mat,arm,s.opts,fit,selection,folder,s.key)
            stats.update(origin='joint')
        else:
            src = model_path(s,'b2',name,64 if s.smoke else 256,arch+'_256')
            _,h,base = restore(src,s.device)
            raw = project(arch,h,levels)
            payload,h,stats = train('fit_pick',arch,mat,h,raw,dims,fit,s.opts['codec'])
            stats.update(origin='projection',parent=base['id'])
    files = model_files(folder,arch,grid)
    fp = h.packed().numpy().tobytes()
    atomic(folder/'weights.fp16',fp)
    for i in range(len(files['chains'])):
        atomic(folder/f'chain{i}.bc7',b''.join(payload[k] for k in dims if k[0]==i))
    detail = [ref.level_record(str(i),j,n,'bc7',payload[i,j]) for (i,j),n in dims.items()]
    blob = b''.join(payload[k] for k in dims)
    row = dict(session=s.key,stage=stage,name=name,side=side,arm=arm,arch=arch,grid=grid,stats=stats,
               levels=detail,bc7=len(blob),fp16=len(fp),id=sha(blob+fp),elapsed_s=time.monotonic()-start,
               tail=0 if stage=='b1' else 24*sum((side>>j)**2 for j in range(6,side.bit_length())))
    save(folder/'model.json',row)
    return restore(folder,s.device)


@torch.no_grad()
def evaluate(s,stage,name,side,arm,context):
    folder = model_path(s,stage,name,side,arm)
    payload,h,row = fit_or_restore(s,stage,name,side,arm,context) if stage=='b1' else restore(folder,s.device)
    done = folder/'validated.json'
    if done.exists():
        prior = read(done)
        require(prior['model']==row and row['session']==s.key,'Different cached evaluation')
        return prior
    arch,grid = row['arch'],row['grid']
    if stage=='b1':
        mat,uv,truth = material(name,np.empty((1,1,9),'f4')),points(s.opts['codec']['probes']).to(s.device),None
    else:
        mat,_,uv,truth,_,_ = context
    pts = np.zeros((41,len(uv),4),'<f4')
    pts[:,:,:2] = uv.cpu().numpy()
    pts[:,:,2] = np.arange(41)[:,None]/8
    atomic(folder/'probes.f32',pts.tobytes())
    info = s.godot('probe.gd',folder,dict(**model_files(folder,arch,grid),
        points=(folder/'probes.f32').as_posix(),shader=compute(arch)))
    values = np.fromfile(folder/'values.f32','<f4').reshape(41,len(uv),9)
    require(np.isfinite(values).all() and values.min()>=-1e-5 and values.max()<=1.00001,'Invalid decoded values')
    gpu = torch.from_numpy(values).to(s.device)
    raw = endpoints(arch,unpack(payload,sizes(arch,grid),s.device),h,uv)
    records = []
    for j in range(41):
        p = ref.apply_decoder_postprocess(torch.lerp(raw[j//8],raw[min(5,j//8+1)],(j%8)/8),mat)
        d = (p-gpu[j]).abs()
        mae,p99 = d.mean().item(),d.quantile(.99).item()
        ref.check_error(mae,p99)
        metrics = {} if truth is None else ref.metrics_from_preds(gpu[j],truth[j],mat,ref.get_property_slices(mat))
        records.append(dict(lod=j/8,mae=mae,p99=p99,peak=d.max().item(),**metrics))
    result = dict(model=row,rd=info,quality=records,probes=sha(pts.tobytes()),gpu_values=sha(values.tobytes()))
    save(done,result)
    return result


def model_cases(s,stage,tasks):
    rows = []
    context = last = None
    for index,(name,side,arm) in enumerate(tasks,1):
        progress(f'{stage} {index}/{len(tasks)} {name}/{side}/{arm}')
        if stage!='b1':
            if last!=(name,side):
                context = None
                mat,levels = load_tps(s,name,side)
                context = (mat,levels,*samples(mat,levels,s.opts['codec'],s.device))
                last = name,side
            fit_or_restore(s,stage,name,side,arm,context)
        rows.append(evaluate(s,stage,name,side,arm,context))
    return rows
