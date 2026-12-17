"""Independent source, direct BC7 and R2 exports for the fixed glTF material slots."""
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize

from plan25 import (ARM, TARGETS, assets25, atomic, budget, chain_bytes, digest,
                    file_hash, progress, read, require, save, sha)
import models21 as m
from resize017 import PROFILES, encode, feature_to_uint8_np, qat, select, train


def source(name, side):
    g = read(assets25.ASSETS/'Sponza.gltf')
    spec = g['materials'][TARGETS[name]]
    pbr = spec['pbrMetallicRoughness']
    require(spec.get('alphaMode','OPAQUE')=='OPAQUE' and not spec.get('doubleSided')
            and 'occlusionTexture' not in spec and spec['normalTexture'].get('scale',1)==1
            and pbr.get('roughnessFactor',1)==pbr.get('metallicFactor',1)==1
            and np.allclose(pbr['baseColorFactor'],[.588,.588,.588,1]),'Unexpected glTF factors')
    def pixels(t):
        require(t.get('texCoord',0)==0 and 'extensions' not in t, 'Unexpected UV')
        texture = g['textures'][t['index']]
        sampler = g['samplers'][texture['sampler']]
        require(sampler['wrapS']==sampler['wrapT']==10497, 'Expected repeat')
        with Image.open(assets25.ASSETS/g['images'][texture['source']]['uri']) as im:
            require(im.size==(1024,1024),'Unexpected dimensions')
            return np.asarray(im.convert('RGB'),dtype='f4')/255
    c = pixels(pbr['baseColorTexture'])
    normal = pixels(spec['normalTexture'])
    mr = pixels(pbr['metallicRoughnessTexture'])
    # glTF MR stores roughness in green and metalness in blue. R is NOT AO.
    raw = np.concatenate((c,normal,mr[...,1:3],np.ones_like(mr[...,:1])),axis=-1)
    mat = m.material('sponza_'+name,raw)
    x = torch.from_numpy(raw)
    x[...,3:6] = .5+.5*normalize(2*x[...,3:6]-1,dim=-1,eps=1e-6)
    while len(x)>side:
        x = m.down(x,mat)
    require(len(x)==side,'Unsupported source side')
    mat.tensor = x.numpy()
    levels = [x]
    while len(levels[-1])>1:
        levels.append(m.down(levels[-1],mat))
    return mat,levels


def direct(folder,levels):
    images = []
    for idx,name in enumerate(('tex_c','tex_n','tex_m')):
        chunks = []
        for x in levels:
            rgba = np.full((len(x),len(x),4),255,'u1')
            rgba[...,:3] = np.rint(255*np.clip(x[...,idx*3:idx*3+3].numpy(),0,1)).astype('u1')
            chunks.append(encode(rgba,'fast'))
        b = b''.join(chunks)
        path = folder/(name+'.bc7')
        atomic(path,b)
        require(len(b)==chain_bytes(len(levels[0])), 'Direct BC7 size')
        images.append(dict(name=name,file=path.as_posix(),side=len(levels[0]),size=len(b),sha256=sha(b)))
    return images


def controls(s):
    bank = {}
    for name in TARGETS:
        progress('Preparing reference, tail and BC7 for '+name)
        mat,levels = source(name,s.p['side'])
        folder = s.path/'controls'/name
        bank[name] = dict(source=sha(mat.tensor.tobytes()),
                          reference=m.reference_files(folder/'reference',mat,levels,0),
                          tail=m.reference_files(folder/'tail',mat,levels,6),
                          bc7=direct(folder/'bc7',levels))
    return bank


def portable(bank):
    return {n:{k:([dict((a,b) for a,b in img.items() if a!='file') for img in v]
                  if k!='source' else v) for k,v in spec.items()} for n,spec in bank.items()}


def fit(s,name,arm,ctx,folder):
    arch,grid = ARM[arm],s.p['grids'][arm]
    side = s.p['side']
    mat,_,_,_,pool,selection = ctx
    params = budget(side,arch,grid)
    ident = digest([s.key,name,arm])
    if (folder/'model.json').is_file():
        row = m.restore(folder,'cpu')[2]
        require(row['session']==s.key and row['identity']==ident and
                all(row[k]==v for k,v in params.items()), 'Unrelated model in cache')
        return row
    progress(f'{name}/{arm} joint R2, grid={grid}')
    session = SimpleNamespace(key=ident,device=s.device,p=dict(s.p,grids={arch:grid}))
    joint = s.Joint(session,{'mat':mat},arch,'R')
    joint.train_to(folder/'state',s.p['knots'][-1],lambda model:None)
    require(joint.step==s.p['knots'][-1] and len(joint.trace)==4, 'Incomplete joint trajectory')
    dims = joint.dims
    h = joint.model.head.deployed()
    stats = dict(step=joint.step,common=joint.common_hash,indices=joint.index_hash,
                 initial=joint.initial,train_s=joint.trace[-1]['seconds'],
                 loss=[x['loss'] for x in joint.trace],lr=joint.trace[-1]['lr'])
    stamp = time.monotonic()
    arrays = {k:feature_to_uint8_np(x.detach().cpu().numpy())
              for k,x in zip(dims,joint.model.grids,strict=True)}
    del joint
    bank = {p:{k:encode(x,p) for k,x in arrays.items()} for p in PROFILES}
    opts = s.p['codec']
    bank['qat_all'] = qat(arch,mat,h,bank['fast'],dims,pool,opts)
    progress(f'{name}/{arm} BC7 block selection and locked refit')
    chosen,pre,post = select(arch,mat,h,bank,dims,selection)
    payload,h,result = train('fit_pick',arch,mat,h,chosen,dims,pool,opts)
    fp = h.packed().numpy().tobytes()
    blob = b''.join(payload[k] for k in dims)
    require((len(blob),len(fp))==(params['bc7'],params['fp16']), 'Deployment bytes')
    atomic(folder/'weights.fp16',fp)
    for i in range(2 if arch=='B0' else 1):
        atomic(folder/f'chain{i}.bc7',b''.join(payload[k] for k in dims if k[0]==i))
    levels = [m.ref.level_record(str(i),j,n,'bc7',payload[i,j]) for (i,j),n in dims.items()]
    stats.update(select=[pre,post],refit=[result['before'],result['after']],codec_s=time.monotonic()-stamp)
    row = dict(session=s.key,name=name,arm=arm,side=side,identity=ident,stats=stats,
               levels=levels,weights=sha(fp),id=sha(blob+fp),**params)
    save(folder/'model.json',row)
    return m.restore(folder,'cpu')[2]


def train_models(s,bank):
    results = {}
    side = s.p['side']
    for name in TARGETS:
        mat,levels = source(name,side)
        require(sha(mat.tensor.tobytes())==bank[name]['source'], 'Different training source')
        ctx = (mat,levels,*m.samples(mat,levels,s.p['codec'],s.device))
        for arm in ARM:
            folder = m.model_path(s,'models',name,side,arm)
            row = fit(s,name,arm,ctx,folder)
            progress(f'{name}/{arm} validate BC7 readback and 41 Vulkan LODs')
            record = m.evaluate(s,'models',name,side,arm,ctx)
            require(record['model']==row, 'Stale probe result')
            pred = np.fromfile(folder/'values.f32','<f4').reshape(41,-1,9)
            require(sha(pred.tobytes())==record['gpu_values'], 'Changed probe bytes')
            err = pred.astype('f8')-ctx[3].cpu().numpy()
            for q,e in zip(record['quality'],err,strict=True):
                # Keep AO in the historical metric. Also measure just the eight stored channels.
                q['mse8'] = float(np.mean(e[...,:8]**2))
                q['psnr8'] = float(-10*np.log10(max(q['mse8'],1e-12)))
            results[name+'/'+arm] = record
        del ctx,mat,levels
    return results


def bindings(s,bank,mode,models):
    records = []
    for name,idx in TARGETS.items():
        side = s.p['side']
        item = dict(name=name,index=idx,resolution=side,normal_scale=1,metallic=1,roughness=1)
        if mode!='mask':
            item['images'] = bank[name]['tail' if mode in ARM else mode]
            for img in item['images']:
                require(file_hash(Path(img['file']))==img['sha256'], 'Stale image '+name)
        if mode in ARM:
            model = models[name+'/'+mode]['model']
            folder = m.model_path(s,'models',name,side,mode)
            require(m.restore(folder,'cpu')[2]==model, 'Stale model at render')
            item.update(m.model_files(folder,model['arch'],model['grid']),model_id=model['id'])
            require(sum(i['size'] for i in item['images'])==model['tail'], 'Mismatched tail')
        records.append(item)
    return records
