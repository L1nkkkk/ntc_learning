"""Check actual deployment dimensions on the local Vulkan driver before long training."""
import numpy as np
import torch

from plan26 import HERE, atomic, budget, progress, require, sha, xr
import codec26
import fit26
import shader26
from models21 import fixture, material, model_files, points, ref, unpack
from plan018 import sizes


@torch.no_grad()
def check_dimensions(s):
    # Keep synthetic weights outside the trained-model and archive directories.
    folder = s.path/'fixture'
    uv = points(4096)
    count = 41*len(uv)
    data = np.zeros((41,len(uv),4),'<f4')
    data[:,:,:2] = uv.numpy()
    data[:,:,2] = np.arange(41)[:,None]/8
    atomic(folder/'points.f32',data.tobytes()+bytes(s.width*s.height*4))
    request = dict(arms={},chains={},count=count,points=(folder/'points.f32').as_posix(),
                   warm=0,orders=[],patterns=15)
    models = {}
    for arm in ('b0_matched','shift952','shift_xr2'):
        spec = budget(s.p,arm)
        arch,side = spec['arch'],spec['grid']
        dims = sizes(arch,side)
        payload,h,_ = fixture(arch,side,'cpu')
        if xr(arm):
            h = fit26.CrossHead(h).deployed()
        fp = h.packed().numpy().tobytes()
        path = folder/arm
        atomic(path/'weights.fp16',fp)
        for i in {d[0] for d in dims}:
            atomic(path/f'chain{i}.bc7',b''.join(payload[d] for d in dims if d[0]==i))
        request['chains'][arm] = model_files(path,arch,side)['chains']
        buf = shader26.pack(arm,fp).tobytes()
        atomic(path/'packed.f32',buf)
        request['arms'][arm] = dict(arch=arm,packed=(path/'packed.f32').as_posix(),
                                    shader=shader26.compute(arm,count))
        require(len(fp)==spec['fp16'] and sum(map(len,payload.values()))==spec['bc7'],'Fixture size')
        models[arm] = unpack(payload,dims,s.device),h.to(s.device),sha(buf)
    progress('Vulkan full-size BC7 fixtures, 41 LODs and 4096 probes per model')
    info = s.godot(HERE/'measure26.gd',folder,request)
    mat = material('fixture',np.zeros((1,1,9),'f4'))
    for arm,(grids,h,packed) in models.items():
        require(info['arms'][arm]['packed_sha']==packed and not info['timings'],'Fixture bindings')
        values = np.fromfile(folder/(arm+'.f32'),'<f4').reshape(41,len(uv),9)
        gpu = torch.from_numpy(values).to(s.device)
        ends = codec26.endpoints(arm,grids,h,uv.to(s.device))
        z = torch.stack([torch.lerp(ends[j//8],ends[min(j//8+1,5)],(j%8)/8) for j in range(41)])
        diff = (gpu-ref.apply_decoder_postprocess(z,mat)).abs().flatten(1)
        mae,p99 = float(diff.mean(1).max()),float(diff.quantile(.99,1).max())
        progress(f'Fixture {arm} max MAE={mae:.6f}, max P99={p99:.6f}')
        require(mae<=.005 and p99<=.025,'Vulkan full-size fixture failed '+arm)
