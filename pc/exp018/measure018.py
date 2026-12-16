"""Quality and bitstream evidence. Predictions are recomputed from exported bytes."""
import math

import numpy as np
import torch

from bc7_018 import signatures
from gpu018 import check_gpu
from inputs019a import check, old, ref
from optimize018 import endpoints, unpack
from plan018 import CANDIDATES, SHADER


def changes(blob, baseline):
    mode,rotation,header,ep,ix = signatures(blob)
    a,_,h,e,i = signatures(baseline)

    def count(x,y):
        return int(np.any(x!=y,axis=1).sum())

    values = {f'mode_{j}':int((mode==j).sum()) for j in range(8)}
    values.update({f'rotation_{j}':int((rotation==j).sum()) for j in range(4)})
    # Header includes mode, partition, channel rotation and selector. Report field
    # changes separately when corresponding endpoint and index widths are identical.
    same = np.all(header==h,axis=1)
    values.update(blocks=len(mode),mode_changed=int((mode!=a).sum()),header_changed=count(header,h),
                  endpoints_changed_same_header=count(ep[same],e[same]),
                  indices_changed_same_header=count(ix[same],i[same]),
                  blocks_changed=count(np.frombuffer(blob,np.uint8).reshape(-1,16),
                                       np.frombuffer(baseline,np.uint8).reshape(-1,16)))
    return values


@torch.no_grad()
def measure(gpu, mat, arch, stage, head, payload, dims, baseline, source, uv, truth, opts, tables,
            winners=None, archive=None):
    tag = dict(material=mat.name,arch=arch,stage=stage)
    fmt = stage if stage in ('float','u8') else 'bc7'
    if fmt=='bc7':
        grids = unpack(payload,dims,uv.device)
        gl,peak = check_gpu(gpu,arch,head,payload,dims,uv,opts)
    else:
        gl,peak = None,None
        grids = {}
        for k,side in dims.items():
            raw = np.frombuffer(payload[k],np.float32 if fmt=='float' else np.uint8).reshape(side,side,4)
            grids[k] = torch.from_numpy(raw.copy() if fmt=='float' else ref.uint8_to_feature_np(raw)).to(uv.device)
    records = []
    for k,n in dims.items():
        row = ref.level_record(str(k[0]),k[1],n,fmt,payload[k])
        records.append(row)
        extra = changes(payload[k],baseline[k]) if fmt=='bc7' else {}
        if winners and k in winners:
            extra.update({'from_'+name:v for name,v in zip(CANDIDATES,winners[k],strict=True)})
        tables['levels'].append(dict(**tag,**row,**extra,feature_mse=(grids[k]-source[k]).square().mean().item()))

    size = sum(x['size'] for x in records)
    packed = head.packed()
    params = packed.numel()*2
    tables['models'].append(dict(**tag,head=head.name,format=fmt,shader=SHADER[arch] if gl is not None else '',
        feature_bytes=size,params_bytes=params,ubo_bytes=16*((packed.numel()+3)//4),
        bpp=8*(size+params)/mat.width**2,payload_hash=old.grid_id(records),
        decoder_hash=ref.tensor_hash(packed),max_dispatch_error=peak))

    raw = endpoints(arch,grids,head,uv)
    pred = torch.stack([ref.apply_decoder_postprocess(torch.lerp(raw[j//8],raw[min(5,j//8+1)],(j%8)/8),mat)
                        for j in range(41)])
    check(torch.isfinite(pred).all() and (gl is None or torch.isfinite(gl).all()), 'Non-finite reconstruction')
    props = ref.get_property_slices(mat)
    for j,lod in enumerate(ref.LODS):
        p,t = pred[j],truth[j]
        m = ref.metrics_from_preds(p,t,mat,props)
        if archive and stage=='refit':
            expected = archive.scores[mat.name,arch,head.name,lod]
            check(abs(m['psnr_channel']-expected)<=opts['max_reference_db'],f'EXP-016 mismatch {tag}/{lod}')
        extra = {}
        if gl is not None:
            err = (gl[j]-p).abs()
            mae,p99 = err.mean().item(),err.quantile(.99).item()
            ref.check_error(mae,p99)
            mse = (gl[j]-t).square().mean().item()
            extra.update(gl_mae=mae,gl_p99=p99,gl_mse=mse,gl_psnr=-10*math.log10(max(mse,1e-12)))
        if j:
            delta = t-truth[j-1]
            extra.update(step_gt_mse=delta.square().mean().item(),
                         step_error_mse=(p-pred[j-1]-delta).square().mean().item())
        tables['quality'].append(dict(**tag,lod=lod,mse=m.pop('mse_channel'),psnr=m.pop('psnr_channel'),
                                      **extra,**m))
    for j in (0,2,4):
        for attr,(lo,hi) in {'all':(0,mat.num_channels),**props}.items():
            p,q,a,b = (t[:,lo:hi].double() for t in (pred[8*j],pred[8*j+8],truth[8*j],truth[8*j+8]))
            mean = (.5*((p-a)+(q-b))).square().mean().item()
            delta = ((q-p)-(b-a)).square().mean().item()
            gt = (b-a).square().mean().item()
            e = .5*((p-a).square().mean()+(q-b).square().mean()).item()
            tables['pairs'].append(dict(**tag,start=j,attribute=attr,endpoint_mse=e,mean_mse=mean,
                delta_gt=gt,delta_error=delta,residual=e-mean-.25*delta))
