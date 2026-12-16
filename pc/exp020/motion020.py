"""Paired motion sequences. Exact inverse of the moving plane, never wrap the viewport."""
import base64
import hashlib
import math
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from inputs018 import check
from plan020 import photo_frames
from render020 import camera, read

JITTER = [(.5,1/3),(.25,2/3),(.75,1/9),(.125,4/9),(.625,7/9),(.375,2/9),(.875,5/9),(.0625,8/9)]


def mapping(wh,side,scene,t,prev,device):
    w,h = wh
    yy,xx = torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
    x,y = xx+.5-w/2,yy+.5-h/2
    s,r,k,u = camera(scene,t)[0]
    a,b,g,v = camera(scene,prev)[0]
    z = 1-k*y/h
    # Use unwrapped world coordinates, even when drawing a repeating texture.
    old_y = (s*r*y/z)/(a*b)
    old_z = 1/(1+g*old_y/h)
    old_x = ((s*x/z+(u-v)*side)/a)*old_z
    old_y = old_y*old_z
    mask = (old_x.abs()<=w/2-.5)&(old_y.abs()<=h/2-.5)
    return torch.stack((2*old_x/w,2*old_y/h),-1).unsqueeze(0),mask


def warp(x,grid):
    return F.grid_sample(x.permute(2,0,1)[None],grid,align_corners=False,
                         padding_mode='border')[0].permute(1,2,0)


def resolve(current,previous,grid,mask,alpha):
    if previous is None:
        return current
    history = warp(previous,grid)
    a = current.permute(2,0,1)[None]
    def peak(x):
        return F.max_pool2d(x,3,1,1)[0].permute(1,2,0)
    limited = history.clamp(-peak(-a),peak(a))
    return torch.where(mask[...,None],current.lerp(limited,alpha),current)


def to_u8(x):
    return np.rint(np.clip(x,0,1)*255).astype('u1')


def capture(name,arm,scene,i,im):
    raw = to_u8(im).tobytes()
    return dict(material=name,arm=arm,scene=scene,frame=i,
        sha256=hashlib.sha256(raw).hexdigest(),rgb8=base64.b64encode(zlib.compress(raw)).decode('ascii'))


def target_clip(reader,buf,scene,o):
    wh = o['frame_size']
    return np.stack([read(reader,buf,scene,i/(o['frames']-1),wh)[...,:3] for i in range(o['frames'])])


def vdp_setup(device):
    from importlib.metadata import version
    check(version('cvvdp')=='0.5.7','Expected cvvdp 0.5.7')
    import pycvvdp
    metric = pycvvdp.cvvdp(display_name='standard_fhd',device=torch.device(device),quiet=True)
    u = torch.linspace(0,1,96*96*3,device=device).reshape(1,96,96,3).expand(12,-1,-1,-1)
    score = predict(metric,u*.7,u,30)
    check(math.isfinite(score),'ColorVideoVDP preflight failed')
    return metric


@torch.no_grad()
def predict(metric,test,gt,fps):
    score,_ = metric.predict(test.contiguous(),gt.contiguous(),dim_order='FHWC',frames_per_second=fps)
    return float(score.item())


def db(mse):
    return -10*math.log10(max(mse,1e-12))


@torch.no_grad()
def measure(name,arm,scene,draw,buf,refs,o,metric):
    wh,frames = o['frame_size'],o['frames']
    device = o['training']['device']
    histories = {}
    errors = {}
    rows,samples = [],[]
    videos = {'off':[],'taa':[]}
    tag = dict(material=name,arm=arm,scene=scene)
    gt = torch.as_tensor(refs,device=device)
    for i in range(frames):
        t = i/(frames-1)
        grid,mask = mapping(wh,o['codec']['side'],scene,t,max(i-1,0)/(frames-1),device)
        for aa in videos:
            jitter = tuple(v-.5 for v in JITTER[i%8]) if aa=='taa' else (0.,0.)
            out = read(draw,buf,scene,t,wh,jitter)
            if aa=='off' and i in photo_frames(o,arm,scene):
                samples.append(capture(name,arm,scene,i,out[...,:3]))
            lod = out[...,3]
            y = torch.as_tensor(out[...,:3],device=device)
            if aa=='taa':
                y = resolve(y,histories.get(aa),grid,mask,o['history'])
                histories[aa] = y
            videos[aa].append(y)
            e = y-gt[i]
            mse = e.square().mean().item()
            row = dict(**tag,aa=aa,frame=i,render_mse=mse,render_psnr=db(mse),
                luminance=float((y@y.new_tensor([.2126,.7152,.0722])).mean()),
                valid=0,disoccluded=0,temporal_mse=None,temporal_p95=None,
                border_mse=None,lod_mean=float(lod.mean()),
                cross_fraction=float(((lod%2>1)&(lod<5)).mean()))
            for b in range(6):
                row['lod'+str(b)] = int((np.floor(lod)==b).sum())
            if i:
                change = e-warp(errors[aa],grid)
                kept = change[mask]
                valid = len(kept)
                check(valid>0,'No corresponding surface samples')
                row.update(valid=valid,disoccluded=mask.numel()-valid,
                    temporal_mse=kept.square().mean().item(),
                    temporal_p95=kept.abs().quantile(.95).item(),
                    border_mse=None if valid==mask.numel() else e[~mask].square().mean().item())
            errors[aa] = e
            rows.append(row)
    scores,local = [],{'reference':to_u8(refs)}
    for aa,sequence in videos.items():
        test = torch.stack(sequence)
        jod = None if metric is None else predict(metric,test,gt,o['fps'])
        scores.append(dict(**tag,aa=aa,frames=frames,fps=o['fps'],jod=jod,
                           metric='synthetic_skip' if metric is None else 'cvvdp-0.5.7'))
        local[aa] = to_u8(test.cpu().numpy())
    return rows,scores,samples,local
