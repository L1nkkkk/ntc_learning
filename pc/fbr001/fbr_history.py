"""Historical 1K comparison only. No model or block selection can read these scores."""
import numpy as np
import torch
import fbr_codec as c
import fbr_model as m
from fbr_model import REFS, require, SHA

N = 4096
WRAP = 128
TAGS = ('exp028','lf2_004')
POINTS = 41*(2*N+WRAP)


def probes():
    from models21 import points, stratified
    old = points(N)
    fresh = stratified(64,903017)
    seam = torch.rand(WRAP,2,generator=torch.Generator().manual_seed(903018))*3-1
    seam[:8] = old[:8]
    parts = {'exp028':old,'lf2_004':fresh,'wrap':seam}
    require({k:SHA(v.numpy().tobytes()) for k,v in parts.items()}==REFS['uv'],'historical UV mismatch')
    return {k:v.numpy() for k,v in parts.items()}


def compact(mse,normal):
    err = np.asarray(mse,dtype=float)
    require(err.shape==(41,) and np.isfinite(err).all() and (err>=0).all() and (err<=1.00001).all()
            and 0<=normal<=180,'invalid historical metrics')
    db = -10*np.log10(err.clip(1.e-12))
    return dict(l0=float(db[0]),l5=float(db[-1]),n0=float(normal),
                q35=float(db[np.arange(41)%8!=0].mean()),size=m.MAIN.chain+c.HEAD)


def versus(name,tag,observed):
    bank = REFS['materials'][name][tag]
    return {method:{k:x-ref[k] for k,x in observed.items()} for method,ref in bank.items()}


def verify(name,stats):
    require(set(stats)==set(TAGS),'missing historic comparison')
    for tag,row in stats.items():
        count = N if tag=='exp028' else N+WRAP
        require(row['scored']==N and row['probed']==count and row['uv']==REFS['uv'][tag]
                and row['wrap']==(None if tag=='exp028' else REFS['uv']['wrap']),'wrong historic points')
        q = compact(row['mse'],row['scores']['n0'])
        expected = versus(name,tag,q)
        require(set(row['scores'])==set(q) and set(row['delta'])==set(expected),'historic arms')
        for a,b in [(q,row['scores'])]+[(v,row['delta'][k]) for k,v in expected.items()]:
            require(set(a)==set(b) and all(abs(a[k]-b[k])<1e-8 for k in a),'historic scores differ')
        errors = np.asarray(row['errors'])
        require(errors.shape==((1 if tag=='exp028' else 2),41,2)
                and np.isfinite(errors).all() and (errors>=0).all()
                and (errors[...,0]<=.005).all() and (errors[...,1]<=.025).all(),'old UV readback error')


class History:
    """Prepared lazily after sealing. Keep the EXP-028 CPU and LF2 CUDA truth paths separate."""
    def __init__(self,name,mat,physical,device):
        from models21 import ref
        self.ref,self.name,self.mat = ref,name,mat
        inputs = probes()
        self.uv = {TAGS[0]:inputs[TAGS[0]],TAGS[1]:np.vstack((inputs[TAGS[1]],inputs['wrap']))}
        self.truth = {}
        pts = []
        for tag,uv in self.uv.items():
            block = np.ones((41,len(uv),4),'<f4')
            block[:,:,:2] = uv
            block[:,:,2] = np.arange(41)[:,None]/8
            pts.append(block.reshape(-1,4))
            dest = 'cpu' if tag=='exp028' else device
            t = m.tensor(uv,dest)
            phys = [m.tensor(x,dest) for x in physical[:6]]
            self.truth[tag] = torch.stack([ref.sample_gt_lod(phys,t,j/8,mat) for j in range(41)])
        self.pts = np.vstack(pts)
        require(len(self.pts)==POINTS,'bad historical probe count')

    def measure(self,out,g,w,layout):
        out = out.reshape(-1,9)
        require(len(out)==POINTS and np.isfinite(out).all() and out.min()>=-1e-6 and out.max()<=1.000001,
                'GPU postprocessing missing')
        results = {}
        for tag,uv in self.uv.items():
            n = 41*len(uv)
            pixels = out[:n].reshape(41,len(uv),9)
            out = out[n:]
            ref = m.post(c.interpolate(c.endpoints(g,w,uv,layout),np.arange(41)/8))
            errors = []
            for sl in ([slice(N)] if tag=='exp028' else [slice(N),slice(N,None)]):
                diff = np.abs(pixels[:,sl]-ref[:,sl])
                errors.append(np.stack((diff.mean((1,2)),np.percentile(diff,99,axis=(1,2))),1).tolist())
            truth = self.truth[tag][:,:N]
            pred = m.tensor(pixels[:,:N],truth.device)
            if tag=='exp028':
                mse = ((pred.numpy()-truth.numpy()).astype(float)**2).mean((1,2)).tolist()
            else:
                mse = [float((a.clamp(0,1)-b).square().mean()) for a,b in zip(pred,truth)]
            normal = self.ref.metrics_from_preds(pred[0],truth[0],self.mat,
                       self.ref.get_property_slices(self.mat))['normal_ang_p95']
            q = compact(mse,normal)
            results[tag] = dict(uv=REFS['uv'][tag],scored=N,probed=len(uv),mse=mse,scores=q,
                                wrap=None if tag=='exp028' else REFS['uv']['wrap'],
                                errors=errors,delta=versus(self.name,tag,q))
        verify(self.name,results)
        return results
