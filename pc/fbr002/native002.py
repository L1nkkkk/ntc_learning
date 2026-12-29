"""Raw + GPU-post probes in one dispatch, using the original FBR-001 shader."""
from dabc import *
import fbr_gpu as gpu
import fbr_history as history


def check_post(out,ref,ix):
    y=out.reshape(-1,len(ix),9)
    require(y.shape[0]==len(ref)+1 and np.isfinite(y).all() and y.min()>=-1e-6
        and y.max()<=1.000001,'invalid post output')
    n=np.linalg.norm(2*y[...,3:6]-1,axis=-1)
    require(np.min(n)>.999 and np.max(n)<1.001,'invalid decoded normal')
    mixed=float(abs(y[-1]-y[ix,np.arange(len(ix))]).max())
    require(mixed<1.e-4,'native mixed-lane mismatch')
    result=dict(native_mixed=mixed)
    for tag,sl in [('regular',slice(None,256)),('wrap',slice(256,None))]:
        # Never normalize the GPU output a second time.
        d=np.abs(y[:-1,sl]-m.post(ref[:,sl]))
        z=np.column_stack((d.mean((1,2)),np.percentile(d,99,axis=(1,2)),d.max((1,2))))
        require(np.max(z[:,0])<=.005 and np.max(z[:,1])<=.025,'GPU post '+tag)
        result['native_'+tag]=z.tolist()
    return result


def lengths(out):
    v=out.reshape(-1,9)
    n=np.linalg.norm(v[:,3:6]*2-1,axis=1)
    lo,hi=float(n.min()),float(n.max())
    require(.999<lo<=hi<1.001,'degenerate or non-unit GPU normal')
    return [lo,hi]


class Both:
    def __init__(self,hist):
        self.hist=hist
        uv,lods,p,ix=gpu.inputs(L)
        p[:,3]=1
        self.pts=np.vstack((p,hist.pts))

    def measure(self,out,g,w,layout):
        uv,lods,p,ix=gpu.inputs(layout)
        ref=c.interpolate(c.endpoints(g,w,uv,layout),lods)
        n=len(p)*9
        return dict(normal_range=lengths(out),history=self.hist.measure(out[n:],g,w,layout),**check_post(out[:n],ref,ix))


def run(exe,folder,payload,production,hist):
    info=gpu.run(exe,folder,payload,production,L,Both(hist))
    info.update(info.pop('historical'))
    return info


def verify(name,info,fingerprint,formal=True):
    lo,hi=info['normal_range']
    require(.999<lo<=hi<1.001,'GPU normal range')
    dev=info['device']
    uv,lods,pts,ix=gpu.inputs(L)
    require(info['lods']==lods.tolist() and info['byte_sha']==fingerprint and
        info['shader']==SHA(gpu.shader(L).encode()) and dev['fp32_bytes']==336
        and dev['layout']==[[1024,11,L.chain]] and dev['probes']==PLAN['gpu']['readback_per_payload']
        and dev['driver'].lower()=='vulkan' and dev['method']=='forward_plus'
        and (not formal or '5060 ti' in dev['gpu'].lower()),'probe identity')
    require(0<=info['mixed_max']<1e-4 and 0<=info['native_mixed']<1e-4,'mixed')
    for tag in ('regular','wrap'):
        for mode in ('raw','native','post'):
            z=np.array(info[mode+'_'+tag])
            require(z.shape==(len(lods),3) and np.isfinite(z).all() and z.min()>=0 and
                    z[:,0].max()<=.005 and z[:,1].max()<=.025,'GPU bounds')
    history.verify(name,info['history'])
