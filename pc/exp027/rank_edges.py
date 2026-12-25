"""Offline bridge screening for Shift XR2 BC7, independently for 01 / 23 / 45.
All errors are against the original deployed model in CPU arithmetic, not GT.
No model modifications. No GPU timing. See README.md for derivation and limits.
"""
from pathlib import Path
from hashlib import sha256
import argparse, json, os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np

PAIRS = ((0,1),(0,1),(2,1),(2,3),(4,3),(4,5))
GROUPS = ((0,), (1,2), (3,4), (5,))
EDGES = (0,2,4)

def require(ok, message):
    if not ok:
        raise ValueError(message)

def unpack(bits):
    v=np.frombuffer(bits,'<f2').astype('f4')
    require(len(v)==410 and np.isfinite(v).all(),'expected 410 finite XR2 halves')
    w,b,a,u,c=[t.reshape(s) for t,s in zip(
        np.split(v,[288,324,356,392]),[(4,9,8),(4,9),(2,2,8),(2,9,2),(2,9)])]
    d=u[:,:,0:1]*a[:,0:1]+u[:,:,1:2]*a[:,1:2]
    out=[]
    for j in range(6):
        g=(j+1)//2
        W,B=w[g],b[g]
        if j not in (0,5):
            s=-.5 if j%2 else .5
            W=W+s*d[g-1]
            B=B+s*c[g-1]
        out.append(np.column_stack((W,B)))
    return np.array(out,dtype=float)

def read_model(folder):
    import texture2ddecoder
    meta=json.loads((folder/'model.json').read_text(encoding='utf8'))
    require(str(meta['key']).split('/')[-1]=='shift_xr2','expected a shift_xr2 key')
    bits=(folder/'weights.fp16').read_bytes()
    require(sha256(bits).hexdigest()==meta['weights'],'weights hash')
    chain=(folder/'chain0.bc7').read_bytes()
    require(len(chain)==meta['bc7'],'chain bytes')
    n=int(meta['grid'])
    require(n>=32 and len(meta['layers'])>=6,'need F0...F5')
    layers=[]
    start=0
    for j in range(6):
        size=n>>j
        count=16*((size+3)//4)**2
        blob=chain[start:start+count]
        require(sha256(blob).hexdigest()==meta['layers'][j],f'F{j} hash')
        pixels=texture2ddecoder.decode_bc7(blob,size,size)
        f=np.frombuffer(pixels,dtype=np.uint8).reshape(size,size,4)[:,:,[2,1,0,3]]
        layers.append((f.astype(np.float32)-127.5)/256.)
        start+=count
    return meta,unpack(bits),layers

def sample(layers,seed,n):
    uv=np.random.default_rng(seed).random((n,2))
    def bilinear(f):
        m=len(f)
        p=uv*m-.5
        ij=np.floor(p).astype(int)
        t=p-ij
        return sum(f[(ij[:,1]+j)%m,(ij[:,0]+i)%m] *
                   (((1-t[:,0]) if i==0 else t[:,0])*((1-t[:,1]) if j==0 else t[:,1]))[:,None]
                   for j in range(2) for i in range(2))
    return [bilinear(f) for f in layers]

def inputs(features):
    one=np.ones((len(features[0]),1))
    return np.array([np.hstack((features[i],features[j],one)) for i,j in PAIRS])

def post(y):
    out=np.clip(y,0.,1.)
    n=2*out[:,3:6]-1
    n/=np.maximum(1e-6,np.linalg.norm(n,axis=1,keepdims=True))
    out[:,3:6]=.5+.5*n
    return out

def endpoint(z,h):
    return z@h.transpose(0,2,1)

def interpolate(y,step):
    i=min(step//8,4)
    t=step/8-i
    return (1-t)*y[i]+t*y[i+1]

def mix_weights():
    return np.maximum(0,1-np.abs(np.arange(41)[:,None]/8-np.arange(6)))

def moments(z):
    # Sum over all 41 LODs and calibration UVs without building a 41*N design matrix.
    mix=mix_weights()
    gram=mix.T@mix/(41*z.shape[1])
    out=np.zeros((6,6,9,9))
    for i,j in zip(*np.nonzero(gram)):
        out[i,j]=gram[i,j]*(z[i].T@z[j])
    return out

def cov_factor(G,L,R,mode):
    block=lambda a,b:G[np.ix_(a,b)].sum(axis=(0,1))
    ll,rr,lr=block(L,L),block(R,R),block(L,R)
    if mode=='hold_left':
        k=np.zeros((9,9));s=rr
    elif mode=='hold_right':
        k=np.eye(9);s=ll
    elif mode=='fit_both':
        k=(rr+lr.T)@np.linalg.pinv(ll+rr+lr+lr.T,rcond=1.e-12,hermitian=True)
        s=rr-k@(rr+lr)
    else:
        raise ValueError(mode)
    return k,(s+s.T)/2

def factor(q,s):
    # Optimal free bias under the second moment of residual augmented inputs.
    require(s[-1,-1]>1.e-12,'degenerate bias moment')
    mu=s[:8,8]/s[8,8]
    g=s[:8,:8]-np.outer(mu,s[8,:8])
    ev,basis=np.linalg.eigh((g+g.T)/2)
    require(ev.min()>-1.e-8,'expected PSD moment')
    root=(basis*np.sqrt(np.maximum(ev,0)))@basis.T
    # Restrict left singular vectors to the true column space plus an
    # orthonormal completion. This keeps rank-8 exact for singular inputs.
    Q,T=np.linalg.qr(q[:,:8],mode="reduced")
    u,sv,_=np.linalg.svd(T@root,full_matrices=False)
    return mu,Q@u,sv

def approx(h,edge,rank,mode,G):
    gi=EDGES.index(edge)
    L,R=GROUPS[gi],GROUPS[gi+1]
    q=h[edge+1]-h[edge]
    k,s=cov_factor(G,L,R,mode)
    mu,u,sv=factor(q,s)
    ur=u[:,:rank]
    wc=ur@(ur.T@q[:,:8])
    bc=q[:,8]+(q[:,:8]-wc)@mu
    qr=np.column_stack((wc,bc))
    e=q-qr
    d=e@k
    out=h.copy()
    out[list(L)]+=d
    out[list(R)]+=d-e
    require(np.max(abs(out[edge+1]-out[edge]-qr))<1e-9,'bridge difference')
    for j in (1,3):
        require(np.max(abs((out[j+1]-out[j])-(h[j+1]-h[j])))<1e-9,'existing pair changed')
    actual=np.einsum('iaj,ikjl,kal->',out-h,G,out-h)
    optimum=float(sv[rank:]@sv[rank:])
    require(abs(actual-optimum)<1e-8*max(1,abs(optimum)),'linear fit identity')
    if rank==8:require(np.max(abs(out-h))<1e-7,'rank 8 roundtrip')
    return out,sv,actual/9

def uniform_core_error(features,h):
    # One implementation for j=1,2,3,4. Basis and delta columns swap on odd j.
    y=endpoint(inputs(features),h)
    err=0.
    for j in range(1,5):
        p=[4,5,6,7,0,1,2,3,8] if j%2 else list(range(9))
        main=h[j][:,p];delta=(h[j+1]-h[j])[:,p]
        c,x,r=features[j],features[j-1],features[j+1]
        one=np.ones((len(c),1))
        right=np.column_stack((c,r,one))
        for t in (0.,.125,.5,.875,1.):
            v=np.column_stack((c,(1-t)*x+t*r,one))
            fast=v@main.T+t*(right@delta.T)
            err=max(err,float(abs(fast-((1-t)*y[j]+t*y[j+1])).max()))
    require(err<1e-8,'column permutation or affine mismatch')
    return err

def measure(y,yn):
    curve=[];peaks=[];normal=[]
    for step in range(41):
        a=post(interpolate(y,step));b=post(interpolate(yn,step))
        curve.append(float(((a-b)**2).mean()))
        if step%4==0:
            peaks.append(float(np.quantile(np.abs(a-b),.99)))
            u=a[:,3:6]-b[:,3:6]
            angle=np.degrees(2*np.arcsin(np.clip(np.linalg.norm(u,axis=1),0,1)))
            normal.append(float(np.quantile(angle,.95)))
    return {'rms_all41':float(np.sqrt(np.mean(curve))),
            'p99_half_step':peaks,'normal_deg_p95_half_step':normal,
            'rms_span':[float(np.sqrt(np.mean(curve[j*8+1:(j+1)*8]))) for j in range(5)]}

def screen(h,layers,fit_n=16384,eval_n=4096,ranks=(1,2,3,4,8)):
    fit=inputs(sample(layers,17003,fit_n))
    ff=sample(layers,27003,eval_n)
    x=inputs(ff);y=endpoint(x,h)
    G=moments(fit)
    info={'uniform_core_max_abs':uniform_core_error(ff,h),'edges':{}}
    for i in EDGES:
        delta=h[i+1]-h[i]
        xr=fit[i+1]
        q={'singular_raw':np.linalg.svd(delta[:,:8],compute_uv=False).tolist(),
           'singular_right_input':factor(delta,xr.T@xr/fit_n)[2].tolist(),'candidates':[]}
        for mode in ('hold_left','hold_right','fit_both'):
            for rank in ranks:
                model,_,mse=approx(h,i,rank,mode,G)
                yn=endpoint(x,model)
                # If only interval i were changed, rejoining the old shader could jump.
                jump=[]
                for j in (i,i+1):
                    jump.append(None if j in (0,5) else float(np.quantile(abs(post(y[j])-post(yn[j])),.99)))
                row={'mode':mode,'rank':rank,'fit_linear_mse':mse,
                     'unsafe_if_only_one_interval_changed_p99':jump,
                     'uniform_core_max_abs':uniform_core_error([f[:64] for f in ff],model)}
                row.update(measure(y,yn))
                if rank==8:require(row['rms_all41']<1.e-8,'rank 8 output')
                q['candidates'].append(row)
        info['edges'][f'{i}{i+1}']=q
    return info

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model',nargs='+',type=Path)
    ap.add_argument('--fit',type=int,default=16384)
    ap.add_argument('--eval',type=int,default=4096)
    args=ap.parse_args()
    require(min(args.fit,args.eval)>=128,'need at least 128 samples')
    records=[]
    for model in args.model:
        meta,h,layers=read_model(model)
        records.append({'model':meta['key'],'grid':meta['grid'],'weights':meta['weights'],
                        'source':meta.get('source'),'fit_n':args.fit,'eval_n':args.eval,
                        'result':screen(h,layers,args.fit,args.eval)})
    print(json.dumps({'type':'CPU sensitivity to original XR2, not ground truth or GPU timing',
                      'models':records},indent=2,allow_nan=False))
