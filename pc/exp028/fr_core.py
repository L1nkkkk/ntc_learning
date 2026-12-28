"""FR topology and independent CPU checks. No modification to the LF2 modules."""
from itertools import product
import numpy as np

PAIRS=((0,1),(2,1),(2,3),(4,3),(4,5),(6,5))
ACTIVE=tuple(sorted({x for p in PAIRS for x in p}))
MENU=('PT','PF','PQ','PQ','PQ','PQ','PQ')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def choose(terms,near,near_weight,guard):
    """Each terms[i] maps the three letters for levels i,i+1,i+2 to 7-interior mean dB.
    near maps the two letters for F0,F1 to (LOD0 PSNR, normal P95 degrees).
    Use the parent LF2 recipe's weight and two guard values. Audit all 128 paths.
    """
    def words(menu):
        return [''.join(w) for w in product(*menu)]
    require(len(terms)==5 and set(near)==set(words(MENU[:2])),'Missing data')
    for k,t in enumerate(terms):
        require(set(t)==set(words(MENU[k:k+3])) and np.isfinite(list(t.values())).all(),'Bad edge '+str(k))
    require(np.isfinite(list(near.values())).all() and min(guard)>=0,'Bad guard')
    ref=near['PP']
    def accept(w):
        q,a=near[w[:2]]
        return ref[0]-q<=guard[0] and a-ref[1]<=guard[1]
    def score(w):
        return near_weight*near[w[:2]][0]+sum(t[w[k:k+3]] for k,t in enumerate(terms))/5
    feasible=[w for w in words(MENU) if accept(w)]
    win=max(feasible,key=score)
    return dict(choice=win,best=score(win),baseline=score('P'*7),allowed=len(feasible),paths=128)


def endpoints(features,W,bias):
    return np.stack([np.concatenate((features[a],features[b]),-1)@W.T+bias[i] for i,(a,b) in enumerate(PAIRS)])


def post(y):
    y=np.clip(y,0.,1.)
    n=2*y[...,3:6]-1
    y[...,3:6]=.5+.5*n/np.maximum(1.e-6,np.linalg.norm(n,axis=-1,keepdims=True))
    return y


def test():
    require(ACTIVE==tuple(range(7)),'Missing feature map')
    require(all(set(PAIRS[i]+PAIRS[i+1])=={i,i+1,i+2} for i in range(5)),'Wrong reach')
    rng=np.random.default_rng(280202)
    feat=rng.normal(size=(2,7,64,4))
    w=rng.normal(size=(9,8))
    b=rng.normal(size=(6,9))
    y=endpoints(feat[0],w,b)
    mod=feat[0].copy()
    mod[6]+=0.25
    ym=endpoints(mod,w,b)
    for k in range(41):
        i=min(k//8,4)
        t=k/8-i
        def interp(z):
            return (1-t)*z[i]+t*z[i+1]
        np.testing.assert_allclose(interp(ym)-interp(y),np.tile(max(k/8-4,0)*.25*w[:,:4].sum(1),(64,1)),atol=1e-12)
        q=feat.mean(0)
        x=q[i]*(1-t)+q[i+2]*t
        a,c=(q[i+1],x) if i%2 else (x,q[i+1])
        bias=b[0]+np.clip(k/8-np.arange(5),0,1)@np.diff(b,axis=0)
        avg=(interp(y)+interp(endpoints(feat[1],w,b)))*.5
        np.testing.assert_allclose(np.hstack([a,c])@w.T+bias,avg,atol=1e-12)
    # Ensure F6 can change the chosen bytes, including near constraint and last interval.
    table=[{''.join(word):float(10+(i==4 and word[2]=='Q')) for word in product(*MENU[i:i+3])} for i in range(5)]
    near={''.join(word):(40,1.0 if word==('P','P') else 2.0) for word in product(*MENU[:2])}
    z=choose(table,near,.1,[.05,.1])
    require(z['choice'][6]=='Q' and z['allowed']==32 and abs(z['best']-z['baseline']-.2)<1e-10,'F6 not selected')


if __name__=='__main__':
    test()
    print('PASS: seven features, 41 LODs, AF equivalence before postprocess, F6 and 128 ALC choices.')
