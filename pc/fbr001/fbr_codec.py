"""Single-chain BC7 exports. All comparisons include independent BC7 readback."""
import time
import numpy as np
import ispc_texcomp as bc
import texture2ddecoder as tex
from fbr_model import SMALL, LIMIT, SHA, sample, split, post, encode, require

HEAD = 162
PROFILE = ('alpha_fast','alpha_basic','alpha_slow')
COLS = ('psnr','mse','normal_p95','rough_rmse','color_rmse')


def u8(x):
    return np.rint(np.clip((x.astype('f8')+127.5/256)*256/255,0,1)*255).astype('u1')


def compress(x, profile=PROFILE[0]):
    n = len(x)
    x = np.pad(x,((0,max(4-n,0)),(0,max(4-n,0)),(0,0)),mode='edge')
    data = bc.compress_blocks_bc7(bc.RGBASurface(x.tobytes(),len(x),len(x)),
                                 bc.BC7EncSettings.from_profile(profile))
    require(len(data)==16*((n+3)//4)**2, 'bad BC7 block size')
    return data


def decompress(payload,n):
    m = max(n,4)
    require(len(payload)==16*((n+3)//4)**2,'truncated BC7')
    pixels = tex.decode_bc7(payload,m,m)
    return np.frombuffer(pixels,'u1').reshape(m,m,4)[:n,:n,[2,1,0,3]]


def unpack(blobs,layout=SMALL):
    return np.vstack([(decompress(b,n).reshape(-1,4).astype(float)-127.5)/256
                      for b,n in zip(blobs,layout.dims,strict=True)])


def from_payload(payload,layout=SMALL):
    SIZES,CHAIN = layout.sizes,layout.chain
    require(len(payload)==CHAIN+HEAD,'layout mismatch')
    start = np.cumsum([0,*SIZES])
    g = unpack([payload[l:r] for l,r in zip(start[:-1],start[1:])],layout)
    w = np.frombuffer(payload[CHAIN:],'<f2').reshape(9,9).astype(float)
    require(np.isfinite(w).all(),'nonfinite FP16')
    return g,w


def endpoints(g,w,uv,layout=SMALL):
    K = layout.k
    f = np.stack([sample(q,uv) for q in split(g,layout)])
    b = f[K:]@w[:,4:8].T+w[:,8]
    return np.concatenate([f[:K]@w[:,:4].T+b[0],b])


def interpolate(values,lods):
    lo = np.floor(lods).astype(int)
    a = (lods-lo)[:,None,None]
    return (1-a)*values[lo]+a*values[np.minimum(len(values)-1,lo+1)]


def reference(phys,uv):
    return np.stack([sample(p,uv) for p in phys])


def metrics(g,w,uv,ref,full=True,layout=SMALL):
    """Always calculate each LOD across the full UV set before converting to dB."""
    pred = endpoints(g,w,uv,layout)
    rows = []
    for j in range(layout.rows):
        i,t = divmod(j,8)
        t /= 8
        other = min(i+1,layout.last)
        out = post((1-t)*pred[i]+t*pred[other])
        x = encode((1-t)*ref[i]+t*ref[other])
        e = out-x
        mse = float(np.mean(e*e))
        ps = -10*np.log10(max(mse,1.e-12))
        row = [float(ps),mse]
        if full:
            dots = np.sum(4*(out[:,3:6]-.5)*(x[:,3:6]-.5),1)
            angle = np.degrees(np.arccos(np.clip(dots,-1,1)))
            row.extend((float(np.percentile(angle,95)),float(np.sqrt(np.mean(e[:,6]**2))),
                        float(np.sqrt(np.mean(e[:,:3]**2)))))
        rows.append(row)
    return rows


def summary(rows,layout=SMALL):
    p = np.asarray(rows)[:,0]
    require(len(p)==layout.rows and np.isfinite(p).all(),'invalid LOD rows')
    i = 8*layout.k
    def inner(start,stop):
        return np.mean(p[start:stop][np.arange(start,stop)%8!=0])
    q = dict(l0=p[0],K=p[i],q35=inner(0,40),before=inner(i-8,i),after=inner(i,i+8),
             far=inner(i,len(p)),far_int=np.mean(p[i+8::8]),last=p[-1],
             l5=p[40],q56=inner(40,48),l6=p[48],q67=inner(48,56),
             tail_inner=inner(56,len(p)),tail_int=np.mean(p[56::8]))
    if len(rows[0])==5:
        q.update(n0=rows[0][2],nK=rows[i][2],n5=rows[40][2],n6=rows[48][2])
    return {k:float(v) for k,v in q.items()}


def rescale(g,w,layout=SMALL):
    """D2 diagnostic. Never apply this to D0/D1 and never store extra runtime parameters."""
    OFF,K = layout.off,layout.k
    a,b = g.astype(float),w.astype(float)
    norm = np.linalg.norm(b[:,4:8],axis=0)
    scales = np.clip(norm/max(float(norm.max()),1e-30),1e-5,1.)
    a[OFF[K]:] *= scales
    b[:,4:8] /= scales
    eq = g[OFF[K]:].astype(float)@w[:,4:8].astype(float).T
    err = float(np.max(np.abs(eq-a[OFF[K]:]@b[:,4:8].T)))
    require(err<1.e-9 and np.abs(a).max()<=LIMIT+1e-7,'D2 changed unquantized output')
    return a,b,dict(scales=scales.tolist(),identity_err=err)


def pick_base(fast,base_pixels,w,uv,ref,layout=SMALL):
    """Greedy per-block choice, checked against an independent full BC7 replay."""
    K = layout.k
    n = layout.dims[K]
    tiles_per_row = n//4
    count = 2*K+2  # Through K+0.5, where the base contributes half its level-K value.
    weight = np.empty(2*layout.last+1)
    weight[::2],weight[1::2] = .4/(layout.last+1),.4/layout.last
    weight[0] += .2
    weight[2*K] += .1
    bank = [fast[K]]+[compress(base_pixels,x) for x in PROFILE[1:]]
    tiles = [decompress(z,n) for z in bank]
    grid = unpack(fast,layout)
    at = np.arange(len(weight))/2
    truth = encode(interpolate(ref,at))
    out = interpolate(endpoints(grid,w,uv,layout),at)
    def score(y,x):
        return np.mean((post(y)-x)**2,axis=(1,2)) @ weight[:len(y)]
    start = float(score(out,truth))
    indices = np.floor(n*uv.astype(float)-.5).astype(int)
    ix,iy = indices.T
    touched = np.stack([((iy+j)%n//4)*tiles_per_row+(ix+i)%n//4 for i in (0,1) for j in (0,1)])
    buf = bytearray(bank[0])
    scale = np.ones((count,1,1))
    scale[-1] = .5
    choices,counts = [],[]
    for block in range(layout.blocks):
        row,col = divmod(block,tiles_per_row)
        sl = np.s_[row*4:row*4+4,col*4:col*4+4]
        users = np.flatnonzero((touched==block).any(0))
        require(len(users)>0,'empty calibration block')
        variants = {}
        for j,q in enumerate(tiles):
            variants.setdefault(q[sl].tobytes(),j)
        counts.append(len(variants))
        x,y = truth[:count,users],out[:count,users]
        best,chosen,new = score(y,x),0,y
        for j in list(variants.values())[1:]:
            shift = np.zeros((n,n,4))
            shift[sl] = (tiles[j][sl].astype(float)-tiles[0][sl])/256
            delta = sample(shift,uv[users])@w[:,4:8].T
            z = y+scale*delta
            v = score(z,x)
            if v<best-1.e-16:
                best,chosen,new = v,j,z
        out[:count,users] = new
        part = slice(16*block,16*(block+1))
        buf[part] = bank[chosen][part]
        choices.append(chosen)
    final = fast.copy()
    final[K] = bytes(buf)
    replay = interpolate(endpoints(unpack(final,layout),w,uv,layout),at)
    end = float(score(replay,truth))
    require(np.max(np.abs(out-replay))<1.e-9 and end<=start+1e-13,'D1 independent replay failed')
    return final,dict(unique=counts,chosen=choices,changed=sum(i!=0 for i in choices),
                      identical=fast[K]==final[K],score_before=start,score_after=end)


def variants(g,w,uv,ref,with_d2,layout=SMALL):
    K = layout.k
    begin = time.perf_counter()
    q = split(u8(g),layout)
    fast = [compress(x) for x in q]
    head = w.astype('<f2')
    tick = time.perf_counter()
    d1,stats = pick_base(fast,q[K],head.astype(float),uv,ref,layout)
    stats['encode_D0_s'] = tick-begin
    stats['increment_D1_s'] = time.perf_counter()-tick
    exports = {'D0':b''.join(fast)+head.tobytes(),'D1':b''.join(d1)+head.tobytes()}
    if with_d2:
        tick = time.perf_counter()
        gs,ws,diag = rescale(g,w,layout)
        blobs = fast[:K]+[compress(u8(x)) for x in split(gs,layout)[K:]]
        exports['D2'] = b''.join(blobs)+ws.astype('<f2').tobytes()
        stats['D2'] = diag
        stats['increment_D2_s'] = time.perf_counter()-tick
    return exports,stats


def fingerprints(payload,layout=SMALL):
    SIZES,CHAIN = layout.sizes,layout.chain
    offsets = np.cumsum([0,*SIZES])
    return dict(sha=SHA(payload),size=len(payload),head=SHA(payload[CHAIN:]),
                levels=[SHA(payload[l:r]) for l,r in zip(offsets[:-1],offsets[1:])])
