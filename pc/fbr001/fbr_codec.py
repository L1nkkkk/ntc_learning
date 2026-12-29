"""Single-chain BC7 exports. All comparisons include independent BC7 readback."""
import time
import numpy as np
import ispc_texcomp as bc
import texture2ddecoder as tex
from fbr_model import DIMS, K, OFF, LIMIT, SHA, sample, split, post, encode, require

SIZES = tuple(16*((n+3)//4)**2 for n in DIMS)
CHAIN = sum(SIZES)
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


def unpack(blobs):
    return np.vstack([(decompress(b,n).reshape(-1,4).astype(float)-127.5)/256
                      for b,n in zip(blobs,DIMS,strict=True)])


def from_payload(payload):
    require(len(payload)==CHAIN+HEAD,'layout mismatch')
    start = np.cumsum([0,*SIZES])
    g = unpack([payload[l:r] for l,r in zip(start[:-1],start[1:])])
    w = np.frombuffer(payload[CHAIN:],'<f2').reshape(9,9).astype(float)
    require(np.isfinite(w).all(),'nonfinite FP16')
    return g,w


def endpoints(g,w,uv):
    f = np.stack([sample(q,uv) for q in split(g)])
    b = f[K:]@w[:,4:8].T+w[:,8]
    return np.concatenate([f[:K]@w[:,:4].T+b[0],b])


def interpolate(values,lods):
    lo = np.floor(lods).astype(int)
    a = (lods-lo)[:,None,None]
    return (1-a)*values[lo]+a*values[np.minimum(9,lo+1)]


def reference(phys,uv):
    return np.stack([sample(p,uv) for p in phys])


def metrics(g,w,uv,ref,full=True):
    """Always calculate each LOD across the full UV set before converting to dB."""
    pred = endpoints(g,w,uv)
    rows = []
    for j in range(73):
        i,t = divmod(j,8)
        t /= 8
        other = min(i+1,9)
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


def summary(rows):
    p = np.asarray(rows)[:,0]
    require(len(p)==73 and np.isfinite(p).all(),'invalid LOD rows')
    q = dict(l0=p[0],K=p[40],q35=np.mean(p[:41][np.arange(41)%8!=0]),
             before=np.mean(p[33:40]),after=np.mean(p[41:48]),
             far=np.mean(p[41:][np.arange(41,73)%8!=0]),far_int=np.mean(p[48::8]),last=p[72])
    if len(rows[0])==5:
        q.update(n0=rows[0][2],nK=rows[40][2])
    return {k:float(v) for k,v in q.items()}


def rescale(g,w):
    """D2 diagnostic. Never apply this to D0/D1 and never store extra runtime parameters."""
    a,b = g.astype(float),w.astype(float)
    norm = np.linalg.norm(b[:,4:8],axis=0)
    scales = np.clip(norm/max(float(norm.max()),1e-30),1e-5,1.)
    a[OFF[K]:] *= scales
    b[:,4:8] /= scales
    eq = g[OFF[K]:].astype(float)@w[:,4:8].astype(float).T
    err = float(np.max(np.abs(eq-a[OFF[K]:]@b[:,4:8].T)))
    require(err<1.e-9 and np.abs(a).max()<=LIMIT+1e-7,'D2 changed unquantized output')
    return a,b,dict(scales=scales.tolist(),identity_err=err)


# For D1 only the first 12 knots (0..5.5) depend on F5. Include 5.5 at half strength.
WEIGHT = np.array([.4/10 if j%2==0 else .4/9 for j in range(19)])
WEIGHT[0] += .2
WEIGHT[10] += .1


def pick_base(fast,src5,w,uv,ref):
    """Score decoded blocks, including bilinear neighbours and wrap, in fixed raster order."""
    bank = [fast[K]]+[compress(src5,x) for x in PROFILE[1:]]
    tiles = [decompress(z,16) for z in bank]
    grid = unpack(fast)
    at = np.arange(19)/2
    truth = encode(interpolate(ref,at))
    out = interpolate(endpoints(grid,w,uv),at)
    def score(y,x):
        return np.mean((post(y)-x)**2,axis=(1,2)) @ WEIGHT[:len(y)]
    start = float(score(out,truth))
    indices = np.floor(16*uv.astype(float)-.5).astype(int)
    ix,iy = indices.T
    touched = np.stack([((iy+j)%16//4)*4+(ix+i)%16//4 for i in (0,1) for j in (0,1)])
    buf = bytearray(bank[0])
    scale = np.ones((12,1,1))
    scale[11] = .5
    choices,counts = [],[]
    for block in range(16):
        row,col = divmod(block,4)
        sl = np.s_[row*4:row*4+4,col*4:col*4+4]
        users = np.flatnonzero((touched==block).any(0))
        require(len(users)>0,'empty calibration block')
        variants = {}
        for j,q in enumerate(tiles):
            variants.setdefault(q[sl].tobytes(),j)
        counts.append(len(variants))
        x,y = truth[:12,users],out[:12,users]
        best,chosen,new = score(y,x),0,y
        for j in list(variants.values())[1:]:
            shift = np.zeros((16,16,4))
            shift[sl] = (tiles[j][sl].astype(float)-tiles[0][sl])/256
            delta = sample(shift,uv[users])@w[:,4:8].T
            z = y+scale*delta
            v = score(z,x)
            if v<best-1.e-16:
                best,chosen,new = v,j,z
        out[:12,users] = new
        part = slice(16*block,16*(block+1))
        buf[part] = bank[chosen][part]
        choices.append(chosen)
    final = fast.copy()
    final[K] = bytes(buf)
    replay = interpolate(endpoints(unpack(final),w,uv),at)
    end = float(score(replay,truth))
    require(np.max(np.abs(out-replay))<1.e-9 and end<=start+1e-13,'D1 independent replay failed')
    return final,dict(unique=counts,chosen=choices,changed=sum(i!=0 for i in choices),
                      identical=fast[K]==final[K],score_before=start,score_after=end)


def variants(g,w,uv,ref,with_d2):
    begin = time.perf_counter()
    q = split(u8(g))
    fast = [compress(x) for x in q]
    head = w.astype('<f2')
    tick = time.perf_counter()
    d1,stats = pick_base(fast,q[K],head.astype(float),uv,ref)
    stats['encode_D0_s'] = tick-begin
    stats['increment_D1_s'] = time.perf_counter()-tick
    exports = {'D0':b''.join(fast)+head.tobytes(),'D1':b''.join(d1)+head.tobytes()}
    if with_d2:
        tick = time.perf_counter()
        gs,ws,diag = rescale(g,w)
        blobs = fast[:K]+[compress(u8(x)) for x in split(gs)[K:]]
        exports['D2'] = b''.join(blobs)+ws.astype('<f2').tobytes()
        stats['D2'] = diag
        stats['increment_D2_s'] = time.perf_counter()-tick
    return exports,stats


def fingerprints(payload):
    offsets = np.cumsum([0,*SIZES])
    return dict(sha=SHA(payload),size=len(payload),head=SHA(payload[CHAIN:]),
                levels=[SHA(payload[l:r]) for l,r in zip(offsets[:-1],offsets[1:])])
