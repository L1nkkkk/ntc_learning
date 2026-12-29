"""CPU analytical plane diagnostics. Not a Godot timing or motion-vector test."""
from pathlib import Path
from PIL import Image
import numpy as np
from dabc import L,m,c,require,SHA

TAGS=['reference','bc7','baseline','selected']


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-7)


def linear(v):
    return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)


def physical(y):
    q=y.copy()
    q[...,:3]=linear(y[...,:3])
    q[...,3:6]=2*y[...,3:6]-1
    return q


def direct(item):
    """sRGB color view: convert texels before filtering."""
    grids=[]
    for rec in item['images']:
        raw=Path(rec['file']).read_bytes()
        start=0
        levels=[]
        for i,(n,b) in enumerate(zip(L.dims,L.sizes)):
            if i>=5:
                levels.append(c.decompress(raw[start:start+b],n)[:,:,:3].astype(float)/255)
            start+=b
        grids.append(levels)
    return [None]*5+[physical(np.concatenate(triplet,-1)) for triplet in zip(*grids)]


def sampler(items):
    networks={}
    for tag in TAGS[2:]:
        z=items[tag]
        raw=Path(z['chains'][0]['file']).read_bytes()+Path(z['packed']).with_name('weights.fp16').read_bytes()
        g,w=c.from_payload(raw,L)
        networks[tag]=m.split(g,L),w
    return networks


def sample(levels,uv,lod):
    k=int(lod)
    a=lod-k
    return (1-a)*m.sample(levels[k],uv)+a*m.sample(levels[k+1],uv)


def components(net,uv,lod):
    chain,w=net
    base=sample(chain,uv,max(lod,6))
    detail=m.sample(chain[5],uv)*max(6-lod,0)
    return np.concatenate((detail,base),-1)


def affine(f,w):
    return f@w[:,:8].T+w[:,8]


def shade(x,light):
    """Common GGX probe in linear RGB with fixed exposure and a flat tangent frame."""
    color,n=x[:,:3]*.5879999995231628,unit(x[:,3:6])
    rough,metal,ao=x[:,6:7],x[:,7:8],x[:,8:9]
    l=unit(np.asarray(light))
    v=unit(np.array([.6,0.,.8]))
    h=unit(l+v)
    dot=lambda d:np.clip(n@d,0,1)[:,None]
    nl,nv,nh=dot(l),dot(v),dot(h)
    a2=np.maximum(.08,rough)**4
    d=a2/(np.pi*(nh*nh*(a2-1)+1)**2)
    f0=.04*(1-metal)+color*metal
    f=f0+(1-f0)*(1-np.clip(v@h,0,1))**5
    g=lambda z:2*z/np.maximum(z+np.sqrt(a2+(1-a2)*z*z),1e-7)
    spec=d*g(nl)*g(nv)*f/np.maximum(4*nl*nv,1e-6)
    return .08*ao*color+2*nl*(spec+color*(1-metal)*(1-f)/np.pi)


def pixels(q):
    t=q/(1+q)
    return np.rint(255*np.where(t<=.0031308,12.92*t,1.055*np.power(t,1/2.4)-.055)).clip(0,255).astype('u1')


def diagnostic(folder,items,source,name,emit):
    folder.mkdir(parents=True,exist_ok=True)
    order=np.random.default_rng(9781+items['bc7']['index']).permutation(TAGS).tolist()
    bank=sampler(items)
    coarse=direct(items['bc7'])
    anchored=m.points(32,9720)
    yy,xx=np.mgrid[:32,:32]
    screen=np.column_stack((xx.ravel()-15.5,yy.ravel()-15.5))
    rows={k:[] for k in TAGS[1:]}
    files={}
    prev={}
    af={tag:[] for tag in bank}
    for frame in range(241):
        lod=5+frame/120
        # A planar pullback gives each pixel a footprint of 2^lod source texels.
        uv=np.vstack((anchored, .5+screen*(2**lod/1024)))
        n=len(anchored)
        light={'column':[-1.,.3,.22],'weave':[-.75,.8*np.cos(np.pi*frame/240),.7]}.get(name,[-.2,.3,1.])
        imgs={'reference':shade(sample(source,uv,lod),light),'bc7':shade(sample(coarse,uv,lod),light)}
        for tag,model in bank.items():
            f=components(model,uv,lod)
            w=model[1]
            imgs[tag]=shade(physical(m.post(affine(f,w))),light)
            # Two taps one half-major-axis apart at fixed LOD (2:1 anisotropy).
            d=np.array([.5*2**lod/1024,0])
            left,right=components(model,anchored-d,lod),components(model,anchored+d,lod)
            y=affine((left+right)/2,w)
            z=(affine(left,w)+affine(right,w))/2
            delta=float(np.max(abs(y-z)))
            require(delta<1e-10,'pre-post AF commutation')
            truth=(sample(source,anchored-d,lod)+sample(source,anchored+d,lod))/2
            af[tag].append([delta,float(np.mean((m.post(y)-m.encode(truth))**2))])
        for tag in rows:
            error=imgs[tag]-imgs['reference']
            motion=error[:n]-prev[tag] if frame else np.zeros_like(error[:n])
            prev[tag]=error[:n]
            rows[tag].append([float(np.mean(error[:n]**2)),float(np.mean(error[n:]**2)),
                              float(np.sqrt(np.mean(motion**2)))])
        if frame%60==0:
            emit(f'plane {name} LOD {lod:.1f}')
            # Magnified from fixed samples, no interpolated image detail.
            for basis,sl in [('uv',slice(None,n)),('screen',slice(n,None))]:
                for k,tag in enumerate(order):
                    path=folder/f'{basis}-{frame:03d}-{chr(65+k)}.png'
                    tile=pixels(imgs[tag][sl]).reshape(32,32,3)
                    Image.fromarray(tile).resize((512,512),Image.Resampling.NEAREST).save(path)
                    files[path.name]=SHA(path.read_bytes())
    return dict(mode='cpu_fixed_uv_ggx',columns=['anchor_mse','screen_mse','anchor_temporal_rms'],
                curves=rows,summary=summarize(rows),af=af,blind=order,images=files)



def summarize(rows):
    summary={}
    for tag,curve in rows.items():
        e=np.array(curve)[1:,2]
        mean=np.convolve(e,np.ones(12)/12,mode='valid')
        summary[tag]=dict(rms=float(np.sqrt(np.mean(e**2))),p95=float(np.percentile(e,95)),
                          worst12_start=int(np.argmax(mean)+1),worst12_mean=float(mean.max()))
    return summary
