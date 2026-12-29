"""Offline, bitstream-constrained FBR-002 search. Never update the network."""
import os
import sys
import itertools
from pathlib import Path
from time import perf_counter as timer

HERE = Path(__file__).resolve().parent
PC = HERE.parent
sys.path[:0] = [str(PC/'fbr001'),str(PC/'exp018')]
import numpy as np
import ispc_texcomp as isp
import bc7_018 as bc
import fbr_model as m
import fbr_codec as c
from fbr_model import SHA, require, MAIN as L
from fbr_fit import read, signature

PLAN = read(HERE/'protocol.json')
SOURCES = read(HERE/'sources.json')
CODES = ('D0','3T','9T','3F','9F','GF','GT')
DIMS = L.dims
CUT = sum(L.sizes[:6])
END = CUT + 256
BYTES = L.chain+c.HEAD
LEVEL = np.arange(21)/2
WEIGHTS = np.empty(21)
WEIGHTS[::2],WEIGHTS[1::2]=.4/11,.4/10
WEIGHTS[0]+=.2
WEIGHTS[12]+=.1
SCALE=np.ones((14,1,1))
SCALE[-1]=.5
MODES = (4,5,6,7)


def pool(key):
    spec=PLAN['uv'][key]
    x=m.points(spec['side'],spec['seed'])
    require(SHA(x.tobytes())==spec['sha256'],key+' pool changed')
    return x


def bank(src,fast):
    """9 encoding strategies. Rotations are encoded in the actual bitstream."""
    require(src.shape==(16,16,4) and src.dtype==np.uint8,'F6 input')
    result=[fast]+[c.compress(src,profile) for profile in c.PROFILE[1:]]
    def restricted(group):
        return isp.BC7EncSettings([i==group for i in range(4)],[4]*8,True,0,0,64,3,4,4)
    for slot in range(4):
        sw=[0,1,2,3]
        sw[slot],sw[-1]=sw[-1],sw[slot]
        raw=isp.compress_blocks_bc7(isp.RGBASurface(src[...,sw].tobytes(),16,16),restricted(2))
        bits=bc.bits_of(raw)
        modes=bc.modes(bits)
        require(set(modes)<={4,5},'mode 4/5 restriction')
        for i,k in enumerate(modes):
            require(not bits[i,k+1:k+3].any(),'unexpected pre-existing rotation')
            rot=(slot+1)%4
            bits[i,k+1:k+3]=[rot&1,rot>>1]
        buf=np.packbits(bits,bitorder='little').tobytes()
        require(np.array_equal(bc.decode(buf,16),bc.decode(raw,16)[...,sw]),'rotation readback')
        result.append(buf)
    for group,mode in ((1,7),(3,6)):
        raw=isp.compress_blocks_bc7(isp.RGBASurface(src.tobytes(),16,16),restricted(group))
        require(set(bc.modes(bc.bits_of(raw)))=={mode},'mode restriction')
        result.append(raw)
    require(all(len(b)==256 for b in result),'invalid bank')
    return result


def endpoint_words(word):
    """Keep every header, selector, P and index bit. Never carry into another field."""
    mode=int(bc.modes(bc.bits_of(word))[0])
    if mode not in MODES:
        return [word]
    start,widths,_=bc.layout(mode)
    value=int.from_bytes(word,'little')
    out=[word]
    for width in widths:
        width=int(width)
        top=(1<<width)-1
        q=(value>>start)&top
        for step in (-1,1):
            z=value+(step<<start) if 0<=q+step<=top else value
            out.append(z.to_bytes(16,'little'))
        start+=width
    return out


def block(buf,i):
    return buf[16*i:16*(i+1)]


def decode(raw):
    return (bc.decode(raw,16).astype(float)-127.5)/256


def postloss(y,x):
    return float(np.mean((m.post(y)-x)**2,axis=(1,2))@WEIGHTS[:len(y)])


def winner(errors):
    b=0
    for i,e in enumerate(errors):
        if e<errors[b]-1e-16:
            b=i
    return b


class Search:
    """A fixed UV pool and detail background. Reuse the same neighbors for proposals."""
    def __init__(self,grid,head,src,uv,truth):
        self.uv,self.head,self.grid=uv,head,grid
        self.truth=m.encode(c.interpolate(truth,LEVEL))
        self.fp=m.sample((src.astype(float)-127.5)/256,uv)
        self.out=c.interpolate(c.endpoints(grid,head,uv,L),LEVEL)
        self.base=m.sample(m.split(grid,L)[6],uv)
        xy=uv.astype(float)*16-.5
        ij=np.floor(xy).astype(int)
        x,y=ij.T
        dx,dy=(xy-ij).T
        x=(x[:,None]+[0,1,0,1])%16
        y=(y[:,None]+[0,0,1,1])%16
        self.blocks=x//4+4*(y//4)
        self.local=x%4+4*(y%4)
        self.weights=np.column_stack(((1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy))
        self.rows=[np.flatnonzero((self.blocks==j).any(1)) for j in range(16)]
        require(all(len(r) for r in self.rows),'empty calibration block')

    def initial(self,stream):
        base=m.sample(decode(stream),self.uv)
        out=self.out.copy()
        out[:14]+=SCALE*((base-self.base)@self.head[:,4:8].T)
        return base,out

    def replay(self,stream):
        # Reassemble the actual chain instead of reusing the analytical delta model.
        z=self.grid.copy()
        z[L.off[6]:L.off[7]]=(c.decompress(stream,16).reshape(-1,4).astype(float)-127.5)/256
        return c.interpolate(c.endpoints(z,self.head,self.uv,L),LEVEL)

    def delta(self,old,word,j,r):
        diff=(bc.decode(word,4).astype(float)-bc.decode(old,4)).reshape(16,4)/256
        w=self.weights[r]*(self.blocks[r]==j)
        return (diff[self.local[r]]*w[...,None]).sum(1)

    def choose(self,base,out,j,original,words,metric):
        r=self.rows[j]
        y=out[:14,r]
        x=self.truth[:14,r]
        errors=[]
        diffs=[]
        memo={}
        for word in words:
            if word not in memo:
                d=self.delta(original,word,j,r)
                if metric=='T':
                    e=postloss(y+SCALE*(d@self.head[:,4:8].T),x)
                else:
                    e=float(np.mean((base[r]+d-self.fp[r])**2))
                memo[word]=e,d
            e,d=memo[word]
            errors.append(e)
            diffs.append(d)
        best=winner(errors)
        return best,diffs[best]

    def scan(self,streams,metric,reverse=False):
        """Start with streams[0]. Deduplicate decoded blocks, retaining the first code."""
        start=streams[0]
        base,out=self.initial(start)
        before=postloss(out,self.truth)
        buf=bytearray(start)
        choices=[0]*16
        unique=[0]*16
        for j in (reversed(range(16)) if reverse else range(16)):
            first={}
            for i,v in enumerate(streams):
                first.setdefault(bc.decode(block(v,j),4).tobytes(),i)
            ids=list(first.values())
            words=[block(streams[i],j) for i in ids]
            k,d=self.choose(base,out,j,words[0],words,metric)
            choices[j],unique[j]=ids[k],len(ids)
            r=self.rows[j]
            base[r]+=d
            out[:14,r]+=SCALE*(d@self.head[:,4:8].T)
            buf[16*j:16*(j+1)]=words[k]
        result=bytes(buf)
        f2,y2=m.sample(decode(result),self.uv),self.replay(result)
        err=float(np.max(np.abs(out-y2)))
        after=postloss(y2,self.truth)
        require(err<1e-9 and np.max(np.abs(f2-base))<1e-10,'incremental scan mismatch')
        require(metric!='T' or after<=before+1e-13,'calibration loss increased')
        return result,dict(chosen=choices,unique=unique,changed=sum(k>0 for k in choices),
            score_before=before,score_after=after,replay_max=err,sha=SHA(result))

    def generate(self,parent,metric):
        base,out=self.initial(parent)
        proposal=[]
        logs=[]
        for i in range(16):
            orig=word=block(parent,i)
            trace=[]
            for _ in range(2):
                words=endpoint_words(word)
                k,_=self.choose(base,out,i,orig,words,metric)
                trace.append([len(words),len(set(words)),k])
                word=words[k]
            proposal.append(word)
            logs.append(trace)
        trial=b''.join(proposal)
        require(bc.Codes(trial,'cpu').pack()==trial,'proposal bit roundtrip')
        return trial,dict(proposal=SHA(trial),slots=logs,
            changed_proposals=sum(block(parent,i)!=w for i,w in enumerate(proposal)),
            modes=bc.modes(bc.bits_of(parent)).tolist())

    def exact(self,streams):
        """Enumerate only the 3-profile bank using local factors, no winner promotion."""
        options=[]
        for j in range(16):
            words={}
            for v in streams:
                word=block(v,j)
                words.setdefault(bc.decode(word,4).tobytes(),word)
            options.append(list(words.values()))
        shape=[len(o) for o in options]
        require(int(np.prod(shape))<=65536,'unexpectedly large exact diagnostic')
        states=np.asarray(list(itertools.product(*(range(n) for n in shape))),int)
        joint=np.zeros(len(states))
        bits=np.bitwise_or.reduce(1<<self.blocks,axis=1)
        for mask in np.unique(bits):
            rows=np.flatnonzero(bits==mask)
            ids=[i for i in range(16) if mask>>i&1]
            table=np.zeros([shape[i] for i in ids])
            diffs=[]
            for i in ids:
                diffs.append([self.delta(options[i][0],word,i,rows) for word in options[i]])
            x,y=self.truth[:14,rows],self.out[:14,rows]
            for combo in np.ndindex(table.shape):
                d=sum(v[k] for v,k in zip(diffs,combo))
                table[combo]=postloss(y+SCALE*(d@self.head[:,4:8].T),x)
            joint+=len(rows)/len(bits)*table[tuple(states[:,i] for i in ids)]
        k=int(joint.argmin())
        stream=b''.join(a[i] for a,i in zip(options,states[k]))
        loss=postloss(self.replay(stream),self.truth)
        require(abs(loss-(joint[k]+postloss_tail(self.out,self.truth)))<1e-12,'exact readback')
        return dict(states=len(states),score=loss,sha=SHA(stream))


def postloss_tail(out,truth):
    return float(np.mean((m.post(out[14:])-truth[14:])**2,axis=(1,2))@WEIGHTS[14:])


def families(g,d0,uv,ref,emit,diagnostics=True):
    q,w=c.from_payload(d0,L)
    src=m.split(c.u8(g),L)[6]
    streams,stats={},{}
    t=timer()
    candidates=bank(src,d0[CUT:END])
    setup=timer()
    pick=Search(q,w,src,uv['pick'],ref['pick'])
    prop=Search(q,w,src,uv['proposal'],ref['proposal'])
    times=dict(bank_s=setup-t,background_s=timer()-setup)
    for code in CODES:
        t=timer()
        if code=='D0':
            stream=candidates[0]
            st={'sha':SHA(stream)}
        elif code[0]=='G':
            emit('endpoint search '+code)
            proposal,log=prop.generate(streams['9T'],code[1])
            mid=timer()
            stream,st=pick.scan([streams['9T'],proposal],'T')
            st.update(log)
            times[code+'_proposal_s']=mid-t
            times[code+'_accept_s']=timer()-mid
        else:
            stream,st=pick.scan(candidates[:int(code[0])],code[1])
        streams[code]=stream
        times[code+'_s']=timer()-t
        stats[code]=st
    if diagnostics:
        t=timer()
        exact=pick.exact(candidates[:3])
        _,reverse=pick.scan(candidates,'T',True)
        require(exact['score']<=stats['3T']['score_after']+1e-12,'exact higher than greedy')
        times['diagnostics_s']=timer()-t
        stats.update(exact=exact,reverse=reverse)
    return streams,stats,times


def projection(g, q, head):
    wr,wb=head[:,:4],head[:,4:8]
    d=(m.split(q,L)[6]-m.split(g,L)[6].astype(float))@wb.T
    s=np.linalg.svd(wr,compute_uv=False)
    t=-d@np.linalg.pinv(wr,rcond=1e-8).T
    require(np.isfinite(t).all(),'nonfinite projection')
    return t,dict(sv=s.tolist(),rank=int(np.sum(s>s[0]*1e-8)),condition=float(s[0]/s[-1]) if s[-1] else None,
        rho=float(np.sum((t@wr.T)**2)/np.sum(d*d)) if np.any(d) else None)


def feedback(g,parent,uv=None,truth=None,alpha=1,override=None):
    """Recompress details only. No fade here; the decoder already fades at 5..6."""
    require(alpha in (0,1),'alpha')
    q,w=c.from_payload(parent,L)
    t,meta=projection(g,q,w)
    if override is not None:
        t=override
    require(t.shape==(16,16,4) and np.isfinite(t).all(),'bad correction')
    diagnostics=uv is not None
    if diagnostics:
        old=c.endpoints(q,w,uv,L)
        steps={k:old.copy() for k in ['center','clip','u8']}
    clipping=[]
    encoded=[]
    for i,f in enumerate(m.split(g,L)[:6]):
        n=len(f)
        raw=np.empty_like(f,dtype=float)
        for j in range(0,n,64):
            y,x=np.mgrid[j:min(n,j+64),:n]
            centers=(np.stack((x,y),axis=-1).reshape(-1,2)+.5)/n
            raw[j:j+64]=f[j:j+64]+alpha*m.sample(t,centers).reshape(*x.shape,4)
        img=raw.clip(-m.LIMIT,m.LIMIT)
        pixels=c.u8(img)
        encoded.append(c.compress(pixels))
        if diagnostics:
            clipping.append(np.mean((raw!=img)&(np.abs(f)<=m.LIMIT),axis=(0,1)).tolist())
            for stage,data in (('center',raw),('clip',img),('u8',(pixels.astype(float)-127.5)/256)):
                steps[stage][i]=old[6]+m.sample(data,uv)@w[:,:4].T
    payload=b''.join(encoded)+parent[CUT:]
    require(len(payload)==BYTES and payload[CUT:]==parent[CUT:],'feedback suffix')
    if alpha==0 or not np.any(t):
        require(payload==parent,'zero correction changed stream')
    if diagnostics:
        new,head=c.from_payload(payload,L)
        steps['bc7']=c.endpoints(new,head,uv,L)
        require(np.array_equal(old[6:],steps['bc7'][6:]),'far changed')
        # Aggregate separately for diagnostic stages, on an isolated 64x64 pool.
        at=np.array([0.,1.,2.,3.,4.,5.,5.5,6.])
        before=c.interpolate(old,at)
        target=m.encode(c.interpolate(truth,at))
        records={}
        for stage,arr in steps.items():
            after=c.interpolate(arr,at)
            records[stage]={}
            for mode,src,dst in [('raw',before,after),('post',m.post(before),m.post(after))]:
                e,v=src-target,dst-src
                cross=2*np.mean(e*v,axis=(1,2))
                square=np.mean(v*v,axis=(1,2))
                mse=np.mean((dst-target)**2,axis=(1,2))
                require(np.allclose(mse-np.mean(e*e,axis=(1,2)),cross+square,rtol=0,atol=1e-12),'MSE identity')
                records[stage][mode]=np.stack([cross,square,mse],axis=1).tolist()
        meta.update(clip=clipping,diagnostic=records)
    return payload,meta


def target_table(ref):
    # Avoid recomputing reference colors, normals and transfer functions per export.
    return m.encode(c.interpolate(ref,np.arange(81)/8))


def evaluate(blob,uv,target):
    x,w=c.from_payload(blob,L)
    endpoints=c.endpoints(x,w,uv,L)
    rows=[]
    for k,y in enumerate(target):
        i,h=divmod(k,8)
        pred=m.post((1-h/8)*endpoints[i]+h/8*endpoints[min(i+1,10)])
        e=(pred-y)**2
        mse=float(e.mean())
        dots=np.sum(4*(pred[:,3:6]-.5)*(y[:,3:6]-.5),1)
        angles=np.degrees(np.arccos(np.clip(dots,-1,1)))
        rows.append([float(-10*np.log10(max(mse,1.e-12))),mse,float(np.percentile(angles,95)),
                     float(np.sqrt(e[:,6].mean())),float(np.sqrt(e[:,:3].mean())),
                     float(np.sqrt(e[:,7].mean())),float(np.sqrt(e[:,8].mean()))])
    return rows
