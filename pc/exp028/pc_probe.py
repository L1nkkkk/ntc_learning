"""Fixed-role runtime kernels. Real BC7 inputs are supplied by gpu28."""
import hashlib, platform
from pathlib import Path
import numpy as np
import fr_core as fr
from fr_core import require
import plan26, shader27 as old

NAMES=('bc7','b0_full','shift_xr2','FR0','FR1','FR2','FR3','FR3_AF6','FR3_dual')
PATTERNS=(*plan26.PATTERNS[:14],'integer_mixed','mix12_23','mix23_34','mix12_34')
def sha(data):
    return hashlib.sha256(data).hexdigest()

def weights(tag,w,b):
    # All FR heads use the same matrix and padded vec4 layout. FR1-3 use the same deployed biases.
    v=b[:1] if tag=='FR0' else b
    if tag.startswith('FR3'):
        v=np.vstack((b[0],np.diff(b,axis=0)))
    return np.vstack((w.reshape(-1,4),np.pad(v.reshape(-1,3),((0,0),(0,1))))).astype('<f4').tobytes()

def decoder(tag,side):
    # Retain the same main loop for all four versions. FR1 changes the dynamic input to a scalar.
    bias=''
    for g in range(3):
        k=18+g
        if tag=='FR0':
            bias+=f'    vec3 b{g}=weights[{k}].xyz;\n'
        if tag=='FR2':
            bias+=f'    vec3 b{g}=mix(weights[{k}+3*i].xyz,weights[{k}+3*min(i+1,5)].xyz,t);\n'
        if tag.startswith('FR3'):
            bias+=f'    vec3 b{g}=weights[{k}].xyz;\n'
            for m in range(5):
                bias+=f'    b{g}=fma(vec3(clamp(lod-{m}.0,0.0,1.0)),weights[{k+3*(m+1)}].xyz,b{g});\n'
    body='    for(int j=0;j<9;j++) y[j]=dot(weights[2*j],a)+dot(weights[2*j+1],b);\n'
    if tag=='FR1':
        # Dynamic scalar reads, same padded storage as FR2. EXP-014 used GL default uniforms.
        body+="""
    for(int j=0;j<9;j++){
        y[j]+=mix(weights[18+3*i+j/3][j%3],weights[18+3*min(i+1,5)+j/3][j%3],t);
    }
"""
    else:
        body+=''.join(f'    y[{j}]+=b{j//3}[{j%3}];\n' for j in range(9))
    sample='return textureLod(atlas,uv,k);'
    if tag=='FR3_AF6':
        sample='vec2 d=vec2(2.0/SIDE,0.0);return .5*(textureLod(atlas,uv-d,k)+textureLod(atlas,uv+d,k));'
    call='float y[9]; rawFR(p,l,y);'
    if tag=='FR3_dual':
        call='float y[9],z[9]; vec2 d=vec2(2.0/SIDE,0.0);rawFR(p-d,l,y);rawFR(p+d,l,z);for(int j=0;j<9;j++) y[j]=.5*(y[j]+z[j]);'
    code="""
vec4 sampleFR(vec2 uv,float k){SAMPLE}
vec4 featureFR(vec2 uv,float k){return (sampleFR(uv,k)-0.5)*(255.0/256.0);}
void rawFR(vec2 p,float lod,out float y[9]){
    int i=int(floor(lod));
    float t=fract(lod);
    vec4 x=featureFR(p,float(i));
    vec4 c=featureFR(p,float(i+1));
    if(t>0.0) x=mix(x,featureFR(p,float(i+2)),t);
    bool odd=(i&1)!=0;
    vec4 a=odd?c:x, b=odd?x:c;
BIASBODY
}
void read_head(vec2 p,float l,out vec3 rgb,out vec3 enc,out vec3 rma){
    CALL
    rgb=clamp(vec3(y[0],y[1],y[2]),0.0,1.0);
    vec3 n=2.0*clamp(vec3(y[3],y[4],y[5]),0.0,1.0)-1.0;
    enc=.5+.5*n/max(length(n),1.e-6);
    rma=clamp(vec3(y[6],y[7],y[8]),0.0,1.0);
}
"""
    return code.replace('SAMPLE',sample).replace('BIASBODY',bias+body).replace('CALL',call).replace('SIDE',str(side)+'.0')


def shader(tag,n,side):
    base=tag if tag in old.BASE else old.X
    text=old.compute(base,n,side)
    if tag not in old.BASE:
        header=text.split('float affine26')[0].replace('weights[152]','weights[21]' if tag=='FR0' else 'weights[36]')
        text=header+decoder(tag,side)+'void main(){'+text.split('void main(){')[1]
    key=f'if(mode==15) l=points[{n}+k/4][k%4];'
    require(key in text,'EXP-027 template changed')
    return text.replace(key,'if(mode==15) l=((xy.x & 3)<2)?1.0:2.0;')


def verify(info,out,ref,mixed,cfg,smoke):
    require(info['driver'].lower()=='vulkan' and set(info['arms'])==set(NAMES),'Wrong backend or missing arms')
    if not smoke:
        require('5060 ti' in info['gpu'].lower() and platform.system()=='Windows','Use RTX 5060 Ti and Windows for this pilot')
    n=len(mixed)
    results={}
    for tag in NAMES:
        rec=info['arms'][tag]
        require(rec['shader_sha']==sha(cfg['arms'][tag]['shader'].encode()) and rec['spirv']==sha((out/(tag+'.spv')).read_bytes()),'Shader changed')
        buf=Path(cfg['arms'][tag]['packed']).read_bytes()
        require(rec['uniform_bytes']==len(buf) and rec['packed_sha']==(sha(buf) if buf else ''),'Bad weights')
        vals=np.fromfile(out/(tag+'.f32'),'<f4').reshape(cfg['count'],9)
        require(np.isfinite(vals).all() and vals.min()>=-.001 and vals.max()<=1.001,'Invalid outputs')
        results[tag]=vals
        table=vals[:42*n].reshape(42,n,9)
        err=abs(table[-1]-table[mixed,np.arange(n)]).max()
        require(err<1.e-4,tag+' mixed-lane mismatch')
        stats=[]
        for k in range(41):
            i=min(4,k//8)
            y=ref[tag][i]*(1-(k/8-i))+ref[tag][i+1]*(k/8-i)
            e=abs(table[k]-fr.post(y))
            stats.append([float(e.mean()),float(np.quantile(e,.99)),float(e.max())])
        require(all(a<=.005 and b<=.025 for a,b,c in stats),tag+' CPU check failed '+str(max(stats)))
        rec.update(max_mixed=float(err),by_lod=stats)
        seams=vals[42*n:].reshape(6,2,128,9)
        rec['seam_p99']=np.quantile(abs(seams[:,0]-seams[:,1]),.99,axis=(1,2)).tolist()
    delta={a+'-'+b:float(abs(results[a]-results[b]).max()) for a,b in (('FR2','FR1'),('FR3','FR1'),('FR3_AF6','FR3_dual'))}
    require(max(delta.values())<=.0001,'Numerical equivalence failure '+str(delta))
    info['equivalence']=delta
    ns=np.zeros((len(cfg['orders']),len(PATTERNS),len(NAMES)))
    for r,i,a,t in info['timings']:
        require(0<=r<len(ns) and 1<=i<=len(PATTERNS) and t>0 and ns[r,i-1,NAMES.index(a)]==0,'Duplicate or invalid timing')
        ns[r,i-1,NAMES.index(a)]=t
    require(np.all(ns>0),'Incomplete queue')
    info.update(labels=list(NAMES),patterns=list(PATTERNS),orders=cfg['orders'],warm=cfg['warm'],size=[cfg['width'],cfg['height']])
    if smoke:
        info.pop('timings')
    else:
        info['median_us']=(np.median(ns,axis=0)/1000).tolist()
        info['paired_vs_b0_pct']=np.median((ns/ns[:,:,1:2]-1)*100,axis=0).tolist()
