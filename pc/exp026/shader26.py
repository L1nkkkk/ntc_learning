"""Compile-time physical roles. Identical raw readout for spatial and RD programs."""
import numpy as np
from plan26 import LAYOUT, arch, base_arm, layout, old, require, xr
import shader21
import shader22

# Evaluation at integer LOD uses one affine projection. Each rank pair also needs
# A (4 vec4) and B,c (9 vec4); right projection on the right input only.
EXTRAS = {'g2_fold1':(1,), 'g2_both':(1,3)}
DIAGNOSTIC = ('b0_full','g2_full','shift_r2','shift_xr2','phase_xr2')


def vec_count(arm):
    if arch(arm)=='B0':
        return 21
    if base_arm(arm)=='g2_full':
        return 93 + 21*len(EXTRAS.get(arm,()))
    return 126 + 13*(2 if xr(arm) else 3)


def pack(arm,fp):
    """Expand deployed halves to constants in FP32 once at load time."""
    if arch(arm)=='B0':
        return shader22.pack(fp,'V0')
    if arm=='g2_v2':
        return shader22.pack(fp,'V2')
    if base_arm(arm)=='g2_full' and arm not in EXTRAS:
        return shader22.pack(fp,'V6')
    g,r = (4,2) if xr(arm) else (3,3)
    v = np.frombuffer(fp,'<f2').astype('<f4')
    require(len(v)==81*g+43*r,'Rank2 FP16 length')
    w,b,a,u,c = [t.reshape(shape) for t,shape in zip(
        np.split(v,[72*g,81*g,81*g+16*r,81*g+34*r]),
        [(g,9,8),(g,9),(r,2,8),(r,9,2),(r,9)])]
    delta = u[:,:,0:1]*a[:,0:1]+u[:,:,1:]*a[:,1:]
    def endpoint(j):
        i = (j+int(xr(arm)))//2
        z,d = w[i],b[i]
        if not xr(arm) or j not in (0,5):
            k = i-int(xr(arm))
            t = .5 if (j%2==1) != xr(arm) else -.5
            z,d = z+t*delta[k],d+t*c[k]
        return np.concatenate([z.ravel(),np.pad(d,(0,3))])
    if arm in EXTRAS:
        pieces = [shader22.pack(fp,'V6')]+[endpoint(j) for j in EXTRAS[arm]]
    else:
        pieces = [endpoint(j) for j in range(6)]
        for k in range(r):
            pieces += [a[k].ravel(),np.pad(np.concatenate([u[k],c[k,:,None]],1),((0,0),(0,1))).ravel()]
    out = np.concatenate(pieces).astype('<f4')
    require(out.size==vec_count(arm)*4 and np.isfinite(out).all(),'Uniform layout')
    return out


AFFINE = """
float affine26(int k, int j, vec4 a, vec4 b) {
    return dot(weights[k+2*j],a)+dot(weights[k+2*j+1],b)+weights[k+18+j/4][j%4];
}
"""


def extra(arm):
    """Compare V6 against the same code with pre-expanded odd endpoints."""
    s = shader22.groups('V6')
    old_call = 'group_value(uv0,i/2,1.0,y);'
    lines = []
    for n,j in enumerate(EXTRAS[arm]):
        lines.append(f"""if (i=={j}) {{
            vec4 p=feat(textureLod(atlas,uv0,{j-1}.0));
            vec4 q=feat(textureLod(atlas,uv0,{j}.0));
            for(int k=0;k<9;k++) {{y[k]=affine26({93+21*n},k,p,q);}}
        }} else """)
    return AFFINE+shader22.once(s,old_call,''.join(lines)+'{'+old_call+'}')


def layers(arm,i):
    left = LAYOUT[layout(arm)][i]
    right = LAYOUT[layout(arm)][min(5,i+1)]
    return left,right,tuple(dict.fromkeys(left+right))


def tap(i):
    return f'vec4 f{i}=feat(textureLod(atlas,uv0,{i}.0));'


def mix(i,j):
    return f'f{i}' if i==j else f'mix(f{i},f{j},t)'


def interval(arm,i):
    (a,b),(c,d),reads = layers(arm,i)
    left = f'affine26({21*i},j,f{a},f{b})'
    right = f'affine26({21*(i+1)},j,f{c},f{d})'
    body = tap(a)+tap(b)
    if i==5:
        return body+'for(int j=0;j<9;j++){y[j]='+left+';}'
    body += 'if(t==0.0){for(int j=0;j<9;j++){y[j]='+left+';}return;}'
    body += ''.join(tap(k) for k in reads[2:])
    if (i%2==1) != xr(arm):
        return body+'for(int j=0;j<9;j++){y[j]=mix('+left+','+right+',t);}'
    k = 126+13*(i//2)
    return body+f"""
        vec4 ma={mix(a,c)};
        vec4 mb={mix(b,d)};
        vec2 h=vec2(dot(weights[{k}],f{c})+dot(weights[{k+1}],f{d}),
                    dot(weights[{k+2}],f{c})+dot(weights[{k+3}],f{d}));
        for(int j=0;j<9;j++){{
            vec4 r=weights[{k+4}+j];
            y[j]=affine26({21*i},j,ma,mb)+t*(dot(r.xy,h)+r.z);
        }}"""


def decoder(arm):
    if arch(arm)=='B0':
        return shader21.core('B0')
    if arm in EXTRAS:
        return extra(arm)
    if base_arm(arm)=='g2_full':
        return shader22.decoder('V2' if arm=='g2_v2' else 'V6')
    # Godot spatial scopes differ from GLSL for local declarations inside case blocks.
    helpers = ''.join(f'void span26_{i}(vec2 uv0, float t, out float y[9]) {{\n'+
                      interval(arm,i)+'\n}\n' for i in range(6))
    body = '\n'.join(('case '+str(i)+':' if i<5 else 'default:')+
                     f' span26_{i}(uv0,t,y); break;' for i in range(6))
    tail = shader21.core('G2').split('    rgb=clamp',1)[1]
    return AFFINE+"""
vec4 feat(vec4 v) {return (v-0.5)*(255.0/256.0);}
""" + helpers + """
void linear26(vec2 uv0, float lod, out float y[9]) {
    float t=fract(lod);
    switch(int(floor(lod))) {
"""+body+"""
    }
}
void read_head(vec2 uv0,float lod,out vec3 rgb,out vec3 enc,out vec3 rma) {
    float y[9];
    linear26(uv0,lod,y);
    rgb=clamp"""+tail


def spatial(arm):
    if arm in ('reference','bc7','mask'):
        return old.shader(arm)
    original = old.shader('b0_full' if arch(arm)=='B0' else 'g2_full')
    if arch(arm)=='B0':
        return original
    s = shader22.once(original,'weights[93]',f'weights[{vec_count(arm)}]')
    return shader22.once(s,shader21.core('G2'),decoder(arm))


def fetch(arm):
    if arch(arm)=='B0':
        return 'return textureLod(atlas,p,l)+textureLod(coarse,p,max(l-1.0,0.0));'
    s = 'switch(int(floor(l))){\n'
    for i in range(6):
        _,_,reads = layers(arm,i)
        taps = [f'textureLod(atlas,p,{k}.0)' for k in reads]
        s += 'case '+str(i)+': {vec4 v='+ '+'.join(taps[:2])+';'
        if len(taps)>2:
            s += 'if(fract(l)>0.0){v+='+'+'.join(taps[2:])+';}'
        s += 'return v;}\n'
    return s+'}\nreturn vec4(0.0);'


def compute(arm,probes,part='full'):
    require(part in ('full','fetch','math'),'Invalid probe type')
    header = shader22.compute('V0' if arch(arm)=='B0' else 'V6').split('vec4 feat(')[0]
    header = header.split('float w(int k)')[0]
    header = header.replace('weights[93]',f'weights[{vec_count(arm)}]')
    d = decoder(arm)
    if part=='math':
        # Mode zero remains the real probe, retaining bindings on all drivers.
        d = """
vec4 fake26(sampler2D tex,vec2 x,float l) {
    if(mode==0) return textureLod(tex,x,l);
    return fract(vec4(x,x.yx)+vec4(0.01,0.03,0.07,0.09)*l);
}
""" + d.replace('textureLod(','fake26(')
    if part=='fetch':
        d += 'vec4 fetch26(vec2 p,float l) {'+fetch(arm)+'}\n'
    return header+d+"""
void main(){
    ivec2 xy=ivec2(gl_GlobalInvocationID.xy);
    int k=xy.y*screen_w+xy.x;
    if (xy.x>=screen_w || xy.y>=h || k>=count) return;
    vec2 p=(vec2(xy)+0.5)/vec2(screen_w,h);
    float l=float(mode-1)*0.5;
    if(mode==0){p=points[k].xy;l=points[k].z;}
    if(mode==12) l=p.x*5.0;
    if(mode==13) l=(xy.x<screen_w/2)?0.5:1.5;
    if(mode==14) l=((xy.x & 3)<2)?0.5:1.5;
    if(mode==15) l=points["""+str(probes)+"""+k/4][k%4];
""" + ('    if(mode!=0){values[k]=dot(fetch26(p,l),vec4(0.1,0.4,0.2,0.3));return;}\n' if part=='fetch' else '') + """
    vec3 a,b,c;
    read_head(p,l,a,b,c);
    if (mode==0) {
        for(int j=0;j<3;j++){
            values[k*9+j]=a[j];values[k*9+3+j]=b[j];values[k*9+6+j]=c[j];
        }
    } else {
        values[k]=dot(a,vec3(0.25,0.5,0.75))+dot(b,vec3(0.6,0.7,0.8))+dot(c,vec3(0.2,0.3,0.4));
    }
}
"""
