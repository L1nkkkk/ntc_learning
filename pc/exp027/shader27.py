"""LRO 027. Generate plain GLSL 450. No vendor intrinsics or per-pixel MLP."""
import re
import numpy as np
import chain27
import shader26 as old

B, X, DIRECT = 'b0_full', 'shift_xr2', 'bc7'
BASE = (DIRECT, B, X)
CHAIN = ('C2_static', 'C2_dynamic', 'C2_wave', 'C3_static')
VARIANTS = BASE + ('V1', 'V2', 'V3', 'V4', 'V5') + CHAIN + ('AF6', 'AF5')
OPTIONAL = ('V4', 'V5', 'C2_wave')
EXTRA = ('mix12_23', 'mix23_34', 'mix12_34')
TYPES = ('vec3', 'vec4', 'float')


def buffers(b0, xr, bridge):
    x = old.pack(X, xr)
    v = chain27.reorder(x)
    return {DIRECT: b'', B: old.pack(B, b0).tobytes(), X: x.tobytes(), 'V1': x.tobytes(),
            'V2': v.tobytes(), 'V3': v.astype('<f2').tobytes(), 'V4': v.astype('<f2').tobytes(),
            'V5': xr + bytes(12), 'AF6': v.tobytes(), 'AF5': v.tobytes(),
            **{tag: bridge[int(tag[1])].tobytes() for tag in CHAIN}}


def output(j):
    return 'o'+str(j//3)+'.'+'xyz'[j%3]


def no_array():
    """Same switch and fetch schedule as V0. Unroll the nine output assignments."""
    code = old.decoder(X)
    code = code.replace('out float y[9]', 'out vec3 o0,out vec3 o1,out vec3 o2')
    code = code.replace('float y[9];', 'vec3 o0,o1,o2;').replace(',y);', ',o0,o1,o2);')
    def expand(m):
        return ''.join('{'+re.sub(r'\bj\b', str(j), m.group(1))+'}' for j in range(9))
    code = re.sub(r'for\(int j=0;j<9;j\+\+\)\{([^{}]+)\}', expand, code)
    for j in range(9):
        code = code.replace(f'y[{j}]', output(j))
    if 'y[' in code:
        raise ValueError('Unexpected V0 shader template')
    return code


def decode(tag, side):
    half = tag in ('V4', 'V5')
    compact = tag == 'V5'
    packed = half or tag == 'V3'
    v3, v4, f = ('f16vec3', 'f16vec4', 'float16_t') if half else TYPES
    prologue = ''
    if packed:
        prologue += f"""
{v4} load4(int k) {{
    uvec4 bits=weights[k/2];
    uvec2 u=(k%2==0)?bits.xy:bits.zw;
    return {v4}(vec4(unpackHalf2x16(u.x),unpackHalf2x16(u.y)));
}}
"""
    def load(k):
        return f'load4({k})' if packed else f'weights[{k}]'

    def scalar(k):
        return f'{load(k//4)}[{k%4}]'

    def affine(idx, j, a, b):
        if compact:
            g = (idx+1)//2
            k = 18*g+2*j
            bias = scalar(288+9*g+j)
        else:
            k = f'21*{idx}+{2*j}'
            bias = f'{load(f"21*{idx}+{18+j//4}")}[{j%4}]'
        return f'(dot({load(k)},{a})+dot({load(str(k)+"+1")},{b})+{bias})'

    def rank_vars(k, a, b, r, name):
        terms = [f'dot({load(f"{k}+{2*j}")},{a})+dot({load(f"{k}+{2*j+1}")},{b})' for j in range(r)]
        vec = ('f16vec' if half else 'vec')+str(r)
        return f'{vec} {name}={vec}('+','.join(terms)+');\n'

    def delta(k, j, r):
        b = load(f'{k}+{2*r+j}')
        return f'(dot({b}.{"xy" if r==2 else "xyz"},proj)+{b}.{"z" if r==2 else "w"})'

    def compact_end(i, j, a, b):
        v = affine(i, j, a, b)
        if i in (0, 5):
            return v
        k = (i-1)//2
        coeff = f'{v4}('+','.join([scalar(356+18*k+2*j), scalar(357+18*k+2*j),
                                    scalar(392+9*k+j), f'{f}(0.0)'])+')'
        return f'({v}+{f}({"-" if i%2 else ""}0.5)*(dot({coeff}.xy,p{i})+{coeff}.z))'

    def dual(i):
        # Expanded weights for D1,D3 were swapped once at load. V5 stores raw bases.
        left = ('c','lo') if i else ('lo','c')
        right = ('c','hi') if i == 4 else (('hi','c') if i else ('c','lo'))
        setup = ''
        if compact:
            if not i:
                right = left
            if i == 2:
                right = ('c','hi')
            for idx, (a,b) in [(i,left),(i+1,right)]:
                if idx not in (0, 5):
                    setup += rank_vars(81+4*((idx-1)//2), a, b, 2, 'p'+str(idx))
        fn = compact_end if compact else affine
        return setup+''.join(f'{output(j)}=mix({fn(i,j,*left)},{fn(i+1,j,*right)},t);\n' for j in range(9))

    def single(i):
        if compact:
            # Signed pair: base(mix) + rank([-0.5*(1-t)*lo+0.5*t*hi, (t-0.5)*c]).
            g = (i-1)//2
            s = rank_vars(81+4*g, f'({f}(0.5)*(t*hi-({f}(1.0)-t)*lo))',
                          f'((t-{f}(0.5))*c)', 2, 'proj')
            for j in range(9):
                b, d = 356+18*g+2*j, 392+9*g+j
                s += (f'{output(j)}={affine(i,j,"m","c")}+{scalar(b)}*proj.x+'
                      f'{scalar(b+1)}*proj.y+(t-{f}(0.5))*{scalar(d)};\n')
            return s
        r = 3 if tag == 'C3_static' and i == 2 else 2
        if isinstance(i, str):
            k = f'(126+13*({i}-1))'
        elif tag in CHAIN:
            k = 126+13*(i-1)+int(i == 3 and tag == 'C3_static')*2
        else:
            k = 126+13*(i//2)
        s = rank_vars(k, 'c', 'hi', r, 'proj')
        return s+''.join(f'{output(j)}={affine(i,j,"c","m")}+t*{delta(k,j,r)};\n' for j in range(9))

    if tag == 'C2_dynamic':
        body = single('i')
    elif tag == 'C2_wave':
        # All live lanes participate in the reduction on each pass. At most three keys.
        body = """
bool pending=true;
for(int pass=0;pass<3;pass++){
    int key=subgroupMin(pending?i:7);
    if(key==7) break;
    if(i==key && pending){
""" + single('key') + """
        pending=false;
    }
}
"""
    else:
        mid = single(2) if tag in CHAIN else dual(2)
        body = 'switch(i){case 1:{'+single(1)+'break;}case 2:{'+mid+'break;}default:{'+single(3)+'break;}}'
    sampler = 'return textureLod(atlas,uv,k);'
    if tag in ('AF5','AF6'):
        # Same physical UV offsets for every layer. AF5 is a discontinuity diagnostic.
        gate = 'if(drop) return textureLod(atlas,uv,k);' if tag == 'AF5' else ''
        sampler = gate+f'vec2 d=vec2(2.0/{side}.0,0.0);return 0.5*(textureLod(atlas,uv-d,k)+textureLod(atlas,uv+d,k));'
    return prologue+f"""
{v4} feat(vec4 a){{return ({v4}(a)-{f}(0.5))*{f}(0.99609375);}}
vec4 get27(vec2 uv,float k,bool drop){{{sampler}}}
void read_head(vec2 uv0,float lod,out vec3 rgb,out vec3 enc,out vec3 rma){{
    int i=min(4,int(floor(lod)));
    float u=lod-float(i);
    {f} t={f}(u);
    {v3} o0={v3}(0.0),o1={v3}(0.0),o2={v3}(0.0);
    if(i==0){{
        {v4} lo=feat(get27(uv0,0.0,false)),c=feat(get27(uv0,1.0,false));
        {dual(0)}
    }}else{{
        {v4} lo=feat(get27(uv0,float(i-1),u>0.5));
        {v4} c=feat(get27(uv0,float(i),false));
        {v4} hi=feat(get27(uv0,float(i+1),u<=0.5));
        {v4} m=mix(lo,hi,t);
        if(i==4){{{dual(4)}}}else{{{body}}}
    }}
    rgb=vec3(clamp(o0,{v3}(0.0),{v3}(1.0)));
    {v3} n=clamp(o1,{v3}(0.0),{v3}(1.0))*{f}(2.0)-{f}(1.0);
    enc=vec3({f}(0.5)+{f}(0.5)*n/max(length(n),{f}(0.000001)));
    rma=vec3(clamp(o2,{v3}(0.0),{v3}(1.0)));
}}
"""


def compute(tag, count, side):
    tpl = old.compute(B if tag == B else X, count)
    head, main = tpl.split('void main(){')
    if tag not in (B, X):
        head = head.split('float affine26')[0]
        if tag == DIRECT:
            head = head.replace('layout(std140,set=0,binding=2) uniform Params {vec4 weights[152];};',
                                'layout(set=0,binding=1) uniform sampler2D norm27;\n'
                                'layout(set=0,binding=2) uniform sampler2D orm27;')
            head += """
void read_head(vec2 uv,float l,out vec3 a,out vec3 b,out vec3 c){
    a=textureLod(atlas,uv,l).xyz;
    vec3 n=textureLod(norm27,uv,l).xyz*2.0-1.0;
    b=0.5+0.5*n/max(length(n),0.000001);
    c=textureLod(orm27,uv,l).xyz;
}
"""
        else:
            if tag in CHAIN:
                head = head.replace('[152]', '[167]' if tag == 'C3_static' else '[165]')
            if tag in ('V3', 'V4', 'V5'):
                head = head.replace('vec4 weights[152]', 'uvec4 weights[52]' if tag == 'V5' else 'uvec4 weights[76]')
            if tag in ('V4', 'V5', 'C2_wave'):
                ext = 'GL_KHR_shader_subgroup_arithmetic' if tag == 'C2_wave' else 'GL_EXT_shader_explicit_arithmetic_types_float16'
                head = head.replace('#version 450', '#version 450\n#extension '+ext+' : require')
            head += no_array() if tag == 'V1' else decode(tag, side)
    main = main.replace('    vec3 a,b,c;', '''    if(mode==16) l=((xy.x & 3)<2)?1.5:2.5;
    if(mode==17) l=((xy.x & 3)<2)?2.5:3.5;
    if(mode==18) l=((xy.x & 3)<2)?1.5:3.5;
    vec3 a,b,c;''')
    return head+'void main(){'+main


def spatial(tag):
    if tag in BASE:
        return old.spatial(tag)
    if tag != 'C2_static':
        raise ValueError(tag)
    original = old.spatial(X)
    return original.replace('weights[152]', 'weights[165]').replace(old.decoder(X), decode(tag, 1024))
