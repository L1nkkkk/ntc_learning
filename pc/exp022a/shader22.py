"""Frozen 021B nine-output decoder. Only the parameter layout and named contrasts vary."""
import numpy as np

import shader21 as base

AF1 = tuple(f'V{i}' for i in range(8))
AF4 = ('V0', 'V1', 'V8')
RD = AF1 + ('V9',)
ALIGNED = ('V3', 'V4', 'V6', 'V9')
FIXED = ('V2', 'V4', 'V6', 'V9')
EVEN = ('V5', 'V6')


def pack(params, arm):
    """Unpack deployed halves once. Never round a folded coefficient back to half."""
    v = np.frombuffer(params, '<f2').astype('<f4')
    if arm not in (*AF1, 'V8', 'V9') or v.size != (81 if arm == 'V0' else 372):
        raise ValueError(f'Wrong nine-channel parameters for {arm}')
    if arm == 'V0':
        return np.pad(v, (0, 3))
    w, b, a, r, c = (z.reshape(3, *shape) for z, shape in zip(
        np.split(v, [216, 243, 291, 345]), [(9, 8), (9,), (2, 8), (9, 2), (9,)]))
    if arm in EVEN or arm == 'V7':
        # Fixed summation order keeps hashes independent of the host's BLAS.
        delta = r[:, :, 0:1]*a[:, 0:1, :] + r[:, :, 1:2]*a[:, 1:2, :]
        lo, bias = w - .5*delta, b - .5*c
        if arm == 'V7':
            wf = np.stack((lo, w + .5*delta), axis=1)
            bf = np.stack((bias, b + .5*c), axis=1)
            return np.pad(np.concatenate((wf.ravel(), bf.ravel())), (0, 2))
        w[:], b[:] = lo, bias
    if arm in ALIGNED:
        return np.concatenate((w.reshape(3, 18, 4), a.reshape(3, 4, 4),
                               np.concatenate((r, b[..., None], c[..., None]), axis=2)), axis=1).ravel()
    return v


def size(arm):
    return {'V0': 336, 'V7': 1952}.get(arm, 1488)


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError('Shader template changed at ' + old[:70])
    return s.replace(old, new)


def groups(arm):
    """A literal group is a compile-time address opportunity, not a guarantee of inlining."""
    direct = arm in ALIGNED
    half = arm == 'V9'
    f, f2, f4 = ('float16_t', 'f16vec2', 'f16vec4') if half else ('float', 'vec2', 'vec4')
    block = base.core('G2')
    if direct:
        dot = lambda n, v: f'dot({f4}(weights[k+{n}]),{v})'
        prefix = f"""
vec4 feat(vec4 v) {{return (v - 0.5) * (255.0 / 256.0);}}
{f} proj22(int k, {f4} a, {f4} b) {{
    return {dot(0, 'a')} + {dot(1, 'b')};
}}
"""
        start = '    int off=g*31;\n'
        perp = f'    {f2} p = {f2}(proj22(off+18,a,b),proj22(off+20,a,b));\n'
        row = f'        {f4} z = {f4}(weights[off+22+j]);\n'
        main = 'proj22(off+2*j,a,b)+z.z'
        residual = 'dot(z.xy,p)+z.w'
    else:
        prefix = block[:block.index('void group_value')]
        start = ''
        perp = '    vec2 p = vec2(project_axis(243+g*16,a,b),project_axis(251+g*16,a,b));\n'
        row = '        int r=g*9+j;\n'
        main = 'd8(r,a,b)+w(216+r)'
        residual = 'dot(vec2(w(291+2*r),w(292+2*r)),p)+w(345+r)'
    code = prefix + f"""
void eval22(vec2 uv0, int g, float s, out float y[9]) {{
    {f4} a = {f4}(feat(textureLod(atlas,uv0,float(g*2))));
    {f4} b = {f4}(feat(textureLod(atlas,uv0,float(g*2+1))));
""" + start
    if arm in EVEN:
        # The right side of every cross-group interval also hits this branch.
        code += '    if (s==0.0) {\n        for (int j=0; j<9; j++) {\n' + row
        code += f'            y[j]={main};\n        }}\n        return;\n    }}\n'
    code += perp + '    for (int j=0; j<9; j++) {\n' + row
    code += f'        y[j]=float({main}+{f}(s)*({residual}));\n    }}\n}}\n'
    code += 'void group_value(vec2 uv0, int g, float s, out float y[9]) {\n'
    if arm in FIXED:
        code += """    switch (g) {
        case 0: eval22(uv0,0,s,y); break;
        case 1: eval22(uv0,1,s,y); break;
        default: eval22(uv0,2,s,y); break;
    }
"""
    else:
        code += '    eval22(uv0,g,s,y);\n'
    body = block[block.index('void read_head'):]
    if arm in EVEN:
        body = once(body, 'i/2,t-0.5,y', 'i/2,t,y')
        body = once(body, 'i/2,0.5,y', 'i/2,1.0,y')
        body = once(body, 'i/2+1,-0.5,right_y', 'i/2+1,0.0,right_y')
    return code + '}\n' + body


def folded():
    old = base.core('G2')
    calls = '\n'.join(f'        case {i}: affine22(a,b,{i},y); break;' for i in range(5))
    code = old[:old.index('float project_axis')] + """
void affine22(vec4 a, vec4 b, int level, out float y[9]) {
    for (int j=0; j<9; j++) {
        int k=9*level+j;
        y[j]=d8(k,a,b)+w(432+k);
    }
}
void endpoint22(vec4 a, vec4 b, int level, out float y[9]) {
    switch (level) {
""" + calls + """
        default: affine22(a,b,5,y); break;
    }
}
void read_head(vec2 uv0,float lod,out vec3 rgb,out vec3 enc,out vec3 rma) {
    float y[9];
    int i=int(floor(lod));
    float t=fract(lod);
    int first=(i/2)*2;
    vec4 a=feat(textureLod(atlas,uv0,float(first)));
    vec4 b=feat(textureLod(atlas,uv0,float(first+1)));
    endpoint22(a,b,i,y);
    if (t>0.0 && i<5) {
        if (i%2==1) {
            a=feat(textureLod(atlas,uv0,float(first+2)));
            b=feat(textureLod(atlas,uv0,float(first+3)));
        }
        float z[9];
        endpoint22(a,b,i+1,z);
        for (int j=0;j<9;j++) {y[j]=mix(y[j],z[j],t);}
    }
"""
    return code + old[old.index('    rgb=clamp'):]


def prefilter():
    # Four identical footprints. Only move averaging before head postprocessing at l<=5.
    old = base.spatial('G2', 4)
    core = base.core('G2')
    extra = core[core.index('void group_value'):]
    extra = extra.replace('group_value(uv0,', 'avg_group(uv0,span,')
    extra = once(extra, 'void group_value(vec2 uv0,', 'void avg_group(vec2 uv0,vec2 span,')
    extra = once(extra, 'void read_head(vec2 uv0,', 'void avg_head(vec2 uv0,vec2 span,')
    extra = extra.replace('textureLod(atlas,uv0,', 'avg22(uv0,span,')
    helper = """
vec4 avg22(vec2 uv0,vec2 span,float l) {
    vec4 x=vec4(0.0);
    for(int j=0;j<4;j++) {
        x+=textureLod(atlas,uv0+span*((float(j)+0.5)*0.25-0.5),l)*0.25;
    }
    return x;
}
"""
    old = once(old, core, core + helper + extra)
    start = old.index('    a=vec3(0.0);')
    end = old.index('    ALBEDO=a;')
    return old[:start] + """    if (l<=5.0) {
        avg_head(UV,big,l,a,n,m);
        a=linear_color(a);
        n=n*2.0-1.0;
    } else {
""" + old[start:end] + '    }\n' + old[end:]


def decoder(arm):
    if arm in ('V0', 'V1'):
        return base.core('B0' if arm == 'V0' else 'G2')
    return folded() if arm == 'V7' else groups(arm)


def spatial(arm, af):
    if arm not in {1: AF1, 4: AF4}.get(af, ()):
        raise ValueError((arm, af))
    if arm == 'V8':
        return prefilter()
    src = base.spatial('B0' if arm == 'V0' else 'G2', af)
    if arm in ('V0', 'V1'):
        return src
    src = once(src, 'weights[93]', f'weights[{size(arm)//16}]')
    return once(src, base.core('G2'), decoder(arm))


def mask(af):
    # Red preserves the original material ID. Green/blue encode exact predicates, not sRGB bins.
    return once(base.spatial('mask', af), 'min(l/16.0,1.0),float(l>5.0)',
                'float(l==0.0),float(l>0.0 && l<1.0)')


PATTERNS = ('zero', 'half', 'cross', 'ramp', 'mixed')


def compute(arm):
    if arm not in RD:
        raise ValueError(arm)
    src = '#version 450\n'
    if arm == 'V9':
        src += '#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n'
    src += 'layout(local_size_x=8,local_size_y=8) in;\n'
    src += 'layout(set=0,binding=0) uniform sampler2D atlas;\n'
    if arm == 'V0':
        src += 'layout(set=0,binding=1) uniform sampler2D coarse;\n'
    src += ('layout(std140,set=0,binding=2) uniform Params {vec4 weights['
            + str(size(arm)//16) + '];};\n')
    return src + """
layout(std430,set=0,binding=3) readonly buffer Probe {vec4 points[];};
layout(std430,set=0,binding=4) writeonly buffer Result {float values[];};
layout(push_constant,std430) uniform Job {int mode; int screen_w; int h; int count;};
""" + decoder(arm) + """
void main() {
    ivec2 xy=ivec2(gl_GlobalInvocationID.xy);
    int k=xy.y*screen_w+xy.x;
    if (xy.x>=screen_w || xy.y>=h || k>=count) return;
    vec2 p=(vec2(xy)+0.5)/vec2(screen_w,h);
    float l=0.0;
    if (mode==0) {p=points[k].xy; l=points[k].z;}
    else if (mode==2) l=0.5;
    else if (mode==3) l=1.5;
    else if (mode==4) l=p.x*5.0;
    else if (mode==5) l=(xy.x & 3)<2?0.5:1.5;
    vec3 a,b,c;
    read_head(p,l,a,b,c);
    if (mode==0) {
        for(int j=0;j<3;j++) {
            values[k*9+j]=a[j]; values[k*9+3+j]=b[j]; values[k*9+6+j]=c[j];
        }
    } else {
        values[k]=dot(a,vec3(0.25,0.5,0.75))+dot(b,vec3(0.6,0.7,0.8))+dot(c,vec3(0.2,0.3,0.4));
    }
}
"""
