"""Emit the same affine / rank-2 readout in Godot spatial and RD compute syntax."""


def core(arch):
    if arch not in ('B0', 'G2'):
        raise ValueError(arch)
    common = """
float w(int k) {return weights[k / 4][k % 4];}
float d8(int row, vec4 a, vec4 b) {
    return dot(weights[row * 2], a) + dot(weights[row * 2 + 1], b);
}
vec4 feat(vec4 v) {return (v - 0.5) * (255.0 / 256.0);}
"""
    # A starts at 243 (unaligned). B and c start at 291 and 345.
    if arch == 'G2':
        common += """
float project_axis(int k, vec4 a, vec4 b) {
    return dot(vec4(w(k),w(k+1),w(k+2),w(k+3)),a)
         + dot(vec4(w(k+4),w(k+5),w(k+6),w(k+7)),b);
}
void group_value(vec2 uv0, int g, float s, out float y[9]) {
    vec4 a = feat(textureLod(atlas,uv0,float(g*2)));
    vec4 b = feat(textureLod(atlas,uv0,float(g*2+1)));
    vec2 p = vec2(project_axis(243+g*16,a,b),project_axis(251+g*16,a,b));
    for (int j=0; j<9; j++) {
        int r=g*9+j;
        y[j]=d8(r,a,b)+w(216+r)+s*(dot(vec2(w(291+2*r),w(292+2*r)),p)+w(345+r));
    }
}
"""
        body = """
    int i=int(floor(lod));
    float t=fract(lod);
    if (i%2==0) {
        group_value(uv0,i/2,t-0.5,y);
    } else {
        group_value(uv0,i/2,0.5,y);
        if (i<5 && t>0.0) {
            float right_y[9];
            group_value(uv0,i/2+1,-0.5,right_y);
            for (int j=0;j<9;j++) {y[j]=mix(y[j],right_y[j],t);}
        }
    }
"""
    else:
        body = """
    vec4 a=feat(textureLod(atlas,uv0,lod));
    vec4 b=feat(textureLod(coarse,uv0,max(lod-1.0,0.0)));
    for (int j=0;j<9;j++) {y[j]=d8(j,a,b)+w(72+j);}
"""
    return common + """
void read_head(vec2 uv0,float lod,out vec3 rgb,out vec3 enc,out vec3 rma) {
    float y[9];
""" + body + """
    rgb=clamp(vec3(y[0],y[1],y[2]),vec3(0.0),vec3(1.0));
    vec3 n=clamp(vec3(y[3],y[4],y[5]),vec3(0.0),vec3(1.0))*2.0-1.0;
    enc=0.5+0.5*n/max(length(n),0.000001);
    rma=clamp(vec3(y[6],y[7],y[8]),vec3(0.0),vec3(1.0));
}
"""


def compute(arch):
    tex2 = 'layout(set=0,binding=1) uniform sampler2D coarse;\n' if arch == 'B0' else ''
    return """#version 450
layout(local_size_x=64) in;
layout(set=0,binding=0) uniform sampler2D atlas;
layout(std430,set=0,binding=2) readonly buffer Params {vec4 weights[];};
layout(std430,set=0,binding=3) readonly buffer Probe {vec4 points[];};
layout(std430,set=0,binding=4) writeonly buffer Result {float values[];};
""" + tex2 + core(arch) + """
void main() {
    int k=int(gl_GlobalInvocationID.x);
    vec3 a,b,c;
    read_head(points[k].xy,points[k].z,a,b,c);
    for (int i=0;i<3;i++) {
        values[k*9+i]=a[i]; values[k*9+3+i]=b[i]; values[k*9+6+i]=c[i];
    }
}
"""


def spatial(arch, af=1):
    if af not in (1, 4) or arch not in ('reference','imported','B0','G2','mask'):
        raise ValueError((arch, af))
    src = 'shader_type spatial;\n'
    if arch == 'mask':
        src += 'render_mode unshaded, fog_disabled;\nuniform float code;\n'
    src += """
uniform float source_side;
float footprint(vec2 dx, vec2 dy) {
    return max(log2(max(max(length(dx),length(dy))*source_side,0.00001)),0.0);
}
"""
    if arch == 'mask':
        # Image is read as sRGB8, including the ID and LOD channels.
        if af==4:
            src += """
float af_lod(vec2 dx,vec2 dy) {
    return length(dx)>length(dy)?footprint(dx*0.25,dy):footprint(dy*0.25,dx);
}
"""
        lod = 'af_lod' if af==4 else 'footprint'
        return src + """
void fragment() {
    float l="""+lod+"""(dFdx(UV),dFdy(UV));
    ALBEDO=vec3(code, min(l/16.0,1.0),float(l>5.0));
}
"""
    src += """
uniform vec3 factors;
vec3 linear_color(vec3 v) {
    return mix(v/12.92,pow((v+0.055)/1.055,vec3(2.4)),step(vec3(0.04045),v));
}
"""
    if arch == 'imported':
        return src + """
uniform sampler2D color_src : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D norm_src : filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D orm_src : filter_linear_mipmap_anisotropic, repeat_enable;
void fragment() {
    ALBEDO=texture(color_src,UV).rgb;
    NORMAL_MAP=texture(norm_src,UV).rgb;
    NORMAL_MAP_DEPTH=factors.x;
    vec3 orm=texture(orm_src,UV).rgb;
    ROUGHNESS=orm.g*factors.y;
    METALLIC=orm.b*factors.z;
    AO=orm.r;
}
"""
    names = ['tex_c','tex_n','tex_m']
    if arch != 'reference':
        names += ['atlas'] + (['coarse'] if arch == 'B0' else [])
        src += 'uniform vec4 weights[%d];\n' % (21 if arch == 'B0' else 93)
    for name in names:
        src += 'uniform sampler2D '+name+' : filter_linear_mipmap, repeat_enable;\n'
    if arch != 'reference':
        src += core(arch)
    src += """
void filtered(vec2 p,float l,out vec3 a,out vec3 n,out vec3 m) {
    a=textureLod(tex_c,p,l).rgb;
    n=textureLod(tex_n,p,l).rgb*2.0-1.0;
    m=textureLod(tex_m,p,l).rgb;
}
void material_at(vec2 p,float l,out vec3 a,out vec3 n,out vec3 m) {
"""
    if arch == 'reference':
        src += '    filtered(p,l,a,n,m);\n'
    else:
        src += """
    if (l<6.0) {
        read_head(p,min(l,5.0),a,n,m);
        a=linear_color(a);
        n=n*2.0-1.0;
        if (l>5.0) {
            vec3 u,v,q;
            filtered(p,0.0,u,v,q);
            a=mix(a,u,l-5.0);
            n=mix(n,v,l-5.0);
            m=mix(m,q,l-5.0);
        }
    } else {
        filtered(p,l-6.0,a,n,m);
    }
"""
    src += """
}
void fragment() {
    vec2 dx=dFdx(UV);
    vec2 dy=dFdy(UV);
    vec3 a,n,m;
"""
    if af == 1:
        src += '    material_at(UV,footprint(dx,dy),a,n,m);\n'
    else:
        src += """
    vec2 big=length(dx)>length(dy)?dx:dy;
    vec2 little=length(dx)>length(dy)?dy:dx;
    float l=footprint(big*0.25,little);
    a=vec3(0.0); n=vec3(0.0); m=vec3(0.0);
    for (int j=0;j<4;j++) {
        vec3 x,y,z;
        material_at(UV+big*((float(j)+0.5)*0.25-0.5),l,x,y,z);
        a+=x*0.25; n+=y*0.25; m+=z*0.25;
    }
"""
    return src + """
    ALBEDO=a;
    NORMAL_MAP=0.5+0.5*normalize(n);
    NORMAL_MAP_DEPTH=factors.x;
    ROUGHNESS=m.r*factors.y;
    METALLIC=m.g*factors.z;
    AO=m.b;
}
"""
