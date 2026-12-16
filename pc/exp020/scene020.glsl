// The prefix supplies C and either the exact EXP-019B attribute decoder or
// three uncompressed linear, signed-normal RGBA32F source textures.
layout(std430,binding=0) writeonly buffer RenderTarget { vec4 pixels[]; };
uniform ivec2 extent;
uniform vec4 lens;    // source texels per pixel, vertical stretch, perspective, shift U
uniform vec2 jitter;
uniform float sourceSide;
uniform vec3 viewDir, lightDir;
uniform int maxTaps;
uniform int xBase, stripWidth;

vec2 surface(vec2 p) {
    float z=1.-lens.z*p.y/float(extent.y);
    return vec2(.5+lens.w,.5)+lens.x/sourceSide*vec2(p.x,lens.y*p.y)/z;
}

vec3 linearColor(vec3 c) {
    return mix(pow((c+.055)/1.055,vec3(2.4)),c/12.92,lessThanEqual(c,vec3(.04045)));
}

vec3 toSRGB(vec3 c) {
    return mix(1.055*pow(c,vec3(1./2.4))-.055,12.92*c,lessThanEqual(c,vec3(.0031308)));
}

vec3 brdf(vec3 color, vec3 n, float r, float metal, float ao) {
    n=n/max(length(n),1e-8);
    vec3 v=normalize(viewDir), l=normalize(lightDir), h=normalize(l+v);
    float nl=clamp(dot(n,l),0.,1.);
    float nv=clamp(dot(n,v),1e-4,1.);
    float nh=clamp(dot(n,h),0.,1.);
    r=max(.045,r);
    float a2=r*r*r*r, d=nh*nh*(a2-1.)+1.;
    float D=a2/max(3.141592654*d*d,1e-8);
    float k=(r+1.)*(r+1.)*.125;
    float G=nv/(nv*(1.-k)+k)*nl/(nl*(1.-k)+k);
    vec3 F0=mix(vec3(.04),color,metal);
    vec3 F=mix(F0,vec3(1.),pow(1.-clamp(dot(v,h),0.,1.),5.));
    return (D*G*F/max(4.*nv*nl,1e-4)+(1.-F)*(1.-metal)*color/3.141592654)*2.6*nl+.08*color*ao;
}

#ifdef REFERENCE
layout(binding=0) uniform sampler2D source0;
layout(binding=1) uniform sampler2D source1;
layout(binding=2) uniform sampler2D source2;
vec3 referenceAt(vec2 uv) {
    vec4 a=textureLod(source0,uv,0.);
    vec4 b=textureLod(source1,uv,0.);
    vec4 c=textureLod(source2,uv,0.);
#if C == 10
    return brdf(a.xyz,vec3(a.w,b.xy),b.z,b.w,c.x);
#else
    return brdf(a.xyz,vec3(a.w,b.xy),b.z,0.,b.w);
#endif
}
#endif

void main(){
    ivec2 q=ivec2(gl_GlobalInvocationID.xy);
    if(q.x>=stripWidth || q.y>=extent.y) return;
    q.x+=xBase;
    vec2 p=vec2(q)+.5+jitter-.5*vec2(extent);
    float z=1.-lens.z*p.y/float(extent.y);
    // Major/minor radii and direction from J J^T in source-texel space.
    float xx=lens.x/z, xy=xx*lens.z*p.x/(float(extent.y)*z), yy=xx*lens.y/z;
    float a=xx*xx+xy*xy, b=xy*yy, d=yy*yy;
    float top=.5*(a+d+length(vec2(a-d,2.*b)));
    float major=sqrt(top), minor=xx*yy/major;
    int taps=clamp(int(ceil(major/max(1.,minor))),1,maxTaps);
    float lod=clamp(log2(max(minor,major/float(taps))),0.,5.);
    vec3 hdr=vec3(0.);
#ifdef REFERENCE
    for(int j=0;j<SS;++j) for(int i=0;i<SS;++i) {
        vec2 offset=(vec2(i,j)+.5)/float(SS)-.5;
        hdr+=referenceAt(surface(p+offset));
    }
    hdr/=float(SS*SS);
#else
    vec2 axis=abs(b)>1e-6 ? normalize(vec2(b,top-a)) : (a>=d ? vec2(1,0) : vec2(0,1));
    vec2 uv=surface(p), axisUV=axis*(major/sourceSide);
    vec3 baseColor=vec3(0.), normal=vec3(0.);
    float rough=0.,metal=0.,ao=0.;
    for(int j=0;j<taps;++j) {
        float v[C];
        attributes(uv+axisUV*((float(j)+.5)/float(taps)-.5),lod,v);
        baseColor+=linearColor(vec3(v[0],v[1],v[2]));
        normal+=2.*vec3(v[3],v[4],v[5])-1.;
        rough+=v[6];
#if C == 10
        metal+=v[7];
#endif
        ao+=v[C-2];
    }
    float inv=1./float(taps);
    hdr=brdf(baseColor*inv,normal,rough*inv,metal*inv,ao*inv);
#endif
    pixels[q.y*extent.x+q.x]=vec4(toSRGB(hdr/(1.+hdr)),lod);
}
