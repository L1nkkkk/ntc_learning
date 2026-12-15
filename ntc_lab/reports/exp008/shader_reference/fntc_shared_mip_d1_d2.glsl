// EXP-008 Reference GLSL (#version 450) Decoder for Single Standard RGBA ASTC Mip Pyramid
#version 450

layout(set = 0, binding = 0) uniform sampler2D u_SharedFeatureTex;
layout(std140, set = 0, binding = 1) uniform FNTCParams {
    vec4 W_A[9];
    vec4 W_B[9];
    vec4 ScaleA[10];
    vec4 ScaleB[10];
    vec4 BiasPacked[30]; // 10 LODs x 3 vec4s for 9-ch bias
    int  MaxMip;
    vec2 TexSize;
} u_P;

// Boundary rule at 1x1 tail: 1 = clamp_last (recommended), 0 = zero
#define BOUNDARY_CLAMP_LAST 1

vec4 samplePhysMip(vec2 uv, int mipIdx) {
    if (mipIdx > u_P.MaxMip) {
#if BOUNDARY_CLAMP_LAST
        mipIdx = u_P.MaxMip;
#else
        return vec4(0.0);
#endif
    }
    return textureLod(u_SharedFeatureTex, uv, float(mipIdx));
}

// Compute screen-space isotropic/anisotropic minor LOD from UV derivatives
float computeLambda(vec2 uv) {
    vec2 dx = dFdx(uv) * u_P.TexSize;
    vec2 dy = dFdy(uv) * u_P.TexSize;
    float rho2 = max(dot(dx, dx), dot(dy, dy));
    return clamp(0.5 * log2(max(rho2, 1e-8)), 0.0, float(u_P.MaxMip));
}

void decodeSharedMipD2(vec2 uv, float lambdaLod, out vec3 albedoSRGB, out vec3 normalGL, out vec3 scalars) {
    float lc = clamp(lambdaLod, 0.0, float(u_P.MaxMip));
    int l0 = int(floor(lc));
    int l1 = min(l0 + 1, u_P.MaxMip);
    float t = lc - float(l0);

    int a0 = l0 + (l0 & 1);
    int b0 = l0 + 1 - (l0 & 1);
    int a1 = l1 + (l1 & 1);
    int b1 = l1 + 1 - (l1 & 1);

    vec4 fA = (a0 == a1)
        ? mix(u_P.ScaleA[l0], u_P.ScaleA[l1], t) * samplePhysMip(uv, a0)
        : mix(u_P.ScaleA[l0] * samplePhysMip(uv, a0), u_P.ScaleA[l1] * samplePhysMip(uv, a1), t);
    vec4 fB = (b0 == b1)
        ? mix(u_P.ScaleB[l0], u_P.ScaleB[l1], t) * samplePhysMip(uv, b0)
        : mix(u_P.ScaleB[l0] * samplePhysMip(uv, b0), u_P.ScaleB[l1] * samplePhysMip(uv, b1), t);

    float ch[9];
    for (int c = 0; c < 9; ++c) {
        float b0_c = u_P.BiasPacked[l0 * 3 + (c / 4)][c % 4];
        float b1_c = u_P.BiasPacked[l1 * 3 + (c / 4)][c % 4];
        float b_c = mix(b0_c, b1_c, t);
        ch[c] = clamp(dot(u_P.W_A[c], fA) + dot(u_P.W_B[c], fB) + b_c, 0.0, 1.0);
    }
    albedoSRGB = vec3(ch[0], ch[1], ch[2]);
    normalGL = normalize(vec3(ch[3], ch[4], ch[5]) * 2.0 - 1.0);
    scalars = vec3(ch[6], ch[7], ch[8]);
}

// G2 Grouped Pair Continuous LOD (`(0,1), (2,3), ...`, 162 B FP16 decoder):
// Intra-group requires only 2 texture fetches; inter-group boundary requires 4 fetches + 1 shared decode.
void decodeSharedMipG2(vec2 uv, float lambdaLod, out vec3 albedoSRGB, out vec3 normalGL, out vec3 scalars) {
    float lc = clamp(lambdaLod, 0.0, float(u_P.MaxMip));
    int l0 = int(floor(lc));
    int l1 = min(l0 + 1, u_P.MaxMip);
    float t = lc - float(l0);

    int p0 = (l0 >> 1) << 1;
    int p1 = (l1 >> 1) << 1;
    vec4 fA = samplePhysMip(uv, p0);
    vec4 fB = samplePhysMip(uv, p0 + 1);
    if (p1 != p0 && t > 1e-6) {
        fA = mix(fA, samplePhysMip(uv, p1), t);
        fB = mix(fB, samplePhysMip(uv, p1 + 1), t);
    }
    float ch[9];
    for (int c = 0; c < 9; ++c) {
        float b_c = u_P.BiasPacked[c / 4][c % 4];
        ch[c] = clamp(dot(u_P.W_A[c], fA) + dot(u_P.W_B[c], fB) + b_c, 0.0, 1.0);
    }
    albedoSRGB = vec3(ch[0], ch[1], ch[2]);
    normalGL = normalize(vec3(ch[3], ch[4], ch[5]) * 2.0 - 1.0);
    scalars = vec3(ch[6], ch[7], ch[8]);
}
