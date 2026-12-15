// EXP-009 Reference GLSL (#version 450): FNTC-G2-SCA + Baselines
// Variants: 0 G2 Original, 1 G2 Bias, 2 G2 Scalar, 3 G2-SCA4, 4 G2-SCA8,
//           5 G2-SCA8-Bias, 6 G2-PerGroup8, 7 G2-Full, 8 G2-SharedGain.
// Includes D1_Bias (3-fetch merged) and Dual-texture B0/B1 reference decode.
#version 450

layout(set = 0, binding = 0) uniform sampler2D u_SharedFeatureTex;
layout(set = 0, binding = 1) uniform sampler2D u_DualFeatureTex0;
layout(set = 0, binding = 2) uniform sampler2D u_DualFeatureTex1;

layout(std140, set = 0, binding = 3) uniform FNTCParams {
    vec4 W_A[9];
    vec4 W_B[9];
    vec4 ScaleA[16];       // per-group (or [0] when shared) finer-branch 4-ch scale
    vec4 ScaleB[16];       // per-group (or [0] when shared) coarser-branch 4-ch scale
    vec4 BiasSharedPacked[3];
    vec4 BiasPacked[30];   // per-LOD bias 10 x 3 vec4
    int  MaxMip;
    vec2 TexSize;
    float Reserved;
} u_P;

const int SCA_VARIANT = 4;
const bool SCA_BOUNDARY_CLAMP_LAST = true;
const int NUM_OUT_CHANNELS = 9;

vec4 samplePhysMipSafe(vec2 uv, int mipIdx) {
    if (mipIdx > u_P.MaxMip) {
        if (!SCA_BOUNDARY_CLAMP_LAST) return vec4(0.0);
        mipIdx = u_P.MaxMip;
    }
    return textureLod(u_SharedFeatureTex, uv, float(mipIdx));
}

float sharedBias(int c) {
    int v = c / 4;
    int k = c % 4;
    return u_P.BiasSharedPacked[v][k];
}

float perLodBias(int lod, int c) {
    return u_P.BiasPacked[lod * 3 + (c / 4)][c % 4];
}

// Core EXP-009 G2-SCA continuous decoder
// Intra-group: scaleA = mad(t, deltaA, 1); scaleB = mad(t, deltaB, 1); A*=scaleA; B*=scaleB;
// One Affine Decoder after feature mixing. Cross-group: Z = (1-t)(s*X_k) + t X_{k+1}.
// Clamp[0,1] and Normal normalize happen only after the final Affine Decoder.
void decodeG2SCA(vec2 uv, float lambdaLod, out vec3 albedoSRGB, out vec3 normalGL, out vec3 scalars) {
    float lc = clamp(lambdaLod, 0.0, float(u_P.MaxMip));
    int l0 = int(floor(lc));
    int l1 = min(l0 + 1, u_P.MaxMip);
    float t = lc - float(l0);
    int k = l0 >> 1;
    int m0 = k << 1;
    int m1 = m0 + 1;

    vec4 sA = (SCA_VARIANT == 6 || SCA_VARIANT == 7) ? u_P.ScaleA[k] : u_P.ScaleA[0];
    vec4 sB = (SCA_VARIANT == 6 || SCA_VARIANT == 7) ? u_P.ScaleB[k] : u_P.ScaleB[0];
    if (SCA_VARIANT == 0 || SCA_VARIANT == 1) { sA = vec4(1.0); sB = vec4(1.0); }
    else if (SCA_VARIANT == 2) { sA = vec4(sA.x); sB = vec4(1.0); }
    else if (SCA_VARIANT == 3) { sB = vec4(1.0); }

    vec4 fA, fB;
    bool crossGroup = ((l1 >> 1) != k) && (t > 1e-6);
    if (!crossGroup) {
        vec4 deltaA = sA - 1.0;
        vec4 deltaB = sB - 1.0;
        vec4 scaleA_t = mix(vec4(1.0), sA, t); // equivalent to mad(t, deltaA, 1)
        vec4 scaleB_t = mix(vec4(1.0), sB, t);
        fA = samplePhysMipSafe(uv, m0) * scaleA_t;
        fB = samplePhysMipSafe(uv, m1) * scaleB_t;
    } else {
        vec4 xkA = samplePhysMipSafe(uv, m0) * sA;
        vec4 xkB = samplePhysMipSafe(uv, m1) * sB;
        vec4 xnA = samplePhysMipSafe(uv, m0 + 2);
        vec4 xnB = samplePhysMipSafe(uv, m0 + 3);
        fA = mix(xkA, xnA, t);
        fB = mix(xkB, xnB, t);
    }

    float ch[9];
    for (int c = 0; c < 9; ++c) {
        float b;
        if (SCA_VARIANT == 0 || SCA_VARIANT == 2 || SCA_VARIANT == 3 || SCA_VARIANT == 4 || SCA_VARIANT == 6 || SCA_VARIANT == 8) {
            b = sharedBias(c);
        } else {
            b = mix(perLodBias(l0, c), perLodBias(l1, c), t);
        }
        ch[c] = clamp(dot(u_P.W_A[c], fA) + dot(u_P.W_B[c], fB) + b, 0.0, 1.0);
    }
    albedoSRGB = vec3(ch[0], ch[1], ch[2]);
    normalGL = normalize(vec3(ch[3], ch[4], ch[5]) * 2.0 - 1.0);
    scalars = vec3(ch[6], ch[7], ch[8]);
}

// D1_Bias reference: fixed odd/even physical role, 3-fetch merged continuous decode
void decodeD1Bias(vec2 uv, float lambdaLod, out vec3 albedoSRGB, out vec3 normalGL, out vec3 scalars) {
    float lc = clamp(lambdaLod, 0.0, float(u_P.MaxMip));
    int l0 = int(floor(lc));
    int l1 = min(l0 + 1, u_P.MaxMip);
    float t = lc - float(l0);
    int a0 = l0 + (l0 & 1); int b0 = l0 + 1 - (l0 & 1);
    int a1 = l1 + (l1 & 1); int b1 = l1 + 1 - (l1 & 1);
    vec4 fA = (a0 == a1) ? samplePhysMipSafe(uv, a0)
                         : mix(samplePhysMipSafe(uv, a0), samplePhysMipSafe(uv, a1), t);
    vec4 fB = (b0 == b1) ? samplePhysMipSafe(uv, b0)
                         : mix(samplePhysMipSafe(uv, b0), samplePhysMipSafe(uv, b1), t);
    float ch[9];
    for (int c = 0; c < 9; ++c) {
        float bias = (l0 == l1) ? perLodBias(l0, c) : mix(perLodBias(l0, c), perLodBias(l1, c), t);
        ch[c] = clamp(dot(u_P.W_A[c], fA) + dot(u_P.W_B[c], fB) + bias, 0.0, 1.0);
    }
    albedoSRGB = vec3(ch[0], ch[1], ch[2]);
    normalGL = normalize(vec3(ch[3], ch[4], ch[5]) * 2.0 - 1.0);
    scalars = vec3(ch[6], ch[7], ch[8]);
}

// Dual-texture B0/B1 reference (both textures trilinear -> 4 bilinear-equivalent fetches)
vec4 sampleDualTrilinear(sampler2D tex, vec2 uv, float lodTex, int maxMip) {
    float lc = clamp(lodTex, 0.0, float(maxMip));
    int l0 = int(floor(lc));
    int l1 = min(l0 + 1, maxMip);
    float t = lc - float(l0);
    return mix(textureLod(tex, uv, float(l0)), textureLod(tex, uv, float(l1)), t);
}

void decodeDualB0B1(vec2 uv, float lambdaLod, int maxMip0, int maxMip1, float log2ResRatio,
                    out vec3 albedoSRGB, out vec3 normalGL, out vec3 scalars) {
    vec4 fA = sampleDualTrilinear(u_DualFeatureTex0, uv, lambdaLod, maxMip0);
    vec4 fB = sampleDualTrilinear(u_DualFeatureTex1, uv, lambdaLod + log2ResRatio, maxMip1);
    float ch[9];
    for (int c = 0; c < 9; ++c) {
        ch[c] = clamp(dot(u_P.W_A[c], fA) + dot(u_P.W_B[c], fB) + sharedBias(c), 0.0, 1.0);
    }
    albedoSRGB = vec3(ch[0], ch[1], ch[2]);
    normalGL = normalize(vec3(ch[3], ch[4], ch[5]) * 2.0 - 1.0);
    scalars = vec3(ch[6], ch[7], ch[8]);
}
