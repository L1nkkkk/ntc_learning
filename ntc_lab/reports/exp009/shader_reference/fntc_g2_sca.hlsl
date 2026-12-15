// EXP-009 Reference HLSL: FNTC-G2-SCA + D1_Bias + Dual-texture B0/B1
// Reference only (not compiled by an engine in this repository).
// Sampling contract: explicit SampleLevel, no implicit trilinear Sample() on grouped mips.
// SCA_VARIANT: 0 G2 Original, 1 G2 Bias, 2 G2 Scalar, 3 G2-SCA4, 4 G2-SCA8,
//              5 G2-SCA8-Bias, 6 G2-PerGroup8, 7 G2-Full, 8 G2-SharedGain.

Texture2D<float4> g_SharedFeatureTex : register(t0);
Texture2D<float4> g_DualFeatureTex0 : register(t1);
Texture2D<float4> g_DualFeatureTex1 : register(t2);
SamplerState g_LinearWrapSampler : register(s0);

#define SCA_VARIANT 4
#define SCA_BOUNDARY_CLAMP_LAST 1

cbuffer FNTCScalarParams : register(b0) {
    float4 g_WA[9];
    float4 g_WB[9];
    float4 g_ScaleA[16];        // per-group or [0] shared; branch A = finer 4D (G_{2k})
    float4 g_ScaleB[16];        // per-group or [0] shared; branch B = coarser 4D (G_{2k+1})
    float4 g_BiasSharedPacked[3];
    float4 g_BiasPacked[30];    // 10 LODs x 3 float4 (9 channels)
    int    g_MaxMip;
    float  g_TexWidth;
    float  g_TexHeight;
};

float4 Comp4(float4 v, int k) {
    if (k == 0) return float4(v.x, 0, 0, 0);
    if (k == 1) return float4(v.y, 0, 0, 0);
    if (k == 2) return float4(v.z, 0, 0, 0);
    return float4(v.w, 0, 0, 0);
}
float SharedBiasAt(int c) {
    float4 v = g_BiasSharedPacked[c / 4];
    int k = c % 4;
    if (k == 0) return v.x;
    if (k == 1) return v.y;
    if (k == 2) return v.z;
    return v.w;
}
float perLodBiasAt(int lodInt, int c) {
    float4 v = g_BiasPacked[lodInt * 3 + (c / 4)];
    int k = c % 4;
    if (k == 0) return v.x;
    if (k == 1) return v.y;
    if (k == 2) return v.z;
    return v.w;
}
float InterpBias(int l0, int l1, float t, int c) {
#if (SCA_VARIANT == 1 || SCA_VARIANT == 5 || SCA_VARIANT == 7)
    return lerp(perLodBiasAt(l0, c), perLodBiasAt(l1, c), t);
#else
    return SharedBiasAt(c);
#endif
}

float4 SamplePhysMipSafe(float2 uv, int mipIdx) {
    if (mipIdx > g_MaxMip) {
#if SCA_BOUNDARY_CLAMP_LAST
        mipIdx = g_MaxMip;
#else
        return float4(0.0, 0.0, 0.0, 0.0);
#endif
    }
    return g_SharedFeatureTex.SampleLevel(g_LinearWrapSampler, uv, (float)mipIdx);
}

// G2 + shared channel attenuation (or variants)
void DecodeG2SCA(float2 uv, float lambdaLod, out float3 albedoSRGB, out float3 normalGL, out float3 scalars) {
    float lc = clamp(lambdaLod, 0.0, (float)g_MaxMip);
    int l0 = (int)floor(lc);
    int l1 = min(l0 + 1, g_MaxMip);
    float t = lc - (float)l0;
    int k = l0 >> 1;
    int m0 = k << 1;
    int m1 = m0 + 1;

    float4 sA, sB;
#if (SCA_VARIANT == 6 || SCA_VARIANT == 7)
    sA = g_ScaleA[k];
    sB = g_ScaleB[k];
#else
    sA = g_ScaleA[0];
    sB = g_ScaleB[0];
#endif
#if (SCA_VARIANT == 0 || SCA_VARIANT == 1)
    sA = float4(1, 1, 1, 1);
    sB = float4(1, 1, 1, 1);
#elif (SCA_VARIANT == 2)
    sA = float4(sA.x, sA.x, sA.x, sA.x);
    sB = float4(1, 1, 1, 1);
#elif (SCA_VARIANT == 3)
    sB = float4(1, 1, 1, 1);
#endif

    float4 fA, fB;
    bool crossGroup = (((l1 >> 1) != k) && (t > 1e-6));
    if (!crossGroup) {
        float4 scaleAt = mad(t, sA - 1.0, 1.0);
        float4 scaleBt = mad(t, sB - 1.0, 1.0);
        fA = SamplePhysMipSafe(uv, m0) * scaleAt;
        fB = SamplePhysMipSafe(uv, m1) * scaleBt;
    } else {
        float4 xkA = SamplePhysMipSafe(uv, m0) * sA;
        float4 xkB = SamplePhysMipSafe(uv, m1) * sB;
        float4 xnA = SamplePhysMipSafe(uv, m0 + 2);
        float4 xnB = SamplePhysMipSafe(uv, m0 + 3);
        fA = lerp(xkA, xnA, t);
        fB = lerp(xkB, xnB, t);
    }

    float ch[9];
    [unroll]
    for (int c = 0; c < 9; ++c) {
        float bc = InterpBias(l0, l1, t, c);
        ch[c] = saturate(dot(g_WA[c], fA) + dot(g_WB[c], fB) + bc);
    }
    albedoSRGB = float3(ch[0], ch[1], ch[2]);
    normalGL = normalize(float3(ch[3], ch[4], ch[5]) * 2.0 - 1.0);
    scalars = float3(ch[6], ch[7], ch[8]);
}

// D1_Bias reference: fixed odd/even role, merged 3-fetch continuous path
void DecodeD1Bias(float2 uv, float lambdaLod, out float3 albedoSRGB, out float3 normalGL, out float3 scalars) {
    float lc = clamp(lambdaLod, 0.0, (float)g_MaxMip);
    int l0 = (int)floor(lc);
    int l1 = min(l0 + 1, g_MaxMip);
    float t = lc - (float)l0;
    int a0 = l0 + (l0 & 1);
    int b0 = l0 + 1 - (l0 & 1);
    int a1 = l1 + (l1 & 1);
    int b1 = l1 + 1 - (l1 & 1);
    float4 fA = (a0 == a1) ? SamplePhysMipSafe(uv, a0) : lerp(SamplePhysMipSafe(uv, a0), SamplePhysMipSafe(uv, a1), t);
    float4 fB = (b0 == b1) ? SamplePhysMipSafe(uv, b0) : lerp(SamplePhysMipSafe(uv, b0), SamplePhysMipSafe(uv, b1), t);
    float ch[9];
    [unroll]
    for (int c = 0; c < 9; ++c) {
        float bc = lerp(perLodBiasAt(l0, c), perLodBiasAt(l1, c), t);
        ch[c] = saturate(dot(g_WA[c], fA) + dot(g_WB[c], fB) + bc);
    }
    albedoSRGB = float3(ch[0], ch[1], ch[2]);
    normalGL = normalize(float3(ch[3], ch[4], ch[5]) * 2.0 - 1.0);
    scalars = float3(ch[6], ch[7], ch[8]);
}

// Dual-texture B0/B1 reference: each texture trilinear = 2 bilinear fetches, 4 total
float4 SampleDualTrilinear(Texture2D<float4> tex, float2 uv, float lodTex, int maxMip) {
    float lc = clamp(lodTex, 0.0, (float)maxMip);
    int l0 = (int)floor(lc);
    int l1 = min(l0 + 1, maxMip);
    float t = lc - (float)l0;
    return lerp(tex.SampleLevel(g_LinearWrapSampler, uv, (float)l0), tex.SampleLevel(g_LinearWrapSampler, uv, (float)l1), t);
}
void DecodeDualB0B1(float2 uv, float lambdaLod, int maxMip0, int maxMip1, float log2ResRatio,
                    out float3 albedoSRGB, out float3 normalGL, out float3 scalars) {
    float4 fA = SampleDualTrilinear(g_DualFeatureTex0, uv, lambdaLod, maxMip0);
    float4 fB = SampleDualTrilinear(g_DualFeatureTex1, uv, lambdaLod + log2ResRatio, maxMip1);
    float ch[9];
    [unroll]
    for (int c = 0; c < 9; ++c) {
        ch[c] = saturate(dot(g_WA[c], fA) + dot(g_WB[c], fB) + SharedBiasAt(c));
    }
    albedoSRGB = float3(ch[0], ch[1], ch[2]);
    normalGL = normalize(float3(ch[3], ch[4], ch[5]) * 2.0 - 1.0);
    scalars = float3(ch[6], ch[7], ch[8]);
}
