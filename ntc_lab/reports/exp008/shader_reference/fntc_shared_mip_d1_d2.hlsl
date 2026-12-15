// EXP-008 Reference HLSL Decoder for Single Standard RGBA ASTC Mip Pyramid
// Supports D1 (Fixed Odd/Even Role) and D2 (Fixed Role + Per-LOD Scale/Bias)
// Three filtering paths documented: SampleLevel (explicit), SampleGrad (aniso), and Sample (implicit).

Texture2D<float4> g_SharedFeatureTex : register(t0);
SamplerState g_LinearWrapSampler : register(s0);

cbuffer FNTCSharedMipParams : register(b0) {
    float4 g_W_A[9];        // 9 output channels x 4 features (Branch A: even mips)
    float4 g_W_B[9];        // 9 output channels x 4 features (Branch B: odd mips)
    float4 g_ScaleA[10];    // per-LOD 0..9 scale for Branch A (all 1.0 for D1)
    float4 g_ScaleB[10];    // per-LOD 0..9 scale for Branch B (all 1.0 for D1)
    float4 g_BiasPacked[30];// 10 LODs x 3 float4s for 9-channel bias b_l
    int    g_MaxMip;
    float  g_TexWidth;
    float  g_TexHeight;
};

// Boundary rule at 1x1 tail: 1 = clamp_last (recommended, +0.37 dB vs zero), 0 = zero
#define BOUNDARY_CLAMP_LAST 1

// Branch assignment for integer LOD l:
//   A(l) = l + (l & 1)     -> even physical mip
//   B(l) = l + 1 - (l & 1) -> odd physical mip
float4 SamplePhysMipSafe(float2 uv, int mipIdx, float2 ddx_uv, float2 ddy_uv, bool useGrad) {
    if (mipIdx > g_MaxMip) {
#if BOUNDARY_CLAMP_LAST
        mipIdx = g_MaxMip;
#else
        return float4(0.0, 0.0, 0.0, 0.0);
#endif
    }
    if (useGrad) {
        // Explicit Jacobian path (preserves anisotropic footprint on minor axis when HW AF is active)
        float scale = exp2((float)mipIdx);
        return g_SharedFeatureTex.SampleGrad(g_LinearWrapSampler, uv, ddx_uv * scale, ddy_uv * scale);
    }
    // Exact integer mip bilinear fetch
    return g_SharedFeatureTex.SampleLevel(g_LinearWrapSampler, uv, (float)mipIdx);
}

// Compute screen-space LOD from UV derivatives
float ComputeLambdaLOD(float2 uv) {
    float2 dx = ddx(uv) * float2(g_TexWidth, g_TexHeight);
    float2 dy = ddy(uv) * float2(g_TexWidth, g_TexHeight);
    float rho2 = max(dot(dx, dx), dot(dy, dy));
    return clamp(0.5 * log2(max(rho2, 1e-8)), 0.0, (float)g_MaxMip);
}

// Continuous LOD lambda = l0 + t via 3-fetch merged shared-matrix formulation (D1 & D2 exact!):
// Note: Only 3 bilinear texture fetches needed because one branch (odd or even) is shared across l0 and l0+1!
void DecodeSharedMipD2_SampleLevel(
    float2 uv,
    float lambdaLod,
    out float3 outAlbedoSRGB,
    out float3 outNormalGL,
    out float3 outScalars
) {
    float lc = clamp(lambdaLod, 0.0, (float)g_MaxMip);
    int l0 = (int)floor(lc);
    int l1 = min(l0 + 1, g_MaxMip);
    float t = lc - (float)l0;

    int a0 = l0 + (l0 & 1);
    int b0 = l0 + 1 - (l0 & 1);
    int a1 = l1 + (l1 & 1);
    int b1 = l1 + 1 - (l1 & 1);

    float4 fA, fB;
    if (a0 == a1) {
        float4 gA = SamplePhysMipSafe(uv, a0, 0, 0, false);
        fA = lerp(g_ScaleA[l0], g_ScaleA[l1], t) * gA;
    } else {
        float4 gA0 = SamplePhysMipSafe(uv, a0, 0, 0, false);
        float4 gA1 = SamplePhysMipSafe(uv, a1, 0, 0, false);
        fA = lerp(g_ScaleA[l0] * gA0, g_ScaleA[l1] * gA1, t);
    }

    if (b0 == b1) {
        float4 gB = SamplePhysMipSafe(uv, b0, 0, 0, false);
        fB = lerp(g_ScaleB[l0], g_ScaleB[l1], t) * gB;
    } else {
        float4 gB0 = SamplePhysMipSafe(uv, b0, 0, 0, false);
        float4 gB1 = SamplePhysMipSafe(uv, b1, 0, 0, false);
        fB = lerp(g_ScaleB[l0] * gB0, g_ScaleB[l1] * gB1, t);
    }

    // Shared 8 -> 9 Affine Decoder (apply clamp[0,1] BEFORE NormalGL renormalization!)
    float ch[9];
    [unroll]
    for (int c = 0; c < 9; ++c) {
        float b0_c = g_BiasPacked[l0 * 3 + (c / 4)][c % 4];
        float b1_c = g_BiasPacked[l1 * 3 + (c / 4)][c % 4];
        float b = lerp(b0_c, b1_c, t);
        ch[c] = saturate(dot(g_W_A[c], fA) + dot(g_W_B[c], fB) + b);
    }
    outAlbedoSRGB = float3(ch[0], ch[1], ch[2]);
    float3 nVec = float3(ch[3], ch[4], ch[5]) * 2.0 - 1.0;
    outNormalGL = normalize(nVec);
    outScalars = float3(ch[6], ch[7], ch[8]); // roughness, ao, height
}

// Implicit LOD note:
// Standard hardware `Sample()` blends adjacent mips l and l+1 trilinearly (`lerp(G_l, G_{l+1}, t)`),
// which violates odd/even role separation! Therefore D1/D1_Bias/D2/G2 should compute `lambdaLod` explicitly
// from ddx(uv)/ddy(uv) and invoke SampleLevel (or SampleGrad with explicit mip selection / HW AF).

// G2 Grouped Pair Continuous LOD (`(0,1), (2,3), (4,5), ...`, 162-byte FP16 decoder):
// - Intra-group (e.g., LOD 0.5 inside pair (0,1)): ONLY 2 bilinear fetches! Hardware `SampleLevel`
//   at exact even/odd mips + zero extra modulation ops (W_A, W_B, shared b).
// - Inter-group boundary (e.g., LOD 1.5 across pair (0,1)->(2,3)): 4 bilinear fetches + 1 lerp + 1 shared decode.
void DecodeSharedMipG2_SampleLevel(
    float2 uv,
    float lambdaLod,
    out float3 outAlbedoSRGB,
    out float3 outNormalGL,
    out float3 outScalars
) {
    float lc = clamp(lambdaLod, 0.0, (float)g_MaxMip);
    int l0 = (int)floor(lc);
    int l1 = min(l0 + 1, g_MaxMip);
    float t = lc - (float)l0;

    int p0 = (l0 >> 1) << 1; // pair base even mip: 2 * floor(l0 / 2)
    int p1 = (l1 >> 1) << 1;

    float4 fA = SamplePhysMipSafe(uv, p0, 0, 0, false);
    float4 fB = SamplePhysMipSafe(uv, p0 + 1, 0, 0, false);
    if (p1 != p0 && t > 1e-6) {
        float4 fA1 = SamplePhysMipSafe(uv, p1, 0, 0, false);
        float4 fB1 = SamplePhysMipSafe(uv, p1 + 1, 0, 0, false);
        fA = lerp(fA, fA1, t);
        fB = lerp(fB, fB1, t);
    }

    float ch[9];
    [unroll]
    for (int c = 0; c < 9; ++c) {
        ch[c] = saturate(dot(g_W_A[c], fA) + dot(g_W_B[c], fB) + g_BiasPacked[0 * 3 + (c / 4)][c % 4]);
    }
    outAlbedoSRGB = float3(ch[0], ch[1], ch[2]);
    float3 nVec = float3(ch[3], ch[4], ch[5]) * 2.0 - 1.0;
    outNormalGL = normalize(nVec);
    outScalars = float3(ch[6], ch[7], ch[8]);
}
