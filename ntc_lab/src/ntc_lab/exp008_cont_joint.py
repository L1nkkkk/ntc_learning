"""EXP-008 Task 6 (Continuous LOD Decoding & Shader Reference) and Task 7 (Cross-Scale Joint ASTC).

Implements:
  - Task 6.1-6.4: Exact merged continuous LOD verification, A2/A4 decoder-interpolation approximations
    (exact output lerp, weight lerp, half-int fitted, quarter-int fitted, double-trilinear),
    full fractional LOD sweep [0..5], closeup magnification, tail truncation, subpixel,
    CPU ref anisotropic filtering, camera-motion trajectory flicker/jump metrics,
    and HLSL / GLSL shader reference export.
  - Task 7.1-7.4: Coordinate optimization ablation (none, dyn_range, global_rot, even_odd_rot, per_mip_rot)
    with FP32 equivalence check + multi-round alternating Joint Multi-LOD ASTC optimization trace.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .codecs.astc_codec import OfficialASTCCodec
from .data.pbr import MaterialSet, load_pbr_material
from .exp008_engine import (
    apply_latent_coordinate_optimization,
    refit_decoder_post_astc,
    run_full_astc_pipeline,
    select_blocks_joint_multilod,
    train_multiscale_joint,
)
from .exp008_infra import (
    DualTexMultiscaleFNTCModel,
    EXP008Config,
    SharedMipFNTCModel,
    append_row_csv,
    apply_decoder_postprocess,
    build_physical_gt_mip_chain,
    build_physical_gt_mip_chain_phys,
    encode_pyramid_astc,
    evaluate_model_anisotropic,
    evaluate_model_at_lod,
    exp008_reports_dir,
    get_astc_cache,
    load_completed_keys,
    log_failure_csv,
    make_sub_material,
    sample_physical_gt_trilinear,
)
from .models.fntc import make_texel_center_uvs
from .pbr_metrics import evaluate_pbr_reconstruction


CONT_LOD_SWEEP: Tuple[float, ...] = (
    0.0, 0.125, 0.25, 0.5, 0.75, 0.875,
    1.0, 1.25, 1.5, 1.75,
    2.0, 2.25, 2.5, 2.75,
    3.0, 3.5, 4.0, 5.0,
)


# --------------------------------------------------------------------------------------
# Shader Reference Generation (HLSL + GLSL)
# --------------------------------------------------------------------------------------

HLSL_REFERENCE = r"""// EXP-008 Reference HLSL Decoder for Single Standard RGBA ASTC Mip Pyramid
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
"""

GLSL_REFERENCE = r"""// EXP-008 Reference GLSL (#version 450) Decoder for Single Standard RGBA ASTC Mip Pyramid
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
"""


def export_shader_references() -> None:
    sdir = exp008_reports_dir() / "shader_reference"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "fntc_shared_mip_d1_d2.hlsl").write_text(HLSL_REFERENCE, encoding="utf-8")
    (sdir / "fntc_shared_mip_d1_d2.glsl").write_text(GLSL_REFERENCE, encoding="utf-8")


# --------------------------------------------------------------------------------------
# Task 6.3: Independent Decoder (A2 / A4) Continuous LOD Approximations
# --------------------------------------------------------------------------------------

@torch.no_grad()
def _fit_fractional_decoder_weights(
    model: SharedMipFNTCModel,
    mat: MaterialSet,
    gt_phys_chain: Sequence[torch.Tensor],
    frac_lods: Sequence[float],
) -> Dict[float, Tuple[torch.Tensor, torch.Tensor]]:
    """Least-squares fit of `(W_frac, b_frac)` at fractional LODs (half/quarter-integer) on frozen grids."""
    dev = next(model.parameters()).device
    fitted: Dict[float, Tuple[torch.Tensor, torch.Tensor]] = {}
    for lf in frac_lods:
        l0 = int(math.floor(lf))
        l1 = min(l0 + 1, model.max_mip)
        t = lf - float(l0)
        mh, mw, _ = gt_phys_chain[l0].shape
        uv = make_texel_center_uvs(min(128, mh), min(128, mw), device=dev)
        gt = sample_physical_gt_trilinear(gt_phys_chain, uv, lf, mat)
        # Double trilinear feature fetch across adjacent pairs:
        f0 = torch.cat(model.sample_branch_features_integer(uv, l0), dim=-1)
        f1 = torch.cat(model.sample_branch_features_integer(uv, l1), dim=-1)
        z = (1.0 - t) * f0 + t * f1
        # Ridge regression [z, 1] -> gt
        ones = torch.ones((z.shape[0], 1), device=dev, dtype=torch.float32)
        X = torch.cat([z, ones], dim=-1)
        XtX = X.t() @ X + 1e-4 * torch.eye(X.shape[1], device=dev)
        sol = torch.linalg.solve(XtX, X.t() @ gt)  # [in_dim+1, C]
        W_f = sol[:-1, :].t().contiguous()
        b_f = sol[-1, :].contiguous()
        fitted[float(lf)] = (W_f, b_f)
    return fitted


@torch.no_grad()
def _decode_indep_approx(
    model: SharedMipFNTCModel,
    uv: torch.Tensor,
    lf: float,
    approx_mode: str,
    fitted_half: Dict[float, Tuple[torch.Tensor, torch.Tensor]],
    fitted_quarter: Dict[float, Tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Evaluate A2/A4 continuous LOD approximation variants."""
    assert model.W_indep is not None and model.b_indep is not None
    l0 = int(math.floor(lf))
    l1 = min(l0 + 1, model.max_mip)
    t = lf - float(l0)
    if t <= 1e-7 or l0 == l1:
        return model.decode_integer_lod_raw(uv, l0)

    if approx_mode == "exact_output_lerp":
        return model.decode_continuous_lod_raw(uv, lf, use_merged_fast_path=False)

    # Trilinearly interpolate feature inputs across adjacent LOD pairs (or 2x trilinear!)
    f0 = torch.cat(model.sample_branch_features_integer(uv, l0), dim=-1)
    f1 = torch.cat(model.sample_branch_features_integer(uv, l1), dim=-1)
    z_tril = (1.0 - t) * f0 + t * f1

    if approx_mode == "weight_lerp":
        W_t = (1.0 - t) * model.W_indep[l0] + t * model.W_indep[l1]
        b_t = (1.0 - t) * model.b_indep[l0] + t * model.b_indep[l1]
        return F.linear(z_tril, W_t, b_t)

    if approx_mode == "double_trilinear_cond":
        # Decode z_tril with nearest/blended conditioned weights vs exact output lerp check
        W_t = model.W_indep[l0] if t < 0.5 else model.W_indep[l1]
        b_t = model.b_indep[l0] if t < 0.5 else model.b_indep[l1]
        return F.linear(z_tril, W_t, b_t)

    if approx_mode == "half_int_fit":
        # Piecewise linear over [l0, l0+0.5, l1] using fitted half-integer decoder
        mid = float(l0) + 0.5
        Wm, bm = fitted_half[mid]
        if t <= 0.5:
            u = t / 0.5
            W_t = (1.0 - u) * model.W_indep[l0] + u * Wm
            b_t = (1.0 - u) * model.b_indep[l0] + u * bm
        else:
            u = (t - 0.5) / 0.5
            W_t = (1.0 - u) * Wm + u * model.W_indep[l1]
            b_t = (1.0 - u) * bm + u * model.b_indep[l1]
        return F.linear(z_tril, W_t, b_t)

    if approx_mode == "quarter_int_fit":
        anchors = [
            (float(l0), model.W_indep[l0], model.b_indep[l0]),
            (float(l0) + 0.25, *fitted_quarter[float(l0) + 0.25]),
            (float(l0) + 0.50, *fitted_quarter[float(l0) + 0.50]),
            (float(l0) + 0.75, *fitted_quarter[float(l0) + 0.75]),
            (float(l1), model.W_indep[l1], model.b_indep[l1]),
        ]
        for k in range(len(anchors) - 1):
            a_l, Wa, ba = anchors[k]
            b_l, Wb, bb = anchors[k + 1]
            if lf <= b_l + 1e-6:
                u = (lf - a_l) / max(b_l - a_l, 1e-6)
                return F.linear(z_tril, (1.0 - u) * Wa + u * Wb, (1.0 - u) * ba + u * bb)
        return F.linear(z_tril, model.W_indep[l1], model.b_indep[l1])

    raise ValueError(f"Unknown approx_mode {approx_mode!r}")


# --------------------------------------------------------------------------------------
# Task 6 Runner
# --------------------------------------------------------------------------------------

def run_task6_continuous_lod(
    cfg: EXP008Config,
    *,
    materials: Sequence[str],
    size: int = 256,
    seed: int = 0,
    phase: str = "phase1",
    alt_rounds: int = 2,
    skip_existing: bool = True,
) -> pd.DataFrame:
    export_shader_references()
    out_csv = exp008_reports_dir() / "task6_continuous_lod.csv"
    fail_csv = exp008_reports_dir() / "failures.csv"
    done = load_completed_keys(out_csv, ["phase", "material", "size", "seed", "arch_id", "cont_train", "eval_lod_tag"]) if skip_existing else set()

    cache = get_astc_cache(cfg)
    tp = dict(cfg.train_by_size.get(int(size), cfg.train_by_size[512]))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    c6 = OfficialASTCCodec(block="6x6", quality=cfg.astc_quality)
    c86 = OfficialASTCCodec(block="8x6", quality=cfg.astc_quality)

    specs: List[Dict[str, Any]] = [
        {"arch_id": "A1_Sliding", "kind": "shared", "mode": "A1_sliding", "coord": "global_rot", "cont_train": False},
        {"arch_id": "A2_Sliding_Indep", "kind": "shared", "mode": "A2_sliding_indep", "coord": "per_mip_rot", "cont_train": False},
        {"arch_id": "D1_Fixed", "kind": "shared", "mode": "D1_fixed", "coord": "even_odd_rot", "cont_train": False},
        {"arch_id": "D1_Fixed", "kind": "shared", "mode": "D1_fixed", "coord": "even_odd_rot", "cont_train": True},
        {"arch_id": "D2_FixedMod", "kind": "shared", "mode": "D2_fixed_mod", "coord": "dyn_range", "cont_train": False},
        {"arch_id": "D2_FixedMod", "kind": "shared", "mode": "D2_fixed_mod", "coord": "dyn_range", "cont_train": True},
        {"arch_id": "G2_Grouped", "kind": "shared", "mode": "G2_grouped", "coord": "even_odd_rot", "cont_train": False},
        {"arch_id": "D3_Fixed4x4", "kind": "shared", "mode": "D3_fixed_4x4", "coord": "per_mip_rot", "cont_train": True},
        {"arch_id": "B0_Dual_6x6_6x6", "kind": "dual", "b0": "6x6", "b1": "6x6", "coord": "even_odd_rot", "cont_train": False},
        {"arch_id": "B1_Dual_8x6_6x6", "kind": "dual", "b0": "8x6", "b1": "6x6", "coord": "even_odd_rot", "cont_train": True},
    ]

    for mat_name in materials:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        gt_raw = build_physical_gt_mip_chain(mat, device=torch.device(dev))
        gt_phys = build_physical_gt_mip_chain_phys(mat, device=torch.device(dev))

        for sp in specs:
            if any(
                (phase, mat_name, str(size), str(seed), sp["arch_id"], bv, "lod_0") in done
                for bv in (str(sp["cont_train"]), str(int(bool(sp["cont_train"]))))
            ):
                continue
            try:
                if sp["kind"] == "dual":
                    model = DualTexMultiscaleFNTCModel(
                        size, size, mat.num_channels, (size, size), (max(1, size // 2), max(1, size // 2)),
                        activation="affine", seed=seed,
                    )
                    codecs = [OfficialASTCCodec(block=sp["b0"], quality=cfg.astc_quality), OfficialASTCCodec(block=sp["b1"], quality=cfg.astc_quality)]
                else:
                    model = SharedMipFNTCModel(size, size, mat.num_channels, mode=sp["mode"], seed=seed)
                    codecs = [c6]

                train_multiscale_joint(
                    model, mat, steps=tp["steps"], samples_per_step=tp["samples_per_step"],
                    lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], lr_mod=tp["lr_mod"],
                    lr_min_ratio=tp["lr_min_ratio"], cont_lod_train=sp["cont_train"], seed=seed, device=dev,
                )
                run_full_astc_pipeline(
                    model, mat, codecs, cache, coord_mode=sp["coord"],
                    use_joint_astc=True, alt_rounds=alt_rounds, cont_lod_train=sp["cont_train"], seed=seed,
                )

                # Verify D1/D2 merged fast path equivalence on trained model
                merged_equiv_err = 0.0
                if isinstance(model, SharedMipFNTCModel) and sp["mode"] in ("D1_fixed", "D2_fixed_mod", "G2_grouped"):
                    with torch.no_grad():
                        uv_p = make_texel_center_uvs(64, 64, device=torch.device(dev))
                        for lf_chk in (0.25, 1.5, 2.75):
                            a = model.decode_continuous_lod_raw(uv_p, lf_chk, use_merged_fast_path=True)
                            b = model.decode_continuous_lod_raw(uv_p, lf_chk, use_merged_fast_path=False)
                            merged_equiv_err = max(merged_equiv_err, float(torch.max(torch.abs(a - b)).item()))

                # Evaluate continuous & integer sweep
                traj_psnrs: List[float] = []
                traj_lods = [0.0 + 0.125 * k for k in range(25)]  # 0.0 .. 3.0
                for lf in CONT_LOD_SWEEP:
                    if lf > model.max_mip:
                        continue
                    ev = evaluate_model_at_lod(model, mat, gt_raw, gt_phys, lf)
                    append_row_csv(out_csv, {
                        "phase": phase, "material": mat_name, "size": size, "seed": seed,
                        "arch_id": sp["arch_id"], "cont_train": sp["cont_train"],
                        "eval_lod_tag": f"lod_{lf:g}", "eval_lod": float(lf), "eval_kind": "lod_sweep",
                        "psnr_channel": ev["psnr_channel"], "normal_ang_mean": ev["normal_ang_mean"],
                        "albedo_linear_psnr": ev["albedo_linear_psnr"], "merged_equiv_err": merged_equiv_err,
                    })
                for lf_tr in traj_lods:
                    if lf_tr <= model.max_mip:
                        traj_psnrs.append(evaluate_model_at_lod(model, mat, gt_raw, gt_phys, lf_tr)["psnr_channel"])

                # Camera trajectory smoothness / integer crossing jump metric
                d1 = np.abs(np.diff(traj_psnrs)) if len(traj_psnrs) > 2 else np.array([0.0])
                d2 = np.abs(np.diff(traj_psnrs, n=2)) if len(traj_psnrs) > 3 else np.array([0.0])
                append_row_csv(out_csv, {
                    "phase": phase, "material": mat_name, "size": size, "seed": seed,
                    "arch_id": sp["arch_id"], "cont_train": sp["cont_train"],
                    "eval_lod_tag": "trajectory_flicker", "eval_lod": -1.0, "eval_kind": "flicker_summary",
                    "psnr_channel": float(np.mean(traj_psnrs)), "normal_ang_mean": float(np.max(d1)),
                    "albedo_linear_psnr": float(np.mean(d2)), "merged_equiv_err": merged_equiv_err,
                })

                # Subpixel, closeup magnification (lod = -0.2 clamped to 0), tail truncation, CPU ref aniso
                ev_sub = evaluate_model_at_lod(model, mat, gt_raw, gt_phys, 0.0, uv_jitter=(0.5, 0.5))
                append_row_csv(out_csv, {
                    "phase": phase, "material": mat_name, "size": size, "seed": seed,
                    "arch_id": sp["arch_id"], "cont_train": sp["cont_train"],
                    "eval_lod_tag": "subpixel_half", "eval_lod": 0.0, "eval_kind": "subpixel",
                    "psnr_channel": ev_sub["psnr_channel"], "normal_ang_mean": ev_sub["normal_ang_mean"],
                    "albedo_linear_psnr": ev_sub["albedo_linear_psnr"], "merged_equiv_err": merged_equiv_err,
                })

                ev_tail = evaluate_model_at_lod(model, mat, gt_raw, gt_phys, float(model.max_mip) - 0.5)
                append_row_csv(out_csv, {
                    "phase": phase, "material": mat_name, "size": size, "seed": seed,
                    "arch_id": sp["arch_id"], "cont_train": sp["cont_train"],
                    "eval_lod_tag": "tail_trunc_max_minus_0.5", "eval_lod": float(model.max_mip) - 0.5, "eval_kind": "tail_trunc",
                    "psnr_channel": ev_tail["psnr_channel"], "normal_ang_mean": ev_tail["normal_ang_mean"],
                    "albedo_linear_psnr": ev_tail["albedo_linear_psnr"], "merged_equiv_err": merged_equiv_err,
                })

                for ar, ang in ((2.0, 0.0), (2.0, 45.0), (4.0, 30.0)):
                    ev_an = evaluate_model_anisotropic(model, mat, gt_phys, base_lod=1.0, aniso_ratio=ar, angle_deg=ang)
                    append_row_csv(out_csv, {
                        "phase": phase, "material": mat_name, "size": size, "seed": seed,
                        "arch_id": sp["arch_id"], "cont_train": sp["cont_train"],
                        "eval_lod_tag": ev_an["filter_type"], "eval_lod": 1.0, "eval_kind": "cpu_ref_aniso",
                        "psnr_channel": ev_an["psnr_channel"], "normal_ang_mean": ev_an["normal_ang_mean"],
                        "albedo_linear_psnr": float("nan"), "merged_equiv_err": merged_equiv_err,
                    })

                # Task 6.3 Independent Decoder Continuous LOD Approximation Sweep (for A2_Sliding_Indep)
                if isinstance(model, SharedMipFNTCModel) and sp["mode"] == "A2_sliding_indep":
                    half_lods = [float(l) + 0.5 for l in range(min(model.max_mip, 5))]
                    qtr_lods = [float(l) + q for l in range(min(model.max_mip, 5)) for q in (0.25, 0.50, 0.75)]
                    f_half = _fit_fractional_decoder_weights(model, mat, gt_phys, half_lods)
                    f_qtr = _fit_fractional_decoder_weights(model, mat, gt_phys, qtr_lods)
                    for amode in ("weight_lerp", "double_trilinear_cond", "half_int_fit", "quarter_int_fit"):
                        for lf in (0.25, 0.5, 0.75, 1.25, 1.5, 2.5):
                            mh, mw, _ = gt_raw[int(math.floor(lf))].shape
                            uv = make_texel_center_uvs(mh, mw, device=torch.device(dev))
                            with torch.no_grad():
                                raw = _decode_indep_approx(model, uv, lf, amode, f_half, f_qtr)
                                pred_np = apply_decoder_postprocess(raw, mat).view(mh, mw, mat.num_channels).cpu().numpy()
                                gt_np = gt_raw[int(math.floor(lf))] if abs(lf - round(lf)) < 1e-6 else sample_physical_gt_trilinear(gt_phys, uv, lf, mat).view(mh, mw, mat.num_channels)
                                gt_np = gt_np.cpu().numpy()
                            ev_a = evaluate_pbr_reconstruction(make_sub_material(mat, gt_np), pred_np, compute_ssim=False)
                            append_row_csv(out_csv, {
                                "phase": phase, "material": mat_name, "size": size, "seed": seed,
                                "arch_id": f"A2_{amode}", "cont_train": sp["cont_train"],
                                "eval_lod_tag": f"lod_{lf:g}", "eval_lod": float(lf), "eval_kind": "indep_approx",
                                "psnr_channel": float(ev_a["overall"]["channel_weighted_psnr"]),
                                "normal_ang_mean": float(ev_a["per_map"].get("normal", {}).get("ang_mean_deg", float("nan"))),
                                "albedo_linear_psnr": float("nan"), "merged_equiv_err": float("nan"),
                            })
            except Exception as exc:
                log_failure_csv(fail_csv, "task6", {"material": mat_name, "arch_id": sp["arch_id"]}, exc)

    return pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()


# --------------------------------------------------------------------------------------
# Task 7: Cross-Scale Decoder-Aware Joint ASTC & Latent Coordinate Opt
# --------------------------------------------------------------------------------------

def run_task7_joint_astc(
    cfg: EXP008Config,
    *,
    materials: Sequence[str],
    size: int = 256,
    seed: int = 0,
    phase: str = "phase1",
    skip_existing: bool = True,
) -> pd.DataFrame:
    out_csv = exp008_reports_dir() / "task7_joint_astc.csv"
    fail_csv = exp008_reports_dir() / "failures.csv"
    done = load_completed_keys(out_csv, ["phase", "material", "size", "seed", "arch_id", "coord_mode", "joint_astc"]) if skip_existing else set()

    cache = get_astc_cache(cfg)
    tp = dict(cfg.train_by_size.get(int(size), cfg.train_by_size[512]))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    c6 = OfficialASTCCodec(block="6x6", quality=cfg.astc_quality)

    variants: List[Tuple[str, str, str, bool]] = [
        ("D1_fixed", "none", "none", False),
        ("D1_fixed", "even_odd_rot", "even_odd_rot", False),
        ("D1_fixed", "even_odd_rot", "even_odd_rot", True),
        ("D2_fixed_mod", "none", "none", False),
        ("D2_fixed_mod", "dyn_range", "dyn_range", False),
        ("D2_fixed_mod", "dyn_range", "dyn_range", True),
        ("D2_fixed_mod", "global_rot", "global_rot", True),
        ("D2_fixed_mod", "even_odd_rot", "even_odd_rot", True),
        ("D2_fixed_mod", "per_mip_rot", "per_mip_rot", True),
        ("D3_fixed_4x4", "per_mip_rot", "per_mip_rot", True),
    ]

    for mat_name in materials:
        mat = load_pbr_material(mat_name, size=size, pbr_root=cfg.pbr_root)
        # Train each base architecture ONCE per material, then snapshot & branch across coord/ASTC variants cleanly!
        base_models: Dict[str, Tuple[SharedMipFNTCModel, Dict[str, Any]]] = {}
        for mode_id in ("D1_fixed", "D2_fixed_mod", "D3_fixed_4x4"):
            # Only train if at least one variant needs it
            needed = any(
                not any(
                    (phase, mat_name, str(size), str(seed), m, cm, bv) in done
                    for bv in (str(ja), str(int(bool(ja))))
                )
                for m, cm, _, ja in variants if m == mode_id
            )
            if not needed:
                continue
            m = SharedMipFNTCModel(size, size, mat.num_channels, mode=mode_id, seed=seed)
            tr = train_multiscale_joint(
                m, mat, steps=tp["steps"], samples_per_step=tp["samples_per_step"],
                lr_grid=tp["lr_grid"], lr_decoder=tp["lr_decoder"], lr_mod=tp["lr_mod"],
                lr_min_ratio=tp["lr_min_ratio"], cont_lod_train=True, seed=seed, device=dev,
            )
            base_models[mode_id] = (m, tr)

        for mode_id, coord_mode, _, use_joint in variants:
            if any(
                (phase, mat_name, str(size), str(seed), mode_id, coord_mode, bv) in done
                for bv in (str(use_joint), str(int(bool(use_joint))))
            ):
                continue
            try:
                m_src, tr = base_models[mode_id]
                m_clone = copy.deepcopy(m_src).to(dev)
                pipe = run_full_astc_pipeline(
                    m_clone, mat, [c6], cache, coord_mode=coord_mode,
                    use_joint_astc=use_joint, alt_rounds=3 if use_joint else 0,
                    cont_lod_train=True, seed=seed,
                )
                rlogs = pipe["round_logs"]
                append_row_csv(out_csv, {
                    "phase": phase, "material": mat_name, "size": size, "seed": seed,
                    "arch_id": mode_id, "coord_mode": coord_mode, "joint_astc": use_joint,
                    "coord_lossless": pipe["coord_info"]["lossless_absorbed"],
                    "coord_fp32_drift": pipe["coord_info"]["max_fp32_drift"],
                    "fp32_lod0_psnr": pipe["fp32"]["lod0_psnr"],
                    "rgba8_lod0_psnr": pipe["rgba8"]["lod0_psnr"],
                    "astc_std_lod0_psnr": pipe["astc_std"]["lod0_psnr"],
                    "astc_std_refit_lod0_psnr": pipe["astc_std_refit"]["lod0_psnr"],
                    "astc_final_lod0_psnr": pipe["astc_final"]["lod0_psnr"],
                    "astc_final_mean_int_psnr": pipe["astc_final"]["mean_int_lod0_4_psnr"],
                    "astc_final_mean_cont_psnr": pipe["astc_final"]["mean_cont_lod_psnr"],
                    "astc_std_mean_int_psnr": pipe["astc_std"]["mean_int_lod0_4_psnr"],
                    "round1_lod0_psnr": rlogs[0]["lod0_psnr"] if len(rlogs) >= 1 else float("nan"),
                    "round2_lod0_psnr": rlogs[1]["lod0_psnr"] if len(rlogs) >= 2 else float("nan"),
                    "round3_lod0_psnr": rlogs[2]["lod0_psnr"] if len(rlogs) >= 3 else float("nan"),
                    "round1_swapped": rlogs[0]["swapped"] if len(rlogs) >= 1 else 0,
                    "round2_swapped": rlogs[1]["swapped"] if len(rlogs) >= 2 else 0,
                    "round3_swapped": rlogs[2]["swapped"] if len(rlogs) >= 3 else 0,
                    "offline_encode_s": pipe["offline_astc_encode_s"],
                    "offline_select_s": pipe["offline_select_s"],
                    "offline_refit_s": pipe["offline_refit_s"],
                    "astc_new_calls": pipe["astc_new_calls"],
                })
            except Exception as exc:
                log_failure_csv(fail_csv, "task7", {"material": mat_name, "arch_id": mode_id, "coord_mode": coord_mode}, exc)

    return pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
